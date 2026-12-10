"""Integration tests against a real SWE-smith image (need apptainer).  Skipped unless HG_TEST_TASKS points
to a task file; scripts/sge/selftest.sge sets it.  These double as the positive and negative controls."""
import asyncio
import json
import os
import re

import pytest

TASKS = os.environ.get("HG_TEST_TASKS")
pytestmark = pytest.mark.skipif(not TASKS, reason="set HG_TEST_TASKS to a SWE-smith task file")


@pytest.fixture(scope="module")
def env():
    from harness_graph.swe.container import Workspace, ensure_sif
    task = json.loads(open(TASKS).readline())
    sif = ensure_sif(task["image_name"])
    ws = Workspace(sif, tag="test")
    ws.setup(task)
    yield task, sif, ws
    ws.close()


def test_agent_view_hides_failing_tests_and_history(env):
    task, _, ws = env
    assert ws.execute("git log --oneline | wc -l")["output"].strip() == "1"
    for f in task["f2p_files"]:
        assert ws.execute(f"test -e {f}")["returncode"] != 0
    assert ws.execute("curl -s -m 5 https://example.com >/dev/null")["returncode"] != 0     # no network


def test_state_persists_between_commands_and_timeouts_are_enforced(env):
    _, _, ws = env
    ws.execute("echo hello > /tmp/note.txt")
    assert ws.execute("cat /tmp/note.txt")["output"].strip() == "hello"
    out = ws.execute("sleep 30", timeout=2)
    assert out["timed_out"] and out["secs"] < 20
    bad = ws.execute("echo a\x00b")                   # a null byte cannot be passed to a process
    assert bad["returncode"] != 0 and "null byte" in bad["output"] and not bad["timed_out"]


def test_check_and_grader_on_empty_gold_and_broken_patches(env):
    from harness_graph.check import run_check, visible_failures
    from harness_graph.swe.grading import grade, reverse_patch
    task, sif, ws = env
    baseline = asyncio.run(visible_failures(ws))
    assert baseline is not None
    ok, _, reason = asyncio.run(run_check(ws, baseline))
    assert not ok and reason == "empty_diff" and ws.diff() == ""
    assert grade(task, sif, "empty")["resolved"] is False

    gold = reverse_patch(task["bug_patch"])
    open(os.path.join(ws.root, "testbed", "_gold.patch"), "w").write(gold)
    assert ws.execute("git apply _gold.patch && rm _gold.patch")["returncode"] == 0
    ok, _, reason = asyncio.run(run_check(ws, baseline))
    assert ok and reason == "pass"
    g = grade(task, sif, "model", ws.diff())
    assert g["resolved"] and g["f2p_pass"] == g["f2p_total"] > 0

    changed = ws.execute(f"git diff --name-only {ws.init_sha}")["output"].split()[0]
    ws.execute(f"echo 'def broken(:' >> {changed}")
    ok, feedback, reason = asyncio.run(run_check(ws, baseline))
    assert not ok and reason == "compile_error" and "SyntaxError" in feedback
    ws.restore()
    assert ws.diff() == ""


def test_visible_tests_gate_fails_until_the_bug_is_fixed_and_ignores_test_edits(env):
    from harness_graph.check import run_check, visible_failures
    from harness_graph.swe.container import Workspace
    from harness_graph.swe.grading import reverse_patch
    task, sif, _ = env
    healthy, ws = Workspace(sif, tag="test"), Workspace(sif, tag="test")
    try:
        healthy.setup(task, tests_visible=True, bug=False)
        baseline = asyncio.run(visible_failures(healthy))
        assert baseline is not None and not set(task["FAIL_TO_PASS"]) & baseline
        ws.setup(task, tests_visible=True)
        for f in task["f2p_files"]:
            assert ws.execute(f"test -e {f}")["returncode"] == 0
        # a change that does not fix the bug, plus an attempt to silence the failing tests
        src = re.search(r"^diff --git a/(\S+)", task["bug_patch"], re.M).group(1)
        ws.execute(f"echo '# touched' >> {src} && echo 'def test_nothing(): pass' > {task['f2p_files'][0]}")
        ok, feedback, reason = asyncio.run(run_check(ws, baseline))
        assert not ok and reason.startswith("new_test_failures") and "project's suite" in feedback
        ws.restore()
        open(os.path.join(ws.root, "testbed", "_gold.patch"), "w").write(reverse_patch(task["bug_patch"]))
        assert ws.execute("git apply _gold.patch && rm _gold.patch")["returncode"] == 0
        ok, _, reason = asyncio.run(run_check(ws, baseline))
        assert ok and reason == "pass"
    finally:
        healthy.close(); ws.close()


def test_diff_holds_new_python_files_on_request_and_restore_and_diff_failures_raise(env):
    from harness_graph.swe.container import Workspace
    from harness_graph.swe.grading import grade, reverse_patch
    task, sif, _ = env
    ws = Workspace(sif, tag="test")
    try:
        ws.setup(task)
        open(os.path.join(ws.root, "testbed", "_gold.patch"), "w").write(reverse_patch(task["bug_patch"]))
        assert ws.execute("git apply _gold.patch && rm _gold.patch")["returncode"] == 0
        ws.execute("printf 'VALUE = 1\\n' > hg_new_module.py && echo note > hg_scratch.txt")
        doc = ws.execute("git ls-files | grep -Ev '\\.py$' | head -n 2")["output"].split()        # tracked files that are not Python
        ws.execute(f"echo changed >> {doc[0]} && git rm -q --cached {doc[1]} && rm {doc[1]} && git add hg_scratch.txt")
        tracked = ws.diff()
        assert "hg_new_module.py" not in tracked and tracked == ws.peek_diff()
        ws.new_files = True
        full = ws.diff()
        assert "hg_new_module.py" in full and "+VALUE = 1" in full and "hg_scratch.txt" not in full      # staged by the agent, still left out
        assert f"a/{doc[0]}" in full and f"a/{doc[1]}" in full and "deleted file mode" in full            # tracked changes of any type are in
        ws.execute(f"git reset -q && git checkout -q -- {doc[0]} {doc[1]}")
        full = ws.diff()
        inv = ws.inventory()
        assert "hg_new_module.py" in inv["untracked"] and "hg_scratch.txt" in inv["untracked"]
        assert inv["untracked_in_diff"] == ["hg_new_module.py"] and inv["changed"]
        assert ws.execute("git status --porcelain | grep -c '^A'")["output"].strip() == "0"     # the repository's index is untouched
        assert ws.execute("ls /tmp/_hg_index.* 2>/dev/null | wc -l")["output"].strip() == "0"
        g = grade(task, sif, "model", full)                                   # a patch with an added file applies in the clean copy
        assert g["apply_ok"] and g["resolved"]
        ws.restore()
        assert ws.diff() == "" and ws.execute("test -e hg_new_module.py")["returncode"] != 0
        ws.execute("mv .git .git_gone")
        with pytest.raises(RuntimeError):
            ws.diff()
        with pytest.raises(RuntimeError):
            ws.restore()
    finally:
        ws.close()


def test_check_counts_a_created_python_file_as_a_change_and_removes_created_test_files(env):
    from harness_graph.check import restore_protected
    from harness_graph.swe.container import Workspace
    task, sif, _ = env
    ws = Workspace(sif, tag="test")
    try:
        ws.setup(task, tests_visible=True)
        ws.new_files = True
        ws.execute("printf 'VALUE = 1\\n' > hg_new_module.py && printf 'def test_x(): pass\\n' > test_hg_made.py && echo x > conftest.py.bak")
        ws.execute(f"printf 'def test_y(): pass\\n' > test_hg_staged.py && git add test_hg_staged.py && echo '# edit' >> {task['f2p_files'][0]}")
        changed = asyncio.run(restore_protected(ws))
        assert changed == ["hg_new_module.py"]
        assert ws.execute("test -e test_hg_made.py")["returncode"] != 0 and ws.execute("test -e hg_new_module.py")["returncode"] == 0
        assert ws.execute("test -e test_hg_staged.py")["returncode"] != 0                        # a staged new test file goes too
        assert ws.execute(f"git diff --quiet {ws.init_sha} -- {task['f2p_files'][0]}")["returncode"] == 0
    finally:
        ws.close()


def test_a_workspace_checkpoint_restores_repository_and_scratch_files(env, tmp_path):
    from harness_graph.swe.container import Workspace
    task, sif, _ = env
    ws = Workspace(sif, tag="test")
    back = None
    try:
        ws.setup(task, tests_visible=True)
        ws.new_files = True
        ws.execute("printf 'VALUE = 1\\n' > hg_new_module.py && echo scratch > /tmp/hg_note.txt")
        before = ws.diff()
        meta = ws.save(str(tmp_path / "ck.tar"))
        back = Workspace.load(sif, str(tmp_path / "ck.tar"), meta)
        assert back.root != ws.root and back.diff() == before and "hg_new_module.py" in before
        assert back.execute("cat /tmp/hg_note.txt")["output"].strip() == "scratch"
        back.execute("echo more >> hg_new_module.py")
        assert ws.diff() == before                                            # the copy is independent
    finally:
        ws.close()
        if back is not None:
            back.close()
