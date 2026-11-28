"""Online control: trace, marks, estimates, checkpoint copies and restart branches (fake workspace, scripted model)."""
import asyncio
import copy
import json
import os

import pytest

from harness_graph import Budget, MockLLM
from harness_graph import prompts as P
from harness_graph.online import (clone_workspace, diff_stats, parse_estimate, run_base, run_branch,
                                  run_branch_retrying)

from test_executor import CHECKED, REACT, TASK, FakeWS, act


class WS(FakeWS):
    """FakeWS whose diff grows with every edit, and that can be copied."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.edits, self.closed = 0, False

    def execute(self, command, timeout=None):
        if command.startswith("EDIT"):
            self.edits += 1
        return super().execute(command, timeout)

    def diff(self):
        return f"diff --git a/pkg/a.py b/pkg/a.py\n+fix {self.edits}\n" if self.changed else ""

    peek_diff = diff

    def clone(self):
        return copy.deepcopy(self)

    def close(self):
        self.closed = True


def run(coro):
    return asyncio.run(coro)


def grader(log):
    async def grade(diff):
        log.append(diff)
        return {"resolved": diff.endswith("+fix 3\n")}
    return grade


def summarising(reply=lambda: act("EDIT pkg/a.py"), estimate="70"):
    def fn(messages, seed):
        last = messages[-1]["content"]
        if "Estimate the probability" in last:
            return estimate
        if "replaced by your summary" in last:
            return "SUMMARY: cause is in pkg/a.py"
        return reply()
    return MockLLM(fn)


def test_marks_record_the_state_a_stop_would_submit():
    graded = []
    llm = MockLLM(lambda m, s: act("EDIT pkg/a.py"))
    r = run(run_base(REACT, TASK, WS(), llm, 0, "mock", Budget(model_calls=6), grade=grader(graded), marks=(2, 3, 5)))
    assert r.episode.status == "ok" and r.episode.exit_reason == "model_call_budget" and r.total["model_calls"] == 6
    assert sorted(r.snaps) == [2, 3, 5]
    assert [r.snaps[k]["diff"][-6:-1] for k in (2, 3, 5)] == ["fix 2", "fix 3", "fix 5"]
    assert [r.snaps[k]["resolved"] for k in (2, 3, 5)] == [False, True, False] and not r.episode.resolved
    assert r.snaps[3]["call"] == 3 and r.snaps[3]["prompt_tokens"] < r.snaps[5]["prompt_tokens"]
    assert len(graded) == len(set(graded)) == 4                # three marks and the end, each diff graded once


def test_the_trace_has_one_row_per_call_with_what_was_known_then():
    it = iter([act("ls"), act("EDIT a"), act("ls"), act("EDIT a")])
    r = run(run_base(REACT, TASK, WS(), MockLLM(lambda m, s: next(it, act("ls"))), 0, "mock", Budget(model_calls=6)))
    assert [row["call"] for row in r.trace] == [0, 1, 2, 3, 4, 5]
    assert [row["added"] for row in r.trace] == [0, 0, 1, 1, 1, 1] and r.trace[1]["sha"] != r.trace[2]["sha"]
    assert r.trace[2]["sha"] == r.trace[3]["sha"] != r.trace[4]["sha"]          # the second edit changed the diff again
    assert all(a["prompt_tokens"] <= b["prompt_tokens"] and a["events_n"] < b["events_n"] for a, b in zip(r.trace, r.trace[1:]))
    assert r.trace[0]["last_prompt"] == 0 and r.trace[3]["last_prompt"] > 0 and r.trace[3]["node"] == "solve"
    assert diff_stats("diff --git a/x b/x\n--- a/x\n+++ b/x\n-old\n+new\n+more\n") | {"sha": ""} == \
        {"sha": "", "files": 1, "added": 2, "removed": 1}


def test_a_run_that_ends_before_a_mark_has_no_state_there_and_a_mark_at_the_budget_is_refused_by_the_runner():
    r = run(run_base(REACT, TASK, WS(), MockLLM(lambda m, s: act("EDIT x") if len(m) < 4 else act(P.DONE_COMMAND)),
                     0, "mock", Budget(model_calls=10), marks=(1, 5)))
    assert r.episode.exit_reason == "end" and sorted(r.snaps) == [1]
    r = run(run_base(REACT, TASK, WS(), MockLLM(lambda m, s: act("ls")), 0, "mock", Budget(model_calls=4), marks=(4,), forks=(4,)))
    assert r.snaps == {} and r.captures == {} and r.total["model_calls"] == 4


def test_equal_diffs_at_several_marks_are_graded_once_and_an_empty_diff_never():
    graded = []
    r = run(run_base(REACT, TASK, WS(), MockLLM(lambda m, s: act("ls")), 0, "mock", Budget(model_calls=6),
                     grade=grader(graded), marks=(2, 4)))
    assert graded == [] and not r.snaps[2]["resolved"]
    it = iter([act("EDIT a")])
    r = run(run_base(REACT, TASK, WS(), MockLLM(lambda m, s: next(it, act("ls"))), 0, "mock", Budget(model_calls=6),
                     grade=grader(graded), marks=(2, 4)))
    assert len(graded) == 1 and r.snaps[2]["diff"] == r.snaps[4]["diff"] == r.episode.diff


def test_a_checkpoint_copy_is_independent_and_the_branch_restarts_from_a_summary():
    ws, llm, budget = WS(), summarising(), Budget(model_calls=6)
    base = run(run_base(REACT, TASK, ws, llm, 0, "mock", budget, marks=(2, 4), forks=(2,)))
    cap = base.captures[2]
    assert sorted(base.captures) == [2] and cap.ws is not ws and cap.ws.edits == 2 and ws.edits == 6
    assert base.snaps[2]["events_n"] == cap.events_n and cap.node == "solve" and cap.visits == {"solve": 1}
    assert [row["call"] for row in cap.trace] == [0, 1, 2]
    n_before = len(llm.calls)
    br = run(run_branch(REACT, TASK, cap, llm, 0, "mock", budget, marks=(2, 4), forks=(2,)))
    ep = br.episode
    assert ep.status == "ok" and br.origin == 2 and br.origin_events_n == cap.events_n and ep.episode_id.endswith("#restart@2")
    assert ep.path[0] == "restart" and ep.node_logs[0]["type"] == "compact"
    assert br.total["model_calls"] == 6 and ep.model_calls == 4          # summary + three steps: the same total budget
    assert ws.edits == 6 and cap.ws.edits == 5                           # the base workspace was not touched
    first, second = llm.calls[n_before], llm.calls[n_before + 1]
    assert "replaced by your summary" in first[-1]["content"] and len(first) > 3
    assert len(second) == 2 and "SUMMARY: cause is in pkg/a.py" in second[1]["content"] and "+fix 2" in second[1]["content"]
    assert P.ROLE["solve"] in second[1]["content"]                       # entered again as visit 1, not as a retry
    assert sorted(br.snaps) == [4] and br.snaps[4]["call"] == 4          # marks after the checkpoint only
    assert [row["call"] for row in br.trace] == [0, 1, 2, 3, 4, 5]       # the prefix is inherited, no call is repeated
    assert br.trace[:3] == base.trace[:3] and br.trace[3]["node"] == "solve"
    assert br.total["prompt_tokens"] > cap.tokens[0]                     # totals run from the start of the base run


def test_estimates_are_asked_on_a_copy_at_every_checkpoint_of_base_and_branch_and_are_not_execution_calls():
    ws, llm, budget = WS(), summarising(lambda: act("ls")), Budget(model_calls=8)
    base = run(run_base(REACT, TASK, ws, llm, 0, "mock", budget, forks=(2, 4, 6)))
    assert sorted(base.judges) == [2, 4, 6] and all(j["value"] == 70 for j in base.judges.values())
    assert base.total["model_calls"] == 8 and base.episode.model_calls == 8          # the questions spent no call
    assert not any("Estimate the probability" in e["content"] for e in base.episode.events)
    assert "at most 6 more" in [c for c in llm.calls if "Estimate the probability" in c[-1]["content"]][0][-1]["content"]
    br = run(run_branch(REACT, TASK, base.captures[2], llm, 0, "mock", budget, forks=(2, 4, 6)))
    assert sorted(br.judges) == [4, 6] and br.captures == {}                         # later checkpoints: asked, not copied
    assert sorted(br.snaps) == [4, 6] and br.total["model_calls"] == 8
    off = run(run_base(REACT, TASK, WS(), llm, 0, "mock", budget, forks=(2,), estimates=False))
    assert off.judges == {} and sorted(off.captures) == [2]
    for text, want in (("no idea", None), ("90%", 90), ("between 40 and 60", None), ("250", None), ("0", 0), ("about 70", 70)):
        assert parse_estimate(text) == want


def test_no_copy_is_taken_when_the_run_has_ended():
    done = iter([act("EDIT a")])
    r = run(run_base(REACT, TASK, WS(), MockLLM(lambda m, s: next(done, act(P.DONE_COMMAND))), 0, "mock",
                     Budget(model_calls=20), forks=(5,)))
    assert r.episode.exit_reason == "end" and r.captures == {} and r.judges == {}


def test_a_branch_keeps_the_retries_the_base_run_had_left():
    ws = WS(failures=("t::a",))
    seq = iter([act("EDIT a"), act(P.DONE_COMMAND), act("EDIT a"), act("EDIT a")])
    llm = summarising(lambda: next(seq, act(P.DONE_COMMAND)))

    async def base_fail():
        return set()
    budget = Budget(model_calls=12)
    base = run(run_base(CHECKED, TASK, ws, llm, 0, "mock", budget, baseline=base_fail, forks=(3,)))
    cap = base.captures[3]
    assert cap.visits == {"solve": 2, "check": 1}
    br = run(run_branch(CHECKED, TASK, cap, llm, 0, "mock", budget, baseline=base_fail))
    solve_visits = [l["visit"] for l in br.episode.node_logs if l["node"] == "solve"]
    assert solve_visits[0] == 2 and br.episode.path[:2] == ["restart", "solve"]
    assert max(solve_visits) <= CHECKED.nodes["solve"].max_visits


def test_a_failed_copy_or_diff_is_an_engine_error_not_an_empty_patch():
    class NoCopy(WS):
        def clone(self):
            raise RuntimeError("workspace copy failed rc=1")
    r = run(run_base(REACT, TASK, NoCopy(), MockLLM(lambda m, s: act("ls")), 0, "mock", Budget(model_calls=6), forks=(2,)))
    assert r.episode.status == "engine_error" and "workspace copy failed" in r.episode.error

    class NoDiff(WS):
        def peek_diff(self):
            raise RuntimeError("snapshot diff failed (rc 128)")
    r = run(run_base(REACT, TASK, NoDiff(), MockLLM(lambda m, s: act("ls")), 0, "mock", Budget(model_calls=6)))
    assert r.episode.status == "engine_error" and "snapshot diff failed" in r.episode.error


def test_a_failed_branch_is_tried_again_on_a_fresh_copy_and_the_capture_stays_untouched():
    ws, budget = WS(), Budget(model_calls=6)
    base = run(run_base(REACT, TASK, ws, summarising(), 0, "mock", budget, forks=(2,)))
    cap = base.captures[2]
    state = {"n": 0}

    def flaky(messages, seed):
        if "replaced by your summary" in messages[-1]["content"]:
            state["n"] += 1
            if state["n"] == 1:
                raise OSError("server went away")
            return "SUMMARY"
        return act("EDIT pkg/a.py")
    runs = run(run_branch_retrying(REACT, TASK, cap, MockLLM(flaky), 0, "mock", budget, forks=(2,)))
    assert [r.episode.status for r in runs] == ["engine_error", "ok"] and cap.ws.edits == 2 and not cap.ws.closed
    assert runs[1].total["model_calls"] == 6 and runs[1].origin == 2
    always = run(run_branch_retrying(REACT, TASK, cap, MockLLM(lambda m, s: 1 / 0), 0, "mock", budget, forks=(2,)))
    assert [r.episode.status for r in always] == ["engine_error", "engine_error"]


def test_records_of_another_manifest_or_a_repeated_unit_stop_a_resume(tmp_path):
    import sys
    sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "scripts")))
    from o1_run import read_records
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps({"unit_id": "a", "status": "ok", "manifest": "m1"}) + "\n" +
                 json.dumps({"unit_id": "b", "status": "base_error", "manifest": "m1"}) + "\n" +
                 json.dumps({"unit_id": "c", "status": "branch_missing", "manifest": "m1"}) + "\n")
    assert read_records(f, "m1") == {"a", "c"}                 # a base error runs again
    with pytest.raises(SystemExit, match="another manifest"):
        read_records(f, "m2")
    f.write_text(json.dumps({"unit_id": "a", "status": "ok", "manifest": "m1"}) + "\n" * 2 +
                 json.dumps({"unit_id": "a", "status": "ok", "manifest": "m1"}) + "\n")
    with pytest.raises(SystemExit, match="stored twice"):
        read_records(f, "m1")
    f.write_text("garbage\n" + json.dumps({"unit_id": "a", "status": "ok", "manifest": "m1"}) + "\n")
    with pytest.raises(SystemExit, match="not a record"):
        read_records(f, "m1")


def test_a_cut_off_last_record_is_set_aside_before_anything_is_appended(tmp_path):
    import sys
    sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "scripts")))
    from o1_run import read_records, repair_tail
    f = tmp_path / "r.jsonl"
    good = json.dumps({"unit_id": "a", "status": "ok", "manifest": "m1"}) + "\n"
    f.write_text(good + '{"unit_id": "b", "sta')                # the job was killed in the middle of a write
    with pytest.raises(SystemExit, match="not a record"):
        read_records(f, "m1")
    inode = f.stat().st_ino
    assert repair_tail(f) and f.read_text() == good and f.stat().st_ino == inode      # cut back in place
    assert (tmp_path / "r.fragments").read_text() == '{"unit_id": "b", "sta\n'
    assert read_records(f, "m1") == {"a"} and not repair_tail(f)
    with open(f, "a") as g:                                      # the resumed job appends; a second resume reads both
        g.write(json.dumps({"unit_id": "b", "status": "ok", "manifest": "m1"}) + "\n")
    assert read_records(f, "m1") == {"a", "b"}


def test_the_lock_admits_one_writer_and_is_taken_over_only_from_a_job_that_is_gone(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "scripts")))
    import o1_run
    lock = tmp_path / "r.lock"
    o1_run.acquire(lock, "111", False)
    with pytest.raises(SystemExit, match="held by job 111"):
        o1_run.acquire(lock, "222", False)

    class R:
        def __init__(self, rc):
            self.returncode = rc
    monkeypatch.setattr(o1_run.subprocess, "run", lambda *a, **k: R(0))       # the scheduler still knows job 111
    with pytest.raises(SystemExit, match="still known"):
        o1_run.acquire(lock, "222", True)
    monkeypatch.setattr(o1_run.subprocess, "run", lambda *a, **k: R(1))       # job 111 is gone
    o1_run.acquire(lock, "222", True)
    assert lock.read_text() == "222"


def test_a_failed_attempt_keeps_its_estimate_usage():
    import sys
    sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "scripts")))
    from o1_run import slim
    kept = slim({"episode_id": "e", "status": "engine_error", "judges": {"50": {"prompt_tokens": 9, "cost_usd": 0.1}}, "events": [1]})
    assert kept["judges"]["50"]["prompt_tokens"] == 9 and "events" not in kept


def test_copy_of_a_directory_workspace_rewrites_its_paths(tmp_path):
    from harness_graph.swe.container import Workspace
    import harness_graph.swe.container as C
    ws = Workspace.__new__(Workspace)
    ws.sif, ws.cmd_timeout, ws.init_sha, ws.tests_visible = "x.sif", 180, "abc", True
    ws.root = str(tmp_path / "ep" / "hg_a")
    (tmp_path / "ep" / "hg_a" / "testbed").mkdir(parents=True)
    (tmp_path / "ep" / "hg_a" / "testbed" / "scratch.py").write_text("x = 1\n")
    ws.flags = ["--workdir", ws.root + "/wd", "--bind", f"{ws.root}/testbed:/testbed"]
    old, C.LOCAL = C.LOCAL, str(tmp_path)
    try:
        new = clone_workspace(ws)
    finally:
        C.LOCAL = old
    assert new.root != ws.root and (tmp_path / "ep" / new.name / "testbed" / "scratch.py").read_text() == "x = 1\n"
    assert new.flags == ["--workdir", new.root + "/wd", "--bind", f"{new.root}/testbed:/testbed"]
    assert new.init_sha == "abc" and new.tests_visible


@pytest.mark.skipif(not os.environ.get("HG_TEST_TASKS"), reason="set HG_TEST_TASKS to a SWE-smith task file")
def test_copy_of_a_real_workspace_carries_edits_scratch_files_and_links_and_is_isolated():
    from harness_graph.swe.container import Workspace, ensure_sif
    task = json.loads(open(os.environ["HG_TEST_TASKS"]).readline())
    ws = Workspace(ensure_sif(task["image_name"]), tag="test")
    new = None
    try:
        ws.setup(task, True)
        src = ws.execute("git ls-files '*.py' | head -n 1")["output"].strip()
        ws.execute(f"echo '# edit one' >> {src}; echo scratch > /testbed/_scratch.txt; echo tmp > /tmp/_t.txt; "
                   f"ln -s /testbed/_scratch.txt /testbed/_link")
        before = ws.peek_diff()
        tmp_seen = ws.execute("cat /tmp/_t.txt 2>/dev/null || echo gone")["output"].strip()
        new = clone_workspace(ws)
        ws.execute(f"echo '# edit two' >> {src}; echo changed > /testbed/_scratch.txt; rm -f /tmp/_t.txt")
        assert new.peek_diff() == before != ws.peek_diff()
        assert new.execute("cat /testbed/_link")["output"].strip() == "scratch"       # the link resolves inside the copy
        assert new.execute("cat /tmp/_t.txt 2>/dev/null || echo gone")["output"].strip() == tmp_seen
        new.execute(f"echo '# branch edit' >> {src}")
        assert "# branch edit" not in ws.peek_diff() and "# edit two" not in new.peek_diff()
        assert new.execute("git status --porcelain | wc -l")["returncode"] == 0
    finally:
        ws.close()
        if new is not None:
            new.close()
