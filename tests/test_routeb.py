"""Route B: the four subgraphs on a fake workspace with a scripted model, the selector, and the eight features."""
import asyncio

from harness_graph import MockLLM
from harness_graph import prompts as P
from harness_graph.routeb import B_MAX, FEATURES, HALF, T_C, features, run_unit, select

from test_executor import CHECKED, TASK, act
from test_online import WS


class RWS(WS):
    restore_fails = False

    def execute(self, command, timeout=None):
        if command.startswith("git -c core.fileMode=false diff --quiet"):
            self.commands.append(command)
            return {"output": f"D={int(self.changed)}\nU=0\n", "returncode": 0, "timed_out": False, "secs": 0.0}
        return super().execute(command, timeout)

    def restore(self):
        if self.restore_fails:                  # e.g. an index lock: the edits (possibly committed) stay
            return {"output": "fatal: Unable to create index.lock", "returncode": 128, "timed_out": False}
        super().restore()
        self.edits = 0
        return {"output": "", "returncode": 0, "timed_out": False}


class StuckWS(RWS):
    """restore reports success but the tree still differs from the initial commit."""

    def restore(self):
        return {"output": "", "returncode": 0, "timed_out": False}


def unit(reply, ws=None, failures=("t::a",)):
    ws = ws or RWS(failures=failures)
    llm, llm_a = MockLLM(reply), MockLLM(reply)
    graded = []

    async def grade(diff):
        graded.append(diff)
        return {"resolved": "+fix 30\n" in diff}

    async def base():
        return set()
    rec = asyncio.run(run_unit(CHECKED, dict(TASK, FAIL_TO_PASS=["t::a", "t::b"], PASS_TO_PASS=["t::c", "t::d"]),
                               ws, llm, llm_a, llm, 0, "mock", base, grade))
    return rec, ws, llm, llm_a


def test_a_run_that_ends_by_call_20_is_not_routed():
    it = iter([act("EDIT a"), act(P.DONE_COMMAND)])
    rec, ws, llm, _ = unit(lambda m, s: next(it, act(P.DONE_COMMAND)), failures=())
    assert rec["status"] == "ok" and not rec["routed"] and "reset" not in rec and rec["base"]["exit_reason"] == "end"


def test_all_subgraphs_are_observed_from_the_same_state_at_call_20():
    rec, ws, llm, llm_a = unit(lambda m, s: act("EDIT pkg/a.py"))
    base = rec["base"]
    assert rec["status"] == "ok" and rec["routed"] and base["total"]["model_calls"] == B_MAX
    assert sorted(map(int, base["snaps"])) == list(range(T_C, B_MAX))            # every uniform cap from 20 on
    assert base["snaps"]["20"]["diff"].endswith("+fix 20\n") and base["snaps"]["30"]["resolved"] and not base["resolved"]
    # RESET_WITH_DIGEST: edits kept, conversation cleared, digest made by a program
    reset = rec["reset"]
    assert reset["status"] == "ok" and reset["total"]["model_calls"] == B_MAX and reset["path"][0] == "reset_digest"
    assert reset["node_logs"][0]["model_calls"] == 0 and reset["diff"].endswith(f"+fix {B_MAX}\n")
    first = [c for c in llm.calls if len(c) == 2 and "produced by a program" in c[1]["content"]][0]
    assert "git status --short" in first[1]["content"] and "git diff --stat" in first[1]["content"]
    # FORK_JOIN: 17 + 17 calls; A keeps edits and the last turns at temperature 0.4, B starts from the restored repository
    fork = rec["fork"]
    a, b = fork["runs"]["A"], fork["runs"]["B"]
    assert fork["status"] == "ok" and a["total"]["model_calls"] == b["total"]["model_calls"] == T_C + HALF
    assert fork["total"]["model_calls"] == T_C + 2 * HALF == B_MAX
    assert a["diff"].endswith(f"+fix {T_C + HALF}\n") and b["diff"].endswith(f"+fix {HALF}\n")
    assert len(llm_a.calls) == HALF and "Refine the patch" in llm_a.calls[0][-1]["content"] and len(llm_a.calls[0]) == 2 + 10
    b_first = [c for c in llm.calls if "different root-cause hypothesis" in c[-1]["content"]][0]
    assert len(b_first) == 2 and "pkg/a.py" in b_first[1]["content"]
    assert fork["scores"]["A"]["changed_lines"] == fork["scores"]["B"]["changed_lines"] == 1
    assert fork["selected"] == "A" and fork["resolved"] == a["resolved"]         # full tie: A
    assert ws.edits == B_MAX and not ws.closed                                    # the base workspace is the caller's


def test_the_selector_prefers_pass_all_then_ratio_then_fewer_lines():
    s = lambda p, r, n: {"pass_all": p, "ratio": r, "changed_lines": n}
    assert select(s(False, 0.9, 5), s(True, 1.0, 50)) == "B"
    assert select(s(False, 0.5, 5), s(False, 0.75, 50)) == "B"
    assert select(s(False, 0.5, 50), s(False, 0.5, 5)) == "B"
    assert select(s(False, 0.5, 5), s(False, 0.5, 5)) == "A"
    assert select(s(True, 1.0, 9), s(False, -1.0, 0)) == "A"                      # an empty diff never wins


def test_features_use_nothing_after_call_20():
    ev = [{"role": "command", "node": "solve", "content": "python -m pytest tests -q"},
          {"role": "observation", "node": "solve", "content": "2 failed, 2 passed in 0.1s", "rc": 1},
          {"role": "command", "node": "solve", "content": "cat a.py"},
          {"role": "observation", "node": "solve", "content": "x", "rc": 0},
          {"role": "command", "node": "solve", "content": "python r.py"},
          {"role": "observation", "node": "solve", "content": "Traceback\nValueError: bad 12", "rc": 1},
          {"role": "command", "node": "solve", "content": "python r.py"},
          {"role": "observation", "node": "solve", "content": "Traceback\nValueError: bad 99", "rc": 1},
          {"role": "harness", "node": "check", "content": "The check failed.\n1 test(s) of the project's suite fail, for example"},
          # everything below happened after call 20
          {"role": "command", "node": "solve", "content": "python -m pytest tests -q"},
          {"role": "observation", "node": "solve", "content": "4 passed in 0.1s", "rc": 0}]
    diff = "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n-old\n+new\n+more\n"
    base = {"events": ev, "snaps": {"20": {"diff": diff, "events_n": 9, "added": 2, "removed": 1, "prompt_tokens": 900,
                                           "completion_tokens": 100}}}
    f = features(base, n_tests=4)
    assert list(f) == FEATURES
    assert f == {"has_edited_code": 1, "diff_lines_total": 3, "test_runs_cnt": 2, "last_test_pass_ratio": 0.75,
                 "test_progress_delta": 0.25, "repeat_action_ratio": 0.25, "same_error_streak": 2, "tokens_used_at_tc": 1000}
    base["snaps"]["20"].update(diff="", added=0, removed=0, events_n=0)
    assert features(base, 4) == {"has_edited_code": 0, "diff_lines_total": 0, "test_runs_cnt": 0, "last_test_pass_ratio": -1.0,
                                 "test_progress_delta": 0.0, "repeat_action_ratio": 0.0, "same_error_streak": 0,
                                 "tokens_used_at_tc": 1000}


def test_branch_b_is_an_engine_error_unless_the_repository_is_back_at_the_initial_commit():
    ws = RWS(failures=("t::a",))
    ws.restore_fails = True
    rec, _, _, _ = unit(lambda m, s: act("EDIT pkg/a.py"), ws=ws)
    assert rec["status"] == "branch_missing" and "restoring the repository failed" in rec["fork"]["error"]
    assert rec["attempts"]["fork"] == 2 and rec["reset"]["status"] == "ok" and "B" not in rec["fork"]["runs"]
    rec, _, _, _ = unit(lambda m, s: act("EDIT pkg/a.py"), ws=StuckWS(failures=("t::a",)))
    assert rec["status"] == "branch_missing" and "not in its initial state" in rec["fork"]["error"]
