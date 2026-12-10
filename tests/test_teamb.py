"""Study B engine: the terminal capture and the second stage, the orchestrator with workers, and one ledger for all of them."""
import asyncio
from pathlib import Path

from harness_graph import MockLLM, load_battery
from harness_graph import prompts as P
from harness_graph import teamb as B
from harness_graph.check import suite_reply
from harness_graph.executor import Budget

ROOT = Path(__file__).resolve().parents[1]
G = load_battery(ROOT / "graphs_sb")[0]
TASK = {"instance_id": "repo__x.1", "problem_statement": "a() returns the wrong value"}
BUG = "tests/test_a.py::test_a"


class WS:
    """`EDIT` changes the tree without fixing the bug, `FIX` fixes it; the visible test fails until then."""
    init_sha = "abc123"

    def __init__(self, changed=False, fixed=False, conflict=False):
        self.changed, self.fixed, self.conflict = changed, fixed, conflict
        self.restored, self.commands, self.clones, self.closed, self.applied = 0, [], [], False, []

    def execute(self, command, timeout=None):
        self.commands.append(command)
        if command.startswith("git diff --name-only"):
            out = "pkg/a.py\n" if self.changed else ""
        elif "py_compile" in command or command.startswith("[ -f /tmp/repro.py ]"):
            out = ""
        elif "pytest" in command and "-rfE" in command:
            out = suite_reply([] if self.fixed else [BUG])
        elif command.startswith("FIX"):
            self.changed = self.fixed = True
            out = "fixed"
        elif command.startswith("EDIT"):
            self.changed, out = True, "edited"
        else:
            out = "pkg/a.py\npkg/b.py" if "ls-files" in command else "ok"
        return {"output": out, "returncode": 0, "timed_out": False, "secs": 0.0}

    def diff(self):
        return ("diff --git a/pkg/a.py b/pkg/a.py\n" + ("+fix\n" if self.fixed else "+edit\n")) if self.changed else ""

    def apply_patch(self, patch):
        self.applied.append(patch)
        if self.conflict and len(self.applied) > 1:
            return {"ok": False, "output": "error: patch failed"}
        self.changed, self.fixed = True, self.fixed or "+fix" in patch
        return {"ok": True, "output": ""}

    def restore(self):
        self.changed = self.fixed = False
        self.restored += 1

    def clone(self):
        self.clones.append(WS(self.changed, self.fixed))
        return self.clones[-1]

    def close(self):
        self.closed = True


def act(cmd):
    return f"THOUGHT: ok\n\n```{P.FENCE}\n{cmd}\n```"


DONE = act(P.DONE_COMMAND)


async def base():
    return set()


async def grade(diff):
    return {"resolved": "+fix" in diff}


def script(*replies):
    it = iter(replies)
    return MockLLM(lambda m, s: next(it, DONE))


def run(coro):
    return asyncio.run(coro)


def first_stage(ws):
    return run(B.single(G, TASK, ws, script(act("EDIT pkg/a.py")), 0, "small", Budget(model_calls=50), base, grade, "B1"))


def test_single_run_keeps_its_end_state_and_the_common_check_decides_who_goes_on():
    ws = WS()
    r = first_stage(ws)
    ep, t = r.episode, r.terminal
    assert ep.status == "ok" and ep.path == ["solve", "check", "solve", "check", "solve", "check"] and ep.exit_reason == "visit_cap"
    assert not ep.resolved and not t.check_ok and t.check_reason == "new_test_failures:1" and BUG in t.feedback
    assert t.messages[-1]["content"].startswith("An automatic check of your work failed") and t.calls == ep.model_calls == 4
    assert r.to_dict()["terminal_check"] == {"ok": False, "reason": "new_test_failures:1"} and r.to_dict()["arm"] == "B1"
    good = run(B.single(G, TASK, WS(), script(act("FIX pkg/a.py")), 0, "strong", Budget(), base, grade, "B7"))
    assert good.episode.resolved and good.terminal.check_ok and good.episode.exit_reason == "end"


def test_second_stage_continues_the_same_conversation_on_a_copy_with_a_fresh_call_cap():
    ws = WS()
    t = first_stage(ws).terminal
    seen = []

    def strong(messages, seed):
        seen.append([dict(m) for m in messages])
        return act("FIX pkg/a.py") if len(seen) == 1 else DONE
    copy_ = ws.clone()
    r = run(B.second(G, TASK, copy_, t, MockLLM(strong), 0, "strong", Budget(model_calls=50), base, grade, "B5", restore=False))
    ep = r.episode
    assert ep.status == "ok" and ep.resolved and ep.path == ["handoff", "solve", "check"] and ep.model_calls == 2
    first = seen[0]
    assert first[: len(t.messages) - 1] == t.messages[:-1]                      # the whole first-stage conversation is there
    assert B.KEPT in first[-1]["content"] and BUG in first[-1]["content"] and "50 more responses" in first[-1]["content"]
    assert "Solve the task now" not in first[-1]["content"].split("An automatic check")[-1]      # it is not told to start over
    assert copy_.restored == 0 and not ws.fixed and r.extra["second_stage"]["first_stage_calls"] == 4
    assert r.extra["terminal_check"]["ok"]


def test_second_stage_with_restore_differs_only_in_the_repository_and_one_sentence():
    ws = WS()
    t = first_stage(ws).terminal
    seen = []
    copy_ = ws.clone()
    llm = MockLLM(lambda m, s: (seen.append(m[-1]["content"]), DONE)[1])
    r = run(B.second(G, TASK, copy_, t, llm, 0, "strong", Budget(model_calls=6), base, grade, "B6", restore=True))
    assert copy_.restored == 1 and B.RESTORED in seen[0] and B.KEPT not in seen[0] and r.episode.status == "ok"
    assert not r.episode.resolved and r.episode.diff == "" and r.extra["terminal_check"]["reason"] == "empty_diff"
    passed = run(B.single(G, TASK, WS(), script(act("FIX pkg/a.py")), 0, "small", Budget(), base, grade, "B1")).terminal
    bad = run(B.second(G, TASK, WS(), passed, script(), 0, "small", Budget(), base, grade, "B4", restore=False))
    assert bad.episode.status == "engine_error" and "terminal check failed" in bad.episode.error


def team_llm(orchestrator, worker, integrator=lambda n: DONE, log=None):
    n = {"w": {}, "i": 0}

    def fn(messages, seed):
        if messages[0]["content"] == B.ORCH_SYSTEM:
            if log is not None:
                log.append(messages[-1]["content"])
            return orchestrator
        text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        if "You are engineer" in text:
            who = int(text.split("You are engineer ")[1][0])
            n["w"][who] = n["w"].get(who, 0) + 1
            return worker(who, n["w"][who])
        n["i"] += 1
        return integrator(n["i"])
    return MockLLM(fn)


def test_team_splits_by_file_merges_the_patches_and_ends_when_the_merged_check_passes():
    ws, seen = WS(), []
    llm = team_llm("SUBGOAL pkg/a.py: return the right value\nSUBGOAL `pkg/b.py`: update the caller\n",
                   lambda who, k: (act("FIX pkg/a.py") if who == 1 else act("EDIT pkg/b.py")) if k == 1 else DONE, log=seen)
    r = run(B.team(G, TASK, ws, llm, llm, 0, "small", "small", base, grade, "B2"))
    ep, info = r.episode, r.extra["team"]
    assert ep.status == "ok", ep.error
    assert ep.path == ["orchestrate", "worker1", "worker2", "merge_check"] and ep.exit_reason == "end" and ep.resolved
    assert BUG in seen[0] and "pkg/a.py" in seen[0] and "a() returns the wrong value" in seen[0]
    assert info["workers"] == 2 and info["calls_per_worker"] == 15 and [w["applied"] for w in info["worker_runs"]] == [True, True]
    assert info["calls_by_role"] == {"orchestrator": 1, "w1": 2, "w2": 2, "integrator": 0} and ep.model_calls == 5
    assert len(ws.clones) == 2 and all(c.closed for c in ws.clones) and len(ws.applied) == 2
    assert info["subgoals"][1] == {"file": "pkg/b.py", "goal": "update the caller"} and not info["orchestrator_unparsed"]
    assert {e["conversation"] for e in ep.events} == {"orchestrator", "w1", "w2"}


def test_integrator_repairs_a_failed_merge_within_what_is_left_of_the_call_cap():
    ws = WS(conflict=True)
    llm = team_llm("SUBGOAL pkg/a.py: one\nSUBGOAL pkg/b.py: two\nSUBGOAL pkg/c.py: three\nSUBGOAL pkg/d.py: four",
                   lambda who, k: act("EDIT x"), lambda k: act("FIX pkg/a.py") if k == 1 else DONE)
    r = run(B.team(G, TASK, ws, llm, llm, 0, "small", "strong", base, grade, "B3"))
    ep, info = r.episode, r.extra["team"]
    assert ep.status == "ok", ep.error
    assert info["workers"] == 3 and info["calls_per_worker"] == 10 and [w["calls"] for w in info["worker_runs"]] == [10, 10, 10]
    assert [w["applied"] for w in info["worker_runs"]] == [True, False, False] and info["merge_check"] == "new_test_failures:1"
    assert info["integrator_calls_allowed"] == 19 and info["integrator_calls"] == 2 and ep.model_calls == 33
    assert ep.path == ["orchestrate", "worker1", "worker2", "worker3", "merge_check", "integrate", "solve", "check"] and ep.resolved
    said = [e["content"] for e in ep.events if e.get("conversation") == "integrator" and e["role"] == "harness"][0]
    assert "could not be merged" in said and "part 3, pkg/c.py: three" in said and "You have 19 responses" in said
    assert r.extra["models"] == {"agent": "small", "orchestrator": "strong"}


def test_an_orchestrator_reply_without_subgoals_falls_back_to_one_worker_and_is_recorded():
    ws = WS()
    llm = team_llm("I think the bug is in a().", lambda who, k: act("FIX pkg/a.py") if k == 1 else DONE)
    r = run(B.team(G, TASK, ws, llm, llm, 0, "small", "small", base, grade, "B2"))
    info = r.extra["team"]
    assert r.episode.status == "ok" and info["orchestrator_unparsed"] and info["workers"] == 1 and info["calls_per_worker"] == 30
    assert r.episode.resolved and B.parse_subgoals("SUBGOAL a.py: x\nSUBGOAL a.py: again\nsubgoal b.py: no") == [{"file": "a.py", "goal": "x"}]


def test_a_failed_worker_does_not_take_the_other_workers_usage_out_of_the_ledger():
    ws = WS()

    def worker(who, k):
        if who == 2:
            raise OSError("container runtime died")
        return act("EDIT x") if k == 1 else DONE
    llm = team_llm("SUBGOAL pkg/a.py: one\nSUBGOAL pkg/b.py: two", worker)
    r = run(B.team(G, TASK, ws, llm, llm, 0, "small", "small", base, grade, "B2"))
    ep = r.episode
    assert ep.status == "engine_error" and "container runtime died" in ep.error
    assert ep.path == ["orchestrate", "worker1", "worker2"] and [l["model_calls"] for l in ep.node_logs] == [1, 2, 0]
    assert ep.model_calls == 3 and all(c.closed for c in ws.clones)
