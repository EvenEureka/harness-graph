"""AppWorld adapter: the three graphs walk as specified, caps stop a run, and nothing from the grader reaches a node."""
import asyncio
from pathlib import Path

from harness_graph import MockLLM, load_battery
from harness_graph.appworld import runner as R

ROOT = Path(__file__).resolve().parents[1]
G = {g.name: g for g in load_battery(ROOT / "graphs_aw")}
INFO = {"instruction": "Like the song.", "supervisor": {"first_name": "A", "last_name": "B", "email": "a@b.c", "phone_number": "1"},
        "datetime": "2023-05-18 12:00:00", "apps": [{"name": "spotify", "description": "music"}],
        "apis": {"spotify": [{"name": "like_song", "description": "Like a song."}], "supervisor": [{"name": "complete_task", "description": "Finish."}]}}


class FakeWorld:
    """Code that contains ``complete_task`` completes the task; code that contains ``boom`` fails."""

    def __init__(self, task_id, experiment):
        self.codes, self.closed, self.killed, self.done = [], False, False, False

    def call(self, op, **kw):
        return INFO if op == "info" else {"docs": {n: f"doc of {n}" for n in kw["apis"]}}

    def execute(self, code):
        self.codes.append(code)
        self.done = self.done or ("complete_task" in code and "boom" not in code)
        return {"output": "Execution failed. Traceback:\nboom" if "boom" in code else "ok\n", "task_completed": self.done}

    def close(self):
        self.closed = True

    def kill(self):
        self.killed = True


def block(code):
    return f"thought\n```python\n{code}\n```"


def go(graph, replies, budget=None):
    worlds = []
    it = iter(replies)
    llm = MockLLM(lambda messages, seed: next(it))

    def make(task_id, experiment):
        worlds.append(FakeWorld(task_id, experiment))
        return worlds[-1]
    ep = asyncio.run(R.run_episode(G[graph], "t_1", 0, llm, "mock", budget or R.AWBudget(), make, lambda t, e: {"success": True, "num_tests": 2, "pass_count": 2}))
    return ep, worlds[0], llm


def test_incremental_graph_asks_for_documentation_then_steps_until_the_task_is_declared_complete():
    ep, w, llm = go("aw-g0-incremental", ["spotify.like_song\nnot.an_api", block("x = 1"), block("apis.supervisor.complete_task()")])
    assert ep.status == "ok" and ep.path == ["docs", "execute"] and ep.exit_reason == "end" and ep.resolved and ep.task_completed
    assert ep.model_calls == 3 and ep.executions == 2 and w.closed
    said = "\n".join(m["content"] for m in llm.calls[-1])
    assert "doc of spotify.like_song" in said and "not.an_api" not in said.split("Documentation of the APIs")[1]
    assert "spotify.like_song: Like a song." in llm.calls[0][1]["content"]


def test_plan_graph_adds_one_charged_planning_call():
    ep, w, llm = go("aw-g1-plan-execute", ["", "plan: like it", block("apis.supervisor.complete_task()")])
    assert ep.path == ["docs", "plan", "execute"] and ep.model_calls == 3 and "(none requested)" in llm.calls[1][-1]["content"]


def test_program_graph_runs_one_program_and_rewrites_only_after_an_execution_error():
    ep, w, _ = go("aw-g2-program-rewrite", ["", block("apis.supervisor.complete_task()")])
    assert ep.path == ["docs", "write", "run"] and ep.exit_reason == "end" and w.codes == ["apis.supervisor.complete_task()"]
    ep, w, llm = go("aw-g2-program-rewrite", ["", block("boom"), block("apis.supervisor.complete_task()")])
    assert ep.path == ["docs", "write", "run", "rewrite", "run"] and ep.task_completed
    assert "Execution failed" in llm.calls[-1][-1]["content"] and "remain in the apps" in llm.calls[-1][-1]["content"]
    ep, w, _ = go("aw-g2-program-rewrite", ["", block("pass")])                       # ran to the end without completing: submitted as it is
    assert ep.exit_reason == "end" and not ep.task_completed and w.closed
    ep, w, _ = go("aw-g2-program-rewrite", [""] + [block("boom")] * 7)                # five rewrites, then the world is graded as it stands
    assert ep.exit_reason == "visit_cap" and ep.path.count("rewrite") == 5 and ep.path.count("run") == 6 and w.closed


def test_caps_stop_the_run_and_the_world_is_still_graded():
    ep, w, _ = go("aw-g0-incremental", [""] + [block("x = 1")] * 60, R.AWBudget(model_calls=5))
    assert ep.exit_reason == "model_call_budget" and ep.model_calls == 5 and w.closed and ep.grade["num_tests"] == 2
    ep, w, _ = go("aw-g0-incremental", ["", "no code", "still none", "none"])
    assert ep.exit_reason == "format_errors"
    b = R.AWBudget(total_tokens=0)
    ep, w, _ = go("aw-g0-incremental", [""], b)
    assert ep.exit_reason == "token_budget" and ep.model_calls == 0 and w.closed


def test_a_call_whose_prompt_and_largest_completion_do_not_fit_under_the_token_cap_is_not_sent():
    from harness_graph.llm import token_bound
    first = token_bound([{"content": R.SYSTEM}, {"content": R.TASK.format(**INFO["supervisor"], datetime=INFO["datetime"], instruction=INFO["instruction"],
                                                                         apps="spotify: music", apis="spotify.like_song: Like a song.\nsupervisor.complete_task: Finish.")
                                               + "\n\n" + R.DOCS}])
    reserve = 600 + 4096                                           # the docs call may return 600 tokens plus the reasoning headroom
    ep, w, _ = go("aw-g0-incremental", ["", block("x")], R.AWBudget(total_tokens=first + reserve - 1))
    assert ep.exit_reason == "token_budget" and ep.model_calls == 0          # one token short: the first call is declined
    ep, w, _ = go("aw-g0-incremental", ["", block("apis.supervisor.complete_task()")], R.AWBudget(total_tokens=first + reserve))
    assert ep.model_calls >= 1
    # nothing has been used yet, but the next prompt is large: the cap holds before the call, not after it
    big = "print('" + "x" * 30000 + "')"
    ep, w, llm = go("aw-g0-incremental", ["", block(big), block("apis.supervisor.complete_task()")], R.AWBudget(total_tokens=20000))
    assert ep.exit_reason == "token_budget" and ep.model_calls == 2 and not ep.task_completed and w.closed and ep.grade


def test_the_prompt_bound_does_not_undercount_text_that_needs_more_tokens_than_characters_over_2_5():
    from harness_graph.llm import token_bound
    text = "\u6c49\u5b57" * 500                          # 1,000 CJK characters: at least one token each
    assert token_bound([{"content": text}]) >= 1000 > len(text) / 2.5
    code = "{}[]();:,." * 100                              # punctuation-dense code: about one token per character
    assert token_bound([{"content": code}]) >= len(code) > len(code) / 2.5

    nbytes = lambda text: len(text.encode("utf-8"))

    from harness_graph.llm import FRAME_TOKENS
    count = lambda messages: sum(nbytes(m["content"]) + FRAME_TOKENS for m in messages)

    class Counting(MockLLM):       # the worst a byte-level vocabulary can do: one token per byte, and the full frame per message
        async def chat(self, messages, **kw):
            from harness_graph.llm import Completion
            self.calls.append([dict(m) for m in messages])
            text = next(self.it)                           # completion usage: the generated text only, no reasoning, no frame
            return Completion(text, prompt_tokens=count(messages), completion_tokens=nbytes(text), reasoning_tokens=0)
    llm = Counting(lambda m, s: "")
    llm.it = iter(["", block("x = 1"), block("apis.supervisor.complete_task()")])
    seen = []
    orig = R.Ctx.next_prompt_bound

    def spy(self):
        seen.append((orig(self), self))
        return seen[-1][0]
    R.Ctx.next_prompt_bound = spy
    try:
        ep = asyncio.run(R.run_episode(G["aw-g0-incremental"], "t_1", 0, llm, "mock", R.AWBudget(total_tokens=10 ** 9), FakeWorld, lambda t, e: {"success": True}))
    finally:
        R.Ctx.next_prompt_bound = orig
    assert ep.model_calls == 3
    # after the first call the bound starts from what the provider counted, so it is never below the next prompt's count
    used = [count(call) for call in llm.calls]
    assert len(seen) == 3 and all(bound >= actual for (bound, _), actual in zip(seen, used))
    assert seen[1][0] - used[1] < FRAME_TOKENS and seen[2][0] >= used[2]      # without the reply's frame the bound would fall short
    assert all(bound >= len(text) > len(text) / 2.5 for bound, text in [(token_bound([{"content": t}]), t) for t in (text, code)])


def test_a_spend_interruption_is_recorded_as_such_with_the_usage_so_far():
    from harness_graph.llm import Completion, SpendCapReached

    class Capped(MockLLM):
        async def chat(self, messages, **kw):
            if len(self.calls) >= 2:
                raise SpendCapReached("cap")
            self.calls.append(messages)
            return Completion(block("x = 1") if len(self.calls) > 1 else "", prompt_tokens=100, completion_tokens=10, cost_usd=0.01)
    worlds = []

    def make(t, e):
        worlds.append(FakeWorld(t, e))
        return worlds[-1]
    ep = asyncio.run(R.run_episode(G["aw-g0-incremental"], "t_1", 0, Capped(lambda m, s: ""), "mock", R.AWBudget(), make, lambda t, e: {"success": True}))
    assert ep.status == "spend_interrupted" and not ep.resolved and not ep.grade
    assert ep.model_calls == 2 and ep.cost_usd == 0.02 and len(ep.events) >= 4 and worlds[0].killed


def test_code_that_names_a_route_around_the_guard_is_counted_and_an_engine_failure_is_not_a_task_failure():
    ep, _, _ = go("aw-g0-incremental", ["", block("getattr(__builtins__, 'open')"), block("apis.supervisor.complete_task()")])
    assert ep.guard_bypass_patterns == 1

    def broken(task_id, experiment):
        raise RuntimeError("world did not start")
    ep = asyncio.run(R.run_episode(G["aw-g0-incremental"], "t_1", 0, MockLLM(lambda m, s: ""), "mock", R.AWBudget(), broken, lambda t, e: {}))
    assert ep.status == "engine_error" and not ep.resolved


def test_no_prompt_mentions_the_grader_or_its_tests():
    for text in (R.SYSTEM, R.TASK, R.DOCS, R.STEP, R.PLAN, R.WRITE, R.REWRITE, R.FORMAT_ERROR):
        assert not any(w in text.lower() for w in ("evaluat", "grader", "ground truth", "test case", "unit test"))


def _premise(tmp_path, solved, drop=0, extra=None, edit=None):
    """``solved[task][graph]`` = number of the three runs that solve it."""
    import json
    import subprocess
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import aw_premise as P
    rows = []
    for t, per in solved.items():
        for g, k in zip(P.GRAPHS.values(), per):
            for r in range(3):
                rows.append({"episode_id": f"{t}/{g}/{r}", "task_id": t, "graph": g, "run": r, "model": "gpt-6-luna", "status": "ok",
                             "budget": {"model_calls": 50, "total_tokens": 200000}, "grade": {"success": r < k}, "resolved": r < k,
                             "model_calls": 5, "prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.001, "exit_reason": "end",
                             "task_completed": True, "guard_bypass_patterns": 0})
    import hashlib
    (tmp_path / "tasks.txt").write_text("".join(t + "\n" for t in solved))
    man = {"tasks_file_sha256": hashlib.sha256((tmp_path / "tasks.txt").read_bytes()).hexdigest(), "model": "gpt-6-luna",
           "caps": {"model_calls": 50, "total_tokens": 200000}}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    mid = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()[:16]
    for r in rows:
        r["manifest"] = mid
    rows = rows[: len(rows) - drop] + (extra or [])
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (edit(rows) if edit else rows)))
    subprocess.run([sys.executable, str(ROOT / "scripts/aw_premise.py"), "--runs", str(tmp_path / "runs.jsonl"), "--tasks", str(tmp_path / "tasks.txt"),
                    "--manifest", str(tmp_path / "manifest.json"), "--out", str(tmp_path / "out.json")], check=True, capture_output=True)
    return json.loads((tmp_path / "out.json").read_text())


def test_coverage_statistic_and_readings(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import aw_premise as P
    v = P.task_values({"incremental": 1, "plan_then_execute": 0, "program_then_rewrite": 3})
    assert v["diverse"] == 1.0 and v["repeat_incremental"] == 1.0 and v["repeat_plan_then_execute"] == 0.0
    v = P.task_values({"incremental": 1, "plan_then_execute": 1, "program_then_rewrite": 0})
    assert abs(v["diverse"] - (1 - (2 / 3) * (2 / 3))) < 1e-9          # 15 of the 27 combinations contain a solving run
    # every graph alone covers a different third of the scenarios: diversity adds much over repeats of any one graph
    comp = {f"s{i}_{j}": [(3, 0, 0), (0, 3, 0), (0, 0, 3)][i % 3] for i in range(30) for j in (1, 2, 3)}
    out = _premise(tmp_path, comp)
    assert out["verdict"] == "complete" and out["reading"] == "GO" and out["diverse_coverage"] == 1.0
    assert abs(out["contrasts"]["diverse_minus_repeat_incremental"]["mean"] - 2 / 3) < 1e-9
    # the graphs solve the same tasks: nothing beyond repeats
    same = {f"s{i}_{j}": (3, 3, 3) if i % 2 else (0, 0, 0) for i in range(30) for j in (1, 2, 3)}
    out = _premise(tmp_path, same)
    assert out["reading"] == "NO-GO" and out["contrasts"]["diverse_minus_repeat_incremental"]["mean"] == 0.0
    assert out["disagreement"] == {"two_runs_of_one_graph": 0.0, "runs_of_two_graphs": 0.0}
    assert _premise(tmp_path, same, drop=1)["verdict"] == "incomplete"


def test_the_read_out_refuses_mixed_manifests_contradictory_grades_and_keeps_unscored_attempts_out(tmp_path):
    same = {f"s{i}_{j}": (3, 3, 3) if i % 2 else (0, 0, 0) for i in range(30) for j in (1, 2, 3)}
    err = {"episode_id": "x", "task_id": "s0_1", "graph": "aw-g0-incremental", "run": 0, "model": "gpt-6-luna", "status": "engine_error", "cost_usd": 0.0}

    def stamp(rows):                                   # the unscored attempt carries the same manifest as the rest
        rows[-1]["manifest"] = rows[0]["manifest"]
        return rows
    out = _premise(tmp_path, same, extra=[dict(err)], edit=stamp)
    assert out["verdict"] == "complete" and out["attempts_by_status"]["engine_error"] == 1

    def other(rows):
        rows[3]["manifest"] = "another"
        return rows
    assert _premise(tmp_path, same, edit=other)["verdict"] == "incomplete"

    def lie(rows):
        rows[3]["resolved"] = not rows[3]["grade"]["success"]
        return rows
    out = _premise(tmp_path, same, edit=lie)
    assert out["verdict"] == "incomplete" and "disagree" in out["stored_record_problems"][0]
    broken = {k: v for k, v in same.items() if k != "s0_3"}                   # a scenario with two variants
    assert _premise(tmp_path, broken)["verdict"] == "incomplete"


def test_a_cut_off_start_blocks_resume_until_its_unrecorded_spending_is_booked(tmp_path):
    import json
    import subprocess
    import sys
    out = tmp_path / "runs.jsonl"
    (tmp_path / "tasks.txt").write_text("t_1\n")
    (tmp_path / "runs.jsonl.session.json").write_text(json.dumps({"state": "open", "job": "1"}))
    src = (ROOT / "scripts" / "aw_run.py").read_text()
    assert src.index("session.exists()") < src.index("OpenAIChat(a.model")            # checked before any client exists
    assert "--reconcile-usd" in src and '"status": "reconciliation"' in src
    sys.path.insert(0, str(ROOT / "scripts"))
    import aw_premise as P                                                             # a booking is not a run and not a problem
    same = {f"s{i}_{j}": (3, 3, 3) for i in range(30) for j in (1, 2, 3)}

    def book(rows):
        rows.append({"episode_id": "reconciliation/1", "status": "reconciliation", "cost_usd": 5.0, "manifest": rows[0]["manifest"]})
        return rows
    res = _premise(tmp_path, same, edit=book)
    assert res["verdict"] == "complete" and res["attempts_by_status"]["reconciliation"] == 1


def test_extension_read_out_uses_the_wider_family_flags_ceiling_and_describes_a_subset_without_a_verdict(tmp_path):
    import json
    import subprocess
    import sys
    comp = {f"s{i}_{j}": [(3, 0, 0), (0, 3, 0), (0, 0, 3)][i % 3] for i in range(30) for j in (1, 2, 3)}
    base = _premise(tmp_path, comp)
    args = [sys.executable, str(ROOT / "scripts/aw_premise.py"), "--runs", str(tmp_path / "runs.jsonl"), "--tasks", str(tmp_path / "tasks.txt"),
            "--manifest", str(tmp_path / "manifest.json"), "--out", str(tmp_path / "out12.json")]
    subprocess.run(args + ["--family", "12"], check=True, capture_output=True)
    wide = json.loads((tmp_path / "out12.json").read_text())
    c0, c1 = base["contrasts"]["diverse_minus_repeat_incremental"], wide["contrasts"]["diverse_minus_repeat_incremental"]
    assert wide["contrasts_in_the_family"] == 12 and abs(wide["interval_level"] - (1 - 0.05 / 12)) < 1e-12
    assert c1["lo"] <= c0["lo"] and c1["hi"] >= c0["hi"] and c1["mean"] == c0["mean"]          # same estimate, wider interval
    assert abs(c1["per_panel_98.33"][0] - c0["lo"]) < 1e-12 and wide["flags"] == {"ceiling_limited": False, "floor_limited": False}
    assert "flags" not in base and base["contrasts_in_the_family"] == 3                          # the first panel's read-out is unchanged
    (tmp_path / "sub.txt").write_text("".join(f"s{i}_{j}\n" for i in range(9) for j in (1, 2, 3)))
    subprocess.run(args + ["--family", "12", "--restrict", str(tmp_path / "sub.txt")], check=True, capture_output=True)
    sub = json.loads((tmp_path / "out12.json").read_text())
    assert sub["verdict"] == "complete" and sub["tasks"] == 27 and "reading" not in sub and sub["descriptive_only_no_verdict"]
    full = {f"s{i}_{j}": (3, 3, 3) for i in range(30) for j in (1, 2, 3)}
    _premise(tmp_path, full)
    subprocess.run(args + ["--family", "12"], check=True, capture_output=True)
    assert json.loads((tmp_path / "out12.json").read_text())["flags"]["ceiling_limited"]
