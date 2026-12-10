"""Engine fixes after the system audit: a restart that cannot be afforded is not started, and a judge reply without a
readable verdict is recorded as such together with the rule that decided."""
import asyncio
import copy
from pathlib import Path

import pytest

from harness_graph import MockLLM, load_battery
from harness_graph.appworld import runner as R

from test_appworld import INFO, block

ROOT = Path(__file__).resolve().parents[1]
G = {g.name: g for g in load_battery(ROOT / "graphs_aw_ext")}
DONE = block("apis.supervisor.complete_task()")


class World:
    """A task world with the worker's reopen and restore operations."""

    def __init__(self, task_id, experiment):
        self.experiment, self.done, self.closed, self.killed, self.ops = experiment, False, False, False, []

    def call(self, op, **kw):
        self.ops.append(op)
        if op == "info":
            return INFO
        if op == "docs":
            return {"docs": {}}
        if op == "reopen":
            self.done = False
        elif op == "restore":
            self.done = True
        return {"task_completed": self.done}

    def execute(self, code):
        self.done = self.done or "complete_task" in code
        return {"output": "ok\n", "task_completed": self.done}

    def close(self):
        self.closed = True

    def kill(self):
        self.killed = True


def go(graph, replies, budget=None):
    worlds, graded = [], []
    it = iter(replies)

    def make(task_id, experiment):
        worlds.append(World(task_id, experiment))
        return worlds[-1]

    def grade(task_id, experiment):
        graded.append(experiment)
        return {"success": True}
    ep = asyncio.run(R.run_episode(graph, "t_1", 0, MockLLM(lambda messages, seed: next(it)), "mock", budget or R.AWBudget(), make, grade))
    return ep, worlds, graded


RESTART = ["", DONE, "Wrong song.\nverdict: NOT_COMPLETED", "I liked the wrong song."]


def test_a_restart_whose_first_call_cannot_be_sent_keeps_the_world_and_its_completion():
    # docs, one step, the judge and the diagnosis use the four calls: nothing is left for a new attempt
    ep, worlds, graded = go(G["aw-g8-judge-restart"], RESTART, R.AWBudget(model_calls=4))
    assert ep.status == "ok" and ep.path == ["docs", "execute", "judge", "reflect", "reset"]
    assert ep.exit_reason == "model_call_budget" and ep.reset_declined == "model_call_budget" and ep.resets == 0
    assert len(worlds) == 1 and not worlds[0].killed and worlds[0].closed
    assert worlds[0].ops[-1] == "restore" and worlds[0].done                 # the completion that was reopened stands again
    assert graded == [worlds[0].experiment] and "__b" not in graded[0]


def test_a_restart_that_can_be_afforded_replaces_the_world():
    ep, worlds, graded = go(G["aw-g8-judge-restart"], RESTART + [DONE, "Fine.\nverdict: COMPLETED"], R.AWBudget(model_calls=6))
    assert ep.path == ["docs", "execute", "judge", "reflect", "reset", "execute", "judge"] and ep.exit_reason == "end"
    assert ep.resets == 1 and ep.reset_declined == "" and len(worlds) == 2 and worlds[0].killed and not worlds[1].killed
    assert graded == [worlds[1].experiment] and graded[0].endswith("__b1")


def test_the_token_cap_declines_a_restart_before_the_world_is_discarded():
    # a long diagnosis makes the first prompt of the new attempt large: some cap admits the diagnosis call and not the restart
    replies = RESTART[:3] + ["x" * 40000, DONE, "Fine.\nverdict: COMPLETED"]
    probe, _, _ = go(G["aw-g8-judge-restart"], replies)
    before = sum(l["prompt_tokens"] + l["completion_tokens"] for l in probe.node_logs[:3])
    hit = []
    for cap in range(before + 8192, before + 60000, 500):
        ep, worlds, graded = go(G["aw-g8-judge-restart"], replies, R.AWBudget(total_tokens=cap))
        if ep.path[-1] == "reset":
            hit.append(cap)
            assert ep.reset_declined == "token_budget" and ep.exit_reason == "token_budget" and ep.resets == 0
            assert len(worlds) == 1 and not worlds[0].killed and worlds[0].done and graded == [worlds[0].experiment]
    assert hit


def test_a_restart_whose_new_world_takes_the_rest_of_the_time_keeps_the_earlier_world():
    import time
    worlds, graded = [], []
    it = iter(RESTART + [DONE])

    def make(task_id, experiment):
        if worlds:
            time.sleep(1.2)                                                  # building the second world crosses the deadline
        worlds.append(World(task_id, experiment))
        return worlds[-1]
    ep = asyncio.run(R.run_episode(G["aw-g8-judge-restart"], "t_1", 0, MockLLM(lambda m, s: next(it)), "mock", R.AWBudget(wall_s=1.0), make,
                                   lambda t, e: graded.append(e) or {"success": True}))
    # the restart node put the new world in place; its first call was not admitted, so the earlier world is back
    assert ep.path[-2:] == ["reset", "execute"] and ep.exit_reason == "wall_time" and ep.model_calls == 4
    assert ep.reset_declined == "wall_time" and ep.resets == 0
    assert len(worlds) == 2 and worlds[1].killed and not worlds[0].killed and worlds[0].closed
    assert worlds[0].ops[-1] == "restore" and worlds[0].done and graded == [worlds[0].experiment]


def test_a_judge_reply_without_a_verdict_is_recorded_with_the_rule_that_decided():
    ep, worlds, _ = go(G["aw-g6-judge-retry"], ["", DONE, "It looks fine to me."])
    assert ep.path == ["docs", "execute", "judge"] and ep.exit_reason == "end"
    assert ep.judge == [{"verdict": "UNPARSED", "fallback": "pass", "text": "It looks fine to me."}]
    assert ep.node_logs[-1]["summary"] == "UNPARSED, completion kept by rule" and "reopen" not in worlds[0].ops
    strict = copy.deepcopy(G["aw-g6-judge-retry"])
    strict.nodes["judge"].params["on_unparsed"] = "fail"
    ep, worlds, _ = go(strict, ["", DONE, "It looks fine to me.", DONE, "ok\nverdict: COMPLETED"])
    assert ep.path == ["docs", "execute", "judge", "execute", "judge"] and "reopen" in worlds[0].ops
    assert [(j["verdict"], j["fallback"]) for j in ep.judge] == [("UNPARSED", "fail"), ("COMPLETED", "")]
    strict.nodes["judge"].params["on_unparsed"] = "maybe"
    ep, _, _ = go(strict, ["", DONE, "no verdict"])
    assert ep.status == "engine_error" and "on_unparsed" in ep.error


def test_plancraft_judge_reply_without_a_verdict_is_recorded_with_the_rule():
    pytest.importorskip("plancraft")
    import test_pc_ext as T

    class NoVerdict(T.Scripted):
        async def chat(self, messages, max_tokens=0, affinity=0, seed=None):
            c = await super().chat(messages, max_tokens, affinity, seed)
            if messages[-1]["content"].startswith("You are auditing"):
                c.text = "I am not sure."
            return c
    r = T.run("pc-g6-judge-retry", NoVerdict())
    assert r["path"] == ["act", "judge"] and r["exit_reason"] == "pass"
    assert r["judge"] == [{"verdict": "UNPARSED", "fallback": "pass", "text": "I am not sure."}]
