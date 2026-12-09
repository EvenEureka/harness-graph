"""PlanCraft nine-graph extension: paths, send-backs and the graded declaration with a scripted model (no API)."""
import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("plancraft")
from plancraft.simple import get_plancraft_examples  # noqa: E402

from harness_graph.llm import Completion  # noqa: E402
from harness_graph.plancraft.runner import PCBudget, load_graphs, run_episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G = load_graphs(ROOT / "graphs_pc_ext")
PROMPT = json.loads((ROOT / "graphs_pc_ext" / "prompt.json").read_text())
EX = [e for e in get_plancraft_examples(split="train") if e.impossible][0]


class Scripted:
    """Agent: thinks `think_first` times, then declares impossible, every time it is asked.  Judge: verdicts in order."""
    def __init__(self, verdicts=(), think_first=0, pt=50, think_after=0):
        self.verdicts, self.think, self.pt, self.judge_calls, self.seen, self.after, self.said = list(verdicts), think_first, pt, 0, [], think_after, False

    async def chat(self, messages, max_tokens=0, affinity=0, seed=None):
        last = messages[-1]["content"]
        self.seen.append([dict(m) for m in messages])
        kw = dict(prompt_tokens=self.pt * len(messages), completion_tokens=5, cached_tokens=0, reasoning_tokens=0, cost_usd=0.0)
        if last.startswith("You are auditing"):
            self.judge_calls += 1
            return Completion(text="Reasons.\nverdict: " + (self.verdicts.pop(0) if self.verdicts else "ACCEPT"), **kw)
        if "Write that summary now" in last or "diagnose the failure" in last:
            return Completion(text="note", **kw)
        if self.think > 0:
            self.think -= 1
            return Completion(text="think: hm", **kw)
        if self.said and self.after > 0:                     # after the first declaration: only thoughts
            self.after -= 1
            return Completion(text="think: hm", **kw)
        self.said = True
        return Completion(text="impossible: cannot", **kw)


def run(graph, llm):
    return asyncio.run(run_episode(llm, G[graph], EX, PROMPT, PCBudget()))


def test_review_sends_back_once():
    r = run("pc-g4-review", Scripted())
    assert r["path"] == ["act", "review", "act2"] and r["resolved"] and r["model_calls"] == 2


def test_review_fresh_replaces_conversation():
    llm = Scripted()
    r = run("pc-g5-review-fresh", llm)
    assert r["path"] == ["act", "compact", "review", "act2"] and r["compactions"] == 1 and r["resolved"]
    assert len(llm.seen[-1]) == len(llm.seen[0]) + 1 and "Summary of your work so far" in llm.seen[-1][-2]["content"]


def test_judge_accept_ends():
    r = run("pc-g6-judge-retry", Scripted(["ACCEPT"]))
    assert r["path"] == ["act", "judge"] and r["resolved"] and r["model_calls"] == 2 and r["exit_reason"] == "pass"


def test_judge_two_rejections_then_declaration_stands():
    r = run("pc-g6-judge-retry", Scripted(["REJECT", "REJECT", "REJECT"]))
    assert r["path"] == ["act", "judge", "act", "judge", "act"] and r["exit_reason"] == "visit_cap"
    assert r["declared_impossible"] and r["resolved"] and [j["verdict"] for j in r["judge"]] == ["REJECT", "REJECT"]


def test_reflect_and_restart_paths():
    r = run("pc-g7-judge-reflect", Scripted(["REJECT", "ACCEPT"]))
    assert r["path"] == ["act", "judge", "reflect", "act", "judge"] and r["resolved"]
    llm = Scripted(["REJECT", "ACCEPT"])
    r = run("pc-g8-judge-restart", llm)
    assert r["path"] == ["act", "judge", "reflect", "reset", "act", "judge"] and r["resets"] == 1 and r["resolved"]
    restarted = [m for m in llm.seen if "A previous attempt at this task was stopped" in m[-1]["content"]]
    assert restarted and len(restarted[0]) == len(llm.seen[0]) + 1          # head plus the lesson, nothing of the first attempt


def test_cap_after_send_back_is_not_a_declaration():
    r = run("pc-g4-review", Scripted(think_after=10 ** 6))
    assert r["path"] == ["act", "review", "act2"] and r["exit_reason"] == "cap" and not r["declared_impossible"] and not r["resolved"]
    assert r["transcript"][0]["content"].startswith("TASK") or "inventory" in r["transcript"][0]["content"]


def test_compaction_fires_on_long_prompts_only():
    r = run("pc-g3-compact", Scripted(think_first=12, pt=100))          # 100 tokens per message: the head alone stays under 3,000
    assert 1 <= r["compactions"] <= 3 and "compact" in r["path"] and r["resolved"]
    r = run("pc-g3-compact", Scripted(think_first=3, pt=50))
    assert r["compactions"] == 0 and r["path"] == ["act"]
