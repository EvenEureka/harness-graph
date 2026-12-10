"""Online control of one harness run: checkpoints, branches from copies, and the outcome of every action at each.

A base run walks a graph up to its model-call budget.  Three things happen on the way, none visible to the agent:

  trace        before every model call the diff is read and one row is stored: calls, tokens, size of the last prompt,
               node and visit, hash and size of the diff, how many events and node visits exist so far.  Features of
               a checkpoint are computed from rows and events up to that call only.
  marks        at the listed numbers of calls, while the run is still going, the diff itself is kept: the state a
               controller that stops there would submit.  It is graded after the run.
  checkpoints  at the listed marks the workspace directory and the conversation are copied, and the model is asked,
               on a copy of the conversation, for its own estimate of success (a candidate feature).  From each copy
               a branch runs later: the model writes a summary of its work; the conversation is replaced by the task,
               that summary and the current diff; the graph goes on from the node the run was in, entered again as
               the same visit, with the handler's local counters (steps, consecutive format errors) starting anew,
               under what is left of the same call budget (the summary call counts).  This is the action "restart".

Budget: ``Budget.model_calls`` counts execution calls (agent steps and the summary).  The estimate questions are
not execution calls: they are stored with their own usage, and a controller that consults them is charged for them.

A workspace copy is a copy of the episode directory (repository and scratch files).  It is not a process snapshot:
a process the agent left running is not carried over.

One unit therefore gives, for every controller that chooses stop / continue / restart at the checkpoints (one restart
at most), the outcome and the cost it would have had on this trajectory.  `executor.py` is not changed by this module.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import os
import re
import shutil
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from typing import Awaitable, Callable

from . import prompts as P
from .executor import HANDLERS, Budget, Context, Episode, EpisodeStop, NodeLog, episode_id, stable_int
from .graph import END, Graph
from .llm import LLM

JUDGE = """Pause here; do not write a command in this response. Estimate the probability, from 0 to 100, that the
repository will pass the failing tests if you go on working from this point with at most {left} more responses.
Reply with the number only."""


def clone_workspace(ws):
    """An independent copy of a workspace as it is now: the whole directory on local disk, scratch files included."""
    if hasattr(ws, "clone"):                              # test doubles
        return ws.clone()
    from .swe.container import Workspace
    new = Workspace(ws.sif, tag="br", cmd_timeout=ws.cmd_timeout)
    os.makedirs(os.path.dirname(new.root), exist_ok=True)
    subprocess.run(["chmod", "-R", "u+rwX", ws.root], capture_output=True, text=True, timeout=600)   # unreadable scratch files stop cp
    r = subprocess.run(["cp", "-a", "--reflink=auto", ws.root, new.root], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        shutil.rmtree(new.root, ignore_errors=True)
        raise RuntimeError(f"workspace copy failed rc={r.returncode}: {r.stderr[-500:]}")
    new.init_sha, new.tests_visible, new.new_files = ws.init_sha, ws.tests_visible, getattr(ws, "new_files", False)
    new.flags = [f.replace(ws.root, new.root) for f in ws.flags]
    return new


def read_diff(ws) -> str:
    """The diff, read so that a failure raises instead of looking like an empty patch."""
    return getattr(ws, "peek_diff", ws.diff)()


def diff_stats(diff: str) -> dict:
    lines = diff.splitlines()
    return {"sha": hashlib.sha1(diff.encode("utf-8", "replace")).hexdigest()[:12],
            "files": sum(l.startswith("diff --git ") for l in lines),
            "added": sum(l.startswith("+") and not l.startswith("+++") for l in lines),
            "removed": sum(l.startswith("-") and not l.startswith("---") for l in lines)}


def parse_estimate(text: str) -> int | None:
    found = {int(x) for x in re.findall(r"(?<![\d.])\d{1,3}(?![\d.])", text)}
    return found.pop() if len(found) == 1 and max(found) <= 100 else None    # one number, else no estimate


@dataclass
class Capture:
    """What a branch starts from: the run as it stood before the model call that follows ``at`` calls."""
    at: int
    ws: object
    messages: list
    state: dict
    visits: dict
    node: str
    tokens: list
    agent_done: bool
    last_prompt: int
    max_prompt: int
    events_n: int
    trace: list


class OContext(Context):
    """Context that keeps the trace, the marks, the estimates and the checkpoint copies."""

    def __init__(self, task, ws, llm, budget, eid, baseline, marks=(), forks=(), judge_at=()):
        super().__init__(task, ws, llm, budget, eid, baseline)
        self.marks, self.forks, self.judge_at = set(marks), set(forks), set(judge_at)
        self.trace: list[dict] = []
        self.snaps: dict[int, dict] = {}
        self.judges: dict[int, dict] = {}
        self.captures: dict[int, Capture] = {}
        self.visits: dict[str, int] = {}
        self.node, self.nodes_done = "", 0

    async def ask(self, max_tokens: int | None = None) -> str:
        c = self.calls
        if c < self.budget.model_calls and (not self.trace or self.trace[-1]["call"] < c):
            diff = await asyncio.to_thread(read_diff, self.ws)
            self.trace.append({"call": c, "node": self.node, "visit": self.visits.get(self.node, 0), **diff_stats(diff),
                               "prompt_tokens": self.tokens[0], "completion_tokens": self.tokens[1],
                               "last_prompt": self.last_prompt, "max_prompt": self.max_prompt,
                               "events_n": len(self.events), "nodes_n": self.nodes_done, "agent_done": self.agent_done,
                               "elapsed_s": round(time.perf_counter() - self.t0, 3)})
            if c in self.marks:
                self.snaps[c] = {"diff": diff, **self.trace[-1]}
            if c in self.judge_at:
                self.judges[c] = await self._estimate(c)
            if c in self.forks:
                ws = await asyncio.to_thread(clone_workspace, self.ws)
                self.captures[c] = Capture(c, ws, copy.deepcopy(self.messages), copy.deepcopy(self.state),
                                           dict(self.visits), self.node, list(self.tokens), self.agent_done,
                                           self.last_prompt, self.max_prompt, len(self.events), copy.deepcopy(self.trace))
        return await super().ask(max_tokens)

    async def _estimate(self, c: int) -> dict:
        """The model's own estimate, asked on a copy of the conversation: no run sees the question or the answer."""
        messages = copy.deepcopy(self.messages)
        text = JUDGE.format(left=self.budget.model_calls - c)
        if messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": "user", "content": text})
        try:
            r = await self.llm.chat(messages, max_tokens=24, seed=stable_int(self.eid, "judge", c), affinity=stable_int(self.eid))
        except Exception as e:                            # a missing feature, never a failed run
            return {"call": c, "value": None, "error": f"{type(e).__name__}: {e}"[:300]}
        return {"call": c, "text": r.text[:80], "value": parse_estimate(r.text), "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens, "cost_usd": r.cost_usd}


@dataclass
class Run:
    """One base run or one branch, with its trace, graded marks and estimates."""
    episode: Episode
    trace: list = field(default_factory=list)        # one row per model call, the inherited prefix included
    snaps: dict = field(default_factory=dict)        # mark -> state at that mark, graded
    judges: dict = field(default_factory=dict)       # checkpoint -> the model's estimate there
    total: dict = field(default_factory=dict)        # calls and tokens from the start of the base run to the end of this run
    origin: int = 0                                  # 0 for the base run, the checkpoint for a branch
    origin_events_n: int = 0                         # a branch: how many events of the base run precede its own
    captures: dict = field(default_factory=dict)     # base run only: checkpoint -> Capture

    def to_dict(self) -> dict:
        return {**self.episode.to_dict(), "trace": self.trace,
                "snaps": {str(k): v for k, v in sorted(self.snaps.items())},
                "judges": {str(k): v for k, v in sorted(self.judges.items())},
                "total": self.total, "origin": self.origin, "origin_events_n": self.origin_events_n}


async def _restart(ctx: OContext):
    """The executor's compaction step with a checked diff."""
    before = ctx.last_prompt
    ctx.say(P.COMPACT)
    summary = await ctx.ask(max_tokens=1200)
    diff = await asyncio.to_thread(read_diff, ctx.ws)
    ctx.messages = [dict(m) for m in ctx.head]
    ctx.say(P.COMPACTED.format(summary=summary, diff=diff[:8000] or "(no changes yet)"))
    return "next", f"prompt was {before} tokens"


async def _drive(graph: Graph, ctx: OContext, ep: Episode, visits: dict, name: str, grade, restart: bool) -> Run:
    """The executor's loop, started at ``name`` with the given visit counts; ``restart`` puts the summary step first."""
    run = Run(ep)
    try:
        try:
            if restart:
                log = NodeLog("restart", "compact", 1)
                ctx.log, t = log, time.perf_counter()
                ctx.visits, ctx.node = visits, "restart"
                try:
                    log.outcome, log.summary = await _restart(ctx)
                finally:
                    log.latency_s = round(time.perf_counter() - t, 3)
                    ep.node_logs.append(asdict(log))
                    ep.path.append("restart")
                    ctx.nodes_done += 1
            while name != END:
                node = graph.nodes[name]
                if visits.get(name, 0) >= node.max_visits:
                    ep.exit_reason = "visit_cap"
                    break
                visits[name] = visits.get(name, 0) + 1
                ctx.visits, ctx.node = visits, name
                log = NodeLog(name, node.type, visits[name])
                ctx.log, t = log, time.perf_counter()
                try:
                    log.outcome, log.summary = await HANDLERS[node.type](ctx, node, visits[name])
                finally:
                    log.latency_s = round(time.perf_counter() - t, 3)
                    ep.node_logs.append(asdict(log))
                    ep.path.append(name)
                    ctx.nodes_done += 1
                name = graph.next_node(name, log.outcome)
            else:
                ep.exit_reason = "end"
        except EpisodeStop as stop:
            ep.exit_reason = str(stop)
            ep.node_logs[-1]["outcome"] = "stopped:" + str(stop)
        ep.exec_s = round(time.perf_counter() - ctx.t0, 3)
        ep.diff = await asyncio.to_thread(read_diff, ctx.ws)
        graded: dict[str, dict] = {}

        async def grade_of(diff: str) -> dict:
            if diff not in graded:                    # one diff is graded once, however many marks share it
                graded[diff] = await grade(diff) if grade is not None and diff.strip() else {}
            return graded[diff]
        ep.grade = await grade_of(ep.diff)
        ep.resolved = bool(ep.grade.get("resolved"))
        for mark, snap in sorted(ctx.snaps.items()):
            snap["grade"] = await grade_of(snap["diff"])
            snap["resolved"] = bool(snap["grade"].get("resolved"))
        run.snaps = ctx.snaps
    except Exception as e:
        ep.status, ep.error = "engine_error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    ep.agent_done, ep.events = ctx.agent_done, ctx.events
    ep.model_calls = sum(l["model_calls"] for l in ep.node_logs)
    ep.prompt_tokens = sum(l["prompt_tokens"] for l in ep.node_logs)
    ep.completion_tokens = sum(l["completion_tokens"] for l in ep.node_logs)
    ep.cached_tokens = sum(l["cached_tokens"] for l in ep.node_logs)
    ep.reasoning_tokens = sum(l["reasoning_tokens"] for l in ep.node_logs)
    ep.cost_usd = round(sum(l["cost_usd"] for l in ep.node_logs), 6)
    ep.max_prompt_tokens = ctx.max_prompt
    ep.latency_s = round(time.perf_counter() - ctx.t0, 3)
    run.total = {"model_calls": ctx.calls, "prompt_tokens": ctx.tokens[0], "completion_tokens": ctx.tokens[1]}
    run.trace, run.judges, run.captures = ctx.trace, ctx.judges, ctx.captures
    return run


async def run_base(graph: Graph, task: dict, ws, llm: LLM, seed: int, model: str, budget: Budget,
                   baseline: Callable[[], Awaitable[set | None]] | None = None,
                   grade: Callable[[str], Awaitable[dict]] | None = None, marks=(), forks=(), estimates=True) -> Run:
    """The uninterrupted run.  Its captures hold workspace copies: the caller runs the branches and closes them."""
    eid = episode_id(graph.name, task["instance_id"], seed, model)
    ep = Episode(eid, graph.name, task["instance_id"], seed, model)

    async def no_baseline():
        return None
    ctx = OContext(task, ws, llm, budget, eid, baseline or no_baseline, marks=set(marks) | set(forks), forks=forks,
                   judge_at=forks if estimates else ())
    return await _drive(graph, ctx, ep, {}, graph.entry, grade, restart=False)


async def run_branch(graph: Graph, task: dict, cap: Capture, llm: LLM, seed: int, model: str, budget: Budget,
                     baseline: Callable[[], Awaitable[set | None]] | None = None,
                     grade: Callable[[str], Awaitable[dict]] | None = None, marks=(), forks=(), estimates=True) -> Run:
    """Restart from a checkpoint copy.  ``cap.ws`` is used up by the run: pass a copy to keep the capture for a retry.
    ``forks`` are the checkpoints of the experiment: at those after ``cap.at`` the estimate is asked (no copy is taken)."""
    eid = episode_id(graph.name, task["instance_id"], seed, model) + f"#restart@{cap.at}"
    ep = Episode(eid, graph.name, task["instance_id"], seed, model)

    async def no_baseline():
        return None
    later = {f for f in forks if f > cap.at}
    ctx = OContext(task, cap.ws, llm, budget, eid, baseline or no_baseline,
                   marks={m for m in set(marks) | set(forks) if m > cap.at}, judge_at=later if estimates else ())
    ctx.messages, ctx.state = copy.deepcopy(cap.messages), copy.deepcopy(cap.state)
    ctx.calls, ctx.tokens = cap.at, list(cap.tokens)
    ctx.agent_done, ctx.last_prompt, ctx.max_prompt = cap.agent_done, cap.last_prompt, cap.max_prompt
    ctx.trace = copy.deepcopy(cap.trace)
    visits = dict(cap.visits)
    visits[cap.node] -= 1                                 # the node is entered again as the same visit, not as a new one
    run = await _drive(graph, ctx, ep, visits, cap.node, grade, restart=True)
    run.origin, run.origin_events_n = cap.at, cap.events_n
    return run


async def run_branch_retrying(graph, task, cap: Capture, llm, seed, model, budget, baseline=None, grade=None, marks=(),
                              forks=(), estimates=True, attempts: int = 2) -> list[Run]:
    """Branch attempts, each on its own copy of the capture, until one is not an engine error.  The base trajectory
    is never regenerated because a branch failed; every attempt is returned."""
    runs = []
    for _ in range(attempts):
        try:
            ws = await asyncio.to_thread(clone_workspace, cap.ws)
        except Exception as e:
            ep = Episode(episode_id(graph.name, task["instance_id"], seed, model) + f"#restart@{cap.at}", graph.name,
                         task["instance_id"], seed, model, status="engine_error", error=f"{type(e).__name__}: {e}"[:800])
            runs.append(Run(ep, origin=cap.at, origin_events_n=cap.events_n))
            continue
        try:
            runs.append(await run_branch(graph, task, replace(cap, ws=ws), llm, seed, model, budget, baseline, grade,
                                         marks, forks, estimates))
        finally:
            await asyncio.to_thread(ws.close)
        if runs[-1].episode.status == "ok":
            break
    return runs
