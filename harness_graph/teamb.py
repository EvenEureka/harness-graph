"""Study B: one loop, a second stage that continues a finished run, and an orchestrator with workers.

Every arm ends in the same place: the workspace's diff (Python files the agent created included) is graded in a clean
copy.  Every arm uses the same check node (`check.run_check`, visible tests, baseline measured on the healthy tree).

single      One conversation walks the check-and-retry graph (solve -> check; fail: back to solve with the test output;
            up to 3 visits each) under a call cap.  At its end the common check is run once more on the workspace and a
            Terminal is kept: the conversation, the node state, the check's verdict and feedback.

second      A copy of a failed single run goes on.  Edge single -> second, when the terminal check failed: carries the
            whole conversation, the workspace copy (scratch files included) and the check's feedback.  The same graph
            starts again at `solve` with fresh visit counts and a fresh call cap.  `restore=True` puts the repository
            back to the initial commit first (the conversation is told so); nothing else differs.

team        Orchestrator O: one model call.  It receives the task, the failing visible tests with a short traceback
            and the list of source files, and writes up to three subgoals, one per file.
            Edge O -> worker i, for every subgoal: carries the task and that subgoal (and the names of the other parts).
            Worker i: an agent loop in its own conversation on its own copy of the initial repository; it ends on the
            finish command or its call cap.  Edge worker i -> integrator, always: carries the worker's diff.
            Integrator I: applies the diffs to the initial repository in order (`git apply`, all or nothing per diff) and
            runs the common check.  pass -> END.  fail -> I's own conversation (task, subgoals, what applied, the diffs
            that did not apply, the check's feedback) walks the same check-and-retry graph from `solve`.
            Calls: 1 for O; `worker_calls` shared equally by the workers; I may use what is left of `total_calls`
            after the calls O and the workers actually made (at least total_calls - 1 - worker_calls).
"""
from __future__ import annotations

import asyncio
import copy
import re
import time
import traceback
from dataclasses import asdict, dataclass, field

from . import prompts as P
from .check import TEST_CMD, parse_suite, run_check
from .executor import HANDLERS, Budget, Context, Episode, EpisodeStop, NodeLog, episode_id, totals, walk
from .graph import Graph, Node
from .llm import SpendCapReached
from .online import clone_workspace

KEPT = "Your changes so far are still in the repository."
RESTORED = ("The repository has been put back to its initial state: your earlier changes to it are gone. "
            "Scratch files under /tmp are still there.")
HANDOFF = """An automatic check of your work failed.

{feedback}

{repo} You have {n} more responses. Continue working on the task. When it is fixed, finish again with the finish command."""

ORCH_SYSTEM = "You are a senior software engineer who splits a bug fix into parts for other engineers. You do not run commands."
ORCH = """<pr_description>
{problem}
</pr_description>

Failing tests of the project's suite ({n_fail} in all):
{fails}

Output of the first failing tests:
{detail}

Python source files of the repository (first {n_files}):
{listing}

Up to three engineers will work on this at the same time, each in a separate copy of the repository, each on one source
file. Their changes are merged afterwards. Write the parts: at most three lines, one per source file that has to change,
most important first, in exactly this form and nothing else:

SUBGOAL <path/to/file.py>: <what has to change in this file, in one or two sentences>

Use one line if one file is enough."""
WORKER = """You are engineer {i} of {k} on this task. The work was split by file and your part is:

{file}: {goal}
{others}
Change only what your part needs. Your changes will be merged with the others' as a patch, and the merged result is tested."""
OTHERS = "\nThe other parts, handled by other engineers in their own copies:\n{lines}\n"
INTEGRATE = """The task was split into parts and other engineers worked on them in separate copies of the repository:
{parts}

{applied}
An automatic check of the merged result failed.

{feedback}

You have {n} responses. Fix what is still wrong in the repository. When it is fixed, finish with the finish command."""
EVIDENCE = """Failing tests of the project's suite ({n_fail} in all):
{fails}

Output of the first failing tests:
{detail}

Python source files of the repository (first {n_files}):
{listing}"""
WORKER_ALL = """You are the engineer on this task. The work was planned by file and every part is yours:

{parts}

Change only what the parts need. Your changes will be applied as a patch, and the result is tested."""
SUBGOAL = re.compile(r"^\s*SUBGOAL\s+`?([^\s:`]+)`?\s*:\s*(.+?)\s*$", re.M)
MAX_WORKERS = 3


@dataclass
class Terminal:
    """A finished run as a second stage finds it."""
    messages: list
    state: dict
    check_ok: bool
    check_reason: str
    feedback: str
    exit_reason: str
    calls: int


@dataclass
class Result:
    episode: Episode
    extra: dict = field(default_factory=dict)
    terminal: Terminal | None = None

    def to_dict(self) -> dict:
        return {**self.episode.to_dict(), **self.extra}


async def _finish(ep: Episode, ctx: Context | None, ws, grade, extra: dict) -> None:
    """Final diff, file inventory and grade."""
    ep.diff = await asyncio.to_thread(ws.diff)
    if hasattr(ws, "inventory"):
        extra["inventory"] = await asyncio.to_thread(ws.inventory)
    if grade is not None and ep.diff.strip():
        ep.grade = await grade(ep.diff)
        ep.resolved = bool(ep.grade.get("resolved"))


def _fail(ep: Episode, e: Exception) -> None:
    if isinstance(e, SpendCapReached):
        ep.status, ep.error = "spend_interrupted", str(e)[:300]
    else:
        ep.status, ep.error = "engine_error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"


async def _baseline(ctx_baseline) -> set:
    base = await ctx_baseline()
    if base is None:
        raise RuntimeError("check baseline unavailable")
    return base


def with_visits(graph: Graph, n: int) -> Graph:
    """The same graph with ``n`` visits allowed at every node."""
    g = copy.deepcopy(graph)
    for node in g.nodes.values():
        node.max_visits = n
    return g


def _evidence_text(ev: dict) -> dict:
    return dict(n_fail=len(ev["fails"]), fails="\n".join(ev["fails"][:20]) or "(none listed)", detail=ev["detail"] or "(none)",
                n_files=len(ev["listing"].splitlines()), listing=ev["listing"])


async def single(graph: Graph, task: dict, ws, llm, seed: int, model: str, budget: Budget, baseline, grade, arm: str,
                 evidence: bool = False) -> Result:
    """One conversation on the graph, then the common check on what it left.  ``evidence``: the first message also carries
    what the orchestrator of a team is given (failing tests, the output of the first three, the source file list)."""
    eid = episode_id(arm, task["instance_id"], seed, model)
    ep = Episode(eid, arm, task["instance_id"], seed, model)
    ctx = Context(task, ws, llm, budget, eid, baseline)
    res = Result(ep, {"arm": arm, "models": {"agent": model}})
    try:
        if evidence:
            ev = await _evidence(ws, await _baseline(baseline))
            if (await asyncio.to_thread(ws.diff)).strip():
                raise RuntimeError("reading the evidence changed the repository")
            log = NodeLog("evidence", "handoff", 1, outcome="next", summary=f"{len(ev['fails'])} failing tests")
            ctx.log = log
            ctx.say(EVIDENCE.format(**_evidence_text(ev)))
            ep.node_logs.append(asdict(log))
            ep.path.append("evidence")
            res.extra["evidence"] = {"failing_tests": len(ev["fails"])}
        await walk(graph, ctx, ep, graph.entry, {})
        ep.exec_s = round(time.perf_counter() - ctx.t0, 3)
        ok, feedback, reason = await run_check(ws, await _baseline(baseline))
        res.extra["terminal_check"] = {"ok": ok, "reason": reason}
        res.terminal = Terminal(copy.deepcopy(ctx.messages), copy.deepcopy(ctx.state), ok, reason, feedback, ep.exit_reason, ctx.calls)
        await _finish(ep, ctx, ws, grade, res.extra)
    except Exception as e:
        _fail(ep, e)
    totals(ep, ctx)
    return res


def continuing(graph: Graph) -> Graph:
    """The same graph whose agent nodes go on in a conversation that already exists."""
    g = copy.deepcopy(graph)
    for n in g.nodes.values():
        if n.type == "agent":
            n.params["opening"] = "continue"
    return g


async def second(graph: Graph, task: dict, ws, term: Terminal, llm, seed: int, model: str, budget: Budget, baseline, grade,
                 arm: str, restore: bool) -> Result:
    """A failed single run goes on in ``ws`` (a copy of its workspace) with the same conversation and ``budget`` more calls."""
    eid = episode_id(arm, task["instance_id"], seed, model)
    ep = Episode(eid, arm, task["instance_id"], seed, model)
    ctx = Context(task, ws, llm, budget, eid, baseline)
    res = Result(ep, {"arm": arm, "models": {"agent": model}, "second_stage": {"restored": restore, "first_stage_calls": term.calls,
                                                                              "first_stage_exit": term.exit_reason,
                                                                              "first_stage_check": term.check_reason}})
    try:
        if term.check_ok:
            raise RuntimeError("a second stage starts only from a run whose terminal check failed")
        ctx.messages, ctx.state = copy.deepcopy(term.messages), copy.deepcopy(term.state)
        ctx.state["work"] = True
        if restore:
            await asyncio.to_thread(ws.restore)
            if (await asyncio.to_thread(ws.diff)).strip():
                raise RuntimeError("the repository still differs from the initial commit after a restore")
        log = NodeLog("handoff", "handoff", 1, outcome="next", summary="restored" if restore else "kept")
        ctx.log = log
        ctx.state["feedback"] = term.feedback
        ctx.say(HANDOFF.format(feedback=term.feedback, repo=RESTORED if restore else KEPT, n=budget.model_calls))
        ep.node_logs.append(asdict(log))
        ep.path.append("handoff")
        await walk(continuing(graph), ctx, ep, graph.entry, {})
        ep.exec_s = round(time.perf_counter() - ctx.t0, 3)
        ok, _, reason = await run_check(ws, await _baseline(baseline))
        res.extra["terminal_check"] = {"ok": ok, "reason": reason}
        await _finish(ep, ctx, ws, grade, res.extra)
    except Exception as e:
        _fail(ep, e)
    totals(ep, ctx)
    ep.events = ctx.events                                  # the second stage's own events; the first stage's are in its record
    return res


def parse_subgoals(text: str) -> list[dict]:
    seen, out = set(), []
    for path, goal in SUBGOAL.findall(text):
        path = path.lstrip("./")
        if path not in seen:
            seen.add(path)
            out.append({"file": path, "goal": goal})
    return out[:MAX_WORKERS]


async def _evidence(ws, base: set) -> dict:
    ex = lambda cmd, t=300: asyncio.to_thread(ws.execute, cmd, t)
    out = await ex(TEST_CMD)
    now, why = (None, "timed out") if out["timed_out"] else parse_suite(out["output"])
    if now is None:
        raise RuntimeError(f"the visible suite did not finish on the unchanged task repository ({why})")
    fails = sorted(now - base)
    detail = ""
    if fails:
        ids = " ".join("'" + t.replace("'", "'\\''") + "'" for t in fails[:3])
        detail = (await ex(f"python -m pytest -q --disable-warnings --color=no --tb=short -p no:cacheprovider {ids} 2>&1 | tail -n 60", 180))["output"]
    listing = (await ex("git ls-files '*.py' | grep -Ev '(^|/)(tests?|testing)/|(^|/)test_[^/]*\\.py$|_tests?\\.py$|(^|/)conftest\\.py$' | head -n 300", 60))["output"]
    return {"fails": fails, "detail": detail.strip()[-3000:], "listing": listing.strip()}


async def team(graph: Graph, task: dict, ws, llm, orch_llm, seed: int, model: str, orch_model: str, baseline, grade, arm: str,
               total_calls: int = 50, worker_calls: int = 30, budget: Budget | None = None, plan: dict | None = None) -> Result:
    """Orchestrator, workers on copies of the initial repository, integrator on ``ws``.
    ``plan`` (a stored orchestrator result: ``goals`` and the ``log`` of its call): no orchestrator call is made, its call
    and cost are carried over, and ONE worker receives every part with the whole worker allowance."""
    budget = budget or Budget()
    eid = episode_id(arm, task["instance_id"], seed, model)
    ep = Episode(eid, arm, task["instance_id"], seed, model)
    info: dict = {"orchestrator_model": orch_model, "total_calls": total_calls, "worker_calls": worker_calls}
    res = Result(ep, {"arm": arm, "models": {"agent": model, "orchestrator": orch_model}, "team": info})
    t0 = time.perf_counter()
    ctxs: list[Context] = []
    mk = lambda llm_, calls, tag, ws_: Context(task, ws_, llm_, Budget(model_calls=calls, wall_s=budget.wall_s, cmd_timeout_s=budget.cmd_timeout_s,
                                                                      max_tokens=budget.max_tokens, max_format_errors=budget.max_format_errors),
                                               f"{eid}#{tag}", baseline)
    try:
        base = await _baseline(baseline)
        ev = await _evidence(ws, base)
        if (await asyncio.to_thread(ws.diff)).strip():
            raise RuntimeError("reading the evidence changed the repository")
        # --- orchestrator: one call
        reused = 0
        if plan is not None:                                # the stored plan and its paid call; nothing is asked again
            goals = [dict(g) for g in plan["goals"]]
            ep.node_logs.append({**plan["log"], "summary": f"reused plan: {len(goals)} subgoals"})
            ep.path.append("orchestrate")
            reused = plan["log"]["model_calls"]
            info.update(orchestrator_unparsed=False, orchestrator_reused=True, plan_from=plan["episode_id"])
        else:
            octx = mk(orch_llm, 1, "orchestrator", ws)
            ctxs.append(octx)
            olog = NodeLog("orchestrate", "orchestrate", 1)
            octx.log = olog
            octx.head = octx.messages = [{"role": "system", "content": ORCH_SYSTEM}]
            octx.say(ORCH.format(problem=task["problem_statement"], **_evidence_text(ev)))
            try:
                text = await octx.ask(max_tokens=900)
                goals = parse_subgoals(text)
                olog.outcome, olog.summary = "next", f"{len(goals)} subgoals"
            except EpisodeStop as stop:
                goals, olog.outcome = [], f"stopped:{stop}"
            finally:                                        # whatever happens, the call that was paid for is in the ledger
                ep.node_logs.append(asdict(olog))
                ep.path.append("orchestrate")
            info["orchestrator_unparsed"] = not goals
            if not goals:                                   # frozen fallback: one worker with the whole task
                goals = [{"file": "(not named)", "goal": "Fix the problem described in the task."}]
        jobs = [goals] if plan is not None else [[g] for g in goals]
        k = len(jobs)
        each = worker_calls // k
        info.update(subgoals=goals, workers=k, plan_subgoals=len(goals), calls_per_worker=each, failing_tests=len(ev["fails"]))

        # --- workers: separate conversations, separate copies of the initial repository
        async def work(i: int, group: list) -> dict:
            """Never raises: a failure is returned with the worker's usage, so no paid call leaves the ledger."""
            name = f"worker{i + 1}"
            log = NodeLog(name, "agent", 1)
            goal = group[0]
            out = {"file": ", ".join(g["file"] for g in group), "patch": "", "exit": "", "calls": 0, "error": None}
            wws = None
            t = time.perf_counter()
            try:
                wws = await asyncio.to_thread(clone_workspace, ws)
                wctx = mk(llm, each, f"w{i + 1}", wws)
                ctxs.append(wctx)
                wctx.log = log
                if plan is not None:
                    wctx.say(WORKER_ALL.format(parts="\n".join(f"- {g['file']}: {g['goal']}" for g in group)))
                else:
                    others = [f"- {g['file']}: {g['goal']}" for j, g in enumerate(goals) if j != i]
                    wctx.say(WORKER.format(i=i + 1, k=k, file=goal["file"], goal=goal["goal"],
                                           others=OTHERS.format(lines="\n".join(others)) if others else ""))
                try:
                    log.outcome, log.summary = await HANDLERS["agent"](wctx, Node(name, "agent", {"role": "solve"}), 1)
                except EpisodeStop as stop:
                    log.outcome = f"stopped:{stop}"
                out["patch"] = await asyncio.to_thread(wws.diff)
                out["exit"], out["calls"] = log.outcome, wctx.calls
            except Exception as e:
                out["error"], log.outcome = e, f"error:{type(e).__name__}"
            finally:
                log.latency_s = round(time.perf_counter() - t, 3)
                out["log"] = asdict(log)
                if wws is not None:
                    await asyncio.to_thread(wws.close)
            return out
        done = await asyncio.gather(*(work(i, g) for i, g in enumerate(jobs)))
        for i, d in enumerate(done):                        # every worker's usage first, then the first failure
            ep.node_logs.append(d.pop("log"))
            ep.path.append(f"worker{i + 1}")
        for d in done:
            if d["error"] is not None:
                raise d["error"]

        # --- integrator: apply in order, check, repair
        applied = []
        for i, d in enumerate(done):
            ok = False
            if d["patch"].strip():
                ok = (await asyncio.to_thread(ws.apply_patch, d["patch"]))["ok"]
            applied.append(ok)
        info["worker_runs"] = [{"file": d["file"], "exit": d["exit"], "calls": d["calls"], "patch_lines": len(d["patch"].splitlines()),
                                "patch_files": d["patch"].count("\ndiff --git ") + d["patch"].startswith("diff --git "),
                                "applied": a} for d, a in zip(done, applied)]
        info["patches"] = [d["patch"][:20000] for d in done]
        used = sum(c.calls for c in ctxs) + reused
        ictx = mk(llm, max(total_calls - used, 0), "integrator", ws)
        ctxs.append(ictx)
        ictx.state["work"] = True
        ok, feedback, reason = await run_check(ws, base)
        clog = NodeLog("merge_check", "check", 1, outcome="pass" if ok else "fail", summary=reason, commands=1, baseline=f"measured:{len(base)}")
        ep.node_logs.append(asdict(clog))
        ep.path.append("merge_check")
        info.update(merge_check=reason, integrator_calls_allowed=ictx.budget.model_calls)
        if ok:
            ep.exit_reason = "end"
        else:
            ictx.log = NodeLog("integrate", "handoff", 1, outcome="next")
            parts = "\n".join(f"- part {i + 1}, {g['file']}: {g['goal']}" for i, g in enumerate(goals))
            lines = []
            for i, (d, a) in enumerate(zip(done, applied)):
                if plan is not None:
                    lines.append("The changes of all parts are in the repository." if a else "The parts produced no change." if not d["patch"].strip()
                                 else f"The changes could not be applied. Their diff:\n{d['patch'][:6000]}")
                elif a:
                    lines.append(f"The changes of part {i + 1} are in the repository.")
                elif d["patch"].strip():
                    lines.append(f"The changes of part {i + 1} could not be merged (they conflict with an earlier part). Its diff:\n{d['patch'][:6000]}")
                else:
                    lines.append(f"Part {i + 1} produced no change.")
            ictx.state["feedback"] = feedback
            ictx.say(INTEGRATE.format(parts=parts, applied="\n".join(lines) + "\n", feedback=feedback, n=ictx.budget.model_calls))
            ep.node_logs.append(asdict(ictx.log))
            ep.path.append("integrate")
            await walk(continuing(graph), ictx, ep, graph.entry, {})
        info["integrator_calls"] = ictx.calls
        ep.exec_s = round(time.perf_counter() - t0, 3)
        ok, _, reason = await run_check(ws, base)
        res.extra["terminal_check"] = {"ok": ok, "reason": reason}
        await _finish(ep, None, ws, grade, res.extra)
    except Exception as e:
        _fail(ep, e)
    # one ledger for the whole team: every conversation's calls, tokens and dollars are in the node logs
    for c in ctxs:
        tag = c.eid.rsplit("#", 1)[1]
        ep.events += [{**e, "conversation": tag} for e in c.events]
        ep.max_prompt_tokens = max(ep.max_prompt_tokens, c.max_prompt)
        ep.agent_done = ep.agent_done or (tag == "integrator" and c.agent_done)
    ep.model_calls = sum(l["model_calls"] for l in ep.node_logs)
    ep.prompt_tokens = sum(l["prompt_tokens"] for l in ep.node_logs)
    ep.completion_tokens = sum(l["completion_tokens"] for l in ep.node_logs)
    ep.cached_tokens = sum(l["cached_tokens"] for l in ep.node_logs)
    ep.reasoning_tokens = sum(l["reasoning_tokens"] for l in ep.node_logs)
    ep.cost_usd = round(sum(l["cost_usd"] for l in ep.node_logs), 6)
    ep.latency_s = round(time.perf_counter() - t0, 3)
    info["calls_by_role"] = {c.eid.rsplit("#", 1)[1]: c.calls for c in ctxs}
    if info.get("orchestrator_reused"):
        info["calls_by_role"]["orchestrator"] = plan["log"]["model_calls"]
    info["usd_by_role"] = {}
    for l in ep.node_logs:
        role = "orchestrator" if l["node"] == "orchestrate" else l["node"] if l["node"].startswith("worker") else "integrator"
        info["usd_by_role"][role] = round(info["usd_by_role"].get(role, 0.0) + l["cost_usd"], 6)
    return res
