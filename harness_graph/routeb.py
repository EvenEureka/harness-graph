"""Route B (AGENTS.md): one routing decision at call 20 among four subgraphs, every subgraph run on every trajectory.

Base graph: check-and-retry.  Node `solve` = one agent conversation that edits the repository and ends by declaring
the task done; node `check` = a program that runs the visible tests; edge solve->check fires on "done"; edge
check->END on "pass"; edge check->solve on "fail" (at most twice; the failure text is put into the conversation by
the check node, the edge carries nothing).

A unit is one task.  The prefix is the base graph up to T_C = 20 model calls.  A run that ended by then is finished.
Otherwise the workspace directory and the conversation are copied at call 20 and four subgraphs are observed:

  CONTINUE            the same run goes on to B_MAX = 54 calls; the diff is recorded at every call from 20 on, so the
                      result of any uniform call cap is known too
  RESET_WITH_DIGEST   on a copy: code edits kept, conversation cleared, a digest made by a program (git status, git
                      diff --stat, last 30 lines of the latest test output; at most 2,000 characters) is the only
                      thing carried over; the graph is entered again at the node it was in, up to call 54
  FORK_JOIN           two branches of 17 calls, each on its own copy.  A: edits kept, the last five turns of the
                      conversation kept, asked to refine the patch, temperature 0.4.  B: repository restored to its
                      initial state, only the list of edited files and the last error carried over, asked for another
                      root cause, temperature 0.7, graph entered at its start.  A program picks the patch: all
                      visible tests pass, else the higher visible pass ratio, else fewer changed lines.  No model call.
  EARLY_STOP          the diff at call 20 is submitted (it is graded; the decision rule uses p = 0 for it as specified)

Nothing in this module reads a grade before it is stored, and the features use the run up to call 20 only.
"""
from __future__ import annotations

import asyncio
import copy
import re
from dataclasses import asdict, replace

from . import prompts as P
from .check import restore_protected, visible_failures
from .executor import ACTION, Budget, Episode, NodeLog, episode_id
from .online import Capture, OContext, Run, _drive, clone_workspace, diff_stats, read_diff, run_base

T_C, B_MAX, HALF = 20, 54, 17
# Late-checkpoint diagnostic (added after Gate 4; the frozen protocol runs with none of these set):
#   HG_RB_TC / HG_RB_BMAX move the checkpoint and the budget, HG_RB_NOFORK=1 runs CONTINUE and RESET_WITH_DIGEST only.
import os as _os
T_C, B_MAX = int(_os.environ.get("HG_RB_TC", T_C)), int(_os.environ.get("HG_RB_BMAX", B_MAX))
NO_FORK = _os.environ.get("HG_RB_NOFORK", "") == "1"
DIGEST_CHARS = 2000                         # about 500 tokens
TEST_WORDS = re.compile(r"\bpytest\b|\bunittest\b|\btox\b|\bnose|hg-check|runtests|manage\.py test")

RESET_PROMPT = """Your earlier conversation about this task was cleared. Your edits are still in the repository.
State of the work, produced by a program:

{digest}

Go on from this state and fix the task."""

FORK_A_PROMPT = """You have {n} responses left. Refine the patch that is already in the repository: fix the remaining
errors instead of starting over."""

FORK_B_PROMPT = """An earlier attempt at this task did not succeed and was discarded: the repository is back in its
initial state. That attempt edited: {files}. Its last error was:

{error}

Assume its diagnosis was wrong. Locate the bug from a different root-cause hypothesis and fix it. You have {n}
responses."""


def last_test_output(messages: list[dict]) -> str:
    """The latest test output in a conversation: the check node's failure text or the output of a test command."""
    for i in range(len(messages) - 1, 0, -1):
        m, prev = messages[i], messages[i - 1]
        if m["role"] != "user":
            continue
        if "test(s)" in m["content"] and "fail" in m["content"]:
            return m["content"]
        cmd = ACTION.findall(prev["content"]) if prev["role"] == "assistant" else []
        if cmd and TEST_WORDS.search(cmd[0]):
            return m["content"]
    return ""


def tail_lines(text: str, n: int) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


async def make_digest(ws, messages: list[dict]) -> str:
    ex = lambda cmd: asyncio.to_thread(ws.execute, cmd, 120)
    status = (await ex("git status --short | head -n 15"))["output"].strip()
    stat = (await ex(f"git -c core.fileMode=false diff --stat {ws.init_sha} | tail -n 12"))["output"].strip()
    test = tail_lines(last_test_output(messages), 30)
    head = f"$ git status --short\n{status or '(clean)'}\n\n$ git diff --stat\n{stat or '(no changes)'}\n\nLatest test output (last 30 lines):\n"
    return head + (test or "(no test was run)")[-max(DIGEST_CHARS - len(head), 200):]


def _branch_ctx(task, ws, llm, budget, eid, baseline, cap: Capture, marks=()) -> OContext:
    ctx = OContext(task, ws, llm, budget, eid, baseline, marks=marks)
    ctx.calls, ctx.tokens = cap.at, list(cap.tokens)
    ctx.agent_done, ctx.last_prompt, ctx.max_prompt = cap.agent_done, cap.last_prompt, cap.max_prompt
    ctx.trace = copy.deepcopy(cap.trace)
    return ctx


def _program_step(ctx: OContext, ep: Episode, name: str, text: str, summary: str) -> None:
    """A step done by a program before the graph goes on: it writes ``text`` into the conversation; no model call."""
    log = NodeLog(name, "program", 1, outcome="next", summary=summary)
    ctx.log, ctx.node = log, name
    ctx.say(text)
    ep.node_logs.append(asdict(log))
    ep.path.append(name)
    ctx.nodes_done += 1


async def _none():
    return None


async def run_reset(graph, task, cap: Capture, llm, seed, model, baseline=None, grade=None) -> Run:
    """RESET_WITH_DIGEST on ``cap.ws`` (pass a copy)."""
    eid = episode_id(graph.name, task["instance_id"], seed, model) + "#reset"
    ep = Episode(eid, graph.name, task["instance_id"], seed, model)
    ctx = _branch_ctx(task, cap.ws, llm, Budget(model_calls=B_MAX, wall_s=21600), eid, baseline or _none, cap)
    ctx.state = copy.deepcopy(cap.state)
    visits = dict(cap.visits)
    visits[cap.node] -= 1                               # entered again as the same visit: the retries left are kept
    ctx.visits = visits
    try:
        digest = await make_digest(cap.ws, cap.messages)
    except Exception as e:
        ep.status, ep.error = "engine_error", f"digest: {type(e).__name__}: {e}"[:800]
        return Run(ep, origin=cap.at, origin_events_n=cap.events_n)
    _program_step(ctx, ep, "reset_digest", RESET_PROMPT.format(digest=digest), f"digest {len(digest)} chars")
    run = await _drive(graph, ctx, ep, visits, cap.node, grade, restart=False)
    run.origin, run.origin_events_n = cap.at, cap.events_n
    return run


async def visible_score(ws, base: set | None, task: dict) -> dict:
    """What the selector sees of a branch: the visible suite on its final tree.  No grade, no model call."""
    diff = await asyncio.to_thread(read_diff, ws)
    st = diff_stats(diff)
    out = {"changed_lines": st["added"] + st["removed"], "empty": not diff.strip(), "pass_all": False, "ratio": -1.0}
    if out["empty"] or base is None:
        return out
    await restore_protected(ws)
    now = await visible_failures(ws)
    if now is None:
        out["ratio"] = 0.0
        return out
    new = now - base
    total = max(len(task.get("FAIL_TO_PASS") or []) + len(task.get("PASS_TO_PASS") or []), 1)
    out["failing"] = len(new)
    out["ratio"] = 1.0 - min(len(new), total) / total
    out["pass_all"] = not new
    return out


def select(a: dict, b: dict) -> str:
    """'A' or 'B' by the test gate: passes all, then pass ratio, then fewer changed lines (A on a full tie)."""
    ka = (a["pass_all"], a["ratio"], -a["changed_lines"])
    kb = (b["pass_all"], b["ratio"], -b["changed_lines"])
    return "B" if kb > ka else "A"


async def run_fork_join(graph, task, cap: Capture, llm_a, llm_b, seed, model, baseline=None, grade=None) -> dict:
    """FORK_JOIN from the capture (each branch on its own copy; ``cap.ws`` itself is not touched)."""
    base_eid = episode_id(graph.name, task["instance_id"], seed, model)
    budget = Budget(model_calls=cap.at + HALF, wall_s=21600)
    runs, scores, closers = {}, {}, []
    try:
        base = await (baseline or _none)()
        # branch A: edits kept, the last five turns kept
        ws_a = await asyncio.to_thread(clone_workspace, cap.ws)
        closers.append(ws_a)
        ep = Episode(base_eid + "#forkA", graph.name, task["instance_id"], seed, model)
        ctx = _branch_ctx(task, ws_a, llm_a, budget, ep.episode_id, baseline or _none, cap)
        ctx.state = copy.deepcopy(cap.state)
        tail = cap.messages[len(ctx.head):][-10:]
        while tail and tail[0]["role"] != "assistant":   # the kept turns start with a response, so roles alternate
            tail = tail[1:]
        ctx.messages = [dict(m) for m in ctx.head] + copy.deepcopy(tail)
        visits = dict(cap.visits)
        visits[cap.node] -= 1
        ctx.visits = visits
        _program_step(ctx, ep, "fork_a", FORK_A_PROMPT.format(n=HALF), f"{len(tail)} messages kept")
        runs["A"] = await _drive(graph, ctx, ep, visits, cap.node, grade, restart=False)
        if runs["A"].episode.status == "ok":
            scores["A"] = await visible_score(ws_a, base, task)
        # branch B: repository restored, a short failure digest only
        ws_b = await asyncio.to_thread(clone_workspace, cap.ws)
        closers.append(ws_b)
        files = (await asyncio.to_thread(ws_b.execute, f"git diff --name-only {ws_b.init_sha} | head -n 10",
                                         120))["output"].split()
        r = await asyncio.to_thread(ws_b.restore)
        if not isinstance(r, dict) or r.get("returncode") != 0 or r.get("timed_out"):
            raise RuntimeError(f"branch B: restoring the repository failed ({r})"[:300])
        # clean means: no difference from the initial commit (whatever HEAD is now) and no untracked file
        chk = (await asyncio.to_thread(ws_b.execute, f"git -c core.fileMode=false diff --quiet {ws_b.init_sha}; echo D=$?; "
                                       f"echo U=$(git ls-files --others --exclude-standard | wc -l)", 120))["output"]
        if "D=0" not in chk.split() or "U=0" not in chk.split():
            raise RuntimeError(f"branch B: the repository is not in its initial state ({chk.strip()[:120]})")
        ep = Episode(base_eid + "#forkB", graph.name, task["instance_id"], seed, model)
        ctx = _branch_ctx(task, ws_b, llm_b, budget, ep.episode_id, baseline or _none, cap)
        error = tail_lines(last_test_output(cap.messages), 12)[-900:] or "(no test was run)"
        _program_step(ctx, ep, "fork_b", FORK_B_PROMPT.format(files=", ".join(files) or "(no file)", error=error, n=HALF),
                      f"{len(files)} files named")
        runs["B"] = await _drive(graph, ctx, ep, {}, graph.entry, grade, restart=False)
        if runs["B"].episode.status == "ok":
            scores["B"] = await visible_score(ws_b, base, task)
    except Exception as e:
        return {"status": "engine_error", "error": f"{type(e).__name__}: {e}"[:800],
                "runs": {k: v.to_dict() for k, v in runs.items()}, "scores": scores}
    finally:
        for w in closers:
            await asyncio.to_thread(w.close)
    bad = [k for k, v in runs.items() if v.episode.status != "ok"]
    if bad:
        return {"status": "engine_error", "error": f"branch {bad[0]}: {runs[bad[0]].episode.error[:600]}",
                "runs": {k: v.to_dict() for k, v in runs.items()}, "scores": scores}
    pick = select(scores["A"], scores["B"])
    own = lambda r, k: r.total[k] - (cap.at if k == "model_calls" else cap.tokens[0 if k == "prompt_tokens" else 1])
    total = {k: (cap.at if k == "model_calls" else cap.tokens[0 if k == "prompt_tokens" else 1]) + own(runs["A"], k) + own(runs["B"], k)
             for k in ("model_calls", "prompt_tokens", "completion_tokens")}
    return {"status": "ok", "error": "", "selected": pick, "resolved": bool(runs[pick].episode.resolved),
            "scores": scores, "total": total, "runs": {k: v.to_dict() for k, v in runs.items()}}


async def run_unit(graph, task, ws, llm, llm_a, llm_b, seed, model, baseline, grade) -> dict:
    """Prefix + CONTINUE on ``ws``, then RESET_WITH_DIGEST and FORK_JOIN from the copy taken at call 20.
    A failed branch is tried once more from the untouched copy; the base run is never drawn again for it."""
    base = await run_base(graph, task, ws, llm, seed, model, Budget(model_calls=B_MAX, wall_s=21600), baseline, grade,
                          marks=range(T_C, B_MAX), forks=(T_C,), estimates=False)
    rec = {"base": base.to_dict(), "routed": False, "status": "ok", "error": "", "attempts": {"reset": 0, "fork": 0}}
    cap = base.captures.get(T_C)
    try:
        if base.episode.status != "ok":
            rec["status"], rec["error"] = "base_error", base.episode.error[:1500]
            return rec
        if cap is None:
            return rec                                    # the run ended by call 20: nothing to route
        rec["routed"] = True

        async def reset():
            for _ in range(2):
                rec["attempts"]["reset"] += 1
                w = await asyncio.to_thread(clone_workspace, cap.ws)
                try:
                    r = await run_reset(graph, task, replace(cap, ws=w), llm, seed, model, baseline, grade)
                finally:
                    await asyncio.to_thread(w.close)
                if r.episode.status == "ok":
                    break
            return r.to_dict()

        async def fork():
            for _ in range(2):
                rec["attempts"]["fork"] += 1
                f = await run_fork_join(graph, task, cap, llm_a, llm_b, seed, model, baseline, grade)
                if f["status"] == "ok":
                    break
            return f
        if NO_FORK:
            rec["reset"] = await reset()
            if rec["reset"]["status"] != "ok":
                rec["status"], rec["error"] = "branch_missing", f"reset: {rec['reset'].get('error', '')[:300]}"
            return rec
        rec["reset"], rec["fork"] = await asyncio.gather(reset(), fork())
        if rec["reset"]["status"] != "ok" or rec["fork"]["status"] != "ok":
            rec["status"] = "branch_missing"
            rec["error"] = f"reset: {rec['reset'].get('error', '')[:300]} | fork: {rec['fork'].get('error', '')[:300]}"
        return rec
    finally:
        if cap is not None:
            await asyncio.to_thread(cap.ws.close)


# ---- the eight features at call 20 -------------------------------------------------------------------------------

FEATURES = ["has_edited_code", "diff_lines_total", "test_runs_cnt", "last_test_pass_ratio", "test_progress_delta",
            "repeat_action_ratio", "same_error_streak", "tokens_used_at_tc"]
_COUNT = re.compile(r"(\d+) (passed|failed|errors?)\b")
_CHECK_FAIL = re.compile(r"(\d+) test\(s\)")


def _ratio_of_output(text: str) -> float | None:
    found = {}
    for n, what in _COUNT.findall(text[-1500:]):
        found[what.rstrip("s") if what.startswith("error") else what] = int(n)
    total = sum(found.values())
    return found.get("passed", 0) / total if total else None


def _norm_last_line(text: str) -> str:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    last = lines[-1] if lines else ""
    return re.sub(r"0x[0-9a-f]+|\d+", "N", last)[:200]


def features(base: dict, n_tests: int) -> dict:
    """The eight features of AGENTS.md section 5 from a stored base run, using nothing after call T_C.
    ``n_tests`` = number of tests the task lists (failing and passing), known before the run."""
    from .swe.grading import is_test_path, touched_files
    snap = base["snaps"][str(T_C)]
    events = base["events"][:snap["events_n"]]
    files = touched_files(snap["diff"]) if snap["diff"].strip() else []
    ratios, runs, commands, errors = [], 0, [], []
    for i, e in enumerate(events):
        if e["role"] == "harness" and e.get("node") == "check":
            runs += 1
            m = _CHECK_FAIL.search(e["content"])
            ratios.append(1.0 - min(int(m.group(1)), n_tests) / max(n_tests, 1) if m else 0.0)
        elif e["role"] == "command":
            commands.append(e["content"])
            obs = events[i + 1] if i + 1 < len(events) and events[i + 1]["role"] == "observation" else None
            if obs is not None and obs.get("rc"):
                errors.append(_norm_last_line(obs["content"]))
            elif obs is not None:
                errors.append(None)
            if TEST_WORDS.search(e["content"]):
                runs += 1
                r = _ratio_of_output(obs["content"]) if obs is not None else None
                if r is not None:
                    ratios.append(r)
    last10 = commands[-10:]
    streak = 0
    for line in reversed(errors):
        if line is None or (streak and line != last):
            break
        last, streak = line, streak + 1
    return {"has_edited_code": int(any(not is_test_path(f) for f in files)),
            "diff_lines_total": snap["added"] + snap["removed"],
            "test_runs_cnt": runs,
            "last_test_pass_ratio": ratios[-1] if ratios else -1.0,
            "test_progress_delta": ratios[-1] - ratios[0] if len(ratios) >= 2 else 0.0,
            "repeat_action_ratio": 1.0 - len(set(last10)) / len(last10) if last10 else 0.0,
            "same_error_streak": streak,
            "tokens_used_at_tc": snap["prompt_tokens"] + snap["completion_tokens"]}
