"""Walk a harness graph on one AppWorld task: prompts, node handlers and the stored record.

The three graphs share one conversation format, the same task text, the same documentation (a list of every API
with a one-line description in the first message; the full documentation of the APIs the model asks for in the
``docs`` node; the documentation app stays callable from code) and the same API permissions.  They differ in when the
model sees what its code did.  Every model call of every node counts against the same call and token caps; when a cap
is reached the world is graded as it stands.  No node receives anything from the grader.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import traceback
from dataclasses import asdict, dataclass, field

from ..executor import EpisodeStop, NodeLog, stable_int
from ..graph import END, Graph, Node
from ..llm import FRAME_TOKENS, LLM, ContextExceeded, SpendCapReached, token_bound

CODE = re.compile(r"```python[ \t]*\n(.*?)\n?```", re.S)
BYPASS = re.compile(r"__import__|__builtins__|__subclasses__|ground_truth|evaluation\.py|compiled_solution|getattr\(\s*__")
MAX_DOCS, OBS_CHARS = 20, 6000

SYSTEM = ("You are an assistant who completes a task on behalf of your supervisor by writing Python code. "
          "The code runs in a Python shell that holds an `apis` object: `apis.<app_name>.<api_name>(**parameters)` calls an "
          "app API and returns its JSON response as a Python object.")
TASK = """Your supervisor: {first_name} {last_name}, email {email}, phone {phone_number}.
Current date and time: {datetime}.

Task: {instruction}

How to work:
- Code you send is executed in a stateful shell (variables persist). You see only what your code prints.
- An API call that fails raises an exception; you get the traceback.
- Most apps need an access token: read the supervisor's account passwords with `apis.supervisor.show_account_passwords()` and call the app's `login` API.
- Results that span pages are returned one page at a time (`page_index`).
- Detailed documentation of an API: `print(apis.api_docs.show_api_doc(app_name='...', api_name='...'))`.
- When the task is done, call `apis.supervisor.complete_task()`. If the task asks a question, pass the answer: `apis.supervisor.complete_task(answer=...)` (a number, a name, or a comma-separated list; no explanation). If the task cannot be done, call `apis.supervisor.complete_task(status="fail")`.
- Act only as the task asks; do not change anything else in the supervisor's accounts.
- Use only the Python standard library and the `apis` object.

Apps:
{apps}

APIs (app.api: description):
{apis}"""
DOCS = ("Before you start: list the APIs whose detailed documentation you want to read, one `app_name.api_name` per line, "
        f"at most {MAX_DOCS}. Reply with the list only.")
DOCS_GIVEN = "Documentation of the APIs you asked for:\n\n{docs}"
STEP = ("Now work on the task step by step. In each reply write a short thought and then exactly one code block:\n"
        "```python\n<code>\n```\nYou will get its output and can then send the next block.")
PLAN = ("First write a plan, without code: the operations needed in order, which API serves each, and which result each "
        "operation depends on. Keep it under 250 words.")
PLAN_FOLLOW = "Now carry out the plan."
WRITE = ("Write ONE complete Python program that carries out the entire task from start to finish, including the final "
         "`apis.supervisor.complete_task(...)` call. The program runs in one piece: you will not see intermediate results, so let "
         "the program itself read what it needs and decide. Reply with a short thought and exactly one code block:\n"
         "```python\n<program>\n```")
REWRITE = ("Your program stopped with an error. The effects of the statements that ran before the error remain in the apps. "
           "Its output and the error:\n\n{output}\n\nWrite a new complete program that finishes the task from the current state. "
           "Reply with a short thought and exactly one code block.")
FORMAT_ERROR = "Your reply must contain exactly one ```python code block (found {n}). Send it again."
# nine-graph extension (EXPERIMENT_PLAN.md, 2026-12-08)
COMPACT = ("The conversation is getting long and will be replaced by your summary. Write that summary now, for yourself: (1) what you "
           "learned (ids, values, API behaviour, access tokens are still in the shell's variables), (2) what you already changed in the apps, "
           "(3) what remains to be done. Be specific and complete; at most 25 lines. Do not write code in this response.")
COMPACTED = "Summary of your work so far (the shell and its variables are unchanged):\n{summary}"
REVIEW = ("Review phase: the task is not final yet. Re-read the task and list every requirement. For each one, read the current state back "
          "through the APIs and confirm it (right items, right values, nothing else changed, the requested answer if any). Fix whatever is "
          "wrong. When every point is confirmed, call `apis.supervisor.complete_task(...)` again, with the answer if the task asks for one.")
JUDGE = """You are auditing a finished run of an assistant that acts for a user through app APIs.

Task given by the user:
{instruction}

Transcript of the run (the assistant's messages and the outputs of its code; long parts are cut):
{transcript}

Decide whether the task was fully and correctly completed: every requested change was made with the right values and
on the right items, nothing else was changed, a requested answer was given, the run reached a clear end without an
unresolved error, and no step rests on a guess that the outputs do not support.

Reply with at most four sentences of reasons and then a last line that is exactly `verdict: COMPLETED` or `verdict: NOT_COMPLETED`."""
JUDGE_FAILED = ("An automatic review of your run did not accept it.\n\n{feedback}\n\nThe task is open again. Fix what is wrong and call "
                "`apis.supervisor.complete_task(...)` again when it is done.")
REFLECT = ("Before acting again, diagnose the failure in at most 6 sentences: what in your approach or your changes was wrong, and what "
           "you will do differently. Do not write code in this response.")
RESET = ("A previous attempt at this task was stopped and discarded. The apps are back in their original state and the shell is new "
         "(no variables, no access tokens).\n\nWhat went wrong in that attempt:\n{lesson}")
J_HEAD, J_TAIL, J_PIECE = 6000, 20000, 1500


@dataclass
class AWBudget:
    model_calls: int = 50
    total_tokens: int | None = None      # prompt plus completion tokens over the run; None while the cap is being calibrated
    wall_s: float = 3600.0
    max_tokens: int = 4096               # visible output allowed per call
    token_headroom: int = 4096           # what the client adds to it for hidden reasoning (OpenAIChat.token_headroom)
    max_format_errors: int = 3


@dataclass
class AWEpisode:
    episode_id: str
    graph: str
    task_id: str
    run: int
    model: str
    status: str = "ok"                   # ok | engine_error | spend_interrupted (the run's spend allowance ended: not scored, tried again)
    exit_reason: str = ""                # end | visit_cap | model_call_budget | token_budget | wall_time | context_exceeded | format_errors
    resolved: bool = False
    task_completed: bool = False         # the agent called complete_task
    grade: dict = field(default_factory=dict)
    path: list = field(default_factory=list)
    node_logs: list = field(default_factory=list)
    events: list = field(default_factory=list)
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    executions: int = 0
    guard_bypass_patterns: int = 0       # executed code that names a route around the environment's guard (reported, see env.py)
    compactions: int = 0
    resets: int = 0
    judge: list = field(default_factory=list)
    reset_declined: str = ""             # a restart was not started because its first call would not be sent (the reason)
    exec_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def episode_id(graph: str, task_id: str, run: int, model: str) -> str:
    return f"{model}/{graph}/{task_id}/r{run}"


class Ctx:
    def __init__(self, world, info: dict, llm: LLM, budget: AWBudget, eid: str):
        self.world, self.llm, self.budget, self.eid = world, llm, budget, eid
        apis = "\n".join(f"{app}.{a['name']}: {a['description']}" for app, lst in info["apis"].items() for a in lst)
        apps = "\n".join(f"{a['name']}: {a['description']}" for a in info["apps"])
        self.messages = [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": TASK.format(**info["supervisor"], datetime=info["datetime"],
                                                                 instruction=info["instruction"], apps=apps, apis=apis)}]
        self.known = {f"{app}.{a['name']}" for app, lst in info["apis"].items() for a in lst}
        self.state: dict = {}
        self.calls, self.t0, self.tokens = 0, time.perf_counter(), 0
        self.counted = (0, 0)                  # messages already counted by the provider, and their tokens
        self.events: list = []
        self.log: NodeLog | None = None
        self.completed = False
        self.executions = self.bypass = 0
        self._truncated = False
        self.instruction = info["instruction"]
        self.head: list = [dict(m) for m in self.messages]   # replaced at the end of the docs node
        self.reopened = False                # the run was sent back after a completion; the world's flag stays set
        self.last_prompt = 0
        self.compactions = self.resets = 0
        self.judge: list = []
        self.experiment = self.make_world = None

    async def reopen(self) -> None:
        """Send-back after a completion: the world's task record is made active again (worker op ``reopen``)."""
        r = await asyncio.to_thread(self.world.call, "reopen")
        if r.get("task_completed"):
            raise RuntimeError("the world still reports the task as completed after a reopen")
        self.completed, self.reopened = False, True

    def replace_conversation(self, text: str) -> None:
        self.messages = [dict(m) for m in self.head]
        self.counted, self.last_prompt = (0, 0), 0
        self.say(text)

    def cannot_afford(self, messages: list, max_tokens: int) -> str:
        """The stop reason a call with these messages would meet now, or '' when the call would be sent."""
        if self.calls >= self.budget.model_calls:
            return "model_call_budget"
        if self.budget.total_tokens is not None and (
                self.tokens + token_bound(messages) + max_tokens + self.budget.token_headroom > self.budget.total_tokens):
            return "token_budget"
        if time.perf_counter() - self.t0 > self.budget.wall_s:
            return "wall_time"
        return ""

    async def side_call(self, messages: list, max_tokens: int) -> str:
        """A model call outside the agent's conversation (the judge); same caps, usage and cost as any other call."""
        if self.calls >= self.budget.model_calls:
            raise EpisodeStop("model_call_budget")
        if self.budget.total_tokens is not None and (
                self.tokens + token_bound(messages) + max_tokens + self.budget.token_headroom > self.budget.total_tokens):
            raise EpisodeStop("token_budget")
        if time.perf_counter() - self.t0 > self.budget.wall_s:
            raise EpisodeStop("wall_time")
        self.calls += 1
        try:
            r = await self.llm.chat(messages, max_tokens=max_tokens, seed=stable_int(self.eid, self.calls), affinity=stable_int(self.eid, "judge"))
        except ContextExceeded:
            raise EpisodeStop("context_exceeded") from None
        l = self.log
        l.model_calls += 1
        l.prompt_tokens += r.prompt_tokens
        l.completion_tokens += r.completion_tokens
        l.cached_tokens += r.cached_tokens
        l.reasoning_tokens += r.reasoning_tokens
        l.cost_usd = round(l.cost_usd + r.cost_usd, 6)
        self.tokens += r.prompt_tokens + r.completion_tokens
        self.events.append({"node": l.node, "role": "judge", "content": r.text[:8000]})
        return r.text

    def say(self, text: str) -> None:
        if self.messages[-1]["role"] == "user":
            self.messages[-1]["content"] += "\n\n" + text
        else:
            self.messages.append({"role": "user", "content": text})
        self.events.append({"node": self.log.node, "role": "harness", "content": text[:8000]})

    async def ask(self, max_tokens: int | None = None) -> str:
        allow = max_tokens or self.budget.max_tokens
        stop = ""
        if self.calls >= self.budget.model_calls:
            stop = "model_call_budget"
        # the call is sent only if its prompt and the largest completion it may return still fit under the cap
        elif self.budget.total_tokens is not None and (
                self.tokens + self.next_prompt_bound() + allow + self.budget.token_headroom > self.budget.total_tokens):
            stop = "token_budget"
        elif time.perf_counter() - self.t0 > self.budget.wall_s:
            stop = "wall_time"
        if stop:
            await self.undo_restart(stop)                  # a restart whose first call is not sent did not happen
            raise EpisodeStop(stop)
        self.calls += 1
        await self.confirm_restart()                       # the first call of a new attempt is sent: the earlier world goes
        try:
            r = await self.llm.chat(self.messages, max_tokens=allow,
                                    seed=stable_int(self.eid, self.calls), affinity=stable_int(self.eid))
        except ContextExceeded:
            raise EpisodeStop("context_exceeded") from None
        l = self.log
        l.model_calls += 1
        l.prompt_tokens += r.prompt_tokens
        l.completion_tokens += r.completion_tokens
        l.cached_tokens += r.cached_tokens
        l.reasoning_tokens += r.reasoning_tokens
        l.cost_usd = round(l.cost_usd + r.cost_usd, 6)
        l.truncated += int(r.truncated)
        self.tokens += r.prompt_tokens + r.completion_tokens
        self.last_prompt = r.prompt_tokens
        self._truncated = r.truncated
        self.messages.append({"role": "assistant", "content": r.text})
        self.counted = (len(self.messages), r.prompt_tokens + r.completion_tokens)
        self.events.append({"node": l.node, "role": "model", "content": r.text[:8000], "truncated": r.truncated})
        return r.text

    async def confirm_restart(self) -> None:
        prior = self.state.pop("_prior", None)
        if prior is not None:
            await asyncio.to_thread(prior["world"].kill)

    async def undo_restart(self, reason: str) -> None:
        """Back to the world a pending restart was about to replace; its completion (reopened by the judge) stands."""
        prior = self.state.pop("_prior", None)
        if prior is None:
            return
        await asyncio.to_thread(self.world.kill)
        self.world, self.experiment = prior["world"], prior["experiment"]
        self.completed, self.reopened = prior["completed"], prior["reopened"]
        self.resets -= 1
        self.state["attempt_from"] = prior["attempt_from"]
        self.state["reset_declined"] = reason

    def next_prompt_bound(self) -> int:
        """Upper bound on the prompt tokens of the next call: what the provider counted for the conversation up to
        its last reply (prompt and completion; the completion count includes reasoning that is not sent again), the
        framing of that reply as a message of the next prompt, and a byte bound on the messages added since."""
        n, tokens = self.counted
        return tokens + (FRAME_TOKENS if n else 0) + token_bound(self.messages[n:])

    async def code(self) -> str:
        """One reply that holds exactly one code block (asked again on a format error)."""
        bad = 0
        while True:
            blocks = CODE.findall(await self.ask())
            if len(blocks) == 1:
                return blocks[0]
            bad += 1
            if bad >= self.budget.max_format_errors:
                raise EpisodeStop("format_errors")
            self.say(FORMAT_ERROR.format(n=len(blocks)))

    async def run(self, code: str) -> str:
        out = await asyncio.to_thread(self.world.execute, code)
        self.executions += 1
        self.bypass += bool(BYPASS.search(code))
        self.log.commands += 1
        self.completed = self.completed or bool(out["task_completed"])
        text = out["output"]
        if len(text) > OBS_CHARS:
            text = text[: OBS_CHARS // 2] + f"\n... [{len(text) - OBS_CHARS} characters left out] ...\n" + text[-OBS_CHARS // 2:]
        self.events.append({"node": self.log.node, "role": "command", "content": code[:6000]})
        self.events.append({"node": self.log.node, "role": "observation", "content": text, "failed": out["output"].startswith("Execution failed")})
        return text


async def _docs(ctx: Ctx, node: Node, visit: int):
    ctx.say(DOCS)
    names = []
    for line in (await ctx.ask(max_tokens=600)).splitlines():
        name = line.strip().strip("`-* ").split()[0] if line.strip().strip("`-* ") else ""
        if name in ctx.known and name not in names:
            names.append(name)
    names = names[:MAX_DOCS]
    docs = (await asyncio.to_thread(ctx.world.call, "docs", apis=names))["docs"] if names else {}
    ctx.say(DOCS_GIVEN.format(docs="\n\n".join(f"## {n}\n{d.strip()}" for n, d in docs.items()) or "(none requested)"))
    ctx.head = [dict(m) for m in ctx.messages]
    return "next", f"{len(names)} api docs"


async def _execute(ctx: Ctx, node: Node, visit: int):
    ctx.say(STEP)
    steps = 0
    threshold = node.params.get("compact_at")
    while not ctx.completed:
        if threshold and ctx.last_prompt > threshold:
            ctx.last_prompt = 0
            return "context_high", f"{steps} steps, prompt over {threshold}"
        out = await ctx.run(await ctx.code())
        steps += 1
        ctx.messages.append({"role": "user", "content": "Output:\n```\n" + out + "\n```"})
    return "done", f"{steps} steps"


async def _plan(ctx: Ctx, node: Node, visit: int):
    ctx.say(PLAN)
    ctx.state["plan"] = await ctx.ask(max_tokens=800)
    ctx.say(PLAN_FOLLOW)
    return "next", f"plan {len(ctx.state['plan'])} chars"


async def _write(ctx: Ctx, node: Node, visit: int):
    ctx.say(WRITE)
    ctx.state["program"] = await ctx.code()
    return "next", f"program {len(ctx.state['program'])} chars"


async def _run(ctx: Ctx, node: Node, visit: int):
    out = await ctx.run(ctx.state["program"])
    ctx.state["feedback"] = out
    failed = ctx.events[-1]["failed"]
    return ("error" if failed else "ok"), ("execution error" if failed else "ran to the end")


async def _rewrite(ctx: Ctx, node: Node, visit: int):
    ctx.say(REWRITE.format(output=ctx.state["feedback"]))
    ctx.state["program"] = await ctx.code()
    return "next", f"program {len(ctx.state['program'])} chars"


def judge_transcript(events: list) -> str:
    parts = []
    for e in events:
        if e.get("node") == "docs" or e.get("role") in ("command", "harness", "judge"):
            continue
        c = e.get("content", "")
        if len(c) > J_PIECE:
            c = c[:J_PIECE] + f"\n[... {len(c) - J_PIECE} characters cut]"
        parts.append(("ASSISTANT" if e["role"] == "model" else "OUTPUT") + ":\n" + c)
    t = "\n\n".join(parts)
    if len(t) > J_HEAD + J_TAIL:
        t = t[:J_HEAD] + f"\n\n[... {len(t) - J_HEAD - J_TAIL} characters of the middle cut ...]\n\n" + t[-J_TAIL:]
    return t


async def _compact(ctx: Ctx, node: Node, visit: int):
    before = ctx.last_prompt
    ctx.say(COMPACT)
    summary = await ctx.ask(max_tokens=1200)
    ctx.replace_conversation(COMPACTED.format(summary=summary))
    ctx.compactions += 1
    return "next", f"prompt was {before} tokens"


async def _review(ctx: Ctx, node: Node, visit: int):
    await ctx.reopen()
    ctx.say(REVIEW)
    return "next", "reopened for review"


async def _judge(ctx: Ctx, node: Node, visit: int):
    text = await ctx.side_call([{"role": "user", "content": JUDGE.format(instruction=ctx.instruction, transcript=judge_transcript(ctx.events[ctx.state.get("attempt_from", 0):]))}],
                               max_tokens=600)
    v = re.findall(r"verdict:\s*`?(NOT_COMPLETED|COMPLETED)", text)
    if not v:
        # No verdict line could be read.  The rule is fixed in the graph (``on_unparsed``, default ``pass``: the
        # completion stands) and the record says that the rule, not a verdict, decided.
        rule = node.params.get("on_unparsed", "pass")
        if rule not in ("pass", "fail"):
            raise ValueError(f"on_unparsed must be pass or fail, got {rule!r}")
        ctx.judge.append({"verdict": "UNPARSED", "fallback": rule, "text": text[:1500]})
        if rule == "pass":
            return "pass", "UNPARSED, completion kept by rule"
        ctx.state["feedback"] = text.strip()[:1500]
        await ctx.reopen()
        ctx.say(JUDGE_FAILED.format(feedback=ctx.state["feedback"]))
        return "fail", "UNPARSED, sent back by rule"
    ctx.judge.append({"verdict": v[-1], "fallback": "", "text": text[:1500]})
    if v[-1] == "COMPLETED":
        return "pass", "COMPLETED"
    ctx.state["feedback"] = re.sub(r"\n?\s*verdict:.*$", "", text, flags=re.S).strip()[:1500]
    await ctx.reopen()
    ctx.say(JUDGE_FAILED.format(feedback=ctx.state["feedback"]))
    return "fail", "NOT_COMPLETED"


async def _reflect(ctx: Ctx, node: Node, visit: int):
    ctx.say(REFLECT)
    ctx.state["lesson"] = await ctx.ask(max_tokens=500)
    return "next", f"lesson {len(ctx.state['lesson'])} chars"


async def _reset(ctx: Ctx, node: Node, visit: int):
    # The earlier world is discarded only when the first call of the new attempt is sent.  The question is asked before
    # the new world is built (if the answer is no, nothing is built).  Then the new world is put in place with the
    # earlier one kept aside: `Ctx.ask` discards the earlier world when it sends the first call, and puts it back if
    # that call is not sent.  A run that stops there is graded on the earlier world with its completion restored.
    text = RESET.format(lesson=ctx.state.get("lesson") or ctx.state["feedback"])
    stop = ctx.cannot_afford([dict(m) for m in ctx.head] + [{"role": "user", "content": text + "\n\n" + STEP}], ctx.budget.max_tokens)
    if stop:
        ctx.state["reset_declined"] = stop
        raise EpisodeStop(stop)
    experiment = f"{ctx.experiment.split('__b')[0]}__b{ctx.resets + 1}"
    world = await asyncio.to_thread(ctx.make_world, ctx.task_id, experiment)
    ctx.state["_prior"] = {"world": ctx.world, "experiment": ctx.experiment, "completed": ctx.completed, "reopened": ctx.reopened,
                           "attempt_from": ctx.state.get("attempt_from", 0)}
    ctx.resets += 1
    ctx.experiment, ctx.world = experiment, world
    ctx.completed = ctx.reopened = False
    ctx.state["attempt_from"] = len(ctx.events)           # a later judge reads the new attempt only
    ctx.replace_conversation(text)
    return "next", "fresh world, conversation cleared"


HANDLERS = {"aw_docs": _docs, "aw_execute": _execute, "aw_plan": _plan, "aw_write": _write, "aw_run": _run, "aw_rewrite": _rewrite,
            "aw_compact": _compact, "aw_review": _review, "aw_judge": _judge, "aw_reflect": _reflect, "aw_reset": _reset}


async def run_episode(graph: Graph, task_id: str, run: int, llm: LLM, model: str, budget: AWBudget, make_world, grade) -> AWEpisode:
    """``make_world(task_id, experiment)`` gives an isolated world; ``grade(task_id, experiment)`` grades the closed world.
    Whatever ends the run, the record keeps the events and the usage up to that point."""
    eid = episode_id(graph.name, task_id, run, model)
    ep = AWEpisode(eid, graph.name, task_id, run, model)
    experiment = re.sub(r"[^A-Za-z0-9_.-]", "_", f"hg__{model}__{graph.name}__r{run}")
    world = ctx = None
    try:
        world = await asyncio.to_thread(make_world, task_id, experiment)
        info = await asyncio.to_thread(world.call, "info")
        ctx = Ctx(world, info, llm, budget, eid)
        ctx.experiment, ctx.make_world, ctx.task_id = experiment, make_world, task_id
        visits: dict[str, int] = {}
        name = graph.entry
        try:
            while name != END:
                node = graph.nodes[name]
                if visits.get(name, 0) >= node.max_visits:
                    ep.exit_reason = "visit_cap"
                    break
                visits[name] = visits.get(name, 0) + 1
                log = NodeLog(name, node.type, visits[name])
                ctx.log = log
                t = time.perf_counter()
                try:
                    log.outcome, log.summary = await HANDLERS[node.type](ctx, node, visits[name])
                finally:
                    log.latency_s = round(time.perf_counter() - t, 3)
                    ep.node_logs.append(asdict(log))
                    ep.path.append(name)
                name = graph.next_node(name, log.outcome)
            else:
                ep.exit_reason = "end"
        except EpisodeStop as stop:
            ep.exit_reason = str(stop)
            ep.node_logs[-1]["outcome"] = "stopped:" + str(stop)
        await ctx.undo_restart("no_call_after_restart")       # the walk ended between a restart and its first call
        ep.exec_s = round(time.perf_counter() - ctx.t0, 3)
        world = ctx.world                                     # a restart replaced the world
        if ctx.reopened and not ctx.completed:                # sent back and stopped before a new completion: the earlier one stands
            await asyncio.to_thread(world.call, "restore")
        await asyncio.to_thread(world.close)                  # saves the databases; the world is graded as it stands
        ep.grade = await asyncio.to_thread(grade, task_id, ctx.experiment)
        ep.resolved = bool(ep.grade.get("success"))
    except SpendCapReached as e:
        ep.status, ep.error = "spend_interrupted", str(e)[:300]
    except Exception as e:
        ep.status, ep.error = "engine_error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    finally:
        if ctx is not None:
            world = ctx.world
        if ctx is not None and ctx.state.get("_prior"):       # an error between a restart and its first call: both worlds go
            ctx.state.pop("_prior")["world"].kill()
        if world is not None and ep.status != "ok":
            world.kill()
        if ctx is not None:
            ep.compactions, ep.resets, ep.judge = ctx.compactions, ctx.resets, ctx.judge
            ep.reset_declined = ctx.state.get("reset_declined", "")
            ep.events, ep.task_completed = ctx.events, ctx.completed
            ep.executions, ep.guard_bypass_patterns = ctx.executions, ctx.bypass
    ep.model_calls = sum(l["model_calls"] for l in ep.node_logs)
    ep.prompt_tokens = sum(l["prompt_tokens"] for l in ep.node_logs)
    ep.completion_tokens = sum(l["completion_tokens"] for l in ep.node_logs)
    ep.cached_tokens = sum(l["cached_tokens"] for l in ep.node_logs)
    ep.reasoning_tokens = sum(l["reasoning_tokens"] for l in ep.node_logs)
    ep.cost_usd = round(sum(l["cost_usd"] for l in ep.node_logs), 6)
    return ep
