"""PlanCraft episodes under a harness graph.  Nodes: ``pc_plan`` (one call writes the crafting steps, nothing is
executed), ``pc_assess`` (think / search, ends with a verdict) and ``pc_act`` (one action per call, executed by the
environment).  Edges are (source, target, outcome) triples from the graph file; outcomes: next, feasible, impossible,
crafted, declared, cap, format.  The model sees the target, the inventory and tool feedback only."""
import copy
import json
import random
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import yaml
from plancraft.environment.actions import MoveActionHandler, SmeltActionHandler, StopAction
from plancraft.environment.env import PlancraftEnvironment, target_and_inventory_to_text_obs
from plancraft.environment.search import gold_search_recipe

from ..llm import ContextExceeded, SpendCapReached

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = ("move", "smelt", "think", "search", "impossible")
MOVE, SMELT = MoveActionHandler(), SmeltActionHandler()
PLAN_ASK = ("Before acting, write the crafting steps you will take as a short numbered plan. Do not output an action in this message.")
PLAN_GO = "Now carry out the plan. Reply with one action per message."
ASSESS_ASK = ("First decide whether the target can be crafted from this inventory. In this phase you may only use `think: <thought>` and "
              "`search: <recipe name>`. When you have decided, reply with exactly `verdict: FEASIBLE` or `verdict: IMPOSSIBLE`.")
ASSESS_GO = "The target was judged feasible. Craft it now, one action per message. The `impossible` action is no longer available."
# nine-graph extension (EXPERIMENT_PLAN.md, 2026-12-08)
COMPACT = ("The conversation is getting long and will be replaced by your summary. Write that summary now, for yourself: (1) the recipes "
           "you found, (2) what you crafted or moved and why, (3) what remains to be done. At most 12 lines. Do not output an action in this message.")
COMPACTED = "Summary of your work so far:\n{summary}\n\nCurrent state:\n{obs}\n\nGo on, one action per message."
REVIEW = ("Review phase: your `impossible` answer is not final yet. Re-read the target, look up its recipe with `search` if you have not, and "
          "check each ingredient against the inventory, including ingredients you could craft or smelt first. Then either craft the target "
          "or reply `impossible: <reason>` again.")
JUDGE = """You are auditing a finished run of an agent in a crafting game. The agent had to craft the target from the inventory, or declare the task impossible when the target cannot be crafted from it.

First observation given to the agent:
{obs}

Transcript of the run (the agent's messages and the environment's replies):
{transcript}

The agent ended the run by declaring the task impossible. Decide whether the transcript supports that: the agent looked up the recipe, and some required ingredient is missing from the inventory and cannot be crafted or smelted from it.

Reply with one or two sentences of reasons and then a last line that is exactly `verdict: ACCEPT` or `verdict: REJECT`."""
JUDGE_FAILED = "An automatic review of your answer did not accept it.\n\n{feedback}\n\nGo on: craft the target, or reply `impossible: <reason>` again if it really cannot be crafted."
REFLECT = ("Before acting again, diagnose the failure in at most 6 sentences: what in your approach was wrong, and what you will do "
           "differently. Do not output an action in this message.")
REFLECT_GO = "Go on, one action per message."
RESET = ("A previous attempt at this task was stopped and discarded. The inventory is back in its original state.\n\n"
         "What went wrong in that attempt:\n{lesson}")


@dataclass
class PCBudget:
    model_calls: int = 30
    max_tokens: int = 1024
    max_format_errors: int = 3
    assess_calls: int = 5


def load_graphs(folder) -> dict:
    out = {}
    for f in sorted(Path(folder).glob("*.yaml")):
        g = yaml.safe_load(f.read_text())
        out[g["name"]] = g
    return out


def search_text(item: str) -> str:
    """The package's oracle recipe text, drawn with a seed that depends on the item only."""
    state = random.getstate()
    random.seed(zlib.crc32(item.encode()))
    try:
        return gold_search_recipe(item)
    finally:
        random.setstate(state)


def first_action(text: str, allowed) -> tuple[str, str] | None:
    for line in text.splitlines():
        m = re.match(r"\s*`?(\w+):\s*(.*)", line)
        if m and m.group(1) in allowed:
            return m.group(1), m.group(2).strip().rstrip("`").strip()
    return None


def crafted(inventory: dict, target: str) -> bool:
    return any(item["type"] == target and slot != 0 for slot, item in inventory.items())


def episode_id(model, graph, task, run):
    return f"{model}/{graph}/{task}/r{run}"


async def run_episode(llm, graph: dict, example, prompt: dict, budget: PCBudget, affinity: int = 0, seed: int | None = None) -> dict:
    """``seed``: when given, call number k of the episode is sent with seed + k (None: the provider's default sampling,
    as in the first PlanCraft panels)."""
    W = {"env": PlancraftEnvironment(copy.deepcopy(example.slotted_inventory), resolution="high")}     # the environment edits the dict it is given
    obs = W["env"].step()
    first_obs = target_and_inventory_to_text_obs(example.target, obs["inventory"])
    msgs = [prompt["system"], *prompt["example"], {"role": "user", "content": first_obs}]
    n0 = len(msgs)
    S = {"calls": 0, "pt": 0, "ct": 0, "cached": 0, "reason": 0, "usd": 0.0, "fmt": 0, "crafted": False, "declared": False, "path": [],
         "last_pt": 0, "obs": first_obs, "log": [], "compactions": 0, "judge": [], "resets": 0, "feedback": "", "lesson": ""}
    edges = {(s, o): t for s, t, o in graph["edges"]}

    def count(c):
        S["calls"] += 1; S["pt"] += c.prompt_tokens; S["ct"] += c.completion_tokens; S["cached"] += c.cached_tokens
        S["reason"] += c.reasoning_tokens; S["usd"] += c.cost_usd

    async def ask():
        c = await llm.chat(msgs, max_tokens=budget.max_tokens, affinity=affinity, seed=None if seed is None else seed + S["calls"])
        count(c)
        S["last_pt"] = c.prompt_tokens
        msgs.append({"role": "assistant", "content": c.text})
        S["log"].append(msgs[-1])
        return c.text

    def say(text):
        msgs.append({"role": "user", "content": text})
        S["log"].append(msgs[-1])

    def capped():
        return S["calls"] >= budget.model_calls

    async def compact(spec):
        if capped():
            return "cap"
        say(COMPACT)
        summary = await ask()
        S["last_pt"] = 0                                     # the size of the replaced conversation does not trigger again
        msgs[:] = msgs[:n0 - 1]
        say(COMPACTED.format(summary=summary, obs=S["obs"]))
        S["compactions"] += 1
        return "next"

    async def review(spec):
        S["declared"] = False                                # the declaration is withdrawn until the agent repeats it
        say(REVIEW)
        return "next"

    async def judge(spec):
        if capped():
            return "cap"
        body = "\n\n".join(("AGENT" if m["role"] == "assistant" else "ENVIRONMENT") + ":\n" + m["content"] for m in msgs[n0:])
        c = await llm.chat([{"role": "user", "content": JUDGE.format(obs=first_obs, transcript=body[-24000:])}], max_tokens=budget.max_tokens, affinity=affinity,
                           seed=None if seed is None else seed + S["calls"])
        count(c)
        v = re.findall(r"verdict:\s*`?(ACCEPT|REJECT)", c.text)
        if not v:
            # no verdict line could be read: the rule fixed in the graph decides (default: the declaration stands)
            rule = spec.get("on_unparsed", "pass")
            if rule not in ("pass", "fail"):
                raise ValueError(f"on_unparsed must be pass or fail, got {rule!r}")
            S["judge"].append({"verdict": "UNPARSED", "fallback": rule, "text": c.text[:1500]})
            if rule == "pass":
                return "pass"
            S["feedback"] = c.text.strip()[:1200]
            S["declared"] = False
            say(JUDGE_FAILED.format(feedback=S["feedback"]))
            return "fail"
        S["judge"].append({"verdict": v[-1], "fallback": "", "text": c.text[:1500]})
        if v[-1] == "ACCEPT":
            return "pass"
        S["feedback"] = re.sub(r"\n?\s*verdict:.*$", "", c.text, flags=re.S).strip()[:1200]
        S["declared"] = False
        say(JUDGE_FAILED.format(feedback=S["feedback"]))
        return "fail"

    async def reflect(spec):
        if capped():
            return "cap"
        say(REFLECT)
        S["lesson"] = await ask()
        if spec.get("go", True):
            say(REFLECT_GO)
        return "next"

    async def reset(spec):
        W["env"] = PlancraftEnvironment(copy.deepcopy(example.slotted_inventory), resolution="high")
        W["env"].step()
        S["obs"] = first_obs
        msgs[:] = msgs[:n0]
        say(RESET.format(lesson=S["lesson"] or S["feedback"]))
        S["resets"] += 1
        return "next"

    async def plan(spec):
        say(PLAN_ASK)
        await ask()
        say(PLAN_GO)
        return "next"

    async def assess(spec):
        say(ASSESS_ASK)
        for _ in range(budget.assess_calls):
            if S["calls"] >= budget.model_calls:
                return "cap"
            text = await ask()
            v = re.search(r"verdict:\s*`?(FEASIBLE|IMPOSSIBLE)", text)
            if v:
                if v.group(1) == "IMPOSSIBLE":
                    S["declared"] = True
                    return "impossible"
                break
            a = first_action(text, ("think", "search"))
            if a is None:
                S["fmt"] += 1
                if S["fmt"] >= budget.max_format_errors:
                    return "format"
                say("Only select from: think, search, verdict")
            else:
                S["fmt"] = 0
                say("Ok" if a[0] == "think" else search_text(a[1].split()[0] if a[1] else ""))
        say(ASSESS_GO)
        return "feasible"

    async def act(spec):
        allowed = [a for a in ACTIONS if a != "impossible" or spec.get("allow_impossible", True)]
        threshold = spec.get("compact_at")
        while S["calls"] < budget.model_calls:
            if threshold and S["last_pt"] > threshold:
                S["last_pt"] = 0
                return "context_high"
            text = await ask()
            a = first_action(text, allowed)
            if a is None:
                S["fmt"] += 1
                if S["fmt"] >= budget.max_format_errors:
                    return "format"
                say(f"Only select actions from the following: {', '.join(allowed)}")
                continue
            S["fmt"] = 0
            name, arg = a
            if name == "impossible":
                S["declared"] = True
                return "declared"
            if name == "think":
                say("Ok")
            elif name == "search":
                say(search_text(arg.split()[0] if arg else ""))
            else:
                parsed = (MOVE if name == "move" else SMELT).match(f"{name}: {arg}")
                if parsed is None or isinstance(parsed, (str, StopAction)):
                    say(parsed if isinstance(parsed, str) else f"Format Error. Correct format: {(MOVE if name == 'move' else SMELT).prompt_format_example}")
                    continue
                o = W["env"].step(parsed)
                if crafted(o["inventory"], example.target):
                    S["crafted"] = True
                    return "crafted"
                S["obs"] = target_and_inventory_to_text_obs(example.target, o["inventory"])
                say(S["obs"])
        return "cap"

    run_node = {"pc_plan": plan, "pc_assess": assess, "pc_act": act, "pc_compact": compact, "pc_review": review, "pc_judge": judge,
                "pc_reflect": reflect, "pc_reset": reset}
    node, outcome, status, error, visits = graph["entry"], None, "ok", "", {}
    try:
        while node != "END":
            spec = graph["nodes"][node]
            if visits.get(node, 0) >= spec.get("max_visits", 10 ** 6):
                outcome = "visit_cap"
                break
            visits[node] = visits.get(node, 0) + 1
            S["path"].append(node)
            outcome = await run_node[spec["type"]](spec)
            node = edges[(node, outcome)]
    except SpendCapReached as e:
        status, error = "spend_cap", str(e)[:200]
    except ContextExceeded as e:
        outcome = "context"
    except Exception as e:                                   # engine error: recorded, the cell is run again
        status, error = "engine_error", f"{type(e).__name__}: {e}"[:400]
    resolved = bool(S["declared"]) if example.impossible else bool(S["crafted"])       # the benchmark's success
    return {"status": status, "error": error, "exit_reason": outcome, "resolved": resolved, "crafted": S["crafted"],
            "declared_impossible": S["declared"], "path": S["path"], "model_calls": S["calls"], "prompt_tokens": S["pt"],
            "completion_tokens": S["ct"], "cached_tokens": S["cached"], "reasoning_tokens": S["reason"], "cost_usd": round(S["usd"], 6),
            "compactions": S["compactions"], "judge": S["judge"], "resets": S["resets"], "transcript": [{"role": "user", "content": first_obs}, *S["log"]]}
