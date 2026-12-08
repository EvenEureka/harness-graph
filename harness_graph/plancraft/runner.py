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


async def run_episode(llm, graph: dict, example, prompt: dict, budget: PCBudget, affinity: int = 0) -> dict:
    env = PlancraftEnvironment(copy.deepcopy(example.slotted_inventory), resolution="high")     # the environment edits the dict it is given
    obs = env.step()
    msgs = [prompt["system"], *prompt["example"], {"role": "user", "content": target_and_inventory_to_text_obs(example.target, obs["inventory"])}]
    n0 = len(msgs)
    S = {"calls": 0, "pt": 0, "ct": 0, "cached": 0, "reason": 0, "usd": 0.0, "fmt": 0, "crafted": False, "declared": False, "path": []}
    edges = {(s, o): t for s, t, o in graph["edges"]}

    async def ask():
        c = await llm.chat(msgs, max_tokens=budget.max_tokens, affinity=affinity)
        S["calls"] += 1; S["pt"] += c.prompt_tokens; S["ct"] += c.completion_tokens; S["cached"] += c.cached_tokens
        S["reason"] += c.reasoning_tokens; S["usd"] += c.cost_usd
        msgs.append({"role": "assistant", "content": c.text})
        return c.text

    def say(text):
        msgs.append({"role": "user", "content": text})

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
        while S["calls"] < budget.model_calls:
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
                o = env.step(parsed)
                if crafted(o["inventory"], example.target):
                    S["crafted"] = True
                    return "crafted"
                say(target_and_inventory_to_text_obs(example.target, o["inventory"]))
        return "cap"

    run_node = {"pc_plan": plan, "pc_assess": assess, "pc_act": act}
    node, outcome, status, error = graph["entry"], None, "ok", ""
    try:
        while node != "END":
            S["path"].append(node)
            spec = graph["nodes"][node]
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
            "transcript": msgs[n0 - 1:]}
