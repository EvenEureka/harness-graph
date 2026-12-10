"""Study A: a router reads the task and the transcript of a finished base run and answers KEEP, or names the graph of
one fresh second attempt.  No grader signal reaches the router.

  split     freeze the discovery / held-out halves (AppWorld by scenario, PlanCraft within strata)        no API
  lessons   one strong-model call writes routing lessons from stored runs of the discovery half only
  freeze    record the hashes the held-out routing has to match (after the development round)                no API
  route     one router call per base run (stored discovery runs for development, fresh held-out runs for the test)
  cells     from the router's held-out decisions: the second-attempt cells of every arm                    no API

Nodes and edges of the two-attempt system.  Base B: the incremental graph with the small model, run to its end.
Edge B -> Router D, always: carries the task text and B's transcript.  Router D: one call of the small model.
Edge D -> END on `KEEP`: B's result stands.  Edge D -> second attempt on `<graph>`: carries the task only; the graph
starts in a fresh environment and its result replaces B's.  A reply without a readable decision is recorded as
UNPARSED and treated as KEEP (the frozen fallback).
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml  # noqa: E402

SA = ROOT / "data/sa"
SEED = 20261208
L, T = "gpt-6-luna", "gpt-6.1-terra"
BENCH = {"aw": {"dirs": ["aw_challenge", "aw_ext"], "base": "aw-g0-incremental", "graphs": "graphs_sa_aw", "fresh_runs": [10, 11],
                "what": "an assistant that completes a task in simulated apps (email, music, shopping, notes, ...) by writing Python code that calls app APIs",
                "done": "It ends its run by calling `apis.supervisor.complete_task`."},
         "pc": {"dirs": ["pc", "pc_ext"], "base": "pc-g0-incremental", "graphs": "graphs_sa_pc", "fresh_runs": [10, 11, 12, 13],
                "what": "an assistant that crafts a target item in a Minecraft-like crafting grid with move, smelt, think, search and impossible actions",
                "done": "The run ends when the environment reports the target crafted, when the assistant answers `impossible`, or when its 30 calls are used."}}
SECOND = 10                     # run index of a second attempt = run index of its base run + SECOND
PIECE, HEAD, TAIL = 1500, 6000, 20000

ROUTER = """You supervise {what}. {done}

Below are the task and the transcript of the assistant's finished first attempt (long transcripts are cut in the middle). You cannot see any grader or hidden test.
Decide between two actions:
- KEEP: the result of the first attempt stands.
- A second attempt: the first attempt is discarded and ONE new attempt starts from the original state, with the task text only,
  under one of the harnesses listed below. The result of the second attempt replaces the first, so a correct first attempt
  can be lost, and a second attempt costs about as much as the first.

Harnesses:
{graphs}

Lessons from earlier tasks (written from other tasks, with their outcomes known):
{lessons}

TASK
{task}

TRANSCRIPT OF THE FIRST ATTEMPT
{transcript}

Reply with at most three sentences of reasons and then a last line that is exactly `decision: KEEP` or `decision: <harness name>`."""

LESSONS = """You are preparing guidance for a router. The router supervises {what}. {done}
After a first attempt with the harness `{base}`, the router reads the task and the transcript (no grader) and either keeps the
result or discards it and starts one fresh second attempt with one of these harnesses:
{graphs}

Evidence from {n} earlier first attempts follows. For each: the task, the end of the transcript, whether the grader accepted the
first attempt, and for every harness the share of its independent fresh runs on the same task that the grader accepted.
Then a table: success of a fresh run of every harness, separately for tasks whose first attempt failed and succeeded.

{cases}

TABLE (share of fresh runs accepted)
{table}

Write at most 10 short lessons for the router, as a numbered list and nothing else. Cover: (a) which visible signs in a transcript
indicate that the first attempt failed, and which indicate that it is safe to keep; (b) when a second attempt is warranted, which
harness to pick for which kind of task or failure, as far as the evidence supports a difference; say so when the evidence
shows no difference between harnesses. Refer to harnesses by their exact names. Do not mention the grader as something the
router can see."""


def graph_lines(bench):
    out = []
    for f in sorted((ROOT / BENCH[bench]["graphs"]).glob("*.yaml")):
        g = yaml.safe_load(f.read_text())
        out.append(f"- {g['name']}: {g['description'].split(', ', 1)[1] if ', ' in g['description'] else g['description']}")
    return out


def graph_names(bench):
    return [l[2:].split(":")[0] for l in graph_lines(bench)]


def load(bench, model, dirs=None, files=None):
    c = {}
    for f in files or [ROOT / "results/raw" / d / f"{model}.jsonl" for d in dirs or BENCH[bench]["dirs"]]:
        if files and not Path(f).exists():                   # a fresh file that no cell needed (for example no flagged run)
            continue
        for line in open(f):
            r = json.loads(line)
            if r.get("status") == "ok":
                c[(r["graph"], r["task_id"], r["run"])] = r
    return c


def transcript(bench, rec):
    if bench == "aw":
        parts = []
        for e in rec["events"]:
            if e.get("node") == "docs" or e.get("role") in ("command", "harness", "judge"):
                continue
            c = e.get("content", "")
            if len(c) > PIECE:
                c = c[:PIECE] + f"\n[... {len(c) - PIECE} characters cut]"
            parts.append(("ASSISTANT" if e["role"] == "model" else "OUTPUT") + ":\n" + c)
        t = "\n\n".join(parts)
    else:
        t = "\n\n".join(("AGENT" if m["role"] == "assistant" else "ENVIRONMENT") + ":\n" + m["content"] for m in rec["transcript"][1:])
        t += f"\n\n[run ended: {rec['exit_reason']}; target crafted: {'yes' if rec['crafted'] else 'no'}]"
    if len(t) > HEAD + TAIL:
        t = t[:HEAD] + f"\n\n[... {len(t) - HEAD - TAIL} characters of the middle cut ...]\n\n" + t[-TAIL:]
    return t


def task_text(bench, rec, instructions):
    return instructions[rec["task_id"]] if bench == "aw" else rec["transcript"][0]["content"]


def aw_instructions():
    """Task text of every AppWorld task, read from the first harness message that states it in a stored transcript."""
    f = SA / "aw_instructions.json"
    if not f.exists():
        raise SystemExit("data/sa/aw_instructions.json is missing: run `sa_router.py instructions` on a node with AppWorld")
    return json.loads(f.read_text())


def split(a):
    rng = random.Random(SEED)
    tasks = [l.strip() for l in open(ROOT / "data/aw/challenge_tasks.txt") if l.strip()]
    scen = sorted({t.split("_")[0] for t in tasks})
    rng.shuffle(scen)
    held = set(scen[: (len(scen) + 1) // 2])
    out = {"seed": SEED, "aw": {"heldout_scenarios": sorted(held), "discovery_scenarios": sorted(set(scen) - held)}}
    lu = load("pc", L)
    strata = defaultdict(list)
    for (g, t, r), rec in sorted(lu.items()):
        if g == BENCH["pc"]["base"] and r == 0:
            strata[(rec["task"]["stratum"], rec["task"]["impossible"])].append(t)
    pc_held = []
    for k in sorted(strata):
        ids = sorted(strata[k])
        rng.shuffle(ids)
        pc_held += ids[: (len(ids) + (rng.random() < 0.5)) // 2]
    all_pc = sorted(t for v in strata.values() for t in v)
    out["pc"] = {"heldout": sorted(pc_held), "discovery": sorted(set(all_pc) - set(pc_held))}
    SA.mkdir(parents=True, exist_ok=True)
    f = SA / "split.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the split is frozen")
    f.write_text(json.dumps(out, indent=1))
    (SA / "aw_heldout.txt").write_text("\n".join(t for t in tasks if t.split("_")[0] in held) + "\n")
    (SA / "aw_discovery.txt").write_text("\n".join(t for t in tasks if t.split("_")[0] not in held) + "\n")
    (SA / "pc_heldout.txt").write_text("\n".join(out["pc"]["heldout"]) + "\n")
    (SA / "pc_discovery.txt").write_text("\n".join(out["pc"]["discovery"]) + "\n")
    print("AppWorld scenarios held-out/discovery", len(held), len(scen) - len(held), "tasks", sum(t.split("_")[0] in held for t in tasks),
          "| PlanCraft tasks held-out/discovery", len(pc_held), len(all_pc) - len(pc_held), "| sha256", hashlib.sha256(f.read_bytes()).hexdigest()[:16])


def part_tasks(bench, part):
    return [l.strip() for l in open(SA / f"{bench}_{part}.txt") if l.strip()]


def client(a, model, prices):
    from harness_graph.llm import OpenAIChat, Prices
    return OpenAIChat(model, a.base_url, api_key=os.environ[a.api_key_env], concurrency=a.workers, temperature=None, top_p=None,
                      reasoning_effort="low", token_headroom=2048, prices=Prices(*prices), max_usd=a.max_usd)


async def lessons(a):
    bench, cfg = a.bench, BENCH[a.bench]
    out = SA / f"lessons_{bench}.txt"
    if out.exists():
        raise SystemExit(f"{out} exists: the lessons are frozen")
    lu = load(bench, L)
    names, base = graph_names(bench), cfg["base"]
    tasks = [t for t in part_tasks(bench, "discovery") if all((g, t, k) in lu for g in names for k in (0, 1))]
    inst = aw_instructions() if bench == "aw" else None
    rng = random.Random(SEED + 1)
    tab = {False: defaultdict(list), True: defaultdict(list)}
    for t in tasks:
        for b in (0, 1):
            for g in names:
                tab[bool(lu[(base, t, b)]["resolved"])][g].append(bool(lu[(g, t, 1 - b)]["resolved"]))
    table = "\n".join(f"{g}: first attempt failed {100 * sum(tab[False][g]) / max(len(tab[False][g]), 1):.0f}% (n={len(tab[False][g])}), "
                      f"first attempt succeeded {100 * sum(tab[True][g]) / max(len(tab[True][g]), 1):.0f}% (n={len(tab[True][g])})" for g in names)
    failed = [t for t in tasks if not lu[(base, t, 0)]["resolved"]]
    passed = [t for t in tasks if lu[(base, t, 0)]["resolved"]]
    pick = rng.sample(failed, min(a.cases * 2 // 3, len(failed))) + rng.sample(passed, min(a.cases // 3, len(passed)))
    cases = []
    for i, t in enumerate(pick):
        rec = lu[(base, t, 0)]
        others = ", ".join(f"{g} {sum(bool(lu[(g, t, k)]['resolved']) for k in (0, 1, 2) if (g, t, k) in lu and not (g == base and k == 0))}/"
                           f"{sum(1 for k in (0, 1, 2) if (g, t, k) in lu and not (g == base and k == 0))}" for g in names)
        cases.append(f"CASE {i + 1}\nTask: {task_text(bench, rec, inst)[:700]}\nEnd of transcript: ...{transcript(bench, rec)[-1800:]}\n"
                     f"First attempt accepted by the grader: {'yes' if rec['resolved'] else 'no'}\nFresh runs accepted: {others}")
    prompt = LESSONS.format(what=cfg["what"], done=cfg["done"], base=base, graphs="\n".join(graph_lines(bench)), n=len(pick),
                            cases="\n\n".join(cases), table=table)
    llm = client(a, T, (1.0, 0.05, 5.0))
    r = await llm.chat([{"role": "user", "content": prompt}], max_tokens=1500, seed=SEED)
    out.write_text(r.text.strip() + "\n")
    (SA / f"lessons_{bench}.meta.json").write_text(json.dumps({
        "model": T, "cases": pick, "table": table, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens, "cost_usd": r.cost_usd, "discovery_tasks_used": len(tasks)}, indent=1))
    print(r.text)
    print(f"DONE lessons {bench}: {len(pick)} cases, ${r.cost_usd:.4f}")


def router_prompt(bench, lessons_text):
    cfg = BENCH[bench]
    return ROUTER.replace("{what}", cfg["what"]).replace("{done}", cfg["done"]).replace("{graphs}", "\n".join(graph_lines(bench))).replace("{lessons}", lessons_text.strip())


def parse_decision(text, names):
    """(decision, parsed): the last `decision:` line names KEEP or one harness; anything else is UNPARSED -> KEEP."""
    last = [l for l in text.splitlines() if l.strip().lower().startswith("decision:")]
    if last:
        v = last[-1].split(":", 1)[1].strip().strip("`*. ")
        if v.upper() == "KEEP":
            return "KEEP", True
        if v in names:
            return v, True
    return "KEEP", False


def frozen_state(bench):
    """Everything the held-out routing depends on: split, lessons, router prompt, graph files, this file, call settings."""
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    template = router_prompt(bench, (SA / f"lessons_{bench}.txt").read_text())
    return {"split": sha(SA / "split.json"), "heldout_tasks": sha(SA / f"{bench}_heldout.txt"), "lessons": sha(SA / f"lessons_{bench}.txt"),
            "router_prompt": hashlib.sha256(template.encode()).hexdigest(), "sa_router.py": sha(__file__),
            "graphs": {f.name: sha(f) for f in sorted((ROOT / BENCH[bench]["graphs"]).glob("*"))},
            "router_call": {"model": L, "reasoning_effort": "low", "visible_output_tokens": 400, "added_for_hidden_reasoning": 2048,
                            "sampling": "provider default temperature and top_p", "seed": "sha256('router/<bench>/<task>/<run>')[:7]"},
            "transcript": {"piece_chars": PIECE, "head_chars": HEAD, "tail_chars": TAIL}, "fresh_runs": BENCH[bench]["fresh_runs"],
            "second_run_offset": SECOND, "fallback": "a reply without a readable decision line is UNPARSED and treated as KEEP"}


def freeze(a):
    f = SA / f"freeze_{a.bench}.json"
    if f.exists():
        raise SystemExit(f"{f} exists")
    f.write_text(json.dumps(frozen_state(a.bench), indent=1))
    print("DONE freeze", a.bench, hashlib.sha256(f.read_bytes()).hexdigest()[:16])


def expected(bench, source, part):
    """The base runs a complete panel holds."""
    runs = BENCH[bench]["fresh_runs"] if source == "fresh" else [0, 1]
    return [(t, k) for t in part_tasks(bench, part) for k in runs]


async def route(a):
    bench, cfg = a.bench, BENCH[a.bench]
    names = graph_names(bench)
    template = router_prompt(bench, (SA / f"lessons_{bench}.txt").read_text())
    psha = hashlib.sha256(template.encode()).hexdigest()[:16]
    if a.source == "stored":
        recs = load(bench, L)
        todo = [(t, k) for t in part_tasks(bench, a.part) for k in (0, 1) if (cfg["base"], t, k) in recs]
    else:
        f = SA / f"freeze_{bench}.json"
        if not f.exists() or json.loads(f.read_text()) != frozen_state(bench):
            raise SystemExit(f"held-out routing needs {f} and a state that matches it (split, lessons, prompt, graphs, code, settings)")
        recs = load(bench, L, files=[ROOT / a.base_dir / f"{L}.jsonl"])
        todo = sorted((t, k) for (g, t, k) in recs if g == cfg["base"])
        want = set(expected(bench, "fresh", "heldout"))
        if set(todo) - want:
            raise SystemExit(f"base runs outside the frozen held-out panel: {sorted(set(todo) - want)[:5]}")
        if want - set(todo):
            print(f"NOTE {len(want - set(todo))} base runs of the panel have no scored record yet; they are not routed now", flush=True)
    if a.limit:
        todo = random.Random(SEED + 2).sample(todo, min(a.limit, len(todo)))
    inst = aw_instructions() if bench == "aw" else None
    out = ROOT / a.out_dir / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have, spent = set(), 0.0
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            if r["prompt_sha"] != psha:
                raise SystemExit(f"{out} was written with another router prompt")
            have.add((r["task_id"], r["run"]))
            spent += r["cost_usd"]
    todo = [x for x in todo if x not in have]
    print(f"router prompt {psha}; {len(todo)} calls to make, {len(have)} recorded, ${spent:.3f} spent of ${a.max_usd}", flush=True)
    a.max_usd -= spent
    llm = client(a, L, (0.1, 0.01, 0.5))
    with open(out, "a") as f:
        async def one(t, k):
            if llm.capped:
                return
            rec = recs[(cfg["base"], t, k)]
            prompt = template.replace("{task}", task_text(bench, rec, inst)).replace("{transcript}", transcript(bench, rec))
            seed = int(hashlib.sha256(f"router/{bench}/{t}/{k}".encode()).hexdigest()[:7], 16)
            try:
                r = await llm.chat([{"role": "user", "content": prompt}], max_tokens=400, seed=seed)
            except Exception as e:
                print(f"ERROR {t} r{k}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            d, parsed = parse_decision(r.text, names)
            f.write(json.dumps({"bench": bench, "task_id": t, "run": k, "decision": d, "parsed": parsed, "fallback": "" if parsed else "KEEP",
                                "text": r.text[:1500], "prompt_sha": psha, "seed": seed, "prompt_tokens": r.prompt_tokens,
                                "completion_tokens": r.completion_tokens, "cached_tokens": r.cached_tokens, "cost_usd": r.cost_usd,
                                "base_episode": rec["episode_id"]}) + "\n")
            f.flush()
        await asyncio.gather(*(one(*x) for x in todo))
    rows = [json.loads(l) for l in open(out)]
    print("decisions:", dict(Counter(r["decision"] for r in rows)), "unparsed:", sum(not r["parsed"] for r in rows))
    print(f"DONE route {bench}: {len(rows)} decisions, spent ${spent + llm.spent:.3f}" + (" (ALLOWANCE REACHED)" if llm.capped else ""))


def cells(a):
    """Second-attempt cells of the four arms on the held-out base runs.  The random arm gives every flagged base run the
    graph the router chose for a flagged base run drawn by one seeded permutation (a run can draw its own), so its graph
    frequencies equal the router's.  It is one frozen assignment, not an average over assignments."""
    bench, cfg = a.bench, BENCH[a.bench]
    rows = sorted((json.loads(l) for l in open(ROOT / a.out_dir / f"{a.name}.jsonl")), key=lambda r: (r["task_id"], r["run"]))
    want, got = set(expected(bench, "fresh", "heldout")), {(r["task_id"], r["run"]) for r in rows}
    if want != got or len(rows) != len(got):
        raise SystemExit(f"the arms are frozen only on the complete panel: {len(want - got)} base runs without a decision, {len(got - want)} outside the panel")
    flagged = [r for r in rows if r["decision"] != "KEEP"]
    perm = [r["decision"] for r in flagged]
    random.Random(SEED + 3).shuffle(perm)
    arms, luna, terra = [], set(), set()
    for r, rg in zip(flagged, perm):
        k2 = r["run"] + SECOND
        arms.append({"task_id": r["task_id"], "run": r["run"], "second_run": k2, "router": r["decision"], "random": rg, "base_again": cfg["base"]})
        luna |= {(r["decision"], r["task_id"], k2), (rg, r["task_id"], k2), (cfg["base"], r["task_id"], k2)}
        terra.add((cfg["base"], r["task_id"], k2))
    out = SA / f"{bench}_arms.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the arms are frozen")
    out.write_text(json.dumps({"base_runs": len(rows), "flagged": len(flagged), "router_frequencies": dict(Counter(r["decision"] for r in flagged)),
                               "arms": arms}, indent=1))
    (SA / f"{bench}_cells_luna.txt").write_text("".join(f"{g} {t} {k}\n" for g, t, k in sorted(luna)))
    (SA / f"{bench}_cells_terra.txt").write_text("".join(f"{g} {t} {k}\n" for g, t, k in sorted(terra)))
    print(f"DONE cells {bench}: {len(rows)} base runs, {len(flagged)} flagged, {len(luna)} small-model cells, {len(terra)} strong-model cells;",
          dict(Counter(r["decision"] for r in flagged)))


def instructions(a):
    """AppWorld task texts (the `instruction` field of each task's public specs file; the stored transcripts do not repeat it)."""
    root = Path(os.environ["HG_APPWORLD_FULL"]) / "data/tasks"
    out = {t: json.loads((root / t / "specs.json").read_text())["instruction"]
           for t in (l.strip() for l in open(ROOT / "data/aw/challenge_tasks.txt")) if t}
    (SA / "aw_instructions.json").write_text(json.dumps(out, indent=0))
    print("DONE instructions", len(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["split", "instructions", "lessons", "freeze", "route", "cells"])
    p.add_argument("--bench", choices=["aw", "pc"])
    p.add_argument("--source", choices=["stored", "fresh"], default="stored")
    p.add_argument("--part", default="discovery")
    p.add_argument("--base-dir", default="", help="fresh: folder under the project root with the base runs (<model>.jsonl)")
    p.add_argument("--out-dir", default="results/raw/sa_router")
    p.add_argument("--name", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cases", type=int, default=45)
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="AGRAG_API_KEY")
    p.add_argument("--max-usd", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    f = {"split": split, "instructions": instructions, "lessons": lessons, "freeze": freeze, "route": route, "cells": cells}[a.cmd]
    asyncio.run(f(a)) if asyncio.iscoroutinefunction(f) else f(a)
