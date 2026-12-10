"""Run PlanCraft graphs x tasks x runs against a hosted API with a hard spend allowance.  Resumable, append-only.

  python scripts/pc_run.py --split test.small --runs 0:1:2 --model gpt-6-luna --api-key-env <NAME> --prices 0.1 0.01 0.5
      --max-usd 15 --out-dir results/raw/pc --name gpt-6-luna [--limit 12] [--only pc-g0-incremental] [--workers 16]

The output is <out-dir>/<name>.jsonl.  A cell (graph, task, run) with a scored record (status ok) is never run again.
``--max-usd`` is the allowance of the output file: what its recorded attempts cost is subtracted first.  Every record
carries the hash of the execution manifest (graphs, prompt, adapter code, package version, model, effort, caps); a file
written under another manifest is refused.  The prompt is rendered once into graphs_pc/prompt.json and reused.
"""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plancraft.environment.actions import ImpossibleActionHandler, MoveActionHandler, SmeltActionHandler, ThinkActionHandler  # noqa: E402
from plancraft.environment.prompts import get_prompt_example, get_system_prompt  # noqa: E402
from plancraft.environment.search import GoldSearchActionHandler  # noqa: E402
from plancraft.simple import get_plancraft_examples  # noqa: E402

from harness_graph.llm import OpenAIChat, Prices  # noqa: E402
from harness_graph.plancraft.runner import PCBudget, episode_id, load_graphs, run_episode  # noqa: E402

CODE_FILES = ["harness_graph/plancraft/runner.py", "harness_graph/llm.py", "scripts/pc_run.py"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_prompt(folder: Path) -> dict:
    f = folder / "prompt.json"
    if not f.exists():
        handlers = [MoveActionHandler(), SmeltActionHandler(), ThinkActionHandler(), GoldSearchActionHandler(), ImpossibleActionHandler()]
        random.seed(0)
        f.write_text(json.dumps({"system": get_system_prompt(handlers), "example": get_prompt_example(handlers)}, indent=1))
    return json.loads(f.read_text())


async def main(a):
    folder = Path(a.graphs)
    graphs = {k: g for k, g in load_graphs(folder).items() if not a.only or k in a.only.split(":")}
    prompt = frozen_prompt(folder)
    examples = get_plancraft_examples(a.split)
    if a.limit:                                              # an even spread over the file, the same for every start
        step = len(examples) / a.limit
        examples = [examples[int(i * step)] for i in range(a.limit)]
    if a.tasks_file:                                         # a frozen subset of the split
        keep = [l.strip() for l in open(a.tasks_file) if l.strip()]
        by_id = {ex.id: ex for ex in examples}
        examples = [by_id[t] for t in keep]
    runs = [int(x) for x in a.runs.split(":")]
    pristine = {ex.id: json.dumps(ex.slotted_inventory, sort_keys=True) for ex in examples}
    b = PCBudget()
    man = {"graphs": {k: sha(folder / f"{k}.yaml") for k in graphs}, "prompt": sha(folder / "prompt.json"), "code": {f: sha(ROOT / f) for f in CODE_FILES},
           "plancraft": importlib.metadata.version("plancraft"), "split": a.split, "model": a.model, "reasoning_effort": a.reasoning_effort,
           "prices": list(a.prices), "caps": vars(b),
           **({"tasks_file": sha(a.tasks_file)} if a.tasks_file else {}), **({"cells": sha(a.cells)} if a.cells else {}),
           **({"sampling": "provider default temperature and top_p; call k of an episode is sent with seed sha256(episode id) + k"} if a.seeded else {})}
    mid = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(a.out_dir) / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{a.name}.manifest.json").write_text(json.dumps(man, indent=1))
    done, spent_before = set(), 0.0
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r["manifest"] != mid:
                raise SystemExit(f"{out} was written under another manifest ({r['manifest']}, now {mid})")
            spent_before += r["cost_usd"]
            if r["status"] == "ok":
                done.add(r["episode_id"])
    todo = [(g, ex, r) for ex in examples for g in graphs for r in runs if episode_id(a.model, g, ex.id, r) not in done]
    if a.cells:                                              # an explicit list of (graph, task, run) cells instead of the full grid
        by_id = {ex.id: ex for ex in examples}
        cells = [l.split() for l in open(a.cells) if l.strip()]
        if any(len(c) != 3 or c[0] not in graphs or c[1] not in by_id for c in cells) or len({tuple(c) for c in cells}) != len(cells):
            raise SystemExit("--cells: every line is `graph task run`, graphs and tasks come from --graphs and the task set, no cell twice")
        todo = [(g, by_id[t], int(r)) for g, t, r in cells if episode_id(a.model, g, t, int(r)) not in done]
    remaining = a.max_usd - spent_before
    print(f"manifest {mid}; {len(todo)} episodes to run, {len(done)} scored; spent ${spent_before:.2f} of ${a.max_usd}", flush=True)
    if not todo:
        return
    if remaining <= 0:
        raise SystemExit("the spend allowance of this output file is used up")
    llm = OpenAIChat(a.model, a.base_url, api_key=os.environ[a.api_key_env], concurrency=a.workers, temperature=None, top_p=None,
                     reasoning_effort=a.reasoning_effort, token_headroom=2048, prices=Prices(*a.prices), max_usd=remaining)
    gate = asyncio.Semaphore(a.workers)
    t0, count = time.time(), {"ok": 0, "engine_error": 0, "spend_cap": 0, "solved": 0}
    with open(out, "a") as f:
        async def one(i, g, ex, r):
            async with gate:
                if llm.capped:
                    return
                seed = int(hashlib.sha256(episode_id(a.model, g, ex.id, r).encode()).hexdigest()[:7], 16) if a.seeded else None
                rec = await run_episode(llm, graphs[g], ex, prompt, b, affinity=i, seed=seed)
            rec = {"episode_id": episode_id(a.model, g, ex.id, r), "graph": g, "task_id": ex.id, "run": r, "model": a.model, **rec,
                   "task": {"stratum": ex.complexity_split, "impossible": ex.impossible, "target": ex.target}, "manifest": mid}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            count[rec["status"]] += 1
            count["solved"] += bool(rec["resolved"]) and rec["status"] == "ok"
            print(f"[{time.strftime('%H:%M:%S')}] {sum(count[k] for k in ('ok', 'engine_error', 'spend_cap'))}/{len(todo)} {rec['episode_id']} {ex.complexity_split} "
                  f"status={rec['status']} exit={rec['exit_reason']} solved={rec['resolved']} calls={rec['model_calls']} "
                  f"tokens={rec['prompt_tokens'] + rec['completion_tokens']} usd={rec['cost_usd']:.4f} total=${spent_before + llm.spent:.2f}"
                  + (f" ERROR {rec['error'][:200]}" if rec["error"] else ""), flush=True)
        await asyncio.gather(*(one(i, *x) for i, x in enumerate(todo)))
    changed = [ex.id for ex in examples if json.dumps(ex.slotted_inventory, sort_keys=True) != pristine[ex.id]]
    if changed:
        raise SystemExit(f"task inventories were modified during the run (episodes shared state): {changed[:5]} ...; the output is not valid")
    print(f"DONE scored {count['ok']} ({count['solved']} solved), engine errors {count['engine_error']}, stopped by the allowance {count['spend_cap']}, "
          f"{time.time() - t0:.0f}s, spent ${spent_before + llm.spent:.2f} of ${a.max_usd}" + (" (ALLOWANCE REACHED: the set is incomplete)" if llm.capped else ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test.small")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--graphs", default=str(ROOT / "graphs_pc"))
    p.add_argument("--only", default="")
    p.add_argument("--runs", default="0")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", required=True)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--prices", type=float, nargs=3, required=True, metavar=("IN", "CACHED_IN", "OUT"))
    p.add_argument("--max-usd", type=float, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tasks-file", default="", help="file with one task id per line: only these tasks of the split")
    p.add_argument("--cells", default="", help="file with one `graph task run` per line: these cells are run instead of the full grid")
    p.add_argument("--seeded", action="store_true", help="send a per-call seed derived from the episode id (recorded in the manifest)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", required=True)
    asyncio.run(main(p.parse_args()))
