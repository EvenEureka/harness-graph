"""Run AppWorld graphs x tasks x runs against a hosted API with a hard spend allowance.  Resumable, append-only.

  python scripts/aw_run.py --tasks <file with one task id per line> --graphs graphs_aw [--only name:name] --runs 0:1:2
      --model gpt-6-luna --api-key-env <NAME> --prices 0.1 0.01 0.5 --max-usd 2 --out results/raw/aw/<name>.jsonl
      [--total-tokens N] [--workers 8] [--manifest data/aw/premise_manifest.json]

The output file keeps every attempt: scored runs (status ok), engine errors and runs the spend allowance interrupted.
A cell (graph, task, run) with a scored record is never run again; a cell without one is tried again on the next
start, whatever its earlier attempts were.  ``--max-usd`` is the allowance of the OUTPUT FILE, not of one start: what
all recorded attempts have cost is subtracted first.  A start that is cut off (killed job) leaves its session marker open;
the next start then refuses to run until an upper bound of the unrecorded spending is booked with ``--reconcile-usd``.  Every record carries the hash of the execution manifest (task
file, graphs, adapter code, benchmark version, model, effort, caps); a file written under another manifest is refused.
"""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_graph.appworld import env as E  # noqa: E402
from harness_graph.appworld import runner as R  # noqa: E402
from harness_graph.appworld.runner import AWBudget, episode_id, run_episode  # noqa: E402
from harness_graph.graph import load_battery  # noqa: E402
from harness_graph.llm import OpenAIChat, Prices  # noqa: E402

CODE_FILES = ["harness_graph/appworld/runner.py", "harness_graph/appworld/worker.py", "harness_graph/appworld/env.py",
              "harness_graph/executor.py", "harness_graph/graph.py", "harness_graph/llm.py", "scripts/aw_run.py"]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(a, graphs) -> dict:
    """Everything that defines how a run is executed."""
    ver = subprocess.run([E.PY, "-c", "import importlib.metadata as m; print(m.version('appworld'))"], capture_output=True, text=True).stdout.strip()
    data_version = (Path(E.FULL) / "data" / "version.txt").read_text().strip()
    b = AWBudget(model_calls=a.model_calls, total_tokens=a.total_tokens)
    return {"tasks_file_sha256": sha(a.tasks), "graphs": {g.name: sha(Path(a.graphs) / f"{g.name}.yaml") for g in graphs},
            "code": {f: sha(ROOT / f) for f in CODE_FILES}, "appworld": ver, "appworld_data": data_version, "model": a.model,
            "reasoning_effort": a.reasoning_effort, "prices": list(a.prices), **({"cells_sha256": sha(a.cells)} if a.cells else {}),
            "caps": {"model_calls": b.model_calls, "total_tokens": b.total_tokens, "max_tokens": b.max_tokens, "token_headroom": b.token_headroom,
                     "max_format_errors": b.max_format_errors, "wall_s": b.wall_s, "observation_chars": R.OBS_CHARS, "max_docs": R.MAX_DOCS}}


def manifest_id(m: dict) -> str:
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]


async def main(a):
    if bool(a.out_dir) != bool(a.name) or (a.out and a.out_dir) or not (a.out or a.out_dir):
        raise SystemExit("give either --out, or --out-dir together with --name")
    if a.out_dir:
        a.out = str(Path(a.out_dir) / f"{a.name}.jsonl")
    asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(4 * a.workers + 8))
    graphs = [g for g in load_battery(a.graphs) if not a.only or g.name in a.only.split(":")]
    tasks = [l.strip() for l in open(a.tasks) if l.strip()]
    if len(set(tasks)) != len(tasks):
        raise SystemExit("repeated task ids in the task file")
    runs = [int(x) for x in a.runs.split(":")]
    E.prepare_agent_root()
    man = manifest(a, graphs)
    mid = manifest_id(man)
    if a.write_manifest:                                   # freeze the execution: written before any run, nothing is run
        Path(a.write_manifest).write_text(json.dumps(man, indent=1))
        print(f"manifest {mid} written to {a.write_manifest}")
        return
    if a.manifest:
        frozen = json.loads(Path(a.manifest).read_text())
        if manifest_id(frozen) != mid:
            diff = [k for k in man if man[k] != frozen.get(k)]
            raise SystemExit(f"the execution differs from the frozen manifest {a.manifest} in: {diff}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    past = [json.loads(l) for l in open(out) if l.strip()] if out.exists() else []
    other = {r.get("manifest") for r in past} - {mid}
    if other:
        raise SystemExit(f"{out} holds records of another execution manifest ({sorted(map(str, other))}); this one is {mid}")
    session = Path(str(out) + ".session.json")
    if session.exists() and json.loads(session.read_text()).get("state") == "open":
        # the last start did not end cleanly: calls it paid for may be missing from the records
        if a.reconcile_usd is None:
            raise SystemExit(f"{session} is open: the last start of this run was cut off, so paid calls may be unrecorded. "
                             "Start again with --reconcile-usd <an upper bound of what that start can have spent beyond its records>.")
        note = {"episode_id": f"reconciliation/{int(time.time())}", "status": "reconciliation", "cost_usd": float(a.reconcile_usd),
                "manifest": mid, "note": "upper bound on unrecorded spending of a start that was cut off", "session": json.loads(session.read_text())}
        with open(out, "a") as f:
            f.write(json.dumps(note) + "\n")
        past.append(note)
    spent_before = sum(r.get("cost_usd") or 0.0 for r in past)              # every attempt, scored or not, and reconciliations
    remaining = a.max_usd - spent_before
    have = {r["episode_id"] for r in past if r["status"] == "ok"}
    todo = [(g, t, r) for r in runs for t in tasks for g in graphs if episode_id(g.name, t, r, a.model) not in have]
    if a.cells:                                            # an explicit list of (graph, task, run) cells instead of the full grid
        by = {g.name: g for g in graphs}
        cells = [l.split() for l in open(a.cells) if l.strip()]
        if any(len(c) != 3 or c[0] not in by or c[1] not in tasks for c in cells) or len({tuple(c) for c in cells}) != len(cells):
            raise SystemExit("--cells: every line is `graph task run`, graphs and tasks come from --graphs and --tasks, no cell twice")
        todo = [(by[g], t, int(r)) for g, t, r in cells if episode_id(g, t, int(r), a.model) not in have]
    print(f"manifest {mid}; {len(graphs)} graphs x {len(tasks)} tasks x {len(runs)} runs; {len(have)} scored, {len(todo)} to run; "
          f"calls<={a.model_calls} tokens<={a.total_tokens}; allowance ${a.max_usd} of which ${spent_before:.2f} is spent", flush=True)
    if remaining <= 0 and todo:
        raise SystemExit("the spend allowance of this output file is used up")
    session.write_text(json.dumps({"state": "open", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "job": os.environ.get("JOB_ID", ""),
                                   "allowance_left_at_start": round(remaining, 4)}))
    llm = OpenAIChat(a.model, a.base_url, api_key=os.environ[a.api_key_env], concurrency=a.workers, temperature=None, top_p=None,
                     reasoning_effort=a.reasoning_effort, token_headroom=AWBudget().token_headroom, prices=Prices(*a.prices),
                     max_usd=remaining)
    budget = AWBudget(model_calls=a.model_calls, total_tokens=a.total_tokens)
    gate = asyncio.Semaphore(a.workers)
    t0, count = time.time(), {"ok": 0, "engine_error": 0, "spend_interrupted": 0, "solved": 0}
    with open(out, "a") as f:
        async def one(g, t, r):
            async with gate:
                if llm.capped:
                    return                                # not started: nothing to record
                ep = await run_episode(g, t, r, llm, a.model, budget, E.World, E.grade)
            rec = ep.to_dict()
            rec["budget"] = {"model_calls": a.model_calls, "total_tokens": a.total_tokens}
            rec["manifest"] = mid
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            count[rec["status"]] += 1
            count["solved"] += bool(rec["resolved"])
            print(f"[{time.strftime('%H:%M:%S')}] {sum(count[k] for k in ('ok', 'engine_error', 'spend_interrupted'))}/{len(todo)} {rec['episode_id']} "
                  f"status={rec['status']} exit={rec['exit_reason']} solved={rec['resolved']} completed={rec['task_completed']} calls={rec['model_calls']} "
                  f"tokens={rec['prompt_tokens'] + rec['completion_tokens']} tests={rec['grade'].get('pass_count')}/{rec['grade'].get('num_tests')} "
                  f"usd={rec['cost_usd']:.3f} total=${spent_before + llm.spent:.2f}" + (f" ERROR {rec['error'][:300]}" if rec["error"] else ""), flush=True)
        await asyncio.gather(*(one(*x) for x in todo))
    session.write_text(json.dumps({"state": "closed", "ended": time.strftime("%Y-%m-%d %H:%M:%S"), "spent_in_all": round(spent_before + llm.spent, 4)}))
    print(f"DONE scored {count['ok']} ({count['solved']} solved), engine errors {count['engine_error']}, interrupted by the spend allowance "
          f"{count['spend_interrupted']}, {time.time() - t0:.0f}s, spent ${spent_before + llm.spent:.2f} of ${a.max_usd}"
          + (" (ALLOWANCE REACHED: the set is incomplete)" if llm.capped else ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--graphs", default=str(ROOT / "graphs_aw"))
    p.add_argument("--only", default="")
    p.add_argument("--runs", default="0")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", required=True)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--prices", type=float, nargs=3, required=True, metavar=("IN", "CACHED_IN", "OUT"))
    p.add_argument("--max-usd", type=float, required=True)
    p.add_argument("--model-calls", type=int, default=50)
    p.add_argument("--total-tokens", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="")
    p.add_argument("--out-dir", default="", help="with --name: the records go to <out-dir>/<name>.jsonl (job files name no records file)")
    p.add_argument("--name", default="")
    p.add_argument("--cells", default="", help="file with one `graph task run` per line: these cells are run instead of the full grid")
    p.add_argument("--manifest", default="", help="frozen execution manifest that this run has to match")
    p.add_argument("--reconcile-usd", type=float, default=None,
                   help="after a start that was cut off: an upper bound of its unrecorded spending, booked before resuming")
    p.add_argument("--write-manifest", default="", help="write the execution manifest to this file and stop (nothing is run)")
    asyncio.run(main(p.parse_args()))
