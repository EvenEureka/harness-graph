"""Route B trajectories (AGENTS.md): prefix to call 20, then CONTINUE, RESET_WITH_DIGEST and FORK_JOIN on every task
that is still running there (harness_graph/routeb.py).  One line per task in <out-dir>/<name>.jsonl.

  status ok              every subgraph was scored (or the run ended by call 20 and nothing was routed)
  status branch_missing  the base run was scored; a branch failed for an engine reason on both attempts (unit kept)
  status base_error      the base run failed for an engine reason: an attempt record; the unit runs again on resume

Append-only, one writer (atomic lock), manifest checked on resume; the records file is never passed to qsub as a path.
Local model: the base run, RESET and branch B sample at temperature 0.7, branch A at 0.4.
"""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from o1_run import acquire, read_records, repair_tail, sha  # noqa: E402

from harness_graph import Graph, OpenAIChat  # noqa: E402
from harness_graph.check import visible_failures  # noqa: E402
from harness_graph.executor import episode_id  # noqa: E402
from harness_graph.llm import Prices  # noqa: E402
from harness_graph.routeb import B_MAX, T_C, run_unit  # noqa: E402
from harness_graph.swe.container import Workspace, ensure_sif  # noqa: E402
from harness_graph.swe.grading import grade, ungradable_reason  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODE = ["harness_graph/routeb.py", "harness_graph/online.py", "harness_graph/executor.py", "harness_graph/prompts.py",
        "harness_graph/check.py", "harness_graph/graph.py", "harness_graph/llm.py", "harness_graph/swe/container.py",
        "harness_graph/swe/grading.py", "scripts/rb_run.py", "scripts/o1_run.py"]


async def main(a):
    asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(8 * a.workers + 8))
    graph = Graph.load(a.graph)
    rows = [json.loads(l) for l in open(a.tasks) if l.strip()]
    ids = [t["instance_id"] for t in rows]
    bad = [t["instance_id"] for t in rows if ungradable_reason(t)]
    if bad or len(set(ids)) != len(ids):
        raise SystemExit(f"task file: {len(bad)} ungradable tasks, {len(ids) - len(set(ids))} repeated ids")
    tasks = rows[:a.limit] if a.limit else rows
    out = Path(a.out_dir) / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"code": {f: sha(ROOT / f) for f in CODE}, "graph": {a.graph: sha(a.graph)}, "tasks": {a.tasks: sha(a.tasks)},
                "n_tasks": len(tasks), "limit": a.limit, "seed": a.seed, "t_c": T_C, "b_max": B_MAX, "model": a.model,
                "thinking": not a.no_thinking, "hosted": bool(a.api_key_env), "tests": "visible"}
    mid = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    mpath = out.with_suffix(".manifest.json")
    if mpath.exists() and json.loads(mpath.read_text()) != manifest:
        raise SystemExit(f"{mpath} differs from this invocation")
    mpath.write_text(json.dumps(manifest, indent=1))
    job = os.environ.get("JOB_ID", "x")
    lock = out.with_suffix(".lock")
    acquire(lock, job, a.takeover)
    try:
        await collect(a, graph, tasks, out, mid, job)
    finally:
        lock.unlink(missing_ok=True)


async def collect(a, graph, tasks, out, mid, job):
    spath = out.with_suffix(".session.json")
    spath.write_text(json.dumps({"state": "open", "job": job, "host": socket.gethostname(), "started": time.strftime("%F %T")}))
    if repair_tail(out):
        print("a cut-off last line was set aside", flush=True)
    have = read_records(out, mid)
    sifs = {img: ensure_sif(img) for img in sorted({t["image_name"] for t in tasks})}
    if a.api_key_env:                                   # hosted model (smoke only): no sampling parameters
        mk = lambda temp: OpenAIChat(a.model, a.base_url, api_key=os.environ[a.api_key_env], concurrency=3 * a.workers,
                                     temperature=None, top_p=None, reasoning_effort="low", token_headroom=4096,
                                     prices=Prices(*a.prices), max_usd=a.max_usd)
        llm = llm_a = llm_b = mk(None)
    else:
        extra = {"top_k": 20}
        if a.no_thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        mk = lambda temp: OpenAIChat(a.model, a.base_url, concurrency=3 * a.workers, temperature=temp, extra_body=extra,
                                     token_headroom=0 if a.no_thinking else 8192)
        llm, llm_a = mk(0.7), mk(0.4)
        llm_b = llm
    todo = [t for t in tasks if episode_id(graph.name, t["instance_id"], a.seed, a.model) not in have]
    print(f"manifest {mid}; {len(tasks)} tasks, seed {a.seed}; {len(have)} done, {len(todo)} to run", flush=True)
    base_cache, base_locks = {}, {}

    def baseline_for(task):
        async def get():
            tid = task["instance_id"]
            async with base_locks.setdefault(tid, asyncio.Lock()):
                if tid not in base_cache:
                    ws = Workspace(sifs[task["image_name"]], tag="base")
                    try:
                        await asyncio.to_thread(ws.setup, task, True, False)
                        base = await visible_failures(ws)
                        if base is None:
                            return None
                        base_cache[tid] = base
                    finally:
                        ws.close()
            return base_cache[tid]
        return get

    gate = asyncio.Semaphore(a.workers)
    t0, n = time.time(), 0
    count = {"ok": 0, "branch_missing": 0, "base_error": 0}
    spent = lambda: sum(getattr(x, "spent", 0) for x in {id(llm): llm, id(llm_a): llm_a}.values())
    with open(out, "a") as f:
        async def one(t):
            nonlocal n
            uid = episode_id(graph.name, t["instance_id"], a.seed, a.model)
            async with gate:
                if getattr(llm, "capped", False):
                    return
                sif = sifs[t["image_name"]]
                ws = Workspace(sif, tag=job)

                async def grade_fn(diff):
                    g_ = await asyncio.to_thread(grade, t, sif, "model", diff)
                    g_["log_tail"] = g_["log_tail"][-600:]
                    return g_
                try:
                    await asyncio.to_thread(ws.setup, t, True)
                    rec = await run_unit(graph, t, ws, llm, llm_a, llm_b, a.seed, a.model, baseline_for(t), grade_fn)
                except Exception as e:
                    rec = {"status": "base_error", "error": f"setup: {type(e).__name__}: {e}"[:1500], "routed": False}
                finally:
                    await asyncio.to_thread(ws.close)
            rec = {"unit_id": uid, "task_id": t["instance_id"], "seed": a.seed, "model": a.model, "graph": graph.name,
                   "manifest": mid, **rec}
            rec["task"] = {"repo_key": t["repo_key"], "strategy": t.get("strategy"),
                           "n_tests": len(t.get("FAIL_TO_PASS") or []) + len(t.get("PASS_TO_PASS") or [])}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            count[rec["status"]] += 1
            b = rec.get("base", {})
            extra = ""
            if rec.get("routed") and rec["status"] == "ok":
                extra = (f"stop={int(b['snaps'][str(T_C)]['resolved'])} cont={int(b['resolved'])}/{b['total']['model_calls']} "
                         f"reset={int(rec['reset']['resolved'])}/{rec['reset']['total']['model_calls']} "
                         + (f"fork={int(rec['fork']['resolved'])}{rec['fork']['selected']}/{rec['fork']['total']['model_calls']}"
                            if "fork" in rec else "fork=off"))
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(todo)} {t['instance_id']} status={rec['status']} routed={rec.get('routed')} "
                  f"exit={b.get('exit_reason')} resolved={b.get('resolved')} calls={b.get('model_calls')} {extra} "
                  f"total=${spent():.2f}" + (f" ERR {rec['error'][:200]}" if rec.get("error") else ""), flush=True)
        await asyncio.gather(*[one(t) for t in todo])
    wall = time.time() - t0
    spath.write_text(json.dumps({"state": "closed", "job": job, "ended": time.strftime("%F %T"), "units": count}))
    print(f"DONE {n} units {count}, {wall:.0f}s, {n / max(wall, 1) * 3600:.0f} units/h, spent ${spent():.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--graph", default="graphs_o1/g-p0-fn-t0-vn-kcon2-c0-snon.yaml")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--takeover", action="store_true")
    p.add_argument("--api-key-env", default="")
    p.add_argument("--prices", type=float, nargs=3, default=[0, 0, 0])
    p.add_argument("--max-usd", type=float, default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", required=True)
    asyncio.run(main(p.parse_args()))
