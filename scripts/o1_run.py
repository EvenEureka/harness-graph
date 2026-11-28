"""Online-control trajectories: one base run per task and a restart branch from every checkpoint it reaches.

Each unit (task, seed) is a base run of one graph up to the call budget and a branch from each checkpoint copy (see
harness_graph/online.py).  Failing tests stay in the workspace.  A unit is one line of <out-dir>/<name>.jsonl.

  status ok              base run and every branch were scored
  status branch_missing  the base run was scored and a branch failed for an engine reason on both attempts: the unit
                         is kept as it is (a base trajectory is never drawn again because a branch failed)
  status base_error      the base run failed for an engine reason (workspace, baseline, copy, diff): the line is an
                         attempt record and the unit runs again on resume

The file is append-only and has one writer: a lock file created atomically is held for the whole run.  A manifest written at the
first start (code, graph, task file, seeds, marks, checkpoints, budget, model) has to match on every resume.  The
records file is named by directory and name and is never passed to qsub as a path.

  python scripts/o1_run.py --tasks data/c1/confirm_a.jsonl --graph graphs_o1/g-p0-fn-t0-vn-kcon2-c0-snon.yaml --seeds 7 \
      --model qwen3.8-27b --base-url http://127.0.0.1:8000/v1 --no-thinking --out-dir results/raw/o1_train/a --name qwen3.8-27b
"""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from harness_graph import Budget, Graph, OpenAIChat
from harness_graph.check import visible_failures
from harness_graph.executor import episode_id
from harness_graph.llm import Prices
from harness_graph.online import run_base, run_branch_retrying
from harness_graph.swe.container import Workspace, ensure_sif
from harness_graph.swe.grading import grade, ungradable_reason

ROOT = Path(__file__).resolve().parents[1]
CODE = ["harness_graph/online.py", "harness_graph/executor.py", "harness_graph/prompts.py", "harness_graph/check.py",
        "harness_graph/graph.py", "harness_graph/llm.py", "harness_graph/swe/container.py", "harness_graph/swe/grading.py",
        "scripts/o1_run.py"]
DONE = ("ok", "branch_missing")


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def acquire(lock: Path, job: str, takeover: bool) -> None:
    """One writer per records file: the lock is created atomically and held until the run ends.  A lock left by a
    job that no longer exists can be taken over; the lock of a live job never."""
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = lock.read_text().strip() or "?"
            if not takeover:
                raise SystemExit(f"{lock} is held by job {owner}: another writer, or a killed job (then pass --takeover)")
            alive = subprocess.run(["qstat", "-j", owner], capture_output=True).returncode == 0 if owner.isdigit() else True
            if alive:
                raise SystemExit(f"{lock} is held by job {owner}, which is still known to the scheduler")
            lock.unlink()
            continue
        os.write(fd, job.encode())
        os.close(fd)
        return
    raise SystemExit(f"{lock} could not be acquired")


def repair_tail(path: Path) -> bool:
    """A last line cut off by a kill is moved to <name>.fragments and the file is cut back to its last complete line,
    in place, so that the next record does not run into the fragment."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1
    with open(path.with_suffix(".fragments"), "ab") as g:
        g.write(data[cut:] + b"\n")
    with open(path, "r+b") as f:
        f.truncate(cut)
    return True


def read_records(path: Path, mid: str) -> set[str]:
    """Units that need no further run.  A foreign, repeated or unreadable record stops the job."""
    done: set[str] = set()
    if not path.exists():
        return done
    lines = path.read_text().split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            raise SystemExit(f"{path}: line {i + 1} is not a record")
        if e.get("manifest") != mid:
            raise SystemExit(f"{path}: line {i + 1} belongs to another manifest ({e.get('manifest')}, this run is {mid})")
        if e.get("status") in DONE:
            if e["unit_id"] in done:
                raise SystemExit(f"{path}: unit {e['unit_id']} is stored twice")
            done.add(e["unit_id"])
    return done


def slim(run: dict) -> dict:
    """A failed attempt: what happened and what it used, without the transcript."""
    return {k: run.get(k) for k in ("episode_id", "status", "error", "exit_reason", "total", "model_calls", "prompt_tokens",
                                    "completion_tokens", "cost_usd", "origin", "judges")}


async def main(a):
    asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(8 * a.workers + 8))
    graph = Graph.load(a.graph)
    rows = [json.loads(l) for l in open(a.tasks) if l.strip()]
    bad = [t["instance_id"] for t in rows if ungradable_reason(t)]
    ids = [t["instance_id"] for t in rows]
    if bad or len(set(ids)) != len(ids):
        raise SystemExit(f"task file: {len(bad)} ungradable tasks, {len(ids) - len(set(ids))} repeated ids")
    tasks = rows[:a.limit] if a.limit else rows
    marks = sorted(int(x) for x in a.marks.split(":") if x)
    forks = sorted(int(x) for x in a.forks.split(":") if x)
    seeds = [int(s) for s in a.seeds.split(":")]
    if len(set(seeds)) != len(seeds) or any(f >= a.model_calls for f in forks + marks):
        raise SystemExit("repeated seeds, or a mark at or beyond the call budget")

    out = Path(a.out_dir) / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"code": {f: sha(ROOT / f) for f in CODE}, "graph": {a.graph: sha(a.graph)}, "graph_name": graph.name,
                "tasks": {a.tasks: sha(a.tasks)}, "n_tasks": len(tasks), "limit": a.limit, "seeds": seeds, "marks": marks,
                "checkpoints": forks, "model": a.model, "model_calls": a.model_calls, "wall_s": a.wall_s,
                "estimates": not a.no_judge, "thinking": not a.no_thinking, "hosted": bool(a.api_key_env),
                "reasoning_effort": a.reasoning_effort if a.api_key_env else None, "tests": "visible"}
    mid = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    mpath = out.with_suffix(".manifest.json")
    if mpath.exists():
        if json.loads(mpath.read_text()) != manifest:
            raise SystemExit(f"{mpath} differs from this invocation: resume with the frozen code and settings, or use a new directory")
    else:
        mpath.write_text(json.dumps(manifest, indent=1))
    spath, lock = out.with_suffix(".session.json"), out.with_suffix(".lock")
    job = os.environ.get("JOB_ID", "x")
    acquire(lock, job, a.takeover)
    try:
        await collect(a, graph, tasks, marks, forks, seeds, out, mid, spath, job)
    finally:
        lock.unlink(missing_ok=True)


async def collect(a, graph, tasks, marks, forks, seeds, out, mid, spath, job):
    spath.write_text(json.dumps({"state": "open", "job": job, "host": socket.gethostname(), "started": time.strftime("%F %T")}))
    if repair_tail(out):
        print(f"a cut-off last line was moved to {out.with_suffix('.fragments').name}", flush=True)
    have = read_records(out, mid)

    sifs = {img: ensure_sif(img) for img in sorted({t["image_name"] for t in tasks})}
    if a.api_key_env:
        if a.max_usd is None:
            raise SystemExit("--max-usd is required with --api-key-env")
        llm = OpenAIChat(a.model, a.base_url, api_key=os.environ[a.api_key_env], concurrency=2 * a.workers,
                         temperature=None, top_p=None, reasoning_effort=a.reasoning_effort, token_headroom=4096,
                         prices=Prices(*a.prices), max_usd=a.max_usd)
    else:
        extra = {"top_k": 20}
        if a.no_thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        llm = OpenAIChat(a.model, a.base_url, concurrency=2 * a.workers, extra_body=extra,
                         token_headroom=0 if a.no_thinking else 8192)
    budget = Budget(model_calls=a.model_calls, wall_s=a.wall_s)
    todo = [(t, s) for s in seeds for t in tasks if episode_id(graph.name, t["instance_id"], s, a.model) not in have]
    print(f"manifest {mid}; graph {graph.name}; {len(tasks)} tasks x seeds {seeds}; marks {marks}; checkpoints {forks}; "
          f"{len(have)} done, {len(todo)} to run", flush=True)

    base_cache: dict[str, set | None] = {}
    base_locks: dict[str, asyncio.Lock] = {}

    def baseline_for(task):
        async def get():
            tid = task["instance_id"]
            async with base_locks.setdefault(tid, asyncio.Lock()):
                if tid not in base_cache:
                    ws = Workspace(sifs[task["image_name"]], tag="base")
                    try:
                        await asyncio.to_thread(ws.setup, task, True, False)   # tests visible: failures of the healthy repository
                        base = await visible_failures(ws)
                        if base is None:
                            return None
                        base_cache[tid] = base
                    finally:
                        ws.close()
            return base_cache[tid]
        return get

    gate = asyncio.Semaphore(a.workers)
    t0, n, solved = time.time(), 0, 0
    count = {"ok": 0, "branch_missing": 0, "base_error": 0}
    with open(out, "a") as f:
        async def one(t, s):
            nonlocal n, solved
            uid = episode_id(graph.name, t["instance_id"], s, a.model)
            async with gate:
                if getattr(llm, "capped", False):
                    return
                sif = sifs[t["image_name"]]
                ws = Workspace(sif, tag=job, cmd_timeout=budget.cmd_timeout_s)
                rec = {"unit_id": uid, "graph": graph.name, "task_id": t["instance_id"], "seed": s, "model": a.model,
                       "status": "ok", "error": "", "manifest": mid, "branches": {}, "branch_attempts": {}}
                caps = {}

                async def grade_fn(diff):
                    g_ = await asyncio.to_thread(grade, t, sif, "model", diff)
                    g_["log_tail"] = g_["log_tail"][-600:]
                    return g_
                try:
                    try:
                        await asyncio.to_thread(ws.setup, t, True)
                        base = await run_base(graph, t, ws, llm, s, a.model, budget, baseline_for(t), grade_fn, marks,
                                              forks, not a.no_judge)
                        caps = base.captures
                        rec["base"] = base.to_dict()
                        if base.episode.status != "ok":
                            rec["status"], rec["error"] = "base_error", base.episode.error[:1500]
                    except Exception as e:
                        rec["status"], rec["error"] = "base_error", f"setup: {type(e).__name__}: {e}"[:1500]
                    if rec["status"] == "ok":
                        results = await asyncio.gather(*[
                            run_branch_retrying(graph, t, caps[c], llm, s, a.model, budget, baseline_for(t), grade_fn,
                                                marks, forks, not a.no_judge) for c in sorted(caps)])
                        for c, runs in zip(sorted(caps), results):      # every attempt is stored before the status is set
                            rec["branches"][str(c)] = runs[-1].to_dict()
                            rec["branch_attempts"][str(c)] = [slim(r.to_dict()) for r in runs[:-1]]
                            if runs[-1].episode.status != "ok":
                                rec["status"] = "branch_missing"
                                rec["error"] += f"branch at {c}: {runs[-1].episode.error[:400]} | "
                finally:
                    await asyncio.to_thread(ws.close)
                    for c in caps.values():
                        await asyncio.to_thread(c.ws.close)
            rec["task"] = {k: t.get(k) for k in ("repo_key", "strategy", "gold_files")}
            rec["task"]["n_f2p"], rec["task"]["problem_chars"] = len(t.get("FAIL_TO_PASS") or []), len(t["problem_statement"])
            rec["budget"] = {"model_calls": budget.model_calls, "wall_s": budget.wall_s}
            usage = [rec.get("base", {}), *rec["branches"].values(), *[x for v in rec["branch_attempts"].values() for x in v]]
            judges = [j for r in usage for j in (r.get("judges") or {}).values()]
            # everything this unit spent, failed attempts and estimate questions included (a policy's own cost is
            # computed in the analysis from the path it takes, not from this number)
            rec["cost_usd"] = round(sum(float(r.get("cost_usd") or 0) for r in usage + judges), 6)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            count[rec["status"]] += 1
            b = rec.get("base", {})
            solved += bool(b.get("resolved"))
            br = " ".join(f"r{c}={int(v.get('resolved', False))}/{v.get('total', {}).get('model_calls')}"
                          for c, v in rec["branches"].items())
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(todo)} {uid} status={rec['status']} exit={b.get('exit_reason')} "
                  f"resolved={b.get('resolved')} calls={b.get('model_calls')} {br} total=${getattr(llm, 'spent', 0):.2f}"
                  + (f" ERR {rec['error'][:200]}" if rec["error"] else ""), flush=True)
        await asyncio.gather(*[one(*x) for x in todo])
    wall = time.time() - t0
    spath.write_text(json.dumps({"state": "closed", "job": job, "ended": time.strftime("%F %T"), "units": count}))
    print(f"DONE {n} units {count}, {solved} base runs resolved, {wall:.0f}s, {n / max(wall, 1) * 3600:.0f} units/h, "
          f"spent ${getattr(llm, 'spent', 0):.2f}", flush=True)
    if n and (count["base_error"] + count["branch_missing"]) / n > a.max_error_rate:
        raise SystemExit(f"engine error rate above {a.max_error_rate:.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--graph", required=True, help="one graph file")
    p.add_argument("--seeds", required=True, help="colon-separated; there is no default")
    p.add_argument("--limit", type=int, default=0, help="first N tasks only (smoke)")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--workers", type=int, default=10, help="units in flight (a unit runs its branches concurrently)")
    p.add_argument("--model-calls", type=int, default=100, help="execution calls: agent steps and the summary")
    p.add_argument("--wall-s", type=float, default=21600, help="set so that it never binds; a run ended by it is counted")
    p.add_argument("--marks", default="25:30:40:50:60:75:90")
    p.add_argument("--forks", default="25:50:75", help="checkpoints: marks from which a restart branch is run")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--takeover", action="store_true", help="the session marker is open because its job was killed")
    p.add_argument("--api-key-env", default="")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--prices", type=float, nargs=3, default=[0, 0, 0])
    p.add_argument("--max-usd", type=float, default=None)
    p.add_argument("--max-error-rate", type=float, default=0.05)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", required=True)
    asyncio.run(main(p.parse_args()))
