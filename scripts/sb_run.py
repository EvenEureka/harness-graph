"""Study B runner: arms B1-B7 on multi-file SWE-smith tasks, tests visible.  Resumable, append-only.

  python scripts/sb_run.py --tasks data/sb/tasks.jsonl --seeds 0:1 --arms B1:B4:B5:B6 --out-dir results/raw/sb --name cascade
      --small-model gpt-6-luna --small-key-env KEY --small-prices 0.1 0.01 0.5 --max-usd-small 20
      --strong-model gpt-6.1-terra --strong-key-env KEY --strong-prices 1 0.05 5 --max-usd-strong 40

  B1 single loop, small model, 50 calls            B7 single loop, strong model, 50 calls
  B2 orchestrator + workers + integrator, small    B3 the same with the strong model as orchestrator
  B4 / B5 / B6 second stage after a B1 run whose terminal check failed: small continues / strong continues with the
  patch kept / strong continues with the repository restored; each on its own copy of the B1 workspace, 50 more calls.
B4-B6 start from the end state of the B1 run of the same task and seed.  That state (conversation, check verdict,
workspace directory) is written to <out-dir>/<name>.ckpt/ before the branches start and removed when every requested
branch has a scored record; a later start runs the missing branches from it and never repeats a scored B1.
The arms are part of the manifest: a file holds one set of arms, and a start with other arms needs another --name.
The allowances are per output file and per model: what the file records for a model is subtracted first.  A start
that is cut off leaves its session marker open; the next start needs --reconcile-usd-small/-strong (upper bounds of
what the cut-off start can have spent beyond its records).
"""
import argparse
import asyncio
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_graph import load_battery  # noqa: E402
from harness_graph.check import visible_failures  # noqa: E402
from harness_graph.executor import Budget, episode_id  # noqa: E402
from harness_graph.llm import OpenAIChat, Prices  # noqa: E402
from harness_graph.online import clone_workspace  # noqa: E402
from harness_graph.swe.container import Workspace, ensure_sif  # noqa: E402
from harness_graph.swe.grading import grade  # noqa: E402
from harness_graph.teamb import Terminal, second, single, team, with_visits  # noqa: E402

SECOND = {"B4": ("small", False), "B5": ("strong", False), "B6": ("strong", True)}
CODE = ["harness_graph/teamb.py", "harness_graph/executor.py", "harness_graph/check.py", "harness_graph/swe/container.py",
        "harness_graph/swe/grading.py", "harness_graph/prompts.py", "harness_graph/llm.py", "harness_graph/online.py", "scripts/sb_run.py",
        "graphs_sb/sb-check-retry.yaml"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def usd_by_model(rec, small, strong):
    if rec.get("team"):
        by = rec["team"].get("usd_by_role", {})
        o = 0.0 if rec["team"].get("orchestrator_reused") else by.get("orchestrator", 0.0)   # a reused plan was paid for in its own record
        out = {rec["team"]["orchestrator_model"]: o}
        out[small] = out.get(small, 0.0) + sum(v for k, v in by.items() if k != "orchestrator")
        return out
    return {rec["model"]: rec.get("cost_usd", 0.0)}


async def main(a):
    asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(6 * a.workers + 8))
    arms = a.arms.split(":")
    if set(arms) & set(SECOND) and "B1" not in arms:
        raise SystemExit("B4, B5 and B6 start from the B1 run of the same process: add B1")
    graph = load_battery(ROOT / "graphs_sb")[0]
    tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
    if a.limit:
        tasks = tasks[: a.limit]
    seeds = [int(s) for s in a.seeds.split(":")]
    man = {"code": {f: sha(ROOT / f) for f in CODE}, "tasks": sha(a.tasks), "small": [a.small_model, a.small_effort, list(a.small_prices)],
           "strong": [a.strong_model, a.strong_effort, list(a.strong_prices)], "calls": a.model_calls, "worker_calls": a.worker_calls,
           "no_thinking": a.no_thinking, "wall_s": a.wall_s, "arms": sorted(arms), **({"seeds": seeds, "limit": a.limit} if set(arms) & {"B8", "B9"} else {}), **({"plans": sha(ROOT / a.plans / "team.jsonl")} if "B9" in arms else {}), "workers_do_not_change_results": True, "sampling": "provider default temperature and top_p; per-call seed from the episode id"}
    mid = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / a.out_dir / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out.parent / f"{a.name}.ckpt"
    ckpt.mkdir(exist_ok=True)
    have, spent, first = set(), {a.small_model: 0.0, a.strong_model: 0.0}, {}
    past = [json.loads(l) for l in open(out) if l.strip()] if out.exists() else []
    other = {r["manifest"] for r in past} - {mid} - set(a.after_patch)
    if other:                                                # checked before anything of this start is written
        raise SystemExit(f"{out} was written under another manifest ({sorted(other)}, now {mid})")
    mf = out.parent / f"{a.name}.manifest.json"
    if a.after_patch and mf.exists() and not (out.parent / f"{a.name}.manifest.{a.after_patch[-1]}.json").exists():
        os.replace(mf, out.parent / f"{a.name}.manifest.{a.after_patch[-1]}.json")   # the earlier manifest stays on disk
    mf.write_text(json.dumps(man, indent=1))
    session = out.parent / f"{a.name}.session.json"
    if session.exists() and json.loads(session.read_text()).get("state") == "open":
        if a.reconcile_usd_small is None or a.reconcile_usd_strong is None:
            raise SystemExit(f"{session} is open: the last start was cut off and paid calls may be unrecorded. Start again with "
                             "--reconcile-usd-small and --reconcile-usd-strong (upper bounds of that unrecorded spending).")
        note = {"episode_id": f"reconciliation/{int(time.time())}", "arm": "-", "status": "reconciliation", "manifest": mid,
                "usd_by_model": {a.small_model: a.reconcile_usd_small, a.strong_model: a.reconcile_usd_strong},
                "cost_usd": a.reconcile_usd_small + a.reconcile_usd_strong, "note": "upper bound on unrecorded spending of a cut-off start"}
        with open(out, "a") as f:
            f.write(json.dumps(note) + "\n")
        past.append(note)
    for r in past:
        for m, v in r["usd_by_model"].items():
            spent[m] = spent.get(m, 0.0) + v
        if r["status"] == "ok":
            have.add((r["arm"], r["task_id"], r["seed"]))
            if r["arm"] == "B1":
                first[(r["task_id"], r["seed"])] = r

    def make(model, url, key_env, prices, effort, cap):
        if key_env:
            left = cap - spent.get(model, 0.0)
            return OpenAIChat(model, url, api_key=os.environ[key_env], concurrency=a.workers, temperature=None, top_p=None,
                              reasoning_effort=effort, token_headroom=4096, prices=Prices(*prices), max_usd=max(left, 0.0))
        extra = {"top_k": 20}
        if a.no_thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        return OpenAIChat(model, url, concurrency=a.workers, extra_body=extra, token_headroom=0 if a.no_thinking else 8192)
    small = make(a.small_model, a.small_url, a.small_key_env, a.small_prices, a.small_effort, a.max_usd_small)
    strong = small
    if set(arms) & {"B3", "B5", "B6", "B7"}:
        strong = make(a.strong_model, a.strong_url, a.strong_key_env, a.strong_prices, a.strong_effort, a.max_usd_strong)
    llm_of = {"small": (small, a.small_model), "strong": (strong, a.strong_model)}
    sifs = {img: ensure_sif(img) for img in sorted({t["image_name"] for t in tasks})}
    budget = Budget(model_calls=a.model_calls, wall_s=a.wall_s)
    base_cache, base_locks = {}, {}

    def baseline_for(task):
        async def get():
            """Failing visible tests on the healthy repository, measured once per task in a separate workspace."""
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

    plans = {}
    if "B9" in arms:                                         # the latest scored B2 record of every unit: its plan and the log of its call
        for l in open(ROOT / a.plans / "team.jsonl"):
            r = json.loads(l)
            if r["status"] == "ok" and r["arm"] == "B2":
                plans[(r["task_id"], r["seed"])] = {"goals": r["team"]["subgoals"], "log": r["node_logs"][0], "episode_id": r["episode_id"],
                                                    "workers": r["team"]["workers"], "unparsed": r["team"]["orchestrator_unparsed"]}
        if any(p_["log"]["node"] != "orchestrate" for p_ in plans.values()):
            raise SystemExit("a stored plan does not start with the orchestrator's log")
    units, lost = [], []                                     # (kind, task, seed, arms): a cascade, its missing branches, or one arm
    want = [arm for arm in arms if arm in SECOND]
    for s in seeds:
        for t in tasks:
            tid = t["instance_id"]
            if "B1" in arms and ("B1", tid, s) not in have:
                units.append(("cascade", t, s, want))
            elif "B1" in arms and not first[(tid, s)]["terminal_check"]["ok"]:
                missing = [arm for arm in want if (arm, tid, s) not in have]
                if missing and (ckpt / f"{tid}_s{s}.json").exists():
                    units.append(("branches", t, s, missing))
                elif missing:
                    lost.append((tid, s, missing))
            for arm in ("B2", "B3", "B7", "B8"):
                if arm in arms and (arm, tid, s) not in have:
                    units.append((arm, t, s, []))
            if "B9" in arms and ("B9", tid, s) not in have:
                if (tid, s) not in plans:
                    raise SystemExit(f"B9 needs the stored B2 plan of every unit; none for {tid} s{s}")
                if plans[(tid, s)]["workers"] > 1:           # a one-part plan already ran with one worker: its B2 record is the B9 unit
                    units.append(("B9", t, s, []))
    if lost:
        print(f"WARNING {len(lost)} scored B1 runs have missing branches and no checkpoint (they stay missing): {lost[:5]}", flush=True)
    print(f"manifest {mid}; arms {arms}; {len(tasks)} tasks x {len(seeds)} seeds; {len(have)} records scored, {len(units)} units to run; "
          f"spent so far {json.dumps({k: round(v, 3) for k, v in spent.items()})}", flush=True)
    session.write_text(json.dumps({"state": "open", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "job": os.environ.get("JOB_ID", "")}))
    gate = asyncio.Semaphore(a.workers)
    t0, count = time.time(), {"ok": 0, "engine_error": 0, "spend_interrupted": 0, "solved": 0}
    job = os.environ.get("JOB_ID", "x")
    with open(out, "a") as f:
        def write(res, t):
            rec = res.to_dict()
            rec["usd_by_model"] = usd_by_model(rec, a.small_model, a.strong_model)
            rec["task"] = {k: t.get(k) for k in ("repo_key", "strategy", "gold_files")}
            rec["tests"], rec["budget"], rec["manifest"] = "visible", {"model_calls": a.model_calls}, mid
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            count[rec["status"]] += 1
            count["solved"] += bool(rec["resolved"])
            print(f"[{time.strftime('%H:%M:%S')}] {rec['arm']} {rec['task_id']} s{rec['seed']} status={rec['status']} exit={rec['exit_reason']} "
                  f"resolved={rec['resolved']} check={rec.get('terminal_check', {}).get('reason')} calls={rec['model_calls']} "
                  f"path={'>'.join(rec['path'])[:120]} usd={rec['cost_usd']:.4f} total=${small.spent + (strong.spent if strong is not small else 0):.2f}"
                  + (f" ERROR {rec['error'][:300]}" if rec["error"] else ""), flush=True)
            return rec

        async def branches(t, s, ws, term, todo, grade_fn, base):
            """Every branch on its own copy of ``ws``; all of them end before the caller touches ``ws`` again."""
            async def branch(arm):
                which, restore = SECOND[arm]
                llm, model = llm_of[which]
                for _ in range(2):                           # a second copy if the first attempt is an engine error
                    ws2 = None
                    try:
                        ws2 = await asyncio.to_thread(clone_workspace, ws)
                        r = await second(graph, t, ws2, term, llm, s, model, budget, base, grade_fn, arm, restore)
                        status = write(r, t)["status"]
                    except Exception as e:                   # the copy itself failed: counted, the checkpoint stays
                        print(f"BRANCH ERROR {arm} {t['instance_id']} s{s}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                        count["engine_error"] += 1
                        status = "engine_error"
                    finally:
                        if ws2 is not None:
                            await asyncio.to_thread(ws2.close)
                    if status != "engine_error":
                        return status
                return "engine_error"
            done = await asyncio.gather(*(branch(arm) for arm in todo))
            return all(d == "ok" for d in done)

        async def one(kind, t, s, todo):
            async with gate:
                if small.capped or strong.capped:
                    return
                sif = sifs[t["image_name"]]
                tid = t["instance_id"]
                cj, ct = ckpt / f"{tid}_s{s}.json", ckpt / f"{tid}_s{s}.tar"

                async def grade_fn(diff):
                    g_ = await asyncio.to_thread(grade, t, sif, "model", diff)
                    g_["log_tail"] = g_["log_tail"][-600:]
                    return g_
                base = baseline_for(t)
                ws = None
                try:
                    try:
                        if kind == "branches":
                            saved = json.loads(cj.read_text())
                            ws = await asyncio.to_thread(Workspace.load, sif, str(ct), saved["workspace"], job)
                        else:
                            ws = Workspace(sif, tag=job, cmd_timeout=budget.cmd_timeout_s)
                            await asyncio.to_thread(ws.setup, t, True)
                            ws.new_files = True
                    except Exception as e:
                        print(f"SETUP ERROR {kind} {tid} s{s}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                        count["engine_error"] += 1
                        return
                    if kind == "B2":
                        write(await team(graph, t, ws, small, small, s, a.small_model, a.small_model, base, grade_fn, "B2",
                                         a.model_calls, a.worker_calls, budget), t)
                    elif kind == "B3":
                        write(await team(graph, t, ws, small, strong, s, a.small_model, a.strong_model, base, grade_fn, "B3",
                                         a.model_calls, a.worker_calls, budget), t)
                    elif kind == "B8":
                        write(await single(with_visits(graph, 4), t, ws, small, s, a.small_model, budget, base, grade_fn, "B8", evidence=True), t)
                    elif kind == "B9":
                        write(await team(graph, t, ws, small, small, s, a.small_model, a.small_model, base, grade_fn, "B9",
                                         a.model_calls, a.worker_calls, budget, plan=plans[(tid, s)]), t)
                    elif kind == "B7":
                        write(await single(graph, t, ws, strong, s, a.strong_model, budget, base, grade_fn, "B7"), t)
                    elif kind == "branches":
                        if await branches(t, s, ws, Terminal(**saved["terminal"]), todo, grade_fn, base):
                            cj.unlink(), ct.unlink()
                    else:
                        r1 = await single(graph, t, ws, small, s, a.small_model, budget, base, grade_fn, "B1")
                        if r1.episode.status == "ok" and not r1.terminal.check_ok and todo:
                            # the end state is on disk before the B1 record is: a scored B1 that needs branches has its checkpoint
                            try:
                                meta = await asyncio.to_thread(ws.save, str(ct))
                            except Exception as e:           # no checkpoint, no B1 record: the unit runs again at the next start
                                print(f"CHECKPOINT ERROR {tid} s{s}: {str(e)[:300]}", flush=True)
                                count["engine_error"] += 1
                                return
                            cj.write_text(json.dumps({"terminal": dataclasses.asdict(r1.terminal), "workspace": meta}))
                            write(r1, t)
                            if await branches(t, s, ws, r1.terminal, todo, grade_fn, base):
                                cj.unlink(), ct.unlink()
                        else:
                            write(r1, t)
                finally:
                    if ws is not None:
                        await asyncio.to_thread(ws.close)
        await asyncio.gather(*(one(*u) for u in units))
    session.write_text(json.dumps({"state": "closed", "ended": time.strftime("%Y-%m-%d %H:%M:%S")}))
    n = count["ok"] + count["engine_error"] + count["spend_interrupted"]
    capped = small.capped or strong.capped
    print(f"DONE {n} records, {count['ok']} scored ({count['solved']} resolved), {count['engine_error']} engine errors, "
          f"{count['spend_interrupted']} interrupted by an allowance, {time.time() - t0:.0f}s, spent small ${spent.get(a.small_model, 0) + small.spent:.2f}"
          f" strong ${spent.get(a.strong_model, 0) + (strong.spent if strong is not small else 0):.2f}" + (" (ALLOWANCE REACHED: the set is incomplete)" if capped else ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seeds", default="0")
    p.add_argument("--arms", required=True, help="colon-separated, from B1..B9")
    p.add_argument("--plans", default="", help="B9: directory whose team.jsonl holds the B2 records with the plans to reuse")
    for k, model in (("small", "gpt-6-luna"), ("strong", "gpt-6.1-terra")):
        p.add_argument(f"--{k}-model", default=model)
        p.add_argument(f"--{k}-url", default="https://api.openai.com/v1")
        p.add_argument(f"--{k}-key-env", default="", help="env var with the API key; empty for a local server")
        p.add_argument(f"--{k}-prices", type=float, nargs=3, default=[0, 0, 0])
        p.add_argument(f"--{k}-effort", default="low")
        p.add_argument(f"--max-usd-{k}", type=float, default=0.0)
    p.add_argument("--after-patch", nargs="*", default=[], help="earlier manifest ids whose records stay valid after a recorded "
                   "code repair that does not change what a scored run does (each record keeps the id it was written under)")
    p.add_argument("--reconcile-usd-small", type=float, default=None)
    p.add_argument("--reconcile-usd-strong", type=float, default=None)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--model-calls", type=int, default=50)
    p.add_argument("--worker-calls", type=int, default=30)
    p.add_argument("--wall-s", type=float, default=3600)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", required=True)
    asyncio.run(main(p.parse_args()))
