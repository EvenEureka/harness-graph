"""Study B read-out.  python scripts/sb_analysis.py --dir results/raw/sb --tasks data/sb/tasks.jsonl --seeds 0:1 [--tag x]

Unit: (task, seed).  B4, B5 and B6 are policies "B1, then a second stage if B1's terminal check failed": a unit whose B1
check passed carries B1's outcome and cost; otherwise the branch's outcome, and B1's cost plus the branch's.
An arm enters a contrast only if every unit of the panel has its record; otherwise the gap is reported and the
contrast is left out.  Intervals: 10,000 draws of repositories with all their tasks (task-weighted mean; the runs of
a task stay together)."""
import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"]
WHAT = {"B1": "single loop, small model", "B2": "orchestrator + workers + integrator, small model", "B3": "B2 with the strong model as orchestrator",
        "B4": "B1, then small model continues", "B5": "B1, then strong model continues, patch kept",
        "B6": "B1, then strong model continues, repository restored", "B7": "single loop, strong model",
        "B8": "control: single loop, small model, the orchestrator's evidence up front, four visits",
        "B9": "control: B2's stored plan, one worker for every part, same integrator (a one-part B2 run is its own B9 unit)"}
CONTRASTS = [("B2", "B1", "organizational package at an equal call cap"), ("B3", "B2", "orchestrator model"),
             ("B5", "B4", "second-stage model"), ("B5", "B6", "keeping the first stage's patch"), ("B4", "B1", "50 more calls of the same model"),
             ("B5", "B1", "strong second stage after the check"),
             ("B8", "B1", "evidence up front and a fourth visit, one conversation"), ("B2", "B8", "the team against the stronger single loop"),
             ("B2", "B9", "giving the plan's parts to separate workers"), ("B9", "B8", "plan, worker and fresh integrator against one conversation"), ("B5", "B7", "cascade against the strong model alone"), ("B7", "B1", "model")]


def main(a):
    tasks = [json.loads(l) for l in open(ROOT / a.tasks)]
    if a.limit:
        tasks = tasks[: a.limit]
    repo = {t["instance_id"]: t["repo_key"] for t in tasks}
    seeds = [int(s) for s in a.seeds.split(":")]
    rec, overhead = {}, 0.0
    for f in sorted(glob.glob(str(ROOT / a.dir / "*.jsonl"))):
        for r in map(json.loads, open(f)):
            if r["status"] == "ok" and r["task_id"] in repo and r["seed"] in seeds:
                rec[(r["arm"], r["task_id"], r["seed"])] = r
            elif r["status"] != "ok":
                overhead += sum(r["usd_by_model"].values()) if "usd_by_model" in r else (r.get("cost_usd") or 0.0)   # new spending only
    units = [(t, s) for t in sorted(repo) for s in seeds]
    Y, C, gaps = {}, {}, {}
    for arm in ARMS:
        y, c, miss = [], [], []
        for t, s in units:
            if arm in ("B4", "B5", "B6"):
                b1 = rec.get(("B1", t, s))
                if b1 is None:
                    miss.append((t, s)); continue
                if b1["terminal_check"]["ok"]:
                    y.append(float(b1["resolved"])); c.append(b1["cost_usd"]); continue
                r = rec.get((arm, t, s))
                if r is None:
                    miss.append((t, s)); continue
                y.append(float(r["resolved"])); c.append(b1["cost_usd"] + r["cost_usd"])
            else:
                r = rec.get((arm, t, s))
                if arm == "B9" and r is None:                # a one-part plan already ran with one worker
                    b2 = rec.get(("B2", t, s))
                    r = b2 if b2 is not None and b2["team"]["workers"] == 1 else None
                if r is None:
                    miss.append((t, s)); continue
                y.append(float(r["resolved"])); c.append(r["cost_usd"])
        if miss:
            gaps[arm] = [len(miss), miss[:5]]
        else:
            Y[arm], C[arm] = np.array(y).reshape(len(repo), len(seeds)).mean(1), np.array(c).reshape(len(repo), len(seeds)).mean(1)
    ids = sorted(repo)
    grp = np.array([repo[t] for t in ids])
    gi = {g: np.where(grp == g)[0] for g in sorted(set(grp))}
    keys = sorted(gi)
    rng = np.random.default_rng(0)
    draws = [np.concatenate([gi[g] for g in rng.choice(keys, len(keys))]) for _ in range(10000)]
    ci = lambda v: [round(100 * float(x), 2) for x in np.percentile([v[d].mean() for d in draws], [2.5, 97.5])]
    out = {"tasks": len(ids), "seeds": seeds, "repositories": len(keys), "arms_left_out_incomplete": gaps,
           "collection_overhead_usd_outside_arm_costs": round(overhead, 4),
           "arms": {arm: {"what": WHAT[arm], "repaired": round(100 * float(Y[arm].mean()), 2), "ci95": ci(Y[arm]), "usd_per_task": round(float(C[arm].mean()), 5)} for arm in Y},
           "contrasts": {}, "activation": {}}
    for x, y, why in CONTRASTS:
        if x in Y and y in Y:
            d = Y[x] - Y[y]
            out["contrasts"][f"{x} - {y}"] = {"what": why, "points": round(100 * float(d.mean()), 2), "ci95": ci(d),
                                              "usd_per_task_difference": round(float((C[x] - C[y]).mean()), 5)}
    act = out["activation"]
    if "B9" in Y:                                            # the units B9 ran anew: plans with two or three parts
        multi = np.array([[rec[("B2", t, s)]["team"]["workers"] > 1 for s in seeds] for t in ids])
        yb = {arm: np.array([[float(rec[(arm, t, s)]["resolved"]) if (arm, t, s) in rec else np.nan for s in seeds] for t in ids]) for arm in ("B1", "B2", "B9")}
        out["multi_part_plans"] = {"weighting": "eligible task-seed units", "units": int(multi.sum()), **{arm: round(100 * float(yb[arm][multi].mean()), 2) for arm in yb}}
        d = np.where(multi, yb["B2"] - yb["B9"], 0.0).sum(1)
        n = multi.sum(1)
        out["multi_part_plans"]["B2 - B9"] = {"points": round(100 * float(d.sum() / n.sum()), 2),
                                             "ci95": [round(100 * float(x), 2) for x in np.percentile([d[i].sum() / max(n[i].sum(), 1) for i in draws], [2.5, 97.5])]}
        mu = [(t, s) for i, t in enumerate(ids) for j, s in enumerate(seeds) if multi[i, j]]
        out["multi_part_plans"]["merged_check_passed_without_integrator"] = {arm: round(float(np.mean([rec[(arm, t, s)]["team"].get("merge_check") == "pass" for t, s in mu])), 3) for arm in ("B2", "B9")}
        out["multi_part_plans"]["mean_calls"] = {arm: round(float(np.mean([rec[(arm, t, s)]["model_calls"] for t, s in mu])), 1) for arm in ("B2", "B9")}
    for arm in ("B1", "B7", "B8"):
        rs = [rec[(arm, t, s)] for t, s in units if (arm, t, s) in rec]
        if rs:
            act[arm] = {"runs": len(rs), "terminal_check": dict(Counter(r["terminal_check"]["reason"].split(":")[0] for r in rs)),
                        "exit": dict(Counter(r["exit_reason"] for r in rs)), "check_visits_mean": round(float(np.mean([r["path"].count("check") for r in rs])), 2),
                        "runs_sent_back_by_the_check": round(float(np.mean([r["path"].count("check") > 1 or (r["path"].count("check") == 1 and r["exit_reason"] != "end") for r in rs])), 3),
                        "mean_calls": round(float(np.mean([r["model_calls"] for r in rs])), 1)}
    b1 = [rec[("B1", t, s)] for t, s in units if ("B1", t, s) in rec]
    if b1:
        elig = [r for r in b1 if not r["terminal_check"]["ok"]]
        act["second_stage"] = {"b1_runs": len(b1), "entered": len(elig), "share": round(len(elig) / len(b1), 3),
                               "entered_but_grader_accepts_b1": sum(bool(r["resolved"]) for r in elig),
                               "not_entered_but_grader_rejects_b1": sum(not r["resolved"] for r in b1 if r["terminal_check"]["ok"])}
        for arm in ("B4", "B5", "B6"):
            rs = [rec[(arm, r["task_id"], r["seed"])] for r in elig if (arm, r["task_id"], r["seed"]) in rec]
            if rs:
                act[arm] = {"runs": len(rs), "repaired_of_entered": round(100 * float(np.mean([r["resolved"] for r in rs])), 2),
                            "mean_calls": round(float(np.mean([r["model_calls"] for r in rs])), 1), "exit": dict(Counter(r["exit_reason"] for r in rs)),
                            "usd_per_entered_run": round(float(np.mean([r["cost_usd"] for r in rs])), 5)}
    for arm in ("B2", "B3", "B9"):
        rs = [rec[(arm, t, s)] for t, s in units if (arm, t, s) in rec]
        if rs:
            tm = [r["team"] for r in rs]
            wr = [w for t in tm for w in t.get("worker_runs", [])]
            role = defaultdict(float)
            for t in tm:
                for k, v in t.get("usd_by_role", {}).items():
                    role["workers" if k.startswith("worker") else k] += v / len(tm)
            act[arm] = {"runs": len(rs), **({"note": "the units run anew (plans with two or three parts) only"} if arm == "B9" else {}), "subgoals": dict(Counter(t.get("plan_subgoals", t["workers"]) for t in tm)), "orchestrator_unparsed": sum(t["orchestrator_unparsed"] for t in tm),
                        "merged_check_passed_without_integrator": round(float(np.mean([t.get("merge_check") == "pass" for t in tm])), 3),
                        "worker_diffs_empty": round(float(np.mean([w["patch_lines"] == 0 for w in wr])), 3),
                        "worker_diffs_merged": round(float(np.mean([w["applied"] for w in wr])), 3),
                        "workers_stopped_by_their_cap": round(float(np.mean([str(w["exit"]).startswith("stopped") for w in wr])), 3),
                        "mean_integrator_calls": round(float(np.mean([t.get("integrator_calls", 0) for t in tm])), 1),
                        "mean_calls": round(float(np.mean([r["model_calls"] for r in rs])), 1), "usd_by_role_per_run": {k: round(v, 5) for k, v in role.items()}}
    dest = ROOT / f"results/summary/sb{a.tag}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("DONE", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--seeds", default="0:1")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="")
    main(p.parse_args())
