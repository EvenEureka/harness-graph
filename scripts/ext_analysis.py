"""Read-out of the nine-graph extension on AppWorld and PlanCraft (EXPERIMENT_PLAN.md, 2026-12-08).

Per benchmark, model and graph: success overall and by the benchmark's difficulty level, mean calls, tokens and cost,
how often the new nodes acted, and the paired difference to the incremental graph of the first panel on the same
tasks and run indices (AppWorld: runs 0 and 1, scenario bootstrap; PlanCraft: runs 0 to 2, task bootstrap inside
strata).  Refuses an incomplete panel unless --allow-incomplete is given.  Writes results/summary/ext_panel.json.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["gpt-6-luna", "gpt-6.1-terra"]
B = {"appworld": {"old": "results/raw/aw_challenge", "new": "results/raw/aw_ext", "base": "aw-g0-incremental", "new_runs": [0, 1],
                  "graphs": ["aw-g0-incremental", "aw-g1-plan-execute", "aw-g2-program-rewrite", "aw-g3-compact", "aw-g4-review", "aw-g5-review-fresh",
                             "aw-g6-judge-retry", "aw-g7-judge-reflect", "aw-g8-judge-restart"],
                  "levels": ["1", "2", "3"]},
     "plancraft": {"old": "results/raw/pc", "new": "results/raw/pc_ext", "base": "pc-g0-incremental", "new_runs": [0, 1, 2],
                   "graphs": ["pc-g0-incremental", "pc-g1-plan-act", "pc-g2-gate-act", "pc-g3-compact", "pc-g4-review", "pc-g5-review-fresh",
                              "pc-g6-judge-retry", "pc-g7-judge-reflect", "pc-g8-judge-restart"],
                   "levels": ["easy", "medium", "hard", "impossible"]}}


def level(bench, r):
    return str(r["grade"]["difficulty"]) if bench == "appworld" else r["task"]["stratum"]


def group(bench, task, lev):
    return task.split("_")[0] if bench == "appworld" else lev        # bootstrap unit (scenario) / stratum


def load(path):
    out = defaultdict(dict)                                           # graph -> (task, run) -> record
    bad = 0
    if not path.exists():
        return out, bad
    for line in open(path):
        r = json.loads(line)
        if r["status"] != "ok":
            bad += 1
            continue
        out[r["graph"]][(r["task_id"], int(r["run"]))] = r
    return out, bad


def main(a):
    rng = np.random.default_rng(0)
    res = {"verdict": "complete", "bootstrap_draws": a.draws, "note": "differences pair each new graph with the first panel's incremental graph on the "
           "same tasks and run indices; the two panels were collected on different dates"}
    for bench, cfg in B.items():
        res[bench] = {}
        for m in MODELS:
            old, _ = load(ROOT / cfg["old"] / f"{m}.jsonl")
            new, bad = load(ROOT / cfg["new"] / f"{m}.jsonl")
            recs = {**old, **new}
            tasks = sorted({t for t, _ in old[cfg["base"]]})
            lev = {t: level(bench, old[cfg["base"]][(t, 0)]) for t in tasks}
            out = {"tasks": len(tasks), "records_not_scored_in_new_file": bad, "graphs": {}}
            for g in cfg["graphs"]:
                runs = [0, 1, 2] if g in old else cfg["new_runs"]
                have = recs.get(g, {})
                missing = [(t, k) for t in tasks for k in runs if (t, k) not in have]
                if missing:
                    res["verdict"] = "incomplete"
                    if not a.allow_incomplete:
                        raise SystemExit(f"{bench} {m} {g}: {len(missing)} cells missing, e.g. {missing[:3]}")
                rs = [have[(t, k)] for t in tasks for k in runs if (t, k) in have]
                if not rs:
                    continue
                y = lambda sel: float(np.mean([np.mean([have[(t, k)]["resolved"] for k in runs if (t, k) in have]) for t in sel if any((t, k) in have for k in runs)]))
                d = {"runs_per_task": len(runs), "scored": len(rs), "missing": len(missing), "success": y(tasks),
                     "by_level": {l: y([t for t in tasks if lev[t] == l]) for l in cfg["levels"]},
                     "calls": float(np.mean([r["model_calls"] for r in rs])), "tokens": float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in rs])),
                     "usd_per_run": float(np.mean([r["cost_usd"] for r in rs])), "usd_total": float(np.sum([r["cost_usd"] for r in rs])),
                     "exit": {e: sum(r["exit_reason"] == e for r in rs) for e in sorted({r["exit_reason"] for r in rs})}}
                if g not in old:
                    d["runs_with_compaction"] = float(np.mean([r.get("compactions", 0) > 0 for r in rs]))
                    d["runs_with_judge"] = float(np.mean([len(r.get("judge", [])) > 0 for r in rs]))
                    d["runs_with_rejection"] = float(np.mean([any(j["verdict"] in ("REJECT", "NOT_COMPLETED") for j in r.get("judge", [])) for r in rs]))
                    d["unparsed_verdicts"] = sum(j["verdict"] == "UNPARSED" for r in rs for j in r.get("judge", []))
                    d["runs_with_restart"] = float(np.mean([r.get("resets", 0) > 0 for r in rs]))
                    # sent back = the run left a review or reflect node, or re-entered execution after a judge visit
                    after = lambda r: "judge" in r["path"] and len(r["path"]) > list(r["path"]).index("judge") + 1
                    d["runs_sent_back"] = float(np.mean([any(n in r["path"] for n in ("review", "reflect")) or after(r) for r in rs]))
                    base = old[cfg["base"]]
                    pt = [t for t in tasks if all((t, k) in have and (t, k) in base for k in cfg["new_runs"])]
                    if not pt:                                      # nothing paired yet (incomplete panel)
                        out["graphs"][g] = d
                        continue
                    diff = np.array([np.mean([float(have[(t, k)]["resolved"]) - float(base[(t, k)]["resolved"]) for k in cfg["new_runs"]]) for t in pt])
                    grp = np.array([group(bench, t, lev[t]) for t in pt])
                    draws = []
                    if bench == "appworld":                         # redraw scenarios, keep all their tasks
                        names = sorted(set(grp))
                        idx = {n: np.where(grp == n)[0] for n in names}
                        for _ in range(a.draws):
                            pick = np.concatenate([idx[n] for n in rng.choice(names, len(names))])
                            draws.append(diff[pick].mean())
                    else:                                           # redraw tasks inside each stratum
                        idx = [np.where(grp == n)[0] for n in sorted(set(grp))]
                        for _ in range(a.draws):
                            draws.append(np.concatenate([diff[rng.choice(i, len(i))] for i in idx]).mean())
                    d["minus_incremental"] = {"tasks": len(pt), "runs": cfg["new_runs"], "mean": float(diff.mean()),
                                              "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                                              "base_success_same_runs": float(np.mean([np.mean([base[(t, k)]["resolved"] for k in cfg["new_runs"]]) for t in pt]))}
                out["graphs"][g] = d
            out["usd_scored_runs_new_file"] = float(sum(d["usd_total"] for g, d in out["graphs"].items() if g not in old))
            res[bench][m] = out
    Path(a.out).write_text(json.dumps(res, indent=1))
    for bench in B:
        for m in MODELS:
            print(bench, m, "new-file scored-run cost $%.2f" % res[bench][m]["usd_scored_runs_new_file"])
            for g, d in res[bench][m]["graphs"].items():
                mi = d.get("minus_incremental")
                print(f"  {g:24s} n={d['scored']:5d} miss={d['missing']:4d} success {100 * d['success']:5.1f}  levels " + " ".join(f"{100 * v:5.1f}" for v in d["by_level"].values())
                      + f"  calls {d['calls']:5.1f} tokens {d['tokens'] / 1000:6.1f}k" + (f"  vs incremental {100 * mi['mean']:+5.1f} [{100 * mi['ci'][0]:+.1f}, {100 * mi['ci'][1]:+.1f}]"
                         f"  sent back {100 * d['runs_sent_back']:.0f}% rejected {100 * d['runs_with_rejection']:.0f}% compact {100 * d['runs_with_compaction']:.0f}% restart {100 * d['runs_with_restart']:.0f}%" if mi else ""))
    print("verdict", res["verdict"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results/summary/ext_panel.json"))
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--allow-incomplete", action="store_true")
    main(p.parse_args())
