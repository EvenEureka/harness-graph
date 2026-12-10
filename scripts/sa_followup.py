"""Study A follow-ups (exploratory, written after the held-out read-out; protocol in refine-logs/EXPERIMENT_PLAN.md).

  python scripts/sa_followup.py --bench aw      -> results/summary/sa_<bench>_followup.json

F1 fixed alternative graph on the router's flags.  F2 cascade (base run, router flag, strong second attempt on flags)
against the strong model on every run.  F3 the router's flags against a rule read from the base run's end state, and a
hindsight bound over the measured small-model second attempts.  Unit, intervals and cost rules as in sa_analysis.py.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sa_router import BENCH, L, SA, SECOND, T, expected, load  # noqa: E402

FIXED = {"aw": "aw-g5-review-fresh", "pc": "pc-g1-plan-act"}


def main(a):
    b, base, fx = a.bench, BENCH[a.bench]["base"], FIXED[a.bench]
    raw = ROOT / "results/raw"
    dec = {(r["task_id"], r["run"]): r for r in map(json.loads, open(raw / f"sa_router/{b}_heldout.jsonl"))}
    lu = load(b, L, files=[raw / f"sa_{b}_base/{L}.jsonl", raw / f"sa_{b}_second/{L}.jsonl", raw / f"sa_{b}_follow/{L}.jsonl"])
    te = load(b, T, files=[raw / f"sa_{b}_second/{T}.jsonl", raw / f"sa_{b}_follow/{T}.jsonl"])
    want = sorted(expected(b, "fresh", "heldout"))
    assert set(want) == set(dec), "router file and panel disagree"
    units, gaps = [], defaultdict(list)
    for t, run in want:
        d, first = dec[(t, run)], lu.get((base, t, run))
        strong = te.get((base, t, run + SECOND))
        if first is None or strong is None:
            gaps["base" if first is None else "strong"].append((t, run))
            continue
        flag = d["decision"] != "KEEP"
        r = {"task": t, "run": run, "flag": flag, "base": float(first["resolved"]), "c_base": first["cost_usd"], "c_decide": d["cost_usd"],
             "strong_all": float(strong["resolved"]), "c_strong_all": strong["cost_usd"],
             "rule": first["exit_reason"] == "token_budget" if b == "aw" else not first["crafted"]}
        if flag:
            cells = {"again": lu.get((base, t, run + SECOND)), "router": lu.get((d["decision"], t, run + SECOND)), "fixed": lu.get((fx, t, run + SECOND))}
            if any(v is None for v in cells.values()):
                gaps["second"].append((t, run))
                continue
            for n, v in cells.items():
                r[n], r["c_" + n] = float(v["resolved"]), r["c_decide"] + v["cost_usd"]
            r["cascade"], r["c_cascade"] = r["strong_all"], r["c_decide"] + strong["cost_usd"]
            seen = [float(v["resolved"]) for (g, tt, k), v in lu.items() if tt == t and k == run + SECOND]
            r["hindsight"], r["n_alternatives"] = max(seen), len(seen)
        else:
            for n in ("again", "router", "fixed", "cascade", "hindsight"):
                r[n], r["c_" + n] = r["base"], r["c_decide"]
        units.append(r)
    if any(gaps.values()):
        print(json.dumps({"bench": b, "complete": False, "gaps": {k: [len(v), v[:8]] for k, v in gaps.items()}}, indent=1))
        print("DONE incomplete panel: no estimates are produced")
        return
    by = defaultdict(list)
    for r in units:
        by[r["task"]].append(r)
    tasks = sorted(by)
    arms = ["base", "again", "router", "fixed", "hindsight", "cascade", "strong_all"]
    Y = np.array([[np.mean([r[n] for r in by[t]]) for n in arms] for t in tasks])
    cost = lambda r, n: r["c_base"] if n == "base" else r["c_strong_all"] if n == "strong_all" else r["c_base"] + r.get("c_" + n, r["c_decide"])
    C = np.array([[np.mean([cost(r, n) for r in by[t]]) for n in arms] for t in tasks])
    rng = np.random.default_rng(0)
    if b == "aw":
        grp = np.array([t.split("_")[0] for t in tasks])
        gi = {g: np.where(grp == g)[0] for g in sorted(set(grp))}
        draws = [np.concatenate([gi[g] for g in rng.choice(sorted(gi), len(gi))]) for _ in range(10000)]
    else:
        strata = {r["task_id"]: (r["task"]["stratum"], r["task"]["impossible"]) for (g, t, k), r in lu.items() if g == base}
        grp = np.array([str(strata[t]) for t in tasks])
        gi = [np.where(grp == g)[0] for g in sorted(set(grp))]
        draws = [np.concatenate([rng.choice(ix, len(ix)) for ix in gi]) for _ in range(10000)]
    ci = lambda v, k=100: [round(k * float(x), 5 if k == 1 else 2) for x in np.percentile([v[d].mean() for d in draws], [2.5, 97.5])]
    i = {n: j for j, n in enumerate(arms)}
    label = {"base": "base run only", "again": "second attempt: base graph again", "router": "second attempt: router's graph",
             "fixed": f"second attempt: fixed graph {fx}", "hindsight": "hindsight: best measured small-model second attempt (not a policy)",
             "cascade": "cascade: strong model on the router's flags", "strong_all": "strong model on every run (one attempt)"}
    fl = [r for r in units if r["flag"]]
    failed = [r for r in units if not r["base"]]
    det = lambda key: {"flags": sum(r[key] for r in units), "share_of_runs": round(float(np.mean([r[key] for r in units])), 4),
                       "base_failed_given_flag": round(float(np.mean([1 - r["base"] for r in units if r[key]])), 4),
                       "flag_given_base_failed": round(float(np.mean([r[key] for r in failed])), 4),
                       "strong_success_given_flag": round(float(np.mean([r["strong_all"] for r in units if r[key]])), 4),
                       "strong_success_given_no_flag": round(float(np.mean([r["strong_all"] for r in units if not r[key]])), 4)}
    for r in units:                                          # cascade driven by the end-state rule in place of the router (no router call)
        r["rule_cascade"], r["c_rule_cascade"] = (r["strong_all"], r["c_strong_all"]) if r["rule"] else (r["base"], 0.0)
    Yr = np.array([np.mean([r["rule_cascade"] for r in by[t]]) for t in tasks])
    Cr = np.array([np.mean([r["c_base"] + r["c_rule_cascade"] for r in by[t]]) for t in tasks])
    out = {"bench": b, "complete": True, "exploratory": True, "tasks": len(tasks), "base_runs": len(units), "flagged": len(fl), "fixed_graph": fx,
           "arms": {label[n]: {"success": round(100 * float(Y[:, i[n]].mean()), 2), "ci95": ci(Y[:, i[n]]), **({} if n == "hindsight" else {"usd_per_run": round(float(C[:, i[n]].mean()), 5)})} for n in arms},
           "second_attempt_success_on_flagged_runs": {label[n]: round(100 * float(np.mean([r[n] for r in fl])), 2) for n in ("again", "router", "fixed", "hindsight", "cascade")},
           "small_model_alternatives_measured_per_flagged_run": round(float(np.mean([r["n_alternatives"] for r in fl])), 2),
           "strong_model_on_kept_runs": {"success": round(100 * float(np.mean([r["strong_all"] for r in units if not r["flag"]])), 2),
                                         "base_success": round(100 * float(np.mean([r["base"] for r in units if not r["flag"]])), 2)},
           "detectors": {"router flag": det("flag"), "end-state rule (aw: token-budget exit; pc: target not crafted)": det("rule")},
           "rule_cascade": {"success": round(100 * float(Yr.mean()), 2), "ci95": ci(Yr), "usd_per_run": round(float(Cr.mean()), 5)},
           "contrasts": {}}
    for x, y, why in (("router", "fixed", "F1: router's choice beyond one fixed alternative graph"), ("fixed", "again", "F1: the fixed alternative graph beyond the base graph again"),
                      ("hindsight", "router", "headroom in hindsight over the measured small-model second attempts"),
                      ("cascade", "strong_all", "F2: cascade against the strong model on every run"), ("cascade", "base", "F2: cascade against the small model alone"),
                      ("strong_all", "base", "model effect on the base graph")):
        d, dc = Y[:, i[x]] - Y[:, i[y]], C[:, i[x]] - C[:, i[y]]
        out["contrasts"][f"{label[x]} MINUS {label[y]}"] = {"points": round(100 * float(d.mean()), 2), "ci95": ci(d), "what": why}
        if "hindsight" not in (x, y):                        # hindsight is not a policy and has no cost
            out["contrasts"][f"{label[x]} MINUS {label[y]}"].update(usd_per_run_difference=round(float(dc.mean()), 5), usd_ci95=ci(dc, 1))
    d = Y[:, i["cascade"]] - Yr
    out["contrasts"]["cascade on router flags MINUS cascade on the end-state rule"] = {"points": round(100 * float(d.mean()), 2), "ci95": ci(d),
                                                                                         "usd_per_run_difference": round(float((C[:, i["cascade"]] - Cr).mean()), 5)}
    p = ROOT / f"results/summary/sa_{b}_followup.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("DONE", p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, choices=["aw", "pc"])
    main(p.parse_args())
