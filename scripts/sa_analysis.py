"""Study A read-out: is a router-chosen second attempt better than the base graph again on the same flagged runs?

  python scripts/sa_analysis.py --bench aw --mode stored --router results/raw/sa_router/aw_dev.jsonl
  python scripts/sa_analysis.py --bench aw --mode fresh  --router results/raw/sa_router/aw_heldout.jsonl

Unit: one base run (task, run).  KEEP: the base outcome stands in every arm.  Flagged: the arm's second attempt replaces
it.  Arms differ only in the second attempt: the base graph again, the router's graph, a graph with the router's
frequencies assigned to another flagged run (fresh: one seeded permutation, frozen in data/sa/<bench>_arms.json;
stored: its expectation), the strong model with the base graph.  Intervals: 10,000 draws of scenarios (AppWorld) or
of tasks within strata (PlanCraft); a task's runs stay together.
stored = development on the discovery half: second attempts are stored fresh runs with the other run index.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sa_router import BENCH, L, SA, SECOND, T, expected, graph_names, load  # noqa: E402


def main(a):
    cfg, base = BENCH[a.bench], BENCH[a.bench]["base"]
    dec = {(r["task_id"], r["run"]): r for r in map(json.loads, open(ROOT / a.router))}
    names = graph_names(a.bench)
    if a.mode == "stored":
        lu, te = load(a.bench, L), load(a.bench, T)
        first = {k: lu[(base, *k)] for k in dec}
        second = lambda g, t, k: lu.get((g, t, 1 - k))
        strong = lambda t, k: te.get((base, t, 1 - k))
        freq = Counter(r["decision"] for r in dec.values() if r["decision"] != "KEEP")
        rand = None
    else:
        lu = load(a.bench, L, files=[ROOT / f"results/raw/sa_{a.bench}_base/{L}.jsonl", ROOT / f"results/raw/sa_{a.bench}_second/{L}.jsonl"])
        te = load(a.bench, T, files=[ROOT / f"results/raw/sa_{a.bench}_second/{T}.jsonl"])
        first = {k: lu[(base, *k)] for k in dec if (base, *k) in lu}
        second = lambda g, t, k: lu.get((g, t, k + SECOND))
        strong = lambda t, k: te.get((base, t, k + SECOND))
        arms = json.loads((SA / f"{a.bench}_arms.json").read_text())["arms"]
        rand = {(x["task_id"], x["run"]): x["random"] for x in arms}
        assert all(dec[k]["decision"] == x["router"] for x in arms for k in [(x["task_id"], x["run"])]), "arms file and router file disagree"
    # a confirmatory read-out needs the complete frozen panel: every base run, its decision, and every second attempt
    want = set(expected(a.bench, a.mode, "heldout" if a.mode == "fresh" else a.part))
    gaps = {"base runs without a scored record": sorted(want - set(first)), "base runs without a router decision": sorted(want - set(dec)),
            "decisions outside the panel": sorted(set(dec) - want)}
    for k in sorted(set(first) & want):
        d = dec.get(k)
        if d and d["decision"] != "KEEP":
            need = [second(base, *k), second(d["decision"], *k), strong(*k)] + ([second(rand[k], *k)] if rand is not None else [])
            if any(v is None for v in need):
                gaps.setdefault("flagged runs with a missing second attempt", []).append(k)
    if any(gaps.values()):
        out = {"bench": a.bench, "mode": a.mode, "complete": False, "panel_base_runs": len(want), "gaps": {k: [len(v), v[:10]] for k, v in gaps.items() if v}}
        print(json.dumps(out, indent=1))
        print("DONE incomplete panel: no estimates are produced")
        return
    units, missing = [], Counter()
    for k in sorted(first):
        t, run = k
        d, b = dec[k], first[k]
        row = {"task": t, "run": run, "flag": d["decision"] != "KEEP", "base": float(b["resolved"]), "c_base": b["cost_usd"], "c_decide": d["cost_usd"]}
        if row["flag"]:
            need = {"again": second(base, t, run), "router": second(d["decision"], t, run), "strong": strong(t, run)}
            if rand is not None:
                need["random"] = second(rand[k], t, run)
            if any(v is None for v in need.values()):
                missing.update(n for n, v in need.items() if v is None)
                continue
            for n, v in need.items():
                row[n], row["c_" + n] = float(v["resolved"]), v["cost_usd"]
            if rand is None:                                 # expectation of a graph drawn with the router's frequencies
                tot = sum(freq.values())
                rs = [(freq[g] / tot, second(g, t, run)) for g in freq]
                row["random"], row["c_random"] = sum(w * float(v["resolved"]) for w, v in rs), sum(w * v["cost_usd"] for w, v in rs)
        else:
            for n in ("again", "router", "random", "strong"):
                row[n], row["c_" + n] = row["base"], 0.0
        units.append(row)
    by = defaultdict(list)
    for r in units:
        by[r["task"]].append(r)
    tasks = sorted(by)
    arm_names = ["base", "again", "router", "random", "strong"]
    Y = np.array([[np.mean([r[n] for r in by[t]]) for n in arm_names] for t in tasks])
    C = np.array([[np.mean([r["c_base"] + (0 if n == "base" else r["c_decide"] + r["c_" + n]) for r in by[t]]) for n in arm_names] for t in tasks])
    rng = np.random.default_rng(0)
    if a.bench == "aw":
        grp = np.array([t.split("_")[0] for t in tasks])
        gi = {g: np.where(grp == g)[0] for g in sorted(set(grp))}
        keys = sorted(gi)
        draws = [np.concatenate([gi[g] for g in rng.choice(keys, len(keys))]) for _ in range(10000)]
    else:
        strata = {(r["task_id"]): (r["task"]["stratum"], r["task"]["impossible"]) for (g, t, k), r in load("pc", L).items() if g == base}
        grp = np.array([str(strata[t]) for t in tasks])
        gi = [np.where(grp == g)[0] for g in sorted(set(grp))]
        draws = [np.concatenate([rng.choice(ix, len(ix)) for ix in gi]) for _ in range(10000)]
    ci = lambda v: [round(100 * float(x), 2) for x in np.percentile([v[d].mean() for d in draws], [2.5, 97.5])]
    i = {n: j for j, n in enumerate(arm_names)}
    flagged = [r for r in units if r["flag"]]
    label = {"base": "base run only", "again": "second attempt: base graph again", "router": "second attempt: router's graph",
             "random": "second attempt: graph with the router's frequencies, assigned without the transcript", "strong": "second attempt: strong model, base graph"}
    overhead = 0.0                                           # attempts that did not end in a scored record (not part of any arm's cost)
    if a.mode == "fresh":
        for f in [ROOT / f"results/raw/sa_{a.bench}_base/{L}.jsonl", ROOT / f"results/raw/sa_{a.bench}_second/{L}.jsonl", ROOT / f"results/raw/sa_{a.bench}_second/{T}.jsonl"]:
            if f.exists():
                overhead += sum(r.get("cost_usd") or 0.0 for r in map(json.loads, open(f)) if r.get("status") != "ok")
    out = {"bench": a.bench, "mode": a.mode, "complete": True, "collection_overhead_usd_outside_arm_costs": round(overhead, 4), "tasks": len(tasks), "base_runs": len(units), "base_runs_left_out_missing_second_attempt": dict(missing),
           "flag_rate": round(len(flagged) / len(units), 4),
           "router_decisions": dict(Counter(dec[(r["task"], r["run"])]["decision"] for r in units)),
           "router_unparsed": sum(not dec[(r["task"], r["run"])]["parsed"] for r in units),
           "base_failed_given_flag": round(float(np.mean([1 - r["base"] for r in flagged])), 4) if flagged else None,
           "flag_given_base_failed": round(sum(r["flag"] and not r["base"] for r in units) / max(sum(not r["base"] for r in units), 1), 4),
           "second_attempt_success_on_flagged_runs": {label[n]: round(100 * float(np.mean([r[n] for r in flagged])), 2) for n in arm_names[1:]} if flagged else {},
           "arms": {label[n]: {"success": round(100 * float(Y[:, i[n]].mean()), 2), "ci95": ci(Y[:, i[n]]), "usd_per_task": round(float(C[:, i[n]].mean()), 5)} for n in arm_names},
           "contrasts": {}}
    for x, y, why in (("router", "again", "PRIMARY: the switching policy beyond a rerun of the base graph"),
                      ("router", "random", "individual assignment beyond the router's graph frequencies"),
                      ("again", "base", "a second attempt with the base graph on the router's flags"),
                      ("router", "base", "the whole two-attempt policy"), ("strong", "again", "strong model as the second attempt")):
        d = Y[:, i[x]] - Y[:, i[y]]
        out["contrasts"][f"{label[x]} MINUS {label[y]}"] = {"points": round(100 * float(d.mean()), 2), "ci95": ci(d), "what": why,
                                                           "usd_per_task_difference": round(float((C[:, i[x]] - C[:, i[y]]).mean()), 5)}
    dest = ROOT / f"results/summary/sa_{a.bench}_{a.mode}{a.tag}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("DONE", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, choices=["aw", "pc"])
    p.add_argument("--mode", required=True, choices=["stored", "fresh"])
    p.add_argument("--router", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--part", default="discovery", help="stored mode: which half the router was run on")
    main(p.parse_args())
