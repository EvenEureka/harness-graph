"""Per-task graph choice on PlanCraft over all nine graphs, with one or two labelled runs per task-graph pair.
Exploratory stored-run analysis (no protocol registration); the first three graphs and the six new ones were collected on different dates.
  python scripts/pc_ext_selector.py     reads results/raw/pc and results/raw/pc_ext, writes results/summary/pc_ext_selector.json
For every held-out run the choice uses the other run(s) only. The fixed comparator is the graph with the highest mean on those
same training outcomes (listed order breaks ties); the per-task choice keeps that graph whenever it ties the task's best.
Tasks are redrawn inside the four strata (4,000 draws, seed 0) and every choice is made again inside each draw."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["gpt-6-luna", "gpt-6.1-terra"]
OLD = ["pc-g0-incremental", "pc-g1-plan-act", "pc-g2-gate-act"]
NEW = sorted(p.stem for p in (ROOT / "graphs_pc_ext").glob("pc-g*.yaml"))
GRAPHS = OLD + NEW
STRATA = ["easy", "medium", "hard", "impossible"]
out = {"graphs": GRAPHS, "note": "exploratory; stored runs; first three graphs and the six new ones collected on different dates"}
for m in MODELS:
    cells, meta = {}, {}
    for d in ("pc", "pc_ext"):
        for line in open(ROOT / "results" / "raw" / d / f"{m}.jsonl"):
            r = json.loads(line)
            if r["status"] == "ok":
                cells[(r["graph"], r["task_id"], r["run"])] = r
                meta[r["task_id"]] = r["task"]["stratum"]
    tasks = sorted(meta)
    miss = [(g, t, k) for g in GRAPHS for t in tasks for k in range(3) if (g, t, k) not in cells]
    if miss or len(tasks) != 117:
        out[m] = {"verdict": "incomplete", "missing_cells": len(miss), "tasks": len(tasks)}
        continue
    Y = np.array([[[cells[(g, t, k)]["resolved"] for k in range(3)] for t in tasks] for g in GRAPHS], dtype=float)
    K = np.array([[[cells[(g, t, k)]["model_calls"] for k in range(3)] for t in tasks] for g in GRAPHS], dtype=float)
    st = np.array([meta[t] for t in tasks])
    by = {s: np.where(st == s)[0] for s in STRATA}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rng.choice(by[s], len(by[s])) for s in STRATA]) for _ in range(4000)]
    ALL = np.arange(len(tasks))

    def run(idx, use, labels):
        """returns fixed, per-task, calls of fixed, calls of per-task on held-out runs"""
        y, k = Y[use][:, idx], K[use][:, idx]
        n = np.arange(y.shape[1])
        res = []
        for h in range(3):
            others = [j for j in range(3) if j != h]
            for known in ([others] if labels == 2 else [[others[0]], [others[1]]]):
                s = y[:, :, known].sum(axis=2)
                g = int(np.argmax(s.mean(axis=1)))
                pick = np.where(s[g] == s.max(axis=0), g, np.argmax(s, axis=0))
                res.append((y[g, :, h].mean(), y[pick, n, h].mean(), k[g, :, h].mean(), k[pick, n, h].mean(), (pick != g).mean()))
        return np.mean(res, axis=0)

    mo = {"verdict": "complete", "success_by_graph": {g: float(Y[i].mean()) for i, g in enumerate(GRAPHS)}}
    for tag, use in (("three graphs", [0, 1, 2]), ("nine graphs", list(range(9)))):
        for labels in (1, 2):
            f, p, kf, kp, sw = run(ALL, use, labels)
            dd = [(lambda x: x[1] - x[0])(run(d, use, labels)) for d in draws]
            mt = Y[use].mean(axis=2)
            mo[f"{tag}, {labels} labelled run(s)"] = {
                "fixed_on_new_run": float(f), "per_task_on_new_run": float(p), "per_task_minus_fixed": float(p - f),
                "per_task_minus_fixed_95": [float(x) for x in np.percentile(dd, [2.5, 97.5])],
                "calls_fixed": float(kf), "calls_per_task": float(kp), "share_of_tasks_switched": float(sw),
                "hindsight_per_task": float(mt.max(axis=0).mean()), "best_fixed_in_hindsight": float(mt.mean(axis=1).max())}
    # task-by-graph interaction: correlation between runs of the doubly centred outcome matrix
    def inter(a, b):
        c = lambda z: z - z.mean(axis=0, keepdims=True) - z.mean(axis=1, keepdims=True) + z.mean()
        return float(np.corrcoef(c(Y[:, :, a]).ravel(), c(Y[:, :, b]).ravel())[0, 1])
    mo["interaction_correlation_between_runs_nine_graphs"] = float(np.mean([inter(0, 1), inter(0, 2), inter(1, 2)]))
    out[m] = mo
(ROOT / "results" / "summary" / "pc_ext_selector.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
print("DONE")
