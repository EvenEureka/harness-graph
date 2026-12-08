"""PlanCraft panel read-outs (protocol: refine-logs/EXPERIMENT_PLAN.md, "Third agent benchmark: PlanCraft").
  python scripts/pc_analysis.py            reads results/raw/pc/{gpt-6-luna,gpt-6.1-terra}.jsonl, writes results/summary/pc_panel.json
Tasks are redrawn inside the four strata (4,000 draws, seed 0); every choice is made again inside each draw."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["gpt-6-luna", "gpt-6.1-terra"]
GRAPHS = ["pc-g0-incremental", "pc-g1-plan-act", "pc-g2-gate-act"]
STRATA = ["easy", "medium", "hard", "impossible"]
cells, meta, bad = {}, {}, {}
for m in MODELS:
    for line in open(ROOT / "results" / "raw" / "pc" / f"{m}.jsonl"):
        r = json.loads(line)
        if r["status"] != "ok":
            bad[r["status"]] = bad.get(r["status"], 0) + 1
            continue
        cells[(m, r["graph"], r["task_id"], r["run"])] = r
        meta[r["task_id"]] = r["task"]["stratum"]
tasks = sorted(meta)
cfgs = [(m, g) for m in MODELS for g in GRAPHS]
missing = [(m, g, t, r) for m, g in cfgs for t in tasks for r in range(3) if (m, g, t, r) not in cells]
out = {"tasks": len(tasks), "strata": {s: sum(meta[t] == s for t in tasks) for s in STRATA}, "configurations": [f"{m}/{g}" for m, g in cfgs],
       "scored_runs": len(cells), "records_not_scored": bad, "missing_cells": len(missing)}
if missing or len(tasks) != 117:
    out["verdict"] = "incomplete: not analysed"
    (ROOT / "results" / "summary" / "pc_panel.json").write_text(json.dumps(out, indent=1))
    raise SystemExit(json.dumps(out, indent=1))
arr = lambda f: np.array([[[f(cells[(m, g, t, r)]) for r in range(3)] for t in tasks] for m, g in cfgs], dtype=float)
Y, CR = arr(lambda r: r["resolved"]), arr(lambda r: r["crafted"])
U, TK, K = arr(lambda r: r["cost_usd"]), arr(lambda r: r["prompt_tokens"] + r["completion_tokens"]), arr(lambda r: r["model_calls"])
DECL = arr(lambda r: r["declared_impossible"])
st = np.array([meta[t] for t in tasks])
rng = np.random.default_rng(0)
by = {s: np.where(st == s)[0] for s in STRATA}
draws = [np.concatenate([rng.choice(by[s], len(by[s])) for s in STRATA]) for _ in range(4000)]
ci = lambda fn: [float(x) for x in np.percentile([fn(d) for d in draws], [2.5, 97.5])]
ALL = np.arange(len(tasks))


def split_half(idx, use):
    """Fixed and per-task choice from two runs scored on the third; hindsight per-task best; best fixed in hindsight."""
    y = Y[use][:, idx]
    fixed = per = 0.0
    n = np.arange(y.shape[1])
    for h in range(3):
        known = [k for k in range(3) if k != h]
        s = y[:, :, known].sum(axis=2)
        g = int(np.argmax(s.mean(axis=1)))                      # first maximum: the listed order breaks ties
        pick = np.where(s[g] == s.max(axis=0), g, np.argmax(s, axis=0))
        fixed += y[g, :, h].mean() / 3
        per += y[pick, n, h].mean() / 3
    mt = y.mean(axis=2)
    return fixed, per, mt.max(axis=0).mean(), mt.mean(axis=1).max()


def cascade(idx):
    gl = int(np.argmax(Y[:3][:, idx].mean(axis=(1, 2))))
    gt = 3 + int(np.argmax(Y[3:][:, idx].mean(axis=(1, 2))))
    esc = 1 - CR[gl][idx]                                       # escalate unless the environment showed the target crafted
    y = np.where(esc > 0, Y[gt][idx], Y[gl][idx])
    cost = U[gl][idx] + esc * U[gt][idx]
    p = esc.mean()
    rnd = (1 - p) * Y[gl][idx].mean() + p * Y[gt][idx].mean()
    return {"luna_graph": GRAPHS[gl], "terra_graph": GRAPHS[gt - 3], "success": y.mean(), "usd": cost.mean(), "escalated_share": p,
            "terra_success": Y[gt][idx].mean(), "terra_usd": U[gt][idx].mean(), "luna_success": Y[gl][idx].mean(), "luna_usd": U[gl][idx].mean(),
            "random_same_share_success": rnd, "random_same_share_usd": U[gl][idx].mean() + p * U[gt][idx].mean()}


per_cfg = {}
for i, (m, g) in enumerate(cfgs):
    per_cfg[f"{m}/{g}"] = {"success": float(Y[i].mean()), "success_95": ci(lambda d, i=i: Y[i][d].mean()),
                           "by_stratum": {s: float(Y[i][by[s]].mean()) for s in STRATA}, "crafted": float(CR[i].mean()),
                           "declared_impossible": {s: float(DECL[i][by[s]].mean()) for s in STRATA},
                           "calls": float(K[i].mean()), "tokens": float(TK[i].mean()), "usd_per_task": float(U[i].mean())}
out["per_configuration"] = per_cfg
out["usd_total"] = {m: float(U[3 * k:3 * k + 3].sum()) for k, m in enumerate(MODELS)}
sel = {}
for tag, use in (("gpt-6-luna", [0, 1, 2]), ("gpt-6.1-terra", [3, 4, 5]), ("all configurations", [0, 1, 2, 3, 4, 5])):
    f, pt, hind, bf = split_half(ALL, use)
    sel[tag] = {"fixed_on_new_run": f, "per_task_on_new_run": pt, "per_task_minus_fixed": pt - f,
                "per_task_minus_fixed_95": ci(lambda d, use=use: (lambda x: x[1] - x[0])(split_half(d, use))),
                "hindsight_per_task": hind, "best_fixed_in_hindsight": bf, "hindsight_gap": hind - bf}
out["per_task_choice"] = sel
c = cascade(ALL)
c = {k: (v if isinstance(v, str) else float(v)) for k, v in c.items()}
c["minus_terra_alone"] = c["success"] - c["terra_success"]
c["minus_terra_alone_95"] = ci(lambda d: (lambda x: x["success"] - x["terra_success"])(cascade(d)))
c["cost_ratio_to_terra"] = c["usd"] / c["terra_usd"]
c["cost_ratio_to_terra_95"] = ci(lambda d: (lambda x: x["usd"] / x["terra_usd"])(cascade(d)))
c["minus_random_same_share"] = c["success"] - c["random_same_share_success"]
c["minus_random_same_share_95"] = ci(lambda d: (lambda x: x["success"] - x["random_same_share_success"])(cascade(d)))
out["cascade_executed_outcome"] = c
# g0 minus g2 and g0 minus g1 within each model (the fixed-graph contrasts), and across models for g0
con = {}
for k, m in enumerate(MODELS):
    for a_, b_ in ((1, 0), (2, 0)):
        d = lambda idx, a_=a_, b_=b_, k=k: Y[3 * k + a_][idx].mean() - Y[3 * k + b_][idx].mean()
        con[f"{m}: {GRAPHS[a_]} minus {GRAPHS[b_]}"] = {"mean": float(d(ALL)), "ci": ci(d),
                                                       "by_stratum": {s: float(Y[3 * k + a_][by[s]].mean() - Y[3 * k + b_][by[s]].mean()) for s in STRATA}}
d = lambda idx: Y[3][idx].mean() - Y[0][idx].mean()
con["pc-g0-incremental: gpt-6.1-terra minus gpt-6-luna"] = {"mean": float(d(ALL)), "ci": ci(d)}
out["contrasts"] = con
same = np.mean([(Y[i][:, a_] != Y[i][:, b_]).mean() for i in range(6) for a_, b_ in ((0, 1), (0, 2), (1, 2))])
diff = np.mean([(Y[3 * k + a_][:, r] != Y[3 * k + b_][:, r2]).mean() for k in range(2) for a_, b_ in ((0, 1), (0, 2), (1, 2)) for r in range(3) for r2 in range(3) if r != r2])
out["disagreement"] = {"same_graph_two_runs": float(same), "two_graphs_of_one_model_two_runs": float(diff)}
out["verdict"] = "complete"
(ROOT / "results" / "summary" / "pc_panel.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
