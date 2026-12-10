"""K01 stored-run replay (exploratory, no API): after a base run, is a second attempt with a selected specialist graph
better than a second attempt with the base graph on the same flagged tasks?
  python scripts/k01_replay.py      writes results/summary/k01_replay.json
Base = the incremental graph with the small model, run index b; the second attempt is run index 1-b of some
configuration (an independent fresh run, as in OO-Harness where a routed task executes one new instance). A flagged
task takes the second attempt's outcome; an unflagged task keeps the base outcome. Flag: AppWorld = stored transcript
judge says NOT_COMPLETED (no grader signal); PlanCraft = the environment did not report the target crafted.
The specialist is the graph with the highest second-attempt success on the flagged tasks of the other half of the
tasks (two folds, split by scenario on AppWorld). Intervals redraw scenarios (AppWorld) or tasks (PlanCraft), 4,000 draws."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L, T = "gpt-6-luna", "gpt-6.1-terra"
rng = np.random.default_rng(0)


def load(dirs, model):
    c = {}
    for d in dirs:
        for line in open(ROOT / "results/raw" / d / f"{model}.jsonl"):
            r = json.loads(line)
            if r["status"] == "ok":
                c[(r["graph"], r["task_id"], r["run"])] = r
    return c


def study(name, dirs, base, flagfn, group):
    lu, te = load(dirs, L), load(dirs, T)
    graphs = sorted({g for g, _, _ in lu})
    tasks = sorted({t for g, t, _ in lu if g == base})
    ok = [t for t in tasks if all((g, t, k) in lu for g in graphs for k in (0, 1)) and all((base, t, k) in te for k in (0, 1))]
    n, G = len(ok), len(graphs)
    Y = np.array([[[lu[(g, t, k)]["resolved"] for k in (0, 1)] for t in ok] for g in graphs], float)      # G x n x 2
    C = np.array([[[lu[(g, t, k)]["cost_usd"] for k in (0, 1)] for t in ok] for g in graphs], float)
    YT = np.array([[te[(base, t, k)]["resolved"] for k in (0, 1)] for t in ok], float)
    CT = np.array([[te[(base, t, k)]["cost_usd"] for k in (0, 1)] for t in ok], float)
    F, CF = flagfn(lu, ok, base)                                                                          # n x 2 flags, flag cost
    b0 = graphs.index(base)
    spec = [i for i in range(G) if i != b0]
    grp = np.array([group(t) for t in ok])
    names = sorted(set(grp))
    half = {g: i % 2 for i, g in enumerate(rng.permutation(names))}
    fold = np.array([half[g] for g in grp])
    # per task, per base index b: outcome and cost of every arm
    arms = {}
    pick = {}
    for f in (0, 1):
        tr = fold != f
        s = np.mean([Y[spec][:, tr & (F[:, b] > 0), 1 - b].mean(axis=1) for b in (0, 1)], axis=0)
        pick[f] = spec[int(np.argmax(s))]
    sel = np.array([pick[f] for f in fold])
    rate = F.mean()

    def arm(second_y, second_c, flag):
        y = np.mean([np.where(flag[:, b] > 0, second_y[:, 1 - b], Y[b0][:, b]) for b in (0, 1)], axis=0)
        c = np.mean([C[b0][:, b] + CF[:, b] + flag[:, b] * second_c[:, 1 - b] for b in (0, 1)], axis=0)
        return y, c
    idx = np.arange(n)
    arms["base only"] = (Y[b0].mean(axis=1), C[b0].mean(axis=1))
    arms["flagged: base graph again"] = arm(Y[b0], C[b0], F)
    arms["flagged: selected specialist"] = arm(Y[sel, idx], C[sel, idx], F)
    arms["flagged: random specialist"] = arm(Y[spec].mean(axis=0), C[spec].mean(axis=0), F)
    arms["flagged: strong model, base graph"] = arm(YT, CT, F)
    rf = np.full(F.shape, rate)                                                                           # expectation over random flags
    arms["random flag, same rate: base graph again"] = (np.mean([rf[:, b] * Y[b0][:, 1 - b] + (1 - rf[:, b]) * Y[b0][:, b] for b in (0, 1)], axis=0),
                                                         np.mean([C[b0][:, b] + rf[:, b] * C[b0][:, 1 - b] for b in (0, 1)], axis=0))
    O = 1 - Y[b0]
    arms["oracle flag: base graph again"] = arm(Y[b0], C[b0], O)
    arms["oracle flag: selected specialist"] = arm(Y[sel, idx], C[sel, idx], O)
    arms["oracle flag: strong model"] = arm(YT, CT, O)
    hind = Y[spec].max(axis=0)
    arms["flagged: best specialist per task in hindsight"] = arm(hind, C[spec].mean(axis=0), F)
    gi = {g: np.where(grp == g)[0] for g in names}
    draws = [np.concatenate([gi[g] for g in rng.choice(names, len(names))]) for _ in range(4000)]
    ci = lambda v: [float(x) for x in np.percentile([v[d].mean() for d in draws], [2.5, 97.5])]
    out = {"tasks": n, "graphs": graphs, "flag_rate": float(rate),
           "flag_precision_base_failed_given_flag": float(((F > 0) & (Y[b0] == 0)).sum() / max((F > 0).sum(), 1)),
           "flag_recall_flag_given_base_failed": float(((F > 0) & (Y[b0] == 0)).sum() / max((Y[b0] == 0).sum(), 1)),
           "selected_specialist_by_fold": {str(f): graphs[pick[f]] for f in pick},
           "second_attempt_success_on_flagged_tasks": {graphs[i]: float(np.mean([Y[i][F[:, b] > 0, 1 - b].mean() for b in (0, 1)])) for i in range(G)},
           "strong_model_on_flagged_tasks": float(np.mean([YT[F[:, b] > 0, 1 - b].mean() for b in (0, 1)])),
           "arms": {k: {"success": float(y.mean()), "success_95": ci(y), "usd_per_task": float(c.mean())} for k, (y, c) in arms.items()}}
    con = {}
    for a_, b_ in (("flagged: selected specialist", "flagged: base graph again"), ("flagged: random specialist", "flagged: base graph again"),
                   ("flagged: base graph again", "base only"), ("flagged: base graph again", "random flag, same rate: base graph again"),
                   ("flagged: strong model, base graph", "flagged: base graph again"), ("flagged: selected specialist", "base only"),
                   ("flagged: best specialist per task in hindsight", "flagged: base graph again")):
        d = arms[a_][0] - arms[b_][0]
        con[f"{a_} MINUS {b_}"] = {"mean": float(d.mean()), "ci": ci(d), "usd_difference": float(arms[a_][1].mean() - arms[b_][1].mean())}
    out["contrasts"] = con
    return out


def aw_flag(lu, ok, base):
    J = {(j["task_id"], j["run"]): j for j in map(json.loads, open(ROOT / "results/raw/aw_judge/judge_gpt-6-luna.jsonl"))}
    return (np.array([[J[(t, k)]["verdict"] != "COMPLETED" for k in (0, 1)] for t in ok], float),
            np.array([[J[(t, k)]["cost_usd"] for k in (0, 1)] for t in ok], float))


def pc_flag(lu, ok, base):
    return np.array([[not lu[(base, t, k)]["crafted"] for k in (0, 1)] for t in ok], float), np.zeros((len(ok), 2))


res = {"note": "exploratory stored-run replay; second attempts are independent fresh runs; graphs of the first and second panels were collected on different dates",
       "appworld": study("appworld", ["aw_challenge", "aw_ext"], "aw-g0-incremental", aw_flag, lambda t: t.split("_")[0]),
       "plancraft": study("plancraft", ["pc", "pc_ext"], "pc-g0-incremental", pc_flag, lambda t: t)}
(ROOT / "results/summary/k01_replay.json").write_text(json.dumps(res, indent=1))
for b in ("appworld", "plancraft"):
    r = res[b]
    print("==", b, r["tasks"], "tasks; flag rate %.2f precision %.2f recall %.2f; specialist %s" % (r["flag_rate"], r["flag_precision_base_failed_given_flag"], r["flag_recall_flag_given_base_failed"], r["selected_specialist_by_fold"]))
    print("  second attempt on flagged:", {k[3:]: round(100 * v, 1) for k, v in r["second_attempt_success_on_flagged_tasks"].items()}, "terra", round(100 * r["strong_model_on_flagged_tasks"], 1))
    for k, v in r["arms"].items():
        print("  %-48s %.1f  $%.4f" % (k, 100 * v["success"], v["usd_per_task"]))
    for k, v in r["contrasts"].items():
        print("  %-80s %+.1f [%.1f, %.1f]" % (k, 100 * v["mean"], 100 * v["ci"][0], 100 * v["ci"][1]))
print("DONE")
