"""AppWorld cascade, step 2: gpt-6-luna runs first, a judge reads the run, gpt-6.1-terra runs when the judge does not
say COMPLETED.  Replayed on the stored Test-Challenge panel (417 tasks x 3 runs, both models, graph aw-g0-incremental).

Declared with scripts/aw_judge.py before any judge output existed.  Primary rule: escalate unless the verdict is
COMPLETED (no threshold, nothing fitted).  Run r of the cheap model is paired with run r of the expensive model; the
second run starts in a fresh world, as in scripts/aw_frontier.py.  Cost of a cascade = first run + judge call +
second run when it ran.  Comparators: each model alone, the same share escalated at random (expectation), the
label-free "undeclared" trigger, and a perfect verifier.  The p_completed frontier is description.
Intervals: 95% percentile bootstrap over scenarios, 4,000 draws, seed 0.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
G = "aw-g0-incremental"


def panel(model):
    d = {}
    for l in open(ROOT / f"results/raw/aw_challenge/{model}.jsonl"):
        u = json.loads(l)
        if u["graph"] == G and u["status"] == "ok":
            d[(u["task_id"], u["run"])] = u
    return d


L, T = panel("gpt-6-luna"), panel("gpt-6.1-terra")
J = {(j["task_id"], j["run"]): j for j in map(json.loads, open(ROOT / "results/raw/aw_judge/judge_gpt-6-luna.jsonl"))}
keys = sorted(k for k in L if k in T and k in J)
scen = [k[0].split("_")[0] for k in keys]
yl = np.array([float(L[k]["resolved"]) for k in keys]); cl = np.array([L[k]["cost_usd"] for k in keys])
yt = np.array([float(T[k]["resolved"]) for k in keys]); ct = np.array([T[k]["cost_usd"] for k in keys])
cj = np.array([J[k]["cost_usd"] for k in keys])
esc = np.array([J[k]["verdict"] != "COMPLETED" for k in keys])
pc = np.array([J[k]["p_completed"] if J[k]["p_completed"] is not None else 0 for k in keys], dtype=float)
und = np.array([not (L[k]["task_completed"] and L[k]["exit_reason"] == "end") for k in keys])
by = defaultdict(list)
for i, s in enumerate(scen):
    by[s].append(i)
S = sorted(by)
rng = np.random.default_rng(0)
draws = [np.concatenate([by[S[j]] for j in rng.integers(0, len(S), len(S))]) for _ in range(4000)]


def ci(fn):
    v = [fn(d) for d in draws]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def cascade(e, judge=True):
    y = np.where(e, yt, yl)
    c = cl + (cj if judge else 0) + e * ct
    return y, c


def rep(y, c, e=None):
    r = {"success": float(y.mean()), "success_95": ci(lambda d: y[d].mean()), "usd_per_task": float(c.mean()),
         "vs_terra_alone": {"success_delta": float((y - yt).mean()), "success_delta_95": ci(lambda d: (y[d] - yt[d]).mean()),
                            "cost_ratio": float(c.sum() / ct.sum()), "cost_ratio_95": ci(lambda d: c[d].sum() / ct[d].sum())}}
    if e is not None:
        r["escalated_share"] = float(e.mean())
        # the same share at random: expectation in closed form
        yr = (1 - e.mean()) * yl + e.mean() * yt
        r["vs_random_same_share"] = {"random_success": float(yr.mean()), "success_delta": float((y - yr).mean()),
                                     "success_delta_95": ci(lambda d: (y[d] - ((1 - e[d].mean()) * yl[d] + e[d].mean() * yt[d])).mean())}
    return r


fail = yl == 0
order = np.argsort(pc)
# AUC of (100 - p_completed) for "the cheap run failed"
pos, neg = pc[fail], pc[~fail]
auc = float(np.mean([(neg > p).mean() + 0.5 * (neg == p).mean() for p in pos]))
out = {"runs": len(keys), "tasks": len(set(k[0] for k in keys)), "scenarios": len(S),
       "judge": {"cost_usd_total": float(cj.sum()), "usd_per_run": float(cj.mean()), "says_not_completed": float(esc.mean()),
                 "failures_caught": float(esc[fail].mean()), "successes_escalated": float(esc[~fail].mean()),
                 "precision_of_escalation": float(fail[esc].mean()), "auc_p_completed": auc},
       "luna_alone": rep(yl, cl), "terra_alone": rep(yt, ct),
       "cascade_judge": rep(*cascade(esc), esc),
       "cascade_undeclared": rep(*cascade(und, judge=False), und),
       "cascade_judge_or_undeclared": rep(*cascade(esc | und), esc | und),
       "cascade_perfect_verifier": rep(*cascade(fail, judge=False), fail),
       "frontier_p_completed": []}
for th in (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 100):
    e = pc < th
    y, c = cascade(e)
    out["frontier_p_completed"].append({"escalate_if_p_below": th, "escalated_share": float(e.mean()), "success": float(y.mean()), "usd_per_task": float(c.mean())})
(ROOT / "results/summary/aw_cascade.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
