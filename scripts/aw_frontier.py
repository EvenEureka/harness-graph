"""AppWorld, stored panels: held-out value of choosing per task, and the cost-accuracy frontier of the configurations.

Declared on 2026-11-27 after the PI replaced the coverage gate, before any aggregate of the Test-Challenge panels was
read.  Exploratory description of runs that exist; it buys no claim of a tested selector.

A configuration is (model, graph).  Every configuration has three runs of every task of the population.

  split-half choice   Take two of the three runs as known and the third as new (three rotations, averaged).  "fixed"
                      is the configuration with the highest success on the known runs, used for every task.  "per
                      task" picks, for each task, the configuration with the most successes on its two known runs
                      (ties: the fixed one if it is among them, else the first in the listed order).  Both are scored
                      on the new run.  The difference is what stable task-by-configuration structure is worth to a
                      chooser that knows each task's two earlier outcomes.  "hindsight" picks per task on all three
                      runs and scores on the same runs: the number that rerun noise inflates.
  frontier            success rate, USD and tokens per task of every configuration; which ones no other dominates.
  cascade             a cheap configuration runs first; a second configuration runs in a fresh world when a trigger
                      fires; cost is the first run plus the second when it ran; the outcome is the second run's when
                      it ran.  Triggers: "undeclared" (the first run did not declare the task complete or stopped on a
                      budget; needs no label), "random" (the same share of tasks at random), "oracle" (the first run
                      failed: what a perfect verifier would give).  All nine pairings of first and second runs.

Intervals: 95% percentile bootstrap over scenarios, 4,000 draws, seed 0, every choice recomputed inside each draw.

  python scripts/aw_frontier.py --population challenge        (via scripts/sge/offline.sge)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ["aw-g0-incremental", "aw-g1-plan-execute", "aw-g2-program-rewrite"]
POP = {"traindev": {"tasks": "data/aw/premise_tasks.txt", "dir": "results/raw/aw"},
       "challenge": {"tasks": "data/aw/challenge_tasks.txt", "dir": "results/raw/aw_challenge"}}
MODELS = ["gpt-6-luna", "gpt-6.1-terra"]
REPS, SEED = 4000, 0


def load(pop):
    tasks = [l.strip() for l in open(ROOT / POP[pop]["tasks"]) if l.strip()]
    idx = {t: i for i, t in enumerate(tasks)}
    configs = [(m, g) for m in MODELS for g in GRAPHS]
    y = np.full((len(configs), len(tasks), 3), np.nan)
    usd, tok, undeclared = np.full_like(y, np.nan), np.full_like(y, np.nan), np.full_like(y, np.nan)
    for ci, (m, g) in enumerate(configs):
        f = ROOT / POP[pop]["dir"] / f"{m}.jsonl"
        if not f.exists():
            continue
        for r in (json.loads(l) for l in open(f) if l.strip()):
            if r.get("status") != "ok" or r.get("graph") != g or r.get("task_id") not in idx or r.get("run") not in (0, 1, 2):
                continue
            t, k = idx[r["task_id"]], r["run"]
            y[ci, t, k] = float(bool(r["resolved"]))
            usd[ci, t, k] = float(r.get("cost_usd") or 0.0)
            tok[ci, t, k] = r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
            undeclared[ci, t, k] = float(not r.get("task_completed") or r.get("exit_reason") != "end")
    keep = [ci for ci in range(len(configs)) if not np.isnan(y[ci]).any()]
    missing = [f"{configs[ci][0]}/{configs[ci][1]}: {int(np.isnan(y[ci]).sum())} cells missing" for ci in range(len(configs)) if ci not in keep]
    scen = np.array([t.rsplit("_", 1)[0] for t in tasks])
    return tasks, scen, [configs[ci] for ci in keep], y[keep], usd[keep], tok[keep], undeclared[keep], missing


def split_half(y, use):
    """(fixed, per task, hindsight, best fixed in hindsight) on configurations ``use``; y: configs x tasks x 3."""
    y = y[use]
    fixed = per = 0.0
    for h in range(3):
        known = [k for k in range(3) if k != h]
        s = y[:, :, known].sum(axis=2)                       # successes on the known runs
        g = int(np.argmax(s.mean(axis=1)))                   # first maximum: the listed order breaks ties
        fixed += y[g, :, h].mean() / 3
        best = s.max(axis=0)
        pick = np.where(s[g] == best, g, np.argmax(s, axis=0))
        per += y[pick, np.arange(y.shape[1]), h].mean() / 3
    m = y.mean(axis=2)
    return fixed, per, m.max(axis=0).mean(), m.mean(axis=1).max()


def cascade(y, usd, und, a, b, rng=None):
    """Rows of (success, usd per task) for the three triggers; averages over the nine run pairings."""
    out = {}
    ya, yb, ca, cb, ua = y[a], y[b], usd[a], usd[b], und[a]
    for name in ("undeclared", "random", "oracle"):
        acc = cost = share = 0.0
        for i in range(3):
            for j in range(3):
                if name == "undeclared":
                    fire = ua[:, i]
                elif name == "oracle":
                    fire = 1.0 - ya[:, i]
                else:
                    fire = np.full(len(ya), ua[:, i].mean())   # expectation of a random trigger with the same share
                acc += (fire * yb[:, j] + (1 - fire) * ya[:, i]).mean() / 9
                cost += (ca[:, i] + fire * cb[:, j]).mean() / 9
                share += fire.mean() / 9
        out[name] = {"success": acc, "usd_per_task": cost, "second_run_share": share}
    return out


def main(a):
    tasks, scen, configs, y, usd, tok, und, missing = load(a.population)
    names = [f"{m}/{g}" for m, g in configs]
    res = {"note": "exploratory description of stored runs, declared before the Test-Challenge aggregates were read",
           "population": a.population, "tasks": len(tasks), "scenarios": len(set(scen)), "configurations": names,
           "incomplete_configurations_left_out": missing}
    uniq = sorted(set(scen))
    members = {s: np.where(scen == s)[0] for s in uniq}
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([members[uniq[i]] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(REPS)]

    def ci(fn):
        v = np.array([fn(d) for d in draws])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    res["per_configuration"] = {n: {"success": float(y[i].mean()), "success_95": ci(lambda d, i=i: y[i][d].mean()),
                                    "usd_per_task": float(usd[i].mean()), "tokens_per_task": float(tok[i].mean()),
                                    "undeclared_share": float(und[i].mean()),
                                    "undeclared_among_failures": float(und[i][y[i] == 0].mean()) if (y[i] == 0).any() else None}
                                for i, n in enumerate(names)}
    front = [n for i, n in enumerate(names)
             if not any((y[j].mean() >= y[i].mean() and usd[j].mean() <= usd[i].mean()) and
                        (y[j].mean() > y[i].mean() or usd[j].mean() < usd[i].mean()) for j in range(len(names)))]
    res["frontier_success_vs_usd"] = front

    groups = {m: [i for i, (mm, g) in enumerate(configs) if mm == m] for m in MODELS}
    groups["all configurations"] = list(range(len(configs)))
    res["split_half"] = {}
    for label, use in groups.items():
        if len(use) < 2:
            continue
        f, p, hind, bestfix = split_half(y, use)
        res["split_half"][label] = {
            "configurations": [names[i] for i in use],
            "fixed_on_new_run": f, "per_task_on_new_run": p, "per_task_minus_fixed": p - f,
            "per_task_minus_fixed_95": ci(lambda d, use=use: (lambda r: r[1] - r[0])(split_half(y[:, d], use))),
            "hindsight_per_task": hind, "best_fixed_in_hindsight": bestfix, "hindsight_gap": hind - bestfix}

    res["cascades"] = {}
    for ai, an in enumerate(names):
        for bi, bn in enumerate(names):
            if usd[ai].mean() < usd[bi].mean() and y[bi].mean() > y[ai].mean():
                res["cascades"][f"{an} -> {bn}"] = cascade(y, usd, und, ai, bi)
    out = Path(a.out or ROOT / "results" / "summary" / f"aw_frontier_{a.population}.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--population", choices=sorted(POP), required=True)
    p.add_argument("--out", default="")
    main(p.parse_args())
