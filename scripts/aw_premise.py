"""AppWorld premise read-out: do three execution procedures solve different tasks by more than reruns of one do?

  python scripts/aw_premise.py [--runs results/raw/aw/gpt-6-luna.jsonl] [--tasks data/aw/premise_tasks.txt]
                               [--out results/summary/aw_premise.json]

Per task, with three runs of each of three graphs:
  diverse coverage     share of the 27 combinations of one run per graph in which at least one run solves the task
  repeat coverage (g)  at least one of the three runs of graph g solves it
Contrast for each graph g: mean over tasks of diverse minus repeat(g).  Scenarios (three tasks each) are redrawn
4,000 times (seed 0); intervals are Bonferroni-adjusted over the three contrasts (98.33% each).
Reading fixed in advance.  GO: all three contrasts at least five points and all adjusted lower ends above zero.
NO-GO: at least one adjusted upper end below five points.  Otherwise inconclusive.
This is oracle coverage at equal numbers of runs and equal caps; realized calls and tokens are reported, not matched.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = {"incremental": "aw-g0-incremental", "plan_then_execute": "aw-g1-plan-execute", "program_then_rewrite": "aw-g2-program-rewrite"}
RUNS, CALLS, MARGIN, REPS, BOOT_SEED = (0, 1, 2), 50, 0.05, 4000, 0
CEILING, FLOOR = 0.95, 0.05


def task_values(solved: dict) -> dict:
    """``solved[g]`` = how many of the three runs of graph g solved the task."""
    fail_all = 1.0
    for g in GRAPHS:
        fail_all *= (len(RUNS) - solved[g]) / len(RUNS)
    diverse = 1.0 - fail_all
    return {"diverse": diverse, **{f"repeat_{g}": float(solved[g] > 0) for g in GRAPHS}, **{f"mean_{g}": solved[g] / len(RUNS) for g in GRAPHS}}


def main(a):
    if a.panel:                                            # files and family come from the frozen analysis manifest
        am = json.loads((ROOT / "data" / "aw" / "analysis_manifest.json").read_text())
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != am["read_out_script_sha256"] and not a.allow_script_change:
            raise SystemExit("this read-out script is not the one frozen in the analysis manifest")
        pan = am["panels"][a.panel]
        a.runs, a.tasks, a.manifest, a.model, a.family = [str(ROOT / pan["runs"])], str(ROOT / pan["tasks"]), str(ROOT / pan["manifest"]), pan["model"], pan["family"]
        a.out = str(ROOT / "results" / "summary" / f"aw_premise_{a.panel}{'_first70' if a.restrict else ''}.json")
    MODEL, ALPHA = a.model, 0.05 / a.family
    tasks = [l.strip() for l in open(a.tasks) if l.strip()]
    names = {v: k for k, v in GRAPHS.items()}
    frozen = json.loads(Path(a.manifest).read_text())
    mid = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:16]
    cells, problems, attempts = {}, [], Counter()
    if hashlib.sha256(Path(a.tasks).read_bytes()).hexdigest() != frozen["tasks_file_sha256"]:
        problems.append("the task file is not the one of the frozen manifest")
    if len(set(tasks)) != len(tasks):
        problems.append("repeated task ids")
    variants = Counter(t.rsplit("_", 1)[0] for t in tasks)
    problems += [f"scenario {s} has {n} tasks, not 3" for s, n in variants.items() if n != 3]
    if frozen["caps"]["model_calls"] != CALLS or frozen["caps"]["total_tokens"] != a.total_tokens or frozen["model"] != MODEL:
        problems.append("the frozen manifest has other caps or another model than this read-out")
    for r in (json.loads(l) for f in a.runs for l in open(f) if l.strip()):
        key = (r.get("task_id"), names.get(r.get("graph")), r.get("run"))
        g = r.get("grade") or {}
        attempts[r.get("status")] += 1
        if r.get("status") == "reconciliation" and r.get("manifest") == mid:
            continue                                       # a booking of unrecorded spending, not a run
        if r.get("manifest") != mid:
            problems.append(f"record of another execution manifest {r.get('episode_id')}")
        elif key[0] not in tasks or key[1] is None or key[2] not in RUNS or r.get("model") != MODEL:
            problems.append(f"foreign record {r.get('episode_id')}")
        elif r.get("status") != "ok":
            continue                                       # an attempt that was not scored; its cell has to have a scored one
        elif key in cells:
            problems.append(f"two scored records {key}")
        elif not isinstance(g.get("success"), bool) or r.get("resolved") is not g["success"]:
            problems.append(f"grade and outcome disagree {r['episode_id']}")
        else:
            cells[key] = r
    errors = attempts["engine_error"]
    problems += [f"missing {(t, g, k)}" for t in tasks for g in GRAPHS for k in RUNS if (t, g, k) not in cells]
    if a.restrict:                                         # descriptive sub-population: a task file that is a subset of the panel's
        keep = {l.strip() for l in open(a.restrict) if l.strip()}
        if not keep <= set(tasks):
            problems.append("the restriction is not a subset of the panel's tasks")
        tasks = [t for t in tasks if t in keep]
        problems = [p for p in problems if not p.startswith("missing")]
        problems += [f"missing {(t, g, k)}" for t in tasks for g in GRAPHS for k in RUNS if (t, g, k) not in cells]
    out = {"note": "coverage premise; oracle coverage beyond reruns, not a selector",
           "contrasts_in_the_family": a.family, "interval_level": 1 - ALPHA,
           "descriptive_only_no_verdict": bool(a.restrict),
           "model": MODEL, "graphs": GRAPHS, "tasks": len(tasks), "scenarios": len({t.rsplit('_', 1)[0] for t in tasks}),
           "caps": {"model_calls": CALLS, "total_tokens": a.total_tokens}, "margin": MARGIN,
           "manifest": mid, "attempts_by_status": dict(attempts),
           "stored_record_problems": problems[:50], "n_problems": len(problems), "engine_error_records_rerun": errors}
    if problems:
        out["verdict"] = "incomplete"
    else:
        vals = {t: task_values({g: sum(bool(cells[(t, g, k)]["resolved"]) for k in RUNS) for g in GRAPHS}) for t in tasks}
        by_scen = defaultdict(list)
        for t in tasks:
            by_scen[t.rsplit("_", 1)[0]].append(t)
        scen = sorted(by_scen)
        keys = list(next(iter(vals.values())))
        tot = np.array([[sum(vals[t][k] for t in by_scen[s]) for k in keys] for s in scen])       # scenario sums
        n = np.array([len(by_scen[s]) for s in scen], float)
        point = tot.sum(0) / n.sum()
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, len(scen), (REPS, len(scen)))
        draws = tot[idx].sum(1) / n[idx].sum(1)[:, None]
        col = {k: i for i, k in enumerate(keys)}
        out["success_rate_per_run"] = {g: float(point[col[f"mean_{g}"]]) for g in GRAPHS}
        out["repeat_coverage"] = {g: float(point[col[f"repeat_{g}"]]) for g in GRAPHS}
        out["diverse_coverage"] = float(point[col["diverse"]])
        out["contrasts"] = {}
        for g in GRAPHS:
            d = draws[:, col["diverse"]] - draws[:, col[f"repeat_{g}"]]
            out["contrasts"][f"diverse_minus_repeat_{g}"] = {
                "mean": float(point[col["diverse"]] - point[col[f"repeat_{g}"]]),
                "lo": float(np.percentile(d, 100 * ALPHA / 2)), "hi": float(np.percentile(d, 100 * (1 - ALPHA / 2))),
                "unadjusted_95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        c = out["contrasts"].values()
        if not a.restrict:
            out["reading"] = ("GO" if all(x["mean"] >= MARGIN and x["lo"] > 0 for x in c)
                              else "NO-GO" if any(x["hi"] < MARGIN for x in c) else "inconclusive")
        if a.family != len(GRAPHS):
            for g in GRAPHS:                               # the panel's own three-contrast interval, as description
                d = draws[:, col["diverse"]] - draws[:, col[f"repeat_{g}"]]
                al = 0.05 / len(GRAPHS)
                out["contrasts"][f"diverse_minus_repeat_{g}"]["per_panel_98.33"] = [float(np.percentile(d, 100 * al / 2)), float(np.percentile(d, 100 * (1 - al / 2)))]
            out["flags"] = {"ceiling_limited": bool(max(out["repeat_coverage"].values()) >= CEILING), "floor_limited": bool(out["diverse_coverage"] <= FLOOR)}
        pat = Counter(tuple(sum(bool(cells[(t, g, k)]["resolved"]) for k in RUNS) for g in GRAPHS) for t in tasks)
        out["tasks_by_solved_runs_per_graph"] = {"-".join(map(str, k)): v for k, v in sorted(pat.items())}
        out["tasks_solved_by_every_run"] = pat.get((3, 3, 3), 0)
        out["tasks_solved_by_no_run"] = pat.get((0, 0, 0), 0)
        same = np.mean([cells[(t, g, i)]["resolved"] != cells[(t, g, j)]["resolved"] for t in tasks for g in GRAPHS for i in RUNS for j in RUNS if i < j])
        gl = list(GRAPHS)
        diff = np.mean([cells[(t, gl[x], i)]["resolved"] != cells[(t, gl[y], j)]["resolved"] for t in tasks for x in range(3) for y in range(x + 1, 3)
                        for i in RUNS for j in RUNS])
        out["disagreement"] = {"two_runs_of_one_graph": float(same), "runs_of_two_graphs": float(diff)}
        runs = lambda g: [cells[(t, g, k)] for t in tasks for k in RUNS]
        out["per_run"] = {g: {"model_calls": float(np.mean([r["model_calls"] for r in runs(g)])),
                              "tokens": float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in runs(g)])),
                              "usd": float(np.sum([r["cost_usd"] for r in runs(g)])),
                              "ended_by": dict(Counter(r["exit_reason"] for r in runs(g))),
                              "task_declared_complete": sum(bool(r["task_completed"]) for r in runs(g)),
                              "runs_with_guard_bypass_patterns": sum(r["guard_bypass_patterns"] > 0 for r in runs(g))}
                          for g in GRAPHS}
        out["verdict"] = "complete"
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[str(ROOT / "results" / "raw" / "aw" / "gpt-6-luna.jsonl")])
    p.add_argument("--tasks", default=str(ROOT / "data" / "aw" / "premise_tasks.txt"))
    p.add_argument("--total-tokens", type=int, default=200000)
    p.add_argument("--manifest", default=str(ROOT / "data" / "aw" / "premise_manifest.json"))
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--family", type=int, default=len(GRAPHS), help="contrasts in the Bonferroni family (3 for the first panel, 12 for the extension)")
    p.add_argument("--panel", default="", help="L1, T1, L2, T2 or S: take files, model and family from data/aw/analysis_manifest.json")
    p.add_argument("--allow-script-change", action="store_true")
    p.add_argument("--restrict", default="", help="task file that is a subset of the panel's: description only, no verdict")
    p.add_argument("--out", default=str(ROOT / "results" / "summary" / "aw_premise.json"))
    main(p.parse_args())
