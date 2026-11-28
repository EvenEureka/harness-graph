"""Run-time adaptive edge, premise test on stored runs: does the state of a run at call 50 tell which unsolved runs
are worth continuing?  No model call.  Protocol: refine-logs/EXPERIMENT_PLAN.md, "Run-time adaptive edge".

  python scripts/alloc_premise.py [--runs results/raw/a1/s2/visible/qwen3.8-27b.jsonl results/raw/a1/s3/...]
                                  [--tasks data/a1/tasks.jsonl] [--model qwen3.8-27b] [--out results/summary/alloc_premise.json]
                                  [--apply-runs <runs of another model> --apply-model gpt-6-luna]

Population: every run of the cap-extension audit (check-and-retry, tests visible, cap 100, state kept after call 50).
A BOUNDARY run is one that was still going after call 50.  Checkpoint proxy: a boundary run whose kept state is graded
solved is submitted under every policy (a real harness would run its check there; the grader stands in for it).  The
other boundary runs are the ALLOCATION runs: a policy either continues one to its recorded end (outcome = its final
grade, cost = final calls - 50) or submits the kept state (unsolved, cost 0).  A kept state whose grading timed out is
unknown; the whole analysis is repeated with it solved and with it unsolved, and the wider envelope is reported.

Selector: one decision stump over four features of the run before model response 51, fitted on training folds to
gain the most repairs with at most half the calls of continuing every allocation run.  Comparator, chosen on the same
training folds under the same limit: a uniform cap c in 51..100 (a run still active at c has an unknown outcome, so a
cap has a lower and an upper bound) or random continuation with probability one half.
"""
import argparse
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_analysis import load  # noqa: E402

GRAPH, CAP, AT, SEEDS = "g-p0-fn-t0-vn-kcon2-c0-snon", 100, 50, (2, 3)
FEATURES = ["tokens_at_checkpoint", "changed_lines_at_checkpoint", "nonzero_returns_in_last_ten_commands", "check_visits_before_checkpoint"]
PERCENTILES, MIN_LEAF_TASKS, BUDGET, MARGIN, REPS, BOOT_SEED, FOLDS = (25, 50, 75), 10, 0.5, 0.02, 4000, 0, 5
RAW = str(ROOT / "results" / "raw" / "a1" / "s{}" / "visible" / "qwen3.8-27b.jsonl")


def features(r: dict) -> list[float]:
    """The four checkpoint features, from the events before model response 51 only."""
    sn, before, n = r["snapshot"], [], 0
    for e in r["events"]:
        if e["role"] == "model":
            n += 1
            if n > AT:
                break
        before.append(e)
    if n <= AT:
        raise ValueError(f"{r['episode_id']}: fewer than {AT + 1} model responses in a boundary run")
    changed = sum(1 for l in sn["diff"].splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
    returns = [e.get("rc") for e in before if e["role"] == "observation"][-10:]
    visits, calls = 0, 0
    for l in r["node_logs"]:                       # a check counts when every model call before it is within the first 50
        if l["type"] == "check" and calls <= AT:
            visits += 1
        calls += l["model_calls"]
    said = sum(1 for e in before if e["role"] == "harness" and e["node"] == "check")
    failed = 0
    calls = 0
    for l in r["node_logs"]:
        if l["type"] == "check" and calls <= AT and l["outcome"] == "fail":
            failed += 1
        calls += l["model_calls"]
    if said != failed:
        raise ValueError(f"{r['episode_id']}: {failed} failed checks in the node log, {said} check messages before the boundary")
    return [float(sn["prompt_tokens"] + sn["completion_tokens"]), float(changed), float(sum(1 for x in returns if x)), float(visits)]


def rows_of(runs: list[dict], tasks: dict, model: str) -> tuple[list[dict], list[str]]:
    """One row per boundary run; problems that prevent a verdict."""
    cells, problems = {}, []
    for r in runs:
        key = (r.get("task_id"), r.get("seed"))
        b = r.get("budget") or {}
        if key[0] not in tasks or key[1] not in SEEDS or r.get("graph") != GRAPH or r.get("model") != model or r.get("tests") != "visible":
            problems.append(f"foreign record {r.get('episode_id')}")
        elif r.get("status") != "ok":
            continue
        elif b.get("model_calls") != CAP or b.get("snapshot_at") != AT:
            problems.append(f"wrong budget {r['episode_id']}")
        elif key in cells:
            problems.append(f"two scored records {key}")
        elif sum(e["role"] == "model" for e in r["events"]) != r["model_calls"]:
            problems.append(f"model events do not match logged calls {r['episode_id']}")
        else:
            cells[key] = r
    problems += [f"missing {(t, s)}" for t in tasks for s in SEEDS if (t, s) not in cells]
    rows = []
    for (t, s), r in sorted(cells.items()):
        sn = r["snapshot"]
        if sn["terminal"]:
            continue
        if sn["model_calls"] != AT:
            problems.append(f"kept state is not at call {AT}: {r['episode_id']}")
            continue
        try:
            x = features(r)
        except ValueError as e:
            problems.append(str(e))
            continue
        timeout = bool((sn.get("grade") or {}).get("timeout"))
        rows.append({"task": t, "seed": s, "repo": tasks[t], "x": x, "solved_at_checkpoint": None if timeout else bool(sn["resolved"]),
                     "final": float(bool(r["resolved"])), "cost": float(r["model_calls"] - AT), "final_calls": r["model_calls"]})
    return rows, problems


def fold_of(repos: list[str]) -> dict[str, int]:
    order = sorted(repos, key=lambda r: hashlib.sha256(f"allocation-v1|{r}".encode()).hexdigest())
    return {r: i % FOLDS for i, r in enumerate(order)}


class Data:
    """Allocation runs as arrays (the runs of a scenario that are unsolved at the checkpoint)."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.x = np.array([r["x"] for r in rows], float).reshape(len(rows), len(FEATURES))
        self.final = np.array([r["final"] for r in rows], float)
        self.cost = np.array([r["cost"] for r in rows], float)
        self.calls = np.array([r["final_calls"] for r in rows], float)
        self.tasks = np.array([r["task"] for r in rows])


def fit_selector(d: Data) -> dict:
    """The best policy of the class on these runs: most repairs within half the calls of continuing every run."""
    limit = BUDGET * d.cost.sum()
    best = {"kind": "stop", "gain": 0.0, "calls": 0.0}                                  # candidates in tie order
    cands = [{"kind": "random", "p": BUDGET, "gain": BUDGET * d.final.sum(), "calls": BUDGET * d.cost.sum()}]
    for f, q, right in itertools.product(range(len(FEATURES)), PERCENTILES, (False, True)):
        if not len(d.rows):
            break
        thr = float(np.percentile(d.x[:, f], q))
        go = d.x[:, f] > thr if right else d.x[:, f] <= thr
        if min(len(set(d.tasks[go])), len(set(d.tasks[~go]))) < MIN_LEAF_TASKS:
            continue
        cands.append({"kind": "stump", "feature": FEATURES[f], "f": f, "percentile": q, "threshold": thr,
                      "continue_when": "above" if right else "at_or_below", "gain": float(d.final[go].sum()), "calls": float(d.cost[go].sum())})
    for c in cands:
        if c["calls"] <= limit + 1e-9 and (c["gain"] > best["gain"] + 1e-9 or (abs(c["gain"] - best["gain"]) <= 1e-9 and c["calls"] < best["calls"] - 1e-9)):
            best = c
    return best


def cap_values(d: Data, c: int) -> tuple[float, float, float]:
    """Uniform cap c: repairs known (runs that ended by c), repairs possible (plus runs still active at c), calls."""
    done = d.calls <= c
    return float(d.final[done].sum()), float(d.final[done].sum() + (~done).sum()), float((np.minimum(d.calls, c) - AT).sum())


def fit_comparator(d: Data) -> dict:
    """Uniform cap or random one half: highest known repairs within the same call limit; ties to fewer calls, smaller cap."""
    limit = BUDGET * d.cost.sum()
    best = {"kind": "random", "p": BUDGET, "lo": BUDGET * d.final.sum(), "calls": BUDGET * d.cost.sum()}
    for c in range(AT + 1, CAP + 1):
        lo, _, calls = cap_values(d, c)
        if calls <= limit + 1e-9 and (lo > best["lo"] + 1e-9 or (abs(lo - best["lo"]) <= 1e-9 and calls < best["calls"] - 1e-9)):
            best = {"kind": "cap", "cap": c, "lo": lo, "calls": calls}
    return best


def apply_selector(p: dict, d: Data) -> tuple[float, float]:
    if p["kind"] == "stop" or not len(d.rows):
        return 0.0, 0.0
    if p["kind"] == "random":
        return p["p"] * d.final.sum(), p["p"] * d.cost.sum()
    go = d.x[:, p["f"]] > p["threshold"] if p["continue_when"] == "above" else d.x[:, p["f"]] <= p["threshold"]
    return float(d.final[go].sum()), float(d.cost[go].sum())


def apply_comparator(p: dict, d: Data) -> tuple[float, float, float]:
    if not len(d.rows):
        return 0.0, 0.0, 0.0
    if p["kind"] == "random":
        return p["p"] * d.final.sum(), p["p"] * d.final.sum(), p["p"] * d.cost.sum()
    return cap_values(d, p["cap"])


def scenarios(rows: list[dict]) -> list[list[dict]]:
    """The allocation runs under every assignment of the unknown checkpoint grades (solved -> submitted by every policy)."""
    unknown = sorted({(r["task"], r["seed"]) for r in rows if r["solved_at_checkpoint"] is None})     # a run, however often it is drawn
    out = []
    for bits in itertools.product((False, True), repeat=len(unknown)):
        solved = dict(zip(unknown, bits))
        out.append([r for r in rows if not (solved[(r["task"], r["seed"])] if r["solved_at_checkpoint"] is None else r["solved_at_checkpoint"])])
    return out


def cross_validate(rows: list[dict], fold: dict[str, int]) -> dict:
    """Out-of-fold repairs and calls of selector and comparator, in runs, for one assignment of the unknown grades."""
    tot = defaultdict(float)
    fits = []
    for k in range(FOLDS):
        train = Data([r for r in rows if fold[r["repo"]] != k])
        test = Data([r for r in rows if fold[r["repo"]] == k])
        sel, comp = fit_selector(train), fit_comparator(train)
        g, c = apply_selector(sel, test)
        lo, hi, cc = apply_comparator(comp, test)
        tot["sel"] += g; tot["sel_calls"] += c; tot["comp_lo"] += lo; tot["comp_hi"] += hi; tot["comp_calls"] += cc
        fits.append({"fold": k, "selector": {a: b for a, b in sel.items() if a != "f"}, "comparator": comp, "test_runs": len(test.rows)})
    return {**tot, "fits": fits}


def envelope(rows: list[dict], fold: dict[str, int], n_runs: int) -> dict:
    """Selector minus comparator in repair share of all runs: the widest bounds over the unknown checkpoint grades."""
    res = [cross_validate(s, fold) for s in scenarios(rows)]
    return {"lo": min((r["sel"] - r["comp_hi"]) / n_runs for r in res), "hi": max((r["sel"] - r["comp_lo"]) / n_runs for r in res),
            "selector_calls": max(r["sel_calls"] for r in res), "comparator_calls": min(r["comp_calls"] for r in res), "scenarios": res}


def bootstrap(rows: list[dict], tasks: dict, fold: dict[str, int], n_runs: int) -> dict:
    """Tasks redrawn inside repositories (both seeds kept), the whole fitting and evaluation repeated on every draw."""
    by_repo = defaultdict(list)
    for t, repo in sorted(tasks.items()):
        by_repo[repo].append(t)
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    rng, los, his = np.random.default_rng(BOOT_SEED), [], []
    for _ in range(REPS):
        draw = []
        for repo, ts in sorted(by_repo.items()):
            for i in rng.integers(0, len(ts), len(ts)):
                draw += by_task.get(ts[i], [])
        e = envelope(draw, fold, n_runs)
        los.append(e["lo"]); his.append(e["hi"])
    return {"lo_5th_percentile_of_lower_bounds": float(np.percentile(los, 5)), "hi_95th_percentile_of_upper_bounds": float(np.percentile(his, 95))}


def transfer(frozen: list, other: list[dict], tasks: dict, n_runs: int) -> dict:
    """The rule and comparator fitted on the first model, applied unchanged to the runs of another model."""
    def env(rows):
        res = []
        for sel, comp in frozen:                              # every assignment of unknown grades on both sides
            for s in scenarios(rows):
                d = Data(s)
                g, c = apply_selector(sel, d)
                lo, hi, cc = apply_comparator(comp, d)
                res.append(((g - hi) / n_runs, (g - lo) / n_runs, c, cc))
        return min(r[0] for r in res), max(r[1] for r in res), max(r[2] for r in res), min(r[3] for r in res)
    lo, hi, c, cc = env(other)
    by_repo, by_task = defaultdict(list), defaultdict(list)
    for t, repo in sorted(tasks.items()):
        by_repo[repo].append(t)
    for r in other:
        by_task[r["task"]].append(r)
    rng, los, his = np.random.default_rng(BOOT_SEED), [], []
    for _ in range(REPS):
        draw = []
        for repo, ts in sorted(by_repo.items()):
            for i in rng.integers(0, len(ts), len(ts)):
                draw += by_task.get(ts[i], [])
        e = env(draw)
        los.append(e[0]); his.append(e[1])
    out = {"lo": lo, "hi": hi, "selector_calls": c, "comparator_calls": cc,
           "lo_5th_percentile_of_lower_bounds": float(np.percentile(los, 5)), "hi_95th_percentile_of_upper_bounds": float(np.percentile(his, 95))}
    out["reading"] = reading(out, out)
    return out


def reading(point: dict, boot: dict) -> str:
    if point["lo"] >= MARGIN and boot["lo_5th_percentile_of_lower_bounds"] > 0 and point["selector_calls"] <= point["comparator_calls"] + 1e-9:
        return "GO"
    if boot["hi_95th_percentile_of_upper_bounds"] < MARGIN:
        return "NO-GO"
    return "UNDERPOWERED / UNIDENTIFIED"


def describe(rows: list[dict], n_runs: int) -> dict:
    """What every uniform cap, random one half, continuing everything and a perfect allocation give (unknown grades as unsolved)."""
    d = Data([r for r in rows if not r["solved_at_checkpoint"]])
    caps = {}
    for c in range(AT + 10, CAP + 1, 10):
        lo, hi, calls = cap_values(d, c)
        caps[str(c)] = {"repairs_known": lo, "repairs_possible": hi, "calls": calls}
    return {"boundary_runs": len(rows), "solved_at_checkpoint": sum(r["solved_at_checkpoint"] is True for r in rows),
            "checkpoint_grade_unknown": sum(r["solved_at_checkpoint"] is None for r in rows), "allocation_runs_with_unknown_as_unsolved": len(d.rows),
            "recovered_when_continued": float(d.final.sum()), "continue_all_calls": float(d.cost.sum()), "uniform_caps": caps,
            "random_one_half": {"repairs": BUDGET * float(d.final.sum()), "calls": BUDGET * float(d.cost.sum())},
            "perfect_allocation": {"repairs": float(d.final.sum()), "calls": float(d.cost[d.final > 0].sum())},
            "feature_medians": {f: float(np.median(d.x[:, i])) for i, f in enumerate(FEATURES)} if len(d.rows) else {},
            "feature_medians_recovered": {f: float(np.median(d.x[d.final > 0, i])) for i, f in enumerate(FEATURES)} if d.final.sum() else {},
            "feature_medians_not_recovered": {f: float(np.median(d.x[d.final == 0, i])) for i, f in enumerate(FEATURES)} if (d.final == 0).any() else {},
            "points_per_run": 100 / n_runs}


def main(a):
    tasks = {t["instance_id"]: t["repo_key"] for t in (json.loads(l) for l in open(a.tasks) if l.strip())}
    n_runs = len(tasks) * len(SEEDS)
    rows, problems = rows_of(load(a.runs), tasks, a.model)
    out = {"note": "exploratory premise test on development data already examined; a GO buys a prospective test and nothing else",
           "model": a.model, "features": FEATURES, "margin": MARGIN, "call_limit": "half the calls of continuing every allocation run",
           "stored_record_problems": problems[:50], "n_problems": len(problems)}
    if problems:
        out["verdict"] = "incomplete"
    else:
        fold = fold_of(sorted(set(tasks.values())))
        out["description"] = describe(rows, n_runs)
        point = envelope(rows, fold, n_runs)
        boot = bootstrap(rows, tasks, fold, n_runs)
        out["selector_minus_comparator"] = {"lo": point["lo"], "hi": point["hi"], **boot, "selector_calls": point["selector_calls"],
                                            "comparator_calls": point["comparator_calls"]}
        out["folds_per_scenario"] = [s["fits"] for s in point["scenarios"]]
        out["reading"] = reading(point, boot)
        frozen = [(fit_selector(Data(s)), fit_comparator(Data(s))) for s in scenarios(rows)]        # fitted on all runs, for transfer
        out["rule_fitted_on_all_runs"] = [{"selector": {k: v for k, v in sel.items() if k != "f"}, "comparator": comp} for sel, comp in frozen]
        if a.apply_dir:                                    # the records file is resolved here, not named on the command line
            a.apply_runs = [str(Path(a.apply_dir) / f"{a.apply_model}.jsonl")]
        if a.apply_runs:
            other, problems2 = rows_of(load(a.apply_runs), tasks, a.apply_model)
            tr = {"model": a.apply_model, "n_problems": len(problems2), "stored_record_problems": problems2[:50]}
            if not problems2:
                tr["description"] = describe(other, n_runs)
                tr["frozen_selector_minus_frozen_comparator"] = transfer(frozen, other, tasks, n_runs)
            out["transfer_of_the_frozen_rule"] = tr
        out["verdict"] = "complete"
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "folds_per_scenario"}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[RAW.format(s) for s in SEEDS])
    p.add_argument("--tasks", default=str(ROOT / "data" / "a1" / "tasks.jsonl"))
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--apply-runs", nargs="*", default=[])
    p.add_argument("--apply-model", default="gpt-6-luna")
    p.add_argument("--apply-dir", default="", help="directory that holds <apply-model>.jsonl")
    p.add_argument("--out", default=str(ROOT / "results" / "summary" / "alloc_premise.json"))
    main(p.parse_args())
