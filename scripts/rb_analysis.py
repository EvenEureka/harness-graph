"""Route B controller (AGENTS.md section 6): fit and freeze on train repositories, evaluate on test repositories.

  python scripts/rb_analysis.py fit  --runs results/raw/rb_train/a results/raw/rb_train/b
  python scripts/rb_analysis.py eval --runs results/raw/rb_test/a results/raw/rb_test/b

A task that ended by call 20 has one outcome and one cost under every policy.  A routed task has, for each action,
the outcome and the total model calls and tokens from the start of the run:
  STOP   the diff at call 20 as graded (the decision rule uses p = 0, c = 0 for it, as specified; the evaluation
         scores the graded patch, the same way a uniform cap of 20 is scored; the variant with y = 0 is also reported)
  CONT   the base run to 54 calls;   RESET / FORK   the branches.
Uniform cap c (20..54): the diff as it stood at call c, or the final state of a run that ended earlier.

fit   5-fold GroupKFold by repository on routed train tasks.  Per action g in CONT, RESET, FORK: StandardScaler +
      L2 logistic regression for p_g(x), StandardScaler + ridge regression for c_g(x) = extra calls / 34.  Policy:
      argmax over actions of p_g(x) - lambda * c_g(x), STOP = 0.  FORK is pruned if it is chosen for under 1% of the
      routed tasks at every lambda of the grid (out-of-fold).  lambda* = the lambda with the highest out-of-fold
      repair rate among those whose mean total calls lie in [34, 38] (ties: smallest lambda; none in range: closest
      to 36, recorded).  lambda_cons = the lambda with the fewest mean calls among those whose out-of-fold repair rate
      is within 1.0 point of always-continue.  Final models are fitted on all routed train tasks.
eval  frozen controller, hashes checked.  G1 uniform cap at the policy's mean calls (mixture of the two adjacent
      integer caps), G2 random routing with the policy's action proportions (100 permutations), G3-G5 always one
      action.  Paired bootstrap that resamples repositories, 5,000 draws, 95% percentile intervals; the matched cap is
      recomputed in every draw.  Also a bootstrap of tasks within repositories (not gating).
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_graph.routeb import B_MAX, FEATURES, T_C, features  # noqa: E402

ACTIONS = ["STOP", "CONT", "RESET", "FORK"]
GRID = [round(x, 3) for x in np.concatenate([np.arange(0, 1.0, 0.01), np.arange(1.0, 3.01, 0.05)])]
REPS, SEED = 5000, 0
LEFT = B_MAX - T_C


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(dirs):
    """One row per task; problems (missing branches, wall-time exits, repeated units) are listed, not dropped silently."""
    rows, problems, files = [], [], {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            files[str(f)] = sha(f)
            for l in open(f):
                if not l.strip():
                    continue
                u = json.loads(l)
                if u["status"] == "base_error":
                    continue
                b = u["base"]
                row = {"task": u["task_id"], "repo": u["task"]["repo_key"], "routed": bool(u["routed"]), "status": u["status"]}
                tok = lambda t: t["prompt_tokens"] + t["completion_tokens"]
                caps_y, caps_c, caps_t = [], [], []
                for c in range(T_C, B_MAX + 1):
                    s = b["snaps"].get(str(c))
                    caps_y.append(float(s["resolved"] if s else b["resolved"]))
                    caps_c.append(float(c if s else b["total"]["model_calls"]))
                    caps_t.append(float(tok(s) if s else tok(b["total"])))
                row["cap"] = (caps_y, caps_c, caps_t)
                if b["exit_reason"] == "wall_time":
                    problems.append(f"wall-time exit {u['task_id']}")
                if row["routed"]:
                    if u["status"] != "ok":
                        problems.append(f"branch missing {u['task_id']}: {u.get('error', '')[:120]}")
                        continue
                    s20 = b["snaps"][str(T_C)]
                    row["x"] = [float(features(b, u["task"]["n_tests"])[k]) for k in FEATURES]
                    row["y"] = {"STOP": float(s20["resolved"]), "CONT": float(b["resolved"]),
                                "RESET": float(u["reset"]["resolved"]), "FORK": float(u["fork"]["resolved"])}
                    row["calls"] = {"STOP": float(T_C), "CONT": float(b["total"]["model_calls"]),
                                    "RESET": float(u["reset"]["total"]["model_calls"]), "FORK": float(u["fork"]["total"]["model_calls"])}
                    row["tokens"] = {"STOP": float(tok(s20)), "CONT": float(tok(b["total"])),
                                     "RESET": float(tok(u["reset"]["total"])), "FORK": float(tok(u["fork"]["total"]))}
                    for k in ("reset",):
                        if u[k]["exit_reason"] == "wall_time":
                            problems.append(f"wall-time exit in {k} {u['task_id']}")
                else:
                    y, c, t = float(b["resolved"]), float(b["total"]["model_calls"]), float(tok(b["total"]))
                    row["y"], row["calls"], row["tokens"] = ({a: v for a in ACTIONS} for v in (y, c, t))
                rows.append(row)
    ids = [r["task"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("a task is stored twice")
    return rows, problems, files


def fit_models(X, rows, actions):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    models = {}
    for g in actions:
        if g == "STOP":
            continue
        y = np.array([r["y"][g] for r in rows])
        c = np.array([(r["calls"][g] - T_C) / LEFT for r in rows])
        if len(set(y)) < 2:                             # one class only: a constant
            p = ("const", float(y.mean()))
        else:
            p = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", C=1.0, max_iter=2000)).fit(X, y)
        models[g] = (p, make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, c))
    return models


def predict(models, X):
    """{action: (p, c)} for the non-stop actions."""
    out = {}
    for g, (p, c) in models.items():
        prob = np.full(len(X), p[1]) if isinstance(p, tuple) else p.predict_proba(X)[:, 1]
        out[g] = (prob, np.clip(c.predict(X), 0.0, 1.0))
    return out


def choose(pred, lam, actions):
    """Index into ``actions`` for every row: argmax of p - lambda * c, STOP scoring 0; ties go to the earlier action."""
    n = len(next(iter(pred.values()))[0])
    score = np.zeros((len(actions), n))
    for i, g in enumerate(actions):
        if g != "STOP":
            score[i] = pred[g][0] - lam * pred[g][1]
    return np.argmax(score, axis=0)


def value(rows, routed_idx, picks, actions, key_y="y"):
    """(repair rate, mean calls, mean tokens) of a policy given the action index of every routed task."""
    act = {i: actions[p] for i, p in zip(routed_idx, picks)}
    y = [r[key_y][act.get(i, "CONT")] for i, r in enumerate(rows)]
    c = [r["calls"][act.get(i, "CONT")] for i, r in enumerate(rows)]
    t = [r["tokens"][act.get(i, "CONT")] for i, r in enumerate(rows)]
    return float(np.mean(y)), float(np.mean(c)), float(np.mean(t)), np.array(y), np.array(c), np.array(t)


def cap_curve(rows, idx=None):
    rs = rows if idx is None else [rows[i] for i in idx]
    return [(c, float(np.mean([r["cap"][0][c - T_C] for r in rs])), float(np.mean([r["cap"][1][c - T_C] for r in rs])),
             float(np.mean([r["cap"][2][c - T_C] for r in rs]))) for c in range(T_C, B_MAX + 1)]


def matched_cap(curve, calls):
    """Repair rate of the uniform cap whose mean calls equal ``calls``: mixture of the two adjacent integer caps.
    Returns (rate, fractional cap).  Below the smallest cap: (None, None).  Above the mean calls of the largest cap
    (a policy that forks spends more than an uncapped run): the largest cap, which is all a uniform cap can spend."""
    cs = [x[2] for x in curve]
    if calls < cs[0] - 1e-9:
        return None, None
    if calls > cs[-1] + 1e-9:
        return curve[-1][1], float(curve[-1][0])
    for (c0, y0, k0, _), (c1, y1, k1, _) in zip(curve, curve[1:]):
        if k0 - 1e-9 <= calls <= k1 + 1e-9:
            w = 0.0 if k1 - k0 < 1e-12 else (calls - k0) / (k1 - k0)
            return (1 - w) * y0 + w * y1, c0 + w
    return curve[-1][1], float(curve[-1][0])


def fit(a):
    from sklearn.model_selection import GroupKFold
    rows, problems, files = load(a.runs)
    ridx = [i for i, r in enumerate(rows) if r["routed"]]
    R = [rows[i] for i in ridx]
    X = np.array([r["x"] for r in R])
    groups = np.array([r["repo"] for r in R])
    res = {"tasks": len(rows), "routed": len(R), "repositories": len(set(r["repo"] for r in rows)), "problems": problems,
           "always": {g: dict(zip(("repair", "calls", "tokens"), value(rows, ridx, [ACTIONS.index(g)] * len(R), ACTIONS)[:3]))
                      for g in ACTIONS},
           "routed_outcomes": {g: float(np.mean([r["y"][g] for r in R])) for g in ACTIONS}}

    def oof(actions):
        pred = {g: (np.zeros(len(R)), np.zeros(len(R))) for g in actions if g != "STOP"}
        for tr, te in GroupKFold(n_splits=5).split(X, groups=groups):
            m = predict(fit_models(X[tr], [R[i] for i in tr], actions), X[te])
            for g in m:
                pred[g][0][te], pred[g][1][te] = m[g]
        table = []
        for lam in GRID:
            picks = choose(pred, lam, actions)
            y, c, t = value(rows, ridx, picks, actions)[:3]
            table.append({"lambda": lam, "repair": y, "calls": c, "tokens": t,
                          "share": {g: float(np.mean(picks == i)) for i, g in enumerate(actions)}})
        return table
    table = oof(ACTIONS)
    fork_max = max(row["share"]["FORK"] for row in table)
    actions = ACTIONS if fork_max >= 0.01 else ["STOP", "CONT", "RESET"]
    res["fork_join"] = {"largest_share_over_lambda": fork_max, "kept": actions == ACTIONS}
    if actions != ACTIONS:
        table = oof(actions)
    inrange = [r for r in table if 34 <= r["calls"] <= 38]
    star = max(inrange, key=lambda r: (r["repair"], -r["lambda"])) if inrange else min(table, key=lambda r: abs(r["calls"] - 36))
    floor = res["always"]["CONT"]["repair"] - 0.01
    ok = [r for r in table if r["repair"] >= floor - 1e-12]
    # if no penalty keeps the cross-validated repair rate within 1.0 point of always-continue, take the smallest drop
    cons = min(ok, key=lambda r: (r["calls"], r["lambda"])) if ok else max(table, key=lambda r: (r["repair"], -r["calls"], -r["lambda"]))
    models = fit_models(X, R, actions)
    art = ROOT / "artifacts"
    summary = ROOT / "results" / "summary"
    if a.dry:  # rehearsal on partial train data: nothing frozen is written
        art = summary = Path(a.dry)
        art.mkdir(parents=True, exist_ok=True)
    with open(art / "controller.pkl", "wb") as f:
        pickle.dump({"models": models, "actions": actions, "features": FEATURES, "t_c": T_C, "b_max": B_MAX}, f)
    import sklearn
    coef = {g: dict(zip(FEATURES, [float(v) for v in m[0][-1].coef_[0]])) for g, m in models.items() if not isinstance(m[0], tuple)}
    cfg = {"lambda_star": star["lambda"], "lambda_star_in_call_range": bool(inrange), "lambda_cons": cons["lambda"], "lambda_cons_within_one_point": bool(ok),
           "actions": actions, "cv_at_lambda_star": star, "cv_at_lambda_cons": cons, "cv_always_continue": res["always"]["CONT"],
           "controller_sha256": sha(art / "controller.pkl"), "train_files": files, "script_sha256": sha(__file__),
           "routeb_sha256": sha(ROOT / "harness_graph" / "routeb.py"), "split_sha256": sha(ROOT / "artifacts" / "split.json"),
           "sklearn": sklearn.__version__, "numpy": np.__version__, "standardised_coefficients": coef, "grid": GRID}
    (art / "frozen_config.json").write_text(json.dumps(cfg, indent=1))
    res.update(frozen_config_sha256=sha(art / "frozen_config.json"), cv_table=table, config=cfg)
    (summary / "rb_train.json").write_text(json.dumps(res, indent=1))
    show = {k: res[k] for k in ("tasks", "routed", "repositories", "problems", "always", "routed_outcomes", "fork_join", "frozen_config_sha256")}
    print(json.dumps({**show, "lambda_star": star, "lambda_cons": cons, "coefficients": coef}, indent=1))


def evaluate(a):
    art = Path(a.dry) if a.dry else ROOT / "artifacts"
    cfg = json.loads((art / "frozen_config.json").read_text())
    if sha(art / "controller.pkl") != cfg["controller_sha256"]:
        raise SystemExit("controller.pkl is not the frozen one")
    if a.dry:  # rehearsal of the script on train records; refuses anything that is not train data
        if any("rb_train" not in str(r) for r in a.runs):
            raise SystemExit("--dry accepts train record directories only")
        frozen = "REHEARSAL"
    else:
        gates = json.loads((ROOT / "artifacts" / "audit_gates.json").read_text())
        frozen = gates.get("gate3", {}).get("frozen_config_sha256") if isinstance(gates.get("gate3"), dict) else None
        if frozen != sha(art / "frozen_config.json"):
            raise SystemExit("frozen_config.json is not the one signed at Gate 3")
    ctl = pickle.load(open(art / "controller.pkl", "rb"))
    actions = ctl["actions"]
    rows, problems, files = load(a.runs)
    ridx = [i for i, r in enumerate(rows) if r["routed"]]
    X = np.array([rows[i]["x"] for i in ridx])
    pred = predict(ctl["models"], X)
    n = len(rows)
    repos = sorted(set(r["repo"] for r in rows))
    by_repo = {g: np.array([i for i, r in enumerate(rows) if r["repo"] == g]) for g in repos}
    rng = np.random.default_rng(SEED)
    draws_repo = [np.concatenate([by_repo[repos[j]] for j in rng.integers(0, len(repos), len(repos))]) for _ in range(REPS)]
    draws_task = [np.concatenate([rng.choice(by_repo[g], len(by_repo[g])) for g in repos]) for _ in range(REPS)]
    capY = np.array([r["cap"][0] for r in rows])
    capC = np.array([r["cap"][1] for r in rows])
    capT = np.array([r["cap"][2] for r in rows])

    def curve(idx):
        return [(T_C + k, capY[idx, k].mean(), capC[idx, k].mean(), capT[idx, k].mean()) for k in range(capY.shape[1])]

    def ci(fn, draws):
        v = np.array([fn(d) for d in draws], dtype=float)
        bad = np.isnan(v)
        return {"lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5)), "draws_not_identified": int(bad.sum())}

    def fixed(g):
        return value(rows, ridx, [actions.index(g)] * len(ridx), actions) if g in actions else None
    out = {"tasks": n, "routed": len(ridx), "repositories": {g: int(len(v)) for g, v in by_repo.items()}, "problems": problems,
           "files": files, "frozen_config_sha256": frozen, "controller_sha256": cfg["controller_sha256"], "actions": actions,
           "uniform_caps": [{"cap": c, "repair": y, "calls": k, "tokens": t} for c, y, k, t in curve(np.arange(n))],
           "always": {g: dict(zip(("repair", "calls", "tokens"), fixed(g)[:3])) for g in actions},
           "pareto": []}
    for lam in cfg["grid"]:
        picks = choose(pred, lam, actions)
        y, c, t = value(rows, ridx, picks, actions)[:3]
        out["pareto"].append({"lambda": lam, "repair": y, "calls": c, "tokens": t,
                              "share": {g: float(np.mean(picks == i)) for i, g in enumerate(actions)}})
    G3 = fixed("CONT")

    def endpoint(lam):
        picks = choose(pred, lam, actions)
        y, c, t, yv, cv, tv = value(rows, ridx, picks, actions)
        y0 = value(rows, ridx, picks, actions, "y")[3].copy()
        for i, p in zip(ridx, picks):                       # the variant of the specification: a stop scores 0
            if actions[p] == "STOP":
                y0[i] = 0.0
        share = {g: float(np.mean(picks == i)) for i, g in enumerate(actions)}
        # G2: the same numbers of each action, assigned at random (100 permutations)
        r2 = np.random.default_rng(SEED + 1)
        g2 = np.zeros(n)
        g2c = np.zeros(n)
        for _ in range(100):
            v = value(rows, ridx, r2.permutation(picks), actions)
            g2 += v[3] / 100
            g2c += v[4] / 100
        g1, capf = matched_cap(curve(np.arange(n)), c)
        # G2 inside a bootstrap draw: the action proportions are re-matched to the policy's proportions in that draw.
        # With exact proportions assigned at random, a routed task's expected outcome is sum_g share_g * y_g.
        YA = np.array([[r["y"][g] for g in actions] for r in rows], dtype=float)
        CA = np.array([[r["calls"][g] for g in actions] for r in rows], dtype=float)
        pick_of = np.full(n, -1)
        pick_of[np.array(ridx, dtype=int)] = picks
        yC, cC = G3[3], G3[4]

        def g2_draw(d, M=YA, base=None):
            base = yC if base is None else base
            pk = pick_of[d]
            rt = pk >= 0
            if not rt.any():
                return float(base[d].mean())
            sh = np.bincount(pk[rt], minlength=len(actions)) / rt.sum()
            return float(np.where(rt, M[d] @ sh, base[d]).mean())

        def d_g1(d):
            m, _ = matched_cap(curve(d), cv[d].mean())
            return np.nan if m is None else yv[d].mean() - m
        e = {"lambda": lam, "repair": y, "calls": c, "tokens": t, "share": share, "repair_if_stop_scores_zero": float(y0.mean()),
             "G1_uniform_cap": {"matched_cap": capf, "calls_at_largest_cap": float(capC[:, -1].mean()), "policy_spends_more_than_largest_cap": bool(c > capC[:, -1].mean() + 1e-9),
                                "budget_matched": bool(c <= capC[:, -1].mean() + 1e-9), "repair": g1, "delta": None if g1 is None else y - g1,
                                "ci_repo": ci(d_g1, draws_repo), "ci_task_within_repo": ci(d_g1, draws_task)},
             "G2_random_same_proportions": {"repair": float(g2.mean()), "calls": float(g2c.mean()), "delta": y - float(g2.mean()),
                                            "matched_on": "exact action proportions (the specification); calls are an outcome",
                                            "expected_repair": g2_draw(np.arange(n)),
                                            "expected_calls": g2_draw(np.arange(n), CA, cC),
                                            "delta_expected": y - g2_draw(np.arange(n)),
                                            "ci_repo": ci(lambda d: yv[d].mean() - g2_draw(d), draws_repo),
                                            "ci_task_within_repo": ci(lambda d: yv[d].mean() - g2_draw(d), draws_task),
                                            "ci_note": "proportions re-matched to the policy inside every bootstrap draw"},
             "vs_always_continue": {"delta_repair": y - G3[0], "ci_repo": ci(lambda d: (yv[d] - G3[3][d]).mean(), draws_repo),
                                    "ci_task_within_repo": ci(lambda d: (yv[d] - G3[3][d]).mean(), draws_task),
                                    "call_saving": 1 - c / G3[1],
                                    "call_saving_ci_repo": ci(lambda d: 1 - cv[d].mean() / G3[4][d].mean(), draws_repo),
                                    "token_saving": 1 - t / G3[2],
                                    "token_saving_ci_repo": ci(lambda d: 1 - tv[d].mean() / G3[5][d].mean(), draws_repo)}}
        return e
    A, B = endpoint(cfg["lambda_star"]), endpoint(cfg["lambda_cons"])
    out["policy_lambda_star"], out["policy_lambda_cons"] = A, B
    g1, g2 = A["G1_uniform_cap"], A["G2_random_same_proportions"]
    out["endpoint_A"] = {"met": bool(g1["delta"] is not None and g1["delta"] >= 0.02 and g1["ci_repo"]["lo"] > 0
                                     and g2["delta"] >= 0.02 and g2["ci_repo"]["lo"] > 0),
                         "rule": "both deltas >= +2.0 points and both repository-bootstrap lower ends > 0"}
    v = B["vs_always_continue"]
    out["endpoint_B"] = {"met": bool(v["ci_repo"]["lo"] > -0.015 and
                                     ((v["call_saving"] >= 0.20 and v["call_saving_ci_repo"]["lo"] > 0.10) or
                                      (v["token_saving"] >= 0.20 and v["token_saving_ci_repo"]["lo"] > 0.10))),
                         "rule": "repair delta lower end > -1.5 points and call or token saving >= 20% with lower end > 10%"}
    ((art if a.dry else ROOT / "results" / "summary") / "rb_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("tasks", "routed", "repositories", "problems", "always", "policy_lambda_star",
                                          "policy_lambda_cons", "endpoint_A", "endpoint_B")}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("fit", fit), ("eval", evaluate)):
        s = sub.add_parser(name)
        s.add_argument("--runs", nargs="+", required=True, help="directories of record files")
        s.add_argument("--dry", default="", help="rehearsal: read/write this directory instead of artifacts/ (train records only)")
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)
