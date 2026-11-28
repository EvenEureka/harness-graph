"""Forced mid-run check, replayed on stored records (no model call).

The harness runs the visible tests on the working tree at fixed calls (every ``step`` calls from call 20) and ends
the run when they pass.  The stored record holds the graded diff before every model call from 20 to 53; in this
setting the visible tests are the graded tests, so "the check passes at call k" is the stored grade of that diff.
Compared with the unmodified base run of the same task (paired).  Repository-cluster bootstrap, 5,000 draws."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
dirs, name = sys.argv[2:], sys.argv[1]
rows = []
tok = lambda t: t["prompt_tokens"] + t["completion_tokens"]
for d in dirs:
    for f in sorted(Path(d).glob("*.jsonl")):
        for l in open(f):
            if not l.strip():
                continue
            u = json.loads(l)
            if u["status"] == "base_error":
                continue
            b = u["base"]
            r = {"repo": u["task"]["repo_key"], "y": float(b["resolved"]), "c": float(b["total"]["model_calls"]), "t": float(tok(b["total"])),
                 "snaps": {int(k): (bool(s["resolved"]), float(tok(s))) for k, s in b["snaps"].items()}}
            rows.append(r)
n = len(rows)
repos = sorted(set(r["repo"] for r in rows))
by = {g: np.array([i for i, r in enumerate(rows) if r["repo"] == g]) for g in repos}
rng = np.random.default_rng(0)
draws = [np.concatenate([by[repos[j]] for j in rng.integers(0, len(repos), len(repos))]) for _ in range(5000)]
Y = np.array([r["y"] for r in rows]); C = np.array([r["c"] for r in rows]); T = np.array([r["t"] for r in rows])
out = {"tasks": n, "repositories": len(repos), "base": {"repair": Y.mean(), "calls": C.mean(), "tokens": T.mean()}, "schedules": {}}
for label, ks in (("once_at_20", [20]), ("every_10_from_20", [20, 30, 40, 50]), ("every_5_from_20", list(range(20, 54, 5))), ("every_call_from_20", list(range(20, 54)))):
    y, c, t, hit = Y.copy(), C.copy(), T.copy(), np.zeros(n)
    for i, r in enumerate(rows):
        for k in ks:
            if k in r["snaps"] and r["snaps"][k][0]:
                y[i], c[i], t[i], hit[i] = 1.0, k, r["snaps"][k][1], 1
                break
    sc = lambda d: 1 - c[d].sum() / C[d].sum()
    st = lambda d: 1 - t[d].sum() / T[d].sum()
    q = lambda fn: [float(np.percentile([fn(d) for d in draws], p)) for p in (2.5, 97.5)]
    out["schedules"][label] = {"runs_ended_by_the_check": int(hit.sum()), "repair": y.mean(), "repair_delta": float((y - Y).mean()),
                               "repair_delta_ci": q(lambda d: (y[d] - Y[d]).mean()), "calls": c.mean(), "call_saving": sc(np.arange(n)),
                               "call_saving_ci": q(sc), "tokens": t.mean(), "token_saving": st(np.arange(n)), "token_saving_ci": q(st),
                               "ended_runs_that_base_left_unrepaired": int(((hit == 1) & (Y == 0)).sum())}
(ROOT / "results" / "summary" / f"rb_forced_check_{name}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
