"""Late-checkpoint diagnostic (train repositories): one decision at call T, CONTINUE versus RESET_WITH_DIGEST, cap B.
Usage: rb_late.py <tc> <record dir> [<record dir> ...]     writes results/summary/rb_late.json"""
import json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
tc, dirs = sys.argv[1], sys.argv[2:]
rows, problems = [], []
for d in dirs:
    for f in sorted(Path(d).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["status"] != "ok":
                problems.append({"task": r.get("task_id"), "status": r["status"], "error": re.sub(r"/tmp/\S+", "<scratch path>", r.get("error", ""))[:200]})
                continue
            b = r["base"]
            row = {"repo": r["task"]["repo_key"], "routed": bool(r["routed"]), "cont": float(b["resolved"]),
                   "cont_calls": b["total"]["model_calls"], "cont_exit": b.get("exit_reason"),
                   "cont_tok": b["total"]["prompt_tokens"] + b["total"]["completion_tokens"]}
            if r["routed"]:
                s, x = b["snaps"][tc], r["reset"]
                row.update(stop=float(s["resolved"]), reset=float(x["resolved"]), reset_calls=x["total"]["model_calls"],
                           reset_exit=x.get("exit_reason"), reset_tok=x["total"]["prompt_tokens"] + x["total"]["completion_tokens"])
            else:
                row.update(stop=row["cont"], reset=row["cont"], reset_calls=row["cont_calls"], reset_exit=None, reset_tok=row["cont_tok"])
            rows.append(row)
n = len(rows)
R = [r for r in rows if r["routed"]]
repos = sorted({r["repo"] for r in rows})
by = {g: np.array([i for i, r in enumerate(rows) if r["repo"] == g]) for g in repos}
rng = np.random.default_rng(0)
draws = [np.concatenate([by[repos[j]] for j in rng.integers(0, len(repos), len(repos))]) for _ in range(5000)]
A = {k: np.array([r[k] for r in rows], dtype=float) for k in ("cont", "reset", "stop", "cont_calls", "reset_calls", "cont_tok", "reset_tok")}
rt = np.array([r["routed"] for r in rows])


def ci(fn):
    v = np.array([fn(d) for d in draws], dtype=float)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def routed_delta(d):
    m = rt[d]
    return (A["reset"][d][m] - A["cont"][d][m]).mean() if m.any() else np.nan


pat = {}
for r in R:
    k = f"{int(r['cont'])}{int(r['reset'])}"
    pat[k] = pat.get(k, 0) + 1
exits = lambda key: {str(k): sum(1 for r in R if r[key] == k) for k in sorted({str(r[key]) for r in R})}
out = {"checkpoint": int(tc), "tasks": n, "routed": len(R), "repositories": len(repos), "problems": problems,
       "all_tasks": {"continue": float(A["cont"].mean()), "reset": float(A["reset"].mean()), "stop_at_checkpoint": float(A["stop"].mean()),
                     "delta_reset_minus_continue": float((A["reset"] - A["cont"]).mean()),
                     "delta_ci": ci(lambda d: (A["reset"][d] - A["cont"][d]).mean()),
                     "continue_calls": float(A["cont_calls"].mean()), "reset_calls": float(A["reset_calls"].mean()),
                     "continue_tokens": float(A["cont_tok"].mean()), "reset_tokens": float(A["reset_tok"].mean())},
       "routed_tasks": {"continue": float(np.mean([r["cont"] for r in R])) if R else None,
                        "reset": float(np.mean([r["reset"] for r in R])) if R else None,
                        "diff_at_checkpoint_already_correct": float(np.mean([r["stop"] for r in R])) if R else None,
                        "delta_reset_minus_continue": float(np.mean([r["reset"] - r["cont"] for r in R])) if R else None,
                        "delta_ci": ci(routed_delta),
                        "pattern_continue_reset": dict(sorted(pat.items())),
                        "continue_calls": float(np.mean([r["cont_calls"] for r in R])) if R else None,
                        "reset_calls": float(np.mean([r["reset_calls"] for r in R])) if R else None,
                        "continue_exit": exits("cont_exit"), "reset_exit": exits("reset_exit")},
       "hindsight_best_of_two": float(np.maximum(A["cont"], A["reset"]).mean())}
(ROOT / "results" / "summary" / "rb_late.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
