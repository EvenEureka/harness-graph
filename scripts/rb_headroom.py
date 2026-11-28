"""Train-only description: how the three non-stop actions overlap on routed tasks, and the hindsight ceiling."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rb_analysis import load
if any("rb_train" not in d for d in sys.argv[1:]):
    raise SystemExit("train record directories only")
rows, problems, _ = load(sys.argv[1:])
R = [r for r in rows if r["routed"]]
n, m = len(rows), len(R)
pat = {}
for r in R:
    k = "".join(str(int(r["y"][g])) for g in ("CONT", "RESET", "FORK"))
    pat[k] = pat.get(k, 0) + 1
best = sum(max(r["y"][g] for g in ("CONT", "RESET", "FORK")) for r in R)
unrouted = sum(r["y"]["CONT"] for r in rows if not r["routed"])
cheap = [r for r in R if r["y"]["CONT"] == 1]
print(json.dumps({"tasks": n, "routed": m, "pattern_CONT_RESET_FORK": dict(sorted(pat.items())),
  "always_continue": (unrouted + sum(r["y"]["CONT"] for r in R)) / n,
  "hindsight_best_of_three": (unrouted + best) / n,
  "continue_fails_other_succeeds": sum(1 for r in R if r["y"]["CONT"] == 0 and max(r["y"]["RESET"], r["y"]["FORK"]) == 1),
  "continue_fails": sum(1 for r in R if r["y"]["CONT"] == 0),
  "stop_already_solved_at_20": sum(r["y"]["STOP"] for r in R),
  "mean_calls_routed": {g: sum(r["calls"][g] for r in R) / m for g in ("STOP", "CONT", "RESET", "FORK")},
  "mean_tokens_routed": {g: sum(r["tokens"][g] for r in R) / m for g in ("STOP", "CONT", "RESET", "FORK")},
  "problems": problems}, indent=1))
