"""AppWorld premise: the task population, fixed before any premise run.  No model, no outcome.

  python scripts/aw_sample.py [--scenarios 40] [--out data/aw/premise_tasks.txt]

Scenarios (three task variants each) of the train and dev splits, without the debugging scenarios used for the
feasibility gate and the smokes, ordered by sha256("aw-premise-v1|<scenario id>"); the first N whole scenarios.
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get("HG_APPWORLD_FULL", str(Path(__file__).resolve().parents[2] / "_appworld_root"))
DEBUG = ["82e2fac", "692c77d", "2a163ab", "6104387", "29caf6f", "afc0fce"]     # feasibility gate and smoke scenarios


def main(a):
    by = defaultdict(list)
    split_of = {}
    for split in a.splits.split(":"):
        for t in (l.strip() for l in open(Path(FULL) / "data" / "datasets" / f"{split}.txt") if l.strip()):
            by[t.rsplit("_", 1)[0]].append(t)
            split_of[t.rsplit("_", 1)[0]] = split
    whole = {s: sorted(ts) for s, ts in by.items() if len(ts) == 3 and s not in DEBUG}
    order = sorted(whole, key=lambda s: (hashlib.sha256(f"{a.salt}|{s}".encode()).hexdigest(), s))
    chosen = order[: a.scenarios or None]
    tasks = [t for s in chosen for t in whole[s]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(t + "\n" for t in tasks))
    diff = Counter()
    for t in tasks:                                  # difficulty is read for the description only; no agent sees it
        meta = Path(FULL) / "data" / "tasks" / t / "ground_truth" / "metadata.json"
        diff[json.load(open(meta))["difficulty"] if meta.exists() else "unknown"] += 1
    if a.prefix:                                     # the first scenarios of the same order, as their own task file
        n, path = a.prefix.split(":")
        Path(path).write_text("".join(t + "\n" for s in chosen[: int(n)] for t in whole[s]))
    summary = {"splits": a.splits, "salt": a.salt, "scenarios_in_these_splits": len(by), "debugging_scenarios_left_out": DEBUG, "eligible_scenarios": len(whole),
               "chosen_scenarios": len(chosen), "tasks": len(tasks), "by_split": dict(Counter(split_of[s] for s in chosen)),
               "tasks_by_difficulty": {str(k): v for k, v in sorted(diff.items(), key=str)},
               "tasks_file_sha256": hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),
               "sha256_of_concatenated_ids_without_separators": hashlib.sha256("".join(tasks).encode()).hexdigest()[:16]}
    if a.prefix:
        summary["prefix_file"] = {"scenarios": int(n), "tasks": 3 * int(n), "tasks_file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    assert len(set(tasks)) == len(tasks) == 3 * len(chosen)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", type=int, default=40, help="0 = every eligible scenario")
    p.add_argument("--splits", default="train:dev")
    p.add_argument("--salt", default="aw-premise-v1")
    p.add_argument("--prefix", default="", help="N:path, also write the first N scenarios of the order to a second file")
    p.add_argument("--out", default=str(ROOT / "data" / "aw" / "premise_tasks.txt"))
    main(p.parse_args())
