"""Route B split (AGENTS.md section 2): 200 train tasks from the 15 follow-up repositories, 250 test tasks from the
seven repositories of data/o1 that no experiment of the project has used.  Equal quota per repository, seed 0.
No model call; the test file is written and hashed, nothing in it is run."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def draw(path, n, seed):
    by = defaultdict(list)
    for l in open(ROOT / path):
        if l.strip():
            t = json.loads(l)
            by[t["repo_key"]].append(t)
    repos = sorted(by)
    rng = np.random.default_rng(seed)
    quota = {r: n // len(repos) for r in repos}
    for r in [repos[i] for i in rng.permutation(len(repos))[: n - sum(quota.values())]]:
        quota[r] += 1
    out = []
    for r in repos:
        ts = sorted(by[r], key=lambda t: t["instance_id"])
        out += [ts[i] for i in sorted(rng.choice(len(ts), size=quota[r], replace=False))]
    return out


def main():
    split, files = {}, {}
    for name, src, n in (("train", "data/c1/confirm.jsonl", 200), ("test", "data/o1/confirm.jsonl", 250)):
        tasks = draw(src, n, 0)
        half = [[t for i, t in enumerate(tasks) if i % 2 == k] for k in (0, 1)]
        for k, part in zip("ab", half):                      # two files so that two jobs can run side by side
            p = ROOT / "data" / "rb" / f"{name}_{k}.jsonl"
            p.write_text("".join(json.dumps(t) + "\n" for t in part))
            files[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
        repos = defaultdict(int)
        for t in tasks:
            repos[t["repo_key"]] += 1
        split[name] = {"source": src, "n": len(tasks), "repositories": dict(repos), "tasks": [t["instance_id"] for t in tasks]}
    tr, te = set(split["train"]["repositories"]), set(split["test"]["repositories"])
    used = set()
    for f in sorted((ROOT / "data").rglob("*.jsonl")):
        if "data/o1" in str(f) or "data/rb" in str(f):
            continue
        for l in open(f):
            try:
                t = json.loads(l)
            except json.JSONDecodeError:
                continue
            key = t.get("repo_key") or (t.get("instance_id") or "").rsplit(".", 1)[0]
            if key:
                used.add(key.rsplit(".", 1)[0].lower() if key.count(".") else key.lower())
    norm = lambda r: r.rsplit(".", 1)[0].lower()
    split["checks"] = {"repo_overlap_train_test": sorted(tr & te),
                       "test_repos_in_any_earlier_task_file": sorted(r for r in te if norm(r) in used),
                       "task_overlap": len(set(split["train"]["tasks"]) & set(split["test"]["tasks"]))}
    split["files"] = files
    split["note"] = ("test repositories: built on 2026-11-27 by scripts/o1_pool.py (grader controls only, no model call); "
                     "train repositories: the 15 follow-up repositories, used before with the same base graph")
    out = ROOT / "artifacts" / "split.json"
    out.write_text(json.dumps(split, indent=1))
    gates = {"split_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "gate1": "PENDING", "gate2": "PENDING",
             "gate3": "PENDING", "gate4": "PENDING"}
    (ROOT / "artifacts" / "audit_gates.json").write_text(json.dumps(gates, indent=1))
    print(json.dumps({k: v for k, v in split.items() if k in ("checks", "files")}, indent=1))
    print({n: split[n]["repositories"] for n in ("train", "test")}, gates["split_sha256"])


if __name__ == "__main__":
    main()
