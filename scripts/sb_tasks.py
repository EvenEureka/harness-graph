"""Study B task sets, frozen before any Study B run.
  data/sb/tasks.jsonl      300 multi-file tasks of data/c1/confirm.jsonl without any hosted-model run in results/raw
  data/sb/rehearsal.jsonl  40 multi-file tasks that do have hosted-model runs (engineering rehearsal only, never analysed)
Quotas: the same number from every repository, lowered to what a repository has (water-filling); seed 20261208."""
import glob
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N, SEED = 300, 20261208
rows = [json.loads(l) for l in open(ROOT / "data/c1/confirm.jsonl")]
multi = [r for r in rows if int(r["gold_files"]) >= 2]
ids = {r["instance_id"] for r in multi}
seen = set()
for f in glob.glob(str(ROOT / "results/raw/*/gpt-6*.jsonl")):
    for line in open(f):
        m = line.find('"task_id": "')
        if m >= 0:
            t = line[m + 12: line.find('"', m + 12)]
            if t in ids:
                seen.add(t)
fresh = [r for r in multi if r["instance_id"] not in seen]
by = defaultdict(list)
for r in fresh:
    by[r["repo_key"]].append(r)
rng = random.Random(SEED)
quota = {k: 0 for k in by}
left = N
while left:                                                  # one more task per repository that still has one, in name order
    progressed = False
    for k in sorted(by):
        if left and quota[k] < len(by[k]):
            quota[k] += 1
            left -= 1
            progressed = True
    if not progressed:
        raise SystemExit("not enough tasks")
picked = []
for k in sorted(by):
    picked += rng.sample(sorted(by[k], key=lambda r: r["instance_id"]), quota[k])
picked.sort(key=lambda r: r["instance_id"])
old = sorted((r for r in multi if r["instance_id"] in seen), key=lambda r: r["instance_id"])
reh = sorted(rng.sample(old, 40), key=lambda r: r["instance_id"])
out = ROOT / "data/sb"
for name, rs in (("tasks.jsonl", picked), ("rehearsal.jsonl", reh)):
    f = out / name
    if f.exists():
        raise SystemExit(f"{f} exists: the task set is frozen")
    f.write_text("".join(json.dumps(r) + "\n" for r in rs))
meta = {"multi_file_tasks": len(multi), "with_hosted_runs": len(seen), "without": len(fresh), "picked": len(picked), "quota": quota,
        "available": {k: len(v) for k, v in sorted(by.items())}, "files_per_task": dict(Counter(int(r["gold_files"]) for r in picked)),
        "tasks_sha256": hashlib.sha256((out / "tasks.jsonl").read_bytes()).hexdigest(), "seed": SEED}
(out / "tasks.meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
print("DONE")
