"""Test repositories for the online-control experiment: combine-strategy tasks from repositories the project has never
used, by the rules of the follow-up pool (scripts/make_c1_pool.py), with that pool's repositories excluded too.

Rules as in make_c1_pool.py; changed values: every repository in a task file of the project is excluded, now including
the 15 of data/c1/confirm.jsonl and the six that failed that pool's probe (data/o1/excluded_rejected.jsonl); TARGET 480
tasks, at least 300 tasks from 6 repositories.  No model call; no agent outcome is consulted.

  python scripts/o1_pool.py stats|probe|final --raw <swesmith dump> --out data/o1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_c1_pool as m  # noqa: E402

m.USED_FILES = m.USED_FILES + ["data/c1/confirm.jsonl", "data/o1/excluded_rejected.jsonl"]
m.TARGET, m.MIN_TOTAL, m.MIN_REPOS = 480, 300, 6

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("stats", m.stats), ("probe", m.probe), ("final", m.final)):
        s = sub.add_parser(name)
        s.add_argument("--raw", required=True)
        s.add_argument("--out", default="data/o1")
        s.add_argument("--workers", type=int, default=14)
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)
    if a.cmd == "final":                    # no repository of the pool appears in any other task file of the project
        import glob
        import json
        mine = {x for l in open(Path(a.out) / "confirm.jsonl") for x in m.names(json.loads(l)["repo_key"])}
        for f in sorted(glob.glob("data/**/*.jsonl", recursive=True)):
            if Path(f).resolve().parent == Path(a.out).resolve():
                continue
            for l in open(f):
                try:
                    t = json.loads(l)
                except json.JSONDecodeError:
                    continue
                key = t.get("repo_key") or t.get("repo") or (t.get("instance_id") or "").rsplit(".", 1)[0]
                if key and m.names(key) & mine and "excluded_rejected" not in f:
                    raise SystemExit(f"repository {key} of {f} is in the new pool")
        print(f"disjoint from every task file under data/: {sorted(mine)}")
