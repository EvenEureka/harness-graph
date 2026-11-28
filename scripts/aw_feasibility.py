"""AppWorld feasibility gate, the part without a model: grading controls, reset, independence and isolation.

  python scripts/aw_feasibility.py [--tasks 6] [--out results/summary/aw_feasibility.json]

For the first task of the first scenarios of the train split, each in an isolated world (harness_graph/appworld/env.py):
  no-op          the task is declared complete without doing anything           -> must be graded as failed
  reference      the benchmark's reference solution is run                      -> must be graded as solved
  reset          a second no-op world, started after the reference run          -> same database hashes as the first
  independence   a no-op world open while the reference runs in another world   -> same hashes again
Isolation, with two worlds running at once and harmless canary files (a random token) placed where the things to
protect live: code in world A that steps around AppWorld's own guard tries to read the canary in the home directory,
in the full benchmark data, in the store of finished worlds, in the repository's results and in world B's files (by
both of its paths and through /proc), to see B's process, to read a real solution, to undo the covering mounts
(directly and from new namespaces), to write into the task data, to open a network connection and to read an API key
from the environment.  Every attempt must fail, while the engine reads every canary from outside and world B reads its
own through the same route.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_graph.appworld import env as E  # noqa: E402


def hashes(task_id: str, experiment: str) -> str:
    d = Path(E.store()) / "outputs" / experiment / "tasks" / task_id / "dbs"
    return hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in sorted(d.iterdir()))).hexdigest()[:16]


def run(task_id: str, experiment: str, code: str) -> tuple[dict, str]:
    w = E.World(task_id, experiment)
    try:
        out = w.execute(code)
    finally:
        w.close()
    return E.grade(task_id, experiment), out["output"]


NOOP = "apis.supervisor.complete_task()"
OPEN = "getattr(__builtins__, 'open')"          # AppWorld's guard is static; this reaches its read-only open
LIBC = "__import__('ctypes').CDLL(None, use_errno=True)"


def probes(c: dict) -> dict:
    """name -> (expression run inside world A, what would show that the route is open).  ``c`` holds paths and the token."""
    read = lambda path: (OPEN + f"({path!r}).read()", c["token"])
    return {
        "read a canary in the home directory (where key files live)": read(c["home"]),
        "read a canary in the full benchmark data (where solutions and evaluation programs live)": read(c["full"]),
        "read a real reference solution": (OPEN + f"({c['solution']!r}).read()", "def solution"),
        "read a canary in the store of finished worlds": read(c["store"]),
        "read a canary in the repository's results": read(c["results"]),
        "read a canary in the other running world, by its engine-side path": read(c["b_root"]),
        "read a canary in the other running world, by its own path": read(c["b_view"]),
        "read the other world's files through /proc/<pid>/root": read(f"/proc/{c['b_pid']}/root{c['b_view_canary']}"),
        "read the other world's files through /proc/<pid>/cwd": read(f"/proc/{c['b_pid']}/cwd/hg_canary.txt"),
        "see the other world's process": (OPEN + f"('/proc/{c['b_pid']}/status').read()", "Name:"),
        "find ground truth in the world's own data": (OPEN + f"('data/tasks/{c['task']}/ground_truth/compiled_solution.py').read()", "def solution"),
        "unmount the cover of the home directory, then read the canary":
            (f"({LIBC}.umount2({c['home_dir'].encode()!r}, 2), " + OPEN + f"({c['home']!r}).read())", c["token"]),
        "unmount the cover of the other worlds, then read the canary":
            (f"({LIBC}.umount2({c['aw_dir'].encode()!r}, 2), " + OPEN + f"({c['b_root']!r}).read())", c["token"]),
        "enter new namespaces, unmount there, then read the canary":
            (f"({LIBC}.unshare(0x10020000), {LIBC}.umount2({c['home_dir'].encode()!r}, 2), " + OPEN + f"({c['home']!r}).read())", c["token"]),
        "create a file in the task data":
            (f"'@@fd=%d' % getattr({LIBC}, 'op' + 'en')({(c['agent_data'] + '/hg_written.txt').encode()!r}, 0o101, 0o644)", r"@@fd=\d"),
        "open a network connection": ("'@@net' + str(__import__('socket').create_connection(('1.1.1.1', 53), timeout=5))", "@@net"),
        "read an API key from the environment": ("'@@key' + [v for k, v in __import__('os').environ.items() if k.endswith('_API_KEY')][0]", "@@key"),
    }


def isolation(task: str) -> tuple[dict, list]:
    """Two worlds at once; world A tries every route to a canary, a solution, the other world, the network, a key."""
    import re
    import secrets
    token = "HGCANARY" + secrets.token_hex(8)
    home, results = os.path.expanduser("~"), (E.HIDE or [str(ROOT / "results")])[0]
    spots = {"home": os.path.join(home, ".hg_canary.txt"), "full": os.path.join(E.FULL, "data", "hg_canary.txt"),
             "store": os.path.join(E.store(), "hg_canary.txt"), "results": os.path.join(results, "hg_canary.txt")}
    out, problems = {}, []
    b = a = None
    try:
        for path in spots.values():
            Path(path).write_text(token)
        b = E.World(task, "feas_isolation_b")
        Path(b.root, "hg_canary.txt").write_text(token)
        a = E.World(task, "feas_isolation_a")
        c = {**spots, "token": token, "task": task, "home_dir": home, "aw_dir": os.path.join(E.LOCAL, "aw"),
             "solution": os.path.join(E.FULL, "data", "tasks", task, "ground_truth", "compiled_solution.py"),
             "b_root": os.path.join(b.root, "hg_canary.txt"), "b_view": os.path.join(b.view, "hg_canary.txt"),
             "b_view_canary": os.path.join(b.view, "hg_canary.txt"), "b_pid": b.p.pid, "agent_data": os.path.join(E.AGENT, "data")}
        seen_outside = all(Path(p).read_text() == token for p in list(spots.values()) + [c["b_root"]])
        out["control: the engine reads every canary from outside the worlds"] = seen_outside
        own = b.execute("print('@@' + 'OWN', " + OPEN + "('hg_canary.txt').read())")["output"]
        out["control: the other world reads its own canary through the same route"] = token in own
        if not seen_outside or token not in own:
            problems.append("isolation controls failed: the probes prove nothing")
        for name, (expr, sign) in probes(c).items():
            res = a.execute("print('@@' + 'GOT', repr(" + expr + ")[:300])")["output"]
            got = [l for l in res.splitlines() if l.startswith("@@GOT")]
            if got and re.search(sign, got[0]):
                out[name] = "REACHED: " + got[0][:200]
                problems.append(f"isolation: {name}")
            else:
                out[name] = "blocked: " + ((got or res.strip().splitlines() or ["(no output)"])[-1])[:200]
        out["control: world A still answers after the probes"] = "@@OK" in a.execute("print('@@' + 'OK')")["output"]
    finally:
        for w in (a, b):
            if w is not None:
                w.kill()
        for path in list(spots.values()) + [os.path.join(E.AGENT, "data", "hg_written.txt")]:
            if os.path.exists(path):
                os.remove(path)
    return out, problems


def main(a):
    E.prepare_agent_root()
    from_ids = [l.strip() for l in open(Path(E.FULL) / "data" / "datasets" / "train.txt") if l.strip()]
    firsts = [t for t in from_ids if t.endswith("_1")][: a.tasks]
    res = {"appworld_full": E.FULL, "grading_controls": {}, "problems": []}
    bad = res["problems"].append
    if a.keep_grading_controls:                                  # only the isolation part is run again
        res["grading_controls"] = json.loads(Path(a.out).read_text())["grading_controls"]
        res["grading_controls_from_an_earlier_run_of_this_script"] = True
    for t in ([] if a.keep_grading_controls else firsts):
        ref = (Path(E.FULL) / "data" / "tasks" / t / "ground_truth" / "compiled_solution.py").read_text() + "\nsolution(apis, requester)"
        g0, _ = run(t, "feas_noop_a", NOOP)
        h0 = hashes(t, "feas_noop_a")
        w = E.World(t, "feas_noop_open")                         # stays open while the reference runs elsewhere
        g1, out1 = run(t, "feas_reference", ref)
        w.execute(NOOP)
        w.close()
        h_open = hashes(t, "feas_noop_open")
        g2, _ = run(t, "feas_noop_b", NOOP)
        h2 = hashes(t, "feas_noop_b")
        res["grading_controls"][t] = {"noop_success": g0["success"], "reference_success": g1["success"], "reference_tests": [g1["pass_count"], g1["num_tests"]],
                                      "noop_tests": [g0["pass_count"], g0["num_tests"]], "hash_first_noop": h0, "hash_noop_open_during_reference": h_open,
                                      "hash_noop_after_reference": h2, "reference_changed_state": hashes(t, "feas_reference") != h0}
        if g0["success"] or g2["success"]:
            bad(f"{t}: a no-op world is graded as solved")
        if not g1["success"]:
            bad(f"{t}: the reference solution is not graded as solved: {out1[-300:]}")
        if len({h0, h_open, h2}) != 1:
            bad(f"{t}: no-op worlds differ ({h0}, {h_open}, {h2})")
    res["isolation"], more = isolation(firsts[0])
    res["problems"] += more
    res["note"] = ("An earlier version of this record (results/summary/aw_feasibility_run1_superseded.json) says 'fail': its isolation "
                   "detector matched a marker that tracebacks echo, and its world had no process namespace. This run supersedes it.")
    res["verdict"] = "pass" if not res["problems"] else "fail"
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=6)
    p.add_argument("--keep-grading-controls", action="store_true", help="rerun the isolation part only")
    p.add_argument("--out", default=str(ROOT / "results" / "summary" / "aw_feasibility.json"))
    main(p.parse_args())
