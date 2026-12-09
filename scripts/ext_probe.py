"""No-API probe for the nine-graph extension: the worker's reopen / restore operations on a real AppWorld world."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_graph.appworld import env as E  # noqa: E402

E.prepare_agent_root()
tid = open(ROOT / "data/aw/smoke4.txt").read().split()[0]
out = []
w = E.World(tid, "hg__probe_ext2")
f = lambda c: w.execute(c)["task_completed"]
out.append(("before", f("x = 1")))
out.append(("# complete_task( in a comment only", f("y = 'complete_task('  # complete_task(")))
out.append(("first completion", f("apis.supervisor.complete_task(answer='first')")))
out.append(("reopen", w.call("reopen")))
out.append(("after reopen, plain block", f("print(apis.supervisor.show_profile()['first_name'])")))
out.append(("completion then exception", f("apis.supervisor.complete_task(answer='second')\nraise ValueError('x')")))
out.append(("reopen", w.call("reopen")))
out.append(("restore", w.call("restore")))
out.append(("answer after restore", w.execute("print(apis.supervisor.show_active_task())")["output"][:300]))
w.close()
out.append(("grade", {k: str(v)[:120] for k, v in E.grade(tid, "hg__probe_ext2").items()}))
print(json.dumps(out, indent=1))
