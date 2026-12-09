"""One AppWorld task world in its own process (run with the AppWorld environment's Python, not the engine's).

Protocol: JSON lines.  First line in: {"root", "task_id", "experiment"}.  Then {"op": "execute", "code"} ->
{"output", "task_completed"}, {"op": "docs", "apis": ["app.api", ...]} -> {"docs": {name: text}},
{"op": "info"} -> task text, supervisor, app and API descriptions, {"op": "close"} -> {"closed": true}.
The process is started without network and without the ground-truth files (see env.py); AppWorld freezes the
clock of the process it runs in, which is one more reason to keep it out of the engine's process.
"""
import json
import os
import sys

proto = os.fdopen(os.dup(1), "w")          # the protocol channel; anything AppWorld prints goes to stderr
os.dup2(2, 1)
sys.stdout = sys.stderr


def send(obj):
    proto.write(json.dumps(obj) + "\n")
    proto.flush()


def main():
    cfg = json.loads(sys.stdin.readline())
    os.environ["APPWORLD_ROOT"] = cfg["root"]
    os.chdir(cfg["root"])
    from appworld import AppWorld
    world = AppWorld(task_id=cfg["task_id"], experiment_name=cfg["experiment"], load_ground_truth=False)
    send({"ready": True})
    saved = None
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg["op"]
        if op == "execute":
            out = world.execute(msg["code"])
            send({"output": out, "task_completed": bool(world.task_completed())})
        elif op == "docs":
            docs = {}
            for name in msg["apis"]:
                app, _, api = name.partition(".")
                docs[name] = world.execute(f"print(apis.api_docs.show_api_doc(app_name={app!r}, api_name={api!r}))")
            send({"docs": docs})
        elif op == "info":
            apps = json.loads(world.execute("print(apis.api_docs.show_app_descriptions())"))
            apis = {a["name"]: json.loads(world.execute(f"print(apis.api_docs.show_api_descriptions(app_name={a['name']!r}))"))
                    for a in apps}
            send({"instruction": world.task.instruction, "supervisor": dict(world.task.supervisor),
                  "datetime": str(world.task.datetime), "apps": apps, "apis": apis})
        elif op == "reopen":
            # a send-back: the task record goes back to "active" so that the world reports the next real completion;
            # the earlier completion is kept and put back by "restore" when the run ends without a new one
            from appworld.apps.supervisor import models
            t = models.Task.all()[0]
            saved = {"status": t.status, "answer": t.answer}
            t.status = None
            t.save()
            send({"reopened": True, "task_completed": bool(world.task_completed())})
        elif op == "restore":
            from appworld.apps.supervisor import models
            t = models.Task.all()[0]
            if t.status is None and saved is not None:
                t.status, t.answer = saved["status"], saved["answer"]
                t.save()
            send({"restored": True, "task_completed": bool(world.task_completed())})
        elif op == "close":
            world.close()
            send({"closed": True})
            return
        else:
            send({"error": f"unknown op {op}"})


if __name__ == "__main__":
    main()
