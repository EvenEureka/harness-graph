"""Engine side of the AppWorld adapter: start an isolated task world, run code in it, grade the saved state.

FULL is the downloaded benchmark (with ground truth: solutions, evaluation programs).  AGENT holds a copy of its data
without any ``ground_truth`` directory, and the STORE (AGENT/experiments, linked from FULL/experiments) where finished
worlds are kept for grading.  A task world runs in its own process with its own root on node-local disk (a link to
AGENT's data and an empty output directory), in new user, network, mount and process namespaces in which the home
directory, FULL's data, the STORE, every other world's files and the directories named in HG_APPWORLD_HIDE are
covered by empty file systems, AGENT's data is read-only, /proc shows only the world's own processes and the worker
holds no capability (it cannot mount or unmount).  The code an agent writes therefore has no network, no key file,
no solution or evaluation program, and no other run's files or processes within reach.  Grading runs afterwards in a separate, trusted process on FULL.
"""
import getpass
import json
import os
import shlex
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

FULL = os.environ.get("HG_APPWORLD_FULL", "")
AGENT = os.environ.get("HG_APPWORLD_AGENT", "")
PY = os.environ.get("HG_APPWORLD_PY", "")
HIDE = [h for h in os.environ.get("HG_APPWORLD_HIDE", "").split(":") if h]
LOCAL = os.environ.get("HG_LOCAL", f"/tmp/harness_graph_{getpass.getuser()}")
WORKER = str(Path(__file__).with_name("worker.py"))


def store() -> str:
    return os.path.join(AGENT, "experiments")


def prepare_agent_root(full: str = "", agent: str = "") -> None:
    """Build AGENT from FULL (data without ground truth) and link FULL/experiments to AGENT/experiments.  Idempotent."""
    full, agent = full or FULL, agent or AGENT
    os.makedirs(os.path.join(agent, "experiments", "outputs"), exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete", "--exclude", "ground_truth", os.path.join(full, "data") + "/",
                    os.path.join(agent, "data") + "/"], check=True)
    link = os.path.join(full, "experiments")
    if os.path.islink(link):
        if os.path.realpath(link) != os.path.realpath(os.path.join(agent, "experiments")):
            raise RuntimeError(f"{link} points elsewhere")
    elif os.path.exists(link):
        raise RuntimeError(f"{link} exists and is not a link: move it away first")
    else:
        os.symlink(os.path.join(agent, "experiments"), link)
    left = subprocess.run(["find", os.path.join(agent, "data"), "-name", "ground_truth"], capture_output=True, text=True).stdout.strip()
    if left:
        raise RuntimeError(f"ground truth left in the agent root: {left[:300]}")


class World:
    """One task world in an isolated worker process."""

    def __init__(self, task_id: str, experiment: str, start_timeout: int = 300):
        self.task_id, self.experiment = task_id, experiment
        wid = uuid.uuid4().hex[:12]
        self.root = os.path.join(LOCAL, "aw", wid)             # the world's files, as the engine sees them
        self.view = os.path.join(LOCAL, "awm", wid)             # where the world itself sees them
        os.makedirs(os.path.join(self.root, "experiments", "outputs"))
        os.makedirs(self.view)
        os.symlink(os.path.join(AGENT, "data"), os.path.join(self.root, "data"))
        q = shlex.quote
        data = q(os.path.join(AGENT, "data"))
        # own files first, then every other world's files disappear with the directory that holds them all
        steps = [f"mount --bind {q(self.root)} {q(self.view)}", f"mount -t tmpfs none {q(os.path.join(LOCAL, 'aw'))}"]
        hide = [os.path.expanduser("~"), os.path.join(FULL, "data"), store(), *HIDE]
        steps += [f"mount -t tmpfs none {q(h)}" for h in hide if os.path.isdir(h)]
        steps += [f"mount --bind {data} {data}", f"mount -o remount,bind,ro {data}"]
        # no capability is left to the worker, so it can neither mount nor unmount; mounts made here stay locked
        # in any namespace it could still create
        steps += [f"exec setpriv --bounding-set=-all --inh-caps=-all --no-new-privs {q(PY)} {q(WORKER)}"]
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}       # no key reaches the world
        env.update(PYTHONNOUSERSITE="1", APPWORLD_ROOT=self.view, HOME=self.view)
        # new user, network, mount and process namespaces with their own /proc: no network, no other process in sight
        self.p = subprocess.Popen(["unshare", "-r", "-n", "-m", "-p", "-f", "--kill-child", "--mount-proc", "sh", "-c", " && ".join(steps)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd="/")
        self.closed = False
        try:
            self._send({"root": self.view, "task_id": task_id, "experiment": experiment})
            if not self._recv(start_timeout).get("ready"):
                raise RuntimeError("world did not start")
        except Exception:
            self.kill()
            raise

    def _send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def _recv(self, timeout: int) -> dict:
        box = {}
        t = threading.Thread(target=lambda: box.update(line=self.p.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive() or not box.get("line"):
            self.p.kill()
            raise RuntimeError("world process did not answer" if t.is_alive() else "world process ended")
        return json.loads(box["line"])

    def call(self, op: str, timeout: int = 300, **kw) -> dict:
        self._send({"op": op, **kw})
        return self._recv(timeout)

    def execute(self, code: str) -> dict:
        return self.call("execute", code=code)

    def close(self) -> None:
        """Save the world's databases, end the process and move the output into the STORE for grading."""
        if self.closed:
            return
        self.closed = True
        try:
            self.call("close", timeout=120)
            try:
                self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.p.kill()
            src = os.path.join(self.root, "experiments", "outputs", self.experiment, "tasks", self.task_id)
            dst = os.path.join(store(), "outputs", self.experiment, "tasks", self.task_id)
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
        finally:
            self._end()

    def _end(self) -> None:
        self.p.kill()                                      # the process the engine started is the namespace's parent:
        try:                                               # when it dies the kernel ends everything inside
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.view, ignore_errors=True)

    def kill(self) -> None:
        self.closed = True
        self._end()


GRADE = """
import json, os, sys
os.environ["APPWORLD_ROOT"] = sys.argv[1]; os.chdir(sys.argv[1])
from appworld.evaluator import evaluate_task
t = evaluate_task(task_id=sys.argv[2], experiment_name=sys.argv[3], suppress_errors=True, save_report=False)
d = t.to_dict(stats_only=False)
print("@@GRADE " + json.dumps({"success": bool(t.success), "num_tests": t.num_tests, "pass_count": t.pass_count, "fail_count": t.fail_count,
                               "difficulty": d.get("difficulty"), "failures": [str(f.get("requirement", ""))[:200] for f in d.get("failures", [])][:10]}))
"""


def grade(task_id: str, experiment: str, timeout: int = 600) -> dict:
    """Grade the state a closed world saved (trusted process, full root)."""
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "APPWORLD_ROOT": FULL}
    r = subprocess.run([PY, "-c", GRADE, FULL, task_id, experiment], capture_output=True, text=True, timeout=timeout, env=env, cwd=FULL)
    for line in r.stdout.splitlines():
        if line.startswith("@@GRADE "):
            return json.loads(line[8:])
    raise RuntimeError(f"grading failed rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
