"""Apptainer workspace for one SWE-smith task (no docker, no root).

Layout on node-local disk ($HG_LOCAL/ep/<name>/):
  testbed/  writable copy of the image's /testbed, bound at /testbed (the image stays read-only)
  wd/       --workdir: disk-backed /tmp inside the container, so /tmp survives between commands
Every command is a fresh `apptainer exec` with the same binds; state lives in the files, not in processes.
Isolation: --contain --cleanenv --no-home, no network, 64 MiB tmpfs for stray writes outside /testbed and /tmp.
"""
import fcntl
import getpass
import os
import shlex
import shutil
import subprocess
import time
import uuid

LOCAL = os.environ.get("HG_LOCAL", f"/tmp/harness_graph_{getpass.getuser()}")
SIF_DIR = os.environ.get("HG_SIF_DIR", "")          # optional shared directory with pre-pulled images
TESTBED_PY = "/opt/miniconda3/envs/testbed/bin"
CONTAINER_ENV = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1",
                 "PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp", "XDG_CACHE_HOME": "/tmp/.cache",
                 "PREPEND_PATH": TESTBED_PY, "GIT_PAGER": "cat"}


def sif_name(image):
    return image.replace("/", "_").replace(":", "_") + ".sif"


def ensure_sif(image, log=print):
    """Node-local image path: local cache, else a copy from HG_SIF_DIR, else `apptainer pull docker://`."""
    os.makedirs(os.path.join(LOCAL, "sif"), exist_ok=True)
    dst = os.path.join(LOCAL, "sif", sif_name(image))
    with open(dst + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(dst):
            return dst
        tmp, t0 = dst + f".part{os.getpid()}", time.time()
        shared = os.path.join(SIF_DIR, sif_name(image)) if SIF_DIR else ""
        if shared and os.path.exists(shared):
            shutil.copyfile(shared, tmp)
        else:
            r = subprocess.run(["apptainer", "pull", "--disable-cache", tmp, f"docker://{image}"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"no image for {image}: {r.stderr[-500:]}")
        os.rename(tmp, dst)
        log(f"image {image} ready in {time.time() - t0:.0f}s")
        return dst


def _run(cmd, timeout=None, **kw):
    return subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout, **kw)


def env_args(extra=None):
    out = []
    for k, v in {**CONTAINER_ENV, **(extra or {})}.items():
        out += ["--env", f"{k}={v}"]
    return out


def extract_testbed(sif, dest_parent):
    """Copy the image's /testbed into dest_parent/testbed (host side, writable)."""
    os.makedirs(dest_parent, exist_ok=True)
    r = _run(["apptainer", "--silent", "exec", "--contain", "--cleanenv", "--bind", f"{dest_parent}:/out", sif,
              "cp", "-a", "/testbed", "/out/"], timeout=600)
    if r.returncode != 0 or not os.path.isdir(os.path.join(dest_parent, "testbed")):
        raise RuntimeError(f"extract_testbed failed: {r.stdout[-1000:]}")


def run_script(sif, root, script, io_files, timeout, network=False):
    """One-shot run of a trusted script against root/testbed, with io_files ({name: text}) at /io."""
    io, wd = os.path.join(root, "io"), os.path.join(root, "wd_script")
    os.makedirs(io, exist_ok=True)
    os.makedirs(wd, exist_ok=True)
    for name, text in {**io_files, "run.sh": script}.items():
        with open(os.path.join(io, name), "w") as f:
            f.write(text)
    cmd = ["apptainer", "--silent", "exec", "--contain", "--cleanenv", "--no-home", "--writable-tmpfs", "--workdir", wd]
    if not network:
        cmd += ["--net", "--network", "none"]
    cmd += ["--bind", f"{root}/testbed:/testbed", "--bind", f"{io}:/io:ro", "--pwd", "/testbed", *env_args(), sif,
            "bash", "/io/run.sh"]
    t0 = time.time()
    try:
        r = _run(cmd, timeout=timeout)
        return {"rc": r.returncode, "output": r.stdout, "secs": round(time.time() - t0, 2), "timeout": False}
    except subprocess.TimeoutExpired as e:
        o = e.output.decode("utf-8", "replace") if isinstance(e.output, bytes) else (e.output or "")
        return {"rc": -9, "output": o, "secs": round(time.time() - t0, 2), "timeout": True}


# The agent's view: bug applied, the files holding the failing tests removed (unless the tests are left
# visible) together with their bytecode and backup copies, history squashed to one commit (so `git log` /
# `git diff HEAD~1` cannot reveal the bug or a removed file).
SETUP_SH = """set -euo pipefail
cd /testbed
if [ -s /io/bug.patch ]; then git apply --whitespace=nowarn /io/bug.patch; fi
while IFS= read -r f; do
  [ -n "$f" ] || continue
  d=$(dirname -- "$f"); b=$(basename -- "$f"); s=${b%.py}
  rm -f -- "$f" "$f".* "$f"~ "$d/$s.pyc" "$d/$s.pyo" "$d/__pycache__/$s".*.pyc "$d/__pycache__/$s".*.pyo
done < /io/hide_files.txt
rm -rf .git
git init -q
git add -A
git -c user.name=agent -c user.email=agent@localhost commit -q -m "Initial commit"
git rev-parse HEAD
"""


class Workspace:
    """One task's repository in a container.  ``execute`` runs one shell command and returns its output."""

    def __init__(self, sif, tag="ep", cmd_timeout=180):
        self.sif, self.cmd_timeout = sif, cmd_timeout
        self.name = f"hg_{tag}_{uuid.uuid4().hex[:8]}"
        self.root = os.path.join(LOCAL, "ep", self.name)
        self.init_sha, self.flags = None, []
        self.tests_visible = False
        self.new_files = False                 # the diff also holds the Python files the agent created
        self.exec_s = 0.0

    def setup(self, task, tests_visible=False, bug=True):
        """``tests_visible`` keeps the files with the failing tests; ``bug=False`` gives the healthy repository."""
        from .grading import is_test_path
        source = [f for f in task["f2p_files"] if not is_test_path(f)]
        if source and not tests_visible:      # in-file tests: hiding them would delete the code the task is about
            raise ValueError(f"task {task['instance_id']} keeps its failing tests in source files: {source[:3]}")
        self.tests_visible = tests_visible
        extract_testbed(self.sif, self.root)
        # a split task (E1) shows part of the failing tests: the files of the withheld part are removed like hidden ones
        hide = list(task.get("withheld_files") or []) if tests_visible else task["f2p_files"]
        r = run_script(self.sif, self.root, SETUP_SH, {"bug.patch": task["bug_patch"] if bug else "",
                                                       "hide_files.txt": "\n".join(hide) + "\n"}, timeout=300)
        if r["rc"] != 0:
            raise RuntimeError(f"workspace setup failed rc={r['rc']}: {r['output'][-1500:]}")
        self.init_sha = r["output"].strip().splitlines()[-1]
        shutil.rmtree(os.path.join(self.root, "io"), ignore_errors=True)
        wd = os.path.join(self.root, "wd")
        os.makedirs(wd, exist_ok=True)
        self.flags = ["--contain", "--cleanenv", "--no-home", "--writable-tmpfs", "--net", "--network", "none",
                      "--workdir", wd, "--bind", f"{self.root}/testbed:/testbed"]

    def execute(self, command, timeout=None, cwd="/testbed"):
        t = int(timeout or self.cmd_timeout)
        if "\x00" in command:                           # no process can be started with it; the agent is told so
            return {"output": "bash: the command contains a null byte and was not run", "returncode": 2,
                    "timed_out": False, "secs": 0.0}
        # the in-container `timeout` kills the whole command tree; the outer one is a backstop
        inner = f"timeout -s KILL {t} bash -c {shlex.quote(command)}"
        cmd = ["apptainer", "--silent", "exec", *self.flags, "--pwd", cwd, *env_args(), self.sif, "bash", "-c", inner]
        t0 = time.time()
        try:
            r = _run(cmd, timeout=t + 60)
            rc = 137 if r.returncode in (137, -9) else r.returncode
            out = {"output": r.stdout, "returncode": rc, "timed_out": rc == 137}
        except subprocess.TimeoutExpired as e:
            o = e.output.decode("utf-8", "replace") if isinstance(e.output, bytes) else (e.output or "")
            out = {"output": o, "returncode": -1, "timed_out": True}
        out["secs"] = round(time.time() - t0, 3)
        self.exec_s += out["secs"]
        return out

    def _diff_cmd(self):
        """`git diff` of the working tree against the initial commit.  With ``new_files`` the Python files the agent
        created (not ignored by the repository) are part of it; they are added to a throw-away index, so the
        repository's own index is not touched and `restore` still removes them."""
        base = "git -c core.fileMode=false diff --no-color --no-ext-diff"
        if not getattr(self, "new_files", False):
            return f"{base} {self.init_sha}"
        # the index is built from the initial commit, so what the agent staged or did not stage plays no part
        return (f"idx=/tmp/_hg_index.$$; rm -f $idx; GIT_INDEX_FILE=$idx git read-tree {self.init_sha} && "
                "GIT_INDEX_FILE=$idx git add -u . >/dev/null 2>&1 && "
                "GIT_INDEX_FILE=$idx git add -A -- ':(glob)**/*.py' >/dev/null 2>&1 && "
                f"GIT_INDEX_FILE=$idx {base} --cached {self.init_sha}")

    def _read_diff(self):
        mark = "__HG_DIFF_RC="
        clean = "rm -f /tmp/_hg_index.$$; " if getattr(self, "new_files", False) else ""     # the throw-away index, if one was made
        r = self.execute(f"{self._diff_cmd()} 2>/dev/null; rc=$?; {clean}echo; echo {mark}$rc", timeout=120)
        body, sep, rc = r["output"].rpartition("\n" + mark)
        if not sep or rc.strip() != "0" or r["timed_out"]:
            raise RuntimeError(f"the diff could not be read (rc {rc.strip() or r['returncode']})")
        return body                                    # the newline of the bare `echo` went with the marker

    def diff(self):
        """The agent's change against the initial commit: tracked files, and with ``new_files`` the Python files it
        created.  A failure raises; it is never read as an empty diff."""
        return self._read_diff()

    def peek_diff(self):
        """The same diff, for a look at a run that goes on (nothing is left in the workspace)."""
        return self._read_diff()

    def inventory(self):
        """What the diff holds and what it leaves out: changed tracked files and untracked files that are not ignored."""
        mark = "__HG_INV__"
        r = self.execute(f"git diff --name-only {self.init_sha}; echo {mark}$?; git ls-files --others --exclude-standard; echo {mark}$?",
                         timeout=120)
        parts = r["output"].split(mark)
        if len(parts) != 3 or parts[1][:1] != "0" or parts[2].strip() != "0":
            raise RuntimeError("the file inventory could not be read")
        untracked = [l for l in parts[1][1:].split("\n") if l.strip()]
        return {"changed": [l for l in parts[0].split("\n") if l.strip()], "untracked": untracked,
                "untracked_in_diff": [f for f in untracked if f.endswith(".py")] if getattr(self, "new_files", False) else []}

    def apply_patch(self, patch):
        """Apply a diff to the working tree with `git apply`: all of it or nothing."""
        name = f".hg_patch_{uuid.uuid4().hex[:8]}"
        path = os.path.join(self.root, "testbed", name)
        with open(path, "w") as f:
            f.write(patch if patch.endswith("\n") else patch + "\n")
        try:
            r = self.execute(f"git apply --whitespace=nowarn {name} 2>&1; echo __HG_APPLY_RC=$?", timeout=120)
        finally:
            os.remove(path)
        body, sep, rc = r["output"].rpartition("__HG_APPLY_RC=")
        return {"ok": bool(sep) and rc.strip() == "0", "output": body[-1500:]}

    def restore(self):
        """Put the repository back to the initial commit (scratch files under /tmp are kept).  A failure raises."""
        r = self.execute(f"git checkout -q -f {self.init_sha} -- . && git clean -fdq && git status --porcelain | head -n 5; "
                         "echo __HG_RESTORE_RC=${PIPESTATUS[0]}", timeout=120)
        body, sep, rc = r["output"].rpartition("__HG_RESTORE_RC=")
        if not sep or rc.strip() != "0" or body.strip() or r["timed_out"]:
            raise RuntimeError(f"the repository could not be restored: {r['output'][-300:]}")
        return r

    def save(self, path):
        """Write the whole episode directory (repository and scratch files) to a tar file; returns what `load` needs."""
        # a test can leave files or directories without read permission (python-dotenv's unauthorized-file test)
        subprocess.run(["chmod", "-R", "u+rwX", self.root], capture_output=True, text=True, timeout=600)
        r = subprocess.run(["tar", "-C", self.root, "-cf", path + ".part", "."], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"workspace checkpoint failed rc={r.returncode}: {r.stderr[-500:]}")
        os.replace(path + ".part", path)
        return {"root": self.root, "init_sha": self.init_sha, "tests_visible": self.tests_visible,
                "new_files": getattr(self, "new_files", False), "flags": list(self.flags), "cmd_timeout": self.cmd_timeout}

    @classmethod
    def load(cls, sif, path, meta, tag="ck"):
        """A workspace rebuilt from a `save` file, in a new directory."""
        new = cls(sif, tag=tag, cmd_timeout=meta["cmd_timeout"])
        os.makedirs(new.root)
        r = subprocess.run(["tar", "-C", new.root, "-xf", path], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            shutil.rmtree(new.root, ignore_errors=True)
            raise RuntimeError(f"workspace checkpoint could not be read rc={r.returncode}: {r.stderr[-500:]}")
        new.init_sha, new.tests_visible, new.new_files = meta["init_sha"], meta["tests_visible"], meta["new_files"]
        new.flags = [f.replace(meta["root"], new.root) for f in meta["flags"]]
        return new

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)
