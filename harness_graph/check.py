"""The ``check`` gate: what a harness can verify about the working tree without the hidden tests.

Four tests, cheapest first; the first that fails produces the feedback shown to the agent:
  1. the diff is not empty;
  2. every changed Python file compiles;
  3. the agent's own reproduction script (/tmp/repro.py), if it wrote one, exits with status 0;
  4. the visible test suite finishes and has no failure outside a baseline (a suite that does not finish is a
     failed check; if no baseline could be measured the suite is skipped and the reason says so).  With hidden failing tests the baseline is
     what failed before the agent started, so the test only catches regressions.  With visible tests
     (``ws.tests_visible``) the baseline is what fails on the healthy repository, so tests the bug broke
     count until they pass; the agent's edits to test files and test-runner configuration are reverted first.
"""
from __future__ import annotations

import asyncio
import re
import shlex

SUITE_OUT, RC_MARK = "/tmp/_hg_suite.out", "__HG_PYTEST_RC="
# The whole log goes to a file; the reply holds every failure row of it, its last lines (the summary) and pytest's own
# exit status.  Nothing is cut by a pipe, and the status is the one pytest returned, not that of a later command.
TEST_CMD = (f"python -m pytest -q --disable-warnings --color=no --tb=no -p no:cacheprovider -rfE > {SUITE_OUT} 2>&1; rc=$?; "
            f"grep -aE '^(FAILED|ERROR) ' {SUITE_OUT}; echo __HG_TAIL; tail -n 15 {SUITE_OUT}; echo; echo {RC_MARK}$rc")
_COUNT = re.compile(r"\b(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b")
_TIMED = re.compile(r"\bin \d+(\.\d+)?s\b")
_ROW = re.compile(r"^(FAILED|ERROR) (.+)$", re.M)
_COLLECTION = re.compile(r"Interrupted: \d+ errors? during collection")


def row_id(rest: str) -> str:
    """The test id of a `-rfE` row: the text before ` - message`.  An id with parameters ends at its closing bracket,
    so `test_a[a - b] - assert ...` keeps `test_a[a - b]`."""
    cut = rest.find(" - ")
    if cut < 0:
        return rest.strip()
    opened = rest.find("[")
    if 0 <= opened < cut:
        m = re.search(r"\](?= - |$)", rest[opened:])
        if m:
            return rest[: opened + m.end()].strip()
    return rest[:cut].strip()
REPRO = "/tmp/repro.py"


def parse_suite(output: str) -> tuple[set[str] | None, str]:
    """(ids of failing tests, '') for a ``TEST_CMD`` reply of a suite that ran to its end, else (None, why not).

    Pytest's exit status decides: 0 (all passed) and 1 (some failed) are finished runs; 2 is accepted only as a
    collection error that pytest listed row by row.  The summary line has to be there and its failed and error counts
    have to equal the number of rows, so a log whose rows and summary disagree is never read as a result."""
    body, sep, rc_text = output.rpartition(RC_MARK)
    if not sep or not rc_text.strip().lstrip("-").isdigit():
        return None, "no exit status"
    rc = int(rc_text.strip())
    rows_text, sep, tail = body.partition("__HG_TAIL")
    if not sep:
        return None, "no summary section"
    rows = [row_id(m.group(2)) for m in _ROW.finditer(rows_text)]
    # the summary is the last line of the tail that reads like one (a plugin may print after it)
    summary = next((l for l in reversed(tail.splitlines()) if _COUNT.search(l) and _TIMED.search(l)), "")
    counts = {k.rstrip("s") if k.startswith("error") else k: int(n) for n, k in _COUNT.findall(summary)}
    if not counts:
        return None, f"no summary line (exit status {rc})"
    bad = counts.get("failed", 0) + counts.get("error", 0)
    if rc == 0:
        return (set(), "") if not rows and not bad else (None, "exit status 0 with failure rows")
    if rc == 2 and not _COLLECTION.search(tail):
        return None, "interrupted (exit status 2 without a collection error)"
    if rc in (1, 2):
        if not rows or bad != len(rows):
            return None, f"summary counts {bad} failures, the log lists {len(rows)}"
        return set(rows), ""
    return None, f"pytest exit status {rc}"


def suite_reply(failing=(), passed: int = 3, rc: int | None = None, errors=()) -> str:
    """A ``TEST_CMD`` reply as pytest would give it for these failing tests (for test doubles and examples)."""
    failing, errors = sorted(failing), sorted(errors)
    parts = [f"{len(failing)} failed"] * bool(failing) + [f"{passed} passed"] * bool(passed) + \
            [f"{len(errors)} error" + "s" * (len(errors) > 1)] * bool(errors)
    rows = "".join(f"FAILED {t} - assert\n" for t in failing) + "".join(f"ERROR {t} - boom\n" for t in errors)
    rc = (1 if failing or errors else 0) if rc is None else rc
    note = f"!!! Interrupted: {len(errors)} error{'s' * (len(errors) > 1)} during collection !!!\n" if rc == 2 and errors else ""
    return f"{rows}__HG_TAIL\n{rows}{note}{', '.join(parts)} in 0.10s\n\n{RC_MARK}{rc}\n"


def parse_failures(output: str) -> set[str] | None:
    """Ids of failing tests in a ``TEST_CMD`` reply, or None if the suite did not run to its end."""
    return parse_suite(output)[0]


async def visible_failures(ws, timeout: int = 300) -> set[str] | None:
    out = await asyncio.to_thread(ws.execute, TEST_CMD, timeout)
    return None if out["timed_out"] else parse_failures(out["output"])


async def restore_protected(ws) -> list[str]:
    """The changed files of the submission, after the agent's edits to test files and test-runner configuration have
    been undone (visible tests only): changed ones are checked out from the initial commit, created ones are removed,
    staged or not.  With ``ws.new_files`` the Python files the agent created belong to the changed set, as they do to
    the diff.  The check node does this before it runs; so does its forced-continuation control."""
    ex = lambda cmd, t=120: asyncio.to_thread(ws.execute, cmd, t)
    names = lambda out: [f for f in out["output"].split("\n") if f.strip()]
    changed = names(await ex(f"git diff --name-only {ws.init_sha}"))
    added = set(names(await ex(f"git diff --name-only --diff-filter=A {ws.init_sha}")))        # staged by the agent
    untracked = names(await ex("git ls-files --others --exclude-standard")) if getattr(ws, "new_files", False) else []
    if getattr(ws, "tests_visible", False):
        from .swe.grading import is_hook_path, is_test_path
        protected = lambda f: is_test_path(f) or is_hook_path(f)
        back = [f for f in changed if protected(f) and f not in added]
        gone = [f for f in changed if protected(f) and f in added] + [f for f in untracked if protected(f)]
        quoted = lambda fs: " ".join(map(shlex.quote, fs))
        cmd = []
        if back:
            cmd.append(f"git checkout -q {ws.init_sha} -- {quoted(back)}")
        if gone:
            cmd.append(f"git rm -q -f --cached --ignore-unmatch -- {quoted(gone)}; rm -f -- {quoted(gone)}")
        if cmd:
            r = await ex(" && ".join(cmd) + "; echo __HG_PROTECT=$?")
            left = [f for f in names(await ex(f"git diff --name-only {ws.init_sha}")) if protected(f)]
            if not r["output"].strip().endswith("__HG_PROTECT=0") or left:
                raise RuntimeError(f"test files could not be put back: {left[:5]} {r['output'][-300:]}")
        changed = [f for f in changed if f not in back and f not in gone]
        untracked = [f for f in untracked if f not in gone]
    return changed + [f for f in untracked if f.endswith(".py") and f not in changed]


async def run_check(ws, baseline: set[str] | None, test_timeout: int = 300) -> tuple[bool, str, str]:
    """Returns (passed, feedback for the agent, short reason for the log)."""
    ex = lambda cmd, t=120: asyncio.to_thread(ws.execute, cmd, t)
    changed = await restore_protected(ws)
    if not changed:
        return False, ("No tracked source file has been changed, so nothing would be submitted. "
                       "Edit the source to fix the problem."), "empty_diff"
    py = [f for f in changed if f.endswith(".py")]
    if py:
        r = await ex("for f in " + " ".join(map(shlex.quote, py)) +
                     "; do [ -f \"$f\" ] && python -m py_compile \"$f\" 2>&1; done | tail -n 20")
        if r["output"].strip():
            return False, "A changed file does not compile:\n" + r["output"].strip()[-1500:], "compile_error"
    r = await ex(f"[ -f {REPRO} ] && {{ python {REPRO} > /tmp/_repro.out 2>&1; echo \"RC=$?\"; tail -n 30 /tmp/_repro.out; }}")
    if r["output"].startswith("RC=") and not r["output"].startswith("RC=0"):
        return False, (f"Your reproduction script {REPRO} still fails (the first line is its exit status):\n"
                       + r["output"].strip()[-1500:]), "repro_fails"
    if baseline is None:
        return True, "", "pass_untested"         # no baseline could be measured, so the suite was not consulted
    now = await visible_failures(ws, test_timeout)
    if now is None:                              # the suite finished on the baseline but not on this working tree
        return False, ("The project's test suite did not finish on your working tree (it timed out or stopped "
                       "before printing a summary). Find what makes it hang or crash and fix it."), "tests_did_not_finish"
    if True:
        new = sorted(now - baseline)
        if new:
            ids = " ".join(shlex.quote(t) for t in new[:3])
            detail = await ex(f"python -m pytest -q --disable-warnings --color=no --tb=short -p no:cacheprovider "
                              f"{ids} 2>&1 | tail -n 60", 180)
            what = ("test(s) of the project's suite fail" if getattr(ws, "tests_visible", False)
                    else "test(s) that passed before your change now fail")
            return False, (f"{len(new)} {what}, for example:\n"
                           + "\n".join(new[:8]) + "\n\n" + detail["output"].strip()[-2500:]), f"new_test_failures:{len(new)}"
    return True, "", "pass"
