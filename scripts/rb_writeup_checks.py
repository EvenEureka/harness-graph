"""Read-outs of stored mid-run records that the report quotes; no model call.  Writes results/summary/rb_writeup_checks.json.
  hindsight best-of-three on the test set; the python-dotenv units at both checkpoints; run counts;
  a description of the call-40 units that CONTINUE repairs and RESET_WITH_DIGEST does not."""
import json, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"


def load(*dirs):
    out = []
    for d in dirs:
        for f in sorted((RAW / d).glob("*.jsonl")):
            out += [json.loads(l) for l in f.read_text().splitlines()]
    return out


def three(recs):
    ok = [r for r in recs if r["status"] == "ok"]
    rows = []
    for r in ok:
        c = bool(r["base"]["resolved"])
        if r["routed"]:
            rows.append((True, c, bool(r["reset"]["resolved"]), bool(r["fork"]["resolved"])))
        else:
            rows.append((False, c, c, c))
    R = [x for x in rows if x[0]]
    pat = Counter("".join(str(int(v)) for v in x[1:]) for x in R)
    cf = [x for x in R if not x[1]]
    return {"tasks": len(rows), "routed": len(R), "continue": sum(x[1] for x in rows) / len(rows),
            "hindsight_best_of_three": sum(any(x[1:]) for x in rows) / len(rows),
            "routed_continue": sum(x[1] for x in R) / len(R), "routed_hindsight_best_of_three": sum(any(x[1:]) for x in R) / len(R),
            "routed_continue_fails": len(cf), "of_those_reset_or_fork_repairs": sum(x[2] or x[3] for x in cf),
            "of_those_reset_repairs": sum(x[2] for x in cf), "of_those_fork_repairs": sum(x[3] for x in cf),
            "pattern_continue_reset_fork": dict(sorted(pat.items()))}


def dotenv(recs):
    return [{"task": r["task_id"], "status": r["status"], "routed": r.get("routed"), "base_calls": (r.get("base") or {}).get("model_calls"),
             "base_exit": (r.get("base") or {}).get("exit_reason")} for r in recs if "python-dotenv" in r["task_id"]]


def runs(recs, fork=True):
    ok = [r for r in recs if r["status"] == "ok"]
    n = sum(1 for r in ok if r["routed"])
    return {"units": len(recs), "usable": len(ok), "routed": n, "trajectories": len(ok) + n * (3 if fork else 1),
            "model_calls": sum(r["base"]["total"]["model_calls"] if "total" in r["base"] else r["base"]["model_calls"] for r in ok)
            + sum(r[k]["total"]["model_calls"] - 0 for r in ok if r["routed"] for k in (("reset", "fork") if fork else ("reset",)) if "total" in r[k])}


READ = re.compile(r"^\s*(cd \S+ && )?(cat|grep|rg|ls|find|head|tail|sed -n|git (diff|status|log|show)|wc|nl)\b")
TEST = re.compile(r"pytest|unittest|tox|python -m pytest")


def files(diff):
    return sorted(set(re.findall(r"^diff --git a/(\S+)", diff or "", re.M)))


def late_detail(recs, tc="40"):
    out = {"continue_only": [], "both": [], "reset_only": [], "neither": []}
    for r in recs:
        if r["status"] != "ok" or not r["routed"]:
            continue
        b, x = r["base"], r["reset"]
        key = {(1, 1): "both", (1, 0): "continue_only", (0, 1): "reset_only", (0, 0): "neither"}[(int(b["resolved"]), int(x["resolved"]))]
        cmds = [e["content"] for e in x["events"] if e.get("role") == "command"]
        first_test = next((i for i, c in enumerate(cmds) if TEST.search(c)), None)
        first_nonread = next((i for i, c in enumerate(cmds) if not READ.search(c) and not TEST.search(c)), None)
        g, gb, s = x.get("grade") or {}, b.get("grade") or {}, b["snaps"][tc]
        sg = s.get("grade") or {}
        out[key].append({"task": r["task_id"], "reset_exit": x.get("exit_reason"), "reset_calls_after_checkpoint": x["model_calls"],
                         "continue_calls_after_checkpoint": b["total"]["model_calls"] - int(tc), "continue_exit": b.get("exit_reason"),
                         "reset_commands": len(cmds), "reset_read_only_commands": sum(1 for c in cmds if READ.search(c)),
                         "reset_test_commands": sum(1 for c in cmds if TEST.search(c)),
                         "reset_commands_before_first_test": first_test, "reset_commands_before_first_non_read": first_nonread,
                         "f2p_snapshot": [sg.get("f2p_pass"), sg.get("f2p_total")], "f2p_reset_end": [g.get("f2p_pass"), g.get("f2p_total")],
                         "p2p_reset_end": [g.get("p2p_pass"), g.get("p2p_total")], "f2p_continue_end": [gb.get("f2p_pass"), gb.get("f2p_total")],
                         "files_snapshot": files(s.get("diff")), "files_reset_end": files(x.get("diff")), "files_continue_end": files(b.get("diff")),
                         "snapshot_diff_lines": len((s.get("diff") or "").splitlines()), "reset_diff_lines": len((x.get("diff") or "").splitlines()),
                         "continue_diff_lines": len((b.get("diff") or "").splitlines()),
                         "reset_first_messages": [e["content"][:400] for e in x["events"] if e.get("role") == "model"][:3],
                         "reset_last_message": [e["content"][:500] for e in x["events"] if e.get("role") == "model"][-1:]})
    return out


train, test, late = load("rb_train/a", "rb_train/b"), load("rb_test/s0", "rb_test/s1", "rb_test/s2", "rb_test/s3"), load("rb_late/a", "rb_late/b")
det = late_detail(late)
agg = {}
for k, v in det.items():
    if v:
        m = lambda f: sum(f(u) for u in v) / len(v)
        agg[k] = {"n": len(v), "reset_exit": dict(Counter(u["reset_exit"] for u in v)), "mean_reset_calls": m(lambda u: u["reset_calls_after_checkpoint"]),
                  "mean_continue_calls": m(lambda u: u["continue_calls_after_checkpoint"]),
                  "share_read_only_commands": sum(u["reset_read_only_commands"] for u in v) / max(1, sum(u["reset_commands"] for u in v)),
                  "reset_end_edits_same_files_as_continue_end": sum(u["files_reset_end"] == u["files_continue_end"] for u in v),
                  "reset_end_passes_no_more_failing_tests_than_snapshot": sum(1 for u in v if u["f2p_snapshot"][0] is not None and u["f2p_reset_end"][0] is not None and u["f2p_reset_end"][0] <= u["f2p_snapshot"][0]),
                  "reset_end_breaks_passing_tests": sum(1 for u in v if u["p2p_reset_end"][0] is not None and u["p2p_reset_end"][0] < u["p2p_reset_end"][1]),
                  "reset_end_grade_known": sum(1 for u in v if u["f2p_reset_end"][0] is not None), "snapshot_grade_known": sum(1 for u in v if u["f2p_snapshot"][0] is not None)}
out = {"test_three_way": three(test), "train_three_way": three(train), "dotenv": {"train_call20": dotenv(train), "late_call40": dotenv(late)},
       "runs": {"train": runs(train), "test": runs(test), "late": runs(late, fork=False)}, "late_call40_groups": agg, "late_call40_continue_only": det["continue_only"]}
(ROOT / "results" / "summary" / "rb_writeup_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "late_call40_continue_only"}, indent=1))
