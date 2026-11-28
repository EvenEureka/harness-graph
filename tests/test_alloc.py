"""Run-time adaptive edge, premise test: features at the checkpoint, the policy class, comparators and the reading."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import alloc_premise as A  # noqa: E402

G = A.GRAPH


def _run(task, seed, calls, final, solved50=False, rc_bad=0, checks_before=0, tokens=1000, diff_lines=2, timeout=False, model="qwen3.8-27b"):
    """A stored run of ``calls`` model responses; with more than 50 it is a boundary run."""
    events, logs, done = [{"node": "solve", "role": "harness", "content": "go"}], [], 0
    cuts = [10 * (i + 1) for i in range(checks_before)] + [calls]
    for j, end in enumerate(cuts):
        for k in range(done, end):
            events += [{"node": "solve", "role": "model", "content": "m"}, {"node": "solve", "role": "command", "content": "c"},
                       {"node": "solve", "role": "observation", "content": "o", "rc": 1 if 50 - rc_bad <= k < 50 else 0}]
        logs.append({"node": "solve", "type": "agent", "visit": j + 1, "model_calls": end - done, "outcome": "done"})
        done = end
        last = j == len(cuts) - 1
        logs.append({"node": "check", "type": "check", "visit": j + 1, "model_calls": 0, "outcome": "pass" if last else "fail"})
        if not last:
            events.append({"node": "check", "role": "harness", "content": "An automatic check of your work failed."})
    boundary = calls > 50
    snap = {"at": 50, "model_calls": 50 if boundary else calls, "terminal": not boundary, "prompt_tokens": tokens, "completion_tokens": 0,
            "diff": "--- a/x\n+++ b/x\n" + "+l\n" * diff_lines, "resolved": solved50 if boundary else final, "grade": {"timeout": timeout}}
    return {"episode_id": f"{task}/s{seed}", "task_id": task, "seed": seed, "graph": G, "model": model, "tests": "visible", "status": "ok",
            "budget": {"model_calls": 100, "wall_s": 3600, "snapshot_at": 50}, "events": events, "node_logs": logs, "model_calls": calls,
            "resolved": final, "snapshot": snap}


def test_features_use_only_what_precedes_response_51():
    r = _run("t", 2, 80, True, rc_bad=3, checks_before=2, tokens=1234, diff_lines=5)
    assert A.features(r) == [1234.0, 5.0, 3.0, 2.0]
    late = _run("t", 2, 80, True)                              # its only check comes after call 80
    assert A.features(late)[3] == 0.0
    late["events"].insert(5, {"node": "check", "role": "harness", "content": "failed"})        # a check message the node log does not explain
    with pytest.raises(ValueError, match="check messages"):
        A.features(late)


def _rows(spec):
    return [{"task": f"t{i}", "seed": 2, "repo": f"r{i % 5}", "x": [x, 0.0, 0.0, 0.0], "solved_at_checkpoint": False, "final": float(f),
             "cost": float(c), "final_calls": 50 + c} for i, (x, f, c) in enumerate(spec)]


def test_the_stump_takes_the_separating_feature_within_half_the_calls_and_a_cap_bound_keeps_unknown_runs_unknown():
    rows = _rows([(1, 1, 10)] * 20 + [(9, 0, 50)] * 20)        # low feature: cheap recoveries; high: expensive failures
    d = A.Data(rows)
    sel = A.fit_selector(d)
    assert sel["kind"] == "stump" and sel["feature"] == A.FEATURES[0] and sel["continue_when"] == "at_or_below" and sel["gain"] == 20
    assert sel["calls"] == 200 <= 0.5 * d.cost.sum()
    lo, hi, calls = A.cap_values(d, 60)                        # the 20 cheap runs have ended; the others are still going: unknown
    assert (lo, hi, calls) == (20.0, 40.0, 400.0)
    comp = A.fit_comparator(d)
    assert comp["kind"] == "cap" and comp["cap"] == 60 and comp["lo"] == 20
    assert A.apply_selector(sel, d) == (20.0, 200.0) and A.apply_comparator(comp, d) == (20.0, 40.0, 400.0)
    none = A.fit_selector(A.Data(_rows([(1, 0, 10)] * 30)))    # nothing recovers: stopping everyone is the best policy
    assert none["kind"] == "stop"


def test_a_leaf_needs_ten_tasks_and_random_continuation_is_the_fallback():
    rows = _rows([(1, 1, 10)] * 5 + [(9, 1, 10)] * 25)         # the low leaf has five tasks: no stump on this feature
    sel = A.fit_selector(A.Data(rows))
    assert sel["kind"] == "random" and sel["gain"] == 15.0


def test_unknown_checkpoint_grades_are_tried_both_ways():
    rows = _rows([(1, 1, 10)] * 3)
    rows[0]["solved_at_checkpoint"] = None
    rows.append({**rows[0]})                                   # the same run drawn twice gets one assignment, not two
    assert sorted(len(s) for s in A.scenarios(rows)) == [2, 4]


def test_the_read_out_end_to_end_and_its_three_readings(tmp_path):
    tasks = [{"instance_id": f"t{i}", "repo_key": f"r{i % 10}"} for i in range(120)]
    runs = []
    for i in range(120):
        for s in (2, 3):
            if i < 40:                                         # boundary, unsolved, recover cheaply: few bad returns
                runs.append(_run(f"t{i}", s, 60, True, rc_bad=0))
            elif i < 80:                                       # boundary, unsolved, never recover: many bad returns, run to the cap
                runs.append(_run(f"t{i}", s, 100, False, rc_bad=8))
            elif i < 90:                                       # boundary, already solved at the checkpoint
                runs.append(_run(f"t{i}", s, 70, True, solved50=True))
            else:
                runs.append(_run(f"t{i}", s, 20, True))
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    go = lambda *extra: subprocess.run([sys.executable, str(ROOT / "scripts/alloc_premise.py"), "--runs", str(tmp_path / "runs.jsonl"),
                                        "--tasks", str(tmp_path / "tasks.jsonl"), "--out", str(tmp_path / "out.json"), *extra],
                                       check=True, capture_output=True)
    go()
    out = json.loads((tmp_path / "out.json").read_text())
    d = out["description"]
    assert out["verdict"] == "complete" and d["boundary_runs"] == 180 and d["solved_at_checkpoint"] == 20 and d["recovered_when_continued"] == 80
    # a uniform cap of 60 also recovers every cheap run, so the selector has no advantage to show over it
    assert d["uniform_caps"]["60"]["repairs_known"] == 80 and out["reading"] != "GO"
    assert out["selector_minus_comparator"]["hi"] <= 80 / 240 + 1e-9
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs[:-1]))
    go()
    assert json.loads((tmp_path / "out.json").read_text())["verdict"] == "incomplete"


def test_reading_rules():
    assert A.reading({"lo": 0.03, "selector_calls": 10, "comparator_calls": 12}, {"lo_5th_percentile_of_lower_bounds": 0.01, "hi_95th_percentile_of_upper_bounds": 0.06}) == "GO"
    assert A.reading({"lo": 0.03, "selector_calls": 13, "comparator_calls": 12}, {"lo_5th_percentile_of_lower_bounds": 0.01, "hi_95th_percentile_of_upper_bounds": 0.06}).startswith("UNDERPOWERED")
    assert A.reading({"lo": -0.01, "selector_calls": 1, "comparator_calls": 2}, {"lo_5th_percentile_of_lower_bounds": -0.03, "hi_95th_percentile_of_upper_bounds": 0.015}) == "NO-GO"
    assert A.reading({"lo": 0.0, "selector_calls": 1, "comparator_calls": 2}, {"lo_5th_percentile_of_lower_bounds": -0.02, "hi_95th_percentile_of_upper_bounds": 0.04}).startswith("UNDERPOWERED")
