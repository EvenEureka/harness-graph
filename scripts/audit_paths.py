"""System audit read-out: for every hosted panel, what each graph actually executed.
  python scripts/audit_paths.py     writes results/summary/audit_paths.json
Per (panel, model, graph): scored runs, success, exit reasons with their success rates, the most common node paths with
their success rates, mean calls and tokens, and counts of records that look anomalous."""
import collections
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANELS = ["confirm_visible", "confirm_hidden", "aw_challenge", "aw_ext", "pc", "pc_ext"]
out = {}
for p in PANELS:
    for f in sorted(glob.glob(str(ROOT / "results/raw" / p / "*.jsonl"))):
        cells = collections.defaultdict(list)
        status = collections.Counter()
        for line in open(f):
            r = json.loads(line)
            status[r["status"]] += 1
            if r["status"] == "ok":
                cells[r["graph"]].append(r)
        model = Path(f).stem
        for g, rs in sorted(cells.items()):
            n = len(rs)
            ex = collections.defaultdict(list)
            pa = collections.defaultdict(list)
            for r in rs:
                ex[r.get("exit_reason") or "?"].append(bool(r["resolved"]))
                sig = []
                for x in r.get("path") or []:                      # collapse repeats: a,a,a -> a*3
                    if sig and sig[-1][0] == x:
                        sig[-1][1] += 1
                    else:
                        sig.append([x, 1])
                pa[" > ".join(x if k == 1 else f"{x}*{k}" for x, k in sig)].append(bool(r["resolved"]))
            tok = [r["prompt_tokens"] + r["completion_tokens"] for r in rs]
            d = {"scored": n, "success": sum(bool(r["resolved"]) for r in rs) / n,
                 "calls_mean": sum(r["model_calls"] for r in rs) / n, "calls_max": max(r["model_calls"] for r in rs),
                 "tokens_mean": sum(tok) / n, "tokens_max": max(tok),
                 "exit": {k: {"share": len(v) / n, "success": sum(v) / len(v)} for k, v in sorted(ex.items(), key=lambda kv: -len(kv[1]))},
                 "paths": {k: {"share": len(v) / n, "success": sum(v) / len(v)} for k, v in sorted(pa.items(), key=lambda kv: -len(kv[1]))[:6]},
                 "distinct_paths": len(pa),
                 "anomalies": {"zero_calls": sum(r["model_calls"] == 0 for r in rs),
                               "one_call": sum(r["model_calls"] == 1 for r in rs),
                               "empty_path": sum(not r.get("path") for r in rs),
                               "error_field_set": sum(bool(r.get("error")) for r in rs)}}
            if "task_completed" in rs[0]:
                d["anomalies"]["resolved_but_not_completed"] = sum(bool(r["resolved"]) and not r["task_completed"] for r in rs)
                d["anomalies"]["completed_share"] = sum(bool(r["task_completed"]) for r in rs) / n
            if "agent_done" in rs[0]:
                d["anomalies"]["resolved_but_agent_not_done"] = sum(bool(r["resolved"]) and not r["agent_done"] for r in rs)
                d["anomalies"]["empty_diff"] = sum(not (r.get("diff") or "").strip() for r in rs)
                d["anomalies"]["empty_diff_resolved"] = sum(not (r.get("diff") or "").strip() and bool(r["resolved"]) for r in rs)
            if "declared_impossible" in rs[0]:
                d["anomalies"]["declared_impossible_share"] = sum(bool(r["declared_impossible"]) for r in rs) / n
            out[f"{p}/{model}/{g}"] = d
        out[f"{p}/{model}/_status"] = dict(status)
(ROOT / "results/summary/audit_paths.json").write_text(json.dumps(out, indent=1))
print("DONE", len(out))
