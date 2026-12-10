"""Follow-up counts for the system audit (stored runs only)."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = {}
for m in ("gpt-6-luna", "gpt-6.1-terra"):
    R = {}
    for line in open(ROOT / "results/raw/aw_ext" / f"{m}.jsonl"):
        r = json.loads(line)
        if r["status"] == "ok":
            R[(r["graph"], r["task_id"], r["run"])] = r
    rej = lambda r: any(j["verdict"] in ("REJECT", "NOT_COMPLETED") for j in r.get("judge", []))
    d = {}
    g8 = [r for (g, _, _), r in R.items() if g == "aw-g8-judge-restart"]
    def dead(r):                                           # reset happened and nothing ran afterwards
        p = r["path"]
        return r.get("resets", 0) > 0 and p and p[-1] == "reset"
    dd = [r for r in g8 if dead(r)]
    d["restart_runs"] = len(g8)
    d["restart_success"] = sum(r["resolved"] for r in g8) / len(g8)
    d["restart_dead_after_reset"] = len(dd)
    d["restart_dead_paths"] = sorted({" > ".join(r["path"]) for r in dd})[:5]
    d["restart_runs_with_reset"] = sum(r.get("resets", 0) > 0 for r in g8)
    d["restart_success_when_reset_and_continued"] = (lambda v: sum(x["resolved"] for x in v) / max(len(v), 1))([r for r in g8 if r.get("resets", 0) > 0 and not dead(r)])
    d["restart_success_no_reset"] = (lambda v: sum(x["resolved"] for x in v) / max(len(v), 1))([r for r in g8 if r.get("resets", 0) == 0])
    for g in ("aw-g6-judge-retry", "aw-g7-judge-reflect"):
        v = [r for (gg, _, _), r in R.items() if gg == g and rej(r)]
        d[g + "_success_among_rejected"] = sum(r["resolved"] for r in v) / len(v)
        d[g + "_rejected_runs"] = len(v)
    # counterfactual: dead runs succeed at the rate of rejected runs in judge-reflect (same graph up to the reset)
    x = d["aw-g7-judge-reflect_success_among_rejected"]
    d["restart_success_if_dead_runs_had_rate_of_reflect_rejected"] = (sum(r["resolved"] for r in g8) + x * len(dd)) / len(g8)
    d["restart_success_upper_bound_all_dead_succeed"] = (sum(r["resolved"] for r in g8) + len(dd)) / len(g8)
    rv = [r for (g, _, _), r in R.items() if g == "aw-g4-review"]
    d["review_paths_top"] = {}
    import collections
    c = collections.Counter(" > ".join(r["path"]) for r in rv)
    d["review_paths_top"] = dict(c.most_common(4))
    out[m] = d
import glob
for cond in ("confirm_hidden", "confirm_visible"):
    for f in glob.glob(str(ROOT / "results/raw" / cond / "*.jsonl")):
        c = {}
        for line in open(f):
            r = json.loads(line)
            if r["status"] != "ok" or r["graph"] not in ("h04_check_retry", "h05_check_reflect", "h06_check_reset"):
                continue
            k = r["graph"]
            c.setdefault(k, [0, 0, 0])
            c[k][0] += 1
            c[k][1] += r["path"].count("check") > 1 or any(x in r["path"] for x in ("reflect", "reset"))
            c[k][2] += bool(r["resolved"])
        out[f"{cond}/{Path(f).stem}"] = {k: {"runs": v[0], "runs_with_a_send_back": v[1], "repaired": v[2]} for k, v in c.items()}
print(json.dumps(out, indent=1))
print("DONE")
