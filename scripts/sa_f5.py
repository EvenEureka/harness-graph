"""Study A, F5: prospective test of the allocation finding on AppWorld test_normal (protocol frozen in
refine-logs/EXPERIMENT_PLAN.md before any F5 run).

  python scripts/sa_f5.py score --input transcript|task     one gpt-6-luna score call per base run (F4 prompts, unchanged)
  python scripts/sa_f5.py read                              -> results/summary/sa_f5.json

Units: 120 tasks x base runs 30, 31 (small model); strong attempts are runs 40, 41.  Budget = 52% of the panel's mean
strong-only dollars per run.  Primary: transcript-score allocation minus task-only-score allocation at that budget.
"""
import argparse
import asyncio
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sa_router import BENCH, L, T, client, load, transcript  # noqa: E402
from sa_scorer import ASK, auc  # noqa: E402

BASE, STRONG_OFFSET, SHARE = BENCH["aw"]["base"], 10, 0.52
PANELS = {"f5": (30, 31), "f6": (50, 51)}                    # base run indices; strong attempts are +10
TAG, RUNS, RAW = "f5", PANELS["f5"], ROOT / "results/raw/sa_f5"
DEBUG = {"82e2fac", "692c77d", "2a163ab", "6104387", "29caf6f", "afc0fce"}      # scenarios used while building the AppWorld harness


def use(tag):
    global TAG, RUNS, RAW
    TAG, RUNS, RAW = tag, PANELS[tag], ROOT / f"results/raw/sa_{tag}"


def tasks_f6(a):
    """F6 panel: every AppWorld scenario no score call has seen (written once; refuses to overwrite)."""
    import os
    root = Path(os.environ["HG_APPWORLD_FULL"]) / "data"
    ids = lambda s: [l.strip() for l in open(root / "datasets" / f"{s}.txt") if l.strip()]
    f5 = {l.split("_")[0] for l in open(ROOT / "data/sa/f5_tasks.txt")}
    disc = {l.strip().split("_")[0] for l in open(ROOT / "data/sa/aw_discovery.txt") if l.strip()}
    src = {}
    for split in ("test_normal", "test_challenge", "train", "dev"):
        for t in ids(split):
            g = t.split("_")[0]
            if g in DEBUG or (split == "test_normal" and g in f5) or (split == "test_challenge" and g not in disc):
                continue
            src.setdefault(g, [split, []])[1].append(t)
    assert all(len(v[1]) == 3 for v in src.values()), "a scenario without its three tasks"
    out = ROOT / "data/sa/f6_tasks.txt"
    if out.exists():
        raise SystemExit(f"{out} exists: the panel is frozen")
    tasks = [t for g in sorted(src) for t in sorted(src[g][1])]
    out.write_text("\n".join(tasks) + "\n")
    (ROOT / "data/sa/f6_scenarios.json").write_text(json.dumps({g: src[g][0] for g in sorted(src)}, indent=0))
    for name, off in ((L, 0), (T, STRONG_OFFSET)):
        (ROOT / f"data/sa/f6_cells_{'luna' if name == L else 'terra'}.txt").write_text(
            "".join(f"{BASE} {t} {k + off}\n" for t in tasks for k in PANELS["f6"]))
    (ROOT / "data/sa/f6_instructions.json").write_text(json.dumps(
        {t: json.loads((root / "tasks" / t / "specs.json").read_text())["instruction"] for t in tasks}, indent=0))
    from collections import Counter
    print("DONE f6 tasks", len(tasks), "scenarios", len(src), dict(Counter(v[0] for v in src.values())), hashlib.sha256(out.read_bytes()).hexdigest())


def panel():
    tasks = [l.strip() for l in open(ROOT / f"data/sa/{TAG}_tasks.txt") if l.strip()]
    return [(t, k) for t in tasks for k in RUNS]


async def score(a):
    cfg = BENCH["aw"]
    lu = load("aw", L, files=[RAW / f"{L}.jsonl"])
    inst = json.loads((ROOT / f"data/sa/{TAG}_instructions.json").read_text())
    template = ASK[a.input].replace("{what}", cfg["what"]).replace("{done}", cfg["done"])
    psha = hashlib.sha256(template.encode()).hexdigest()[:16]
    out = RAW / f"score_{a.input}.jsonl"
    have, spent = set(), 0.0
    if out.exists():
        for r in map(json.loads, open(out)):
            assert r["prompt_sha"] == psha, "another prompt wrote this file"
            have.add((r["task_id"], r["run"]))
            spent += r["cost_usd"]
    errf = RAW / f"score_{a.input}.errors.jsonl"
    errs = defaultdict(int)
    if errf.exists():
        for r in map(json.loads, open(errf)):
            errs[(r["task_id"], r["run"])] += 1
    todo = [k for k in panel() if k not in have and (BASE, *k) in lu and errs[k] < 2]   # a refused call is made again once
    print(f"prompt {psha}; {len(todo)} calls to make, {len(panel()) - len(have) - len(todo)} base runs not there yet, ${spent:.3f} spent of ${a.max_usd}", flush=True)
    a.max_usd -= spent
    llm = client(a, L, (0.1, 0.01, 0.5))
    with open(out, "a") as f:
        async def one(t, k):
            if llm.capped:
                return
            rec = lu[(BASE, t, k)]
            prompt = template.replace("{task}", inst[t])
            if a.input == "transcript":
                prompt = prompt.replace("{transcript}", transcript("aw", rec))
            seed = int(hashlib.sha256(f"scorer/{a.input}/{TAG}/{t}/{k}".encode()).hexdigest()[:7], 16)
            try:
                r = await llm.chat([{"role": "user", "content": prompt}], max_tokens=300, seed=seed)
            except Exception as e:
                print(f"ERROR {t} r{k}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                with open(errf, "a") as g:
                    g.write(json.dumps({"task_id": t, "run": k, "error": f"{type(e).__name__}: {str(e)[:300]}"}) + "\n")
                return
            m = re.findall(r"score:\s*`?(\d{1,3})", r.text.lower())
            f.write(json.dumps({"bench": "aw", "panel": TAG, "input": a.input, "task_id": t, "run": k, "score": min(int(m[-1]), 100) if m else None,
                                "parsed": bool(m), "text": r.text[:800], "prompt_sha": psha, "seed": seed, "prompt_tokens": r.prompt_tokens,
                                "completion_tokens": r.completion_tokens, "cost_usd": r.cost_usd}) + "\n")
            f.flush()
        await asyncio.gather(*(one(*x) for x in todo))
    rows = [json.loads(l) for l in open(out)]
    print(f"DONE score {TAG} {a.input}: {len(rows)} scores, unparsed {sum(not r['parsed'] for r in rows)}, spent ${spent + llm.spent:.3f}"
          + (" (ALLOWANCE REACHED)" if llm.capped else ""))


def allocate(order, base, strong, c_fixed, c_strong, budget):
    """(success, dollars, share escalated, status) when runs are escalated in `order` until mean dollars reach `budget`."""
    n = len(order)
    room = budget * n - c_fixed.sum()
    if room < 0:
        return float(base.mean()), float(c_fixed.mean()), 0.0, "infeasible: the budget is below the dollars paid before any escalation"
    cs = np.cumsum(c_strong[order])
    if room >= cs[-1]:
        return float(strong.mean()), float((c_fixed + c_strong).mean()), 1.0, "saturated: every run escalated below the budget"
    k = int(np.searchsorted(cs, room, side="right"))
    w = np.zeros(n)
    w[order[:k]] = 1.0
    w[order[k]] = (room - (cs[k - 1] if k else 0.0)) / c_strong[order[k]]
    return float((base + w * (strong - base)).mean()), float((c_fixed + w * c_strong).mean()), float(w.mean()), "ok"


def gather(tag):
    """Records of one panel: keys, first attempts, strong attempts, scores; None with the gaps printed if incomplete."""
    use(tag)
    keys = panel()
    lu, te = load("aw", L, files=[RAW / f"{L}.jsonl"]), load("aw", T, files=[RAW / f"{T}.jsonl"])
    sc = {}
    for i in ("transcript", "task"):
        f = RAW / f"score_{i}.jsonl"
        sc[i] = {(r["task_id"], r["run"]): r for r in map(json.loads, open(f))} if f.exists() else {}
    gaps = {"base run": [k for k in keys if (BASE, *k) not in lu], "strong attempt": [k for k in keys if (BASE, k[0], k[1] + STRONG_OFFSET) not in te],
            "transcript score": [k for k in keys if k not in sc["transcript"]], "task-only score": [k for k in keys if k not in sc["task"]]}
    if any(gaps.values()):
        print(json.dumps({"panel": tag, "complete": False, "gaps": {k: [len(v), v[:6]] for k, v in gaps.items() if v}}, indent=1))
        return None
    src = json.loads((ROOT / "data/sa/f6_scenarios.json").read_text()) if tag == "f6" else {}
    return {"keys": keys, "first": [lu[(BASE, *k)] for k in keys], "second": [te[(BASE, k[0], k[1] + STRONG_OFFSET)] for k in keys],
            "sc": {i: [sc[i][k] for k in keys] for i in sc}, "stratum": [f"{tag}/{src.get(t.split('_')[0], 'test_normal')}" for t, _ in keys],
            "scenario": [f"{tag}/{t.split('_')[0]}" for t, _ in keys], "tie": [f"{tag}-tie/{t}/{k}" for t, k in keys]}


def read(a):
    tags = ["f5", "f6"] if a.cmd == "pooled" else [a.panel]
    parts = [gather(t) for t in tags]
    if any(p_ is None for p_ in parts):
        print("DONE incomplete panel: no estimate is produced")
        return
    cat = lambda f: [x for p_ in parts for x in p_[f]]
    keys, first, second, stratum, scenario = cat("keys"), cat("first"), cat("second"), cat("stratum"), cat("scenario")
    sc = {i: [x for p_ in parts for x in p_["sc"][i]] for i in ("transcript", "task")}
    use(tags[-1])
    base, strong = np.array([float(r["resolved"]) for r in first]), np.array([float(r["resolved"]) for r in second])
    c_base, c_strong = np.array([r["cost_usd"] for r in first]), np.array([r["cost_usd"] for r in second])
    # frozen tie order: SHA-256 of "<panel>-tie/<task>/<run>" (pooled: prefixed with "pool/")
    tie = np.argsort(np.argsort([hashlib.sha256((("pool/" if len(tags) > 1 else "") + x).encode()).hexdigest() for x in cat("tie")]))
    sval = lambda i: np.array([50.0 if r["score"] is None else float(r["score"]) for r in sc[i]])
    zero = np.zeros(len(keys))
    sig = {"transcript score": (sval("transcript"), np.array([r["cost_usd"] for r in sc["transcript"]])),
           "task-only score": (sval("task"), np.array([r["cost_usd"] for r in sc["task"]])),
           "tokens of the first attempt": (np.array([float(r["prompt_tokens"] + r["completion_tokens"]) for r in first]), zero)}

    def one(ix, name):
        """success of a policy on the units ix at the budget of those units"""
        bud = SHARE * c_strong[ix].mean()
        if name == "small only":
            return float(base[ix].mean()), float(c_base[ix].mean()), 0.0, "ok"
        if name == "strong on every run":
            return float(strong[ix].mean()), float(c_strong[ix].mean()), 1.0, "ok"
        if name == "random escalation (expected value)":
            q = float(np.clip((bud - c_base[ix].mean()) / c_strong[ix].mean(), 0, 1))
            status = "ok" if c_base[ix].mean() <= bud else "infeasible: the budget is below the dollars paid before any escalation"
            return float((base[ix] + q * (strong[ix] - base[ix])).mean()), float((c_base[ix] + q * c_strong[ix]).mean()), q, status
        s, c_sig = sig[name]
        o = np.lexsort((tie[ix], -s[ix]))                    # signal descending, ties in the frozen order
        return allocate(o, base[ix], strong[ix], c_base[ix] + c_sig[ix], c_strong[ix], bud)
    names = list(sig) + ["random escalation (expected value)", "small only", "strong on every run"]
    by, strata = defaultdict(list), defaultdict(set)
    for j, g in enumerate(scenario):
        by[g].append(j)
        strata[stratum[j]].add(g)
    scen = sorted(by)
    strata = {k: sorted(v) for k, v in sorted(strata.items())}
    rng = np.random.default_rng(0)
    # scenarios are drawn within study and source split (one stratum for F5), so every draw keeps the panel's mixture;
    # the budget and the allocation are recomputed on the whole draw
    draws = [np.array([j for st in strata.values() for g in rng.choice(st, len(st)) for j in by[g]]) for _ in range(a.draws)]
    full = np.arange(len(keys))
    res = {n: [one(ix, n) for ix in draws] for n in names}
    not_ok = {n: sum(r[3] != "ok" for r in res[n]) for n in names}
    boot = {n: np.array([r[0] for r in res[n]]) for n in names}
    pct = lambda v: [round(100 * float(x), 2) for x in np.percentile(v, [2.5, 97.5])]
    failed, gain = (1 - base).astype(int), ((strong == 1) & (base == 0)).astype(int)
    out = {"study": "Study A F5 + F6 pooled (declared before F6; after one look at F5)" if len(tags) > 1 else f"Study A {TAG.upper()}, prospective",
           "bootstrap_strata": {k: len(v) for k, v in strata.items()}, "tasks": len({t for t, _ in keys}), "scenarios": len(scen), "units": len(keys),
           "budget_rule": f"{SHARE} x mean strong-only dollars per run", "budget_usd_per_run": round(float(SHARE * c_strong.mean()), 5),
           "unparsed_scores": {i: sum(not r["parsed"] for r in sc[i]) for i in sc},
           "bootstrap_draws_infeasible_or_saturated": not_ok, "policies": {}, "contrasts": {}}
    for n in names:
        y, c, w, status = one(full, n)
        out["policies"][n] = {"success": round(100 * y, 2), "ci95": pct(boot[n]), "usd_per_run": round(c, 5), "share_escalated": round(w, 4), "status": status}
        if n in sig:
            out["policies"][n].update(auc_first_attempt_failed=auc(sig[n][0], failed), auc_strong_fixes_it=auc(sig[n][0], gain))
    for x, y, role in (("transcript score", "task-only score", "PRIMARY"), ("transcript score", "tokens of the first attempt", "secondary"),
                       ("transcript score", "random escalation (expected value)", "secondary"), ("transcript score", "small only", "secondary"),
                       ("transcript score", "strong on every run", "reference, no non-inferiority claim"),
                       ("task-only score", "random escalation (expected value)", "secondary")):
        d = boot[x] - boot[y]
        out["contrasts"][f"{x} MINUS {y}"] = {"points": round(100 * (one(full, x)[0] - one(full, y)[0]), 2), "ci95": pct(d), "role": role}
    lo, hi = np.percentile(boot["transcript score"] - boot["task-only score"], [2.5, 97.5])   # unrounded
    if len(tags) > 1:                                       # the pooled read-out is secondary: no confirmatory label
        out["pooled_estimate"] = "secondary pooled estimate; interval " + ("above zero" if lo > 0 else "includes zero" if hi >= 0 else "below zero")
    out["primary_verdict"] = "not applicable: secondary pooled estimate" if len(tags) > 1 else "confirmed: the interval's lower bound is above zero" if lo > 0 else \
        "not confirmed: the interval includes zero" if hi >= 0 else "not confirmed: the interval lies below zero"
    out["first_attempt"] = {"small_success_on_units_strong_solved": round(100 * float(base[strong == 1].mean()), 2), "strong_success_where_small_failed": round(100 * float(strong[base == 0].mean()), 2),
                            "strong_success_where_small_succeeded": round(100 * float(strong[base == 1].mean()), 2)}
    if len(strata) > 1:                                     # descriptive: each stratum as its own panel (own budget and ranking)
        out["by_stratum_as_separate_panels"] = {}
        for sp in strata:
            ix = np.array([j for j in range(len(keys)) if stratum[j] == sp])
            out["by_stratum_as_separate_panels"][sp] = {"units": len(ix), **{n: round(100 * one(ix, n)[0], 2) for n in names}}
    p = ROOT / ("results/summary/sa_f5f6_pooled.json" if len(tags) > 1 else f"results/summary/sa_{TAG}.json")
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("DONE", p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["score", "read", "tasks", "pooled", "freeze"])
    p.add_argument("--panel", choices=sorted(PANELS), default="f5")
    p.add_argument("--input", choices=["transcript", "task"], default="transcript")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="AGRAG_API_KEY")
    p.add_argument("--max-usd", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()
    use(a.panel)
    if a.cmd == "freeze":                                   # hashes of everything the F6 read-out depends on
        fs = ["data/sa/f6_tasks.txt", "data/sa/f6_scenarios.json", "data/sa/f6_instructions.json", "data/sa/f6_cells_luna.txt", "data/sa/f6_cells_terra.txt",
              "data/sa/f5_tasks.txt", "scripts/sa_f5.py", "scripts/sa_scorer.py", "scripts/sa_router.py", "scripts/aw_run.py", f"graphs_sa_aw/{BASE}.yaml"]
        d = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in fs}
        d["settings"] = {"runs": PANELS, "strong_offset": STRONG_OFFSET, "budget_share": SHARE, "draws": a.draws, "score_max_tokens": 300,
                         "score_retries": "a refused score call is made again once", "tie": "sha256('<panel>-tie/<task>/<run>'), pooled: 'pool/' prefix",
                         "bootstrap": "scenarios within study and source split"}
        (ROOT / "data/sa/f6_freeze.json").write_text(json.dumps(d, indent=1))
        print("DONE freeze", hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16])
    else:
        tasks_f6(a) if a.cmd == "tasks" else asyncio.run(score(a)) if a.cmd == "score" else read(a)
