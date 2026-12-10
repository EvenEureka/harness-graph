"""Study A follow-up F4 (exploratory): which signal says where the strong model is worth its price?

  python scripts/sa_scorer.py score --bench aw --input transcript   (one gpt-6-luna call per held-out base run)
  python scripts/sa_scorer.py score --bench aw --input task         (the same question without the transcript)
  python scripts/sa_scorer.py curve --bench aw                      -> results/summary/sa_<bench>_scorer.json

Policy family: the small model runs first; the runs with the highest score get one strong-model attempt that replaces
the result.  Every signal is used the same way: runs are ranked by the signal and escalated from the top until the mean
dollars per run reach a budget (the last run in expectation), so no threshold is fitted.  Budget of the headline
comparison = the mean dollars of the router cascade.  A signal that needs a model call pays for it on every run.
Signals: score with the transcript, score from the task text alone, tokens of the first attempt, model calls of the
first attempt, the router's flag (ties in random order), random order (point estimate: mean of 200 orders).  Outcomes are the stored held-out records.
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
from sa_router import BENCH, L, SECOND, T, aw_instructions, client, expected, load, task_text, transcript  # noqa: E402

HEAD = "You supervise {what}. {done}\n\n"
ASK = {"transcript": HEAD + "Below are the task and the transcript of the assistant's finished attempt (long transcripts are cut in the middle). You cannot "
       "see any grader or hidden test.\nEstimate the probability that a grader would REJECT the result of this attempt.\n\nTASK\n{task}\n\n"
       "TRANSCRIPT OF THE ATTEMPT\n{transcript}\n\nReply with at most two sentences of reasons and then a last line that is exactly "
       "`score: N` with N an integer from 0 (surely accepted) to 100 (surely rejected).",
       "task": HEAD + "Below is a task the assistant is about to attempt. You do not see the attempt.\nEstimate the probability that a grader would REJECT "
       "the result of the assistant's attempt.\n\nTASK\n{task}\n\nReply with at most two sentences of reasons and then a last line that is exactly "
       "`score: N` with N an integer from 0 (surely accepted) to 100 (surely rejected)."}


def files(b):
    raw = ROOT / "results/raw"
    lu = load(b, L, files=[raw / f"sa_{b}_base/{L}.jsonl"])
    te = load(b, T, files=[raw / f"sa_{b}_second/{T}.jsonl", raw / f"sa_{b}_follow/{T}.jsonl"])
    return lu, te


async def score(a):
    b, cfg = a.bench, BENCH[a.bench]
    lu, _ = files(b)
    inst = aw_instructions() if b == "aw" else None
    template = ASK[a.input].replace("{what}", cfg["what"]).replace("{done}", cfg["done"])
    psha = hashlib.sha256(template.encode()).hexdigest()[:16]
    out = ROOT / f"results/raw/sa_scorer/{b}_{a.input}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have, spent = set(), 0.0
    if out.exists():
        for r in map(json.loads, open(out)):
            assert r["prompt_sha"] == psha, "another prompt wrote this file"
            have.add((r["task_id"], r["run"]))
            spent += r["cost_usd"]
    todo = [k for k in sorted(expected(b, "fresh", "heldout")) if k not in have]
    print(f"prompt {psha}; {len(todo)} calls to make, ${spent:.3f} spent of ${a.max_usd}", flush=True)
    a.max_usd -= spent
    llm = client(a, L, (0.1, 0.01, 0.5))
    with open(out, "a") as f:
        async def one(t, k):
            if llm.capped:
                return
            rec = lu[(cfg["base"], t, k)]
            prompt = template.replace("{task}", task_text(b, rec, inst))
            if a.input == "transcript":
                prompt = prompt.replace("{transcript}", transcript(b, rec))
            seed = int(hashlib.sha256(f"scorer/{a.input}/{b}/{t}/{k}".encode()).hexdigest()[:7], 16)
            try:
                r = await llm.chat([{"role": "user", "content": prompt}], max_tokens=300, seed=seed)
            except Exception as e:
                print(f"ERROR {t} r{k}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            m = re.findall(r"score:\s*`?(\d{1,3})", r.text.lower())
            f.write(json.dumps({"bench": b, "input": a.input, "task_id": t, "run": k, "score": min(int(m[-1]), 100) if m else None, "parsed": bool(m),
                                "text": r.text[:800], "prompt_sha": psha, "seed": seed, "prompt_tokens": r.prompt_tokens,
                                "completion_tokens": r.completion_tokens, "cost_usd": r.cost_usd}) + "\n")
            f.flush()
        await asyncio.gather(*(one(*x) for x in todo))
    rows = [json.loads(l) for l in open(out)]
    print(f"DONE score {b} {a.input}: {len(rows)} scores, unparsed {sum(not r['parsed'] for r in rows)}, spent ${spent + llm.spent:.3f}"
          + (" (ALLOWANCE REACHED)" if llm.capped else ""))


def auc(s, y):
    """Probability that a positive unit has the higher signal (ties count one half)."""
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return round(float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))), 3)


def policy(order, base, strong, c_fixed, c_strong, budget):
    """Mean success and dollars when runs are escalated in `order` until mean dollars reach `budget` (last run in expectation)."""
    n = len(order)
    room = budget * n - c_fixed.sum()
    if room <= 0:
        return float(base.mean()), float(c_fixed.mean()), 0.0
    cs = np.cumsum(c_strong[order])
    k = int(np.searchsorted(cs, room, side="right"))         # runs escalated in full
    w = np.zeros(n)
    w[order[:k]] = 1.0
    if k < n:
        w[order[k]] = (room - (cs[k - 1] if k else 0.0)) / c_strong[order[k]]
    return float((base + w * (strong - base)).mean()), float((c_fixed + w * c_strong).mean()), float(w.mean())


def curve(a):
    b, cfg = a.bench, BENCH[a.bench]
    lu, te = files(b)
    raw = ROOT / "results/raw"
    dec = {(r["task_id"], r["run"]): r for r in map(json.loads, open(raw / f"sa_router/{b}_heldout.jsonl"))}
    sc = {i: {(r["task_id"], r["run"]): r for r in map(json.loads, open(raw / f"sa_scorer/{b}_{i}.jsonl"))} for i in ("transcript", "task")}
    keys = sorted(expected(b, "fresh", "heldout"))
    miss = [k for k in keys if (cfg["base"], *k) not in lu or (cfg["base"], k[0], k[1] + SECOND) not in te or k not in sc["transcript"] or k not in sc["task"]]
    if miss:
        print(json.dumps({"complete": False, "missing": [len(miss), miss[:8]]}))
        print("DONE incomplete panel: no estimates are produced")
        return
    rng = np.random.default_rng(0)
    first = [lu[(cfg["base"], *k)] for k in keys]
    base = np.array([float(r["resolved"]) for r in first])
    strong = np.array([float(te[(cfg["base"], k[0], k[1] + SECOND)]["resolved"]) for k in keys])
    c_base = np.array([r["cost_usd"] for r in first])
    c_strong = np.array([te[(cfg["base"], k[0], k[1] + SECOND)]["cost_usd"] for k in keys])
    jit = rng.random(len(keys)) * 1e-6                        # ties in one seeded random order
    sval = lambda i: np.array([50.0 if sc[i][k]["score"] is None else sc[i][k]["score"] for k in keys])
    sig = {"score with transcript": (sval("transcript"), np.array([sc["transcript"][k]["cost_usd"] for k in keys])),
           "score from task text alone": (sval("task"), np.array([sc["task"][k]["cost_usd"] for k in keys])),
           "router flag": (np.array([float(dec[k]["decision"] != "KEEP") for k in keys]), np.array([dec[k]["cost_usd"] for k in keys])),
           "tokens of the first attempt": (np.array([float(r["prompt_tokens"] + r["completion_tokens"]) for r in first]), np.zeros(len(keys))),
           "model calls of the first attempt": (np.array([float(r["model_calls"]) for r in first]), np.zeros(len(keys))),
           "random order": (rng.random(len(keys)), np.zeros(len(keys)))}
    tasks = sorted({k[0] for k in keys})
    of = defaultdict(list)
    for j, k in enumerate(keys):
        of[k[0]].append(j)
    if b == "aw":
        grp = defaultdict(list)
        for t in tasks:
            grp[t.split("_")[0]].append(t)
        gk = sorted(grp)
        draw = lambda: [j for g in rng.choice(gk, len(gk)) for t in grp[g] for j in of[t]]
    else:
        st = defaultdict(list)
        for r in first:
            if r["task_id"] not in st[str((r["task"]["stratum"], r["task"]["impossible"]))]:
                st[str((r["task"]["stratum"], r["task"]["impossible"]))].append(r["task_id"])
        draw = lambda: [j for g in sorted(st) for t in rng.choice(st[g], len(st[g])) for j in of[t]]
    flag = sig["router flag"][0]
    budget = float((c_base + sig["router flag"][1] + flag * c_strong).mean())      # the router cascade's dollars per run
    c_all = float(c_strong.mean())

    def run(ix, name, bud):
        s, c_sig = sig[name]
        o = np.argsort(-(s[ix] + jit[ix]), kind="stable")
        return policy(o, base[ix], strong[ix], c_base[ix] + c_sig[ix], c_strong[ix], bud)
    full = np.arange(len(keys))
    draws = [np.array(draw()) for _ in range(a.draws)]
    out = {"bench": b, "exploratory": True, "base_runs": len(keys), "small_only": round(100 * float(base.mean()), 2), "strong_only": round(100 * float(strong.mean()), 2),
           "usd_small_only": round(float(c_base.mean()), 5), "usd_strong_only": round(c_all, 5), "budget_usd_per_run_of_router_cascade": round(budget, 5),
           "unparsed_scores": {i: sum(not r["parsed"] for r in sc[i].values()) for i in sc}, "signals": {}, "contrasts_at_budget": {}, "frontier": {}}
    gain = ((strong == 1) & (base == 0)).astype(int)
    at, point = {}, {}
    for name in sig:
        y, c, w = run(full, name, budget)
        if name == "random order":                            # point estimate: mean over 200 seeded orders, not one order
            r0 = np.random.default_rng(1)
            y = float(np.mean([policy(r0.permutation(len(keys)), base, strong, c_base, c_strong, budget)[0] for _ in range(200)]))
        point[name] = y
        bs = np.array([run(ix, name, float((c_base[ix] + sig["router flag"][1][ix] + flag[ix] * c_strong[ix]).mean()))[0] for ix in draws])
        at[name] = bs
        out["signals"][name] = {"success_at_budget": round(100 * y, 2), "ci95": [round(100 * float(x), 2) for x in np.percentile(bs, [2.5, 97.5])],
                                "share_escalated": round(w, 4),
                                "status": "budget does not cover the signal's cost" if w == 0 else "every run escalated" if w >= 1 else "ok",
                                "signal_usd_per_run": round(float(sig[name][1].mean()), 6),
                                "auc_first_attempt_failed": auc(sig[name][0], (1 - base).astype(int)), "auc_strong_fixes_it": auc(sig[name][0], gain)}
        fr = np.linspace(float((c_base + sig[name][1]).mean()), float((c_base + sig[name][1] + c_strong).mean()), 11)
        out["frontier"][name] = [[round(float(x), 5), round(100 * run(full, name, float(x))[0], 2)] for x in fr]
    for x, y in (("score with transcript", "score from task text alone"), ("score with transcript", "tokens of the first attempt"),
                 ("score with transcript", "router flag"), ("score with transcript", "random order"), ("router flag", "tokens of the first attempt"),
                 ("score from task text alone", "random order"), ("tokens of the first attempt", "random order")):
        d = at[x] - at[y]
        out["contrasts_at_budget"][f"{x} MINUS {y}"] = {"points": round(100 * (point[x] - point[y]), 2),
                                                        "ci95": [round(100 * float(v), 2) for v in np.percentile(d, [2.5, 97.5])]}
    p = ROOT / f"results/summary/sa_{b}_scorer.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "frontier"}, indent=1))
    print("DONE", p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["score", "curve"])
    p.add_argument("--bench", required=True, choices=["aw", "pc"])
    p.add_argument("--input", choices=["transcript", "task"], default="transcript")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="AGRAG_API_KEY")
    p.add_argument("--max-usd", type=float, default=0.4)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()
    asyncio.run(score(a)) if a.cmd == "score" else curve(a)
