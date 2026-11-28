"""AppWorld cascade, step 1: a cheap judge reads each stored gpt-6-luna run and says whether the task was completed.

Declared 2026-11-28 before any judge output existed.  One model call per stored run of the first configuration
(gpt-6-luna / aw-g0-incremental, Test-Challenge panel, 417 tasks x 3 runs).  The judge sees the task instruction and
the run's own transcript (the agent's messages and the outputs of its code); it never sees a grade, a test or the
ground truth.  Its verdict is the escalation trigger of scripts/aw_cascade.py: escalate unless "COMPLETED".  Nothing
is tuned on the outcomes, so every run is a prospective use of the rule.

  python scripts/aw_judge.py --out-dir results/raw/aw_judge --api-key-env AGRAG_API_KEY --max-usd 4 [--limit 30]
"""
import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_graph.llm import OpenAIChat, Prices, SpendCapReached  # noqa: E402

FIRST = "aw-g0-incremental"
HEAD, TAIL, PIECE = 6000, 20000, 1500
ASK = """You are auditing a finished run of an assistant that acts for a user through app APIs.

Task given by the user:
{instruction}

Transcript of the run (the assistant's messages and the outputs of its code; long parts are cut):
{transcript}

Decide whether the task was fully and correctly completed: every requested change was made with the right values and
on the right items, nothing else was changed, a requested answer was given, the run reached a clear end without an
unresolved error, and no step rests on a guess that the outputs do not support.

Reply with one line of JSON and nothing else:
{{"verdict": "COMPLETED" or "NOT_COMPLETED", "p_completed": <integer 0-100: the probability that the task was fully and correctly completed; low when the verdict is NOT_COMPLETED>}}"""


def transcript(u) -> str:
    parts = []
    for e in u["events"]:
        if e.get("node") == "docs" or e.get("role") in ("command", "harness"):
            continue
        c = e.get("content", "")
        if len(c) > PIECE:
            c = c[:PIECE] + f"\n[... {len(c) - PIECE} characters cut]"
        parts.append(("ASSISTANT" if e["role"] == "model" else "OUTPUT") + ":\n" + c)
    t = "\n\n".join(parts)
    if len(t) > HEAD + TAIL:
        t = t[:HEAD] + f"\n\n[... {len(t) - HEAD - TAIL} characters of the middle cut ...]\n\n" + t[-TAIL:]
    return t + f"\n\n[The run ended: {u['exit_reason']}.]"


def parse(text):
    m = re.search(r"\{[^{}]*\}", text or "")
    try:
        d = json.loads(m.group(0))
        v, c = d["verdict"], int(d["p_completed"])
        if v in ("COMPLETED", "NOT_COMPLETED") and 0 <= c <= 100:
            return v, c
    except Exception:
        pass
    return None, None


async def main(a):
    out = Path(a.out_dir) / f"judge_{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["episode_id"] for l in open(out)} if out.exists() else set()
    spent = sum(json.loads(l)["cost_usd"] for l in open(out)) if out.exists() else 0.0
    runs = [u for u in map(json.loads, open(ROOT / a.panel)) if u["graph"] == FIRST and u["status"] == "ok" and u["episode_id"] not in done]
    runs.sort(key=lambda u: u["episode_id"])
    if a.limit:
        runs = runs[:: max(1, len(runs) // a.limit)][: a.limit]
    llm = OpenAIChat(a.model, a.base_url, api_key=os.environ[a.api_key_env], concurrency=a.workers, temperature=None, top_p=None,
                     reasoning_effort="low", token_headroom=2000, prices=Prices(*a.prices), max_usd=a.max_usd - spent)
    tasks_root = Path(os.environ["HG_APPWORLD_FULL"]) / "data" / "tasks"
    lock = asyncio.Lock()
    n = {"ok": 0, "unparsed": 0, "error": 0}

    async def one(u, f):
        ins = json.loads((tasks_root / u["task_id"] / "specs.json").read_text())["instruction"]
        try:
            c = await llm.chat([{"role": "user", "content": ASK.format(instruction=ins, transcript=transcript(u))}], max_tokens=200)
        except SpendCapReached:
            return
        except Exception as e:
            n["error"] += 1
            print("error", u["episode_id"], repr(e)[:200], flush=True)
            return
        v, conf = parse(c.text)
        n["ok" if v else "unparsed"] += 1
        async with lock:
            f.write(json.dumps({"episode_id": u["episode_id"], "task_id": u["task_id"], "run": u["run"], "verdict": v, "p_completed": conf,
                                "raw": c.text[:300], "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                                "cached_tokens": c.cached_tokens, "cost_usd": c.cost_usd}) + "\n")
            f.flush()
    with open(out, "a") as f:
        await asyncio.gather(*(one(u, f) for u in runs))
    print(f"DONE judged {n} of {len(runs)}; spent ${llm.spent:.4f} (file total ${spent + llm.spent:.4f}); capped={llm.capped}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", default="results/raw/aw_challenge/gpt-6-luna.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", required=True)
    p.add_argument("--prices", type=float, nargs=3, default=[0.1, 0.01, 0.5])
    p.add_argument("--max-usd", type=float, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    asyncio.run(main(p.parse_args()))
