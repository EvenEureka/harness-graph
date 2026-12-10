"""Central API ledger: reservations plus booked spending must stay at or under the ceiling.

  python scripts/api_ledger.py [--ledger data/aw/api_ledger.json] [--need 120]

The ledger file lists items: {"name", "allowance", "state": "open" | "closed", "files": [output files], "booked": usd for
items without an output file}.  An open item holds its whole allowance; a closed item holds what its files record
(every attempt, smoke and reconciliation).  With --need the exit status says whether that much can still be reserved.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def booked(item: dict) -> float:
    total = float(item.get("booked", 0.0))
    for f in item.get("files", []):
        p = ROOT / f
        for q in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p] if p.exists() else []):      # a folder: every records file in it
            total += sum(float(json.loads(l).get("cost_usd") or 0.0) for l in open(q) if l.strip())
    return total


def main(a):
    led = json.loads(Path(a.ledger).read_text())
    rows, held = [], 0.0
    for it in led["items"]:
        b = booked(it)
        h = it["allowance"] if it["state"] == "open" else b
        if b > it["allowance"] + 1e-6:
            rows.append({"name": it["name"], "problem": "over its allowance", "booked": b, "allowance": it["allowance"]})
        held += h
        rows.append({"name": it["name"], "state": it["state"], "booked": round(b, 4), "allowance": it["allowance"], "held": round(h, 4)})
    free = led["ceiling"] - held
    print(json.dumps({"ceiling": led["ceiling"], "held": round(held, 4), "free": round(free, 4), "items": rows}, indent=1))
    if held > led["ceiling"] + 1e-6:
        sys.exit("reservations plus booked spending exceed the ceiling")
    if a.need is not None and free < a.need:
        sys.exit(f"cannot reserve {a.need}: {free:.2f} free")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", default=str(ROOT / "data" / "aw" / "api_ledger.json"))
    p.add_argument("--need", type=float, default=None)
    main(p.parse_args())
