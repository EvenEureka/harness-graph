"""Overview figure of the study (vector): a graph file and what happens to it, then six numbered steps from
benchmarks to the result.  Output: report/figures/fig3_study_overview.{pdf,png}.
  python scripts/make_overview_figure.py [--benchmarks 3]
The six result numbers in step 6 are read from results/summary/*.json."""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "summary"
L = lambda n: json.loads((S / f"{n}.json").read_text())
p = argparse.ArgumentParser()
p.add_argument("--benchmarks", type=int, default=2, choices=(2, 3))
a = p.parse_args()

INK, MUTED = "#16191c", "#5b6470"
LEARN, USE, USE_D = "#e4e8ee", "#f6ead0", "#b98a1e"
TEAL, D_TEAL, SAND, D_SAND, LAV, D_LAV, HI, HI_EDGE, GREY = "#bfe0dc", "#3f9b90", "#f3dcaa", "#c98f1f", "#c9c5ee", "#6f63c4", "#e79a98", "#c4605e", "#c3c8d0"
CODE_K, CODE_V = "#39424e", "#d9661f"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

fig, ax = plt.subplots(figsize=(11.5, 6.75))
ax.set_xlim(0, 115)
ax.set_ylim(0, 67.5)
ax.set_aspect("equal")
ax.axis("off")
T = lambda x, y, s, **k: ax.text(x, y, s, **{"color": INK, "va": "center", "ha": "center", "fontsize": 7, **k})

# ------------------------------------------------------------------------------------------------ top: the graph file
ax.add_patch(FancyBboxPatch((1, 39.5), 54, 27, boxstyle="round,pad=0,rounding_size=0.8", fc="#f1efec", ec="none"))
yaml_lines = [("name", " check-and-retry"), ("entry", " solve"), ("nodes", ""), ("  solve", " {type: agent, max_visits: 3}"), ("  check", " {type: check, max_visits: 3}"),
              ("edges", ""), ("  - ", "[solve, check]"), ("  - ", "[check, END, pass]"), ("  - ", "[check, solve, fail]"),
              ("budget", " {model_calls: 50}")]
notes = {3: "# agent edits code", 4: "# runs the tests", 6: "# solve submitted", 7: "# pass: hand in", 8: "# fail: go back"}
for i, (k, v) in enumerate(yaml_lines):
    y = 64.2 - i * 2.42
    key = k + (":" if not k.strip().startswith("-") else "")
    t = ax.text(3, y, key, family="DejaVu Sans Mono", fontsize=8.2, color=CODE_K, va="center", ha="left", fontweight="bold")
    ax.text(3 + 1.03 * len(key), y, v, family="DejaVu Sans Mono", fontsize=8.2, color=CODE_V, va="center", ha="left")
    if i in notes:
        ax.text(40.0, y, notes[i], family="DejaVu Sans Mono", fontsize=6.0, color=MUTED, va="center", ha="left")
boxes = [("1. Graph file", "Nodes, edges and the outcome that triggers each edge, in one short YAML file."),
         ("2. Nodes run in structure", "Check-and-retry: solve edits the code, check runs the tests, and a failure goes\nback to solve with the test output, at most twice. The conversation is kept."),
         ("3. Score", "SWE-smith: every designated test passes in a clean copy. AppWorld: the final\ndatabase state." + (" PlanCraft: the target item is crafted." if a.benchmarks == 3 else "")),
         ("4. Save", "Outcome, model calls, tokens and the full transcript, one line per run.")]
hs = [5.6, 8.0, 8.0, 5.4]
tops = [66.5, 60.9, 52.9, 44.9]
for (title, body), top, h in zip(boxes, tops, hs):
    ax.add_patch(Rectangle((57, top - h), 57, h, fc="white", ec=INK, lw=0.9))
    ax.text(58.2, top - 1.6, title, fontsize=9.0, fontweight="bold", color=INK, va="center", ha="left")
    ax.text(58.2, top - 3.1, body, fontsize=6.9, color=INK, va="top", ha="left", linespacing=1.3)

# ------------------------------------------------------------------------------------------------ bottom: six steps
CX = [10.5 + 18.8 * i for i in range(6)]
CY, RAD = 19.0, 8.7
for (x0, x1, lab, col) in ((1.5, CX[3] + 8.0, "Choose · data the optimizer may see", INK), (CX[4] - 8.0, 113.5, "Score · unseen tasks and fresh runs", USE_D)):
    xm, half = (x0 + x1) / 2, 0.45 * len(lab)
    ax.plot([x0, x0, xm - half], [34.4, 35.6, 35.6], color=col, lw=1.0)
    ax.plot([xm + half, x1, x1], [35.6, 35.6, 34.4], color=col, lw=1.0)
    T(xm, 35.6, lab, fontsize=7.8, fontweight="bold", color=col)
titles = ["Benchmarks", "Harness graphs", "Three regimes", "Choose, freeze", "Score", "Where are the gains?"]
for i, (cx, title) in enumerate(zip(CX, titles)):
    use = i >= 4
    left = cx - (0.53 * len(title) + 3.0) / 2 + 1.1
    ax.add_patch(Circle((left, 31.2), 1.15, fc=USE_D if use else INK, ec="none"))
    T(left, 31.2, str(i + 1), fontsize=6.2, color="white", fontweight="bold")
    ax.text(left + 1.9, 31.2, title, fontsize=8.2, fontweight="bold", color=INK, va="center", ha="left")
    ax.add_patch(Circle((cx, CY), RAD, fc=USE if use else LEARN, ec="none"))
    if i < 5:
        ax.add_patch(Circle((cx + 9.4, CY), 1.2, fc=USE_D if i == 3 else INK, ec="none", zorder=5))
        T(cx + 9.45, CY, "›", fontsize=9, color="white", fontweight="bold", zorder=6)

# 1 benchmarks
cx = CX[0]
rows = [("SWE-smith", "bug repair"), ("AppWorld", "app APIs")] + ([("PlanCraft", "crafting")] if a.benchmarks == 3 else [])
ys = [CY + 3.4, CY - 0.4, CY - 4.2] if len(rows) == 3 else [CY + 2.2, CY - 2.6]
for (name, kind), y in zip(rows, ys):
    ax.text(cx - 0.4, y + 0.55, name, fontsize=6.6, ha="right", va="center", color=INK, fontweight="bold")
    ax.text(cx - 0.4, y - 0.85, kind, fontsize=5.6, ha="right", va="center", color=MUTED)
    for k, c in enumerate(("#cfe6e2", "#8fc8bf", "#3f9b90")):
        ax.add_patch(Rectangle((cx + 0.5 + 2.15 * k, y - 0.95), 1.85, 1.85, fc=c, ec="none"))
T(cx + 3.6, CY + (6.0 if len(rows) == 3 else 4.9), "easy → hard", fontsize=5.2, color=MUTED)

# 2 graphs
cx = CX[1]


def dot(x, y, c, r=0.55):
    ax.add_patch(Circle((x, y), r, fc=c, ec="none", zorder=4))


def seg(x0, y0, x1, y1, c, ls="-"):
    ax.plot([x0, x1], [y0, y1], color=c, lw=1.2, ls=ls, zorder=3, solid_capstyle="round")


gx = cx - 5.6
gy = [CY + 5.0, CY + 2.5, CY, CY - 2.5, CY - 5.0]
dot(gx + 1.2, gy[0], "#3f7fbf"); ax.text(cx - 1.6, gy[0], "plain loop", fontsize=6.3, va="center", ha="left")
dot(gx, gy[1], HI_EDGE); dot(gx + 2.6, gy[1], HI_EDGE); seg(gx, gy[1] + 0.28, gx + 2.6, gy[1] + 0.28, HI_EDGE); seg(gx, gy[1] - 0.28, gx + 2.6, gy[1] - 0.28, HI_EDGE)
ax.text(cx - 1.6, gy[1], "check-and-retry", fontsize=6.3, va="center", ha="left", fontweight="bold")
dot(gx, gy[2], D_TEAL); dot(gx + 2.6, gy[2], D_TEAL); seg(gx, gy[2], gx + 2.6, gy[2], D_TEAL); ax.text(cx - 1.6, gy[2], "plan, then act", fontsize=6.3, va="center", ha="left")
dot(gx, gy[3], D_SAND); dot(gx + 2.6, gy[3], D_SAND); seg(gx, gy[3], gx + 2.6, gy[3], D_SAND, ls=(0, (1.2, 1.6))); ax.text(cx - 1.6, gy[3], "reset with digest", fontsize=6.3, va="center", ha="left")
dot(gx, gy[4], D_LAV); dot(gx + 2.6, gy[4] + 0.75, D_LAV, 0.45); dot(gx + 2.6, gy[4] - 0.75, D_LAV, 0.45); seg(gx, gy[4], gx + 2.6, gy[4] + 0.75, D_LAV); seg(gx, gy[4], gx + 2.6, gy[4] - 0.75, D_LAV)
ax.text(cx - 1.6, gy[4], "fork-join", fontsize=6.3, va="center", ha="left")

# 3 regimes
cx = CX[2]
ry = [CY + 4.3, CY, CY - 4.3]
for k in range(6):
    dot(cx - 6.2 + 0.95 * (k % 3), ry[0] + 0.55 - 1.1 * (k // 3), HI_EDGE if k == 4 else GREY, 0.36)
ax.text(cx - 2.6, ry[0] + 0.5, "static search", fontsize=6.4, va="center", ha="left", fontweight="bold"); ax.text(cx - 2.6, ry[0] - 0.9, "one graph for all tasks", fontsize=5.4, va="center", ha="left", color=MUTED)
ax.add_patch(Rectangle((cx - 6.4, ry[1] - 0.6), 1.2, 1.2, fc="white", ec=INK, lw=0.7)); T(cx - 5.8, ry[1], "?", fontsize=5.5, fontweight="bold")
for dy, c in ((0.9, GREY), (0, HI_EDGE), (-0.9, GREY)):
    seg(cx - 5.2, ry[1], cx - 3.6, ry[1] + dy, c); dot(cx - 3.5, ry[1] + dy, c, 0.33)
ax.text(cx - 2.6, ry[1] + 0.5, "pre-run routing", fontsize=6.4, va="center", ha="left", fontweight="bold"); ax.text(cx - 2.6, ry[1] - 0.9, "one graph per task", fontsize=5.4, va="center", ha="left", color=MUTED)
seg(cx - 6.4, ry[2], cx - 4.9, ry[2], INK); dot(cx - 4.9, ry[2], USE_D, 0.42)
for dy, c in ((0.9, HI_EDGE), (0, D_SAND), (-0.9, D_LAV)):
    seg(cx - 4.9, ry[2], cx - 3.5, ry[2] + dy, c)
ax.text(cx - 2.6, ry[2] + 0.5, "mid-run switching", fontsize=6.4, va="center", ha="left", fontweight="bold"); ax.text(cx - 2.6, ry[2] - 0.9, "one decision at call 20", fontsize=5.4, va="center", ha="left", color=MUTED)

# 4 choose and freeze
cx = CX[3]
ax.add_patch(FancyBboxPatch((cx - 6.3, CY - 5.3), 12.6, 10.6, boxstyle="round,pad=0,rounding_size=0.5", fc="#f2d98f", ec="none"))
ax.text(cx - 5.6, CY + 3.9, "Chosen on", fontsize=6.8, fontweight="bold", va="center", ha="left")
ax.add_patch(Rectangle((cx + 3.7, CY + 3.1), 1.7, 1.3, fc=INK, ec="none")); ax.add_patch(Circle((cx + 4.55, CY + 4.45), 0.55, fc="none", ec=INK, lw=1.1))
for k, (who, what) in enumerate((("search", "244 tasks"), ("router", "188 tasks"), ("controller", "15 repos"))):
    y = CY + 1.6 - 2.3 * k
    ax.text(cx - 5.6, y, who, fontsize=6.2, va="center", ha="left", color=INK)
    ax.text(cx + 5.6, y, what, fontsize=6.2, va="center", ha="right", color=INK, fontweight="bold")
T(cx, CY - 4.3, "then frozen", fontsize=5.6, color=MUTED)

# 5 score out of sample
cx = CX[4]
ax.add_patch(FancyBboxPatch((cx - 6.3, CY - 5.3), 12.6, 10.6, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec="#d9c48e", lw=0.8))
ax.text(cx - 5.6, CY + 3.9, "Scored on", fontsize=6.8, fontweight="bold", va="center", ha="left")
for k, what in enumerate(("900 fresh tasks", "a fresh run", "7 unseen repos")):
    y = CY + 1.6 - 2.3 * k
    T(cx - 5.2, y, "✓", fontsize=6.6, color=D_TEAL, fontweight="bold")
    ax.text(cx - 4.2, y, what, fontsize=6.2, va="center", ha="left", color=INK)
T(cx, CY - 4.3, "against a fixed baseline", fontsize=5.6, color=MUTED)

# 6 where are the gains
cx = CX[5]
e2, a1, ev, rc = L("e2_decomposition"), L("a1_cap_extension"), L("rb_eval"), L("routing_confirm")
site = L("site_numbers")["numbers"]
vals = [("search", float(site["f_d"].replace("−", "-")), GREY), ("routing", 100 * rc["feature_router - fixed_best"]["mean"], GREY),
        ("switching", 100 * ev["policy_lambda_star"]["vs_always_continue"]["delta_repair"], GREY),
        ("check", 100 * e2["contrasts"]["binary_gate_minus_forced_continuation"]["mean"], HI),
        ("diagnostics", 100 * e2["contrasts"]["full_gate_minus_binary_gate"]["mean"], HI), ("budget", 100 * a1["primary_end_minus_state_after_call_50"]["mean"], HI)]
base, sc, w = CY - 2.2, 0.42, 1.45
ax.plot([cx - 6.4, cx + 6.4], [base, base], color=INK, lw=0.7)
for k, (name, v, c) in enumerate(vals):
    x = cx - 5.6 + 2.05 * k
    ax.add_patch(Rectangle((x, base), w, sc * v, fc=c, ec=HI_EDGE if c == HI else "#8a9099", lw=0.6))
    q = Decimal(str(round(v, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    lab = f"{q:+}".replace("-", "−") if abs(v) >= 0.05 else "0.0"
    T(x + w / 2, base + max(sc * v, 0) + (0.85 if c == HI or k != 1 else 2.0), lab, fontsize=4.7, fontweight="bold")
    ax.text(x + w / 2 + 0.3, base - (1.5 if v < 0 else 0.6), name, fontsize=4.7, rotation=52, ha="right", va="top", rotation_mode="anchor", color=INK)
T(cx - 3.2, CY + 2.2, "graph choice", fontsize=5.2, color=MUTED)
T(cx + 3.4, CY + 6.4, "feedback, budget", fontsize=5.2, color=HI_EDGE)

caps = [("agent tasks graded by execution", "tasks split by repository"), ("nodes run, edges route", "same call cap for every graph"),
        ("search, route before the run,", "or switch in the middle of it"), ("every choice is fixed", "before it is scored"),
        ("data that did not inform", "the choice"), ("graph choice: about zero;", "checks and budget: +7 to +15 points")]
for cx, (l1, l2) in zip(CX, caps):
    T(cx, 7.4, l1, fontsize=6.4, color=MUTED)
    T(cx, 5.3, l2, fontsize=6.4, color=MUTED)
foot = "29,049 SWE-smith trajectories · 17,514 AppWorld runs" + (" · PlanCraft: 6,318 runs" if a.benchmarks == 3 else "") + " · paired differences with 95% bootstrap intervals"
T(57.5, 1.6, foot, fontsize=6.6, color=MUTED)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "report" / "figures" / f"fig3_study_overview.{ext}", dpi=260, bbox_inches="tight", facecolor="white")
print("step 6 values:", [(n, round(v, 2)) for n, v, _ in vals])
