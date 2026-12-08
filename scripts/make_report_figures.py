"""Report figures 1-3, 5, 6 and Table 1, drawn from results/summary/*.json only.  Output: report/figures/.
  python scripts/make_report_figures.py
Every number drawn is also written to report/figures/numbers.json with the file it came from."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "summary"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
L = lambda name: json.loads((S / f"{name}.json").read_text())
NUM = {}

# Pastel fills; the highlighted series carries a darker edge.
TEAL, SAND, LAV, PINK, GREY = "#bfe0dc", "#f3dcaa", "#c9c5ee", "#f1c9d3", "#d3d7de"
HI, HI_EDGE = "#e79a98", "#c4605e"
D_TEAL, D_SAND, D_LAV, D_GREY = "#3f9b90", "#c98f1f", "#6f63c4", "#6b7280"
INK = "#111111"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.weight": "bold", "font.size": 9.5, "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.2, "xtick.major.width": 1.1, "ytick.major.width": 1.1,
                     "xtick.major.size": 4, "ytick.major.size": 4, "legend.frameon": True, "legend.edgecolor": "#c8c8c8",
                     "legend.fancybox": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pp(x):
    return 100 * x


def r1(x, sign=False):
    """One decimal, halves rounded away from zero (53.25 -> 53.3), as in the text of the report."""
    q = Decimal(str(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{q:+}".replace("-", "−") if sign else f"{q}".replace("-", "−")


def tri(d, src, key):
    v = (pp(d["mean"]), pp(d["lo"]), pp(d["hi"]))
    NUM[key] = {"value": v, "source": src}
    return v


def bar(ax, x, v, color, hi=False, w=0.82, ci=None, label=None, fs=9, dy=None, fmt=None):
    ax.bar(x, v, w, color=HI if hi else color, edgecolor=HI_EDGE if hi else "none", linewidth=1.6 if hi else 0, zorder=2)
    top = v
    if ci is not None:
        ax.plot([x, x], ci, color=INK, lw=1.1, zorder=3)
        for c in ci:
            ax.plot([x - 0.1, x + 0.1], [c, c], color=INK, lw=1.1, zorder=3)
        top = ci[1] if v >= 0 else ci[0]
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    off = (dy if dy is not None else 0.015 * span) * (1 if v >= 0 else -1)
    ax.text(x, top + off, label if label is not None else (fmt or r1)(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=fs)


def xt(ax, xs, labels, rot=28, fs=9):
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center", rotation_mode="anchor", fontsize=fs)


# ---------------------------------------------------------------------------------------------------------- sources
site = L("site_numbers")["numbers"]
rc, awf, e1, e2, a1 = L("routing_confirm"), L("aw_frontier_challenge"), L("e1_split_test"), L("e2_decomposition"), L("a1_cap_extension")
ev, tr, late, cas, hd = L("rb_eval"), L("rb_train"), L("rb_late"), L("aw_cascade"), L("headroom_diagnostics")
fct, fcT = L("rb_forced_check_train"), L("rb_forced_check_test")
num = lambda s: float(str(s).replace("−", "-").replace("+", "").replace("%", ""))


def sh(model):
    d = awf["split_half"][model]
    v = (pp(d["per_task_minus_fixed"]), pp(d["per_task_minus_fixed_95"][0]), pp(d["per_task_minus_fixed_95"][1]))
    NUM[f"aw_split_half/{model}"] = {"value": v, "source": "aw_frontier_challenge.json"}
    return v


ls = ev["policy_lambda_star"]["vs_always_continue"]
route20 = (pp(ls["delta_repair"]), pp(ls["ci_repo"]["lo"]), pp(ls["ci_repo"]["hi"]))
NUM["route20_controller_minus_continue"] = {"value": route20, "source": "rb_eval.json"}
la = late["all_tasks"]
late40 = (pp(la["delta_reset_minus_continue"]), pp(la["delta_ci"][0]), pp(la["delta_ci"][1]))
NUM["late40_reset_minus_continue_all_tasks"] = {"value": late40, "source": "rb_late.json"}
search = (num(site["f_d"]), num(site["f_lo"]), num(site["f_hi"]))
NUM["search_selected_minus_check_and_retry"] = {"value": search, "source": "site_numbers.json (confirmation on 900 tasks)"}
vr = cas["cascade_judge"]["vs_random_same_share"]
casc = (pp(vr["success_delta"]), pp(vr["success_delta_95"][0]), pp(vr["success_delta_95"][1]))
NUM["cascade_minus_random_same_share"] = {"value": casc, "source": "aw_cascade.json"}
C = e2["contrasts"]
null_rows = [
    ("Graph search", search),
    ("Pre-run routing", tri(rc["feature_router - fixed_best"], "routing_confirm.json", "prerun_router_minus_fixed")),
    ("Per-task graph, luna", sh("gpt-6-luna")),
    ("Per-task graph, terra", sh("gpt-6.1-terra")),
    ("Routing at call 20", route20),
    ("Reset at call 40", late40),
]
pcp = L("pc_panel")
if pcp.get("verdict") == "complete":
    d = pcp["per_task_choice"]["gpt-6-luna"]
    pc_choice = (pp(d["per_task_minus_fixed"]), pp(d["per_task_minus_fixed_95"][0]), pp(d["per_task_minus_fixed_95"][1]))
    NUM["plancraft_per_task_choice_luna"] = {"value": pc_choice, "source": "pc_panel.json"}
    null_rows.insert(4, ("PlanCraft graph choice", pc_choice))
work_rows = [
    ("Pass/fail check", tri(C["binary_gate_minus_forced_continuation"], "e2_decomposition.json", "e2_binary_minus_forced")),
    ("Check, unseen tests", tri(e1["primary"], "e1_split_test.json", "e1_check_minus_plain_withheld")),
    ("Budget 50→100 calls", tri(a1["primary_end_minus_state_after_call_50"], "a1_cap_extension.json", "a1_cap_100_minus_50")),
    ("Failure diagnostics", tri(C["full_gate_minus_binary_gate"], "e2_decomposition.json", "e2_full_minus_binary")),
    ("Judge-gated cascade*", casc),
    ("Sent back, no check", tri(C["forced_continuation_minus_plain_loop"], "e2_decomposition.json", "e2_forced_minus_plain")),
    ("Cross-model choice", sh("all configurations")),
]
if pcp.get("verdict") == "complete":
    d = pcp["cascade_executed_outcome"]
    pc_casc = (pp(d["minus_random_same_share"]), pp(d["minus_random_same_share_95"][0]), pp(d["minus_random_same_share_95"][1]))
    NUM["plancraft_cascade_minus_random_same_share"] = {"value": pc_casc, "source": "pc_panel.json"}
    work_rows.insert(5, ("PlanCraft cascade*", pc_casc))

# ------------------------------------------------------------------------------------------------- Figure 1 (teaser)
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True, gridspec_kw={"width_ratios": [len(null_rows), len(work_rows)], "wspace": 0.08})
for ax, rows, title, hi in ((a, null_rows, "(a) Changing the graph", False), (b, work_rows, "(b) Feedback, budget, model choice", True)):
    ax.set_ylim(-13, 24)
    ax.axhline(0, color=INK, lw=1.1, zorder=1)
    for i, (name, (m, lo, hi_)) in enumerate(rows):
        bar(ax, i, m, GREY, hi=hi, ci=(lo, hi_), label=r1(m, True), fs=9.5)
    xt(ax, range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(-0.7, len(rows) - 0.3)
    ax.set_title(title)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
a.set_ylabel("Change in tasks solved (points)")
b.spines["left"].set_visible(False)
b.tick_params(axis="y", length=0)
save(fig, "fig1_where_gains_come_from")

# ------------------------------------------------------------------------- Figure 2 (hindsight versus a second run)
c3, panel = hd["confirmation_3_graphs_232_tasks_visible"]["pick_on_one_run_score_on_the_other"], hd["table_ceiling"]
shl, sht = awf["split_half"]["gpt-6-luna"], awf["split_half"]["gpt-6.1-terra"]
groups = [
    ("(a) SWE-smith", pp(c3["fixed_best"]), pp(c3["hindsight_per_task"]), pp(c3["best_per_task"])),
    ("(b) AppWorld, luna", pp(shl["fixed_on_new_run"]), pp(shl["hindsight_per_task"]), pp(shl["per_task_on_new_run"])),
    ("(c) AppWorld, terra", pp(sht["fixed_on_new_run"]), pp(sht["hindsight_per_task"]), pp(sht["per_task_on_new_run"])),
]
NUM["fig2"] = {"value": groups, "source": "headroom_diagnostics.json, aw_frontier_challenge.json (split_half)",
               "panel_32_graphs_188_tasks": {"best_graph": pp(panel["best_graph"]), "hindsight": pp(panel["hindsight_best_per_task"])}}
fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.3), gridspec_kw={"wspace": 0.42})
for ax, g in zip(axes, groups):
    ax.set_ylim(0, 108)
    bar(ax, 0, g[1], TEAL)
    bar(ax, 1, g[2], SAND)
    bar(ax, 2, g[3], None, hi=True, label=f"{r1(g[3])}\n({r1(g[3] - g[1], True)})")
    ax.plot([-0.45, 2.45], [g[1], g[1]], ls=(0, (4, 3)), color=D_GREY, lw=1.0, zorder=3)
    xt(ax, range(3), ["One fixed graph", "Per task, hindsight", "Per task, new run"])
    ax.set_xlim(-0.7, 2.7)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title(g[0])
    ax.set_ylabel("Tasks solved (%)")
save(fig, "fig2_hindsight_vs_new_run")

# ------------------------------------------------------------------- Figure 3 (E2 steps, E1 control, call budget)
R = e2["repair"]
steps = [("Plain loop", "plain_loop", TEAL), ("Sent back, no check", "forced_continuation", SAND),
         ("Check: pass/fail only", "binary_gate", LAV), ("Check + diagnostics", "full_gate", None)]
calls = [e2["per_run"][k]["model_calls"] for _, k, _ in steps]
NUM["fig3_e2"] = {"repair": [pp(R[k]["mean"]) for _, k, _ in steps], "mean_calls": calls, "source": "e2_decomposition.json"}
fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [4, 2, 2], "wspace": 0.42})
a.set_ylim(0, 100)
for i, (name, k, col) in enumerate(steps):
    v = pp(R[k]["mean"])
    bar(a, i, v, col, hi=col is None, ci=(pp(R[k]["lo"]), pp(R[k]["hi"])) if "lo" in R[k] else None, fs=9.5)
    a.text(i, 3, f"{calls[i]:.1f}\ncalls", ha="center", va="bottom", fontsize=7.8, fontweight="normal")
xt(a, range(4), [s[0] for s in steps])
a.set_xlim(-0.7, 3.7)
a.set_ylabel("Tasks repaired (%)")
a.set_title("(a) Inside check-and-retry ↑")
w = e1["primary_block"]["every_withheld_failing_test_and_every_passing_test"]
b.set_ylim(0, 100)
for i, (k, col) in enumerate((("plain_loop", TEAL), ("check_and_retry", None))):
    bar(b, i, pp(w[k]["mean"]), col, hi=col is None, ci=(pp(w[k]["lo"]), pp(w[k]["hi"])), fs=9.5)
NUM["fig3_e1"] = {"plain": pp(w["plain_loop"]["mean"]), "check": pp(w["check_and_retry"]["mean"]), "source": "e1_split_test.json"}
xt(b, [0, 1], ["Plain loop", "Check-and-retry"])
b.set_xlim(-0.7, 1.7)
b.set_title("(b) Unseen tests ↑")
k50, k100 = a1["repair_of_the_state_after_call_50"], a1["repair_at_the_end_of_the_100_call_run"]
NUM["fig3_a1"] = {"cap50": pp(k50["mean"]), "cap100": pp(k100["mean"]), "source": "a1_cap_extension.json"}
c.set_ylim(0, 100)
bar(c, 0, pp(k50["mean"]), TEAL, ci=(pp(k50["lo"]), pp(k50["hi"])), fs=9.5)
bar(c, 1, pp(k100["mean"]), None, hi=True, ci=(pp(k100["lo"]), pp(k100["hi"])), fs=9.5)
xt(c, [0, 1], ["After 50 calls", "After 100 calls"])
c.set_xlim(-0.7, 1.7)
c.set_title("(c) Call budget ↑")
save(fig, "fig3_e2_steps_e1_control")

# Figure 4 (method overview) is a drawn illustration: report/figures/fig4_method_overview.png, not produced here.

# ------------------------------------------------- Figure 5 (mid-run routing: fixed actions and the cost frontier)
la_r = late["all_tasks"]
groups5 = [("Call 20, train", tr["always"], ("CONT", "RESET", "FORK")),
           ("Call 20, test", ev["always"], ("CONT", "RESET", "FORK")),
           ("Call 40, cap 80", {"CONT": {"repair": la_r["continue"], "calls": la_r["continue_calls"]},
                                "RESET": {"repair": la_r["reset"], "calls": la_r["reset_calls"]}}, ("CONT", "RESET"))]
sty = {"CONT": (None, "Always continue"), "RESET": (SAND, "Always reset"), "FORK": (LAV, "Always fork")}
NUM["fig5_bars"] = {"value": [(g[0], {k: (pp(g[1][k]["repair"]), g[1][k]["calls"]) for k in g[2]}) for g in groups5],
                    "source": "rb_train.json, rb_eval.json, rb_late.json"}
fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.26})
a.set_ylim(0, 112)
w = 0.27
for gi, (lab, dct, keys) in enumerate(groups5):
    for ki, k in enumerate(keys):
        x = gi + (ki - (len(keys) - 1) / 2) * (w + 0.03)
        v = pp(dct[k]["repair"])
        bar(a, x, v, sty[k][0], hi=sty[k][0] is None, w=w, fs=8.6)
        a.text(x, 3, f"{dct[k]['calls']:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="normal")
a.legend(handles=[Patch(fc=HI, ec=HI_EDGE, lw=1.4, label="Always continue"), Patch(fc=SAND, label="Always reset"), Patch(fc=LAV, label="Always fork")],
         loc="upper center", ncol=3, fontsize=8, columnspacing=1.0, handlelength=1.3, borderpad=0.4)
xt(a, range(3), [g[0] for g in groups5], rot=0)
a.set_yticks(range(0, 101, 20))
a.set_ylabel("Tasks repaired (%)")
a.set_title("(a) One fixed action for every run ↑")
a.text(-0.42, -17, "Small numbers in the bars: mean model calls per task.", fontsize=7.4, fontweight="normal", va="top")
caps = ev["uniform_caps"]
b.plot([u["calls"] for u in caps], [pp(u["repair"]) for u in caps], color=HI_EDGE, lw=2.0, zorder=2, label="Always continue, cap 20…54")
par = sorted(ev["pareto"], key=lambda p: p["calls"])
b.plot([p["calls"] for p in par], [pp(p["repair"]) for p in par], ls=(0, (4, 2)), color=D_LAV, lw=1.4, marker="o", ms=4.2, mfc=LAV, mec=D_LAV,
       zorder=3, label="Learned controller, λ sweep (diagnostic)")
al = ev["always"]
A = ev["policy_lambda_star"]
b.plot([al["CONT"]["calls"]], [pp(al["CONT"]["repair"])], marker="*", ms=17, mfc=HI, mec=HI_EDGE, mew=1.3, ls="none", zorder=5, label="Always continue (54)")
b.plot([A["calls"]], [pp(A["repair"])], marker="o", ms=8.5, mfc=D_LAV, mec=INK, mew=1.0, ls="none", zorder=6, label="Frozen controller (λ*)")
b.plot([al["RESET"]["calls"]], [pp(al["RESET"]["repair"])], marker="^", ms=9.5, mfc=D_SAND, mec=INK, mew=1.0, ls="none", zorder=4, label="Always reset")
b.plot([al["FORK"]["calls"]], [pp(al["FORK"]["repair"])], marker="D", ms=8, mfc="#3f7fbf", mec=INK, mew=1.0, ls="none", zorder=4, label="Always fork")
b.plot([al["STOP"]["calls"]], [pp(al["STOP"]["repair"])], marker="X", ms=9.5, mfc=D_GREY, mec=INK, mew=1.0, ls="none", zorder=4, label="Submit call-20 patch")
NUM["fig5_frontier"] = {"always": {k: (v["calls"], pp(v["repair"])) for k, v in al.items()}, "controller_lambda_star": (A["calls"], pp(A["repair"])),
                        "source": "rb_eval.json (uniform_caps, pareto, always)"}
b.set_xlabel("Mean model calls per task")
b.set_ylabel("Tasks repaired (%)")
b.set_xlim(16.5, 41)
b.set_ylim(40, 90)
b.legend(loc="lower right", fontsize=7.4, borderpad=0.5, labelspacing=0.45)
b.set_title("(b) Test set: repair against calls")
save(fig, "fig5_midrun_routing")

# ------------------------------------------------------------------------------- Figure 6 (the two efficiency levers)
fig, a = plt.subplots(figsize=(5.2, 3.5))
_aux, b = plt.subplots()           # the AppWorld cost panel is drawn in scripts/make_matrix_figures.py (Figure 8b); its numbers are still recorded here
sched = ["once_at_20", "every_10_from_20", "every_5_from_20", "every_call_from_20"]
xl = ["once,\nat call 20", "every\n10 calls", "every\n5 calls", "every\ncall"]
NUM["fig6_forced_check"] = {"source": "rb_forced_check_train.json, rb_forced_check_test.json"}
for d, lab, ls_ in ((fct, "train", (0, (4, 2))), (fcT, "test", "-")):
    for key, col, fill, what in (("token_saving", HI_EDGE, HI, "Tokens"), ("call_saving", D_LAV, LAV, "Calls")):
        v = [pp(d["schedules"][s][key]) for s in sched]
        lo = [pp(d["schedules"][s][key + "_ci"][0]) for s in sched]
        hi = [pp(d["schedules"][s][key + "_ci"][1]) for s in sched]
        NUM["fig6_forced_check"][f"{lab}/{what}"] = v
        a.plot(range(4), v, ls=ls_, color=col, lw=2.2 if lab == "test" else 1.4, marker="o", ms=5.5 if lab == "test" else 4, mfc=fill, mec=col, zorder=3)
        if lab == "test":
            a.fill_between(range(4), lo, hi, color=fill, alpha=0.35, lw=0, zorder=1)
            a.text(3.12, v[-1], f"{what}, test\n{v[-1]:.1f}%", va="center", fontsize=8.4, color=col)
        else:
            a.text(3.12, v[-1] - (1.9 if what == "Tokens" else 1.6), f"train {v[-1]:.1f}%", va="center", fontsize=7.6, color=col, fontweight="normal")
a.set_xticks(range(4))
a.set_xticklabels(xl, fontsize=8.6)
a.set_xlim(-0.25, 4.3)
a.set_ylim(0, 20)
a.set_yticks(range(0, 21, 5))
a.set_ylabel("Saved at equal repair (%)")
a.set_title("Scheduled test check ↑")
pts = [("Luna alone", cas["luna_alone"], "X", D_GREY, 10, (-4, 9), "left"), ("Terra alone", cas["terra_alone"], "o", D_LAV, 9, (0, 9), "center"),
       ("Perfect verifier", cas["cascade_perfect_verifier"], "D", "#3f7fbf", 8, (-9, 3), "right")]
fr = sorted(cas["frontier_p_completed"], key=lambda f: f["usd_per_task"])
k = 1000
b.plot([k * f["usd_per_task"] for f in fr], [pp(f["success"]) for f in fr], ls=(0, (4, 2)), color=HI_EDGE, lw=1.3, marker="*", ms=9, mfc=HI, mec=HI_EDGE,
       zorder=3, label="Judge cascade, all thresholds")
lu, te, cj = cas["luna_alone"], cas["terra_alone"], cas["cascade_judge"]
b.plot([k * lu["usd_per_task"], k * te["usd_per_task"]], [pp(lu["success"]), pp(te["success"])], ":", color=D_GREY, lw=1.5, zorder=1, label="Random model choice")
b.plot([k * cj["usd_per_task"]], [pp(cj["success"])], marker="*", ms=19, mfc=HI, mec=HI_EDGE, mew=1.4, ls="none", zorder=5, label="Judge cascade (frozen)")
NUM["fig6_cascade"] = {"value": {n: (k * d["usd_per_task"], pp(d["success"])) for n, d, *_ in pts} | {"judge cascade": (k * cj["usd_per_task"], pp(cj["success"]))},
                       "source": "aw_cascade.json"}
for n, d, mk, col, ms, off, ha in pts:
    b.plot([k * d["usd_per_task"]], [pp(d["success"])], marker=mk, ms=ms, mfc=col, mec=INK, mew=1.0, ls="none", zorder=4)
    b.annotate(f"{n}\n{pp(d['success']):.1f}%", (k * d["usd_per_task"], pp(d["success"])), xytext=off, textcoords="offset points", fontsize=8.2, ha=ha,
               va="bottom" if off[1] > 6 else "center")
b.annotate(f"{pp(cj['success']):.1f}%", (k * cj["usd_per_task"], pp(cj["success"])), xytext=(4, -15), textcoords="offset points", fontsize=8.6, ha="left", color=HI_EDGE)
b.set_xlabel("Cost per task (USD × 10⁻³)")
b.set_ylabel("Tasks completed (%)")
b.set_xlim(0, 28)
b.set_ylim(48, 95)
b.legend(loc="lower right", fontsize=7.6, borderpad=0.5, labelspacing=0.45)
b.set_title("(b) AppWorld: cost against success")
plt.close(_aux)
save(fig, "fig6_efficiency_levers")

# ------------------------------------------------------------------------------------------------------ Table 1
A, B = ev["policy_lambda_star"], ev["policy_lambda_cons"]
g1, g2, vc, vb = A["G1_uniform_cap"], A["G2_random_same_proportions"], A["vs_always_continue"], B["vs_always_continue"]
ci = lambda c: f"[{pp(c['lo']):+.1f}, {pp(c['hi']):+.1f}]"
rows = [("Always CONTINUE (G3; equals G1 at cap 54)", al["CONT"]["repair"], al["CONT"]["calls"], al["CONT"]["tokens"], "reference"),
        ("Frozen controller, lambda* = 0.0", A["repair"], A["calls"], A["tokens"], f"{pp(vc['delta_repair']):+.1f} {ci(vc['ci_repo'])}"),
        ("Frozen controller, lambda_cons = 0.01", B["repair"], B["calls"], B["tokens"], f"{pp(vb['delta_repair']):+.1f} {ci(vb['ci_repo'])}"),
        ("Random routing, same proportions (G2)", g2["repair"], g2["calls"], None, f"controller minus G2: {pp(g2['delta']):+.1f} {ci(g2['ci_repo'])}"),
        ("Always RESET_WITH_DIGEST (G4)", al["RESET"]["repair"], al["RESET"]["calls"], al["RESET"]["tokens"], f"{pp(al['RESET']['repair'] - al['CONT']['repair']):+.1f}"),
        ("Always FORK_JOIN (G5)", al["FORK"]["repair"], al["FORK"]["calls"], al["FORK"]["tokens"], f"{pp(al['FORK']['repair'] - al['CONT']['repair']):+.1f}"),
        ("Stop at call 20", al["STOP"]["repair"], al["STOP"]["calls"], al["STOP"]["tokens"], f"{pp(al['STOP']['repair'] - al['CONT']['repair']):+.1f}")]
md = ["| Policy | Repair | Mean calls | Mean tokens | Repair vs always CONTINUE (points, 95% repository bootstrap) |", "|---|---|---|---|---|"]
for n, r, c_, t, dlt in rows:
    md.append(f"| {n} | {pp(r):.1f}% | {c_:.1f} | {'' if t is None else f'{t / 1000:.0f}k'} | {dlt} |")
gates = json.loads((ROOT / "artifacts" / "audit_gates.json").read_text())
md += ["", f"250 test tasks, 7 repositories, {ev['routed']} routed at call 20. Endpoint A met: {ev['endpoint_A']['met']}. Endpoint B met: {ev['endpoint_B']['met']}.",
       "Audit gates: " + ", ".join(f"Gate {i} {gates[f'gate{i}']['verdict']}" for i in range(1, 5)) +
       " (Gate 4 fails on one item: no uniform cap within 54 calls reaches the controller's mean calls)."]
(OUT / "table1_route_b_test.md").write_text("\n".join(md) + "\n")
NUM["table1"] = {"rows": [(n, pp(r), c_, t, d) for n, r, c_, t, d in rows], "source": "rb_eval.json, artifacts/audit_gates.json"}
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
print("\n".join(md))
print(json.dumps({k_: v.get("value") for k_, v in NUM.items() if "value" in v}, indent=1)[:3000])
