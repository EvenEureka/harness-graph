"""Three overview figures from stored runs (no model call): success by graph and task group for two hosted models,
cost against success, and every graph next to hindsight baselines.  Output: report/figures/extra/.
  python scripts/make_matrix_figures.py          (via scripts/sge/offline.sge; reads results/raw)
Every plotted number is also written to report/figures/extra/numbers.json."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "report" / "figures" / "extra"
OUT.mkdir(parents=True, exist_ok=True)
NUM = {}

TEAL, SAND, LAV, GREY = "#bfe0dc", "#f3dcaa", "#c9c5ee", "#d3d7de"
HI, HI_EDGE = "#e79a98", "#c4605e"
D_TEAL, D_SAND, D_LAV, D_GREY, D_BLUE = "#3f9b90", "#c98f1f", "#6f63c4", "#6b7280", "#3f7fbf"
INK = "#111111"
CMAP = LinearSegmentedColormap.from_list("seq", ["#f6fbfa", "#bfe0dc", "#6fb8ae", "#2f8377", "#17463f"])
plt.rcParams.update({"font.family": "DejaVu Serif", "font.weight": "bold", "font.size": 9.5, "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.2, "legend.frameon": True, "legend.edgecolor": "#c8c8c8",
                     "legend.fancybox": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
MODELS = [("gpt-6-luna", "gpt-6-luna (small model)"), ("gpt-6.1-terra", "gpt-6.1-terra (large model)")]
GRAPHS = [("h01_react", "Plain loop"), ("h02_plan", "Plan first"), ("h03_reproduce_first", "Reproduce bug first"),
          ("h07_compact", "Summarize long context"), ("h14_verify", "Self-review"), ("h15_fresh_verify", "Self-review, fresh context"),
          ("h04_check_retry", "Check-and-retry"), ("h05_check_reflect", "Check, find cause, retry"), ("h06_check_reset", "Check, find cause, restart")]
CHECK = {"h04_check_retry", "h05_check_reflect", "h06_check_reset"}
REPOS = ["arrow", "deepdiff", "funcy", "glom", "parso", "pypika", "soupsieve", "sqlparse", "typeguard"]


def ru(x):
    """Whole number, halves rounded up (62.5 -> 63), as in the report."""
    return int(np.floor(x + 0.5 + 1e-9))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def repo_of(key):
    return key.split(".")[0].split("__")[1]


# ----------------------------------------------------------------------------------------------- SWE-smith, hosted models
def load_swe(cond, model):
    """{graph: {task: [resolved...]}}, {graph: [tokens...]}, {task: repo}"""
    res, tok, repo = defaultdict(lambda: defaultdict(list)), defaultdict(list), {}
    for line in open(RAW / cond / f"{model}.jsonl"):
        r = json.loads(line)
        if r["status"] != "ok":
            continue
        res[r["graph"]][r["task_id"]].append(float(r["resolved"]))
        tok[r["graph"]].append(r["prompt_tokens"] + r["completion_tokens"])
        repo[r["task_id"]] = repo_of(r["task"]["repo_key"])
    return res, tok, repo


def cell(res, repo, graph, rp=None):
    v = [np.mean(x) for t, x in res[graph].items() if rp is None or repo[t] == rp]
    return float(np.mean(v)) if v else np.nan


SWE = {(c, m): load_swe(c, m) for c in ("confirm_visible", "confirm_hidden") for m, _ in MODELS}

# ----------------------------------------------------------------------------------------------- AppWorld
AWG = [("aw-g0-incremental", "Incremental"), ("aw-g1-plan-execute", "Plan, then execute"), ("aw-g2-program-rewrite", "Whole program, rewrite")]


def load_aw(model):
    y, usd, tok, diff = defaultdict(dict), defaultdict(dict), defaultdict(dict), {}
    for line in open(RAW / "aw_challenge" / f"{model}.jsonl"):
        r = json.loads(line)
        if r["status"] != "ok":
            continue
        k = (r["task_id"], int(r["run"]))
        y[r["graph"]][k], usd[r["graph"]][k] = float(r["resolved"]), r["cost_usd"]
        tok[r["graph"]][k] = r["prompt_tokens"] + r["completion_tokens"]
        diff[r["task_id"]] = r["grade"]["difficulty"]
    return y, usd, tok, diff


AW = {m: load_aw(m) for m, _ in MODELS}
aw_tasks = sorted(AW["gpt-6-luna"][3])
cfgs = [(m, g) for m, _ in MODELS for g, _ in AWG]                         # the order of scripts/aw_frontier.py
Y = np.array([[[AW[m][0][g][(t, r)] for r in range(3)] for t in aw_tasks] for m, g in cfgs])   # configs x tasks x runs
U = np.array([[[AW[m][1][g][(t, r)] for r in range(3)] for t in aw_tasks] for m, g in cfgs])
T = np.array([[[AW[m][2][g][(t, r)] for r in range(3)] for t in aw_tasks] for m, g in cfgs])


def split_half(use):
    """Per-task choice from two runs, scored on the third (as scripts/aw_frontier.py), with its cost."""
    y, u = Y[use], U[use]
    fy = fu = py = pu = 0.0
    idx = np.arange(y.shape[1])
    for h in range(3):
        known = [k for k in range(3) if k != h]
        s = y[:, :, known].sum(axis=2)
        g = int(np.argmax(s.mean(axis=1)))
        pick = np.where(s[g] == s.max(axis=0), g, np.argmax(s, axis=0))
        fy += y[g, :, h].mean() / 3; fu += u[g, :, h].mean() / 3
        py += y[pick, idx, h].mean() / 3; pu += u[pick, idx, h].mean() / 3
    return fy, fu, py, pu


def oracle(use):
    """Hindsight: per task and run, the cheapest configuration that succeeds (the cheapest one if none does)."""
    y, u = Y[use], U[use]
    cost = np.where(y > 0, u, np.inf)
    best = np.where(np.isfinite(cost.min(axis=0)), cost.min(axis=0), u.min(axis=0))
    return float(y.max(axis=0).mean()), float(best.mean())


# =============================================================================== Figure 7: success by graph and task group
def heat(ax, M, rows, cols, title, ylab=True, sep=None, bold_rows=(), pad=6):
    ax.imshow(M, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{ru(100 * M[i, j])}", ha="center", va="center", fontsize=8.2, color="white" if M[i, j] > 0.62 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right", rotation_mode="anchor", fontsize=8.4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows if ylab else [], fontsize=8.8)
    for lab, r in zip(ax.get_yticklabels(), rows):
        lab.set_color(HI_EDGE if r in bold_rows else INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10.5, loc="left", pad=pad)
    for x in sep or ():
        ax.axvline(x - 0.5, color="white", lw=5)


rows = [n for _, n in GRAPHS]
check_rows = {n for g, n in GRAPHS if g in CHECK}


def swe_levels():
    """Difficulty of a SWE-smith task from its planted bug alone (fixed before any outcome was read):
    easy = one file and at most 8 changed lines, medium = one file and more, hard = two or more files."""
    lev = {}
    for line in open(ROOT / "data" / "confirm_tasks.jsonl"):
        t = json.loads(line)
        body = t["bug_patch"].splitlines()
        files = sum(x.startswith("diff --git") for x in body)
        lines = sum((x.startswith("+") or x.startswith("-")) and not x.startswith(("+++", "---")) for x in body)
        lev[t["instance_id"]] = "Hard" if files >= 2 else ("Easy" if lines <= 8 else "Medium")
    return lev


LEV = swe_levels()
LEVELS = ["Easy", "Medium", "Hard"]
cols = LEVELS + ["All"] + LEVELS + ["All"]
NUM["fig7_swe"] = {"source": "results/raw/confirm_visible, confirm_hidden; levels from data/confirm_tasks.jsonl (bug patch)", "rows": rows, "columns": cols,
                   "levels": "easy: one file, at most 8 changed lines; medium: one file, more than 8; hard: two or more files",
                   "tasks_per_level": {k: sum(v == k for v in LEV.values()) for k in LEVELS}}
_pc = ROOT / "results" / "summary" / "pc_panel.json"                      # PlanCraft panels are drawn only from a complete, analysed panel
PCJ = json.loads(_pc.read_text()) if _pc.exists() else {}
PC = PCJ.get("verdict") == "complete"
PCG = [("pc-g0-incremental", "Incremental"), ("pc-g1-plan-act", "Plan, then act"), ("pc-g2-gate-act", "Feasibility gate, then act")]
# The nine-graph extension (scripts/ext_analysis.py): rows of the same family sit on the same line in all three panels.
_ext = ROOT / "results" / "summary" / "ext_panel.json"
EXT = json.loads(_ext.read_text()) if _ext.exists() else {}
AW9 = ["aw-g0-incremental", "aw-g1-plan-execute", "aw-g2-program-rewrite", "aw-g3-compact", "aw-g4-review", "aw-g5-review-fresh",
       "aw-g6-judge-retry", "aw-g7-judge-reflect", "aw-g8-judge-restart"]
PC9 = ["pc-g0-incremental", "pc-g1-plan-act", "pc-g2-gate-act", "pc-g3-compact", "pc-g4-review", "pc-g5-review-fresh",
       "pc-g6-judge-retry", "pc-g7-judge-reflect", "pc-g8-judge-restart"]
NINE = EXT.get("verdict") == "complete"
FAM = ["Plain loop", "Plan first", "Third graph (see caption)", "Summarize long context", "Self-review", "Self-review, fresh context",
       "Check, retry", "Check, find cause, retry", "Check, find cause, restart"]


def ext_matrix(bench, m, graphs, levels):
    G = EXT[bench][m]["graphs"]
    return np.array([[G[g]["by_level"][l] for l in levels] + [G[g]["success"]] if g in G else [np.nan] * (len(levels) + 1) for g in graphs])


fig = plt.figure(figsize=(11.4, 9.0 if NINE else 9.4))
outer = fig.add_gridspec(2, 1, hspace=0.42 if NINE else 0.36)
NUM["fig7_aw"] = {"source": "results/raw/aw_challenge" + (", results/raw/aw_ext via results/summary/ext_panel.json" if NINE else ""), "rows": AW9 if NINE else [n for _, n in AWG],
                  "columns": LEVELS + ["All"], "levels": "AppWorld difficulty 1, 2, 3"}
NUM["fig7_plancraft"] = {"source": "results/raw/pc" + (", results/raw/pc_ext via results/summary/ext_panel.json" if NINE else ""), "rows": PC9 if NINE else [n for _, n in PCG],
                         "columns": LEVELS + ["All"], "levels": "PlanCraft strata; All also counts the impossible tasks"}
for mi, (m, mname) in enumerate(MODELS):
    if NINE:
        gs = outer[mi].subgridspec(1, 3, width_ratios=[8, 4, 4], wspace=0.1)
    else:
        gs = outer[mi].subgridspec(2, 2, width_ratios=[8, 4], wspace=0.62, hspace=0.75) if PC else outer[mi].subgridspec(1, 2, width_ratios=[8, 4], wspace=0.62)
    M = np.full((len(GRAPHS), len(cols)), np.nan)
    for ci, cond in enumerate(("confirm_visible", "confirm_hidden")):
        res, _, repo = SWE[(cond, m)]
        for gi, (g, _) in enumerate(GRAPHS):
            for li, lv in enumerate(LEVELS):
                v = [np.mean(x) for t, x in res[g].items() if LEV[t] == lv]
                M[gi, ci * 4 + li] = float(np.mean(v)) if v else np.nan
            M[gi, ci * 4 + 3] = cell(res, repo, g)
    NUM["fig7_swe"][m] = [[None if np.isnan(v) else round(100 * v, 1) for v in row] for row in M]
    ax = fig.add_subplot(gs[0, 0] if NINE else gs[:, 0])
    if NINE:
        heat(ax, M, FAM, cols, f"({'ad'[mi]}) SWE-smith, {('small', 'large')[mi]} model: repaired (%)", sep=(3, 4, 7), bold_rows=set(FAM[6:]), pad=22)
        ax.text(1.5, -0.72, "tests visible", ha="center", fontsize=9.2)
        ax.text(5.5, -0.72, "tests hidden", ha="center", fontsize=9.2)
        for bi, (bench, graphs, levels, word, tag) in enumerate((("appworld", AW9, ["1", "2", "3"], "completed", "be"), ("plancraft", PC9, ["easy", "medium", "hard"], "solved", "cf"))):
            M = ext_matrix(bench, m, graphs, levels)
            NUM["fig7_aw" if bench == "appworld" else "fig7_plancraft"][m] = [[None if np.isnan(v) else round(100 * v, 1) for v in row] for row in M]
            ax = fig.add_subplot(gs[0, 1 + bi])
            heat(ax, M, FAM, LEVELS + ["All"], f"({tag[mi]}) {'AppWorld' if bench == 'appworld' else 'PlanCraft'}: {word} (%)", ylab=False, sep=(3,), pad=22)
            ax.text(1.5, -0.72, "check = model judge", ha="center", fontsize=9.2)
        continue
    heat(ax, M, rows, cols, f"({'ad'[mi]}) SWE-smith bug repair, {mname}: repaired (%)", sep=(3, 4, 7), bold_rows=check_rows, pad=22)
    ax.text(1.5, -0.72, "tests visible to the agent", ha="center", fontsize=9.2)
    ax.text(5.5, -0.72, "tests hidden from the agent", ha="center", fontsize=9.2)
    y, _, _, diff = AW[m]
    M = np.array([[np.mean([v for (t, r), v in y[g].items() if d is None or diff[t] == d]) for d in (1, 2, 3, None)] for g, _ in AWG])
    NUM["fig7_aw"][m] = [[round(100 * v, 1) for v in row] for row in M]
    ax = fig.add_subplot(gs[0, 1])
    heat(ax, M, [n for _, n in AWG], LEVELS + ["All"], f"({'be'[mi]}) AppWorld: completed", sep=(3,))
    if PC:
        acc = defaultdict(list)
        for line in open(RAW / "pc" / f"{m}.jsonl"):
            r = json.loads(line)
            if r["status"] == "ok":
                acc[(r["graph"], r["task"]["stratum"])].append(float(r["resolved"])); acc[(r["graph"], None)].append(float(r["resolved"]))
        M = np.array([[np.mean(acc[(g, d)]) for d in ("easy", "medium", "hard", None)] for g, _ in PCG])
        NUM["fig7_plancraft"][m] = [[round(100 * v, 1) for v in row] for row in M]
        ax = fig.add_subplot(gs[1, 1])
        heat(ax, M, [n for _, n in PCG], LEVELS + ["All"], f"({'cf'[mi]}) PlanCraft: solved", sep=(3,))
cax = fig.add_axes([0.925, 0.3, 0.012, 0.4])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 100)), cax=cax)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelsize=8.5)
save(fig, "fig7_success_by_graph_and_group")

# ============================================================================================= Figure 8: cost and success
fig = plt.figure(figsize=(11.2, 7.6 if PC else 4.3))
gs8 = fig.add_gridspec(2 if PC else 1, 2, wspace=0.26, hspace=0.42)
a, b = fig.add_subplot(gs8[:, 0]), fig.add_subplot(gs8[0, 1])
# (a) the 32-graph panel on SWE-smith, Qwen3.8-27B
res, tok = defaultdict(list), defaultdict(list)
for f in sorted((RAW / "search_table").glob("*/visible/*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        if r["status"] == "ok":
            res[r["graph"]].append(float(r["resolved"])); tok[r["graph"]].append(r["prompt_tokens"] + r["completion_tokens"])
pts = {g: (np.mean(tok[g]) / 1000, 100 * np.mean(res[g])) for g in res}
gate = lambda g: "-k0-" not in g
PLAIN, CAR, SEL = "g-p0-fn-t0-vn-k0-c0-snon", "g-p0-fn-t0-vn-kcon2-c0-snon", "g-p0-fn-t0-vn-kref2-c0-scom"
NUM["fig8_panel"] = {"source": "results/raw/search_table (32 graphs, one run on each of 188 tasks)", "graphs": {g: [round(v[0], 1), round(v[1], 1)] for g, v in pts.items()}}
for g, (x, yv) in pts.items():
    if g in (PLAIN, CAR, SEL):
        continue
    a.plot(x, yv, "o", ms=7, mfc=HI if gate(g) else GREY, mec=HI_EDGE if gate(g) else D_GREY, mew=1.0, alpha=0.9, zorder=2)
for g, mk, lab, off in ((PLAIN, "X", "Plain loop", (9, -2)), (CAR, "*", "Check-and-retry", (11, -3)), (SEL, "D", "Selected by search", (-9, 3))):
    x, yv = pts[g]
    a.plot(x, yv, mk, ms=17 if mk == "*" else 10, mfc=HI if gate(g) else D_GREY, mec=INK, mew=1.1, zorder=4)
    a.annotate(f"{lab}\n{yv:.1f}%", (x, yv), xytext=off, textcoords="offset points", fontsize=8.6, ha="left" if off[0] > 0 else "right", va="center")
a.legend(handles=[plt.Line2D([], [], marker="o", ls="none", ms=7, mfc=HI, mec=HI_EDGE, label="graph with enforced test check"),
                  plt.Line2D([], [], marker="o", ls="none", ms=7, mfc=GREY, mec=D_GREY, label="graph without it")], loc="lower right", fontsize=8.2)
a.set_xlabel("Mean tokens per run (thousands)")
a.set_ylabel("Tasks repaired (%)")
a.set_ylim(68.5, 84)
a.set_title("(a) SWE-smith: 32 graphs, Qwen3.8-27B")
# (b) AppWorld, cost per 1,000 tasks against success
k = 1000
fixed = {(m, g): (k * U[i].mean(), 100 * Y[i].mean()) for i, (m, g) in enumerate(cfgs)}
short = {"gpt-6-luna": "luna", "gpt-6.1-terra": "terra"}
gname = dict(AWG)
order = sorted(fixed.items(), key=lambda kv: kv[1][0])
front, best = [], -1
for key, (x, yv) in order:
    if yv > best:
        front.append((x, yv)); best = yv
b.plot([p[0] for p in front], [p[1] for p in front], ls=(0, (4, 2)), color=D_GREY, lw=1.4, zorder=1, label="best fixed options")
lab_off = {("gpt-6-luna", "aw-g0-incremental"): (-9, 8), ("gpt-6-luna", "aw-g1-plan-execute"): (9, -9), ("gpt-6-luna", "aw-g2-program-rewrite"): (9, 0),
           ("gpt-6.1-terra", "aw-g0-incremental"): (9, -12), ("gpt-6.1-terra", "aw-g1-plan-execute"): (9, -6), ("gpt-6.1-terra", "aw-g2-program-rewrite"): (9, 0)}
for (m, g), (x, yv) in fixed.items():
    b.plot(x, yv, "o", ms=8, mfc=TEAL if m == "gpt-6-luna" else LAV, mec=D_TEAL if m == "gpt-6-luna" else D_LAV, mew=1.3, zorder=3)
    off = lab_off[(m, g)]
    b.annotate(f"{short[m]}, {gname[g].lower()}", (x, yv), xytext=off, textcoords="offset points", fontsize=7.6, fontweight="normal",
               ha="left" if off[0] > 0 else "right", va="center")
sh = {tag: split_half(use) for tag, use in (("luna", [0, 1, 2]), ("terra", [3, 4, 5]), ("all", [0, 1, 2, 3, 4, 5]))}
cas = json.loads((ROOT / "results" / "summary" / "aw_cascade.json").read_text())
cj = cas["cascade_judge"]
orc = oracle([0, 1, 2, 3, 4, 5])
NUM["fig8_appworld"] = {"source": "results/raw/aw_challenge, results/summary/aw_cascade.json",
                        "fixed": {f"{m}/{g}": [round(v[0], 2), round(v[1], 1)] for (m, g), v in fixed.items()},
                        "per_task_choice_new_run": {t: {"fixed": [round(k * v[1], 2), round(100 * v[0], 1)], "per_task": [round(k * v[3], 2), round(100 * v[2], 1)]} for t, v in sh.items()},
                        "judge_cascade": [round(k * cj["usd_per_task"], 2), round(100 * cj["success"], 1)], "hindsight_oracle": [round(k * orc[1], 2), round(100 * orc[0], 1)]}
b.plot(k * sh["all"][3], 100 * sh["all"][2], "s", ms=9.5, mfc=D_LAV, mec=INK, mew=1.0, zorder=5, label="per-task choice, both models")
b.plot(k * sh["luna"][3], 100 * sh["luna"][2], "s", ms=7.5, mfc=D_TEAL, mec=INK, mew=1.0, zorder=5, label="per-task graph choice, one model")
b.plot(k * sh["terra"][3], 100 * sh["terra"][2], "s", ms=7.5, mfc=D_TEAL, mec=INK, mew=1.0, zorder=5)
b.plot(k * cj["usd_per_task"], 100 * cj["success"], "*", ms=18, mfc=HI, mec=HI_EDGE, mew=1.3, zorder=6, label="judge-gated cascade")
b.plot(k * orc[1], 100 * orc[0], "D", ms=9, mfc=D_BLUE, mec=INK, mew=1.0, zorder=5, label="hindsight oracle")
b.set_xscale("log")
b.set_xlabel("Cost per 1,000 tasks (USD, log scale)")
b.set_ylabel("Tasks completed (%)")
b.set_ylim(10, 128)
b.set_yticks(range(20, 101, 20))
b.set_xlim(1.0, 60)
b.set_xticks([1, 2, 5, 10, 20, 50])
b.set_xticklabels(["1", "2", "5", "10", "20", "50"])
b.minorticks_off()
b.legend(loc="upper center", fontsize=7.4, labelspacing=0.4, ncol=2, columnspacing=0.8, handletextpad=0.4)
b.set_title("(b) AppWorld: model and graph options")
if PC:
    # (c) PlanCraft, every value from the analysed panel (results/summary/pc_panel.json)
    c = fig.add_subplot(gs8[1, 1])
    pcn = {"pc-g0-incremental": "incremental", "pc-g1-plan-act": "plan, then act", "pc-g2-gate-act": "feasibility gate"}
    pcf = {tuple(key.split("/")): (k * d["usd_per_task"], 100 * d["success"]) for key, d in PCJ["per_configuration"].items()}
    pc_off = {("gpt-6-luna", "pc-g0-incremental"): (-8, -12, "left"), ("gpt-6-luna", "pc-g1-plan-act"): (-8, 12, "left"), ("gpt-6-luna", "pc-g2-gate-act"): (9, 0, "left"),
              ("gpt-6.1-terra", "pc-g0-incremental"): (10, -15, "left"), ("gpt-6.1-terra", "pc-g1-plan-act"): (9, 2, "left"), ("gpt-6.1-terra", "pc-g2-gate-act"): (-14, -16, "right")}
    for (m, g), (x, yv) in pcf.items():
        c.plot(x, yv, "o", ms=8, mfc=TEAL if m == "gpt-6-luna" else LAV, mec=D_TEAL if m == "gpt-6-luna" else D_LAV, mew=1.3, zorder=3)
        ox, oy, ha = pc_off[(m, g)]
        c.annotate(f"{short[m]}, {pcn[g]}", (x, yv), xytext=(ox, oy), textcoords="offset points", fontsize=7.6, fontweight="normal", ha=ha, va="center")
    pcc = PCJ["cascade_executed_outcome"]
    c.plot(k * pcc["usd"], 100 * pcc["success"], "*", ms=18, mfc=HI, mec=HI_EDGE, mew=1.3, zorder=6, label="outcome-gated cascade")
    c.plot(k * pcc["random_same_share_usd"], 100 * pcc["random_same_share_success"], "X", ms=9.5, mfc=D_GREY, mec=INK, mew=1.0, zorder=5, label="random escalation, same share")
    NUM["fig8_plancraft"] = {"source": "results/summary/pc_panel.json", "fixed": {"/".join(key): [round(v[0], 2), round(v[1], 1)] for key, v in pcf.items()},
                             "outcome_gated_cascade": [round(k * pcc["usd"], 2), round(100 * pcc["success"], 1)],
                             "random_same_share": [round(k * pcc["random_same_share_usd"], 2), round(100 * pcc["random_same_share_success"], 1)],
                             "escalated_share": round(100 * pcc["escalated_share"], 1)}
    c.set_xlabel("Cost per 1,000 tasks (USD)")
    c.set_ylabel("Tasks solved (%)")
    c.set_xlim(0, 5.3)
    c.set_ylim(40, 128)
    c.set_yticks(range(40, 101, 20))
    c.legend(loc="upper center", fontsize=7.6, labelspacing=0.4, ncol=2, columnspacing=1.0)
    c.set_title("(c) PlanCraft: model and graph options")
save(fig, "fig8_cost_and_success")

# ============================================================================== Figure 9: every graph and the baselines
fig = plt.figure(figsize=(11.2, 7.4 if PC else 5.6))
gs9 = fig.add_gridspec(2 if PC else 1, 2, wspace=0.42, hspace=0.42, width_ratios=[1.15, 1], height_ratios=[6, 5] if PC else None)
a, b = fig.add_subplot(gs9[:, 0]), fig.add_subplot(gs9[0, 1])
COL = {"gpt-6-luna": (TEAL, D_TEAL), "gpt-6.1-terra": (LAV, D_LAV)}
h = 0.38


def hbars(ax, names, vals, notes, xlim):
    """vals[model] = list of rates (0..1); notes[model] = list of strings printed after the value."""
    yy = np.arange(len(names))[::-1]
    for mi, (m, _) in enumerate(MODELS):
        for i, v in enumerate(vals[m]):
            if not np.isfinite(v):
                continue
            y0 = yy[i] + (0.5 - mi) * h
            ax.barh(y0, 100 * v, h * 0.92, color=COL[m][0], edgecolor=COL[m][1], linewidth=1.0, zorder=2)
            ax.text(100 * v + 1.2, y0, f"{ru(100 * v)}" + (f"  ({notes[m][i]})" if notes[m][i] else ""), va="center", fontsize=7.8, fontweight="normal")
    ax.set_yticks(yy)
    ax.set_yticklabels(names, fontsize=8.8)
    ax.set_xlim(0, xlim)
    ax.tick_params(axis="y", length=0)


names = rows + ["Random graph", "Best graph per repository\n(hindsight)", "Repaired by any stored run\n(coverage)"]
vals, notes = {}, {}
for m, _ in MODELS:
    res, tok, repo = SWE[("confirm_visible", m)]
    v = [cell(res, repo, g) for g, _ in GRAPHS]
    n = [f"{np.mean(tok[g]) / 1000:.0f}k tokens" for g, _ in GRAPHS]
    tasks = sorted(repo)
    per = np.array([[np.mean(res[g][t]) if t in res[g] else np.nan for t in tasks] for g, _ in GRAPHS])
    rp = np.array([repo[t] for t in tasks])
    best_repo = np.mean([np.nanmax([np.nanmean(per[gi][rp == r]) for gi in range(len(GRAPHS))]) for r in REPOS])
    vals[m] = v + [float(np.mean(v)), float(best_repo), float(np.mean(np.nanmax(per, axis=0) > 0))]
    notes[m] = n + ["", "", ""]
NUM["fig9_swe"] = {"source": "results/raw/confirm_visible", "rows": names, **{m: [round(100 * x, 1) for x in vals[m]] for m, _ in MODELS}}
hbars(a, names, vals, notes, 128)
a.axhline(2.5, color="#9aa0a8", lw=1.0, ls=(0, (4, 3)))
for lab in a.get_yticklabels():
    if lab.get_text() in check_rows:
        lab.set_color(HI_EDGE)
a.set_xticks(range(0, 101, 20))
a.set_xlabel("Tasks repaired (%)")
a.set_title("(a) SWE-smith, tests visible, 81 tasks")
fig.legend(handles=[Patch(fc=COL[m][0], ec=COL[m][1], label=n) for m, n in MODELS], loc="upper center", fontsize=8.6, ncol=2, bbox_to_anchor=(0.5, 1.0))
names = [n for _, n in AWG] + ["Per-task choice, new run", "Per-task choice,\nboth models, new run", "Best graph per task\n(hindsight)"]
vals, notes = {}, {}
for mi, (m, _) in enumerate(MODELS):
    use = [3 * mi, 3 * mi + 1, 3 * mi + 2]
    v = [float(Y[i].mean()) for i in use]
    n = [f"{T[i].mean() / 1000:.0f}k tokens" for i in use]
    vals[m] = v + [sh[short[m]][2], sh["all"][2] if mi == 1 else np.nan, float(Y[use].mean(axis=2).max(axis=0).mean())]
    notes[m] = n + ["", "", ""]
NUM["fig9_aw"] = {"source": "results/raw/aw_challenge", "rows": names, "gpt-6-luna": [None if not np.isfinite(x) else round(100 * x, 1) for x in vals["gpt-6-luna"]],
                  "gpt-6.1-terra": [round(100 * x, 1) for x in vals["gpt-6.1-terra"]], "note": "row 5 is one value for both models together, drawn on the terra bar"}
hbars(b, names, vals, notes, 128)
b.axhline(2.5, color="#9aa0a8", lw=1.0, ls=(0, (4, 3)))
b.set_xticks(range(0, 101, 20))
b.set_xlabel("Tasks completed (%)")
b.set_title("(b) AppWorld, 417 tasks")
if PC:
    c = fig.add_subplot(gs9[1, 1])
    names = [n for _, n in PCG] + ["Per-task choice, new run", "Best graph per task\n(hindsight)"]
    vals, notes = {}, {}
    for m, _ in MODELS:
        pcm, ptc = [PCJ["per_configuration"][f"{m}/{g}"] for g, _ in PCG], PCJ["per_task_choice"][m]
        vals[m] = [d["success"] for d in pcm] + [ptc["per_task_on_new_run"], ptc["hindsight_per_task"]]
        notes[m] = [f"{d['tokens'] / 1000:.0f}k tokens" for d in pcm] + ["", ""]
    NUM["fig9_plancraft"] = {"source": "results/summary/pc_panel.json", "rows": names, **{m: [round(100 * x, 1) for x in vals[m]] for m, _ in MODELS}}
    hbars(c, names, vals, notes, 128)
    c.axhline(1.5, color="#9aa0a8", lw=1.0, ls=(0, (4, 3)))
    c.set_xticks(range(0, 101, 20))
    c.set_xlabel("Tasks solved (%)")
    c.set_title(f"(c) PlanCraft, {PCJ['tasks']} tasks")
save(fig, "fig9_graphs_and_baselines")



def paired(m, drop):
    """Check-and-retry minus plain loop, tests visible, paired over tasks (runs averaged within task), task bootstrap."""
    res, _, repo = SWE[("confirm_visible", m)]
    tasks = [t for t in sorted(repo) if repo[t] not in drop and t in res["h01_react"] and t in res["h04_check_retry"]]
    d = np.array([np.mean(res["h04_check_retry"][t]) - np.mean(res["h01_react"][t]) for t in tasks])
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return {"tasks": len(d), "delta": round(100 * d.mean(), 1), "ci": [round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)]}


NUM["swe_check_minus_plain_visible"] = {m: {"all": paired(m, ()), "without_parso_and_funcy": paired(m, ("parso", "funcy"))} for m, _ in MODELS}
NUM["hosted_swe_scored_runs"] = {f"{c}/{m}": sum(len(x) for g in SWE[(c, m)][0].values() for x in g.values()) for c in ("confirm_visible", "confirm_hidden") for m, _ in MODELS}
NUM["hosted_swe_scored_runs"]["total"] = sum(NUM["hosted_swe_scored_runs"].values())
print(json.dumps({k: NUM[k] for k in ("swe_check_minus_plain_visible", "hosted_swe_scored_runs")}, indent=1))
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
print(json.dumps({k: v for k, v in NUM.items() if k != "fig8_panel"}, indent=1)[:6000])
print("checks: terra visible plain/check", round(100 * cell(*SWE[("confirm_visible", "gpt-6.1-terra")][::2], "h01_react"), 1),
      round(100 * cell(*SWE[("confirm_visible", "gpt-6.1-terra")][::2], "h04_check_retry"), 1),
      "| aw per-task new run luna/terra/all", [round(100 * sh[t][2], 1) for t in ("luna", "terra", "all")])
