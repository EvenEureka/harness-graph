# Adaptive Graph Harness Optimization for LLM Agents: Where Do the Gains Come From?

Project page: <https://eveneureka.github.io/harness-graph/> · Technical report: [`report/main.pdf`](report/main.pdf) · Protocol of the prospective test: [`AGENTS.md`](AGENTS.md)

![Where harness gains come from](report/figures/fig1_where_gains_come_from.png)

- We evaluate three increasingly adaptive forms of harness-graph optimization (static graph search, pre-run per-task
  routing, mid-run trajectory switching) under one out-of-sample rule: every graph choice is scored on tasks,
  repositories or runs that did not inform it.
- Across 29,049 SWE-smith trajectories, 17,514 AppWorld runs and 6,318 PlanCraft runs, the tested within-model graph-selection procedures show no detectable gain
  in repair or task success over simple fixed baselines such as a two-node check-and-retry loop.
- Large measured gains come from other design choices: executed-test feedback, call budget, selection and escalation
  across models, and ending a run once a check passes.

Each bar in the figure is one paired comparison with its 95% bootstrap interval. The bars come from different
experiments and task pools; the two starred bars are replays of stored runs.

## Main results

| Comparison | Setting | Result (points, 95% interval) |
|---|---|---|
| Check-and-retry vs. plain loop, tests visible | 81 tasks, two hosted models | +23.5 [14.8, 32.5]; +13.6 [7.0, 20.6] |
| Searched graph vs. check-and-retry | 900 fresh SWE-smith tasks | +0.2 [−1.3, 1.7] |
| Pre-run router vs. fixed graph | 232 held-out tasks | 0.0 [−1.7, 1.7] |
| Frozen mid-run controller vs. always continuing | 250 tasks, 7 unseen repositories | −1.6 [−3.2, −0.4] |
| Reset vs. continue at call 40 | 199 tasks, 80-call cap | −5.0 [−10.0, −0.5] |
| Per-task graph choice, scored on a new run | AppWorld, one model | −0.6 [−2.2, 1.3]; +0.5 [−1.0, 2.5] |
| Pass/fail test check vs. unconditional retries | 200 tasks | +14.8 [10.3, 19.5] |
| Failure diagnostics on top of pass/fail | 200 tasks | +7.3 [3.0, 11.5] |
| Check-and-retry vs. plain loop on withheld tests | 240 tasks | +9.6 [5.2, 14.0] |
| 100 calls vs. 50 calls, same runs | 200 tasks | +8.5 [5.8, 11.5] |
| Per-task choice across two models, new run | AppWorld | +2.7 [0.6, 5.3] |
| Large vs. small model, same graph | 117 PlanCraft tasks | +40.2 [33.0, 47.3] |
| Per-task graph choice, small model, new run | 117 PlanCraft tasks | +1.1 [−1.1, 4.6] |

Prospective mid-run test (250 tasks from seven repositories held out of all earlier agent runs):

| Policy at call 20 | Repair | Mean calls | Mean tokens |
|---|---|---|---|
| Always continue | 85.6% | 31.0 | 353k |
| Frozen controller | 84.0% | 31.3 | 345k |
| Always reset with digest | 71.6% | 34.9 | 286k |
| Always fork-join | 68.0% | 39.1 | 266k |

Both registered endpoints were missed, and the audit record marks Gate 4 as failed on one item (no uniform call cap
matches the controller's mean calls). Details are in Appendix A of the report and in `artifacts/audit_gates.json`.

Cost results from stored-run replays: a judge-gated cascade from a cheap model to a strong one reaches 80.4% against
82.3% task success at 75.6% of the cost on AppWorld, and a scheduled test check that ends a run on a pass saves up to
8.8% of calls and 15.0% of tokens with the repair rate unchanged.

## Repository layout

| Path | Contents |
|---|---|
| `report/` | the report (`main.tex`, `body.tex`, `main.pdf`), its figures, and `figures/numbers.json` with the source file of every plotted number |
| `artifacts/` | the prospective test: `split.json` (repository split), `controller.pkl` and `frozen_config.json` (frozen before the test), `audit_gates.json` (gate verdicts with hashes) |
| `results/summary/` | one JSON file per analysis; every number in the report and figures is read from here |
| `scripts/make_report_figures.py` | draws the report figures and the main results table from `results/summary/` |
| `scripts/make_matrix_figures.py` | draws the graph-by-task-group heat map, the cost figure and the baseline bars from the stored runs (`results/raw/`, not in the repository); numbers in `report/figures/extra/numbers.json` |
| `scripts/rb_*.py` | mid-run switching: runs, analysis, scheduled-check replay, late checkpoint |
| `scripts/e1_*.py`, `e2_analysis.py`, `a1_*.py` | withheld-test control, check-and-retry ablation, budget extension |
| `scripts/aw_*.py` | AppWorld runs, per-task choice, judge and cascade |
| `scripts/pc_*.py`, `harness_graph/plancraft/`, `graphs_pc/` | PlanCraft: runner, three graphs, analysis |
| `harness_graph/` | graph format and engine, the 3,600-graph grammar, search procedures, routers, the mid-run subgraphs (`routeb.py`), SWE-smith containers and grader |
| `graphs*/` | graph definitions (YAML): hand-designed graphs, the 32-graph panel, the graphs of each experiment |
| `data/` | task lists and splits |
| `refine-logs/EXPERIMENT_PLAN.md` | the full protocol record, including earlier stages and deviations |
| `site/page.template.html`, `scripts/build_page.py`, `docs/` | the project page: template, build script that fills every number from `results/summary/`, built page |
| `tests/` | unit tests and container integration tests |

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                                   # container tests are skipped without Apptainer and task images
python scripts/enumerate_space.py           # size of the graph space and the static checks on every graph
python scripts/make_report_figures.py       # figures and results table from results/summary/
python scripts/rb_analysis.py eval          # prospective test read-out (needs the raw run records)
cd report && bash build.sh                  # the PDF
```

Running agent episodes needs Apptainer, the SWE-smith task images and an OpenAI-compatible endpoint
(`scripts/run_grid.py`, `scripts/rb_run.py`). AppWorld data are not redistributed here. The job files of the cluster
this was developed on are not part of this repository.

## License

MIT.
