# Experiment plan v3 — search and pre-run selection over harness graphs (2026-11-17)

Supersedes the Part 2 (NL2Repo, multi-agent) plan, which was parked on 2026-11-16 (see REVIEW_PART2.md, REVIEW_PART2_R2.md).
Reviews: REVIEW_V3_FOUR_WORDS.md (design), REVIEW_V3_PROTOCOL.md (this protocol; Codex thread 01a1ea38, GO WITH CHANGES).

**Questions.** (1) Does budgeted search over the graph grammar return a graph that beats check-and-retry (h04) on
unseen tasks? (2) Which search method recommends better graphs at equal budget? (3) Does choosing the graph from
pre-run observables beat one fixed graph?

**Fixed.** Model Qwen3.8-27B, thinking off (premise run: thinking on gave no detectable gain and ran 6-7x slower).
SWE-smith bug-fix tasks, tests visible to the agent (primary) and hidden (secondary). Every graph: at most 50 model
calls; 3,600 s soft deadline (checked before each model call; episodes that ran past it are reported).
Splits: data/v2/search.jsonl 188, select.jsonl 56, confirm.jsonl 232 (112 old repositories + 120 from three
untouched ones). The 108 tasks used before 2026-11-16 are search data only.

| Stage | What runs | Episodes | Status |
|---|---|---|---|
| 1 Panel table | 32 graphs (graphs_panel/, seed 0: h01, h04, 30 drawn at random, 16 with the enforced check) x 188 search tasks x 1 rollout, visible tests. Second rollout if GPU time allows (preferred over more graphs). | 6,016 | done 11-18 09:08: 6,016 scored after the one engine-error cell was rerun (job 1772775) |
| 2 Panel methods, replay | uniform, successive halving, Thompson, linear Thompson on the table; budgets 64..1024; 300 task splits (search on one half, score on the other); successive halving run separately per budget; no stored episode handed out twice while unused ones remain, reuse share reported. Primary number: held-out value of the recommendation. | 0 | done on 187 tasks 11-18 (kept as ..._187tasks.json) and on 188 tasks 11-18 14:37 |
| 3 Whole-grammar search, live | local search from the plain loop, one variable per step, paired batches of 16 tasks, acceptance on the current batch only; random next change vs change proposed from failure reasons; B = 512, 5 seeds each. Engine-error retries are not charged and are reported. | 5,120 | done 11-19 11:34: ten runs, 512 scored episodes each, 0 engine errors, 0 past the deadline (results/summary/live_search.json) |
| 4 Selection | one final B = 512 replay run per panel method on all 188 search tasks (seeds fixed beforehand: 0) + every live result + h01 + h04, on the 56 select tasks x 2 rollouts. Searched graph = highest select mean; ties -> fewer model calls. If h04 wins, the primary contrast is zero by construction and is reported as such. | <= 1,800 | done 11-19 15:01: 14 graphs, 1,568 scored episodes, 0 engine errors; searched graph g-p0-fn-t0-vn-kref2-c0-scom (results/summary/selection.json) |
| 5 Confirmation | h01, h04, searched graph on 232 confirm tasks x 2 rollouts, visible; the same three, 1 rollout, hidden. | 2,088 | done 11-19 20:15: 2,088 scored episodes, 0 engine errors; primary +0.6 [-1.3, +2.8] (results/summary/confirmation.json) |
| 6 Routing | portfolio = the graphs measured in both conditions on search and confirm tasks (the three above; six if time allows). Fit FixedBest, RuleRouter[tests_visible], FeatureRouter on search tasks, freeze before stage 5, score on confirm tasks. | <= 1,500 extra | done 11-19 20:15: policies frozen in 8f0fd57, scored on 464 units (results/summary/routing_confirm.json) |

**Analysis (frozen).** Rollouts averaged within task; paired task bootstrap preserving the repository mix; 95%
intervals. Primary contrast: searched graph - h04, visible tests. Smallest effect of interest 5 points. "Better" if
the lower bound > 0; "no gain of 5+" if the upper bound < 5 (both can hold); otherwise inconclusive. Detectable
with 80% power: roughly 4.5-9 points. Secondary: h04 - h01; each contrast within old and within new repositories
(detectable 6-13 points; three new repositories support claims about those three only); cost of all three graphs;
FeatureRouter and RuleRouter each minus FixedBest, and FeatureRouter - RuleRouter.

**Wording limits.** Replay results describe a finite table: "best" is the highest observed mean and is noisy; split
intervals are not sampling intervals. Guided vs random local search tests the whole hand-written remedy table (which
proposes the enforced check first for wrong submissions) and uses grader labels during search; it does not show that
diagnosis as such causes a gain. A null result concerns the selected graph and the tested budgets, not the grammar.

**Deviations and clarifications (recorded 2026-11-18; judged in REVIEW_STAGE12_RESULTS.md).**
1. Stage 1: 1,339 episodes were completed at 28 concurrent episodes per GPU, which saturated the model server's cache.
   58 of them ended on the time limit; these were moved to results/raw/search_table/discarded_wall_time.jsonl and run
   again at 16. The other 1,281 were kept. Owed: rerun an outcome-independent stratified sample of the kept cells at 16.
2. Stage 1: one episode crashed the engine (the model put a null byte in a shell command). The record is in
   results/raw/search_table/discarded_engine_error.jsonl; the cell is rerun. From commit 765488f such a command
   returns an error message to the agent. The stage 3 jobs started before the fix count such a crash as an engine
   error (retried, not charged); jobs started after it do not crash.
3. Replay hands out unused stored episodes first within a graph-task cell, not across the table; a replay budget counts
   table draws, not fresh episodes.
4. Stage 4's panel candidates come from one standalone B = 512, seed 0 call per method on all 188 tasks, not from the
   512 checkpoint of a longer run.
5. Seven table episodes ran past 3,600 s; all ended on the model-call limit and are kept.

**Stage 4 execution (frozen 2026-11-19, after the searches ended and before any episode on the selection tasks;
reviewed in REVIEW_STAGE4_EXECUTION.md).**
6. Candidates: graphs_select/candidates.json, 14 graphs after merging (h01; h04, also the linear Thompson pick; the
   uniform pick; one graph picked by both successive halving and Thompson; ten live recommendations, all different).
   14 x 56 x 2 = 1,568 episodes. No candidate, seed or rerun is added after outcomes are seen.
7. Run: rollout 0 of every cell in one GPU job and rollout 1 in another, 16 concurrent episodes per GPU, same server
   settings as the table. A scored episode is never rerun, whatever its exit reason; an episode that ended in an
   engine error is rerun by resuming the same job, the failed record stays in the file and the count is reported.
8. Selection: scripts/select_graph.py. Exactly one scored episode per cell of the expected model, else it stops.
   Highest mean; ties -> fewer model calls per episode -> first graph name in alphabetical order.
9. Question (2) for the two live methods is answered on the selection tasks by one designated contrast: per task, the
   mean resolve rate over the five graphs a method recommended (seeds 0-4, one vote per run even if two runs name
   the same graph), guided minus random; paired bootstrap over tasks inside repositories, 4,000 replicates, seed 0,
   95% percentile interval. Wording: "for these five seeds per method"; the interval does not cover rerunning the
   searches with new seeds. The first step of a guided run has no failure reasons yet and is drawn like a random
   step, so run k of both methods starts with the same candidate; the contrast compares the two complete procedures
   and is not attributed to diagnosis. Every other comparison on the selection tasks (each candidate against h04 or
   h01, panel picks, the maximum over candidates) is descriptive; the maximum is not a simultaneous bound. Panel
   replay budgets count stored draws and are not equated with fresh live episodes.

## Stage 5-6 execution (frozen 2026-11-19 after stage 4, before any confirmation task was run)

Checked by Codex (thread 01a1f4aa; record in REVIEW_STAGE4_RESULTS.md): go with the changes below, all made first.

10. **Portfolio.** Three graphs: h01 `g-p0-fn-t0-vn-k0-c0-snon`, h04 `g-p0-fn-t0-vn-kcon2-c0-snon`, searched
    `g-p0-fn-t0-vn-kref2-c0-scom`; YAML in `graphs_confirm/` (identical to the files used in stage 4). Six graphs
    are not attempted.
11. **Stage 6, search side.** The three graphs x 188 search tasks x 1 rollout with hidden tests, two GPU jobs
    (`data/v2/search_a.jsonl`, `search_b.jsonl`), 16 concurrent episodes. The visible-test fit data are the rows of
    the three graphs in the stage-1 table (1 rollout; they include episodes run at 28 concurrent and replaced
    time-limit episodes, a qualification that stays). `scripts/route_eval.py fit` with `--visible-seeds 0
    --hidden-seeds 0` must find exactly one scored record in each of 1,128 cells (376 task-condition units).
    Policies: FixedBest, RuleRouter[tests_visible], FeatureRouter (ridge 3, the features in
    `harness_graph/router.py`, ties as coded), cost weight 0. The two conditions weigh equally after rollouts are
    averaged inside a task and condition. `results/summary/router_frozen.json` records the hashes of its inputs
    and the code version; it is committed before stage 5 starts and never refitted.
12. **Stage 5 schedule.** 232 confirmation tasks; visible rollout 0 in one GPU job and visible rollout 1 in
    another, then hidden rollout 0 as two jobs on `data/v2/confirm_a.jsonl` / `confirm_b.jsonl` (116 + 116,
    alternating inside repositories). At most two GPUs, 16 concurrent episodes, `GRAPHS=graphs_confirm`, thinking
    off, 50 model calls. Engine errors are rerun by resuming the same job; a scored episode is never rerun. A
    container image that cannot be pulled is an infrastructure failure: retry unchanged; if it stays unavailable,
    stop and write a protocol amendment (no task is dropped or replaced silently). Scored episodes that ended on
    the deadline or ran past it are kept and counted.
13. **Completeness.** Before scoring, `harness_graph.analysis.audit_cells` reads the stored records before
    duplicates are merged: 2,088 cells (464 task-condition units), exactly one scored record of the model in each,
    no scored record outside them. `--allow-incomplete` is not used.
14. **Analysis.** `scripts/confirm_analysis.py`, written and tested before any confirmation episode existed
    (`scripts/contrasts.py` is not used: its bootstrap is not stratified). Visible rollouts 0 and 1 are averaged
    inside a task; hidden uses rollout 0; a task is redrawn with both conditions together, inside its repository;
    4,000 replicates, seed 0, percentile 95% intervals. Primary: searched - h04, visible, all 232 tasks, each task
    once. Verdicts reported independently: lower bound > 0; upper bound < 0.05. Subgroups: 112 tasks of the eight
    repositories that also supplied search tasks (funcy, typeguard, sqlparse, arrow, soupsieve, pypika, glom,
    deepdiff) and 120 tasks of the three that did not (marshmallow, oauthlib, jinja).
15. **Routing score.** `scripts/route_eval.py score` with `--visible-seeds 0:1 --hidden-seeds 0`, 4,000 replicates,
    seed 0, on the same files as item 14.

## Stage 5-6: done 2026-11-19 20:15; deviations and additions

- 2,088 episodes, one scored record per cell, no engine error, no deadline overrun, nothing rerun. Results:
  `results/summary/confirmation.json`, `results/summary/routing_confirm.json`; Codex verdicts in
  `REVIEW_STAGE56_RESULTS.md`.
- Deviation from item 12: the hidden job on `confirm_a` started 5 minutes before visible rollout 1 ended (each hidden
  job was held behind one visible job). Two GPU jobs at any time; the episodes are independent of the order.
- Exploratory, added after the results were seen: `scripts/confirm_interaction.py` (a contrast with visible tests minus
  the same contrast with hidden tests) -> `results/summary/confirmation_exploratory.json`. Not a frozen contrast.


## C1: one confirmatory test of an exploratory subgroup observation (written 2026-11-20, before any C1 task was run)

Origin. After stages 5-6, an exploratory split by injection strategy (`scripts/spec_gap.py`, not pre-specified, four
overlapping groups looked at, intervals pointwise and unadjusted) showed the selected graph ahead of check-and-retry on
combine-strategy tasks with visible tests: +8.1 points on 31 confirmation tasks (five tasks better, none worse, in three
repositories), 0 on 9 selection tasks, +6.2 [2.5, 11.3] pooled. On single-function-strategy tasks (209) the difference
was 0.0 [-1.7, 1.7]. C1 tests this one observation on fresh tasks. Codex review: `REVIEW_NEXT_PHASE.md`.

16. **Hypothesis.** On combine-strategy tasks with visible tests, the selected graph `g-p0-fn-t0-vn-kref2-c0-scom`
    repairs more tasks than check-and-retry `g-p0-fn-t0-vn-kcon2-c0-snon`. The graphs are the YAML files of
    `graphs_confirm/`, unchanged (their hashes are recorded by the analysis). Nothing is searched, tuned or re-selected.
17. **Population and pool** (`scripts/make_c1_pool.py`; no rule looks at an agent outcome). SWE-smith tasks with
    strategy exactly `combine_module` or `combine_file`, an issue text, gradable, at least one failing test, every
    listed test (failing and passing) in a test file, from repositories whose name (any revision) appears in no task
    file of this project and that have at least 60 such tasks. The repositories are put in a random order (seed 0)
    and probed in that order by one job, one repository at a time. A repository is accepted if (1) its image can be
    pulled and a workspace set up, (2) the full suite of the healthy repository finishes (tests may fail) in under
    120 s (unrounded) with nothing else running in the probe job, (3) at least 40 of up to 90 randomly drawn tasks pass
    both grader controls: the reference fix applies, does not time out and resolves; on the unchanged repository the
    run does not time out, the defect applies and at least one failing test is observed to fail or error. An accepted
    repository gives min(60, passing) randomly drawn tasks; repositories are added in the random order until 900 tasks;
    the last one is cut at random. An exception inside a control is retried once for that task and then counts as a
    failed control; a repository that fails step (1) is probed once more with the same candidates; the probe log is
    append-only. The inputs of the random draws (dataset file hashes, exclusion list, repository order, candidate ids,
    NumPy version, rules) are written to `data/c1/pool_inputs.json` before the first probe and checked by every later
    step; the registry digest of every image is recorded.
    The pool is therefore a repository-capped sample of computationally tractable, grader-validated combine-strategy
    tasks from unused repositories with enough such tasks; its strategy proportions are whatever this sampling gives
    and are reported. A suite under 120 s alone does not guarantee that a check finishes inside its 300 s limit under
    16 concurrent episodes; such runs are kept and counted.
    Sample size: the target is 900 tasks; feasibility may reduce the sample to at least 600 from at least 10
    repositories (below that C1 is not run, and that is reported). Sample size is determined before agent outcomes
    are available. The fallback reduces precision and power; inconclusive results remain possible. (Planning
    approximation with variance 0.10 of the task-averaged paired difference: power for a three-point effect about 81%
    at 900 tasks and 64% at 600.)
18. **Runs.** Qwen3.8-27B, thinking off, 50 model calls, deadline 3,600 s, 16 concurrent episodes per GPU, at most two
    GPU jobs, visible tests. Job A: rollout 0 of the selected graph and check-and-retry, their episodes interleaved.
    Job B: rollout 1 of the same two graphs. Job C: rollout 0 of the plain loop, started after job A (secondary; it
    runs later than the episodes it is compared with). Engine errors are rerun by resuming the same job; a scored
    episode is never rerun; an image that cannot be pulled at run time is retried unchanged, and a task is never
    dropped or replaced silently. If required cells cannot be completed there is no confirmatory verdict: no
    complete-case decision. Episodes that end on the deadline or run past it are kept and counted. No interim analysis
    of any contrast: until every cell is complete only counts of stored records and engine errors are looked at.
    Before the first episode `data/c1/manifest.json` records the hashes of the pool file, the three graph files and
    the analysis script, the code version, the model snapshot and the image digests.
19. **Completeness.** `audit_cells`: exactly one scored record per (graph, task, rollout) cell (two rollouts for the
    selected graph and check-and-retry, one for the plain loop), none outside.
20. **Analysis** (`scripts/c1_analysis.py`, written and tested before the first C1 episode). Rollouts are averaged
    inside a task. Primary contrast: selected - check-and-retry, all C1 tasks, each task once; tasks redrawn inside
    repositories, 4,000 replicates, seed 0, 95% percentile interval. Verdicts, reported independently:
    lower bound > 0 -> the selected graph is better on the sampled repository mixture under these eligibility and
    execution rules; lower bound > 0.05 -> a gain above five points; upper bound < 0.05 -> a five-point gain is
    excluded; otherwise inconclusive about five points. If the lower bound is not above 0 this line of work stops;
    that is an operational stop, not a claim of no effect.
    Secondary, descriptive: check-and-retry rollout 0 - plain loop rollout 0, task by task (same bootstrap); model
    calls and tokens of the primary pair (equal call caps are not matched cost); the primary contrast by strategy and
    by repository; the primary contrast with repositories redrawn with replacement and all tasks of a drawn repository
    kept (task-weighted mean, 4,000 replicates, seed 0); the primary contrast with each repository left out in turn.
21. **Scope of a positive result.** It supports this fixed graph on combine-strategy tasks of the sampled repositories
    with visible tests. It is not evidence for routing, for other strategies, or for hidden tests. Whatever the
    outcome, the sequence (stages 1-6, the exploratory split, C1) is reported.

Amendments to the design first reviewed (all made before any C1 probe or episode; Codex check GO WITH CHANGES,
`REVIEW_NEXT_PHASE.md`): repositories need 60 instead of 120 population tasks and give up to 60 tasks each, because
only 18 unused repositories reach 120 and several of those are too heavy; fallback to at least 600 tasks; the plain
loop gets one rollout instead of two; stricter negative control, append-only retries, pinned inputs, image digests,
exclusion by repository name at any revision.

Run-layout change, 2026-11-20 22:42 (made while jobs A and B were running, with only record counts and engine
errors looked at): job C (plain loop, rollout 0) was split into two jobs over the odd and even lines of
`data/c1/confirm.jsonl` (`confirm_a.jsonl`, `confirm_b.jsonl`, 450 tasks each), one behind job A and one behind
job B, so that both GPUs are used. Same graph file, same settings, same cells; the analysis reads four files and
still audits every cell against the full task file. Also recorded: the task file was committed about eight minutes
after the first episode started; its hash was written to `data/c1/manifest.json` before the first episode and
matches the committed file.

C1 result, 2026-11-21: all 4,500 cells scored, no engine errors. selected - h04 = +0.2 points [-1.3, +1.7]
(80 better / 75 worse of 900): superiority not established, five-point gain excluded. h04 - h01 (rollout 0) =
+24.2 points [20.9, 27.3]. By the rule in item 20 this line stops. 15 episodes ran past the deadline (9 h04,
6 selected) and were kept. Disclosed: four per-episode outcomes were seen by accident in the first health check;
nothing was changed afterwards. File: `results/summary/c1.json`.


## P1: can a generated check tell wrong patches from correct ones? (premise test, written 2026-11-21 before any generator run)

Why: stage 5, stage 6 and C1 found no gain beyond check-and-retry among graphs that reuse the supplied tests. With
hidden tests most unsolved runs end with a wrong patch submitted. The next mechanism is a check the graph writes
itself. Before any repair experiment, P1 measures the check alone. P1 uses the 188 search tasks (development
tasks); nothing held out is touched. A pass here is a premise, not a result about repair.

22. Generator G1, a frozen graph with two nodes (Qwen3.8-27B, thinking off, at most 30 model calls, hidden-test
    workspace: defect applied, files with the failing tests removed):
    - node `write_check`: an agent conversation (at most 15 commands per visit). It reads the issue and the
      repository and writes `/tmp/hg_check.py`, which must print `HG_CHECK: PROBLEM_PRESENT` and exit with status 1
      while the reported behaviour is wrong, and print `HG_CHECK: FIXED` and exit with status 0 once it is right. It
      may not change the repository. Returns `done` (finish command) or `step_cap`.
    - node `validate_check`: a program. It puts the repository back to its initial state, runs the script (120 s),
      and returns `valid` if the script exits with 1 and its last marker line is `PROBLEM_PRESENT`, else `invalid`,
      writing the reason (no script, crashed, says FIXED on the unrepaired code, timed out) into the feedback.
    - edges: `write_check` -> `validate_check` on `done` or `step_cap` (carries nothing; the script is a file);
      `validate_check` -> END on `valid`; `validate_check` -> `write_check` on `invalid` (the feedback text is added
      to the conversation), at most once.
    A (task, seed) whose last validation is not `valid` has no check. The gold fix, the tests and stored patches
    are never shown to the generator and never used to pick or filter its scripts.
23. Runs: 188 tasks x generation seeds 0 and 1 = 376 generator episodes. Pipeline debugging uses 8 selection tasks
    (first 8 of a seed-0 shuffle of `data/v2/select.jsonl`), not the 188. At most two generator versions are ever
    evaluated on the 188 tasks: G1, and one revision G2 only if G1 fails; both are reported. If G2 fails the
    generated-check line stops.
24. Trees a check is run on (program only, fresh hidden-test workspace each, 120 s, the candidate patch applied
    with test and test-runner files left out as the grader does):
    - unrepaired: the defect, no patch;
    - reference: the healthy repository;
    - correct alternatives: stored model patches the grader accepted, distinct, at most 3 per task (hidden-run
      patches first, the rest drawn with seed 0);
    - wrong, primary pool: stored model patches from hidden-test runs that the agent ended itself and the grader
      rejected with a complete grade (189 patches on 102 tasks);
    - wrong, secondary pool: other rejected hidden-run patches and up to 3 rejected visible-run patches per task
      (198 patches on 80 tasks).
    The pool is `data/p1/patches.jsonl` (`scripts/p1_patches.py`), fixed before any generator run.
    A check accepts a tree if it exits with 0 and its last marker line is `FIXED`; anything else (problem present,
    crash, time-out) is a rejection, with the reason recorded. A patch that does not apply is left out and counted.
25. Measures (tasks redrawn inside repositories, 4,000 replicates, seed 0; a task's value is the mean over its
    seeds and patches):
    - validity: share of (task, seed) with a check;
    - detection, primary: share of (task, seed, primary wrong patch) rejected; no check counts as not rejected;
    - false rejection of the reference: among (task, seed) with a check, share that reject the healthy repository;
    - false rejection of correct alternatives: among (task, seed, correct patch) with a check, share rejected.
    Secondary: detection on the secondary pool; all of the above by issue-audit label (full / partial / not
    audited), by strategy family, and by whether the wrong patch leaves target tests failing; agreement of the two
    seeds; model calls and tokens per generator episode.
26. Rule, on point estimates, intervals reported: P1 passes if detection >= 30%, false rejection of the reference
    <= 2% and false rejection of correct alternatives <= 5%. Pass -> design the repair comparison (P2: hidden tests,
    check-and-retry with and without the generated check, matched total inference budget, reviewed before any
    run). Fail -> G2 or stop, as in item 23.
27. Scope: P1 says how well this generator's checks separate stored patches of this model on these tasks. It does
    not say that enforcing the check repairs more bugs, and a pass on development tasks needs fresh tasks later.

P1 amendments after the design check (Codex: GO WITH CHANGES; all made before any generator run on the P1 tasks;
record in REVIEW_P1_DESIGN.md). Where they differ from items 22-26 above, these hold.

- Check format and verdict. The generated file defines `check()` with plain `assert` statements and begins with a
  comment block `# ISSUE -> ASSERTIONS`. A trusted runner (text in `harness_graph/gencheck.py`), not the generated
  file, decides: `fixed` if `check()` returns; `problem_present` if an `assert` written in the check file fails;
  `invalid` for anything else (import error, any other exception, an assertion raised in other code, no `check()`,
  time-out, no result). Mechanically accepted checks are not called correct specifications.
- Validation. `validate_check` copies only the check file into a fresh workspace with the defect and runs it twice;
  both runs must say `problem_present`, and the file must carry the comment block and be under 30,000 characters.
  The generator's own workspace, scratch files and repository changes are never used; the repository in the
  generator's workspace is reset before the one retry. Budgets: 15 model calls per visit, 30 in all.
- What the generator can see: the issue, the repository with the defect, and the repository's remaining tests. The
  files with the hidden grading tests are removed, in the same way on every tree a check is run on.
- Healthy-copy audit (`scripts/p1_leak_audit.py`, containers only, no outcomes) and task file
  (`scripts/p1_tasks.py`): 15 of the 188 search tasks are left out, by rules written in that script: the 12 parso
  tasks (the image holds the healthy package as an installed egg and under `build/lib` inside the repository) and 3
  funcy tasks (a backup copy `tests/test_decorators.py.orig` of their hidden test file remains). P1 uses the other
  173 tasks (`data/p1/tasks.jsonl`). Recorded, not a reason to leave out: setuptools vendors another version of
  typeguard; a few stale `.pyc` files. The same leftovers were present in every earlier hidden-test run of this
  project (12 + 3 of 188 search tasks, and 2 funcy tasks of the 232 confirmation tasks): a limit of those results.
- Patch pool (`scripts/p1_patches.py`, rebuilt on the 173 tasks: 169 primary wrong patches on 89 tasks, 164
  secondary on 68, 398 grader-accepted on 159). A patch needs a complete grade (grader v2, applied, suite finished,
  no missing designated test). Occurrences of the same diff are merged first: primary = rejected and produced by at
  least one hidden-test run the agent ended itself; a diff graded both ways is dropped and counted (none).
  Secondary = every other rejected hidden-run patch, then rejected visible-run patches up to three per task in all.
  "Correct alternatives" are grader-accepted patches, not proofs of correctness.
- Evaluation: the reference tree is run twice per check in independent fresh workspaces (primary rate = mean of the
  two; any-rejection and disagreement also reported); the unrepaired tree once more. Rejections are split into
  behavioural (an assert of the check failed) and crash or time-out. Patches are applied as the grader does (same
  file filter, `git apply`, then GNU patch with fuzz 5); a patch that does not apply is left out and counted by pool
  and reason. A run whose workspace cannot be built is tried once more, then stored as an infrastructure error.
- Estimands. For each eligible task, average over its generation seeds and patches; then average equally over
  tasks; whole tasks are redrawn inside repositories. Detection: tasks with a primary patch; no check = not
  detected. False rejection of the reference: tasks with at least one delivered check, averaged over delivered
  seeds. False rejection of accepted patches: tasks with a delivered check and an accepted patch. Also reported:
  the denominators, false rejection of the reference per generation attempt, validity overall, at the first
  validation and on the primary-pool tasks, generator calls and tokens.
- Verdict (`scripts/p1_analysis.py`): pass = detection >= 30%, reference false rejection <= 2%, accepted-patch
  false rejection <= 5% on point estimates, every expected run stored, each conditional rate resting on at least 94
  tasks. Inconclusive = thresholds met where they can be judged but runs missing or fewer than 94 tasks behind a
  conditional rate. Fail otherwise. The thresholds are engineering screens: a pass permits designing P2, it does not
  show that the true rates meet the limits, and it does not by itself authorise P2. Before P2: an explicit argument
  on cost and recovery (the generator may use up to 30 of an episode's 50 model calls; five points of repair gain
  would need roughly 40% detection at a 40% chance of repair after a rejection).
- What P1 adds over the existing reproduce-first graphs (h03, h08): a separate generation conversation, an enforced
  validation by a program, a trusted runner, and a frozen file. None of these is claimed to be an improvement
  until measured.
- Issue-audit labels are single-model judgments, used only for a secondary, exploratory split.
- Manifest: `scripts/p1_manifest.py` writes prompt, runner, script, pool and task hashes, model snapshot, images,
  budgets and the decision rule to `data/p1/manifest_G1.json` before the first episode. Pipeline debugging used the
  8 selection tasks in `data/p1/debug_ids.txt` (one seed): all 8 delivered a check at the first validation; one
  check rejected the healthy repository (it asserts a behaviour the issue does not report). The G1 prompt was not
  changed after this run.

P1, second confirmation round (Codex: three fixes required before launch; all made before any generator run on the
P1 tasks):
- the two validation runs each get their own fresh workspace;
- every P1 workspace (generation, validation, evaluation) has compiled `.pyc` files under the repository removed
  before its initial commit (the audit found bytecode of a module that reference fixes touch, in soupsieve);
- analysis: a missing or foreign record, a run made with another check than the stored one, or a patch that did not
  apply makes the verdict inconclusive (never a fail from partial data, never a pass with a silent exclusion);
- the runner counts an AssertionError raised by code in the check file, whether from an `assert` statement or an
  explicit `raise AssertionError`: a mechanical rule, not a judgment that the assertion is the right one;
- the audit records where the runner imports each package from (all nine repositories: from the repository under
  test, including the `src/` layout of typeguard); a repository imported from elsewhere would be left out;
- the manifest pins the image files by content hash, not by name.
- Debugging after these fixes: the same 8 selection tasks with seed 1, to exercise the changed code: 8 of 8 delivered
  a check, 6 at the first validation and 2 after the retry. No prompt change. In all, 16 generator episodes and 43
  evaluation runs were spent on debugging, none on the P1 tasks.

P1 result, generator G1 (2026-11-21): FAIL. 346 generator episodes, 2,425 evaluation runs, no missing or unusable
record. Validity 97.4%; detection of primary wrong patches 27.2% [19.3, 35.0] (89 tasks); false rejection of the
reference 21.3% [16.1, 26.9] (171 tasks); false rejection of grader-accepted patches 19.3% [14.2, 24.7] (159 tasks).
File: `results/summary/p1_G1.json`; verdict and wording: REVIEW_P1_G1_RESULT.md. Exploratory reading of the 72 checks
that reject the healthy repository (`results/summary/p1_G1_reference_rejections.json`, two model raters, 20 of 24
shared labels equal): in 35 the issue states an expectation the reference code does not have (22 tasks), in 31 the
expectation is the generator's own or the issue's example was altered, 5 are a defect of the check runner (the
check module was not registered in `sys.modules`; typeguard), 1 unclear.

P1, generator G2: the one permitted revision (frozen before any G2 run on the P1 tasks; Codex: GO WITH CHANGES,
applied; record in REVIEW_P1_DESIGN.md). Same 173 tasks, seeds, patch pool, budgets, validation, evaluation,
analysis and thresholds as G1. What changes, all from reading G1's reference rejections, with no correction aimed
at a particular task:
- the runner registers the check module in `sys.modules`;
- prompt: the issue's own examples unchanged (calls, values, quoting, escaping; shell commands as argument lists);
  expected values are to be looked up in the repository's remaining tests, docstrings and documentation, which win
  over the issue in details; the present output of the code is not evidence; "no longer raises" is enough only
  where the issue reports an unwanted exception; the evidence is named per assert ("issue only" is allowed, so
  corroboration is asked for, not enforced);
- the generator may decline: a file with exactly one line `# NO CHECK: <reason>` ends the episode with no check
  (no retry; counts as not detected);
- the prompt states the budget (at most 15 responses, a first version of the file by about the tenth).
Debugging, 8 selection tasks x 2 seeds, twice: round 1 (no budget sentence) 14 of 16 delivered a check, 5 at the
first validation, 9 had no file when their 15 responses ran out; 1 of 14 delivered checks rejected the healthy
repository. Then the budget sentence was added ("You have 15 commands ..."). Round 2: 16 of 16 delivered, 11 at the
first validation. After round 2 the sentence was reworded to match the implementation ("at most 15 responses, the
finish response included") and the decline rule was made strict; no run was made between that rewording and the
freeze. These are development observations, not results.
Also: evaluation records now carry the runner's hash; a file with runs made by different runners is refused. As a
separately labelled sensitivity result, all frozen G1 checks are re-evaluated with the fixed runner
(`results/summary/p1_G1_fixed_runner.json`); the G1 result above stands as the G1 result.
If G2 fails, the generated-check line stops before any repair experiment. If G2 passes, P2 still needs its own
cost-and-recovery argument and review.

P1 result, generator G2 (2026-11-21 16:12; 346 episodes, 2,431 evaluation runs, no problems in the records): FAIL on
all three thresholds. Valid check 97.7% (first validation 77.5%); detection of primary wrong patches 28.6%
[22.0, 35.7]; false rejection of the reference 18.9% [14.0, 23.8] (172 tasks); of grader-accepted patches 15.5%
[11.1, 20.1] (158 tasks); 14.2 model calls and 78k tokens per episode; the decline option was never used (0 of 346);
two seeds agree on a patch 79.3%. Sensitivity, frozen G1 checks with the corrected runner: detection 25.7%, reference
19.9%, accepted 17.7% (the runner defect does not explain G1's failure). Files: `results/summary/p1_G2.json`,
`results/summary/p1_G1_fixed_runner.json`; verdict and wording: REVIEW_P1_G2_RESULT.md.
By the rule above the generated-check line stops here: no third generator, no repair experiment (P2).

## Failure audit and the multi-agent line (2026-11-23)

Audit of the four negative results from stored episodes: `scripts/audit_failures.py` ->
`results/summary/failure_audit.json` (exploratory). Draft attributions, Codex's verdicts (all four "partly supported")
and the wording allowed: REVIEW_FAILURE_AUDIT.md.

Multi-agent graphs (several agent conversations, parallel branches): debated with Codex over three rounds, Codex proposing
and its proposal then attacked in review. Codex advanced one candidate, branching two repair conversations from a shared checkpoint against one
uninterrupted continuation, and withdrew it after the review: emulations from stored runs favoured continuing over
splitting the remaining calls at every checkpoint (follow-up tasks, checkpoint after 20 calls: 76.1% against 59.0%).
The emulation does not reproduce shared-checkpoint branches or intermediate patch correctness; it was judged
insufficient evidence to build and test branching. Status: paused before implementation; no prospective multi-agent
comparison was run. Record: REVIEW_MULTIAGENT.md.

### A1: cap-extension audit (failure-analysis follow-up; written before any A1 run)

Question. Does the 50-call cap stop repairs that more calls in the same conversation would complete? The audit found
that most unsolved check-and-retry runs end on the cap; that says where a run stopped, not whether more calls help.
- Tasks: 200 of the 900 follow-up tasks (`data/a1/tasks.jsonl`, `scripts/a1_sample.py`): 13 or 14 per repository,
  drawn with a fixed seed from sorted task ids, no outcome read. The sample is not enlarged after results are seen.
- Runs: check-and-retry (`graphs_c1/g-p0-fn-t0-vn-kcon2-c0-snon.yaml`), tests visible, Qwen3.8-27B with thinking off,
  cap 100 model calls, every other setting as in the follow-up (3,600 s limit, 65,536-token context, 16 runs in
  flight per GPU), seeds 2 and 3: 400 runs.
- Measurement: `Budget.snapshot_at = 50`. When the 51st model call is about to be made the engine stores the diff as
  it stands, without telling the agent or adding feedback; this is the state in which a 50-call run would have ended.
  It is graded with the normal rules. A run that ends before call 51 contributes its final state to both outcomes.
  The stored diff equals the final diff when nothing changed after call 50, and is then not graded twice.
- Read-out (`scripts/a1_analysis.py`): primary, descriptive: repair at the end of the 100-call run minus repair of the
  state after call 50, mean over seeds within task, tasks redrawn inside repositories (4,000 draws, seed 0), 95%
  interval; gains and losses both reported. Also: runs reaching call 51, how they end (call cap, context limit, visit
  cap, time limit), calls and tokens after call 50, runs finishing solved per block of ten calls (finishing is not the
  moment a correct patch first existed), and the stored 50-call runs of the same tasks beside the state after call 50.
- After the freeze check (REVIEW_MULTIAGENT.md, round 3; applied before the first run): the snapshot diff is read
  without leaving a file in the workspace and a failed read is an engine error (`Workspace.peek_diff`); runs that
  reach the boundary after call 50 are reported apart from runs with a completed further call, and both stay in the
  primary read-out; the time limit is read from `exec_s`, taken before the final diff and grading; the read-out also
  checks model, time limit, unique task ids and that each snapshot agrees with its run, and counts engine errors.
- No pass or fail: nothing is built on it. A clear gain supports "the 50-call cap prevented recoverable repairs in
  this setting"; it does not support branching or any multi-agent design, and it says nothing about how extra calls
  should be allocated. No gain supports "little benefit from this increase of the cap", not impossibility.
- A missing, doubled or foreign record makes the read-out incomplete; an engine error is rerun by resuming the job.

### A1 result (2026-11-23, exploratory; judged by Codex against the reading stated above)
400 scored runs, no record problem, no engine error (`results/summary/a1_cap_extension.json`).
- Repair of the state after call 50: 81.75% [77.75, 85.75]. Repair at the end of the 100-call run: 90.25% [87.0, 93.25].
  Difference +8.5 points [5.75, 11.5]; 28 tasks better, none worse; 34 runs recovered, none lost.
- 73 runs were unsolved after call 50. Three had already ended; 70 went on and 34 of them finished solved.
- Of the runs still unsolved at the end, 22 stopped on the 100-call cap, 11 on the context limit and 3 on the visit
  cap; four runs finished solved in calls 91 to 100. The benefit beyond 100 calls was not measured.
- Total tokens over the 400 runs rose from 156.19 to 233.60 million (+49.6%). No graph ran past 3,600 s. Two
  snapshot grades timed out in the grader (one pygments task, both seeds) and count as unsolved.
- Reading: the 50-call cap prevented some recoverable repairs under these conditions. The earlier graph comparisons
  were all made at 50 calls and stand; A1 gives no ranking of graphs at 100 calls, does not explain why search found
  no better graph, makes no comparison with restarting, and is not evidence for branching or multi-agent designs.
- Added to the read-out after the judgement, with every earlier number unchanged: all unsolved runs after call 50,
  total tokens, grader timeouts, a duplicate check on the stored runs. No further experiment follows from A1.

## E1 and E2: validity controls of the check-and-retry finding (written 2026-11-27, before any E1 or E2 run)

Why. With visible tests the check node runs the grader's own failing tests and the grader then scores with the same
tests; with the tests hidden the lead of check-and-retry is 0.4 points. The gain measured so far therefore cannot be
split into "repaired the defect" and "satisfied the tests it was shown" (E1), and check-and-retry is a package of an
enforced check, its diagnostic text and retries whose parts were never separated (E2). Both are controls of the main
positive finding, not a new method line; the generated-check line and the selected-graph line stay stopped and no
multi-agent graph is run. Tasks come from the follow-up set and are used as development data. Design debated with
Codex (it proposed, the proposal was then attacked in review) and frozen before any run; implementation frozen after
the infrastructure pilot. Passing supplied tests is evidence of repair but not independent evidence of
generalization; losing the lead on withheld tests would challenge the generalization claim, not the narrower finding
that enforced feedback improves performance on supplied tests.

### E1: transfer to withheld tests
- Candidates: the 644 follow-up tasks whose failing tests sit in two or more files (`data/c1/confirm.jsonl`).
- Components (`scripts/e1_components.py`, no model): the bug patch is cut into code-change components, its hunks
  merged when they touch the same top-level function or method (decorators included; a hunk spanning two functions
  joins them). A change outside any function, a non-Python file, a new or deleted file or an unparsable source makes
  the task ambiguous. Each state runs in the container on the failing-test files: healthy tree, whole bug, the
  components together, each component alone. A task is decomposable when every failing test passes on the healthy
  tree and fails with the whole bug, the components rebuild the bug patch, every component alone applies, compiles,
  lets every failing test run and makes at least one FAIL (a test failure, not a collection error), and no failing
  test fails only under the combination. These are individually test-detectable components, not the benchmark's own
  record of planted bugs.
- Split (`scripts/e1_split.py`): test files that import one another form a unit. For split seed s = 0..9 the units are
  ordered by sha256("<task id>|<unit files>|<s>") and the first ceil(n/2) are shown; the files of the other units are
  removed from the agent's workspace (file-level removal, as in the hidden condition). Primary block: the first seed
  whose shown tests detect every component. Incomplete block ("incomplete shown-component detection"): no seed among
  the ten does, seed 0 is used. A task with one unit is left out.
- Container validation (`scripts/e1_validate.py`): with the bug, no withheld file or copy of one is present and every
  shown failing test is collected and fails; on the healthy reduced tree every shown failing test passes and the
  reduced suite finishes (the check node's baseline is measured on this same reduced suite); the grader accepts the
  reference fix on both parts and the unchanged bug passes no failing test of either part. A failed validation
  removes the task.
- Task sets (`scripts/e1_sample.py`), all in the order of sha256("e1|<task id>"): primary, target 240 with equal
  repository quotas (240 // R, one more for the first 240 % R repositories alphabetically; a short repository passes
  its shortfall on round-robin in alphabetical order); with 160 to 239 valid candidates all are used; below 160 the
  primary experiment is not run and the test is declared infeasible. Incomplete block: the first 120 valid
  candidates. At 160 tasks the interval can be wider than plus or minus five points.
- Runs: plain loop and unchanged check-and-retry (`graphs_e1/`), tests visible apart from the withheld files,
  Qwen3.8-27B with thinking off, 50 model calls, 3,600 s, 65,536-token context, 16 runs in flight per GPU, seeds 0 and
  1, at most two GPUs. Stored all-visible and all-hidden runs are context only.
- Grading: a fresh complete workspace and the unchanged full criterion; in addition the per-part counts
  (`grading.split_counts`): shown and withheld failing tests passed, total and missing; all pass-to-pass tests stay in.
- Primary (`scripts/e1_analysis.py`): check-and-retry minus plain loop in the share of tasks whose final patch passes
  every withheld failing test and every pass-to-pass test, primary block, seeds averaged within task, tasks redrawn
  inside repositories (4,000 draws, seed 0). Margin five points. Reading fixed in advance: interval above zero
  supports a positive transfer advantage; an upper end below five points excludes a gain of five points; an upper end
  at or below zero contradicts a positive advantage in this population; otherwise inconclusive. A gain on shown tests
  without an established gain on withheld tests does not by itself demonstrate overfitting.
- Secondary: full-grader repair; success on every shown failing test; shares of shown and of withheld failing tests
  passed; calls and tokens; the primary contrast leaving one repository out; the primary read-out restricted to tasks
  whose withheld tests also detect every component; "withheld-test rejection among partial-evaluator acceptances" (of
  the runs that pass every shown failing test and every pass-to-pass test present in the workspace, the pooled share
  that fail the withheld criterion, per graph, task-cluster bootstrap; a rate against a fuller test criterion, not
  semantic ground truth; the two graphs select different accepted runs). The incomplete block is described with the
  same read-outs and no verdict; nothing is attributed to missing issue information. No semantic audit of
  grader-accepted patches is done.
- Infrastructure pilot: the first 16 primary tasks, both graphs, seeds 90 and 91. Used only to check that no withheld
  file reaches a workspace, baselines are measured, per-part counts are written and the read-out runs. Its outcomes
  are not compared by graph, its records are kept apart, and the 16 tasks stay in the main set. Zero unresolved
  leakage, baseline, grading or accounting defect is required before the main run; code changes after it are recorded.

### E2: what in the check-and-retry package carries the gain
- Tasks: the 200 tasks of `data/a1/tasks.jsonl` (drawn without consulting outcomes), tests visible, seeds 4 and 5,
  same model, caps and settings as above. Run after E1 whatever E1 shows.
- Arms (`graphs_e2/`), identical solver prompt and continue prompt, same retry limit:
  plain loop (hand-in is submitted); full gate (check-and-retry unchanged); binary gate (the same check and the same
  branching, on failure the agent is told only "An automatic check of your work failed.", and no failure detail
  enters the conversation or the harness state the agent reads); forced continuation (no check is run and no outcome
  consulted: the agent is told "Continue reviewing and repairing the task." after its first and second hand-in and its
  third is submitted; the agent's edits to test files and test-runner configuration are reverted as the check node
  reverts them).
- Primary (`scripts/e2_analysis.py`): full gate minus binary gate in full-grader repair, the effect of automatically
  supplied diagnostic text. An interval above zero supports benefit, below zero harm, one crossing zero leaves the
  direction unresolved. The agent can still run tests itself, so this does not remove all access to failure
  information. Secondary: binary gate minus forced continuation (outcome-dependent checking and stopping against
  unconditional further opportunities), forced continuation minus plain loop, full gate minus plain loop. Caps are
  equal; realized calls and tokens are reported and are not matched. Not a complete factorial decomposition, and no
  secondary contrast replaces the primary one.

### E1 and E2: corrections after the implementation review (2026-11-27, before any main run)
Codex's freeze check of the implementation returned six defects; none changes an arm, an outcome or a reading. The
first task set and its 64 pilot runs (seeds 90, 91) are set aside (`data/e1_v1_before_freeze_fix`,
`results/raw/e1_pilot_v1`); no graph was compared on them. The task set is rebuilt from the 644 candidates.
- Component ownership: an added line belongs to the function that holds it in the patched text (the first version
  used the line before it in the healthy source, which put a module-level line added after a function inside it). A
  patch that does not match the source text exactly, or leaves an unparsable file, makes the task ambiguous.
- Statuses: in every control state every failing test either passes or FAILS; a setup error or a skip leaves the task
  out. In validation a shown failing test has to FAIL with the bug, both when its files run alone and in the
  reduced-suite command the check node runs; on the healthy reduced tree that command reports none of them; removing
  the withheld files adds no failure or collection error to the suite of the complete healthy tree.
- Withheld files: their bytecode and backup copies are removed with them, before the commit the agent can read. The
  scan covers the repository explicitly (the first version's `find / -xdev` skipped it, a separate mount) and the rest
  of the container, has to finish without a traversal error (a directory left unread is tolerated only when the
  agent's user neither owns it nor may enter it), and looks for the file name, `name.pyc`, `__pycache__/name.*.pyc` and
  `name.py.*`. A hit is a file-name collision: unrelated files with the same name (a dependency's own
  `test_common.py`) also remove the task. The rule is kept as written; it selects against common test-file names.
- Baseline: the gate nodes of E1 and E2 carry `baseline: required`. When the suite cannot be measured on the
  unchanged repository the run ends as an engine error and is repeated; it is never a check that passes without
  consulting the tests. Every check visit logs `measured:<n>` or `unavailable`. (The 400 A1 runs on the E2 tasks had
  no such pass.)
- Secondary outcomes as frozen: "success on every shown failing test" uses the shown failing tests only; "withheld-test
  rejection" counts an accepted run that does not pass every withheld failing test (the variant that also counts a
  broken passing test inside a withheld file is reported beside it). The primary outcome is unchanged.
- Records: the read-out checks every stored per-part record against the task (totals, ranges, flags) and stops on a
  mismatch; tests the grader did not run are counted; the pilot check requires each (task, graph, seed) exactly once.
- Frozen for the main run (2026-11-27, Codex: GO): scan repeated with the final rule on all 388 valid tasks, all
  clean; second pilot (16 tasks, seeds 90 and 91) with zero defect: every cell once, no engine error or grader
  timeout, every check visit with a measured baseline. In three pilot runs the agent asked for a withheld file by a
  guessed path and was told that it does not exist; the pilot check counts such lines apart from exposure (changed
  after reading them). Limit: withheld test files were removed; agents could sometimes infer their absence from
  repository references or failed attempts to access guessed paths. Task files: `data/e1/tasks.jsonl` (240, sha256
  6fa1c0443908b332), `tasks_incomplete.jsonl` (92, 7413947089014adb); the run file is their concatenation.

## Run-time adaptive edge: premise test on stored runs (written 2026-11-27, before the analysis is run)

Why. The project's goal is a harness that adapts to the task. The pre-run routers among three graphs showed no
detected gain, and the candidate graphs succeed and fail on largely the same tasks. One place where stored runs show
recoverable failures is the call cap (A1). This is one finite test of a narrower question: at a fixed checkpoint,
does the run's own state tell the harness which unsolved runs to continue? It chooses a path through one graph (a
run-time adaptive edge); it does not select a different graph per task. Hidden-test tasks, restart, graph switching
and renewed pre-run routing are outside it. Design by Codex, attacked in review, frozen before the analysis.

- Population: the 400 A1 runs (200 tasks, seeds 2 and 3, check-and-retry, tests visible, cap 100, state kept after
  call 50), all in the denominators. A run that ends before the boundary is the same under every policy.
- Checkpoint proxy: a boundary run whose kept state is graded solved is submitted under every policy. This uses the
  grader where a real harness would run its check node; it is a screening assumption, not an executable policy. The
  two kept states whose grading timed out are unknown, and the analysis is repeated over their possible outcomes.
- Features of a boundary run, from events before model response 51 only: (1) prompt plus completion tokens of the
  kept state; (2) added plus deleted lines of its diff; (3) nonzero return codes among the last ten commands;
  (4) completed automatic check visits. No repository, gold metadata or final-state input.
- Policy: one decision stump (one feature, threshold at the training 25th, 50th or 75th percentile, one orientation,
  at least ten tasks per leaf), or stop for all, or feature-independent random continuation. A selected run continues
  to its recorded end, the others submit the kept state. Training objective: most additional repairs with at most
  half the continuation calls of continuing every run; ties by fewer calls, then feature, threshold, orientation.
- Comparators, chosen on the training folds under the same call limit: a uniform cap c in 51..100 (cost
  min(final calls, c) - 50; a run that ends by c has its recorded grade, a run still active at c is unknown in
  [0, 1], so a uniform cap has a lower and an upper bound) and random continuation with probability one half.
- Cross-validation: five repository-grouped folds (repositories ordered by sha256("allocation-v1|<repo>"), assigned
  round-robin). Read-out: selector minus comparator in task-averaged repair over the 200 tasks, as a lower and an
  upper bound, with continuation calls. 4,000 bootstrap draws (seed 0) of tasks inside repositories, the whole
  procedure refitted; the 5th percentile of the lower bounds and the 95th of the upper bounds form the interval.
- Readings, fixed now. GO: the lower bound of the advantage is at least +2 points, the interval's lower end is above
  zero, and the selector uses no more continuation calls than the comparator. NO-GO: the interval's upper end is
  below +2 points. Otherwise UNDERPOWERED / UNIDENTIFIED. A GO buys a prospective test and nothing else.
- One extension, decided before any outcome (amendment to the earlier order, at the PI's request to use the API
  budget now): the A1 protocol unchanged on gpt-6-luna at low reasoning effort (same 200 tasks, seeds 2 and 3, hard
  cap $30 including a $2 smoke of 8 tasks). The rule and comparator frozen on the Qwen runs are applied to the luna
  runs (primary direction); the reverse is secondary. Same tasks, another model: this is model transfer, not new
  tasks, and the two sets are not pooled. The stored analysis is run whatever the API runs show; no further model
  follows. More end-point runs cannot resolve the unknown outcomes of intermediate caps.
- If GO, the prospective arms (adaptive, random, uniform) are calibrated to the same expected continuation-call
  allowance on development data, every arm runs the same check at the checkpoint with no new feedback, and the
  result is worded as a comparison of these policies with realized calls and tokens beside it, never as matched cost.

### Run-time adaptive edge: result of the premise test (2026-11-27, exploratory; judged by Codex)
- Reading: UNDERPOWERED / UNIDENTIFIED. "The stored trajectories do not resolve whether this selector offers a
  two-point advantage; sampling uncertainty, ungraded intermediate states or resource differences prevent the planned
  decision." (`results/summary/alloc_premise.json`, `scripts/alloc_premise.py`)
- Selector minus comparator: between -9.5 and +1.75 points; conservative 90% envelope -13.0 to +3.25. Continuation
  calls 949 (largest selector cost over the assignments of the two unknown checkpoint grades) against 919 (smallest
  comparator cost). The optimistic end is below the two-point margin, the envelope's upper end is above it.
- Description: 97 boundary runs, 27 solved at the checkpoint, 2 with unknown grade, 70 allocation runs of which 34
  recover; continuing all costs 2,063 calls. Uniform caps, repairs known / possible / calls: 60: 10 / 66 / 666;
  70: 21 / 63 / 1,147; 80: 27 / 59 / 1,525; 90: 30 / 57 / 1,814; 100: 34 / 34 / 2,063. The fitted selector is the same
  in every fold (continue when more than about 13 lines are changed at the checkpoint; fitted on all runs it recovers
  24 of 34 with 889 calls, a training figure). Comparators chosen: uniform caps 64 to 67.
- No prospective allocation experiment follows. Extra continuation recovers repairs; that run-state-based allocation
  improves on a uniform cap is not established. The luna extension is the one outstanding item of this line.

## Second benchmark: is there anything to select? (written 2026-11-27, before any AppWorld run)

Why. On SWE-smith the tested portfolios showed no demonstrated useful complementarity: runs of two graphs disagree on
little more than two runs of one graph. Published per-task gains come from pools that are heterogeneous by
construction and from selectors that see a first trajectory, and several published oracle unions are not compared
with reruns of one option. Before any router is built, this test asks whether three different execution procedures
solve different tasks by more than reruns of one procedure do. One benchmark, AppWorld (app-API tasks graded on the
final database state, 750 tasks in scenarios of three), chosen with Codex from a reading of the originals; no switch
of benchmark if it fails. A second benchmark is not required to say "yes".
- Feasibility gate (4 engineering hours, $3, training scenarios only, deadline 2026-11-28 14:00 ET): pinned install
  that runs with container networking off; a reference solution passes and a no-op fails; a reset gives the same
  initial state and episodes do not affect one another; the agent cannot reach evaluator tests, reference solutions or
  protected state; one complete plain-loop episode on gpt-6-luna with grade, action log and token accounting; three
  more smoke episodes for throughput and cost. Any remaining infrastructure or isolation defect, or a throughput that
  cannot finish by 2026-12-01, stops the line. Agent failure is not a defect; tasks and graphs are not altered to
  raise smoke success.
- Graphs (one conversation each, same task text, API documentation, API permissions and demonstrations; they differ
  in when the model sees observations). G0 incremental: node `execute` (the model writes a piece of code, it runs,
  the output comes back), edge execute -> execute after each observation, hand-in -> submit. G1 plan then execute:
  node `plan` (one call writes the operations and their dependencies into the same history) -> `execute`, then G0's
  edges; planning is charged. G2 whole program then rewrite (an adaptation of the benchmark paper's FullCodeRefl):
  node `write` (one complete program) -> node `run`; normal completion -> submit the current world; execution error
  -> node `rewrite` with program, output and error trace in the same conversation -> `run`; at most five rewrites.
  The world is kept across rewrites (no rollback). No grader feedback in any graph.
- Caps: 50 model calls per run for every graph, all nodes counted. Token cap: the nearest-rank 90th percentile of
  total tokens of the plain-loop smoke runs, rounded up to a multiple of 100,000, frozen once before the premise runs
  (with four runs this is their maximum; no population claim; a smoke run censored by a provisional limit leaves the
  calibration unresolved). Budget exhaustion submits the current state.
- Population: 120 tasks of 40 complete scenarios from train and dev in a frozen hash order, debugging scenarios
  excluded; three independent runs per graph and task (1,080 runs) on gpt-6-luna at low effort; $60, with a 50% cost
  contingency in the projection; cut by whole scenarios before launch if the projection exceeds it, minimum 30
  scenarios, below that the premise is deferred; no cut after launch.
- Statistic, per task: diverse coverage = share of the 27 combinations of one run per graph in which at least one run
  succeeds; repeat coverage of graph g = at least one of its three runs succeeds. Diverse minus repeat for each of the
  three graphs. Scenarios redrawn (4,000 draws, seed 0), Bonferroni over the three contrasts.
- Readings, fixed now. GO: all three differences at least five points and all adjusted lower ends above zero.
  NO-GO: at least one adjusted upper end below five points. Otherwise inconclusive, and no selector experiment.
  This is oracle coverage beyond reruns at equal rollout allowances; it says nothing about learnability, matched
  tokens or per-task optimality. Calls, tokens and cap exits are reported by graph.
- Only if GO (first thing cut if time slips): all 168 Test-N tasks (56 scenarios), one replicate, four policies with
  the same total token allowance: text-routed (graph chosen from the task text; base and chosen graph run in fresh
  worlds), trajectory-routed (graph chosen after the base run from its observable trajectory), best fixed graph with
  twice the allowance, two runs of the best fixed graph. The two-run policies use one frozen grade-blind selector of
  the world to submit. Primary: trajectory-routed minus repeat of the best fixed graph, scenario-clustered 95%
  interval. $85.

- Frozen for the premise runs (2026-11-27, Codex: GO after three rounds of implementation review). Feasibility gate
  passed in about half an hour and $0.03 (`results/summary/aw_feasibility.json`): reference solution graded solved
  and a no-op graded failed on six training tasks; database hashes of no-op worlds identical before, during and after
  a reference run; 17 probes from one of two simultaneous worlds, all blocked at the operating-system level (canaries
  in the home directory, the full benchmark data, the store of finished worlds, the repository results and the other
  world, also through /proc; a real solution; unmounting the covers; writing into the task data; network; API key).
  The benchmark's own guard is static and can be stepped around, so each world runs in its own user, network, mount
  and process namespaces without capabilities.
- Recorded amendments. A `docs` node opens every graph: one charged call names up to 20 APIs and the harness adds
  their documentation (same documentation access and retrieval procedure in the three graphs; the first message lists
  all 457 APIs with one line each). Incremental graphs end when the agent declares the task complete; the
  whole-program graph submits after a program that ran to its end, whether or not it declared completion.
  Observations longer than 6,000 characters are cut in the middle. Token cap 200,000, from the four predetermined
  plain-loop smoke runs (56,043 to 112,303 tokens); a call is sent only if an upper bound of its prompt plus its
  largest completion fits under the cap. The installed data version has 90 train and 57 dev tasks (49 scenarios);
  six debugging scenarios are left out, 40 of the other 43 are drawn: 120 tasks, difficulty 1: 60, 2: 48, 3: 12.
- Execution manifest `data/aw/premise_manifest.json` (id 4e31f64e8acee25d): hashes of the task file, the three graph
  files and the adapter code, benchmark and data version, model, effort and every cap. Every record carries the id;
  the read-out refuses records of another manifest, contradictory grades and incomplete cells. The output file is
  append-only (scored runs, engine errors, runs interrupted by the spend allowance); the allowance is that of the
  file over all starts; a start that was cut off blocks the next one until its unrecorded spending is booked.

### Second benchmark: model and population extension (written 2026-11-27, committed 16:59 ET, before any premise outcome was opened)
The PI raised the API ceiling to $400 and named gpt-6-luna, gpt-6.1-terra and a sol model as candidates. At that time
the luna train/dev premise was running; its records, log and read-out had not been opened by either party to this
design, and they stay unopened until this amendment is committed. Design by Codex, one panel added in review.
- Panels, all unconditional on every efficacy result, same graphs, prompts, documentation procedure, code, grading,
  effort (low), run indices 0-2 and caps (50 calls, 200,000 tokens); a manifest per panel in which only model, prices
  and task file differ:
  L1 gpt-6-luna on the 120 train/dev tasks (running; its analysis stays exactly as frozen above);
  T1 gpt-6.1-terra on the same 120 tasks;
  L2 gpt-6-luna and T2 gpt-6.1-terra on all of Test-Challenge (139 scenarios, 417 tasks);
  S gpt-6.2-sol on the first 70 scenarios (210 tasks) of the frozen Test-Challenge order.
  Test-Challenge order: scenario ids sorted by sha256("aw-challenge-v1|<scenario id>"), ties by id, three tasks per
  scenario in id order. Test-Normal stays untouched for the selector.
- This is model replication and population replication, not a capability scale and not extra observations for L1:
  panels are not pooled. Each new model gets one infrastructure-only smoke on the four debugging tasks (accounting,
  isolation, grading, API compatibility), charged to its panel; nothing is calibrated from it.
- Read-out of the four new panels: the same statistic and the same five-point GO / NO-GO logic, with Bonferroni over
  their twelve contrasts (99.5833% intervals, 4,000 scenario draws, seed 0), kept even if S is not run; the per-panel
  98.33% intervals are shown as description. Descriptive flags, assessed on complete panels only and changing no
  reading: ceiling-limited when some graph's repeat coverage is at least 95%, floor-limited when diverse coverage is
  at most 5%. Luna and terra restricted to S's 70 scenarios are shown beside S as description, with no verdict. An
  incomplete panel gets no verdict; no smaller replacement panel, no change of effort, caps or tasks after launch.
- Selector (frozen design above, Test-Normal, $85): one experiment at most, for luna if L1 reads GO, otherwise for
  terra if T1 reads GO; Test-Challenge results and S do not make a model eligible. Its routing rule, grade-blind
  world selector and best-fixed tie rule are frozen before any Test-Normal outcome is opened.
- Allowances (hard, per output file; a central ledger keeps reservations plus booked spending at or under $400):
  spent and smokes $2; luna A1 extension $28; L1 $60; T1 $55; L2 $25; T2 $140; selector $85; unallocated $5. S: $120,
  funded only from allowances released by completed items, launched when the ledger can carry it and before
  2026-12-02 00:00 ET whatever any panel showed; otherwise reported as "not run: funding/deadline rule". At $0.06 per
  run S would cost about $113 before its smoke, so $120 carries the risk of an incomplete panel; that risk is
  accepted and its size is not changed. Unused allowance is not moved to new models, efforts, tasks or attempts.
- Allowed combined sentence: "We measured rerun-controlled harness complementarity separately for two models on two
  AppWorld populations; the results establish where this particular portfolio has oracle coverage headroom, not
  whether a deployable router can exploit it." (with S: a third model on a Test-Challenge subset). Not allowed:
  "stronger models eliminate complementarity", "Challenge proves adaptivity works", "at least one significant panel
  establishes general adaptive benefit"; a difference between panels needs a direct contrast. Every panel is reported.

### Second benchmark: result of panel L1 (2026-11-27; gpt-6-luna, 120 train/dev tasks; judged by Codex)
- Reading: NO-GO. "The tested portfolio did not establish the pre-set coverage advantage over repeated execution of a
  fixed graph." 1,080 scored runs, no engine error, $1.54 (`results/summary/aw_premise.json`).
- "On these 120 tasks, estimated oracle coverage from one run of each procedure was 91.5%, compared with 92.5% from
  three runs of either incremental procedure. The differences were -1.0 percentage points, with adjusted intervals of
  [-4.6, +2.6] and [-3.9, +1.7]. The whole-program procedure solved 28.9% of runs, compared with about 86% for either
  incremental procedure." Against three runs of the whole-program procedure (53.3%) the difference is +38.2
  [+26.4, +51.2]. Diverse coverage averages the 27 combinations of stored runs and uses the grades to see whether
  any run succeeded; it is not a selection policy.
- Limits to state with the panels: the diverse triple gives one of its three runs to a much weaker procedure, so the
  test asks whether that weak-but-different run is worth a third run of a strong one, not whether every heterogeneous
  portfolio fails; between-graph disagreement (42.7% of run pairs against 15.9% within a graph) comes largely from
  unequal success rates and is not complementarity; allowances are equal, realized tokens are not (66k, 88k, 21k per
  run); the whole-program result holds for this implementation (submit after a program that ran to its end, state
  kept across rewrites); 40 scenarios and three runs per graph exclude the five-point target, not smaller benefits.
- Not to be said: "diversity hurts", "the procedures are equivalent", "there is nothing to select".
- gpt-6-luna is not eligible for the selector. The other panels were still running and unopened at this point.

### Second benchmark: result of panel T1 and of the luna transfer (2026-11-27)
- T1 (gpt-6.1-terra, the same 120 train/dev tasks; 1,080 scored runs, no engine error, $10.91;
  `results/summary/aw_premise_T1.json`): success per run 98.3% / 98.1% / 54.7% (incremental / plan / whole program);
  repeat coverage 99.2 / 98.3 / 75.8; diverse coverage 98.5; contrasts −0.6 [−2.8, 0.0], +0.2 [−0.4, +1.2],
  +22.7 [+8.1, +41.0] (99.58% intervals, family of 12). Frozen reading: NO-GO, flagged ceiling-limited: three runs of
  the incremental graph already cover 99.2% of the tasks, so this population leaves the test no room.
- Allocation line, frozen rule applied to gpt-6-luna (400 runs with a 100-call cap, complete after a three-run
  resume; `results/summary/alloc_premise_with_luna.json`): 29 runs reach call 50, 26 of them unsolved there, 5 of the
  26 are repaired when they continue; frozen selector minus frozen comparator −4.5 to +0.25 points (528 against 359
  calls). Frozen reading: NO-GO. Perfect allocation would need 87 further calls against 859 for continuing every run.

## Change of plan by the PI (2026-11-27, after an external review of the project)

The review's point, which the PI adopted: the adaptive question had only been approached through gates on stored or
pooled runs (is there anything to select?) and never through a controller that was built and then tested on new
repositories; and the coverage gate on AppWorld could not have read GO on a population the stronger model solves at
98%. Decisions:

1. Panel S (gpt-6.2-sol) is withdrawn. It was never launched; nothing was spent.
2. The selector experiment on AppWorld Test-Normal is withdrawn, together with the rule that tied it to a GO of the
   coverage gate and the rule that Test-Challenge panels confer no eligibility. Nothing was run under either rule.
3. Panels L2 and T2 (Test-Challenge, both models) run to their end. The frozen coverage statistic is still computed
   and reported for them, as a description, with the readings of L1 and T1 left as they were. It no longer decides
   what is run. Two analyses of the stored panels are added, declared here before any aggregate of L2 or T2 was read
   (`scripts/aw_frontier.py`, exploratory): the held-out value of choosing a configuration per task (two runs known,
   the third new, three rotations), and the cost-accuracy frontier of the six (model, graph) configurations with
   cascades from a cheap to a strong configuration (triggers: run did not declare completion; random at the same
   share; oracle).
4. Routing by task text on SWE-smith is closed: the two frozen policies gave +0.1 and 0.0 points and no further work
   goes into it.
5. Codex's role from here on is statistical inspection (leakage between train and test, interval construction,
   budget matching). The research question and the order of experiments are the PI's.
6. E1 and E2 run to completion as frozen.
7. The main experiment of the remaining week is O1 below: a controller that acts during a run, built on train
   repositories and tested on repositories the project has never used.

## O1. Online control of a run from its trajectory

Question: can a controller that watches a run decide, at fixed points, to stop it, let it go on, or restart it from
a summary, and reach a higher repair rate than a uniform call cap at the same token cost?

Why here: with visible tests the check-and-retry graph solves 81.75% of the follow-up tasks at 50 calls and 90.25% at
100, for 49.6% more tokens; the runs that end by call 25 use 5.8% of all tokens; of the 97 runs still going at call
50, 61 end as repairs and 36 do not. The cost of the 100-call cap is concentrated in a minority of long runs, and
which of them recover is the thing a controller has to predict.

**System.** One graph throughout, the enforced check-and-retry graph of E1 (`graphs_o1/`): node `solve` is one agent
conversation that edits the repository and ends by declaring the task done; node `check` is a program that runs the
visible failing tests against the repository; edge solve→check fires when the agent declares done; edge check→END
fires when the tests pass; edge check→solve fires when they fail and carries nothing (the failure text is written to
the shared conversation by the check node), at most two times. Around this graph sits the controller, which is not a
node of the graph: after 25, 50 and 75 model calls, if the run is still going, it reads features of the trajectory
so far and returns one of three actions.
- stop: the repository as it stands is submitted.
- continue: nothing changes.
- restart: the model writes a summary of what it learned and changed; the conversation is replaced by the task
  text, that summary and the current diff; the graph goes on from the node it was in with the retries it had left.
  The summary call counts against the budget. A run is restarted at most once.
The total budget is 100 model calls whatever the controller does.

**Data: every action observed on every trajectory** (`harness_graph/online.py`, `scripts/o1_run.py`). For each task
the base run goes to 100 calls. At each mark (25, 30, 40, 50, 60, 75, 90 calls) the diff is recorded as it stands and
graded after the run: the result of stopping there. At each checkpoint (25, 50, 75) the workspace directory and the
conversation are copied, and a branch run from the copy carries out the restart and goes on to the 100-call budget,
with its own marks. One unit therefore contains the outcome, the calls and the tokens of every controller of the
class above on that trajectory; no importance weighting and no model of the counterfactual is needed to evaluate a
controller. Nothing the engine does at a mark or a checkpoint is visible to the agent. The model's own estimate of
its chance (one question asked on a copy of the conversation at each checkpoint) is stored as a candidate feature;
a controller that uses it is charged for those calls.

**Features** (label-free, from the run up to the checkpoint): calls and tokens used, size of the last prompt; lines
and files changed, whether the diff is empty, calls since the last edit; share of commands with a nonzero return in
total and in the last ten, repeated commands, test-runner invocations and their last result; visits and results of
the check node, whether the agent has declared done; format errors; length of the task text and number of failing
tests shown; the model's estimate. No repository identity and no grade.

**Repositories.** Train: the 900 follow-up tasks of 15 repositories (`data/c1/confirm.jsonl`), one new seed (7).
Test: tasks of repositories that no experiment of this project has used, drawn by the rules of the follow-up pool
with all 27 used repositories and the six that failed that pool's probe excluded (`scripts/o1_pool.py`, target 480
tasks, 60 per repository; no model call), seeds 7 and 8. Model: Qwen3.8-27B, thinking disabled, failing tests visible.

**Controller.** Fitted on train units only, by backward induction over the three checkpoints: for each checkpoint and
action, a model of the final outcome and of the remaining tokens when that action is taken and the fitted controller
is followed afterwards; the controller takes the action with the highest estimated success minus λ times estimated
tokens. Candidates compared by repository-grouped cross-validation on train: a one-feature threshold that only stops
or continues, logistic regression, gradient-boosted trees, each with and without the restart action and with and
without the model's estimate. One candidate and one λ are frozen (file hash recorded) before any test unit is run;
λ is the value whose cross-validated token cost is closest to that of the uniform 50-call cap.

**Primary comparison (test repositories).** Repair rate of the frozen controller minus the repair rate of the uniform
cap at the same mean tokens per task, where the uniform cap at that cost is the mixture of the two adjacent caps
among 25, 30, 40, 50, 60, 75, 90, 100 whose mean tokens equals the controller's (a randomised cap, itself a valid
policy). 95% percentile bootstrap, tasks resampled within repositories with both seeds of a task kept together, 4,000
draws, seed 0, the mixture recomputed in every draw. Reported with its sign whatever it is.
**Also reported:** the controller's whole cost-accuracy curve over the λ grid against the curve of the uniform caps and
against random stopping (calls and tokens); tokens needed to reach the repair rate of the 100-call cap; the frozen
controller without restart; the fixed policies "restart at 25 / 50 / 75"; a bootstrap that resamples repositories.
**Limits known in advance:** one model and one graph; the cost is tokens of a local model, not dollars; the test
repositories come from the same benchmark and strategies as train; a copy of a workspace carries files but not
running processes.

### O1: corrections after the statistical inspection (Codex, 2026-11-27; before any train unit ran)
Collection (implemented, 194 unit tests pass, second smoke of four units clean):
- A trace row is stored before every model call, on the base run and on every branch (branches inherit the rows of
  their prefix): calls, tokens, last prompt, node and visit, hash and size of the diff, numbers of events and node
  visits so far. Features of a checkpoint use rows and events up to that call only.
- The model's estimate is asked at every checkpoint a path reaches, including the later checkpoints of a branch (no
  copy is taken there). The 100-call budget counts execution calls (agent steps and the summary). Estimate calls are
  outside it; a controller that consults the estimate is charged their calls and tokens at every checkpoint it
  visits, the one where it stops included.
- No wall-clock limit binds (6 h per run); a run ended by it is counted and reported. Per-command timeouts are as in
  every earlier experiment.
- Restart, as built and as a deployed controller would run it: the node is entered again as the same visit (the
  retries left are kept), the agent receives the node's opening or continuation prompt after the summary, and the
  handler's step and consecutive-format-error counters start anew.
- Final and summary diffs are read with the checked reader: a failed read is an engine error, never an empty patch.
- Recovery: a base trajectory is never drawn again because a branch failed. A failed branch is tried once more on a
  fresh copy of the same capture; every attempt is stored. A unit whose branch failed twice is kept with status
  `branch_missing`; such units are counted, and the primary analysis leaves them out when they are at most 1% of the
  units of a split (otherwise the split is repaired before any analysis). A base run that failed for an engine
  reason is stored as an attempt and run again.
- Resume: one writer per file (session marker), a manifest of code, graph, task file, seeds, marks, checkpoints and
  budget that must match, and a stop on any foreign, repeated or unreadable record. Seeds have no default.
- A workspace copy carries the repository and scratch files, not running processes; it is not a process snapshot.
- The test pool is checked to be disjoint from every task file under `data/`; the analysis uses the repositories the
  pool actually yields (the builder accepts 300 tasks from six repositories as a minimum).
Analysis (frozen now, scripts to be inspected before the controller is frozen):
- Folds keep every state, branch and seed of a task, and every task of a repository, together. Preprocessing, action
  models and the later-stage policies used as targets are fitted on the training part of a fold only. Grades,
  reference patches and `gold_files` are never features.
- Primary comparison, stated exactly: with controller cost C (mean tokens per task, estimate calls included when
  used) and the uniform caps of adjacent cost C_a < C ≤ C_b, w = (C − C_a)/(C_b − C_a) and the comparator's repair
  rate is (1 − w)·R_a + w·R_b. It is a test-calibrated equal-mean-token comparison. Controller cost, cap costs, w and
  the repair rates are recomputed in every bootstrap draw; the controller is not refitted. Caps of equal cost are
  merged at the higher repair rate. If C lies outside the range of the caps, on the test set or in a draw, nothing is
  clipped or extrapolated: the comparison is reported as not identified at that cost, with the share of draws
  outside the range, next to the differences from the two end caps.
- Sensitivity, all with cost matching recomputed: a bootstrap that resamples repositories (labelled imprecise with
  six to eight repositories), leave-one-repository-out estimates, and the upper cost-repair envelope over all
  mixtures of uniform caps as a stronger descriptive comparator. The within-repository interval is conditional on
  these repositories.
- λ: grid, cost unit, candidate-selection rule and tie-breaking are fixed in the analysis script before the train
  data are opened for fitting; λ is never retuned on test.
Second inspection (same day, before any train unit ran): three more collection fixes (a cut-off last record is set
aside and the file cut back in place before anything is appended; failed attempts keep their estimate usage; the
single writer is enforced by an atomically created lock that can only be taken over from a job the scheduler no
longer knows) and three analysis rules:
- Trace rows of a branch after its origin index the branch's own events and node visits. Features at a branch
  checkpoint read `base.events[:origin_events_n] + branch.events[:row.events_n]` (node visits likewise).
- Wall clock: the claim that the evaluated controllers differ only in calls and tokens needs zero runs ended by wall
  time. A run ended by it is kept, and every policy outcome that passes through it is flagged time-censored.
- Units with a missing branch stay in the population (this replaces the 1% rule above). A policy whose path on such a
  unit is observed is scored as usual; a policy that selects the missing branch has no outcome there, and the result
  is reported as bounds (that outcome set to failure and to success, its cost set to the mean cost of the observed
  branches from the same checkpoint), with the number of such units.

### Second benchmark: Test-Challenge panels L2 and T2 (2026-11-27; 417 tasks, 139 scenarios, 3,753 scored runs each)
No engine error in either panel; $8.51 (gpt-6-luna) and $67.84 (gpt-6.1-terra). Not yet judged by Codex.
- Success per run, incremental / plan / whole program: luna 61.6% / 57.9% / 20.0%; terra 82.3% / 72.0% / 36.1%.
- Frozen coverage statistic, reported as a description (it no longer decides anything): luna, diverse 70.3% against
  repeat 75.3 / 70.0 / 33.6, contrasts −5.0 [−8.4, −1.5], +0.3 [−2.8, +3.7], +36.8 [+28.1, +45.3]; terra, diverse 86.0%
  against repeat 87.5 / 82.0 / 45.1, contrasts −1.5 [−4.0, +1.9], +4.0 [+0.3, +8.1], +40.9 [+31.0, +51.4]. Frozen
  reading NO-GO for both, neither at a ceiling or floor (`results/summary/aw_premise_L2.json`, `aw_premise_T2.json`).
- Choosing per task, two runs known and the third new (`results/summary/aw_frontier_challenge.json`, exploratory):
  among the three graphs of one model the per-task choice gives −0.6 points [−2.2, +1.3] (luna) and +0.5 [−1.0, +2.5]
  (terra) over the fixed graph. Among all six (model, graph) configurations it gives 85.1% against 82.3% for the best
  fixed configuration, +2.7 points [+0.6, +5.3]. The in-sample hindsight gaps are 5.7, 2.4 and 6.0 points. The
  task-by-configuration structure that survives a new run lies between the models, not between the graphs of a model.
- Cost and accuracy: terra with the incremental graph solves 82.3% at $0.0233 per task; luna with the incremental
  graph 61.6% at $0.0028. A cascade that runs luna first and terra in a fresh world only where luna failed (oracle
  trigger) solves 86.5% at $0.0131 per task: 4.2 points above terra alone at 56% of its cost. The label-free trigger
  available in the stored runs (the run did not declare completion or stopped on a budget) fires on 9.7% of tasks and
  gives 67.3% at $0.0059, against 63.6% for a random trigger of the same share; it reaches 25% of luna's failures.
  The same pattern holds on train/dev (oracle cascade 98.7% at $0.0035 against 98.3% at $0.0116 for terra alone,
  `aw_frontier_traindev.json`), where that label-free trigger never fires.
- What this sets up: a failure detector on the cheap model's trajectory is the missing part of a cascade; its
  headroom on Test-Challenge is 4.2 points and 44% of the cost at once. A detector and a cost-matched prospective
  test are planned after O1 ($40–60).

### E1 result (2026-11-27; 240 primary tasks, 2 seeds, 960 runs, no engine error; not yet inspected by Codex)
Scored on the failing tests the agent never saw plus every passing test: check-and-retry 70.8% [65.6, 75.4], plain
loop 61.3% [55.6, 66.5], difference +9.6 points [5.2, 14.0], better on 43 tasks and worse on 15; leaving one repository
out, +8.1 to +10.8. Frozen reading: positive transfer advantage supported. On the shown failing tests the difference
is +31.9 points [26.3, 37.5]; with the full grader +25.0 [19.6, 30.6]. Among patches that pass every shown test, the
withheld tests reject 22.3% (check-and-retry) and 22.8% (plain loop). Block of 92 tasks whose shown tests do not
detect every defect: +1.6 points [−3.3, 6.5] on the withheld tests (`results/summary/e1_split_test.json`).

## Route B (2026-11-27): the PI's protocol in AGENTS.md replaces O1

AGENTS.md at the repository root is the protocol: one routing decision at call 20 among CONTINUE, RESET_WITH_DIGEST,
FORK_JOIN and EARLY_STOP, budget 54 calls, eight program-computed features, logistic-regression controller fitted on
200 train tasks (15 repositories) and tested on 250 tasks of seven repositories never used before, Codex auditing four
gates only. O1's engine (trace, marks, workspace copies) is reused; O1's train collection was cancelled before it
started. The PI allowed four GPUs for this project from this point on.
Implementation record (choices AGENTS.md leaves open, fixed before the train collection started):
- Every subgraph is run from a copy of the workspace directory and conversation taken at call 20, so the four
  outcomes of a task share one prefix. `snap.patch` is the diff stored at mark 20.
- CONTINUE is the base run; its diff is stored at every call from 20 to 53, which gives every uniform cap for G1.
- RESET digest: `git status --short`, `git diff --stat`, last 30 lines of the latest test output (the check node's
  failure text or the output of the last test command), at most 2,000 characters; no model call. The graph is entered
  again at the node it was in, as the same visit.
- FORK_JOIN: both branches always run (17 calls each, A then B). A keeps the last ten messages. B is refused as an
  engine error unless the tree shows no difference from the initial commit and no untracked file. Visible pass ratio
  = 1 − (failing tests outside the healthy-repository baseline) / (tests the task lists); a suite that does not
  finish scores 0; an empty diff scores −1 and never wins. Full tie: A.
- EARLY_STOP: the diff at call 20 is submitted and graded. The decision rule uses p = 0 and c = 0 for it as
  specified; the evaluation scores the graded patch, exactly as a uniform cap of 20 is scored, and also reports the
  variant in which a stop counts as a failure.
- Features: a "test run" is a check-node failure or an agent command that invokes a test runner; its pass ratio is
  read from the runner's summary line (check node: from its count of failing tests).
- Controller: c_g(x) is ridge regression on extra calls / 34. FORK_JOIN is pruned if it is chosen for under 1% of
  routed tasks at every λ (out-of-fold). λ* = highest out-of-fold repair rate among λ with mean total calls in
  [34, 38]; λ_cons = fewest mean calls among λ within 1.0 point of always-continue.
- The seven test repositories were probed with grader controls (no model) at 20:27 ET, before AGENTS.md arrived; no
  agent has run on them. They stay untouched until Gate 3.
- Gates: Gate 1 PASS (20:34 ET). Gate 2 FAIL then PASS (21:10 ET) after the branch-B reset check was made to compare
  against the initial commit. Smoke: 5 units, 4 routed, `results/raw/rb_smoke/`.

## Route B: train collection, frozen controller, Gate 3 (2026-11-27 23:55 ET)

- Train collection: 200 units, 194 usable (6 base errors), 141 routed at call 20, 15 repositories. Files
  `results/raw/rb_train/{a,b}`; summary `results/summary/rb_train.json`.
- Fixed actions on all 194 tasks (repair rate, mean total calls, mean tokens): always-continue 82.0%, 33.0, 438k;
  always-reset 69.1%, 37.6, 335k; always-fork 61.9%, 41.3, 304k; stop at call 20 37.6%, 18.7, 130k.
  On the 141 routed tasks: continue 75.2%, reset 57.4%, fork 47.5%, the diff at call 20 already correct 14.2%.
- Overlap on routed tasks (continue/reset/fork repaired): 111: 60, 110: 20, 101: 5, 100: 21, 010: 1, 001: 2, 000: 32.
  Continue fails on 35; reset or fork repairs 3 of them. Hindsight best of three 83.5% against 82.0%.
- Controller (grouped 5-fold CV): 92% of routed tasks to continue, 4% reset, 4% fork, repair 80.9% at 33.4 calls.
  Recorded fallbacks: no penalty reaches mean calls in [34, 38] (always-continue averages 33.0), so lambda* = 0.0
  (closest to 36); no penalty stays within 1.0 point of always-continue, so lambda_cons = 0.01 (highest CV repair).
  FORK kept (largest share 3.5%).
- Frozen: `artifacts/controller.pkl` fe28d76f…, `artifacts/frozen_config.json` 029c1dfe…; Gate 3 PASS (Codex).
- Test collection launched 23:55 in four shards (`data/rb/test_s{0..3}.jsonl` = every fourth line of test_a + test_b),
  two GPUs on a borrowed idle node with the PI's consent.

## Additions after the external review of 2026-11-28 (PI instruction)

1. **Forced mid-run check, replay on stored records** (`scripts/rb_forced_check.py`; no model call). The harness runs
   the visible tests on the working tree at fixed calls from call 20 and ends the run when they pass. In this setting
   the visible tests are the graded tests, so the stored grade of each call's diff is the check result. Train (194
   tasks): once at call 20 ends 20 runs, saves 1.5% of calls [0.8, 2.4] and 1.8% of tokens; every 10 calls 4.0% and
   6.6%; every 5 calls 5.7% [4.3, 7.1] and 9.1% [6.5, 11.9]; every call 8.8% [6.8, 10.8] and 13.5% [10.0, 17.4].
   Repair rate unchanged by construction. The test-set replay is a secondary result, declared here before the test
   records exist.
2. **AppWorld cascade with a judge** (`scripts/aw_judge.py`, `scripts/aw_cascade.py`; declared before any judge output;
   $0.51 of API, ledger item closed). gpt-6-luna reads each of its 1,251 stored Challenge runs (instruction +
   transcript, no grade) and answers COMPLETED / NOT_COMPLETED; gpt-6.1-terra's stored run replaces the outcome unless
   the verdict is COMPLETED. Nothing fitted. Result (`results/summary/aw_cascade.json`): cascade 80.4% at $0.0176 per
   task; terra alone 82.3% at $0.0233; difference -1.9 points [-3.9, -0.1], cost 75.6% of terra [69.6, 80.8]; +6.8
   points [4.8, 8.7] over escalating the same share (58%) at random. The judge catches 85.4% of luna's failures and
   escalates 40.9% of its successes; AUC of p_completed 0.805. Adding the undeclared trigger: 81.4%, -1.0 [-3.0, 0.9],
   cost 76.9%. A perfect verifier: 86.4% at $0.0131. Not reviewed by Codex (its role is limited to Gates 1-4).
3. Late-checkpoint diagnostic (routing at call 40, cap 80, continue against reset) is planned after Gate 4; the engine
   file is left untouched until then so that its hash matches the frozen configuration.

## Notes after the second external review (2026-11-28 00:15 ET)

- **The six train units that are not usable.** All six are python-dotenv tasks with one cause: a test of that repository
  creates an unreadable `.env` file inside the working tree, and the checkpoint copy at call 20 (`cp -a`) fails on it.
  The engine records `base_error` before any branch runs, so the exclusion does not depend on a branch outcome. The
  same rule (status `base_error` left out, listed with its cause) applies to the test records; none so far.
- **Forced check, two limits to state with the result.** (a) The saving is in model calls and tokens; every check is one
  run of the visible tests, so checking every call costs the most test time. Every 5 calls keeps most of the saving
  (9.1% of tokens against 13.5%) with a fifth of the test runs. (b) Here the visible tests are the graded tests. With
  partial tests (the E1 setting) a check that passes can end a run whose patch fails a withheld test.
- **Cascade statistics checked by Codex** (pairing, scenario bootstrap, cost accounting, no leakage, every number
  reproduced). Its note: these are stored-run replays, and the random comparator matches the escalated share, not the
  dollar cost. The judge prompt and the rule stay as they are; no tuning.
- **Freeze rule.** After the call-40 diagnostic no new experiment is started; what follows is figures and writing.

## Route B: prospective test (250 tasks, 7 repositories) and Gate 4 — 2026-11-28

Collection: `results/raw/rb_test/s0..s3`, 250 units, all `ok` (no `base_error`), 176 routed at call 20.
Evaluation: `scripts/rb_analysis.py eval`, output `results/summary/rb_eval.json` (job 1831081); forced-check replay
`results/summary/rb_forced_check_test.json`.

| Policy | Repair | Mean calls | Mean tokens |
|---|---|---|---|
| Always CONTINUE (G3) | 85.6% | 31.0 | 353k |
| Frozen controller, lambda* = 0.0 | 84.0% | 31.3 | 345k |
| Frozen controller, lambda_cons = 0.01 | 84.4% | 31.2 | 345k |
| Random routing, same proportions (G2) | 84.6% | 31.4 | |
| Always RESET_WITH_DIGEST (G4) | 71.6% | 34.9 | 286k |
| Always FORK_JOIN (G5) | 68.0% | 39.1 | 266k |
| Stop at call 20 | 44.4% | 17.9 | 115k |

- Controller routing: 94.3% CONTINUE, 2.3% RESET, 3.4% FORK at lambda*; 95.5 / 1.7 / 2.8 at lambda_cons; no stop.
- **Endpoint A: not met.** pi(lambda*) vs G1 −1.6 points [−3.2, −0.4]; vs G2 −0.6 [−1.3, +0.1].
  G1 is the largest cap (54): the policy averages 31.27 calls, an uncapped run 30.99, so no cap within B_max matches
  the policy's calls (`budget_matched: false`). The comparator spends 0.9% fewer calls.
- **Endpoint B: not met.** pi(lambda_cons) vs G3 −1.2 points [−2.0, −0.4]; call saving −0.5% [−1.1, −0.1];
  token saving +2.4% [−0.1, +5.3].
- Forced visible-test check on the always-continue runs (test): once at call 20 ends 37 runs, saves 1.9% of calls
  [1.2, 2.6] and 2.7% of tokens; every 10 calls 4.4% / 7.7%; every 5 calls 6.1% [4.1, 8.1] / 10.5% [6.8, 13.7];
  every call 8.8% [6.7, 11.0] / 15.0% [11.4, 18.2]. Repair unchanged by construction. Train and test agree.
- **Gate 4 (Codex): FAIL, solely on G1 strict matching** — not identifiable within caps 20–54. Hashes, test split,
  pairing, 5,000-draw repository bootstrap and reproduction of every number verified. First round also found that
  the G2 interval resampled a fixed comparator; fixed by re-matching proportions inside every draw (interval moved
  from [−2.0, +0.5] to [−1.3, +0.1]); earlier output kept as `rb_eval_v0_before_gate4_fix.json`.
- Seven test repositories: the repository bootstrap has seven clusters.

## Late-checkpoint diagnostic (call 40, cap 80, CONTINUE vs RESET_WITH_DIGEST) — 2026-11-28

Train repositories, 200 units (`results/raw/rb_late/a,b`; engine switches `HG_RB_TC=40 HG_RB_BMAX=80 HG_RB_NOFORK=1`,
added to `harness_graph/routeb.py` after Gate 4; defaults unchanged). 199 usable (one python-dotenv unit, the same
unreadable `.env` copy failure), 67 unsolved at call 40. Output `results/summary/rb_late.json` (`scripts/rb_late.py`).

- Routed tasks (67): CONTINUE 64.2%, RESET 49.3%, delta −14.9 points [−25.4, −1.7]; the diff at call 40 is already
  correct on 19.4%. Outcome pattern continue/reset: both 29, continue only 14, reset only 4, neither 20.
- All tasks (199): CONTINUE 87.9% at 36.0 calls and 541k tokens; RESET 82.9% at 38.9 calls and 432k tokens;
  delta −5.0 [−10.0, −0.5]; hindsight best-of-two 89.9%.
- Exit reasons of the 67 CONTINUE runs: 43 end, 16 call budget, 6 context exceeded, 1 format errors, 1 visit cap.
  RESET runs: 27 end, 35 call budget, 5 visit cap, 0 context exceeded.
- Reading: moving the checkpoint from call 20 to call 40 does not turn the reset into the better action; the
  context-preserving run stays ahead while the reset spends more calls and fewer tokens.

**Freeze (PI instruction after the second external review): no new experiment after this diagnostic.** Open item:
E2 read-out waits on two engine-error records of seed 4 being run again (job hg_e2_s4r).

## Third agent benchmark: PlanCraft (PI decision 2026-12-07; written before any PlanCraft model call)

The PI lifted the freeze of 2026-11-28 for this block: breadth beyond two agent benchmarks. No GO/NO-GO gate; the block
is built, run and reported whatever it shows.

- Benchmark: `plancraft` 0.4.9 (pip, text mode, no container; tasks and oracle recipe search bundled). A task gives an
  inventory and a target item; the agent moves and smelts items until the target is in the inventory. 17% of tasks are
  impossible and count as solved only if the agent declares them impossible. Evaluation set: `test.small` (117 tasks:
  40 easy, 20 medium, 37 hard, 20 impossible). Prompts and the runner are debugged on `train` tasks only.
- Graphs (one conversation each; same system prompt, few-shot example and tools `move`, `smelt`, `think`, `search`):
  - `pc-g0-incremental`: node `act` (the model emits one action per call; the environment executes it and returns the
    new inventory, or the recipe text for `search`; `impossible` is available). Edges: `act` -> END when the environment
    reports the target crafted, when the model emits `impossible`, or at the call cap.
  - `pc-g1-plan-act`: node `plan` (one call writes the crafting steps into the same conversation, no action) -> `act` on
    `next`; `act` as above.
  - `pc-g2-gate-act`: node `assess` (at most 5 calls with `think` and `search` only, ending with FEASIBLE or IMPOSSIBLE)
    -> END with `impossible` on IMPOSSIBLE; -> node `act_noexit` on FEASIBLE or when the 5 calls are used up;
    `act_noexit` is `act` without the `impossible` action. Edges out of `act_noexit`: END on target crafted or call cap.
  - Cap: 30 model calls per episode over all nodes (the benchmark's 30-step limit); a 3-format-error limit.
- Models: gpt-6-luna and gpt-6.1-terra, reasoning effort low, prices as in the AppWorld manifests. Three runs per
  (model, graph, task): 2,106 episodes.
- Spending: smoke on 12 `train` tasks x 3 graphs with gpt-6-luna (cap $1) and with gpt-6.1-terra (cap $3); panels capped
  at $15 (luna) and $60 (terra) per output file. If the terra projection from its smoke exceeds $60 the PI is told
  before the panel starts. Ledger items are added to `data/aw/api_ledger.json` before each start.
- Read-outs, fixed now (`scripts/pc_analysis.py`; tasks redrawn, 4,000 draws, seed 0; strata kept by redrawing inside
  easy / medium / hard / impossible):
  1. Success per configuration, overall and per stratum, with mean calls, tokens and USD.
  2. Per-task graph choice within a model: chosen on two runs, scored on the third, each run held out in turn; against
     the fixed graph chosen on the same two runs (the procedure of `scripts/aw_frontier.py`). Hindsight gap alongside.
  3. The same over all six (model, graph) configurations.
  4. Executed-outcome cascade (replay): gpt-6-luna with its best fixed graph first; gpt-6.1-terra's stored run of its
     best fixed graph replaces the outcome when the luna episode did not end with the target crafted (an outcome the
     environment reports; a luna `impossible` declaration therefore escalates). Against terra alone and against
     escalating the same share at random; cost per task. "Best fixed graph" = highest mean over the three runs, a
     hindsight choice that is stated with the result.
  Reading: descriptive, with intervals. A positive per-task gain is a result like any other; this benchmark has headroom
  by design (the `impossible` exit helps impossible tasks and costs solvable ones).
- Not done: no router fitted on task features, no judge model, no step-cap extension, no local model.

### PlanCraft: corrections after the design check (Codex thread 01a253fd, 2026-12-07; before any model call)
- Call cap: a global limit of 30 model calls per episode counts planning, assessment, verdicts, `think`, `search` and
  malformed outputs; the action of call 30 is executed and no call 31 is made.
- Parsing: the first line of the reply that starts with an allowed action name followed by a colon is the action; any
  other text is ignored. A reply without such a line is a format error and gets the list of allowed actions back; three
  consecutive format errors end the episode. The reply of `plan` is never parsed as an action. `assess` accepts `think`,
  `search` and `verdict: FEASIBLE` / `verdict: IMPOSSIBLE`; five assessment calls without a verdict count as FEASIBLE.
- `pc-g2-gate-act` is an upfront feasibility assessment plus the irreversible removal of later `impossible` exits; a
  difference from g0 belongs to that package, not to the assessment alone. g1 tests a compulsory planning call against
  discretionary `think`. Restrictions are enforced by the runner for every task alike, never from a task label.
- Frozen inputs: one rendered system prompt and few-shot example for all arms (`graphs_pc/prompt.json`, drawn with
  `random.seed(0)`), output allowance 1,024 tokens, and recipe-search text drawn with a seed derived from the item name.
  The model sees the target, the inventory and tool feedback only; labels, strata, optimal paths and the benchmark's
  correctness fields stay with the evaluator. The record keeps `crafted` (the target is in the inventory, as the
  environment shows) apart from `resolved` (the benchmark's success, which uses the impossible label).
- Statistics: whole tasks are redrawn inside the four strata with all configurations and runs; graph choices, hindsight
  maxima and random-escalation shares are recomputed inside every draw; configuration order and tie rules as in
  `scripts/aw_frontier.py`. There are 117 task clusters; with within-stratum standard deviations of 0.3 to 0.5 of the
  task-level differences, a difference of roughly 8 to 13 points is detectable at 80% power, so effects of one or two
  points are not resolved by this block. Read-outs 2 and 3 concern tasks already observed, on a fresh run; the cost of
  the runs used to choose is left out.
- Cascade: escalation uses `crafted` only, so every `impossible` declaration by gpt-6-luna escalates; runs are paired by
  run index; cost = luna run plus the terra run when it is started; both graphs are chosen in hindsight and reselected
  inside every draw. Because every kept luna outcome is a verified success, the cascade is at least as accurate as the
  paired terra runs by construction; cost and the comparison with random escalation of the same share are what it shows.
- The `impossible` exit creates a potential trade-off between impossible and solvable tasks (replaces "headroom by
  design"). A panel cut short by its spending cap is reported as incomplete and not analysed on the finished subset.

### PlanCraft: first panels discarded (2026-12-08, before any result was used)
`PlancraftEnvironment` keeps and edits the inventory dict it is given. The runner passed each task's dict to every
episode of that task, so concurrent episodes changed one another's inventory (seen in transcripts: item counts dropping
without a move). Both smokes and both panels (2,106 + 72 episodes, $3.69) are discarded and kept under
`results/raw/pc_discarded_shared_inventory/`; their read-out was printed once and is not used. Fix: the inventory is
copied per episode, and each start ends with a check that no task inventory changed. Protocol, graphs and caps are
unchanged; the smoke is repeated with two runs per cell to exercise concurrency, then both panels run again.

### PlanCraft: result of the rerun panels (2026-12-08; checked by Codex, thread 01a253fd)
2,106 scored episodes, no engine error, no missing cell; $0.82 (gpt-6-luna) + $3.29 (gpt-6.1-terra); smoke $0.07.
`results/summary/pc_panel.json` (`scripts/pc_analysis.py`).
- Success, incremental / plan / gate: luna 58.4% / 62.1% / 60.4%; terra 98.6% / 98.9% / 96.9%.
  Terra minus luna, incremental: +40.2 points [33.0, 47.3]. Luna: plan minus incremental +3.7 [-0.3, 7.7], gate minus
  incremental +2.0 [-1.7, 6.0]. Terra: gate minus incremental -1.7 [-4.0, -0.3].
- Per-task graph choice on a held-out run: luna +1.1 [-1.1, 4.6] (hindsight gap 6.0); terra 0.0 (near saturation).
- Executed-outcome cascade (both models with the plan graph, chosen in hindsight): escalates 55%, 98.9% as terra alone
  (not lower by construction), 74.2% of terra's cost [65.2, 95.5], +16.5 points over random escalation of the same
  share [15.3, 17.1].
- Disagreement: two runs of one graph 5.8%, two graphs of one model 6.7%.
- Deviations found in the check, none with an effect on the panel: the assessment node looks for a verdict anywhere in
  the reply (all 698 verdicts also satisfy the first-line rule); malformed move/smelt arguments do not count toward the
  three-format-error stop (79 such replies, never three in a row); the API completion allowance is 3,072 tokens
  including reasoning (1,024 nominal plus 2,048 adapter headroom), the same in every arm; recipe-search text for three
  items differs between the two model processes in the order of an ingredient list. Calls, tokens and USD are
  summarized overall, not per stratum. The code is left as run.

## Nine-graph extension on AppWorld and PlanCraft (PI decision 2026-12-08; written before any model call of the extension)

**Why.** The heat map shows nine hand-designed graphs on SWE-smith and three on each of the other two benchmarks. The
PI asked for the same breadth of graph structures on all three. This is a descriptive panel: no pass/fail rule, no
selection of graphs after the fact; every graph listed here is reported.

**What does not transfer.** SWE-smith's check node runs the task's tests. AppWorld and PlanCraft have no tests the
harness can run, and the benchmark grader is not given to any node. The check rows therefore use a model judge (the
same model as the agent, in a fresh conversation, no tools, no grader output). "Reproduce the bug first" has no
counterpart; each benchmark keeps its own third graph from the first panel in that row (AppWorld: whole program,
rewrite; PlanCraft: feasibility gate).

**Graphs (six new per benchmark; the three of the first panel are not run again).** A run "ends on its own" when the
agent calls `complete_task` (AppWorld) or declares the target impossible (PlanCraft; crafting the target is reported
by the environment and ends every graph at once).

| Row | Nodes | Edges |
|---|---|---|
| Summarize long context | `act`, `compact` | `act` –context_high→ `compact` (the last prompt exceeded the threshold) –next→ `act`; `compact` = one call writes a summary, the conversation is replaced by the task head, the summary and (PlanCraft) the current inventory. Threshold 16,000 prompt tokens on AppWorld (the SWE-smith value), 3,000 on PlanCraft (first prompt about 1,100 tokens); both set from stored prompt sizes, before any outcome of these graphs |
| Self-review | `act`, `review` | `act` –ends on its own→ `review` (one message in the same conversation: verify each requirement, then finish again) –next→ `act2` → END |
| Self-review, fresh context | `act`, `compact`, `review` | as above, but `compact` replaces the conversation by a summary before `review` |
| Judge check, retry | `act`, `judge` | `act` –ends on its own→ `judge`; `judge` –pass→ END; –fail→ `act` with the judge's reasons, at most twice (third visit of `act` allowed, a fourth ends the run) |
| Judge check, find cause, retry | + `reflect` | `judge` –fail→ `reflect` (one call: diagnosis, at most 6 sentences) –next→ `act` |
| Judge check, find cause, restart | + `reset` | `reflect` –next→ `reset` (a fresh task world or environment and a fresh conversation that holds only the diagnosis) –next→ `act` |

All model calls of every node, the judge included, count against the same call cap (AppWorld 50, PlanCraft 30) and
are in the cost. A judge reply without a parsable verdict counts as pass and is counted in the record. On AppWorld a
world keeps accepting calls after `complete_task`; a later `complete_task` replaces the stored answer (checked in the
package source and with a no-model probe), so a run that is sent back is graded on its last state. After a send-back
the harness cannot read a second completion from the world's flag (it stays set), so it treats an executed block that
contains `complete_task(` and did not raise as the new completion. On PlanCraft a send-back withdraws the declaration;
the final declaration state is the graded one.

**Panel.** PlanCraft: 6 graphs × 117 tasks × 3 runs × 2 models (4,212 new episodes), same prompt file, caps and models
as the first panel. AppWorld: 6 graphs × 417 Test-Challenge tasks × 2 runs (runs 0 and 1) × 2 models (10,008 new
episodes); two runs instead of three to stay inside the spend ceiling. Read-out: success per graph by the benchmark's
difficulty levels and overall, mean tokens and cost; paired difference of each new graph to the incremental graph of
the first panel on the same tasks and run indices, task bootstrap (AppWorld: scenario clusters, as before). The first
panel ran earlier, so the comparison is across two collection dates with the same model ids.

**Spend.** Hard caps: PlanCraft $3 (luna) + $12 (terra); AppWorld $20 (luna) + $170 (terra). Smoke gate first: every
new graph on 4 tasks with luna (cap $0.5 per benchmark), records read for path, send-backs, judge verdict parsing and
grading before the panels start. Ledger: `data/aw/api_ledger.json` (about $102 spent of the $400 ceiling before this).

### Nine-graph extension: corrections after the implementation check (Codex thread 01a253fd, 2026-12-08; before any panel run)

- **AppWorld completion after a send-back (blocking, fixed).** Reading a new completion from the text of the executed
  block was wrong in both directions. The worker now has two operations: `reopen` sets the task record back to active
  and keeps the earlier status and answer; `restore` puts them back. A send-back calls `reopen`, so the world's own
  flag reports the next real `complete_task` call; a run that is sent back and stops before a new completion is closed
  after `restore`, so its earlier completion stands (as a patch stands on SWE-smith when a retry runs out of calls).
  Checked on a real world without a model: a comment that contains `complete_task(` does not count, a completion
  followed by an exception does, and `restore` brings back status and answer.
- The token cap of the first panel (`--total-tokens 200000`) is passed on every AppWorld start of the extension.
- PlanCraft: the stored transcript starts with the original first observation after a compaction; the send-back test
  now declares first and then runs into the cap; the test fixture uses the train split.
- `aw_run.py` takes either `--out` or `--out-dir` with `--name`.
- No new node receives grader output or the task label; the three graphs of the first panels do not enter any new path.
- Wording the report carries: the rows are analogous, not identical harnesses (same-model transcript judge without
  tools instead of executed tests; unparsed verdicts pass; PlanCraft reviews only `impossible` declarations); at most
  two judged send-backs and the third attempt is scored without another judge (SWE-smith allows three checks); a
  "fresh" conversation keeps the task head (AppWorld: also the shell) and a restart keeps the head plus the diagnosis;
  PlanCraft compacts at 3,000 tokens without a compaction limit; differences to the first panel pair tasks across two
  collection dates, identical run indices are not identical random draws, and the intervals do not cover drift of the
  hosted models.
- Spend caps before the panels: PlanCraft $5 (luna) and $15 (terra), raised from $3 and $12 because the smoke showed up
  to twice the calls of the incremental graph; AppWorld unchanged.

PlanCraft smoke (8 tasks, 6 graphs, luna, $0.02): every path, the judge verdicts (11 ACCEPT, 3 REJECT, none unparsed),
one restart and five fresh-context reviews were read in the records; compaction did not fire on these short runs.

AppWorld smoke (4 tasks, 6 graphs, luna, $0.07, after the fix): 24 records scored, no engine error; paths, reopen and
restore, judge verdicts (7 COMPLETED, 14 NOT_COMPLETED, none unparsed) and six restarts were read in the records.
Panels started 2026-12-08 12:45 ET: PlanCraft `results/raw/pc_ext/`, AppWorld `results/raw/aw_ext/`.

### Nine-graph extension: result (2026-12-08; numbers checked by Codex, thread 01a253fd)

All four panels are complete: 5,004 scored AppWorld runs and 2,106 scored PlanCraft runs per model, one scored record per
cell. Spend: PlanCraft $1.50 (luna) + $5.24 (terra); AppWorld $15.80 + $116.39; smokes $0.09. Analysis
`scripts/ext_analysis.py` -> `results/summary/ext_panel.json`. Codex recomputed every success rate, paired difference
and interval from the raw files and found no difference.

- AppWorld: no added graph shows a detectable improvement over incremental. Largest positive estimate: luna self-review
  +2.9 [-0.1, 5.9], 25.7% more calls. Judge + find cause + restart: -21.0 [-25.8, -16.2] (luna), -21.6 [-26.6, -16.7]
  (terra); 355 of 451 and 227 of 339 restarted runs end on the token cap; all 251 runs with no model call after the last
  reset fail. Discarded worlds are not graded, so the loss is not attributed to false rejections alone. Terra compaction
  -5.4 [-8.5, -2.5]. Difficulty 1 on matched runs: incremental 79.2% vs judge-and-retry 71.5% (luna), 91.7% vs 83.3% (terra).
- PlanCraft: terra 96.9-98.9% on all nine graphs. Luna: judge + find cause + restart +5.4 [1.1, 10.0] at 9.9 vs 6.7 calls
  (one of six comparisons, no multiplicity correction); the other five between -0.6 and +1.4.

Deviations and corrections:
1. Seven cells (two PlanCraft luna, five AppWorld luna) first ended as engine errors because the provider's content
   filter rejected a request; they were rerun by resubmitting the same command. Failed records stay in the files.
2. `runs_sent_back` in the first version of the analysis required a second judge visit on the judge-and-retry graph and
   undercounted (41.0% -> 57.3% luna, 30.1% -> 39.1% terra on AppWorld); it now counts re-entry into execution.
3. The file cost in `ext_panel.json` sums scored runs only and is labelled so.
4. Exploratory addition after the results (proposed in the claim audit, refine-logs/REVIEW_TOPOLOGY_CLAIMS_20261208.md):
   `scripts/pc_ext_selector.py`, per-task choice over all nine PlanCraft graphs on stored runs. Luna: hindsight 72.6% vs
   best fixed 63.8%; choice on a new run -1.4 [-4.3, 4.6] with two labelled runs, +1.0 [-1.1, 2.7] with one.

## Round 2 (2026-12-08): engine fixes, Study A, Study B

Source: `idea-stage/IDEA_REPORT.md` (design), `refine-logs/REVIEW_SYSTEM_AUDIT_20261208.md` (defects). The published
report is not changed by this round. Spend: Study A cap $20, Study B cap $105, reserve $25, ledger ceiling $400.

### Engine fixes made before any new run (no API)
| Defect | Fix | Test |
|---|---|---|
| D2 AppWorld restart discarded the world, then could not afford a call | `_reset` asks `Ctx.cannot_afford` for the first call of the new attempt before the new world is built and again when it stands; only then is the earlier world discarded; otherwise the run stops, the earlier world stays and its completion is restored; the record carries `reset_declined` | `tests/test_engine_fixes.py` |
| D10 judge reply without a verdict passed silently (AppWorld, PlanCraft) | the record keeps `verdict: UNPARSED` with `fallback: pass`; the rule is a node parameter `on_unparsed` (default `pass`) | same file |
| D3 check read a loose summary line, lost pytest's exit status, cut the log at 300 lines | `check.TEST_CMD` returns every failure row, the last lines and pytest's exit status; `parse_suite` accepts status 0 and 1 (2 only with pytest's collection-error banner) and requires the summary's failure count to equal the rows; an id ends before ` - message`, after its parameter bracket if it has one. A check without a measured baseline still passes untested unless the graph sets `baseline: required` (Study B does) | `tests/test_executor.py::test_parse_failures...` |
| D7 a failed diff read as an empty patch; files the agent created were left out | `Workspace.diff` raises on failure; with `new_files` the diff is every tracked change plus the Python files the agent created, built in a throw-away index from the initial commit (what the agent staged plays no part); the check then counts created Python files as changes and removes created test and test-configuration files; `inventory()` lists changed and untracked files | `tests/test_container.py` (real image) |
| D6 a failed restore went unnoticed | `Workspace.restore` (tracked files back to the initial commit, untracked files that are not ignored removed) raises unless `git status` is clean; the SWE `reset` node also checks that the diff is empty | same |
| PlanCraft runs had no seed | `pc_run.py --seeded` sends seed = sha256(episode id) + call number; recorded in the manifest | - |
Open for Study B: terminal capture at the end of a run with a genuine continuation, worker branches and the shared budget ledger.

### Study A protocol (frozen before the held-out runs)
Question: after a finished base run, is a second attempt with a router-chosen graph better than a second attempt with
the base graph on the same flagged runs?
- System (nodes and edges). Base B = incremental graph, gpt-6-luna, run to its end. Edge B -> Router D, always, carries
  the task text and B's transcript. Router D = one gpt-6-luna call (reasoning effort low, 400 visible output tokens plus 2,048 for hidden reasoning), prompt in
  `scripts/sa_router.py` (`ROUTER`), nine graph descriptions, lessons file. Edge D -> END on `decision: KEEP`: B's
  result stands. Edge D -> second attempt on `decision: <graph>`: carries the task only; the graph starts in a fresh
  environment; its result replaces B's. No grader signal reaches D.
- Split (frozen, `data/sa/split.json`, seed 20261208, made before any lesson was written). AppWorld Test-Challenge:
  70 held-out scenarios (210 tasks), 69 discovery scenarios (207 tasks). PlanCraft test.small: 58 held-out, 59 discovery
  tasks, split within (stratum, impossible).
- Lessons: one gpt-6.1-terra call per benchmark on stored runs of discovery tasks only (45 first attempts with
  transcript ends, grader outcomes and per-graph fresh-run success, plus the table of fresh-run success by graph);
  frozen in `data/sa/lessons_<bench>.txt` with the case list and the prompt hash.
- Development: the router is run on stored discovery base runs (run 0 and 1) and scored with stored fresh runs of the
  other run index (`sa_analysis.py --mode stored`). These outcomes also informed the lessons and come from the engine
  before the fixes: development evidence only. The prompt may change here. `sa_router.py freeze` then records the
  hashes of split, lessons, prompt, graph files, this script and the call settings; held-out routing refuses any other state.
- Completeness: arms are frozen and estimates are produced only on the complete panel (420 AppWorld and 232 PlanCraft
  base runs with decisions, every flagged run with all its second attempts). Dollars per task use scored attempts;
  the cost of attempts that did not end in a scored record is reported separately.
- Transcript shown to D: AppWorld = model replies and outputs after the documentation step, each piece cut at 1,500
  characters; PlanCraft = the conversation after the task message plus the environment's end status; both are cut to
  6,000 head + 20,000 tail characters when longer. Parsing: the last line that starts with `decision:`; anything else is UNPARSED and treated
  as KEEP; both are recorded.
- Fresh held-out runs. Base: AppWorld runs 10 and 11 on 210 tasks, PlanCraft runs 10-13 on 58 tasks (seeded). Second
  attempt of base run k = run k + 10 of the arm's graph on the same task (a fresh, independent run). Budgets as in the
  nine-graph extension (AppWorld 50 calls and the token cap of that panel, PlanCraft 30 calls).
- Arms (differ only in the second attempt of flagged runs): base graph again; router's graph; random = the router's
  choices reassigned to the flagged runs by one seeded permutation (a run can draw its own; frozen in
  `data/sa/<bench>_arms.json`; exact frequency match; one assignment, not an average over assignments); strong = gpt-6.1-terra with the base graph. Arms that name the
  same graph for a run share that run.
- Endpoints. Primary: router's graph minus base graph again, success on all held-out base runs, paired, 10,000 draws of
  scenarios (AppWorld) or of tasks within strata (PlanCraft). Secondary: router minus random (individual assignment);
  base again minus base only; strong minus base again; dollars per task with base run, router call and second attempt.
  Reported next to every contrast: flag rate, share of flagged runs that had failed, router decision counts, unparsed count.
- Engine: fixed engine above (the restart graph differs from the stored panel in the declined-restart case).
- Spend: lessons $0.2, development router calls $0.5, base runs about $1.5, router $0.5, small-model second attempts
  about $3, strong-model second attempts about $6; hard caps per file, total cap $20.

### Study B protocol (frozen before the first hosted Study B run)
Questions: on bugs that span several files, does an orchestrator with workers beat one loop at the same call cap, and
what does a second stage add after a failed first stage, by model and by whether the first stage's patch is kept?
- Tasks (frozen, `data/sb/tasks.jsonl`, sha256 070cbcbe..., `scripts/sb_tasks.py`, seed 20261208): 300 of the 327
  tasks of `data/c1/confirm.jsonl` with two or more gold files and no hosted-model run in `results/raw`; equal
  repository quotas lowered to what a repository has (7 to 26 per repository, 15 repositories; 286 tasks with two files,
  14 with three). Two runs (seeds 0, 1). Tests visible. `data/sb/rehearsal.jsonl`: 40 other multi-file tasks for the
  local rehearsal, never analysed.
- Common to every arm: workspace = the task repository with the failing tests in place; check node =
  `check.run_check` (diff not empty, changed files compile, reproduction script if any, visible suite against the
  baseline measured on the healthy repository; baseline required); final diff = tracked changes plus Python files the
  agent created; grading in a clean copy. After every arm ends, the same check is run once more on its workspace and
  recorded (`terminal_check`). Code: `harness_graph/teamb.py`, `scripts/sb_run.py`, graph `graphs_sb/sb-check-retry.yaml`.
- B1 single loop. Node `solve` (agent loop, gpt-6-luna) -> on the finish command -> node `check` -> pass: END; fail:
  back to `solve` with the test output (3 visits each). 50 model calls.
- B7 the same graph with gpt-6.1-terra.
- Second stage (B4, B5, B6). Edge B1 -> second stage when B1's terminal check failed (never the grader): carries B1's
  whole conversation, a copy of its workspace directory (repository and scratch files) and the check's feedback. The
  conversation receives one message: the check's feedback, one sentence on the repository, "You have 50 more
  responses". The same graph starts again at `solve` with fresh visit counts and 50 more calls.
  B4: gpt-6-luna continues, patch kept. B5: gpt-6.1-terra continues, patch kept. B6: gpt-6.1-terra continues, repository
  restored to the initial commit (the sentence says so; scratch files stay). A B1 run whose terminal check passed keeps
  its outcome and cost in B4, B5 and B6. An engine error in a branch is retried once on a new copy.
- B2 orchestrator with workers, all gpt-6-luna. Orchestrator O (one call): receives the task, the failing visible
  tests (ids, the output of the first three) and the list of Python source files; writes up to three lines
  `SUBGOAL <file>: <what>`. A reply without a readable line falls back to one worker with the whole task (recorded).
  Edge O -> worker i for every subgoal: the task plus the worker's part and the names of the other parts. Worker i: an
  agent loop in its own conversation on its own copy of the initial repository; ends on the finish command or its cap.
  Edge worker i -> integrator, always: the worker's diff. Integrator I: `git apply` of every diff in order, all or
  nothing per diff; the common check. pass: END. fail: I's own conversation (task, parts, what merged, the diffs that
  did not, the check's feedback) walks the B1 graph from `solve`. Calls: O 1; workers 30 shared equally (30, 15 or 10
  each); I may use what is left of 50 after the calls O and the workers actually made (at least 19).
- B3 = B2 with gpt-6.1-terra as O; the code path is the same. Every arm has its own seeds (the episode id names the
  arm), so B3 and B2, and B4, B5 and B6, are independent realizations, not common random streams.
- Named differences inside B2 - B1 beyond those in the idea report: the orchestrator receives the failing tests' output
  and a file list up front; the merged result is checked before any integrator call; every conversation has its own
  wall-time allowance; a worker's file assignment is an instruction, not a write restriction.
- Resume: the end state of a B1 run that needs a second stage (conversation, check verdict, workspace directory) is
  written to disk before its record; a later start runs missing branches from it and never repeats a scored B1.
  Analysis (`scripts/sb_analysis.py`): B4, B5 and B6 carry B1's outcome and cost when B1's terminal check passed, add
  B1's cost otherwise, and an arm with a missing unit is left out of the estimates.
- Contrasts (paired on task and seed; 10,000 draws of repositories with their tasks; runs of a task stay together):
  B2 - B1 (organizational package at an equal call cap), B3 - B2 (orchestrator model), B5 - B4 (second-stage model),
  B5 - B6 (keeping the first stage's patch), B5 against B7 (two policies; success and dollars side by side), B4 - B1
  (50 more calls of the same model). Dollars per task for every arm; the B1 prefix is part of B4, B5 and B6.
- Reported with every arm: how often its distinguishing part acted. B2/B3: number of subgoals, share of runs where the
  merged check passed without the integrator, share of diffs that merged, integrator calls. Second stage: share of B1
  runs that entered it, calls used. Check: verdict counts and reasons.
- Order and gates. (1) Unit tests. (2) Local rehearsal with Qwen3.8-27B on rehearsal tasks: every arm's code path runs,
  engine-error rate under 5%. (3) Codex reads the code. (4) Hosted smoke: 20 rehearsal tasks, one seed, all seven arms,
  cap $6: measures dollars per run of every arm; the panel sizes below are confirmed or cut from those numbers.
  (5) Panels under file-level caps, total $105. If the projection from the smoke exceeds the cap: B3 is cut first, then
  the second stage is run on seed 0 only.

### Study A held-out results and follow-ups (2026-12-09)
Held-out read-out (registered): `results/summary/sa_aw_fresh.json`, `results/summary/sa_pc_fresh.json`; both reproduced
by Codex from the raw records (thread 01a25889). Router's graph minus base graph again: AppWorld +1.4 [-1.2, 3.8],
PlanCraft +2.2 [0.0, 5.2]. Base graph again minus base run only: +4.3 [1.7, 7.4], +3.0 [0.9, 5.6]. Strong model minus
base graph again: +12.4 [7.4, 17.9], +25.4 [16.8, 34.5].
Correction after the read-out: `sa_analysis.py` charged the second attempt's cost a second time in place of the
router call's cost (AppWorld policy dollars overstated by $0.00067 per run, PlanCraft understated by $0.00006); the
call's cost now has its own field and is charged on every unit of every two-attempt arm. Success numbers are unchanged.

Follow-ups, written after the held-out results were seen (exploratory), proposed in the result discussion with Codex:
- F1 fixed alternative graph. Question: does the router beat one fixed graph on its own flags? Arm: every flagged run
  gets the graph the router chose most often on discovery data (AppWorld `aw-g5-review-fresh`, PlanCraft
  `pc-g1-plan-act`). Missing cells: 17 + 6 (`data/sa/<bench>_cells_fixed_luna.txt`). Contrast: router - fixed.
- F2 strong model on every run. Question: where does the cascade (base run, router flag, strong second attempt on
  flags) sit against the strong model alone, in success and dollars? New cells: gpt-6.1-terra with the base graph on
  the 283 + 165 runs the router kept (`data/sa/<bench>_cells_keep_terra.txt`); with the stored strong second attempts
  on flagged runs this gives one strong attempt for every unit. Arms: small only, cascade, strong only; the strong-only
  arm pays one strong attempt, the cascade pays base run, router call and the flagged strong attempts.
- F3 (no new runs) the router's flags against rules read from the base run's end state (AppWorld: token-budget exit;
  PlanCraft: target not crafted), and a hindsight bound over the measured second attempts.
Caps: F1 $0.3, F2 AppWorld $9, PlanCraft $1.2; all inside the Study A allowance of $20. Script: `scripts/sa_followup.py`.
- F4 which signal says where the strong model is worth its price (added 12-09 after F1-F3 were read with Codex;
  exploratory). One gpt-6-luna call per held-out base run returns `score: N` (0-100, probability that the grader
  rejects the attempt), once with the transcript and once from the task text alone (no lessons, no graph list).
  Policy family: small model first, runs ranked by a signal, the top of the ranking gets one strong attempt until the
  mean dollars per run reach the router cascade's dollars; nothing is fitted. Signals compared at that budget: score
  with transcript, score from the task alone, tokens and model calls of the first attempt, the router's flag, random
  order. A model-based signal pays its call on every run. Outcomes: the stored held-out records (every unit has a
  small and a strong result). Script `scripts/sa_scorer.py`, cap $0.9.

### Study A, F5: prospective test of the allocation finding (frozen 2026-12-09 before any F5 run)
F4 read-out (exploratory, `results/summary/sa_<bench>_scorer.json`, reproduced by Codex): at the router cascade's
dollars, escalation ranked by the transcript score reaches 81.5% on AppWorld against 71.7% for the task-only score
(+9.9 [6.4, 14.3]) and 74.8% for first-attempt tokens (+6.8 [3.3, 11.4]); PlanCraft 92.7% against 73.7%.
F5 design (proposed by Codex in the result discussion, thread 01a25889; checked by me):
- Tasks: AppWorld `test_normal` (168 tasks, 56 scenarios; no record of any use in this project). 40 scenarios in
  ascending SHA-256 of `sa-f5/20261209/<scenario id>`, all three tasks each: 120 tasks (`data/sa/f5_tasks.txt`),
  two runs: 240 units.
- Collection for every unit: small base run (gpt-6-luna, `aw-g0-incremental`, runs 30 and 31); one gpt-6-luna score
  call with the transcript and one from the task text alone (the F4 prompts and settings, unchanged); one independent
  gpt-6.1-terra attempt with the base graph from the original state (runs 40 and 41). Same episode caps as before
  (50 calls, 200,000 tokens), reasoning effort low.
- Estimand: the cost-standardized allocation curve of F4 (runs ranked by a signal, escalated from the top until the
  mean dollars per run reach the budget, last run fractional; a retrospective curve, not an admission rule).
  Budget, fixed as a rule: 52% of the panel's mean strong-only dollars per run. Ties: ascending SHA-256 of
  `f5-tie/<task>/<run>`. Random escalation: its expected value, every run escalated with probability
  q = clip((budget - mean base dollars) / mean strong dollars, 0, 1). A budget below a signal's fixed dollars, or above
  what escalating every run costs, is reported as infeasible or saturated.
- Primary contrast: transcript-score allocation minus task-only-score allocation at that budget, both paying their
  score calls. Confirmed only if the two-sided 95% interval (10,000 paired draws of scenarios with their three tasks
  and both runs; budget and allocations recomputed in every draw) has its lower bound above zero; otherwise "not
  confirmed", saying whether the interval includes zero or lies below it.
- Secondary: transcript score against tokens of the first attempt, against random escalation, against small only;
  the strong model on every run as the accuracy and dollar reference. No non-inferiority claim.
- An incomplete panel produces no estimate; no unit is dropped to meet the allowance.
- Allowance: base $0.9, strong $5.1, scores $0.25 (total $6.25, inside what is left of Study A's $20).
  Script: `scripts/sa_f5.py`.

### Study A, F5 result (2026-12-09; `results/summary/sa_f5.json`, reproduced by Codex, thread 01a25889)
240 units complete, $4.54. Budget $0.00852 per run. Success at that budget: transcript score 87.7%, task-only score
85.0%, tokens of the first attempt 85.4%, random escalation 83.8%, small only 78.3% ($0.0020); strong on every run
92.1% ($0.0164).
- PRIMARY, transcript score minus task-only score: +2.7 [-0.4, 7.5]. Not confirmed; the interval includes zero.
- Secondary: minus tokens +2.3 [-0.8, 5.8]; minus random escalation +3.9 [0.4, 7.6]; minus small only +9.3
  [3.8, 15.6]; minus strong on every run -4.4 [-9.6, -1.3].
- The transcript score still ranks failed first attempts better than the task-only score (AUC 0.825 against 0.577).
  Codex's reading of why the dollar-matched gap shrank from F4: the small model fails less often on these tasks
  (headroom to the strong model 14.2 points against 23.3 in F4), so less of the budget's benefit depends on the order.
  Power: about 186 scenarios for 80% power at a 2.7-point gap; 16 unused `test_normal` scenarios remain.
- Study A statement agreed with Codex: (1) the registered comparisons do not show the router's individual graph choice
  beating fixed second attempts; (2) a second attempt helps, and the strong model is the largest lever; (3) allocation
  by the transcript score had a large exploratory gain; the prospective test supports it over random escalation only,
  not over the task-only score or tokens, and it stays below the strong model on every run.
- Study A spending stops here (about $18.3 of $20). A replication on about 150 new scenarios (about $17) is the PI's
  decision.
Later edits to the exploratory scripts (no new model calls): `sa_analysis.py` cost correction applied to the stored
summaries; `sa_scorer.py` reports random escalation as the mean of 200 orders and a status per signal (AppWorld
transcript minus random +9.6 [6.7, 13.9]; task-only minus random -0.2 [-3.6, 3.6]; PlanCraft +12.4 [7.2, 15.6] and
-6.6 [-12.2, -1.7]).

### Study B collection record (2026-12-08/09)
- Smoke (20 rehearsal tasks, one seed, seven arms): 92 records, no engine error, $1.09; projection for the panels
  about $35, so no arm was cut.
- Deviation 1, checkpoint crash. The cascade file stopped (exit 1) when the end state of a python-dotenv run could
  not be archived: the repository's tests leave a file without read permission. Repair: `container.save` and
  `online.clone_workspace` make the tree readable before copying; a failed checkpoint is recorded as an engine error
  and the unit runs again. `sb_run.py --after-patch <manifest id>` accepts the records written before the repair. One
  B1 unit was run again for this reason.
- Deviation 2, team file. The team job was already running with the old code: 112 units (python-dotenv, and runs whose
  baseline suite timed out) ended as engine errors, unscored, and were run again with the repaired code.
- Deviation 3, strong file: two engine errors (one a model-side output-limit error) run again once.
- Deviation 4, file allowances. The cascade file reached its strong-model allowance ($15) with second-stage units
  missing. Running counts per file had been looked at during collection; no contrast was computed. The allowance was raised to $30 (small model $8 to $10; team small $10 to $12),
  inside Study B's $105. No unit was dropped and no arm's definition changed.

### Study B result (2026-12-09; `results/summary/sb.json`, reproduced by Codex, thread 01a25889)
600 units per arm, complete. Repaired: B1 76.7%, B2 90.0%, B3 90.2%, B4 85.7%, B5 99.7%, B6 99.8%, B7 99.0%. Dollars per
task: 0.0075, 0.0081, 0.0102, 0.0117, 0.0206, 0.0213, 0.0255.
Contrasts: B2 - B1 +13.3 [8.4, 19.2]; B3 - B2 +0.2 [-2.2, 2.3] (merged check passes 37% against 27%, +10.0 [6.8, 13.9]);
B5 - B4 +14.0 [7.1, 22.4]; B5 - B6 -0.2 [-0.8, 0.4]; B4 - B1 +9.0 [5.9, 12.1]; B5 - B7 +0.7 [-0.2, 1.8], dollars
-0.0049 [-0.0113, +0.0030]; B2 - B4 +4.3 [-0.8, 9.6], dollars -0.0037 [-0.0070, -0.0008].
What B2 - B1 does not identify (Codex's diagnostics): B1 uses 18.9 of 50 calls and 104 runs stop on the check's
three-visit cap (102 not repaired); B2 repairs 82 of those 102, which is 82 of its 94 rescues. By B2's own number of
parts: one part (295 units) +24.4 [15.3, 35.5], two (240) +3.8 [0.5, 7.4], three (65) -1.5 [-8.3, 3.4]; the strata are
chosen by the orchestrator and differ in difficulty (B1 61%, 91%, 95%). B2 differs from B1 in evidence up front, a
fresh integrator conversation, more allowed check rounds, the plan, and separate workers, all at once.
The strong model is near ceiling on this task set, so B5, B6 and B7 separate on dollars only, and the B5 - B7 dollar
interval includes zero.

### Study B controls B8 and B9 (frozen 2026-12-09 before any control run; mechanism tests on a panel already read)
Question: how much of B2 - B1 is left once the single loop gets B2's evidence and check rounds (B8), and does giving
the plan's parts to separate workers matter (B9)? Same 300 tasks, seeds 0 and 1, gpt-6-luna, 50 model calls, same
check, same grading. Proposed in the result discussion with Codex; follow-up tests, not an independent confirmation.
- B8, single loop with the team's evidence and four visits. Node `solve` (agent loop) -> on the finish command -> node
  `check` -> pass: END; fail: back to `solve` with the test output. Both nodes allow 4 visits (B1: 3); four is the
  number of check rounds B2 allows (one merged check, three in the integrator's walk). Before `solve` starts, the first
  user message also carries the text the orchestrator receives: the failing visible tests (ids, at most 20), the output
  of the first three, the list of Python source files (`teamb.EVIDENCE`, the same construction `_evidence`). One
  conversation, one workspace. B8 changes two things against B1 together (evidence, fourth visit).
- B9, B2's plan with one worker. Edge stored B2 record -> B9: the parts (`team.subgoals`) of the latest scored B2 record
  of the same task and seed; no orchestrator call is made, the stored call's tokens and dollars are carried in B9's
  record (and are not charged to the spend ledger again). One worker, in its own conversation on its own copy of the
  initial repository, receives every part (`teamb.WORKER_ALL`) and the whole worker allowance of 30 calls. Edge worker
  -> integrator, always: the worker's diff. The integrator is B2's: `git apply`, the common check, on failure its own
  conversation (same `INTEGRATE` text; the line on what merged reads "The changes of all parts are in the repository")
  walks the B1 graph with what is left of 50 calls. For one-part plans, B9 is defined to retain B2's original
  execution unchanged: the B2 record is the B9 unit (295 units); B9 is run on the 305 units with two or three parts.
  B9 against B2 on those units is separate against combined execution of a fixed plan, with the differences in
  context, per-worker allowance and merging that come with it. B8's evidence collection runs inside its wall-time
  allowance (3,600 s; the suite and three tests take about a minute).
- Contrasts (paired on task and seed, 10,000 draws of repositories): B8 - B1; B2 - B8 (what is left of the team's
  advantage); B2 - B9 on all units and on the 305 multi-part units (separate workers for a fixed plan); B9 - B8.
  No threshold decides anything; every contrast is reported with its interval. Reported with the arms: B8's exits,
  check visits and calls; B9's merged-check pass share, integrator calls, worker exits.
- Reading agreed in advance: the remaining gaps are reported with their intervals; a near-zero estimate alone does not
  establish equivalence or sufficiency. B8 changes evidence and the fourth round together; B9 inherits the plan, the
  worker-then-integrator handoff and the fresh context from B2. The multi-part estimate is weighted by eligible
  task-seed units.
- Order: unit tests; Codex reads the code and this section; hosted smoke on the 20 rehearsal tasks, seed 0 (B8 on all,
  B9 on the multi-part plans stored in `results/raw/sb_smoke`), cap $0.6; panel file `results/raw/sb/controls.jsonl`,
  allowance $10 (projection B8 about $5.5, B9 about $2.5), inside Study B's $105 (about $51 spent).

### Study B controls, result (2026-12-09; `results/summary/sb.json`, reproduced by Codex, thread 01a25889)
Smoke: 30 records, no engine error, $0.16. Panel: 600 B8 and 305 B9 units, complete, $5.86; two B9 units were refused
by the provider (HTTP 400) and scored on a second start. Exploratory: controls chosen after the panel was read.
Repaired: B1 76.7%, B8 85.8% ($0.0069 per task), B2 90.0% ($0.0081), B9 90.5% ($0.0074).
- B8 - B1 +9.2 [5.8, 13.0]; B2 - B8 +4.2 [0.8, 8.4]; B9 - B8 +4.7 [1.4, 8.9].
- B2 - B9 -0.5 [-2.0, 1.0]; on the 305 multi-part units B2 94.4%, B9 95.4%, -1.0 [-4.3, 1.8]. On those units the merged
  check passes in 47.2% of B2 runs and 70.2% of B9 runs (+23.0 [13.5, 30.0]); calls 24.8 against 16.6; B9 costs
  $0.00069 less per task [0.00041, 0.00096].
- By B2's part count (strata chosen by the orchestrator): one part, B8 - B1 +15.3 [9.5, 22.4], B2 - B8 +9.2
  [3.0, 17.1]; two or three parts, +3.3 [0.9, 5.6] and -0.7 [-3.2, 1.8].
- B8 reached the fourth check in 70 runs and first passed there in 14; 501 of its 515 repairs did not enter a fourth
  solve visit. B8 repairs 52 of B1's 102 unrepaired visit-cap runs (B2: 82).
Statement agreed with Codex: on this inspected panel, a single loop with the failing-test evidence up front and one
more retry round reproduced most of the team's advantage (descriptive arithmetic, not a causal partition). A
planning-and-handoff package kept a smaller advantage, concentrated in one-part plans. Distributing a fixed plan across
separate workers showed no detected accuracy benefit and cost more. The contribution of a fresh context is not
identified. Not run: evidence-only and fourth-visit-only arms (about $7-9), a context-reset arm (about $4-5).
Study B spending stops at about $57 of $105.

### Study A, F6: replication of the allocation test on every remaining AppWorld scenario (frozen 2026-12-10 before any F6 run)
The PI approved a replication of F5 (about $17) on 2026-12-10. F5's primary contrast was +2.7 [-0.4, 7.5] on 40
scenarios. No source holds 150 scenarios that this project never ran; F6 takes every AppWorld scenario on which no
score call (transcript or task-only) was ever made.
- Tasks (`data/sa/f6_tasks.txt`, `data/sa/f6_scenarios.json`, built by `scripts/sa_f5.py tasks`): the 16 `test_normal`
  scenarios F5 left; the 69 discovery scenarios of `test_challenge` (the router's lessons were written from stored runs
  of these; the score prompts have no lessons and no fitted part, and were written from the held-out half); the 43
  `train` and `dev` scenarios outside the six debugging scenarios (40 of them had runs with other graphs and models in
  the first premise tests). 128 scenarios, three tasks each: 384 tasks, two runs: 768 units. The three sources differ in
  difficulty; this is a replication on a mixed population, not on F5's population.
- Collection, estimand, budget rule (52% of the panel's mean strong-only dollars per run), tie rule (salt `f6-tie`),
  random escalation as its expected value, score prompts, models, episode caps: F5's, unchanged (`scripts/sa_f5.py
  --panel f6`). Base runs 50 and 51, strong attempts 60 and 61: fresh runs, independent of every stored run.
- Primary: transcript-score allocation minus task-only-score allocation at the budget; confirmed only if the two-sided
  95% interval (10,000 paired draws of scenarios) has its lower bound above zero. Secondary: against tokens of the
  first attempt, random escalation, small only; strong on every run as reference. Descriptive: the policies by source
  split.
- Pooled read-out, declared now: F5 and F6 together (168 scenarios), the same estimand with the budget rule applied to
  the pooled panel, scenarios drawn within study. It is reported as a pooled estimate after one look at F5, not as a
  confirmation; F6 alone carries the confirmatory label.
- Power, under a normal approximation with F5's spread (bootstrap SE 2.06 points on 40 scenarios): 128 scenarios give
  80% power at about 3.2 points and about 65% at 2.7 points; F6's mixture can change that spread.
- Bootstrap, fixed mixture: scenarios are drawn within the four source splits (16 / 69 / 24 / 19); one budget and one
  allocation on the whole draw. Pooled read-out: drawn within study and source split; tie order SHA-256 of
  `pool/<panel>-tie/<task>/<run>`. The by-source table treats each source as its own panel (own budget and ranking)
  and is descriptive. F6 is a prospective evaluation on scenarios partly studied before with other graphs and runs,
  not on untouched tasks.
- Freeze: `data/sa/f6_freeze.json` (hashes of panel, source mapping, instructions, cells, scripts, base graph,
  settings), written before the first F6 run. A refused score call is recorded and made again once.
- An incomplete panel produces no estimate; no unit is dropped to meet the allowance. An attempt refused by the
  provider is started again once.
- Allowance: base $2.2, strong $14.3, scores $0.5 (total $17). Projection from F5 and the held-out panel: about $15.4.
  Smoke gate: the runner's manifest covers the cell list, so the gate is read on the panel jobs themselves: after the
  first 36 records of each file the engine-error count is read (no outcome); above 5% the jobs are stopped.

### Study A, F6 result (2026-12-10; `results/summary/sa_f6.json`, `sa_f5f6_pooled.json`)
768 units complete, no engine error, $15.81 (base $1.70, strong $13.71, scores $0.40). Deviation: the strong file
reached its allowance with three units unfinished (one not started, one stopped before a model call, one stopped
after four calls, $0.015, kept as collection overhead); the allowance was raised from $14.3 to $14.9 and the three
units were run before any read-out. After the read-out `sa_f5.py` changed in one place: the pooled file no longer
carries a "confirmed" label (it is a secondary estimate). Six task-only scores were unparsed (scored 50, as frozen).
Budget $0.00927 per run. Success: transcript score 81.5%, task-only score 77.6%, tokens 76.1%, random escalation 76.2%,
small only 69.4% ($0.0022), strong on every run 86.6% ($0.0178).
- PRIMARY, transcript score minus task-only score: +3.9 [0.7, 6.9]. Confirmed.
- Secondary: minus tokens +5.4 [2.5, 8.5]; minus random +5.3 [2.6, 7.7]; minus small only +12.1 [8.1, 15.9]; minus strong
  on every run -5.1 [-8.3, -2.3]. Task-only minus random +1.4 [-0.5, 3.4].
- By source as separate panels (descriptive): test_challenge 74.2 against 69.8; dev 89.5 / 86.0; train 91.7 / 89.6;
  test_normal (16 scenarios) 84.4 / 88.0.
- Pooled F5 + F6 (168 scenarios, declared before F6, after one look at F5): +4.2 [1.4, 6.6]; minus random +5.1
  [2.7, 7.1]; minus strong on every run -4.8 [-7.5, -2.6].
