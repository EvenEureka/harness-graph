# AGENTS.md — Route B Frozen Protocol & Governance

**Effective Date:** 2026-11-27  
**Project:** Runtime Adaptive Graph-Harness Optimization (Route B: Trajectory-Aware Dynamic Subgraph Routing)  
**Environment:** SWE-smith / Local Qwen 27B (2x GPU) / Base Harness `check-and-retry`

---

## 1. Governance & Hard Role Boundaries (Highest Priority)

This file supersedes all prior AppWorld and static-routing protocols.

### Immediate Stop-Loss Directives (Execute Immediately)
1. **CANCEL** the AppWorld `sol` ($118) run permanently. Do not spend further API budget on AppWorld.
2. **STOP** all new AppWorld `pass@3` premise tests. The old `diverse_coverage - rerun_coverage >= 5pp` gate is **abolished**. Keep existing L1/T1/L2/T2 logs untouched for offline Pareto reanalysis only.
3. **DO NOT INTERRUPT** currently running local `E1` and `E2` jobs; let them finish cleanly.

### Role Definitions
- **PI (Human Student):** Sole authority on research direction, hypothesis pivoting, and GO/NO-GO decisions.
- **Coding Agent (Executor):** Implement Route B, collect counterfactual data, train and freeze the controller, run prospective evaluation, and maintain clean logs/artifacts. **Do not** invent extra premise tests or delay system building.
- **Codex (Statistical & Leakage Auditor ONLY):**
  - **ALLOWED:** Audit and sign off strictly on **Gates 1–4** in Section 7 (repo isolation, zero leakage, pre-test hash freeze, cluster bootstrap correctness).
  - **STRICTLY FORBIDDEN:**
    - Do NOT propose new negative premise tests.
    - Do NOT issue `NO-GO` vetoes to block building or prospectively testing Route B.
    - Do NOT alter action spaces, add Bonferroni penalties, or raise statistical thresholds beyond Section 6.

---

## 2. Dataset & Repo-Level Split

- **Total Tasks:** 450 SWE-smith tasks, strictly grouped by repository (zero repo overlap).
  - `Train Repos`: **200 tasks** (counterfactual branch collection, 5-fold repo-CV, controller fitting).
  - `Test Repos`: **250 tasks** (prospective evaluation ONLY). Must exclude any repo ever used for prior rule/threshold tuning.
- **Hard Lock:** Do NOT read, inspect, or execute anything on `Test Repos` until Gate 3 is signed off.
- **Artifact:** `artifacts/split.json` + SHA-256 recorded in `artifacts/audit_gates.json`.

---

## 3. Execution Budget & Checkpoint (`t_c = 20`)

- **Shared Prefix (`Step 1` to `t_c = 20`):** Run standard `check-and-retry` from a clean repo. Tasks passing visible tests at or before step 20 finish normally and do not enter routing.
- **Checkpoint Trigger (`t_c = 20`):** Unsolved tasks pause at step 20. Save workspace snapshot (`snap.patch`), extract the 8 zero-cost features, and make one irreversible subgraph routing decision.
- **Max Budget:** `B_max = 54` model calls per task (**34 calls** remaining after `t_c = 20`).

---

## 4. Subgraph Action Space (4 Topologies)

Implement all 4 post-checkpoint subgraphs strictly as specified:

1. **`CONTINUE` (Serial Deepening)**
   - Keep full chat history and git workspace untouched. Continue `check-and-retry` for up to 34 more calls.
2. **`RESET_WITH_DIGEST` (State-Preserving Restart)**
   - **CRITICAL: DO NOT REVERT CODE.** Keep all git workspace modifications intact.
   - Clear the entire chat history. Inject a deterministic, programmatic digest (`<= 500 tokens`) containing: `git status`, `git diff --stat`, and the last 30 lines of the latest test `stderr`.
   - Restart `check-and-retry` in the fresh context for up to 34 more calls.
3. **`FORK_JOIN` (Logical Fork, Sequential Execution)**
   - Split the 34 remaining calls into two 17-call branches executed sequentially from `snap.patch`:
     - **Branch A (Local Refinement, 17 calls, `temp = 0.4`):** Keep workspace edits from `snap.patch` + last 5 turns of chat history. Prompt to refine the existing patch and fix remaining errors. Save `patch_A` and visible test score.
     - **Branch B (Fresh Hypothesis, 17 calls, `temp = 0.7`):** Revert workspace to the initial clean repo (`git checkout -- . && git clean -fd`). Inject only a brief failure digest (previously edited files + last error) and prompt to locate the bug from an alternative root-cause hypothesis. Save `patch_B` and visible test score.
     - **Test Gate Selector (0 LLM calls):** Deterministic merge rule:
       1. Prefer the branch passing all visible tests.
       2. If neither passes all, prefer the higher visible test pass rate.
       3. Tie-breaker: prefer fewer total changed lines in `git diff`.
4. **`EARLY_STOP` (Budget Cutoff)**
   - Terminate immediately. Extra calls = `0`, outcome `y = 0`.

---

## 5. Zero-Cost Trajectory Features at `t_c = 20`

Extract strictly via Python from `t <= 20` logs and git state. **Zero LLM calls. Zero hidden-test or future-step access.**

| Feature | Type | Definition |
| :--- | :--- | :--- |
| `has_edited_code` | `int` (0/1) | Whether any non-test source file was modified by `t_c`. |
| `diff_lines_total` | `int` | Total added + deleted lines in `git diff` at `t_c`. |
| `test_runs_cnt` | `int` | Number of test-gate invocations up to `t_c`. |
| `last_test_pass_ratio` | `float` | Pass ratio of most recent visible test run (`-1.0` if none). |
| `test_progress_delta` | `float` | `last_test_pass_ratio - first_test_pass_ratio` (`0.0` if `< 2` runs). |
| `repeat_action_ratio` | `float` | Fraction of repeated identical commands/file reads in last 10 steps. |
| `same_error_streak` | `int` | Consecutive count of identical normalized traceback final lines. |
| `tokens_used_at_tc` | `int` | Cumulative prompt + completion tokens consumed up to `t_c`. |

---

## 6. Training, Freezing, Baselines & Statistical Criteria

### Controller Training (`Train Repos` Only)
1. Run `t_c = 20` prefix on all 200 Train tasks. For all unsolved tasks at `t_c`, run all 3 non-stop branches (`CONTINUE`, `RESET_WITH_DIGEST`, `FORK_JOIN`) to record `(y_g, c_g, tokens_g)`.
2. Run **5-fold `GroupKFold` by repo**. Fit L2-regularized Logistic Regression models (with `StandardScaler` fit strictly inside each train fold) to predict `p_g(x) = P(y_g = 1 | x)` and estimate expected extra cost `c_g(x)` for each non-stop subgraph `g`.
3. Decision rule for budget penalty `lambda >= 0`:
   ```text
   g*(x; lambda) = argmax_{g in {STOP, CONT, RESET, FORK}} ( p_g(x) - lambda * c_g(x) )
   ```
   where `p_STOP = 0`, `c_STOP = 0`.
4. **Train-CV Pruning Rule:** If `FORK_JOIN` is strictly dominated across all `lambda` on Train CV (almost never selected as optimal), log this as a Train ablation finding and freeze the 3-subgraph controller; otherwise keep all 4 subgraphs.
5. **Freeze Two Operating Points on Train CV:**
   - `lambda*` (Budget-Matched): Expected average total calls in `[34, 38]`.
   - `lambda_cons` (Cost-Saving): Expected Train-CV accuracy drop `<= 1.0pp` vs `Always-Continue`, maximizing cost reduction.
6. Save `artifacts/controller.pkl` and `artifacts/frozen_config.json` with SHA-256 hashes. Pass Gate 3 before touching `Test Repos`.

### Prospective Evaluation (`Test Repos`, 250 Tasks)
- Run shared `t_c = 20` prefix + all 3 non-stop branches on unsolved Test tasks so all baselines are evaluated on strictly paired trajectories using the frozen `controller.pkl`.
- **Required Baselines:**
  - `G1 (Uniform Cap)`: Fixed call cap `B_match` matching mean calls of `pi(lambda*)` (report linear interpolation bounds if between integers).
  - `G2 (Random Allocation)`: Random routing at `t_c = 20` matching exact marginal action proportions of `pi(lambda*)` (averaged over 100 random seeds).
  - `G3 (Always-Continue)`: All unsolved tasks `CONTINUE` to `B_max = 54`.
  - `G4 (Always-Reset)`: All unsolved tasks `RESET_WITH_DIGEST` to `B_max = 54`.
  - `G5 (Always-Fork)`: All unsolved tasks `FORK_JOIN` to `B_max = 54`.

### Primary Endpoints (Paired Repo-Clustered Bootstrap, 5,000 Resamples, 95% CI)
- **Endpoint A (Budget-Matched Accuracy):** `pi(lambda*)` vs `G1` and `G2` — both 95% CI lower bounds `> 0` AND both point estimates `>= +2.0pp`.
- **Endpoint B (Non-Inferior Cost Saving):** `pi(lambda_cons)` vs `G3` — accuracy `Delta` 95% CI lower bound `> -1.5pp` AND mean call or token saving `>= 20%` (with 95% CI lower bound `> 10%`).
- **Secondary Diagnostics (non-gating):** Full Pareto frontier (Accuracy vs Avg Calls / Avg Tokens across `lambda`), plus subgraph routing distribution and feature attribution.

---

## 7. Codex 4-Gate Audit Sign-Off (`artifacts/audit_gates.json`)

Codex checks ONLY these 4 gates and writes `"PASS"` or `"FAIL"` with specific bug citations (no scope expansion):

| Gate | When | Audit Scope | Pass Condition |
| :--- | :--- | :--- | :--- |
| **Gate 1** | Before any run | `artifacts/split.json` | `Train (200)` and `Test (250)` have zero repo overlap; no prior tuning repos in Test; SHA-256 logged. |
| **Gate 2** | After 5-task smoke test | Pipeline & leakage | 8 features read `t <= 20` only; `RESET` keeps code edits; `FORK` Branch B cleanly resets repo; Selector uses 0 LLM calls. |
| **Gate 3** | Before Test Repos | Frozen model | `controller.pkl` + `frozen_config.json` (`lambda*`, `lambda_cons`) saved with SHA-256; zero Test Repos touched during training. |
| **Gate 4** | After Test Repos | Statistical script | Inference uses exact Gate 3 hashes; 5,000-resample repo-clustered paired bootstrap verified; G1/G2 budgets strictly matched. |

---

## 8. Execution Order

1. Stop AppWorld `sol` & premise tests; leave `E1`/`E2` running.
2. Generate `artifacts/split.json` -> Codex **Gate 1**.
3. Implement `RESET_WITH_DIGEST`, `FORK_JOIN`, and feature extractor; run 5-task smoke test -> Codex **Gate 2**.
4. Run 200-task `Train Repos` counterfactuals -> fit 5-fold repo-CV controller -> freeze `controller.pkl` & `frozen_config.json` -> Codex **Gate 3**.
5. Run 250-task `Test Repos` paired branches -> compute endpoints & Pareto curves -> Codex **Gate 4**.
