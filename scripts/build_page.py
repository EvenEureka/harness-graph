"""Build the project page docs/index.html from site/page.template.html, the report figures and the report PDF.

  python scripts/build_page.py

Every number on the page is filled in from results/summary/*.json (site_numbers.json holds the numbers of the static
search stages, written by scripts/build_site.py).  The build stops on a placeholder it cannot fill.
"""
import json
import re
import shutil
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "summary"
L = lambda n: json.loads((S / f"{n}.json").read_text())


def r1(x):
    return Decimal(str(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


mn = lambda s: str(s).replace("-", "−")
P = lambda x: f"{r1(100 * x)}%"                                   # share -> "85.6%"
D = lambda x: mn(f"{r1(100 * x):+}")                              # difference in points, signed
V = lambda x: mn(f"{r1(100 * x)}")                                # points, unsigned
CI = lambda lo, hi: f"[{V(lo)}, {V(hi)}]"
K = lambda t: f"{t / 1000:.0f}k"

site = L("site_numbers")["numbers"]
rc, awf, e1, e2, a1 = L("routing_confirm"), L("aw_frontier_challenge"), L("e1_split_test"), L("e2_decomposition"), L("a1_cap_extension")
ev, tr, late, cas, hd, wc = L("rb_eval"), L("rb_train"), L("rb_late"), L("aw_cascade"), L("headroom_diagnostics"), L("rb_writeup_checks")
fcT = L("rb_forced_check_test")
N = {k: site[k] for k in ("distinct", "f_tasks", "c_tasks", "f_d", "f_lo", "f_hi", "f_top", "f_h04", "f_k", "f_k_lo", "f_k_hi", "f_k_h01", "f_k_h04",
                          "c_h01", "c_h04", "c_k", "c_k_lo", "c_k_hi", "c_d", "c_lo", "c_hi", "f_tok", "f_tok_lo", "f_tok_hi")}
rd = rc["feature_router - fixed_best"]
N.update(rt_fixed=P(rc["fixed_best"]["mean"]), rt_router=P(rc["feature_router"]["mean"]), rt_d=V(rd["mean"]) if abs(rd["mean"]) < 5e-4 else D(rd["mean"]),
         rt_ci=CI(rd["lo"], rd["hi"]), rt_oracle=P(rc["oracle"]["mean"]))
c3 = hd["confirmation_3_graphs_232_tasks_visible"]
p3 = c3["pick_on_one_run_score_on_the_other"]
N.update(hs_fixed=P(p3["fixed_best"]), hs_hind=P(p3["hindsight_per_task"]), hs_new=P(p3["best_per_task"]),
         dis_same=P(c3["disagreement_same_graph_two_runs"]), dis_diff=P(c3["disagreement_two_graphs_two_runs"]))
for tag, m in (("lu", "gpt-6-luna"), ("te", "gpt-6.1-terra"), ("all", "all configurations")):
    d = awf["split_half"][m]
    N.update({f"aw_{tag}_d": D(d["per_task_minus_fixed"]), f"aw_{tag}_ci": CI(*d["per_task_minus_fixed_95"]), f"aw_{tag}_gap": V(d["hindsight_gap"]),
              f"aw_{tag}_fixed": P(d["fixed_on_new_run"]), f"aw_{tag}_new": P(d["per_task_on_new_run"])})
gaps = sorted([p3["hindsight_per_task"] - p3["fixed_best"], awf["split_half"]["gpt-6-luna"]["hindsight_gap"], awf["split_half"]["gpt-6.1-terra"]["hindsight_gap"]])
N.update(gap_lo=V(gaps[0]), gap_hi=V(gaps[-1]))
# mid-run switching
al, A, B = ev["always"], ev["policy_lambda_star"], ev["policy_lambda_cons"]
vc, vb, g2 = A["vs_always_continue"], B["vs_always_continue"], A["G2_random_same_proportions"]
N.update(rb_tasks=str(ev["tasks"]), rb_repos=str(len(ev["repositories"])), rb_open=str(ev["routed"]), tr_tasks=str(tr["tasks"]), tr_open=str(tr["routed"]))
for k, a in (("cont", "CONT"), ("reset", "RESET"), ("fork", "FORK"), ("stop", "STOP")):
    N.update({f"rb_{k}": P(al[a]["repair"]), f"rb_{k}_calls": f"{al[a]['calls']:.1f}", f"rb_{k}_tok": K(al[a]["tokens"]), f"tr_{k}": P(tr["always"][a]["repair"]),
              f"rb_{k}_d": D(al[a]["repair"] - al["CONT"]["repair"])})
N.update(rb_ctl=P(A["repair"]), rb_ctl_calls=f"{A['calls']:.1f}", rb_ctl_tok=K(A["tokens"]), rb_ctl_d=D(vc["delta_repair"]), rb_ctl_ci=CI(vc["ci_repo"]["lo"], vc["ci_repo"]["hi"]),
         rb_ctl_gap=V(-vc["delta_repair"]),
         rb_cons=P(B["repair"]), rb_cons_calls=f"{B['calls']:.1f}", rb_cons_tok=K(B["tokens"]), rb_cons_d=D(vb["delta_repair"]), rb_cons_ci=CI(vb["ci_repo"]["lo"], vb["ci_repo"]["hi"]),
         rb_rand=P(g2["repair"]), rb_rand_calls=f"{g2['calls']:.1f}", rb_rand_d=D(g2["repair"] - al["CONT"]["repair"]),
         rb_share_cont=P(A["share"]["CONT"]), rb_share_reset=P(A["share"]["RESET"]), rb_share_fork=P(A["share"]["FORK"]))
tt, t3 = wc["test_three_way"], wc["train_three_way"]
N.update(or_test=P(tt["hindsight_best_of_three"]), or_test_gain=V(tt["hindsight_best_of_three"] - tt["continue"]), or_test_fail=str(tt["routed_continue_fails"]),
         or_test_saved=str(tt["of_those_reset_or_fork_repairs"]), or_train=P(t3["hindsight_best_of_three"]), or_train_gain=V(t3["hindsight_best_of_three"] - t3["continue"]),
         or_train_fail=str(t3["routed_continue_fails"]), or_train_saved=str(t3["of_those_reset_or_fork_repairs"]))
la, lr = late["all_tasks"], late["routed_tasks"]
N.update(lt_tasks=str(late["tasks"]), lt_open=str(late["routed"]), lt_cont=P(la["continue"]), lt_reset=P(la["reset"]), lt_d=D(la["delta_reset_minus_continue"]),
         lt_ci=CI(*la["delta_ci"]), lt_gap=V(-la["delta_reset_minus_continue"]), lt_o_cont=P(lr["continue"]), lt_o_reset=P(lr["reset"]))
g = wc["late_call40_groups"]
N.update(cs_n=str(g["continue_only"]["n"]), cs_reset_calls=f"{g['continue_only']['mean_reset_calls']:.1f}", cs_cont_calls=f"{g['continue_only']['mean_continue_calls']:.1f}",
         cs_cap=str(g["continue_only"]["reset_exit"]["model_call_budget"]), cs_read=f"{100 * g['continue_only']['share_read_only_commands']:.0f}%",
         cs_both=str(g["both"]["n"]), cs_both_reset=f"{g['both']['mean_reset_calls']:.1f}", cs_both_cont=f"{g['both']['mean_continue_calls']:.1f}")
# feedback and budget
R, C = e2["repair"], e2["contrasts"]
for k, key in (("plain", "plain_loop"), ("forced", "forced_continuation"), ("binary", "binary_gate"), ("full", "full_gate")):
    N[f"e2_{k}"] = P(R[key]["mean"])
for k, key in (("forced", "forced_continuation_minus_plain_loop"), ("binary", "binary_gate_minus_forced_continuation"), ("full", "full_gate_minus_binary_gate")):
    N.update({f"e2_{k}_d": V(C[key]["mean"]), f"e2_{k}_ci": CI(C[key]["lo"], C[key]["hi"])})
N["e2_tasks"] = str(e2["tasks"])
w = e1["primary_block"]["every_withheld_failing_test_and_every_passing_test"]
N.update(e1_tasks=str(e1["primary_block"]["tasks"]), e1_check=P(w["check_and_retry"]["mean"]), e1_plain=P(w["plain_loop"]["mean"]), e1_d=V(w["check_minus_plain"]["mean"]),
         e1_ci=CI(w["check_minus_plain"]["lo"], w["check_minus_plain"]["hi"]))
d = a1["primary_end_minus_state_after_call_50"]
N.update(a1_before=P(a1["repair_of_the_state_after_call_50"]["mean"]), a1_after=P(a1["repair_at_the_end_of_the_100_call_run"]["mean"]), a1_d=V(d["mean"]), a1_ci=CI(d["lo"], d["hi"]),
         a1_runs=str(a1["scored_runs"]))
# cost
cj, te, lu = cas["cascade_judge"], cas["terra_alone"], cas["luna_alone"]
vt, vr = cj["vs_terra_alone"], cj["vs_random_same_share"]
usd = lambda x: f"${x:.4f}"
N.update(aw_tasks=str(cas["tasks"]), cas_runs=f"{cas['runs']:,}", cas=P(cj["success"]), cas_usd=usd(cj["usd_per_task"]), te=P(te["success"]), te_usd=usd(te["usd_per_task"]),
         lu=P(lu["success"]), lu_usd=usd(lu["usd_per_task"]), cas_d=V(-vt["success_delta"]), cas_ci=CI(*vt["success_delta_95"]), cas_cost=P(vt["cost_ratio"]),
         cas_save=P(1 - vt["cost_ratio"]), cas_rand=V(vr["success_delta"]), cas_rand_ci=CI(*vr["success_delta_95"]))
s5, s1 = fcT["schedules"]["every_5_from_20"], fcT["schedules"]["every_call_from_20"]
N.update(fc5_calls=P(s5["call_saving"]), fc5_tok=P(s5["token_saving"]), fc1_calls=P(s1["call_saving"]), fc1_tok=P(s1["token_saving"]),
         fc1_calls_ci=CI(*s1["call_saving_ci"]), fc1_tok_ci=CI(*s1["token_saving_ci"]), fc_repair=P(s1["repair"]))

pc = L("pc_panel")
pcc, pcs = pc["cascade_executed_outcome"], pc["per_task_choice"]["gpt-6-luna"]
gm = pc["contrasts"]["pc-g0-incremental: gpt-6.1-terra minus gpt-6-luna"]
N.update(pc_tasks=str(pc["tasks"]), pc_runs=f"{pc['scored_runs']:,}", pc_terra=P(pc["per_configuration"]["gpt-6.1-terra/pc-g0-incremental"]["success"]),
         pc_luna=P(pc["per_configuration"]["gpt-6-luna/pc-g0-incremental"]["success"]), pc_gap=V(gm["mean"]), pc_gap_ci=CI(*gm["ci"]),
         pc_sel_d=D(pcs["per_task_minus_fixed"]), pc_sel_ci=CI(*pcs["per_task_minus_fixed_95"]), pc_sel_gap=V(pcs["hindsight_gap"]),
         pc_cas=P(pcc["success"]), pc_cas_cost=P(pcc["cost_ratio_to_terra"]), pc_cas_cost_ci=CI(*pcc["cost_ratio_to_terra_95"]),
         pc_rand=V(pcc["minus_random_same_share"]), pc_rand_ci=CI(*pcc["minus_random_same_share_95"]), pc_esc=f"{100 * pcc['escalated_share']:.0f}%")
# --- section 5: second attempts, escalation by score, agent teams (numbers stored in points)
q = lambda x: mn(f"{r1(x)}")
qd = lambda x: mn(f"{r1(x):+}")
qci = lambda c: f"[{q(c[0])}, {q(c[1])}]"
usd = lambda x: f"${1000 * x:.1f}"                                 # dollars per 1,000 tasks
for b_ in ("aw", "pc"):
    sa = L(f"sa_{b_}_fresh")
    cs = sa["contrasts"]
    k1 = "second attempt: router's graph MINUS second attempt: base graph again"
    k2 = "second attempt: base graph again MINUS base run only"
    k3 = "second attempt: strong model, base graph MINUS second attempt: base graph again"
    N.update({f"sa_{b_}_runs": str(sa["base_runs"]), f"sa_{b_}_flag": f"{100 * sa['flag_rate']:.0f}%",
              f"sa_{b_}_rt": qd(cs[k1]["points"]), f"sa_{b_}_rt_ci": qci(cs[k1]["ci95"]),
              f"sa_{b_}_again": q(cs[k2]["points"]), f"sa_{b_}_again_ci": qci(cs[k2]["ci95"]),
              f"sa_{b_}_strong": q(cs[k3]["points"]), f"sa_{b_}_strong_ci": qci(cs[k3]["ci95"])})
for tag, f in (("f4", "sa_aw_scorer"), ("f5", "sa_f5"), ("f6", "sa_f6"), ("fp", "sa_f5f6_pooled")):
    d = L(f)
    if tag == "f4":
        c1, c2 = d["contrasts_at_budget"]["score with transcript MINUS score from task text alone"], d["contrasts_at_budget"]["score with transcript MINUS random order"]
        N.update(f4_runs=str(d["base_runs"]), f4_d=q(c1["points"]), f4_ci=qci(c1["ci95"]), f4_rand=q(c2["points"]), f4_rand_ci=qci(c2["ci95"]))
        continue
    pol, con = d["policies"], d["contrasts"]
    N.update({f"{tag}_units": str(d["units"]), f"{tag}_scen": str(d["scenarios"]),
              f"{tag}_tr": f"{q(pol['transcript score']['success'])}%", f"{tag}_task": f"{q(pol['task-only score']['success'])}%",
              f"{tag}_tok": f"{q(pol['tokens of the first attempt']['success'])}%", f"{tag}_rnd": f"{q(pol['random escalation (expected value)']['success'])}%",
              f"{tag}_small": f"{q(pol['small only']['success'])}%", f"{tag}_all": f"{q(pol['strong on every run']['success'])}%",
              f"{tag}_usd": usd(pol["transcript score"]["usd_per_run"]), f"{tag}_all_usd": usd(pol["strong on every run"]["usd_per_run"]),
              f"{tag}_small_usd": usd(pol["small only"]["usd_per_run"])})
    for key, name in (("d", "task-only score"), ("dtok", "tokens of the first attempt"), ("drnd", "random escalation (expected value)"),
                      ("dall", "strong on every run")):
        c = con[f"transcript score MINUS {name}"]
        N.update({f"{tag}_{key}": qd(c["points"]), f"{tag}_{key}_u": q(c["points"]), f"{tag}_{key}_ci": qci(c["ci95"])})
f6 = L("sa_f6")
src = [v["transcript score"] - v["task-only score"] for v in f6["by_stratum_as_separate_panels"].values()]
N.update(f6_src_lo=qd(min(src)), f6_src_hi=qd(max(src)), f6_dall_abs=q(-f6["contrasts"]["transcript score MINUS strong on every run"]["points"]),
         f6_dall_ci_abs=qci([-x for x in reversed(f6["contrasts"]["transcript score MINUS strong on every run"]["ci95"])]))
sb = L("sb")
N.update(sb_tasks=str(sb["tasks"]), sb_repos=str(sb["repositories"]), sb_units=str(sb["tasks"] * len(sb["seeds"])))
for arm, v in sb["arms"].items():
    N.update({f"sb_{arm}": f"{q(v['repaired'])}%", f"sb_{arm}_usd": usd(v["usd_per_task"])})
for k, v in sb["contrasts"].items():
    x, y = k.split(" - ")
    N.update({f"sb_{x}_{y}": qd(v["points"]), f"sb_{x}_{y}_u": q(v["points"]), f"sb_{x}_{y}_ci": qci(v["ci95"])})
mp, act = sb["multi_part_plans"], sb["activation"]
N.update(sb_B5_B4_abs=q(sb["contrasts"]["B5 - B4"]["points"]), sb_multi_units=str(mp["units"]), sb_multi_d=qd(mp["B2 - B9"]["points"]), sb_multi_ci=qci(mp["B2 - B9"]["ci95"]),
         sb_b1_calls=f"{act['B1']['mean_calls']:.1f}", sb_b1_visitcap=str(act["B1"]["exit"]["visit_cap"]),
         sb_b9_merge=f"{100 * mp['merged_check_passed_without_integrator']['B9']:.0f}%", sb_b2_merge=f"{100 * mp['merged_check_passed_without_integrator']['B2']:.0f}%",
         sb_b2_mcalls=f"{mp['mean_calls']['B2']:.1f}", sb_b9_mcalls=f"{mp['mean_calls']['B9']:.1f}", sb_entered=str(act["second_stage"]["entered"]),
         sb_b4_rep=f"{q(act['B4']['repaired_of_entered'])}%", sb_b5_rep=f"{q(act['B5']['repaired_of_entered'])}%")
page = (ROOT / "site" / "page.template.html").read_text()
used = set(re.findall(r"\{\{(\w+)\}\}", page))
if used - set(N):
    raise SystemExit(f"template asks for unknown numbers: {sorted(used - set(N))}")
page = re.sub(r"\{\{(\w+)\}\}", lambda m: N[m.group(1)], page)
docs = ROOT / "docs"
(docs / "fig").mkdir(parents=True, exist_ok=True)
for f in ("fig1_where_gains_come_from.png", "fig2_hindsight_vs_new_run.png", "fig3_e2_steps_e1_control.png", "fig3_study_overview.png", "fig5_midrun_routing.png",
          "fig6_efficiency_levers.png"):
    shutil.copyfile(ROOT / "report" / "figures" / f, docs / "fig" / f)
for f in ("fig7_success_by_graph_and_group.png", "fig8_cost_and_success.png", "fig9_graphs_and_baselines.png"):
    shutil.copyfile(ROOT / "report" / "figures" / "extra" / f, docs / "fig" / f)
shutil.copyfile(ROOT / "report" / "main.pdf", docs / "harness_graph_report.pdf")
(docs / "index.html").write_text(page)
(docs / ".nojekyll").write_text("")
print(f"wrote docs/index.html ({len(page):,} characters), {len(used)} numbers; unused: {sorted(set(N) - used)}")
for k in sorted(used):
    print(f"  {k:16s} {N[k]}")
