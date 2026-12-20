"""Check that numbers quoted in the manuscript are the values computed by the pipeline, in the right context.
Usage: python verify_numbers.py <manuscript.md> <derived_data_dir>
Each check recomputes the formatted value from the result files and requires that it occurs in the same paragraph
as a context phrase (so that, for example, an AUC cannot silently be reported as an R^2 or attached to the wrong
model). Values are formatted exactly as in the text. Exits non-zero if any check fails.
This verifies consistency between results and text; it does not re-run the analyses (run_pipeline.sh does that)."""
import json, sys, os, re

md = open(sys.argv[1], encoding="utf-8").read()
D = sys.argv[2]
RA = json.load(open(os.path.join(D, "results_analysis.json")))
RS = json.load(open(os.path.join(D, "results_surrogate.json")))
RM = json.load(open(os.path.join(D, "results_summaries.json")))
paras = [p for p in md.split("\n\n") if p.strip()]
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
neg = lambda s: s.replace("-", "−")
nc, cv, cvr, rel = RA["decoding"]["next_choice"], RA["conversion"], RS["cv"], RA["relapse"]
al, rr, pol = RA["alignment_E"], RA["decoding"]["R_replication"], RA["clock"]["policy"]
sw = {(d["model"], d["code"], d["delta"]): d for d in RM["capital_sweep"]}
cf = {(d["code"], d["kind"], d["c_obs"]): d for d in RM["counterfactuals"]}
sup = {(d["code"], d["delta"]): d for d in RM["support"]}
at = {d["concept"]: d for d in RA["atlas"]}
pc = cvr["cur+policy"]

C = [  # (label, formatted value, context phrase that must occur in the same paragraph)
    ("same-round AUC", f3(al["c_r"]), "round-*r* choice with AUC"),
    ("previous-round AUC", f3(al["c_r_minus1"]), "round-(*r*−1) choice with"),
    ("alignment diff CI", f"{al['c_r_minus_c_rm1_ci'][0]:.3f}–{al['c_r_minus_c_rm1_ci'][1]:.3f}", "interval of the difference"),
    ("next-round AUC (alignment)", f3(al["c_r_plus1"]), "round-(*r*+1) choice with"),
    ("capital r", f3(al["K_r"]), "Round-*r* capital"), ("capital r-1", f3(al["K_r_minus1"]), "Round-*r* capital"),
    ("degree r+1", f3(al["deg_r_plus1"]), "Degree was decoded best"), ("degree r", f3(al["deg_r"]), "Degree was decoded best"),
    ("degree change corr", f2(al["deg_r_plus1_minus_deg_r_corr_with_net_recs"]), "net recommended additions"),
    ("R script AUC", f3(rr["published_spec"]["auc_in_sample"]), "in-sample AUC of"),
    ("R script iterations", str(rr["published_spec"]["n_iter"]), "converges in"),
    ("R script 5-fold accuracy", f3(rr["published_spec"]["random5fold_accuracy"][0]), "random-split accuracy"),
    ("unpenalised AUC", f2(rr["unpenalised_converged"]["auc_in_sample"]), "without the penalty"),
    ("same-round held-out RND", f3(min(RA["decoding"]["row_target_logo_auc_RND_cm"])), "untrained network"),
    ("next E", f3(nc["auc"]["E"]["est"]), "next human decision"),
    ("next E CI", f"{nc['auc']['E']['lo']:.3f}–{nc['auc']['E']['hi']:.3f}", "session-bootstrap interval"),
    ("n next", f"{RA['counts']['next_decision_rows']:,}", "next human decision"),
    ("profile within", f3(RA["codes"]["profile_corr_within_mean"]), "mean profile correlation"),
    ("profile between", f3(RA["codes"]["profile_corr_between_mean"]), "between codes the correlation"),
    ("unit match A vs B", f2(RA["code_identity"]["codeA_vs_codeB"]["median"]), "median absolute correlation"),
    ("unit split half", f2(RA["code_identity"]["codeA_split_half"]["median"]), "split-half"),
    ("transfer A->B", neg(f"{cvr['cur']['transfer_code0_to_code1_R2']:.1f}"), "predicted code-B vectors"),
    ("late pooled A", f"{100*pol['add_CD']['code_late']['pooled_A']:.1f}%", "opportunities in code A"),
    ("late pooled B", f"{100*pol['add_CD']['code_late']['pooled_B']:.1f}%", "opportunities in code A"),
    ("late opp A", f"{pol['add_CD']['code_late']['n_A']:,}", "opportunities in code A"),
    ("late session mean A", f3(pol["add_CD"]["code_late"]["session_mean_A"]), "session means"),
    ("late session mean B", f3(pol["add_CD"]["code_late"]["session_mean_B"]), "session means"),
    ("late exact P", f"{pol['add_CD']['code_late']['perm_p']:.4f}", "exact permutation test"),
    ("late Holm P", f"{pol['add_CD']['code_late']['perm_p_holm']:.3f}", "Holm-adjusted"),
    ("state-adjusted P", f"{pol['add_CD_state_adjusted']['residual_late']['p']:.4f}", "code-blind model"),
    ("state-adjusted resid B", neg(f"{pol['add_CD_state_adjusted']['residual_late']['mean_B']:.2f}"), "session-mean residual"),
    ("early P", f2(pol["add_CD"]["code_early"]["perm_p"]), "rounds 0–6"),
    ("surrogate A", f3(cvr["cur"]["code0"]["heldout_R2"]), "reproduced held-out vectors"),
    ("surrogate A median dim", f3(cvr["cur"]["code0"]["heldout_R2_median_dim"]), "median per-dimension"),
    ("surrogate B", f3(cvr["cur"]["code1"]["heldout_R2"]), "reproduced held-out vectors"),
    ("ridge baseline A", f3(RA["surrogate_baselines"]["0"]["ridge_node_features"]["heldout_R2"]), "ridge regression"),
    ("ridge baseline B", f3(RA["surrogate_baselines"]["1"]["ridge_node_features"]["heldout_R2"]), "ridge regression"),
    ("surrogate B median dim", f2(cvr["cur"]["code1"]["heldout_R2_median_dim"]), "median per-dimension R² was only"),
    ("surrogate prev", f3(cvr["prev"]["code0"]["heldout_R2"]), "state after round *r*−1"),
    ("surrogate noK", f3(cvr["cur_noK"]["code0"]["heldout_R2"]), "Removing capital"),
    ("surrogate clock", f3(cvr["cur_clock"]["code0"]["heldout_R2"]), "explicit round input"),
    ("surrogate postA", f3(cvr["cur_postA"]["code0"]["heldout_R2"]), "after the round-*r* recommendations"),
    ("surrogate sparse", f3(cvr["cur_sparse"]["code0"]["heldout_R2"]), "active ties"),
    ("policy R2 A", f3(pc["code0"]["heldout_R2"]), "policy head"), ("policy R2 B", f3(pc["code1"]["heldout_R2"]), "policy head"),
    ("policy AUC A", f3(pc["code0"]["heldout_rec_auc"]), "policy head"), ("policy AUC B", f3(pc["code1"]["heldout_rec_auc"]), "policy head"),
    ("policy add_CD AUC A", f2(pc["code0"]["heldout_rec_by_class"]["add_CD"]["auc"]), "decision classes"),
    ("policy cut_CD AUC A", f2(pc["code0"]["heldout_rec_by_class"]["cut_CD"]["auc"]), "decision classes"),
    ("policy add_CD pred B", f2(pc["code1"]["heldout_rec_by_class"]["add_CD"]["mean_pred"]), "too high in code B"),
    ("policy add_CD obs B", f2(pc["code1"]["heldout_rec_by_class"]["add_CD"]["observed_rate"]), "too high in code B"),
    ("probe transfer A", f3(RS["probe_transfer"]["0"]["corr_logits"]), "correlated at"),
    ("probe transfer B", f3(RS["probe_transfer"]["1"]["corr_logits"]), "correlated at"),
    ("next prior", f3(nc["auc"]["prior"]["est"]), "last choice"),
    ("next E-prior", "+" + f3(nc["diffs"]["E_minus_prior"]["est"]), "last choice"),
    ("next S_cm", f3(nc["auc"]["S_cm"]["est"]), "observed state"),
    ("next E-S_cm", neg(f3(nc["diffs"]["E_minus_S_cm"]["est"])), "observed state"),
    ("next RND_cm", f3(nc["auc"]["RND_cm"]["est"]), "untrained network"),
    ("next E-RND_cm", neg(f3(nc["diffs"]["E_minus_RND_cm"]["est"])), "untrained network"),
    ("next EH_cm", f3(nc["auc"]["EH_cm"]["est"]), "state-plus-history model"),
    ("next H_cm", f3(nc["auc"]["H_cm"]["est"]), "state-plus-history model"),
    ("next EH-H", neg(f3(nc["diffs"]["EH_cm_minus_H_cm"]["est"])), "state-plus-history model"),
    ("within-session E", f3(nc["within_session"]["mean_equal"]["E"]), "Within sessions"),
    ("within-session S", f3(nc["within_session"]["mean_equal"]["S_cm"]), "Within sessions"),
    ("within-session P", f3(nc["within_session"]["paired"]["E_minus_S_cm"]["p_wilcoxon"]), "Wilcoxon"),
    ("next code A E", f3(nc["auc_by_code"]["0"]["E"]), "code A"), ("next code B E", f3(nc["auc_by_code"]["1"]["E"]), "code B"),
    ("refit next lo", neg(f3(RA["refit_bootstrap"]["next"]["E_minus_S_cm"]["lo"])), "Refitting the whole pipeline"),
    ("refit next hi", f3(RA["refit_bootstrap"]["next"]["E_minus_S_cm"]["hi"]), "Refitting the whole pipeline"),
    ("conv n", str(RA["counts"]["defector_states"]), "defector-states"), ("conversions", str(RA["counts"]["conversions"]), "defector-states"),
    ("conv S_cm", f3(cv["auc"]["S_cm"]["est"]), "conversions with AUC"), ("conv H_cm", f3(cv["auc"]["H_cm"]["est"]), "state plus history"),
    ("conv RND_cm", f3(cv["auc"]["RND_cm"]["est"]), "untrained network with"),
    ("conv E", f3(cv["auc"]["E"]["est"]), "did not exceed chance"),
    ("conv E CI", f"{cv['auc']['E']['lo']:.3f}–{cv['auc']['E']['hi']:.3f}", "did not exceed chance"),
    ("conv E_mlp", f3(cv["auc"]["E_mlp"]["est"]), "nonlinear"),
    ("conv within E", f3(cv["within_session"]["mean_equal"]["E"]), "mean within-session"),
    ("conv E-S", neg(f3(cv["diffs"]["E_minus_S_cm"]["est"])), "deficits relative"),
    ("conv E-RND", neg(f3(cv["diffs"]["E_minus_RND_cm"]["est"])), "deficits relative"),
    ("conv refit lo", neg(f3(RA["refit_bootstrap"]["conversion"]["E_minus_S_cm"]["lo"])), "under refitting"),
    ("conv code A", f3(cv["auc_by_code"]["0"]["E"]), "in code A alone"),
    ("conv bot-free", f3(RA["bot_free"]["conversion"]["auc"]["E"]), "without bots"),
    ("relapse E", f3(rel["auc"]["E"]["est"]), "relapse"), ("relapse S", f3(rel["auc"]["S_cm"]["est"]), "relapse"),
    ("degree per tie", f2(cv["degree_association"]["adjusted"]["per_tie_logodds"]), "log-odds of conversion"),
    ("degree CI", f"{cv['degree_association']['adjusted']['lo']:.2f}–{cv['degree_association']['adjusted']['hi']:.2f}", "log-odds of conversion"),
    ("degree tercile high", f2(cv["degree_association"]["tercile"][2]["rate"]), "degree terciles"),
    ("atlas capital", f3(at["K_obs"]["E_linear"]), "concept atlas"),
    ("atlas group coop", f2(at["grp_c_obs"]["E_linear"]), "group cooperation"),
    ("atlas group coop RND", f2(at["grp_c_obs"]["RND_linear"]), "group cooperation"),
    ("atlas core AUC", f2(at["cpv"]["E_linear"]), "Core–periphery membership was decoded with AUC"),
    ("atlas capital rank", f2(at["Krank_obs"]["E_linear"]), "Capital rank"),
    ("atlas capital rank RND", f2(at["Krank_obs"]["RND_linear"]), "Capital rank"),
    ("atlas n worse Holm", str(sum(1 for d in RA["atlas"] if d["training_gain_p_holm"] < 0.05 and d["training_gain"] < 0)), "after Holm adjustment"),
    ("PR code A", f2(RA["geometry"]["E_codeA"]["participation_ratio"]), "participation ratio"),
    ("PR code B", f2(RA["geometry"]["E_codeB"]["participation_ratio"]), "participation ratio"),
    ("capital per round", f2(RA["clock"]["grpK_increase_per_round"]), "mean capital grows"),
    ("corr round capital", f2(RA["clock"]["corr_round_grpK"]), "mean capital grows"),
    ("sweep cut A 0", f3(sw[("main", 0, 0)]["p_cut_CD"]), "increase of 2"[:0] + "+2 units"),
    ("sweep cut A +2", f3(sw[("main", 0, 2)]["p_cut_CD"]), "+2 units"),
    ("sweep cut A +2 CI", f"{sw[('main', 0, 2)]['p_cut_CD_lo']:.3f}–{sw[('main', 0, 2)]['p_cut_CD_hi']:.3f}", "+2 units"),
    ("sweep add A +2", f3(sw[("main", 0, 2)]["p_add_CD"]), "+2 units"),
    ("sweep cut B +2", f3(sw[("main", 1, 2)]["p_cut_CD"]), "+2 units"),
    ("sweep add B +2", f3(sw[("main", 1, 2)]["p_add_CD"]), "+2 units"),
    ("sweep add B 0", f3(sw[("main", 1, 0)]["p_add_CD"]), "+2 units"),
    ("sweep add A +6", f3(sw[("main", 0, 6)]["p_add_CD"]), "at +6"),
    ("support A +2", f"{round(100 * (1 - sup[(0, 2)]['frac_outside_support']))}%", "observed support"),
    ("support B +2", f"{round(100 * (1 - sup[(1, 2)]['frac_outside_support']))}%", "observed support"),
    ("clock cut A +2", f3(sw[("clock", 0, 2)]["p_cut_CD"]), "also given the round"),
    ("cf add tie A", f"+{cf[(0, 'add_tie_to_C', 0)]['d_logit']:.3f}", "adding a tie to a cooperator"),
    ("cf nbr A", neg(f3(cf[(0, 'nbr_C_to_D', 0)]['d_logit'])), "adding a tie to a cooperator"),
    ("cf full-vector A", f"{100 * cf[(0, 'add_tie_to_C', 0)]['d_norm_rel_cd_distance']:.1f}%", "full vector"),
    ("cf full-vector flip B", f"{round(100 * cf[(1, 'own_flip', 0)]['d_norm_rel_cd_distance'])}%", "full vector"),
]
bad = 0
for lab, val, ctx in C:
    ok = any(ctx in p and val in p for p in paras)
    if not ok:
        bad += 1; print(f"FAIL  {lab}: '{val}' not found in a paragraph containing '{ctx}'")
print(f"{len(C) - bad} of {len(C)} checks passed")
sys.exit(1 if bad else 0)
