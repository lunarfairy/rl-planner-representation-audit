# Derived data

- `results_analysis.json`: temporal alignment, exact replication of `evaluation_analysis.R`, code-matched (`*_cm`) and all-session (`S_obs_logit`, `H_hist_logit`, `RND`, `E_pooled`, `EH_pooled`) probing, within-session metrics, refit bootstrap, bot-free sensitivity, degree association, concept atlas, logged-policy exact and state-adjusted tests, within-code geometry, linear surrogate baselines, and panel validation checks.
- `results_surrogate.json`: leave-one-session-out surrogate cross-validation for every specification, policy-head validation by decision class, probe transfer, final ensemble training diagnostics, and counterfactual summaries.
- `results_summaries.json`, `capital_sweep_summary.csv`, `counterfactual_summary.csv`, `sweep_support.csv`: unified state-weighted and node-state-weighted estimands and support diagnostics used in Fig. 6 (`fig5_clock`).
- `oof_next.csv`, `oof_conversion.csv`, `oof_relapse.csv`: held-out session predictions (`p_*`); `y` is the next human cooperation choice (`1` = cooperate; in `oof_relapse.csv`, `y = 1` indicates continued cooperation).
- `capital_sweep.csv`: per-state capital-shift sweep outputs (`seed = -1` for ensemble mean; `0..4` for individual ensemble members).
- `counterfactuals.csv.gz`: per-perturbation counterfactual readout and full-vector displacement records.
- `pair_recs.csv`: pair-level logged recommendation table across all 13 sessions and 15 rounds.
- `atlas.csv`: concept atlas probing results.
- `pca_scores.csv`, `pca_scores_codeA.csv`: principal-component scores (pooled and code-A-only).
- `crosstemporal_auc.csv`, `crosstemporal_nsessions.csv`, `crosstemporal_nstates.csv`: cross-temporal next-choice probe AUC and per-cell session/decision counts.
- `rsa_by_state.csv`: within-state representational similarity analysis correlations.
- `group_profile_corr.csv`: pairwise session representation-profile correlation matrix.
- `sur_policy_state_rates_code0.csv`, `sur_policy_state_rates_code1.csv`: held-out per-state observed and predicted C–D recommendation rates for codes A (`0`) and B (`1`).
