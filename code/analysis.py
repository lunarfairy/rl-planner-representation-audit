"""Probing analyses of the released GraphNet node representations (McKee et al. 2023, OSF 8ahkg).
Usage: python3 analysis.py [--quick]
Writes results_analysis.json and CSV tables for the figures.

Includes: temporal alignment, exact replication of evaluation_analysis.R, code-matched and all-session
probing with session-grouped inner CV, five-seed untrained-network controls, within-session AUCs,
refit bootstrap, bot-free sensitivity, degree-conversion association, exact permutation and
state-adjusted policy tests, concept atlas, within-code geometry, and linear surrogate baselines.
"""
import os, sys, json, time, warnings
from itertools import combinations
import numpy as np, pandas as pd
from joblib import Parallel, delayed, parallel_backend
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, KFold
from sklearn.metrics import roc_auc_score, log_loss, make_scorer
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from scipy.optimize import linear_sum_assignment
import panel, gn
import torch
torch.set_num_threads(8)

warnings.filterwarnings("ignore")      # convergence diagnostics are recorded explicitly where they matter
# one BLAS/OpenMP thread per worker process (joblib would otherwise give each worker cpu_count // n_jobs threads)
_pb = parallel_backend("loky", inner_max_num_threads=1); _pb.__enter__()
QUICK = "--quick" in sys.argv
NBOOT = 200 if QUICK else 2000
NREFIT = 10 if QUICK else 200
NJOBS = int(os.environ.get("NJOBS", "48"))
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

P, groups, F = panel.load(".")
res = {"audit": panel.audit(P), "settings": dict(NBOOT=NBOOT, NREFIT=NREFIT, quick=QUICK)}
T0 = panel.node_table(P, F, lag=0)
E = T0[F].values
G = T0.Group.values

# ---------------------------------------------------------------- 0. representation codes across sessions
def group_profile_corr(T_, E_):
    prof = []
    for g in groups:
        m = T_.Group.values == g
        prof.append(np.r_[E_[m & (T_.row_coop.values == 1)].mean(0), E_[m & (T_.row_coop.values == 0)].mean(0)])
    return np.corrcoef(np.array(prof))
PCORR = group_profile_corr(T0, E)
pd.DataFrame(PCORR, index=groups, columns=groups).to_csv("group_profile_corr.csv")
CLG = panel.code_clusters(P, groups)
CL = np.array([CLG[g] for g in G])
iu_ = np.triu_indices(len(groups), 1)
same_ = np.array([CLG[groups[a]] == CLG[groups[b]] for a, b in zip(*iu_)])
gA = [g for g in groups if CLG[g] == 0]; gB = [g for g in groups if CLG[g] == 1]
res["codes"] = dict(n_codes=int(len(set(CLG.values()))), cluster_of_group={int(g): int(k) for g, k in CLG.items()},
                    profile_corr_within_mean=float(PCORR[iu_][same_].mean()),
                    profile_corr_within_mean_A=float(np.mean([PCORR[a, b] for a, b in zip(*iu_) if
                                                              groups[a] in gA and groups[b] in gA])),
                    profile_corr_within_mean_B=float(np.mean([PCORR[a, b] for a, b in zip(*iu_) if
                                                              groups[a] in gB and groups[b] in gB])),
                    profile_corr_between_mean=float(PCORR[iu_][~same_].mean()),
                    profile_corr_within_min=float(PCORR[iu_][same_].min()),
                    profile_corr_between_max=float(PCORR[iu_][~same_].max()))

# ---------------------------------------------------------------- helpers
CS = np.logspace(-3, 1, 5)
LL = make_scorer(log_loss, greater_is_better=False, needs_proba=True, labels=[0, 1])

def gcv(gtr, k=3):
    """Inner cross-validation folds grouped by session."""
    k = min(k, len(np.unique(gtr)))
    if k < 2:            # only reachable in refit-bootstrap draws with a single distinct training session
        return 3
    return list(GroupKFold(k).split(np.zeros(len(gtr)), groups=gtr))

def logit_model(gtr, scale=True):
    steps = [StandardScaler()] if scale else []
    return make_pipeline(*steps, LogisticRegressionCV(Cs=CS, cv=gcv(gtr), max_iter=3000, tol=1e-3, scoring=LL))
def ridge_model(gtr, scale=True):
    steps = [StandardScaler()] if scale else []
    return make_pipeline(*steps, RidgeCV(alphas=np.logspace(-3, 5, 17), cv=gcv(gtr)))
def mlp_clf(gtr=None):
    return MLPClassifier((64,), alpha=1e-1, max_iter=2000, early_stopping=True, random_state=0)
def mlp_reg(gtr=None):
    return MLPRegressor((64,), alpha=1e-1, max_iter=2000, early_stopping=True, random_state=0)
def gbm(gtr=None):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)
MK = {"gbm": gbm, "logitS": lambda gtr: logit_model(gtr, True), "logitE": lambda gtr: logit_model(gtr, False),
      "mlp": mlp_clf}

def oof(make, X, y, g, binary=True, cl=None):
    """Leave-one-session-out predictions. If cl is given, the model for a held-out session is trained only on
    sessions that share its representation code (code-matched training)."""
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if cl is not None:
            tr = tr[cl[tr] == cl[te][0]]
        if binary and len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean(); continue
        m = make(g[tr]).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1] if binary else m.predict(X[te])
    return p

def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def boot_idx(g, nboot=NBOOT, seed=0):
    rs = np.random.default_rng(seed); ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}
    for _ in range(nboot):
        yield np.concatenate([idx[k] for k in rs.choice(ug, len(ug), replace=True)])

def auc_ci(y, preds, g, nboot=NBOOT):
    pt = {k: float(roc_auc_score(y, p)) for k, p in preds.items()}
    bs = {k: [] for k in preds}
    for ix in boot_idx(g, nboot):
        if len(np.unique(y[ix])) < 2: continue
        for k, p in preds.items(): bs[k].append(roc_auc_score(y[ix], p[ix]))
    bs = {k: np.array(v) for k, v in bs.items()}
    return {k: dict(est=pt[k], lo=float(np.percentile(bs[k], 2.5)), hi=float(np.percentile(bs[k], 97.5))) for k in preds}, bs

def diff_ci(bs, ci, a, b):
    dd = bs[a] - bs[b]
    return dict(est=ci[a]["est"] - ci[b]["est"], lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)),
                p_boot=float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))))

def within_session(y, preds, g, pairs):
    """Session-level AUCs (sessions with both outcome classes), their equal- and size-weighted means,
    and paired Wilcoxon signed-rank tests of model differences across sessions."""
    rows = []
    for s in np.unique(g):
        m = g == s
        if len(np.unique(y[m])) < 2: continue
        rows.append(dict(Group=int(s), n=int(m.sum()), **{k: float(roc_auc_score(y[m], p[m])) for k, p in preds.items()}))
    df = pd.DataFrame(rows)
    out = dict(n_sessions=int(len(df)), sessions=df.to_dict(orient="records"),
               mean_equal={k: float(df[k].mean()) for k in preds},
               mean_weighted={k: float(np.average(df[k], weights=df.n)) for k in preds})
    tests = {}
    for a, b in pairs:
        d = (df[a] - df[b]).values
        try:
            pw = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            pw = np.nan
        tests[f"{a}_minus_{b}"] = dict(mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                                       n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), p_wilcoxon=pw)
    out["paired"] = tests
    return out

def exact_perm(vals, labels_B):
    """Exact two-sided permutation test of a difference in session means over all assignments of the
    code-B label to len(labels_B) of the available sessions."""
    ss = sorted(vals); v = np.array([vals[s] for s in ss]); isB = np.array([s in labels_B for s in ss])
    obs = v[~isB].mean() - v[isB].mean(); nB = int(isB.sum()); cnt = 0; tot = 0
    for comb in combinations(range(len(ss)), nB):
        mB = np.zeros(len(ss), bool); mB[list(comb)] = True
        d = v[~mB].mean() - v[mB].mean(); tot += 1; cnt += abs(d) >= abs(obs) - 1e-12
    return dict(diff=float(obs), mean_A=float(v[~isB].mean()), mean_B=float(v[isB].mean()), p=float(cnt / tot),
                n_assignments=int(tot), n_sessions=int(len(ss)))

def holm(pvals):
    k = list(pvals); p = np.array([pvals[x] for x in k]); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return {x: float(a) for x, a in zip(k, adj)}

# ---------------------------------------------------------------- A. temporal alignment
log("A alignment")
def probe_one(name, y, binary, mask):
    X, yy, gg = E[mask], y[mask], G[mask]
    p = oof(MK["logitE"] if binary else (lambda gtr: ridge_model(gtr, False)), X, yy, gg, binary, CL[mask])
    return name, (float(roc_auc_score(yy, p)) if binary else r2(yy, p)), p
full = np.ones(len(T0), bool); lt14 = T0.Round.values < 14
jobs = [("c_r", T0.row_coop.values, True, full), ("c_r_minus1", T0.c_rm1.values, True, full),
        ("c_r_plus1", T0.c_rp1.values, True, lt14),
        ("c_r_restricted_r_lt14", T0.row_coop.values, True, lt14),
        ("K_r", T0.K_r.values, False, full), ("K_r_minus1", T0.K_rm1.values, False, full),
        ("deg_r", T0.deg_r.values, False, full), ("deg_r_minus1", T0.deg_rm1.values, False, full),
        ("deg_r_plus1", T0.deg_rp1.values, False, lt14)]
outA = Parallel(n_jobs=NJOBS)(delayed(probe_one)(*j) for j in jobs)
align = {k: v for k, v, _ in outA}; predA = {k: p for k, _, p in outA}
# uncertainty of the alignment contrast (session bootstrap, fixed predictions)
ci_al, bs_al = auc_ci(T0.row_coop.values, {"c_r": predA["c_r"]}, G)
_, bs_al2 = auc_ci(T0.c_rm1.values, {"c_r_minus1": predA["c_r_minus1"]}, G)
dd = bs_al["c_r"][:min(len(bs_al["c_r"]), len(bs_al2["c_r_minus1"]))] - bs_al2["c_r_minus1"][:min(len(bs_al["c_r"]), len(bs_al2["c_r_minus1"]))]
align["c_r_minus_c_rm1_ci"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
# degree: does the r+1 advantage reflect the recommendations made from this state?
m14 = lt14
rec_net = (T0.rec_add.values - T0.rec_cut.values)
align["deg_r_plus1_minus_deg_r_corr_with_net_recs"] = float(np.corrcoef((T0.deg_rp1 - T0.deg_r).values[m14], rec_net[m14])[0, 1])
LAG = 0 if align["c_r"] > align["c_r_minus1"] else 1
align["chosen_lag"] = LAG
res["alignment_E"] = align
log({k: v for k, v in align.items()})

T = T0 if LAG == 0 else panel.node_table(P, F, lag=1)
spec = "cur" if LAG == 0 else "prev"
keys, RND = gn.random_embeddings(P, groups, spec)
assert [k for k in keys] == list(T.drop_duplicates(["Group", "Round"])[["Group", "Round"]].itertuples(index=False, name=None))
RND = [x.reshape(-1, x.shape[-1]) for x in RND]
assert RND[0].shape == E.shape
NSEED = len(RND)
# untrained network with input standardisation estimated on training sessions only (per held-out session)
Xin = gn.build_inputs(P, groups, spec)
kg_in = np.array([k[0] for k in Xin["keys"]])
RND_TN = {}
for s_ in groups:
    zs_ = (Xin["Vraw"][kg_in != s_].reshape(-1, 2).mean(0), Xin["Vraw"][kg_in != s_].reshape(-1, 2).std(0) + 1e-8)
    _, outs_ = gn.random_embeddings(P, groups, spec, zstats=zs_)
    RND_TN[s_] = [x.reshape(-1, x.shape[-1]) for x in outs_]

T["fracC_obs"] = T.fracC_obs.fillna(0.0); T["nbrK_obs"] = T.nbrK_obs.fillna(0.0)
T["isolated_obs"] = (T.deg_obs == 0).astype(float)
for k in ["c_obs_m1", "c_obs_m2"]:
    T[k + "_miss"] = T[k].isna().astype(float); T[k] = T[k].fillna(T.c_obs)
S_FEATS = ["c_obs", "K_obs", "P_obs", "deg_obs", "nC_obs", "nD_obs", "fracC_obs", "nbrK_obs", "Krank_obs",
           "isolated_obs", "grp_c_obs", "grp_K_obs", "grp_conn_obs"]
H_FEATS = S_FEATS + ["c_obs_m1", "c_obs_m2", "c_obs_m1_miss", "c_obs_m2_miss", "cumrate_obs", "switches_obs", "s_round"]
nxt = (T.human_next.values == 1) & T.c_next.notna().values
# bot composition
allhuman_state = np.array([P[g]["H"][s].all() for g, s in zip(T.Group.values, T.s_round.values)])
bot_by_session = {int(g): int(sum((P[g]["H"][r] == 0).sum() for r in range(15))) for g in groups}
res["counts"] = dict(groups=len(groups), node_states=int(len(T)), players=int(len(groups) * 16),
                     row_human=int((T.row_human == 1).sum()),
                     players_ever_replaced=int(T[T.row_human == 0].groupby(["Group", "Player"]).ngroups),
                     next_decision_rows=int(nxt.sum()),
                     defector_states=int((nxt & (T.c_obs == 0)).sum()),
                     conversions=int((nxt & (T.c_obs == 0) & (T.c_next == 1)).sum()),
                     cooperator_states=int((nxt & (T.c_obs == 1)).sum()),
                     relapses=int((nxt & (T.c_obs == 1) & (T.c_next == 0)).sum()), feature_dims=len(F),
                     bot_records_by_session=bot_by_session,
                     bot_records_by_code={k: int(sum(bot_by_session[g] for g in gg)) for k, gg in (("A", gA), ("B", gB))},
                     bot_players_by_code={k: int(sum(int((np.array([P[g]["H"][r] for r in range(15)]).min(0) == 0).sum())
                                                     for g in gg)) for k, gg in (("A", gA), ("B", gB))},
                     states_all_human=int(allhuman_state.sum()),
                     next_rows_all_human=int((nxt & allhuman_state).sum()),
                     by_code={k: dict(next=int((nxt & (CL == c)).sum()),
                                      defector=int((nxt & (CL == c) & (T.c_obs == 0)).sum()),
                                      conversions=int((nxt & (CL == c) & (T.c_obs == 0) & (T.c_next == 1)).sum()),
                                      cooperator=int((nxt & (CL == c) & (T.c_obs == 1)).sum()),
                                      relapses=int((nxt & (CL == c) & (T.c_obs == 1) & (T.c_next == 0)).sum()))
                              for k, c in (("A", 0), ("B", 1))})
log("counts", res["counts"])

# ---------------------------------------------------------------- B. the published decoding analysis, re-implemented
log("B decoding")
dec = {}
raw = pd.read_csv("evaluation_node_representation_data.csv").sort_values(["Group", "Player", "Round"], kind="stable")
raw["Prior_Round_Cooperation"] = raw.groupby(["Group", "Player"]).Cooperation.shift(1)
Rdf = raw[["Cooperation", "Prior_Round_Cooperation"] + F].dropna()
yR_ = Rdf.Cooperation.values.astype(float)
def rscale(X):  # R scale(): column mean and sd with n-1
    return (X - X.mean(0)) / X.std(0, ddof=1)
def fit_R(X, y, lam=1.0, maxit=100):
    """evaluation_analysis.R: cost = mean log-loss + lam/2 * sum(beta^2) (intercept included), beta0 = 0.1,
    optim(method='L-BFGS-B') with R defaults (maxit = 100, factr = 1e7, pgtol = 0, lmm = 5)."""
    n = len(y); Xi = np.c_[np.ones(n), X]
    def fg(b):
        z = Xi @ b; p = 1 / (1 + np.exp(-z)); p = np.clip(p, 1e-15, 1 - 1e-15)
        f = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + lam / 2 * np.sum(b ** 2)
        return f, Xi.T @ (p - y) / n + lam * b
    r = minimize(fg, np.full(Xi.shape[1], 0.1), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxit, maxcor=5, ftol=1e7 * np.finfo(float).eps, gtol=0.0))
    return r.x, int(r.nit), bool(r.success), str(r.message)
def pred_R(b, X):
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), X] @ b)))
XR_full = rscale(Rdf[["Prior_Round_Cooperation"] + F].values.astype(float))
XR_feat = rscale(Rdf[F].values.astype(float))
rep = {"n_rows": int(len(Rdf))}
for tag, X_, lam, mi in [("published_spec", XR_full, 1.0, 100), ("published_spec_maxit10000", XR_full, 1.0, 10000),
                         ("penalised_features_only", XR_feat, 1.0, 100),
                         ("unpenalised_maxit100", XR_full, 0.0, 100), ("unpenalised_converged", XR_full, 0.0, 20000),
                         ("unpenalised_features_only_converged", XR_feat, 0.0, 20000)]:
    b, nit, ok, msg = fit_R(X_, yR_, lam, mi)
    p_ = pred_R(b, X_)
    accs = []
    for tr, te in KFold(5, shuffle=True, random_state=2022).split(X_):
        bb, *_ = fit_R(X_[tr], yR_[tr], lam, mi)
        accs.append(float((np.round(pred_R(bb, X_[te])) == yR_[te]).mean()))
    rep[tag] = dict(auc_in_sample=float(roc_auc_score(yR_, p_)), n_iter=nit, converged=ok, message=msg,
                    random5fold_accuracy=[float(np.mean(accs)), float(np.std(accs, ddof=1))],
                    mean_pred=float(p_.mean()), intercept=float(b[0]), coef_prior=float(b[1]) if X_ is XR_full else None)
rep["prior_round_only_auc"] = float(roc_auc_score(yR_, Rdf.Prior_Round_Cooperation.values))
_t0s = T0.sort_values(["Group", "Player", "Round"]).row_coop.values
rep["target_is_same_row_choice"] = bool(len(_t0s) == len(Rdf) and np.all(Rdf.Cooperation.values == _t0s))
dec["R_replication"] = rep
log("R replication", {k: (v["auc_in_sample"], v["n_iter"]) for k, v in rep.items() if isinstance(v, dict)})
yrow = T0.row_coop.values
dec["replication_prior_round_auc"] = float(roc_auc_score(yrow, T0.c_rm1.values))
p_row = oof(MK["logitE"], E, yrow, G, cl=CL)
dec["row_target_logo_auc_E"] = float(roc_auc_score(yrow, p_row))
dec["row_target_logo_auc_RND_cm"] = [float(roc_auc_score(yrow, oof(MK["logitE"], R, yrow, G, cl=CL))) for R in RND]
dec["row_target_equals_observed_choice"] = bool(LAG == 0)
dec["n_rows"] = int(len(T0))

def oof_rnd_tn(seed, mask, y, binary=True):
    """Untrained network (seed) with training-session-only input standardisation, code-matched probe."""
    idx = np.where(mask)[0]; g = G[idx]; p = np.full(len(idx), np.nan); cl = CL[idx]
    for s_ in np.unique(g):
        te = np.where(g == s_)[0]; tr = np.where((g != s_) & (cl == cl[te][0]))[0]
        R_ = RND_TN[s_][seed][idx]
        if binary and len(np.unique(y[idx][tr])) < 2:
            p[te] = y[idx][tr].mean(); continue
        m = MK["logitE"](g[tr]).fit(R_[tr], y[idx][tr]); p[te] = m.predict_proba(R_[te])[:, 1]
    return p

PAIRS_MAIN = [("E", "prior"), ("E", "S_cm"), ("E", "H_cm"), ("EH_cm", "H_cm"), ("E", "RND_cm"),
              ("E", "S_obs_logit"), ("E", "H_hist_logit"), ("EH_pooled", "H_hist_logit"), ("E", "RND"),
              ("S_cm", "S_obs_logit"), ("H_cm", "H_hist_logit"), ("RND_cm", "RND"), ("E_mlp", "E"),
              ("E", "E_pooled"), ("E", "round_only"), ("E", "RND_cm_tn")] + [("E", f"RND_cm_s{k}") for k in range(NSEED)]

def decode_suite(mask, y, tag):
    g = G[mask]; y = y[mask].astype(float); clm = CL[mask]
    Hm = T[H_FEATS].values[mask]; Sm = T[S_FEATS].values[mask]
    sets = {  # code-matched family: every model trained on the same (same-code) sessions
            "E": ("logitE", E[mask], clm), "E_mlp": ("mlp", E[mask], clm),
            "S_cm": ("logitS", Sm, clm), "H_cm": ("logitS", Hm, clm),
            "S_cm_gbm": ("gbm", Sm, clm), "H_cm_gbm": ("gbm", Hm, clm),
            "EH_cm": ("logitS", np.c_[E[mask], Hm], clm),
            # all-session family: every model trained on all twelve other sessions
            "S_obs_logit": ("logitS", Sm, None), "H_hist_logit": ("logitS", Hm, None),
            "S_obs": ("gbm", Sm, None), "H_hist": ("gbm", Hm, None),
            "E_pooled": ("logitE", E[mask], None), "EH_pooled": ("logitS", np.c_[E[mask], Hm], None)}
    for k in range(NSEED):
        sets[f"RND_cm_s{k}"] = ("logitE", RND[k][mask], clm)
        sets[f"RND_s{k}"] = ("logitE", RND[k][mask], None)
    outp = Parallel(n_jobs=NJOBS)(delayed(lambda k, v: (k, oof(MK[v[0]], v[1], y, g, True, v[2])))(k, v)
                                  for k, v in sets.items())
    preds = dict(outp)
    tn = Parallel(n_jobs=NSEED)(delayed(oof_rnd_tn)(k, mask, T.c_next.values.astype(float)) for k in range(NSEED))
    for k in range(NSEED): preds[f"RND_cm_tn_s{k}"] = tn[k]
    # representative single-seed predictions used in figures: the seed with the median code-matched AUC
    aucs_cm = [roc_auc_score(y, preds[f"RND_cm_s{k}"]) for k in range(NSEED)]
    med = int(np.argsort(aucs_cm)[NSEED // 2])
    preds["RND_cm"] = preds[f"RND_cm_s{med}"]; preds["RND"] = preds[f"RND_s{med}"]
    preds["RND_cm_tn"] = preds[f"RND_cm_tn_s{med}"]
    preds["prior"] = T.c_obs.values[mask].astype(float)
    preds["round_only"] = oof(MK["logitS"], T[["s_round"]].values[mask], y, g)
    ci, bs = auc_ci(y, preds, g)
    ll = {k: float(log_loss(y, np.clip(p, 1e-4, 1 - 1e-4))) for k, p in preds.items() if k != "prior"}
    diffs = {f"{a}_minus_{b}": diff_ci(bs, ci, a, b) for a, b in PAIRS_MAIN}
    # paired log-loss differences with session-bootstrap intervals
    def llb(ix, p): return log_loss(y[ix], np.clip(p[ix], 1e-4, 1 - 1e-4), labels=[0, 1])
    lld = {}
    for a, b in [("E", "S_cm"), ("E", "H_cm"), ("EH_cm", "H_cm"), ("E", "RND_cm")]:
        vals = [llb(ix, preds[a]) - llb(ix, preds[b]) for ix in boot_idx(g, NBOOT, 11)]
        lld[f"{a}_minus_{b}"] = dict(est=ll[a] - ll[b], lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))
    by_code = {}
    for k_ in np.unique(clm):
        mm = clm == k_
        if len(np.unique(y[mm])) == 2:
            by_code[int(k_)] = {k: float(roc_auc_score(y[mm], p[mm])) for k, p in preds.items()}
            by_code[int(k_)]["n"] = int(mm.sum())
    ws = within_session(y, {k: preds[k] for k in ["E", "E_mlp", "S_cm", "H_cm", "EH_cm", "RND_cm", "S_obs_logit",
                                                   "H_hist_logit", "RND", "round_only", "prior"]},
                        g, [("E", "S_cm"), ("E", "H_cm"), ("EH_cm", "H_cm"), ("E", "RND_cm"), ("E", "prior")])
    ws_byc = {}
    for k_ in np.unique(clm):
        mm = clm == k_
        ws_byc[int(k_)] = within_session(y[mm], {k: preds[k][mm] for k in ["E", "S_cm", "H_cm", "RND_cm"]}, g[mm],
                                         [("E", "S_cm"), ("E", "RND_cm")])
    df = T.loc[mask, ["Group", "Round", "Player", "c_obs", "rec_add_C", "rec_cut_C", "rec_add_D", "rec_cut_D"]].copy()
    df["code"] = np.where(clm == 0, "A", "B")
    for k, p in preds.items(): df["p_" + k] = p
    df["y"] = y; df.to_csv(f"oof_{tag}.csv", index=False)
    seeds = {fam: [float(roc_auc_score(y, preds[f"{fam}_s{k}"])) for k in range(NSEED)] for fam in ["RND_cm", "RND", "RND_cm_tn"]}
    return dict(auc=ci, logloss=ll, logloss_diffs=lld, diffs=diffs, rnd_seed_auc=seeds, rnd_median_seed=med,
                n=int(mask.sum()), base_rate=float(y.mean()), auc_by_code=by_code, within_session=ws,
                within_session_by_code=ws_byc), df, preds

dec["next_choice"], _, PRED_NEXT = decode_suite(nxt, T.c_next.values, "next")
res["decoding"] = dec
log("decoding", {k: round(v["est"], 3) for k, v in dec["next_choice"]["auc"].items()})

# ---------------------------------------------------------------- C. transitions: which defectors convert
log("C transitions")
mconv = nxt & (T.c_obs.values == 0); mrel = nxt & (T.c_obs.values == 1)
conv, dfc, PRED_CONV = decode_suite(mconv, T.c_next.values, "conversion")
rel, dfr, PRED_REL = decode_suite(mrel, T.c_next.values, "relapse")
rel["label_note"] = "y = 1 means the cooperator cooperated again (no relapse); p_* are probabilities of continued cooperation"

def degree_association(mask):
    """Observational association of degree with conversion among human defector-states."""
    d_ = T[mask].copy(); y = T.c_next.values[mask].astype(float); g = d_.Group.values
    sd_deg = float(d_.deg_obs.std(ddof=1))
    q = pd.qcut(d_.deg_obs.rank(method="first"), 3, labels=["low", "mid", "high"])
    terc = d_.assign(y=y, q=q).groupby("q").agg(rate=("y", "mean"), deg_min=("deg_obs", "min"),
                                                 deg_max=("deg_obs", "max"), n=("y", "size")).round(4)
    out = dict(n=int(mask.sum()), sd_degree=sd_deg, tercile=terc.reset_index().to_dict(orient="records"))
    for name, cols in [("unadjusted", ["deg_obs"]), ("adjusted", ["deg_obs", "fracC_obs", "K_obs", "s_round"]),
                       ("adjusted_plus_isolated", ["deg_obs", "fracC_obs", "isolated_obs", "K_obs", "s_round"])]:
        X = d_[cols].values.astype(float); mu, sdv = X.mean(0), X.std(0)
        def per_tie(ix):
            Xz = (X[ix] - mu) / sdv
            return LogisticRegression(penalty=None, max_iter=5000).fit(Xz, y[ix]).coef_[0][0] / sdv[0]
        b0 = per_tie(np.arange(len(y)))
        bs = np.array([per_tie(ix) for ix in boot_idx(g, NBOOT, 21) if len(np.unique(y[ix])) == 2])
        out[name] = dict(per_tie_logodds=float(b0), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                         n_boot=int(len(bs)))
    for k, c in (("A", 0), ("B", 1)):
        mm = CL[mask] == c; X = d_[["deg_obs", "fracC_obs", "K_obs", "s_round"]].values[mm].astype(float)
        mu, sdv = X.mean(0), X.std(0)
        out[f"adjusted_code{k}"] = float(LogisticRegression(penalty=None, max_iter=5000).fit((X - mu) / sdv, y[mm]).coef_[0][0] / sdv[0])
    return out
conv["degree_association"] = degree_association(mconv)
res["conversion"], res["relapse"] = conv, rel
log("conversion", {k: round(v["est"], 3) for k, v in conv["auc"].items()}, conv["degree_association"]["adjusted"])

# bot-free sensitivity: train and evaluate only on states in which all sixteen players were human
def botfree(mask, tag):
    m2 = mask & allhuman_state; g = G[m2]; y = T.c_next.values[m2].astype(float); clm = CL[m2]
    if len(np.unique(y)) < 2 or len(np.unique(g)) < 4: return dict(n=int(m2.sum()))
    pr = {"E": oof(MK["logitE"], E[m2], y, g, True, clm), "S_cm": oof(MK["logitS"], T[S_FEATS].values[m2], y, g, True, clm),
          "H_cm": oof(MK["logitS"], T[H_FEATS].values[m2], y, g, True, clm),
          "RND_cm": oof(MK["logitE"], RND[dec["next_choice"]["rnd_median_seed"]][m2], y, g, True, clm)}
    return dict(n=int(m2.sum()), n_sessions=int(len(np.unique(g))), auc={k: float(roc_auc_score(y, p)) for k, p in pr.items()})
res["bot_free"] = {"next": botfree(nxt, "next"), "conversion": botfree(mconv, "conversion"), "relapse": botfree(mrel, "relapse")}
log("bot-free", res["bot_free"])

# refit bootstrap: resample sessions within code, re-run the complete leave-one-session-out pipeline
def refit_once(b, mask):
    rs = np.random.default_rng(1000 + b)
    samp = np.r_[rs.choice(gA, len(gA), replace=True), rs.choice(gB, len(gB), replace=True)]
    g = G[mask]; y = T.c_next.values[mask].astype(float); idx = {s: np.where(g == s)[0] for s in groups}
    Xs = {"E": (E[mask], "logitE"), "S_cm": (T[S_FEATS].values[mask], "logitS"), "H_cm": (T[H_FEATS].values[mask], "logitS"),
          "EH_cm": (np.c_[E[mask], T[H_FEATS].values[mask]], "logitS"),
          "RND_cm": (RND[dec["next_choice"]["rnd_median_seed"]][mask], "logitE")}
    out = {k: [] for k in Xs}; ys = []
    cache = {}
    for s in np.unique(samp):
        trl = [idx[t] for t in samp if t != s and CLG[t] == CLG[s]]
        if not trl: return None
        tr = np.concatenate(trl)
        cache[s] = {}
        for k, (X, mk) in Xs.items():
            if len(np.unique(y[tr])) < 2:
                cache[s][k] = np.full(len(idx[s]), y[tr].mean()); continue
            cache[s][k] = MK[mk](g[tr]).fit(X[tr], y[tr]).predict_proba(X[idx[s]])[:, 1]
    for s in samp:
        ys.append(y[idx[s]])
        for k in Xs: out[k].append(cache[s][k])
    yy = np.concatenate(ys)
    if len(np.unique(yy)) < 2: return None
    return {k: float(roc_auc_score(yy, np.concatenate(v))) for k, v in out.items()}

refit = {}
for tag, mask in [("next", nxt), ("conversion", mconv), ("relapse", mrel)]:
    rr = [r_ for r_ in Parallel(n_jobs=NJOBS)(delayed(refit_once)(b, mask) for b in range(NREFIT)) if r_ is not None]
    df_ = pd.DataFrame(rr)
    o = {"n_valid": int(len(df_))}
    for a, b in [("E", "S_cm"), ("E", "H_cm"), ("EH_cm", "H_cm"), ("E", "RND_cm")]:
        d = df_[a] - df_[b]
        o[f"{a}_minus_{b}"] = dict(lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                                   frac_below_zero=float((d < 0).mean()))
    for k in df_.columns:
        o[k] = dict(lo=float(np.percentile(df_[k], 2.5)), hi=float(np.percentile(df_[k], 97.5)))
    refit[tag] = o
res["refit_bootstrap"] = refit
log("refit", refit)

# ---------------------------------------------------------------- D. concept atlas
log("D atlas")
CONCEPTS = [
    ("c_obs", "b", "all", "input"), ("K_obs", "c", "all", "input"), ("P_obs", "c", "all", "derived"),
    ("deg_obs", "c", "all", "derived"), ("nC_obs", "c", "all", "derived"), ("nD_obs", "c", "all", "derived"),
    ("fracC_obs", "c", "all", "derived"), ("Krank_obs", "c", "all", "derived"), ("nbrK_obs", "c", "all", "derived"),
    ("btw_obs", "c", "all", "structural"), ("eig_obs", "c", "all", "structural"), ("clu_obs", "c", "all", "structural"),
    ("cpv", "b", "cpv", "structural"),
    ("grp_K_obs", "c", "all", "state"), ("grp_c_obs", "c", "all", "state"), ("s_round", "c", "all", "state"),
    ("c_obs_m1", "b", "hist", "history"), ("cumrate_obs", "c", "all", "history"), ("switches_obs", "c", "hist", "history"),
    ("rec_add", "c", "all", "policy"), ("rec_cut", "c", "all", "policy"), ("rec_add_C", "c", "all", "policy"),
    ("rec_add_D", "c", "all", "policy"), ("rec_cut_C", "c", "all", "policy"), ("rec_cut_D", "c", "all", "policy"),
    ("c_next", "b", "next", "future"), ("futrate", "c", "fut", "future")]
STATE_LEVEL = {"grp_K_obs", "grp_c_obs", "s_round"}
def rowmask(f):
    return {"all": np.ones(len(T), bool), "next": nxt, "fut": nxt & T.futrate.notna().values,
            "hist": T.s_round.values >= 1, "cpv": T.cpv.notna().values}[f]
def within_state_perm(y, keys_, seed):
    rs = np.random.default_rng(seed); yp = y.copy()
    for k in np.unique(keys_):
        ix = np.where(keys_ == k)[0]; yp[ix] = rs.permutation(y[ix])
    return yp
def atlas_one(name, typ, filt, fam):
    mk = rowmask(filt); y = T[name].values[mk].astype(float); g = G[mk]; b = typ == "b"
    sc = (lambda yy, pp: float(roc_auc_score(yy, pp))) if b else r2
    linE = MK["logitE"] if b else (lambda gtr: ridge_model(gtr, False)); linS = MK["logitS"] if b else (lambda gtr: ridge_model(gtr, True))
    nl = mlp_clf if b else mlp_reg
    out = dict(concept=name, type=typ, metric="AUC" if b else "R2", family=fam, n=int(mk.sum()),
               target_in_observed_state=name in S_FEATS)
    pr = {"E_linear": oof(linE, E[mk], y, g, b, CL[mk]), "E_mlp": oof(nl, E[mk], y, g, b, CL[mk]),
          "S_linear": oof(linS, T[S_FEATS].values[mk], y, g, b), "S_linear_cm": oof(linS, T[S_FEATS].values[mk], y, g, b, CL[mk])}
    rnd = [oof(linE, R[mk], y, g, b, CL[mk]) for R in RND[:3]]
    for k, p in pr.items(): out[k] = sc(y, p)
    out["RND_linear"] = float(np.mean([sc(y, p) for p in rnd])); out["RND_linear_seeds"] = [sc(y, p) for p in rnd]
    if name not in STATE_LEVEL:
        kk = (T.Group.values[mk] * 100 + T.Round.values[mk])
        ctl = []
        for s_ in range(5):
            yp = within_state_perm(y, kk, 7 + s_)
            ctl.append(sc(yp, oof(linE, E[mk], yp, g, b, CL[mk])))
        out["E_control"] = float(np.mean(ctl)); out["E_control_sd"] = float(np.std(ctl, ddof=1))
    else:
        out["E_control"] = np.nan; out["E_control_sd"] = np.nan
    # session bootstrap (fixed predictions) for training gain and for the gap to the observed state
    gainb, gapb = [], []
    for ix in boot_idx(g, NBOOT // 2, 31):
        if b and len(np.unique(y[ix])) < 2: continue
        e_ = sc(y[ix], pr["E_linear"][ix]); gainb.append(e_ - np.mean([sc(y[ix], p[ix]) for p in rnd]))
        gapb.append(e_ - sc(y[ix], pr["S_linear_cm"][ix]))
    gainb, gapb = np.array(gainb), np.array(gapb)
    out["training_gain_lo"], out["training_gain_hi"] = float(np.percentile(gainb, 2.5)), float(np.percentile(gainb, 97.5))
    out["training_gain_p"] = float(min(1, 2 * min((gainb <= 0).mean(), (gainb >= 0).mean())))
    out["gap_S_cm_lo"], out["gap_S_cm_hi"] = float(np.percentile(gapb, 2.5)), float(np.percentile(gapb, 97.5))
    return out
atlas = pd.DataFrame(Parallel(n_jobs=NJOBS)(delayed(atlas_one)(*c) for c in CONCEPTS))
atlas["selectivity"] = atlas.E_linear - atlas.E_control
atlas["training_gain"] = atlas.E_linear - atlas.RND_linear
hp = holm(dict(zip(atlas.concept, atlas.training_gain_p)))
atlas["training_gain_p_holm"] = atlas.concept.map(hp)
atlas.drop(columns=["RND_linear_seeds"]).to_csv("atlas.csv", index=False); res["atlas"] = atlas.to_dict(orient="records")
log("atlas done")

# ---------------------------------------------------------------- E. clock versus capital
log("E clock")
clock = {}
yR = T.s_round.values.astype(float)
for name, X, sc_ in [("E", E, False), ("grp_K_obs", T[["grp_K_obs"]].values, True), ("K_obs", T[["K_obs"]].values, True),
                     ("S_obs", T[S_FEATS].values, True), ("RND", RND[0], False)]:
    clock[f"round_r2_{name}"] = r2(yR, oof(lambda gtr: ridge_model(gtr, sc_), X, yR, G, False, CL if name == "E" else None))
# residual clock, fully nested: the capital->round model is fitted on the training sessions of each outer fold
pres = np.full(len(T), np.nan); rtrue = np.full(len(T), np.nan)
for tr, te in LeaveOneGroupOut().split(E, yR, G):
    tr = tr[CL[tr] == CL[te][0]]
    m1 = ridge_model(G[tr]).fit(T[["grp_K_obs"]].values[tr], yR[tr])
    rtr = yR[tr] - m1.predict(T[["grp_K_obs"]].values[tr]); rtrue[te] = yR[te] - m1.predict(T[["grp_K_obs"]].values[te])
    pres[te] = ridge_model(G[tr], False).fit(E[tr], rtr).predict(E[te])
clock["resid_round_r2_from_E"] = r2(rtrue, pres)
clock["sd_grpK_within_round_mean"] = float(T.groupby("s_round").grp_K_obs.std().mean())
clock["corr_round_grpK"] = float(np.corrcoef(T.s_round, T.grp_K_obs)[0, 1])
clock["grpK_increase_per_round"] = float(np.polyfit(T.s_round, T.grp_K_obs, 1)[0])
rows = []
for g in groups:
    S = P[g]
    for r in range(15):
        C, K, A, R = S["C"][r], S["K"][r], S["A"][r], S["REC"][r]; deg = A.sum(1)
        for (i, j) in panel.PAIRS:
            if C[i] == C[j]:
                typ = "CC" if C[i] == 1 else "DD"; cp, df_ = i, j
            else:
                typ = "CD"; cp, df_ = (i, j) if C[i] == 1 else (j, i)
            rows.append(dict(Group=g, code="A" if CLG[g] == 0 else "B", Round=r, type=typ, active=A[i, j],
                             toggle=float(R[i, j] != 0), grpK=K.mean(), grpC=C.mean(), K_a=K[df_], K_b=K[cp],
                             deg_a=deg[df_], deg_b=deg[cp]))
pairs = pd.DataFrame(rows); pairs.to_csv("pair_recs.csv", index=False)
pol = {}
CTRL = ["grpC", "K_a", "K_b", "deg_a", "deg_b"]
for typ in ["CD", "CC", "DD"]:
    for status, lab in [(0, "add"), (1, "cut")]:
        sub = pairs[(pairs.type == typ) & (pairs.active == status)].reset_index(drop=True)
        if len(sub) < 200 or sub.toggle.nunique() < 2: continue
        yv = sub.toggle.values; gv = sub.Group.values
        specs = {"controls": CTRL, "round": CTRL + ["Round"], "grpK": CTRL + ["grpK"], "both": CTRL + ["Round", "grpK"]}
        o = {"n": int(len(sub)), "rate": float(yv.mean()),
             "rate_by_round": sub.groupby("Round").toggle.mean().round(4).tolist(),
             "n_by_round": sub.groupby("Round").size().tolist()}
        for k, cols in specs.items():
            pr_ = oof(MK["logitS"], sub[cols].values, yv, gv)
            o[f"oof_logloss_{k}"] = float(log_loss(yv, np.clip(pr_, 1e-4, 1 - 1e-4)))
            o[f"oof_auc_{k}"] = float(roc_auc_score(yv, pr_))
        # code differences, early (rounds 0-6) and late (7-14): session-equal mean, pooled rate, denominators, exact test
        for win, rmask in [("early", sub.Round < 7), ("late", sub.Round >= 7)]:
            s2 = sub[rmask]
            if len(s2) == 0: continue
            ses = s2.groupby("Group").toggle.agg(["mean", "size"])
            vals = {int(k): float(v) for k, v in ses["mean"].items()}
            ep = exact_perm(vals, set(gB))
            o[f"code_{win}"] = dict(session_rate={int(k): float(v) for k, v in ses["mean"].items()},
                                    session_n={int(k): int(v) for k, v in ses["size"].items()},
                                    session_mean_A=ep["mean_A"], session_mean_B=ep["mean_B"],
                                    pooled_A=float(s2[s2.code == "A"].toggle.mean()), pooled_B=float(s2[s2.code == "B"].toggle.mean()),
                                    n_A=int((s2.code == "A").sum()), n_B=int((s2.code == "B").sum()),
                                    perm_p=ep["p"], n_assignments=ep["n_assignments"])
        pol[f"{lab}_{typ}"] = o
# Holm adjustment across all cell x window code comparisons
cells = {f"{k}|{w}": v[f"code_{w}"]["perm_p"] for k, v in pol.items() for w in ("early", "late") if f"code_{w}" in v}
hc = holm(cells)
for kw, pv in hc.items():
    k, w = kw.split("|"); pol[k][f"code_{w}"]["perm_p_holm"] = pv
# state-adjusted code difference for adding a missing C-D tie
sub = pairs[(pairs.type == "CD") & (pairs.active == 0)].reset_index(drop=True)
yv = sub.toggle.values; gv = sub.Group.values; cols = CTRL + ["Round", "grpK"]
pexp = oof(MK["logitS"], sub[cols].values, yv, gv)                # expectation from a code-blind model, out of session
sub["resid"] = yv - pexp
adj = {}
for win, rmask in [("early", sub.Round < 7), ("late", sub.Round >= 7), ("all", sub.Round >= 0)]:
    s2 = sub[rmask]; vals = {int(k): float(v) for k, v in s2.groupby("Group").resid.mean().items()}
    adj[f"residual_{win}"] = exact_perm(vals, set(gB))
Xz = StandardScaler().fit_transform(sub[cols].values)
late = (sub.Round >= 7).values
def code_coef(codeB):
    cvec = np.isin(gv, list(codeB)).astype(float)
    Xc = np.c_[Xz, cvec, cvec * late, late]
    return LogisticRegression(C=1.0, max_iter=5000).fit(Xc, yv).coef_[0][-3:-1]
c_obs_ = code_coef(gB)
null = np.array([code_coef([groups[i] for i in comb]) for comb in combinations(range(len(groups)), len(gB))])
adj["penalised_logit_code_and_code_x_late"] = dict(coef=c_obs_.tolist(),
    p_exact=[float((np.abs(null[:, k]) >= abs(c_obs_[k]) - 1e-12).mean()) for k in range(2)], n_assignments=int(len(null)))
# group-state differences between codes in the late rounds
lt = pairs[pairs.Round >= 7].groupby("Group")[["grpK", "grpC"]].mean()
adj["late_group_state_by_code"] = {c: lt.loc[[g for g in gg]].mean().to_dict() for c, gg in (("A", gA), ("B", gB))}
pol["add_CD_state_adjusted"] = adj
clock["policy"] = pol
res["clock"] = clock
log("clock", {k: v for k, v in clock.items() if k != "policy"}, adj)

# ---------------------------------------------------------------- F. geometry (pooled and within each code)
log("F geometry")
def spectrum(X):
    pca = PCA().fit(X); ev = pca.explained_variance_
    return dict(participation_ratio=float(ev.sum() ** 2 / (ev ** 2).sum()),
                n_pc_90=int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1),
                evr_first10=pca.explained_variance_ratio_[:10].round(4).tolist(), total_var=float(ev.sum())), pca
geo = {}
mA_ = CL == 0; mB_ = CL == 1
rmed = dec["next_choice"]["rnd_median_seed"]
for tag, X in [("E_pooled", E), ("E_codeA", E[mA_]), ("E_codeB", E[mB_]),
               ("E_pooled_code_centred", E - np.where(mA_[:, None], E[mA_].mean(0), E[mB_].mean(0))),
               ("RND_pooled", RND[rmed]), ("RND_codeA_sessions", RND[rmed][mA_]), ("RND_codeB_sessions", RND[rmed][mB_])]:
    geo[tag], _ = spectrum(X)
for tag, X in [("E_codeA", E[mA_]), ("E_codeB", E[mB_]), ("RND_pooled", RND[rmed])]:
    geo[tag]["frac_saturated_abs_gt_0.99"] = float((np.abs(X) > 0.99).mean())
    geo[tag]["n_units_sd_lt_0.01"] = int((X.std(0) < 0.01).sum())
geo["frac_saturated_abs_gt_0.99"] = float((np.abs(E) > 0.99).mean())
geo["participation_ratio"] = geo["E_pooled"]["participation_ratio"]
geo["participation_ratio_RND"] = geo["RND_pooled"]["participation_ratio"]
_, pca_all = spectrum(E); Zall = pca_all.transform(E)[:, :3]
def eta2(z, lab):
    return float(sum((lab == c).sum() * (z[lab == c].mean() - z.mean()) ** 2 for c in np.unique(lab)) / ((z - z.mean()) ** 2).sum())
geo["pooled_pc_eta2_code"] = [eta2(Zall[:, k], CL) for k in range(3)]
_, pcaA = spectrum(E[mA_]); ZA = pcaA.transform(E[mA_])[:, :3]
_, pcaB = spectrum(E[mB_]); ZB = pcaB.transform(E[mB_])[:, :3]
pd.DataFrame({"PC1": Zall[:, 0], "PC2": Zall[:, 1], "PC3": Zall[:, 2], "c_obs": T.c_obs, "c_next": T.c_next,
              "K_obs": T.K_obs, "s_round": T.s_round, "deg_obs": T.deg_obs, "nC_obs": T.nC_obs,
              "Group": T.Group, "code": np.where(mA_, "A", "B")}).to_csv("pca_scores.csv", index=False)
TA = T[mA_]
pd.DataFrame({"PC1": ZA[:, 0], "PC2": ZA[:, 1], "PC3": ZA[:, 2], "c_obs": TA.c_obs.values, "K_obs": TA.K_obs.values,
              "s_round": TA.s_round.values, "Group": TA.Group.values}).to_csv("pca_scores_codeA.csv", index=False)
geo["codeA_pc_corr"] = {f"PC{k+1}": {v: float(np.corrcoef(ZA[:, k], TA[v])[0, 1]) for v in
                                     ["c_obs", "K_obs", "deg_obs", "nC_obs", "fracC_obs", "s_round", "grp_K_obs", "Krank_obs"]}
                        for k in range(3)}
geo["codeB_pc_corr"] = {f"PC{k+1}": {v: float(np.corrcoef(ZB[:, k], T[mB_][v])[0, 1]) for v in
                                     ["c_obs", "K_obs", "deg_obs", "s_round"]} for k in range(2)}
# cross-temporal generalisation of the next-choice probe, with per-cell coverage
yn = T.c_next.values; rounds = np.arange(1, 14)
def ct_row(a):
    row = np.full(len(rounds), np.nan); pred = np.full(len(T), np.nan); nfold = 0
    for tr, te in LeaveOneGroupOut().split(E, yn, G):
        trm = tr[(T.Round.values[tr] == a) & nxt[tr] & (CL[tr] == CL[te][0])]
        if len(trm) < 20 or min((yn[trm] == 0).sum(), (yn[trm] == 1).sum()) < 5: continue
        try:
            pred[te] = MK["logitE"](G[trm]).fit(E[trm], yn[trm]).predict_proba(E[te])[:, 1]; nfold += 1
        except ValueError:
            continue
    ns, nn = np.zeros(len(rounds), int), np.zeros(len(rounds), int)
    for k, b in enumerate(rounds):
        mm = (T.Round.values == b) & nxt & ~np.isnan(pred)
        ns[k] = len(np.unique(G[mm])); nn[k] = int(mm.sum())
        if len(np.unique(yn[mm])) == 2: row[k] = roc_auc_score(yn[mm], pred[mm])
    return row, ns, nn, nfold
CTo = Parallel(n_jobs=13)(delayed(ct_row)(a) for a in rounds)
CT = np.array([o[0] for o in CTo])
pd.DataFrame(CT, index=rounds, columns=rounds).to_csv("crosstemporal_auc.csv")
pd.DataFrame(np.array([o[1] for o in CTo]), index=rounds, columns=rounds).to_csv("crosstemporal_nsessions.csv")
pd.DataFrame(np.array([o[2] for o in CTo]), index=rounds, columns=rounds).to_csv("crosstemporal_nstates.csv")
geo["crosstemporal_diag_mean"] = float(np.nanmean(np.diag(CT)))
geo["crosstemporal_offdiag_mean"] = float(np.nanmean(CT[~np.eye(len(rounds), dtype=bool)]))
geo["crosstemporal_valid_training_folds_by_round"] = {int(a): int(o[3]) for a, o in zip(rounds, CTo)}
geo["crosstemporal_min_sessions_per_cell"] = int(np.array([o[1] for o in CTo]).min())
rsa = []
for (g, r), ix in T.groupby(["Group", "Round"]).indices.items():
    De = pdist(E[ix]); s_ = int(T.s_round.values[ix][0])
    models = {"choice": pdist(T.c_obs.values[ix][:, None], "cityblock"),
              "capital": pdist(T.K_obs.values[ix][:, None], "cityblock"),
              "degree": pdist(T.deg_obs.values[ix][:, None], "cityblock"),
              "nC": pdist(T.nC_obs.values[ix][:, None], "cityblock"),
              "no_tie": 1 - P[g]["A"][s_][panel.IU]}
    rsa.append({"Group": g, "Round": r, **{k: spearmanr(De, v).correlation for k, v in models.items()}})
rsa = pd.DataFrame(rsa); rsa.to_csv("rsa_by_state.csv", index=False)
geo["rsa_mean"] = rsa.drop(columns=["Group", "Round"]).mean().round(4).to_dict()
res["geometry"] = geo
log("geometry", {k: (v["participation_ratio"] if isinstance(v, dict) and "participation_ratio" in v else None) for k, v in geo.items()})

# ---------------------------------------------------------------- G. are the two codes a unit permutation of one another?
Tq = T0.copy()
Tq["Kq"] = pd.qcut(Tq.K_obs, 6, labels=False); Tq["dq"] = pd.cut(Tq.deg_obs, [-1, 5, 10, 13, 15], labels=False)
Tq["fq"] = pd.cut(Tq.fracC_obs.fillna(0), [-.1, .5, .8, .95, 1.01], labels=False)
cellkey = (Tq.c_obs.astype(int).astype(str) + "_" + Tq.Kq.astype(str) + "_" + Tq.dq.astype(str) + "_" + Tq.fq.astype(str)).values
def matched_corr(EA, mA, EB, mB):
    cells = [k for k in np.unique(cellkey) if (cellkey[mA] == k).sum() >= 5 and (cellkey[mB] == k).sum() >= 5]
    SA = np.array([EA[mA & (cellkey == k)].mean(0) for k in cells]); SB = np.array([EB[mB & (cellkey == k)].mean(0) for k in cells])
    za = (SA - SA.mean(0)) / (SA.std(0) + 1e-9); zb = (SB - SB.mean(0)) / (SB.std(0) + 1e-9)
    Cm = za.T @ zb / len(cells); ri, ci = linear_sum_assignment(-np.abs(Cm))
    okA = SA.std(0) > 1e-3; okB = SB.std(0) > 1e-3; keep = okA[ri] & okB[ci]
    mc = np.abs(Cm[ri, ci])[keep]
    return dict(n_cells=len(cells), median=float(np.median(mc)), q25=float(np.quantile(mc, .25)),
                q75=float(np.quantile(mc, .75)), frac_gt_0_9=float((mc > 0.9).mean()), n_units=int(keep.sum()))
mAg = np.isin(G, gA); mBg = np.isin(G, gB)
ident = {"codeA_vs_codeB": matched_corr(E, mAg, E, mBg),
         "codeA_vs_random_net_on_B_sessions": matched_corr(E, mAg, RND[0], mBg),
         "codeB_vs_random_net_on_A_sessions": matched_corr(E, mBg, RND[0], mAg)}
h1 = np.isin(G, gA[0::2]); h2 = np.isin(G, gA[1::2])
ident["codeA_split_half"] = matched_corr(E, h1, E, h2)
ident["random_net_seed0_vs_seed1"] = matched_corr(RND[0], mAg, RND[1], mBg)
res["code_identity"] = ident
log("code identity", ident)

# ---------------------------------------------------------------- H. simple baselines for the surrogate's reconstruction fidelity
log("H surrogate baselines")
def r2_pooled(Y, Yh):
    sse = ((Y - Yh) ** 2).sum(0); sst = ((Y - Y.mean(0)) ** 2).sum(0); ok = sst > 1e-6
    return float(1 - sse[ok].sum() / sst[ok].sum()), float(np.median(1 - sse[ok] / sst[ok])), int(ok.sum())
NODE_FEATS = ["c_obs", "K_obs", "deg_obs", "nC_obs", "nD_obs", "fracC_obs", "nbrK_obs", "Krank_obs", "isolated_obs",
              "grp_c_obs", "grp_K_obs", "grp_conn_obs"]
r13 = T.Round.values <= 13
sb = {}
for code, gg in ((0, gA), (1, gB)):
    m = (CL == code) & r13
    Y = E[m]; gm = G[m]
    o = {"n_units_within_code_sd_lt_0.01": int((E[CL == code].std(0) < 0.01).sum()),
         "total_variance": float(E[CL == code].var(0).sum())}
    for name, X in [("ridge_node_features", T[NODE_FEATS].values[m]),
                    ("ridge_node_features_x_choice", np.c_[T[NODE_FEATS].values[m], T[NODE_FEATS].values[m] * T.c_obs.values[m][:, None]]),
                    ("ridge_on_untrained_network", RND[rmed][m])]:
        Yh = np.zeros_like(Y)
        for s_ in gg:
            te = gm == s_; tr = ~te
            mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 5, 17))).fit(X[tr], Y[tr])
            Yh[te] = mdl.predict(X[te])
        a_, b_, n_ = r2_pooled(Y, Yh); o[name] = dict(heldout_R2=a_, heldout_R2_median_dim=b_, n_dims=n_)
    sb[int(code)] = o
res["surrogate_baselines"] = sb
log("surrogate baselines", sb)
json.dump(res, open("results_analysis.json", "w"), indent=1, default=float)
log("DONE")
