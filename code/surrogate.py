"""Activation-matched surrogate of the GraphNet planner and counterfactual probing.
Modes:
  python3 surrogate.py cv <spec> [policy] [wd] [--quick]  leave-one-session-out CV within each code
  python3 surrogate.py final [--quick]                     ensemble fit per code, probe transfer, counterfactuals
"""
import sys, json, time, glob
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import roc_auc_score
import panel, gn

QUICK = "--quick" in sys.argv
STEPS = 1500 if QUICK else 4000
SEEDS = 1 if QUICK else 2
FINAL_SEEDS = 2 if QUICK else 5
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
P, groups, F = panel.load(".")
CLG = panel.code_clusters(P, groups)
CODE = {0: [g for g in groups if CLG[g] == 0], 1: [g for g in groups if CLG[g] == 1]}
TRIU = torch.triu(torch.ones(16, 16), 1).bool()
CVR = range(1, 14)          # rounds 1-13: the largest set on which every specification (incl. cur_postA) is defined


def to(X, idx):
    return {k: X[k][idx].to(dev) for k in ["V", "E", "U", "M", "Y", "R"]}


def train(X, idx, policy, seed, steps=None, lam=0.1, wd=0.0):
    steps = steps or STEPS
    torch.manual_seed(seed)
    net = gn.GraphNet(X["V"].shape[-1], 1, X["U"].shape[-1], policy).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    b = to(X, idx)
    for s in range(steps):
        v2, tog = net(b["V"], b["E"], b["U"], b["M"])
        loss = ((v2 - b["Y"]) ** 2).mean()
        if policy:
            loss = loss + lam * torch.nn.functional.binary_cross_entropy_with_logits(tog[:, TRIU], b["R"][:, TRIU])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net, float(loss)


@torch.no_grad()
def predict(net, X, idx):
    b = to(X, idx); v2, tog = net(b["V"], b["E"], b["U"], b["M"])
    return v2.cpu().numpy(), (None if tog is None else torch.sigmoid(tog).cpu().numpy())


def r2_pooled(Y, Yh):
    Y = Y.reshape(-1, Y.shape[-1]); Yh = Yh.reshape(-1, Yh.shape[-1])
    sse = ((Y - Yh) ** 2).sum(0); sst = ((Y - Y.mean(0)) ** 2).sum(0); ok = sst > 1e-6
    return float(1 - sse[ok].sum() / sst[ok].sum()), float(np.median(1 - sse[ok] / sst[ok]))


def edge_classes(X):
    """Per state and pair: 'CD'/'CC'/'DD' x 'add' (inactive) / 'cut' (active), from raw inputs."""
    c = X["Vraw"][..., 0]; A = X["E"].numpy()[..., 0]; s = c[:, :, None] + c[:, None, :]
    typ = np.where(s == 2, "CC", np.where(s == 0, "DD", "CD")); act = np.where(A == 1, "cut", "add")
    return np.char.add(np.char.add(act, "_"), typ)


def logo_cv(X, code, policy, wd=0.0):
    kg = np.array([k[0] for k in X["keys"]]); inC = np.isin(kg, CODE[code])
    Yhat = np.full(X["Y"].shape, np.nan, dtype=np.float32); Phat = np.full(X["R"].shape, np.nan, dtype=np.float32)
    tr_r2 = []
    for g in CODE[code]:
        te = np.where(kg == g)[0]; tr = np.where(inC & (kg != g))[0]
        Xf = gn.standardise(X, tr)          # input statistics from the training sessions only
        fits = [train(Xf, tr, policy, s, wd=wd) for s in range(SEEDS)]
        net = min(fits, key=lambda z: z[1])[0]
        yh, ph = predict(net, Xf, te); Yhat[te] = yh
        if policy: Phat[te] = ph
        tr_r2.append(r2_pooled(X["Y"].numpy()[tr], predict(net, Xf, tr)[0])[0])
        log(code, g, "heldout R2", round(r2_pooled(X["Y"].numpy()[te], yh)[0], 4), "train R2", round(tr_r2[-1], 4))
    idx = np.where(inC)[0]
    out = dict(heldout_R2=r2_pooled(X["Y"].numpy()[idx], Yhat[idx])[0],
               heldout_R2_median_dim=r2_pooled(X["Y"].numpy()[idx], Yhat[idx])[1],
               heldout_R2_by_session={int(g): r2_pooled(X["Y"].numpy()[kg == g], Yhat[kg == g])[0] for g in CODE[code]},
               train_R2_mean=float(np.mean(tr_r2)), n_sessions=len(CODE[code]))
    if policy:
        up = TRIU.numpy()
        yr = X["R"].numpy()[idx][:, up].ravel(); pr = Phat[idx][:, up].ravel()
        ec = edge_classes(X)[idx][:, up].ravel()
        out["heldout_rec_auc"] = float(roc_auc_score(yr, pr))
        out["heldout_rec_by_class"] = {k: dict(n=int((ec == k).sum()), observed_rate=float(yr[ec == k].mean()),
                                               mean_pred=float(pr[ec == k].mean()),
                                               auc=(float(roc_auc_score(yr[ec == k], pr[ec == k]))
                                                    if len(np.unique(yr[ec == k])) == 2 else None))
                                       for k in np.unique(ec)}
        # per-state rate of the two cooperator-defector decisions: predicted versus observed (calibration of the schedule)
        st = []
        for i in idx:
            e_ = edge_classes(X)[i][up]; y_ = X["R"].numpy()[i][up]; p_ = Phat[i][up]
            for k in ("add_CD", "cut_CD"):
                if (e_ == k).any():
                    st.append(dict(Group=int(X["keys"][i][0]), Round=int(X["keys"][i][1]), cls=k,
                                   obs=float(y_[e_ == k].mean()), pred=float(p_[e_ == k].mean())))
        st = pd.DataFrame(st)
        out["state_rate_corr"] = {k: float(np.corrcoef(d.obs, d.pred)[0, 1]) for k, d in st.groupby("cls")}
        out["state_rate_mae"] = {k: float(np.abs(d.obs - d.pred).mean()) for k, d in st.groupby("cls")}
        st.to_csv(f"sur_policy_state_rates_code{code}.csv", index=False)
    return out, Yhat


if sys.argv[1] == "cv":
    spec = sys.argv[2]; pol = "policy" in sys.argv; wd = 1e-3 if "wd" in sys.argv else 0.0
    tag = spec + ("+policy" if pol else "") + ("+wd" if wd else "")
    base = "cur" if spec == "cur14" else spec
    X = gn.build_inputs(P, groups, base, rounds=(range(1, 15) if spec == "cur14" else CVR))
    res = {"spec": tag, "rounds": "1-14" if spec == "cur14" else "1-13", "steps": STEPS, "restarts_per_fold": SEEDS}
    res["code0"], Yh0 = logo_cv(X, 0, pol, wd)
    np.save(f"sur_oof_{tag}_code0.npy", Yh0)
    if spec in ("cur", "prev", "cur14") and CODE[1]:
        res["code1"], Yh1 = logo_cv(X, 1, pol, wd)
        np.save(f"sur_oof_{tag}_code1.npy", Yh1)
        if not pol:
            # cross-code transfer: train on all code-0 sessions, test on code-1 sessions
            kg = np.array([k[0] for k in X["keys"]])
            tr = np.where(np.isin(kg, CODE[0]))[0]; te = np.where(np.isin(kg, CODE[1]))[0]
            Xf = gn.standardise(X, tr)
            net = min([train(Xf, tr, pol, s) for s in range(SEEDS)], key=lambda z: z[1])[0]
            res["transfer_code0_to_code1_R2"] = r2_pooled(X["Y"].numpy()[te], predict(net, Xf, te)[0])[0]
    json.dump(res, open(f"sur_cv_{tag}.json", "w"), indent=1)
    log("DONE", {k: (v if not isinstance(v, dict) else v.get("heldout_R2")) for k, v in res.items()})
    sys.exit(0)

# ======================================================================= final
cvres = {json.load(open(f))["spec"]: json.load(open(f)) for f in glob.glob("sur_cv_*.json")}
BEST = "cur" if cvres["cur"]["code0"]["heldout_R2"] >= cvres["prev"]["code0"]["heldout_R2"] else "prev"
LAG = 0 if BEST == "cur" else 1
res = {"cv": cvres, "best_alignment_spec": BEST, "codes": {int(k): [int(g) for g in v] for k, v in CODE.items()}}
log("best", BEST)
T = panel.node_table(P, F, lag=LAG)
Ea = T[F].values; G = T.Group.values
hn = (T.human_next.values == 1) & T.c_next.notna().values

# probe transfer: a next-choice probe trained on real representations of other same-code sessions,
# applied to the held-out session's real vs surrogate representations
Tc = T[T.Round.isin(list(CVR))].reset_index(drop=True)
Ec = Tc[F].values; Gc = Tc.Group.values; hc = (Tc.human_next.values == 1) & Tc.c_next.notna().values; yc = Tc.c_next.values
pt = {}
for code in (0, 1):
    fn = f"sur_oof_{BEST}_code{code}.npy"
    if not CODE[code] or not glob.glob(fn): continue
    Eo = np.load(fn).reshape(-1, 128)
    lt, ls = np.full(len(Tc), np.nan), np.full(len(Tc), np.nan)
    for g in CODE[code]:
        te = Gc == g; tr = np.isin(Gc, CODE[code]) & (Gc != g) & hc
        pr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 5), cv=3, max_iter=3000, scoring="neg_log_loss").fit(Ec[tr], yc[tr])
        lt[te] = pr.decision_function(Ec[te]); ls[te] = pr.decision_function(Eo[te])
    mm = np.isin(Gc, CODE[code]) & hc
    pt[code] = dict(auc_true_E=float(roc_auc_score(yc[mm], lt[mm])), auc_surrogate_E=float(roc_auc_score(yc[mm], ls[mm])),
                    corr_logits=float(np.corrcoef(lt[mm], ls[mm])[0, 1]))
res["probe_transfer"] = pt; log(pt)

Xb = gn.build_inputs(P, groups, BEST)
Xc = gn.build_inputs(P, groups, "cur_clock", zstats=Xb["zstats"])
kg = np.array([k[0] for k in Xb["keys"]]); zst = Xb["zstats"]
CLOCK_R = None   # when set to an int, the explicit-round surrogate receives this round


def make_batch(states):
    V = np.array([np.stack([c, K], -1) for c, K, A in states]); V = (V - zst[0]) / zst[1]
    Eb = np.array([A[..., None] for _, _, A in states])
    U = np.ones((len(states), 1)) if CLOCK_R is None else np.tile([1.0, CLOCK_R / 14.0], (len(states), 1))
    M = np.broadcast_to(np.ones((16, 16)) - np.eye(16), (len(states), 16, 16)).copy()
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    return f(V), f(Eb), f(U), f(M)


@torch.no_grad()
def run(nets, states, bs=1024):
    outE, outP = [], []
    for k in range(0, len(states), bs):
        V, Eb, U, M = make_batch(states[k:k + bs]); es, ps = [], []
        for n in nets:
            v2, tog = n(V, Eb, U, M); es.append(v2.cpu().numpy()); ps.append(torch.sigmoid(tog).cpu().numpy())
        outE.append(np.stack(es)); outP.append(np.stack(ps))
    return np.concatenate(outE, 1), np.concatenate(outP, 1)


res["final"] = {}
all_cf, all_sw = [], []
for code in (0, 1):
    if not CODE[code]: continue
    idx = np.where(np.isin(kg, CODE[code]))[0]
    nets = [train(Xb, idx, True, 100 + s)[0] for s in range(FINAL_SEEDS)]
    nets_clk = [train(Xc, idx, True, 200 + s)[0] for s in range(FINAL_SEEDS)]
    trR2 = [r2_pooled(Xb["Y"].numpy()[idx], predict(n, Xb, idx)[0])[0] for n in nets]
    trR2c = [r2_pooled(Xc["Y"].numpy()[idx], predict(n, Xc, idx)[0])[0] for n in nets_clk]
    mC = np.isin(G, CODE[code])
    probe = LogisticRegressionCV(Cs=np.logspace(-3, 1, 5), cv=3, max_iter=3000).fit(Ea[mC & hn], T.c_next.values[mC & hn])
    rdec = RidgeCV(alphas=np.logspace(-3, 5, 17)).fit(Ea[mC], T.s_round.values[mC].astype(float))
    PL = lambda Eb_: Eb_ @ probe.coef_[0] + probe.intercept_[0]
    RD = lambda Eb_: Eb_ @ rdec.coef_ + rdec.intercept_
    res["final"][code] = dict(train_R2=trR2, train_R2_clock=trR2c, rounds="1-14", steps=STEPS, seeds=FINAL_SEEDS)
    wdir = probe.coef_[0] / np.linalg.norm(probe.coef_[0])
    log("code", code, "final train R2", trR2)
    for g in CODE[code]:
        S = P[g]
        for r in range(1, 15):
            sr = r - LAG
            c, K, A = S["C"][sr].copy(), S["K"][sr].copy(), S["A"][sr].copy()
            hnext = S["H"][sr + 1] if sr < 14 else np.zeros(16)
            states, meta = [(c, K, A)], [("orig", -1, -1)]
            for i in range(16):
                cc = c.copy(); cc[i] = 1 - cc[i]; states.append((cc, K, A)); meta.append(("own_flip", i, -1))
                KK = K.copy(); KK[i] += 1.0; states.append((c, KK, A)); meta.append(("own_K_plus1", i, -1))
                for j in range(16):
                    if j == i: continue
                    if A[i, j] == 1 and c[j] == 1:
                        cc = c.copy(); cc[j] = 0; states.append((cc, K, A)); meta.append(("nbr_C_to_D", i, j))
                    if A[i, j] == 0 and c[j] == 1:
                        AA = A.copy(); AA[i, j] = AA[j, i] = 1; states.append((c, K, AA)); meta.append(("add_tie_to_C", i, j))
                    if A[i, j] == 1 and c[j] == 0:
                        AA = A.copy(); AA[i, j] = AA[j, i] = 0; states.append((c, K, AA)); meta.append(("cut_tie_to_D", i, j))
            states.append((c, K + 2.0, A)); meta.append(("all_K_plus2", -1, -1))
            Eo_, _ = run(nets, states)
            L = PL(Eo_); Rd = RD(Eo_); Lm, Rm = L.mean(0), Rd.mean(0)
            Em = Eo_.mean(0); dE = Em - Em[0:1]                         # (B, 16, 128) ensemble-mean vector change
            dnorm = np.linalg.norm(dE, axis=-1); dproj = np.abs(dE @ wdir)
            for b, (kind, i, j) in enumerate(meta):
                if kind == "orig": continue
                for n in (range(16) if i < 0 else [i]):
                    all_cf.append(dict(code=code, Group=g, Round=r, node=n, kind=kind, partner=j, c_obs=c[n],
                                       human_next=hnext[n], d_logit=Lm[b, n] - Lm[0, n], d_round=Rm[b, n] - Rm[0, n],
                                       ens_sd=float(np.std(L[:, b, n] - L[:, 0, n])), d_norm=float(dnorm[b, n]),
                                       d_proj=float(dproj[b, n])))
            # capital-shift sweep (uniform change of every participant's capital, floored at zero)
            deltas = [-2, -1, 0, 1, 2, 3, 4, 6]
            st2 = [(c, np.maximum(K + dlt, 0.0), A) for dlt in deltas]
            up = np.triu(np.ones((16, 16), bool), 1)
            cd = (c[:, None] != c[None, :]) & up; ccm = (c[:, None] * c[None, :] == 1) & up
            dd = ((1 - c)[:, None] * (1 - c)[None, :] == 1) & up
            for model, nn_, crr in (("main", nets, None), ("clock", nets_clk, r - LAG)):
                CLOCK_R = crr
                Eo2, Pp = run(nn_, st2)
                CLOCK_R = None
                for b, dlt in enumerate(deltas):
                    for sd_ in [-1] + list(range(len(nn_))):
                        pm = Pp[:, b].mean(0) if sd_ < 0 else Pp[sd_, b]
                        Eb_ = Eo2[:, b] if sd_ < 0 else Eo2[sd_:sd_ + 1, b]
                        sel = lambda m_: float(pm[m_].mean()) if m_.any() else np.nan
                        all_sw.append(dict(model=model, seed=sd_, code=code, Group=g, Round=r, delta=dlt,
                                           frac_clipped=float((K + dlt < 0).mean()),
                                           n_add_CD=int((cd & (A == 0)).sum()), n_cut_CD=int((cd & (A == 1)).sum()),
                                           p_add_CD=sel(cd & (A == 0)), p_cut_CD=sel(cd & (A == 1)),
                                           p_add_CC=sel(ccm & (A == 0)), p_cut_DD=sel(dd & (A == 1)),
                                           round_dec=float(RD(Eb_).mean()),
                                           next_logit_D=float(PL(Eb_).mean(0)[c == 0].mean()) if (c == 0).any() else np.nan))
        log("cf", code, g)
cf = pd.DataFrame(all_cf); cf.to_csv("counterfactuals.csv.gz", index=False)
agg = cf[cf.human_next == 1].groupby(["code", "kind", "c_obs"]).agg(
    d_logit=("d_logit", "mean"), d_logit_sd=("d_logit", "std"), d_round=("d_round", "mean"),
    ens_sd=("ens_sd", "mean"), d_norm=("d_norm", "mean"), d_proj=("d_proj", "mean"), n_records=("d_logit", "size"))
res["counterfactual_summary"] = {f"code{k[0]}|{k[1]}|c_obs={int(k[2])}": v for k, v in agg.to_dict(orient="index").items()}
sw = pd.DataFrame(all_sw); sw.to_csv("capital_sweep.csv", index=False)
res["capital_sweep_state_weighted"] = {f"{k[0]}|code{k[1]}|delta={k[2]}": v for k, v in
    sw[sw.seed == -1].groupby(["model", "code", "delta"])[["p_add_CD", "p_cut_CD", "p_add_CC", "p_cut_DD", "round_dec",
                                                            "next_logit_D", "frac_clipped"]].mean().round(5).to_dict(orient="index").items()}
json.dump(res, open("results_surrogate.json", "w"), indent=1, default=float)
log("DONE")
