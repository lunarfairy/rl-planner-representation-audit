"""Unified summaries of the surrogate's capital sweep and counterfactuals.
Every point estimate and its interval refer to the same estimand:
  capital sweep   - mean over observed states (session x round) of the state-level probability, interval from
                    2,000 session-bootstrap resamples of that same state-weighted mean;
  counterfactuals - mean over node-states of the node-state-level change (records with several eligible partners
                    are first averaged within the node-state), interval from session-bootstrap resamples of that mean.
Session-equal means are reported alongside for comparison. Also computes the support diagnostics of the sweep.
Usage: python3 summaries.py   (after surrogate.py final; needs the OSF files for the support diagnostics)
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
import panel

NBOOT = 200 if "--quick" in sys.argv else 2000
rs = np.random.default_rng(0)


def boot_state_weighted(df, col, nboot=NBOOT):
    d = df.dropna(subset=[col]); ss = d.Group.unique(); by = {s: d[d.Group == s][col].values for s in ss}
    est = float(d[col].mean()); sess_eq = float(d.groupby("Group")[col].mean().mean()); bs = []
    for _ in range(nboot):
        pick = rs.choice(ss, len(ss), replace=True); bs.append(np.concatenate([by[s] for s in pick]).mean())
    return dict(est=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), session_equal=sess_eq,
                n_states=int(len(d)), n_sessions=int(len(ss)))


out = {}
sw = pd.read_csv("capital_sweep.csv")
cols = ["p_add_CD", "p_cut_CD", "p_add_CC", "p_cut_DD", "round_dec", "next_logit_D"]
swe = sw[sw.seed == -1]
summ = []
for (model, code, delta), d in swe.groupby(["model", "code", "delta"]):
    row = dict(model=model, code=int(code), delta=int(delta), frac_clipped=float(d.frac_clipped.mean()))
    for c in cols:
        b = boot_state_weighted(d, c)
        row.update({c: b["est"], c + "_lo": b["lo"], c + "_hi": b["hi"], c + "_session_equal": b["session_equal"],
                    c + "_n_states": b["n_states"]})
        ps = sw[(sw.seed >= 0) & (sw.model == model) & (sw.code == code) & (sw.delta == delta)].groupby("seed")[c].mean()
        row[c + "_seed_min"], row[c + "_seed_max"] = float(ps.min()), float(ps.max())
    summ.append(row)
summ = pd.DataFrame(summ); summ.to_csv("capital_sweep_summary.csv", index=False)
out["capital_sweep"] = summ.to_dict(orient="records")

cf = pd.read_csv("counterfactuals.csv.gz")
cf = cf[cf.human_next == 1]
ns = cf.groupby(["code", "kind", "c_obs", "Group", "Round", "node"])[["d_logit", "d_norm", "d_proj", "d_round"]].mean().reset_index()
# scale for full-vector changes: distance between the mean cooperator and mean defector vector of the same state
P, groups, F = panel.load(".")
CLG = panel.code_clusters(P, groups)
cdist = []
for g in groups:
    for r in range(1, 15):
        c = P[g]["C"][r]; Ev = P[g]["E"][r]
        if 0 < c.sum() < 16:
            cdist.append(dict(code=CLG[g], dist=float(np.linalg.norm(Ev[c == 1].mean(0) - Ev[c == 0].mean(0)))))
cdist = pd.DataFrame(cdist).groupby("code").dist.median().to_dict()
out["cd_centroid_distance_median"] = {int(k): float(v) for k, v in cdist.items()}
rows = []
for (code, kind, cobs), d in ns.groupby(["code", "kind", "c_obs"]):
    row = dict(code=int(code), kind=kind, c_obs=int(cobs), n_node_states=int(len(d)),
               n_records=int(((cf.code == code) & (cf.kind == kind) & (cf.c_obs == cobs)).sum()),
               d_logit_record_weighted=float(cf[(cf.code == code) & (cf.kind == kind) & (cf.c_obs == cobs)].d_logit.mean()))
    for c in ["d_logit", "d_norm", "d_proj", "d_round"]:
        b = boot_state_weighted(d, c)
        row.update({c: b["est"], c + "_lo": b["lo"], c + "_hi": b["hi"], c + "_session_equal": b["session_equal"]})
    row["d_norm_rel_cd_distance"] = row["d_norm"] / cdist[code]
    row["frac_change_on_readout"] = float((d.d_proj / d.d_norm.replace(0, np.nan)).mean())
    rows.append(row)
cfs = pd.DataFrame(rows); cfs.to_csv("counterfactual_summary.csv", index=False)
out["counterfactuals"] = cfs.to_dict(orient="records")

# support diagnostics: are capital-shifted node states inside the observed distribution of the same code?
obs = []
for g in groups:
    for r in range(1, 15):
        c, K, A = P[g]["C"][r], P[g]["K"][r], P[g]["A"][r]
        obs.append(pd.DataFrame(dict(Group=g, code=CLG[g], Round=r, c=c, K=K, deg=A.sum(1), nC=A @ c, grpK=K.mean())))
obs = pd.concat(obs, ignore_index=True)
feats = ["c", "K", "deg", "nC", "grpK"]
mu, sd = obs[feats].mean(), obs[feats].std()
sup = []
for code in (0, 1):
    O = obs[obs.code == code]
    thr = []
    for g in O.Group.unique():
        nn = NearestNeighbors(n_neighbors=1).fit(((O[O.Group != g][feats] - mu) / sd).values)
        thr.append(nn.kneighbors(((O[O.Group == g][feats] - mu) / sd).values)[0][:, 0])
    thr = np.concatenate(thr); q95 = float(np.percentile(thr, 95))
    for delta in [-2, -1, 0, 1, 2, 3, 4, 6]:
        Sx = O.copy(); Sx["K"] = np.maximum(Sx.K + delta, 0.0); Sx["grpK"] = Sx.groupby(["Group", "Round"]).K.transform("mean")
        dists = []
        for g in O.Group.unique():
            nn = NearestNeighbors(n_neighbors=1).fit(((O[O.Group != g][feats] - mu) / sd).values)
            dists.append(nn.kneighbors(((Sx[Sx.Group == g][feats] - mu) / sd).values)[0][:, 0])
        dists = np.concatenate(dists)
        sup.append(dict(code=code, delta=delta, frac_outside_support=float((dists > q95).mean()), q95_observed=q95,
                        median_nn=float(np.median(dists))))
sup = pd.DataFrame(sup); sup.to_csv("sweep_support.csv", index=False)
out["support"] = sup.to_dict(orient="records")
json.dump(out, open("results_summaries.json", "w"), indent=1, default=float)
print("DONE")
