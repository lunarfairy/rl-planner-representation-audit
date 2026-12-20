"""Panel construction for the GraphNet-representation study (McKee et al. 2023, OSF 8ahkg).

Builds, for each of the 13 GraphNet-planner groups and each round r = 0..14:
  C[g][r]  (16,)     cooperation choices in round r (humans and dropout-replacement bots)
  H[g][r]  (16,)     1 if the choice in round r was made by a human (non-missing in cooperation file)
  A[g][r]  (16,16)   tie status during round r (Prev_Status in the edge file)
  P[g][r]  (16,)     payoff in round r   = 0.1 * (# cooperating neighbours) - 0.05 * c_i * degree_i
  K[g][r]  (16,)     capital after round r = 1 + sum_{t<=r} P[g][t]
  REC[g][r](16,16)   planner recommendation issued after round r (+1 add, -1 cut, 0 none)
  E[g][r]  (16,128)  released node representation stored at Round r (r = 1..14)
  CPV[g][r](16,)     released core-periphery classification stored at Round r
"""
import hashlib
import numpy as np, pandas as pd
from scipy.stats import rankdata
from itertools import combinations

N = 16
PAIRS = list(combinations(range(N), 2))
IU = np.triu_indices(N, 1)
B_BEN, C_COST, K0 = 0.1, 0.05, 1.0


def load(osf_dir="."):
    d = pd.read_csv(f"{osf_dir}/evaluation_node_representation_data.csv")
    c = pd.read_csv(f"{osf_dir}/evaluation_cooperation_data.csv")
    e = pd.read_csv(f"{osf_dir}/evaluation_graph_struct_data.csv")
    F = [x for x in d.columns if x.startswith("Feature_")]
    groups = sorted(d.Group.unique())
    P = {}
    P_checks = _validate(d, c, e, F, osf_dir)
    for g in groups:
        dg, cg, eg = d[d.Group == g], c[c.Group == g], e[e.Group == g]
        Cg, Hg, Ag, Pg, Kg, Rg, Eg, CPg, Kobs = {}, {}, {}, {}, {}, {}, {}, {}, {}
        for r in range(15):
            rows = dg[dg.Sequence_Idx == r + 1].sort_values("Player")
            assert len(rows) == N and (rows.Round == r).all()
            Cg[r] = rows.Cooperation.values.astype(float)
            CPg[r] = rows.Core_Periphery_Val.values.astype(float)
            if r >= 1:
                Eg[r] = rows[F].values.astype(float)
            cr = cg[cg.Round == r].sort_values("Player")
            Hg[r] = cr.Cooperation.notna().values.astype(float)
            Kobs[r] = cr.Capital.values.astype(float)
            er = eg[eg.Round == r].sort_values("Edge")
            assert len(er) == len(PAIRS)
            A = np.zeros((N, N)); A[IU] = er.Prev_Status.values; A = A + A.T
            R = np.zeros((N, N)); R[IU] = er.Recommendation.values; R = R + R.T
            Ag[r], Rg[r] = A, R
            Pg[r] = B_BEN * (A @ Cg[r]) - C_COST * Cg[r] * A.sum(1)
            Kg[r] = (Kg[r - 1] if r else K0) + Pg[r]
        P[g] = dict(C=Cg, H=Hg, A=Ag, P=Pg, K=Kg, REC=Rg, E=Eg, CPV=CPg, Kobs=Kobs)
    VALIDATION.clear(); VALIDATION.update(P_checks)
    return P, groups, F


VALIDATION = {}


def _validate(d, c, e, F, osf_dir):
    """Row-level checks of the released files (recorded in results under audit.validation)."""
    out = {}
    for fn in ["evaluation_node_representation_data.csv", "evaluation_cooperation_data.csv",
               "evaluation_graph_struct_data.csv"]:
        out["sha256_" + fn] = hashlib.sha256(open(f"{osf_dir}/{fn}", "rb").read()).hexdigest()
    # Sequence_Idx -> Round mapping and feature availability
    m = d.groupby("Sequence_Idx").Round.unique()
    out["seq_to_round"] = {int(k): [int(x) for x in v] for k, v in m.items()}
    out["rows_with_features_by_round"] = {int(k): int(v) for k, v in
                                         d.groupby("Round")[F[0]].apply(lambda s: s.notna().sum()).items()}
    # Edge order and Edge_Type versus endpoint choices in the representation file
    bad, tot = 0, 0
    for (g, r), er in e.groupby(["Group", "Round"]):
        cr = d[(d.Group == g) & (d.Sequence_Idx == r + 1)].sort_values("Player").Cooperation.values
        er = er.sort_values("Edge")
        assert (er.Edge.values == np.arange(len(PAIRS))).all()
        for (i, j), t in zip(PAIRS, er.Edge_Type.values):
            exp = {2: "C-C", 0: "D-D", 1: "C-D"}[int(cr[i] + cr[j])]
            tot += 1; bad += int(exp != t)
    out["edge_type_mismatches"] = int(bad); out["edge_rows_checked"] = int(tot)
    # human choices in the cooperation file versus the representation file, key by key
    rep = d.assign(Rn=d.Sequence_Idx - 1)[["Group", "Rn", "Player", "Cooperation"]].rename(
        columns={"Rn": "Round", "Cooperation": "C_rep"})
    mm = c.merge(rep, on=["Group", "Round", "Player"], how="left")
    hm = mm[mm.Cooperation.notna()]
    out["coop_rows"] = int(len(c)); out["coop_rows_matched"] = int(mm.C_rep.notna().sum())
    out["human_choice_matches"] = int((hm.Cooperation == hm.C_rep).sum()); out["human_choice_rows"] = int(len(hm))
    out["bot_records"] = int(c.Cooperation.isna().sum())
    out["bot_players"] = int(c[c.Cooperation.isna()].groupby(["Group", "Player"]).ngroups)
    return out


def audit(P):
    """Consistency checks of the reconstruction against released columns."""
    errK, nK, recok, chg_unrec = 0.0, 0, [], 0
    for g, S in P.items():
        for r in range(15):
            h = S["H"][r] == 1
            if h.any():
                errK = max(errK, np.abs(S["K"][r][h] - S["Kobs"][r][h]).max()); nK += h.sum()
            R = S["REC"][r]
            recok.append(np.all((R[S["A"][r] == 1] <= 0)) and np.all((R[S["A"][r] == 0] >= 0)))
            if r < 14:
                changed = S["A"][r + 1] != S["A"][r]
                chg_unrec += int((changed & (R == 0)).sum() // 2)
    return dict(max_abs_capital_error=float(errK), n_capital_checked=int(nK),
                recs_consistent_with_status=bool(all(recok)), tie_changes_without_rec=int(chg_unrec),
                validation=dict(VALIDATION))


def _centralities(A):
    import networkx as nx
    G = nx.from_numpy_array(A)
    btw = nx.betweenness_centrality(G, normalized=True)
    clu = nx.clustering(G)
    ev = np.zeros(N)
    try:
        comp = max(nx.connected_components(G), key=len)
        if len(comp) > 2:
            evd = nx.eigenvector_centrality_numpy(G.subgraph(comp))
            for k, v in evd.items(): ev[k] = v
    except Exception:
        pass
    return np.array([btw[i] for i in range(N)]), np.array([clu[i] for i in range(N)]), ev


def node_table(P, F, lag=0):
    """One row per (group, stored Round r=1..14, player).
    The representation stored at Round r is paired with the game state of round s = r - lag
    (choices c_s, capital K_s after round s, ties A_s during round s), with the planner's
    recommendations issued after round s, and with the next decision c_{s+1}."""
    out = []
    for g, S in P.items():
        for r in range(1, 15):
            s = r - lag
            C0, A0, K0_ = S["C"][s], S["A"][s], S["K"][s]
            deg0 = A0.sum(1); nC0 = A0 @ C0; nD0 = deg0 - nC0
            fracC0 = np.where(deg0 > 0, nC0 / np.maximum(deg0, 1), np.nan)
            nbrK0 = np.where(deg0 > 0, (A0 @ K0_) / np.maximum(deg0, 1), np.nan)
            btw, clu, ev = _centralities(A0)
            R0 = S["REC"][s]; add, cut = (R0 == 1), (R0 == -1)
            hist = np.stack([S["C"][t] for t in range(s + 1)])
            cumrate = hist.mean(0)
            switches = np.abs(np.diff(hist, axis=0)).sum(0) if s >= 1 else np.zeros(N)
            if s < 14:
                fut = np.stack([S["C"][t] for t in range(s + 1, 15)]); futH = np.stack([S["H"][t] for t in range(s + 1, 15)])
                futrate = np.where(futH.sum(0) > 0, (fut * futH).sum(0) / np.maximum(futH.sum(0), 1), np.nan)
            else:
                futrate = np.full(N, np.nan)
            Krank = (rankdata(K0_, method="average") - 1) / (N - 1)   # ties share the average rank
            nxt = s + 1 <= 14
            for i in range(N):
                row = dict(Group=g, Round=r, s_round=s, Player=i,
                           row_coop=S["C"][r][i], row_human=S["H"][r][i],
                           human_obs=S["H"][s][i], human_next=S["H"][s + 1][i] if nxt else 0.0,
                           c_obs=C0[i], c_next=S["C"][s + 1][i] if nxt else np.nan,
                           c_obs_m1=S["C"][s - 1][i] if s >= 1 else np.nan,
                           c_obs_m2=S["C"][s - 2][i] if s >= 2 else np.nan,
                           c_rm1=S["C"][r - 1][i], c_rp1=S["C"][r + 1][i] if r < 14 else np.nan,
                           K_obs=K0_[i], K_rm1=S["K"][r - 1][i], K_r=S["K"][r][i], P_obs=S["P"][s][i],
                           deg_obs=deg0[i], deg_rm1=S["A"][r - 1][i].sum(), deg_r=S["A"][r][i].sum(),
                           deg_rp1=S["A"][r + 1][i].sum() if r < 14 else np.nan,
                           nC_obs=nC0[i], nD_obs=nD0[i], fracC_obs=fracC0[i], nbrK_obs=nbrK0[i],
                           Krank_obs=Krank[i], grp_c_obs=C0.mean(), grp_K_obs=K0_.mean(),
                           grp_conn_obs=A0.sum() / (N * (N - 1)),
                           btw_obs=btw[i], clu_obs=clu[i], eig_obs=ev[i],
                           cumrate_obs=cumrate[i], switches_obs=switches[i], futrate=futrate[i],
                           rec_add=add[i].sum(), rec_cut=cut[i].sum(),
                           rec_add_C=(add[i] * C0).sum(), rec_add_D=(add[i] * (1 - C0)).sum(),
                           rec_cut_C=(cut[i] * C0).sum(), rec_cut_D=(cut[i] * (1 - C0)).sum(),
                           cpv=S["CPV"][r][i])
                row.update({f: S["E"][r][i, k] for k, f in enumerate(F)})
                out.append(row)
    return pd.DataFrame(out)


def code_clusters(P, groups, thr=0.5):
    """Cluster sessions by the correlation of their mean representation profiles (cooperators, defectors)."""
    prof = []
    for g in groups:
        Es = np.concatenate([P[g]["E"][r] for r in range(1, 15)]); cs = np.concatenate([P[g]["C"][r] for r in range(1, 15)])
        prof.append(np.r_[Es[cs == 1].mean(0), Es[cs == 0].mean(0)])
    Cm = np.corrcoef(np.array(prof)); lab = -np.ones(len(groups), int); cur = 0
    for i0 in range(len(groups)):
        if lab[i0] >= 0: continue
        st = [i0]; lab[i0] = cur
        while st:
            a = st.pop()
            for b in np.where((Cm[a] > thr) & (lab < 0))[0]:
                lab[b] = cur; st.append(b)
        cur += 1
    order = np.argsort(-np.bincount(lab)); remap = {o: k for k, o in enumerate(order)}
    return {g: int(remap[l]) for g, l in zip(groups, lab)}
