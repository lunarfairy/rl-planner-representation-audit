"""Two-step GraphNet with the architecture reported in McKee et al. (2023), SI Section E1 / Table 4.

Layer 1:  e1_sr = tanh(W_e1 [e_sr, v_s, v_r, u])
          v1_r  = tanh(W_v1 [sum_s e1_sr, v_r, u])
          u1    = tanh(W_u1 [sum_sr e1_sr, sum_r v1_r, u])
Layer 2:  V'_r  = tanh(W_v2 [v1_r, u1])            (no edge input, as stated in SI E1)
          E'_sr = W_e2 [e1_sr, v1_s, v1_r, u1]      (2 policy logits per directed edge)
Initialisation: truncated normal, sigma = 1/sqrt(fan_in), truncated at 2 sigma; zero bias.
"""
import numpy as np, torch, torch.nn as nn
from panel import N

H = 128


def _lin(i, o):
    l = nn.Linear(i, o)
    with torch.no_grad():
        nn.init.trunc_normal_(l.weight, 0.0, 1.0 / np.sqrt(i), -2.0 / np.sqrt(i), 2.0 / np.sqrt(i))
        l.bias.zero_()
    return l


class GraphNet(nn.Module):
    def __init__(self, dn, de, du, policy=False):
        super().__init__()
        self.e1 = _lin(de + 2 * dn + du, H)
        self.v1 = _lin(H + dn + du, H)
        self.u1 = _lin(H + H + du, H)
        self.v2 = _lin(H + H, H)
        self.policy = policy
        if policy:
            self.e2 = _lin(H + 2 * H + H, 2)

    def forward(self, V, E, U, M):
        # V (B,N,dn)  E (B,N,N,de) indexed [s,r]  U (B,du)  M (B,N,N) message mask [s,r]
        B = V.shape[0]
        vs = V[:, :, None, :].expand(B, N, N, V.shape[-1])
        vr = V[:, None, :, :].expand(B, N, N, V.shape[-1])
        uu = U[:, None, None, :].expand(B, N, N, U.shape[-1])
        e1 = torch.tanh(self.e1(torch.cat([E, vs, vr, uu], -1))) * M[..., None]
        agg = e1.sum(1)                                     # (B,N,H) receiver-indexed
        v1 = torch.tanh(self.v1(torch.cat([agg, V, U[:, None, :].expand(B, N, U.shape[-1])], -1)))
        u1 = torch.tanh(self.u1(torch.cat([e1.sum((1, 2)), v1.sum(1), U], -1)))
        v2 = torch.tanh(self.v2(torch.cat([v1, u1[:, None, :].expand(B, N, H)], -1)))
        if not self.policy:
            return v2, None
        v1s = v1[:, :, None, :].expand(B, N, N, H); v1r = v1[:, None, :, :].expand(B, N, N, H)
        z = self.e2(torch.cat([e1, v1s, v1r, u1[:, None, None, :].expand(B, N, N, H)], -1))
        d = z[..., 1] - z[..., 0]
        tog = 0.5 * (d + d.transpose(1, 2))                  # symmetric toggle logit per pair
        return v2, tog


def build_inputs(P, groups, spec="cur", zstats=None, rounds=range(1, 15)):
    """Observation tensors for the representation stored at Round r.
    spec: 'prev'       c_{r-1}, K_{r-1}, A_{r-1}
          'cur'        c_r, K_r, A_r               (state after round r)
          'cur_postA'  c_r, K_r, A_{r+1}           (ties after the planner's round-r recommendations)
          'cur_clock'  'cur' + explicit round in the global input
          'cur_noK'    'cur' without capital
          'cur_sparse' 'cur' with messages restricted to active ties
    """
    Vs, Es, Us, Ms, Ys, Rs, keys = [], [], [], [], [], [], []
    for g in groups:
        S = P[g]
        for r in rounds:
            if spec == "prev":
                c, K, A, R = S["C"][r - 1], S["K"][r - 1], S["A"][r - 1], S["REC"][r - 1]
            else:
                c, K, A, R = S["C"][r], S["K"][r], S["A"][r], S["REC"][r]
                if spec == "cur_postA":
                    A = S["A"][r + 1]
            node = [c] if spec == "cur_noK" else [c, K]
            Vs.append(np.stack(node, -1)); Es.append(A[..., None])
            Us.append([1.0, r / 14.0] if spec == "cur_clock" else [1.0])
            M = A.copy() if spec == "cur_sparse" else (np.ones((N, N)) - np.eye(N))
            Ms.append(M); Ys.append(S["E"][r]); Rs.append((R != 0).astype(float))
            keys.append((g, r))
    V = np.array(Vs, float); E = np.array(Es, float); U = np.array(Us, float); Vraw = V.copy()
    if zstats is None:
        zstats = (V.reshape(-1, V.shape[-1]).mean(0), V.reshape(-1, V.shape[-1]).std(0) + 1e-8)
    V = (V - zstats[0]) / zstats[1]
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return dict(V=t(V), E=t(E), U=t(U), M=t(np.array(Ms)), Y=t(np.array(Ys)), R=t(np.array(Rs)),
                keys=keys, zstats=zstats, Vraw=Vraw)


def standardise(X, idx):
    """Re-standardise node inputs with statistics of the rows idx only (training sessions)."""
    Vr = X["Vraw"]; zs = (Vr[idx].reshape(-1, Vr.shape[-1]).mean(0), Vr[idx].reshape(-1, Vr.shape[-1]).std(0) + 1e-8)
    Y = dict(X); Y["V"] = torch.tensor((Vr - zs[0]) / zs[1], dtype=torch.float32); Y["zstats"] = zs
    return Y


def random_embeddings(P, groups, spec="cur", seeds=(0, 1, 2, 3, 4), zstats=None):
    """Untrained GraphNet (same architecture and initialisation) applied to the same observations.
    zstats: optional input standardisation (e.g. from training sessions only)."""
    X = build_inputs(P, groups, spec, zstats=zstats)
    outs = []
    for s in seeds:
        torch.manual_seed(s)
        net = GraphNet(X["V"].shape[-1], 1, 1)
        with torch.no_grad():
            v2, _ = net(X["V"], X["E"], X["U"], X["M"])
        outs.append(v2.numpy())
    return X["keys"], outs
