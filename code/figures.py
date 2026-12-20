"""Manuscript figures (Figs 1-5, Extended Data Fig. 1).
Usage: python figures.py <derived_data_dir> <output_dir>
Reads results_analysis.json, results_surrogate.json, results_summaries.json and the derived CSV tables."""
import os, sys, json
DATA = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "../derived_data")   # absolute: robust to the chdir below
OUT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else ".")
DATAF = lambda name: os.path.join(DATA, name)
RA = json.load(open(DATAF("results_analysis.json"))); RS = json.load(open(DATAF("results_surrogate.json")))
RM = json.load(open(DATAF("results_summaries.json")))
os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch


def apply_figure_style(sizes=(8, 7, 6)):
    base, mid, small = sizes
    mpl.rcParams.update({"font.family": "sans-serif", "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
                         "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
                         "xtick.direction": "out", "ytick.direction": "out"})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=mpl.rcParams["font.size"] + 2,
            va="bottom", ha="left")


def align_row_letters(fig, specs, pad=0.015):
    """Place bold panel letters at a shared figure y aligned to the top of the tallest axes in specs."""
    fig.canvas.draw()
    top_y = max(ax.get_position().y1 for ax, _, _ in specs)
    for ax, letter, dx in specs:
        pos = ax.get_position()
        dy_ax = (top_y + pad - pos.y0) / pos.height
        ax.text(dx, dy_ax, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=mpl.rcParams["font.size"] + 2, va="bottom", ha="left")


PDF_META = {"Creator": "", "Producer": "", "Title": "", "Author": "", "CreationDate": None}


def save_fig(fig, stem):
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)


apply_figure_style()
C_E, C_RND, C_S, C_H, C_PRI = "#1b3a8a", "#c9a227", "#5f5f5f", "#8a6bb0", "#bdbdbd"
C_A, C_B = "#0f7b6c", "#b5582a"
W2 = 7.1
rs = np.random.default_rng(0)
code = {int(k): v for k, v in RA["codes"]["cluster_of_group"].items()}
pr_ = pd.read_csv(DATAF("pair_recs.csv"))

# ======================================================== Figure 1: temporal audit
fig = plt.figure(figsize=(W2, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.52, 0.80, 1.44], wspace=0.44)
ax = fig.add_subplot(gs[0]); ax.set_axis_off(); ax.set_xlim(-0.2, 12.6); ax.set_ylim(0, 6.6)
bw = 3.6
boxes = [(0.0, 4.0, "Round $r$\nchoices $c_r$"), (4.4, 4.0, "Planner\nreads\n$c_r, K_r, A_r$"),
         (8.8, 4.0, "Released\nvector\n'Round $r$'"), (4.4, 0.4, "Recommended\ntie changes"),
         (8.8, 0.4, "Round $r+1$\nchoices\n$c_{r+1}$")]
for (x0, y0, t) in boxes:
    ax.add_patch(FancyBboxPatch((x0, y0), bw, 2.0, boxstyle="round,pad=0.08", fc="#f2f2f2", ec="#777777", lw=0.7))
    ax.text(x0 + bw / 2, y0 + 1.0, t, ha="center", va="center", fontsize=4.6)
for (a, b) in [((3.72, 5.0), (4.28, 5.0)), ((8.12, 5.0), (8.68, 5.0)), ((6.2, 3.9), (6.2, 2.5)), ((8.12, 1.4), (8.68, 1.4))]:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color="#555555", lw=0.8))
ax.set_title("   Timing of the stored vector", loc="left"); panel_letter(ax, "a", dx=-0.08)

ax = fig.add_subplot(gs[1]); al = RA["alignment_E"]
labs = ["$c_{r-1}$", "$c_r$", "$c_{r+1}$"]; vals = [al["c_r_minus1"], al["c_r"], al["c_r_plus1"]]
ax.bar(range(3), vals, color=[C_PRI, C_E, C_PRI], width=0.6)
for i, v in enumerate(vals): ax.text(i, v + 0.008, f"{v:.3f}" if i == 1 else f"{v:.2f}", ha="center", fontsize=6)
ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_ylim(0.5, 1.06); ax.set_ylabel("Held-out AUC")
ax.set_title("Decodable choice", loc="left"); panel_letter(ax, "b")

ax = fig.add_subplot(gs[2]); dec = RA["decoding"]; Rr = dec["R_replication"]
items = [("Published\n(penalized)", Rr["published_spec"]["auc_in_sample"], "#9aa7c7"),
         ("Unpenalized", Rr["unpenalised_converged"]["auc_in_sample"], "#9aa7c7"),
         ("Held-out\n$c_r$", dec["row_target_logo_auc_E"], C_E),
         ("Held-out\n$c_{r+1}$", dec["next_choice"]["auc"]["E"]["est"], C_E)]
for i, (l, v, cc) in enumerate(items):
    ax.bar(i, v, color=cc, width=0.58)
    ax.text(i + (0.14 if i == 3 else 0), v + 0.008, f"{v:.3f}" if i == 2 else f"{v:.2f}", ha="left" if i == 3 else "center", fontsize=6)
nv = dec["next_choice"]["auc"]["E"]; ax.plot([3, 3], [nv["lo"], nv["hi"]], color="k", lw=0.8)
ax.axhline(Rr["prior_round_only_auc"], color="#555555", lw=0.75, ls="--", zorder=3)
ax.text(-0.42, Rr["prior_round_only_auc"] - 0.018, "prior-round choice", fontsize=5.2, ha="left", va="top", color="#444444",
        bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.7), zorder=4)
ax.axvline(1.5, color="#bbbbbb", lw=0.5)
ax.text(0.5, 1.035, "in-sample", ha="center", fontsize=5.5, color="#555555"); ax.text(2.5, 1.035, "held-out session", ha="center", fontsize=5.5, color="#555555")
ax.set_xticks(range(4)); ax.set_xticklabels([i[0] for i in items], fontsize=4.95); ax.set_ylim(0.5, 1.06)
ax.set_ylabel("AUC"); ax.set_title("Published analysis re-examined", loc="left"); panel_letter(ax, "c")
save_fig(fig, "fig1_temporal_audit")

# ======================================================== Figure 2: two representation codes
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.05), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.15], wspace=1.05))
pc = pd.read_csv(DATAF("group_profile_corr.csv"), index_col=0)
order = [g for g in sorted(code) if code[g] == 0] + [g for g in sorted(code) if code[g] == 1]
idx = [list(pc.index.astype(int)).index(g) for g in order]; M = pc.values[np.ix_(idx, idx)]
ax = axs[0]; ax.set_anchor("N"); im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(13)); ax.set_yticks(range(13)); ax.set_xticklabels(order, rotation=90, fontsize=5); ax.set_yticklabels(order, fontsize=5)
for i, g in enumerate(order):
    col = C_A if code[g] == 0 else C_B
    ax.get_xticklabels()[i].set_color(col); ax.get_yticklabels()[i].set_color(col)
ax.axhline(8.5, color="k", lw=0.6); ax.axvline(8.5, color="k", lw=0.6)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_ticks([-1, 0, 1]); cb.set_label("Profile $r$", fontsize=6)
ax.set_title("Sessions split into two codes", loc="left", pad=16); ax.set_xlabel("Session")
ax = axs[1]; ci_ = RA["code_identity"]
rows = [("Code A vs A\n(split halves)", "codeA_split_half", C_A), ("Two untrained\nnetworks", "random_net_seed0_vs_seed1", C_RND),
        ("Code A vs B", "codeA_vs_codeB", C_B), ("Code A vs\nuntrained", "codeA_vs_random_net_on_B_sessions", C_RND)]
for i, (l, k, cc) in enumerate(rows):
    v = ci_[k]; ax.plot([v["q25"], v["q75"]], [i, i], color=cc, lw=3, solid_capstyle="butt", alpha=0.6)
    ax.plot(v["median"], i, "o", color=cc, ms=5)
ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows], fontsize=6); ax.invert_yaxis(); ax.set_xlim(0.3, 1.0)
ax.set_xlabel("Best-matched unit $|r|$\n(median, IQR)"); ax.set_title("Units do not align", loc="left")
ax = axs[2]; pl = RA["clock"]["policy"]["add_CD"]["code_late"]
sr, sn = pl["session_rate"], pl["session_n"]
for k, cc in [(0, C_A), (1, C_B)]:
    gg = [g for g in sr if code[int(g)] == k]; v = np.array([sr[g] for g in gg]); n = np.array([sn[g] for g in gg])
    ax.scatter(k + rs.uniform(-0.12, 0.12, len(v)), v, s=4 + n / 6, color=cc, alpha=0.75, lw=0)
    ax.plot([k - 0.24, k + 0.24], [v.mean()] * 2, color=cc, lw=2)
    pooled = pl["pooled_A"] if k == 0 else pl["pooled_B"]
    ax.plot([k - 0.24, k + 0.24], [pooled] * 2, color=cc, lw=0.8, ls=":")
ax.set_xticks([0, 1])
ax.set_xticklabels([f"Code A\n({pl['n_A']:,} opp.)", f"Code B\n({pl['n_B']:,} opp.)"], fontsize=5.6)
ax.set_xlim(-0.7, 1.7)
ax.set_ylabel("P(recommend adding C–D tie)\nrounds 7–14"); ax.set_ylim(-0.03, 0.9)
adj = RA["clock"]["policy"]["add_CD_state_adjusted"]["residual_late"]
ax.text(0.6, 0.88, f"exact $P$ = {pl['perm_p']:.4f}\nstate-adj. $P$ = {adj['p']:.4f}", ha="center", va="top", fontsize=5.3)
ax.set_title("Codes differ in late additions", loc="left")
align_row_letters(fig, [(axs[0], "a", -0.32), (axs[1], "b", -0.58), (axs[2], "c", -0.42)])
save_fig(fig, "fig2_two_codes")

# ======================================================== Figure 3: activation-matched surrogate (reconstruction fidelity)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[1.55, 0.8, 1.15], wspace=0.75))
cv = RS["cv"]; sb = RA["surrogate_baselines"]
specs = [("cur", "State after round $r$ (ref.)"), ("cur+policy", "+ policy head"), ("cur_clock", "+ explicit round input"),
         ("cur_postA", "Post-recommendation ties"), ("cur_sparse", "Messages on active ties only"),
         ("prev", "State after round $r$−1"), ("cur_noK", "Without capital")]
ax = axs[0]; yl = []
for i, (k, l) in enumerate(specs):
    v = cv[k]["code0"]["heldout_R2"]; ax.barh(i, v, color=C_E if i == 0 else "#8d9dc4", height=0.6)
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=5.6); yl.append(l)
for j, (k, l) in enumerate([("ridge_node_features", "Ridge on 12 state features"), ("ridge_on_untrained_network", "Ridge on untrained network")]):
    i = len(specs) + j; v = sb["0"][k]["heldout_R2"]; ax.barh(i, v, color=C_S, height=0.6)
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=5.6); yl.append(l)
ax.set_yticks(range(len(yl))); ax.set_yticklabels(yl, fontsize=5.8); ax.invert_yaxis()
ax.set_xlim(0, 1.15); ax.set_xlabel("Held-out-session $R^2$ (code A)")
ax.set_title("Node-vector reconstruction", loc="left"); panel_letter(ax, "a", dx=-0.85)
ax = axs[1]
bs0 = cv["cur"]["code0"]["heldout_R2_by_session"]; bs1 = cv["cur"]["code1"]["heldout_R2_by_session"]
for k, (d_, cc) in enumerate([(bs0, C_A), (bs1, C_B)]):
    v = np.array(list(d_.values())); ax.scatter(k + rs.uniform(-0.1, 0.1, len(v)), v, s=12, color=cc, lw=0)
    ax.plot([k - 0.22, k + 0.22], [np.median(v)] * 2, color=cc, lw=2)
md = [cv["cur"][c]["heldout_R2_median_dim"] for c in ("code0", "code1")]
ax.set_xticks([0, 1]); ax.set_xticklabels(["Code A", "Code B"], fontsize=6)
ax.text(0.5, 0.858, f"median per-dim. $R^2$:\nA {md[0]:.2f}, B {md[1]:.2f}", ha="center", fontsize=5.3)
ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.85, 1.0); ax.set_ylabel("Held-out $R^2$ per session")
ax.set_title("Within-code transfer", loc="left"); panel_letter(ax, "b", dx=-0.7)
ax = axs[2]; pc_ = cv["cur+policy"]
cls = [("add_CD", "Add C–D"), ("cut_CD", "Cut C–D"), ("cut_CC", "Cut C–C"), ("add_CC", "Add C–C")]
w = 0.36
for j, (cc, off, key) in enumerate([(C_A, -w / 2, "code0"), (C_B, w / 2, "code1")]):
    for i, (k, l) in enumerate(cls):
        d = pc_[key]["heldout_rec_by_class"].get(k)
        if d is None or d["auc"] is None: continue
        ax.bar(i + off, d["auc"], width=w, color=cc)
ax.axhline(0.5, color="#999999", lw=0.6, ls=":")
ax.set_xticks(range(len(cls))); ax.set_xticklabels([c[1] for c in cls], fontsize=5.8, rotation=30, ha="right")
ax.set_ylim(0, 1.12); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("Held-out recommendation AUC\nwithin decision class")
ax.legend(handles=[Patch(color=C_A, label="Code A"), Patch(color=C_B, label="Code B")],
          fontsize=5.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01), columnspacing=1.0, handlelength=1.2)
ax.set_title("Policy head, held-out sessions", loc="left"); panel_letter(ax, "c", dx=-0.4)
save_fig(fig, "fig3_surrogate")

# ======================================================== Figure 4: forward-looking targets under matched training
NAMES = {"prior": "Own last choice", "E": "Released vectors", "E_mlp": "Released (MLP)", "RND_cm": "Untrained network",
         "S_cm": "Observed state", "H_cm": "State + history", "EH_cm": "Released + history"}
ORDER = ["prior", "E", "E_mlp", "RND_cm", "S_cm", "H_cm", "EH_cm"]
COLS = [C_PRI, C_E, C_E, C_RND, C_S, C_H, C_E]
POOLED = {"RND_cm": "RND", "S_cm": "S_obs_logit", "H_cm": "H_hist_logit", "E": "E_pooled", "EH_cm": "EH_pooled"}
fig = plt.figure(figsize=(6.9, 5.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=1.0, wspace=0.3)
for j, (key, ttl) in enumerate([("next_choice", "Next human choice"), ("conversion", "Which defectors convert")]):
    ax = fig.add_subplot(gs[0, j]); blk = RA["decoding"]["next_choice"] if key == "next_choice" else RA[key]; dd = blk["auc"]
    labs = [k for k in ORDER if not (key == "conversion" and k == "prior")]
    for i, k in enumerate(labs):
        cc = COLS[ORDER.index(k)]; v = dd[k]
        ax.plot([i, i], [v["lo"], v["hi"]], color=cc, lw=1.4); ax.plot(i, v["est"], "o", ms=5, color=cc)
        if k == "RND_cm":
            sd = blk["rnd_seed_auc"]["RND_cm"]; ax.plot([i - 0.18, i + 0.18], [min(sd)] * 2, color=cc, lw=0.6)
            ax.plot([i - 0.18, i + 0.18], [max(sd)] * 2, color=cc, lw=0.6)
        if k in POOLED:
            ax.plot(i + 0.25, dd[POOLED[k]]["est"], "o", ms=4, mfc="white", mec=cc, mew=0.8)
    if key == "conversion": ax.axhline(0.5, color="#999999", lw=0.7, ls=":")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels([NAMES[k] for k in labs], fontsize=6, rotation=35, ha="right")
    ax.set_ylim((0.2, 1.0) if key == "conversion" else (0.6, 1.0)); ax.set_xlim(-0.6, len(labs) - 0.4)
    ax.set_ylabel("Held-out AUC (95% CI)"); ax.set_title(f"{ttl} ($n$ = {blk['n']:,})", loc="left"); panel_letter(ax, "ab"[j])
    if j == 0:
        ax.plot([], [], "o", color="#555555", ms=4, label="same-code training"); ax.plot([], [], "o", ms=4, mfc="white", mec="#555555", label="all-session training")
        ax.legend(fontsize=5.5, loc="lower right")
ax = fig.add_subplot(gs[1, :])
at = pd.read_csv(DATAF("atlas.csv"))
show = [("c_obs", "Own choice†"), ("K_obs", "Own capital†"), ("Krank_obs", "Capital rank†"),
        ("nbrK_obs", "Neighbours' mean capital†"), ("deg_obs", "Degree†"), ("nC_obs", "Cooperating neighbours†"),
        ("fracC_obs", "Share cooperating neighbours†"), ("eig_obs", "Eigenvector centrality"), ("cpv", "Core membership"),
        ("grp_c_obs", "Group cooperation rate†"), ("s_round", "Round number"), ("c_obs_m1", "Choice one round earlier"),
        ("cumrate_obs", "Cumulative cooperation"), ("rec_add", "Additions recommended"), ("rec_cut", "Cuts recommended"),
        ("c_next", "Next choice"), ("futrate", "Future cooperation rate")]
at = at.set_index("concept").loc[[s[0] for s in show]]
cols_ = [("E_linear", "Released vectors"), ("RND_linear", "Untrained network"), ("S_linear_cm", "Observed state"),
         ("E_control", "Released, shuffled labels")]
Mv = at[[c[0] for c in cols_]].values.T.astype(float)
isb = (at["metric"] == "AUC").values
Mn = np.where(isb[None, :], (Mv - 0.5) / 0.5, Mv)            # chance-normalized: AUC -> 2*AUC-1, R^2 as is
im = ax.imshow(np.clip(Mn, 0, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(Mv.shape[0]):
    for j in range(Mv.shape[1]):
        v = Mv[i, j]
        if np.isnan(v): ax.text(j, i, "–", ha="center", va="center", fontsize=5.3, color="#555555"); continue
        v_disp = 0.0 if abs(v) < 0.005 else v
        ax.text(j, i, f"{v_disp:.2f}", ha="center", va="center", fontsize=5.3, color="white" if Mn[i, j] > 0.6 else "black")
ax.set_yticks(range(len(cols_))); ax.set_yticklabels([c[1] for c in cols_], fontsize=6.5)
ax.set_xticks(range(len(show))); ax.set_xticklabels([s[1] + (" (AUC)" if b else "") for s, b in zip(show, isb)], rotation=40, ha="right", fontsize=5.8)
cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
cb.set_label("Chance-normalized score\n(2·AUC − 1, or $R^2$; <0 shown as 0)", fontsize=5.8)
ax.set_title("Concept atlas: held-out linear decodability (same-code training)", loc="left"); panel_letter(ax, "c", dx=-0.12, dy=1.05)
save_fig(fig, "fig4_knowledge")

# ======================================================== Figure 5: surrogate sensitivity to capital
fig, axs = plt.subplots(2, 2, figsize=(W2 * 0.92, 5.15), gridspec_kw=dict(wspace=0.58, hspace=0.78))
ax = axs[0, 0]
for act, ls in [(0, "-"), (1, "--")]:
    for k, cc in [(0, C_A), (1, C_B)]:
        s_ = pr_[(pr_.type == "CD") & (pr_.active == act) & pr_.Group.map(code).eq(k)]
        m = s_.groupby("Round").toggle.mean(); ax.plot(m.index, m.values, ls, color=cc, lw=1.2)
ax.set_xlabel("Round"); ax.set_ylabel("P(recommendation)\n(pooled over pairs)")
ax.set_xlim(-0.4, 14.4); ax.set_xticks(range(0, 15, 2))
ax.set_ylim(-0.03, 1.15); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.text(9.8, 0.29, "add C–D", fontsize=5.8, color="#333333")
ax.text(9.8, 0.89, "cut C–D", fontsize=5.8, color="#333333")
ax.plot([], [], color=C_A, lw=1.4, label="Code A"); ax.plot([], [], color=C_B, lw=1.4, label="Code B")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01), fontsize=5.8, columnspacing=1.2, handlelength=1.4)
ax.set_title("Logged recommendations", loc="left"); panel_letter(ax, "a", dx=-0.3)

sm = pd.DataFrame(RM["capital_sweep"]); sup = pd.DataFrame(RM["support"])
bad = sup.groupby("delta").frac_outside_support.max().sort_index()
d_grid = bad.index.to_numpy(dtype=float); is_bad = (bad.values > 0.2)
# Merge contiguous out-of-support runs across the evaluated sweep grid (bridges unsampled delta=5 cleanly)
bad_spans = []
i = 0
while i < len(d_grid):
    if not is_bad[i]:
        i += 1; continue
    j = i
    while j + 1 < len(d_grid) and is_bad[j + 1]:
        j += 1
    x0 = -2.3 if i == 0 else 0.5 * (d_grid[i - 1] + d_grid[i])
    x1 = 6.3 if j == len(d_grid) - 1 else 0.5 * (d_grid[j] + d_grid[j + 1])
    bad_spans.append((x0, x1))
    i = j + 1

for pan, model, ttl in [(axs[0, 1], "main", "Surrogate: uniform capital shift"), (axs[1, 0], "clock", "Surrogate with explicit round input")]:
    ax = pan
    for k, cc in [(0, C_A), (1, C_B)]:
        s_ = sm[(sm.model == model) & (sm.code == k)].sort_values("delta")
        for col, ls in [("p_add_CD", "-"), ("p_cut_CD", "--")]:
            ax.fill_between(s_.delta, s_[col + "_lo"], s_[col + "_hi"], color=cc, alpha=0.15, lw=0)
            ax.plot(s_.delta, s_[col], ls, color=cc, lw=1.2, marker="o", ms=2.0)
    for x0, x1 in bad_spans:
        ax.fill_between([x0, x1], -0.03, 1.02, color="#ececec", zorder=0, lw=0)
    ax.plot([0, 0], [-0.03, 1.02], color="#999999", lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("Uniform capital shift (units)"); ax.set_ylabel("Surrogate P(recommendation)")
    ax.set_xlim(-2.3, 6.3); ax.set_xticks([-2, -1, 0, 1, 2, 3, 4, 6])
    ax.set_ylim(-0.03, 1.15); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(ttl, loc="left")
    ax.plot([], [], "-", color="#555555", lw=1.2, label="add C–D"); ax.plot([], [], "--", color="#555555", lw=1.2, label="cut C–D")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01), fontsize=5.6, columnspacing=1.2, handlelength=1.6)
panel_letter(axs[0, 1], "b", dx=-0.3); panel_letter(axs[1, 0], "c", dx=-0.3)

ax = axs[1, 1]; cfs = pd.DataFrame(RM["counterfactuals"]); cfs = cfs[cfs.c_obs == 0]
kinds = [("own_flip", "Own choice → C"), ("add_tie_to_C", "Tie to cooperator added"),
         ("nbr_C_to_D", "Cooperating neighbour defects"), ("own_K_plus1", "Own capital +1"), ("all_K_plus2", "All capital +2")]
w = 0.36
for k, cc, off in [(0, C_A, -w / 2), (1, C_B, w / 2)]:
    for i, (kd, _) in enumerate(kinds):
        r_ = cfs[(cfs.code == k) & (cfs.kind == kd)]
        if not len(r_): continue
        r_ = r_.iloc[0]; ax.bar(i + off, r_.d_logit, width=w, color=cc)
        ax.plot([i + off] * 2, [r_.d_logit_lo, r_.d_logit_hi], color="k", lw=0.7)
ax.axhline(0, color="k", lw=0.6); ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(-0.9, 4.5)
ax.set_xticks(range(len(kinds))); ax.set_xticklabels([k[1] for k in kinds], fontsize=5.8, rotation=35, ha="right")
ax.set_ylabel("Δ next-choice readout (logit)"); ax.set_title("Defector readout sensitivity", loc="left"); panel_letter(ax, "d", dx=-0.4)
save_fig(fig, "fig5_clock")

# ======================================================== Extended Data Figure 1: geometry within each code
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.95), gridspec_kw=dict(wspace=0.72))
geo = RA["geometry"]
ax = axs[0]
for tag, cc, lab in [("E_codeA", C_A, "Code A"), ("E_codeB", C_B, "Code B"), ("RND_codeA_sessions", C_RND, "Untrained")]:
    ev = np.array(geo[tag]["evr_first10"]); ax.plot(range(1, 11), np.cumsum(ev), "o-", color=cc, ms=2.5, lw=0.9,
                                                    label=f"{lab} (PR {geo[tag]['participation_ratio']:.1f})")
ax.set_xticks(range(1, 11)); ax.set_xlim(0.6, 10.4)
ax.set_xlabel("Principal component"); ax.set_ylabel("Cumulative variance"); ax.set_ylim(0, 1.02); ax.legend(fontsize=5.5, loc="lower right")
ax.set_title("Spectrum within each code", loc="left")
ax = axs[1]; ps = pd.read_csv(DATAF("pca_scores_codeA.csv"))
sc = ax.scatter(ps.PC1, ps.PC2, c=ps.K_obs, s=3, cmap="viridis", lw=0)
q = ps[ps.c_obs == 0]; ax.scatter(q.PC1, q.PC2, s=4, marker="x", color="#b5582a", lw=0.5)
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("PC1 (code-A fit)"); ax.set_ylabel("PC2")
cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("Capital")
ax.set_title("Code A: capital and choice axes", loc="left")
ax.text(0.02, 0.02, "× defectors", transform=ax.transAxes, fontsize=6, color="#b5582a")
ax = axs[2]; ax.set_anchor("N"); ct = pd.read_csv(DATAF("crosstemporal_auc.csv"), index_col=0)
im = ax.imshow(ct.values, cmap="Blues", vmin=0.5, vmax=1.0, origin="lower")
ax.set_xticks(range(0, 13, 3)); ax.set_xticklabels(ct.columns[::3]); ax.set_yticks(range(0, 13, 3)); ax.set_yticklabels(ct.index[::3])
ax.set_xlabel("Test round"); ax.set_ylabel("Training round"); cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("AUC")
ax.set_title("Next-choice readout across rounds", loc="left")
align_row_letters(fig, [(axs[0], "a", -0.22), (axs[1], "b", -0.20), (axs[2], "c", -0.24)])
save_fig(fig, "edfig1_geometry")
print("figures done")
