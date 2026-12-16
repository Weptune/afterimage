"""Generate 5 publication-grade figures for the complete Afterimage + PRI-WM manuscript (`paper_ve/main.pdf`).

100% CPU-only (no PyTorch): reads verified held-out test JSONs (`pri_wm_test.json`,
`pri_online_test.json`, `pri_indicator_test.json`, `theory_verification.json`) and renders
actual 96x96 RGB frames directly from `verifiable_exec.pri_env.render_pri_rgb`.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from verifiable_exec.pri_env import (
    COVER_HIDES, COVER_REVEALS, COVER_NEUTRAL, SOCKET_BRASS,
    SEATED, JAMMED, PRIState, get_pri_split_kits, render_pri_rgb,
)

PRI_OUT = Path("docs/evidence/pri-wm")
FIG_DIR = Path("paper_ve/figs_final")

# Harmonized publication palette (colorblind-safe, clean editorial contrast)
C_PRI   = "#006D63"   # deep Afterimage teal (PRI-WM / PRI-WM-Online)
C_NOCHK = "#64748B"   # cool slate (PRI-NoCheck ablation)
C_NCOND = "#2563EB"   # royal blue (Cond-Neural-VAWM)
C_NFIX  = "#7C3AED"   # violet (Neural-VAWM-Fixed)
C_VLOG  = "#D97706"   # warm amber (Verify-and-Log)
C_REC   = "#C2410C"   # rust-crimson (Recover-Only)
C_ORC   = "#0F172A"   # deep ink (Oracle-PRI upper bound)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.85,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "figure.dpi": 260,
    "savefig.dpi": 260,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def _load(name: str) -> dict:
    return json.loads((PRI_OUT / f"{name}.json").read_text(encoding="utf-8"))


def _save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def make_fig1_pri_hero(td: dict):
    """Real 96x96 RGB matched-physics causal reversal across 3 cover types + unfamiliar OOD indicator."""
    te = get_pri_split_kits("test")
    k_hide = next(k for k in te if k.cover_type == COVER_HIDES and k.sockets[0] == SOCKET_BRASS)
    k_revf = next(k for k in te if k.cover_type == COVER_REVEALS and not k.unfamiliar_indicator and k.sockets[0] == SOCKET_BRASS)
    k_neut = next(k for k in te if k.cover_type == COVER_NEUTRAL and k.sockets[0] == SOCKET_BRASS)
    k_revu = next(k for k in te if k.cover_type == COVER_REVEALS and k.unfamiliar_indicator and k.sockets[0] == SOCKET_BRASS)

    cs = td["conditions"]["default_cam_on"]["causal_subgroups"]
    co = td["conditions"]["cam_off_zerolog"]["policies"]["pri_wm"]

    rows = [
        ("Cover Hides\n(Opaque Steel Lid)", k_hide, "brass_hides", "cover_hides", "#B91C1C",
         f"DEFER Cover 0  ({100*cs['brass_hides']['pri_wm']['c0_early']:.1f}% early)"),
        ("Cover Reveals (Familiar)\n(Top/Right Go/No-Go Flag)", k_revf, "brass_reveals_fam", "cover_reveals_fam", C_PRI,
         f"CLOSE EARLY  ({100*cs['brass_reveals_fam']['pri_wm']['c0_early']:.1f}% early)"),
        ("Cover Neutral\n(Clear Window Frame)", k_neut, "brass_neutral", "cover_neutral", "#0369A1",
         f"CLOSE EARLY  ({100*cs['brass_neutral']['pri_wm']['c0_early']:.1f}% early)"),
        ("Cover Reveals (Unfamiliar)\n(Held-Out Bottom/Left Rim)", k_revu, "brass_reveals_unfam", "cover_reveals_unfam", "#B45309",
         f"CONSERVATIVE  ({100*cs['brass_reveals_unfam']['pri_wm']['c0_early']:.1f}% early)"),
    ]

    fig = plt.figure(figsize=(10.8, 6.6))
    gs = fig.add_gridspec(4, 6, width_ratios=[1.05, 1.0, 1.0, 1.0, 1.0, 2.15], wspace=0.14, hspace=0.34)
    col_titles = [
        "Opening Frame\n(Cover Parked)",
        "Open: SEATED\n(Bay 0)",
        "Open: JAMMED\n(Bay 0)",
        "Closed: SEATED\n(Post-Reset)",
        "Closed: JAMMED\n(Post-Reset)",
        "Learned Check Channel &\nPRI-WM Pre-Reset Policy",
    ]

    for r_idx, (r_label, kit, sub_key, aud_key, accent, act_txt) in enumerate(rows):
        im_init = render_pri_rgb(kit, PRIState(), 96)
        im_os = render_pri_rgb(kit, PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=False), 96)
        im_oj = render_pri_rgb(kit, PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=False), 96)
        im_cs = render_pri_rgb(kit, PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=True), 96)
        im_cj = render_pri_rgb(kit, PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=True), 96)

        d_open = int(np.abs(im_os.astype(int) - im_oj.astype(int)).sum())
        d_cls = int(np.abs(im_cs.astype(int) - im_cj.astype(int)).sum())
        if kit.cover_type == COVER_HIDES:
            assert d_open > 0 and d_cls == 0
        elif kit.cover_type == COVER_REVEALS:
            assert d_open == 0 and d_cls > 0
        else:
            assert d_open > 0 and d_cls > 0

        for c_idx, im in enumerate((im_init, im_os, im_oj, im_cs, im_cj)):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.85)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=8.1, pad=6, color="#0F172A")
            if c_idx == 0:
                ax.set_ylabel(r_label, fontsize=7.9, fontweight="bold", color="#0F172A",
                              rotation=0, ha="right", va="center", labelpad=8)
            if c_idx == 2:
                txt = "0-px identical" if d_open == 0 else "visibly tilted"
                bg, fg = ("#FEF3C7", "#92400E") if d_open == 0 else ("#DCFCE7", "#166534")
                ax.text(0.5, -0.13, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
                        fontweight="bold", color=fg, bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec="none"))
            if c_idx == 4:
                txt = "0-px identical" if d_cls == 0 else ("flag visible" if kit.cover_type == COVER_REVEALS else "window clear")
                bg, fg = ("#FEE2E2", "#991B1B") if d_cls == 0 else ("#DCFCE7", "#166534")
                ax.text(0.5, -0.13, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
                        fontweight="bold", color=fg, bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec="none"))

        ax_t = fig.add_subplot(gs[r_idx, 5])
        ax_t.axis("off")
        if r_idx == 0:
            ax_t.set_title(col_titles[5], fontsize=8.1, pad=6, color="#0F172A")
        aud = td["check_audit"][aud_key]
        u_open = 0.5 * (aud["open"]["pred_given_seated"][2] + aud["open"]["pred_given_jammed"][2])
        u_cls = 0.5 * (aud["closed"]["pred_given_seated"][2] + aud["closed"]["pred_given_jammed"][2])
        rect = patches.FancyBboxPatch((0.03, 0.08), 0.94, 0.84, boxstyle="round,pad=0.025,rounding_size=0.06",
                                      fc="#F8FAFC", ec=accent, lw=1.4, transform=ax_t.transAxes)
        ax_t.add_patch(rect)
        ax_t.text(0.06, 0.73, act_txt, transform=ax_t.transAxes, fontsize=7.6, fontweight="bold", color=accent)
        ax_t.text(0.06, 0.45, f"Pred P(Unread): Open {100*u_open:.0f}% | Closed {100*u_cls:.0f}%",
                  transform=ax_t.transAxes, fontsize=6.7, color="#334155")
        sub_r = cs[sub_key]["pri_wm"]
        ax_t.text(0.06, 0.18, f"Test return: {sub_r['ret']:+.2f}  |  Defects: {100*sub_r['defect']:.1f}%",
                  transform=ax_t.transAxes, fontsize=6.8, color="#0F172A")

    fig.suptitle(
        "Matched-Physics Causal Reversal in PRI-WM (Real 96x96 RGB Frames, 72 Held-Out Test Kits)\n"
        f"Identical jam risk (brass p=0.34), action costs, and assembly dependencies — only post-reset visual identifiability varies. "
        f"(With wake-up camera off, PRI-WM flips to mechanical locking: {co['locks']:.2f}/ep, return {co['ret']:+.2f}.)",
        fontsize=8.6, fontweight="bold", color="#0F172A", y=1.01,
    )
    _save(fig, "fig1_pri_hero")


def make_fig7_check_audit(td: dict):
    """Learned PRICheckModel predicted vs. empirical 2x3 check-report probabilities (Test, n=72)."""
    audit = td["check_audit"]
    groups = [
        ("cover_hides", "Cover Hides\n(n=24)"),
        ("cover_reveals_fam", "Cover Reveals\nFamiliar (n=12)"),
        ("cover_neutral", "Cover Neutral\n(n=24)"),
        ("cover_reveals_unfam", "Cover Reveals\nUnfamiliar OOD (n=12)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 4.4), sharey=True)
    x = np.arange(3)
    w = 0.20
    lbls = ["Rep S", "Rep J", "Rep U"]

    for col, (gk, gtitle) in enumerate(groups):
        gd = audit[gk]
        for row, (st_k, st_lbl) in enumerate((("open", "Cover 0 OPEN"), ("closed", "Cover 0 CLOSED"))):
            ax = axes[row, col]
            d = gd[st_k]
            ax.bar(x - 1.5*w, d["pred_given_seated"], w, color=C_PRI, label="Pred | True S")
            ax.bar(x - 0.5*w, d["emp_given_seated"],  w, color="#6EE7B7", edgecolor=C_PRI, lw=0.6, label="Emp  | True S")
            ax.bar(x + 0.5*w, d["pred_given_jammed"], w, color="#DC2626", label="Pred | True J")
            ax.bar(x + 1.5*w, d["emp_given_jammed"],  w, color="#FCA5A5", edgecolor="#DC2626", lw=0.6, label="Emp  | True J")
            ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.8)
            ax.set_ylim(0, 1.16)
            ax.grid(axis="y", alpha=0.5)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            if row == 0:
                ax.set_title(gtitle, fontsize=8.7, color="#92400E" if "unfam" in gk else "#0F172A")
            if col == 0:
                ax.set_ylabel(f"{st_lbl}\nProbability", fontsize=8.1, fontweight="bold")
            l1 = d["l1_err"]
            bg, fg = ("#FEF3C7", "#92400E") if l1 > 0.15 else ("#ECFDF5", "#065F46")
            ax.text(0.96, 0.94, f"L1 = {l1:.2f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.4, fontweight="bold", color=fg,
                    bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec="none"))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig7_pri_check_audit")


def make_fig8_causal_and_camera(td: dict):
    """3-Panel causal proof: (A) Work-order reversal, (B) Observer access switch, (C) Passive record vs jolt."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.6, 3.75), gridspec_kw={"width_ratios": [1.45, 1.18, 1.05]})

    cs = td["conditions"]["default_cam_on"]["causal_subgroups"]
    sub_keys = ["brass_hides", "brass_reveals_fam", "brass_neutral", "brass_reveals_unfam", "steel_all"]
    sub_lbls = ["Hides\n(Brass)", "Reveals\nFam", "Neutral\n(Brass)", "Reveals\nUnfam", "Steel\n(p=0.04)"]
    x = np.arange(len(sub_keys))
    w = 0.21
    for off, pk, col, lbl in (
        (-1.5*w, "pri_wm", C_PRI, "PRI-WM"),
        (-0.5*w, "pri_no_check", C_NOCHK, "PRI-NoCheck"),
        ( 0.5*w, "neural_cond", C_NCOND, "Cond-N-VAWM"),
        ( 1.5*w, "oracle_pri", C_ORC, "Oracle-PRI"),
    ):
        vals = [100.0 * cs[sk][pk]["c0_early"] for sk in sub_keys]
        ax1.bar(x + off, vals, w, color=col, label=lbl, alpha=0.93)
    ax1.set_xticks(x); ax1.set_xticklabels(sub_lbls, fontsize=7.5)
    ax1.set_ylabel("Early Cover-0 Close Rate (%)", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_title("A. Causal Work-Order Reversal\n(Default Cam-On, Matched Risk)", fontsize=8.7)
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.0, ncol=2, loc="upper left")

    d_on = td["conditions"]["default_cam_on"]["policies"]
    d_off = td["conditions"]["cam_off_zerolog"]["policies"]
    pol_b = [("pri_wm", "PRI-WM"), ("pri_no_check", "NoChk"),
             ("neural_cond", "Cond-N"), ("neural_fixed", "Fix-N"),
             ("recover_only", "RecOnly"), ("oracle_pri", "Oracle")]
    xb = np.arange(len(pol_b))
    w2 = 0.36
    ax2.bar(xb - w2/2, [d_on[p[0]]["ret"] for p in pol_b], w2, color=C_PRI, label="Cam ON + Log")
    ax2.bar(xb + w2/2, [d_off[p[0]]["ret"] for p in pol_b], w2, color=C_VLOG, label="Cam OFF (0-Log)")
    ax2.axhline(0, color="#475569", lw=0.8)
    ax2.set_xticks(xb); ax2.set_xticklabels([p[1] for p in pol_b], fontsize=7.3, rotation=18)
    ax2.set_ylabel("Mean Net Return (72 Kits)", fontsize=8.3, fontweight="bold")
    ax2.set_title("B. Observer & Log Access Switch\n(Identical Physics & Fault Seeds)", fontsize=8.7)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.2, loc="lower left")

    d_val = td["conditions"]["record_valid_no_jolt"]["policies"]
    pol_c = [("pri_wm", "PRI-WM"), ("verify_and_log", "Verify&Log"), ("neural_cond", "Cond-N"), ("oracle_pri", "Oracle")]
    xc = np.arange(len(pol_c))
    ax3.bar(xc - w2/2, [d_val[p[0]]["ret"] for p in pol_c], w2, color="#0284C7", label="Valid Record (No Jolt)")
    ax3.bar(xc + w2/2, [d_on[p[0]]["ret"] for p in pol_c], w2, color="#DC2626", label="Stale Record (Jolt)")
    ax3.axhline(0, color="#475569", lw=0.8)
    ax3.set_xticks(xc); ax3.set_xticklabels([p[1] for p in pol_c], fontsize=7.4, rotation=14)
    ax3.set_title("C. Passive Record vs. Jolt\n(Verify-and-Log Boundary)", fontsize=8.7)
    ax3.grid(axis="y", alpha=0.5)
    ax3.set_ylim(-0.95, 8.8)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=7.0, loc="upper center")

    fig.tight_layout()
    _save(fig, "fig8_pri_causal_and_camera")


def make_fig9_economics(td: dict):
    """Zero-retraining economic shift generalization & separate failure/action breakdown."""
    regimes = [
        ("low_stakes_ood", "Low Stakes\n(def=3, OOD)"),
        ("default_cam_on", "Default\n(def=18)"),
        ("cheap_lock_ood", "Cheap Lock\n(lck=0.85, OOD)"),
        ("expensive_reopen_ood", "Exp. Reopen\n(reo=4.8, OOD)"),
        ("high_stakes_ood", "High Stakes\n(def=45, OOD)"),
    ]
    c = td["conditions"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 5.5), gridspec_kw={"height_ratios": [1.35, 1.0]})

    x = np.arange(len(regimes))
    for pk, lbl, col, mk, ls, lw in (
        ("pri_wm", "PRI-WM (Ours)", C_PRI, "o", "-", 2.4),
        ("oracle_pri", "Oracle-PRI (Ceiling)", C_ORC, "s", "--", 1.5),
        ("pri_no_check", "PRI-NoCheck (Ablation)", C_NOCHK, "^", "-.", 1.6),
        ("neural_cond", "Cond-Neural-VAWM (Matched)", C_NCOND, "D", "-", 1.8),
        ("neural_fixed", "Neural-VAWM-Fixed", C_NFIX, "v", ":", 1.6),
        ("recover_only", "Recover-Only", C_REC, "x", ":", 1.5),
    ):
        ys = [c[rk]["policies"][pk]["ret"] for rk, _ in regimes]
        ax1.plot(x, ys, marker=mk, linestyle=ls, color=col, linewidth=lw, markersize=5.6, label=lbl)
    ax1.set_xticks(x); ax1.set_xticklabels([r[1] for r in regimes], fontsize=8.1)
    ax1.set_ylabel("Mean Net Return (72 Test Kits)", fontsize=8.4, fontweight="bold")
    ax1.set_title("A. Zero-Retraining Generalization Across Unseen Economic & Stake Regimes", fontsize=9.2)
    ax1.grid(True, alpha=0.45)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, ncol=3, fontsize=7.7, loc="lower left")

    w = 0.25
    defs = [100.0 * c[rk]["policies"]["pri_wm"]["defect"] for rk, _ in regimes]
    reos = [100.0 * c[rk]["policies"]["pri_wm"]["reopens"] for rk, _ in regimes]
    lcks = [100.0 * c[rk]["policies"]["pri_wm"]["locks"] for rk, _ in regimes]
    ax2.bar(x - w, defs, w, color="#DC2626", label="Defects (% eps)")
    ax2.bar(x,     reos, w, color="#F59E0B", label="Reopens (x100/ep)")
    ax2.bar(x + w, lcks, w, color="#0284C7", label="Mechanical Locks (x100/ep)")
    for i in range(len(regimes)):
        ax2.text(x[i] - w, defs[i] + 1.0, f"{defs[i]:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#991B1B")
        ax2.text(x[i],     reos[i] + 1.0, f"{reos[i]/100:.2f}", ha="center", va="bottom", fontsize=7.1, color="#92400E")
        ax2.text(x[i] + w, lcks[i] + 1.0, f"{lcks[i]/100:.2f}", ha="center", va="bottom", fontsize=7.1, color="#075985")
    ax2.set_xticks(x); ax2.set_xticklabels([r[1] for r in regimes], fontsize=8.1)
    ax2.set_ylabel("Rate / Count (x100)", fontsize=8.3, fontweight="bold")
    ax2.set_ylim(0, max(max(defs), max(lcks), max(reos)) + 12)
    ax2.set_title("B. PRI-WM Separate Failure & Action Breakdown Across Economic Shifts", fontsize=9.2)
    ax2.grid(axis="y", alpha=0.45)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, ncol=3, fontsize=7.9, loc="upper right")

    fig.tight_layout()
    _save(fig, "fig9_pri_zero_shot_economics")


def make_fig10_online_indicator_theory():
    """3-Panel Grand Synthesis: (A) Online Dirichlet adaptation under unannounced shifts,
    (B) Indicator position vs. bezel disentanglement, (C) Exact regret bound verification (1,728 checks)."""
    onl = _load("pri_online_test")
    ind = _load("pri_indicator_test")
    th  = _load("theory_verification")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.35, 1.15, 1.10]})

    # Panel A: Online Dirichlet Adaptation (post-shift episode >= 0 across 5 shifts!)
    shifts = [
        ("clean", "Clean"),
        ("heavy_noise", "Noise\n(σ=28)"),
        ("dim_ood", "Dim\n(-40)"),
        ("cover_reveals_unfam", "Unfam\nInd."),
        ("bay0_smudge_ood", "Bay-0\nSmudge"),
    ]
    g = defaultdict(list)
    for r in onl["rows"]:
        if r["episode"] >= 0:
            g[(r["shift"], r["policy"])].append(r["ret"])
    x = np.arange(len(shifts))
    w = 0.21
    for off, pk, col, lbl in (
        (-1.5*w, "online", C_PRI, "PRI-WM-Online"),
        (-0.5*w, "static", C_NOCHK, "PRI-WM (Static)"),
        ( 0.5*w, "neural_cond", C_NCOND, "Cond-N-VAWM"),
        ( 1.5*w, "recover_only", C_REC, "Recover-Only"),
    ):
        vals = [float(np.mean(g[(sk, pk)])) for sk, _ in shifts]
        ax1.bar(x + off, vals, w, color=col, label=lbl, alpha=0.93)
    ax1.axhline(0, color="#475569", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels([s[1] for s in shifts], fontsize=7.4)
    ax1.set_ylabel("Post-Shift Mean Return (72 Kits)", fontsize=8.2, fontweight="bold")
    ax1.set_title("A. Online Check Adaptation\n(Zero Weight Retraining)", fontsize=8.7)
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=6.9, ncol=2, loc="lower left")

    # Panel B: Indicator Disentanglement (72 fresh kits x 3 seeds)
    cols = ind["columns"]
    truth = [0, 1, 0, 1, 0, 1, 0, 1]
    gi = defaultdict(list)
    for r in ind["rows"]:
        d = dict(zip(cols, r))
        gi[d["hardware"]].append(d)
    hws = [("original", "Original"), ("move_flag", "Move Flag\nOnly"), ("change_bezel", "New Bezel\nOnly"), ("both", "Both\nChanged")]
    xb = np.arange(len(hws))
    wb = 0.26
    for off, mk, col, lbl in (
        (-wb, "frozen", C_NOCHK, "Frozen CoordConv"),
        (0.0, "unaug", C_NCOND, "Local Observer"),
        ( wb, "rotaug", C_PRI, "Rotation-Trained"),
    ):
        accs = [100.0 * float(np.mean([np.mean([int(p == t) for p, t in zip(row[mk], truth)]) for row in gi[hk]])) for hk, _ in hws]
        ax2.bar(xb + off, accs, wb, color=col, label=lbl, alpha=0.93)
    ax2.set_xticks(xb); ax2.set_xticklabels([h[1] for h in hws], fontsize=7.4)
    ax2.set_ylabel("Correct Check Report (%)", fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 115)
    ax2.set_title("B. Hardware Shift Disentanglement\n(Position vs. Appearance)", fontsize=8.7)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper right")

    # Panel C: Exact Theoretical Regret Bound Verification (1,728 checks across 8 regimes)
    arr = np.array([r["values"] for r in th["rows"]]).reshape(-1, 5)
    bnds, regs = arr[:, 1], arr[:, 2]
    sat_pct = 100.0 * float(np.mean(regs <= bnds + 1e-6))
    opt_pct = 100.0 * float(np.mean(arr[:, 3] == arr[:, 4]))
    ax3.scatter(bnds, regs, s=11, color=C_NCOND, alpha=0.28, edgecolors="none", label="Kit-regime evals")
    hi = max(float(np.max(bnds)), 26.0)
    ax3.plot([0, hi], [0, hi], "--", color="#DC2626", lw=1.2, label="Regret = Bound")
    ax3.set_xscale("symlog", linthresh=1.0); ax3.set_yscale("symlog", linthresh=1.0)
    ax3.set_xlabel("Theoretical Upper Bound", fontsize=8.2, fontweight="bold")
    ax3.set_ylabel("Measured Excess Regret", fontsize=8.2, fontweight="bold")
    ax3.set_title("C. Decision-Theoretic Regret Bound\n(1,728 Empirical Checks)", fontsize=8.7)
    ax3.grid(True, alpha=0.45)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.text(0.05, 0.94, f"Bound holds: {sat_pct:.1f}%\nOpt-policy match: {opt_pct:.1f}%",
             transform=ax3.transAxes, ha="left", va="top", fontsize=7.4, fontweight="bold", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec="#059669", lw=0.7))
    ax3.legend(frameon=False, fontsize=7.0, loc="upper left", bbox_to_anchor=(0.02, 0.72))

    fig.tight_layout()
    _save(fig, "fig10_pri_online_and_theory")


def make_fig11_scale_and_efficiency(td: dict):
    """3-Panel scaling & stress figure: (A) Sample/compute efficiency K=1..16 vs InRange Neural,
    (B) 8-regime mean return vs Pareto heuristics + 2x2 camera/log factorial,
    (C) 2-Cover compositional unseen opposing pairs (default + cheap-lock zero-shot)."""
    ss = _load("study_summary")
    ex = ss["extra"]
    tc = ss["two_cover"]["unseen"]
    c = td["conditions"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.18, 1.25, 1.15]})

    # Panel A: Sample & compute efficiency curve (K=1..16 on default_cam_on, 72 test kits)
    ks = [1, 2, 4, 8, 16]
    k_rets = [ex["default_cam_on"][f"k{k}"]["ret"]["mean"] for k in ks]
    k_lo   = [ex["default_cam_on"][f"k{k}"]["ret"]["ci95"][0] for k in ks]
    k_hi   = [ex["default_cam_on"][f"k{k}"]["ret"]["ci95"][1] for k in ks]
    k_secs = [10, 11, 19, 46, 91]
    xk = np.arange(len(ks))
    ax1.fill_between(xk, k_lo, k_hi, color=C_PRI, alpha=0.16)
    ax1.plot(xk, k_rets, "o-", color=C_PRI, lw=2.2, ms=5.8, label="PRI-WM (176K, 10–91s)")
    ax1.axhline(c["default_cam_on"]["policies"]["neural_cond"]["ret"], color=C_NCOND, ls="--", lw=1.4, label="Cond-N (587K, 200s)")
    ax1.axhline(ex["default_cam_on"]["inrange"]["ret"]["mean"], color=C_REC, ls=":", lw=1.6, label="InRange-N (587K, 206s)")
    ax1.set_xticks(xk)
    ax1.set_xticklabels([f"K={k}\n({s}s)" for k, s in zip(ks, k_secs)], fontsize=7.2)
    ax1.set_ylabel("Held-Out Test Return (72 Kits)", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(2.45, 5.85)
    ax1.set_title("A. Sample & Compute Efficiency\n(Counterfactual Pairs / Kit)", fontsize=8.7)
    ax1.grid(True, alpha=0.45)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=6.8, loc="lower right")

    # Panel B: 8-Regime Mean Return across ALL 8 regimes vs Pareto Heuristics & InRange Neural
    all_regs = list(c.keys())
    means_b = [
        ("PRI-WM", float(np.mean([c[r]["policies"]["pri_wm"]["ret"] for r in all_regs])), C_PRI),
        ("Always\nLock", float(np.mean([ex[r]["always_lock"]["ret"]["mean"] for r in all_regs])), C_VLOG),
        ("Always\nDefer", float(np.mean([ex[r]["always_defer"]["ret"]["mean"] for r in all_regs])), C_NOCHK),
        ("Always\nEarly", float(np.mean([ex[r]["always_early"]["ret"]["mean"] for r in all_regs])), "#94A3B8"),
        ("Cond-N", float(np.mean([c[r]["policies"]["neural_cond"]["ret"] for r in all_regs])), C_NCOND),
        ("InRange\nNeural", float(np.mean([ex[r]["inrange"]["ret"]["mean"] for r in all_regs])), C_REC),
    ]
    xb = np.arange(len(means_b))
    bars = ax2.bar(xb, [m[1] for m in means_b], 0.62, color=[m[2] for m in means_b], alpha=0.93)
    for b, (_, val, _) in zip(bars, means_b):
        ax2.text(b.get_x() + b.get_width()/2, val + 0.12, f"{val:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0F172A")
    ax2.set_xticks(xb); ax2.set_xticklabels([m[0] for m in means_b], fontsize=7.2)
    ax2.set_ylabel("Mean Return Across All 8 Regimes", fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 5.95)
    ax2.set_title("B. 8-Regime Average vs. Heuristics\n& Full-Range Neural Baseline", fontsize=8.7)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.text(0.97, 0.94, "2x2 Factorial (2,592 rows):\nCam ON: +5.45 (log & 0-log)\nCam OFF: +2.87 (log & 0-log)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.6, color="#065F46",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=0.65))

    # Panel C: Two-Cover Compositional Workbench (36 unseen opposing-order test kits)
    pol_c = [
        ("PRI-WM-2C", "PRI-2C"),
        ("Cond-Neural-VAWM-2C", "Cond-2C"),
        ("Recover-Only-2C", "Rec-2C"),
        ("Verify-and-Log-2C", "V&L-2C"),
        ("Oracle-PRI-2C", "Orc-2C"),
    ]
    xc = np.arange(len(pol_c))
    w3 = 0.36
    v_def = [tc["default_cam_on"][p[0]]["measures"]["ret"]["mean"] for p in pol_c]
    v_clk = [tc["cheap_lock_ood"][p[0]]["measures"]["ret"]["mean"] for p in pol_c]
    ax3.bar(xc - w3/2, v_def, w3, color=C_PRI, label="Default Cam-On")
    ax3.bar(xc + w3/2, v_clk, w3, color="#0284C7", label="Cheap Lock OOD")
    ax3.axhline(0, color="#475569", lw=0.8)
    ax3.set_xticks(xc); ax3.set_xticklabels([p[1] for p in pol_c], fontsize=7.3, rotation=14)
    ax3.set_ylabel("Mean Return (36 Unseen Opposing Kits)", fontsize=8.0, fontweight="bold")
    ax3.set_title("C. Two-Cover Compositional Test\n(Unseen Hides+Reveals Pairs)", fontsize=8.7)
    ax3.grid(axis="y", alpha=0.5)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=7.0, loc="lower left")

    fig.tight_layout()
    _save(fig, "fig11_pri_scale_and_efficiency")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    td = _load("pri_wm_test")
    make_fig1_pri_hero(td)
    make_fig7_check_audit(td)
    make_fig8_causal_and_camera(td)
    make_fig9_economics(td)
    make_fig10_online_indicator_theory()
    make_fig11_scale_and_efficiency(td)
    print(f"Generated 6 publication figures (PNG + vector PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
