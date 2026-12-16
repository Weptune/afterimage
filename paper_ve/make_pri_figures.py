"""Generate all 4 publication-quality figures for the focused `PRI-WM` paper (`paper_ve/main.pdf`).

Runs 100% on CPU without PyTorch: reads `docs/evidence/pri-wm/pri_wm_test.json` and renders
actual 96x96 RGB frames directly from `verifiable_exec.pri_env.render_pri_rgb`, asserting
exact 0-pixel occlusion proofs before drawing Figure 1.
"""
from __future__ import annotations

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
FIG_DIR = Path("paper_ve/figs_pri")

# Clean, refined publication palette (high contrast, colorblind-safe)
C_PRI = "#0B6E4F"     # deep teal-emerald (PRI-WM)
C_NOCHK = "#64748B"   # slate grey (PRI-NoCheck ablation)
C_NCOND = "#2563EB"   # royal blue (Cond-Neural-VAWM)
C_NFIX = "#7C3AED"    # violet (Neural-VAWM-Fixed)
C_VLOG = "#D97706"    # amber (Verify-and-Log)
C_REC = "#DC2626"     # crimson (Recover-Only)
C_ORC = "#111827"     # charcoal (Oracle-PRI upper bound)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "figure.dpi": 240,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def _load_test() -> dict:
    return json.loads((PRI_OUT / "pri_wm_test.json").read_text(encoding="utf-8"))


def make_fig1_hero(test_doc: dict):
    """Fig 1: Real 96x96 RGB causal reversal across all 3 cover types + held-out unfamiliar indicator."""
    te = get_pri_split_kits("test")
    k_hide = next(k for k in te if k.cover_type == COVER_HIDES and k.sockets[0] == SOCKET_BRASS)
    k_revf = next(k for k in te if k.cover_type == COVER_REVEALS and not k.unfamiliar_indicator and k.sockets[0] == SOCKET_BRASS)
    k_neut = next(k for k in te if k.cover_type == COVER_NEUTRAL and k.sockets[0] == SOCKET_BRASS)
    k_revu = next(k for k in te if k.cover_type == COVER_REVEALS and k.unfamiliar_indicator and k.sockets[0] == SOCKET_BRASS)

    cs = test_doc["conditions"]["default_cam_on"]["causal_subgroups"]
    co = test_doc["conditions"]["cam_off_zerolog"]["policies"]["pri_wm"]

    rows = [
        ("Cover Hides\n(Opaque Steel Lid)", k_hide, "brass_hides", "#B91C1C",
         f"DEFER Cover 0 ({100*cs['brass_hides']['pri_wm']['c0_early']:.0f}% early)"),
        ("Cover Reveals (Familiar)\n(Top/Right Go/No-Go Flag)", k_revf, "brass_reveals_fam", C_PRI,
         f"CLOSE EARLY ({100*cs['brass_reveals_fam']['pri_wm']['c0_early']:.0f}% early)"),
        ("Cover Neutral\n(Clear Window Lid)", k_neut, "brass_neutral", "#0369A1",
         f"CLOSE EARLY ({100*cs['brass_neutral']['pri_wm']['c0_early']:.0f}% early)"),
        ("Cover Reveals (Unfamiliar OOD)\n(Held-Out Bottom/Left Rim)", k_revu, "brass_reveals_unfam", "#B45309",
         f"CONSERVATIVE ({100*cs['brass_reveals_unfam']['pri_wm']['c0_early']:.0f}% early)"),
    ]

    fig = plt.figure(figsize=(10.2, 6.4))
    gs = fig.add_gridspec(4, 6, width_ratios=[1.15, 1.0, 1.0, 1.0, 1.0, 1.65], wspace=0.14, hspace=0.30)

    col_titles = [
        "Opening Frame\n(Cover Parked)",
        "Open: SEATED\n(Bay 0)",
        "Open: JAMMED\n(Bay 0)",
        "Closed: SEATED\n(Post-Reset)",
        "Closed: JAMMED\n(Post-Reset)",
        "Learned Check Effect &\nPRI-WM Pre-Reset Decision",
    ]

    for r_idx, (r_label, kit, sub_key, accent, act_txt) in enumerate(rows):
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

        imgs = [im_init, im_os, im_oj, im_cs, im_cj]
        for c_idx, im in enumerate(imgs):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.8)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=8.0, pad=5, color="#0F172A")
            if c_idx == 0:
                ax.set_ylabel(r_label, fontsize=7.8, fontweight="bold", color="#0F172A", rotation=0, ha="right", va="center", labelpad=8)
            # Crisp byte-equality callout badges on the matched pair columns
            if c_idx == 2:
                txt = "0-px identical" if d_open == 0 else "visibly tilted"
                bg = "#FEF3C7" if d_open == 0 else "#DCFCE7"
                fg = "#92400E" if d_open == 0 else "#166534"
                ax.text(0.5, -0.14, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
                        fontweight="bold", color=fg, bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec="none"))
            if c_idx == 4:
                txt = "0-px identical" if d_cls == 0 else ("flag visible" if kit.cover_type == COVER_REVEALS else "window clear")
                bg = "#FEE2E2" if d_cls == 0 else "#DCFCE7"
                fg = "#991B1B" if d_cls == 0 else "#166534"
                ax.text(0.5, -0.14, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
                        fontweight="bold", color=fg, bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec="none"))

        # Rightmost summary decision card
        ax_t = fig.add_subplot(gs[r_idx, 5])
        ax_t.axis("off")
        if r_idx == 0:
            ax_t.set_title(col_titles[5], fontsize=8.0, pad=5, color="#0F172A")
        aud = test_doc["check_audit"][sub_key.replace("brass_", "cover_")]
        u_open = 0.5 * (aud["open"]["pred_given_seated"][2] + aud["open"]["pred_given_jammed"][2])
        u_cls = 0.5 * (aud["closed"]["pred_given_seated"][2] + aud["closed"]["pred_given_jammed"][2])
        rect = patches.FancyBboxPatch((0.02, 0.08), 0.96, 0.84, boxstyle="round,pad=0.04,rounding_size=0.08",
                                      fc="#F8FAFC", ec=accent, lw=1.3, transform=ax_t.transAxes)
        ax_t.add_patch(rect)
        ax_t.text(0.08, 0.72, act_txt, transform=ax_t.transAxes, fontsize=8.0, fontweight="bold", color=accent)
        ax_t.text(0.08, 0.44, f"Pred P(Unreadable): Open {100*u_open:.0f}%  |  Closed {100*u_cls:.0f}%",
                  transform=ax_t.transAxes, fontsize=7.1, color="#334155")
        sub_r = cs[sub_key]["pri_wm"]
        ax_t.text(0.08, 0.19, f"Held-out return: {sub_r['ret']:+.2f}   (defects {100*sub_r['defect']:.1f}%)",
                  transform=ax_t.transAxes, fontsize=7.1, color="#0F172A")

    fig.suptitle(
        "Figure 1: Matched-Physics Causal Reversal in PRI-WM (Real 96x96 RGB Frames, Held-Out Test Kits)\n"
        f"Identical jam risk (brass p=0.34), action costs, and dependencies — only post-reset visual identifiability varies. "
        f"(With wake-up camera off, PRI-WM flips to mechanical locking: {co['locks']:.2f}/ep, ret {co['ret']:+.2f}.)",
        fontsize=8.6, fontweight="bold", color="#0F172A", y=1.01,
    )
    fig.savefig(FIG_DIR / "fig1_pri_reversal_hero.png")
    plt.close(fig)


def make_fig2_check_audit(test_doc: dict):
    """Fig 2: Learned PRICheckModel predicted vs. empirical 2x3 check-report probabilities (Test, n=72)."""
    audit = test_doc["check_audit"]
    groups = [
        ("cover_hides", "Cover Hides\n(n=24)"),
        ("cover_reveals_fam", "Cover Reveals\nFamiliar (n=12)"),
        ("cover_neutral", "Cover Neutral\n(n=24)"),
        ("cover_reveals_unfam", "Cover Reveals\nUnfamiliar OOD (n=12)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(10.2, 4.4), sharey=True)
    x = np.arange(3)
    w = 0.20
    lbls = ["Rep S", "Rep J", "Rep U"]

    for col, (gk, gtitle) in enumerate(groups):
        gd = audit[gk]
        for row, (st_k, st_lbl) in enumerate((("open", "Cover 0 OPEN"), ("closed", "Cover 0 CLOSED"))):
            ax = axes[row, col]
            d = gd[st_k]
            ax.bar(x - 1.5*w, d["pred_given_seated"], w, color="#0B6E4F", label="Pred | True S")
            ax.bar(x - 0.5*w, d["emp_given_seated"],  w, color="#6EE7B7", edgecolor="#0B6E4F", lw=0.6, label="Emp  | True S")
            ax.bar(x + 0.5*w, d["pred_given_jammed"], w, color="#DC2626", label="Pred | True J")
            ax.bar(x + 1.5*w, d["emp_given_jammed"],  w, color="#FCA5A5", edgecolor="#DC2626", lw=0.6, label="Emp  | True J")
            ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.6)
            ax.set_ylim(0, 1.14)
            ax.grid(axis="y", alpha=0.5)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            if row == 0:
                ax.set_title(gtitle, fontsize=8.6, color="#92400E" if "unfam" in gk else "#0F172A")
            if col == 0:
                ax.set_ylabel(f"{st_lbl}\nProbability", fontsize=8.0, fontweight="bold")
            l1 = d["l1_err"]
            badge_c = "#FEF3C7" if l1 > 0.15 else "#ECFDF5"
            badge_t = "#92400E" if l1 > 0.15 else "#065F46"
            ax.text(0.96, 0.94, f"L1={l1:.2f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.3, fontweight="bold", color=badge_t,
                    bbox=dict(boxstyle="round,pad=0.18", fc=badge_c, ec="none"))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig2_check_channel_audit.png")
    plt.close(fig)


def make_fig3_causal_and_camera(test_doc: dict):
    """Fig 3: (A) Causal 3-way early-close reversal, (B) Camera-on vs Camera-off observer switch, (C) Valid vs Invalidated passive record."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.45, 1.15, 1.05]})

    # Panel A: Causal reversal c0_early (%) across matched brass subgroups + steel
    cs = test_doc["conditions"]["default_cam_on"]["causal_subgroups"]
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
        ax1.bar(x + off, vals, w, color=col, label=lbl, alpha=0.92)
    ax1.set_xticks(x); ax1.set_xticklabels(sub_lbls, fontsize=7.4)
    ax1.set_ylabel("Early Cover-0 Close Rate (%)", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. Causal Work-Order Reversal\n(Default Cam-On, Matched Risk)", fontsize=8.6)
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=6.9, ncol=2, loc="upper left")

    # Panel B: Camera-on vs Camera-off switch (identical fault seeds!)
    d_on = test_doc["conditions"]["default_cam_on"]["policies"]
    d_off = test_doc["conditions"]["cam_off_zerolog"]["policies"]
    pol_b = [("pri_wm", "PRI-WM", C_PRI), ("pri_no_check", "NoChk", C_NOCHK),
             ("neural_cond", "Cond-N", C_NCOND), ("neural_fixed", "Fix-N", C_NFIX),
             ("recover_only", "RecOnly", C_REC), ("oracle_pri", "Oracle", C_ORC)]
    xb = np.arange(len(pol_b))
    w2 = 0.36
    v_on = [d_on[p[0]]["ret"] for p in pol_b]
    v_off = [d_off[p[0]]["ret"] for p in pol_b]
    ax2.bar(xb - w2/2, v_on, w2, color="#0F766E", label="Cam ON (Log)")
    ax2.bar(xb + w2/2, v_off, w2, color="#F59E0B", label="Cam OFF (0-Log)")
    ax2.axhline(0, color="#475569", lw=0.8)
    ax2.set_xticks(xb); ax2.set_xticklabels([p[1] for p in pol_b], fontsize=7.2, rotation=18)
    ax2.set_ylabel("Mean Net Return (Paired)", fontsize=8.2, fontweight="bold")
    ax2.set_title("B. Observer Access Switch\n(Identical Physics & Fault Seeds)", fontsize=8.6)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.2, loc="lower left")

    # Panel C: Verify-and-Log valid vs invalidated by post-close jolt
    d_val = test_doc["conditions"]["record_valid_no_jolt"]["policies"]
    pol_c = [("pri_wm", "PRI-WM"), ("verify_and_log", "Verify&Log"), ("neural_cond", "Cond-N"), ("oracle_pri", "Oracle")]
    xc = np.arange(len(pol_c))
    ax3.bar(xc - w2/2, [d_val[p[0]]["ret"] for p in pol_c], w2, color="#0284C7", label="Record Valid (No Jolt)")
    ax3.bar(xc + w2/2, [d_on[p[0]]["ret"] for p in pol_c], w2, color="#DC2626", label="Record Stale (Jolt)")
    ax3.axhline(0, color="#475569", lw=0.8)
    ax3.set_xticks(xc); ax3.set_xticklabels([p[1] for p in pol_c], fontsize=7.4, rotation=15)
    ax3.set_title("C. Passive Record vs. Jolt\n(Boeing Verify-and-Log Test)", fontsize=8.6)
    ax3.grid(axis="y", alpha=0.5)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=7.0, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_causal_reversal_and_camera.png")
    plt.close(fig)


def make_fig4_economics(test_doc: dict):
    """Fig 4: Zero-retraining economic shift generalization & separate defect/rework/lock breakdown."""
    regimes = [
        ("low_stakes_ood", "Low Stakes\n(def=3, OOD)"),
        ("default_cam_on", "Default\n(def=18)"),
        ("cheap_lock_ood", "Cheap Lock\n(lck=0.85, OOD)"),
        ("expensive_reopen_ood", "Exp. Reopen\n(reo=4.8, OOD)"),
        ("high_stakes_ood", "High Stakes\n(def=45, OOD)"),
    ]
    c = test_doc["conditions"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 5.6), gridspec_kw={"height_ratios": [1.35, 1.0]})

    # Top panel: Net return across all 5 economic regimes (ZERO retraining!)
    x = np.arange(len(regimes))
    series = [
        ("pri_wm", "PRI-WM (Ours)", C_PRI, "o", "-", 2.3),
        ("oracle_pri", "Oracle-PRI (Upper Bound)", C_ORC, "s", "--", 1.5),
        ("pri_no_check", "PRI-NoCheck (Ablation)", C_NOCHK, "^", "-.", 1.6),
        ("neural_cond", "Cond-Neural-VAWM (Matched)", C_NCOND, "D", "-", 1.8),
        ("neural_fixed", "Neural-VAWM-Fixed", C_NFIX, "v", ":", 1.6),
        ("recover_only", "Recover-Only", C_REC, "x", ":", 1.5),
    ]
    for pk, lbl, col, mk, ls, lw in series:
        ys = [c[rk]["policies"][pk]["ret"] for rk, _ in regimes]
        ax1.plot(x, ys, marker=mk, linestyle=ls, color=col, linewidth=lw, markersize=5.5, label=lbl)
    ax1.set_xticks(x); ax1.set_xticklabels([r[1] for r in regimes], fontsize=8.0)
    ax1.set_ylabel("Mean Net Return (72 Test Kits)", fontsize=8.4, fontweight="bold")
    ax1.set_title("A. Zero-Retraining Generalization Across Unseen Economic & Stake Regimes", fontsize=9.2)
    ax1.grid(True, alpha=0.45)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, ncol=3, fontsize=7.6, loc="lower left")

    # Bottom panel: Separate PRI-WM behavioral & cost breakdown across regimes!
    w = 0.25
    defs = [100.0 * c[rk]["policies"]["pri_wm"]["defect"] for rk, _ in regimes]
    reos = [100.0 * c[rk]["policies"]["pri_wm"]["reopens"] for rk, _ in regimes]
    lcks = [100.0 * c[rk]["policies"]["pri_wm"]["locks"] for rk, _ in regimes]
    ax2.bar(x - w, defs, w, color="#DC2626", label="Defects (% eps)")
    ax2.bar(x,     reos, w, color="#F59E0B", label="Reopens (x100/ep)")
    ax2.bar(x + w, lcks, w, color="#0284C7", label="Mechanical Locks (x100/ep)")
    for i in range(len(regimes)):
        ax2.text(x[i] - w, defs[i] + 1.0, f"{defs[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#991B1B")
        ax2.text(x[i],     reos[i] + 1.0, f"{reos[i]/100:.2f}", ha="center", va="bottom", fontsize=7.0, color="#92400E")
        ax2.text(x[i] + w, lcks[i] + 1.0, f"{lcks[i]/100:.2f}", ha="center", va="bottom", fontsize=7.0, color="#075985")
    ax2.set_xticks(x); ax2.set_xticklabels([r[1] for r in regimes], fontsize=8.0)
    ax2.set_ylabel("Rate / Count (x100)", fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, max(max(defs), max(lcks), max(reos)) + 12)
    ax2.set_title("B. PRI-WM Separate Failure & Action Breakdown (Zero-Shot Economic Adaptation)", fontsize=9.2)
    ax2.grid(axis="y", alpha=0.45)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, ncol=3, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_zero_shot_economics.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    td = _load_test()
    make_fig1_hero(td)
    make_fig2_check_audit(td)
    make_fig3_causal_and_camera(td)
    make_fig4_economics(td)
    print(f"Generated 4 PRI-WM publication figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
