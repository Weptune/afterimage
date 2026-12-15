"""Generate Figures 42 and 43 for Path 1 (Online Self-Cal & Remap) and Path 2 (Neural EPWM).

Runs strictly on CPU with NumPy + Matplotlib from archived docs/evidence/epwm-self-cal/.
Matches the exact Afterimage visual system (NAVY, BLUE, RUST, TEAL, GREY, AMBER; DejaVu Sans).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

DEST = Path("paper/figures")
EV = Path("docs/evidence/epwm-self-cal")

NAVY, BLUE, RUST, TEAL, GREY = "#122D44", "#1763A0", "#A63F16", "#006D63", "#52667A"
AMBER = "#B86B00"
GRID_COL = "#DCE4EC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
})


def save(fig, name: str):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(DEST / f"{name}.png", dpi=150)
    plt.close(fig)


def fig_epwm_online_and_remap():
    """Figure 42: Panel A = Online unlabelled self-calibration across 6 shifts;
    Panel B1 = Multi-session amortization (K=1..16); Panel B2 = Silent-remap recovery."""
    d = json.loads((EV / "path1_online_cal.json").read_text(encoding="utf-8"))
    p1a = d["part1a_online_wait_self_cal"]["shifts"]
    s1 = d["part1b_multisession_remap"]["scenario_s1_stable"]
    s2 = d["part1b_multisession_remap"]["scenario_s2_silent_remap"]

    fig = plt.figure(figsize=(10.6, 4.75))

    # --- Panel A (Left): Online unlabelled calibration across 6 visual shifts ---
    ax = fig.add_axes([0.066, 0.185, 0.455, 0.695])
    shifts = [
        ("clean",                    "Clean"),
        ("noise_stale",              "Noise\nstale"),
        ("jitter_illum",             "Jitter\n+ illum"),
        ("blur_dark_ood",            "Blur+dark\n(unseen)"),
        ("combined_ood",             "4×4 occl.\n(unseen)"),
        ("action_only_artifact_ood", "Act-only\n(neg. ctrl)"),
    ]
    xs = np.arange(len(shifts))
    w = 0.255

    v_frz = [100.0 * p1a[k]["by_regime"]["frozen_W0"]["adaptive"]["delayed_norm"] for k, _ in shifts]
    v_w8  = [100.0 * p1a[k]["by_regime"]["wait_only_W8"]["adaptive"]["delayed_norm"] for k, _ in shifts]
    v_d32 = [100.0 * p1a[k]["by_regime"]["pu_deconv_32"]["adaptive"]["delayed_norm"] for k, _ in shifts]
    v_d8  = [100.0 * p1a[k]["by_regime"]["pu_deconv_8"]["adaptive"]["delayed_norm"] for k, _ in shifts]

    ax.axhline(0.0, lw=0.9, color=GREY, alpha=0.8)
    ax.bar(xs - w, v_frz, width=w, color=GRID_COL, edgecolor=GREY, lw=0.75, label="Frozen pooled_id (W=0)")
    ax.bar(xs,     v_w8,  width=w, color=BLUE, alpha=0.82, label="Wait-only d0 (W=8)")
    ax.bar(xs + w, v_d32, width=w, color=TEAL, alpha=0.94, label="Active+Wait PU Deconv (32+32)")
    ax.scatter(xs + w, v_d8, marker="D", s=26, facecolor="white", edgecolor=AMBER, lw=1.3, zorder=5,
               label="Active+Wait PU Deconv (8+8)")

    # Highlight combined_ood rescue & action_only negative control
    ax.annotate("+12.9 pp\n(vs fix +13.6)", xy=(4 + w, v_d32[4]), xytext=(3.85, 67.5),
                ha="center", fontsize=6.7, weight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95, shrinkA=1, shrinkB=2))
    ax.annotate("−6.8%\n(invariance\nbroken)", xy=(5 + w, v_d32[5]), xytext=(5.02, -16.5),
                ha="center", va="top", fontsize=6.4, weight="bold", color=RUST,
                arrowprops=dict(arrowstyle="->", color=RUST, lw=0.9, shrinkA=1, shrinkB=2))

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in shifts], fontsize=7.2)
    ax.set(ylim=(-34, 102), yticks=[-20, 0, 20, 40, 60, 80, 100],
           ylabel="Delayed-mixture normalized skill (%)")
    ax.set_title("A  Online unlabelled calibration (B=2, 3 seeds × 512)",
                 loc="left", weight="bold", fontsize=9.2, pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.4, framealpha=0.96)
    ax.tick_params(labelsize=7.8)

    # --- Panel B1 (Top-Right): Multi-session amortization (net Q2 vs K rooms) ---
    ax1 = fig.add_axes([0.605, 0.595, 0.370, 0.285])
    Ks = [1, 2, 4, 8, 12, 16]
    ax1.axhline(0.70, ls=":", lw=1.0, color=GREY, alpha=0.75)
    ax1.text(16.1, 0.708, "Defer (0.70)", ha="right", va="bottom", fontsize=6.4, color=GREY)

    for st, col, ls, mk, lbl in [
        ("known_map",              NAVY,  "--", "none", "Known map (0.682)"),
        ("amortized_sandbox_c8",   TEAL,  "-",  "o",    "Eight calibration clicks shared"),
        ("zero_sandbox_bootstrap", BLUE,  "-.", "s",    "Zero-sandbox bootstrap (C=0)"),
    ]:
        ys = [s1[st]["cum_net_q2_by_K"][str(k)] for k in Ks]
        ax1.plot(Ks, ys, ls=ls, marker=None if mk == "none" else mk, lw=1.8, ms=3.8, color=col, label=lbl)

    ax1.set(xlim=(0.5, 16.6), xticks=Ks, ylim=(0.22, 0.76), yticks=[0.3, 0.5, 0.7],
            ylabel="Cum. net Q2", xlabel="")
    ax1.set_title("B1  Session amortization (noise_stale, K=1..16)",
                  loc="left", weight="bold", fontsize=8.8, pad=6)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.22, color=GREY)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.1, framealpha=0.95)
    ax1.tick_params(labelsize=7.3)

    # --- Panel B2 (Bottom-Right): Silent mid-session remap trajectory aligned to delta=0 ---
    ax2 = fig.add_axes([0.605, 0.185, 0.370, 0.295])
    deltas = list(range(-2, 6))
    ax2.axvline(0.0, ls="--", lw=1.1, color=RUST, alpha=0.75)
    ax2.axhline(0.0, lw=0.8, color=GREY, alpha=0.6)
    ax2.text(0.14, 56.0, "Silent remap", ha="left", va="center", fontsize=6.6, color=RUST, weight="bold")

    for st, col, ls, mk, lbl in [
        ("known_map",              NAVY,  ":",  "none", "Known map"),
        ("changepoint_plus_recal", TEAL,  "-",  "D",    "CP + recal (H>2.2)"),
        ("changepoint_tracker",    BLUE,  "-",  "o",    "CP only (γ=0.05)"),
        ("frozen_blind_to_remap",  RUST,  "--", "^",    "Frozen blind"),
    ]:
        ys = [100.0 * s2[st]["aligned_to_remap"][str(dl)]["norm"] for dl in deltas]
        ax2.plot(deltas, ys, ls=ls, marker=None if mk == "none" else mk, lw=1.8, ms=3.8, color=col, label=lbl)

    ax2.set(xlim=(-2.2, 5.3), xticks=deltas, ylim=(-112, 108), yticks=[-50, 0, 50, 100],
            xlabel="Rooms relative to silent remap (Δ)", ylabel="Skill (%)")
    ax2.set_title("B2  Silent mid-session remap recovery (3 seeds × 256)",
                  loc="left", weight="bold", fontsize=8.8, pad=6)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.0, ncol=2, framealpha=0.96)
    ax2.tick_params(labelsize=7.3)

    fig.text(0.066, 0.022,
             "Zero change labels throughout. Left: wait-only identifies d0 but not d1 occlusion; PU Deconv uses permutation-invariant r̄=0.6375. "
             "Right: CP+Recal vs frozen +71.2 pp [+65.1, +77.3].",
             fontsize=6.7, color=GREY)

    save(fig, "epwm_online_and_remap")


def fig_epwm_neural_vs_bayes():
    """Figure 43: End-to-End Neural EPWM vs Flat World Models & 144-State Reference
    on the 8 held-out permutations x 42 disjoint test sign patches."""
    d = json.loads((EV / "path2_neural_epwm.json").read_text(encoding="utf-8"))
    ec = d["eval_cases"]

    fig = plt.figure(figsize=(10.6, 4.55))

    # --- Panel A (Left): Skill across held-out visual regimes (8 unseen permutations) ---
    ax = fig.add_axes([0.068, 0.180, 0.485, 0.695])
    cases = [
        ("clean",         "Clean\nRGB"),
        ("noise_stale",   "Noise\nstale"),
        ("jitter_illum",  "Jitter\n+ illum"),
        ("blur_dark_ood", "Blur+dark\n(unseen)"),
        ("combined_ood",  "4×4 occl.\n(unseen)"),
        ("remap_after_cal", "Silent\nremap"),
    ]
    xs = np.arange(len(cases))

    series = [
        ("bayes144_pu_deconv",   NAVY,  "--", "none", 1.7, "144-state reference (adapted channel)"),
        ("epwm_full_adp",        TEAL,  "-",  "D",    2.3, "EPWM-Full (85.9K, no supplied filter/DP)"),
        ("epwm_no_self_cal_adp", BLUE,  "-",  "o",    1.8, "EPWM-NoSelfCal (84.3K)"),
        ("flat_transformer_adp", AMBER, "-.", "s",    1.6, "Flat Transformer (93.2K)"),
        ("passive_gru_adp",      RUST,  ":",  "^",    1.6, "Flat GRU (87.4K)"),
    ]
    ax.axhline(0.0, lw=0.85, color=GREY, alpha=0.7)
    for mkey, col, ls, mk, lw, lbl in series:
        ys = [100.0 * ec[c]["methods"][mkey]["delayed_norm"] for c, _ in cases]
        ax.plot(xs, ys, ls=ls, marker=None if mk == "none" else mk, lw=lw, ms=4.8, color=col, label=lbl)

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in cases], fontsize=7.2)
    ax.set(ylim=(-45, 96), yticks=[-40, -20, 0, 20, 40, 60, 80],
           ylabel="Delayed-mixture normalized skill (%)")
    ax.set_title("A  Neural world models, 8 held-out button maps (B=2)",
                 loc="left", weight="bold", fontsize=9.2, pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.2, framealpha=0.96)
    ax.tick_params(labelsize=7.8)

    # --- Panel B (Right): Paired comparison on noise_stale & unseen combined_ood ---
    ax2 = fig.add_axes([0.625, 0.180, 0.350, 0.695])
    rows = [
        ("Bayes-144 (PU Deconv)", "bayes144_pu_deconv",   NAVY),
        ("Bayes-144 (Frozen)",    "bayes144_frozen",      GREY),
        ("EPWM-Full (Adaptive)",  "epwm_full_adp",        TEAL),
        ("EPWM-Full (Fixed)",     "epwm_full_fix",        "#53A69E"),
        ("EPWM-Full (Replay)",    "epwm_full_replay",     "#89BDB8"),
        ("EPWM-NoSelfCal",        "epwm_no_self_cal_adp", BLUE),
        ("Flat Transformer",      "flat_transformer_adp", AMBER),
        ("Flat GRU",              "passive_gru_adp",      RUST),
    ]
    ys = np.arange(len(rows))[::-1]
    h = 0.36
    v_ns  = [100.0 * ec["noise_stale"]["methods"][k]["delayed_norm"] for _, k, _ in rows]
    v_ood = [100.0 * ec["combined_ood"]["methods"][k]["delayed_norm"] for _, k, _ in rows]

    ax2.axvline(0.0, lw=0.85, color=GREY, alpha=0.7)
    ax2.barh(ys + h / 2, v_ns,  height=h, color=[c for _, _, c in rows], alpha=0.92, label="noise_stale (ID)")
    ax2.barh(ys - h / 2, v_ood, height=h, color=[c for _, _, c in rows], alpha=0.40, hatch="///", edgecolor=NAVY, lw=0.45,
             label="combined_ood (unseen 4×4)")

    for y_i, vn, vo in zip(ys, v_ns, v_ood):
        ax2.text(max(vn, 0) + 1.8, y_i + h / 2, f"{vn:.1f}%", va="center", ha="left", fontsize=6.5, color=NAVY, weight="bold")
        ax2.text(max(vo, 0) + 1.8, y_i - h / 2, f"{vo:.1f}%", va="center", ha="left", fontsize=6.3, color=GREY)

    ax2.set_yticks(ys)
    ax2.set_yticklabels([lbl for lbl, _, _ in rows], fontsize=7.0)
    ax2.set(xlim=(0, 104), xlabel="Delayed-mixture normalized skill (%)")
    ax2.set_title("B  Ablation & neural-vs.-Bayes gap (3 seeds × 256)",
                  loc="left", weight="bold", fontsize=9.0, pad=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", alpha=0.22, color=GREY)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.3, framealpha=0.95)
    ax2.tick_params(labelsize=7.5)

    ci_ns = ec["noise_stale"]["paired_cis"]
    ci_oo = ec["combined_ood"]["paired_cis"]
    def _c(ci, k):
        return f"{ci[k]['mean']*100:+.1f} [{ci[k]['ci95'][0]*100:+.1f}, {ci[k]['ci95'][1]*100:+.1f}]"
    fig.text(0.068, 0.024,
             f"Development comparison. Noisy stale frames, full model vs flat Transformer {_c(ci_ns, 'epwm_full_minus_flat_tf')} pp; "
             f"vs the adapted reference {_c(ci_ns, 'epwm_full_minus_bayes_deconv')}; vs no calibration context {_c(ci_ns, 'epwm_full_minus_no_self_cal')} (not established).",
             fontsize=6.6, color=GREY)

    save(fig, "epwm_neural_vs_bayes")


def main():
    only42 = "--only-fig42" in sys.argv
    fig_epwm_online_and_remap()
    print("Generated paper/figures/epwm_online_and_remap.{pdf,png}")
    if not only42:
        fig_epwm_neural_vs_bayes()
        print("Generated paper/figures/epwm_neural_vs_bayes.{pdf,png}")


if __name__ == "__main__":
    main()
