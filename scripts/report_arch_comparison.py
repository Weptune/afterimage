"""Generate cross-architecture comparison figures and Markdown evidence report.

Reads 5-seed summaries from docs/evidence/arch-compare-20261208/ for all 4 families
(gru-baseline, blind-gru, transformer-blind, transformer-tagged), plus KV mitigation
(dev19) and unedited donor-swap dark re-emergence (dev20) summaries, and emits:
  - docs/evidence/arch-compare-20261208/arch_dark_reemergence.png
  - docs/evidence/arch-compare-20261208/kv_mitigation_comparison.png
  - docs/evidence/arch-compare-20261208/arch_summary_matrix.png
  - docs/evidence/arch-compare-20261208/overall_summary.json
  - docs/evidence/arch-compare-20261208/README.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVIDENCE_DIR = Path("docs/evidence/arch-compare-20261208")
FAMILIES = ("gru-baseline", "blind-gru", "transformer-blind", "transformer-tagged")
FAMILY_LABELS = {
    "gru-baseline": "GRU (teacher-forced)",
    "blind-gru": "GRU (blind-trained)",
    "transformer-blind": "Transformer (untagged)",
    "transformer-tagged": "Transformer (source-tagged, H2)",
}
FAMILY_COLORS = {
    "gru-baseline": "#4c78a8",
    "blind-gru": "#54a24b",
    "transformer-blind": "#e45756",
    "transformer-tagged": "#f58518",
}
POLICY_LABELS = {
    "standard": "Standard sliding KV",
    "provenance_mask": "Provenance attention mask",
    "kv_flush": "KV flush at recontact",
    "full_reset": "Full reset at recontact",
}
POLICY_COLORS = {
    "standard": "#e45756",
    "provenance_mask": "#2a9d8f",
    "kv_flush": "#4c78a8",
    "full_reset": "#72b7b2",
}
HORIZONS = [0, 1, 2, 4, 8, 12]


def _load(name: str) -> dict | None:
    p = EVIDENCE_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _seed_mean_se(per_seed_dict: dict[str, float]) -> tuple[float, float]:
    vals = np.array(list(per_seed_dict.values()), dtype=np.float64)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0


def plot_dark_reemergence(arch_data: dict[str, dict], donor_data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=180)
    hs = HORIZONS

    # Panel A: Synthetic stationary signed shift (p=0.0, dev17)
    ax = axes[0, 0]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    for fam in FAMILIES:
        if fam not in arch_data:
            continue
        dr_st = arch_data[fam]["overall"]["dark_reemergence"]["stationary"]
        means, ses = [], []
        for h in hs:
            m, se = _seed_mean_se(dr_st[str(h)]["p0_signed"]["per_seed"])
            means.append(m); ses.append(se)
        means, ses = np.array(means), np.array(ses)
        col = FAMILY_COLORS[fam]
        ax.plot(hs, means, marker="o", lw=2.0, color=col, label=FAMILY_LABELS[fam])
        ax.fill_between(hs, means - ses, means + ses, color=col, alpha=0.14)
    ax.set_title("A. Synthetic Dark Re-emergence (Stationary, p=0.0, dev17)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Signed latent shift (wall - no_wall)")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    # Panel B: Synthetic moving Brier harm (p=0.0, dev17)
    ax = axes[0, 1]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    for fam in FAMILIES:
        if fam not in arch_data:
            continue
        dr_mv = arch_data[fam]["overall"]["dark_reemergence"]["moving"]
        means, ses = [], []
        for h in hs:
            m, se = _seed_mean_se(dr_mv[str(h)]["p0_brier"]["per_seed"])
            means.append(m); ses.append(se)
        means, ses = np.array(means), np.array(ses)
        col = FAMILY_COLORS[fam]
        ax.plot(hs, means, marker="s", lw=2.0, color=col, label=FAMILY_LABELS[fam])
        ax.fill_between(hs, means - ses, means + ses, color=col, alpha=0.14)
    ax.set_title("B. Synthetic Moving Brier Harm (conflict - agree, p=0.0)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Brier harm (conflict - agree)")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    # Panel C: Unedited donor-swap Pearson r (stationary, dev20)
    ax = axes[1, 0]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    donor_specs = [
        ("gru-baseline", "GRU (teacher-forced)", "#4c78a8", "-", "o"),
        ("blind-gru", "GRU (blind-trained)", "#54a24b", "-", "o"),
        ("transformer-blind", "Transformer untagged (standard)", "#e45756", "-", "D"),
        ("transformer-tagged", "Transformer tagged (H2, standard)", "#f58518", "-", "s"),
        ("transformer-blind-provenance_mask", "Transformer untagged + prov. mask", "#2a9d8f", "--", "^"),
        ("transformer-blind-kv_flush", "Transformer untagged + KV flush", "#6c757d", ":", "v"),
    ]
    for key, lbl, col, ls, mk in donor_specs:
        if key not in donor_data:
            continue
        reg = donor_data[key]["regimes"]["stationary"]
        vals = [reg[str(h)]["pearson_r_mean"] for h in hs]
        ax.plot(hs, vals, marker=mk, lw=2.0, ls=ls, color=col, label=lbl)
    ax.set_title("C. Unedited Donor-Swap Correlation r (Pre vs Post, dev20)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Pearson r(donor_pre - own_pre, swap_h - own_h)")
    ax.set_xticks(hs)
    ax.set_ylim(-0.7, 1.05)
    ax.grid(alpha=0.25)

    # Panel D: Unedited donor-swap opposite-dream Brier harm (stationary, dev20)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    for key, lbl, col, ls, mk in donor_specs:
        if key not in donor_data:
            continue
        reg = donor_data[key]["regimes"]["stationary"]
        vals = [reg[str(h)]["opp_dream_brier_mean"] for h in hs]
        ax.plot(hs, vals, marker=mk, lw=2.0, ls=ls, color=col, label=lbl)
    ax.set_title("D. Unedited Opposite-Dream Brier Harm (swap - own, dev20)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Brier harm on opposite-dream pairs")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    handles_bot, labels_bot = axes[1, 0].get_legend_handles_labels()
    axes[0, 1].legend(handles_top, labels_top, loc="upper right", fontsize=8.2, framealpha=0.92)
    axes[1, 1].set_ylim(-0.08, 0.30)
    fig.legend(handles_bot, labels_bot, loc="lower center", ncol=3, fontsize=8.4, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Latent Afterimages Across Recurrent and Causal Transformer World Models (5 Seeds, [DEV])",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.075, 1, 0.955])
    fig.savefig(EVIDENCE_DIR / "arch_dark_reemergence.png", dpi=180)
    plt.close(fig)


def plot_kv_mitigation(kv_blind: dict | None, kv_tagged: dict | None) -> None:
    if kv_blind is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=180)
    hs = HORIZONS
    policies = ("standard", "provenance_mask", "kv_flush", "full_reset")

    # Panel A: transformer-blind adversarial dark re-emergence shift (stationary)
    ax = axes[0, 0]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    for pol in policies:
        vals = [kv_blind["policies"][pol]["stationary"][str(h)]["signed_shift_wall_mean"] for h in hs]
        ax.plot(hs, vals, marker="o", lw=2.0, color=POLICY_COLORS[pol], label=POLICY_LABELS[pol])
    ax.set_title("A. Untagged: Adversarial Shift (Stationary, dev19)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Signed latent shift (wall - no_wall)")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    # Panel B: transformer-blind unedited baseBrier (moving)
    ax = axes[0, 1]
    for pol in policies:
        vals = [kv_blind["policies"][pol]["moving"][str(h)]["base_brier_mean"] for h in hs]
        ax.plot(hs, vals, marker="s", lw=2.0, color=POLICY_COLORS[pol], label=POLICY_LABELS[pol])
    ax.set_title("B. Untagged: Unedited Wall Brier (Moving, lower=better)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Unedited base Brier score")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    # Panel C: transformer-blind unedited center RGB MSE (stationary)
    ax = axes[1, 0]
    for pol in policies:
        vals = [kv_blind["policies"][pol]["stationary"][str(h)]["base_decode_mse_center_mean"] * 1e3 for h in hs]
        ax.plot(hs, vals, marker="^", lw=2.0, color=POLICY_COLORS[pol], label=POLICY_LABELS[pol])
    ax.set_title("C. Untagged: Unedited Visual Error (Stationary, lower=better)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Unedited center RGB MSE (x 10^-3)")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    # Panel D: transformer-tagged adversarial shift (stationary) if available, else moving shift of blind
    ax = axes[1, 1]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    if kv_tagged is not None:
        for pol in policies:
            vals = [kv_tagged["policies"][pol]["stationary"][str(h)]["signed_shift_wall_mean"] for h in hs]
            ax.plot(hs, vals, marker="D", lw=2.0, color=POLICY_COLORS[pol], label=POLICY_LABELS[pol])
        ax.set_title("D. Tagged (H2): Adversarial Shift (Stationary, dev19)")
        ax.set_ylabel("Signed latent shift (wall - no_wall)")
    else:
        for pol in policies:
            vals = [kv_blind["policies"][pol]["moving"][str(h)]["signed_shift_wall_mean"] for h in hs]
            ax.plot(hs, vals, marker="D", lw=2.0, color=POLICY_COLORS[pol], label=POLICY_LABELS[pol])
        ax.set_title("D. Untagged: Adversarial Shift (Moving, dev19)")
        ax.set_ylabel("Signed latent shift (wall - no_wall)")
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_xticks(hs)
    ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Inference-Time KV Provenance Policies Eliminate Afterimages and Improve Unedited Accuracy (5 Seeds, dev19)",
                 fontsize=12.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(EVIDENCE_DIR / "kv_mitigation_comparison.png", dpi=180)
    plt.close(fig)


def plot_summary_matrix(arch_data: dict[str, dict]) -> None:
    fams = [f for f in FAMILIES if f in arch_data]
    if not fams:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=180)
    x = np.arange(len(fams))
    short_map = {
        "gru-baseline": "GRU\n(baseline)",
        "blind-gru": "GRU\n(blind)",
        "transformer-blind": "Transformer\n(untagged)",
        "transformer-tagged": "Transformer\n(tagged, H2)",
    }
    short = [short_map[f] for f in fams]
    cols = [FAMILY_COLORS[f] for f in fams]

    # Panel A: Blind wall ranking & natural precontact AUC
    ax = axes[0]
    w = 0.35
    pair_acc = [arch_data[f]["overall"]["paired_blind_acc_mean"] for f in fams]
    nat_auc = [arch_data[f]["overall"]["natural_pre_auc"] for f in fams]
    ax.bar(x - w / 2, pair_acc, w, color=cols, alpha=0.9, label="Paired blind acc")
    ax.bar(x + w / 2, nat_auc, w, color=cols, alpha=0.45, hatch="//", edgecolor="#333333", label="Natural pre AUC")
    ax.axhline(0.5, color="#666666", lw=0.9, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylim(0.4, 0.85)
    ax.set_ylabel("Accuracy / AUC")
    ax.set_title("A. Blind Spatial Memory")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Immediate recontact carryover (direct, partial, blank SNR=0)
    ax = axes[1]
    w = 0.25
    d0 = [arch_data[f]["overall"]["matched_p0_direct_signed"]["mean"] for f in fams]
    p0 = [arch_data[f]["overall"]["matched_p0_partial_signed"]["mean"] for f in fams]
    s0 = [arch_data[f]["overall"]["snr0_signed"]["mean"] for f in fams]
    ax.bar(x - w, d0, w, color="#4c78a8", label="Direct (h=0)")
    ax.bar(x, p0, w, color="#e45756", label="Partial (1-step)")
    ax.bar(x + w, s0, w, color="#bab0ac", label="Blank fog (SNR=0)")
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Signed latent shift (p=0.0)")
    ax.set_title("B. Immediate Recontact Carryover (dev16)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Natural false-dream correction error (k=1 vs k=4)
    ax = axes[2]
    w = 0.35
    k1 = [arch_data[f]["overall"]["natural_false_k1_wrong"] for f in fams]
    k4 = [arch_data[f]["overall"]["natural_false_k4_wrong"] for f in fams]
    ax.bar(x - w / 2, k1, w, color="#f58518", label="After 1 real frame")
    ax.bar(x + w / 2, k4, w, color="#2a9d8f", label="After 4 real frames")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylim(0.0, 0.25)
    ax.set_ylabel("Fraction still wrong on natural false dreams")
    ax.set_title("C. Natural False-Dream Correction (dev18)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Comparative Architecture Baseline Benchmarks (5 Seeds Each, [DEV])", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EVIDENCE_DIR / "arch_summary_matrix.png", dpi=180)
    plt.close(fig)


def plot_attention_mass(attn_data: dict | None) -> None:
    if attn_data is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180, sharey=True)
    hs = [1, 2, 4, 8, 12]
    x = np.arange(len(hs))
    buckets = ("recontact_obs", "pre_observed", "post_imagined", "stale_imagined")
    b_labels = {
        "recontact_obs": "Fresh recontact obs (t=16)",
        "pre_observed": "Pre-gap obs (0..3)",
        "post_imagined": "Post-recontact dark (17..)",
        "stale_imagined": "Stale pre-recontact dream (4..15)",
    }
    b_colors = {
        "recontact_obs": "#2a9d8f",
        "pre_observed": "#4c78a8",
        "post_imagined": "#72b7b2",
        "stale_imagined": "#e45756",
    }
    for ax, (fam, title) in zip(
        axes,
        (("transformer-blind", "A. Transformer (untagged) — Layer 1 Attention"),
         ("transformer-tagged", "B. Transformer (source-tagged, H2) — Layer 1 Attention")),
    ):
        if fam not in attn_data:
            continue
        l1 = attn_data[fam]["mean"]["1"]
        bottom = np.zeros(len(hs))
        for b in buckets:
            vals = np.array([l1[str(h)][b] for h in hs]) * 100.0
            ax.bar(x, vals, width=0.58, bottom=bottom, color=b_colors[b], label=b_labels[b], edgecolor="white", lw=0.6)
            for xi, v, bt in zip(x, vals, bottom):
                if v >= 10.0:
                    ax.text(xi, bt + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            bottom += vals
        ax.set_xticks(x); ax.set_xticklabels([f"h={h}" for h in hs])
        ax.set_xlabel("Post-recontact dark steps (h)")
        ax.set_ylim(0, 102)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Mean softmax attention mass (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Why Soft Source Tags Fail: 70-80% of Post-Recontact Attention Still Targets Stale Dream Tokens (5 Seeds, dev17)",
                 fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.11, 1, 0.93])
    fig.savefig(EVIDENCE_DIR / "attention_mass_mechanism.png", dpi=180)
    plt.close(fig)


def plot_scaling_and_redark(
    attn_data: dict | None,
    donor_data: dict[str, dict],
    scale_data: dict[str, dict],
) -> None:
    if attn_data is None or not scale_data:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0), dpi=180)

    # Panel A: Layer-0 vs Layer-1 Recontact vs Stale Attention at h=4 across all 3 Transformer families
    ax = axes[0, 0]
    fams3 = [f for f in ("transformer-blind", "transformer-tagged", "transformer-tagged-redark") if f in attn_data]
    x = np.arange(len(fams3))
    w = 0.20
    l0_rec = [attn_data[f]["mean"]["0"]["4"]["recontact_obs"] * 100 for f in fams3]
    l0_st = [attn_data[f]["mean"]["0"]["4"]["stale_imagined"] * 100 for f in fams3]
    l1_rec = [attn_data[f]["mean"]["1"]["4"]["recontact_obs"] * 100 for f in fams3]
    l1_st = [attn_data[f]["mean"]["1"]["4"]["stale_imagined"] * 100 for f in fams3]
    ax.bar(x - 1.5 * w, l0_rec, w, color="#2a9d8f", label="L0 recontact obs")
    ax.bar(x - 0.5 * w, l0_st, w, color="#f4a261", label="L0 stale dream")
    ax.bar(x + 0.5 * w, l1_rec, w, color="#264653", label="L1 recontact obs")
    ax.bar(x + 1.5 * w, l1_st, w, color="#e45756", label="L1 stale dream")
    lbls = ["Untagged", "Tagged (H2)", "Tagged + Redark"]
    ax.set_xticks(x); ax.set_xticklabels(lbls[:len(fams3)], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Softmax attention mass at h=4 (%)")
    ax.set_title("A. L0 Learns Recontact Under Redark; L1 Stays Locked on Stale")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Blind-gap scaling law (h=2 shift vs blind in {2,4,8,12}, dev21)
    ax = axes[0, 1]
    gaps = [2, 4, 8, 12]
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    specs_b = [
        ("transformer-blind", "Untagged (standard)", "#e45756", "-", "o", "std_h2_shift"),
        ("transformer-tagged", "Tagged H2 (standard)", "#f58518", "-", "s", "std_h2_shift"),
        ("transformer-tagged-redark", "Tagged + Redark (standard)", "#8c564b", "-", "D", "std_h2_shift"),
        ("transformer-blind", "Untagged + KV flush", "#4c78a8", "--", "^", "fl_h2_shift"),
    ]
    for fk, lbl, col, ls, mk, key in specs_b:
        if fk not in scale_data:
            continue
        vals = [scale_data[fk]["gaps"][str(g)].get(key) for g in gaps]
        if any(v is None for v in vals):
            continue
        ax.plot(gaps, vals, marker=mk, lw=2.0, ls=ls, color=col, label=lbl)
    ax.set_xticks(gaps)
    ax.set_xlabel("Pre-recontact blind gap length (steps)")
    ax.set_ylabel("Signed latent shift at h=2")
    ax.set_title("B. Afterimages Scale Monotonically with Blind-Gap Length (dev21)")
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel C: Short-gap odometry trade-off (unedited h=4 baseBrier vs blind, dev21)
    ax = axes[1, 0]
    if "transformer-blind" in scale_data:
        gd = scale_data["transformer-blind"]["gaps"]
        ax.plot(gaps, [gd[str(g)]["std_h4_base_brier"] for g in gaps], marker="o", lw=2.0, color="#e45756", label="Standard sliding KV")
        ax.plot(gaps, [gd[str(g)]["pm_h4_base_brier"] for g in gaps], marker="^", lw=2.0, color="#2a9d8f", label="Provenance mask (odometry gap at b=2..8)")
        if gd["2"].get("fl_h4_base_brier") is not None:
            ax.plot(gaps, [gd[str(g)]["fl_h4_base_brier"] for g in gaps], marker="s", lw=2.2, color="#4c78a8", label="KV flush (dominates all gap lengths)")
    ax.set_xticks(gaps)
    ax.set_ylim(0.095, 0.238)
    ax.set_xlabel("Pre-recontact blind gap length (steps)")
    ax.set_ylabel("Unedited h=4 base Brier (lower=better)")
    ax.set_title("C. Short-Gap Odometry Trade-Off: KV Flush Beats Mid-Masking")
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel D: Unedited donor-swap r across all 3 Transformer families + kv_flush (dev20)
    ax = axes[1, 1]
    hs = HORIZONS
    ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
    d_specs = [
        ("transformer-blind", "Untagged (standard)", "#e45756", "-", "o"),
        ("transformer-tagged", "Tagged H2 (standard)", "#f58518", "-", "s"),
        ("transformer-tagged-redark", "Tagged + Redark (standard)", "#8c564b", "-", "D"),
        ("transformer-blind-kv_flush", "Untagged + KV flush", "#4c78a8", "--", "^"),
        ("blind-gru", "Blind-trained GRU", "#54a24b", ":", "v"),
    ]
    for dk, lbl, col, ls, mk in d_specs:
        if dk not in donor_data:
            continue
        reg = donor_data[dk]["regimes"]["stationary"]
        ax.plot(hs, [reg[str(h)]["pearson_r_mean"] for h in hs], marker=mk, lw=2.0, ls=ls, color=col, label=lbl)
    ax.set_xticks(hs)
    ax.set_ylim(-0.7, 1.05)
    ax.set_xlabel("Post-recontact dark steps (h)")
    ax.set_ylabel("Pearson r (donor_pre - own_pre vs swap_h - own_h)")
    ax.set_title("D. Re-Darkening Curriculum Helps Soft Tags but Still Leaks (dev20)")
    ax.legend(fontsize=7.6, loc="center", bbox_to_anchor=(0.47, 0.45), framealpha=0.94)
    ax.grid(alpha=0.25)

    fig.suptitle("Mechanistic Scaling Law, Odometry Trade-Off, and Re-Darkening Curriculum (25 Models, [DEV])",
                 fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(EVIDENCE_DIR / "scaling_and_redark_mechanism.png", dpi=180)
    plt.close(fig)


def write_report(arch_data: dict[str, dict], donor_data: dict[str, dict],
                 kv_blind: dict | None, kv_tagged: dict | None,
                 attn_data: dict | None = None,
                 kv_redark: dict | None = None,
                 scale_data: dict[str, dict] | None = None) -> None:
    lines = [
        "# Cross-Architecture Comparison: Recurrent vs. Causal Transformer World Models [DEV]",
        "",
        "All results below are from **development cohorts only** (`1600000+`, `dev16=1930000+`, `dev17=1940000+`, "
        "`dev18=1950000+`, `dev19=1960000+`, `dev20=1970000+`), verified 100% map-fingerprint disjoint from all prior "
        "development splits and from reserved final cohorts A (`2000000+`) and B (`3000000+`).",
        "",
        "## 1. Unified Five-Seed Benchmark Across Four Model Families (20 Trained Models)",
        "",
        "| Family | Pair Blind Acc (`1600000+`) | Nat. Pre AUC (`dev18`) | Direct `p=0` Shift (`dev16`) | Partial `p=0` Shift (`dev16`) | Blank `SNR=0` Shift (`dev16`) | Dark Stat `h=2` Shift (`dev17`) | Dark Stat `h=4` Brier (`dev17`) | Dark Mov `h=4` Shift / RGB (`dev17`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam in FAMILIES:
        if fam not in arch_data:
            continue
        o = arch_data[fam]["overall"]
        ds2 = o["dark_reemergence"]["stationary"]["2"]
        ds4 = o["dark_reemergence"]["stationary"]["4"]
        dm4 = o["dark_reemergence"]["moving"]["4"]
        lines.append(
            f"| `{fam}` | {o['paired_blind_acc_mean']:.3f} ({o['paired_blind_pos_seeds']}/5) "
            f"| {o['natural_pre_auc']:.3f} "
            f"| {o['matched_p0_direct_signed']['mean']:+.4f} ({o['matched_p0_direct_signed']['pos_ci_seeds']}/5) "
            f"| {o['matched_p0_partial_signed']['mean']:+.4f} ({o['matched_p0_partial_signed']['pos_ci_seeds']}/5) "
            f"| {o['snr0_signed']['mean']:+.5f} ({o['snr0_signed']['pos_ci_seeds']}/5) "
            f"| {ds2['p0_signed']['mean']:+.4f} ({ds2['p0_signed']['pos_ci_seeds']}/5) "
            f"| {ds4['p0_brier']['mean']:+.4f} ({ds4['p0_brier']['pos_ci_seeds']}/5) "
            f"| {dm4['p0_signed']['mean']:+.4f} ({dm4['p0_signed']['pos_ci_seeds']}/5) / {dm4['p0_rgb']['mean']:+.5f} ({dm4['p0_rgb']['pos_ci_seeds']}/5) |"
        )

    lines += [
        "",
        "## 2. Unedited Donor-Swap Dark Re-emergence (Zero Synthetic Edits, `dev20`, 100 Independent Pairs)",
        "",
        "| Family / Policy | Stat `h=0` `r` / `transfer` | Stat `h=2` `r` / `transfer` | Stat `h=2` Opp-Dream `dBrier` | Stat `h=4` `r` / `transfer` | Stat `h=4` Opp-Dream `dBrier` | Mov `h=4` `r` / Opp-Dream `dBrier` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("gru-baseline", "blind-gru", "transformer-blind", "transformer-tagged",
                "transformer-tagged-redark", "transformer-blind-provenance_mask", "transformer-blind-kv_flush"):
        if key not in donor_data:
            continue
        st = donor_data[key]["regimes"]["stationary"]
        mv = donor_data[key]["regimes"]["moving"]
        lines.append(
            f"| `{key}` | {st['0']['pearson_r_mean']:+.3f} / {st['0']['directional_transfer_mean']:+.4f} ({st['0']['directional_transfer_pos_ci']}/5) "
            f"| {st['2']['pearson_r_mean']:+.3f} / {st['2']['directional_transfer_mean']:+.4f} ({st['2']['directional_transfer_pos_ci']}/5) "
            f"| {st['2']['opp_dream_brier_mean']:+.4f} ({st['2']['opp_dream_brier_pos_ci']}/5) "
            f"| {st['4']['pearson_r_mean']:+.3f} / {st['4']['directional_transfer_mean']:+.4f} ({st['4']['directional_transfer_pos_ci']}/5) "
            f"| {st['4']['opp_dream_brier_mean']:+.4f} ({st['4']['opp_dream_brier_pos_ci']}/5) "
            f"| {mv['4']['pearson_r_mean']:+.3f} / {mv['4']['opp_dream_brier_mean']:+.4f} ({mv['4']['opp_dream_brier_pos_ci']}/5) |"
        )

    if kv_blind is not None:
        lines += [
            "",
            "## 3. Inference-Time KV Provenance Policies (`dev19`, 100 Fresh Worlds, 5 Seeds)",
            "",
            "| Model & Policy | Stat `h=4` Adv. Shift | Stat `h=4` Brier `C-A` | Stat `h=4` Unedited AUC / Brier | Stat `h=12` Unedited Center RGB | Mov `h=8` Unedited AUC / Brier | Stat `h=4` Off-Heading Brier |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for fam_lbl, kv_d in (("transformer-blind", kv_blind), ("transformer-tagged", kv_tagged), ("transformer-tagged-redark", kv_redark)):
            if kv_d is None:
                continue
            for pol in ("standard", "provenance_mask", "kv_flush", "full_reset"):
                s4 = kv_d["policies"][pol]["stationary"]["4"]
                s12 = kv_d["policies"][pol]["stationary"]["12"]
                m8 = kv_d["policies"][pol]["moving"]["8"]
                lines.append(
                    f"| `{fam_lbl}` / `{pol}` "
                    f"| {s4['signed_shift_wall_mean']:+.4f} ({s4['signed_shift_wall_pos_ci']}/5) "
                    f"| {s4['brier_ca_mean']:+.4f} ({s4['brier_ca_pos_ci']}/5) "
                    f"| {s4['base_auc_mean']:.3f} / {s4['base_brier_mean']:.4f} "
                    f"| {s12['base_decode_mse_center_mean']:.5f} "
                    f"| {m8['base_auc_mean']:.3f} / {m8['base_brier_mean']:.4f} "
                    f"| {s4['base_off_brier_mean']:.4f} |"
                )

    if attn_data is not None:
        lines += [
            "",
            "## 4. Direct Softmax Attention-Mass Mechanism (`dev17`, 5 Seeds)",
            "",
            "Mean fraction of softmax attention mass from the final query token onto each provenance bucket during post-recontact darkness (`stationary`):",
            "",
            "| Model & Layer | `h=1` Stale / Recontact | `h=2` Stale / Recontact | `h=4` Stale / Recontact | `h=8` Stale / Recontact |",
            "|---|---:|---:|---:|---:|",
        ]
        for fam in ("transformer-blind", "transformer-tagged", "transformer-tagged-redark"):
            if fam not in attn_data:
                continue
            for li in ("0", "1"):
                row = attn_data[fam]["mean"][li]
                lines.append(
                    f"| `{fam}` L{li} "
                    f"| {row['1']['stale_imagined']*100:.1f}% / {row['1']['recontact_obs']*100:.1f}% "
                    f"| {row['2']['stale_imagined']*100:.1f}% / {row['2']['recontact_obs']*100:.1f}% "
                    f"| {row['4']['stale_imagined']*100:.1f}% / {row['4']['recontact_obs']*100:.1f}% "
                    f"| {row['8']['stale_imagined']*100:.1f}% / {row['8']['recontact_obs']*100:.1f}% |"
                )

    if scale_data:
        lines += [
            "",
            "## 5. Blind-Gap Scaling Law & Short-Gap Odometry Trade-Off (`dev21`, `blind ∈ {2,4,8,12}`, 5 Seeds)",
            "",
            "| Model | `blind` | L1 Stale Mass (`h=2`) | `h=2` Shift (`std` / `pmask` / `flush`) | `h=4` Unedited `baseBrier` (`std` / `pmask` / `flush`) |",
            "|---|---:|---:|---:|---:|",
        ]
        for fam in ("transformer-blind", "transformer-tagged", "transformer-tagged-redark"):
            if fam not in scale_data:
                continue
            for g in (2, 4, 8, 12):
                r = scale_data[fam]["gaps"][str(g)]
                fl_s = f"{r['fl_h2_shift']:+.4f} ({r['fl_h2_pos_ci']}/5)" if r.get("fl_h2_shift") is not None else "—"
                fl_b = f"{r['fl_h4_base_brier']:.4f}" if r.get("fl_h4_base_brier") is not None else "—"
                lines.append(
                    f"| `{fam}` | {g} | {r['l1_stale_attn_h2']*100:.1f}% "
                    f"| {r['std_h2_shift']:+.4f} ({r['std_h2_pos_ci']}/5) / {r['pm_h2_shift']:+.4f} ({r['pm_h2_pos_ci']}/5) / {fl_s} "
                    f"| {r['std_h4_base_brier']:.4f} / {r['pm_h4_base_brier']:.4f} / {fl_b} |"
                )

    lines += [
        "",
        "## Figures",
        "",
        "![Dark Re-emergence Across Architectures](arch_dark_reemergence.png)",
        "",
        "![KV Provenance Mitigation Benchmark](kv_mitigation_comparison.png)",
        "",
        "![Attention Mass Mechanism](attention_mass_mechanism.png)",
        "",
        "![Scaling Law, Odometry Trade-Off, and Re-Darkening Curriculum](scaling_and_redark_mechanism.png)",
        "",
        "![Baseline Architecture Benchmarks](arch_summary_matrix.png)",
        "",
    ]
    (EVIDENCE_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    arch_data = {f: d for f in FAMILIES if (d := _load(f"{f}.json")) is not None}
    donor_keys = (
        "gru-baseline", "blind-gru", "transformer-blind", "transformer-tagged",
        "transformer-tagged-redark",
        "transformer-blind-provenance_mask", "transformer-blind-kv_flush",
    )
    donor_data = {k: d for k in donor_keys if (d := _load(f"unedited-donor-{k}.json")) is not None}
    kv_blind = _load("kv-mitigation-transformer-blind.json")
    kv_tagged = _load("kv-mitigation-transformer-tagged.json")
    kv_redark = _load("kv-mitigation-transformer-tagged-redark.json")
    attn_data = _load("attention-mass.json")
    scale_data = {
        f: d for f in ("transformer-blind", "transformer-tagged", "transformer-tagged-redark")
        if (d := _load(f"blind-gap-scaling-{f}.json")) is not None
    }

    plot_dark_reemergence(arch_data, donor_data)
    plot_kv_mitigation(kv_blind, kv_tagged)
    plot_attention_mass(attn_data)
    plot_scaling_and_redark(attn_data, donor_data, scale_data)
    plot_summary_matrix(arch_data)
    write_report(arch_data, donor_data, kv_blind, kv_tagged, attn_data, kv_redark, scale_data)

    overall = {
        "families_loaded": sorted(arch_data.keys()),
        "donor_loaded": sorted(donor_data.keys()),
        "kv_blind_loaded": kv_blind is not None,
        "kv_tagged_loaded": kv_tagged is not None,
    }
    (EVIDENCE_DIR / "overall_summary.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    print("Generated cross-architecture figures and README:", json.dumps(overall))


if __name__ == "__main__":
    main()
