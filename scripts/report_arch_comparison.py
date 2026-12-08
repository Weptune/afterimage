"""Generate minimalist, publication-grade cross-architecture figures and evidence report.

Reads 5-seed summaries from docs/evidence/arch-compare-20261208/ and emits crisp
220-DPI PNG + SVG figures with direct labels, clean axes, and minimal visual clutter:
  - arch_dark_reemergence.{png,svg}
  - kv_mitigation_comparison.{png,svg}
  - attention_mass_mechanism.{png,svg}
  - scaling_and_redark_mechanism.{png,svg}
  - recontact_phase_boundary.{png,svg}
  - arch_summary_matrix.{png,svg}
  - overall_summary.json
  - README.md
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
TX_FAMILIES = ("transformer-blind", "transformer-tagged", "transformer-tagged-redark")
HORIZONS = [0, 1, 2, 4, 8, 12]

# Curated restrained editorial palette (harmonized with website/afterimage.html)
C_INK = "#181b20"
C_MUTED = "#6b7280"
C_SPINE = "#d0d5dd"
C_GRID = "#eef0f4"

PAL = {
    "gru-baseline": "#7a8699",
    "blind-gru": "#36855b",
    "transformer-blind": "#c93b3b",
    "transformer-tagged": "#d47920",
    "transformer-tagged-redark": "#7d4e8d",
    "standard": "#c93b3b",
    "provenance_mask": "#1f8a7a",
    "kv_flush": "#2563a8",
    "full_reset": "#6aa5d6",
    "obs": "#2e9e7e",
    "stale": "#c93b3b",
    "recontact": "#2d92c4",
    "dark": "#94a0b2",
}

SHORT_FAM = {
    "gru-baseline": "GRU",
    "blind-gru": "Blind-GRU",
    "transformer-blind": "Untagged",
    "transformer-tagged": "Tagged",
    "transformer-tagged-redark": "Tagged+Redark",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_INK,
        "axes.titlecolor": C_INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 10,
        "axes.labelsize": 9.2,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "svg.fonttype": "none",
    })


def _clean_ax(ax, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.tick_params(length=3, width=0.7, color=C_SPINE)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)


def _save(fig, stem: str) -> None:
    fig.savefig(EVIDENCE_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.14)
    svg_path = EVIDENCE_DIR / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    web_figs = Path("website/figs")
    if web_figs.exists():
        (web_figs / f"{stem}.svg").write_bytes(svg_path.read_bytes())
    plt.close(fig)


def _load(name: str) -> dict | None:
    p = EVIDENCE_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _place_direct_labels(ax, items: list[tuple[float, str, str]], x_pos: float, min_gap: float) -> None:
    """Place right-margin labels with collision-free vertical spacing."""
    if not items:
        return
    ordered = sorted(items, key=lambda t: t[0])
    ys = [t[0] for t in ordered]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    for (_, txt, col), y in zip(ordered, ys):
        ax.text(x_pos, y, txt, color=col, fontsize=8.2, fontweight="medium", va="center", ha="left")


def plot_dark_reemergence(donor_data: dict[str, dict]) -> None:
    if not donor_data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
    hs = HORIZONS
    specs = [
        ("transformer-blind", "Untagged", PAL["transformer-blind"], "-", "o", 2.2),
        ("transformer-tagged", "Tagged (H2)", PAL["transformer-tagged"], "-", "s", 1.9),
        ("transformer-tagged-redark", "Tagged+Redark", PAL["transformer-tagged-redark"], "-", "D", 1.9),
        ("transformer-blind-provenance_mask", "Prov. mask", PAL["provenance_mask"], "--", "^", 1.6),
        ("transformer-l0gate", "L0-Gate (native)", "#15803d", "-", "P", 2.2),
        ("blind-gru", "Blind-GRU", PAL["gru-baseline"], ":", "o", 1.7),
        ("transformer-blind-kv_flush", "KV flush", PAL["kv_flush"], "--", "v", 1.8),
    ]

    # Panel A: Pearson r
    ax = axes[0]
    _clean_ax(ax)
    ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":", zorder=1)
    lbls_a = []
    for key, lbl, col, ls, mk, lw in specs:
        if key not in donor_data:
            continue
        reg = donor_data[key]["regimes"]["stationary"]
        vals = [reg[str(h)]["pearson_r_mean"] for h in hs]
        ax.plot(hs, vals, color=col, ls=ls, marker=mk, markersize=4.2, lw=lw, zorder=3)
        lbls_a.append((vals[-1], lbl, col))
    _place_direct_labels(ax, lbls_a, 12.35, min_gap=0.115)
    ax.set_title("Unedited donor-swap correlation (dev20)", loc="left")
    ax.set_xlabel("Dark steps after recontact (h)")
    ax.set_ylabel("Pre-vs-post correlation r")
    ax.set_xticks(hs)
    ax.set_xlim(-0.3, 15.6)
    ax.set_ylim(-0.68, 1.02)

    # Panel B: Opposite-dream Brier harm
    ax = axes[1]
    _clean_ax(ax)
    ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":", zorder=1)
    lbls_b = []
    for key, lbl, col, ls, mk, lw in specs:
        if key not in donor_data:
            continue
        reg = donor_data[key]["regimes"]["stationary"]
        vals = [reg[str(h)]["opp_dream_brier_mean"] for h in hs]
        ax.plot(hs, vals, color=col, ls=ls, marker=mk, markersize=4.2, lw=lw, zorder=3)
        lbls_b.append((vals[-1], lbl, col))
    _place_direct_labels(ax, lbls_b, 12.35, min_gap=0.028)
    ax.set_title("Opposite-dream Brier harm (dev20)", loc="left")
    ax.set_xlabel("Dark steps after recontact (h)")
    ax.set_ylabel("ΔBrier (swap − own)")
    ax.set_xticks(hs)
    ax.set_xlim(-0.3, 15.6)
    ax.set_ylim(-0.085, 0.305)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "arch_dark_reemergence")


def plot_kv_mitigation(kv_blind: dict | None, kv_tagged: dict | None, kv_redark: dict | None) -> None:
    if kv_blind is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.85))
    hs = HORIZONS
    policies = (
        ("standard", "Standard", PAL["standard"], "-", "o"),
        ("provenance_mask", "Prov. mask", PAL["provenance_mask"], "--", "^"),
        ("kv_flush", "KV flush", PAL["kv_flush"], "-", "s"),
        ("full_reset", "Full reset", PAL["full_reset"], ":", "d"),
    )

    # Panel A: Adversarial shift (untagged, stationary)
    ax = axes[0]
    _clean_ax(ax)
    ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
    lbls = []
    for pol, lbl, col, ls, mk in policies:
        vals = [kv_blind["policies"][pol]["stationary"][str(h)]["signed_shift_wall_mean"] for h in hs]
        ax.plot(hs, vals, color=col, ls=ls, marker=mk, markersize=4.0, lw=2.0)
        lbls.append((vals[-1], lbl, col))
    _place_direct_labels(ax, lbls, 12.35, min_gap=0.012)
    ax.set_title("Adversarial shift (untagged)", loc="left")
    ax.set_xlabel("Dark steps (h)")
    ax.set_ylabel("Signed shift (wall − no-wall)")
    ax.set_xticks(hs)
    ax.set_xlim(-0.3, 15.8)
    ax.set_ylim(-0.036, 0.098)

    # Panel B: Unedited moving baseBrier
    ax = axes[1]
    _clean_ax(ax)
    lbls_b = []
    for pol, lbl, col, ls, mk in policies:
        vals = [kv_blind["policies"][pol]["moving"][str(h)]["base_brier_mean"] for h in hs]
        ax.plot(hs, vals, color=col, ls=ls, marker=mk, markersize=4.0, lw=2.0)
        lbls_b.append((vals[-1], lbl, col))
    _place_direct_labels(ax, lbls_b, 12.35, min_gap=0.011)
    ax.set_title("Unedited moving error (lower = better)", loc="left")
    ax.set_xlabel("Dark steps (h)")
    ax.set_ylabel("Base Brier score")
    ax.set_xticks(hs)
    ax.set_xlim(-0.3, 15.8)

    # Panel C: h=4 shift across all 3 Transformer families
    ax = axes[2]
    _clean_ax(ax)
    ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
    fams_avail = [(lbl, d) for lbl, d in (
        ("Untagged", kv_blind), ("Tagged", kv_tagged), ("Redark", kv_redark)
    ) if d is not None]
    x = np.arange(len(fams_avail))
    w = 0.24
    for j, (pol, lbl, col) in enumerate((
        ("standard", "Standard", PAL["standard"]),
        ("provenance_mask", "Prov. mask", PAL["provenance_mask"]),
        ("kv_flush", "KV flush", PAL["kv_flush"]),
    )):
        vals = [d["policies"][pol]["stationary"]["4"]["signed_shift_wall_mean"] for _, d in fams_avail]
        bars = ax.bar(x + (j - 1) * w, vals, width=w * 0.9, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            if v > 0.02:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.8, color=C_MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in fams_avail])
    ax.set_title("Dark shift at h = 4 (dev19)", loc="left")
    ax.set_ylabel("Signed shift (wall − no-wall)")
    ax.set_ylim(-0.038, 0.135)
    ax.legend(loc="upper right", ncol=1, handlelength=1.1)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "kv_mitigation_comparison")


def plot_attention_and_ablation(attn_data: dict | None, ablat_data: dict | None) -> None:
    if attn_data is None:
        return
    has_ab = ablat_data is not None and "transformer-blind" in ablat_data
    ncols = 2 if has_ab else 1
    fig, axes = plt.subplots(1, ncols, figsize=(11.4 if has_ab else 6.0, 4.0))
    if not has_ab:
        axes = [axes]

    # Panel A: Stacked attention mass at h=4 for L0 vs L1 across all 3 families
    ax = axes[0]
    _clean_ax(ax)
    fams = [f for f in TX_FAMILIES if f in attn_data]
    bars_x = []
    bars_lbl = []
    vals_by_bucket = {b: [] for b in ("recontact_obs", "pre_observed", "post_imagined", "stale_imagined")}
    pos = 0.0
    bar_fam = {"transformer-blind": "Untagged", "transformer-tagged": "Tagged", "transformer-tagged-redark": "Redark"}
    for f in fams:
        for li in ("0", "1"):
            row = attn_data[f]["mean"][li]["4"]
            for b in vals_by_bucket:
                vals_by_bucket[b].append(row[b] * 100.0)
            bars_x.append(pos)
            bars_lbl.append(f"{bar_fam[f]}\nL{li}")
            pos += 1.0
        pos += 0.55

    bars_x = np.array(bars_x)
    bottom = np.zeros(len(bars_x))
    for b, lbl, col in (
        ("recontact_obs", "Recontact", PAL["recontact"]),
        ("pre_observed", "Pre-obs", PAL["obs"]),
        ("post_imagined", "Dark", PAL["dark"]),
        ("stale_imagined", "Stale dream", PAL["stale"]),
    ):
        arr = np.array(vals_by_bucket[b])
        ax.bar(bars_x, arr, width=0.72, bottom=bottom, color=col, edgecolor="#ffffff", lw=0.7, label=lbl, zorder=3)
        for xi, v, bt in zip(bars_x, arr, bottom):
            if v >= 13.0:
                ax.text(xi, bt + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="#ffffff",
                        fontsize=7.8, fontweight="semibold")
        bottom += arr
    ax.set_xticks(bars_x)
    ax.set_xticklabels(bars_lbl, fontsize=7.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Softmax attention mass at h = 4 (%)")
    ax.set_title("Layer-0 vs. Layer-1 attention mass (dev17)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, handlelength=1.0, columnspacing=1.1)

    # Panel B: Causal Layer-0 vs Layer-1 & logit-bias alpha ablation
    if has_ab:
        ax = axes[1]
        _clean_ax(ax)
        ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
        cfgs = ["alpha_0.0", "alpha_1.0", "alpha_2.0", "alpha_4.0", "alpha_8.0", "alpha_inf"]
        x_lbls = ["0", "−1", "−2", "−4", "−8", "−∞"]
        xs = np.arange(len(cfgs))
        for f, lbl, col, mk in (
            ("transformer-blind", "Untagged", PAL["transformer-blind"], "o"),
            ("transformer-tagged", "Tagged", PAL["transformer-tagged"], "s"),
            ("transformer-tagged-redark", "Tagged+Redark", PAL["transformer-tagged-redark"], "D"),
        ):
            if f not in ablat_data:
                continue
            ys = [ablat_data[f]["configs"][k]["shift_mean"] for k in cfgs]
            ax.plot(xs, ys, color=col, marker=mk, markersize=4.5, lw=2.0, label=lbl, zorder=3)
            if f == "transformer-blind":
                y_l0 = ablat_data[f]["configs"]["mask_L0_only"]["shift_mean"]
                y_l1 = ablat_data[f]["configs"]["mask_L1_only"]["shift_mean"]
                ax.scatter([5], [y_l0], color=PAL["obs"], marker="^", s=54, zorder=5)
                ax.scatter([5], [y_l1], color=PAL["kv_flush"], marker="v", s=54, zorder=5)
                ax.text(4.85, y_l0 + 0.015, f"Mask L0 only ({y_l0:+.3f})", ha="right", fontsize=7.8, fontweight="medium", color=PAL["obs"])
                ax.text(4.85, y_l1 + 0.008, f"Mask L1 only ({y_l1:+.3f})", ha="right", fontsize=7.8, fontweight="medium", color=PAL["kv_flush"])
        ax.set_xticks(xs)
        ax.set_xticklabels(x_lbls)
        ax.set_xlabel("Logit penalty −α on stale dream keys")
        ax.set_ylabel("Dark shift at h = 4")
        ax.set_title("Causal bottleneck: Layer-0 gate & penalty α", loc="left")
        ax.legend(loc="lower left", handlelength=1.2)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "attention_mass_mechanism")


def plot_scaling_and_odometry(scale_data: dict[str, dict]) -> None:
    if not scale_data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    gaps = [2, 4, 8, 12]

    # Panel A: Shift scaling with blind-gap length
    ax = axes[0]
    _clean_ax(ax)
    ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
    lbls_a = []
    for fk, lbl, col, ls, mk, key in (
        ("transformer-blind", "Untagged", PAL["transformer-blind"], "-", "o", "std_h2_shift"),
        ("transformer-tagged", "Tagged", PAL["transformer-tagged"], "-", "s", "std_h2_shift"),
        ("transformer-tagged-redark", "Tagged+Redark", PAL["transformer-tagged-redark"], "-", "D", "std_h2_shift"),
        ("transformer-blind", "KV flush", PAL["kv_flush"], "--", "^", "fl_h2_shift"),
    ):
        if fk not in scale_data:
            continue
        vals = [scale_data[fk]["gaps"][str(g)].get(key) for g in gaps]
        if any(v is None for v in vals):
            continue
        ax.plot(gaps, vals, color=col, ls=ls, marker=mk, markersize=4.5, lw=2.0)
        lbls_a.append((vals[-1], lbl, col))
    _place_direct_labels(ax, lbls_a, 12.35, min_gap=0.011)
    ax.set_xticks(gaps)
    ax.set_xlim(1.6, 15.8)
    ax.set_ylim(-0.036, 0.098)
    ax.set_xlabel("Pre-recontact blind gap B (steps)")
    ax.set_ylabel("Dark shift at h = 2")
    ax.set_title("Afterimages scale with blind-gap length (dev21)", loc="left")

    # Panel B: Short-gap odometry trade-off (unedited h=4 baseBrier)
    ax = axes[1]
    _clean_ax(ax)
    if "transformer-blind" in scale_data:
        gd = scale_data["transformer-blind"]["gaps"]
        lbls_b = []
        for key, lbl, col, ls, mk in (
            ("std_h4_base_brier", "Standard", PAL["standard"], "-", "o"),
            ("pm_h4_base_brier", "Prov. mask", PAL["provenance_mask"], "--", "^"),
            ("fl_h4_base_brier", "KV flush", PAL["kv_flush"], "-", "s"),
        ):
            vals = [gd[str(g)].get(key) for g in gaps]
            if any(v is None for v in vals):
                continue
            ax.plot(gaps, vals, color=col, ls=ls, marker=mk, markersize=4.5, lw=2.1)
            lbls_b.append((vals[-1], lbl, col))
        _place_direct_labels(ax, lbls_b, 12.35, min_gap=0.011)
    ax.set_xticks(gaps)
    ax.set_xlim(1.6, 15.6)
    ax.set_xlabel("Pre-recontact blind gap B (steps)")
    ax.set_ylabel("Unedited h = 4 base Brier (lower = better)")
    ax.set_title("KV flush dominates across all gap lengths", loc="left")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "scaling_and_redark_mechanism")


def plot_recontact_phase_boundary(phase_data: dict[str, dict]) -> None:
    if not phase_data:
        return
    fams = [f for f in TX_FAMILIES if f in phase_data]
    if not fams:
        return
    fig, axes = plt.subplots(1, len(fams), figsize=(3.9 * len(fams) + 0.6, 3.6), sharey=True)
    if len(fams) == 1:
        axes = [axes]
    bs = [4, 8, 12]
    rs = [1, 2, 4, 8]

    for idx, (ax, fam) in enumerate(zip(axes, fams)):
        mat = np.zeros((len(bs), len(rs)))
        opp = np.zeros((len(bs), len(rs)))
        for i, b in enumerate(bs):
            for j, r in enumerate(rs):
                cell = phase_data[fam]["grid"][str(b)][str(r)]["2"]
                mat[i, j] = cell["pearson_r_mean"]
                opp[i, j] = cell["opp_brier_mean"]
        ax.imshow(mat, cmap="RdBu_r", vmin=-0.65, vmax=0.95, aspect="auto")
        for i in range(len(bs)):
            for j in range(len(rs)):
                v = 0.0 if abs(mat[i, j]) < 0.005 else mat[i, j]
                ov = 0.0 if abs(opp[i, j]) < 0.005 else opp[i, j]
                txt_col = "#ffffff" if (v > 0.52 or v < -0.45) else C_INK
                ax.text(j, i - 0.11, f"{v:+.2f}", ha="center", va="center",
                        fontsize=9.2, fontweight="semibold", color=txt_col)
                ax.text(j, i + 0.22, f"{ov:+.2f}", ha="center", va="center",
                        fontsize=7.0, color=txt_col, alpha=0.82)
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels([f"R={r}" for r in rs])
        ax.set_yticks(range(len(bs)))
        ax.set_yticklabels([f"B={b}" for b in bs])
        ax.set_xlabel("Consecutive real frames (R)")
        if idx == 0:
            ax.set_ylabel("Blind gap length (B)")
        ax.set_title(SHORT_FAM[fam], loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)

    fig.suptitle("B × R phase boundary at h = 2  (top: r, bottom: opp ΔBrier · dev20 unedited)",
                 fontsize=9.6, color=C_MUTED, y=1.02)
    fig.tight_layout(w_pad=1.2)
    _save(fig, "recontact_phase_boundary")


def plot_depth_and_collision(nav_data: dict | None, layer_data: dict | None) -> None:
    if nav_data is None and layer_data is None:
        return
    has_4l = layer_data is not None and "transformer-4L-blind" in layer_data
    ncols = 3 if has_4l else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.25 * ncols, 3.85))

    # Panel A: Embodied wall-collision & probe-free decoded-pixel decision error (dev22, h=4 opp_dream)
    ax = axes[0]
    _clean_ax(ax)
    if nav_data is not None:
        order = [
            ("blind-gru", "GRU"),
            ("transformer-blind", "2L"),
            ("transformer-tagged", "Tag."),
            ("transformer-4L-blind", "4L"),
            ("transformer-w32-blind", "W32"),
            ("transformer-l0gate", "L0-Gate"),
            ("transformer-blind-kv_flush", "KV Fl."),
        ]
        order = [(k, lbl) for k, lbl in order if k in nav_data]
        x = np.arange(len(order))
        w = 0.36
        coll = [nav_data[k]["horizons"]["4"]["opp_dream"]["lat"]["swap_collision"] * 100 for k, _ in order]
        pix_err = [nav_data[k]["horizons"]["2"]["opp_dream"]["pix"]["swap_error"] * 100 for k, _ in order]
        b1 = ax.bar(x - w / 2, coll, w, color=PAL["stale"], alpha=0.9, label="Wall collision (h=4)", zorder=3)
        b2 = ax.bar(x + w / 2, pix_err, w, color=PAL["kv_flush"], alpha=0.85, label="Pixel-only err (h=2)", zorder=3)
        for bar, v in zip(b1, coll):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=7.0, color=C_INK, fontweight="medium")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Failure rate (%)")
        ax.set_title("Embodied dark collisions (dev22)", loc="left")
        ax.legend(loc="upper right", handlelength=1.0, fontsize=7.6)

    # Panel B: 2-Layer unedited dev20 layer-by-layer ablation (r & ownBrier)
    ax = axes[1]
    _clean_ax(ax)
    if layer_data is not None and "transformer-blind" in layer_data:
        fams2 = [
            ("transformer-blind", "Untagged", PAL["transformer-blind"]),
            ("transformer-tagged", "Tagged", PAL["transformer-tagged"]),
            ("transformer-tagged-redark", "Redark", PAL["transformer-tagged-redark"]),
        ]
        fams2 = [t for t in fams2 if t[0] in layer_data]
        cfgs = [("standard", "Std"), ("flush_L1_only", "L1 only"), ("flush_L0_only", "L0 only"), ("flush_all", "All")]
        x = np.arange(len(cfgs))
        ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
        for fk, lbl, col in fams2:
            ys = [layer_data[fk]["configs"][ck]["2"]["pearson_r_mean"] for ck, _ in cfgs]
            ax.plot(x, ys, color=col, marker="o", markersize=4.6, lw=2.0, label=lbl, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in cfgs], fontsize=8.2)
        ax.set_ylim(-0.68, 1.02)
        ax.set_ylabel("Unedited correlation r (h = 2)")
        ax.set_title("Unedited L0 gate (2-layer, dev20)", loc="left")
        ax.legend(loc="lower left", handlelength=1.1, fontsize=7.6)

    # Panel C: 4-Layer depth generalization (L0 vs L1 vs L2 vs L3 vs All)
    if has_4l:
        ax = axes[2]
        _clean_ax(ax)
        ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
        d4 = layer_data["transformer-4L-blind"]["configs"]
        cfgs4 = [("standard", "Std"), ("flush_L0_only", "L0"), ("flush_L1_only", "L1"),
                 ("flush_L2_only", "L2"), ("flush_L3_only", "L3"), ("flush_all", "All")]
        xs = np.arange(len(cfgs4))
        vals = [d4[ck]["2"]["pearson_r_mean"] for ck, _ in cfgs4]
        cols = [PAL["stale"] if v > 0.2 else PAL["obs"] for v in vals]
        bars = ax.bar(xs, vals, width=0.58, color=cols, alpha=0.9, zorder=3)
        for bar, v in zip(bars, vals):
            y_txt = v + 0.03 if v >= 0 else v - 0.05
            va = "bottom" if v >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{v:+.2f}", ha="center", va=va,
                    fontsize=7.6, color=C_INK, fontweight="medium")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in cfgs4], fontsize=8.2)
        ax.set_ylim(-0.68, 1.08)
        ax.set_ylabel("Unedited correlation r (h = 2)")
        ax.set_title("4-layer depth gate (dev20, 5 seeds)", loc="left")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "depth_and_collision")


def plot_width_and_snr(w16_long: dict | None, w32_long: dict | None, snr_data: dict | None) -> None:
    if w32_long is None and snr_data is None:
        return
    has_w = w16_long is not None and w32_long is not None
    ncols = 2 if (has_w and snr_data is not None) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.6 * ncols, 3.85))
    if ncols == 1:
        axes = [axes]
    ax_idx = 0

    if has_w:
        ax = axes[ax_idx]; ax_idx += 1
        _clean_ax(ax)
        ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
        rs = [1, 2, 4, 8, 16, 24]
        xs = np.arange(len(rs))
        y16 = [w16_long["grid"]["12"][str(r)]["2"]["opp_brier_mean"] for r in rs]
        y32 = [w32_long["grid"]["12"][str(r)]["2"]["opp_brier_mean"] for r in rs]
        ax.plot(xs, y32, color=PAL["stale"], marker="o", markersize=4.8, lw=2.2)
        ax.plot(xs, y16, color=PAL["kv_flush"], marker="s", markersize=4.5, lw=2.0, ls="--")
        ax.text(3.0, y32[3] + 0.018, "W = 32 (wide)", color=PAL["stale"], fontsize=8.4, fontweight="semibold", ha="center")
        ax.text(3.0, y16[3] - 0.030, "W = 16 (base)", color=PAL["kv_flush"], fontsize=8.4, fontweight="semibold", ha="center")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"R={r}" for r in rs])
        ax.set_ylim(-0.055, 0.305)
        ax.set_xlabel("Consecutive real frames (R) after B = 12")
        ax.set_ylabel("Opposite-dream ΔBrier (h = 2)")
        ax.set_title("Wider context prolongs afterimages (dev20)", loc="left")

    if snr_data is not None:
        ax = axes[ax_idx]
        _clean_ax(ax)
        ax.axhline(0.5, color="#b8bec8", lw=0.9, ls=":")
        snrs = ["0.00", "0.10", "0.25", "0.50", "1.00"]
        xs = [float(s) for s in snrs]
        specs = [
            ("transformer-l0gate", "L0-Gate (native)", "#15803d", "-", "P"),
            ("transformer-tagged-redark-l0_flush", "Redark + L0 flush", PAL["obs"], "-", "o"),
            ("transformer-tagged-redark-kv_flush", "Redark + KV flush", PAL["kv_flush"], "--", "s"),
            ("blind-gru", "Blind-GRU", PAL["gru-baseline"], ":", "d"),
            ("transformer-blind", "2L Standard", PAL["stale"], "-", "^"),
        ]
        for k, lbl, col, ls, mk in specs:
            if k not in snr_data:
                continue
            ys = [snr_data[k]["snrs"][s]["own_auc_mean"] for s in snrs]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, markersize=4.4, lw=2.0, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", ".10", ".25", ".50", "1.0"])
        ax.set_xlim(-0.04, 1.06)
        ax.set_ylim(0.32, 1.00)
        ax.set_xlabel("Recontact visual clarity (SNR)")
        ax.set_ylabel("Post-recontact dark AUC (h = 2)")
        ax.set_title("L0 flush avoids fog over-flushing (dev23)", loc="left")
        ax.legend(loc="upper left", handlelength=1.4, fontsize=8.0)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "width_and_snr")


def plot_summary_matrix(arch_data: dict[str, dict]) -> None:
    fams = [f for f in FAMILIES if f in arch_data]
    if not fams:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6))
    x = np.arange(len(fams))
    short = [SHORT_FAM[f] for f in fams]
    cols = [PAL[f] for f in fams]

    # Panel A: Blind spatial memory
    ax = axes[0]
    _clean_ax(ax)
    w = 0.34
    pair_acc = [arch_data[f]["overall"]["paired_blind_acc_mean"] for f in fams]
    nat_auc = [arch_data[f]["overall"]["natural_pre_auc"] for f in fams]
    ax.bar(x - w / 2, pair_acc, w, color=cols, alpha=0.92, label="Paired acc", zorder=3)
    ax.bar(x + w / 2, nat_auc, w, color=cols, alpha=0.38, label="Pre AUC", zorder=3)
    ax.axhline(0.5, color="#b8bec8", lw=0.9, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylim(0.42, 0.84)
    ax.set_ylabel("Score")
    ax.set_title("Blind spatial memory", loc="left")
    ax.legend(loc="upper left")

    # Panel B: Immediate recontact carryover (dev16)
    ax = axes[1]
    _clean_ax(ax)
    w = 0.25
    d0 = [arch_data[f]["overall"]["matched_p0_direct_signed"]["mean"] for f in fams]
    p0 = [arch_data[f]["overall"]["matched_p0_partial_signed"]["mean"] for f in fams]
    s0 = [arch_data[f]["overall"]["snr0_signed"]["mean"] for f in fams]
    ax.bar(x - w, d0, w, color=PAL["kv_flush"], label="Direct (h=0)", zorder=3)
    ax.bar(x, p0, w, color=PAL["standard"], label="Partial (1-step)", zorder=3)
    ax.bar(x + w, s0, w, color="#c8cdd6", label="Fog (SNR=0)", zorder=3)
    ax.axhline(0.0, color="#b8bec8", lw=0.9, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Signed shift (p = 0)")
    ax.set_title("Immediate recontact (dev16)", loc="left")
    ax.legend(loc="upper left")

    # Panel C: Natural false-dream correction (dev18)
    ax = axes[2]
    _clean_ax(ax)
    w = 0.34
    k1 = [arch_data[f]["overall"]["natural_false_k1_wrong"] * 100 for f in fams]
    k4 = [arch_data[f]["overall"]["natural_false_k4_wrong"] * 100 for f in fams]
    ax.bar(x - w / 2, k1, w, color=PAL["transformer-tagged"], label="1 real frame", zorder=3)
    ax.bar(x + w / 2, k4, w, color=PAL["provenance_mask"], label="4 real frames", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylim(0, 22)
    ax.set_ylabel("Still wrong (%)")
    ax.set_title("Natural false-dream latency (dev18)", loc="left")
    ax.legend(loc="upper right")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "arch_summary_matrix")


def write_report(arch_data: dict[str, dict], donor_data: dict[str, dict],
                 kv_blind: dict | None, kv_tagged: dict | None,
                 attn_data: dict | None = None,
                 kv_redark: dict | None = None,
                 scale_data: dict[str, dict] | None = None,
                 ablat_data: dict | None = None,
                 phase_data: dict[str, dict] | None = None,
                 nav_data: dict | None = None,
                 layer_data: dict | None = None) -> None:
    lines = [
        "# Cross-Architecture Comparison: Recurrent vs. Causal Transformer World Models [DEV]",
        "",
        "All results below are from **development cohorts only** (`1600000+`, `dev16=1930000+`, `dev17=1940000+`, "
        "`dev18=1950000+`, `dev19=1960000+`, `dev20=1970000+`, `dev21=1980000+`), verified 100% map-fingerprint disjoint "
        "from reserved final cohorts A (`2000000+`) and B (`3000000+`). All Transformer provenance, attention-mass, "
        "ablation, and blind-gap scaling tables below use the exact **5-token observed prefix boundary** (`OBSERVED_PREFIX_TOKENS = 5`).",
        "",
        "## 1. Unedited Donor-Swap Dark Re-emergence (Zero Synthetic Edits, `dev20`, 100 Disjoint Pairs)",
        "",
        "| Family / Policy | Stat `h=0` `r` / `transfer` | Stat `h=2` `r` / `transfer` | Stat `h=2` Opp-Dream `dBrier` | Stat `h=4` `r` / `transfer` | Stat `h=4` Opp-Dream `dBrier` | Stat `h=8` `r` / Opp-Dream `dBrier` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("gru-baseline", "blind-gru", "transformer-blind", "transformer-tagged",
                "transformer-tagged-redark", "transformer-l0gate",
                "transformer-blind-provenance_mask", "transformer-blind-kv_flush"):
        if key not in donor_data:
            continue
        st = donor_data[key]["regimes"]["stationary"]
        lines.append(
            f"| `{key}` | {st['0']['pearson_r_mean']:+.3f} / {st['0']['directional_transfer_mean']:+.4f} ({st['0']['directional_transfer_pos_ci']}/5) "
            f"| {st['2']['pearson_r_mean']:+.3f} / {st['2']['directional_transfer_mean']:+.4f} ({st['2']['directional_transfer_pos_ci']}/5) "
            f"| {st['2']['opp_dream_brier_mean']:+.4f} ({st['2']['opp_dream_brier_pos_ci']}/5) "
            f"| {st['4']['pearson_r_mean']:+.3f} / {st['4']['directional_transfer_mean']:+.4f} ({st['4']['directional_transfer_pos_ci']}/5) "
            f"| {st['4']['opp_dream_brier_mean']:+.4f} ({st['4']['opp_dream_brier_pos_ci']}/5) "
            f"| {st['8']['pearson_r_mean']:+.3f} / {st['8']['opp_dream_brier_mean']:+.4f} ({st['8']['opp_dream_brier_pos_ci']}/5) |"
        )

    if kv_blind is not None:
        lines += [
            "",
            "## 2. Inference-Time KV Provenance Policies (`dev19`, 5-Token Boundary, 100 Worlds, 5 Seeds)",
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
            "## 3. Direct Softmax Attention-Mass Mechanism (`dev17`, 5-Token Boundary, 5 Seeds)",
            "",
            "| Model & Layer | `h=1` Stale / Recontact | `h=2` Stale / Recontact | `h=4` Stale / Recontact | `h=8` Stale / Recontact |",
            "|---|---:|---:|---:|---:|",
        ]
        for fam in TX_FAMILIES:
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

    if ablat_data is not None:
        lines += [
            "",
            "## 4. Causal Layer & Logit-Penalty `α` Ablation (`dev19`, `stat h=4`, 5-Token Boundary)",
            "",
            "| Family | `standard` | `mask_L0_only` | `mask_L1_only` | `alpha=-1` | `alpha=-2` | `alpha=-4` | `alpha=-8` | `mask_both` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for fam in TX_FAMILIES:
            if fam not in ablat_data:
                continue
            c = ablat_data[fam]["configs"]
            lines.append(
                f"| `{fam}` "
                + " ".join(f"| {c[k]['shift_mean']:+.4f} ({c[k]['shift_pos_ci']}/5)" for k in (
                    "standard", "mask_L0_only", "mask_L1_only", "alpha_1.0", "alpha_2.0", "alpha_4.0", "alpha_8.0", "mask_both"
                ))
                + " |"
            )

    if scale_data:
        lines += [
            "",
            "## 5. Blind-Gap Scaling Law & Short-Gap Odometry (`dev21`, `B ∈ {2,4,8,12}`, 5-Token Boundary)",
            "",
            "| Model | `B` | L1 Stale (`h=2`) | `h=2` Shift (`std` / `pmask` / `flush`) | `h=4` Unedited `baseBrier` (`std` / `pmask` / `flush`) |",
            "|---|---:|---:|---:|---:|",
        ]
        for fam in TX_FAMILIES:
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

    if phase_data:
        lines += [
            "",
            "## 6. Multi-Frame Recontact Phase Boundary (`B × R`, Unedited `dev20` Donor Swaps, `h=2`)",
            "",
            "| Model | `B` | `R=1` (`r` / opp `dBrier`) | `R=2` (`r` / opp `dBrier`) | `R=4` (`r` / opp `dBrier`) | `R=8` (`r` / opp `dBrier`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for fam in TX_FAMILIES:
            if fam not in phase_data:
                continue
            for b in (4, 8, 12):
                cells = [phase_data[fam]["grid"][str(b)][str(r)]["2"] for r in (1, 2, 4, 8)]
                lines.append(
                    f"| `{fam}` | {b} "
                    + " ".join(f"| {c['pearson_r_mean']:+.3f} / {c['opp_brier_mean']:+.3f} ({c['opp_brier_pos_ci']}/5)" for c in cells)
                    + " |"
                )

    if layer_data:
        lines += [
            "",
            "## 7. Unedited Layer-by-Layer Causal KV Ablation (`dev20`, Zero Synthetic Edits, `h=2`)",
            "",
            "| Family | Depth | `standard` (`r` / `ownB`) | `flush_L0_only` (`r` / `ownB`) | Deep single-layer (`L1`..`L3`) | `flush_all` (`r` / `ownB`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for fam in ("transformer-blind", "transformer-tagged", "transformer-tagged-redark", "transformer-4L-blind", "transformer-w32-blind", "transformer-l0gate"):
            if fam not in layer_data:
                continue
            c = layer_data[fam]["configs"]
            nl = layer_data[fam]["n_layers"]
            deep = ", ".join(f"L{i}:{c[f'flush_L{i}_only']['2']['pearson_r_mean']:+.2f}" for i in range(1, nl))
            lines.append(
                f"| `{fam}` | {nl}L "
                f"| {c['standard']['2']['pearson_r_mean']:+.3f} / {c['standard']['2']['own_brier_mean']:.4f} "
                f"| {c['flush_L0_only']['2']['pearson_r_mean']:+.3f} ({c['flush_L0_only']['2']['opp_brier_pos_ci']}/5) / {c['flush_L0_only']['2']['own_brier_mean']:.4f} "
                f"| {deep} "
                f"| {c['flush_all']['2']['pearson_r_mean']:+.3f} ({c['flush_all']['2']['opp_brier_pos_ci']}/5) / {c['flush_all']['2']['own_brier_mean']:.4f} |"
            )

    if nav_data:
        lines += [
            "",
            "## 8. Closed-Loop Embodied Dark-Navigation & Wall-Collision Failures (`dev22`, 100 Disjoint Pairs, Opposite-Dream Stratum)",
            "",
            "| Model / Policy | `h=2` Lat. Err (`own -> swap`) | `h=4` Wall Collision Rate | `h=2` Ghost-Wall Swerve | `h=2` Probe-Free Pixel Err (`own -> swap`) |",
            "|---|---:|---:|---:|---:|",
        ]
        for key in ("blind-gru", "transformer-blind", "transformer-tagged", "transformer-tagged-redark",
                    "transformer-4L-blind", "transformer-w32-blind", "transformer-l0gate",
                    "transformer-blind-l0_flush", "transformer-blind-kv_flush",
                    "transformer-tagged-redark-l0_flush", "transformer-tagged-redark-kv_flush",
                    "transformer-4L-blind-l0_flush", "transformer-4L-blind-kv_flush",
                    "transformer-w32-blind-l0_flush", "transformer-w32-blind-kv_flush"):
            if key not in nav_data:
                continue
            l2 = nav_data[key]["horizons"]["2"]["opp_dream"]["lat"]
            l4 = nav_data[key]["horizons"]["4"]["opp_dream"]["lat"]
            p2 = nav_data[key]["horizons"]["2"]["opp_dream"]["pix"]
            lines.append(
                f"| `{key}` "
                f"| {l2['own_error']*100:.1f}% → {l2['swap_error']*100:.1f}% ({l2['delta_error_pos_ci']}/5) "
                f"| {l4['swap_collision']*100:.1f}% "
                f"| {l2['swap_ghost_swerve']*100:.1f}% "
                f"| {p2['own_error']*100:.1f}% → {p2['swap_error']*100:.1f}% ({p2['delta_error_pos_ci']}/5) |"
            )

    lines += [
        "",
        "## Figures",
        "",
        "![Dark Re-emergence Across Architectures](arch_dark_reemergence.png)",
        "",
        "![KV Provenance Mitigation Benchmark](kv_mitigation_comparison.png)",
        "",
        "![Attention Mass and Causal Circuit](attention_mass_mechanism.png)",
        "",
        "![Blind-Gap Scaling and Odometry](scaling_and_redark_mechanism.png)",
        "",
        "![B x R Recontact Phase Boundary](recontact_phase_boundary.png)",
        "",
        "![Depth Generalization and Embodied Collision Failures](depth_and_collision.png)",
        "",
        "![Context-Window Width Scaling and Foggy Recontact SNR](width_and_snr.png)",
        "",
        "![Baseline Architecture Benchmarks](arch_summary_matrix.png)",
        "",
    ]
    (EVIDENCE_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _apply_style()
    arch_data = {f: d for f in FAMILIES if (d := _load(f"{f}.json")) is not None}
    donor_keys = (
        "gru-baseline", "blind-gru", "transformer-blind", "transformer-tagged",
        "transformer-tagged-redark", "transformer-l0gate",
        "transformer-blind-provenance_mask", "transformer-blind-kv_flush",
    )
    donor_data = {k: d for k in donor_keys if (d := _load(f"unedited-donor-{k}.json")) is not None}
    kv_blind = _load("kv-mitigation-transformer-blind.json")
    kv_tagged = _load("kv-mitigation-transformer-tagged.json")
    kv_redark = _load("kv-mitigation-transformer-tagged-redark.json")
    attn_data = _load("attention-mass.json")
    ablat_data = _load("attention-ablation.json")
    scale_data = {
        f: d for f in TX_FAMILIES
        if (d := _load(f"blind-gap-scaling-{f}.json")) is not None
    }
    phase_data = {
        f: d for f in TX_FAMILIES
        if (d := _load(f"recontact-phase-{f}.json")) is not None
    }
    nav_data = _load("dark-navigation-dev22.json")
    layer_data = _load("unedited-layer-ablation.json")
    snr_data = _load("transformer-snr-dev23.json")
    w16_long = _load("recontact-phase-w16-long.json")
    w32_long = _load("recontact-phase-w32-long.json")

    plot_dark_reemergence(donor_data)
    plot_kv_mitigation(kv_blind, kv_tagged, kv_redark)
    plot_attention_and_ablation(attn_data, ablat_data)
    plot_scaling_and_odometry(scale_data)
    plot_recontact_phase_boundary(phase_data)
    plot_depth_and_collision(nav_data, layer_data)
    plot_width_and_snr(w16_long, w32_long, snr_data)
    plot_summary_matrix(arch_data)
    write_report(arch_data, donor_data, kv_blind, kv_tagged, attn_data, kv_redark, scale_data, ablat_data, phase_data, nav_data, layer_data)

    overall = {
        "families_loaded": sorted(arch_data.keys()),
        "donor_loaded": sorted(donor_data.keys()),
        "kv_loaded": [k for k, v in (("blind", kv_blind), ("tagged", kv_tagged), ("redark", kv_redark)) if v is not None],
        "phase_loaded": sorted(phase_data.keys()),
        "ablation_loaded": ablat_data is not None,
    }
    (EVIDENCE_DIR / "overall_summary.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    print("Generated minimalist cross-architecture figures and README:", json.dumps(overall))


if __name__ == "__main__":
    main()
