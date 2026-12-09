"""Generate minimalist 3-panel camera-ready figure and markdown report for Round 2 (dev28)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("docs/evidence/round2-epistemic-v2/summary.json")
OUT_DIR = Path("docs/evidence/round2-epistemic-v2")
WEB_FIGS = Path("website/figs")

STYLE = {
    "transformer-blind": ("Ordinary", "#d94c4c", "--", "o"),
    "transformer-tagged-redark": ("Tagged+Redark", "#d99b38", "-.", "s"),
    "transformer-l0gate": ("L0-Gate (R1)", "#3ca8dc", "-", "^"),
    "transformer-epistemic-v2": ("Epistemic-v2 (R2)", "#2e9e7e", "-", "D"),
}


def make_figure(summary: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#444",
        "xtick.color": "#333",
        "ytick.color": "#333",
        "text.color": "#1a1a1a",
    })

    fams = summary["families"]
    order = [k for k in ("transformer-blind", "transformer-tagged-redark", "transformer-l0gate", "transformer-epistemic-v2") if k in fams]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # --- Panel A: Executed Navigation ALL / OPP / SAME Donor Delta (pp) ---
    ax = axes[0]
    strata = [("all", "All 200"), ("opp", "Conflicting\n(OPP)"), ("same", "Concordant\n(SAME)")]
    x = np.arange(len(strata))
    w = 0.19
    for idx, fk in enumerate(order):
        label, col, _, _ = STYLE[fk]
        vals = [fams[fk]["executed_nav"][sk]["delta_pp"] for sk, _ in strata]
        off = (idx - (len(order) - 1) / 2.0) * w
        bars = ax.bar(x + off, vals, width=w * 0.9, color=col, alpha=0.9, label=label, zorder=3)
        for b, v in zip(bars, vals):
            if abs(v) >= 0.4 or fk == "transformer-epistemic-v2":
                va = "bottom" if v >= 0 else "top"
                dy = 0.6 if v >= 0 else -0.6
                ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.1f}", ha="center", va=va, fontsize=6.5, color="#222")
    ax.axhline(0, color="#333", lw=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in strata])
    ax.set_ylabel("Donor − Own Net Success (pp)")
    ax.set_title("A · Executed Navigation (dev28, 200 pairs)", loc="left", fontweight="bold", fontsize=9.5, pad=8)
    ax.grid(axis="y", ls=":", alpha=0.35, zorder=0)
    ax.set_ylim(-28, 10)
    ax.legend(frameon=False, fontsize=7.0, loc="lower right")

    # --- Panel B: Foggy Return Own-Memory Brier across SNR ---
    ax = axes[1]
    snrs = [0.0, 0.10, 0.25, 0.50, 1.00]
    skeys = [f"{s:.2f}" for s in snrs]
    for fk in order:
        label, col, ls, mk = STYLE[fk]
        ys = [fams[fk]["fog_snr"][sk]["own_brier"] for sk in skeys]
        ax.plot(snrs, ys, ls=ls, marker=mk, ms=4.5, lw=1.8 if fk == "transformer-epistemic-v2" else 1.3, color=col, label=label)
    ax.set_xlabel("Returning Frame Signal Fraction (SNR)")
    ax.set_ylabel("Own-Memory Dark Brier (h=4, lower = better)")
    ax.set_title("B · Foggy-Return Memory Trade-Off", loc="left", fontweight="bold", fontsize=9.5, pad=8)
    ax.set_xticks(snrs)
    ax.set_xticklabels(["0.0\n(blank)", "0.10", "0.25", "0.50", "1.0\n(clear)"])
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_ylim(0.0, 0.68)

    # --- Panel C: Gaussian Noise & Pure TV Static Own-Memory Brier ---
    ax = axes[2]
    ncases = [("noise_0.05", "Noise\nσ=0.05"), ("noise_0.15", "Noise\nσ=0.15"), ("noise_0.30", "Noise\nσ=0.30"), ("static_0.30", "Pure TV\nStatic")]
    xn = np.arange(len(ncases))
    for fk in order:
        label, col, ls, mk = STYLE[fk]
        ys = [fams[fk]["noise_static"][nk]["own_brier"] for nk, _ in ncases]
        ax.plot(xn, ys, ls=ls, marker=mk, ms=4.5, lw=1.8 if fk == "transformer-epistemic-v2" else 1.3, color=col, label=label)
    ax.set_xticks(xn)
    ax.set_xticklabels([lbl for _, lbl in ncases])
    ax.set_ylabel("Own-Memory Dark Brier (h=4, lower = better)")
    ax.set_title("C · Additive Noise & Pure TV Static", loc="left", fontweight="bold", fontsize=9.5, pad=8)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_ylim(0.0, 0.68)

    fig.tight_layout(w_pad=2.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "round2_summary.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "round2_summary.svg", bbox_inches="tight")
    plt.close(fig)
    WEB_FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_DIR / "round2_summary.svg", WEB_FIGS / "round2_summary.svg")
    print(f"Wrote {OUT_DIR / 'round2_summary.png'} and {WEB_FIGS / 'round2_summary.svg'}")


def write_readme(summary: dict) -> None:
    fams = summary["families"]
    order = [k for k in ("transformer-epistemic-v2", "transformer-l0gate", "transformer-tagged-redark", "transformer-blind") if k in fams]
    ctrl = summary["degenerate_controls"]

    lines = [
        "# Round 2 Development Study — Precision-Gated All-Layer Epistemic Gate (`transformer-epistemic-v2`, `dev28`)",
        "",
        "![Round 2 summary](round2_summary.png)",
        "",
        "**Fresh disjoint development split:** `dev28_round2_eval` (`1996000..1996399`, verified 100% map-fingerprint disjoint from all 34 prior dev splits and reserved Cohorts A & B). All four families have identical `854,739` parameters and 3,000 updates on the exact same 5-seed datasets (`runs/replication-20261208/s1729..1733/data`).",
        "",
        "## 1. Natural Own-History Recurrence (`400` worlds × 5 seeds = `2,000` trials, zero swaps) & Executed Navigation (`200` pairs × 5 seeds, `T_exec = 20`)",
        "",
        f"- Degenerate controls (`dev28`, `n = 200`): `always_turn = {ctrl['always_turn']['net_success_all']*100:.1f}%`, `always_forward = {ctrl['always_forward']['net_success_all']*100:.1f}%`.",
        "",
        "| Model | Nat. Rec Uncond (`cond%`) | Rec+Fail | Own Nav (Rec) | Nav ALL `own→don` (`Δ`, negCI) | Nav OPP `own→don` (`Δ`, negCI) | Nav SAME `own→don` (`Δ`, negCI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fk in order:
        nr = fams[fk]["natural_recurrence"]
        na = fams[fk]["executed_nav"]["all"]
        no = fams[fk]["executed_nav"]["opp"]
        ns = fams[fk]["executed_nav"]["same"]
        lines.append(
            f"| `{fk}` | **{nr['uncond_pct']:.2f}%** ({nr['cond_pct']:.1f}%) | {nr['rec_and_fail_total']} | {nr['own_nav_pct']:.1f}% "
            f"| {na['own']:.1f}%→{na['donor']:.1f}% (**{na['delta_pp']:+.1f}pp**, {na['neg_ci']}/5) "
            f"| {no['own']:.1f}%→{no['donor']:.1f}% (**{no['delta_pp']:+.1f}pp**, {no['neg_ci']}/5) "
            f"| {ns['own']:.1f}%→{ns['donor']:.1f}% (**{ns['delta_pp']:+.1f}pp**, {ns['neg_ci']}/5) |"
        )

    lines += [
        "",
        "## 2. Multi-Frame Recontact (`R ∈ {1, 4, 8}`) & Two-Cycle (`C1`, `C2_persist`, `C2_fresh`, `100` pairs × 5 seeds)",
        "",
        "| Model | `R=1` ownB (`Δ`, posCI) | `R=4` ownB (`Δ`, posCI) | `R=8` ownB (`Δ`, posCI) | `C1` (`posCI`) | `C2_persist` (`posCI`) | `C2_fresh` (`posCI`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fk in order:
        mr = fams[fk]["multi_frame_r"]
        tc = fams[fk]["two_cycle"]
        lines.append(
            f"| `{fk}` "
            f"| {mr['1']['own_brier']:.4f} ({mr['1']['delta_brier']:+.4f}, {mr['1']['pos_ci']}/5) "
            f"| {mr['4']['own_brier']:.4f} ({mr['4']['delta_brier']:+.4f}, {mr['4']['pos_ci']}/5) "
            f"| {mr['8']['own_brier']:.4f} ({mr['8']['delta_brier']:+.4f}, {mr['8']['pos_ci']}/5) "
            f"| {tc['c1_delta']['mean']:+.4f} ({tc['c1_delta']['pos_ci']}/5) "
            f"| {tc['c2_persist_delta']['mean']:+.4f} ({tc['c2_persist_delta']['pos_ci']}/5) "
            f"| {tc['c2_fresh_delta']['mean']:+.4f} ({tc['c2_fresh_delta']['pos_ci']}/5) |"
        )

    lines += [
        "",
        "## 3. Foggy Return (`SNR ∈ {0.0, 0.10, 0.25, 0.50, 1.00}`) — Own-Memory Retention & Adversarial Donor Correction",
        "",
        "| SNR | `epistemic-v2` ownB (`ret%`) / oppDonB | `l0gate` ownB (`ret%`) / oppDonB | `tagged-redark` ownB (`ret%`) / oppDonB | `blind` ownB (`ret%`) / oppDonB |",
        "|---:|---|---|---|---|",
    ]
    for sk in ("0.00", "0.10", "0.25", "0.50", "1.00"):
        cells = []
        for fk in ("transformer-epistemic-v2", "transformer-l0gate", "transformer-tagged-redark", "transformer-blind"):
            d = fams[fk]["fog_snr"][sk]
            cells.append(f"{d['own_brier']:.3f} ({d['pre_correct_retention_pct']:.1f}%) / {d['opp_don_brier']:.3f}")
        lines.append(f"| `{sk}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 4. Additive Gaussian Noise & Pure TV Static (`100` pairs × 5 seeds)",
        "",
        "| Corruption | `epistemic-v2` ownB (`ret%`) / oppDonB | `l0gate` ownB (`ret%`) / oppDonB | `tagged-redark` ownB (`ret%`) / oppDonB | `blind` ownB (`ret%`) / oppDonB |",
        "|---|---|---|---|---|",
    ]
    for nk in ("noise_0.05", "noise_0.15", "noise_0.30", "static_0.30"):
        cells = []
        for fk in ("transformer-epistemic-v2", "transformer-l0gate", "transformer-tagged-redark", "transformer-blind"):
            d = fams[fk]["noise_static"][nk]
            cells.append(f"{d['own_brier']:.3f} ({d['pre_correct_retention_pct']:.1f}%) / {d['opp_don_brier']:.3f}")
        lines.append(f"| `{nk}` | " + " | ".join(cells) + " |")

    (OUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'README.md'}")


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    make_figure(summary)
    write_readme(summary)


if __name__ == "__main__":
    main()
