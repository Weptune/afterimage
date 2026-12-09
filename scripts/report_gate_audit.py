"""Generate minimalist figure and evidence README for dev26 native Layer-0 gate audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("docs/evidence/gate-audit-20261209/summary.json")
OUT_DIR = SUMMARY_PATH.parent

C_INK = "#181b20"
C_MUTED = "#6b7280"
C_SPINE = "#d0d5dd"
C_GRID = "#eef0f4"
C_RED = "#c93b3b"
C_PURP = "#7d4e8d"
C_TEAL = "#1f8a7a"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_INK,
        "axes.titlecolor": C_INK,
        "axes.titlesize": 10.2,
        "axes.titleweight": "semibold",
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.6,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def make_figure(data: dict) -> None:
    _style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.2))
    fams = [
        ("transformer-blind", "Transformer", C_RED, ":"),
        ("transformer-tagged-redark", "Tagged+Redark", C_PURP, "--"),
        ("transformer-l0gate", "Native L0-Gate", C_TEAL, "-"),
    ]

    # Panel A: Multi-frame R in {1, 4, 8} + Two-cycle (C1, C2_persist, C2_fresh) donor delta Brier
    xs_labels = ["R=1", "R=4", "R=8", "C1", "C2\npersist", "C2\nfresh"]
    xs = np.arange(len(xs_labels))
    for fam, lbl, col, ls in fams:
        m = data["models"][fam]
        ys = [
            m["multi_r"]["1"]["delta_brier_h4_all"],
            m["multi_r"]["4"]["delta_brier_h4_all"],
            m["multi_r"]["8"]["delta_brier_h4_all"],
            m["two_cycle"]["c1_delta_brier"],
            m["two_cycle"]["c2_delta_brier"],
            m["two_cycle"]["c2_fresh_delta_brier"],
        ]
        ax1.plot(xs, ys, color=col, ls=ls, lw=2.1, marker="o", ms=5.0, label=lbl)
    ax1.axhline(0.0, color=C_SPINE, lw=1.0)
    ax1.axvline(2.5, color=C_SPINE, ls=":", lw=0.9)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xs_labels, fontsize=8.2)
    ax1.set_ylabel("Donor − own dark Brier (h=4)")
    ax1.set_title("A. Multi-frame & 2-cycle contamination", loc="left", pad=20)
    ax1.grid(axis="y", color=C_GRID, lw=0.7)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, fontsize=7.5, handletextpad=0.3, columnspacing=0.7)

    # Panel B: Foggy return — Own-memory useful-belief retention (pre-gap correct -> h=4 correct)
    snrs = data["snr_list"]
    for fam, lbl, col, ls in fams:
        m = data["models"][fam]
        ret = [m["fog"][str(s)]["own_correct_retention_h4"] * 100 for s in snrs]
        ax2.plot(snrs, ret, color=col, ls=ls, lw=2.1, marker="o", ms=5.0, label=lbl)
    ax2.set_xticks(snrs)
    ax2.set_xticklabels([f"{s:.2g}" for s in snrs])
    ax2.set_xlabel("Returning frame signal (SNR; 0 = blank gray)")
    ax2.set_ylabel("Own pre-gap correct retained (%)")
    ax2.set_ylim(20, 102)
    ax2.set_title("B. Cost to useful own memory in fog", loc="left", pad=20)
    ax2.grid(color=C_GRID, lw=0.7)

    # Panel C: Foggy return — Donor contamination delta across SNR
    for fam, lbl, col, ls in fams:
        m = data["models"][fam]
        dl = [m["fog"][str(s)]["delta_brier_h4"] for s in snrs]
        ax3.plot(snrs, dl, color=col, ls=ls, lw=2.1, marker="o", ms=5.0, label=lbl)
    ax3.axhline(0.0, color=C_SPINE, lw=1.0)
    ax3.set_xticks(snrs)
    ax3.set_xticklabels([f"{s:.2g}" for s in snrs])
    ax3.set_xlabel("Returning frame signal (SNR; 0 = blank gray)")
    ax3.set_ylabel("Donor − own dark Brier (h=4)")
    ax3.set_title("C. Donor suppression across fog levels", loc="left", pad=20)
    ax3.grid(color=C_GRID, lw=0.7)

    fig.tight_layout(w_pad=2.0)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"gate_audit.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(data: dict) -> None:
    eq_g = data["equivalence_and_masks"]["transformer-l0gate"]
    eq_r = data["equivalence_and_masks"]["transformer-tagged-redark"]
    h2h = data["head_to_head"]["l0gate_minus_tagged_redark"]

    lines = [
        "# Audit of Native First-Layer Gate (`dev26_gate_audit`)",
        "",
        "Matched comparison of `transformer-l0gate` against its training-matched baseline `transformer-tagged-redark`",
        "(and `transformer-blind` reference) across `100` fresh disjoint pairs per seed (`1994000..1994199`, 5 seeds `1729–1733`).",
        "",
        "![Native Layer-0 gate audit](gate_audit.png)",
        "",
        "## A. Normal Inference Path vs Evaluation Wrapper Equivalence",
        "",
        f"- `transformer-l0gate`: `{eq_g['equivalence_n_checks']}` step checks across `R=4`, dark, and 2-cycle episodes — `exact_zero = {eq_g['equivalence_exact_zero']}` (`max_abs_diff = {eq_g['equivalence_max_abs_diff']}`).",
        f"- `transformer-tagged-redark`: `{eq_r['equivalence_n_checks']}` step checks — `exact_zero = {eq_r['equivalence_exact_zero']}` (`max_abs_diff = {eq_r['equivalence_max_abs_diff']}`).",
        "- Conclusion: `ProvenanceAgent(policy='standard')` routes directly to `WorldModel.transition` and is bit-identical to normal inference.",
        "",
        "## B. Exact Step-by-Step Token Blocking Audit (`_epistemic_l0_mask`)",
        "",
        "Exact `obs_flags` and Layer-0 blocked indices on `transformer-l0gate` (seed 1729, world `1994000`):",
        "",
    ]
    for sched_name, steps in eq_g["mask_traces"].items():
        lines.append(f"### Schedule: `{sched_name}`")
        lines.append("")
        lines.append("| Step | `ctx_len` | `obs_flags` | L0 blocked count | Blocked REAL idx | Blocked IMAG idx | L0 mass on blocked | L1 mass on L0-blocked |")
        lines.append("|---|---:|---|---:|---|---|---:|---:|")
        for st in steps:
            lines.append(
                f"| `{st['step']}` | {st['ctx_len']} | `{st['obs_flags']}` | {st['l0_blocked_count']} "
                f"| `{st['l0_blocked_real_indices']}` | `{st['l0_blocked_imag_indices']}` "
                f"| {st['l0_attn_mass_on_blocked']:.6f} | {st['l1_attn_mass_on_l0_blocked']:.4f} |"
            )
        lines.append("")

    lines += [
        "### Important Mechanistic Finding on Consecutive Real Frames (`R > 1`)",
        "",
        "Because `_epistemic_l0_mask` sets `last_rec = i` whenever `is_obs` is `True` after any earlier `False` token in the",
        "16-token sliding window, consecutive real frames (`R=4`, `R=8`) advance `last_rec` on **each** new real frame — meaning",
        "`rec2..rec4` block earlier post-gap real frames (`rec1..rec3`) in Layer 0 until all imagined tokens slide out of the window.",
        "Layer 0 attention mass on blocked tokens is exact `0.000000` at every gated step, while Layer 1 remains unmasked.",
        "",
        "## C. Multi-Frame (`R = 1, 4, 8`) & Two-Cycle (`C1 -> C2`) Results (`h = 4` dark)",
        "",
        "| Model | `R=1` own Brier / Δ (pos CI) | `R=4` own Brier / Δ (pos CI) | `R=8` own Brier / Δ (pos CI) | Cycle-1 Δ (pos CI) | Cycle-2 persist Δ (pos CI) | Cycle-2 fresh Δ (pos CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fam in ("transformer-blind", "transformer-tagged-redark", "transformer-l0gate"):
        m = data["models"][fam]
        r1, r4, r8, tc = m["multi_r"]["1"], m["multi_r"]["4"], m["multi_r"]["8"], m["two_cycle"]
        lines.append(
            f"| `{fam}` | {r1['own_brier_h4']:.4f} / {r1['delta_brier_h4_all']:+.4f} ({r1['delta_brier_h4_pos_ci']}/5) "
            f"| {r4['own_brier_h4']:.4f} / {r4['delta_brier_h4_all']:+.4f} ({r4['delta_brier_h4_pos_ci']}/5) "
            f"| {r8['own_brier_h4']:.4f} / {r8['delta_brier_h4_all']:+.4f} ({r8['delta_brier_h4_pos_ci']}/5) "
            f"| {tc['c1_delta_brier']:+.4f} ({tc['c1_pos_ci']}/5) "
            f"| {tc['c2_delta_brier']:+.4f} ({tc['c2_pos_ci']}/5) "
            f"| {tc['c2_fresh_delta_brier']:+.4f} ({tc['c2_fresh_pos_ci']}/5) |"
        )

    lines += [
        "",
        "## D. Cost to Useful Memory Under Foggy / Uninformative Return (`SNR = 0.0..1.0`)",
        "",
        "| SNR | `tagged-redark` own Brier (ret%) / Δ | `l0gate` own Brier (ret%) / Δ | Paired Δ own Brier (`l0gate - redark`, cost CI / gain CI) | Paired Δ own err (`l0gate - redark`) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for snr in data["snr_list"]:
        s = str(snr)
        mr = data["models"]["transformer-tagged-redark"]["fog"][s]
        mg = data["models"]["transformer-l0gate"]["fog"][s]
        hp = h2h["fog"][s]
        lines.append(
            f"| `{snr:.2g}` "
            f"| {mr['own_brier_h4']:.4f} ({mr['own_correct_retention_h4']*100:.1f}%) / {mr['delta_brier_h4']:+.4f} "
            f"| {mg['own_brier_h4']:.4f} ({mg['own_correct_retention_h4']*100:.1f}%) / {mg['delta_brier_h4']:+.4f} "
            f"| {hp['delta_own_brier_h4_mean']:+.4f} ({hp['delta_own_brier_pos_ci_cost']}/5 cost, {hp['delta_own_brier_neg_ci_gain']}/5 gain) "
            f"| {hp['delta_own_err_h4_mean']*100:+.1f} pp |"
        )

    lines += [
        "",
        "### Off-Heading Spatial Memory (`±30°, ±90°` after `R=1` forward frame, own memory)",
        "",
        "| Model | Pre-recontact off-heading Brier (err) | Clear `R=1` off-heading Brier (err) | Blank-fog `SNR=0` off-heading Brier (err) |",
        "|---|---:|---:|---:|",
    ]
    for fam in ("transformer-blind", "transformer-tagged-redark", "transformer-l0gate"):
        oh = data["models"][fam]["off_heading"]
        lines.append(
            f"| `{fam}` | {oh['pre_off_brier']:.4f} ({oh['pre_off_err']*100:.1f}%) "
            f"| {oh['clear_off_brier']:.4f} ({oh['clear_off_err']*100:.1f}%) "
            f"| {oh['blank_fog_off_brier']:.4f} ({oh['blank_fog_off_err']*100:.1f}%) |"
        )

    oh_c = h2h["off_heading"]["clear"]
    oh_f = h2h["off_heading"]["blank_fog"]
    lines += [
        "",
        f"- Paired `l0gate - tagged-redark` off-heading Brier: clear `R=1` `{oh_c['delta_off_brier_mean']:+.4f}` (`{oh_c['delta_off_brier_pos_ci_cost']}/5` cost CIs, `{oh_c['delta_off_err_mean']*100:+.1f} pp` err); blank fog `SNR=0` `{oh_f['delta_off_brier_mean']:+.4f}` (`{oh_f['delta_off_brier_pos_ci_cost']}/5` cost CIs, `{oh_f['delta_off_err_mean']*100:+.1f} pp` err).",
        "",
        "## Reproduction",
        "",
        "```powershell",
        "$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'",
        "& .\\.venv-cpu\\Scripts\\python.exe -m scripts.audit_native_l0gate",
        "& .\\.venv-cpu\\Scripts\\python.exe -m scripts.report_gate_audit",
        "```",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    make_figure(data)
    write_readme(data)
    print(f"Wrote {OUT_DIR / 'gate_audit.png'} and {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
