"""Generate the 3 visual & quantitative Gate A.5 decision figures (PyTorch-free)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A5_DIR = Path("docs/evidence/afterimage-wm-gate-a5")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def make_fig1_visual_leakage(s: dict, vis: np.lib.npyio.NpzFile) -> None:
    keys = [
        ("pusht_push_then_stop", "PushT: Push-Then-Stop\n(t=11, stopped since t=5)"),
        ("tabletop_multi_contact_cascade", "3D TabletopMJ:\nMulti-Contact Cascade (t=11)"),
        ("tabletop_occlusion_disocclusion", "3D TabletopMJ:\nUnder-Bridge Emergence (t=11)"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.6))
    for r, (k, row_title) in enumerate(keys):
        rgb_ref = vis[f"{k}__rgb_ref_t11"]
        rgb_sib = vis[f"{k}__rgb_sib_t11"]
        rmask = vis[f"{k}__rgb_mask_t11"]
        derr = vis[f"{k}__dino_err_t11"]
        leak = s["regimes"][k]["dinov2_contextual_leakage_mean"] * 100.0

        axes[r, 0].imshow(rgb_ref); axes[r, 0].set_title(f"Reference (t=11)" if r == 0 else "", fontsize=9.5)
        axes[r, 0].set_ylabel(row_title, fontsize=8.8, fontweight="bold")
        axes[r, 1].imshow(rgb_sib); axes[r, 1].set_title(f"Counterfactual Sibling (t=11)" if r == 0 else "", fontsize=9.5)
        axes[r, 2].imshow(rmask, cmap="Greys", vmin=0, vmax=1)
        axes[r, 2].set_title(f"RGB-Changed Patches ({int(rmask.sum())}/196)" if r > 0 else f"RGB-Changed Patches ({int(rmask.sum())}/196)", fontsize=9.0)
        im = axes[r, 3].imshow(derr, cmap="magma")
        axes[r, 3].set_title(f"DINOv2-S Residual Energy (leak={leak:.1f}%)", fontsize=9.0)
        fig.colorbar(im, ax=axes[r, 3], fraction=0.046, pad=0.03)
        for c in range(4):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)

    fig.suptitle("Gate A.5 Visual Audit: Real Cloned RGB Trajectories vs. Frozen DINOv2-Small (14x14) Residual Energy", fontsize=11.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(A5_DIR / "fig_a5_1_visual_leakage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig2_strict_vs_persistent(s: dict) -> None:
    ks = [16, 24, 32, 48, 64, 96, 196]
    ks_dep = [16, 32, 48, 64]
    xp = np.arange(len(ks))
    xp_dep = [ks.index(k) for k in ks_dep]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    panels = [
        ("pusht_contact_push", "PushT: Contact Push"),
        ("pusht_push_then_stop", "PushT: Push-Then-Stop"),
        ("pusht_simultaneous_motion", "PushT: Simultaneous Motion"),
        ("tabletop_multi_contact_cascade", "TabletopMJ: Multi-Contact Cascade"),
        ("tabletop_move_and_stop", "TabletopMJ: Move-and-Stop"),
        ("tabletop_occlusion_disocclusion", "TabletopMJ: Occlusion / Disocclusion"),
    ]
    for ax, (rk, title) in zip(axes.ravel(), panels):
        r = s["regimes"][rk]
        sr = [r["modes"]["strict_replace_oracle"][f"k={k}"]["retained_energy_mean"] * 100.0 for k in ks]
        pr = [r["modes"]["persistent_residual_oracle"][f"k={k}"]["retained_energy_mean"] * 100.0 for k in ks]
        ds = [r["deployable_router_heldout6"]["strict_replace_deployable"][f"k={k}"]["retained_energy_mean"] * 100.0 for k in ks_dep]
        dp = [r["deployable_router_heldout6"]["persistent_residual_deployable"][f"k={k}"]["retained_energy_mean"] * 100.0 for k in ks_dep]

        ax.plot(xp, sr, "-o", color="#546e7a", lw=2.0, ms=5.5, label="Oracle: Strict-Replace")
        ax.plot(xp, pr, "-s", color="#1e88e5", lw=2.2, ms=6.0, label="Oracle: Persistent-Residual (Carry)")
        ax.plot(xp_dep, ds, "--^", color="#fb8c00", lw=1.9, ms=5.5, label="Deployable Router: Strict-Replace")
        ax.plot(xp_dep, dp, "-D", color="#d81b60", lw=2.1, ms=5.8, label="Deployable Router: Persistent-Residual")

        # Annotate k=32 goal top-1 & spearman for Oracle Persistent vs Strict!
        p32 = r["modes"]["persistent_residual_oracle"]["k=32"]
        s32 = r["modes"]["strict_replace_oracle"]["k=32"]
        ax.text(
            0.98, 0.05,
            f"k=32 Goal Rank / Top-1:\nOracle Strict: rho={s32['goal_spearman']:.3f}, top1={s32['goal_top1_pct']:.0f}%\n"
            f"Oracle Persist: rho={p32['goal_spearman']:.3f}, top1={p32['goal_top1_pct']:.0f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f7fa", edgecolor="#b0bec5"),
        )
        ax.set_xticks(xp); ax.set_xticklabels([str(k) for k in ks], fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Active token budget k (out of 196)")
        ax.set_ylabel("Retained DINOv2 residual energy (%)")
        ax.set_title(title, pad=7)
        if rk == "pusht_contact_push":
            ax.legend(fontsize=7.3, loc="upper left", frameon=True)

    fig.suptitle("Gate A.5 Representation Feasibility: Strict-Replace vs. Persistent Branch Residuals (Oracle & Deployable Router)", fontsize=11.3, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(A5_DIR / "fig_a5_2_strict_vs_persistent.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3_cuda_and_stress(s: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15, 1.25]})
    rows = s["cuda_persistent_residual_audit"]["rows"]
    configs = [(64, 5), (128, 5), (256, 5), (128, 10), (256, 10)]
    clabs = [f"B={b}\nH={h}" for b, h in configs]
    x = np.arange(len(configs))
    w = 0.20

    modes = [
        ("dense", "Dense (k=196)", "#455a64"),
        ("strict_replace", "Strict-Replace (k=32)", "#1e88e5"),
        ("persistent_residual", "Persistent-Res (k=32)", "#d81b60"),
        ("active_only", "Active-Only (k=32)", "#26a69a"),
    ]
    # Panel A: CUDA Latency
    ax = axes[0]
    for mi, (mk, mlab, col) in enumerate(modes):
        vals = [next(r["ms"] for r in rows if r["B"] == b and r["H"] == h and r["mode"] == mk) for b, h in configs]
        ax.bar(x + (mi - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.4, label=mlab)
    ax.set_xticks(x); ax.set_xticklabels(clabs, fontsize=8)
    ax.set_ylabel("CUDA Graph median latency (ms, lower is better)")
    ax.set_title("A. RTX 3050 CUDA Latency (FP16, 10.7M params)", pad=8)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel B: Peak Allocated VRAM
    ax = axes[1]
    for mi, (mk, mlab, col) in enumerate(modes):
        vals = [next(r["peak_mib"] for r in rows if r["B"] == b and r["H"] == h and r["mode"] == mk) for b, h in configs]
        ax.bar(x + (mi - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.4, label=mlab)
    ax.set_xticks(x); ax.set_xticklabels(clabs, fontsize=8)
    ax.set_ylabel("Peak PyTorch CUDA allocated memory (MiB)")
    ax.set_title("B. RTX 3050 Peak Allocated VRAM", pad=8)

    # Panel C: All 7 Regimes at k=32 (Leakage vs Retained Energy vs Goal Spearman)
    ax = axes[2]
    reg_list = [
        ("pusht_contact_push", "PushT\nContact"),
        ("pusht_push_then_stop", "PushT\nStop"),
        ("pusht_simultaneous_motion", "PushT\nSimul"),
        ("tabletop_multi_contact_cascade", "MJ\nCascade"),
        ("tabletop_move_and_stop", "MJ\nStop"),
        ("tabletop_occlusion_disocclusion", "MJ\nOccl"),
        ("tabletop_background_shift_stress", "MJ\nBgShift"),
    ]
    xr = np.arange(len(reg_list))
    w2 = 0.25
    sr_v = [s["regimes"][rk]["modes"]["strict_replace_oracle"]["k=32"]["retained_energy_mean"] * 100.0 for rk, _ in reg_list]
    pr_v = [s["regimes"][rk]["modes"]["persistent_residual_oracle"]["k=32"]["retained_energy_mean"] * 100.0 for rk, _ in reg_list]
    lk_v = [s["regimes"][rk]["dinov2_contextual_leakage_mean"] * 100.0 for rk, _ in reg_list]
    ax.bar(xr - w2, sr_v, width=w2, color="#546e7a", edgecolor="black", lw=0.4, label="Strict-Replace ret. % (k=32)")
    ax.bar(xr, pr_v, width=w2, color="#1e88e5", edgecolor="black", lw=0.4, label="Persistent-Res ret. % (k=32)")
    ax.bar(xr + w2, lk_v, width=w2, color="#ef5350", edgecolor="black", lw=0.4, alpha=0.85, label="DINOv2 leakage outside RGB %")
    ax.set_xticks(xr); ax.set_xticklabels([lb for _, lb in reg_list], fontsize=7.6)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.set_title("C. All 7 Regimes at k=32: Retention vs. DINOv2 Leakage", pad=8)
    ax.legend(fontsize=7.1, loc="upper right")

    fig.suptitle("Gate A.5 Hardware & Stress Audit: Persistent-Residual CUDA Cost & Failure Regimes", fontsize=11.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(A5_DIR / "fig_a5_3_cuda_and_stress.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _style()
    s = json.loads((A5_DIR / "gate_a5_summary.json").read_text(encoding="utf-8"))
    vis = np.load(A5_DIR / "gate_a5_visual_samples.npz")
    make_fig1_visual_leakage(s, vis)
    make_fig2_strict_vs_persistent(s)
    make_fig3_cuda_and_stress(s)
    print(f"Generated 3 Gate A.5 figures in {A5_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
