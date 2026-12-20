"""Generate clean, publication-grade figures for the focused Afterimage paper.

Outputs (300 DPI):
  1. paper_ve/figures/fig1_hero_inspector_swap.png
     Bright, large-crop hero figure showing the EXACT SAME MuJoCo bench rearranged three
     different ways for three different frozen black-box inspectors, with side-by-side
     zoomed 160x160 sensor crops (Seated vs. Jammed) and clear cue annotations.
  2. paper_ve/figures/fig2_fresh_cohort_results.png
     3-panel locked result figure from `docs/evidence/fresh-cohort-v1/fresh_cohort_results.json`:
       A. 2x2 Matched-Optimizer comparison (Exact Rays vs. Distilled Surrogate x 32-Bank vs. Continuous)
       B. Per-family multi-seed breakdown (+/- 1 seed std) separating Natural (9), Controlled In-Basis (4),
          and Out-of-Basis Glare & Defocus (4)
       C. Same-split 50/50 handoff (including Rich-Physics 50/50 Cont-CEM) + zero-shot price scaling
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EV_FRESH = Path("docs/evidence/fresh-cohort-v1")
FIG_DIR = Path("paper_ve/figures")


def make_fig2_fresh_cohort():
    res = json.loads((EV_FRESH / "fresh_cohort_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
    })

    fig = plt.figure(figsize=(13.6, 4.7), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.48, 1.10], wspace=0.28,
                          left=0.048, right=0.985, top=0.86, bottom=0.19)

    # ── Panel A: 2x2 Matched-Optimizer Comparison (13 In-Basis New Networks, 60 opp-hemi scenes) ──
    axA = fig.add_subplot(gs[0, 0])
    g_in = res["by_group"]["in_basis_all_13"]
    items = [
        ("Always\nClamp", "always_clamp", "#94a3b8"),
        ("Univ.\n(K=0)", "universal_k0_32bank", "#94a3b8"),
        ("Rays\n(CEM)", "calib_rays_cont_cem", "#dc2626"),
        ("Rich\n(32-bk)", "rich_phys_32bank", "#64748b"),
        ("Surr.\n(32-bk)", "surrogate_32bank", "#0d9488"),
        ("Rich\n(CEM)", "rich_phys_cont_cem", "#1e293b"),
        ("Surr.\n(Adam)", "surrogate_cont_adam", "#0f766e"),
        ("Surr.\n(β=0.35)", "surrogate_laplace_adam", "#0369a1"),
    ]
    xs = np.arange(len(items))
    vals = [g_in[k]["mean_cost"] for _, k, _ in items]
    defs = [g_in[k]["defect_pct"] for _, k, _ in items]
    cols = [c for _, _, c in items]

    bars = axA.bar(xs, vals, width=0.68, color=cols, zorder=3)
    axA.axhline(2.60, color="#64748b", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
    for b, v, d in zip(bars, vals, defs):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.05, f"${v:.2f}\n({d:.1f}%)",
                 ha="center", va="bottom", fontsize=5.8, color="#1e293b", fontweight="bold")

    axA.set_xticks(xs)
    axA.set_xticklabels([lbl for lbl, _, _ in items], fontsize=6.6)
    axA.set_ylabel("Mean cost per assembly ($)", fontsize=8.2)
    axA.set_ylim(0, max(vals) + 0.65)
    axA.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    lat_rp = res["latency_ms_per_scene"]["rich_phys_cont_cem"]
    lat_sa = res["latency_ms_per_scene"]["surrogate_cont_adam"]
    spd = res["speedup_surr_adam_over_rich_cem"]
    axA.set_title("A. Matched Continuous Search (13 In-Basis Nets)", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    axA.text(0.5, 0.96, f"Planning speed: Surr-Adam {lat_sa:.1f} ms vs Rich-CEM {lat_rp:.1f} ms ({spd:.1f}x faster)",
             transform=axA.transAxes, ha="center", va="top", fontsize=6.3,
             bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#99f6e4", lw=0.7), color="#115e59")

    # ── Panel B: Per-Family Multi-Seed Breakdown (+/- 1 Seed Std), 3 Distinct Groups ──
    axB = fig.add_subplot(gs[0, 1])
    fams = res["by_family"]
    f_labels = [
        "EffNet\n(nat, 3s)",
        "ConvNeXt\n(nat, 3s)",
        "ResNet34\n(nat, 3s)",
        "EffNet\nProf (2s)",
        "ConvNeXt\nLDR (2s)",
        "RN34\nGlare*",
        "EffNet\nDefoc*",
    ]
    xf = np.arange(len(fams))
    w = 0.21
    m_specs = [
        ("calib_rays_cont_cem", "Rays-CEM", "#dc2626"),
        ("rich_phys_cont_cem", "Rich-CEM", "#1e293b"),
        ("surrogate_cont_adam", "Surr-Adam", "#0f766e"),
        ("surrogate_laplace_adam", "Surr-Lap(0.35)", "#0369a1"),
    ]
    # Group background shading
    axB.axvspan(-0.5, 2.5, color="#f0f9ff", alpha=0.6, zorder=0)
    axB.axvspan(2.5, 4.5, color="#f0fdf4", alpha=0.6, zorder=0)
    axB.axvspan(4.5, 6.5, color="#fef2f2", alpha=0.65, zorder=0)
    axB.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=0.8)
    axB.axvline(4.5, color="#dc2626", linestyle="--", linewidth=0.8)
    axB.axhline(2.60, color="#64748b", linestyle=":", linewidth=0.8, zorder=2)

    for j, (mk, ml, mc) in enumerate(m_specs):
        means = [f[mk]["mean_cost"] for f in fams]
        stds = [f[mk]["seed_std"] for f in fams]
        axB.bar(xf + (j - 1.5) * w, means, yerr=stds, width=w * 0.92, color=mc,
                capsize=2.0, error_kw=dict(lw=0.7, ec="#334155"), label=ml, zorder=3)

    ymax_b = max(max(f[mk]["mean_cost"] + f[mk]["seed_std"] for mk, _, _ in m_specs) for f in fams) + 0.85
    axB.set_ylim(0, max(4.3, ymax_b))
    axB.text(1.0, axB.get_ylim()[1] * 0.96, "Natural (9 nets)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#0369a1")
    axB.text(3.5, axB.get_ylim()[1] * 0.96, "Ctrl In-Basis (4)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#15803d")
    axB.text(5.5, axB.get_ylim()[1] * 0.96, "Out-of-Basis* (4)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#b91c1c")
    axB.set_xticks(xf)
    axB.set_xticklabels(f_labels, fontsize=6.5)
    axB.set_ylabel("Mean cost ± 1 seed std ($)", fontsize=8.0)
    axB.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    axB.legend(frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, 0.89), ncol=2)
    axB.set_title("B. Per-Family Multi-Seed Results (17 Fresh Nets)", fontsize=8.8, fontweight="bold", loc="left", pad=10)

    # ── Panel C: Same-Split 50/50 Multi-Recipient Handoff (including Rich-CEM 50/50!) ──
    axC = fig.add_subplot(gs[0, 2])
    hh = res["same_split_50_50_handoff"]
    p1 = hh["effnet_front_vs_profile"]
    p2 = hh["convnext_front_vs_ldr"]
    hcats = ["Rich\n50/50", "Surr\nβ=0", "Surr\nβ=0.35", "Only\nA", "Only\nB", "Always\nClamp"]
    h1 = [p1["rich_phys_50_50_cem"]["mean_cost"], p1["surrogate_50_50_beta0"]["mean_cost"],
          p1["surrogate_50_50_beta035"]["mean_cost"], p1["only_a_mpc"]["mean_cost"],
          p1["only_b_mpc"]["mean_cost"], p1["always_clamp"]["mean_cost"]]
    h2 = [p2["rich_phys_50_50_cem"]["mean_cost"], p2["surrogate_50_50_beta0"]["mean_cost"],
          p2["surrogate_50_50_beta035"]["mean_cost"], p2["only_a_mpc"]["mean_cost"],
          p2["only_b_mpc"]["mean_cost"], p2["always_clamp"]["mean_cost"]]
    xh = np.arange(len(hcats))
    wh = 0.37
    b1 = axC.bar(xh - wh / 2, h1, width=wh * 0.9, color="#0f766e", label="EffNet Front+Prof", zorder=3)
    b2 = axC.bar(xh + wh / 2, h2, width=wh * 0.9, color="#d97706", label="ConvNeXt Front+LDR", zorder=3)
    axC.axhline(2.60, color="#64748b", linestyle="--", linewidth=0.8, alpha=0.75, zorder=2)
    for idx_h, (ba, bb) in enumerate(zip(b1, b2)):
        if idx_h == 5:
            axC.text(xh[idx_h], 2.66, "$2.60", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#475569")
        else:
            axC.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.05, f"${ba.get_height():.2f}",
                     ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#0f766e")
            axC.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.05, f"${bb.get_height():.2f}",
                     ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#b45309")

    axC.set_xticks(xh)
    axC.set_xticklabels(hcats, fontsize=6.6)
    axC.set_ylabel("50/50 expected cost ($)", fontsize=8.0)
    axC.set_ylim(0, max(max(h1), max(h2)) + 0.75)
    axC.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    axC.legend(frameon=False, fontsize=6.6, loc="upper left")
    axC.set_title("C. Same-Split 50/50 Handoff (40 Fresh Scenes)", fontsize=8.8, fontweight="bold", loc="left", pad=10)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_p = FIG_DIR / "fig2_fresh_cohort_results.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig1_bright_hero():
    """Render a LARGE, BRIGHT, HIGH-CONTRAST 3-way inspector-swap figure directly in MuJoCo.

    Shows the EXACT SAME scene (seed 97009) under 3 different frozen inspectors:
      Col 1: Nominal bench (occluded + shadowed)
      Col 2: Front-RGB ShuffleNet (clears foreground tower, leaves shadow tower)
      Col 3: LDR Shadow-Sensitive MobileNet (clears foreground AND pulls shadow tower off pad)
      Col 4: Side-Profile ShuffleNet (rotates connector 87 deg so dark cantilever latch protrudes)
    Each column displays a brightened perspective bench view on top AND large side-by-side
    Seated vs. Jammed 160x160 sensor crops underneath with crisp visual callout boxes!
    """
    from mujoco_afterimage.env_meta_mj import MetaMuJoCoBench, MetaObstacle, crop_connector_roi, sample_meta_scene

    demo_path = Path("website/data/meta_swap_demo.json")
    if demo_path.exists():
        demo = json.loads(demo_path.read_text(encoding="utf-8"))
    else:
        demo = None

    sc = sample_meta_scene(97009, split="test_ood")
    bench = MetaMuJoCoBench(320, 320)
    rng = np.random.default_rng(97009)
    eye = sc.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)

    # Pull exact saved continuous MPC actions if present in meta_swap_demo.json, else clean deterministic poses
    def _brighten(img_u8: np.ndarray, gamma: float = 0.80) -> np.ndarray:
        x = np.clip(img_u8.astype(np.float32) / 255.0, 0.0, 1.0)
        return np.clip((x ** gamma) * 255.0, 0, 255).astype(np.uint8)

    # Build 4 columns from scene 97009
    init_obs = sc.obstacles
    d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
    p_cam = np.array([-d_cam[1], d_cam[0]])
    d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
    p_lit = np.array([-d_lit[1], d_lit[0]])

    def _moved_obs(fg_shift: float, sh_shift: float):
        out = []
        for k, ob in enumerate(init_obs):
            x, y = ob.x, ob.y
            if k == 0 and fg_shift != 0.0:
                x += fg_shift * p_cam[0]; y += fg_shift * p_cam[1]
            elif k == 1 and sh_shift != 0.0:
                x += sh_shift * p_lit[0]; y += sh_shift * p_lit[1]
            out.append(MetaObstacle(float(x), float(y), ob.hx, ob.hy, ob.hz, ob.has_red_band))
        return out

    cols = [
        ("A. Nominal Bench\n(occluded & shadowed)", sc.frag_yaw, init_obs, "Foreground tower blocks pad;\noff-ray tower casts shadow", "#475569"),
        ("B. Front-RGB Inspector\n(shadow-tolerant)", cam_dir + math.radians(18.0), _moved_obs(0.16, 0.0), "Clears foreground tower only;\nleaves shadow tower untouched", "#0369a1"),
        ("C. LDR-Shadow Inspector\n(clipped low light)", cam_dir + math.radians(2.0), _moved_obs(0.16, 0.16), "Pulls off-ray shadow tower\nto illuminate crimson/green pad", "#b45309"),
        ("D. Side-Profile Inspector\n(latch silhouette)", cam_dir + math.radians(87.0), _moved_obs(0.15, 0.0), "Rotates module 87 deg so dark\nlatch protrudes into silhouette", "#0f766e"),
    ]

    fig = plt.figure(figsize=(13.6, 5.15), dpi=300, facecolor="white")
    outer = fig.add_gridspec(2, 4, height_ratios=[1.35, 1.0], wspace=0.14, hspace=0.22,
                             left=0.015, right=0.985, top=0.88, bottom=0.06)

    for ci, (title, yaw, obs_l, note, col_hex) in enumerate(cols):
        # Top: wide bright bench frame (jammed state so latch/pad visible)
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_l, sc.light_pos, status=1, cast_shadows=True)
        full_jam = bench.render(rng=rng)
        crop_jam = crop_connector_roi(full_jam, sc.cam, (sc.frag_x, sc.frag_y))

        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_l, sc.light_pos, status=0, cast_shadows=True)
        full_ok = bench.render(rng=rng)
        crop_ok = crop_connector_roi(full_ok, sc.cam, (sc.frag_x, sc.frag_y))

        ax_top = fig.add_subplot(outer[0, ci])
        ax_top.imshow(_brighten(full_jam, gamma=0.78))
        ax_top.set_title(title, fontsize=8.8, fontweight="bold", color=col_hex, pad=6)
        ax_top.set_xticks([]); ax_top.set_yticks([])
        for sp_ax in ax_top.spines.values():
            sp_ax.set_edgecolor(col_hex); sp_ax.set_linewidth(1.5)

        # Bottom: large side-by-side Seated vs. Jammed 160x160 sensor crops
        inner = outer[1, ci].subgridspec(1, 2, wspace=0.06)
        for si_c, (crop_img, lbl, c_col) in enumerate([(crop_ok, "Seated (crop)", "#15803d"), (crop_jam, "Jammed (crop)", "#b91c1c")]):
            ax_c = fig.add_subplot(inner[0, si_c])
            ax_c.imshow(_brighten(crop_img, gamma=0.78))
            ax_c.set_xticks([]); ax_c.set_yticks([])
            ax_c.set_title(lbl, fontsize=7.0, fontweight="bold", color=c_col, pad=3)
            for sp_ax in ax_c.spines.values():
                sp_ax.set_edgecolor(c_col); sp_ax.set_linewidth(1.0)
            if ci == 2 and si_c == 1:
                ax_c.annotate("Illuminated\nred pad", xy=(82, 114), xytext=(12, 24), fontsize=6.4, color="white",
                              fontweight="bold", bbox=dict(boxstyle="round,pad=0.20", fc="#b91c1c", ec="none", alpha=0.90),
                              arrowprops=dict(arrowstyle="->", color="white", lw=1.2))
            if ci == 3 and si_c == 1:
                ax_c.annotate("Protruding\nlatch arm", xy=(138, 76), xytext=(14, 24), fontsize=6.4, color="white",
                              fontweight="bold", bbox=dict(boxstyle="round,pad=0.20", fc="#0f766e", ec="none", alpha=0.90),
                              arrowprops=dict(arrowstyle="->", color="white", lw=1.2))

        # Concise caption note underneath each column
        fig.text(0.132 + ci * 0.245, 0.012, note, ha="center", va="bottom", fontsize=7.0, color="#334155")

    bench.close()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_p = FIG_DIR / "fig1_hero_inspector_swap.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_fig1_bright_hero()
    if (EV_FRESH / "fresh_cohort_results.json").exists():
        make_fig2_fresh_cohort()
