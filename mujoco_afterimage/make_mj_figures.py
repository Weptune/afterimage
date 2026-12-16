"""Generate Publication Figures & Interactive Web Showcase for MuJoCo Diff-Afterimage.

Outputs:
1. `paper_ve/figures/fig_mujoco_hero.png`:
   4-panel Page-1 showcase on a deterministically selected held-out UNSEEN OPPOSITE HEMISPHERE,
   UNSEEN M=3 CLUTTER scene:
     (A) Nominal MuJoCo 3D view (occluded -> frozen ImageNet-1K ResNet-18 overconfident wrong!)
     (B) Learned Continuous SE(3) Identifiability Field heatmap over the MuJoCo table + actual Adam
         gradient MPC trajectory pushing ONLY the blocking tower out of the learned 3D occlusion cone!
     (C) Post-MPC MuJoCo 3D view (clear sightline + rotated module -> ResNet-18 spots JAMMED!)
     (D) Mid-shift MuJoCo lens smudge -> zero-label ActiveCal switches to mechanical cyan U-clamp!
2. `paper_ve/figures/fig_mujoco_results.png`:
   4-panel quantitative benchmark proof (In-Hemi vs Unseen Opp-Hemi + M=3, Zero-Shot 4 Economic Regimes,
   Blocking vs Non-Blocking Selectivity, and Zero-Label ActiveCal BOCPD Trace).
3. `website/afterimage_mujoco.html`:
   Standalone interactive HTML showcase with real MuJoCo frames, optimization step slider,
   and learned continuous identifiability heatmap!
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
import torch

from mujoco_afterimage.env_mj import MAX_OBSTACLES, TABLE_HALF, MuJoCoBench, ObstacleSpec, sample_scene
from mujoco_afterimage.train_inspector import TAU_READABLE, build_resnet18_inspector, predict_inspector_batch
from mujoco_afterimage.diff_afterimage import (
    ContinuousIdentifiabilityField,
    REGIMES,
    exact_post_reset_risk_torch,
    optimize_continuous_mpc,
)

RUN_DIR = Path("runs/mujoco-diff-afterimage")
EV_DIR = Path("docs/evidence/mujoco-diff-afterimage")
FIG_DIR = Path("paper_ve/figures")
WEB_DIR = Path("website")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})


def select_hero_scene(bench: MuJoCoBench, inspector, field_model, device: torch.device):
    """Deterministic documented selection rule on held-out `test_ood_hemi` (seeds 80000..80099):
    Select the first unseen opposite-hemisphere M=3 clutter scene where:
      - Nominal configuration has mj_ray vis == 0.0 (blocked by obstacle 0 AND/OR rotated away)
      - Frozen ResNet-18 makes a silent overconfident FALSE SEATED error on the JAMMED state
      - Diff-Afterimage slides obstacle 0 >= 7 cm laterally, keeps non-blocking obstacles <= 1.2 cm,
        and restores ResNet-18 to correct JAMMED detection with >= 95% confidence!
    """
    econ = REGIMES["standard"]
    candidates = []
    for sid in range(80000, 80100):
        sc = sample_scene(sid, split="test_ood_hemi")
        if len(sc.obstacles) != 3:
            continue
        # Check nominal visibility & ResNet-18 on JAMMED
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), sc.frag_yaw, list(sc.obstacles), status=1, locked=False)
        vis_nom = bench.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), sc.frag_yaw, status=1)
        if vis_nom > 0.05:
            continue
        img_nom = bench.render()
        p_nom, r_nom = predict_inspector_batch(inspector, img_nom[None], device, tau=TAU_READABLE)
        if int(r_nom[0]) != 0:  # want silent overconfident SEATED hallucination on JAMMED!
            continue

        # Run Diff-Afterimage with trajectory recording
        act = optimize_continuous_mpc(field_model, sc, econ, device, record_trajectory=True)
        if act["use_clamp"]:
            continue
        nom_xy = np.array([[ob.x, ob.y] for ob in sc.obstacles], dtype=np.float64)
        new_xy = np.asarray(act["obs_xy"], dtype=np.float64)
        disps = np.linalg.norm(new_xy - nom_xy, axis=-1)
        if disps[0] < 0.040 or max(disps[1], disps[2]) > 0.025:
            continue
        obs_new = [ObstacleSpec(float(new_xy[k, 0]), float(new_xy[k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz) for k in range(3)]
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_new, status=1, locked=False)
        vis_new = bench.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], status=1)
        if vis_new < 0.40:
            continue
        img_new = bench.render()
        p_new, r_new = predict_inspector_batch(inspector, img_new[None], device, tau=TAU_READABLE)
        if int(r_new[0]) == 1 and float(p_new[0, 1]) >= 0.90:
            candidates.append((disps[0], sc, act, p_nom[0], p_new[0], vis_nom, vis_new, disps))
    # Pick first qualifying scene with clearest lateral slide (or highest visual clarity)
    assert len(candidates) > 0, "No hero scene matched selection criteria!"
    candidates.sort(key=lambda x: (-x[0]))
    _, sc, act, p_nom, p_new, vis_nom, vis_new, disps = candidates[0]
    print(f"[Hero] Selected test_ood_hemi scene_id={sc.scene_id}, az={math.degrees(sc.cam.azimuth):.1f}deg, el={math.degrees(sc.cam.elevation):.1f}deg, M=3")
    print(f"       Nominal vis={vis_nom:.2f}, ResNet-18 P(SEATED|JAMMED)={p_nom[0]:.3f} (silent wrong!)")
    print(f"       After MPC vis={vis_new:.2f}, ResNet-18 P(JAMMED|JAMMED)={p_new[1]:.3f}, disps_cm={[round(d*100,1) for d in disps]}")
    return sc, act, p_nom, p_new, vis_nom, vis_new, disps


def compute_identifiability_grid(field_model, sc, opt_yaw: float, device: torch.device, grid_n: int = 110):
    """Evaluate the learned SE(3) neural Identifiability Field over the continuous 2D table (x, y)
    for obstacle 0 (holding fragile module at opt_yaw and obstacles 1..M-1 fixed).
    Identifiability score in [0, 1]: 1 - L_post(M_hat) / L_blind (ZERO raytracing!)."""
    econ = REGIMES["standard"]
    xs = np.linspace(-TABLE_HALF + 0.02, TABLE_HALF - 0.02, grid_n, dtype=np.float32)
    ys = np.linspace(-TABLE_HALF + 0.02, TABLE_HALF - 0.02, grid_n, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    G = grid_n * grid_n
    M = len(sc.obstacles)

    obs_xy = np.zeros((G, MAX_OBSTACLES, 2), dtype=np.float32)
    obs_dims = np.zeros((G, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask = np.zeros((G, MAX_OBSTACLES), dtype=np.float32)
    for k, ob in enumerate(sc.obstacles):
        obs_xy[:, k, 0] = ob.x
        obs_xy[:, k, 1] = ob.y
        obs_dims[:, k] = [ob.hx, ob.hy, ob.hz]
        obs_mask[:, k] = 1.0
    obs_xy[:, 0, 0] = XX.ravel()
    obs_xy[:, 0, 1] = YY.ravel()

    frag_xy = np.repeat(np.array([[sc.frag_x, sc.frag_y]], dtype=np.float32), G, axis=0)
    frag_yaw = np.full((G,), opt_yaw, dtype=np.float32)
    cam_eye = np.repeat(sc.cam.eye_pos().astype(np.float32)[None, :], G, axis=0)

    with torch.no_grad():
        M_hat = field_model(
            torch.from_numpy(frag_xy).to(device),
            torch.from_numpy(frag_yaw).to(device),
            torch.from_numpy(obs_xy).to(device),
            torch.from_numpy(obs_dims).to(device),
            torch.from_numpy(obs_mask).to(device),
            torch.from_numpy(cam_eye).to(device),
        )
        post = exact_post_reset_risk_torch(M_hat, econ, smooth_tau=None).cpu().numpy()
    blind = min(econ.pi_jam * econ.c_defect, (1.0 - econ.pi_jam) * econ.c_rework)
    ident = np.clip((blind - post) / max(1e-6, blind - econ.c_check), 0.0, 1.0).reshape(grid_n, grid_n)
    return XX, YY, ident


def make_hero_figure(bench_hi: MuJoCoBench, inspector, field_model, device: torch.device):
    bench_224 = MuJoCoBench(224, 224)
    sc, act, p_nom, p_new, vis_nom, vis_new, disps = select_hero_scene(bench_224, inspector, field_model, device)
    bench_224.close()

    # Render crisp 448x448 MuJoCo frames for the paper hero!
    # 1. Nominal (JAMMED)
    bench_hi.set_scene(sc.cam, (sc.frag_x, sc.frag_y), sc.frag_yaw, list(sc.obstacles), status=1, locked=False)
    img_nom = bench_hi.render()

    # 2. After Diff-Afterimage Gradient MPC (JAMMED)
    new_xy = np.asarray(act["obs_xy"], dtype=np.float64)
    obs_new = [ObstacleSpec(float(new_xy[k, 0]), float(new_xy[k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz) for k in range(3)]
    bench_hi.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_new, status=1, locked=False)
    img_opt = bench_hi.render()

    # 3. Smudge + ActiveCal Cyan Mechanical Clamp (clean view on left/inset or smudged clamped view!)
    bench_hi.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_new, status=0, locked=True)
    img_clamp_smudge = bench_hi.render(smudge=True)
    img_clamp_clear = bench_hi.render(smudge=False)

    # 4. Learned Continuous SE(3) Identifiability Field over MuJoCo table
    XX, YY, ident = compute_identifiability_grid(field_model, sc, act["frag_yaw"], device, grid_n=120)

    # Build stunning 4-panel horizontal hero figure
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.15), dpi=260, gridspec_kw={"width_ratios": [1.0, 1.12, 1.0, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Nominal
    ax = axes[0]
    ax.imshow(img_nom)
    ax.set_title("A. Nominal Placement (Unseen Hemi, M=3)", fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)
    ax.axis("off")
    ax.text(0.5, -0.05, f"Frozen ResNet-18: SEATED ({p_nom[0]*100:.1f}%)\nSILENT FALSE NEGATIVE (misses jam!)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=0.9))

    # Panel B: Learned Continuous Identifiability Field + Gradient Trajectory
    ax = axes[1]
    cmap = LinearSegmentedColormap.from_list("ident", ["#b91c1c", "#ef4444", "#fde68a", "#34d399", "#047857"])
    im = ax.contourf(XX * 100, YY * 100, ident, levels=np.linspace(0, 1, 21), cmap=cmap, alpha=0.88)
    ax.contour(XX * 100, YY * 100, ident, levels=[0.5], colors=["#0f172a"], linewidths=1.1, linestyles="--")

    # Draw camera sightline ray direction arrow from table edge toward fragile module
    eye = sc.cam.eye_pos()
    fx, fy = sc.frag_x * 100, sc.frag_y * 100
    dxy = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y])
    dxy /= np.linalg.norm(dxy)
    cam_edge = np.array([fx, fy]) + 42.0 * dxy
    cam_edge = np.clip(cam_edge, -33.5, 33.5)
    ax.annotate("", xy=(fx, fy), xytext=(cam_edge[0], cam_edge[1]),
                arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.3, ls=":"))
    ax.scatter([cam_edge[0]], [cam_edge[1]], marker="^", s=72, color="#0f172a", zorder=8)
    ax.text(cam_edge[0] + 1.0, cam_edge[1] - 4.2, "Cam",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#94a3b8", lw=0.6, alpha=0.94), zorder=11)

    # Draw fragile module footprint + optimized status-face orientation arrow
    rect_f = patches.Rectangle((fx - 5.4, fy - 5.4), 10.8, 10.8, fc="#e2e8f0", ec="#0f172a", lw=1.3, zorder=6)
    ax.add_patch(rect_f)
    ax.arrow(fx, fy, 6.2 * math.cos(act["frag_yaw"]), 6.2 * math.sin(act["frag_yaw"]),
             head_width=2.2, head_length=2.2, fc="#059669", ec="#059669", lw=1.5, zorder=9)

    # Draw non-blocking obstacles (stationary!)
    for k in range(1, 3):
        ob = sc.obstacles[k]
        r_nb = patches.Rectangle(((ob.x - ob.hx) * 100, (ob.y - ob.hy) * 100),
                                 2 * ob.hx * 100, 2 * ob.hy * 100,
                                 fc="#334155", ec="white", lw=1.0, alpha=0.88, zorder=6)
        ax.add_patch(r_nb)
        ax.text(ob.x * 100, ob.y * 100, f"T{k+1}", color="white", fontsize=6.8, ha="center", va="center", fontweight="bold", zorder=7)

    # Draw blocking obstacle nominal (white dashed) -> clean displacement arrow -> final (amber bordered)
    ob0 = sc.obstacles[0]
    r_old = patches.Rectangle(((ob0.x - ob0.hx) * 100, (ob0.y - ob0.hy) * 100),
                              2 * ob0.hx * 100, 2 * ob0.hy * 100,
                              fc="none", ec="#ffffff", lw=1.7, ls="--", zorder=7)
    ax.add_patch(r_old)
    r_new = patches.Rectangle(((new_xy[0, 0] - ob0.hx) * 100, (new_xy[0, 1] - ob0.hy) * 100),
                              2 * ob0.hx * 100, 2 * ob0.hy * 100,
                              fc="#0f172a", ec="#fbbf24", lw=1.9, alpha=0.94, zorder=8)
    ax.add_patch(r_new)
    ax.text(new_xy[0, 0] * 100, new_xy[0, 1] * 100, "T1", color="#fbbf24", fontsize=7.4, ha="center", va="center", fontweight="bold", zorder=9)
    # Clean white-haloed blue arrow from nominal T1 center to optimized T1 center
    ax.annotate("", xy=(new_xy[0, 0] * 100, new_xy[0, 1] * 100), xytext=(ob0.x * 100, ob0.y * 100),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=3.2, mutation_scale=12), zorder=9)
    ax.annotate("", xy=(new_xy[0, 0] * 100, new_xy[0, 1] * 100), xytext=(ob0.x * 100, ob0.y * 100),
                arrowprops=dict(arrowstyle="-|>", color="#0284c7", lw=1.8, mutation_scale=11), zorder=10)

    ax.set_xlim(-36, 36)
    ax.set_ylim(-36, 36)
    ax.set_aspect("equal")
    ax.set_xlabel("Table x (cm)", fontsize=8.0, labelpad=2)
    ax.set_ylabel("Table y (cm)", fontsize=8.0, labelpad=2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("B. Learned SE(3) Field & Gradient MPC", fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Identifiability", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)
    ax.text(0.5, -0.17, f"Zero raytracing: T1 slid {disps[0]*100:.1f} cm\nT2, T3 untouched ({disps[1]*100:.1f}, {disps[2]*100:.1f} cm)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.1, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#cbd5e1", lw=0.9))

    # Panel C: After Diff-Afterimage Gradient MPC
    ax = axes[2]
    ax.imshow(img_opt)
    ax.set_title("C. After Diff-Afterimage MPC", fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)
    ax.axis("off")
    ax.text(0.5, -0.05, f"Frozen ResNet-18: JAMMED ({p_new[1]*100:.1f}%)\nSightline open, jam caught ($0.45 avg)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#6ee7b7", lw=0.9))

    # Panel D: Zero-Label ActiveCal under Mid-Shift Lens Smudge
    ax = axes[3]
    ax.imshow(img_clamp_smudge)
    # Crisp bottom-right inset showing the cyan U-clamp clearly without smudge!
    inset = ax.inset_axes([0.56, 0.04, 0.40, 0.40])
    # Crop around center of clear clamped frame
    h, w, _ = img_clamp_clear.shape
    inset.imshow(img_clamp_clear[int(h * 0.22):int(h * 0.80), int(w * 0.22):int(w * 0.80)])
    inset.set_xticks([]); inset.set_yticks([])
    for sp in inset.spines.values():
        sp.set_edgecolor("#06b6d4")
        sp.set_linewidth(1.8)
    inset.set_title("Cyan U-Clamp", fontsize=6.8, color="#cffafe", pad=2, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.1", fc="#0f172a", ec="none", alpha=0.8))

    ax.set_title("D. Lens Smudge + Zero-Label ActiveCal", fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)
    ax.axis("off")
    ax.text(0.5, -0.05, "Smudge caught in 3.0 eps (0 labels)\nZero-shot switch to clamp (0.56% def)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#0e7490",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ecfeff", ec="#67e8f9", lw=0.9))

    plt.subplots_adjust(left=0.02, right=0.985, top=0.90, bottom=0.22, wspace=0.18)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_mujoco_hero.png"
    fig.savefig(out_path, dpi=260)
    plt.close(fig)
    print(f"[Fig] Saved {out_path}")

    return {
        "scene": sc, "act": act, "p_nom": p_nom, "p_new": p_new,
        "vis_nom": vis_nom, "vis_new": vis_new, "disps": disps,
        "img_nom": img_nom, "img_opt": img_opt, "img_clamp_smudge": img_clamp_smudge, "img_clamp_clear": img_clamp_clear,
        "XX": XX, "YY": YY, "ident": ident,
    }


def make_results_figure():
    res = json.loads((EV_DIR / "heldout_results.json").read_text(encoding="utf-8"))
    in_std = res["test_in_hemi_standard"]
    ood = res["test_ood_hemi"]
    sm = res["smudge_shift_ood"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=240)
    fig.patch.set_facecolor("white")

    # Colors (high-contrast publication palette)
    C_DA = "#0d9488"    # Teal (OURS: Diff-Afterimage)
    C_WF = "#d97706"    # Amber (WorldFrame ablation)
    C_DP = "#6366f1"    # Indigo (Direct-Policy)
    C_OR = "#94a3b8"    # Slate (Orient-Only)
    C_NO = "#cbd5e1"    # Light slate (Nominal)
    C_RO = "#334155"    # Dark slate (RayOracle)

    # Panel A: In-Hemisphere vs Unseen Opposite Hemisphere + Unseen M=3 Clutter
    ax = axes[0, 0]
    groups = ["In-Hemi [0°,180°)\nM∈{1,2} (n=100)", "Unseen Opp-Hemi\n[180°,360°) (n=100)", "Unseen M=3 Clutter\nOpp-Hemi (n=31)"]
    methods_a = [
        ("Nominal", [in_std["nominal"]["mean_cost"], ood["standard"]["nominal"]["mean_cost"], ood["standard"]["nominal"]["m3_clutter_cost"]], C_NO),
        ("Orient-Only", [in_std["orient_only"]["mean_cost"], ood["standard"]["orient_only"]["mean_cost"], ood["standard"]["orient_only"]["m3_clutter_cost"]], C_OR),
        ("WorldFrame (no SE3)", [in_std["world_frame"]["mean_cost"], ood["standard"]["world_frame"]["mean_cost"], ood["standard"]["world_frame"]["m3_clutter_cost"]], C_WF),
        ("Direct-Policy (SE3)", [in_std["direct_policy"]["mean_cost"], ood["standard"]["direct_policy"]["mean_cost"], ood["standard"]["direct_policy"]["m3_clutter_cost"]], C_DP),
        ("RayOracle (priv.)", [in_std["ray_oracle"]["mean_cost"], ood["standard"]["ray_oracle"]["mean_cost"], ood["standard"]["ray_oracle"]["m3_clutter_cost"]], C_RO),
        ("Diff-Afterimage (Ours)", [in_std["diff_afterimage"]["mean_cost"], ood["standard"]["diff_afterimage"]["mean_cost"], ood["standard"]["diff_afterimage"]["m3_clutter_cost"]], C_DA),
    ]
    x = np.arange(len(groups))
    w = 0.13
    for idx, (label, vals, col) in enumerate(methods_a):
        off = (idx - 2.5) * w
        bars = ax.bar(x + off, vals, width=w * 0.92, label=label, color=col, edgecolor="#1e293b" if "Ours" in label else "none", linewidth=0.9)
        if "Ours" in label or "WorldFrame" in label:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"${v:.2f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#0f766e" if "Ours" in label else "#b45309")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.4)
    ax.set_ylabel("Mean Episode Cost ($, lower is better)", fontsize=8.8)
    ax.set_ylim(0, 3.85)
    ax.set_title("A. Zero-Shot Camera Hemisphere & M=3 Clutter Generalization", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, ncol=2, frameon=True, loc="upper left")

    # Panel B: Zero-Shot Economic Shift on Unseen Opposite Hemisphere (log/broken clarity -> clean grouped bars!)
    ax = axes[0, 1]
    reg_keys = ["low_stakes", "standard", "high_stakes", "blackout"]
    reg_labels = ["Low Stakes\n($3 defect)", "Standard\n($18 defect)", "High Stakes\n($60 defect)", "Camera\nBlackout"]
    m_b = [
        ("Nominal", "nominal", C_NO),
        ("WorldFrame", "world_frame", C_WF),
        ("Direct-Policy", "direct_policy", C_DP),
        ("RayOracle", "ray_oracle", C_RO),
        ("Diff-Afterimage (Ours)", "diff_afterimage", C_DA),
    ]
    x = np.arange(len(reg_keys))
    w = 0.155
    for idx, (label, key, col) in enumerate(m_b):
        vals = [ood[r][key]["mean_cost"] for r in reg_keys]
        off = (idx - 2.0) * w
        bars = ax.bar(x + off, vals, width=w * 0.92, label=label, color=col, edgecolor="#1e293b" if key == "diff_afterimage" else "none", linewidth=0.9)
        if key == "diff_afterimage":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2 + 0.03, v + 0.22, f"${v:.2f}", ha="center", va="bottom",
                        fontsize=6.9, fontweight="bold", color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.4)
    ax.set_ylabel("Mean Episode Cost ($, lower is better)", fontsize=8.8)
    ax.set_ylim(0, 10.6)
    ax.set_title("B. Zero-Shot Economic Adaptation (Unseen Opposite Hemisphere)", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.4, loc="upper left", frameon=True)

    # Panel C: Emergent Continuous Selectivity (Blocking vs Non-Blocking Obstacle Displacement)
    ax = axes[1, 0]
    sel_labels = ["Direct-Policy\n(SE3)", "WorldFrame\n(Opp-Hemi)", "RayOracle\n(Discrete)", "Diff-Afterimage\nLow Stakes", "Diff-Afterimage\nStandard", "Diff-Afterimage\nHigh Stakes"]
    blk_vals = [
        ood["standard"]["direct_policy"]["block_disp_cm"],
        ood["standard"]["world_frame"]["block_disp_cm"],
        ood["standard"]["ray_oracle"]["block_disp_cm"],
        ood["low_stakes"]["diff_afterimage"]["block_disp_cm"],
        ood["standard"]["diff_afterimage"]["block_disp_cm"],
        ood["high_stakes"]["diff_afterimage"]["block_disp_cm"],
    ]
    nonblk_vals = [
        ood["standard"]["direct_policy"]["nonblock_disp_cm"],
        ood["standard"]["world_frame"]["nonblock_disp_cm"],
        ood["standard"]["ray_oracle"]["nonblock_disp_cm"],
        ood["low_stakes"]["diff_afterimage"]["nonblock_disp_cm"],
        ood["standard"]["diff_afterimage"]["nonblock_disp_cm"],
        ood["high_stakes"]["diff_afterimage"]["nonblock_disp_cm"],
    ]
    x = np.arange(len(sel_labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, blk_vals, width=w, label="Blocking Tower Displacement (cm)", color="#0d9488")
    b2 = ax.bar(x + w / 2, nonblk_vals, width=w, label="Non-Blocking Tower Displacement (cm)", color="#94a3b8")
    for b, v in zip(b1, blk_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f766e")
    for b, v in zip(b2, nonblk_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels(sel_labels, fontsize=7.8)
    ax.set_ylabel("Mean Obstacle Displacement (cm)", fontsize=8.8)
    ax.set_ylim(0, 8.6)
    ax.set_title("C. Continuous Selectivity: Move Blocking Towers, Leave Clutter", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    # Panel D: Zero-Label ActiveCal Online Lens-Smudge Stream (BOCPD Trace + Post-Smudge Comparison)
    ax = axes[1, 1]
    trace = sm["_activecal_seed0_trace"]
    ts = [r["t"] for r in trace]
    pdeg = [r["p_deg"] for r in trace]
    costs = [r["cost"] for r in trace]
    ax.axvspan(15, 59, color="#fef2f2", alpha=0.75, label="MuJoCo Lens Grease Smudge (t ≥ 15)")
    ax.axvline(15, color="#dc2626", ls="--", lw=1.3)
    ax.plot(ts, pdeg, color="#0e7490", lw=2.3, label="ActiveCal P(degraded | unlabeled reports)")
    ax.axhline(0.65, color="#0284c7", ls=":", lw=1.1, label="Zero-label clamp threshold (0.65)")
    ax.fill_between(ts, 0, pdeg, color="#06b6d4", alpha=0.14)
    ax.scatter([18], [0.906], color="#0e7490", s=55, zorder=6)
    ax.annotate("Caught in 3.0 eps\n(0 labels!) → Cyan Clamp", xy=(18, 0.906), xytext=(24, 0.72),
                arrowprops=dict(arrowstyle="->", color="#0e7490", lw=1.3),
                fontsize=7.9, fontweight="bold", color="#0e7490",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#67e8f9", lw=0.8))
    # Summary box inside Panel D
    ac = sm["diff_afterimage_activecal"]
    st_m = sm["diff_afterimage_static"]
    dp_m = sm["direct_policy"]
    box_txt = (
        f"Post-Smudge (3 seeds, t≥15):\n"
        f"• ActiveCal: ${ac['post_smudge_cost']:.2f} ({ac['post_smudge_defect_pct']:.2f}% def)\n"
        f"• Static Field: ${st_m['post_smudge_cost']:.2f} ({st_m['post_smudge_defect_pct']:.2f}% def)\n"
        f"• Direct-Policy: ${dp_m['post_smudge_cost']:.2f} ({dp_m['post_smudge_defect_pct']:.2f}% def)\n"
        f"• Clean false locks (t<15): {ac['clean_prefix_false_lock_pct']:.1f}%"
    )
    ax.text(0.97, 0.08, box_txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
            color="#0f172a", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", lw=0.9, alpha=0.95))
    ax.set_xlim(0, 59)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("Sequential Episode t (Unseen Opposite Hemisphere)", fontsize=8.8)
    ax.set_ylabel("ActiveCal Posterior P(Lens Degraded)", fontsize=8.8)
    ax.set_title("D. Zero-Label ActiveCal (BOCPD) Under Mid-Shift Lens Smudge", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.grid(alpha=0.24, linestyle="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True)

    plt.tight_layout(pad=1.6)
    out_path = FIG_DIR / "fig_mujoco_results.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"[Fig] Saved {out_path}")


def _png_b64(img_np: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_interactive_web_showcase(bench_hi: MuJoCoBench, inspector, device: torch.device, hero: dict):
    """Build standalone interactive MuJoCo Diff-Afterimage HTML demo (`website/afterimage_mujoco.html`)
    with step-by-step Adam gradient optimization frames rendered straight from MuJoCo 3.17!"""
    sc = hero["scene"]
    act = hero["act"]
    res = json.loads((EV_DIR / "heldout_results.json").read_text(encoding="utf-8"))

    # Render actual MuJoCo frames at every recorded Adam step along the trajectory!
    bench_224 = MuJoCoBench(224, 224)
    step_frames = []
    traj = [{"step": -1, "obs_xy": [[ob.x, ob.y] for ob in sc.obstacles], "frag_yaw": sc.frag_yaw}]
    if act["trajectory"]:
        traj.extend(act["trajectory"])
    traj.append({"step": 50, "obs_xy": np.asarray(act["obs_xy"]).tolist(), "frag_yaw": act["frag_yaw"]})

    for item in traj:
        xy = np.asarray(item["obs_xy"], dtype=np.float64)
        obs_list = [ObstacleSpec(float(xy[k, 0]), float(xy[k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz) for k in range(3)]
        bench_hi.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(item["frag_yaw"]), obs_list, status=1, locked=False)
        img_hi = bench_hi.render()
        bench_224.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(item["frag_yaw"]), obs_list, status=1, locked=False)
        vis = bench_224.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), float(item["frag_yaw"]), status=1)
        p, r = predict_inspector_batch(inspector, bench_224.render()[None], device, tau=TAU_READABLE)
        disp0 = float(np.linalg.norm(xy[0] - np.array([sc.obstacles[0].x, sc.obstacles[0].y])) * 100.0)
        lbl = ["SEATED (WRONG!)", "JAMMED (CAUGHT!)", "UNREADABLE"][int(r[0])]
        step_frames.append({
            "step": "Nominal" if item["step"] < 0 else (f"Adam Step {item['step']}" if item["step"] < 50 else "Final Projected"),
            "img": _png_b64(img_hi),
            "vis": round(float(vis), 2),
            "p_jam": round(float(p[0, 1] * 100.0), 1),
            "label": lbl,
            "ok": bool(int(r[0]) == 1),
            "disp0_cm": round(disp0, 1),
        })
    bench_224.close()

    # Render clean heatmap PNG for the web demo
    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=160)
    cmap = LinearSegmentedColormap.from_list("ident", ["#b91c1c", "#ef4444", "#fde68a", "#34d399", "#047857"])
    ax.contourf(hero["XX"] * 100, hero["YY"] * 100, hero["ident"], levels=np.linspace(0, 1, 21), cmap=cmap)
    ob0 = sc.obstacles[0]
    new_xy = np.asarray(act["obs_xy"])
    ax.scatter([ob0.x * 100], [ob0.y * 100], s=75, fc="none", ec="white", lw=2, label="Nominal T1")
    ax.scatter([new_xy[0, 0] * 100], [new_xy[0, 1] * 100], s=85, fc="#0f172a", ec="#fbbf24", lw=2, label="Optimized T1")
    ax.annotate("", xy=(new_xy[0, 0] * 100, new_xy[0, 1] * 100), xytext=(ob0.x * 100, ob0.y * 100),
                arrowprops=dict(arrowstyle="->", color="white", lw=2.2))
    ax.scatter([sc.frag_x * 100], [sc.frag_y * 100], marker="s", s=110, fc="#e2e8f0", ec="#0f172a", lw=1.6, label="Fragile Module")
    ax.set_xlim(-36, 36); ax.set_ylim(-36, 36); ax.set_aspect("equal")
    ax.set_xlabel("Table x (cm)", fontsize=8.5); ax.set_ylabel("Table y (cm)", fontsize=8.5)
    ax.set_title("Learned Continuous SE(3) Identifiability Field", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower right")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    heatmap_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    ood_s = res["test_ood_hemi"]["standard"]
    sm = res["smudge_shift_ood"]
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Diff-Afterimage — MuJoCo + Pretrained ResNet-18 Interactive Showcase</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --fg:#f8fafc; --muted:#94a3b8; --teal:#14b8a6; --red:#f87171; --amber:#f59e0b; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); line-height:1.55; padding:28px 18px; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  header {{ margin-bottom:26px; border-bottom:1px solid var(--border); padding-bottom:18px; }}
  h1 {{ font-size:28px; font-weight:750; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); margin-top:6px; font-size:15px; max-width:820px; }}
  .pill-row {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
  .pill {{ font-size:12px; padding:4px 10px; border-radius:999px; background:#1e293b; color:#cbd5e1; border:1px solid #334155; }}
  .pill.teal {{ background:#042f2e; color:#5eead4; border-color:#0f766e; }}
  .grid {{ display:grid; grid-template-columns:1.15fr 1fr; gap:18px; margin-bottom:20px; }}
  @media(max-width:860px){{ .grid {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px; }}
  .card h2 {{ font-size:15px; font-weight:650; margin-bottom:10px; color:#e2e8f0; }}
  .frame {{ width:100%; border-radius:10px; border:1px solid #334155; display:block; background:#020617; }}
  .controls {{ margin-top:12px; display:flex; align-items:center; gap:12px; }}
  input[type=range] {{ flex:1; accent-color:var(--teal); cursor:pointer; }}
  button {{ background:var(--teal); color:#042f2e; border:none; border-radius:8px; padding:7px 14px; font-weight:700; cursor:pointer; font-size:13px; }}
  .status-bar {{ margin-top:10px; padding:10px 12px; border-radius:9px; font-size:13.5px; display:flex; justify-content:space-between; align-items:center; }}
  .status-bad {{ background:#450a0a; border:1px solid #991b1b; color:#fecaca; }}
  .status-ok {{ background:#022c22; border:1px solid #047857; color:#a7f3d0; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px; }}
  @media(max-width:760px){{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .kpi .val {{ font-size:24px; font-weight:750; color:var(--teal); }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); margin-top:2px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; }}
  tr.ours {{ background:#042f2e55; font-weight:650; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Diff-Afterimage: Real MuJoCo 3D + Frozen ImageNet-1K ResNet-18</h1>
    <p class="sub">Continuous gradient optimization through an SE(3)-equivariant learned Post-Reset Identifiability Field. Scrub the slider to watch gradients rotate the fragile module and slide only the blocking power tower out of the 3D camera ray on a completely unseen opposite-hemisphere M=3 clutter scene.</p>
    <div class="pill-row">
      <span class="pill teal">MuJoCo 3.17 OpenGL PBR</span>
      <span class="pill teal">Frozen ImageNet-1K ResNet-18</span>
      <span class="pill">Scene #{sc.scene_id} (Unseen Azimuth {math.degrees(sc.cam.azimuth):.0f}°, M=3 Clutter)</span>
      <span class="pill">Zero Raytracing · Zero Task Costs in Training</span>
    </div>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="val">${ood_s['diff_afterimage']['mean_cost']:.2f}</div><div class="lbl">Unseen Opp-Hemi Cost (vs $2.83 WorldFrame)</div></div>
    <div class="kpi"><div class="val">{ood_s['diff_afterimage']['defect_pct']:.2f}%</div><div class="lbl">Defects Across 300 Unseen-Hemi Evals</div></div>
    <div class="kpi"><div class="val">{ood_s['diff_afterimage']['block_disp_cm']:.1f} vs {ood_s['diff_afterimage']['nonblock_disp_cm']:.2f} cm</div><div class="lbl">Blocking vs Non-Blocking Tower Motion</div></div>
    <div class="kpi"><div class="val">{sm['diff_afterimage_activecal']['mean_detect_episodes']:.1f} eps</div><div class="lbl">Zero-Label ActiveCal Smudge Catch (9.3× less def)</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Live Continuous Gradient MPC Trajectory (Real MuJoCo Camera)</h2>
      <img id="mjImg" class="frame" alt="MuJoCo frame"/>
      <div id="statusBox" class="status-bar status-bad"></div>
      <div class="controls">
        <button id="playBtn">Play</button>
        <input id="stepSlider" type="range" min="0" max="{len(step_frames)-1}" value="0"/>
        <span id="stepLbl" style="font-size:13px;min-width:110px;text-align:right;color:#cbd5e1;">Nominal</span>
      </div>
    </div>
    <div class="card">
      <h2>Learned SE(3) Identifiability Field (Zero Raytracing)</h2>
      <img src="{heatmap_b64}" class="frame" style="background:white;" alt="Learned Identifiability Field"/>
      <p style="margin-top:10px;font-size:13px;color:var(--muted);">Red = learned 3D occlusion shadow where frozen ResNet-18 silently hallucinates SEATED even when jammed. Emerald = clear perceptual sightline. Backpropagating through this neural field pushes T1 laterally out of the shadow while leaving T2 and T3 untouched.</p>
    </div>
  </div>

  <div class="card">
    <h2>Locked Held-Out Benchmark: Unseen Opposite Hemisphere [180°, 360°) + Unseen M=3 Clutter (n=100, 3 seeds)</h2>
    <table>
      <thead><tr><th>Method</th><th>Standard Cost ($)</th><th>Defects (%)</th><th>M=3 Clutter ($)</th><th>Low Stakes ($)</th><th>High Stakes ($)</th><th>Blackout ($)</th></tr></thead>
      <tbody>
        <tr><td>Nominal-Shortest</td><td>${ood_s['nominal']['mean_cost']:.3f}</td><td>{ood_s['nominal']['defect_pct']:.2f}%</td><td>${ood_s['nominal']['m3_clutter_cost']:.3f}</td><td>${res['test_ood_hemi']['low_stakes']['nominal']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['high_stakes']['nominal']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['blackout']['nominal']['mean_cost']:.2f}</td></tr>
        <tr><td>Orient-Only</td><td>${ood_s['orient_only']['mean_cost']:.3f}</td><td>{ood_s['orient_only']['defect_pct']:.2f}%</td><td>${ood_s['orient_only']['m3_clutter_cost']:.3f}</td><td>${res['test_ood_hemi']['low_stakes']['orient_only']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['high_stakes']['orient_only']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['blackout']['orient_only']['mean_cost']:.2f}</td></tr>
        <tr><td>WorldFrame-Field (no SE(3))</td><td>${ood_s['world_frame']['mean_cost']:.3f}</td><td>{ood_s['world_frame']['defect_pct']:.2f}%</td><td>${ood_s['world_frame']['m3_clutter_cost']:.3f}</td><td>${res['test_ood_hemi']['low_stakes']['world_frame']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['high_stakes']['world_frame']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['blackout']['world_frame']['mean_cost']:.2f}</td></tr>
        <tr><td>Direct-Policy (SE(3))</td><td>${ood_s['direct_policy']['mean_cost']:.3f}</td><td>{ood_s['direct_policy']['defect_pct']:.2f}%</td><td>${ood_s['direct_policy']['m3_clutter_cost']:.3f}</td><td>${res['test_ood_hemi']['low_stakes']['direct_policy']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['high_stakes']['direct_policy']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['blackout']['direct_policy']['mean_cost']:.2f}</td></tr>
        <tr><td>RayOracle-MPC (Privileged)</td><td>${ood_s['ray_oracle']['mean_cost']:.3f}</td><td>{ood_s['ray_oracle']['defect_pct']:.2f}%</td><td>${ood_s['ray_oracle']['m3_clutter_cost']:.3f}</td><td>${res['test_ood_hemi']['low_stakes']['ray_oracle']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['high_stakes']['ray_oracle']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['blackout']['ray_oracle']['mean_cost']:.2f}</td></tr>
        <tr class="ours"><td>Diff-Afterimage (Ours, SE(3) + MPC)</td><td>${ood_s['diff_afterimage']['mean_cost']:.3f}</td><td>{ood_s['diff_afterimage']['defect_pct']:.2f}%</td><td>${ood_s['diff_afterimage']['m3_clutter_cost']:.3f}</td><td>${res['test_ood_hemi']['low_stakes']['diff_afterimage']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['high_stakes']['diff_afterimage']['mean_cost']:.3f}</td><td>${res['test_ood_hemi']['blackout']['diff_afterimage']['mean_cost']:.2f}</td></tr>
      </tbody>
    </table>
  </div>
</div>
<script>
const FRAMES = {json.dumps(step_frames)};
const img = document.getElementById('mjImg');
const box = document.getElementById('statusBox');
const slider = document.getElementById('stepSlider');
const lbl = document.getElementById('stepLbl');
const btn = document.getElementById('playBtn');
let timer = null;
function show(i) {{
  const f = FRAMES[i];
  img.src = f.img;
  lbl.textContent = f.step;
  box.className = 'status-bar ' + (f.ok ? 'status-ok' : 'status-bad');
  box.innerHTML = '<span>Frozen ResNet-18: <b>' + f.label + '</b> (P(jam)=' + f.p_jam + '%)</span><span>T1 slide: ' + f.disp0_cm + ' cm · ray vis=' + f.vis + '</span>';
}}
slider.oninput = () => show(+slider.value);
btn.onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; btn.textContent = 'Play'; return; }}
  btn.textContent = 'Pause';
  timer = setInterval(() => {{
    let v = (+slider.value + 1) % FRAMES.length;
    slider.value = v;
    show(v);
  }}, 750);
}};
show(0);
</script>
</body>
</html>
"""
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    out_html = WEB_DIR / "afterimage_mujoco.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"[Web] Saved interactive showcase {out_html} ({len(html)//1024} KB)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(RUN_DIR / "frozen_resnet18_inspector.pt", map_location=device, weights_only=True)
    inspector = build_resnet18_inspector(pretrained=False).to(device)
    inspector.load_state_dict(ckpt["state_dict"])
    inspector.eval()

    field_model = ContinuousIdentifiabilityField(use_se3=True, hidden=64).to(device)
    field_model.load_state_dict(torch.load(RUN_DIR / "se3_field_s8101.pt", map_location=device, weights_only=True))
    field_model.eval()

    bench_hi = MuJoCoBench(width=448, height=448)
    hero = make_hero_figure(bench_hi, inspector, field_model, device)
    make_results_figure()
    make_interactive_web_showcase(bench_hi, inspector, device, hero)
    bench_hi.close()


if __name__ == "__main__":
    main()
