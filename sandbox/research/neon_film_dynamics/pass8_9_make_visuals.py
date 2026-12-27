"""Pass 8-9 Publication Figure Generator: `outputs_v2/fig5_pass8_9_robustness_and_sim2real.png`.

4-panel summary of Passes 8A, 8B-2, 8C, 8D, 9A, and 9B:
  A. Handheld H.264 Shake/Blur/Drop Rescue (Pass 8A: Raw vs Track-Clean vs 2D Stab vs Full)
  B. Oblique 3D Camera Collapse & Cure (Pass 8B-2, 8D, 9A: Raw vs Auto-Radius vs 4-Pt Card vs IMU)
  C. Bayesian 15-World Probabilistic Calibration (Pass 8C: Proper CRPS & Top-3 Coverage)
  D. Differentiable Physics Sim-to-Real Proof (Pass 9B: Frozen vs UniversalCollisionLaw 3.2K on Viscoelastic Contact)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs_v2")


def load_if(name):
    p = os.path.join(OUT_DIR, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    p8a = load_if("pass8a_perturbed_h264_rescue.json")
    p8b2 = load_if("pass8b_oblique_camera_stress.json")
    p8c = load_if("pass8c_bayesian_ensemble_calibration.json")
    p8d = load_if("pass8d_oblique_rectification_cure.json")
    p9a = load_if("pass9a_self_supervised_oblique.json")
    p9b = load_if("pass9b_nonideal_sim2real_law.json")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "#faf9f5",
        "axes.facecolor": "#ffffff",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=170)
    fig.subplots_adjust(hspace=0.34, wspace=0.22, top=0.92, bottom=0.08, left=0.06, right=0.98)
    fig.suptitle("Afterimage Passes 8-9: Real-World Robustness Cures, Bayesian Calibration & Sim-to-Real Proof",
                 fontsize=13, fontweight="bold", color="#1a1a1a")

    # --- Panel A: Pass 8A Handheld H.264 Stabilization & Track-Cleaning Rescue ---
    ax = axes[0, 0]
    if p8a:
        groups = [("p7c_clean", "Clean H.264\n(12c, 72q)"), ("p7c_perturbed", "Perturbed Set 1\n(12c, 72q)"), ("heldout_perturbed", "Held-Out Perturbed\n(12c, 72q)")]
        pipes = [
            ("raw_shipping", "Raw Shipping", "#7c8899"),
            ("track_clean_only", "Track-Clean (<1ms)", "#38bdf8"),
            ("video_stab_2d_only", "2D FFT Stab Only", "#f59e0b"),
            ("full_stab_plus_clean", "2D Stab + Track-Clean", "#16a34a"),
        ]
        x = np.arange(len(groups))
        w = 0.19
        for pi, (pk, plab, col) in enumerate(pipes):
            vals = [100.0 * p8a["groups"][gk]["pipelines"][pk]["two_part_50_repaired"]["all30"] for gk, _ in groups]
            fits = [p8a["groups"][gk]["pipelines"][pk]["fit_ok_courses"] for gk, _ in groups]
            bars = ax.bar(x + (pi - 1.5) * w, vals, w, label=plab, color=col, edgecolor="#222", linewidth=0.6)
            for b, v, f in zip(bars, vals, fits):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}%\n({f}/12)", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if pi == 3 else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([gl for _, gl in groups])
        ax.set_ylim(0, 88)
        ax.set_ylabel("Two-Part 45mm Repaired <=30mm (%)")
        ax.set_title("A. Handheld H.264 Shake/Blur/Drop Rescue (Pass 8A)")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "Pending pass8a JSON", ha="center", va="center", transform=ax.transAxes)

    # --- Panel B: Pass 8B-2, 8D, 9A Oblique 3D Camera Collapse & Rectification Cure ---
    ax = axes[0, 1]
    if p8b2 and p8d:
        conds = [("frontal", "Frontal\n(0°/0°/0°)"), ("moderate", "Moderate\n(±8°/±5°/±3°)"), ("severe", "Severe\n(±15°/±10°/±5°)")]
        x = np.arange(len(conds))
        w = 0.19
        raw_v = [100.0 * p8b2["conditions"][ck]["methods"]["two_part_repaired"]["all30"] for ck, _ in conds]
        auto_v = [100.0 * p9a["conditions"][ck]["auto_tp_rep"] for ck, _ in conds] if p9a else [0, 0, 0]
        card_v = [
            100.0 * p8b2["conditions"]["frontal"]["methods"]["two_part_repaired"]["all30"],
            100.0 * p8d["conditions"]["moderate"]["rectifiers"]["card_4pt_noisy"]["two_part_repaired"]["all30"],
            100.0 * p8d["conditions"]["severe"]["rectifiers"]["card_4pt_noisy"]["two_part_repaired"]["all30"],
        ]
        imu_v = [
            100.0 * p8b2["conditions"]["frontal"]["methods"]["two_part_repaired"]["all30"],
            100.0 * p8d["conditions"]["moderate"]["rectifiers"]["imu_noisy"]["two_part_repaired"]["all30"],
            100.0 * p8d["conditions"]["severe"]["rectifiers"]["imu_noisy"]["two_part_repaired"]["all30"],
        ]
        series = [
            ("Raw Shipping", raw_v, "#dc2626"),
            ("Zero-Sensor Auto-Radius", auto_v, "#8b5cf6"),
            ("4-Pt Card (±1.5px)", card_v, "#0ea5e9"),
            ("Phone IMU (±1.5°)", imu_v, "#16a34a"),
        ]
        for si, (slab, vals, col) in enumerate(series):
            if slab == "Zero-Sensor Auto-Radius" and not p9a:
                continue
            bars = ax.bar(x + (si - 1.5) * w, vals, w, label=slab, color=col, edgecolor="#222", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if si in (1, 3) else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([cl for _, cl in conds])
        ax.set_ylim(0, 92)
        ax.set_ylabel("True 3D-Plane <=30mm (Two-Part 45mm, %)")
        ax.set_title("B. Oblique 3D Camera Collapse & Browser Homography Cure")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "Pending pass8b2/8d JSON", ha="center", va="center", transform=ax.transAxes)

    # --- Panel C: Pass 8C Bayesian 15-World Probabilistic Calibration ---
    ax = axes[1, 0]
    if p8c:
        splits = [("dev_ood", "dev_ood (60c, 360q)\nrho(spread,err)=0.647"), ("dev_unfamiliar", "dev_unfamiliar (40c, 240q)\nrho(spread,err)=0.597")]
        x = np.arange(len(splits))
        w = 0.23
        det_c = [p8c["splits"][sk]["det_nom_rms_mean_mm"] for sk, _ in splits]
        pri_c = [p8c["splits"][sk]["prior_crps_mean_mm"] for sk, _ in splits]
        pos_c = [p8c["splits"][sk]["post_crps_mean_mm"] for sk, _ in splits]
        for si, (slab, vals, col) in enumerate([
            ("Deterministic 1-Path RMS", det_c, "#64748b"),
            ("Prior 15-World Ensemble CRPS", pri_c, "#2563eb"),
            ("Post-Clip2 Fixed-Particle CRPS", pos_c, "#f59e0b"),
        ]):
            bars = ax.bar(x + (si - 1) * w, vals, w, label=slab, color=col, edgecolor="#222", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}mm", ha="center", va="bottom", fontsize=8, fontweight="bold" if si == 1 else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([sl for _, sl in splits])
        ax.set_ylim(0, 195)
        ax.set_ylabel("Strictly Proper Energy Score / CRPS (mm, lower=better)")
        ax.set_title("C. Probabilistic Calibration & Particle Degeneracy (Pass 8C)")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "Pending pass8c JSON", ha="center", va="center", transform=ax.transAxes)

    # --- Panel D: Pass 9B Differentiable Physics Sim-to-Real Proof ---
    ax = axes[1, 1]
    if p9b:
        splits = [("dev_id", "dev_id\n(468q)"), ("dev_ood", "dev_ood\n(462q)"), ("dev_unfamiliar", "dev_unfamiliar\n(228q)")]
        x = np.arange(len(splits))
        w = 0.30
        froz = [100.0 * p9b["splits"][sk]["frozen_all30"] for sk, _ in splits]
        lrnd = [100.0 * p9b["splits"][sk]["learned_all30"] for sk, _ in splits]
        b1 = ax.bar(x - w / 2, froz, w, label="Frozen Newtonian course-run.js", color="#64748b", edgecolor="#222", linewidth=0.6)
        b2 = ax.bar(x + w / 2, lrnd, w, label="UniversalCollisionLaw (3.2K, 3-seed)", color="#16a34a", edgecolor="#222", linewidth=0.6)
        for b, v in zip(b1, froz):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
        for b, v, fv in zip(b2, lrnd, froz):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n({v-fv:+.1f}pp)", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#14532d")
        ax.set_xticks(x)
        ax.set_xticklabels([sl for _, sl in splits])
        ax.set_ylim(0, 112)
        ax.set_ylabel("All-Steps <=30mm Pass Rate (%)")
        ax.set_title("D. Controlled Synthetic Collision-Law Recovery (Pass 9B, agg-only)")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "Pending pass9b JSON", ha="center", va="center", transform=ax.transAxes)

    out_png = os.path.join(OUT_DIR, "fig5_pass8_9_robustness_and_sim2real.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
