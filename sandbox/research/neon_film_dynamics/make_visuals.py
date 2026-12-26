"""Generate local visuals showing:
  1. comparison_success_failure.png: A success case and a failure case on identical inputs
     across all methods (observed Demo 1, MuJoCo truth, frozen analytical, linear residual,
     direct neural, physics-residual neural, error vs time with 30mm line, and uncertainty).
  2. acquisition_and_calibration.png: Second-film acquisition frontier (all-request 30mm
     success vs average films/course) and risk accuracy-vs-coverage on dev_id and dev_ood.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import T_GRID


def make_success_failure_plot(data_dir: str, out_dir: str):
    inp = np.load(os.path.join(data_dir, "dev_id", "inputs.npz"))
    tgt = np.load(os.path.join(data_dir, "dev_id", "targets.npz"))
    preds = np.load(os.path.join(out_dir, "dev_id_preds.npz"))
    meta = json.load(open(os.path.join(data_dir, "dev_id", "meta.json"), "r", encoding="utf-8"))

    ok = np.flatnonzero(inp["query_ok"])
    scale = tgt["scale"]
    vis = tgt["vis"]
    uv_true = tgt["uv_true"]

    def peak_mm(uv, i):
        v = vis[i]
        return float(np.hypot(uv[i, v, 0] - uv_true[i, v, 0], uv[i, v, 1] - uv_true[i, v, 1]).max() / scale[i] * 1000.0)

    # Pick 1 clear success (preferring case where proposed <=30mm and improves over analytical, else clean pass)
    # and 1 clear failure (peak > 45mm where uncertainty/risk flags it or untouched surface fails)
    succ_cands = []
    fail_cands = []
    for i in ok:
        pa = peak_mm(preds["uv_analytical"], i)
        pp = peak_mm(preds["uv_proposed"], i)
        if pp <= 30.0:
            gain = pa - pp
            succ_cands.append((gain + (25.0 if pa > 30.0 else 0.0), i, pa, pp))
        if pp > 45.0:
            fail_cands.append((pp, i, pa, pp))

    succ_cands.sort(reverse=True)
    fail_cands.sort(reverse=True)
    i_succ = succ_cands[0][1] if succ_cands else ok[0]
    # Pick a representative failure (around 75th percentile of failures, not an absurd outlier)
    i_fail = fail_cands[min(len(fail_cands) - 1, len(fail_cands) // 3)][1] if fail_cands else ok[-1]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    fig.patch.set_facecolor("#fbfaf7")

    for row_idx, (title_prefix, q_i) in enumerate([("SUCCESS CASE", i_succ), ("FAILURE CASE", i_fail)]):
        ax_path = axes[row_idx, 0]
        ax_err = axes[row_idx, 1]
        for ax in (ax_path, ax_err):
            ax.set_facecolor("#ffffff")
            ax.grid(True, alpha=0.25, linewidth=0.7)

        v = vis[q_i]
        t_v = T_GRID[v]
        sc = float(scale[q_i])
        cid = int(inp["course_idx"][q_i])
        c_meta = meta["courses"][cid]
        kind_s = "Moved plank" if inp["query_kind"][q_i] else "New start"

        # Draw fitted surfaces in camera pixel space (reconstructed from surf_feats + start_m + view)
        vx, vy, vh = inp["view"][q_i]
        px = float(inp["px_est"][q_i])
        sx, sy = inp["start_m"][q_i]
        for s_j in np.flatnonzero(inp["surf_mask"][q_i]):
            sf = inp["surf_feats"][q_i, s_j]
            ax_m, ay_m, bx_m, by_m = sf[0] + sx, sf[1] + sy, sf[2] + sx, sf[3] + sy
            ua, va = vx + ax_m * px, vy + (vh - ay_m) * px
            ub, vb = vx + bx_m * px, vy + (vh - by_m) * px
            col = "#c96a3a" if sf[22] > 0.5 else ("#7c858f" if sf[14] > 0.5 else "#6b5540")
            lw = 3.2 if sf[22] > 0.5 else 2.2
            ls = "--" if sf[16] < 0.5 else "-"
            ax_path.plot([ua, ub], [va, vb], color=col, lw=lw, ls=ls, alpha=0.85,
                         label="Moved plank" if sf[22] > 0.5 else None)

        # Observed Demo 1 track (reconstructed from demo1_seq cols 1,2)
        d1 = inp["demo1_seq"][q_i]
        d1_u = vx + d1[:, 1] * px
        d1_v = vy + (vh - d1[:, 2]) * px
        ax_path.plot(d1_u, d1_v, color="#9aa4b0", lw=1.3, ls=":", alpha=0.75, label="Observed Demo 1")

        series = [
            ("MuJoCo truth", uv_true[q_i], "#111827", 2.4, "-"),
            ("Frozen analytical", preds["uv_analytical"][q_i], "#2563eb", 1.8, "--"),
            ("Analytical + linear", preds["uv_linear"][q_i], "#0d9488", 1.5, "-."),
            ("Direct neural", preds["uv_direct"][q_i], "#9333ea", 1.4, ":"),
            ("Physics-res neural", preds["uv_proposed"][q_i], "#ea580c", 2.1, "-"),
        ]
        for lbl, uv, col, lw, ls in series:
            ax_path.plot(uv[v, 0], uv[v, 1], color=col, lw=lw, ls=ls, label=lbl, alpha=0.92)
            if lbl != "MuJoCo truth":
                err_mm = np.hypot(uv[v, 0] - uv_true[q_i, v, 0], uv[v, 1] - uv_true[q_i, v, 1]) / sc * 1000.0
                ax_err.plot(t_v, err_mm, color=col, lw=lw, ls=ls, label=f"{lbl} (pk {err_mm.max():.1f} mm)")

        ax_path.invert_yaxis()
        ax_path.set_xlim(0, 640)
        ax_path.set_ylim(400, 0)
        ax_path.set_xlabel("Camera x (px)")
        ax_path.set_ylabel("Camera y (px)")
        unt = "hits untouched surface" if inp["nom_hit_untouched"][q_i] else "touched surfaces only"
        ax_path.set_title(
            f"{title_prefix} — seed {c_meta['seed']} ({kind_s}, {c_meta['n_planks']}p, {unt})",
            fontsize=10.5, fontweight="bold",
        )
        ax_path.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

        # Error & uncertainty panel
        ax_err.axhline(30.0, color="#dc2626", lw=1.4, ls="--", label="30 mm threshold")
        sure_t = float(inp["sure_t"][q_i])
        if sure_t < t_v[-1]:
            ax_err.axvline(sure_t, color="#2563eb", lw=1.2, ls=":", label=f"Analytical sure until {sure_t:.2f}s")
        # Shade analytical ensemble spread band
        ens_mm = inp["ens_spread"][q_i, v] * 1000.0
        ax_err.fill_between(t_v, 0, ens_mm, color="#93c5fd", alpha=0.22, label="Analytical ensemble p90 spread")
        ax_err.set_xlabel("Time since release (s)")
        ax_err.set_ylabel("Displacement error vs MuJoCo (mm)")
        rk_a = float(preds["risk_analytical"][q_i])
        rk_p = float(preds["risk_proposed"][q_i])
        val_p = float(preds["value_proposed"][q_i])
        ax_err.set_title(
            f"Error vs Time | Calibrated fail risk: anal={rk_a:.2f}, learned={rk_p:.2f} | E[gain 2nd film]={val_p:+.2f}",
            fontsize=9.5,
        )
        ax_err.set_ylim(bottom=0)
        ax_err.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    fig.suptitle("Afterimage Neon Film Dynamics — Paired Success & Failure on Identical Untouched dev_id Inputs", fontsize=12.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(out_dir, "comparison_success_failure.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png} (succ_idx={i_succ}, fail_idx={i_fail})")


def make_acquisition_and_calibration_plot(out_dir: str):
    res = json.load(open(os.path.join(out_dir, "results.json"), "r", encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), dpi=150)
    fig.patch.set_facecolor("#fbfaf7")

    for col_idx, sp in enumerate(["dev_id", "dev_ood"]):
        sp_d = res["splits"][sp]
        # Top row: Second-film acquisition frontier
        ax = axes[0, col_idx]
        ax.set_facecolor("#ffffff"); ax.grid(True, alpha=0.25)
        acq = sp_d["acquisition"]
        a1 = acq["always_one"]["all30"] * 100
        a2 = acq["always_two_halfway"]["all30"] * 100
        ax.axhline(a1, color="#6b7280", ls=":", lw=1.2, label=f"Always 1 film ({a1:.1f}%)")
        ax.axhline(a2, color="#111827", ls="--", lw=1.3, label=f"Always 2 films halfway ({a2:.1f}%)")

        styles = [
            ("random_matched", "Random (budget-matched)", "#9ca3af", "o", "--"),
            ("heuristic_surefor", "Heuristic sureFor", "#2563eb", "s", "-"),
            ("nonneural_risk_acq", "Non-neural logistic risk", "#0d9488", "^", "-"),
            ("nonneural_value_acq", "Non-neural expected gain", "#0f766e", "P", "-."),
            ("learned_risk_acq", "Learned risk (proposed)", "#ea580c", "D", "-"),
            ("learned_value_acq", "Learned expected gain", "#dc2626", "v", "-."),
            ("hindsight_oracle_diag", "Hindsight oracle (diag only)", "#16a34a", "*", ":"),
        ]
        for key, lbl, color, mk, ls in styles:
            xs = [1.0]
            ys = [a1]
            for btag in ("budget_25pct", "budget_50pct", "budget_75pct"):
                row = acq["by_budget"][btag][key]
                xs.append(row["films_per_course"])
                ys.append(row["all30"] * 100)
            xs.append(2.0); ys.append(a2)
            ax.plot(xs, ys, color=color, marker=mk, ls=ls, lw=1.8, ms=5.5, label=lbl)
        ax.set_xlabel("Average films per course")
        ax.set_ylabel("All-request full-path <=30 mm (%)")
        ax.set_title(f"Second-Film Acquisition Frontier ({sp})", fontweight="bold")
        ax.legend(fontsize=7.3, loc="lower right")

        # Bottom row: Accuracy vs Coverage (selective abstention by calibrated risk)
        ax2 = axes[1, col_idx]
        ax2.set_facecolor("#ffffff"); ax2.grid(True, alpha=0.25)
        covs = [50, 70, 80, 90, 100]
        rk_series = [
            ("Frozen analytical (sureFor)", sp_d["analytical_frozen"]["risk"], "#2563eb", "s"),
            ("Non-neural logistic risk", sp_d["analytical_residual_linear"]["risk"], "#0d9488", "^"),
            ("Direct neural risk", sp_d["direct"]["ensemble_risk"], "#9333ea", "o"),
            ("Physics-res neural risk", sp_d["physics_residual"]["ensemble_risk"], "#ea580c", "D"),
        ]
        for lbl, rk, color, mk in rk_series:
            if not rk.get("acc_at_cov"):
                continue
            ys = [rk["acc_at_cov"][f"{c}%"] * 100 for c in covs]
            ax2.plot(covs, ys, color=color, marker=mk, lw=1.9, label=f"{lbl} (AUC {rk['auroc']:.3f}, ECE {rk['ece']:.3f})")
        ax2.set_xlabel("Coverage (% of answered queries accepted)")
        ax2.set_ylabel("Full-path <=30 mm accuracy (%)")
        ax2.set_title(f"Selective Risk Accuracy vs Coverage ({sp})", fontweight="bold")
        ax2.legend(fontsize=7.3, loc="lower left")

    fig.suptitle("Uncertainty Calibration & Selective Second-Film Acquisition (Calibrated on `cal`, Evaluated on Untouched Splits)", fontsize=11.8, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(out_dir, "acquisition_and_calibration.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    make_success_failure_plot(args.data, args.out)
    make_acquisition_and_calibration_plot(args.out)
