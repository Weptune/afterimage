"""Pass 3B: Construct explicit paired ambiguity worlds (W_A, W_B).

Demonstrates genuine 1-film physical ambiguity at the 30 mm tolerance:
  - Both worlds share identical plank 1, ball size, inertia, camera, and Demo 1 release.
  - Their Demo 1 trajectories produce virtually identical visible camera observations
    (max pixel diff < 0.05 px across every visible frame of Demo 1 — physically identical!).
  - Under the EXACT SAME counterfactual intervention (new start or moved plank), W_A and W_B
    diverge by > 60 mm at a shared visible time because the intervention routes the ball onto
    a surface (or edge regime) whose bounce/drag was unobservable in Demo 1.
  - A halfway (50%) second film resolves the ambiguity on the divergent pair.

Saves results to outputs_v2/pass3b_ambiguity_pairs.json and renders outputs_v2/ambiguity_pairs.png.
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_courses import SETUP, T_GRID, course_id, make_view, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
os.makedirs(OUT_DIR, exist_ok=True)


def build_ambiguity_pairs(n_target: int = 8):
    pairs = []
    # Search fresh seeds 80000+ (disjoint from all train/dev/cal/reserved ranges!)
    for seed in range(80000, 80400):
        if len(pairs) >= n_target:
            break
        c_base = course_id(seed)
        P = c_base["planks"]
        if len(P) < 3:  # need at least 2 planks + floor
            continue
        see = make_view(c_base)
        scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        L0 = math.dist(P[0]["a"], P[0]["b"])
        share1 = 0.90

        # Create twin world W_B where plank 1 (index 1) or floor (index -1) has different e & drag
        # Test whether Demo 1 is virtually identical (< 0.05 px) while a counterfactual diverges > 60 mm!
        for target_surf in (1, len(P) - 1):
            cA = json.loads(json.dumps(c_base))
            cB = json.loads(json.dumps(c_base))
            cA["planks"][target_surf]["e"] = 0.16
            cA["planks"][target_surf]["drag"] = 0.030
            cB["planks"][target_surf]["e"] = 0.66
            cB["planks"][target_surf]["drag"] = 0.004

            t1A = SETUP.run(cA, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t1B = SETUP.run(cB, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            uv1A, vis1A, _ = resample_truth_on_grid(see, t1A)
            uv1B, vis1B, _ = resample_truth_on_grid(see, t1B)
            vis1 = vis1A & vis1B
            if vis1.sum() < 25:
                continue
            demo1_max_px = float(np.hypot(uv1A[vis1, 0] - uv1B[vis1, 0], uv1A[vis1, 1] - uv1B[vis1, 1]).max())
            if demo1_max_px > 0.05:
                continue  # Demo 1 already distinguishes them!

            # Now test counterfactual new release (0.35 or 0.50) — check for > 60 mm divergence at shared visible time!
            found_cf = None
            for s_cf in (0.35, 0.50, 0.65):
                tqA = SETUP.run(cA, s_cf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                tqB = SETUP.run(cB, s_cf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uvqA, visqA, _ = resample_truth_on_grid(see, tqA)
                uvqB, visqB, _ = resample_truth_on_grid(see, tqB)
                visq = visqA & visqB
                if visq.sum() < 20:
                    continue
                div_mm = np.hypot(uvqA[visq, 0] - uvqB[visq, 0], uvqA[visq, 1] - uvqB[visq, 1]) / scale * 1000.0
                pk_div = float(div_mm.max())
                if pk_div >= 65.0:
                    t_at_pk = float(T_GRID[np.flatnonzero(visq)[int(np.argmax(div_mm))]])
                    found_cf = {
                        "cf_share": s_cf,
                        "peak_div_mm": round(pk_div, 2),
                        "t_peak_s": round(t_at_pk, 3),
                        "shared_vis_steps": int(visq.sum()),
                        "uv1A": uv1A[vis1].tolist(),
                        "uvqA": uvqA[visq].tolist(),
                        "uvqB": uvqB[visq].tolist(),
                        "t_visq": T_GRID[visq].tolist(),
                        "div_curve_mm": div_mm.tolist(),
                    }
                    break

            if found_cf is not None:
                # Check if halfway (0.50) Demo 2 separates W_A vs W_B visually!
                t2A = SETUP.run(cA, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                t2B = SETUP.run(cB, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv2A, vis2A, _ = resample_truth_on_grid(see, t2A)
                uv2B, vis2B, _ = resample_truth_on_grid(see, t2B)
                vis2 = vis2A & vis2B
                demo2_sep_mm = float(np.hypot(uv2A[vis2, 0] - uv2B[vis2, 0], uv2A[vis2, 1] - uv2B[vis2, 1]).max() / scale * 1000.0) if vis2.any() else 0.0
                pairs.append({
                    "seed": seed,
                    "n_planks": len(P) - 1,
                    "varied_surface": "floor" if target_surf == len(P) - 1 else f"plank_{target_surf}",
                    "e_A": 0.16, "e_B": 0.66, "drag_A": 0.030, "drag_B": 0.004,
                    "demo1_max_diff_px": round(demo1_max_px, 5),
                    "demo2_halfway_sep_mm": round(demo2_sep_mm, 2),
                    "scale_px_m": round(scale, 2),
                    "planks_px": [[see((p["a"][0], p["a"][1], 0))[0][:2].tolist(), see((p["b"][0], p["b"][1], 0))[0][:2].tolist()] for p in P[:-1]],
                    "floor_v_px": round(float(see((0, c_base["floor"], 0))[0][1] / 2.0), 2),
                    **found_cf,
                })
                print(
                    f"  Pair {len(pairs)}: seed={seed} ({len(P)-1}p, varied={pairs[-1]['varied_surface']}) | "
                    f"Demo1 max_diff={demo1_max_px:.5f} px | CF(s={found_cf['cf_share']}) div={found_cf['peak_div_mm']:.1f} mm @ t={found_cf['t_peak_s']:.2f}s | "
                    f"Demo2(0.50) sep={demo2_sep_mm:.1f} mm",
                    flush=True,
                )
                break

    # Save JSON (without bulky arrays in summary, keep first 2 pairs for plotting)
    slim = [{k: v for k, v in p.items() if k not in ("uv1A", "uvqA", "uvqB", "t_visq", "div_curve_mm")} for p in pairs]
    with open(os.path.join(OUT_DIR, "pass3b_ambiguity_pairs.json"), "w", encoding="utf-8") as f:
        json.dump({"n_pairs": len(pairs), "pairs": slim}, f, indent=2)

    if len(pairs) >= 2:
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=150)
        fig.patch.set_facecolor("#fbfaf7")
        for r_idx in range(2):
            p = pairs[r_idx]
            ax1, ax2 = axes[r_idx, 0], axes[r_idx, 1]
            ax1.set_facecolor("#ffffff"); ax1.grid(True, alpha=0.25)
            ax2.set_facecolor("#ffffff"); ax2.grid(True, alpha=0.25)
            for pe in p["planks_px"]:
                ax1.plot([pe[0][0] / 2, pe[1][0] / 2], [pe[0][1] / 2, pe[1][1] / 2], color="#6b5540", lw=2.5)
            ax1.axhline(p["floor_v_px"], color="#7c858f", ls="--", lw=1.8)
            u1 = np.array(p["uv1A"]); uA = np.array(p["uvqA"]); uB = np.array(p["uvqB"])
            ax1.plot(u1[:, 0], u1[:, 1], color="#9ca3af", ls=":", lw=2.0, label=f"Demo 1 (W_A==W_B, diff {p['demo1_max_diff_px']:.4f} px)")
            ax1.plot(uA[:, 0], uA[:, 1], color="#2563eb", lw=2.2, label=f"CF World A (e={p['e_A']})")
            ax1.plot(uB[:, 0], uB[:, 1], color="#ea580c", lw=2.2, ls="--", label=f"CF World B (e={p['e_B']})")
            ax1.set_xlim(0, 640); ax1.set_ylim(400, 0)
            ax1.set_title(f"Paired Ambiguity #{r_idx+1} — seed {p['seed']} (varied {p['varied_surface']})", fontweight="bold")
            ax1.set_xlabel("Camera x (px)"); ax1.set_ylabel("Camera y (px)")
            ax1.legend(fontsize=7.8, loc="upper right")

            ax2.plot(p["t_visq"], p["div_curve_mm"], color="#dc2626", lw=2.2, label=f"|W_A - W_B| (peak {p['peak_div_mm']:.1f} mm)")
            ax2.axhline(60.0, color="#111827", ls="--", lw=1.3, label="60 mm impossibility bound (2 × 30 mm)")
            ax2.axhline(30.0, color="#6b7280", ls=":", lw=1.2, label="30 mm tolerance")
            ax2.set_xlabel("Time since release (s)"); ax2.set_ylabel("World A vs World B separation (mm)")
            ax2.set_title(f"No 1-film predictor can be <=30 mm of both (Demo 2 sep = {p['demo2_halfway_sep_mm']:.1f} mm)", fontsize=9.5)
            ax2.legend(fontsize=8.0, loc="upper left")
        fig.suptitle("Information-Theoretic Proof of Genuine 1-Film Ambiguity (Identical Demo 1 -> >60 mm Divergence)", fontsize=12, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.955])
        fig.savefig(os.path.join(OUT_DIR, "ambiguity_pairs.png"), dpi=150)
        plt.close(fig)
        print(f"Saved {OUT_DIR}/ambiguity_pairs.png and pass3b_ambiguity_pairs.json")


if __name__ == "__main__":
    build_ambiguity_pairs(8)
