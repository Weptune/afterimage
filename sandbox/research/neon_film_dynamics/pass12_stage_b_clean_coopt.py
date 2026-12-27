"""Pass 12 (Breakthrough #1B — Training-Free): Ablated Clean Visual-Geometry + Edge-Anchored
Differentiable Stage-B Co-Optimization (`pass12_stage_b_clean_coopt.py`).

Directly tests the hypothesis uncovered by `pass12_parabola_stage_b_solver.py`:
  - Short-arc 6-10 frame noisy parabola scale fitting DOUBLED scale error (0.368% -> 0.725%)
    and degraded L0 (58.3% -> 45.8%) and L2 (56.2% -> 12.5%).
  - Keeping accurate ball-radius scale (`0.368%` median error) + gentle `d_log_g` refinement,
    WHILE retaining our 3 clean fixes:
      (1) Clearing per-surface `s["grip"] = None` so differentiable `d_grip` optimizes cleanly,
      (2) Differentiable `project_start_torch()` so `d_lo[0]`/`d_h[0]` never drag the start point,
      (3) Pre-bounce Plank-0 departure-edge anchoring + wider `d_lo/d_hi` (`+-20 px`).

Evaluated on the EXACT SAME 22 Stage-B noisy fitted-geometry courses (`core_matched` N=72 across
L0/L1/L5; `unseen_nonlinear_law` N=16 on L2_threshold_spin). ZERO neural training, ZERO GT geometry!
"""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    make_moved_planks,
    make_si_planks,
    score_uv_mm,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from pass11_stage_b_coopt_oracle import (
    JS_VISUAL_PLANKS,
    apply_query_plank_move,
    build_visual_world_from_plankat,
)
from pass12_parabola_stage_b_solver import (
    calibrate_prebounce_parabola_and_edge,
    coopt_stage_b_parabola,
    eval_parabola_query,
)
from sim_courses import course_id, layout_fingerprint, render_empty_bg

OUT_DIR = os.path.join(HERE, "outputs_v2")


def calibrate_edge_only_keep_scale(world_init: dict, demo_uvs: list, demo_vis: list, scale_est: float):
    """Apply ONLY Plank-0 departure-edge anchoring + `s["grip"] = None` while PRESERVING
    accurate ball-radius `scale_est` (NO noisy short-arc parabola scale override!).
    """
    w_tmp, _, info = calibrate_prebounce_parabola_and_edge(world_init, demo_uvs, demo_vis)
    w = copy.deepcopy(world_init)
    for s in w["surfaces"]:
        s["grip"] = None
    # Copy ONLY the edge-anchored Plank 0 endpoints from w_tmp (keep original g & r intact!)
    w["surfaces"][0]["a"] = list(w_tmp["surfaces"][0]["a"])
    w["surfaces"][0]["b"] = list(w_tmp["surfaces"][0]["b"])
    w["surfaces"][0]["long"] = float(w_tmp["surfaces"][0]["long"])
    w["surfaces"][0]["end"] = dict(w_tmp["surfaces"][0]["end"])
    return w, scale_est, {"edge_shift_px": info["edge_shift_px"], "scale_used": round(scale_est, 2)}


def main():
    t_all = time.perf_counter()
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in range(86000, 86025)}
        | {layout_fingerprint(course_id(s)) for s in range(86500, 86520)}
    )
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)[:6]
    unseen_seeds = select_fresh_dev_seeds(87100, 6, used_fps)[:4]
    specs = (
        [("core_matched", law, s) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s) for s in unseen_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p12_clean_")
    js_path = os.path.join(HERE, "_tmp_p12_clean.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_VISUAL_PLANKS)
        man, meta = [], {}
        for idx, (grp, law, seed) in enumerate(specs):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            r_sc = np.random.default_rng(seed * 23 + idx)
            scale_est = sc * float(1.0 + r_sc.normal(0.0, 0.008))
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            lv = [law] * len(planks)
            d1 = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), 0.85 * L0, lv)
            d2 = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), 0.45 * L0, lv)
            uv1, vis1 = traj_to_uv_vis(see, d1)
            uv2, vis2 = traj_to_uv_vis(see, d2)

            bg = render_empty_bg(c, see, half_res=True)
            bg_f = f"bg_{idx}.bin"
            open(os.path.join(tmp_dir, bg_f), "wb").write(bg.tobytes())
            dot = lambda x, z: [round(float(v), 3) for v in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.5)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.5)), 1) for v in np.mean(e_, 0)] for e_ in pe]

            queries = []
            for qi, sf in enumerate((0.30, 0.68)):
                tq = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), sf * L0, lv)
                uvq, visq = traj_to_uv_vis(see, tq)
                queries.append({"kind": "start", "start_px": [float(uvq[0, 0]), float(uvq[0, 1])], "uv_true": uvq, "vis": visq})
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, c["size"] / 2, float(c["inertia"]), 0.85 * L0, lv)
                uvq, visq = traj_to_uv_vis(see, tq)
                queries.append({"kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv]), "start_px": [float(uv1[0, 0]), float(uv1[0, 1])], "uv_true": uvq, "vis": visq})

            obs_f = f"obs_{idx}.json"
            json.dump({"r_px": (c["size"] / 2.0) * scale_est, "plank_clicks": pc, "table_click": tc}, open(os.path.join(tmp_dir, obs_f), "w"))
            key = f"{grp}|{law}|{seed}"
            man.append({"key": key, "obs_file": obs_f, "bg_file": bg_f})
            meta[key] = {"c": c, "see": see, "sc": sc, "scale_est": scale_est, "planks": planks, "uv1": uv1, "vis1": vis1, "uv2": uv2, "vis2": vis2, "queries": queries}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        vis_out = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        rows = []
        timings = {"m0": [], "m1_global": [], "m1_per_surf": [], "oracle": []}
        for grp, law, seed in specs:
            key = f"{grp}|{law}|{seed}"
            m = meta[key]
            w_init, _, _ = build_visual_world_from_plankat(vis_out[key], m["c"], m["scale_est"], m["planks"], m["see"])
            rn = np.random.default_rng(seed * 41 + 7)
            u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
            u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
            d_starts = [[float(u1n[0, 0]), float(u1n[0, 1])], [float(u2n[0, 0]), float(u2n[0, 1])]]

            w_cal, scale_cal, _ = calibrate_edge_only_keep_scale(w_init, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"])

            st_m0, ms0 = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "m0")
            st_m1g, ms1g = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "m1_global")
            st_m1s, ms1s = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "m1_per_surf")
            st_or, msor = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "oracle", oracle_law=law)
            timings["m0"].append(ms0); timings["m1_global"].append(ms1g); timings["m1_per_surf"].append(ms1s); timings["oracle"].append(msor)

            for qi, q in enumerate(m["queries"]):
                wq = apply_query_plank_move(w_cal, q["plank_idx"], q["old_ends"], q["new_ends"]) if q["kind"] == "moved" else w_cal
                res_q = {"group": grp, "law": law, "seed": seed, "qid": qi}
                for mname, st, mkey, olaw in [
                    ("M0_clean_coopt", st_m0, "m0", None),
                    ("M1_global_clean_coopt", st_m1g, "m1_global", None),
                    ("M1_per_surf_clean_coopt", st_m1s, "m1_per_surf", None),
                    ("Oracle_clean_coopt", st_or, "oracle", law),
                ]:
                    uv_p = eval_parabola_query(wq, q["start_px"], st, scale_cal, mkey, oracle_law=olaw)
                    ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], m["sc"])
                    res_q[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
                rows.append(res_q)

        methods = ("M0_clean_coopt", "M1_global_clean_coopt", "M1_per_surf_clean_coopt", "Oracle_clean_coopt")
        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "ablation": "Plank-0 edge anchoring + grip=None + project_start_torch, WITHOUT noisy short-arc parabola scale override",
            "median_fit_time_ms": {k: round(float(np.median(v)), 1) for k, v in timings.items()},
            "groups": {},
        }
        for grp in ("core_matched", "unseen_nonlinear_law"):
            gr = [r for r in rows if r["group"] == grp]
            units = sorted({(r["seed"], r["law"]) for r in gr})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in gr])
            m_stats = {
                mn: {
                    "pass30": round(float(np.mean([r[mn]["pass30"] for r in gr])), 4),
                    "n_pass": int(sum(r[mn]["pass30"] for r in gr)),
                    "median_peak_mm": round(float(np.median([r[mn]["peak_mm"] for r in gr])), 1),
                    "mean_traj_err_mm": round(float(np.mean([r[mn]["mean_mm"] for r in gr])), 1),
                }
                for mn in methods
            }
            best_m1 = max(("M1_global_clean_coopt", "M1_per_surf_clean_coopt"), key=lambda x: m_stats[x]["pass30"])
            y_or = np.array([r["Oracle_clean_coopt"]["pass30"] for r in gr], float)
            y_m1 = np.array([r[best_m1]["pass30"] for r in gr], float)
            boot = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            out["groups"][grp] = {
                "n_queries": len(gr),
                "methods": m_stats,
                "best_conventional_m1": best_m1,
                "headroom_oracle_vs_best_m1_pp": round(100.0 * boot["diff"], 2),
                "ci95_pp": [round(100.0 * boot["ci95"][0], 2), round(100.0 * boot["ci95"][1], 2)],
                "clears_10pp_rule": bool(100.0 * boot["diff"] >= 10.0 and boot["ci95"][0] > 0.0),
                "by_law": {
                    lw: {mn: round(float(np.mean([r[mn]["pass30"] for r in gr if r["law"] == lw])), 4) for mn in methods}
                    for lw in sorted({r["law"] for r in gr})
                },
            }
        out_path = os.path.join(OUT_DIR, "pass12_stage_b_clean_coopt.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
