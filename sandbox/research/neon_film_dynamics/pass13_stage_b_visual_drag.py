"""Pass 13B (Training-Free): Unified Phase-0 Contact-Snapped Visual Geometry + Separate Free-Flight
Drag Branch (`pass13_stage_b_visual_drag.py`).

Tests whether replacing Newtonian `learnFilm()` geometry (which shrank gravity -2.1%..-7.4% and
tilted planks -0.65..-1.13 deg on L4_air_drag in Pass 12, capping Stage-B L4 at 50.0% / Oracle 19.4%)
with our law-invariant Phase-0 contact-snapped visual `plankAt()` geometry unlocks Stage-B L4_air_drag
recovery (standard 4q N=24 + OOD +14 cm long-flight 2q N=12) while maintaining zero false drag on L0!

ZERO neural training, ZERO ground-truth geometry, ZERO access to reserved panels!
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
from pass12_freeflight_drag_branch import rollout_si_torch_with_drag
from pass12_stage_b_drag_test import fitted_world_to_si_planks, start_px_to_si_s
from pass13_stage_b_breakthrough import phase0_law_invariant_snap, transform_start_for_plank0_move
from sim_courses import course_id, layout_fingerprint, render_empty_bg

OUT_DIR = os.path.join(HERE, "outputs_v2")


def fit_visual_stage_b_drag(
    planks_si: list,
    ball_r_m: float,
    turn: float,
    demo_starts_m: list,
    demo_uvs: list,
    demo_vis: list,
    see_fit,
    px_est: float,
    allow_drag: bool = True,
    max_evals: int = 120,
):
    """Training-free causal per-surface `e_k` + free-flight `c_drag >= 0` + `(alpha_vn, beta_slip)`
    pattern search on Phase-0 contact-snapped visual geometry (ZERO GT geometry!).
    """
    t0 = time.perf_counter()
    K = len(planks_si)
    # State vector: [c_drag, alpha_vn, beta_slip, e_1, ..., e_{K-1}]
    n_e = max(0, K - 1)
    dim = 3 + n_e
    lo_b = np.array([0.0, -0.55, -0.45] + [0.08] * n_e, dtype=np.float64)
    hi_b = np.array([0.80 if allow_drag else 0.0, 0.55, 0.45] + [0.92] * n_e, dtype=np.float64)
    cnt = [0]

    def eval_x(x):
        cnt[0] += 1
        cd, al, be = float(x[0]), float(x[1]), float(x[2])
        p_mod = [dict(p) for p in planks_si]
        for k in range(1, K):
            p_mod[k]["e"] = float(x[3 + k - 1])
        tot = 0.0
        for sm, uo, vi in zip(demo_starts_m, demo_uvs, demo_vis):
            up = rollout_si_torch_with_drag(
                p_mod, ball_r_m, turn, sm, see_fit,
                c_drag_si=cd, contact_params=(0.0, al, be),
            )
            idx = np.where(vi)[0]
            d_mm = np.hypot(up[idx, 0] - uo[idx, 0], up[idx, 1] - uo[idx, 1]) / px_est * 1000.0
            tot += float(np.mean(np.minimum(d_mm * d_mm, 120.0 * d_mm)))
        reg = 2.0 * (cd ** 2) + 2.5 * (al ** 2 + be ** 2)
        return tot / len(demo_starts_m) + reg

    # Step 1: Causal 1D sweep over c_drag (if allowed) & per-surface e_k!
    best_x = np.array([0.0, 0.0, 0.0] + [0.50] * n_e, dtype=np.float64)
    best_v = eval_x(best_x)
    if allow_drag:
        for cd_c in (0.15, 0.30, 0.45, 0.60):
            cand = best_x.copy(); cand[0] = cd_c
            v = eval_x(cand)
            if v < best_v:
                best_v, best_x = v, cand
    # Causal sweep over surfaces k = 1..K-1
    for k in range(n_e):
        for ec in (0.16, 0.32, 0.50, 0.68, 0.84):
            cand = best_x.copy(); cand[3 + k] = ec
            v = eval_x(cand)
            if v < best_v - 1e-4:
                best_v, best_x = v, cand
    # Re-check c_drag after e_k landed in the right basin!
    if allow_drag:
        for cd_c in (0.0, 0.15, 0.25, 0.35, 0.45):
            cand = best_x.copy(); cand[0] = cd_c
            v = eval_x(cand)
            if v < best_v - 1e-4:
                best_v, best_x = v, cand

    # Step 2: Coordinate pattern refinement
    steps = np.array([0.10 if allow_drag else 0.0, 0.14, 0.12] + [0.12] * n_e, dtype=np.float64)
    active = [d for d in range(dim) if hi_b[d] > lo_b[d]]
    for _ in range(4):
        if cnt[0] >= max_evals:
            break
        imp = True
        while imp and cnt[0] < max_evals:
            imp = False
            for d in active:
                if cnt[0] >= max_evals:
                    break
                for sgn in (+1.0, -1.0):
                    if cnt[0] >= max_evals:
                        break
                    cand = best_x.copy()
                    cand[d] = float(np.clip(cand[d] + sgn * steps[d], lo_b[d], hi_b[d]))
                    if abs(cand[d] - best_x[d]) < 1e-9:
                        continue
                    v = eval_x(cand)
                    if v < best_v - 1e-4:
                        best_v, best_x, imp = v, cand, True
                        break
        steps *= 0.5
    return best_x, (time.perf_counter() - t0) * 1000.0


def main():
    t0 = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    l0_seeds = select_fresh_dev_seeds(87000, 6, used_fps)
    _ = select_fresh_dev_seeds(87100, 6, used_fps)
    drag_seeds = select_fresh_dev_seeds(87150, 6, used_fps)
    specs = (
        [("L4_air_drag_visual_p0", "L4_air_drag", 0.35, s) for s in drag_seeds]
        + [("L0_neg_control_visual_p0", "L0_constant", 0.0, s) for s in l0_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p13_vdrag_")
    js_path = os.path.join(HERE, "_tmp_p13_vdrag.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_VISUAL_PLANKS)
        man, meta = [], {}
        for idx, (cname, law, true_drag, seed) in enumerate(specs):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            r_sc = np.random.default_rng(seed * 23 + idx)
            scale_est = sc * float(1.0 + r_sc.normal(0.0, 0.008))
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law] * len(planks)

            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
            uv1, vis1 = traj_to_uv_vis(see, d1); uv2, vis2 = traj_to_uv_vis(see, d2)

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
                tq = simulate_independent_si(planks, ball_r, turn, sf * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvq, visq = traj_to_uv_vis(see, tq)
                queries.append({"qkind": "standard_start", "qid": qi, "kind": "start", "start_px": [float(uvq[0, 0]), float(uvq[0, 1])], "uv_true": uvq, "vis": visq})
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvq, visq = traj_to_uv_vis(see, tq)
                queries.append({"qkind": "standard_moved", "qid": 2 + mi, "kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv]), "uv_true": uvq, "vis": visq})
            high_P = [dict(p) for p in planks]
            high_P[0]["a"] = (high_P[0]["a"][0], high_P[0]["a"][1] + 0.14)
            high_P[0]["b"] = (high_P[0]["b"][0], high_P[0]["b"][1] + 0.14)
            for hi, sf in enumerate((0.50, 0.90)):
                tq = simulate_independent_si(high_P, ball_r, turn, sf * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvq, visq = traj_to_uv_vis(see, tq)
                queries.append({"qkind": "ood_long_flight", "qid": 4 + hi, "kind": "moved_start", "plank_idx": 0, "old_ends": ends(planks[0]), "new_ends": ends(high_P[0]), "start_px": [float(uvq[0, 0]), float(uvq[0, 1])], "uv_true": uvq, "vis": visq})

            obs_f = f"obs_{idx}.json"
            json.dump({"r_px": ball_r * scale_est, "plank_clicks": pc, "table_click": tc}, open(os.path.join(tmp_dir, obs_f), "w"))
            key = f"{cname}|{seed}"
            man.append({"key": key, "obs_file": obs_f, "bg_file": bg_f})
            meta[key] = {"cname": cname, "law": law, "true_drag": true_drag, "seed": seed, "c": c, "see": see, "sc": sc, "scale_est": scale_est, "planks": planks, "turn": turn, "uv1": uv1, "vis1": vis1, "uv2": uv2, "vis2": vis2, "queries": queries}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        vis_out = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        results = {}
        for cname in ("L4_air_drag_visual_p0", "L0_neg_control_visual_p0"):
            rows, est_drags, fit_ms_c, fit_ms_d = [], [], [], []
            for key, m in meta.items():
                if m["cname"] != cname:
                    continue
                w_init, _, _ = build_visual_world_from_plankat(vis_out[key], m["c"], m["scale_est"], m["planks"], m["see"])
                rn = np.random.default_rng(m["seed"] * 53 + 11)
                u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
                u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
                w_p0, _ = phase0_law_invariant_snap(w_init, [u1n, u2n], [m["vis1"], m["vis2"]])

                p_si, see_fit, r_m = fitted_world_to_si_planks(w_p0, m["scale_est"], reset_physics=False)
                d_starts_m = [start_px_to_si_s(p_si, u1n[0], m["scale_est"]), start_px_to_si_s(p_si, u2n[0], m["scale_est"])]
                x_c, ms_c = fit_visual_stage_b_drag(p_si, r_m, m["turn"], d_starts_m, [u1n, u2n], [m["vis1"], m["vis2"]], see_fit, m["scale_est"], allow_drag=False)
                x_d, ms_d = fit_visual_stage_b_drag(p_si, r_m, m["turn"], d_starts_m, [u1n, u2n], [m["vis1"], m["vis2"]], see_fit, m["scale_est"], allow_drag=True)
                est_drags.append(float(x_d[0])); fit_ms_c.append(ms_c); fit_ms_d.append(ms_d)

                for q in m["queries"]:
                    if q["kind"] in ("moved", "moved_start"):
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends"], q["new_ends"])
                        spx = q["start_px"] if q["kind"] == "moved_start" else (transform_start_for_plank0_move(u1n[0], q["old_ends"], q["new_ends"]) if q["plank_idx"] == 0 else u1n[0])
                    else:
                        wq, spx = w_p0, q["start_px"]
                    pq_si, see_q, rq_m = fitted_world_to_si_planks(wq, m["scale_est"], reset_physics=False)
                    sm_q = start_px_to_si_s(pq_si, spx, m["scale_est"])

                    def run_with_x(x_vec):
                        pm = [dict(p) for p in pq_si]
                        for k in range(1, len(pm)):
                            pm[k]["e"] = float(x_vec[3 + k - 1])
                        return rollout_si_torch_with_drag(pm, rq_m, m["turn"], sm_q, see_q, c_drag_si=float(x_vec[0]), contact_params=(0.0, float(x_vec[1]), float(x_vec[2])))

                    u_c = run_with_x(x_c)
                    u_d = run_with_x(x_d)
                    # Oracle on exact same Phase-0 visual geometry with true materials + true c_drag
                    pm_or = [dict(p, e=m["planks"][k]["e"], drag=m["planks"][k]["drag"], grip=m["planks"][k]["grip"]) for k, p in enumerate(pq_si)]
                    u_or = rollout_si_torch_with_drag(pm_or, rq_m, m["turn"], sm_q, see_q, c_drag_si=m["true_drag"], oracle_law=m["law"])

                    row = {"seed": m["seed"], "qkind": q["qkind"], "qid": q["qid"]}
                    for mn, up in [
                        ("M1_contact_only_visual_p0", u_c),
                        ("M1_plus_drag_visual_p0", u_d),
                        ("Oracle_with_drag_visual_p0", u_or),
                    ]:
                        ok, pk, _ = score_uv_mm(up, q["uv_true"], q["vis"], m["sc"])
                        row[mn] = {"pass30": ok, "peak_mm": round(pk, 1)}
                    rows.append(row)

            def agg(sub):
                ms = ("M1_contact_only_visual_p0", "M1_plus_drag_visual_p0", "Oracle_with_drag_visual_p0")
                cidx = np.array([r["seed"] for r in sub])
                y_d = np.array([r["M1_plus_drag_visual_p0"]["pass30"] for r in sub], float)
                y_c = np.array([r["M1_contact_only_visual_p0"]["pass30"] for r in sub], float)
                b = course_bootstrap_ci(y_d, y_c, cidx, n_boot=4000, seed=42)
                return {
                    "n_queries": len(sub),
                    "methods": {
                        mn: {
                            "pass30": round(float(np.mean([r[mn]["pass30"] for r in sub])), 4),
                            "n_pass": int(sum(r[mn]["pass30"] for r in sub)),
                            "median_peak_mm": round(float(np.median([r[mn]["peak_mm"] for r in sub])), 1),
                        }
                        for mn in ms
                    },
                    "gain_drag_vs_contact_only_pp": round(100.0 * b["diff"], 2),
                    "ci95_pp": [round(100.0 * b["ci95"][0], 2), round(100.0 * b["ci95"][1], 2)],
                }

            results[cname] = {
                "true_c_drag": 0.35 if "L4" in cname else 0.0,
                "estimated_c_drag_median": round(float(np.median(est_drags)), 3),
                "estimated_c_drag_values": [round(v, 3) for v in est_drags],
                "median_fit_ms": {"contact_only": round(float(np.median(fit_ms_c)), 1), "with_drag": round(float(np.median(fit_ms_d)), 1)},
                "standard_4q": agg([r for r in rows if r["qkind"] != "ood_long_flight"]),
                "ood_long_flight_2q": agg([r for r in rows if r["qkind"] == "ood_long_flight"]),
                "all_6q": agg(rows),
            }

        out = {"wall_s": round(time.perf_counter() - t0, 1), "training_performed": False, "results": results}
        out_path = os.path.join(OUT_DIR, "pass13_stage_b_visual_drag.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
