"""Pass 14B (Training-Free): Upgrading Stage-B Identical-Demo-1 Twins with Pass 13 Phase-0
Contact Snapping + Causal Grid + Per-Surface Conditioning (`pass14_stage_b_twins_p13.py`).

Tests the EXACT SAME 6 identical-Demo-1 twin pairs (ZERO GT geometry, ZERO GT `h_idx`, 0.25 px noise!)
as Pass 12 (`pass12_stage_b_twins.py`, where frozen-`learnFilm()` M1_per_surface reached 25.0% pass30 /
53.5 mm med peak, cos=0.956, and posterior ES 25.0 -> 24.8 -> 12.0 mm).
Here we:
  1. Reconstruct geometry from noisy Demo 1 via `plankAt()` + Pass 13 Phase-0 contact snapping
     (no Newtonian `learnFilm()` distortion!),
  2. Discover candidate hidden surfaces strictly from observable `hit_query - hit_demo1` (ZERO GT `h_idx`!),
  3. Fit BOTH `P14_M1_per_surface` and `P14_M1_global` via causal 1D grid + decoupled co-opt,
  4. Evaluate calibrated observable-only Bayesian posterior (`sigma_mm = 8.0`) across Demo 1 only,
     Negative-Control Clip 2, and Distinguishing Clip 2!

ZERO neural training, ZERO GT geometry, ZERO GT `h_idx`!
"""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    build_exact_torch_world_from_si,
    make_oracle_collision_fn,
    make_si_planks,
    rollout_torch,
    score_uv_mm,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from pass11_stage_b_coopt_oracle import JS_VISUAL_PLANKS, build_visual_world_from_plankat
from pass12_parabola_stage_b_solver import eval_parabola_query, project_start_torch
from pass13_stage_b_breakthrough import coopt_pass13_stage_b, phase0_law_invariant_snap
from sim_courses import course_id, layout_fingerprint, render_empty_bg

OUT_DIR = os.path.join(HERE, "outputs_v2")


def main():
    t0 = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)
    twin_candidates = core_seeds + select_fresh_dev_seeds(87200, 12, used_fps)

    # Select exact same 6 identical-Demo-1 twin pairs
    selected = []
    for seed in twin_candidates:
        c = course_id(seed); c["fps"] = 60
        see = build_camera_for_course(c, 0.0, 0.0, 0.0)
        sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
        if len(planks) < 3:
            continue
        ball_r, turn = c["size"] / 2.0, float(c["inertia"])
        w_hi, b_hi, _, fps = build_exact_torch_world_from_si(c, see, planks, 0.92 * L0)
        w_neg, b_neg, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.82 * L0)
        w_dist, b_dist, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.35 * L0)
        w_q, b_q, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.45 * L0)
        _, ev_hi = rollout_torch(w_hi, b_hi, fps, None)
        _, ev_neg = rollout_torch(w_neg, b_neg, fps, None)
        _, ev_dist = rollout_torch(w_dist, b_dist, fps, None)
        _, ev_q = rollout_torch(w_q, b_q, fps, None)
        hit_hi = {e["on"] for e in ev_hi}; hit_neg = {e["on"] for e in ev_neg}
        hit_dist = {e["on"] for e in ev_dist}; hit_q = {e["on"] for e in ev_q}
        cands = [k for k in range(1, len(planks)) if k not in hit_hi and k not in hit_neg and k in hit_dist and k in hit_q]
        if not cands:
            cands = [k for k in range(1, len(planks)) if k in hit_dist and k in hit_q and k not in hit_hi]
        if not cands:
            continue
        h_idx = cands[0]
        laws_A = ["L0_constant"] * len(planks); laws_A[h_idx] = "L1_softening"
        laws_B = ["L0_constant"] * len(planks); laws_B[h_idx] = "L5_hardening"

        d1_A = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_A)
        d1_B = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_B)
        uv_d1A, vis_d1 = traj_to_uv_vis(see, d1_A); uv_d1B, _ = traj_to_uv_vis(see, d1_B)
        _, d1_diff_mm, _ = score_uv_mm(uv_d1A, uv_d1B, vis_d1, sc)

        neg_A = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_A)
        neg_B = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_B)
        uv_negA, vis_neg = traj_to_uv_vis(see, neg_A); uv_negB, _ = traj_to_uv_vis(see, neg_B)
        _, neg_diff_mm, _ = score_uv_mm(uv_negA, uv_negB, vis_neg, sc)

        dist_A = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_A)
        dist_B = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_B)
        uv_distA, vis_dist = traj_to_uv_vis(see, dist_A); uv_distB, _ = traj_to_uv_vis(see, dist_B)
        _, dist_diff_mm, _ = score_uv_mm(uv_distA, uv_distB, vis_dist, sc)

        q_A = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_A)
        q_B = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_B)
        uv_qA, vis_q = traj_to_uv_vis(see, q_A); uv_qB, _ = traj_to_uv_vis(see, q_B)
        _, q_sep_mm, _ = score_uv_mm(uv_qA, uv_qB, vis_q, sc)

        if d1_diff_mm > 1.0 or q_sep_mm < 40.0:
            continue
        selected.append({
            "seed": seed, "c": c, "see": see, "sc": sc, "planks": planks, "h_idx": h_idx,
            "uv_d1A": uv_d1A, "vis_d1": vis_d1, "d1_diff_mm": d1_diff_mm,
            "uv_negA": uv_negA, "vis_neg": vis_neg, "neg_diff_mm": neg_diff_mm,
            "uv_distA": uv_distA, "uv_distB": uv_distB, "vis_dist": vis_dist, "dist_diff_mm": dist_diff_mm,
            "uv_qA": uv_qA, "uv_qB": uv_qB, "vis_q": vis_q, "q_sep_mm": q_sep_mm,
        })
        if len(selected) >= 6:
            break

    tmp_dir = tempfile.mkdtemp(prefix="neon_p14_twins_")
    js_path = os.path.join(HERE, "_tmp_p14_twins.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_VISUAL_PLANKS)
        man, scale_ests = [], {}
        for idx, it in enumerate(selected):
            c, see, sc, planks = it["c"], it["see"], it["sc"], it["planks"]
            r_sc = np.random.default_rng(it["seed"] * 23 + idx)
            sc_est = sc * float(1.0 + r_sc.normal(0.0, 0.008))
            scale_ests[it["seed"]] = sc_est
            bg = render_empty_bg(c, see, half_res=True)
            bg_f = f"bg_{idx}.bin"
            open(os.path.join(tmp_dir, bg_f), "wb").write(bg.tobytes())
            dot = lambda x, z: [round(float(v), 3) for v in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(it["seed"] + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.5)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.5)), 1) for v in np.mean(e_, 0)] for e_ in pe]
            obs_f = f"obs_{idx}.json"
            json.dump({"r_px": (c["size"] / 2.0) * sc_est, "plank_clicks": pc, "table_click": tc}, open(os.path.join(tmp_dir, obs_f), "w"))
            man.append({"key": str(it["seed"]), "obs_file": obs_f, "bg_file": bg_f})

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        vis_out = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        twin_rows = []
        for it in selected:
            seed = it["seed"]; sc = it["sc"]; sc_est = scale_ests[seed]
            w_init, _, _ = build_visual_world_from_plankat(vis_out[str(seed)], it["c"], sc_est, it["planks"], it["see"])
            rn = np.random.default_rng(seed * 73 + 5)
            u_d1_n = it["uv_d1A"] + rn.normal(0.0, 0.25, it["uv_d1A"].shape)
            u_neg_n = it["uv_negA"] + rn.normal(0.0, 0.25, it["uv_negA"].shape)
            u_distA_n = it["uv_distA"] + rn.normal(0.0, 0.25, it["uv_distA"].shape)
            u_distB_n = it["uv_distB"] + rn.normal(0.0, 0.25, it["uv_distB"].shape)

            # Phase-0 snap strictly on Demo 1 (identical for Twin A & B!) + fit Newtonian Demo-1 baseline
            w_p0_d1, sn_d1 = phase0_law_invariant_snap(w_init, [u_d1_n], [it["vis_d1"]])
            st_d1, _ = coopt_pass13_stage_b(w_p0_d1, sn_d1, [[float(u_d1_n[0, 0]), float(u_d1_n[0, 1])]], [u_d1_n], [it["vis_d1"]], sc_est, "m0", phase1_steps=30, phase2_steps=18)

            # Bake Demo-1 fitted world for observable-only untouched surface discovery & Bayesian posterior!
            from torch_course_sim import build_perturbed_world
            with torch.no_grad():
                w_d1_t = build_perturbed_world(w_p0_d1, surf_deltas=st_d1["sd"], global_deltas=st_d1["gd"])
            w_d1_baked = copy.deepcopy(w_p0_d1)
            w_d1_baked["g"] = [float(w_d1_t["g"][0]), float(w_d1_t["g"][1])]
            w_d1_baked["grip"] = float(w_d1_t["grip"])
            for k, s in enumerate(w_d1_baked["surfaces"]):
                st_k = w_d1_t["surfaces"][k]
                s["a"] = [float(st_k["a"][0]), float(st_k["a"][1])]; s["b"] = [float(st_k["b"][0]), float(st_k["b"][1])]
                s["t"] = [float(st_k["t"][0]), float(st_k["t"][1])]; s["n"] = [float(st_k["n"][0]), float(st_k["n"][1])]
                s["long"] = float(st_k["long"]); s["end"] = {"lo": 0.0, "hi": float(st_k["long"])}
                s["e"] = float(st_k["e"]); s["drag"] = float(st_k["drag"]); s["grip"] = None

            def mk_begin(spx):
                q0 = w_d1_baked["surfaces"][0]
                s_p = max(0.0, min(q0["long"], (spx[0] - 0.5 - q0["a"][0]) * q0["t"][0] + (spx[1] - 0.5 - q0["a"][1]) * q0["t"][1]))
                return {"on": 0, "s": s_p, "v": 0.0}

            b_d1 = mk_begin(u_d1_n[0]); b_neg = mk_begin(u_neg_n[0])
            b_dist = mk_begin(u_distA_n[0]); b_q = mk_begin(it["uv_qA"][0])
            n_s = len(w_d1_baked["surfaces"])
            _, ev1 = rollout_torch(w_d1_baked, b_d1, 60.0, None)
            _, evq = rollout_torch(w_d1_baked, b_q, 60.0, None)
            hit1 = {e["on"] for e in ev1 if e["on"] < n_s}
            hitq = {e["on"] for e in evq if e["on"] < n_s}
            obs_untouched = sorted(hitq - hit1) or sorted(s for s in hitq if s > 0)

            # Observable-only distributional posterior (calibrated sigma_mm = 8.0) over {L0, L1, L5} on obs_untouched!
            def stage_b_post(obs_b, obs_u, obs_v, sigma_mm=8.0):
                hyps = ["L0_constant", "L1_softening", "L5_hardening"]
                logw, q_preds = [], []
                for hl in hyps:
                    lv = ["L0_constant"] * n_s
                    for su in obs_untouched:
                        lv[su] = hl
                    cb = make_oracle_collision_fn(lv, sc_est, 60.0, w_d1_baked)
                    ll = 0.0
                    for bd_i, uo, vi in zip(obs_b, obs_u, obs_v):
                        up, _ = rollout_torch(w_d1_baked, bd_i, 60.0, cb)
                        _, _, me = score_uv_mm(up, uo, vi, sc_est)
                        ll -= 0.5 * (me / sigma_mm) ** 2
                    logw.append(ll)
                    uq, _ = rollout_torch(w_d1_baked, b_q, 60.0, cb)
                    q_preds.append(uq)
                lw = np.array(logw) - np.max(logw)
                wp = np.exp(lw) / np.sum(np.exp(lw))
                def ev_dist(uv_tgt):
                    idx = np.where(it["vis_q"])[0]
                    t1 = sum(wp[i] * float(np.mean(np.hypot(q_preds[i][idx, 0] - uv_tgt[idx, 0], q_preds[i][idx, 1] - uv_tgt[idx, 1]) / sc * 1000.0)) for i in range(3))
                    t2 = sum(wp[i] * wp[j] * float(np.mean(np.hypot(q_preds[i][idx, 0] - q_preds[j][idx, 0], q_preds[i][idx, 1] - q_preds[j][idx, 1]) / sc * 1000.0)) for i in range(3) for j in range(3))
                    mp = sum(wp[i] * q_preds[i] for i in range(3))
                    ok_m, pk_m, _ = score_uv_mm(mp, uv_tgt, it["vis_q"], sc)
                    ent = float(-np.sum(wp * np.log(np.clip(wp, 1e-12, 1.0))))
                    return {"energy_score_mm": round(t1 - 0.5 * t2, 1), "mean_peak_mm": round(pk_m, 1), "mean_pass30": ok_m, "posterior": [round(float(x), 3) for x in wp], "entropy": round(ent, 3)}
                return ev_dist

            post_d1 = stage_b_post([b_d1], [u_d1_n], [it["vis_d1"]])(it["uv_qA"])
            post_neg = stage_b_post([b_d1, b_neg], [u_d1_n, u_neg_n], [it["vis_d1"], it["vis_neg"]])(it["uv_qA"])
            post_dA = stage_b_post([b_d1, b_dist], [u_d1_n, u_distA_n], [it["vis_d1"], it["vis_dist"]])(it["uv_qA"])
            post_dB = stage_b_post([b_d1, b_dist], [u_d1_n, u_distB_n], [it["vis_d1"], it["vis_dist"]])(it["uv_qB"])

            # Pass 13 Phase-0 snap + causal grid + decoupled co-opt for Twin A & Twin B (M1_per_surf vs M1_global)!
            w_p0_A, sn_A = phase0_law_invariant_snap(w_init, [u_d1_n, u_distA_n], [it["vis_d1"], it["vis_dist"]])
            w_p0_B, sn_B = phase0_law_invariant_snap(w_init, [u_d1_n, u_distB_n], [it["vis_d1"], it["vis_dist"]])
            s_d1 = [float(u_d1_n[0, 0]), float(u_d1_n[0, 1])]
            s_dA = [float(u_distA_n[0, 0]), float(u_distA_n[0, 1])]
            s_dB = [float(u_distB_n[0, 0]), float(u_distB_n[0, 1])]
            s_q = [float(it["uv_qA"][0, 0]), float(it["uv_qA"][0, 1])]

            def eval_p13_mode(mkey):
                stA, msA = coopt_pass13_stage_b(w_p0_A, sn_A, [s_d1, s_dA], [u_d1_n, u_distA_n], [it["vis_d1"], it["vis_dist"]], sc_est, mkey)
                stB, msB = coopt_pass13_stage_b(w_p0_B, sn_B, [s_d1, s_dB], [u_d1_n, u_distB_n], [it["vis_d1"], it["vis_dist"]], sc_est, mkey)
                uA = eval_parabola_query(w_p0_A, s_q, stA, sc_est, mkey)
                uB = eval_parabola_query(w_p0_B, s_q, stB, sc_est, mkey)
                idx = np.where(it["vis_q"])[0]
                vt = (it["uv_qB"][idx] - it["uv_qA"][idx]).reshape(-1)
                vp = (uB[idx] - uA[idx]).reshape(-1)
                scos = float(np.dot(vt, vp) / max(1e-9, np.linalg.norm(vt) * np.linalg.norm(vp)))
                okAA, pkAA, _ = score_uv_mm(uA, it["uv_qA"], it["vis_q"], sc)
                okBB, pkBB, _ = score_uv_mm(uB, it["uv_qB"], it["vis_q"], sc)
                okAB, pkAB, _ = score_uv_mm(uB, it["uv_qA"], it["vis_q"], sc)
                okBA, pkBA, _ = score_uv_mm(uA, it["uv_qB"], it["vis_q"], sc)
                return {
                    "signed_direction_cos": round(scos, 3),
                    "matched_peak_mm": [round(pkAA, 1), round(pkBB, 1)],
                    "matched_pass30": [okAA, okBB],
                    "swapped_peak_mm": [round(pkAB, 1), round(pkBA, 1)],
                    "swapped_pass30": [okAB, okBA],
                    "fit_ms_avg": round(0.5 * (msA + msB), 1),
                }

            m1_ps = eval_p13_mode("m1_per_surf")
            m1_gl = eval_p13_mode("m1_global")
            u0 = eval_parabola_query(w_p0_d1, s_q, st_d1, sc_est, "m0")
            ok0A, pk0A, _ = score_uv_mm(u0, it["uv_qA"], it["vis_q"], sc)
            ok0B, pk0B, _ = score_uv_mm(u0, it["uv_qB"], it["vis_q"], sc)

            twin_rows.append({
                "seed": seed, "true_h_idx": it["h_idx"], "obs_untouched_surfs": obs_untouched,
                "m0_1demo_peak_mm": [round(pk0A, 1), round(pk0B, 1)], "m0_1demo_pass30": [ok0A, ok0B],
                "m1_per_surface": m1_ps, "m1_global": m1_gl,
                "posterior_d1_only": post_d1, "posterior_neg_c2": post_neg,
                "posterior_dist_c2_A": post_dA, "posterior_dist_c2_B": post_dB,
            })

        def sum_m1(key):
            mpk = [p for r in twin_rows for p in r[key]["matched_peak_mm"]]
            spk = [p for r in twin_rows for p in r[key]["swapped_peak_mm"]]
            mps = [p for r in twin_rows for p in r[key]["matched_pass30"]]
            sps = [p for r in twin_rows for p in r[key]["swapped_pass30"]]
            cos = [r[key]["signed_direction_cos"] for r in twin_rows]
            return {
                "n_twins_eval": len(mps),
                "matched_pass30": round(float(np.mean(mps)), 4),
                "matched_n_pass": int(sum(mps)),
                "matched_median_peak_mm": round(float(np.median(mpk)), 1),
                "swapped_pass30": round(float(np.mean(sps)), 4),
                "swapped_median_peak_mm": round(float(np.median(spk)), 1),
                "median_signed_cos": round(float(np.median(cos)), 3),
                "positive_cos_pairs": f"{sum(c > 0.5 for c in cos)}/{len(cos)}",
            }

        m0_ps = [p for r in twin_rows for p in r["m0_1demo_pass30"]]
        out = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "training_performed": False,
            "stage": "Pass 14B Stage B Twins (Phase-0 Contact-Snapped Visual + Causal Grid, ZERO GT geom/h_idx!)",
            "summary": {
                "M0_1demo_pass30": round(float(np.mean(m0_ps)), 4),
                "P14_M1_per_surface": sum_m1("m1_per_surface"),
                "P14_M1_global": sum_m1("m1_global"),
                "posterior_mean_entropy": {
                    "d1_only": round(float(np.mean([r["posterior_d1_only"]["entropy"] for r in twin_rows])), 3),
                    "neg_c2": round(float(np.mean([r["posterior_neg_c2"]["entropy"] for r in twin_rows])), 3),
                    "dist_c2": round(float(np.mean([0.5 * (r["posterior_dist_c2_A"]["entropy"] + r["posterior_dist_c2_B"]["entropy"]) for r in twin_rows])), 3),
                },
                "posterior_mean_energy_score_mm": {
                    "d1_only": round(float(np.mean([r["posterior_d1_only"]["energy_score_mm"] for r in twin_rows])), 1),
                    "neg_c2": round(float(np.mean([r["posterior_neg_c2"]["energy_score_mm"] for r in twin_rows])), 1),
                    "dist_c2": round(float(np.mean([0.5 * (r["posterior_dist_c2_A"]["energy_score_mm"] + r["posterior_dist_c2_B"]["energy_score_mm"]) for r in twin_rows])), 1),
                },
                "posterior_dist_c2_pass30": round(float(np.mean([p for r in twin_rows for p in (r["posterior_dist_c2_A"]["mean_pass30"], r["posterior_dist_c2_B"]["mean_pass30"])])), 4),
            },
            "pairs": twin_rows,
        }
        out_path = os.path.join(OUT_DIR, "pass14_stage_b_twins_p13.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out["summary"], indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
