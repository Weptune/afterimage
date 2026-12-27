"""Pass 12 (Breakthrough #4 — Training-Free): Stage-B Fitted-Geometry Identical-Demo-1 Twins
(`pass12_stage_b_twins.py`).

Tests the COMPLETE Afterimage epistemic-world-model loop under **Stage B** (ZERO ground-truth
geometry: geometry reconstructed solely by shipping `learnFilm()` + `plankAt()` from noisy Demo 1,
plus `0.25 px` tracking noise on all clips!):
  1. Twin A (`L1_softening` on a hidden local surface) & Twin B (`L5_hardening` on that same surface)
     produce IDENTICAL Demo-1 trajectories (`0.0 mm` separation), so `learnFilm()` reconstructs the
     exact same Stage-B world for both twins without knowing which hidden law applies.
  2. Observable-only surface discovery: identifies surfaces untouched in Demo 1 that are hit by the
     unseen counterfactual query (`0.45` release) — ZERO ground-truth `h_idx` leakage!
  3. Negative-control Clip 2 (`0.82` release) vs Distinguishing Clip 2 (`0.35` release):
     - Checks that our distributional posterior over candidate local contact laws stays calibrated
       (high entropy, wide Energy Score) on Demo 1 only AND after Negative-Control Clip 2,
       and collapses cleanly onto the right twin after Distinguishing Clip 2!
     - Compares training-free `M1_per_surface` vs `M1_global` on the noisy Stage-B fitted world:
       measures signed forecast direction cosine (`(pred_B - pred_A) . (true_B - true_A)`),
       matched vs reversed/swapped evidence trajectory error, and 30 mm pass rate!

ZERO neural training, ZERO ground-truth geometry, ZERO access to reserved seed panels.
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    JS_FIT_STAGE_B,
    build_exact_torch_world_from_si,
    fit_conventional_model,
    make_oracle_collision_fn,
    make_parametric_m1_callback,
    make_si_planks,
    rollout_torch,
    score_uv_mm,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from sim_courses import course_id, layout_fingerprint, render_empty_bg, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")


def main():
    t0 = time.perf_counter()
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in range(86000, 86025)}
        | {layout_fingerprint(course_id(s)) for s in range(86500, 86520)}
    )
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)
    twin_candidates = core_seeds + select_fresh_dev_seeds(87200, 12, used_fps)

    # Step 1: Select the exact 6 identical-Demo-1 twin pairs (same criteria as Pass 11C)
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
        hit_hi = {e["on"] for e in ev_hi}
        hit_neg = {e["on"] for e in ev_neg}
        hit_dist = {e["on"] for e in ev_dist}
        hit_q = {e["on"] for e in ev_q}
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
        uv_d1A, vis_d1 = traj_to_uv_vis(see, d1_A)
        uv_d1B, _ = traj_to_uv_vis(see, d1_B)
        _, d1_diff_mm, _ = score_uv_mm(uv_d1A, uv_d1B, vis_d1, sc)

        neg_A = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_A)
        neg_B = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_B)
        uv_negA, vis_neg = traj_to_uv_vis(see, neg_A)
        uv_negB, _ = traj_to_uv_vis(see, neg_B)
        _, neg_diff_mm, _ = score_uv_mm(uv_negA, uv_negB, vis_neg, sc)

        dist_A = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_A)
        dist_B = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_B)
        uv_distA, vis_dist = traj_to_uv_vis(see, dist_A)
        uv_distB, _ = traj_to_uv_vis(see, dist_B)
        _, dist_diff_mm, _ = score_uv_mm(uv_distA, uv_distB, vis_dist, sc)

        q_A = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_A)
        q_B = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_B)
        uv_qA, vis_q = traj_to_uv_vis(see, q_A)
        uv_qB, _ = traj_to_uv_vis(see, q_B)
        _, q_sep_mm, _ = score_uv_mm(uv_qA, uv_qB, vis_q, sc)

        if d1_diff_mm > 1.0 or q_sep_mm < 40.0:
            continue
        selected.append({
            "seed": seed, "c": c, "see": see, "sc": sc, "planks": planks, "h_idx": h_idx,
            "d1_A": d1_A, "uv_d1A": uv_d1A, "vis_d1": vis_d1, "d1_diff_mm": d1_diff_mm,
            "uv_negA": uv_negA, "uv_negB": uv_negB, "vis_neg": vis_neg, "neg_diff_mm": neg_diff_mm,
            "uv_distA": uv_distA, "uv_distB": uv_distB, "vis_dist": vis_dist, "dist_diff_mm": dist_diff_mm,
            "uv_qA": uv_qA, "uv_qB": uv_qB, "vis_q": vis_q, "q_sep_mm": q_sep_mm,
        })
        if len(selected) >= 6:
            break

    # Step 2: Fit Stage-B geometry strictly from noisy Demo 1 + empty background via shipping learnFilm()!
    tmp_dir = tempfile.mkdtemp(prefix="neon_p12_sb_twins_")
    js_path = os.path.join(HERE, "_tmp_p12_sb_twins.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_FIT_STAGE_B)
        man = []
        for idx, it in enumerate(selected):
            c, see, planks = it["c"], it["see"], it["planks"]
            t480 = np.linspace(0.0, 4.0, 1921)
            d1_480 = np.column_stack([t480, np.interp(t480, it["d1_A"][:, 0], it["d1_A"][:, 1]), np.interp(t480, it["d1_A"][:, 0], it["d1_A"][:, 2])])
            pts1 = simulate_track(c, see, d1_480, track_seed=it["seed"] * 31 + idx)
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

            # Demo starts: [0]=Demo1(0.92), [1]=DistClip2(0.35), and query[0]=NegClip2(0.82), query[1]=UnseenQuery(0.45)
            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "pts1": pts1, "plank_ends": pe, "plank_clicks": pc, "table_click": tc,
                "demo_starts_px": [
                    [round(float(it["uv_d1A"][0, 0]), 3), round(float(it["uv_d1A"][0, 1]), 3)],
                    [round(float(it["uv_distA"][0, 0]), 3), round(float(it["uv_distA"][0, 1]), 3)],
                ],
                "queries": [
                    {"kind": "start", "start_px": [round(float(it["uv_negA"][0, 0]), 3), round(float(it["uv_negA"][0, 1]), 3)]},
                    {"kind": "start", "start_px": [round(float(it["uv_qA"][0, 0]), 3), round(float(it["uv_qA"][0, 1]), 3)]},
                ],
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            man.append({"key": str(it["seed"]), "obs_file": obs_f, "bg_file": bg_f})

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        fits = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        # Step 3: Evaluate Stage-B twins (observable-only untouched surface discovery + distributional posterior + M1_per_surface vs M1_global!)
        twin_rows = []
        for it in selected:
            seed = it["seed"]
            sc = it["sc"]
            fo = fits[str(seed)]
            if not fo.get("fit_ok"):
                twin_rows.append({"seed": seed, "fit_ok": False})
                continue

            px_fit = float(fo["px"])
            rate = float(fo["rate"])
            w_d1, b_d1 = fo["demo_worlds"][0]["world"], fo["demo_worlds"][0]["begin"]
            w_dist, b_dist = fo["demo_worlds"][1]["world"], fo["demo_worlds"][1]["begin"]
            w_neg, b_neg = fo["query_worlds"][0]["world"], fo["query_worlds"][0]["begin"]
            w_q, b_q = fo["query_worlds"][1]["world"], fo["query_worlds"][1]["begin"]
            n_s = len(w_d1["surfaces"])

            # Observable-only hidden-surface discovery: surfaces NOT contacted in Demo 1, YET contacted in Query!
            _, ev1 = rollout_torch(w_d1, b_d1, rate, None)
            _, evq = rollout_torch(w_q, b_q, rate, None)
            hit1 = {e["on"] for e in ev1 if e["on"] < n_s}
            hitq = {e["on"] for e in evq if e["on"] < n_s}
            obs_untouched = sorted(hitq - hit1)
            if not obs_untouched:
                # Fallback to all non-Plank-0 surfaces hit by query
                obs_untouched = sorted(s for s in hitq if s > 0)

            # Add realistic 0.25 px tracking noise to ALL observed clips!
            rn = np.random.default_rng(seed * 73 + 5)
            u_d1_n = it["uv_d1A"] + rn.normal(0.0, 0.25, it["uv_d1A"].shape)
            u_negA_n = it["uv_negA"] + rn.normal(0.0, 0.25, it["uv_negA"].shape)
            u_distA_n = it["uv_distA"] + rn.normal(0.0, 0.25, it["uv_distA"].shape)
            u_distB_n = it["uv_distB"] + rn.normal(0.0, 0.25, it["uv_distB"].shape)

            # Observable-only distributional posterior over {L0, L1_softening, L5_hardening} on ALL `obs_untouched` surfaces!
            def stage_b_posterior(obs_wb, obs_uv, obs_vis, sigma_mm=18.0):
                hyps = ["L0_constant", "L1_softening", "L5_hardening"]
                logw, q_preds = [], []
                for hl in hyps:
                    lv = ["L0_constant"] * n_s
                    for su in obs_untouched:
                        lv[su] = hl
                    cb = make_oracle_collision_fn(lv, px_fit, rate, w_d1)
                    ll = 0.0
                    for (wb_i, bd_i), uo, vi in zip(obs_wb, obs_uv, obs_vis):
                        up, _ = rollout_torch(wb_i, bd_i, rate, cb)
                        _, _, me = score_uv_mm(up, uo, vi, px_fit)
                        ll -= 0.5 * (me / sigma_mm) ** 2
                    logw.append(ll)
                    uq, _ = rollout_torch(w_q, b_q, rate, cb)
                    q_preds.append(uq)
                lw = np.array(logw) - np.max(logw)
                wp = np.exp(lw) / np.sum(np.exp(lw))

                def eval_dist(uv_tgt):
                    idx = np.where(it["vis_q"])[0]
                    t1 = sum(wp[i] * float(np.mean(np.hypot(q_preds[i][idx, 0] - uv_tgt[idx, 0], q_preds[i][idx, 1] - uv_tgt[idx, 1]) / sc * 1000.0)) for i in range(3))
                    t2 = sum(wp[i] * wp[j] * float(np.mean(np.hypot(q_preds[i][idx, 0] - q_preds[j][idx, 0], q_preds[i][idx, 1] - q_preds[j][idx, 1]) / sc * 1000.0)) for i in range(3) for j in range(3))
                    es = t1 - 0.5 * t2
                    mp = sum(wp[i] * q_preds[i] for i in range(3))
                    ok_m, pk_m, _ = score_uv_mm(mp, uv_tgt, it["vis_q"], sc)
                    ent = float(-np.sum(wp * np.log(np.clip(wp, 1e-12, 1.0))))
                    return {"energy_score_mm": round(es, 1), "mean_peak_mm": round(pk_m, 1), "mean_pass30": ok_m, "posterior": [round(float(x), 3) for x in wp], "entropy": round(ent, 3)}
                return eval_dist

            post_d1 = stage_b_posterior([(w_d1, b_d1)], [u_d1_n], [it["vis_d1"]])(it["uv_qA"])
            post_neg = stage_b_posterior([(w_d1, b_d1), (w_neg, b_neg)], [u_d1_n, u_negA_n], [it["vis_d1"], it["vis_neg"]])(it["uv_qA"])
            post_distA = stage_b_posterior([(w_d1, b_d1), (w_dist, b_dist)], [u_d1_n, u_distA_n], [it["vis_d1"], it["vis_dist"]])(it["uv_qA"])
            post_distB = stage_b_posterior([(w_d1, b_d1), (w_dist, b_dist)], [u_d1_n, u_distB_n], [it["vis_d1"], it["vis_dist"]])(it["uv_qB"])

            # Training-free M1_per_surface vs M1_global on noisy Stage-B fitted world!
            def eval_m1_mode(mode_name, maxiter):
                pA, mA, msA, _ = fit_conventional_model([(w_d1, b_d1), (w_dist, b_dist)], [u_d1_n, u_distA_n], [it["vis_d1"], it["vis_dist"]], px_fit, rate, mode_name, maxiter=maxiter)
                pB, mB, msB, _ = fit_conventional_model([(w_d1, b_d1), (w_dist, b_dist)], [u_d1_n, u_distB_n], [it["vis_d1"], it["vis_dist"]], px_fit, rate, mode_name, maxiter=maxiter)
                uA, _ = rollout_torch(w_q, b_q, rate, make_parametric_m1_callback(pA, mA, n_s, px_fit, rate))
                uB, _ = rollout_torch(w_q, b_q, rate, make_parametric_m1_callback(pB, mB, n_s, px_fit, rate))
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

            m1_ps = eval_m1_mode("m1_per_surface", 90)
            m1_gl = eval_m1_mode("m1_global", 90)
            # Also check M0_1demo baseline on Twin A & Twin B
            u0, _ = rollout_torch(w_q, b_q, rate, None)
            ok0A, pk0A, _ = score_uv_mm(u0, it["uv_qA"], it["vis_q"], sc)
            ok0B, pk0B, _ = score_uv_mm(u0, it["uv_qB"], it["vis_q"], sc)

            twin_rows.append({
                "seed": seed, "fit_ok": True, "true_h_idx": it["h_idx"], "obs_untouched_surfs": obs_untouched,
                "demo1_diff_mm": round(it["d1_diff_mm"], 2), "neg_c2_diff_mm": round(it["neg_diff_mm"], 2),
                "dist_c2_diff_mm": round(it["dist_diff_mm"], 1), "query_true_sep_mm": round(it["q_sep_mm"], 1),
                "m0_1demo_peak_mm": [round(pk0A, 1), round(pk0B, 1)],
                "m0_1demo_pass30": [ok0A, ok0B],
                "m1_per_surface": m1_ps,
                "m1_global": m1_gl,
                "posterior_d1_only": post_d1,
                "posterior_neg_c2": post_neg,
                "posterior_dist_c2_A": post_distA,
                "posterior_dist_c2_B": post_distB,
            })

        ok_rows = [r for r in twin_rows if r["fit_ok"]]
        def sum_m1(key):
            mpk = [p for r in ok_rows for p in r[key]["matched_peak_mm"]]
            spk = [p for r in ok_rows for p in r[key]["swapped_peak_mm"]]
            mps = [p for r in ok_rows for p in r[key]["matched_pass30"]]
            sps = [p for r in ok_rows for p in r[key]["swapped_pass30"]]
            cos = [r[key]["signed_direction_cos"] for r in ok_rows]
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

        m0_ps = [p for r in ok_rows for p in r["m0_1demo_pass30"]]
        out = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "training_performed": False,
            "stage": "Stage B (shipping learnFilm() fitted geometry + 0.25 px noisy tracks, ZERO GT geometry or h_idx!)",
            "fit_ok_pairs": f"{len(ok_rows)}/{len(twin_rows)}",
            "summary": {
                "M0_1demo_pass30": round(float(np.mean(m0_ps)), 4) if m0_ps else None,
                "M1_per_surface_stage_b": sum_m1("m1_per_surface"),
                "M1_global_stage_b": sum_m1("m1_global"),
                "posterior_mean_entropy": {
                    "d1_only": round(float(np.mean([r["posterior_d1_only"]["entropy"] for r in ok_rows])), 3),
                    "neg_c2": round(float(np.mean([r["posterior_neg_c2"]["entropy"] for r in ok_rows])), 3),
                    "dist_c2": round(float(np.mean([0.5 * (r["posterior_dist_c2_A"]["entropy"] + r["posterior_dist_c2_B"]["entropy"]) for r in ok_rows])), 3),
                },
                "posterior_mean_energy_score_mm": {
                    "d1_only": round(float(np.mean([r["posterior_d1_only"]["energy_score_mm"] for r in ok_rows])), 1),
                    "neg_c2": round(float(np.mean([r["posterior_neg_c2"]["energy_score_mm"] for r in ok_rows])), 1),
                    "dist_c2": round(float(np.mean([0.5 * (r["posterior_dist_c2_A"]["energy_score_mm"] + r["posterior_dist_c2_B"]["energy_score_mm"]) for r in ok_rows])), 1),
                },
                "posterior_dist_c2_pass30": round(float(np.mean([p for r in ok_rows for p in (r["posterior_dist_c2_A"]["mean_pass30"], r["posterior_dist_c2_B"]["mean_pass30"])])), 4),
            },
            "pairs": twin_rows,
        }
        out_path = os.path.join(OUT_DIR, "pass12_stage_b_twins.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out["summary"], indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
