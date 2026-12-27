"""Pass 15A (Real Decoded Frontal H.264 Video Across All 5 Physics Families — Zero Training!):
Renders 20 distinct clip-pairs (40 real 1280x800 60 fps H.264 MP4s) across ALL 5 physics families:
  - 4 core layouts x {L0_constant, L1_softening, L5_hardening} = 12 courses (48 queries)
  - 4 unseen L2_threshold_spin layouts = 4 courses (16 queries)
  - 4 L4_air_drag layouts = 4 courses (16 queries)
Decodes EVERY clip through actual `ffmpeg` + shipping `watch()` tracker (`readFilmLocalPipeline`),
recovers sub-frame release timing via our exact `sqrt(dist)` linear intercept (`extract_trimmed_track`),
detects planks from the decoded empty background via `plankAt()`, snaps contact geometry & rolling
`drag_0` via Phase-0 `contact_geometry_snapper`, and runs Pass 13/15 Causal-Grid Co-Opt with the
30 ms `y=0` Plank-0 departure-edge sweep (`sweep_plank0_edge=True`)!

Compares head-to-head in TRUE 3D METERS ON y=0 against shipping `learnFilm() + Verifier v3.2.0`!
ZERO neural training, ZERO GT tracks, ZERO GT geometry!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_per_scene_headroom import (
    make_moved_planks,
    make_si_planks,
    select_fresh_dev_seeds,
    simulate_independent_si,
)
from pass11_stage_b_coopt_oracle import apply_query_plank_move
from pass11_tap_sensitivity import score_trajectory_detailed
from pass12_freeflight_drag_branch import rollout_si_torch_with_drag
from pass12_parabola_stage_b_solver import eval_parabola_query
from pass12_stage_b_drag_test import fitted_world_to_si_planks, start_px_to_si_s
from pass13_stage_b_breakthrough import (
    coopt_pass13_stage_b,
    phase0_law_invariant_snap,
    transform_start_for_plank0_move,
)
from pass13_stage_b_visual_drag import fit_visual_stage_b_drag
from pass14_decoded_oblique_nonnewtonian import (
    JS_DECODE_AND_BASELINES,
    build_rectified_visual_world,
    extract_trimmed_track,
    unmap_uv,
)
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")


def run_worker(wi: int, n_w: int, dec_json: str, meta_json: str, out_json: str, allow_tilt: bool):
    import torch
    torch.set_num_threads(1)
    dec_list = json.load(open(dec_json))
    meta_map = json.load(open(meta_json))
    out_rows = []

    for idx, rec in enumerate(dec_list):
        if idx % n_w != wi:
            continue
        key = rec["key"]
        m = meta_map[key]
        law = m["law"]; seed = m["seed"]; grp = m["group"]
        sc_card = rec.get("scale_card")
        Hinv = rec.get("Hinv")
        w_init = build_rectified_visual_world(rec, m["size"], m["inertia"]) if sc_card else None
        uv1, vis1 = extract_trimmed_track(rec["pts1_rect"])
        uv2, vis2 = extract_trimmed_track(rec["pts2_rect"])

        p15_ok = (w_init is not None) and (uv1 is not None) and (uv2 is not None) and (Hinv is not None)
        p15_m1_uvs = [None] * len(rec["queries_rect"])
        p15_or_uvs = [None] * len(rec["queries_rect"])
        fit_ms = None

        if p15_ok:
            w_p0, snapped = phase0_law_invariant_snap(w_init, [uv1, uv2], [vis1, vis2])
            d_starts = [[float(uv1[0, 0]), float(uv1[0, 1])], [float(uv2[0, 0]), float(uv2[0, 1])]]

            if law == "L4_air_drag":
                p_si, see_f, r_m = fitted_world_to_si_planks(w_p0, sc_card, reset_physics=False)
                ds_m = [start_px_to_si_s(p_si, uv1[0], sc_card), start_px_to_si_s(p_si, uv2[0], sc_card)]
                x_d, fit_ms = fit_visual_stage_b_drag(p_si, r_m, m["inertia"], ds_m, [uv1, uv2], [vis1, vis2], see_f, sc_card, allow_drag=True)
                for qi, q in enumerate(rec["queries_rect"]):
                    if q["kind"] == "moved":
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends_rect"], q["new_ends_rect"])
                        spx = transform_start_for_plank0_move(d_starts[0], q["old_ends_rect"], q["new_ends_rect"]) if q["plank_idx"] == 0 else d_starts[0]
                    else:
                        wq, spx = w_p0, q["start_px_rect"]
                    pq_si, see_q, rq_m = fitted_world_to_si_planks(wq, sc_card, reset_physics=False)
                    sm_q = start_px_to_si_s(pq_si, spx, sc_card)
                    pm = [dict(p) for p in pq_si]
                    for k in range(1, len(pm)):
                        pm[k]["e"] = float(x_d[3 + k - 1])
                    u_m1_r = rollout_si_torch_with_drag(pm, rq_m, m["inertia"], sm_q, see_q, c_drag_si=float(x_d[0]), contact_params=(0.0, float(x_d[1]), float(x_d[2])))
                    pm_or = [dict(p, e=m["true_es"][k], drag=m["true_drags"][k], grip=m["true_grip"]) for k, p in enumerate(pq_si)]
                    u_or_r = rollout_si_torch_with_drag(pm_or, rq_m, m["inertia"], sm_q, see_q, c_drag_si=0.35, oracle_law="L4_air_drag")
                    p15_m1_uvs[qi] = unmap_uv(u_m1_r, Hinv).tolist()
                    p15_or_uvs[qi] = unmap_uv(u_or_r, Hinv).tolist()
            else:
                st_m1, fit_ms = coopt_pass13_stage_b(w_p0, snapped, d_starts, [uv1, uv2], [vis1, vis2], sc_card, "m1_global", allow_tilt=allow_tilt, sweep_plank0_edge=True)
                st_or, _ = coopt_pass13_stage_b(w_p0, snapped, d_starts, [uv1, uv2], [vis1, vis2], sc_card, "oracle", oracle_law=law, allow_tilt=allow_tilt, sweep_plank0_edge=True)
                for qi, q in enumerate(rec["queries_rect"]):
                    if q["kind"] == "moved":
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends_rect"], q["new_ends_rect"])
                        spx = transform_start_for_plank0_move(d_starts[0], q["old_ends_rect"], q["new_ends_rect"]) if q["plank_idx"] == 0 else d_starts[0]
                    else:
                        wq, spx = w_p0, q["start_px_rect"]
                    u_m1_r = eval_parabola_query(wq, spx, st_m1, sc_card, "m1_global")
                    u_or_r = eval_parabola_query(wq, spx, st_or, sc_card, "oracle", oracle_law=law)
                    p15_m1_uvs[qi] = unmap_uv(u_m1_r, Hinv).tolist()
                    p15_or_uvs[qi] = unmap_uv(u_or_r, Hinv).tolist()

        out_rows.append({
            "key": key, "group": grp, "law": law, "seed": seed,
            "p15_fit_ok": p15_ok, "shipping_fit_ok": bool(rec["ev_card_fit_ok"]),
            "fit_ms_m1": round(fit_ms, 1) if fit_ms is not None else None,
            "ev_raw_uv": rec["ev_raw_uv"],
            "ev_card_uv": rec["ev_card_uv"],
            "p15_m1_uv": p15_m1_uvs,
            "p15_or_uv": p15_or_uvs,
        })
    json.dump(out_rows, open(out_json, "w"))


def run_benchmark(mode: str):
    """mode = 'frontal' (0 deg, 0 px card scale) or 'oblique_parallax_fix' (±15/±10/±5 deg, ±1.5 px taps + y=0 edge sweep)."""
    t_all = time.perf_counter()
    is_ob = (mode != "frontal")
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)[:4]
    l2_seeds = select_fresh_dev_seeds(87100, 6, used_fps)[:4]
    l4_seeds = select_fresh_dev_seeds(87150, 6, used_fps)[:4]
    specs = (
        [("core_matched", law, s, 0.0) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s, 0.0) for s in l2_seeds]
        + [("freeflight_air_drag", "L4_air_drag", s, 0.35) for s in l4_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix=f"neon_p15_{mode}_")
    js_path = os.path.join(HERE, f"_tmp_p15_{mode}.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_DECODE_AND_BASELINES)
        t480 = np.linspace(0.0, 4.0, 1921)
        t_grid = np.arange(241) / 60.0

        def _render(item):
            idx, (grp, law, seed, air_k) = item
            c = course_id(seed); c["fps"] = 60
            signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
            see = build_camera_for_course(c, float(signs[0] * 15.0), float(signs[1] * 10.0), float(signs[2] * 5.0)) if is_ob else build_camera_for_course(c, 0.0, 0.0, 0.0)
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law] * len(planks)

            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

            m1, m2 = f"clip_{idx}_1.mp4", f"clip_{idx}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, to480(d1), clip_seed=seed * 10 + idx + 1, wall_card_world=None)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, to480(d2), clip_seed=seed * 10 + idx + 2, wall_card_world=None)

            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_w = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            r_tap = np.random.default_rng(seed * 37 + idx + 11)
            tap_sig = 1.5 if is_ob else 0.75 # realistic noisy card taps even on frontal (or 2x averaged ~0.75px!)
            card_taps = [[round(float(see(p)[0][k] / 2.0 + r_tap.normal(0.0, tap_sig)), 3) for k in range(2)] for p in card_w]

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(e_, 0)] for e_ in pe]

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.30, 0.68)):
                tq = simulate_independent_si(planks, ball_r, turn, sf * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": 2 + mi, "kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv])})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            key = f"{grp}|{law}|{seed}"
            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if turn > 0.5 else "solid",
                "card_taps": card_taps, "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            meta_j = {
                "group": grp, "law": law, "seed": seed, "size": c["size"], "inertia": turn,
                "true_es": [p["e"] for p in planks], "true_drags": [p["drag"] for p in planks], "true_grip": float(c["grip"]),
            }
            return {"key": key, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, key, meta_j, {"see": see, "q_tgt": q_tgt}

        man, meta_json_map, eval_meta = [], {}, {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, key, mj, em in ex.map(_render, enumerate(specs)):
                man.append(it); meta_json_map[key] = mj; eval_meta[key] = em

        shards = [man[i::4] for i in range(4)]
        def _dec(wi):
            mf, of = f"dm_{wi}.json", f"do_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            dec_all = [r for wo in ex.map(_dec, range(4)) for r in wo]

        dec_path = os.path.join(tmp_dir, "dec_all.json")
        meta_path = os.path.join(tmp_dir, "meta_all.json")
        json.dump(dec_all, open(dec_path, "w"))
        json.dump(meta_json_map, open(meta_path, "w"))

        def _fit(wi):
            of = os.path.join(tmp_dir, f"fit_{wi}.json")
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", str(wi), "4", f"{dec_path}|{meta_path}|{of}|{int(is_ob)}"], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(of))
        with ThreadPoolExecutor(max_workers=4) as ex:
            fit_all = [r for wo in ex.map(_fit, range(4)) for r in wo]

        scored = []
        for r in fit_all:
            em = eval_meta[r["key"]]
            for qi in range(4):
                tgt = em["q_tgt"][qi]
                row = {"group": r["group"], "law": r["law"], "seed": r["seed"], "qid": qi}
                ship_uv = r["ev_card_uv"][qi] if is_ob else r["ev_raw_uv"][qi]
                for mn, uv_p in [
                    ("Shipping_learnFilm_Strict_2Film", ship_uv),
                    ("P15_Visual_P0_M1", r["p15_m1_uv"][qi]),
                    ("P15_Visual_P0_Oracle", r["p15_or_uv"][qi]),
                ]:
                    sc_d = score_trajectory_detailed(uv_p, tgt["xz_true"], tgt["vis_true"], em["see"])
                    row[mn] = {"pass30": bool(sc_d["pass30"]), "peak_mm": sc_d["peak_mm"], "scored_duration_s": sc_d["scored_duration_s"]}
                scored.append(row)

        methods = ("Shipping_learnFilm_Strict_2Film", "P15_Visual_P0_M1", "P15_Visual_P0_Oracle")
        def agg(sub):
            units = sorted({(r["seed"], r["law"]) for r in sub})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in sub])
            ms = {}
            for mn in methods:
                pks = [r[mn]["peak_mm"] for r in sub if r[mn]["peak_mm"] is not None]
                ms[mn] = {
                    "pass30": round(float(np.mean([r[mn]["pass30"] for r in sub])), 4),
                    "n_pass": int(sum(r[mn]["pass30"] for r in sub)),
                    "median_peak_mm": round(float(np.median(pks)), 1) if pks else None,
                }
            y_m1 = np.array([r["P15_Visual_P0_M1"]["pass30"] for r in sub], float)
            y_sh = np.array([r["Shipping_learnFilm_Strict_2Film"]["pass30"] for r in sub], float)
            y_or = np.array([r["P15_Visual_P0_Oracle"]["pass30"] for r in sub], float)
            b_m1_sh = course_bootstrap_ci(y_m1, y_sh, cidx, n_boot=4000, seed=42)
            b_or_m1 = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            return {
                "n_queries": len(sub), "n_courses": len(units), "methods": ms,
                "gain_P15_M1_vs_Shipping_pp": round(100.0 * b_m1_sh["diff"], 2),
                "ci95_M1_vs_Shipping_pp": [round(100.0 * b_m1_sh["ci95"][0], 2), round(100.0 * b_m1_sh["ci95"][1], 2)],
                "headroom_Oracle_vs_P15_M1_pp": round(100.0 * b_or_m1["diff"], 2),
                "ci95_headroom_pp": [round(100.0 * b_or_m1["ci95"][0], 2), round(100.0 * b_or_m1["ci95"][1], 2)],
            }

        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "mode": mode,
            "training_performed": False,
            "overall_all_5_families": agg(scored),
            "non_newtonian_only_4_families": agg([r for r in scored if r["law"] != "L0_constant"]),
            "by_law": {lw: agg([r for r in scored if r["law"] == lw]) for lw in ("L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag")},
        }
        out_path = os.path.join(OUT_DIR, f"pass15_decoded_{mode}_nonnewtonian.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        p1, p2, p3, p4 = sys.argv[4].split("|")
        run_worker(int(sys.argv[2]), int(sys.argv[3]), p1, p2, p3, bool(int(p4)))
    else:
        mode = sys.argv[1] if len(sys.argv) > 1 else "frontal"
        run_benchmark(mode)
