"""Pass 13C (Full-Denominator Stage-B Replication — Zero Hyperparameter Tuning!):
Runs the EXACT Pass 13 3-phase solver (`pass13_stage_b_breakthrough.py`, ZERO hyperparameter changes!)
on ALL 10 Stage-A core layouts x 3 laws (`N=120` queries, 30 course-law units) PLUS ALL 6 Stage-A
unseen nonlinear `L2_threshold_spin` layouts (`N=24` queries, 6 units) = 36 Stage-B courses total!

Sharded across 4 parallel worker processes for fast CPU execution (~3 min). Reports BOTH:
  - Exact full-panel apples-to-apples Stage B vs Stage A (`N=120` Core, `N=24` L2), AND
  - Pure unseen-layout replication split (`4` core layouts never touched in Stage-B tuning = `N=48`,
    plus `2` unseen `L2` layouts = `N=8`)!
ZERO neural training, ZERO ground-truth geometry, ZERO access to reserved seed panels!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    build_exact_torch_world_from_si,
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
from pass12_parabola_stage_b_solver import eval_parabola_query
from pass13_stage_b_breakthrough import (
    coopt_pass13_stage_b,
    phase0_law_invariant_snap,
    transform_start_for_plank0_move,
)
from sim_courses import course_id, layout_fingerprint, render_empty_bg

OUT_DIR = os.path.join(HERE, "outputs_v2")


def run_worker(worker_id: int, total_workers: int, vis_json_path: str, out_json_path: str):
    import torch
    torch.set_num_threads(1)
    vis_out = json.load(open(vis_json_path))
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)
    unseen_seeds = select_fresh_dev_seeds(87100, 6, used_fps)
    dev6_core = set(core_seeds[:6])
    dev4_l2 = set(unseen_seeds[:4])
    specs = (
        [("core_matched", law, s, s not in dev6_core) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s, s not in dev4_l2) for s in unseen_seeds]
    )

    rows, dn_raw, dn_p0 = [], [], []
    timings = {"m0": [], "m1_global": [], "m1_per_surf": [], "oracle": []}

    for idx, (grp, law, seed, is_unseen_rep) in enumerate(specs):
        if idx % total_workers != worker_id:
            continue
        key = f"{grp}|{law}|{seed}"
        c = course_id(seed); c["fps"] = 60
        see = build_camera_for_course(c, 0.0, 0.0, 0.0)
        sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        r_sc = np.random.default_rng(seed * 23 + idx)
        scale_est = sc * float(1.0 + r_sc.normal(0.0, 0.008))
        planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
        lv = [law] * len(planks)
        d1 = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), 0.85 * L0, lv)
        d2 = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), 0.45 * L0, lv)
        uv1, vis1 = traj_to_uv_vis(see, d1); uv2, vis2 = traj_to_uv_vis(see, d2)

        dot = lambda x, z: [round(float(v), 3) for v in see((x, z, 0.0))[0][:2] / 2.0]
        ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
        queries = []
        for qi, sf in enumerate((0.30, 0.68)):
            tq = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), sf * L0, lv)
            uvq, visq = traj_to_uv_vis(see, tq)
            queries.append({"kind": "start", "start_px": [float(uvq[0, 0]), float(uvq[0, 1])], "uv_true": uvq, "vis": visq})
        for mi in range(2):
            k_mv, new_P = make_moved_planks(planks, seed, mi)
            tq = simulate_independent_si(new_P, c["size"] / 2, float(c["inertia"]), 0.85 * L0, lv)
            uvq, visq = traj_to_uv_vis(see, tq)
            queries.append({"kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv]), "uv_true": uvq, "vis": visq})

        we0, _, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.85 * L0)
        w_init, _, _ = build_visual_world_from_plankat(vis_out[key], c, scale_est, planks, see)
        rn = np.random.default_rng(seed * 41 + 7)
        u1n = uv1 + rn.normal(0.0, 0.25, uv1.shape)
        u2n = uv2 + rn.normal(0.0, 0.25, uv2.shape)
        d_starts = [[float(u1n[0, 0]), float(u1n[0, 1])], [float(u2n[0, 0]), float(u2n[0, 1])]]

        w_p0, snapped = phase0_law_invariant_snap(w_init, [u1n, u2n], [vis1, vis2])
        for k in range(len(planks) - 1):
            sb = we0["surfaces"][k]
            for lst, ww in [(dn_raw, w_init), (dn_p0, w_p0)]:
                sa = ww["surfaces"][k]
                ma = 0.5 * (np.array(sa["a"]) + np.array(sa["b"]))
                mb = 0.5 * (np.array(sb["a"]) + np.array(sb["b"]))
                lst.append(abs(float(np.dot(ma - mb, sb["n"]))))

        st_m0, ms0 = coopt_pass13_stage_b(w_p0, snapped, d_starts, [u1n, u2n], [vis1, vis2], scale_est, "m0")
        st_m1g, ms1g = coopt_pass13_stage_b(w_p0, snapped, d_starts, [u1n, u2n], [vis1, vis2], scale_est, "m1_global")
        st_m1s, ms1s = coopt_pass13_stage_b(w_p0, snapped, d_starts, [u1n, u2n], [vis1, vis2], scale_est, "m1_per_surf")
        st_or, msor = coopt_pass13_stage_b(w_p0, snapped, d_starts, [u1n, u2n], [vis1, vis2], scale_est, "oracle", oracle_law=law)
        timings["m0"].append(ms0); timings["m1_global"].append(ms1g); timings["m1_per_surf"].append(ms1s); timings["oracle"].append(msor)

        for qi, q in enumerate(queries):
            if q["kind"] == "moved":
                wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends"], q["new_ends"])
                spx_q = transform_start_for_plank0_move(d_starts[0], q["old_ends"], q["new_ends"]) if q["plank_idx"] == 0 else d_starts[0]
            else:
                wq, spx_q = w_p0, q["start_px"]
            res_q = {"group": grp, "law": law, "seed": seed, "qid": qi, "kind": q["kind"], "unseen_rep": is_unseen_rep}
            for mname, st, mkey, olaw in [
                ("P13_M0", st_m0, "m0", None),
                ("P13_M1_global", st_m1g, "m1_global", None),
                ("P13_M1_per_surf", st_m1s, "m1_per_surf", None),
                ("P13_Oracle", st_or, "oracle", law),
            ]:
                uv_p = eval_parabola_query(wq, spx_q, st, scale_est, mkey, oracle_law=olaw)
                ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], sc)
                res_q[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
            rows.append(res_q)

    json.dump({"rows": rows, "dn_raw": dn_raw, "dn_p0": dn_p0, "timings": timings}, open(out_json_path, "w"))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split("|")[0], sys.argv[4].split("|")[1])
        return

    t_all = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)
    unseen_seeds = select_fresh_dev_seeds(87100, 6, used_fps)
    specs = (
        [("core_matched", law, s) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s) for s in unseen_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p13_full_")
    js_path = os.path.join(HERE, "_tmp_p13_full.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_VISUAL_PLANKS)
        man = []
        for idx, (grp, law, seed) in enumerate(specs):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            r_sc = np.random.default_rng(seed * 23 + idx)
            scale_est = sc * float(1.0 + r_sc.normal(0.0, 0.008))
            planks = make_si_planks(c)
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
            obs_f = f"obs_{idx}.json"
            json.dump({"r_px": (c["size"] / 2.0) * scale_est, "plank_clicks": pc, "table_click": tc}, open(os.path.join(tmp_dir, obs_f), "w"))
            man.append({"key": f"{grp}|{law}|{seed}", "obs_file": obs_f, "bg_file": bg_f})

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        vis_map = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}
        vis_json = os.path.join(tmp_dir, "vis_map.json")
        json.dump(vis_map, open(vis_json, "w"))

        n_w = 4
        def launch(wi):
            of = os.path.join(tmp_dir, f"w_{wi}.json")
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", str(wi), str(n_w), f"{vis_json}|{of}"], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(f"Worker {wi} failed:\n{p.stderr}")
            return json.load(open(of))

        with ThreadPoolExecutor(max_workers=n_w) as ex:
            parts = list(ex.map(launch, range(n_w)))

        rows = [r for p in parts for r in p["rows"]]
        dn_raw = [v for p in parts for v in p["dn_raw"]]
        dn_p0 = [v for p in parts for v in p["dn_p0"]]
        timings = {k: [v for p in parts for v in p["timings"][k]] for k in ("m0", "m1_global", "m1_per_surf", "oracle")}

        methods = ("P13_M0", "P13_M1_global", "P13_M1_per_surf", "P13_Oracle")

        def summarize_group(gr):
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
            best_m1 = max(("P13_M1_global", "P13_M1_per_surf"), key=lambda x: m_stats[x]["pass30"])
            y_or = np.array([r["P13_Oracle"]["pass30"] for r in gr], float)
            y_m1 = np.array([r[best_m1]["pass30"] for r in gr], float)
            boot = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            return {
                "n_queries": len(gr),
                "n_course_law_units": len(units),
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

        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "panel": "Full Stage-A matching denominator: ALL 10 core layouts x 3 laws (N=120) + ALL 6 unseen L2 layouts (N=24) = 36 Stage-B courses",
            "phase0_dn_px": {
                "raw_median": round(float(np.median(dn_raw)), 3),
                "snapped_median": round(float(np.median(dn_p0)), 3),
                "raw_mean": round(float(np.mean(dn_raw)), 3),
                "snapped_mean": round(float(np.mean(dn_p0)), 3),
            },
            "median_fit_time_ms": {k: round(float(np.median(v)), 1) for k, v in timings.items()},
            "full_panel": {
                grp: summarize_group([r for r in rows if r["group"] == grp])
                for grp in ("core_matched", "unseen_nonlinear_law")
            },
            "unseen_replication_subset_only": {
                grp: summarize_group([r for r in rows if r["group"] == grp and r["unseen_rep"]])
                for grp in ("core_matched", "unseen_nonlinear_law")
            },
        }
        out_path = os.path.join(OUT_DIR, "pass13_stage_b_full_36courses.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
