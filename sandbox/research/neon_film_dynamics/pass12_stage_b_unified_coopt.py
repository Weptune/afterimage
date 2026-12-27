"""Pass 12 (Breakthrough #1C — Training-Free): Unified Clean Visual-Geometry Differentiable
Stage-B Co-Optimization (`pass12_stage_b_unified_coopt.py`).

Combines the exact winning ingredients uncovered by our 4-way Stage-B ablation:
  - Retains un-mutated visual `plankAt()` detections (`58/58`) and tight geometric priors from
    `pass11_stage_b_coopt_oracle.py` (avoiding BOTH Newtonian `learnFilm()` geometry distortion
    AND noisy short-arc parabola / heuristic Plank-0 edge overwrites!).
  - Adds ONLY the 3 clean mathematical fixes:
      (1) Clear per-surface `s["grip"] = None` so differentiable `d_grip` actually optimizes grip,
      (2) Differentiable `project_start_torch()` so `d_lo[0]/d_h[0]` never drag the start point,
      (3) Matched zero-grad multi-start over `d_e` (and both signs for `M1_global` & `M1_per_surf`).

Evaluated on the EXACT SAME 22 Stage-B noisy fitted-geometry courses (`core_matched` N=72 across
L0/L1/L5; `unseen_nonlinear_law` N=16 on L2_threshold_spin). ZERO neural training, ZERO GT geometry!
"""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    contact_law_si,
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
from pass12_parabola_stage_b_solver import eval_parabola_query, project_start_torch
from sim_courses import T_GRID, course_id, layout_fingerprint, render_empty_bg
from torch_course_sim import build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")


def coopt_unified_stage_b(
    world_init: dict,
    demo_starts_px: list,
    demo_uvs: list,
    demo_vis: list,
    scale_px: float,
    mode: str,
    oracle_law: str = None,
    n_steps: int = 45,
):
    t0 = time.perf_counter()
    w0_base = copy.deepcopy(world_init)
    for s in w0_base["surfaces"]:
        s["grip"] = None
    K = len(w0_base["surfaces"])
    fps = 60.0
    t_frames = [t * fps for t in T_GRID]
    uv_tgts = [torch.tensor(u, dtype=torch.float64) for u in demo_uvs]
    vis_masks = [torch.tensor(v, dtype=torch.bool) for v in demo_vis]
    v_to_si = fps / scale_px
    si_to_v = scale_px / fps
    turn_f = float(w0_base["turn"])

    def build_cb(w_cur, alpha_vn, beta_slip, m1_ps=None):
        if mode == "m0":
            return None
        if mode == "m1_global":
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                z = vn_t * 0.0
                if is_tip:
                    return z, z, z
                v_abs = torch.abs(vn_t) * v_to_si
                de = torch.clamp(torch.clamp(alpha_vn, -0.60, 0.60) * torch.clamp(v_abs, max=2.5), -0.55, 0.55)
                return de * v_abs * si_to_v, torch.clamp(beta_slip, -0.45, 0.45) * vt_t, z
            return cb
        if mode == "m1_per_surf":
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                z = vn_t * 0.0
                if is_tip or surf_i >= K:
                    return z, z, z
                v_abs = torch.abs(vn_t) * v_to_si
                ak = torch.clamp(m1_ps[surf_i, 0], -0.60, 0.60)
                bk = torch.clamp(m1_ps[surf_i, 1], -0.45, 0.45)
                de = torch.clamp(ak * torch.clamp(v_abs, max=2.5), -0.55, 0.55)
                return de * v_abs * si_to_v, bk * vt_t, z
            return cb
        def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
            z = vn_t * 0.0
            if is_tip or surf_i >= K or oracle_law == "L0_constant":
                return z, z, z
            qe = w_cur["surfaces"][surf_i]["e"]
            qd = float(w_cur["surfaces"][surf_i]["drag"].detach())
            gr = w_cur["grip"]
            va = torch.abs(vn_t) * v_to_si
            vts = vt_t * v_to_si
            sps = spun_t * v_to_si
            if oracle_law == "L1_softening":
                ee = torch.clamp(qe * torch.exp(-0.55 * va), 0.06, 0.95); ssc = 0.55; sk = -0.10 * vts
            elif oracle_law == "L5_hardening":
                ee = torch.clamp(0.28 * qe + 0.32 * torch.clamp(va, max=2.2), 0.06, 0.95); ssc = 1.45; sk = 0.16 * vts
            elif oracle_law == "L2_threshold_spin":
                sg = torch.sigmoid(12.0 * (va - 1.05))
                ee = torch.clamp((0.14 + 0.78 * sg) * torch.clamp(qe + 0.15, min=0.55), 0.05, 0.95)
                ssc = 0.70 + 0.90 * sg; sk = 0.28 * torch.tanh(sps / 0.8) * (0.4 + 0.6 * sg)
            else:
                return z, z, z
            dup = (ee - qe) * va * si_to_v
            sl = vts - sps
            mJt = gr * (1.0 + ee) * va; Jt = torch.clamp(ssc * sl * turn_f / (1.0 + turn_f), -mJt, mJt)
            at = vts - Jt; st = sps + Jt / turn_f; ht = torch.minimum(torch.abs(at), qd * (1.0 + ee) * va / (1.0 + turn_f)) * torch.sign(at + 1e-12)
            mJb = gr * (1.0 + qe) * va; Jb = torch.clamp(sl * turn_f / (1.0 + turn_f), -mJb, mJb)
            ab = vts - Jb; sb = sps + Jb / turn_f; hb = torch.minimum(torch.abs(ab), qd * (1.0 + qe) * va / (1.0 + turn_f)) * torch.sign(ab + 1e-12)
            return dup, ((at - ht + sk) - (ab - hb)) * si_to_v, ((st - ht) - (sb - hb)) * si_to_v
        return cb

    # Zero-grad multi-start screening over initial d_e (and both signs for M1)
    cands = [(0.0, 0.0), (-0.18, 0.0), (+0.18, 0.0)]
    if mode in ("m1_global", "m1_per_surf"):
        cands.extend([(0.0, -0.30), (-0.12, +0.28)])
    best_init, best_il = (0.0, 0.0), float("inf")
    with torch.no_grad():
        for de0, a0 in cands:
            wt = build_perturbed_world(w0_base, surf_deltas={"d_e": torch.full((K,), de0, dtype=torch.float64)})
            cbt = build_cb(wt, torch.tensor(a0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), torch.tensor([[a0, 0.0]] * K, dtype=torch.float64))
            tot = 0.0
            for sp, ut, vm in zip(demo_starts_px, uv_tgts, vis_masks):
                up, _ = run_course_torch(wt, project_start_torch(wt, sp), t_frames, collision_fn=cbt)
                diff = (up[vm] - ut[vm]) / scale_px * 1000.0
                tot += float(torch.mean(torch.sqrt((diff * diff).sum(dim=1) + 4.0) - 2.0))
            if tot < best_il:
                best_il, best_init = tot, (de0, a0)

    d_h = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_w = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_lo = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_hi = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_e = torch.full((K,), best_init[0], dtype=torch.float64, requires_grad=True)
    d_log_drag = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_grip = torch.zeros((), dtype=torch.float64, requires_grad=True)
    d_log_g = torch.zeros((), dtype=torch.float64, requires_grad=True)

    pg = [
        {"params": [d_h], "lr": 0.15},
        {"params": [d_w], "lr": 0.002},
        {"params": [d_lo, d_hi], "lr": 0.28},
        {"params": [d_e], "lr": 0.035},
        {"params": [d_log_drag], "lr": 0.04},
        {"params": [d_grip], "lr": 0.025},
        {"params": [d_log_g], "lr": 0.002},
    ]
    params = [d_h, d_w, d_lo, d_hi, d_e, d_log_drag, d_grip, d_log_g]
    alpha_vn = torch.tensor(best_init[1], dtype=torch.float64, requires_grad=(mode == "m1_global"))
    beta_slip = torch.tensor(0.0, dtype=torch.float64, requires_grad=(mode == "m1_global"))
    m1_ps = torch.tensor([[best_init[1], 0.0]] * K, dtype=torch.float64, requires_grad=(mode == "m1_per_surf"))
    if mode == "m1_global":
        pg.append({"params": [alpha_vn, beta_slip], "lr": 0.035}); params.extend([alpha_vn, beta_slip])
    elif mode == "m1_per_surf":
        pg.append({"params": [m1_ps], "lr": 0.035}); params.append(m1_ps)

    opt = torch.optim.Adam(pg)
    best_l, best_st = float("inf"), None
    for _ in range(n_steps):
        opt.zero_grad()
        sd = {
            "d_h": torch.clamp(d_h, -4.0, 4.0),
            "d_w": torch.clamp(d_w, -0.04, 0.04),
            "d_lo": torch.clamp(d_lo, -10.0, 10.0),
            "d_hi": torch.clamp(d_hi, -10.0, 10.0),
            "d_e": torch.clamp(d_e, -0.45, 0.45),
            "d_log_drag": torch.clamp(d_log_drag, -1.5, 1.5),
        }
        gd = {"d_log_g": torch.clamp(d_log_g, -0.04, 0.04), "d_grip": torch.clamp(d_grip, -0.30, 0.40)}
        wc = build_perturbed_world(w0_base, surf_deltas=sd, global_deltas=gd)
        cb = build_cb(wc, alpha_vn, beta_slip, m1_ps)
        loss = torch.tensor(0.0, dtype=torch.float64)
        for sp, ut, vm in zip(demo_starts_px, uv_tgts, vis_masks):
            up, _ = run_course_torch(wc, project_start_torch(wc, sp), t_frames, collision_fn=cb)
            diff = (up[vm] - ut[vm]) / scale_px * 1000.0
            loss = loss + torch.mean(torch.sqrt((diff * diff).sum(dim=1) + 4.0) - 2.0)
        reg = (
            0.25 * (sd["d_h"] ** 2).sum()
            + 80.0 * (sd["d_w"] ** 2).sum()
            + 0.05 * ((sd["d_lo"] ** 2).sum() + (sd["d_hi"] ** 2).sum())
            + 0.50 * (sd["d_log_drag"] ** 2).sum()
            + 1.2 * (gd["d_grip"] ** 2)
            + 30.0 * (gd["d_log_g"] ** 2)
        )
        if mode == "m1_global":
            reg = reg + 1.0 * (alpha_vn ** 2 + beta_slip ** 2)
        elif mode == "m1_per_surf":
            reg = reg + 1.2 * (m1_ps ** 2).sum()
        tot = loss / len(demo_starts_px) + reg
        lv = float(tot.detach())
        if math.isfinite(lv) and lv < best_l:
            best_l = lv
            best_st = {
                "sd": {k: v.detach().clone() for k, v in sd.items()},
                "gd": {k: v.detach().clone() for k, v in gd.items()},
                "alpha": float(alpha_vn.detach()),
                "beta": float(beta_slip.detach()),
                "m1_ps": m1_ps.detach().clone(),
            }
        if math.isfinite(lv):
            tot.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    return best_st, (time.perf_counter() - t0) * 1000.0


def main():
    t_all = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)[:6]
    unseen_seeds = select_fresh_dev_seeds(87100, 6, used_fps)[:4]
    specs = (
        [("core_matched", law, s) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s) for s in unseen_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p12_uni_")
    js_path = os.path.join(HERE, "_tmp_p12_uni.mjs")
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
            for s in w_init["surfaces"]:
                s["grip"] = None
            rn = np.random.default_rng(seed * 41 + 7)
            u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
            u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
            d_starts = [[float(u1n[0, 0]), float(u1n[0, 1])], [float(u2n[0, 0]), float(u2n[0, 1])]]

            st_m0, ms0 = coopt_unified_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m0")
            st_m1g, ms1g = coopt_unified_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m1_global")
            st_m1s, ms1s = coopt_unified_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m1_per_surf")
            st_or, msor = coopt_unified_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "oracle", oracle_law=law)
            timings["m0"].append(ms0); timings["m1_global"].append(ms1g); timings["m1_per_surf"].append(ms1s); timings["oracle"].append(msor)

            for qi, q in enumerate(m["queries"]):
                wq = apply_query_plank_move(w_init, q["plank_idx"], q["old_ends"], q["new_ends"]) if q["kind"] == "moved" else w_init
                res_q = {"group": grp, "law": law, "seed": seed, "qid": qi}
                for mname, st, mkey, olaw in [
                    ("M0_unified_coopt", st_m0, "m0", None),
                    ("M1_global_unified_coopt", st_m1g, "m1_global", None),
                    ("M1_per_surf_unified_coopt", st_m1s, "m1_per_surf", None),
                    ("Oracle_unified_coopt", st_or, "oracle", law),
                ]:
                    uv_p = eval_parabola_query(wq, q["start_px"], st, m["scale_est"], mkey, oracle_law=olaw)
                    ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], m["sc"])
                    res_q[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
                rows.append(res_q)

        methods = ("M0_unified_coopt", "M1_global_unified_coopt", "M1_per_surf_unified_coopt", "Oracle_unified_coopt")
        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "design": "Un-mutated plankAt() visual geometry + tight priors + grip=None + project_start_torch + multi-start d_e",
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
            best_m1 = max(("M1_global_unified_coopt", "M1_per_surf_unified_coopt"), key=lambda x: m_stats[x]["pass30"])
            y_or = np.array([r["Oracle_unified_coopt"]["pass30"] for r in gr], float)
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
        out_path = os.path.join(OUT_DIR, "pass12_stage_b_unified_coopt.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
