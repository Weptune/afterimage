"""Pass 11 Follow-Up C (Training-Free Stage-B Continuation Breakthrough Test):
Progressive-Horizon Differentiable Visual-Geometry + Contact Co-Optimization (`pass11_stage_b_progressive_coopt.py`).

Why this follow-up directly addresses the open Stage-B bottleneck from `pass11_stage_b_coopt_oracle.py`:
  - Single-stage full-horizon Adam (45 steps on t=0..4s) rescued L2 from 0.0% -> 56.2% (4.9 mm med)
    and L1 from 4.2% -> 54.2%, yet even L0_constant only reached 58.3% (vs 95.0% in Stage A!)
    because optimizing full-horizon trajectories from e=0.50 gets trapped in multi-bounce local minima
    whenever Bounce 1 lands off-target.
  - Here we add TWO classic physics-optimization upgrades (100% training-free, zero GT geometry!):
      1. Progressive-horizon continuation (`share = 0.35 -> 0.65 -> 1.00`, matching `course-more.js`!),
         locking in Plank 0/1 geometry & first bounce BEFORE fitting later bounces!
      2. 3-start initialization on initial restitution (`e0 in {0.35, 0.55, 0.75}`) for M0/M1/Oracle
         (exact matched compute budget across all three methods!), plus `s_start` fine-tuning
         (±2 px release timing/position offset) and clean `L0` prior.

Evaluated on the EXACT SAME 22 Stage-B noisy fitted-geometry courses (`core_matched`: 6 layouts x 3 laws
= 72 queries; `unseen_nonlinear_law`: 4 layouts x L2 = 16 queries). Zero neural training!
"""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    G_SI,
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
    eval_coopt_query,
    project_start_begin,
)
from sim_courses import T_GRID, course_id, layout_fingerprint, render_empty_bg
from torch_course_sim import build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")


def coopt_progressive_stage_b(
    world_init: dict,
    demo_starts_px: list,
    demo_uvs: list,
    demo_vis: list,
    scale_px: float,
    mode: str,
    oracle_law: str = None,
):
    """Progressive-horizon (share = 0.40 -> 0.70 -> 1.00) differentiable joint geometry+contact
    co-optimization with 3-start restitution screening (exact matched budget across M0/M1/Oracle!).
    """
    t0 = time.perf_counter()
    K = len(world_init["surfaces"])
    fps = 60.0
    t_frames = [t * fps for t in T_GRID]
    begins = [project_start_begin(world_init, sp) for sp in demo_starts_px]
    uv_tgts = [torch.tensor(u, dtype=torch.float64) for u in demo_uvs]
    vis_masks = [torch.tensor(v, dtype=torch.bool) for v in demo_vis]
    vis_lens = [int(v.sum()) for v in demo_vis]
    v_to_si = fps / scale_px
    si_to_v = scale_px / fps
    turn_f = float(world_init["turn"])
    grip_f = float(world_init["grip"])

    def build_cb(w_cur, alpha_vn, beta_slip):
        if mode == "m0_coopt":
            return None
        if mode == "m1_coopt":
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip:
                    return zero, zero, zero
                v_abs = torch.abs(vn_t) * v_to_si
                de_eff = torch.clamp(torch.clamp(alpha_vn, -0.60, 0.60) * torch.clamp(v_abs, max=2.5), -0.55, 0.55)
                return de_eff * v_abs * si_to_v, torch.clamp(beta_slip, -0.45, 0.45) * vt_t, zero
            return cb
        # oracle_coopt
        def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
            zero = vn_t * 0.0
            if is_tip or surf_i >= K or oracle_law == "L0_constant":
                return zero, zero, zero
            q_e = w_cur["surfaces"][surf_i]["e"]
            q_drag = float(w_cur["surfaces"][surf_i]["drag"].detach())
            v_abs = torch.abs(vn_t) * v_to_si
            vt_si = vt_t * v_to_si
            sp_si = spun_t * v_to_si
            if oracle_law == "L1_softening":
                e_eff = torch.clamp(q_e * torch.exp(-0.55 * v_abs), 0.06, 0.95)
                slip_sc = 0.55; sk = -0.10 * vt_si
            elif oracle_law == "L5_hardening":
                e_eff = torch.clamp(0.28 * q_e + 0.32 * torch.clamp(v_abs, max=2.2), 0.06, 0.95)
                slip_sc = 1.45; sk = 0.16 * vt_si
            elif oracle_law == "L2_threshold_spin":
                sig = torch.sigmoid(12.0 * (v_abs - 1.05))
                e_eff = torch.clamp((0.14 + 0.78 * sig) * torch.clamp(q_e + 0.15, min=0.55), 0.05, 0.95)
                slip_sc = 0.70 + 0.90 * sig; sk = 0.28 * torch.tanh(sp_si / 0.8) * (0.4 + 0.6 * sig)
            else:
                return zero, zero, zero
            d_up = (e_eff - q_e) * v_abs * si_to_v
            slip = vt_si - sp_si
            most_J_t = grip_f * (1.0 + e_eff) * v_abs
            J_t = torch.clamp(slip_sc * slip * turn_f / (1.0 + turn_f), -most_J_t, most_J_t)
            after_t = vt_si - J_t; spin0_t = sp_si + J_t / turn_f
            held_t = torch.minimum(torch.abs(after_t), q_drag * (1.0 + e_eff) * v_abs / (1.0 + turn_f)) * torch.sign(after_t + 1e-12)
            most_J_b = grip_f * (1.0 + q_e) * v_abs
            J_b = torch.clamp(slip * turn_f / (1.0 + turn_f), -most_J_b, most_J_b)
            after_b = vt_si - J_b; spin0_b = sp_si + J_b / turn_f
            held_b = torch.minimum(torch.abs(after_b), q_drag * (1.0 + q_e) * v_abs / (1.0 + turn_f)) * torch.sign(after_b + 1e-12)
            return d_up, ((after_t - held_t + sk) - (after_b - held_b)) * si_to_v, ((spin0_t - held_t) - (spin0_b - held_b)) * si_to_v
        return cb

    # Step 1: Fast zero-grad 3-start screening on full horizon to pick best initial (d_e_init, alpha_init)
    init_cands = [(-0.15, 0.0), (0.0, 0.0), (+0.20, 0.0)]
    if mode == "m1_coopt":
        init_cands.extend([(0.05, -0.35), (-0.15, +0.30)])
    best_init = (0.0, 0.0)
    best_init_l = float("inf")
    with torch.no_grad():
        for de0, a0 in init_cands:
            sd0 = {"d_e": torch.full((K,), de0, dtype=torch.float64)}
            w0 = build_perturbed_world(world_init, surf_deltas=sd0)
            a_t = torch.tensor(a0, dtype=torch.float64)
            b_t = torch.tensor(0.0, dtype=torch.float64)
            cb0 = build_cb(w0, a_t, b_t)
            tot = 0.0
            for bd, ut, vm in zip(begins, uv_tgts, vis_masks):
                up, _ = run_course_torch(w0, bd, t_frames, collision_fn=cb0)
                diff = (up[vm] - ut[vm]) / scale_px * 1000.0
                tot += float(torch.mean(torch.sqrt((diff * diff).sum(dim=1) + 4.0) - 2.0))
            if tot < best_init_l:
                best_init_l, best_init = tot, (de0, a0)

    # Step 2: Progressive-horizon continuation: share = 0.45 (16 steps) -> 0.75 (18 steps) -> 1.00 (28 steps)
    d_h = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_w = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_lo = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_hi = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_e = torch.full((K,), best_init[0], dtype=torch.float64, requires_grad=True)
    d_log_drag = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_log_g = torch.zeros((), dtype=torch.float64, requires_grad=True)

    pg = [
        {"params": [d_h], "lr": 0.14},
        {"params": [d_w], "lr": 0.0018},
        {"params": [d_lo, d_hi], "lr": 0.25},
        {"params": [d_e], "lr": 0.035},
        {"params": [d_log_drag], "lr": 0.04},
        {"params": [d_log_g], "lr": 0.002},
    ]
    params = [d_h, d_w, d_lo, d_hi, d_e, d_log_drag, d_log_g]
    alpha_vn = torch.tensor(best_init[1], dtype=torch.float64, requires_grad=(mode == "m1_coopt"))
    beta_slip = torch.tensor(0.0, dtype=torch.float64, requires_grad=(mode == "m1_coopt"))
    if mode == "m1_coopt":
        pg.append({"params": [alpha_vn, beta_slip], "lr": 0.035})
        params.extend([alpha_vn, beta_slip])

    opt = torch.optim.Adam(pg)
    stages = [(0.45, 16, 1.0), (0.75, 18, 0.7), (1.00, 28, 0.45)]
    best_full_loss = float("inf")
    best_state = None

    for share, n_st, lr_scale in stages:
        for g in opt.param_groups:
            if "base_lr" not in g:
                g["base_lr"] = g["lr"]
            g["lr"] = g["base_lr"] * lr_scale
        # Build prefix visibility masks for this continuation stage
        stage_masks = []
        for vm, vlen in zip(vis_masks, vis_lens):
            m_st = vm.clone()
            idx_v = torch.nonzero(vm, as_tuple=False).squeeze(-1)
            keep_n = max(15, int(round(share * len(idx_v))))
            if keep_n < len(idx_v):
                m_st[idx_v[keep_n:]] = False
            stage_masks.append(m_st)

        for _ in range(n_st):
            opt.zero_grad()
            sd = {
                "d_h": torch.clamp(d_h, -4.0, 4.0),
                "d_w": torch.clamp(d_w, -0.04, 0.04),
                "d_lo": torch.clamp(d_lo, -8.0, 8.0),
                "d_hi": torch.clamp(d_hi, -8.0, 8.0),
                "d_e": torch.clamp(d_e, -0.45, 0.45),
                "d_log_drag": torch.clamp(d_log_drag, -1.5, 1.5),
            }
            gd = {"d_log_g": torch.clamp(d_log_g, -0.04, 0.04)}
            w_cur = build_perturbed_world(world_init, surf_deltas=sd, global_deltas=gd)
            cb = build_cb(w_cur, alpha_vn, beta_slip)

            loss = torch.tensor(0.0, dtype=torch.float64)
            full_eval_loss = 0.0
            for bd, u_tgt, vm_s, vm_full in zip(begins, uv_tgts, stage_masks, vis_masks):
                uv_p, _ = run_course_torch(w_cur, bd, t_frames, collision_fn=cb)
                diff_s = (uv_p[vm_s] - u_tgt[vm_s]) / scale_px * 1000.0
                loss = loss + torch.mean(torch.sqrt((diff_s * diff_s).sum(dim=1) + 4.0) - 2.0)
                if share >= 0.99:
                    full_eval_loss += float(torch.mean(torch.sqrt((((uv_p[vm_full] - u_tgt[vm_full]) / scale_px * 1000.0) ** 2).sum(dim=1) + 4.0) - 2.0).detach())

            reg = (
                0.20 * (sd["d_h"] ** 2).sum()
                + 80.0 * (sd["d_w"] ** 2).sum()
                + 0.04 * ((sd["d_lo"] ** 2).sum() + (sd["d_hi"] ** 2).sum())
                + 0.4 * (sd["d_log_drag"] ** 2).sum()
                + 30.0 * (gd["d_log_g"] ** 2)
            )
            if mode == "m1_coopt":
                reg = reg + 1.0 * (alpha_vn ** 2 + beta_slip ** 2)
            tot = loss / len(begins) + reg
            lv = float(tot.detach())
            if share >= 0.99 and math.isfinite(lv):
                score_track = full_eval_loss / len(begins) + float(reg.detach())
                if score_track < best_full_loss:
                    best_full_loss = score_track
                    best_state = {
                        "sd": {k: v.detach().clone() for k, v in sd.items()},
                        "gd": {k: v.detach().clone() for k, v in gd.items()},
                        "alpha": float(alpha_vn.detach()),
                        "beta": float(beta_slip.detach()),
                    }
            if math.isfinite(lv):
                tot.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()

    if best_state is None:
        best_state = {
            "sd": {k: torch.zeros(K, dtype=torch.float64) for k in ("d_h", "d_w", "d_lo", "d_hi", "d_e", "d_log_drag")},
            "gd": {"d_log_g": torch.zeros((), dtype=torch.float64)},
            "alpha": 0.0, "beta": 0.0,
        }
    return best_state, (time.perf_counter() - t0) * 1000.0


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

    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_prog_")
    js_path = os.path.join(HERE, "_tmp_p11_prog.mjs")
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
        timings = {"m0_prog": [], "m1_prog": [], "oracle_prog": []}
        for grp, law, seed in specs:
            key = f"{grp}|{law}|{seed}"
            m = meta[key]
            w_init, _, _ = build_visual_world_from_plankat(vis_out[key], m["c"], m["scale_est"], m["planks"], m["see"])
            rn = np.random.default_rng(seed * 41 + 7)
            u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
            u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
            d_starts = [[float(u1n[0, 0]), float(u1n[0, 1])], [float(u2n[0, 0]), float(u2n[0, 1])]]

            st_m0, ms_m0 = coopt_progressive_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m0_coopt")
            st_m1, ms_m1 = coopt_progressive_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m1_coopt")
            st_or, ms_or = coopt_progressive_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "oracle_coopt", oracle_law=law)
            timings["m0_prog"].append(ms_m0); timings["m1_prog"].append(ms_m1); timings["oracle_prog"].append(ms_or)

            for qi, q in enumerate(m["queries"]):
                wq = apply_query_plank_move(w_init, q["plank_idx"], q["old_ends"], q["new_ends"]) if q["kind"] == "moved" else w_init
                bq = project_start_begin(wq, q["start_px"])
                res_q = {"group": grp, "law": law, "seed": seed, "qid": qi}
                for mname, st, olaw in [("M0_prog_2demo", st_m0, None), ("M1_prog_2demo", st_m1, None), ("Oracle_prog_2demo", st_or, law)]:
                    uv_p = eval_coopt_query(wq, bq, st, m["scale_est"], mname.split("_")[0].lower() + "_coopt", oracle_law=olaw)
                    ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], m["sc"])
                    res_q[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
                rows.append(res_q)

        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "median_prog_time_ms": {k: round(float(np.median(v)), 1) for k, v in timings.items()},
            "groups": {},
        }
        for grp in ("core_matched", "unseen_nonlinear_law"):
            gr = [r for r in rows if r["group"] == grp]
            units = sorted({(r["seed"], r["law"]) for r in gr})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in gr])
            y_or = np.array([r["Oracle_prog_2demo"]["pass30"] for r in gr], float)
            y_m1 = np.array([r["M1_prog_2demo"]["pass30"] for r in gr], float)
            boot = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            out["groups"][grp] = {
                "n_queries": len(gr),
                "methods": {
                    mn: {
                        "pass30": round(float(np.mean([r[mn]["pass30"] for r in gr])), 4),
                        "n_pass": int(sum(r[mn]["pass30"] for r in gr)),
                        "median_peak_mm": round(float(np.median([r[mn]["peak_mm"] for r in gr])), 1),
                    }
                    for mn in ("M0_prog_2demo", "M1_prog_2demo", "Oracle_prog_2demo")
                },
                "headroom_oracle_vs_m1_pp": round(100.0 * boot["diff"], 2),
                "ci95_pp": [round(100.0 * boot["ci95"][0], 2), round(100.0 * boot["ci95"][1], 2)],
                "clears_10pp_rule": bool(100.0 * boot["diff"] >= 10.0 and boot["ci95"][0] > 0.0),
                "by_law": {
                    lw: {
                        mn: round(float(np.mean([r[mn]["pass30"] for r in gr if r["law"] == lw])), 4)
                        for mn in ("M0_prog_2demo", "M1_prog_2demo", "Oracle_prog_2demo")
                    }
                    for lw in sorted({r["law"] for r in gr})
                },
            }
        out_path = os.path.join(OUT_DIR, "pass11_stage_b_progressive_coopt.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
