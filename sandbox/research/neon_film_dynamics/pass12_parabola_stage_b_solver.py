"""Pass 12 (Breakthrough #1 — Training-Free): Law-Invariant Pre-Bounce Parabola & Edge Calibration
+ Differentiable Joint Visual-Geometry & Contact Co-Optimization (`pass12_parabola_stage_b_solver.py`).

Fixes the 3 concrete Stage-B bottlenecks diagnosed from `pass11_stage_b_coopt_oracle.py` (where even
L0_constant plateaued at 58.3% vs 95.0% in Stage A):
  1. `plankAt()` detected plank lengths with 4.7-17.5 px endpoint error (`dL_px`), while `d_lo/d_hi`
     was clamped to +-8 px AND moving `d_lo[0]` accidentally dragged `begin["s"]`!
     -> Fix: Re-project `start_px` onto perturbed Plank 0 (`a_0`) on EVERY step, widen `d_lo/d_hi`
        to +-20 px, AND detect Plank 0's departure edge directly from the pre-bounce roll->flight bend!
  2. `build_visual_world_from_plankat` hardcoded `s["grip"] = 0.55` per surface, shadowing global
     `d_grip` (`torch_course_sim.py` line 223)!
     -> Fix: Set per-surface `grip = None` so differentiable `global_deltas["d_grip"]` optimizes grip!
  3. Initial `scale_est` had +-0.8% noise.
     -> Fix: Law-Invariant Phase 1 fits `y(t) = y0 + vy0*t + 0.5*g_px*t^2` strictly on the FIRST
        free-flight arc (before Bounce 1 — 100% independent of any contact law!), directly calibrating
        `g_px` and `scale_px = g_px * fps^2 / 9.81` with ZERO Newtonian bounce distortion!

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
)
from sim_courses import T_GRID, course_id, layout_fingerprint, render_empty_bg
from torch_course_sim import build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")


def calibrate_prebounce_parabola_and_edge(world_init: dict, demo_uvs: list, demo_vis: list):
    """Phase 1 (100% Law-Invariant & Observable-Only):
    Using ONLY pre-bounce frames of Demo 1 + Demo 2:
      1. Identify when the ball leaves Plank 0's top-centerline (signed normal drop > 1.5 px)
         and before Bounce 1 (first upward vertical velocity jump `vy[t+1] < vy[t] - 0.5`).
      2. Fit quadratic parabola `y(t) = a0 + a1*t + 0.5*g_px*t^2` across the clean free-flight arc
         to calibrate `g_px` and `scale_px = g_px * 3600 / G_SI` with ZERO contact-law bias!
      3. Refine Plank 0's departure endpoint (`a` or `b`) directly to the observed departure point,
         curing `plankAt()`'s 4-17.5 px plank-length error!
    """
    w = copy.deepcopy(world_init)
    # Clear per-surface grip override so global `d_grip` works cleanly!
    for s in w["surfaces"]:
        s["grip"] = None

    q0 = w["surfaces"][0]
    a0 = np.array(q0["a"], dtype=np.float64)
    t0 = np.array(q0["t"], dtype=np.float64)
    n0 = np.array(q0["n"], dtype=np.float64)  # upward normal (ny < 0)

    g_ests = []
    dep_s_ests = []
    roll_dir_sign = None

    for uv, vis in zip(demo_uvs, demo_vis):
        n_v = int(vis.sum())
        if n_v < 20:
            continue
        pts = uv[:n_v] - 0.5
        # Signed distance BELOW Plank 0 centerline (positive = dropped below plank line into free flight)
        # Note n0 points UP (ny < 0), so -(p - a0) . n0 > 0 means below plank!
        drop = -((pts - a0) @ n0)
        # Find departure frame (first sustained drop > 1.2 px)
        dep_idx = None
        for k in range(3, n_v - 6):
            if drop[k] > 1.2 and drop[k + 1] > 2.0 and drop[k + 2] > 3.0:
                dep_idx = k - 1
                break
        if dep_idx is None or dep_idx < 2:
            continue
        # Observe rolling direction & exact departure projection along Plank 0
        s_dep = float(np.dot(pts[dep_idx] - a0, t0))
        s_start = float(np.dot(pts[0] - a0, t0))
        if abs(s_dep - s_start) > 3.0:
            roll_dir_sign = 1.0 if s_dep > s_start else -1.0
            dep_s_ests.append(s_dep)

        # Find first bounce frame after departure (sharp decrease in downward vy = diff(y))
        vy = np.diff(pts[:, 1])  # positive = falling downward in image y
        hit_idx = n_v - 1
        for k in range(dep_idx + 2, len(vy) - 1):
            if vy[k + 1] < vy[k] - 0.8:
                hit_idx = k + 1
                break

        # Clean free-flight window [dep_idx + 1 .. hit_idx - 1]
        f0 = dep_idx + 1
        f1 = hit_idx - 1
        if f1 - f0 >= 6:
            tt = np.arange(f0, f1 + 1, dtype=np.float64) - f0
            yy = pts[f0 : f1 + 1, 1]
            # Quadratic fit y = c2*t^2 + c1*t + c0 -> g_px = 2 * c2
            coef = np.polyfit(tt, yy, 2)
            g_cand = float(2.0 * coef[0])
            g_nom = float(w["g"][1])
            if 0.85 * g_nom <= g_cand <= 1.15 * g_nom:
                g_ests.append(g_cand)

    # Update gravity & calibrated scale from parabola if observed cleanly
    scale_cal = float(w["g"][1]) * 3600.0 / G_SI
    if g_ests:
        g_cal = float(np.median(g_ests))
        w["g"] = [0.0, g_cal]
        scale_cal = g_cal * 3600.0 / G_SI
        # Rescale ball radius r_px consistently with calibrated scale!
        r_ratio = g_cal / float(world_init["g"][1])
        w["r"] = float(world_init["r"]) * r_ratio

    # Refine Plank 0 departure edge to observed departure projection (cures 4-17.5 px plankAt length error!)
    edge_shift_px = 0.0
    if dep_s_ests and roll_dir_sign is not None:
        s_dep_med = float(np.median(dep_s_ests))
        if roll_dir_sign > 0.0:
            # Departed past `b` (s = long)
            delta = float(np.clip(s_dep_med - q0["long"], -22.0, 22.0))
            if abs(delta) > 0.5:
                new_b = a0 + (q0["long"] + delta) * t0
                q0["b"] = [float(new_b[0]), float(new_b[1])]
                q0["long"] = float(q0["long"] + delta)
                q0["end"] = {"lo": 0.0, "hi": q0["long"]}
                edge_shift_px = delta
        else:
            # Departed past `a` (s = 0)
            delta = float(np.clip(s_dep_med, -22.0, 22.0))
            if abs(delta) > 0.5:
                new_a = a0 + delta * t0
                q0["a"] = [float(new_a[0]), float(new_a[1])]
                q0["long"] = float(q0["long"] - delta)
                q0["end"] = {"lo": 0.0, "hi": q0["long"]}
                edge_shift_px = delta

    return w, scale_cal, {"n_parabolas": len(g_ests), "edge_shift_px": round(edge_shift_px, 2), "scale_cal": round(scale_cal, 2)}


def project_start_torch(w_cur: dict, start_px):
    """Differentiably project observed `start_px` onto perturbed Plank 0 so moving `d_lo[0]`/`d_h[0]`
    NEVER drags the ball's starting position!
    """
    q0 = w_cur["surfaces"][0]
    p_s = torch.tensor([start_px[0] - 0.5, start_px[1] - 0.5], dtype=q0["a"].dtype)
    rel = p_s - q0["a"]
    s_proj = torch.clamp(rel[0] * q0["t"][0] + rel[1] * q0["t"][1], min=torch.tensor(0.0, dtype=q0["a"].dtype), max=q0["long"])
    return {"on": 0, "s": s_proj, "v": 0.0}


def coopt_stage_b_parabola(
    world_cal: dict,
    demo_starts_px: list,
    demo_uvs: list,
    demo_vis: list,
    scale_cal: float,
    mode: str,
    oracle_law: str = None,
    n_steps: int = 55,
):
    """Differentiable joint visual-geometry + contact-law co-optimization on parabola-calibrated world."""
    t0 = time.perf_counter()
    K = len(world_cal["surfaces"])
    fps = 60.0
    t_frames = [t * fps for t in T_GRID]
    uv_tgts = [torch.tensor(u, dtype=torch.float64) for u in demo_uvs]
    vis_masks = [torch.tensor(v, dtype=torch.bool) for v in demo_vis]
    v_to_si = fps / scale_cal
    si_to_v = scale_cal / fps
    turn_f = float(world_cal["turn"])

    def build_cb(w_cur, alpha_vn, beta_slip, m1_per_surf=None):
        if mode == "m0":
            return None
        if mode == "m1_global":
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip:
                    return zero, zero, zero
                v_abs = torch.abs(vn_t) * v_to_si
                de_eff = torch.clamp(torch.clamp(alpha_vn, -0.65, 0.65) * torch.clamp(v_abs, max=2.5), -0.55, 0.55)
                return de_eff * v_abs * si_to_v, torch.clamp(beta_slip, -0.45, 0.45) * vt_t, zero
            return cb
        if mode == "m1_per_surf":
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip or surf_i >= K:
                    return zero, zero, zero
                v_abs = torch.abs(vn_t) * v_to_si
                a_k = torch.clamp(m1_per_surf[surf_i, 0], -0.65, 0.65)
                b_k = torch.clamp(m1_per_surf[surf_i, 1], -0.45, 0.45)
                de_eff = torch.clamp(a_k * torch.clamp(v_abs, max=2.5), -0.55, 0.55)
                return de_eff * v_abs * si_to_v, b_k * vt_t, zero
            return cb
        # oracle
        def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
            zero = vn_t * 0.0
            if is_tip or surf_i >= K or oracle_law == "L0_constant":
                return zero, zero, zero
            q_e = w_cur["surfaces"][surf_i]["e"]
            q_drag = float(w_cur["surfaces"][surf_i]["drag"].detach())
            grip_t = w_cur["grip"]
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
            most_J_t = grip_t * (1.0 + e_eff) * v_abs
            J_t = torch.clamp(slip_sc * slip * turn_f / (1.0 + turn_f), -most_J_t, most_J_t)
            after_t = vt_si - J_t; spin0_t = sp_si + J_t / turn_f
            held_t = torch.minimum(torch.abs(after_t), q_drag * (1.0 + e_eff) * v_abs / (1.0 + turn_f)) * torch.sign(after_t + 1e-12)
            most_J_b = grip_t * (1.0 + q_e) * v_abs
            J_b = torch.clamp(slip * turn_f / (1.0 + turn_f), -most_J_b, most_J_b)
            after_b = vt_si - J_b; spin0_b = sp_si + J_b / turn_f
            held_b = torch.minimum(torch.abs(after_b), q_drag * (1.0 + q_e) * v_abs / (1.0 + turn_f)) * torch.sign(after_b + 1e-12)
            return d_up, ((after_t - held_t + sk) - (after_b - held_b)) * si_to_v, ((spin0_t - held_t) - (spin0_b - held_b)) * si_to_v
        return cb

    # Fast zero-grad multi-start screening over initial restitution (and sign for M1)
    init_cands = [(-0.20, 0.0), (0.0, 0.0), (+0.20, 0.0)]
    if mode in ("m1_global", "m1_per_surf"):
        init_cands.extend([(0.05, -0.35), (-0.15, +0.30)])
    best_init = (0.0, 0.0)
    best_init_l = float("inf")
    with torch.no_grad():
        for de0, a0 in init_cands:
            w0 = build_perturbed_world(world_cal, surf_deltas={"d_e": torch.full((K,), de0, dtype=torch.float64)})
            a_t = torch.tensor(a0, dtype=torch.float64)
            b_t = torch.tensor(0.0, dtype=torch.float64)
            mp_t = torch.tensor([[a0, 0.0]] * K, dtype=torch.float64)
            cb0 = build_cb(w0, a_t, b_t, mp_t)
            tot = 0.0
            for sp, ut, vm in zip(demo_starts_px, uv_tgts, vis_masks):
                up, _ = run_course_torch(w0, project_start_torch(w0, sp), t_frames, collision_fn=cb0)
                diff = (up[vm] - ut[vm]) / scale_cal * 1000.0
                tot += float(torch.mean(torch.sqrt((diff * diff).sum(dim=1) + 4.0) - 2.0))
            if tot < best_init_l:
                best_init_l, best_init = tot, (de0, a0)

    d_h = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_w = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_lo = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_hi = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_e = torch.full((K,), best_init[0], dtype=torch.float64, requires_grad=True)
    d_log_drag = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_grip = torch.zeros((), dtype=torch.float64, requires_grad=True)
    d_log_g = torch.zeros((), dtype=torch.float64, requires_grad=True)

    pg = [
        {"params": [d_h], "lr": 0.16},
        {"params": [d_w], "lr": 0.0018},
        {"params": [d_lo, d_hi], "lr": 0.40},
        {"params": [d_e], "lr": 0.04},
        {"params": [d_log_drag], "lr": 0.05},
        {"params": [d_grip], "lr": 0.03},
        {"params": [d_log_g], "lr": 0.0015},
    ]
    params = [d_h, d_w, d_lo, d_hi, d_e, d_log_drag, d_grip, d_log_g]
    alpha_vn = torch.tensor(best_init[1], dtype=torch.float64, requires_grad=(mode == "m1_global"))
    beta_slip = torch.tensor(0.0, dtype=torch.float64, requires_grad=(mode == "m1_global"))
    m1_ps = torch.tensor([[best_init[1], 0.0]] * K, dtype=torch.float64, requires_grad=(mode == "m1_per_surf"))
    if mode == "m1_global":
        pg.append({"params": [alpha_vn, beta_slip], "lr": 0.04})
        params.extend([alpha_vn, beta_slip])
    elif mode == "m1_per_surf":
        pg.append({"params": [m1_ps], "lr": 0.04})
        params.append(m1_ps)

    opt = torch.optim.Adam(pg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.15)
    best_loss = float("inf")
    best_state = None

    for step in range(n_steps):
        opt.zero_grad()
        sd = {
            "d_h": torch.clamp(d_h, -5.0, 5.0),
            "d_w": torch.clamp(d_w, -0.04, 0.04),
            "d_lo": torch.clamp(d_lo, -20.0, 20.0),
            "d_hi": torch.clamp(d_hi, -20.0, 20.0),
            "d_e": torch.clamp(d_e, -0.46, 0.46),
            "d_log_drag": torch.clamp(d_log_drag, -1.8, 1.8),
        }
        gd = {"d_log_g": torch.clamp(d_log_g, -0.03, 0.03), "d_grip": torch.clamp(d_grip, -0.35, 0.45)}
        w_cur = build_perturbed_world(world_cal, surf_deltas=sd, global_deltas=gd)
        cb = build_cb(w_cur, alpha_vn, beta_slip, m1_ps)

        loss = torch.tensor(0.0, dtype=torch.float64)
        for sp, ut, vm in zip(demo_starts_px, uv_tgts, vis_masks):
            bd = project_start_torch(w_cur, sp)
            uv_p, _ = run_course_torch(w_cur, bd, t_frames, collision_fn=cb)
            diff = (uv_p[vm] - ut[vm]) / scale_cal * 1000.0
            loss = loss + torch.mean(torch.sqrt((diff * diff).sum(dim=1) + 4.0) - 2.0)

        reg = (
            0.15 * (sd["d_h"] ** 2).sum()
            + 80.0 * (sd["d_w"] ** 2).sum()
            + 0.015 * ((sd["d_lo"] ** 2).sum() + (sd["d_hi"] ** 2).sum())
            + 0.30 * (sd["d_log_drag"] ** 2).sum()
            + 1.0 * (gd["d_grip"] ** 2)
            + 40.0 * (gd["d_log_g"] ** 2)
        )
        if mode == "m1_global":
            reg = reg + 1.0 * (alpha_vn ** 2 + beta_slip ** 2)
        elif mode == "m1_per_surf":
            reg = reg + 1.2 * (m1_ps ** 2).sum()
        tot = loss / len(demo_starts_px) + reg
        lv = float(tot.detach())
        if math.isfinite(lv) and lv < best_loss:
            best_loss = lv
            best_state = {
                "sd": {k: v.detach().clone() for k, v in sd.items()},
                "gd": {k: v.detach().clone() for k, v in gd.items()},
                "alpha": float(alpha_vn.detach()),
                "beta": float(beta_slip.detach()),
                "m1_ps": m1_ps.detach().clone(),
            }
        if math.isfinite(lv):
            tot.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

    return best_state, (time.perf_counter() - t0) * 1000.0


def eval_parabola_query(world_q_cal: dict, start_px, st: dict, scale_cal: float, mode: str, oracle_law: str = None):
    fps = 60.0
    t_frames = [t * fps for t in T_GRID]
    with torch.no_grad():
        w_cur = build_perturbed_world(world_q_cal, surf_deltas=st["sd"], global_deltas=st["gd"])
        bd = project_start_torch(w_cur, start_px)
        K = len(world_q_cal["surfaces"])
        v_to_si = fps / scale_cal
        si_to_v = scale_cal / fps
        if mode == "m0":
            cb = None
        elif mode == "m1_global":
            a_v, b_s = st["alpha"], st["beta"]
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip:
                    return zero, zero, zero
                v_abs = abs(float(vn_t)) * v_to_si
                de_eff = max(-0.55, min(0.55, max(-0.65, min(0.65, a_v)) * min(v_abs, 2.5)))
                return torch.tensor(de_eff * v_abs * si_to_v, dtype=vn_t.dtype), torch.tensor(max(-0.45, min(0.45, b_s)) * float(vt_t), dtype=vn_t.dtype), zero
        elif mode == "m1_per_surf":
            mp = st["m1_ps"]
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip or surf_i >= K:
                    return zero, zero, zero
                v_abs = abs(float(vn_t)) * v_to_si
                a_k = max(-0.65, min(0.65, float(mp[surf_i, 0])))
                b_k = max(-0.45, min(0.45, float(mp[surf_i, 1])))
                de_eff = max(-0.55, min(0.55, a_k * min(v_abs, 2.5)))
                return torch.tensor(de_eff * v_abs * si_to_v, dtype=vn_t.dtype), torch.tensor(b_k * float(vt_t), dtype=vn_t.dtype), zero
        else:
            turn_f = float(world_q_cal["turn"])
            grip_f = float(w_cur["grip"])
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip or surf_i >= K or oracle_law == "L0_constant":
                    return zero, zero, zero
                q_e = float(w_cur["surfaces"][surf_i]["e"])
                q_drag = float(w_cur["surfaces"][surf_i]["drag"])
                vn_si = float(vn_t) * v_to_si
                vt_si = float(vt_t) * v_to_si
                sp_si = float(spun_t) * v_to_si
                vn_t_, vt_t_, sp_t_ = contact_law_si(oracle_law, q_e, grip_f, q_drag, vn_si, vt_si, sp_si, turn_f, 1.0)
                vn_b_, vt_b_, sp_b_ = contact_law_si("L0_constant", q_e, grip_f, q_drag, vn_si, vt_si, sp_si, turn_f, 1.0)
                return (
                    torch.tensor((vn_t_ - vn_b_) * si_to_v, dtype=vn_t.dtype),
                    torch.tensor((vt_t_ - vt_b_) * si_to_v, dtype=vn_t.dtype),
                    torch.tensor((sp_t_ - sp_b_) * si_to_v, dtype=vn_t.dtype),
                )
        uv_p, _ = run_course_torch(w_cur, bd, t_frames, collision_fn=cb)
    return uv_p.cpu().numpy()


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

    tmp_dir = tempfile.mkdtemp(prefix="neon_p12_para_")
    js_path = os.path.join(HERE, "_tmp_p12_para.mjs")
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
        scale_errs_before, scale_errs_after = [], []
        timings = {"m0": [], "m1_global": [], "m1_per_surf": [], "oracle": []}

        for grp, law, seed in specs:
            key = f"{grp}|{law}|{seed}"
            m = meta[key]
            w_init, _, _ = build_visual_world_from_plankat(vis_out[key], m["c"], m["scale_est"], m["planks"], m["see"])
            rn = np.random.default_rng(seed * 41 + 7)
            u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
            u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
            d_starts = [[float(u1n[0, 0]), float(u1n[0, 1])], [float(u2n[0, 0]), float(u2n[0, 1])]]

            # Phase 1: Law-invariant pre-bounce parabola & Plank-0 departure edge calibration!
            w_cal, scale_cal, cal_info = calibrate_prebounce_parabola_and_edge(w_init, [u1n, u2n], [m["vis1"], m["vis2"]])
            scale_errs_before.append(abs(m["scale_est"] - m["sc"]) / m["sc"] * 100.0)
            scale_errs_after.append(abs(scale_cal - m["sc"]) / m["sc"] * 100.0)

            # Phase 2: Differentiable joint co-opt across M0, M1_global, M1_per_surf, Oracle (matched budget!)
            st_m0, ms0 = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "m0")
            st_m1g, ms1g = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "m1_global")
            st_m1s, ms1s = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "m1_per_surf")
            st_or, msor = coopt_stage_b_parabola(w_cal, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], scale_cal, "oracle", oracle_law=law)
            timings["m0"].append(ms0); timings["m1_global"].append(ms1g); timings["m1_per_surf"].append(ms1s); timings["oracle"].append(msor)

            for qi, q in enumerate(m["queries"]):
                wq = apply_query_plank_move(w_cal, q["plank_idx"], q["old_ends"], q["new_ends"]) if q["kind"] == "moved" else w_cal
                res_q = {"group": grp, "law": law, "seed": seed, "qid": qi}
                for mname, st, mkey, olaw in [
                    ("M0_parabola_coopt", st_m0, "m0", None),
                    ("M1_global_parabola_coopt", st_m1g, "m1_global", None),
                    ("M1_per_surf_parabola_coopt", st_m1s, "m1_per_surf", None),
                    ("Oracle_parabola_coopt", st_or, "oracle", law),
                ]:
                    uv_p = eval_parabola_query(wq, q["start_px"], st, scale_cal, mkey, oracle_law=olaw)
                    ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], m["sc"])
                    res_q[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
                rows.append(res_q)

        methods = ("M0_parabola_coopt", "M1_global_parabola_coopt", "M1_per_surf_parabola_coopt", "Oracle_parabola_coopt")
        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "scale_error_pct_median_before": round(float(np.median(scale_errs_before)), 3),
            "scale_error_pct_median_after_parabola": round(float(np.median(scale_errs_after)), 3),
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
            best_m1 = max(("M1_global_parabola_coopt", "M1_per_surf_parabola_coopt"), key=lambda x: m_stats[x]["pass30"])
            y_or = np.array([r["Oracle_parabola_coopt"]["pass30"] for r in gr], float)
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
        out_path = os.path.join(OUT_DIR, "pass12_parabola_stage_b_solver.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
