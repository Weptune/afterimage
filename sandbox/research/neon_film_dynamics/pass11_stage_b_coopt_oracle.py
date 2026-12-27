"""Pass 11 Follow-Up A (Training-Free Stage-B Breakthrough Test):
Joint Differentiable Geometry + Nuisance + Contact-Law Co-Optimization (`pass11_stage_b_coopt_oracle.py`).

Motivation (directly from `pass11_per_scene_headroom.py` + `pass11_stage_b_joint_diagnostic.py`):
  - In Stage A (exact geometry), `Oracle_same_backend` achieved 90.0% (L0/L1/L5) and 95.8% (L2),
    clearing the >= +10 pp headroom rule (+23.33 pp core, +66.67 pp unseen nonlinear L2).
  - In Stage B (fitted geometry from shipping Newtonian `learnFilm()`), bolting ANY contact law
    onto frozen `learnFilm()` collapsed `Oracle` to 27.8% (L0/L1/L5) and 0.0% (L2) because
    Newtonian `learnFilm()` cannibalized `drag` (2.92x on L1), `g_tilt` (1.67 deg on L5, 1.54 deg
    on L2), `bite` (0.18), AND plank endpoints/angles `(h, w)` to explain non-Newtonian Demo 1!

This training-free experiment tests the exact remedy using PyTorch autograd through
`torch_course_sim.py` (ZERO neural weights, ZERO ground-truth geometry!):
  Starting from visually-detected noisy plank geometry (`plankAt()` on the static background image
  with ±2.5 px user click noise + noisy 2D tracked Demo 1 & Demo 2 — NEVER distorted by Newtonian
  `learnFilm()`!), co-optimize `(d_h, d_w, d_e, d_log_drag, d_tilt)` via PyTorch Adam directly on
  noisy Demo 1 + Demo 2 for:
    1. `M0_coopt_2demo`    : Newtonian constant-e physics + co-optimized geometry/nuisances
    2. `M1_coopt_2demo`    : Conventional sign-flexible speed+slip `M1` + co-optimized geometry/nuisances
    3. `Oracle_coopt_2demo`: True scene contact law + co-optimized geometry/nuisances (same backend!)

If `Oracle_coopt_2demo` recovers Stage-B health (>= 75-85%) and maintains >= +10 pp headroom over
`M1_coopt_2demo`, it proves BOTH why frozen-`learnFilm()` contact callbacks failed AND the exact
joint-differentiable Stage-B architecture required before training any neural context encoder `M3`!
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
    make_moved_planks,
    make_oracle_collision_fn,
    make_parametric_m1_callback,
    make_si_planks,
    rollout_torch,
    score_uv_mm,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from sim_courses import H_HALF, T_GRID, W_HALF, course_id, layout_fingerprint, render_empty_bg
from torch_course_sim import build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")

# Extract pure visual plank segments from the static background image using shipping `plankAt` ONLY
# (ZERO Newtonian trajectory fitting -> zero non-Newtonian distortion of planks!)
JS_VISUAL_PLANKS = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { plankAt } from '../../src/film-course.js'

const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const W = 640, H = 400
const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg_file}`))
  const rPx = obs.r_px
  const at = p => [p[0] - 0.5, p[1] - 0.5]
  const detected = obs.plank_clicks.map(clk => {
    const p = plankAt(bg, W, H, rPx, at(clk))
    return p ? { a: p.a, b: p.b, table: Boolean(p.table) } : null
  })
  const floor = plankAt(bg, W, H, rPx, at(obs.table_click))
  out.push({ key: it.key, planks: detected, floor: floor ? { a: floor.a, b: floor.b } : null })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
"""


def build_visual_world_from_plankat(vis_rec: dict, c: dict, scale_est_px: float, true_planks_fallback: list, see):
    """Build an initial pixel-space world_dict strictly from visually detected `plankAt()` top edges
    shifted by +r_px * n (ball centerline!), initialized with generic prior e=0.50, drag=0.02, grip=0.55.
    Falls back to noisy-endpoint click (+-2px) ONLY if plankAt missed a plank (counted honestly!).
    """
    fps = 60.0
    r_px = (c["size"] / 2.0) * scale_est_px
    g_px = G_SI * scale_est_px / (fps * fps)
    surfs = []
    n_visual_ok = 0
    n_total_nonfloor = len(vis_rec["planks"])
    for k, vp in enumerate(vis_rec["planks"]):
        if vp is not None:
            pa_top = np.array(vp["a"], dtype=np.float64)
            pb_top = np.array(vp["b"], dtype=np.float64)
            n_visual_ok += 1
        else:
            # Noisy user 2-endpoint fallback (sigma=2.0 px) if single-click plankAt missed
            rr = np.random.default_rng(c["seed"] * 97 + k)
            pa_top = see((*true_planks_fallback[k]["a"], 0.0))[0][:2] / 2.0 - 0.5 + rr.normal(0, 1.5, 2)
            pb_top = see((*true_planks_fallback[k]["b"], 0.0))[0][:2] / 2.0 - 0.5 + rr.normal(0, 1.5, 2)
        dx, dy = float(pb_top[0] - pa_top[0]), float(pb_top[1] - pa_top[1])
        L_px = max(10.0, math.hypot(dx, dy))
        tx, ty = dx / L_px, dy / L_px
        nx, ny = -ty, tx
        if ny > 0.0:
            nx, ny = -nx, -ny
        # Shift visually detected top edge by +r_px * n to ball centerline!
        pa_c = [float(pa_top[0] + nx * r_px), float(pa_top[1] + ny * r_px)]
        pb_c = [float(pb_top[0] + nx * r_px), float(pb_top[1] + ny * r_px)]
        surfs.append({
            "a": pa_c, "b": pb_c, "t": [tx, ty], "n": [nx, ny], "long": L_px,
            "e": 0.50, "drag": 0.02, "grip": 0.55,
            "end": {"lo": 0.0, "hi": L_px}, "next": None, "prev": None,
        })
    # Floor surface from visual table click (or fallback)
    fp = vis_rec["floor"]
    if fp is not None:
        fy = 0.5 * (float(fp["a"][1]) + float(fp["b"][1])) - r_px
    else:
        fy = float(see((0.0, c["floor"], 0.0))[0][1] / 2.0 - 0.5 - r_px)
    surfs.append({
        "a": [-1000.0, fy], "b": [2000.0, fy], "t": [1.0, 0.0], "n": [0.0, -1.0], "long": 3000.0,
        "e": 0.50, "drag": 0.02, "grip": 0.55,
        "end": {"lo": 0.0, "hi": 3000.0}, "next": None, "prev": None,
    })
    world_dict = {
        "r": r_px, "g": [0.0, g_px], "turn": float(c["inertia"]),
        "bite": 1.0, "grip": 0.55, "loss": 1.0, "surfaces": surfs,
    }
    return world_dict, n_visual_ok, n_total_nonfloor


def project_start_begin(world_dict: dict, start_px):
    q = world_dict["surfaces"][0]
    sx = start_px[0] - 0.5 - q["a"][0]
    sy = start_px[1] - 0.5 - q["a"][1]
    s_proj = sx * q["t"][0] + sy * q["t"][1]
    return {"on": 0, "s": float(max(0.0, min(q["long"], s_proj))), "v": 0.0}


def apply_query_plank_move(world_dict: dict, k: int, old_ends_px, new_ends_px):
    w = copy.deepcopy(world_dict)
    q = w["surfaces"][k]
    o = [0.5 * (old_ends_px[0][0] + old_ends_px[1][0]), 0.5 * (old_ends_px[0][1] + old_ends_px[1][1])]
    m = [0.5 * (new_ends_px[0][0] + new_ends_px[1][0]), 0.5 * (new_ends_px[0][1] + new_ends_px[1][1])]
    dw = math.atan2(new_ends_px[1][1] - new_ends_px[0][1], new_ends_px[1][0] - new_ends_px[0][0]) - math.atan2(old_ends_px[1][1] - old_ends_px[0][1], old_ends_px[1][0] - old_ends_px[0][0])
    cd, sd = math.cos(dw), math.sin(dw)
    def go(p):
        x = p[0] + 0.5 - o[0]
        y = p[1] + 0.5 - o[1]
        return [m[0] + x * cd - y * sd - 0.5, m[1] + x * sd + y * cd - 0.5]
    na, nb = go(q["a"]), go(q["b"])
    dx, dy = nb[0] - na[0], nb[1] - na[1]
    L = math.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    if ny > 0.0:
        nx, ny = -nx, -ny
    q["a"], q["b"], q["t"], q["n"], q["long"] = na, nb, [tx, ty], [nx, ny], L
    q["end"] = {"lo": 0.0, "hi": L}
    return w


def coopt_differentiable_stage_b(
    world_init: dict,
    demo_starts_px: list,
    demo_uvs: list,
    demo_vis: list,
    scale_px: float,
    mode: str,
    oracle_law: str = None,
    n_steps: int = 32,
):
    """Differentiable PyTorch co-optimization of visual geometry refinement (d_h, d_w, d_e, d_log_drag)
    TOGETHER WITH contact-law parameters (none for M0, sign-flexible (alpha_vn, beta_slip) for M1,
    or exact true law callback for Oracle) on noisy Demo 1 + Demo 2!
    """
    t0 = time.perf_counter()
    K = len(world_init["surfaces"])
    fps = 60.0
    t_frames = [t * fps for t in T_GRID]

    # Small geometry refinement around visual plankAt detections + endpoints (d_lo, d_hi) + per-surface e & drag!
    d_h = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_w = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_lo = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_hi = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_e = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_log_drag = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    d_log_g = torch.zeros((), dtype=torch.float64, requires_grad=True)

    param_groups = [
        {"params": [d_h], "lr": 0.15},         # px
        {"params": [d_w], "lr": 0.002},        # rad (~0.11 deg/step, NOT 2.3 deg!)
        {"params": [d_lo, d_hi], "lr": 0.30},  # px endpoint trim
        {"params": [d_e], "lr": 0.035},        # restitution
        {"params": [d_log_drag], "lr": 0.04},  # log drag
        {"params": [d_log_g], "lr": 0.002},    # scale/gravity fine-tune
    ]
    params = [d_h, d_w, d_lo, d_hi, d_e, d_log_drag, d_log_g]
    alpha_vn = None
    beta_slip = None
    if mode == "m1_coopt":
        alpha_vn = torch.zeros((), dtype=torch.float64, requires_grad=True)
        beta_slip = torch.zeros((), dtype=torch.float64, requires_grad=True)
        param_groups.append({"params": [alpha_vn, beta_slip], "lr": 0.035})
        params.extend([alpha_vn, beta_slip])

    opt = torch.optim.Adam(param_groups)
    begins = [project_start_begin(world_init, sp) for sp in demo_starts_px]
    uv_tgts = [torch.tensor(u, dtype=torch.float64) for u in demo_uvs]
    vis_masks = [torch.tensor(v, dtype=torch.bool) for v in demo_vis]
    v_to_si = fps / scale_px
    si_to_v = scale_px / fps

    def make_cb(w_cur):
        if mode == "m0_coopt":
            return None
        if mode == "m1_coopt":
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip:
                    return zero, zero, zero
                v_abs = torch.abs(vn_t) * v_to_si
                de_eff = torch.clamp(torch.clamp(alpha_vn, -0.60, 0.60) * torch.clamp(v_abs, max=2.5), -0.55, 0.55)
                d_up = de_eff * v_abs * si_to_v
                d_al = torch.clamp(beta_slip, -0.45, 0.45) * vt_t
                return d_up, d_al, zero
            return cb
        if mode == "oracle_coopt":
            # Differentiable-friendly oracle callback using current surface e_k as base_e!
            turn_f = float(world_init["turn"])
            grip_f = float(world_init["grip"])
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
                    slip_sc = 0.55
                    sk = -0.10 * vt_si
                elif oracle_law == "L5_hardening":
                    e_eff = torch.clamp(0.28 * q_e + 0.32 * torch.clamp(v_abs, max=2.2), 0.06, 0.95)
                    slip_sc = 1.45
                    sk = 0.16 * vt_si
                elif oracle_law == "L2_threshold_spin":
                    sig = torch.sigmoid(12.0 * (v_abs - 1.05))
                    e_eff = torch.clamp((0.14 + 0.78 * sig) * torch.clamp(q_e + 0.15, min=0.55), 0.05, 0.95)
                    slip_sc = 0.70 + 0.90 * sig
                    sk = 0.28 * torch.tanh(sp_si / 0.8) * (0.4 + 0.6 * sig)
                else:
                    return zero, zero, zero
                # Outgoing normal delta relative to torch_course_sim's internal -q_e * vn
                d_up = (e_eff - q_e) * v_abs * si_to_v
                # Outgoing tangential & spin delta relative to Newtonian bite=1.0
                slip = vt_si - sp_si
                most_J_t = grip_f * (1.0 + e_eff) * v_abs
                J_t = torch.clamp(slip_sc * slip * turn_f / (1.0 + turn_f), -most_J_t, most_J_t)
                after_t = vt_si - J_t
                spin0_t = sp_si + J_t / turn_f
                held_t = torch.minimum(torch.abs(after_t), q_drag * (1.0 + e_eff) * v_abs / (1.0 + turn_f)) * torch.sign(after_t + 1e-12)
                vt_out_t = after_t - held_t + sk
                sp_out_t = spin0_t - held_t

                most_J_b = grip_f * (1.0 + q_e) * v_abs
                J_b = torch.clamp(slip * turn_f / (1.0 + turn_f), -most_J_b, most_J_b)
                after_b = vt_si - J_b
                spin0_b = sp_si + J_b / turn_f
                held_b = torch.minimum(torch.abs(after_b), q_drag * (1.0 + q_e) * v_abs / (1.0 + turn_f)) * torch.sign(after_b + 1e-12)
                vt_out_b = after_b - held_b
                sp_out_b = spin0_b - held_b

                return d_up, (vt_out_t - vt_out_b) * si_to_v, (sp_out_t - sp_out_b) * si_to_v
            return cb
        raise ValueError(mode)

    best_loss = float("inf")
    best_state = None
    for step in range(n_steps):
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
        cb = make_cb(w_cur)
        loss = torch.tensor(0.0, dtype=torch.float64)
        for bd, u_tgt, vm in zip(begins, uv_tgts, vis_masks):
            uv_p, _ = run_course_torch(w_cur, bd, t_frames, collision_fn=cb)
            diff = (uv_p[vm] - u_tgt[vm]) / scale_px * 1000.0
            d2 = (diff * diff).sum(dim=1)
            # Smooth Huber loss in mm so occasional contact bifurcation doesn't explode grad
            loss = loss + torch.mean(torch.sqrt(d2 + 4.0) - 2.0)
        # Gentle physical priors keeping visual plank positions tight
        reg = (
            0.25 * (sd["d_h"] ** 2).sum()
            + 80.0 * (sd["d_w"] ** 2).sum()
            + 0.05 * ((sd["d_lo"] ** 2).sum() + (sd["d_hi"] ** 2).sum())
            + 0.5 * (sd["d_log_drag"] ** 2).sum()
            + 30.0 * (gd["d_log_g"] ** 2)
        )
        if mode == "m1_coopt":
            reg = reg + 1.0 * (alpha_vn ** 2 + beta_slip ** 2)
        tot = loss / len(begins) + reg
        lv = float(tot.detach())
        if math.isfinite(lv) and lv < best_loss:
            best_loss = lv
            best_state = {
                "sd": {k: v.detach().clone() for k, v in sd.items()},
                "gd": {k: v.detach().clone() for k, v in gd.items()},
                "alpha": float(alpha_vn.detach()) if alpha_vn is not None else 0.0,
                "beta": float(beta_slip.detach()) if beta_slip is not None else 0.0,
            }
        if math.isfinite(lv):
            tot.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_state, elapsed_ms


def eval_coopt_query(world_q_init: dict, begin_q: dict, best_state: dict, scale_px: float, mode: str, oracle_law: str = None):
    fps = 60.0
    t_frames = [t * fps for t in T_GRID]
    with torch.no_grad():
        w_cur = build_perturbed_world(world_q_init, surf_deltas=best_state["sd"], global_deltas=best_state["gd"])
        K = len(world_q_init["surfaces"])
        v_to_si = fps / scale_px
        si_to_v = scale_px / fps
        if mode == "m0_coopt":
            cb = None
        elif mode == "m1_coopt":
            a_v, b_s = best_state["alpha"], best_state["beta"]
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip:
                    return zero, zero, zero
                v_abs = abs(float(vn_t)) * v_to_si
                de_eff = max(-0.55, min(0.55, max(-0.60, min(0.60, a_v)) * min(v_abs, 2.5)))
                return torch.tensor(de_eff * v_abs * si_to_v, dtype=vn_t.dtype), torch.tensor(max(-0.45, min(0.45, b_s)) * float(vt_t), dtype=vn_t.dtype), zero
        else:
            # Exact same oracle callback evaluated on co-optimized world_q
            turn_f = float(world_q_init["turn"])
            grip_f = float(world_q_init["grip"])
            def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
                zero = vn_t * 0.0
                if is_tip or surf_i >= K or oracle_law == "L0_constant":
                    return zero, zero, zero
                q_e = float(w_cur["surfaces"][surf_i]["e"])
                q_drag = float(w_cur["surfaces"][surf_i]["drag"])
                vn_si = float(vn_t) * v_to_si
                vt_si = float(vt_t) * v_to_si
                sp_si = float(spun_t) * v_to_si
                from pass11_per_scene_headroom import contact_law_si
                vn_t_, vt_t_, sp_t_ = contact_law_si(oracle_law, q_e, grip_f, q_drag, vn_si, vt_si, sp_si, turn_f, 1.0)
                vn_b_, vt_b_, sp_b_ = contact_law_si("L0_constant", q_e, grip_f, q_drag, vn_si, vt_si, sp_si, turn_f, 1.0)
                return (
                    torch.tensor((vn_t_ - vn_b_) * si_to_v, dtype=vn_t.dtype),
                    torch.tensor((vt_t_ - vt_b_) * si_to_v, dtype=vn_t.dtype),
                    torch.tensor((sp_t_ - sp_b_) * si_to_v, dtype=vn_t.dtype),
                )
        uv_p, _ = run_course_torch(w_cur, begin_q, t_frames, collision_fn=cb)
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

    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_coopt_")
    js_path = os.path.join(HERE, "_tmp_p11_coopt.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_VISUAL_PLANKS)
        man = []
        meta = {}
        for idx, (grp, law, seed) in enumerate(specs):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            # Realistic noisy scale estimate (+-0.8% from ball radius observation, zero oracle!)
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
        vis_ok_tot = vis_n_tot = 0
        timings = {"m0_coopt": [], "m1_coopt": [], "oracle_coopt": []}

        for grp, law, seed in specs:
            key = f"{grp}|{law}|{seed}"
            m = meta[key]
            w_init, n_vok, n_vtot = build_visual_world_from_plankat(vis_out[key], m["c"], m["scale_est"], m["planks"], m["see"])
            vis_ok_tot += n_vok; vis_n_tot += n_vtot
            rn = np.random.default_rng(seed * 41 + 7)
            u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
            u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
            d_starts = [[float(u1n[0, 0]), float(u1n[0, 1])], [float(u2n[0, 0]), float(u2n[0, 1])]]

            st_m0, ms_m0 = coopt_differentiable_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m0_coopt", n_steps=45)
            st_m1, ms_m1 = coopt_differentiable_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "m1_coopt", n_steps=45)
            st_or, ms_or = coopt_differentiable_stage_b(w_init, d_starts, [u1n, u2n], [m["vis1"], m["vis2"]], m["scale_est"], "oracle_coopt", oracle_law=law, n_steps=45)
            timings["m0_coopt"].append(ms_m0); timings["m1_coopt"].append(ms_m1); timings["oracle_coopt"].append(ms_or)

            for qi, q in enumerate(m["queries"]):
                wq = apply_query_plank_move(w_init, q["plank_idx"], q["old_ends"], q["new_ends"]) if q["kind"] == "moved" else w_init
                bq = project_start_begin(wq, q["start_px"])
                res_q = {"group": grp, "law": law, "seed": seed, "qid": qi}
                for mname, st, olaw in [("M0_coopt_2demo", st_m0, None), ("M1_coopt_2demo", st_m1, None), ("Oracle_coopt_2demo", st_or, law)]:
                    uv_p = eval_coopt_query(wq, bq, st, m["scale_est"], mname.split("_")[0].lower() + "_coopt", oracle_law=olaw)
                    ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], m["sc"])
                    res_q[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
                rows.append(res_q)

        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "visual_plankAt_detected": f"{vis_ok_tot}/{vis_n_tot}",
            "median_coopt_time_ms": {k: round(float(np.median(v)), 1) for k, v in timings.items()},
            "groups": {},
        }
        for grp in ("core_matched", "unseen_nonlinear_law"):
            gr = [r for r in rows if r["group"] == grp]
            units = sorted({(r["seed"], r["law"]) for r in gr})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in gr])
            y_or = np.array([r["Oracle_coopt_2demo"]["pass30"] for r in gr], float)
            y_m1 = np.array([r["M1_coopt_2demo"]["pass30"] for r in gr], float)
            boot = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            out["groups"][grp] = {
                "n_queries": len(gr),
                "methods": {
                    mn: {
                        "pass30": round(float(np.mean([r[mn]["pass30"] for r in gr])), 4),
                        "n_pass": int(sum(r[mn]["pass30"] for r in gr)),
                        "median_peak_mm": round(float(np.median([r[mn]["peak_mm"] for r in gr])), 1),
                    }
                    for mn in ("M0_coopt_2demo", "M1_coopt_2demo", "Oracle_coopt_2demo")
                },
                "headroom_oracle_vs_m1_pp": round(100.0 * boot["diff"], 2),
                "ci95_pp": [round(100.0 * boot["ci95"][0], 2), round(100.0 * boot["ci95"][1], 2)],
                "clears_10pp_rule": bool(100.0 * boot["diff"] >= 10.0 and boot["ci95"][0] > 0.0),
                "by_law": {
                    lw: {
                        mn: round(float(np.mean([r[mn]["pass30"] for r in gr if r["law"] == lw])), 4)
                        for mn in ("M0_coopt_2demo", "M1_coopt_2demo", "Oracle_coopt_2demo")
                    }
                    for lw in sorted({r["law"] for r in gr})
                },
            }
        out_path = os.path.join(OUT_DIR, "pass11_stage_b_coopt_oracle.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
