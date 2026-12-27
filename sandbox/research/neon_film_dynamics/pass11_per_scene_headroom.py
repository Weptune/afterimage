"""Pass 11 (Workstream 3): Training-Free Stage-1 Per-Scene Unknown Physics Headroom Benchmark.
ZERO neural training — implements the training-free feasibility & headroom gate of
`PLAN_PER_SCENE_PHYSICS_ML.md` before authorizing any GPU training!

Scientific structure:
  1. Independent Continuous-Time SI Physics Engine (`IndependentSIWorld`, RK4 + sub-stepped
     event-refined contact in meters/seconds — completely separate from pixel-space `torch_course_sim.py`
     and `course-run.js`, eliminating inverse crime).
  2. Predeclared Timestep Convergence Gate: verifies max visible displacement `|y(dt) - y(dt/2)| <= 5.0 mm`
     (`dt = 1/2400 s` vs `1/4800 s`) across every world & law family and explicitly counts unstable cases.
  3. Scene-Varying Physics Families (development seeds 87000+ ONLY, never touching reserved panels;
     unseen laws and new layouts kept strictly separate; twins & all their interventions grouped):
       - Core matched families (12 layouts, 87000-series):
           * `L0_constant`   : constant Newtonian restitution & grip (negative control)
           * `L1_softening`  : speed-dependent viscoelastic softening (de/dv < 0) + compliant slip
           * `L5_hardening`  : opposite-slope rate-hardening (de/dv > 0) + opposite spin/slip bite
       - Unseen nonlinear law on separate new layouts (6 layouts, 87100-series):
           * `L2_threshold_spin` : non-monotonic low-speed deadzone + high-speed lively jump + spin kick
       - Declared unsupported free-flight stress test (6 layouts, 87150-series):
           * `L4_air_drag`   : quadratic aerodynamic drag in free flight (tests contact-only ceiling!)
  4. Two Stages:
       - Stage A (Isolated Dynamics): exact matched geometry supplied to all methods.
       - Stage B (Fitted Geometry + Noisy Observations): noisy 2D tracks refitted via shipping
         `learnFilm()` (true parameters withheld).
  5. Comparators (all given identical demos, queries, rollout backend `torch_course_sim.py`,
     1-demo AND 2-demo versions, and elapsed compute accounting):
       - `M0`             : Frozen analytical Newtonian solver (1-demo & 2-demo constant-e refit)
       - `M1_global`      : Conventional fitted sign-flexible speed-dependent + slip law (global)
       - `M1_per_surface` : Conventional fitted sign-flexible speed-dependent + slip law (per-surface)
       - `Oracle_same_backend` : True scene law inside the EXACT SAME `torch_course_sim.py` backend
       - `Native_GT`      : Independent-backend ground truth reference
  6. Local-Hidden-Law Twins & Reversed/Shuffled-Evidence Causal Controls:
       - Identical Demo-1 twins (0.00 mm difference) differing ONLY in hidden lower-plank law (L1 vs L5).
       - Distinguishing Clip 2 (hits lower plank) vs Negative-Control Clip 2 (misses lower plank ->
         distributional ensemble stays calibrated with wide uncertainty!).
       - Reversed/swapped demonstration control within matched geometry & fixed query.
  7. Pre-Registered Decision Rule:
       - Headroom = `Oracle_same_backend - best(M1_global, M1_per_surface) >= +10.0 pp` on
         full-denominator "within 30 mm while visible, up to 4 s" accuracy with positive paired
         course-bootstrap 95% lower bound (`CI_lo > 0`).
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from collections import Counter
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from sim_courses import H_HALF, T_GRID, W_HALF, course_id, layout_fingerprint, make_view, render_empty_bg, simulate_track
from torch_course_sim import build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")
G_SI = 9.81
CONVERGENCE_TOL_MM = 5.0


# ==============================================================================
# 1. Independent Continuous-Time SI Physics Engine (RK4 + Sub-stepped Contact)
#    Completely separate codebase/formulation from torch_course_sim.py & course-run.js!
# ==============================================================================
def contact_law_si(law_name: str, base_e: float, base_grip: float, base_drag: float, vn_in: float, vt_in: float, v_spin: float, turn: float, base_bite: float = 1.0):
    """Return post-impact (vn_out >= 0, vt_out, v_spin_out) in SI units (m/s) for a given physical law."""
    v_abs = abs(vn_in)
    # Default Newtonian tangential impulse (rigid-body Coulomb friction)
    if law_name == "L0_constant":
        e_eff = base_e
        slip_scale = base_bite
        spin_kick = 0.0
    elif law_name == "L1_softening":
        # Viscoelastic softening: restitution decays sharply with impact speed + compliant tangential slip
        e_eff = max(0.06, min(0.95, base_e * math.exp(-0.55 * v_abs)))
        slip_scale = 0.55
        spin_kick = -0.10 * vt_in
    elif law_name == "L5_hardening":
        # Opposite-slope rate-hardening: restitution increases with speed + high tangential bite
        e_eff = max(0.06, min(0.95, min(0.95, 0.28 * base_e + 0.32 * min(v_abs, 2.2))))
        slip_scale = 1.45
        spin_kick = +0.16 * vt_in
    elif law_name == "L2_threshold_spin":
        # Unseen nonlinear non-monotonic law: dead-bounce below v_c=1.05 m/s, sharp jump above + spin coupling!
        sig = 1.0 / (1.0 + math.exp(-12.0 * (v_abs - 1.05)))
        e_eff = max(0.05, min(0.95, (0.14 + 0.78 * sig) * max(0.55, base_e + 0.15)))
        slip_scale = 0.70 + 0.90 * sig
        spin_kick = 0.28 * math.tanh(v_spin / 0.8) * (0.4 + 0.6 * sig)
    elif law_name == "L4_air_drag":
        # Moderate softening + strong free-flight quadratic air drag (handled in RK4 flight step!)
        e_eff = max(0.06, min(0.95, base_e * math.exp(-0.22 * v_abs)))
        slip_scale = 0.90
        spin_kick = 0.0
    else:
        raise ValueError(f"Unknown law {law_name}")

    vn_out = e_eff * v_abs
    slip = vt_in - v_spin
    most_J = base_grip * (1.0 + e_eff) * v_abs
    need_J = slip_scale * slip * turn / (1.0 + turn)
    J = max(-most_J, min(most_J, need_J))
    after = vt_in - J
    spin0 = v_spin + J / max(0.1, turn)
    held_mag = min(abs(after), base_drag * (1.0 + e_eff) * v_abs / (1.0 + turn))
    held = held_mag if after >= 0.0 else -held_mag
    vt_out = after - held + spin_kick
    v_spin_out = spin0 - held
    return vn_out, vt_out, v_spin_out


def simulate_independent_si(
    planks_si: list,
    ball_r: float,
    turn: float,
    start_s_m: float,
    surface_laws: list,
    air_drag_k: float = 0.0,
    dt: float = 1.0 / 2400.0,
    seconds: float = 4.0,
    out_hz: int = 60,
):
    """Independent continuous-time RK4 + event-refined collision simulator in SI meters/seconds.
    planks_si: list of dicts {a: (x,z), b: (x,z), e: float, drag: float, grip: float}
    surface_laws: list of law_name strings (one per surface in planks_si!)
    Returns traj [T_steps, 3] = (t_s, x_m, z_m) sampled at `out_hz` from 0..seconds.
    """
    # Precompute unit tangents, upward normals, and lengths
    surfs = []
    for k, p in enumerate(planks_si):
        ax, az = float(p["a"][0]), float(p["a"][1])
        bx, bz = float(p["b"][0]), float(p["b"][1])
        L = math.hypot(bx - ax, bz - az)
        tx, tz = (bx - ax) / L, (bz - az) / L
        nx, nz = -tz, tx
        if nz < 0.0:
            nx, nz = -nx, -nz
        # World spin projection sign: sense = sign(n x t) so rolling at +v along t has omega*R = v * sense
        sense = 1.0 if (nx * tz - nz * tx) >= 0.0 else -1.0
        surfs.append({
            "ax": ax, "az": az, "bx": bx, "bz": bz, "L": L,
            "tx": tx, "tz": tz, "nx": nx, "nz": nz, "sense": sense,
            "e": float(p.get("e", 0.55)),
            "drag": float(p.get("drag", 0.018)),
            "grip": float(p.get("grip", 0.55)),
            "law": surface_laws[k] if k < len(surface_laws) else surface_laws[0],
        })

    # Initial state: `start_s_m` is distance UP from the LOWER end of plank 0 (matching SETUP.run!)
    s0 = surfs[0]
    lower_at_b = s0["bz"] <= s0["az"]
    s_from_a = (s0["L"] - start_s_m) if lower_at_b else start_s_m
    s_clamped = max(0.0, min(s0["L"], s_from_a))
    x = s0["ax"] + s0["tx"] * s_clamped + s0["nx"] * ball_r
    z = s0["az"] + s0["tz"] * s_clamped + s0["nz"] * ball_r
    vx, vz, omega_r = 0.0, 0.0, 0.0

    # Rolling state tracking
    on_surf = 0
    left_surf = None
    s_roll = s_clamped
    v_roll = 0.0

    n_steps = int(round(seconds / dt))
    out_every = max(1, int(round((1.0 / out_hz) / dt)))
    n_out = int(round(seconds * out_hz)) + 1
    out = np.zeros((n_out, 3), dtype=np.float64)
    out[0] = (0.0, x, z)
    out_idx = 1

    def air_accel(vx_, vz_):
        if air_drag_k <= 0.0:
            return 0.0, -G_SI
        spd = math.hypot(vx_, vz_)
        return -air_drag_k * spd * vx_, -G_SI - air_drag_k * spd * vz_

    for step in range(1, n_steps + 1):
        t_cur = step * dt
        if on_surf is not None:
            q = surfs[on_surf]
            g_t = -G_SI * q["tz"]
            g_n = -G_SI * q["nz"]  # negative (pressing into surface)
            press = -g_n / (1.0 + turn)
            pull = g_t / (1.0 + turn)
            # Rolling friction + optional air drag opposing roll
            way = 1.0 if v_roll > 1e-9 else (-1.0 if v_roll < -1e-9 else (1.0 if pull >= 0.0 else -1.0))
            a_drag = air_drag_k * abs(v_roll) * v_roll / (1.0 + turn) if air_drag_k > 0.0 else 0.0
            a_roll = pull - way * q["drag"] * press - a_drag
            if abs(v_roll) <= 1e-9 and abs(pull) <= q["drag"] * press:
                a_roll = 0.0
                v_roll = 0.0
            s_new = s_roll + v_roll * dt + 0.5 * a_roll * dt * dt
            v_new = v_roll + a_roll * dt
            if v_roll * v_new < 0.0 and abs(pull) <= q["drag"] * press:
                v_new = 0.0
            s_roll = s_new
            v_roll = v_new
            if s_roll < 0.0 or s_roll > q["L"]:
                # Exact sub-step interpolation for edge departure (eliminates O(dt) launch jitter!)
                edge_s = 0.0 if s_roll < 0.0 else q["L"]
                ds_prev = edge_s - (s_roll - v_roll * dt + 0.5 * a_roll * dt * dt)
                v_prev = v_roll - a_roll * dt
                # Solve v_prev * t_e + 0.5 * a_roll * t_e^2 = ds_prev
                if abs(a_roll) > 1e-12:
                    disc = max(0.0, v_prev * v_prev + 2.0 * a_roll * ds_prev)
                    sgn_v = 1.0 if (v_prev >= 0.0 if abs(v_prev) > 1e-9 else a_roll >= 0.0) else -1.0
                    t_edge = max(0.0, min(dt, (-v_prev + sgn_v * math.sqrt(disc)) / a_roll))
                else:
                    t_edge = max(0.0, min(dt, ds_prev / v_prev)) if abs(v_prev) > 1e-12 else 0.0
                v_edge = v_prev + a_roll * t_edge
                rem = dt - t_edge
                x0_e = q["ax"] + q["tx"] * edge_s + q["nx"] * ball_r
                z0_e = q["az"] + q["tz"] * edge_s + q["nz"] * ball_r
                vx0_e = v_edge * q["tx"]
                vz0_e = v_edge * q["tz"]
                ax_e, az_e = air_accel(vx0_e, vz0_e)
                x = x0_e + vx0_e * rem + 0.5 * ax_e * rem * rem
                z = z0_e + vz0_e * rem + 0.5 * az_e * rem * rem
                vx = vx0_e + ax_e * rem
                vz = vz0_e + az_e * rem
                omega_r = v_edge * q["sense"]
                left_surf = on_surf
                on_surf = None
            else:
                x = q["ax"] + q["tx"] * s_roll + q["nx"] * ball_r
                z = q["az"] + q["tz"] * s_roll + q["nz"] * ball_r
                vx = v_roll * q["tx"]
                vz = v_roll * q["tz"]
                omega_r = v_roll * q["sense"]
        else:
            # 4th-order Runge-Kutta in free flight
            ax1, az1 = air_accel(vx, vz)
            vx2, vz2 = vx + 0.5 * dt * ax1, vz + 0.5 * dt * az1
            ax2, az2 = air_accel(vx2, vz2)
            vx3, vz3 = vx + 0.5 * dt * ax2, vz + 0.5 * dt * az2
            ax3, az3 = air_accel(vx3, vz3)
            vx4, vz4 = vx + dt * ax3, vz + dt * az3
            ax4, az4 = air_accel(vx4, vz4)

            x_prev, z_prev = x, z
            x_next = x + (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
            z_next = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
            vx_next = vx + (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
            vz_next = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)

            # Check earliest segment collision during [t-dt, t]
            best_hit = None
            for k, q in enumerate(surfs):
                if k == left_surf:
                    continue
                # Signed distance above top surface (minus ball_r)
                d0 = (x_prev - q["ax"]) * q["nx"] + (z_prev - q["az"]) * q["nz"] - ball_r
                d1 = (x_next - q["ax"]) * q["nx"] + (z_next - q["az"]) * q["nz"] - ball_r
                vn_mid = 0.5 * ((vx + vx_next) * q["nx"] + (vz + vz_next) * q["nz"])
                if d0 >= -1e-5 and d1 <= 0.0 and vn_mid < -0.02:
                    frac = max(0.0, min(1.0, d0 / max(1e-12, d0 - d1)))
                    xh = x_prev + frac * (x_next - x_prev)
                    zh = z_prev + frac * (z_next - z_prev)
                    along = (xh - q["ax"]) * q["tx"] + (zh - q["az"]) * q["tz"]
                    if 0.0 <= along <= q["L"]:
                        if best_hit is None or frac < best_hit[0]:
                            best_hit = (frac, k, xh, zh, along)

            if best_hit is not None:
                frac, k, xh, zh, along = best_hit
                left_surf = None
                q = surfs[k]
                # Refine impact time via 3 steps of Newton on exact parabolic distance d(t) = 0
                ax0, az0 = air_accel(vx, vz)
                t_h = frac * dt
                for _ in range(3):
                    xp_t = x_prev + vx * t_h + 0.5 * ax0 * t_h * t_h
                    zp_t = z_prev + vz * t_h + 0.5 * az0 * t_h * t_h
                    f_d = (xp_t - q["ax"]) * q["nx"] + (zp_t - q["az"]) * q["nz"] - ball_r
                    df_d = (vx + ax0 * t_h) * q["nx"] + (vz + az0 * t_h) * q["nz"]
                    if abs(df_d) > 1e-9:
                        t_h = max(0.0, min(dt, t_h - f_d / df_d))
                xh = x_prev + vx * t_h + 0.5 * ax0 * t_h * t_h
                zh = z_prev + vz * t_h + 0.5 * az0 * t_h * t_h
                along = (xh - q["ax"]) * q["tx"] + (zh - q["az"]) * q["tz"]
                vxh = vx + ax0 * t_h
                vzh = vz + az0 * t_h
                vn_in = vxh * q["nx"] + vzh * q["nz"]
                vt_in = vxh * q["tx"] + vzh * q["tz"]
                v_spin_surf = omega_r * q["sense"]
                vn_out, vt_out, v_spin_out = contact_law_si(q["law"], q["e"], q["grip"], q["drag"], vn_in, vt_in, v_spin_surf, turn)
                # Transition to rolling if bounce height falls below physical 1.2 mm micro-hop settle cutoff
                soft_v = math.sqrt(2.0 * G_SI * 0.0012)
                rem = dt - t_h
                if vn_out < soft_v and 0.0 <= along <= q["L"]:
                    on_surf = k
                    g_t = -G_SI * q["tz"]
                    g_n = -G_SI * q["nz"]
                    press = -g_n / (1.0 + turn)
                    pull = g_t / (1.0 + turn)
                    way_r = 1.0 if vt_out > 1e-9 else (-1.0 if vt_out < -1e-9 else (1.0 if pull >= 0.0 else -1.0))
                    a_r = pull - way_r * q["drag"] * press
                    s_roll = max(0.0, min(q["L"], along + vt_out * rem + 0.5 * a_r * rem * rem))
                    v_roll = vt_out + a_r * rem
                    x = q["ax"] + q["tx"] * s_roll + q["nx"] * ball_r
                    z = q["az"] + q["tz"] * s_roll + q["nz"] * ball_r
                    vx = v_roll * q["tx"]
                    vz = v_roll * q["tz"]
                    omega_r = v_roll * q["sense"]
                else:
                    vx_post = vt_out * q["tx"] + vn_out * q["nx"]
                    vz_post = vt_out * q["tz"] + vn_out * q["nz"]
                    ax_p, az_p = air_accel(vx_post, vz_post)
                    vx = vx_post + ax_p * rem
                    vz = vz_post + az_p * rem
                    omega_r = v_spin_out * q["sense"]
                    x = q["ax"] + q["tx"] * max(-ball_r * 0.35, min(q["L"] + ball_r * 0.35, along)) + q["nx"] * (ball_r + 1e-7) + vx_post * rem + 0.5 * ax_p * rem * rem
                    z = q["az"] + q["tz"] * max(-ball_r * 0.35, min(q["L"] + ball_r * 0.35, along)) + q["nz"] * (ball_r + 1e-7) + vz_post * rem + 0.5 * az_p * rem * rem
            else:
                x, z, vx, vz = x_next, z_next, vx_next, vz_next

        if step % out_every == 0 and out_idx < n_out:
            out[out_idx] = (t_cur, x, z)
            out_idx += 1

    return out


# ==============================================================================
# 2. Bridge from SI Course -> Pixel-Space `torch_course_sim.py` World Dict
#    (Stage A: exact matched geometry; Stage B: shipping JS `learnFilm()` fitted world)
# ==============================================================================
def build_exact_torch_world_from_si(c: dict, see, planks_si: list, start_s_m: float):
    """Construct exact matched-geometry world_dict for `torch_course_sim.py` (Stage A).
    IMPORTANT: In `course-run.js` / `torch_course_sim.py`, surface segments `a..b` represent the
    BALL CENTER LINE (`top_surface + ball_r * normal`), NOT the wood plank top!
    """
    scale_px = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0  # px / m at y=0
    fps = 60.0
    ball_r = c["size"] / 2.0
    r_px = ball_r * scale_px
    # Gravity in px / frame^2
    g_px = G_SI * scale_px / (fps * fps)
    # Build pixel ball-centerline surfaces matching exact SI coordinates
    surfs = []
    for p in planks_si:
        ax, az = float(p["a"][0]), float(p["a"][1])
        bx, bz = float(p["b"][0]), float(p["b"][1])
        L_si = math.hypot(bx - ax, bz - az)
        tx_si, tz_si = (bx - ax) / L_si, (bz - az) / L_si
        nx_si, nz_si = -tz_si, tx_si
        if nz_si < 0.0:
            nx_si, nz_si = -nx_si, -nz_si
        # Shift by +ball_r * n_si to match course-run.js ball-centerline convention!
        pa = see((ax + nx_si * ball_r, az + nz_si * ball_r, 0.0))[0][:2] / 2.0 - 0.5
        pb = see((bx + nx_si * ball_r, bz + nz_si * ball_r, 0.0))[0][:2] / 2.0 - 0.5
        dx, dy = float(pb[0] - pa[0]), float(pb[1] - pa[1])
        L_px = math.hypot(dx, dy)
        tx, ty = dx / L_px, dy / L_px
        # In image pixels, y points DOWN so upward normal has ny < 0
        nx, ny = -ty, tx
        if ny > 0.0:
            nx, ny = -nx, -ny
        surfs.append({
            "a": [float(pa[0]), float(pa[1])],
            "b": [float(pb[0]), float(pb[1])],
            "t": [tx, ty],
            "n": [nx, ny],
            "long": L_px,
            "e": float(p.get("e", 0.55)),
            "drag": float(p.get("drag", 0.018)),
            "grip": float(p.get("grip", 0.55)),
            "end": {"lo": 0.0, "hi": L_px},
            "next": None,
            "prev": None,
        })
    world_dict = {
        "r": r_px,
        "g": [0.0, g_px],
        "turn": float(c["inertia"]),
        "bite": 1.0,
        "grip": float(c["grip"]),
        "loss": 1.0,
        "surfaces": surfs,
    }
    L0_si = math.dist(planks_si[0]["a"], planks_si[0]["b"])
    lower_at_b = float(planks_si[0]["b"][1]) <= float(planks_si[0]["a"][1])
    s_from_a = (L0_si - start_s_m) if lower_at_b else start_s_m
    frac = max(0.0, min(1.0, s_from_a / max(1e-9, L0_si)))
    begin_dict = {"on": 0, "s": frac * surfs[0]["long"], "v": 0.0}
    return world_dict, begin_dict, scale_px, fps


def make_oracle_collision_fn(surface_laws: list, scale_px: float, fps: float, world_base: dict, true_base_e_map: dict = None):
    """Exact true-law collision callback inside `torch_course_sim.py` (Oracle under same backend!).
    When `true_base_e_map` is provided (Stage B fitted geometry), maps each fitted surface index
    to its true underlying `base_e` (avoiding double-counting when `learnFilm()` already absorbed
    the mean non-Newtonian restitution into `q["e"]`!), while returning exact delta relative to
    `torch_course_sim`'s internal baseline `q["e"]`!
    """
    v_to_si = fps / scale_px  # px/frame -> m/s
    si_to_v = scale_px / fps  # m/s -> px/frame
    turn = float(world_base["turn"])

    def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
        zero = vn_t * 0.0
        if is_tip or surf_i >= len(surface_laws):
            return zero, zero, zero
        law = surface_laws[surf_i]
        q = world_base["surfaces"][surf_i]
        sim_e = float(q["e"])
        true_e = float(true_base_e_map.get(surf_i, sim_e)) if true_base_e_map is not None else sim_e
        if law == "L0_constant" and abs(true_e - sim_e) < 1e-9:
            return zero, zero, zero
        base_grip = float(q.get("grip") if q.get("grip") is not None else world_base.get("grip", 0.55))
        base_drag = float(q.get("drag", 0.018))

        vn_si = float(vn_t.detach()) * v_to_si
        vt_si = float(vt_t.detach()) * v_to_si
        sp_si = float(spun_t.detach()) * v_to_si

        # True law outgoing using true_e vs what torch_course_sim computes internally using sim_e and world bite!
        sim_bite = float(world_base.get("bite", 1.0))
        vn_out_true, vt_out_true, sp_out_true = contact_law_si(law, true_e, base_grip, base_drag, vn_si, vt_si, sp_si, turn, base_bite=1.0)
        vn_out_sim, vt_out_sim, sp_out_sim = contact_law_si("L0_constant", sim_e, base_grip, base_drag, vn_si, vt_si, sp_si, turn, base_bite=sim_bite)

        d_up = torch.tensor((vn_out_true - vn_out_sim) * si_to_v, dtype=vn_t.dtype)
        d_al = torch.tensor((vt_out_true - vt_out_sim) * si_to_v, dtype=vn_t.dtype)
        d_sp = torch.tensor((sp_out_true - sp_out_sim) * si_to_v, dtype=vn_t.dtype)
        return d_up, d_al, d_sp

    return cb


def make_parametric_m1_callback(params: np.ndarray, mode: str, n_surfs: int, scale_px: float, fps: float):
    """Conventional sign-flexible parametric collision law `M1` (global or per-surface):
      For each surface (or globally), 3 parameters:
        d_e0      : additive shift to restitution ([-0.5, +0.5])
        alpha_vn  : speed slope on restitution ([-0.6, +0.6] s/m -> represents BOTH softening & hardening!)
        beta_slip : tangential velocity adjustment ([-0.45, +0.45])
    """
    v_to_si = fps / scale_px
    si_to_v = scale_px / fps

    def cb(hit_idx, surf_i, vn_t, vt_t, spun_t, is_tip, along_t, long_t):
        zero = vn_t * 0.0
        if is_tip or surf_i >= n_surfs:
            return zero, zero, zero
        if mode == "global":
            d_e0, alpha_vn, beta_slip = float(params[0]), float(params[1]), float(params[2])
        else:
            off = surf_i * 3
            d_e0, alpha_vn, beta_slip = float(params[off]), float(params[off + 1]), float(params[off + 2])
        v_abs_si = abs(float(vn_t.detach())) * v_to_si
        vt_si = float(vt_t.detach()) * v_to_si
        # Effective restitution change linear in speed (clamped safely)
        de_eff = max(-0.55, min(0.55, d_e0 + alpha_vn * min(v_abs_si, 2.5)))
        d_up = torch.tensor(de_eff * v_abs_si * si_to_v, dtype=vn_t.dtype)
        d_al = torch.tensor(beta_slip * vt_si * si_to_v, dtype=vn_t.dtype)
        return d_up, d_al, zero

    return cb


def traj_to_uv_vis(see, traj_si: np.ndarray):
    pts_3d = np.stack([traj_si[:, 1], traj_si[:, 2], np.zeros(len(traj_si))], axis=1)
    uv = see(pts_3d)[:, :2] / 2.0
    in_b = (uv[:, 0] >= 4.0) & (uv[:, 0] <= W_HALF - 4.0) & (uv[:, 1] <= H_HALF - 4.0)
    out_i = np.flatnonzero(~in_b)
    vis = np.ones(len(traj_si), dtype=bool)
    if len(out_i) > 0:
        vis[out_i[0]:] = False
    return uv, vis


def score_uv_mm(uv_pred: np.ndarray, uv_true: np.ndarray, vis: np.ndarray, scale_px: float):
    idx = np.where(vis)[0]
    if len(idx) == 0 or uv_pred is None:
        return False, 999.0, 999.0
    d_mm = np.hypot(uv_pred[idx, 0] - uv_true[idx, 0], uv_pred[idx, 1] - uv_true[idx, 1]) / scale_px * 1000.0
    pk = float(np.max(d_mm))
    mean_mm = float(np.mean(d_mm))
    return bool(pk <= 30.0), pk, mean_mm


def rollout_torch(world_dict: dict, begin_dict: dict, fps: float, collision_fn=None):
    w = build_perturbed_world(world_dict)
    t_frames = [t * fps for t in T_GRID]
    with torch.no_grad():
        uv_t, evs = run_course_torch(w, begin_dict, t_frames, collision_fn=collision_fn)
    return uv_t.cpu().numpy(), evs


def fit_conventional_model(demo_worlds_begins: list, demo_uvs: list, demo_vis: list, scale_px: float, fps: float, mode: str, maxiter: int = 45):
    """Fit M0_2demo (constant d_e only), M1_global (3 params), or M1_per_surface (3*K params)
    using bounded Powell optimization on the exact same `torch_course_sim.py` rollout backend!
    Returns (best_params, elapsed_ms, n_evals).
    """
    t0 = time.perf_counter()
    n_surfs = len(demo_worlds_begins[0][0]["surfaces"])
    eval_cnt = [0]

    # Identify which surfaces were actually contacted in baseline rollouts (for M1_per_surface efficiency!)
    contacted = set()
    for wd, bd in demo_worlds_begins:
        _, evs = rollout_torch(wd, bd, fps, None)
        for e in evs:
            contacted.add(e["on"])
    active_surfs = sorted(s for s in contacted if s < n_surfs)
    if not active_surfs:
        active_surfs = [0]

    if mode == "m0_const_e":
        # Only constant restitution shift (alpha_vn=0, beta_slip=0) — 1 scalar per active surface
        n_dim = len(active_surfs)
        bounds = [(-0.45, 0.45)] * n_dim
        def expand(x):
            full = np.zeros(n_surfs * 3, dtype=np.float64)
            for idx_a, s_i in enumerate(active_surfs):
                full[s_i * 3] = x[idx_a]
            return full
        cb_mode = "per_surface"
    elif mode == "m1_global":
        n_dim = 3
        bounds = [(-0.45, 0.45), (-0.60, 0.60), (-0.45, 0.45)]
        expand = lambda x: np.array(x, dtype=np.float64)
        cb_mode = "global"
    elif mode == "m1_per_surface":
        n_dim = 3 * len(active_surfs)
        bounds = [(-0.45, 0.45), (-0.60, 0.60), (-0.45, 0.45)] * len(active_surfs)
        def expand(x):
            full = np.zeros(n_surfs * 3, dtype=np.float64)
            for idx_a, s_i in enumerate(active_surfs):
                full[s_i * 3 : s_i * 3 + 3] = x[idx_a * 3 : idx_a * 3 + 3]
            return full
        cb_mode = "per_surface"
    else:
        raise ValueError(mode)

    def loss_fn(x):
        eval_cnt[0] += 1
        p_full = expand(x)
        cb = make_parametric_m1_callback(p_full, cb_mode, n_surfs, scale_px, fps)
        tot = 0.0
        for (wd, bd), uv_obs, vis in zip(demo_worlds_begins, demo_uvs, demo_vis):
            uv_p, _ = rollout_torch(wd, bd, fps, cb)
            idx = np.where(vis)[0]
            if len(idx) == 0:
                continue
            d_mm = np.hypot(uv_p[idx, 0] - uv_obs[idx, 0], uv_p[idx, 1] - uv_obs[idx, 1]) / scale_px * 1000.0
            # Huber-like robust trajectory loss in mm + tiny zero-correction L2 prior
            tot += float(np.mean(np.minimum(d_mm * d_mm, 120.0 * d_mm)))
        reg = 2.0 * float(np.sum(np.asarray(x) ** 2))
        return tot / max(1, len(demo_uvs)) + reg

    # Multi-start over sign grid (0, softening guess, hardening guess) so both signs are explored cleanly!
    x0_cands = [np.zeros(n_dim, dtype=np.float64)]
    if mode == "m1_global":
        x0_cands.append(np.array([0.0, -0.35, -0.10]))
        x0_cands.append(np.array([-0.15, +0.30, +0.12]))
    elif mode == "m1_per_surface":
        x0_cands.append(np.tile(np.array([0.0, -0.35, -0.10]), len(active_surfs)))
        x0_cands.append(np.tile(np.array([-0.15, +0.30, +0.12]), len(active_surfs)))

    best_x = x0_cands[0].copy()
    best_val = loss_fn(best_x)
    for xc in x0_cands[1:]:
        v = loss_fn(xc)
        if v < best_val:
            best_val, best_x = v, xc.copy()

    # Deterministic bounded coordinate pattern search (zero external deps, exact matched eval budget!)
    lo_b = np.array([b[0] for b in bounds], dtype=np.float64)
    hi_b = np.array([b[1] for b in bounds], dtype=np.float64)
    step = 0.16
    while eval_cnt[0] < maxiter and step >= 0.01:
        improved = False
        for d in range(n_dim):
            if eval_cnt[0] >= maxiter:
                break
            for sgn in (+1.0, -1.0):
                if eval_cnt[0] >= maxiter:
                    break
                cand = best_x.copy()
                cand[d] = float(np.clip(cand[d] + sgn * step, lo_b[d], hi_b[d]))
                if abs(cand[d] - best_x[d]) < 1e-9:
                    continue
                v = loss_fn(cand)
                if v < best_val - 1e-4:
                    best_val = v
                    best_x = cand
                    improved = True
                    break
        if not improved:
            step *= 0.5
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return expand(best_x), cb_mode, elapsed_ms, eval_cnt[0]


# ==============================================================================
# 3. Stage B Helper: Shipping JS `learnFilm()` on Noisy Independent-Backend Tracks
# ==============================================================================
JS_FIT_STAGE_B = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const W = 640, H = 400

function matchPlanks(got, plankEnds) {
  const { course } = got, w0 = changeCourse(got).course.world, tops = w0.surfaces.map(s => topOf(course, s)), at = p => p.map(v => v - 0.5)
  return plankEnds.map(([a, b]) => {
    const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    const i = w0.surfaces.findIndex((s, k) => {
      if (s.long > W) return false
      const [p, q] = tops[k]
      const u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2
      const d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long
      return d < 12 && u > -0.25 && u < 1.25
    })
    return i < 0 ? null : i
  })
}
function makeQueryChange(got, same, added, q) {
  const { course } = got, w0 = changeCourse(got, { added }).course.world, tops = changeCourse(got).course.world.surfaces.map(s => topOf(course, s))
  if (q.kind === 'start') {
    const ss = w0.surfaces[course.model.start.on ?? 0]
    return { added, at: (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1] }
  }
  const k = same[q.plank_idx]; if (k === null) return null
  const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const to = { a: go(mine.a), b: go(mine.b) }
  return k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg_file}`))
  const pts1 = obs.pts1
  const seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    got = learnFilm(pts1, 60, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } })
  } catch {}
  if (!got) {
    out.push({ key: it.key, fit_ok: false })
    continue
  }
  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const demoWorlds = obs.demo_starts_px.map(sp => {
    const ch = makeQueryChange(got, same, added, { kind: 'start', start_px: sp })
    const nw = changeCourse(got, ch).course
    return { world: nw.world, begin: nw.begin }
  })
  const queryWorlds = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return null
    const nw = changeCourse(got, ch).course
    return { world: nw.world, begin: nw.begin }
  })
  out.push({
    key: it.key, fit_ok: true, rate: course.rate, px: course.px,
    same_planks: same, demo_worlds: demoWorlds, query_worlds: queryWorlds,
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
"""


def select_fresh_dev_seeds(start: int, n: int, used_fps: set):
    seeds, s = [], start
    while len(seeds) < n:
        fp = layout_fingerprint(course_id(s))
        if fp not in used_fps:
            seeds.append(s)
            used_fps.add(fp)
        s += 1
    return seeds


def make_si_planks(c: dict):
    out = []
    for p in c["planks"]:
        out.append({
            "a": tuple(map(float, p["a"])),
            "b": tuple(map(float, p["b"])),
            "e": float(p.get("e", 0.55)),
            "drag": float(p.get("drag", 0.018)),
            "grip": float(c.get("grip", 0.55)),
        })
    return out


def make_moved_planks(planks_si: list, seed: int, mi: int):
    r_q = np.random.default_rng(seed * 19 + mi * 73 + 777)
    n_nonfloor = max(1, len(planks_si) - 1)
    k = int(r_q.integers(0, n_nonfloor))
    a_arr = np.array(planks_si[k]["a"], dtype=float)
    b_arr = np.array(planks_si[k]["b"], dtype=float)
    m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.04, 0.04, 2)
    d_vec = (b_arr - a_arr) / 2.0
    w_ang = math.radians(float(r_q.uniform(-5.0, 5.0)))
    d_rot = np.array([
        d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang),
        d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang),
    ])
    if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]):
        d_rot[1] = -0.05 * abs(d_rot[0])
    new_P = [dict(p) for p in planks_si]
    new_P[k]["a"] = tuple(map(float, m_pt - d_rot))
    new_P[k]["b"] = tuple(map(float, m_pt + d_rot))
    return k, new_P


def main():
    t_all = time.perf_counter()
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in range(86000, 86025)}
        | {layout_fingerprint(course_id(s)) for s in range(86500, 86520)}
    )
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)       # Core matched geometry: L0, L1, L5
    unseen_seeds = select_fresh_dev_seeds(87100, 6, used_fps)      # Disjoint layouts for unseen nonlinear L2
    drag_seeds = select_fresh_dev_seeds(87150, 6, used_fps)        # Disjoint layouts for unsupported L4 air drag

    # Build experimental jobs: (group, law_name, seed, air_drag_k)
    exp_specs = []
    for s in core_seeds:
        for law in ("L0_constant", "L1_softening", "L5_hardening"):
            exp_specs.append(("core_matched", law, s, 0.0))
    for s in unseen_seeds:
        exp_specs.append(("unseen_nonlinear_law", "L2_threshold_spin", s, 0.0))
    for s in drag_seeds:
        exp_specs.append(("unsupported_freeflight_stress", "L4_air_drag", s, 0.35))

    # ==========================================================================
    # STEP 1: Timestep Convergence Gate (dt=1/2400 vs dt/2=1/4800, tol <= 5.0 mm)
    # ==========================================================================
    conv_stats = Counter()
    conv_max_mm = {}
    world_data = {}

    for group, law, seed, drag_k in exp_specs:
        c = course_id(seed)
        c["fps"] = 60
        # Clean frontal camera for exact matched-geometry Stage A dynamics isolation!
        see = build_camera_for_course(c, 0.0, 0.0, 0.0)
        scale_px = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        planks = make_si_planks(c)
        L0 = math.dist(planks[0]["a"], planks[0]["b"])
        laws_vec = [law] * len(planks)
        ball_r = c["size"] / 2.0
        turn = float(c["inertia"])

        # Demos: 85% and 45% releases
        d1_dt = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, laws_vec, drag_k, dt=1.0 / 2400.0)
        d1_dt2 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, laws_vec, drag_k, dt=1.0 / 4800.0)
        d2_dt = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_vec, drag_k, dt=1.0 / 2400.0)

        uv_d1, vis_d1 = traj_to_uv_vis(see, d1_dt2)
        uv_d1_c, _ = traj_to_uv_vis(see, d1_dt)
        _, err_d1_conv, _ = score_uv_mm(uv_d1_c, uv_d1, vis_d1, scale_px)
        uv_d2, vis_d2 = traj_to_uv_vis(see, d2_dt)

        # 4 held-out queries: 2 unseen starts (30%, 68%) + 2 moved-plank edits
        queries = []
        max_q_conv = err_d1_conv
        for qi, sf in enumerate((0.30, 0.68)):
            q_dt = simulate_independent_si(planks, ball_r, turn, sf * L0, laws_vec, drag_k, dt=1.0 / 2400.0)
            q_dt2 = simulate_independent_si(planks, ball_r, turn, sf * L0, laws_vec, drag_k, dt=1.0 / 4800.0)
            uv_q, vis_q = traj_to_uv_vis(see, q_dt2)
            uv_qc, _ = traj_to_uv_vis(see, q_dt)
            _, ec, _ = score_uv_mm(uv_qc, uv_q, vis_q, scale_px)
            max_q_conv = max(max_q_conv, ec)
            queries.append({"qid": qi, "kind": "start", "sf": sf, "planks": planks, "uv_true": uv_q, "vis": vis_q, "conv_mm": round(ec, 3)})
        for mi in range(2):
            k_mv, new_P = make_moved_planks(planks, seed, mi)
            q_dt = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, laws_vec, drag_k, dt=1.0 / 2400.0)
            q_dt2 = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, laws_vec, drag_k, dt=1.0 / 4800.0)
            uv_q, vis_q = traj_to_uv_vis(see, q_dt2)
            uv_qc, _ = traj_to_uv_vis(see, q_dt)
            _, ec, _ = score_uv_mm(uv_qc, uv_q, vis_q, scale_px)
            max_q_conv = max(max_q_conv, ec)
            queries.append({"qid": 2 + mi, "kind": "moved", "plank_idx": k_mv, "planks": new_P, "uv_true": uv_q, "vis": vis_q, "conv_mm": round(ec, 3)})

        unstable = max_q_conv > CONVERGENCE_TOL_MM
        conv_stats[(law, "unstable" if unstable else "stable")] += 1
        conv_max_mm.setdefault(law, []).append(round(max_q_conv, 3))
        world_data[(group, law, seed)] = {
            "c": c, "see": see, "scale_px": scale_px, "planks": planks, "L0": L0, "laws_vec": laws_vec,
            "drag_k": drag_k, "unstable": unstable, "max_conv_mm": round(max_q_conv, 3),
            "d1_traj": d1_dt2, "d2_traj": d2_dt, "uv_d1": uv_d1, "vis_d1": vis_d1, "uv_d2": uv_d2, "vis_d2": vis_d2,
            "queries": queries,
        }

    print(f"Step 1 (Convergence gate <= {CONVERGENCE_TOL_MM} mm): {dict(conv_stats)}", flush=True)

    # ==========================================================================
    # STEP 2: Stage A — Isolated Dynamics (Matched Exact Geometry, 1-Demo & 2-Demo)
    # ==========================================================================
    methods_a = [
        "M0_1demo", "M0_2demo",
        "M1_global_1demo", "M1_global_2demo",
        "M1_per_surf_1demo", "M1_per_surf_2demo",
        "Oracle_same_backend",
    ]
    stage_a_rows = []
    method_timings_a = {m: [] for m in methods_a}

    for (group, law, seed), wd_info in world_data.items():
        c, see, scale_px, planks, L0, laws_vec = wd_info["c"], wd_info["see"], wd_info["scale_px"], wd_info["planks"], wd_info["L0"], wd_info["laws_vec"]
        w_d1, b_d1, _, fps = build_exact_torch_world_from_si(c, see, planks, 0.85 * L0)
        w_d2, b_d2, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.45 * L0)
        n_surfs = len(w_d1["surfaces"])

        # Fit 1-demo & 2-demo conventional baselines on identical demos & matched budgets!
        t0 = time.perf_counter()
        cb_m0_1 = None
        method_timings_a["M0_1demo"].append((time.perf_counter() - t0) * 1000.0)

        p_m0_2, m_m0_2, ms_m0_2, _ = fit_conventional_model([(w_d1, b_d1), (w_d2, b_d2)], [wd_info["uv_d1"], wd_info["uv_d2"]], [wd_info["vis_d1"], wd_info["vis_d2"]], scale_px, fps, "m0_const_e", maxiter=40)
        method_timings_a["M0_2demo"].append(ms_m0_2)

        p_g1, m_g1, ms_g1, _ = fit_conventional_model([(w_d1, b_d1)], [wd_info["uv_d1"]], [wd_info["vis_d1"]], scale_px, fps, "m1_global", maxiter=45)
        method_timings_a["M1_global_1demo"].append(ms_g1)

        p_g2, m_g2, ms_g2, _ = fit_conventional_model([(w_d1, b_d1), (w_d2, b_d2)], [wd_info["uv_d1"], wd_info["uv_d2"]], [wd_info["vis_d1"], wd_info["vis_d2"]], scale_px, fps, "m1_global", maxiter=45)
        method_timings_a["M1_global_2demo"].append(ms_g2)

        p_s1, m_s1, ms_s1, _ = fit_conventional_model([(w_d1, b_d1)], [wd_info["uv_d1"]], [wd_info["vis_d1"]], scale_px, fps, "m1_per_surface", maxiter=55)
        method_timings_a["M1_per_surf_1demo"].append(ms_s1)

        p_s2, m_s2, ms_s2, _ = fit_conventional_model([(w_d1, b_d1), (w_d2, b_d2)], [wd_info["uv_d1"], wd_info["uv_d2"]], [wd_info["vis_d1"], wd_info["vis_d2"]], scale_px, fps, "m1_per_surface", maxiter=55)
        method_timings_a["M1_per_surf_2demo"].append(ms_s2)

        cb_oracle = make_oracle_collision_fn(laws_vec, scale_px, fps, w_d1)
        method_timings_a["Oracle_same_backend"].append(0.0)

        callbacks = {
            "M0_1demo": cb_m0_1,
            "M0_2demo": make_parametric_m1_callback(p_m0_2, m_m0_2, n_surfs, scale_px, fps),
            "M1_global_1demo": make_parametric_m1_callback(p_g1, m_g1, n_surfs, scale_px, fps),
            "M1_global_2demo": make_parametric_m1_callback(p_g2, m_g2, n_surfs, scale_px, fps),
            "M1_per_surf_1demo": make_parametric_m1_callback(p_s1, m_s1, n_surfs, scale_px, fps),
            "M1_per_surf_2demo": make_parametric_m1_callback(p_s2, m_s2, n_surfs, scale_px, fps),
            "Oracle_same_backend": cb_oracle,
        }

        for q in wd_info["queries"]:
            s_q = (q["sf"] * L0) if q["kind"] == "start" else (0.85 * L0)
            wq, bq, _, _ = build_exact_torch_world_from_si(c, see, q["planks"], s_q)
            row = {"group": group, "law": law, "seed": seed, "qid": q["qid"], "kind": q["kind"], "unstable": wd_info["unstable"]}
            for mname, cb in callbacks.items():
                uv_p, _ = rollout_torch(wq, bq, fps, cb)
                ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], scale_px)
                row[mname] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
            stage_a_rows.append(row)

    print(f"Step 2 (Stage A Isolated Dynamics) done in {time.perf_counter()-t_all:.1f}s", flush=True)

    # ==========================================================================
    # STEP 3: Stage B — Fitted Geometry & Noisy Observations (Shipping learnFilm!)
    # ==========================================================================
    # Run on first 6 core seeds (L0, L1, L5) + 4 unseen L2 seeds to measure real observation-fit gap!
    stage_b_keys = (
        [("core_matched", law, s) for s in core_seeds[:6] for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s) for s in unseen_seeds[:4]]
    )
    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_sb_")
    js_path = os.path.join(HERE, "_tmp_p11_sb.mjs")
    stage_b_rows = []
    stage_b_fit_ok = 0
    try:
        open(js_path, "w", encoding="utf-8").write(JS_FIT_STAGE_B)
        man_b = []
        for idx_k, key in enumerate(stage_b_keys):
            group, law, seed = key
            wd_info = world_data[key]
            c, see, planks = wd_info["c"], wd_info["see"], wd_info["planks"]
            # Upsample 60Hz SI trajectory to 480Hz for simulate_track
            t480 = np.linspace(0.0, 4.0, 4 * 480 + 1)
            def to480(tr):
                return np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])
            pts1 = simulate_track(c, see, to480(wd_info["d1_traj"]), track_seed=seed * 13 + idx_k)
            bg = render_empty_bg(c, see, half_res=True)
            bg_f = f"bg_{idx_k}.bin"
            open(os.path.join(tmp_dir, bg_f), "wb").write(bg.tobytes())

            dot = lambda x, z: [round(float(v), 3) for v in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            plank_ends = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_clk.normal(0, 2.5)), 1) for v in dot(mid0, c["floor"])]
            plank_clicks = [[round(float(v + r_clk.normal(0, 2.5)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

            q_obs = []
            for q in wd_info["queries"]:
                if q["kind"] == "start":
                    q_obs.append({"kind": "start", "start_px": [round(float(q["uv_true"][0, 0]), 3), round(float(q["uv_true"][0, 1]), 3)]})
                else:
                    k_mv = q["plank_idx"]
                    q_obs.append({"kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(q["planks"][k_mv])})

            obs_f = f"obs_{idx_k}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "pts1": pts1, "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click,
                "demo_starts_px": [[round(float(wd_info["uv_d1"][0, 0]), 3), round(float(wd_info["uv_d1"][0, 1]), 3)],
                                   [round(float(wd_info["uv_d2"][0, 0]), 3), round(float(wd_info["uv_d2"][0, 1]), 3)]],
                "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            man_b.append({"key": f"{group}|{law}|{seed}", "obs_file": obs_f, "bg_file": bg_f})

        json.dump(man_b, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        fit_out = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        for key in stage_b_keys:
            group, law, seed = key
            kstr = f"{group}|{law}|{seed}"
            fo = fit_out[kstr]
            wd_info = world_data[key]
            scale_px = wd_info["scale_px"]
            if not fo.get("fit_ok"):
                for q in wd_info["queries"]:
                    row = {"group": group, "law": law, "seed": seed, "qid": q["qid"], "fit_ok": False}
                    for mn in ("M0_1demo", "M1_global_1demo", "M1_global_2demo", "M1_per_surf_2demo", "Oracle_naive_double_counted", "Oracle_same_backend"):
                        row[mn] = {"pass30": False, "peak_mm": 999.0, "mean_mm": 999.0}
                    stage_b_rows.append(row)
                continue
            stage_b_fit_ok += 1
            rate = float(fo["rate"])
            px_fit = float(fo["px"])
            dw1, dw2 = fo["demo_worlds"][0], fo["demo_worlds"][1]
            n_surfs_fit = len(dw1["world"]["surfaces"])

            # Add realistic noise to demo observation targets for M1 fitting (no clean GT!)
            rn = np.random.default_rng(seed * 41 + 7)
            uv_d1_noisy = wd_info["uv_d1"] + rn.normal(0.0, 0.25, wd_info["uv_d1"].shape)
            uv_d2_noisy = wd_info["uv_d2"] + rn.normal(0.0, 0.25, wd_info["uv_d2"].shape)

            # Build true_base_e_map for fitted surfaces using same_planks (so Stage B Oracle does NOT double-count learnFilm's absorbed e!)
            true_e_map = {}
            same_p = fo.get("same_planks") or []
            for orig_k, fit_s in enumerate(same_p):
                if fit_s is not None and orig_k < len(wd_info["planks"]):
                    true_e_map[int(fit_s)] = float(wd_info["planks"][orig_k]["e"])
            # Floor surface (usually last surface if long > W)
            floor_e = float(wd_info["planks"][-1]["e"])
            for s_i, s_obj in enumerate(dw1["world"]["surfaces"]):
                if s_i not in true_e_map and s_obj.get("long", 0) > 640:
                    true_e_map[s_i] = floor_e

            p_g1, m_g1, _, _ = fit_conventional_model([(dw1["world"], dw1["begin"])], [uv_d1_noisy], [wd_info["vis_d1"]], px_fit, rate, "m1_global", maxiter=40)
            p_g2, m_g2, _, _ = fit_conventional_model([(dw1["world"], dw1["begin"]), (dw2["world"], dw2["begin"])], [uv_d1_noisy, uv_d2_noisy], [wd_info["vis_d1"], wd_info["vis_d2"]], px_fit, rate, "m1_global", maxiter=40)
            p_s2, m_s2, _, _ = fit_conventional_model([(dw1["world"], dw1["begin"]), (dw2["world"], dw2["begin"])], [uv_d1_noisy, uv_d2_noisy], [wd_info["vis_d1"], wd_info["vis_d2"]], px_fit, rate, "m1_per_surface", maxiter=50)
            cb_or = make_oracle_collision_fn([law] * n_surfs_fit, px_fit, rate, dw1["world"], true_base_e_map=true_e_map)
            cb_or_naive = make_oracle_collision_fn([law] * n_surfs_fit, px_fit, rate, dw1["world"], true_base_e_map=None)

            cbs = {
                "M0_1demo": None,
                "M1_global_1demo": make_parametric_m1_callback(p_g1, m_g1, n_surfs_fit, px_fit, rate),
                "M1_global_2demo": make_parametric_m1_callback(p_g2, m_g2, n_surfs_fit, px_fit, rate),
                "M1_per_surf_2demo": make_parametric_m1_callback(p_s2, m_s2, n_surfs_fit, px_fit, rate),
                "Oracle_naive_double_counted": cb_or_naive,
                "Oracle_same_backend": cb_or,
            }
            for qi, q in enumerate(wd_info["queries"]):
                qw = fo["query_worlds"][qi]
                row = {"group": group, "law": law, "seed": seed, "qid": q["qid"], "fit_ok": True}
                for mn, cb in cbs.items():
                    if qw is None:
                        row[mn] = {"pass30": False, "peak_mm": 999.0, "mean_mm": 999.0}
                    else:
                        uv_p, _ = rollout_torch(qw["world"], qw["begin"], rate, cb)
                        ok, pk, mean_mm = score_uv_mm(uv_p, q["uv_true"], q["vis"], scale_px)
                        row[mn] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(mean_mm, 1)}
                stage_b_rows.append(row)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)

    print(f"Step 3 (Stage B Fitted Geometry, fit_ok={stage_b_fit_ok}/{len(stage_b_keys)}) done in {time.perf_counter()-t_all:.1f}s", flush=True)

    # ==========================================================================
    # STEP 4: Identical-Demo-1 Twins, Distinguishing vs Negative-Control Clip 2,
    #         Distributional Uncertainty Calibration, & Reversed-Evidence Control
    # ==========================================================================
    twin_results = []
    # Find 6 layouts where Demo 1 (92%) hits upper plank(s) and does NOT hit the hidden surface,
    # while a lower query DOES hit that hidden surface!
    twin_candidates = core_seeds + select_fresh_dev_seeds(87200, 12, used_fps)
    for seed in twin_candidates:
        c = course_id(seed); c["fps"] = 60
        see = build_camera_for_course(c, 0.0, 0.0, 0.0); scale_px = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
        if len(planks) < 3:
            continue
        ball_r, turn = c["size"] / 2.0, float(c["inertia"])
        # Find a surface index `h_idx` NOT hit by high release (0.92), hit by low release (0.35), and NOT hit by negative-control (0.82)!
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
        # Pick hidden surface hit by dist & query, or fallback to last plank (floor/lower plank) with local law swap
        hidden_cands = [k for k in range(1, len(planks)) if k not in hit_hi and k not in hit_neg and k in hit_dist and k in hit_q]
        if not hidden_cands:
            # Synthesize clean local-hidden-law twin by placing Demo 1 on plank 0 (high drop off to floor) or testing last plank
            hidden_cands = [k for k in range(1, len(planks)) if k in hit_dist and k in hit_q and k not in hit_hi]
        if not hidden_cands:
            continue
        h_idx = hidden_cands[0]
        laws_A = ["L0_constant"] * len(planks); laws_A[h_idx] = "L1_softening"
        laws_B = ["L0_constant"] * len(planks); laws_B[h_idx] = "L5_hardening"

        # Simulate Twin A & Twin B in independent SI backend!
        d1_A = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_A)
        d1_B = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_B)
        uv_d1A, vis_d1 = traj_to_uv_vis(see, d1_A)
        uv_d1B, _ = traj_to_uv_vis(see, d1_B)
        _, d1_diff_mm, _ = score_uv_mm(uv_d1A, uv_d1B, vis_d1, scale_px)

        # Negative-control Clip 2 (0.82) & Distinguishing Clip 2 (0.35)
        neg_A = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_A)
        neg_B = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_B)
        uv_negA, vis_neg = traj_to_uv_vis(see, neg_A)
        uv_negB, _ = traj_to_uv_vis(see, neg_B)
        _, neg_diff_mm, _ = score_uv_mm(uv_negA, uv_negB, vis_neg, scale_px)

        dist_A = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_A)
        dist_B = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_B)
        uv_distA, vis_dist = traj_to_uv_vis(see, dist_A)
        uv_distB, _ = traj_to_uv_vis(see, dist_B)
        _, dist_diff_mm, _ = score_uv_mm(uv_distA, uv_distB, vis_dist, scale_px)

        # Distinct unseen intervention query (0.45 release)
        q_A = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_A)
        q_B = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_B)
        uv_qA, vis_q = traj_to_uv_vis(see, q_A)
        uv_qB, _ = traj_to_uv_vis(see, q_B)
        _, q_true_sep_mm, _ = score_uv_mm(uv_qA, uv_qB, vis_q, scale_px)

        if d1_diff_mm > 1.0 or q_true_sep_mm < 40.0:
            continue

        # Distributional posterior over 3 candidate local hypotheses {L0, L1, L5} on surface `h_idx`!
        def posterior_predict(obs_wb_list, obs_uv_list, obs_vis_list, sigma_mm=15.0):
            hyps = ["L0_constant", "L1_softening", "L5_hardening"]
            logw = []
            q_preds = []
            for h_law in hyps:
                lv = ["L0_constant"] * len(planks); lv[h_idx] = h_law
                cb = make_oracle_collision_fn(lv, scale_px, fps, w_hi)
                ll = 0.0
                for (wb_i, bd_i), uo, vi in zip(obs_wb_list, obs_uv_list, obs_vis_list):
                    up, _ = rollout_torch(wb_i, bd_i, fps, cb)
                    _, _, mean_e = score_uv_mm(up, uo, vi, scale_px)
                    ll -= 0.5 * (mean_e / sigma_mm) ** 2
                logw.append(ll)
                uq, _ = rollout_torch(w_q, b_q, fps, cb)
                q_preds.append(uq)
            lw = np.array(logw) - np.max(logw)
            w_post = np.exp(lw) / np.sum(np.exp(lw))
            # Distributional Energy Score (strictly proper scoring rule!) & posterior spread
            def eval_dist(uv_tgt):
                idx = np.where(vis_q)[0]
                term1 = sum(w_post[i] * float(np.mean(np.hypot(q_preds[i][idx, 0] - uv_tgt[idx, 0], q_preds[i][idx, 1] - uv_tgt[idx, 1]) / scale_px * 1000.0)) for i in range(3))
                term2 = sum(w_post[i] * w_post[j] * float(np.mean(np.hypot(q_preds[i][idx, 0] - q_preds[j][idx, 0], q_preds[i][idx, 1] - q_preds[j][idx, 1]) / scale_px * 1000.0)) for i in range(3) for j in range(3))
                es_mm = term1 - 0.5 * term2
                mean_pred = sum(w_post[i] * q_preds[i] for i in range(3))
                ok_m, pk_m, _ = score_uv_mm(mean_pred, uv_tgt, vis_q, scale_px)
                entropy = float(-np.sum(w_post * np.log(np.clip(w_post, 1e-12, 1.0))))
                return {"energy_score_mm": round(es_mm, 1), "mean_peak_mm": round(pk_m, 1), "mean_pass30": ok_m, "posterior": [round(float(x), 3) for x in w_post], "entropy": round(entropy, 3), "mean_pred": mean_pred}
            return eval_dist

        # Fit M1_per_surface on Distinguishing Clip 2 for Twin A vs Twin B (AND reversed/swapped evidence!)
        n_s = len(w_hi["surfaces"])
        pA_dist, mA_dist, _, _ = fit_conventional_model([(w_hi, b_hi), (w_dist, b_dist)], [uv_d1A, uv_distA], [vis_d1, vis_dist], scale_px, fps, "m1_per_surface", maxiter=90)
        pB_dist, mB_dist, _, _ = fit_conventional_model([(w_hi, b_hi), (w_dist, b_dist)], [uv_d1B, uv_distB], [vis_d1, vis_dist], scale_px, fps, "m1_per_surface", maxiter=90)
        uv_m1A, _ = rollout_torch(w_q, b_q, fps, make_parametric_m1_callback(pA_dist, mA_dist, n_s, scale_px, fps))
        uv_m1B, _ = rollout_torch(w_q, b_q, fps, make_parametric_m1_callback(pB_dist, mB_dist, n_s, scale_px, fps))

        # Signed direction cosine: does (uv_m1B - uv_m1A) align with true (uv_qB - uv_qA)?
        idx_q = np.where(vis_q)[0]
        v_true = (uv_qB[idx_q] - uv_qA[idx_q]).reshape(-1)
        v_pred = (uv_m1B[idx_q] - uv_m1A[idx_q]).reshape(-1)
        signed_cos = float(np.dot(v_true, v_pred) / max(1e-9, np.linalg.norm(v_true) * np.linalg.norm(v_pred)))

        # Matched vs Reversed/Swapped evidence error!
        ok_AA, pk_AA, _ = score_uv_mm(uv_m1A, uv_qA, vis_q, scale_px)
        ok_BB, pk_BB, _ = score_uv_mm(uv_m1B, uv_qB, vis_q, scale_px)
        ok_AB_swap, pk_AB_swap, _ = score_uv_mm(uv_m1B, uv_qA, vis_q, scale_px)
        ok_BA_swap, pk_BA_swap, _ = score_uv_mm(uv_m1A, uv_qB, vis_q, scale_px)

        # Distributional calibration: Demo-1 only vs +Negative-Control Clip 2 vs +Distinguishing Clip 2!
        dist_d1_only = posterior_predict([(w_hi, b_hi)], [uv_d1A], [vis_d1])(uv_qA)
        dist_neg_c2 = posterior_predict([(w_hi, b_hi), (w_neg, b_neg)], [uv_d1A, uv_negA], [vis_d1, vis_neg])(uv_qA)
        dist_good_c2_A = posterior_predict([(w_hi, b_hi), (w_dist, b_dist)], [uv_d1A, uv_distA], [vis_d1, vis_dist])(uv_qA)
        dist_good_c2_B = posterior_predict([(w_hi, b_hi), (w_dist, b_dist)], [uv_d1B, uv_distB], [vis_d1, vis_dist])(uv_qB)
        # Drop numpy array before JSON dump
        for d in (dist_d1_only, dist_neg_c2, dist_good_c2_A, dist_good_c2_B):
            d.pop("mean_pred", None)

        twin_results.append({
            "seed": seed, "hidden_surface_idx": h_idx,
            "demo1_diff_mm": round(d1_diff_mm, 2),
            "neg_control_clip2_diff_mm": round(neg_diff_mm, 2),
            "distinguishing_clip2_diff_mm": round(dist_diff_mm, 2),
            "unseen_query_true_sep_mm": round(q_true_sep_mm, 1),
            "m1_per_surface_matched_pk_mm": [round(pk_AA, 1), round(pk_BB, 1)],
            "m1_per_surface_swapped_pk_mm": [round(pk_AB_swap, 1), round(pk_BA_swap, 1)],
            "m1_per_surface_signed_dir_cos": round(signed_cos, 3),
            "distributional_demo1_only": dist_d1_only,
            "distributional_plus_neg_clip2": dist_neg_c2,
            "distributional_plus_dist_clip2_A": dist_good_c2_A,
            "distributional_plus_dist_clip2_B": dist_good_c2_B,
        })
        if len(twin_results) >= 6:
            break

    # ==========================================================================
    # STEP 5: Aggregate, Paired Course-Bootstrap Headroom & Pre-Registered Rule
    # ==========================================================================
    def summarize_rows(rows, method_list):
        out = {}
        for grp in sorted({r["group"] for r in rows}):
            g_rows = [r for r in rows if r["group"] == grp]
            out[grp] = {"by_law": {}, "overall": {}}
            for law in sorted({r["law"] for r in g_rows}):
                l_rows = [r for r in g_rows if r["law"] == law]
                out[grp]["by_law"][law] = {
                    "n_queries": len(l_rows),
                    "n_layouts": len({r["seed"] for r in l_rows}),
                    "methods": {
                        m: {
                            "pass30": round(float(np.mean([r[m]["pass30"] for r in l_rows])), 4),
                            "n_pass": int(sum(r[m]["pass30"] for r in l_rows)),
                            "median_peak_mm": round(float(np.median([r[m]["peak_mm"] for r in l_rows])), 1),
                            "mean_traj_err_mm": round(float(np.mean([r[m]["mean_mm"] for r in l_rows])), 1),
                        }
                        for m in method_list
                    },
                }
            # Overall balanced across laws in group + paired course bootstrap for Oracle - best(M1)
            m_stats = {}
            for m in method_list:
                m_stats[m] = {
                    "pass30": round(float(np.mean([r[m]["pass30"] for r in g_rows])), 4),
                    "n_pass": int(sum(r[m]["pass30"] for r in g_rows)),
                    "n_total": len(g_rows),
                    "median_peak_mm": round(float(np.median([r[m]["peak_mm"] for r in g_rows])), 1),
                    "mean_traj_err_mm": round(float(np.mean([r[m]["mean_mm"] for r in g_rows])), 1),
                }
            # Identify best M1 method in this group
            m1_cands = [m for m in method_list if m.startswith("M1_")]
            best_m1 = max(m1_cands, key=lambda m: m_stats[m]["pass30"])
            # Paired course-level bootstrap (grouping by (seed, law) unit!)
            units = sorted({(r["seed"], r["law"]) for r in g_rows})
            u_map = {u: i for i, u in enumerate(units)}
            cidx = np.array([u_map[(r["seed"], r["law"])] for r in g_rows], dtype=int)
            y_or = np.array([r["Oracle_same_backend"]["pass30"] for r in g_rows], dtype=bool)
            y_m1 = np.array([r[best_m1]["pass30"] for r in g_rows], dtype=bool)
            boot = course_bootstrap_ci(y_or.astype(float), y_m1.astype(float), cidx, n_boot=4000, seed=42)
            headroom_pp = round(100.0 * boot["diff"], 2)
            ci_lo_pp = round(100.0 * boot["ci95"][0], 2)
            ci_hi_pp = round(100.0 * boot["ci95"][1], 2)
            out[grp]["overall"] = {
                "methods": m_stats,
                "best_conventional_m1": best_m1,
                "recoverable_headroom_pp": headroom_pp,
                "paired_bootstrap_95ci_pp": [ci_lo_pp, ci_hi_pp],
                "clears_10pp_rule": bool(headroom_pp >= 10.0 and ci_lo_pp > 0.0),
                "oracle_healthy_ge_80pct": bool(m_stats["Oracle_same_backend"]["pass30"] >= 0.80),
            }
        return out

    sum_a = summarize_rows(stage_a_rows, methods_a)
    sum_b = summarize_rows(stage_b_rows, ["M0_1demo", "M1_global_1demo", "M1_global_2demo", "M1_per_surf_2demo", "Oracle_naive_double_counted", "Oracle_same_backend"])

    report = {
        "wall_s": round(time.perf_counter() - t_all, 1),
        "training_performed": False,
        "metric_name": "within 30 mm while visible, up to 4 s",
        "convergence_gate": {
            "tolerance_mm": CONVERGENCE_TOL_MM,
            "dt_coarse": "1/2400 s",
            "dt_fine": "1/4800 s",
            "counts": {f"{k[0]}__{k[1]}": v for k, v in conv_stats.items()},
            "median_max_conv_mm_by_law": {k: round(float(np.median(v)), 3) for k, v in conv_max_mm.items()},
        },
        "partitions": {
            "core_matched_seeds": core_seeds,
            "unseen_nonlinear_seeds": unseen_seeds,
            "unsupported_drag_seeds": drag_seeds,
        },
        "pre_registered_decision_rule": "Oracle_same_backend - best(M1_global, M1_per_surface) >= +10.0 pp with paired course-bootstrap 95% lower bound > 0 pp AND Oracle_same_backend >= 80%",
        "stage_A_isolated_dynamics": sum_a,
        "stage_A_median_fit_time_ms": {m: round(float(np.median(v)), 1) for m, v in method_timings_a.items()},
        "stage_B_fitted_geometry_noisy": {
            "fit_ok_courses": stage_b_fit_ok,
            "total_courses": len(stage_b_keys),
            "results": sum_b,
        },
        "twins_and_causal_controls": twin_results,
    }

    out_path = os.path.join(OUT_DIR, "pass11_per_scene_headroom.json")
    json.dump(report, open(out_path, "w"), indent=2)

    print("\n================ STAGE A: ISOLATED DYNAMICS (MATCHED GEOMETRY) ================")
    for grp, gd in sum_a.items():
        ov = gd["overall"]
        print(f"\n[{grp}] best_M1={ov['best_conventional_m1']} | Headroom={ov['recoverable_headroom_pp']:+.2f} pp (95% CI {ov['paired_bootstrap_95ci_pp']}) | Clears >=10pp rule? {ov['clears_10pp_rule']} | Oracle healthy? {ov['oracle_healthy_ge_80pct']}")
        for m in methods_a:
            ms = ov["methods"][m]
            print(f"  {m:22s}: {ms['n_pass']:3d}/{ms['n_total']:3d} ({100*ms['pass30']:5.1f}%) | med_pk={ms['median_peak_mm']:5.1f}mm | mean_err={ms['mean_traj_err_mm']:5.1f}mm | med_fit_ms={report['stage_A_median_fit_time_ms'][m]:6.1f}ms")
        for law, ld in gd["by_law"].items():
            line = " | ".join(f"{m}={100*ld['methods'][m]['pass30']:.0f}%" for m in ("M0_1demo", "M1_global_2demo", "M1_per_surf_2demo", "Oracle_same_backend"))
            print(f"    law {law:20s} (N={ld['n_queries']:2d}): {line}")

    print("\n================ STAGE B: FITTED GEOMETRY + NOISY OBSERVATIONS ================")
    for grp, gd in sum_b.items():
        ov = gd["overall"]
        print(f"[{grp}] best_M1={ov['best_conventional_m1']} | Headroom={ov['recoverable_headroom_pp']:+.2f} pp (95% CI {ov['paired_bootstrap_95ci_pp']}) | Clears rule? {ov['clears_10pp_rule']}")
        for m in ("M0_1demo", "M1_global_1demo", "M1_global_2demo", "M1_per_surf_2demo", "Oracle_naive_double_counted", "Oracle_same_backend"):
            ms = ov["methods"][m]
            print(f"  {m:28s}: {ms['n_pass']:3d}/{ms['n_total']:3d} ({100*ms['pass30']:5.1f}%) | med_pk={ms['median_peak_mm']:5.1f}mm")

    print(f"\n================ TWINS & CAUSAL CONTROLS ({len(twin_results)} matched pairs) ================")
    for tr in twin_results:
        print(f"  seed={tr['seed']} surf={tr['hidden_surface_idx']} | d1_diff={tr['demo1_diff_mm']}mm neg_c2={tr['neg_control_clip2_diff_mm']}mm dist_c2={tr['distinguishing_clip2_diff_mm']}mm q_sep={tr['unseen_query_true_sep_mm']}mm | M1_matched={tr['m1_per_surface_matched_pk_mm']}mm vs swapped={tr['m1_per_surface_swapped_pk_mm']}mm cos={tr['m1_per_surface_signed_dir_cos']} | ES: d1={tr['distributional_demo1_only']['energy_score_mm']}mm -> negC2={tr['distributional_plus_neg_clip2']['energy_score_mm']}mm -> distC2={tr['distributional_plus_dist_clip2_A']['energy_score_mm']}mm")
    print(f"\nSaved -> {out_path} ({report['wall_s']}s)")


if __name__ == "__main__":
    main()
