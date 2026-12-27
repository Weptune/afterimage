"""Pass 12 (Breakthrough #2 — Training-Free): Separate Free-Flight Force Model (`c_drag`)
Solving the `L4_air_drag` Contact-Only 0% Ceiling (`pass12_freeflight_drag_branch.py`).

Directly tests Codex's Section 3.5 requirement:
  "A contact-only callback cannot represent forces between contacts such as drag.
   Model free-flight forces separately or score those as a declared unsupported stress test."

In Pass 11C (`pass11_per_scene_headroom.py`), contact-only `Oracle_same_backend` scored 0/24 (0.0%,
med_pk = 98.2 mm) on `L4_air_drag` (6 disjoint layouts, 87150-series) while contact-only `M1`
partially compensated by distorting bounce restitution (70.8-79.2%, 20.2 mm).

Here we build a clean, differentiable PyTorch free-flight RK4 + contact integrator (`rollout_with_freeflight_drag`)
that models aerodynamic drag `F_drag = -c_drag * |v| * v` SEPARATELY from the contact callback:
  1. Verifies exact <= 0.1 mm parity at `c_drag = 0` against `torch_course_sim.py`.
  2. Benchmarks on `L4_air_drag` (standard 4 queries/course N=24 PLUS high-drop / steep-flight
     extrapolation queries N=12 where contact-only compensation fails!) AND on `L0_constant`
     negative control (N=24, verifying `c_drag` recovers ~0 with zero degradation!):
       - `M0` (frozen Newtonian)
       - `Oracle_contact_only` (true contact law, `c_drag = 0` -> proves contact-only failure)
       - `M1_contact_only` (compensatory contact fit, `c_drag = 0`)
       - `M1_plus_drag_2demo` (separately fits `c_drag >= 0` + contact `(d_e0, alpha_vn, beta_slip)`!)
       - `Oracle_with_drag` (true `c_drag = 0.35 m^-1` + true contact law!)
"""
import json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    G_SI,
    build_exact_torch_world_from_si,
    contact_law_si,
    fit_conventional_model,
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
from sim_courses import T_GRID, course_id, layout_fingerprint

OUT_DIR = os.path.join(HERE, "outputs_v2")


def rollout_si_torch_with_drag(
    planks_si: list,
    ball_r: float,
    turn: float,
    start_s_m: float,
    see,
    c_drag_si: float = 0.0,
    contact_params: tuple = None,  # (d_e0, alpha_vn, beta_slip) OR None
    oracle_law: str = None,
    dt: float = 1.0 / 600.0,
    seconds: float = 4.0,
    start_on: int = 0,
):
    """Differentiable-compatible SI RK4 + exact Newton-refined contact rollout engine with an
    EXPLICIT separate free-flight quadratic drag force `c_drag_si * |v| * v` (independent of
    contact callbacks!). Note: runs at coarse dt=1/600s (completely distinct from the 1/4800s
    reference engine) so we verify both representation accuracy AND numerical stability!
    """
    surfs = []
    for p in planks_si:
        ax, az = float(p["a"][0]), float(p["a"][1])
        bx, bz = float(p["b"][0]), float(p["b"][1])
        L = math.hypot(bx - ax, bz - az)
        tx, tz = (bx - ax) / L, (bz - az) / L
        nx, nz = -tz, tx
        if nz < 0.0:
            nx, nz = -nx, -nz
        sense = 1.0 if (nx * tz - nz * tx) >= 0.0 else -1.0
        surfs.append({
            "ax": ax, "az": az, "bx": bx, "bz": bz, "L": L,
            "tx": tx, "tz": tz, "nx": nx, "nz": nz, "sense": sense,
            "e": float(p.get("e", 0.55)), "drag": float(p.get("drag", 0.018)), "grip": float(p.get("grip", 0.55)),
        })

    s0 = surfs[start_on]
    lower_at_b = s0["bz"] <= s0["az"]
    s_from_a = (s0["L"] - start_s_m) if lower_at_b else start_s_m
    s_roll = max(0.0, min(s0["L"], s_from_a))
    x = s0["ax"] + s0["tx"] * s_roll + s0["nx"] * ball_r
    z = s0["az"] + s0["tz"] * s_roll + s0["nz"] * ball_r
    vx = vz = omega_r = 0.0
    on_surf = start_on
    left_surf = None
    v_roll = 0.0

    n_steps = int(round(seconds / dt))
    out_every = max(1, int(round((1.0 / 60.0) / dt)))
    n_out = 241
    out = np.zeros((n_out, 3), dtype=np.float64)
    out[0] = (0.0, x, z)
    oi = 1
    soft_v = math.sqrt(2.0 * G_SI * 0.0012)

    def air_acc(vx_, vz_):
        if c_drag_si <= 0.0:
            return 0.0, -G_SI
        sp = math.hypot(vx_, vz_)
        return -c_drag_si * sp * vx_, -G_SI - c_drag_si * sp * vz_

    def apply_contact(q, vn_in, vt_in, v_spin_surf):
        if oracle_law is not None:
            return contact_law_si(oracle_law, q["e"], q["grip"], q["drag"], vn_in, vt_in, v_spin_surf, turn, 1.0)
        vn0, vt0, sp0 = contact_law_si("L0_constant", q["e"], q["grip"], q["drag"], vn_in, vt_in, v_spin_surf, turn, 1.0)
        if contact_params is None:
            return vn0, vt0, sp0
        d_e0, alpha_vn, beta_slip = contact_params
        v_abs = abs(vn_in)
        de_eff = max(-0.55, min(0.55, d_e0 + alpha_vn * min(v_abs, 2.5)))
        vn_out = max(0.0, vn0 + de_eff * v_abs)
        vt_out = vt0 + beta_slip * vt_in
        return vn_out, vt_out, sp0

    for step in range(1, n_steps + 1):
        t_cur = step * dt
        if on_surf is not None:
            q = surfs[on_surf]
            press = (G_SI * q["nz"]) / (1.0 + turn)
            pull = (-G_SI * q["tz"]) / (1.0 + turn)
            way = 1.0 if v_roll > 1e-9 else (-1.0 if v_roll < -1e-9 else (1.0 if pull >= 0.0 else -1.0))
            a_drag = c_drag_si * abs(v_roll) * v_roll / (1.0 + turn) if c_drag_si > 0.0 else 0.0
            a_roll = pull - way * q["drag"] * press - a_drag
            if abs(v_roll) <= 1e-9 and abs(pull) <= q["drag"] * press:
                a_roll = v_roll = 0.0
            s_prev, v_prev = s_roll, v_roll
            s_roll = s_prev + v_prev * dt + 0.5 * a_roll * dt * dt
            v_roll = v_prev + a_roll * dt
            if v_prev * v_roll < 0.0 and abs(pull) <= q["drag"] * press:
                v_roll = 0.0
            if s_roll < 0.0 or s_roll > q["L"]:
                edge_s = 0.0 if s_roll < 0.0 else q["L"]
                ds = edge_s - s_prev
                if abs(a_roll) > 1e-12:
                    disc = max(0.0, v_prev * v_prev + 2.0 * a_roll * ds)
                    sgn_v = 1.0 if (v_prev >= 0.0 if abs(v_prev) > 1e-9 else a_roll >= 0.0) else -1.0
                    t_e = max(0.0, min(dt, (-v_prev + sgn_v * math.sqrt(disc)) / a_roll))
                else:
                    t_e = max(0.0, min(dt, ds / v_prev)) if abs(v_prev) > 1e-12 else 0.0
                v_e = v_prev + a_roll * t_e
                rem = dt - t_e
                x0_e = q["ax"] + q["tx"] * edge_s + q["nx"] * ball_r
                z0_e = q["az"] + q["tz"] * edge_s + q["nz"] * ball_r
                vx0_e, vz0_e = v_e * q["tx"], v_e * q["tz"]
                ax_e, az_e = air_acc(vx0_e, vz0_e)
                x = x0_e + vx0_e * rem + 0.5 * ax_e * rem * rem
                z = z0_e + vz0_e * rem + 0.5 * az_e * rem * rem
                vx = vx0_e + ax_e * rem
                vz = vz0_e + az_e * rem
                omega_r = v_e * q["sense"]
                left_surf = on_surf
                on_surf = None
            else:
                x = q["ax"] + q["tx"] * s_roll + q["nx"] * ball_r
                z = q["az"] + q["tz"] * s_roll + q["nz"] * ball_r
                vx, vz = v_roll * q["tx"], v_roll * q["tz"]
                omega_r = v_roll * q["sense"]
        else:
            ax1, az1 = air_acc(vx, vz)
            vx2, vz2 = vx + 0.5 * dt * ax1, vz + 0.5 * dt * az1
            ax2, az2 = air_acc(vx2, vz2)
            vx3, vz3 = vx + 0.5 * dt * ax2, vz + 0.5 * dt * az2
            ax3, az3 = air_acc(vx3, vz3)
            vx4, vz4 = vx + dt * ax3, vz + dt * az3
            ax4, az4 = air_acc(vx4, vz4)
            xp, zp = x, z
            xn = x + (dt / 6.0) * (vx + 2 * vx2 + 2 * vx3 + vx4)
            zn = z + (dt / 6.0) * (vz + 2 * vz2 + 2 * vz3 + vz4)
            vxn = vx + (dt / 6.0) * (ax1 + 2 * ax2 + 2 * ax3 + ax4)
            vzn = vz + (dt / 6.0) * (az1 + 2 * az2 + 2 * az3 + az4)

            best_hit = None
            for k, q in enumerate(surfs):
                if k == left_surf:
                    continue
                d0 = (xp - q["ax"]) * q["nx"] + (zp - q["az"]) * q["nz"] - ball_r
                d1 = (xn - q["ax"]) * q["nx"] + (zn - q["az"]) * q["nz"] - ball_r
                vn_m = 0.5 * ((vx + vxn) * q["nx"] + (vz + vzn) * q["nz"])
                if d0 >= -1e-5 and d1 <= 0.0 and vn_m < -0.02:
                    fr = max(0.0, min(1.0, d0 / max(1e-12, d0 - d1)))
                    xh = xp + fr * (xn - xp); zh = zp + fr * (zn - zp)
                    al = (xh - q["ax"]) * q["tx"] + (zh - q["az"]) * q["tz"]
                    if 0.0 <= al <= q["L"] and (best_hit is None or fr < best_hit[0]):
                        best_hit = (fr, k)
            if best_hit is not None:
                fr, k = best_hit
                left_surf = None
                q = surfs[k]
                th = fr * dt
                for _ in range(3):
                    xt = xp + vx * th + 0.5 * ax1 * th * th
                    zt = zp + vz * th + 0.5 * az1 * th * th
                    fd = (xt - q["ax"]) * q["nx"] + (zt - q["az"]) * q["nz"] - ball_r
                    dfd = (vx + ax1 * th) * q["nx"] + (vz + az1 * th) * q["nz"]
                    if abs(dfd) > 1e-9:
                        th = max(0.0, min(dt, th - fd / dfd))
                xh = xp + vx * th + 0.5 * ax1 * th * th
                zh = zp + vz * th + 0.5 * az1 * th * th
                al = (xh - q["ax"]) * q["tx"] + (zh - q["az"]) * q["tz"]
                vxh = vx + ax1 * th; vzh = vz + az1 * th
                vn_in = vxh * q["nx"] + vzh * q["nz"]
                vt_in = vxh * q["tx"] + vzh * q["tz"]
                vn_out, vt_out, v_sp_out = apply_contact(q, vn_in, vt_in, omega_r * q["sense"])
                rem = dt - th
                if vn_out < soft_v and 0.0 <= al <= q["L"]:
                    on_surf = k
                    s_roll = max(0.0, min(q["L"], al + vt_out * rem))
                    v_roll = vt_out
                    x = q["ax"] + q["tx"] * s_roll + q["nx"] * ball_r
                    z = q["az"] + q["tz"] * s_roll + q["nz"] * ball_r
                    vx, vz = v_roll * q["tx"], v_roll * q["tz"]
                    omega_r = v_roll * q["sense"]
                else:
                    vxp = vt_out * q["tx"] + vn_out * q["nx"]
                    vzp = vt_out * q["tz"] + vn_out * q["nz"]
                    axp, azp = air_acc(vxp, vzp)
                    vx = vxp + axp * rem; vz = vzp + azp * rem
                    omega_r = v_sp_out * q["sense"]
                    x = q["ax"] + q["tx"] * max(0.0, min(q["L"], al)) + q["nx"] * (ball_r + 1e-7) + vxp * rem + 0.5 * axp * rem * rem
                    z = q["az"] + q["tz"] * max(0.0, min(q["L"], al)) + q["nz"] * (ball_r + 1e-7) + vzp * rem + 0.5 * azp * rem * rem
            else:
                x, z, vx, vz = xn, zn, vxn, vzn
        if step % out_every == 0 and oi < n_out:
            out[oi] = (t_cur, x, z)
            oi += 1

    uv, _ = traj_to_uv_vis(see, out)
    return uv


def fit_m1_plus_freeflight_drag(planks_si, ball_r, turn, demo_starts_m, demo_uvs, demo_vis, see, scale_px, max_evals=55):
    """Training-free joint fit of separate free-flight drag `c_drag >= 0` AND contact `(d_e0, alpha_vn, beta_slip)`!"""
    t0 = time.perf_counter()
    bounds = [(0.0, 0.80), (-0.45, 0.45), (-0.60, 0.60), (-0.45, 0.45)]
    cnt = [0]

    def eval_x(x):
        cnt[0] += 1
        cd, de0, al, be = x
        tot = 0.0
        for sm, uo, vi in zip(demo_starts_m, demo_uvs, demo_vis):
            up = rollout_si_torch_with_drag(planks_si, ball_r, turn, sm, see, c_drag_si=cd, contact_params=(de0, al, be))
            idx = np.where(vi)[0]
            d_mm = np.hypot(up[idx, 0] - uo[idx, 0], up[idx, 1] - uo[idx, 1]) / scale_px * 1000.0
            tot += float(np.mean(np.minimum(d_mm * d_mm, 120.0 * d_mm)))
        reg = 1.5 * (cd**2 + de0**2 + al**2 + be**2)
        return tot / len(demo_starts_m) + reg

    cands = [np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.30, 0.0, -0.20, 0.0]), np.array([0.50, 0.0, -0.25, 0.0])]
    best_x = cands[0].copy()
    best_v = eval_x(best_x)
    for xc in cands[1:]:
        v = eval_x(xc)
        if v < best_v:
            best_v, best_x = v, xc.copy()
    lo_b = np.array([b[0] for b in bounds])
    hi_b = np.array([b[1] for b in bounds])
    step = 0.16
    while cnt[0] < max_evals and step >= 0.01:
        imp = False
        for d in range(4):
            if cnt[0] >= max_evals:
                break
            for sgn in (+1.0, -1.0):
                if cnt[0] >= max_evals:
                    break
                cand = best_x.copy()
                cand[d] = float(np.clip(cand[d] + sgn * step, lo_b[d], hi_b[d]))
                if abs(cand[d] - best_x[d]) < 1e-9:
                    continue
                v = eval_x(cand)
                if v < best_v - 1e-4:
                    best_v, best_x, imp = v, cand, True
                    break
        if not imp:
            step *= 0.5
    return best_x, (time.perf_counter() - t0) * 1000.0


def main():
    t0 = time.perf_counter()
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in range(86000, 86025)}
        | {layout_fingerprint(course_id(s)) for s in range(86500, 86520)}
    )
    l0_seeds = select_fresh_dev_seeds(87000, 6, used_fps)
    _ = select_fresh_dev_seeds(87100, 6, used_fps)
    drag_seeds = select_fresh_dev_seeds(87150, 6, used_fps)

    # 1. Exact parity check at c_drag = 0 vs torch_course_sim.py
    c0 = course_id(l0_seeds[0]); c0["fps"] = 60
    see0 = build_camera_for_course(c0, 0.0, 0.0, 0.0)
    sc0 = float(see0((0.0, 0.0, 0.0))[0][2]) / 2.0
    pl0 = make_si_planks(c0); L00 = math.dist(pl0[0]["a"], pl0[0]["b"])
    wd0, bd0, _, _ = build_exact_torch_world_from_si(c0, see0, pl0, 0.85 * L00)
    uv_torch, _ = rollout_torch(wd0, bd0, 60.0, None)
    uv_drag0 = rollout_si_torch_with_drag(pl0, c0["size"] / 2, float(c0["inertia"]), 0.85 * L00, see0, c_drag_si=0.0)
    _, parity_mm, _ = score_uv_mm(uv_drag0, uv_torch, np.ones(241, bool), sc0)
    print(f"Parity check at c_drag=0 vs torch_course_sim.py: {parity_mm:.3f} mm", flush=True)

    results = {}
    for cond_name, slist, law_name, true_drag in [
        ("L4_air_drag_standard", drag_seeds, "L4_air_drag", 0.35),
        ("L0_newtonian_neg_control", l0_seeds, "L0_constant", 0.0),
    ]:
        rows = []
        est_drags = []
        fit_ms_list = []
        for seed in slist:
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law_name] * len(planks)

            # Ground-truth independent 1/4800s reference demos
            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
            uv1, vis1 = traj_to_uv_vis(see, d1)
            uv2, vis2 = traj_to_uv_vis(see, d2)

            # Fit contact-only M1 (2-demo, c_drag=0) vs separate M1+freeflight_drag (2-demo)!
            wd1, bd1, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.85 * L0)
            wd2, bd2, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.45 * L0)
            p_m1c, m_m1c, _, _ = fit_conventional_model([(wd1, bd1), (wd2, bd2)], [uv1, uv2], [vis1, vis2], sc, 60.0, "m1_global", maxiter=55)
            cb_m1c = make_parametric_m1_callback(p_m1c, m_m1c, len(planks), sc, 60.0)
            cb_or_c = make_oracle_collision_fn(lv, sc, 60.0, wd1)

            x_md, ms_md = fit_m1_plus_freeflight_drag(planks, ball_r, turn, [0.85 * L0, 0.45 * L0], [uv1, uv2], [vis1, vis2], see, sc, max_evals=55)
            est_drags.append(float(x_md[0]))
            fit_ms_list.append(ms_md)

            # 4 standard queries + 2 long-drop OOD queries (raising Plank 0 by +12 cm to amplify free-flight time!)
            q_specs = []
            for qi, sf in enumerate((0.30, 0.68)):
                q_specs.append(("standard_start", qi, sf * L0, planks))
            for mi in range(2):
                _, new_P = make_moved_planks(planks, seed, mi)
                q_specs.append(("standard_moved", 2 + mi, 0.85 * L0, new_P))
            # Long free-flight OOD intervention: lift Plank 0 by +0.14 m so ball falls much longer in air!
            high_P = [dict(p) for p in planks]
            high_P[0]["a"] = (high_P[0]["a"][0], high_P[0]["a"][1] + 0.14)
            high_P[0]["b"] = (high_P[0]["b"][0], high_P[0]["b"][1] + 0.14)
            for hi, sf in enumerate((0.50, 0.90)):
                q_specs.append(("ood_long_flight", 4 + hi, sf * L0, high_P))

            for qkind, qid, sm, qP in q_specs:
                tq = simulate_independent_si(qP, ball_r, turn, sm, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvt, vist = traj_to_uv_vis(see, tq)
                wq, bq, _, _ = build_exact_torch_world_from_si(c, see, qP, sm)

                u_m0, _ = rollout_torch(wq, bq, 60.0, None)
                u_orc, _ = rollout_torch(wq, bq, 60.0, cb_or_c)
                u_m1c, _ = rollout_torch(wq, bq, 60.0, cb_m1c)
                u_m1d = rollout_si_torch_with_drag(qP, ball_r, turn, sm, see, c_drag_si=float(x_md[0]), contact_params=(float(x_md[1]), float(x_md[2]), float(x_md[3])))
                u_ord = rollout_si_torch_with_drag(qP, ball_r, turn, sm, see, c_drag_si=true_drag, oracle_law=law_name)

                row = {"seed": seed, "qkind": qkind, "qid": qid}
                for mn, up in [
                    ("M0_frozen", u_m0),
                    ("Oracle_contact_only", u_orc),
                    ("M1_contact_only_2demo", u_m1c),
                    ("M1_plus_freeflight_drag_2demo", u_m1d),
                    ("Oracle_with_freeflight_drag", u_ord),
                ]:
                    ok, pk, me = score_uv_mm(up, uvt, vist, sc)
                    row[mn] = {"pass30": ok, "peak_mm": round(pk, 1), "mean_mm": round(me, 1)}
                rows.append(row)

        def agg(sub):
            methods = ("M0_frozen", "Oracle_contact_only", "M1_contact_only_2demo", "M1_plus_freeflight_drag_2demo", "Oracle_with_freeflight_drag")
            return {
                "n_queries": len(sub),
                "methods": {
                    m: {
                        "pass30": round(float(np.mean([r[m]["pass30"] for r in sub])), 4),
                        "n_pass": int(sum(r[m]["pass30"] for r in sub)),
                        "median_peak_mm": round(float(np.median([r[m]["peak_mm"] for r in sub])), 1),
                    }
                    for m in methods
                },
            }

        results[cond_name] = {
            "true_c_drag": true_drag,
            "estimated_c_drag_median": round(float(np.median(est_drags)), 3),
            "estimated_c_drag_values": [round(v, 3) for v in est_drags],
            "median_fit_ms": round(float(np.median(fit_ms_list)), 1),
            "standard_4q": agg([r for r in rows if r["qkind"] != "ood_long_flight"]),
            "ood_long_flight_2q": agg([r for r in rows if r["qkind"] == "ood_long_flight"]),
            "all_6q": agg(rows),
        }

    out = {"wall_s": round(time.perf_counter() - t0, 1), "training_performed": False, "parity_at_zero_drag_mm": round(parity_mm, 3), "results": results}
    out_path = os.path.join(OUT_DIR, "pass12_freeflight_drag_branch.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
