"""Pass 3D: Genuinely Unfamiliar Geometry Family Holdout (`dev_unfamiliar`, 40 courses,
seeds 75000..75039) built in exact MuJoCo dt=1/38400!

Contains 3 structural geometry/material families NEVER present in train/cal/dev_id/dev_ood:
  - Family A (14 courses): 4-plank alternating zig-zag cascades (multi-bounce chains)
  - Family B (14 courses): Steep bounce-back rebounders (angle 20..32 deg reversing vx)
  - Family C (12 courses): Extreme material contrast (rubber e=0.72..0.88 vs dead felt e=0.10..0.22,
                           high drag 0.06..0.14) + wider ball sizes [0.028..0.068 m] + oblique cameras.
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_courses import (
    SETUP,
    layout_fingerprint,
    make_view,
    render_empty_bg,
    resample_truth_on_grid,
    simulate_track,
)


def course_unfamiliar(seed: int) -> dict:
    r = np.random.default_rng(seed)
    local_idx = (seed - 75000) % 40
    if local_idx < 14:
        family = "zigzag_4plank"
    elif local_idx < 28:
        family = "steep_rebound"
    else:
        family = "extreme_contrast"

    # Base ball & camera parameters
    if family == "extreme_contrast":
        size = float(r.uniform(0.028, 0.066))
        yaw = float(r.uniform(-11.0, 11.0))
        pitch = float(r.uniform(-7.0, 7.0))
        roll = float(r.uniform(-2.5, 2.5))
    else:
        size = float(r.uniform(0.034, 0.056))
        yaw = float(r.uniform(-6.0, 6.0))
        pitch = float(r.uniform(-4.0, 4.0))
        roll = float(r.uniform(-1.5, 1.5))

    inertia = 0.667 if r.random() < 0.35 else 0.4
    fps = int(r.choice([60, 120]))
    grip = float(r.uniform(0.35, 0.85))
    dist = float(r.uniform(2.5, 3.6))
    fov = float(r.uniform(34.0, 44.0))
    depth = float(r.uniform(0.14, 0.24))
    thick = float(r.uniform(0.016, 0.032))
    floor_z = float(r.uniform(-0.72, -0.58))

    def mat_params(extreme_hi=None):
        if family == "extreme_contrast":
            if extreme_hi is None:
                extreme_hi = r.random() < 0.5
            if extreme_hi:
                return float(r.uniform(0.72, 0.88)), float(r.uniform(0.002, 0.015)), (0.20, 0.55, 0.72)
            return float(r.uniform(0.10, 0.22)), float(r.uniform(0.06, 0.14)), (0.55, 0.26, 0.22)
        e_v = float(r.uniform(0.22, 0.78))
        d_v = float(r.uniform(0.004, 0.06))
        col = tuple(float(v) for v in r.uniform(0.25, 0.72, 3))
        return e_v, d_v, col

    planks = []
    if family == "zigzag_4plank":
        # 4 alternating ramps descending from z=+0.58 down to floor_z
        side = 1.0 if r.random() < 0.5 else -1.0
        z_cur = float(r.uniform(0.52, 0.62))
        x_edge = float(r.uniform(-0.10, 0.10))
        for k in range(4):
            L = float(r.uniform(0.34, 0.48))
            ang = math.radians(float(r.uniform(10.0, 19.0)))
            dx = L * math.cos(ang) * side
            dz = -L * math.sin(ang)
            if k == 0:
                a = (x_edge - dx, z_cur - dz)
                b = (x_edge, z_cur)
            else:
                # Catch ball coming off previous edge
                a = (x_edge - 0.18 * dx, z_cur - 0.18 * dz)
                b = (x_edge + 0.82 * dx, z_cur + 0.82 * dz)
                x_edge = b[0]
            e_v, d_v, col = mat_params()
            planks.append({"a": a, "b": b, "e": e_v, "drag": d_v, "thick": thick, "depth": depth, "colour": col})
            z_cur = b[1] - float(r.uniform(0.18, 0.27))
            side = -side
    elif family == "steep_rebound":
        # Top ramp drops ball onto a steep opposite-angled rebounder (22..32 deg), bouncing onto lower catcher
        side = 1.0 if r.random() < 0.5 else -1.0
        L0 = float(r.uniform(0.42, 0.56))
        ang0 = math.radians(float(r.uniform(11.0, 18.0)))
        b0 = (float(r.uniform(-0.08, 0.08)), float(r.uniform(0.32, 0.45)))
        a0 = (b0[0] - side * L0 * math.cos(ang0), b0[1] + L0 * math.sin(ang0))
        e0, d0, c0 = mat_params()
        planks.append({"a": a0, "b": b0, "e": e0, "drag": d0, "thick": thick, "depth": depth, "colour": c0})

        # Steep opposite-angled rebound plank
        L1 = float(r.uniform(0.36, 0.50))
        ang1 = math.radians(float(r.uniform(20.0, 32.0)))
        cx1 = b0[0] + side * float(r.uniform(0.20, 0.32))
        cz1 = b0[1] - float(r.uniform(0.24, 0.36))
        dx1 = 0.5 * L1 * math.cos(ang1)
        dz1 = 0.5 * L1 * math.sin(ang1)
        # Tilted UP toward incoming side so it bounces the ball back!
        a1 = (cx1 - side * dx1, cz1 - dz1)
        b1 = (cx1 + side * dx1, cz1 + dz1)
        e1, d1, c1 = float(r.uniform(0.45, 0.82)), float(r.uniform(0.005, 0.03)), (0.28, 0.48, 0.65)
        planks.append({"a": a1, "b": b1, "e": e1, "drag": d1, "thick": thick, "depth": depth, "colour": c1})

        # Lower catcher plank beneath top ramp
        L2 = float(r.uniform(0.45, 0.62))
        ang2 = math.radians(float(r.uniform(5.0, 14.0)))
        cx2 = b0[0] - side * float(r.uniform(0.18, 0.34))
        cz2 = cz1 - float(r.uniform(0.24, 0.34))
        dx2 = 0.5 * L2 * math.cos(ang2)
        dz2 = 0.5 * L2 * math.sin(ang2)
        a2 = (cx2 - side * dx2, cz2 + dz2)
        b2 = (cx2 + side * dx2, cz2 - dz2)
        e2, d2, c2 = mat_params()
        planks.append({"a": a2, "b": b2, "e": e2, "drag": d2, "thick": thick, "depth": depth, "colour": c2})
    else:
        # Extreme contrast 3-plank course
        side = 1.0 if r.random() < 0.5 else -1.0
        L0 = float(r.uniform(0.44, 0.58))
        ang0 = math.radians(float(r.uniform(11.0, 19.0)))
        b0 = (float(r.uniform(-0.10, 0.10)), float(r.uniform(0.36, 0.48)))
        a0 = (b0[0] - side * L0 * math.cos(ang0), b0[1] + L0 * math.sin(ang0))
        e0, d0, c0 = mat_params(extreme_hi=False)
        planks.append({"a": a0, "b": b0, "e": e0, "drag": d0, "thick": thick, "depth": depth, "colour": c0})

        L1 = float(r.uniform(0.40, 0.55))
        ang1 = math.radians(float(r.uniform(8.0, 18.0)))
        cx1 = b0[0] + side * float(r.uniform(0.16, 0.28))
        cz1 = b0[1] - float(r.uniform(0.24, 0.36))
        a1 = (cx1 - 0.5 * L1 * math.cos(ang1) * side, cz1 - 0.5 * L1 * math.sin(ang1))
        b1 = (cx1 + 0.5 * L1 * math.cos(ang1) * side, cz1 + 0.5 * L1 * math.sin(ang1))
        e1, d1, c1 = mat_params(extreme_hi=True)
        planks.append({"a": a1, "b": b1, "e": e1, "drag": d1, "thick": thick, "depth": depth, "colour": c1})

        L2 = float(r.uniform(0.44, 0.60))
        ang2 = math.radians(float(r.uniform(6.0, 16.0)))
        cx2 = b0[0] - side * float(r.uniform(0.10, 0.26))
        cz2 = cz1 - float(r.uniform(0.26, 0.36))
        a2 = (cx2 - 0.5 * L2 * math.cos(ang2) * side, cz2 + 0.5 * L2 * math.sin(ang2))
        b2 = (cx2 + 0.5 * L2 * math.cos(ang2) * side, cz2 - 0.5 * L2 * math.sin(ang2))
        e2, d2, c2 = mat_params(extreme_hi=False)
        planks.append({"a": a2, "b": b2, "e": e2, "drag": d2, "thick": thick, "depth": depth, "colour": c2})

    # Ensure floor sits cleanly below all planks
    min_z = min(min(p["a"][1], p["b"][1]) for p in planks)
    floor_z = min(floor_z, min_z - 0.16)
    ef, df, cf = mat_params()
    planks.append({"a": (-3.0, floor_z), "b": (3.0, floor_z), "e": ef, "drag": df, "thick": 0.04, "depth": 0.6, "colour": (0.36, 0.34, 0.32), "floor": True})

    # Re-orient plank 0 so a is always higher than b (matching SETUP.run convention!)
    if planks[0]["a"][1] < planks[0]["b"][1]:
        planks[0]["a"], planks[0]["b"] = planks[0]["b"], planks[0]["a"]

    return {
        "seed": seed,
        "regime": f"unfamiliar_{family}",
        "family": family,
        "planks": planks,
        "floor": floor_z,
        "size": size,
        "inertia": inertia,
        "grip": grip,
        "fps": fps,
        "camera": {
            "dist": dist, "fov": fov, "yaw": yaw, "pitch": pitch, "roll": roll,
            "look": (0.0, 0.5 * (planks[0]["a"][1] + floor_z)),
        },
        "ball_colour": tuple(float(v) for v in [r.uniform(0.65, 0.92), r.uniform(0.12, 0.35), r.uniform(0.12, 0.30)]),
        "wall_colour": tuple(float(v) for v in r.uniform(0.76, 0.90, 3)),
    }


def generate_unfamiliar_course(seed: int):
    c = course_unfamiliar(seed)
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.96))
    scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

    t_demo1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts_demo1 = simulate_track(c, see, t_demo1, track_seed=seed * 10 + 1)
    t_demo2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts_demo2 = simulate_track(c, see, t_demo2, track_seed=seed * 10 + 2)
    bg_rgba = render_empty_bg(c, see, half_res=True)

    r_q = np.random.default_rng(seed + 777)
    mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
    table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
    plank_ends = [ends(p) for p in P[:-1]]
    plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

    queries_obs, queries_tgt = [], []
    for q_idx, s_frac in enumerate((0.35, 0.65, 0.80)):
        t_q = SETUP.run(c, s_frac * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        uv_true, vis_true, t_end = resample_truth_on_grid(see, t_q)
        queries_obs.append({"qid": q_idx, "kind": "start", "share": s_frac, "start_px": [round(float(uv_true[0, 0]), 3), round(float(uv_true[0, 1]), 3)]})
        queries_tgt.append({"qid": q_idx, "kind": "start", "uv_true": uv_true.tolist(), "vis_true": vis_true.tolist(), "t_end": round(t_end, 4)})

    for m_idx in range(3):
        k = int(r_q.integers(0, len(P) - 1))
        a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
        m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
        d_vec = (b_arr - a_arr) / 2.0
        w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
        d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang), d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
        if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]):
            d_rot[1] = -0.05 * abs(d_rot[0])
        new_P = [dict(p) for p in P]
        new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
        t_q = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
        uv_true, vis_true, t_end = resample_truth_on_grid(see, t_q)
        queries_obs.append({"qid": 3 + m_idx, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
        queries_tgt.append({"qid": 3 + m_idx, "kind": "moved", "uv_true": uv_true.tolist(), "vis_true": vis_true.tolist(), "t_end": round(t_end, 4)})

    obs_pkg = {
        "seed": seed, "regime": c["regime"], "family": c["family"], "layout_fp": layout_fingerprint(c),
        "fps": c["fps"], "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
        "n_planks_geom": len(P) - 1, "points_demo1": pts_demo1, "points_demo2": pts_demo2,
        "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click,
        "queries": queries_obs,
    }
    tgt_pkg = {
        "seed": seed, "regime": c["regime"], "family": c["family"], "scale": scale,
        "true_planks": P, "true_grip": c["grip"], "true_inertia": c["inertia"], "queries": queries_tgt,
    }
    return obs_pkg, tgt_pkg, bg_rgba
