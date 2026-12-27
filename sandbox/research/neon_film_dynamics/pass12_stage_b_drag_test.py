"""Pass 12 (Breakthrough #2B — Training-Free): Stage-B Fitted-Geometry Free-Flight Drag Recovery
(`pass12_stage_b_drag_test.py`).

Tests whether our separate free-flight aerodynamic drag branch (`c_drag * |v| * v`) survives
Stage B (ZERO ground-truth geometry: surfaces & scale fitted from noisy 0.25 px observations via
`learnFilm()`, with distorted Newtonian nuisances reset and `c_drag >= 0` + contact `(d_e0, alpha_vn,
beta_slip)` + global scale-gravity factor `d_scale` jointly fit in SI space!).

Evaluates on the exact same 6 `L4_air_drag` courses (`true c_drag = 0.35 m^-1`) AND 6 `L0_constant`
Newtonian negative-control courses (`true c_drag = 0.0`, verifying zero false-drag hallucination even
under noisy fitted geometry!), across both standard queries (N=24) and OOD +14 cm long-flight drops (N=12).
ZERO neural training, ZERO ground-truth geometry!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    G_SI,
    JS_FIT_STAGE_B,
    make_moved_planks,
    make_si_planks,
    score_uv_mm,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from pass12_freeflight_drag_branch import rollout_si_torch_with_drag
from sim_courses import course_id, layout_fingerprint, render_empty_bg, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")


def fitted_world_to_si_planks(w_px: dict, px_fit: float, reset_physics: bool = True):
    """Convert pixel-space fitted centerline surfaces from `learnFilm()` into SI wood-top planks
    and a local orthographic pixel projector `see_fit` (ZERO ground-truth geometry!).
    """
    r_px = float(w_px["r"])
    planks_si = []
    for s in w_px["surfaces"]:
        ax, ay = float(s["a"][0]), float(s["a"][1])
        bx, by = float(s["b"][0]), float(s["b"][1])
        nx, ny = float(s["n"][0]), float(s["n"][1])
        # Centerline = top_edge + r_px * n_px  =>  top_edge = centerline - r_px * n_px
        tax, tay = ax - r_px * nx, ay - r_px * ny
        tbx, tby = bx - r_px * nx, by - r_px * ny
        planks_si.append({
            "a": (tax / px_fit, -tay / px_fit),
            "b": (tbx / px_fit, -tby / px_fit),
            "e": 0.50 if reset_physics else float(s["e"]),
            "drag": 0.02 if reset_physics else float(s["drag"]),
            "grip": 0.55 if reset_physics else float(w_px.get("grip", 0.55)),
        })

    def see_fit(pts):
        arr = np.asarray(pts, dtype=np.float64)
        single = arr.ndim == 1
        a2 = arr.reshape(1, -1) if single else arr
        u = a2[:, 0] * px_fit + 0.5
        v = -a2[:, 1] * px_fit + 0.5
        # traj_to_uv_vis divides see(...)[..., :2] by 2.0 (full-res -> half-res convention)
        out = np.column_stack([2.0 * u, 2.0 * v, np.full(len(a2), 2.0 * px_fit)])
        return out[0] if single else out

    return planks_si, see_fit, r_px / px_fit


def start_px_to_si_s(planks_si: list, start_px, px_fit: float, start_on: int = 0) -> float:
    p0 = planks_si[start_on]
    ax, az = p0["a"]
    bx, bz = p0["b"]
    L = math.hypot(bx - ax, bz - az)
    tx, tz = (bx - ax) / L, (bz - az) / L
    sx = (float(start_px[0]) - 0.5) / px_fit
    sz = -(float(start_px[1]) - 0.5) / px_fit
    s_from_a = max(0.0, min(L, (sx - ax) * tx + (sz - az) * tz))
    return (L - s_from_a) if bz <= az else s_from_a


def fit_stage_b_drag_and_contact(
    planks_si: list,
    ball_r_m: float,
    turn: float,
    demo_starts_m: list,
    demo_uvs: list,
    demo_vis: list,
    see_fit,
    px_fit: float,
    allow_drag: bool = True,
    max_evals: int = 85,
    start_on: int = 0,
):
    """Training-free joint coordinate pattern search on Stage-B fitted geometry over:
    `[c_drag, g_mult, d_e0, alpha_vn, beta_slip, d_drag_roll]`.
    Key Stage-B insight (verified in dbg_l4_stage_b): Newtonian `learnFilm()` shrinks `px_fit`
    by -2.1%..-7.4% to absorb air drag! Allowing `g_mult` (effective gravity/scale restoration)
    to co-vary with `c_drag >= 0` while preserving `learnFilm()`'s per-plank `e` breaks that
    Newtonian degeneracy cleanly!
    """
    t0 = time.perf_counter()
    bounds = [
        (0.0, 0.80) if allow_drag else (0.0, 0.0),
        (0.94, 1.12) if allow_drag else (0.94, 1.12),
        (-0.35, 0.35),
        (-0.60, 0.60),
        (-0.45, 0.45),
        (-0.025, 0.040),
    ]
    cnt = [0]

    def eval_x(x):
        cnt[0] += 1
        cd, gm, de0, al, be, d_dr = x
        # Scaling world coords by 1/gm with fixed pixel projector scales gravity by gm in pixel space!
        p_mod = [
            {
                **p,
                "a": (p["a"][0] / gm, p["a"][1] / gm),
                "b": (p["b"][0] / gm, p["b"][1] / gm),
                "drag": max(0.002, p["drag"] + d_dr),
            }
            for p in planks_si
        ]
        def see_scaled(pts):
            arr = np.asarray(pts, dtype=np.float64)
            single = arr.ndim == 1
            a2 = arr.reshape(1, -1) if single else arr
            u = a2[:, 0] * (px_fit * gm) + 0.5
            v = -a2[:, 1] * (px_fit * gm) + 0.5
            out = np.column_stack([2.0 * u, 2.0 * v, np.full(len(a2), 2.0 * px_fit * gm)])
            return out[0] if single else out
        tot = 0.0
        for sm, uo, vi in zip(demo_starts_m, demo_uvs, demo_vis):
            up = rollout_si_torch_with_drag(
                p_mod, ball_r_m / gm, turn, sm / gm, see_scaled,
                c_drag_si=cd, contact_params=(de0, al, be), start_on=start_on,
            )
            idx = np.where(vi)[0]
            d_mm = np.hypot(up[idx, 0] - uo[idx, 0], up[idx, 1] - uo[idx, 1]) / px_fit * 1000.0
            tot += float(np.mean(np.minimum(d_mm * d_mm, 120.0 * d_mm)))
        reg = 2.0 * (cd ** 2) + 80.0 * ((gm - 1.0) ** 2) + 2.0 * (de0 ** 2 + al ** 2 + be ** 2) + 60.0 * (d_dr ** 2)
        return tot / len(demo_starts_m) + reg

    cands = [
        np.array([0.0, 1.00, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 1.00, -0.15, 0.0, 0.0, 0.0]),
    ]
    if allow_drag:
        cands.extend([
            np.array([0.30, 1.04, 0.0, 0.0, 0.0, -0.01]),
            np.array([0.40, 1.06, 0.0, 0.0, 0.0, -0.015]),
        ])
    best_x = cands[0].copy()
    best_v = eval_x(best_x)
    for xc in cands[1:]:
        v = eval_x(xc)
        if v < best_v:
            best_v, best_x = v, xc.copy()

    lo_b = np.array([b[0] for b in bounds])
    hi_b = np.array([b[1] for b in bounds])
    steps = np.array([0.16 if allow_drag else 0.0, 0.03, 0.14, 0.16, 0.14, 0.012])
    active_dims = [d for d in range(6) if hi_b[d] > lo_b[d]]

    for _ in range(5):
        if cnt[0] >= max_evals:
            break
        improved_any = True
        while improved_any and cnt[0] < max_evals:
            improved_any = False
            for d in active_dims:
                if cnt[0] >= max_evals:
                    break
                for sgn in (+1.0, -1.0):
                    if cnt[0] >= max_evals:
                        break
                    cand = best_x.copy()
                    cand[d] = float(np.clip(cand[d] + sgn * steps[d], lo_b[d], hi_b[d]))
                    if abs(cand[d] - best_x[d]) < 1e-9:
                        continue
                    v = eval_x(cand)
                    if v < best_v - 1e-4:
                        best_v, best_x, improved_any = v, cand, True
                        break
        steps *= 0.5
    return best_x, (time.perf_counter() - t0) * 1000.0


def eval_stage_b_drag_rollout(planks_si, ball_r_m, turn, start_s_m, px_fit, x, oracle_law=None, start_on: int = 0):
    cd, gm, de0, al, be, d_dr = x
    p_mod = [
        {
            **p,
            "a": (p["a"][0] / gm, p["a"][1] / gm),
            "b": (p["b"][0] / gm, p["b"][1] / gm),
            "drag": max(0.002, p["drag"] + d_dr),
        }
        for p in planks_si
    ]
    def see_scaled(pts):
        arr = np.asarray(pts, dtype=np.float64)
        single = arr.ndim == 1
        a2 = arr.reshape(1, -1) if single else arr
        u = a2[:, 0] * (px_fit * gm) + 0.5
        v = -a2[:, 1] * (px_fit * gm) + 0.5
        out = np.column_stack([2.0 * u, 2.0 * v, np.full(len(a2), 2.0 * px_fit * gm)])
        return out[0] if single else out
    return rollout_si_torch_with_drag(
        p_mod, ball_r_m / gm, turn, start_s_m / gm, see_scaled,
        c_drag_si=cd, contact_params=None if oracle_law else (de0, al, be), oracle_law=oracle_law, start_on=start_on,
    )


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

    specs = (
        [("L4_air_drag_stage_b", "L4_air_drag", 0.35, s) for s in drag_seeds]
        + [("L0_neg_control_stage_b", "L0_constant", 0.0, s) for s in l0_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p12_sb_drag_")
    js_path = os.path.join(HERE, "_tmp_p12_sb_drag.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_FIT_STAGE_B)
        man, meta = [], {}
        for idx, (cname, law, true_drag, seed) in enumerate(specs):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law] * len(planks)

            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
            uv1, vis1 = traj_to_uv_vis(see, d1)
            uv2, vis2 = traj_to_uv_vis(see, d2)

            t480 = np.linspace(0.0, 4.0, 1921)
            d1_480 = np.column_stack([t480, np.interp(t480, d1[:, 0], d1[:, 1]), np.interp(t480, d1[:, 0], d1[:, 2])])
            pts1 = simulate_track(c, see, d1_480, track_seed=seed * 19 + idx)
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

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.30, 0.68)):
                tq = simulate_independent_si(planks, ball_r, turn, sf * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvq, visq = traj_to_uv_vis(see, tq)
                q_obs.append({"kind": "start", "start_px": [round(float(uvq[0, 0]), 3), round(float(uvq[0, 1]), 3)]})
                q_tgt.append(("standard_start", qi, uvq, visq, [float(uvq[0, 0]), float(uvq[0, 1])]))
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvq, visq = traj_to_uv_vis(see, tq)
                q_obs.append({"kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv])})
                q_tgt.append(("standard_moved", 2 + mi, uvq, visq, [float(uv1[0, 0]), float(uv1[0, 1])]))

            # OOD +14 cm high-drop intervention (move Plank 0 up by +0.14 m!)
            high_P = [dict(p) for p in planks]
            high_P[0]["a"] = (high_P[0]["a"][0], high_P[0]["a"][1] + 0.14)
            high_P[0]["b"] = (high_P[0]["b"][0], high_P[0]["b"][1] + 0.14)
            for hi, sf in enumerate((0.50, 0.90)):
                tq = simulate_independent_si(high_P, ball_r, turn, sf * L0, lv, air_drag_k=true_drag, dt=1.0 / 4800.0)
                uvq, visq = traj_to_uv_vis(see, tq)
                q_obs.append({"kind": "moved", "plank_idx": 0, "old_ends": ends(planks[0]), "new_ends": ends(high_P[0])})
                q_tgt.append(("ood_long_flight", 4 + hi, uvq, visq, [float(uvq[0, 0]), float(uvq[0, 1])]))

            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "pts1": pts1, "plank_ends": pe, "plank_clicks": pc, "table_click": tc,
                "demo_starts_px": [[float(uv1[0, 0]), float(uv1[0, 1])], [float(uv2[0, 0]), float(uv2[0, 1])]],
                "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            key = f"{cname}|{seed}"
            man.append({"key": key, "obs_file": obs_f, "bg_file": bg_f})
            meta[key] = {"cname": cname, "law": law, "true_drag": true_drag, "seed": seed, "sc": sc, "turn": turn, "uv1": uv1, "vis1": vis1, "uv2": uv2, "vis2": vis2, "q_tgt": q_tgt}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        fits = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        results = {}
        for cname in ("L4_air_drag_stage_b", "L0_neg_control_stage_b"):
            rows, est_drags, fit_ok_cnt = [], [], 0
            fit_ms_c, fit_ms_d = [], []
            for key, m in meta.items():
                if m["cname"] != cname:
                    continue
                fo = fits[key]
                if not fo.get("fit_ok"):
                    for qkind, qid, _, _, _ in m["q_tgt"]:
                        rows.append({
                            "seed": m["seed"], "qkind": qkind, "qid": qid,
                            "M0_learnFilm": {"pass30": False, "peak_mm": 999.0},
                            "M1_contact_only_stage_b": {"pass30": False, "peak_mm": 999.0},
                            "M1_plus_drag_stage_b": {"pass30": False, "peak_mm": 999.0},
                            "Oracle_with_drag_stage_b": {"pass30": False, "peak_mm": 999.0},
                        })
                    continue
                fit_ok_cnt += 1
                px_fit = float(fo["px"])
                w_base = fo["demo_worlds"][0]["world"]
                start_on_d = int(fo["demo_worlds"][0]["begin"]["on"])
                # Preserve learnFilm()'s per-plank `e` (do NOT wipe per-plank restitution to 0.50!)
                p_si_raw, see_fit, r_m = fitted_world_to_si_planks(w_base, px_fit, reset_physics=False)

                rn = np.random.default_rng(m["seed"] * 53 + 11)
                u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
                u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
                d_starts_m = [
                    start_px_to_si_s(p_si_raw, u1n[0], px_fit, start_on=start_on_d),
                    start_px_to_si_s(p_si_raw, u2n[0], px_fit, start_on=start_on_d),
                ]
                x_c, ms_c = fit_stage_b_drag_and_contact(p_si_raw, r_m, m["turn"], d_starts_m, [u1n, u2n], [m["vis1"], m["vis2"]], see_fit, px_fit, allow_drag=False, start_on=start_on_d)
                x_d, ms_d = fit_stage_b_drag_and_contact(p_si_raw, r_m, m["turn"], d_starts_m, [u1n, u2n], [m["vis1"], m["vis2"]], see_fit, px_fit, allow_drag=True, start_on=start_on_d)
                est_drags.append(float(x_d[0]))
                fit_ms_c.append(ms_c); fit_ms_d.append(ms_d)

                for qi, (qkind, qid, uvt, vist, spx) in enumerate(m["q_tgt"]):
                    qw = fo["query_worlds"][qi]
                    if qw is None:
                        rows.append({
                            "seed": m["seed"], "qkind": qkind, "qid": qid,
                            "M0_learnFilm": {"pass30": False, "peak_mm": 999.0},
                            "M1_contact_only_stage_b": {"pass30": False, "peak_mm": 999.0},
                            "M1_plus_drag_stage_b": {"pass30": False, "peak_mm": 999.0},
                            "Oracle_with_drag_stage_b": {"pass30": False, "peak_mm": 999.0},
                        })
                        continue
                    pq_raw, see_q, rq_m = fitted_world_to_si_planks(qw["world"], px_fit, reset_physics=False)
                    start_on_q = int(qw["begin"]["on"])
                    sm_q = start_px_to_si_s(pq_raw, spx, px_fit, start_on=start_on_q)

                    u_m0 = rollout_si_torch_with_drag(pq_raw, rq_m, m["turn"], sm_q, see_q, c_drag_si=0.0, start_on=start_on_q)
                    u_mc = eval_stage_b_drag_rollout(pq_raw, rq_m, m["turn"], sm_q, px_fit, x_c, start_on=start_on_q)
                    u_md = eval_stage_b_drag_rollout(pq_raw, rq_m, m["turn"], sm_q, px_fit, x_d, start_on=start_on_q)
                    # Oracle with true c_drag + true scale ratio sc/px_fit on Stage-B fitted geometry!
                    gm_true = float(m["sc"] / px_fit)
                    u_or = eval_stage_b_drag_rollout(pq_raw, rq_m, m["turn"], sm_q, px_fit, [m["true_drag"], gm_true, 0.0, 0.0, 0.0, 0.0], oracle_law=m["law"], start_on=start_on_q)

                    row = {"seed": m["seed"], "qkind": qkind, "qid": qid}
                    for mn, up in [
                        ("M0_learnFilm", u_m0),
                        ("M1_contact_only_stage_b", u_mc),
                        ("M1_plus_drag_stage_b", u_md),
                        ("Oracle_with_drag_stage_b", u_or),
                    ]:
                        ok, pk, _ = score_uv_mm(up, uvt, vist, m["sc"])
                        row[mn] = {"pass30": ok, "peak_mm": round(pk, 1)}
                    rows.append(row)

            def agg(sub):
                ms = ("M0_learnFilm", "M1_contact_only_stage_b", "M1_plus_drag_stage_b", "Oracle_with_drag_stage_b")
                cidx = np.array([r["seed"] for r in sub])
                y_d = np.array([r["M1_plus_drag_stage_b"]["pass30"] for r in sub], float)
                y_c = np.array([r["M1_contact_only_stage_b"]["pass30"] for r in sub], float)
                b = course_bootstrap_ci(y_d, y_c, cidx, n_boot=4000, seed=42)
                return {
                    "n_queries": len(sub),
                    "methods": {
                        mn: {
                            "pass30": round(float(np.mean([r[mn]["pass30"] for r in sub])), 4),
                            "n_pass": int(sum(r[mn]["pass30"] for r in sub)),
                            "median_peak_mm": round(float(np.median([r[mn]["peak_mm"] for r in sub])), 1),
                        }
                        for mn in ms
                    },
                    "gain_drag_vs_contact_only_pp": round(100.0 * b["diff"], 2),
                    "ci95_pp": [round(100.0 * b["ci95"][0], 2), round(100.0 * b["ci95"][1], 2)],
                }

            results[cname] = {
                "learnFilm_fit_ok": f"{fit_ok_cnt}/6",
                "true_c_drag": 0.35 if "L4" in cname else 0.0,
                "estimated_c_drag_median": round(float(np.median(est_drags)), 3) if est_drags else None,
                "estimated_c_drag_values": [round(v, 3) for v in est_drags],
                "median_fit_ms": {"contact_only": round(float(np.median(fit_ms_c)), 1), "with_drag": round(float(np.median(fit_ms_d)), 1)},
                "standard_4q": agg([r for r in rows if r["qkind"] != "ood_long_flight"]),
                "ood_long_flight_2q": agg([r for r in rows if r["qkind"] == "ood_long_flight"]),
                "all_6q": agg(rows),
            }

        out = {"wall_s": round(time.perf_counter() - t0, 1), "training_performed": False, "results": results}
        out_path = os.path.join(OUT_DIR, "pass12_stage_b_drag_test.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
