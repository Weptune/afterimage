"""Pass 11 (Workstream 3 Diagnostic): Isolate Stage-B Oracle & M1 Bottleneck on Fitted Geometry.

Stage B of `pass11_per_scene_headroom.py` revealed a critical finding:
  - In Stage A (exact geometry), `Oracle_same_backend` achieved 90.0% (L0/L1/L5) and 95.8% (L2).
  - In Stage B (fitted geometry from Newtonian `learnFilm()`), bolting the true law onto frozen
    `learnFilm()` dropped `Oracle_same_backend` to 27.8% (L0/L1/L5) and 0.0% (L2), BELOW `M0` (38.9%)!

This focused diagnostic tests WHY on the exact same 22 Stage-B courses by comparing:
  1. `M0_1demo`                : Frozen Newtonian `learnFilm()`
  2. `Oracle_frozen_nuisance`  : True contact law bolted onto `learnFilm()`'s distorted `(drag, bite, g_tilt)`
  3. `Oracle_clean_nuisance`   : True contact law on `learnFilm()`'s FITTED NOISY PLANK GEOMETRY `(a, b)`,
                                 with `learnFilm()`'s distorted `(drag, bite, g_tilt)` reset/co-corrected!
  4. `M1_joint_nuisance_2demo` : Observable-only conventional `M1` that jointly optimizes `(d_e0, alpha_vn,
                                 beta_slip)` TOGETHER WITH kinematic nuisance `(drag_scale, g_tilt)` on Demo 1+2!

No neural training; executes in ~30-60s and quantifies the exact Stage-B kinematic-distortion mechanism.
"""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_per_scene_headroom import (
    JS_FIT_STAGE_B,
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
from sim_courses import course_id, layout_fingerprint, render_empty_bg, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")


def apply_kinematic_reset(world_dict: dict, px_fit: float, rate: float, true_grip: float = 0.55, true_drag_map: dict = None, tilt_rad: float = 0.0, reset_bite: bool = True):
    """Keep `learnFilm()`'s fitted noisy plank geometry `(a, b)` untouched, but undo its distorted
    Newtonian kinematic absorption (`drag`, `bite`, `g_tilt`) using true per-plank drag where mapped!
    """
    w = copy.deepcopy(world_dict)
    g_mag = math.hypot(w["g"][0], w["g"][1])
    w["g"] = [g_mag * math.sin(tilt_rad), g_mag * math.cos(tilt_rad)]
    if reset_bite:
        w["bite"] = 1.0
        w["grip"] = float(true_grip)
    for si, s in enumerate(w["surfaces"]):
        if true_drag_map and si in true_drag_map:
            s["drag"] = float(true_drag_map[si])
    return w


def fit_m1_joint_kinematics(demo_wb: list, demo_uv: list, demo_vis: list, px_fit: float, rate: float, maxiter: int = 65):
    """Observable-only joint fit of (d_e0, alpha_vn, beta_slip, log_drag_scale, g_tilt_rad) on Demo 1+2!"""
    n_surfs = len(demo_wb[0][0]["surfaces"])
    bounds = [(-0.45, 0.45), (-0.60, 0.60), (-0.45, 0.45), (-1.4, 0.6), (-0.04, 0.04)]
    eval_cnt = [0]

    def eval_x(x):
        eval_cnt[0] += 1
        d_e0, alpha, beta, log_ds, tilt = x
        ds = math.exp(log_ds)
        cb = make_parametric_m1_callback(np.array([d_e0, alpha, beta]), "global", n_surfs, px_fit, rate)
        tot = 0.0
        for (wd, bd), uo, vi in zip(demo_wb, demo_uv, demo_vis):
            w_mod = copy.deepcopy(wd)
            g_mag = math.hypot(w_mod["g"][0], w_mod["g"][1])
            w_mod["g"] = [g_mag * math.sin(tilt), g_mag * math.cos(tilt)]
            w_mod["bite"] = 1.0
            for s in w_mod["surfaces"]:
                s["drag"] = max(0.002, min(0.12, s["drag"] * ds))
            up, _ = rollout_torch(w_mod, bd, rate, cb)
            idx = np.where(vi)[0]
            if len(idx) == 0:
                continue
            d_mm = np.hypot(up[idx, 0] - uo[idx, 0], up[idx, 1] - uo[idx, 1]) / px_fit * 1000.0
            tot += float(np.mean(np.minimum(d_mm * d_mm, 120.0 * d_mm)))
        reg = 1.5 * (d_e0**2 + alpha**2 + beta**2) + 0.5 * (log_ds**2) + 20.0 * (tilt**2)
        return tot / max(1, len(demo_uv)) + reg

    cands = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.15, -0.40, -0.10, -0.6, 0.0]),
        np.array([-0.15, +0.30, +0.12, -0.3, 0.0]),
    ]
    best_x = cands[0].copy()
    best_v = eval_x(best_x)
    for xc in cands[1:]:
        v = eval_x(xc)
        if v < best_v:
            best_v, best_x = v, xc.copy()
    lo_b = np.array([b[0] for b in bounds])
    hi_b = np.array([b[1] for b in bounds])
    steps = np.array([0.16, 0.16, 0.12, 0.35, 0.015])
    while eval_cnt[0] < maxiter and steps[0] >= 0.02:
        imp = False
        for d in range(len(bounds)):
            if eval_cnt[0] >= maxiter:
                break
            for sgn in (+1.0, -1.0):
                if eval_cnt[0] >= maxiter:
                    break
                cand = best_x.copy()
                cand[d] = float(np.clip(cand[d] + sgn * steps[d], lo_b[d], hi_b[d]))
                if abs(cand[d] - best_x[d]) < 1e-9:
                    continue
                v = eval_x(cand)
                if v < best_v - 1e-4:
                    best_v, best_x, imp = v, cand, True
                    break
        if not imp:
            steps *= 0.5
    return best_x


def main():
    t0 = time.perf_counter()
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

    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_sbdiag_")
    js_path = os.path.join(HERE, "_tmp_p11_sbdiag.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_FIT_STAGE_B)
        man = []
        meta = {}
        for idx, (grp, law, seed) in enumerate(specs):
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            lv = [law] * len(planks)
            d1 = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), 0.85 * L0, lv)
            d2 = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), 0.45 * L0, lv)
            uv1, vis1 = traj_to_uv_vis(see, d1)
            uv2, vis2 = traj_to_uv_vis(see, d2)

            t480 = np.linspace(0.0, 4.0, 1921)
            d1_480 = np.column_stack([t480, np.interp(t480, d1[:, 0], d1[:, 1]), np.interp(t480, d1[:, 0], d1[:, 2])])
            pts1 = simulate_track(c, see, d1_480, track_seed=seed * 13 + idx)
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
                tq = simulate_independent_si(planks, c["size"] / 2, float(c["inertia"]), sf * L0, lv)
                uvq, visq = traj_to_uv_vis(see, tq)
                q_obs.append({"kind": "start", "start_px": [round(float(uvq[0, 0]), 3), round(float(uvq[0, 1]), 3)]})
                q_tgt.append((uvq, visq))
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, c["size"] / 2, float(c["inertia"]), 0.85 * L0, lv)
                uvq, visq = traj_to_uv_vis(see, tq)
                q_obs.append({"kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv])})
                q_tgt.append((uvq, visq))

            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "pts1": pts1, "plank_ends": pe, "plank_clicks": pc, "table_click": tc,
                "demo_starts_px": [[round(float(uv1[0, 0]), 3), round(float(uv1[0, 1]), 3)], [round(float(uv2[0, 0]), 3), round(float(uv2[0, 1]), 3)]],
                "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            key = f"{grp}|{law}|{seed}"
            man.append({"key": key, "obs_file": obs_f, "bg_file": bg_f})
            meta[key] = {"c": c, "sc": sc, "planks": planks, "uv1": uv1, "vis1": vis1, "uv2": uv2, "vis2": vis2, "q_tgt": q_tgt}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        subprocess.run(["node", js_path, tmp_dir], check=True)
        fits = {r["key"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        rows = []
        distortion_stats = {}
        for grp, law, seed in specs:
            key = f"{grp}|{law}|{seed}"
            fo = fits[key]; m = meta[key]
            if not fo.get("fit_ok"):
                for qi in range(4):
                    rows.append({"group": grp, "law": law, "seed": seed, "qid": qi, "M0": False, "OrFrozen": False, "OrCleanNuisance": False, "M1Joint": False})
                continue
            rate, px_fit = float(fo["rate"]), float(fo["px"])
            dw1, dw2 = fo["demo_worlds"][0], fo["demo_worlds"][1]
            n_s = len(dw1["world"]["surfaces"])

            # Record how much learnFilm distorted drag, bite, and gravity tilt on this law!
            g0 = dw1["world"]["g"]
            g_tilt_deg = abs(math.degrees(math.atan2(g0[0], g0[1])))
            drag_ratio = float(np.mean([s["drag"] / 0.018 for s in dw1["world"]["surfaces"]]))
            bite_dev = abs(float(dw1["world"]["bite"]) - 1.0)
            distortion_stats.setdefault(law, []).append((g_tilt_deg, drag_ratio, bite_dev))

            tmap = {}
            dmap = {}
            for ok_i, fs_i in enumerate(fo.get("same_planks") or []):
                if fs_i is not None and ok_i < len(m["planks"]):
                    tmap[int(fs_i)] = float(m["planks"][ok_i]["e"])
                    dmap[int(fs_i)] = float(m["planks"][ok_i]["drag"])
            for si, so in enumerate(dw1["world"]["surfaces"]):
                if si not in tmap and so.get("long", 0) > 640:
                    tmap[si] = float(m["planks"][-1]["e"])
                    dmap[si] = float(m["planks"][-1]["drag"])

            # Fit M1 jointly with (drag_scale, g_tilt) on noisy Demo 1+2
            rn = np.random.default_rng(seed * 41 + 7)
            u1n = m["uv1"] + rn.normal(0.0, 0.25, m["uv1"].shape)
            u2n = m["uv2"] + rn.normal(0.0, 0.25, m["uv2"].shape)
            x_joint = fit_m1_joint_kinematics([(dw1["world"], dw1["begin"]), (dw2["world"], dw2["begin"])], [u1n, u2n], [m["vis1"], m["vis2"]], px_fit, rate, maxiter=65)
            cb_mj = make_parametric_m1_callback(x_joint[:3], "global", n_s, px_fit, rate)

            for qi in range(4):
                qw = fo["query_worlds"][qi]
                uvt, vist = m["q_tgt"][qi]
                if qw is None:
                    rows.append({"group": grp, "law": law, "seed": seed, "qid": qi, "M0": False, "OrFrozen": False, "OrCleanNuisance": False, "M1Joint": False})
                    continue
                # 1. M0
                u_m0, _ = rollout_torch(qw["world"], qw["begin"], rate, None)
                ok_m0, _, _ = score_uv_mm(u_m0, uvt, vist, m["sc"])
                # 2. Oracle on frozen distorted learnFilm nuisances
                cb_of = make_oracle_collision_fn([law] * n_s, px_fit, rate, qw["world"], true_base_e_map=tmap)
                u_of, _ = rollout_torch(qw["world"], qw["begin"], rate, cb_of)
                ok_of, _, _ = score_uv_mm(u_of, uvt, vist, m["sc"])
                # 3. Oracle keeping learnFilm's fitted noisy plank (a,b), but undoing distorted (drag, bite, g_tilt)!
                w_cl = apply_kinematic_reset(qw["world"], px_fit, rate, true_grip=float(m["c"]["grip"]), true_drag_map=dmap, tilt_rad=0.0, reset_bite=True)
                cb_oc = make_oracle_collision_fn([law] * n_s, px_fit, rate, w_cl, true_base_e_map=tmap)
                u_oc, _ = rollout_torch(w_cl, qw["begin"], rate, cb_oc)
                ok_oc, _, _ = score_uv_mm(u_oc, uvt, vist, m["sc"])
                # 4. Observable-only M1 joint kinematic + contact fit
                w_mj = copy.deepcopy(qw["world"])
                g_mag = math.hypot(w_mj["g"][0], w_mj["g"][1])
                w_mj["g"] = [g_mag * math.sin(float(x_joint[4])), g_mag * math.cos(float(x_joint[4]))]
                w_mj["bite"] = 1.0
                for s in w_mj["surfaces"]:
                    s["drag"] = max(0.002, min(0.12, s["drag"] * math.exp(float(x_joint[3]))))
                u_mj, _ = rollout_torch(w_mj, qw["begin"], rate, cb_mj)
                ok_mj, _, _ = score_uv_mm(u_mj, uvt, vist, m["sc"])

                rows.append({"group": grp, "law": law, "seed": seed, "qid": qi, "M0": ok_m0, "OrFrozen": ok_of, "OrCleanNuisance": ok_oc, "M1Joint": ok_mj})

        out = {"wall_s": round(time.perf_counter() - t0, 1), "learnfilm_distortion_by_law": {}, "groups": {}}
        for law, vals in distortion_stats.items():
            arr = np.array(vals)
            out["learnfilm_distortion_by_law"][law] = {
                "mean_g_tilt_deg": round(float(arr[:, 0].mean()), 2),
                "mean_drag_ratio_vs_true": round(float(arr[:, 1].mean()), 2),
                "mean_bite_dev_from_1": round(float(arr[:, 2].mean()), 3),
            }
        for grp in ("core_matched", "unseen_nonlinear_law"):
            gr = [r for r in rows if r["group"] == grp]
            units = sorted({(r["seed"], r["law"]) for r in gr})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in gr])
            y_oc = np.array([r["OrCleanNuisance"] for r in gr], float)
            y_mj = np.array([r["M1Joint"] for r in gr], float)
            boot = course_bootstrap_ci(y_oc, y_mj, cidx, n_boot=4000, seed=42)
            out["groups"][grp] = {
                "n_queries": len(gr),
                "M0": round(float(np.mean([r["M0"] for r in gr])), 4),
                "M1Joint": round(float(np.mean([r["M1Joint"] for r in gr])), 4),
                "OrFrozen": round(float(np.mean([r["OrFrozen"] for r in gr])), 4),
                "OrCleanNuisance": round(float(np.mean([r["OrCleanNuisance"] for r in gr])), 4),
                "headroom_clean_nuisance_vs_M1Joint_pp": round(100.0 * boot["diff"], 2),
                "ci95_pp": [round(100.0 * boot["ci95"][0], 2), round(100.0 * boot["ci95"][1], 2)],
                "by_law": {
                    lw: {k: round(float(np.mean([r[k] for r in gr if r["law"] == lw])), 4) for k in ("M0", "M1Joint", "OrFrozen", "OrCleanNuisance")}
                    for lw in sorted({r["law"] for r in gr})
                },
            }
        out_path = os.path.join(OUT_DIR, "pass11_stage_b_joint_diagnostic.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
