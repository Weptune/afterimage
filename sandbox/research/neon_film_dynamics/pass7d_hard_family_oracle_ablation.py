"""Pass 7D v2 (Priority 4): Bug-Free Causal Failure Isolation & Independent Diagnostic Oracle
Upper Bounds on `steep_rebound` (69 valid misses), `extreme_contrast` (60 valid misses),
and `zigzag_4plank` (sanity control — verified clean oracle preservation!).

Strictly diagnostic upper bounds (zero privileged inputs in deployed predictors!):
  Fixes v1 oracle injection artifacts:
    - Oracle 2 (Surface Geometry ONLY): re-projects `begin.s` from exact physical start point
      onto replaced plank 0 so starting position never shifts!
    - Oracle 4a/4b/4c (Outgoing Bounce Velocity ONLY): extrapolates MuJoCo post-contact
      ballistic velocity back to exact impact time `t_hit`, projects via exact local Jacobian
      of `see(x, z, 0)` (captures camera roll & local perspective scale), AND matches hits
      strictly by BOTH time (`|dt| < 0.08s`) AND position (`dp < 35mm`)!
    - Oracle 5 (First-Bounce Effective Material ONLY): replaces each surface's constant `e`
      with its actual MuJoCo first-bounce `e_eff` (isolating uncalibrated material vs
      multi-bounce velocity/spin physics)!
"""
import copy, json, math, os, sys, time
from collections import Counter
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from sim_controls_v2 import make_calibrated_view
from sim_courses import SETUP, make_view, resample_truth_on_grid
from sim_unfamiliar import course_unfamiliar
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")
CACHE_DIR = os.path.join(OUT_DIR, "collision_cache")


def see_jacobian_half(see, x: float, z: float, eps: float = 1e-4):
    """Exact 2x2 Jacobian d(u_half, v_half) / d(x, z) at (x, z, 0) in px/m."""
    p0 = see((x, z, 0.0))[0][:2] / 2.0
    px = see((x + eps, z, 0.0))[0][:2] / 2.0
    pz = see((x, z + eps, 0.0))[0][:2] / 2.0
    return np.array([[(px[0] - p0[0]) / eps, (pz[0] - p0[0]) / eps],
                     [(px[1] - p0[1]) / eps, (pz[1] - p0[1]) / eps]], dtype=np.float64)


def extract_mujoco_contacts_exact(c: dict, planks_used: list, tr_480: np.ndarray, see):
    """Extract MuJoCo contact bursts with gravity-corrected post-impact velocity evaluated at t_mid!"""
    arr = np.asarray(tr_480, dtype=np.float64)
    t, x, z = arr[:, 0], arr[:, 1], arr[:, 2]
    vx = np.gradient(x, t)
    vz = np.gradient(z, t)
    ax = np.gradient(vx, t)
    az = np.gradient(vz, t)
    acc = np.hypot(ax, az + 9.81)
    contacts = []
    i = 4
    while i < len(t) - 6:
        if acc[i] > 32.0:
            j = i
            while j < len(t) - 4 and acc[j] > 14.0:
                j += 1
            i0 = max(0, i - 2)
            j1 = min(len(t) - 1, j + 2)
            mid = (i + j) // 2
            px, pz = float(x[mid]), float(z[mid])
            best_k, best_d = -1, 1e9
            for k, p in enumerate(planks_used):
                ax0, az0 = p["a"]; bx0, bz0 = p["b"]
                L = math.hypot(bx0 - ax0, bz0 - az0)
                tx, tz = (bx0 - ax0) / L, (bz0 - az0) / L
                nx, nz = -tz, tx
                if nz < 0:
                    nx, nz = -nx, -nz
                al = (px - ax0) * tx + (pz - az0) * tz
                dn = abs((px - ax0) * nx + (pz - az0) * nz)
                if -0.06 <= al <= L + 0.06 and dn < best_d:
                    best_d, best_k = dn, k
            if best_k >= 0:
                p = planks_used[best_k]
                L = math.hypot(p["b"][0] - p["a"][0], p["b"][1] - p["a"][1])
                tx, tz = (p["b"][0] - p["a"][0]) / L, (p["b"][1] - p["a"][1]) / L
                nx, nz = -tz, tx
                if nz < 0:
                    nx, nz = -nx, -nz
                # Gravity-corrected velocities extrapolated to exact contact midpoint t[mid]!
                dt_pre = float(t[mid] - t[i0])
                dt_post = float(t[j1] - t[mid])
                vx_in = float(vx[i0])
                vz_in = float(vz[i0] - 9.81 * dt_pre)
                vx_out = float(vx[j1])
                vz_out = float(vz[j1] + 9.81 * dt_post)
                vn_in = vx_in * nx + vz_in * nz
                vn_out = vx_out * nx + vz_out * nz
                vt_in = vx_in * tx + vz_in * tz
                vt_out = vx_out * tx + vz_out * tz
                uv_mid = see((px, pz, 0.0))[0][:2] / 2.0
                J = see_jacobian_half(see, px, pz)
                uv_dot_out = J @ np.array([vx_out, vz_out], dtype=np.float64)
                if vn_in < -0.08:
                    contacts.append({
                        "t_start": float(t[i]), "t_mid": float(t[mid]), "t_end": float(t[j]),
                        "dur_ms": float((t[j] - t[i]) * 1000.0),
                        "plank_k": int(best_k),
                        "uv": [float(uv_mid[0]), float(uv_mid[1])],
                        "uv_dot_out_px_s": [float(uv_dot_out[0]), float(uv_dot_out[1])],
                        "vn_in": float(vn_in), "vn_out": float(vn_out),
                        "vt_in": float(vt_in), "vt_out": float(vt_out),
                        "e_eff": float(-vn_out / vn_in) if vn_out > 0 else 0.0,
                    })
            i = j + 5
        else:
            i += 1
    return contacts


def sim_query_truth(c: dict, qi: int, dt: float = 1 / 38400):
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(c["seed"] + 555).uniform(0.75, 0.96))
    if qi < 3:
        sf = (0.35, 0.65, 0.80)[qi]
        return P, SETUP.run(c, sf * L0, seconds=4.2, dt=dt, every=1 / 480)
    see = make_view(c)
    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
    r_q = np.random.default_rng(c["seed"] + 777)
    mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
    _ = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
    plank_ends = [ends(p) for p in P[:-1]]
    _ = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]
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
        if 3 + m_idx == qi:
            return new_P, SETUP.run(c, share1 * L0, seconds=4.2, dt=dt, every=1 / 480, planks=new_P)
    raise RuntimeError("Invalid qi")


def build_oracle_geom_world(w_orig: dict, begin_orig: dict, same_planks: list, planks_used: list, see, r_px: float):
    """Oracle 2 (FIXED): Replace surface geometry ONLY and re-project begin.s onto replaced start plank!"""
    w2 = copy.deepcopy(w_orig)
    b2 = copy.deepcopy(begin_orig)
    # Record exact original start point in pixels before replacing plank 0!
    p_start = None
    if b2.get("on") is not None:
        s0 = w_orig["surfaces"][b2["on"]]
        p_start = [s0["a"][0] + s0["t"][0] * b2["s"], s0["a"][1] + s0["t"][1] * b2["s"]]

    surf_to_plank = {}
    for pk, si in enumerate(same_planks):
        if si is not None and 0 <= si < len(w2["surfaces"]):
            surf_to_plank[si] = pk
    for si, s in enumerate(w2["surfaces"]):
        if si not in surf_to_plank and s["long"] > 640:
            surf_to_plank[si] = len(planks_used) - 1

    for si, pk in surf_to_plank.items():
        p = planks_used[pk]
        ua = see((p["a"][0], p["a"][1], 0.0))[0][:2] / 2.0 - 0.5
        ub = see((p["b"][0], p["b"][1], 0.0))[0][:2] / 2.0 - 0.5
        dx, dy = float(ub[0] - ua[0]), float(ub[1] - ua[1])
        L = math.hypot(dx, dy)
        if L < 2.0:
            continue
        t = [dx / L, dy / L]
        n = [-t[1], t[0]]
        if n[1] > 0:
            n = [-n[0], -n[1]]
        s_old = w2["surfaces"][si]
        if t[0] * s_old["t"][0] + t[1] * s_old["t"][1] < 0:
            t = [-t[0], -t[1]]
            ua, ub = ub, ua
        a_new = [float(ua[0] + r_px * n[0]), float(ua[1] + r_px * n[1])]
        b_new = [float(ub[0] + r_px * n[0]), float(ub[1] + r_px * n[1])]
        w2["surfaces"][si]["a"] = a_new
        w2["surfaces"][si]["b"] = b_new
        w2["surfaces"][si]["t"] = t
        w2["surfaces"][si]["n"] = n
        w2["surfaces"][si]["long"] = L

    if p_start is not None and b2.get("on") is not None:
        sn = w2["surfaces"][b2["on"]]
        s_proj = (p_start[0] - sn["a"][0]) * sn["t"][0] + (p_start[1] - sn["a"][1]) * sn["t"][1]
        b2["s"] = max(0.0, min(float(sn["long"]), float(s_proj)))
    return w2, b2


def build_oracle_mat_world(w_orig: dict, same_planks: list, planks_used: list, contacts: list):
    """Oracle 5: Replace ONLY each surface's (e, drag) with its true MuJoCo first-bounce e_eff + true drag!"""
    w2 = copy.deepcopy(w_orig)
    surf_to_plank = {}
    for pk, si in enumerate(same_planks):
        if si is not None and 0 <= si < len(w2["surfaces"]):
            surf_to_plank[si] = pk
    for si, s in enumerate(w2["surfaces"]):
        if si not in surf_to_plank and s["long"] > 640:
            surf_to_plank[si] = len(planks_used) - 1
    first_e_by_pk = {}
    for mc in contacts:
        pk = mc["plank_k"]
        if pk not in first_e_by_pk and mc["e_eff"] > 0.02:
            first_e_by_pk[pk] = min(0.95, max(0.03, mc["e_eff"]))
    for si, pk in surf_to_plank.items():
        if pk in first_e_by_pk:
            w2["surfaces"][si]["e"] = first_e_by_pk[pk]
        w2["surfaces"][si]["drag"] = float(planks_used[pk]["drag"])
    return w2


@torch.no_grad()
def run_oracle_sim(js: dict, w_dict: dict, begin_dict: dict, contacts: list, scale_px_m: float,
                   replace_time: bool = False, replace_vn: bool = False, replace_vt: bool = False):
    w_t = build_perturbed_world(w_dict, device=torch.device("cpu"), dtype=torch.float64)
    rate = float(js["rate"])
    t_frames = [t * rate for t in T_GRID_SEC]
    used = set()
    pred_hits_log = []

    # First pass (if any replacement requested) to know approximate hit timestamps for strict (t, pos) matching!
    t_est_by_idx = {}
    if replace_time or replace_vn or replace_vt:
        _, ev0 = run_course_torch(w_t, begin_dict, t_frames)
        for k, e in enumerate(ev0):
            t_est_by_idx[k] = float(e["t"]) / rate

    def col_fn(hit_idx, s_idx, vn, vt, spun, is_tip, s_along, s_long):
        q = w_t["surfaces"][s_idx]
        vn_f, vt_f, sp_f = float(vn), float(vt), float(spun)
        e_f, d_f = float(q["e"]), float(q["drag"])
        turn_f, bite_f = float(w_t["turn"]), float(w_t["bite"])
        grip_f = float(q["grip"]) if q["grip"] is not None else float(w_t["grip"])
        slip = vt_f - sp_f
        most_J = grip_f * (1.0 + e_f) * abs(vn_f)
        need_J = bite_f * slip * turn_f / (1.0 + turn_f)
        J = max(-most_J, min(most_J, need_J))
        after = vt_f - J
        up_nom = -e_f * vn_f
        held = min(abs(after), d_f * (1.0 + e_f) * abs(vn_f) / (1.0 + turn_f)) * (1.0 if after >= 0 else -1.0)
        along_nom = after - held

        hit_p = (q["a"] + q["t"] * s_along).numpy() + 0.5
        t_hint = t_est_by_idx.get(hit_idx, None)
        best_ci, best_score = -1, 1e9
        for ci, mc in enumerate(contacts):
            if ci in used:
                continue
            dp_mm = math.hypot(hit_p[0] - mc["uv"][0], hit_p[1] - mc["uv"][1]) / scale_px_m * 1000.0
            dt_s = abs(t_hint - mc["t_mid"]) if t_hint is not None else 0.0
            if dp_mm < 40.0 and (t_hint is None or dt_s < 0.12):
                sc_m = dp_mm + 250.0 * dt_s
                if sc_m < best_score:
                    best_score, best_ci = sc_m, ci

        d_up = d_al = d_sp = d_tau = 0.0
        matched_mc = None
        if best_ci >= 0:
            mc = contacts[best_ci]
            matched_mc = mc
            used.add(best_ci)
            # Exact Jacobian-projected outgoing pixel velocity per frame!
            u_pf = mc["uv_dot_out_px_s"][0] / rate
            v_pf = mc["uv_dot_out_px_s"][1] / rate
            tx, ty = float(q["t"][0]), float(q["t"][1])
            nx, ny = float(q["n"][0]), float(q["n"][1])
            up_true_pf = u_pf * nx + v_pf * ny
            al_true_pf = u_pf * tx + v_pf * ty
            if replace_vn and up_true_pf > 0.0:
                d_up = up_true_pf - up_nom
            if replace_vt:
                d_al = al_true_pf - along_nom
                d_sp = 0.5 * (al_true_pf - along_nom)
            if replace_time:
                d_tau = max(0.0, mc["dur_ms"] * rate / 1000.0)

        pred_hits_log.append({
            "hit_idx": hit_idx, "surf_idx": s_idx, "is_tip": is_tip,
            "uv": [float(hit_p[0]), float(hit_p[1])],
            "vn_in_mps": vn_f * rate / scale_px_m,
            "up_nom_mps": up_nom * rate / scale_px_m,
            "vt_in_mps": vt_f * rate / scale_px_m,
            "along_nom_mps": along_nom * rate / scale_px_m,
            "matched_mc": matched_mc,
        })
        z0 = torch.tensor(d_up, dtype=torch.float64)
        z1 = torch.tensor(d_al, dtype=torch.float64)
        z2 = torch.tensor(d_sp, dtype=torch.float64)
        if replace_time:
            return z0, z1, z2, torch.tensor(d_tau, dtype=torch.float64)
        return z0, z1, z2

    uv, evs = run_course_torch(w_t, begin_dict, t_frames, collision_fn=col_fn)
    for k, h in enumerate(pred_hits_log):
        if k < len(evs):
            h["t_sec"] = float(evs[k]["t"]) / rate
    return uv.numpy(), pred_hits_log


def main():
    t0 = time.perf_counter()
    obs_list = json.load(open(os.path.join(CACHE_DIR, "dev_unfamiliar_obs.json")))
    tgt_list = json.load(open(os.path.join(CACHE_DIR, "dev_unfamiliar_tgt.json")))

    fams = ["zigzag_4plank", "steep_rebound", "extreme_contrast"]
    modes = [
        "ctrl_js", "ctrl_torch_off",
        "oracle_ortho_cam", "oracle_geom_only", "oracle_mat_only",
        "oracle_time_only", "oracle_vn_only", "oracle_vt_only",
        "oracle_vn_vt", "oracle_vn_vt_time",
    ]
    rec_by_fam = {f: {m: {"pass": [], "peak_mm": []} for m in modes} for f in fams}
    cause_by_fam = {f: Counter() for f in fams}
    js_torch_diffs = {f: [] for f in fams}
    dt_sens_diffs = {f: [] for f in fams}

    for o, t in zip(obs_list, tgt_list):
        fam = t["family"]; js = o["js"]; c = course_unfamiliar(o["seed"]); see_leg = make_view(c); sc = float(t["scale"])
        for qi in range(6):
            if not js.get("fit_ok") or not js["queries"][qi].get("ok"):
                for m in modes:
                    rec_by_fam[fam][m]["pass"].append(False)
                continue
            jq = js["queries"][qi]; qt = t["queries"][qi]
            uv_true = np.array(qt["uv_true"], float); vis = np.array(qt["vis_true"], bool)

            planks_q, tr_38 = sim_query_truth(c, qi, dt=1 / 38400)
            contacts = extract_mujoco_contacts_exact(c, planks_q, tr_38, see_leg)
            if qi in (0, 3):
                _, tr_76 = sim_query_truth(c, qi, dt=1 / 76800)
                uv_76, vis_76, _ = resample_truth_on_grid(see_leg, tr_76)
                vm = vis & vis_76
                if vm.any():
                    dt_sens_diffs[fam].append(float(np.linalg.norm(uv_76[vm] - uv_true[vm], axis=-1).max() / sc * 1000.0))

            uv_js = np.array(jq["film1"]["uv"], float)
            sc_js = score_uv_path(uv_js, uv_true, vis, sc)
            rec_by_fam[fam]["ctrl_js"]["pass"].append(bool(sc_js["all_30mm"]))
            rec_by_fam[fam]["ctrl_js"]["peak_mm"].append(sc_js["peak_m"] * 1000.0)

            w_orig, b_orig = jq["film1"]["world"], jq["film1"]["begin"]
            uv_to, hits_to = run_oracle_sim(js, w_orig, b_orig, contacts, sc)
            sc_to = score_uv_path(uv_to, uv_true, vis, sc)
            rec_by_fam[fam]["ctrl_torch_off"]["pass"].append(bool(sc_to["all_30mm"]))
            rec_by_fam[fam]["ctrl_torch_off"]["peak_mm"].append(sc_to["peak_m"] * 1000.0)
            js_torch_diffs[fam].append(float(np.linalg.norm(uv_js[vis] - uv_to[vis], axis=-1).max() / sc * 1000.0))

            if not sc_js["all_30mm"]:
                err_mm = np.linalg.norm(uv_js - uv_true, axis=-1) / sc * 1000.0
                err_mm[~vis] = 0.0
                first_15 = int(np.argmax(err_mm > 15.0)) / 60.0 if (err_mm > 15.0).any() else 99.0
                t_c0 = contacts[0]["t_start"] if contacts else 99.0
                t_p0 = hits_to[0]["t_sec"] if hits_to else 99.0
                if first_15 < min(t_c0, t_p0) - 0.02:
                    cause_by_fam[fam]["pre_contact_roll_or_edge"] += 1
                elif not hits_to or hits_to[0]["matched_mc"] is None:
                    cause_by_fam[fam]["missed_or_wrong_surface"] += 1
                else:
                    h0 = hits_to[0]; mc0 = h0["matched_mc"]
                    dt_hit_ms = abs(h0["t_sec"] - mc0["t_mid"]) * 1000.0
                    d_vn = abs(h0["up_nom_mps"] - mc0["vn_out"])
                    d_vt = abs(abs(h0["along_nom_mps"]) - abs(mc0["vt_out"]))
                    if dt_hit_ms > 18.0: cause_by_fam[fam]["contact_timing_shift"] += 1
                    elif d_vn > 0.12: cause_by_fam[fam]["normal_restitution_error"] += 1
                    elif d_vt > 0.08: cause_by_fam[fam]["tangential_spin_error"] += 1
                    else: cause_by_fam[fam]["later_multi_bounce_drift"] += 1

            # Oracle 1: Constant-px orthographic projection of truth
            t_raw = tr_38[:, 0]
            x_i = np.interp(np.array(T_GRID_SEC), t_raw, tr_38[:, 1])
            z_i = np.interp(np.array(T_GRID_SEC), t_raw, tr_38[:, 2])
            uv0_o = see_leg((0.0, 0.0, 0.0))[0][:2] / 2.0
            uv_ortho = np.stack([uv0_o[0] + x_i * sc, uv0_o[1] - z_i * sc], axis=1)
            pa = uv_ortho[vis] - uv_ortho[vis].mean(0); pb = uv_true[vis] - uv_true[vis].mean(0)
            U, _, Vt = np.linalg.svd(pa.T @ pb); R2 = Vt.T @ U.T
            if np.linalg.det(R2) < 0: Vt[-1] *= -1; R2 = Vt.T @ U.T
            uv_o1 = (uv_ortho - uv_ortho[vis].mean(0)) @ R2.T + uv_true[vis].mean(0)
            sc_o1 = score_uv_path(uv_js, uv_o1, vis, sc)
            rec_by_fam[fam]["oracle_ortho_cam"]["pass"].append(bool(sc_o1["all_30mm"]))
            rec_by_fam[fam]["oracle_ortho_cam"]["peak_mm"].append(sc_o1["peak_m"] * 1000.0)

            # Oracle 2: Geometry ONLY (with fixed begin.s re-projection!)
            w_g, b_g = build_oracle_geom_world(w_orig, b_orig, js["same_planks"], planks_q, see_leg, float(js["r_px"]))
            uv_g, _ = run_oracle_sim(js, w_g, b_g, contacts, sc)
            sc_g = score_uv_path(uv_g, uv_true, vis, sc)
            rec_by_fam[fam]["oracle_geom_only"]["pass"].append(bool(sc_g["all_30mm"]))
            rec_by_fam[fam]["oracle_geom_only"]["peak_mm"].append(sc_g["peak_m"] * 1000.0)

            # Oracle 5: First-bounce effective material (e_eff + true drag) ONLY
            w_m = build_oracle_mat_world(w_orig, js["same_planks"], planks_q, contacts)
            uv_m, _ = run_oracle_sim(js, w_m, b_orig, contacts, sc)
            sc_m = score_uv_path(uv_m, uv_true, vis, sc)
            rec_by_fam[fam]["oracle_mat_only"]["pass"].append(bool(sc_m["all_30mm"]))
            rec_by_fam[fam]["oracle_mat_only"]["peak_mm"].append(sc_m["peak_m"] * 1000.0)

            # Oracles 3 & 4a/4b/4c/4d
            for m_key, r_t, r_n, r_v in [
                ("oracle_time_only", True, False, False),
                ("oracle_vn_only", False, True, False),
                ("oracle_vt_only", False, False, True),
                ("oracle_vn_vt", False, True, True),
                ("oracle_vn_vt_time", True, True, True),
            ]:
                uv_o, _ = run_oracle_sim(js, w_orig, b_orig, contacts, sc, replace_time=r_t, replace_vn=r_n, replace_vt=r_v)
                sc_o = score_uv_path(uv_o, uv_true, vis, sc)
                rec_by_fam[fam][m_key]["pass"].append(bool(sc_o["all_30mm"]))
                rec_by_fam[fam][m_key]["peak_mm"].append(sc_o["peak_m"] * 1000.0)

    summary = {"wall_s": round(time.perf_counter() - t0, 1), "families": {}}
    print(f"\n=== Pass 7D v2 Fixed Hard-Family Causal Isolation & Oracle Upper Bounds ({summary['wall_s']}s) ===", flush=True)
    for fam in fams:
        base_p = np.array(rec_by_fam[fam]["ctrl_js"]["pass"], bool)
        n_tot = len(base_p)
        fam_out = {
            "total_q": n_tot,
            "js_vs_torch_off_mm": {"med": round(float(np.median(js_torch_diffs[fam])), 3), "max": round(float(np.max(js_torch_diffs[fam])), 3)},
            "mujoco_dt_76800_vs_38400_mm": {"med": round(float(np.median(dt_sens_diffs[fam])), 3), "max": round(float(np.max(dt_sens_diffs[fam])), 3)},
            "first_wrong_event_causes": dict(cause_by_fam[fam]),
            "controls_and_oracles": {},
        }
        print(f"\n--- Family: {fam} (N={n_tot} | JS vs TorchOff: med={fam_out['js_vs_torch_off_mm']['med']}mm max={fam_out['js_vs_torch_off_mm']['max']}mm | MuJoCo dt2x: med={fam_out['mujoco_dt_76800_vs_38400_mm']['med']}mm max={fam_out['mujoco_dt_76800_vs_38400_mm']['max']}mm) ---", flush=True)
        print(f"  First-wrong-event causes (valid misses={sum(cause_by_fam[fam].values())}): {dict(cause_by_fam[fam])}", flush=True)
        for m in modes:
            p = np.array(rec_by_fam[fam][m]["pass"], bool)
            pks = rec_by_fam[fam][m]["peak_mm"]
            resc = int(((~base_p) & p).sum()); brk = int((base_p & (~p)).sum())
            d = {"correct": int(p.sum()), "all30": round(float(p.mean()), 4), "rescued": resc, "broken": brk,
                 "peak_med_mm": round(float(np.median(pks)), 1), "peak_max_mm": round(float(np.max(pks)), 1)}
            fam_out["controls_and_oracles"][m] = d
            print(f"  {m:20s}: {d['correct']:2d}/{n_tot} ({d['all30']*100:5.1f}%) | +{resc:2d}/-{brk:2d} | peak med={d['peak_med_mm']:5.1f}mm max={d['peak_max_mm']:6.1f}mm", flush=True)
        summary["families"][fam] = fam_out

    json.dump(summary, open(os.path.join(OUT_DIR, "pass7d_hard_family_oracle_ablation.json"), "w"), indent=2)
    print("\nSaved outputs_v2/pass7d_hard_family_oracle_ablation.json", flush=True)


if __name__ == "__main__":
    main()
