"""Development Opportunity & Causal Physics Audit for Meta-Afterimage (Requirements #1, #2, #4).

Runs BEFORE training any meta-planner to measure honestly:
1. Opportunity Gap on 50 dev scenes (separate select vs score renders so noise cannot manufacture a gain):
   - Best per-inspector placement (Oracle-Known-Inspector) vs. best single Universal placement across
     all 12 frozen inspectors (keeping inspectors that agree!).
   - Reports cost gap, missed jams (defect %), unnecessary rework %, and preferred-action reversal rate.
2. Exact Causal Mechanism Ablations (40 dev scenes each, measuring vis_s0 and vis_s1 on both states!):
   - Shadow Causality: exact same off-ray tower with MuJoCo `cast_shadows=True` vs `False`.
   - Background Distractor Causality: exact same behind-target tower with crimson band vs slate band.
   - Angle / Cue Sweep (`0..180 deg`) across ALL 12 inspectors + 50/50 uncertain handoff curve!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from mujoco_afterimage.env_meta_mj import (
    MetaMuJoCoBench,
    MetaObstacle,
    MetaScene,
    crop_connector_roi,
    project_feasible_meta,
    sample_meta_scene,
)
from mujoco_afterimage.inspector_zoo import (
    INSPECTOR_ZOO,
    TAU_READABLE,
    ZOO_BY_NAME,
    query_inspector,
    train_or_load_zoo,
)

PI_JAM = 0.25
C_DEFECT = 18.0
C_REWORK = 4.0
C_CHECK = 0.20
C_LOCK = 2.60
C_MOVE = 4.50
C_ROT = 0.45

OUT_DIR = Path("docs/evidence/meta-afterimage-dev")


def wrap_angle(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


def motion_cost(nom_yaw: float, new_yaw: float, nom_xy: np.ndarray, new_xy: np.ndarray) -> float:
    dm = float(np.linalg.norm(new_xy - nom_xy, axis=-1).sum())
    dr = abs(wrap_angle(new_yaw - nom_yaw)) / math.pi
    return C_MOVE * dm + C_ROT * dr


def build_shared_candidate_bank(scene: MetaScene) -> list[dict]:
    """Build exact shared bank of 26 realistic continuous placements for every inspector & method:
      - 4 camera-relative angles {0°, +45°, +85°, -85°} x 6 obstacle adjustments + Nominal + Mechanical Clamp.
    """
    eye = scene.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - scene.frag_y, eye[0] - scene.frag_x)
    d_cam = np.array([eye[0] - scene.frag_x, eye[1] - scene.frag_y], dtype=np.float64)
    d_cam /= max(1e-6, float(np.linalg.norm(d_cam)))
    p_cam = np.array([-d_cam[1], d_cam[0]], dtype=np.float64)

    d_lit = np.array([scene.light_pos[0] - scene.frag_x, scene.light_pos[1] - scene.frag_y], dtype=np.float64)
    d_lit /= max(1e-6, float(np.linalg.norm(d_lit)))
    p_lit = np.array([-d_lit[1], d_lit[0]], dtype=np.float64)

    M = len(scene.obstacles)
    nom_xy = np.array([[o.x, o.y] for o in scene.obstacles], dtype=np.float64)
    dims = np.array([[o.hx, o.hy, o.hz] for o in scene.obstacles], dtype=np.float64)

    def _slide_away(xy_in: np.ndarray, idx: int, axis_p: np.ndarray, dist: float) -> np.ndarray:
        xy = xy_in.copy()
        if idx >= M:
            return xy
        rel = xy[idx] - np.array([scene.frag_x, scene.frag_y])
        lat = float(np.dot(rel, axis_p))
        sgn = 1.0 if lat >= 0.0 else -1.0
        # Only slide if actually close to axis (<= 0.14 m)
        if abs(lat) < 0.145:
            need = max(0.0, dist - abs(lat))
            xy[idx] = xy[idx] + sgn * need * axis_p
        return xy

    obs_modes = []
    # 0: nominal
    obs_modes.append(("nom_obs", nom_xy.copy()))
    # 1: clear fg (14 cm from camera ray)
    xy_fg = project_feasible_meta((scene.frag_x, scene.frag_y), _slide_away(nom_xy, 0, p_cam, 0.15), dims)
    obs_modes.append(("clear_fg", xy_fg))
    # 2: clear shadow tower (15 cm from key-light ray)
    xy_sh = project_feasible_meta((scene.frag_x, scene.frag_y), _slide_away(nom_xy, 1, p_lit, 0.16), dims)
    obs_modes.append(("clear_sh", xy_sh))
    # 3: clear behind-target red-band tower (16 cm from camera ray)
    xy_bg = project_feasible_meta((scene.frag_x, scene.frag_y), _slide_away(nom_xy, 2, p_cam, 0.17), dims)
    obs_modes.append(("clear_bg", xy_bg))
    # 4: clear fg + shadow
    xy_fg_sh = project_feasible_meta((scene.frag_x, scene.frag_y), _slide_away(_slide_away(nom_xy, 0, p_cam, 0.15), 1, p_lit, 0.16), dims)
    obs_modes.append(("clear_fg_sh", xy_fg_sh))
    # 5: clear fg + bg_red
    xy_fg_bg = project_feasible_meta((scene.frag_x, scene.frag_y), _slide_away(_slide_away(nom_xy, 0, p_cam, 0.15), 2, p_cam, 0.17), dims)
    obs_modes.append(("clear_fg_bg", xy_fg_bg))
    # 6: clear ALL three (fg + shadow + bg_red)
    xy_all = project_feasible_meta(
        (scene.frag_x, scene.frag_y),
        _slide_away(_slide_away(_slide_away(nom_xy, 0, p_cam, 0.15), 1, p_lit, 0.16), 2, p_cam, 0.17),
        dims,
    )
    obs_modes.append(("clear_all", xy_all))

    cands = []
    # Exact nominal unlocked
    cands.append({
        "tag": "nominal", "yaw_deg": -1, "obs_mode": "nom_obs",
        "use_clamp": False, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy(),
        "motion_cost": 0.0,
    })
    for y_deg in (0, 45, 85, -85):
        yaw = wrap_angle(cam_dir + math.radians(y_deg))
        for om_name, oxy in obs_modes:
            cands.append({
                "tag": f"y{y_deg}_{om_name}",
                "yaw_deg": y_deg,
                "obs_mode": om_name,
                "use_clamp": False,
                "frag_yaw": yaw,
                "obs_xy": oxy.copy(),
                "motion_cost": motion_cost(scene.frag_yaw, yaw, nom_xy, oxy),
            })
    # Mechanical cyan clamp at nominal placement
    cands.append({
        "tag": "clamp", "yaw_deg": -1, "obs_mode": "clamp",
        "use_clamp": True, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy(),
        "motion_cost": 0.0,
    })
    return cands  # 1 + 4*7 + 1 = 30 exact shared candidates!


def score_candidate_from_reps(cand: dict, rep_s0: int, rep_s1: int) -> tuple[float, float, float]:
    """Common recovery rule across all inspectors and methods:
    ship on SEATED(0), rework on JAMMED(1) or UNREADABLE(2)."""
    if cand["use_clamp"]:
        return C_LOCK, 0.0, 0.0
    mc = float(cand["motion_cost"])
    rew = (1.0 - PI_JAM) if rep_s0 != 0 else 0.0
    miss = PI_JAM if rep_s1 == 0 else 0.0
    cost = mc + C_CHECK + rew * C_REWORK + miss * C_DEFECT
    return float(cost), float(miss), float(rew)


def run_causal_ablations(bench: MetaMuJoCoBench, zoo: dict, device: torch.device, n_scenes: int = 40) -> dict:
    print(f"\n[Causal Audit] Running 3 controlled physics ablations across ALL 12 inspectors (n={n_scenes} scenes each)...", flush=True)
    rng = np.random.default_rng(77001)

    # --- A. SHADOW CAUSALITY (cast_shadows=True vs False, exact same off-ray tower!) ---
    sh_on_imgs, sh_off_imgs, sh_ys = [], [], []
    sh_vis0_on, sh_vis1_on, sh_vis0_off, sh_vis1_off, sh_fracs = [], [], [], [], []
    for i in range(n_scenes):
        sc = sample_meta_scene(60000 + i, split="dev")
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
        # Place single off-ray tower squarely on key-light ray (ZERO camera occlusion!)
        obs_sh = [MetaObstacle(float(sc.frag_x + 0.22 * d_lit[0]), float(sc.frag_y + 0.22 * d_lit[1]), 0.064, 0.064, 0.145, has_red_band=False)]
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_sh, sc.light_pos, status=st, cast_shadows=True)
            d_on = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_sh, sc.light_pos, status=st)
            im_on = crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y))
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_sh, sc.light_pos, status=st, cast_shadows=False)
            d_off = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_sh, sc.light_pos, status=st)
            im_off = crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y))
            sh_on_imgs.append(im_on); sh_off_imgs.append(im_off); sh_ys.append(st)
            if st == 0:
                sh_vis0_on.append(d_on["vis_pad"]); sh_vis0_off.append(d_off["vis_pad"]); sh_fracs.append(d_on["in_shadow"])
            else:
                sh_vis1_on.append(d_on["vis_pad"]); sh_vis1_off.append(d_off["vis_pad"])

    sh_on_np = np.stack(sh_on_imgs); sh_off_np = np.stack(sh_off_imgs); sh_y = np.array(sh_ys)
    shadow_report = {
        "physics_check": {
            "mean_vis_pad_s0_shadow_on": round(float(np.mean(sh_vis0_on)), 4),
            "mean_vis_pad_s1_shadow_on": round(float(np.mean(sh_vis1_on)), 4),
            "mean_vis_pad_s0_shadow_off": round(float(np.mean(sh_vis0_off)), 4),
            "mean_vis_pad_s1_shadow_off": round(float(np.mean(sh_vis1_off)), 4),
            "mean_in_shadow_frac": round(float(np.mean(sh_fracs)), 4),
        },
        "per_inspector": {},
    }

    # --- B. BACKGROUND RED-BAND CAUSALITY (override_red_bands=True vs False, exact same behind-target tower!) ---
    bg_red_imgs, bg_sl_imgs, bg_ys = [], [], []
    bg_vis0_r, bg_vis1_r, bg_vis0_s, bg_vis1_s, bg_ov = [], [], [], [], []
    for i in range(n_scenes):
        sc = sample_meta_scene(61000 + i, split="dev")
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
        obs_bg = [MetaObstacle(float(sc.frag_x - 0.21 * d_cam[0]), float(sc.frag_y - 0.21 * d_cam[1]), 0.064, 0.064, 0.14, has_red_band=True)]
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_bg, sc.light_pos, status=st, cast_shadows=True, override_red_bands=True)
            d_r = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_bg, sc.light_pos, status=st)
            im_r = crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y))
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_bg, sc.light_pos, status=st, cast_shadows=True, override_red_bands=False)
            d_s = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), cam_dir, obs_bg, sc.light_pos, status=st)
            im_s = crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y))
            bg_red_imgs.append(im_r); bg_sl_imgs.append(im_s); bg_ys.append(st)
            if st == 0:
                bg_vis0_r.append(d_r["vis_pad"]); bg_vis0_s.append(d_s["vis_pad"]); bg_ov.append(d_r["bg_red_overlap"])
            else:
                bg_vis1_r.append(d_r["vis_pad"]); bg_vis1_s.append(d_s["vis_pad"])

    bg_red_np = np.stack(bg_red_imgs); bg_sl_np = np.stack(bg_sl_imgs); bg_y = np.array(bg_ys)
    bg_report = {
        "physics_check": {
            "mean_vis_pad_s0_red": round(float(np.mean(bg_vis0_r)), 4),
            "mean_vis_pad_s1_red": round(float(np.mean(bg_vis1_r)), 4),
            "mean_vis_pad_s0_slate": round(float(np.mean(bg_vis0_s)), 4),
            "mean_vis_pad_s1_slate": round(float(np.mean(bg_vis1_s)), 4),
            "mean_bg_red_overlap": round(float(np.mean(bg_ov)), 4),
        },
        "per_inspector": {},
    }

    # --- C. ANGLE SWEEP (0, 15, 30, 45, 60, 75, 85, 95, 110, 140, 180 deg, unobstructed clear light!) ---
    angles_deg = [0, 15, 30, 45, 60, 75, 85, 95, 110, 140, 180]
    n_ang_sc = 28
    ang_imgs = {a: [] for a in angles_deg}
    ang_ys = []
    ang_vis = {a: {"vis_pad_s0": [], "vis_pad_s1": [], "vis_latch_s1": []} for a in angles_deg}
    for i in range(n_ang_sc):
        sc = sample_meta_scene(62000 + i, split="dev")
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        for st in (0, 1):
            ang_ys.append(st)
            for a in angles_deg:
                yaw = wrap_angle(cam_dir + math.radians(a))
                bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, [], sc.light_pos, status=st, cast_shadows=True)
                dg = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), yaw, [], sc.light_pos, status=st)
                ang_imgs[a].append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
                if st == 0:
                    ang_vis[a]["vis_pad_s0"].append(dg["vis_pad"])
                else:
                    ang_vis[a]["vis_pad_s1"].append(dg["vis_pad"])
                    ang_vis[a]["vis_latch_s1"].append(dg["vis_latch"])
    ang_y = np.array(ang_ys)
    ang_imgs_np = {a: np.stack(ang_imgs[a]) for a in angles_deg}

    angle_report = {
        "angles_deg": angles_deg,
        "physics_vis_by_angle": {
            str(a): {
                "vis_pad_s0": round(float(np.mean(ang_vis[a]["vis_pad_s0"])), 3),
                "vis_pad_s1": round(float(np.mean(ang_vis[a]["vis_pad_s1"])), 3),
                "vis_latch_s1": round(float(np.mean(ang_vis[a]["vis_latch_s1"])), 3),
            }
            for a in angles_deg
        },
        "per_inspector_cost_by_angle": {},
        "per_inspector_acc_by_angle": {},
    }

    for sp in INSPECTOR_ZOO:
        net = zoo[sp.name]
        # Shadow causal stats
        _, r_on = query_inspector(net, sp, sh_on_np, device)
        _, r_off = query_inspector(net, sp, sh_off_np, device)
        shadow_report["per_inspector"][sp.name] = {
            "category": sp.category, "split": sp.split, "arch": sp.arch,
            "exact_acc_shadow_on": round(float((r_on == sh_y).mean()), 4),
            "exact_acc_shadow_off": round(float((r_off == sh_y).mean()), 4),
            "delta_acc_on_minus_off": round(float((r_on == sh_y).mean() - (r_off == sh_y).mean()), 4),
            "miss_jam_shadow_on": round(float((r_on[sh_y == 1] == 0).mean()), 4),
            "miss_jam_shadow_off": round(float((r_off[sh_y == 1] == 0).mean()), 4),
            "false_rew_shadow_on": round(float((r_on[sh_y == 0] != 0).mean()), 4),
            "false_rew_shadow_off": round(float((r_off[sh_y == 0] != 0).mean()), 4),
        }
        # Background red-band causal stats
        _, rr = query_inspector(net, sp, bg_red_np, device)
        _, rs = query_inspector(net, sp, bg_sl_np, device)
        bg_report["per_inspector"][sp.name] = {
            "category": sp.category, "split": sp.split, "arch": sp.arch,
            "exact_acc_red_band": round(float((rr == bg_y).mean()), 4),
            "exact_acc_slate_band": round(float((rs == bg_y).mean()), 4),
            "delta_acc_red_minus_slate": round(float((rr == bg_y).mean() - (rs == bg_y).mean()), 4),
            "false_rew_red_band": round(float((rr[bg_y == 0] != 0).mean()), 4),
            "false_rew_slate_band": round(float((rs[bg_y == 0] != 0).mean()), 4),
            "miss_jam_red_band": round(float((rr[bg_y == 1] == 0).mean()), 4),
            "miss_jam_slate_band": round(float((rs[bg_y == 1] == 0).mean()), 4),
        }
        # Angle sweep
        costs_a, accs_a = {}, {}
        for a in angles_deg:
            _, ra = query_inspector(net, sp, ang_imgs_np[a], device)
            r0 = ra[0::2]; r1 = ra[1::2]
            rew = (r0 != 0).astype(np.float64) * (1.0 - PI_JAM)
            miss = (r1 == 0).astype(np.float64) * PI_JAM
            c_exp = C_CHECK + rew * C_REWORK + miss * C_DEFECT
            costs_a[str(a)] = round(float(c_exp.mean()), 4)
            accs_a[str(a)] = round(float((ra == ang_y).mean()), 4)
        angle_report["per_inspector_cost_by_angle"][sp.name] = costs_a
        angle_report["per_inspector_acc_by_angle"][sp.name] = accs_a

    # Evaluate measured 50/50 uncertain handoff cost curve (Front-Color vs Monochrome Profile)!
    mix_curve = {}
    for a in angles_deg:
        c_front = angle_report["per_inspector_cost_by_angle"]["indep_mobilenet_front"][str(a)]
        c_prof = angle_report["per_inspector_cost_by_angle"]["mono_profile_mobilenet"][str(a)]
        mix_curve[str(a)] = round(0.5 * (c_front + c_prof), 4)
    angle_report["uncertain_50_50_front_vs_mono_cost_by_angle"] = mix_curve

    return {
        "shadow_causality": shadow_report,
        "background_band_causality": bg_report,
        "angle_cue_sweep": angle_report,
    }


def run_opportunity_audit(bench: MetaMuJoCoBench, zoo: dict, device: torch.device, n_scenes: int = 50) -> dict:
    """Requirement #1: Measure exact Value of Knowing the Inspector on 50 dev scenes using
    SEPARATE noisy renders for selection (`rng_sel`) vs evaluation (`rng_eval`)!"""
    print(f"\n[Opportunity Audit] Rendering {n_scenes} dev scenes x 30 shared candidates x 2 states x 2 independent render seeds...", flush=True)
    t0 = time.time()
    rng_sel = np.random.default_rng(50101)
    rng_eval = np.random.default_rng(90909)

    scenes = [sample_meta_scene(50000 + i, split="dev") for i in range(n_scenes)]
    banks = [build_shared_candidate_bank(sc) for sc in scenes]
    n_cands = len(banks[0])  # 30 (index 29 is clamp)
    n_insp = len(INSPECTOR_ZOO)

    # Render all non-clamp candidate images once (shared across all 12 inspectors!)
    sel_imgs, eval_imgs = [], []
    for si, (sc, bank) in enumerate(zip(scenes, banks)):
        for ci, cand in enumerate(bank):
            if cand["use_clamp"]:
                continue
            obs_list = [
                MetaObstacle(float(cand["obs_xy"][k, 0]), float(cand["obs_xy"][k, 1]),
                             sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
                for k in range(len(sc.obstacles))
            ]
            for st in (0, 1):
                bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cand["frag_yaw"], obs_list, sc.light_pos, status=st, cast_shadows=True)
                sel_imgs.append(crop_connector_roi(bench.render(rng=rng_sel), sc.cam, (sc.frag_x, sc.frag_y)))
                eval_imgs.append(crop_connector_roi(bench.render(rng=rng_eval), sc.cam, (sc.frag_x, sc.frag_y)))

    sel_np = np.stack(sel_imgs, axis=0)
    eval_np = np.stack(eval_imgs, axis=0)
    print(f"  Rendered {len(sel_np)} select + {len(eval_np)} independent eval frames in {time.time()-t0:.1f}s", flush=True)

    # Query ALL 12 frozen inspectors on BOTH independent render sets!
    # Shape: (n_insp, n_scenes, n_cands)
    cost_sel = np.zeros((n_insp, n_scenes, n_cands), dtype=np.float64)
    cost_eval = np.zeros((n_insp, n_scenes, n_cands), dtype=np.float64)
    miss_eval = np.zeros((n_insp, n_scenes, n_cands), dtype=np.float64)
    rew_eval = np.zeros((n_insp, n_scenes, n_cands), dtype=np.float64)

    for ii, sp in enumerate(INSPECTOR_ZOO):
        net = zoo[sp.name]
        _, rs = query_inspector(net, sp, sel_np, device)
        _, re = query_inspector(net, sp, eval_np, device)
        ptr = 0
        for si, bank in enumerate(banks):
            for ci, cand in enumerate(bank):
                if cand["use_clamp"]:
                    cost_sel[ii, si, ci] = C_LOCK
                    cost_eval[ii, si, ci] = C_LOCK
                    miss_eval[ii, si, ci] = 0.0
                    rew_eval[ii, si, ci] = 0.0
                else:
                    cs, _, _ = score_candidate_from_reps(cand, int(rs[ptr]), int(rs[ptr + 1]))
                    ce, me, rwe = score_candidate_from_reps(cand, int(re[ptr]), int(re[ptr + 1]))
                    cost_sel[ii, si, ci] = cs
                    cost_eval[ii, si, ci] = ce
                    miss_eval[ii, si, ci] = me
                    rew_eval[ii, si, ci] = rwe
                    ptr += 2

    # 1. Best SINGLE Universal placement per scene (minimizes mean cost across ALL 12 inspectors on `cost_sel`, scored on `cost_eval`!)
    univ_best_c = cost_sel.mean(axis=0).argmin(axis=1)  # (n_scenes,)
    # 2. Best Per-Inspector placement per scene (minimizes `cost_sel[ii, si, :]`, scored on independent `cost_eval[ii, si, :]`!)
    known_best_c = cost_sel.argmin(axis=2)  # (n_insp, n_scenes)

    per_insp_summary = {}
    all_univ_c, all_known_c, all_univ_def, all_known_def, all_univ_rew, all_known_rew, all_rev = [], [], [], [], [], [], []
    for ii, sp in enumerate(INSPECTOR_ZOO):
        idx_s = np.arange(n_scenes)
        uc = cost_eval[ii, idx_s, univ_best_c]
        kc = cost_eval[ii, idx_s, known_best_c[ii]]
        ud = miss_eval[ii, idx_s, univ_best_c] * 100.0
        kd = miss_eval[ii, idx_s, known_best_c[ii]] * 100.0
        ur = rew_eval[ii, idx_s, univ_best_c] * 100.0
        kr = rew_eval[ii, idx_s, known_best_c[ii]] * 100.0
        changed = (known_best_c[ii] != univ_best_c).astype(np.float64) * 100.0

        # Preferred yaw distribution when inspector is known
        yaws = [banks[si][known_best_c[ii, si]]["yaw_deg"] for si in range(n_scenes)]
        modes = [banks[si][known_best_c[ii, si]]["obs_mode"] for si in range(n_scenes)]
        n_clamp = sum(1 for m in modes if m == "clamp")
        n_front = sum(1 for y in yaws if y == 0)
        n_prof = sum(1 for y in yaws if abs(y) == 85)
        n_obliq = sum(1 for y in yaws if y == 45)
        n_clear_sh = sum(1 for m in modes if m in ("clear_sh", "clear_fg_sh", "clear_all"))
        n_clear_bg = sum(1 for m in modes if m in ("clear_bg", "clear_fg_bg", "clear_all"))

        per_insp_summary[sp.name] = {
            "split": sp.split,
            "arch": sp.arch,
            "category": sp.category,
            "universal_cost": round(float(uc.mean()), 4),
            "known_inspector_cost": round(float(kc.mean()), 4),
            "opportunity_gap_cost": round(float((uc - kc).mean()), 4),
            "universal_defect_pct": round(float(ud.mean()), 2),
            "known_defect_pct": round(float(kd.mean()), 2),
            "universal_rework_pct": round(float(ur.mean()), 2),
            "known_rework_pct": round(float(kr.mean()), 2),
            "action_changed_pct": round(float(changed.mean()), 1),
            "preferred_front0_pct": round(100.0 * n_front / n_scenes, 1),
            "preferred_obliq45_pct": round(100.0 * n_obliq / n_scenes, 1),
            "preferred_profile85_pct": round(100.0 * n_prof / n_scenes, 1),
            "preferred_clamp_pct": round(100.0 * n_clamp / n_scenes, 1),
            "cleared_shadow_pct": round(100.0 * n_clear_sh / n_scenes, 1),
            "cleared_bg_red_pct": round(100.0 * n_clear_bg / n_scenes, 1),
        }
        all_univ_c.append(uc); all_known_c.append(kc)
        all_univ_def.append(ud); all_known_def.append(kd)
        all_univ_rew.append(ur); all_known_rew.append(kr)
        all_rev.append(changed)

    # Also compute universal best chosen on TRAIN inspectors ONLY vs tested on HELD-OUT TEST inspectors!
    train_idx = [i for i, sp in enumerate(INSPECTOR_ZOO) if sp.split == "train"]
    test_idx = [i for i, sp in enumerate(INSPECTOR_ZOO) if sp.split == "test"]
    univ_train_c = cost_sel[train_idx].mean(axis=0).argmin(axis=1)
    idx_s = np.arange(n_scenes)
    test_univ_costs = np.mean([cost_eval[i, idx_s, univ_train_c].mean() for i in test_idx])
    test_known_costs = np.mean([cost_eval[i, idx_s, known_best_c[i]].mean() for i in test_idx])
    test_univ_def = np.mean([miss_eval[i, idx_s, univ_train_c].mean() * 100.0 for i in test_idx])
    test_known_def = np.mean([miss_eval[i, idx_s, known_best_c[i]].mean() * 100.0 for i in test_idx])

    # Pairwise agreement between same-cue different-architecture control (`indep_resnet18_front` vs `indep_mobilenet_front` vs `indep_shufflenet_front`)
    i_r18 = [i for i, sp in enumerate(INSPECTOR_ZOO) if sp.name == "indep_resnet18_front"][0]
    i_mob = [i for i, sp in enumerate(INSPECTOR_ZOO) if sp.name == "indep_mobilenet_front"][0]
    i_shf = [i for i, sp in enumerate(INSPECTOR_ZOO) if sp.name == "indep_shufflenet_front"][0]
    i_mpr = [i for i, sp in enumerate(INSPECTOR_ZOO) if sp.name == "mono_profile_mobilenet"][0]

    def _yaw_agree(a, b):
        return round(float(np.mean([banks[s][known_best_c[a, s]]["yaw_deg"] == banks[s][known_best_c[b, s]]["yaw_deg"] for s in range(n_scenes)]) * 100.0), 1)

    return {
        "n_scenes": n_scenes,
        "n_candidates": n_cands,
        "overall_all12": {
            "universal_cost": round(float(np.mean(all_univ_c)), 4),
            "known_inspector_cost": round(float(np.mean(all_known_c)), 4),
            "opportunity_gap_cost": round(float(np.mean(all_univ_c) - np.mean(all_known_c)), 4),
            "universal_defect_pct": round(float(np.mean(all_univ_def)), 2),
            "known_defect_pct": round(float(np.mean(all_known_def)), 2),
            "universal_rework_pct": round(float(np.mean(all_univ_rew)), 2),
            "known_rework_pct": round(float(np.mean(all_known_rew)), 2),
            "action_changed_pct": round(float(np.mean(all_rev)), 1),
        },
        "heldout5_vs_train_universal": {
            "universal_cost": round(float(test_univ_costs), 4),
            "known_inspector_cost": round(float(test_known_costs), 4),
            "opportunity_gap_cost": round(float(test_univ_costs - test_known_costs), 4),
            "universal_defect_pct": round(float(test_univ_def), 2),
            "known_defect_pct": round(float(test_known_def), 2),
        },
        "same_cue_vs_diff_cue_yaw_agreement_pct": {
            "indep_resnet18_vs_mobilenet_same_cue": _yaw_agree(i_r18, i_mob),
            "indep_resnet18_vs_shufflenet_same_cue": _yaw_agree(i_r18, i_shf),
            "indep_mobilenet_vs_mono_profile_mobilenet_diff_cue": _yaw_agree(i_mob, i_mpr),
        },
        "per_inspector": per_insp_summary,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)

    opp = run_opportunity_audit(bench, zoo, device, n_scenes=50)
    causal = run_causal_ablations(bench, zoo, device, n_scenes=40)
    bench.close()

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "opportunity_audit": opp,
        "causal_ablations": causal,
    }
    out_path = OUT_DIR / "opportunity_and_causal_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ OPPORTUNITY AUDIT (SEPARATE SELECT VS EVAL RENDERS) ================")
    print("ALL 12 INSPECTORS:", opp["overall_all12"])
    print("HELD-OUT 5 vs TRAIN UNIVERSAL:", opp["heldout5_vs_train_universal"])
    print("SAME-CUE vs DIFF-CUE YAW AGREEMENT:", opp["same_cue_vs_diff_cue_yaw_agreement_pct"])
    print("\nPer-Inspector Opportunity Table:")
    for name, r in opp["per_inspector"].items():
        print(f"  {name:26s} [{r['split']:5s}] | univ=${r['universal_cost']:.3f} -> known=${r['known_inspector_cost']:.3f} (gap=+${r['opportunity_gap_cost']:.3f}) | def {r['universal_defect_pct']:4.1f}%->{r['known_defect_pct']:4.1f}% | chg={r['action_changed_pct']:5.1f}% | 0°={r['preferred_front0_pct']:4.0f}% 45°={r['preferred_obliq45_pct']:4.0f}% ±85°={r['preferred_profile85_pct']:4.0f}% sh={r['cleared_shadow_pct']:4.0f}% bgR={r['cleared_bg_red_pct']:4.0f}%")

    print("\n================ CAUSAL SHADOW ABLATION (EXACT SAME TOWER, castshadow ON vs OFF) ================")
    print("Physics:", causal["shadow_causality"]["physics_check"])
    for name, r in causal["shadow_causality"]["per_inspector"].items():
        print(f"  {name:26s} [{r['category']:19s}] | acc ON={r['exact_acc_shadow_on']:.3f} vs OFF={r['exact_acc_shadow_off']:.3f} (Δ={r['delta_acc_on_minus_off']:+.3f}) | missJam ON={r['miss_jam_shadow_on']:.3f} OFF={r['miss_jam_shadow_off']:.3f}")

    print("\n================ CAUSAL BACKGROUND RED-BAND ABLATION (EXACT SAME BEHIND TOWER, RED vs SLATE) ================")
    print("Physics:", causal["background_band_causality"]["physics_check"])
    for name, r in causal["background_band_causality"]["per_inspector"].items():
        print(f"  {name:26s} [{r['category']:19s}] | acc RED={r['exact_acc_red_band']:.3f} vs SLATE={r['exact_acc_slate_band']:.3f} (Δ={r['delta_acc_red_minus_slate']:+.3f}) | falseRew RED={r['false_rew_red_band']:.3f} SLATE={r['false_rew_slate_band']:.3f}")

    print("\n================ MEASURED 50/50 UNCERTAIN HANDOFF COST BY ANGLE (FRONT vs MONO-PROFILE) ================")
    print("50/50 mix cost ($):", causal["angle_cue_sweep"]["uncertain_50_50_front_vs_mono_cost_by_angle"])
    print(f"Saved: {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
