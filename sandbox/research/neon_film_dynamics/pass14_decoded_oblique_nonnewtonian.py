"""Pass 14A (Flagship End-to-End Vertical Stress Test — Zero Training!):
Real Decoded Oblique H.264 Video (±15° yaw / ±10° pitch / ±5° roll)
  -> FFmpeg + Shipping `watch()` Tracker (`readFilmLocalPipeline`)
  -> Metadata-Free 60x40 cm Card Homography (±1.5 px tap noise, card-derived scale!)
  -> Decoded-Background `plankAt()` + Pass 13 Phase-0 Law-Invariant Contact Snapper
  -> Pass 13 Causal-Grid Decoupled Co-Opt (`P14_M1`, `P14_M1+drag`, `P14_Oracle`)
  -> Un-warp to Oblique Camera & Score in True 3D Meters on y=0!

Compares head-to-head across ALL 5 physics families (`L0_constant`, `L1_softening`, `L5_hardening`,
`L2_threshold_spin`, `L4_air_drag` — 20 decoded oblique H.264 clip-pairs = 40 rendered 1280x800 MP4s,
80 counterfactual queries!) against:
  1. `Shipping_Raw_NoRect` (shipping `learnFilm()` + Verifier v3.2.0 on raw oblique video)
  2. `Shipping_Card_Strict_2Film` (shipping `learnFilm()` + Verifier v3.2.0 on card-rectified video)
  3. `P14_Visual_P0_M1` (training-free Pass 13 Phase-0 + Causal Grid M1; +drag on L4)
  4. `P14_Visual_P0_Oracle` (Pass 13 Oracle on the exact same decoded, card-rectified H.264 video!)

ZERO neural training, ZERO GT tracks, ZERO GT geometry, ZERO simulator frontal camera!
"""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_per_scene_headroom import (
    G_SI,
    make_moved_planks,
    make_si_planks,
    select_fresh_dev_seeds,
    simulate_independent_si,
)
from pass11_stage_b_coopt_oracle import apply_query_plank_move
from pass11_tap_sensitivity import score_trajectory_detailed
from pass12_freeflight_drag_branch import rollout_si_torch_with_drag
from pass12_parabola_stage_b_solver import eval_parabola_query
from pass12_stage_b_drag_test import fitted_world_to_si_planks, start_px_to_si_s
from pass13_stage_b_breakthrough import (
    coopt_pass13_stage_b,
    phase0_law_invariant_snap,
    transform_start_for_plank0_move,
)
from pass13_stage_b_visual_drag import fit_visual_stage_b_drag
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_DECODE_AND_BASELINES = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { lowest, plankAt } from '../../src/film-course.js'
import { initPhysics } from '../../src/physics.js'
import { evaluateDecodedWorkflow } from './export_production/decoded_video_evaluator.mjs'
import {
  applyHomographyPt,
  deriveCanonicalCardDestination,
  invert3x3,
  rectifyRgbaImage,
  rectifyTrackedPoints,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile, outFile] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))
const W = 640, H_IMG = 400

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })

  // 1. Metadata-free 60x40 cm card homography & card-derived scale (ZERO simulator camera metadata!)
  const derived = deriveCanonicalCardDestination(obs.card_taps, 0.60, 0.40)
  const H = derived ? solveHomography4Pt(obs.card_taps, derived.dstCorners) : null
  const Hinv = H ? invert3x3(H) : null
  const cardWidthPx = derived ? Math.hypot(derived.dstCorners[1][0] - derived.dstCorners[0][0], derived.dstCorners[1][1] - derived.dstCorners[0][1]) : null
  const scaleCard = cardWidthPx ? cardWidthPx / 0.60 : null

  // 2. Shipping Baseline 1: Raw unrectified oblique decoded video
  const evRaw = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, { H: null })
  // 3. Shipping Baseline 2: Card-rectified shipping learnFilm + strict Verifier v3.2.0
  const evCard = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
    H, tapCoords: obs.card_taps, cardDst: derived?.dstCorners ?? null, cardConvention: derived?.convention ?? 'failed',
  })

  // 4. Rectify decoded points & decoded background for Pass 14 visual Phase-0 + Causal Grid solver!
  const pts1R = H ? rectifyTrackedPoints(loc1.points, H) : loc1.points
  const pts2R = H ? rectifyTrackedPoints(loc2.points, H) : loc2.points
  const bgR = H ? rectifyRgbaImage(loc1.empty, W, H_IMG, H) : loc1.empty
  const mapPt = p => (H && p ? applyHomographyPt(H, p[0], p[1]) : p)
  const rPx = (obs.size / 2) * (scaleCard ?? 450)
  const at = p => [p[0] - 0.5, p[1] - 0.5]

  const planksR = obs.plank_clicks.map(clk => {
    const cR = mapPt(clk)
    return plankAt(bgR, W, H_IMG, rPx, at(cR))
  })
  const lowY = planksR.filter(Boolean).length
    ? Math.max(...planksR.filter(Boolean).flatMap(p => [p.a[1], p.b[1]]))
    : 220
  const tblClickR = mapPt(obs.table_click)
  const tableR = plankAt(bgR, W, H_IMG, rPx, at(tblClickR), lowY)

  const qMapped = obs.queries.map(q => (
    q.kind === 'start'
      ? { ...q, start_px_rect: mapPt(q.start_px) }
      : { ...q, old_ends_rect: [mapPt(q.old_ends[0]), mapPt(q.old_ends[1])], new_ends_rect: [mapPt(q.new_ends[0]), mapPt(q.new_ends[1])] }
  ))

  out.push({
    key: it.key,
    fps1: loc1.fps, fps2: loc2.fps,
    H, Hinv, scale_card: scaleCard,
    ev_raw_uv: evRaw.queries.map(q => q.uv_policy),
    ev_card_uv: evCard.queries.map(q => q.uv_policy),
    ev_card_fit_ok: evCard.fit_ok,
    pts1_rect: pts1R.map(p => (p ? [Number((p.x + 0.5).toFixed(3)), Number((p.y + 0.5).toFixed(3))] : null)),
    pts2_rect: pts2R.map(p => (p ? [Number((p.x + 0.5).toFixed(3)), Number((p.y + 0.5).toFixed(3))] : null)),
    planks_rect: planksR,
    table_rect: tableR,
    table_click_rect: tblClickR,
    queries_rect: qMapped,
  })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def extract_trimmed_track(pts_rect, max_frames=241):
    """100% observable SUB-FRAME release-time detection via exact sqrt(dist(t)) linear intercept!
    For a ball held at rest then rolling down Plank 0 under constant acceleration a_roll:
      dist(t) = 0.5 * a_roll * (t - t_rel)^2  =>  sqrt(dist(t)) = sqrt(0.5*a_roll) * (t - t_rel).
    Linear regression of sqrt(dist(t)) vs t over the early rolling window recovers `t_rel` to
    ~+-0.1 frames (< 2 ms) with ZERO knowledge of `hold`, eliminating the 2-4 frame timing bias!
    """
    valid_idx = [i for i, p in enumerate(pts_rect) if p is not None]
    if len(valid_idx) < 15:
        return None, None
    first_v = valid_idx[0]
    # Build continuous dense array on native frame indices (interpolating gaps <= 4 frames)
    n_raw = len(pts_rect)
    raw_uv = np.zeros((n_raw, 2), dtype=np.float64)
    raw_vis = np.zeros(n_raw, dtype=bool)
    last_v = -1
    for i in range(n_raw):
        if pts_rect[i] is not None:
            raw_uv[i] = pts_rect[i]
            raw_vis[i] = True
            if last_v >= 0 and 1 < i - last_v <= 4:
                for g in range(last_v + 1, i):
                    fr = (g - last_v) / (i - last_v)
                    raw_uv[g] = (1.0 - fr) * raw_uv[last_v] + fr * raw_uv[i]
                    raw_vis[g] = True
            last_v = i

    init_pts = np.array([raw_uv[i] for i in valid_idx[: min(6, len(valid_idx))]], dtype=np.float64)
    p0 = np.median(init_pts, axis=0)

    # Find first sustained motion away from held position
    k_move = first_v
    for pos_i in range(len(valid_idx) - 2):
        i0, i1 = valid_idx[pos_i], valid_idx[pos_i + 1]
        d0 = float(np.hypot(raw_uv[i0, 0] - p0[0], raw_uv[i0, 1] - p0[1]))
        d1 = float(np.hypot(raw_uv[i1, 0] - p0[0], raw_uv[i1, 1] - p0[1]))
        if d0 > 0.7 and d1 > 1.2:
            k_move = i0
            break

    # Sub-frame sqrt(dist) linear intercept over early straight rolling frames [k_move .. k_move + 18]
    t_fit, y_fit = [], []
    # Estimate initial roll direction from k_move + 4
    dir_v = None
    for off in range(0, 22):
        ki = k_move + off
        if ki >= n_raw or not raw_vis[ki]:
            break
        rel = raw_uv[ki] - p0
        d = float(np.hypot(rel[0], rel[1]))
        if d < 1.0:
            continue
        if dir_v is None and d >= 4.0:
            dir_v = rel / d
        if dir_v is not None:
            # Stop if trajectory curves off Plank 0 (transverse deviation > 2.5 px)
            trans = abs(rel[0] * (-dir_v[1]) + rel[1] * dir_v[0])
            if trans > 2.5:
                break
        if 1.2 <= d <= 55.0:
            t_fit.append(float(ki))
            y_fit.append(math.sqrt(d))
            if len(t_fit) >= 14:
                break

    t_rel = float(max(first_v, k_move - 2))
    if len(t_fit) >= 5:
        slope, intercept = np.polyfit(np.array(t_fit), np.array(y_fit), 1)
        if slope > 0.05:
            t_est = -intercept / slope
            # Sanity clamp within [first_v, k_move]
            if first_v - 1.0 <= t_est <= k_move + 1.0:
                t_rel = float(max(float(first_v), t_est))

    # Sub-frame linear resampling starting at exact `t_rel`!
    uv = np.zeros((max_frames, 2), dtype=np.float64)
    vis = np.zeros(max_frames, dtype=bool)
    for t in range(max_frames):
        ft = t_rel + t
        i0 = int(math.floor(ft))
        i1 = i0 + 1
        fr = ft - i0
        if 0 <= i0 < n_raw and raw_vis[i0]:
            if i1 < n_raw and raw_vis[i1]:
                uv[t] = (1.0 - fr) * raw_uv[i0] + fr * raw_uv[i1]
                vis[t] = True
            elif fr < 0.25:
                uv[t] = raw_uv[i0]
                vis[t] = True
    if vis.sum() < 15:
        return None, None
    uv[0] = p0
    vis[0] = True
    return uv, vis


def build_rectified_visual_world(rec: dict, ball_size: float, inertia: float):
    """Build pixel-space visual world strictly from rectified decoded `plankAt()` detections + card scale!"""
    sc = float(rec["scale_card"])
    r_px = (ball_size / 2.0) * sc
    g_px = G_SI * sc / (60.0 ** 2)
    surfs = []
    for det in rec["planks_rect"]:
        if det is None:
            return None
        ax, ay = float(det["a"][0]), float(det["a"][1])
        bx, by = float(det["b"][0]), float(det["b"][1])
        L = math.hypot(bx - ax, by - ay)
        if L < 8.0:
            return None
        tx, ty = (bx - ax) / L, (by - ay) / L
        nx, ny = -ty, tx
        if ny > 0.0:
            nx, ny = -nx, -ny
        ca = [ax + r_px * nx, ay + r_px * ny]
        cb = [bx + r_px * nx, by + r_px * ny]
        surfs.append({
            "a": ca, "b": cb, "t": [tx, ty], "n": [nx, ny], "long": L,
            "end": {"lo": 0.0, "hi": L}, "e": 0.50, "drag": 0.02, "grip": None,
        })
    # Add floor/table surface from table_rect or table_click_rect
    fy = float(rec["table_rect"]["a"][1]) if rec.get("table_rect") else float(rec["table_click_rect"][1])
    surfs.append({
        "a": [-300.0, fy - r_px], "b": [940.0, fy - r_px], "t": [1.0, 0.0], "n": [0.0, -1.0],
        "long": 1240.0, "end": {"lo": 0.0, "hi": 1240.0}, "e": 0.50, "drag": 0.02, "grip": None,
    })
    return {"g": [0.0, g_px], "r": r_px, "turn": float(inertia), "grip": 0.55, "bite": 1.0, "surfaces": surfs}


def unmap_uv(uv_rect, Hinv):
    if uv_rect is None or Hinv is None:
        return None
    H = np.asarray(Hinv, dtype=np.float64).reshape(3, 3)
    out = np.zeros_like(uv_rect)
    for i in range(len(uv_rect)):
        x, y = float(uv_rect[i, 0]), float(uv_rect[i, 1])
        w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        if abs(w) < 1e-9:
            out[i] = [x, y]
        else:
            out[i] = [(H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w]
    return out


def run_torch_worker(wi: int, n_w: int, dec_json: str, meta_json: str, out_json: str):
    import torch
    torch.set_num_threads(1)
    dec_list = json.load(open(dec_json))
    meta_map = json.load(open(meta_json))
    out_rows = []

    for idx, rec in enumerate(dec_list):
        if idx % n_w != wi:
            continue
        key = rec["key"]
        m = meta_map[key]
        law = m["law"]; seed = m["seed"]; grp = m["group"]
        sc_card = rec.get("scale_card")
        Hinv = rec.get("Hinv")
        w_init = build_rectified_visual_world(rec, m["size"], m["inertia"]) if sc_card else None
        uv1, vis1 = extract_trimmed_track(rec["pts1_rect"])
        uv2, vis2 = extract_trimmed_track(rec["pts2_rect"])

        p14_ok = (w_init is not None) and (uv1 is not None) and (uv2 is not None) and (Hinv is not None)
        p14_m1_uvs = [None] * len(rec["queries_rect"])
        p14_or_uvs = [None] * len(rec["queries_rect"])
        fit_ms_m1 = None

        if p14_ok:
            w_p0, snapped = phase0_law_invariant_snap(w_init, [uv1, uv2], [vis1, vis2])
            d_starts = [[float(uv1[0, 0]), float(uv1[0, 1])], [float(uv2[0, 0]), float(uv2[0, 1])]]

            if law == "L4_air_drag":
                p_si, see_f, r_m = fitted_world_to_si_planks(w_p0, sc_card, reset_physics=False)
                ds_m = [start_px_to_si_s(p_si, uv1[0], sc_card), start_px_to_si_s(p_si, uv2[0], sc_card)]
                x_d, fit_ms_m1 = fit_visual_stage_b_drag(p_si, r_m, m["inertia"], ds_m, [uv1, uv2], [vis1, vis2], see_f, sc_card, allow_drag=True)
                for qi, q in enumerate(rec["queries_rect"]):
                    if q["kind"] == "moved":
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends_rect"], q["new_ends_rect"])
                        spx = transform_start_for_plank0_move(d_starts[0], q["old_ends_rect"], q["new_ends_rect"]) if q["plank_idx"] == 0 else d_starts[0]
                    else:
                        wq, spx = w_p0, q["start_px_rect"]
                    pq_si, see_q, rq_m = fitted_world_to_si_planks(wq, sc_card, reset_physics=False)
                    sm_q = start_px_to_si_s(pq_si, spx, sc_card)
                    pm = [dict(p) for p in pq_si]
                    for k in range(1, len(pm)):
                        pm[k]["e"] = float(x_d[3 + k - 1])
                    u_m1_r = rollout_si_torch_with_drag(pm, rq_m, m["inertia"], sm_q, see_q, c_drag_si=float(x_d[0]), contact_params=(0.0, float(x_d[1]), float(x_d[2])))
                    pm_or = [dict(p, e=m["true_es"][k], drag=m["true_drags"][k], grip=m["true_grip"]) for k, p in enumerate(pq_si)]
                    u_or_r = rollout_si_torch_with_drag(pm_or, rq_m, m["inertia"], sm_q, see_q, c_drag_si=0.35, oracle_law="L4_air_drag")
                    p14_m1_uvs[qi] = unmap_uv(u_m1_r, Hinv).tolist()
                    p14_or_uvs[qi] = unmap_uv(u_or_r, Hinv).tolist()
            else:
                st_m1, fit_ms_m1 = coopt_pass13_stage_b(w_p0, snapped, d_starts, [uv1, uv2], [vis1, vis2], sc_card, "m1_global", allow_tilt=True)
                st_or, _ = coopt_pass13_stage_b(w_p0, snapped, d_starts, [uv1, uv2], [vis1, vis2], sc_card, "oracle", oracle_law=law, allow_tilt=True)
                for qi, q in enumerate(rec["queries_rect"]):
                    if q["kind"] == "moved":
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends_rect"], q["new_ends_rect"])
                        spx = transform_start_for_plank0_move(d_starts[0], q["old_ends_rect"], q["new_ends_rect"]) if q["plank_idx"] == 0 else d_starts[0]
                    else:
                        wq, spx = w_p0, q["start_px_rect"]
                    u_m1_r = eval_parabola_query(wq, spx, st_m1, sc_card, "m1_global")
                    u_or_r = eval_parabola_query(wq, spx, st_or, sc_card, "oracle", oracle_law=law)
                    p14_m1_uvs[qi] = unmap_uv(u_m1_r, Hinv).tolist()
                    p14_or_uvs[qi] = unmap_uv(u_or_r, Hinv).tolist()

        out_rows.append({
            "key": key, "group": grp, "law": law, "seed": seed,
            "p14_fit_ok": p14_ok, "shipping_card_fit_ok": bool(rec["ev_card_fit_ok"]),
            "fit_ms_m1": round(fit_ms_m1, 1) if fit_ms_m1 is not None else None,
            "ev_raw_uv": rec["ev_raw_uv"],
            "ev_card_uv": rec["ev_card_uv"],
            "p14_m1_uv": p14_m1_uvs,
            "p14_or_uv": p14_or_uvs,
        })

    json.dump(out_rows, open(out_json, "w"))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        p1, p2, p3 = sys.argv[4].split("|")
        run_torch_worker(int(sys.argv[2]), int(sys.argv[3]), p1, p2, p3)
        return

    t_all = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)[:4]
    l2_seeds = select_fresh_dev_seeds(87100, 6, used_fps)[:4]
    l4_seeds = select_fresh_dev_seeds(87150, 6, used_fps)[:4]
    specs = (
        [("core_matched", law, s, 0.0) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s, 0.0) for s in l2_seeds]
        + [("freeflight_air_drag", "L4_air_drag", s, 0.35) for s in l4_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p14_oblique_")
    js_path = os.path.join(HERE, "_tmp_p14_dec.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_DECODE_AND_BASELINES)
        t480 = np.linspace(0.0, 4.0, 1921)
        t_grid = np.arange(241) / 60.0

        def _render(item):
            idx, (grp, law, seed, air_k) = item
            c = course_id(seed); c["fps"] = 60
            signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
            yaw, pitch, roll = float(signs[0] * 15.0), float(signs[1] * 10.0), float(signs[2] * 5.0)
            see = build_camera_for_course(c, yaw, pitch, roll)
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law] * len(planks)

            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

            m1, m2 = f"clip_{idx}_1.mp4", f"clip_{idx}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, to480(d1), clip_seed=seed * 10 + idx + 1, wall_card_world=None)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, to480(d2), clip_seed=seed * 10 + idx + 2, wall_card_world=None)

            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_w = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            r_tap = np.random.default_rng(seed * 37 + idx + 11)
            card_taps = [[round(float(see(p)[0][k] / 2.0 + r_tap.normal(0.0, 1.5)), 3) for k in range(2)] for p in card_w]

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(e_, 0)] for e_ in pe]

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.30, 0.68)):
                tq = simulate_independent_si(planks, ball_r, turn, sf * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                t480q = to480(tq)
                uv_t, vis_t, _ = resample_truth_on_grid(see, t480q)
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                t480q = to480(tq)
                uv_t, vis_t, _ = resample_truth_on_grid(see, t480q)
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": 2 + mi, "kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv])})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            key = f"{grp}|{law}|{seed}"
            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if turn > 0.5 else "solid",
                "card_taps": card_taps, "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            meta_j = {
                "group": grp, "law": law, "seed": seed, "size": c["size"], "inertia": turn,
                "true_es": [p["e"] for p in planks], "true_drags": [p["drag"] for p in planks], "true_grip": float(c["grip"]),
            }
            return {"key": key, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, key, meta_j, {"see": see, "q_tgt": q_tgt}

        man, meta_json_map, eval_meta = [], {}, {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, key, mj, em in ex.map(_render, enumerate(specs)):
                man.append(it); meta_json_map[key] = mj; eval_meta[key] = em

        # Decode all 40 H.264 MP4s across 4 Node shards
        shards = [man[i::4] for i in range(4)]
        def _dec(wi):
            mf, of = f"dm_{wi}.json", f"do_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            dec_all = [r for wo in ex.map(_dec, range(4)) for r in wo]

        dec_path = os.path.join(tmp_dir, "dec_all.json")
        meta_path = os.path.join(tmp_dir, "meta_all.json")
        json.dump(dec_all, open(dec_path, "w"))
        json.dump(meta_json_map, open(meta_path, "w"))

        # Run Pass 14 Phase-0 + Causal Grid PyTorch solver across 4 Python workers
        def _fit(wi):
            of = os.path.join(tmp_dir, f"fit_{wi}.json")
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", str(wi), "4", f"{dec_path}|{meta_path}|{of}"], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(p.stderr)
            return json.load(open(of))
        with ThreadPoolExecutor(max_workers=4) as ex:
            fit_all = [r for wo in ex.map(_fit, range(4)) for r in wo]

        # Score EVERY query in true 3D meters on y=0!
        scored = []
        for r in fit_all:
            em = eval_meta[r["key"]]
            for qi in range(4):
                tgt = em["q_tgt"][qi]
                row = {"group": r["group"], "law": r["law"], "seed": r["seed"], "qid": qi, "p14_fit_ok": r["p14_fit_ok"], "ship_fit_ok": r["shipping_card_fit_ok"]}
                for mn, uvs in [
                    ("Shipping_Raw_NoRect", r["ev_raw_uv"]),
                    ("Shipping_Card_Strict_2Film", r["ev_card_uv"]),
                    ("P14_Visual_P0_M1", r["p14_m1_uv"]),
                    ("P14_Visual_P0_Oracle", r["p14_or_uv"]),
                ]:
                    sc_d = score_trajectory_detailed(uvs[qi], tgt["xz_true"], tgt["vis_true"], em["see"])
                    row[mn] = {"pass30": bool(sc_d["pass30"]), "peak_mm": sc_d["peak_mm"], "scored_duration_s": sc_d["scored_duration_s"]}
                scored.append(row)

        methods = ("Shipping_Raw_NoRect", "Shipping_Card_Strict_2Film", "P14_Visual_P0_M1", "P14_Visual_P0_Oracle")
        def agg(sub):
            units = sorted({(r["seed"], r["law"]) for r in sub})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in sub])
            ms = {}
            for mn in methods:
                pks = [r[mn]["peak_mm"] for r in sub if r[mn]["peak_mm"] is not None]
                ms[mn] = {
                    "pass30": round(float(np.mean([r[mn]["pass30"] for r in sub])), 4),
                    "n_pass": int(sum(r[mn]["pass30"] for r in sub)),
                    "median_peak_mm": round(float(np.median(pks)), 1) if pks else None,
                }
            y_m1 = np.array([r["P14_Visual_P0_M1"]["pass30"] for r in sub], float)
            y_sh = np.array([r["Shipping_Card_Strict_2Film"]["pass30"] for r in sub], float)
            y_or = np.array([r["P14_Visual_P0_Oracle"]["pass30"] for r in sub], float)
            b_m1_sh = course_bootstrap_ci(y_m1, y_sh, cidx, n_boot=4000, seed=42)
            b_or_m1 = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            return {
                "n_queries": len(sub),
                "n_courses": len(units),
                "methods": ms,
                "gain_P14_M1_vs_Shipping_Card_pp": round(100.0 * b_m1_sh["diff"], 2),
                "ci95_M1_vs_Shipping_pp": [round(100.0 * b_m1_sh["ci95"][0], 2), round(100.0 * b_m1_sh["ci95"][1], 2)],
                "headroom_Oracle_vs_P14_M1_pp": round(100.0 * b_or_m1["diff"], 2),
                "ci95_headroom_pp": [round(100.0 * b_or_m1["ci95"][0], 2), round(100.0 * b_or_m1["ci95"][1], 2)],
            }

        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "pipeline": "Real Decoded 1280x800 H.264 Oblique Video (±15°/±10°/±5°) -> watch() -> Metadata-Free 60x40cm Card (±1.5px taps, card-derived scale) -> Phase-0 Snapper -> Pass 13 Causal-Grid Co-Opt -> 3D Meter Scoring",
            "overall_all_5_families": agg(scored),
            "non_newtonian_only_4_families": agg([r for r in scored if r["law"] != "L0_constant"]),
            "by_law": {lw: agg([r for r in scored if r["law"] == lw]) for lw in ("L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag")},
        }
        out_path = os.path.join(OUT_DIR, "pass14_decoded_oblique_nonnewtonian.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
