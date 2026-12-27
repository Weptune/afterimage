"""Pass 10 (Priority 1 & 2): End-to-End Decoded H.264 Video Benchmark & Paired Gate Audit.

Evaluates the COMPLETE vertical workflow through actual decoded H.264 video (`readFilm` pre-fix
comparator vs `readFilmLocalPipeline` with pure-JS 2D FFT stabilization + per-frame full-res
optical rim radius + observability gate + 4-corner fallback + oracle-assisted IMU control):

  1. Development Panel (`86000`-series, exact 12 courses from Codex `angle.py` incl. 86001/02/03):
       - `clean_frontal`              (0/0/0 deg, CRF 22)
       - `clean_moderate`             (±8/±5/±3 deg, CRF 22)
       - `clean_severe`               (±15/±10/±5 deg, CRF 22)
       - `shaky_compressed_moderate`  (±8/±5/±3 deg + 1.6px shake, 0.8 blur, 6% drop, CRF 32!)
  2. Separate Frozen Disjoint Replication (`86500`-series, 8 brand-new layout-disjoint courses):
       - `clean_frontal`, `clean_severe`, `shaky_compressed_moderate` (zero code/threshold changes!)

Strictly paired across ALL methods:
  - Same first & second clips, same fixed world edits, same second-film noise seed & draws=12.
  - Compares structural-only vs structural+statistical repaired gate v3.1.0 (`safe_second_fit.mjs`)
    with full rejection-reason breakdown, rescued/lost queries, and per-course clip counts.
  - Scores every trajectory in TRUE 3D METERS on the `y=0` plane via `see.unproject_y0`!
  - Saves raw per-query rows (`pass10_decoded_video_rows.csv`) + full JSON + timing breakdown.
  - Explicitly labels rendered H.264 clips as synthetic video (NOT real smartphone footage) and
    explicitly labels simulated IMU with known scene-relative yaw as an oracle-assisted control!
"""
import argparse, csv, json, math, os, shutil, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course, score_3d_plane_m
from sim_controls_v2 import render_h264_clip_controlled
from sim_courses import SETUP, course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}

JS_P10_VIDEO = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import {
  canonicalizeFusedResult,
  computeCanonicalCounterfactualSpread,
  verifyDualClipFusion,
} from './export_production/epistemic_selector.mjs'
import {
  applyHomographyPt,
  buildImuRectifyHomography,
  estimateObliqueAnglesFromBallRadius,
  estimateObliqueAnglesFromOpticalRadius,
  invert3x3,
  rectifyRgbaImage,
  rectifyTrackedPoints,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'
import { cleanTrackedPoints } from './export_production/video_track_stabilizer.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const T_HZ = 60, T_STEPS = 241, W = 640, H_IMG = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)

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

function evalWorkflow(pts1In, pts2In, bgIn, fps1, fps2, obs, H = null) {
  const useH = Array.isArray(H) && H.length === 9
  const Hinv = useH ? invert3x3(H) : null
  const mapPt = p => useH ? applyHomographyPt(H, p[0], p[1]) : p
  const unmapPath = uv => (!uv || !useH) ? uv : uv.map(p => applyHomographyPt(Hinv, p[0], p[1]) ?? p)

  const pts1 = useH ? rectifyTrackedPoints(pts1In, H) : pts1In
  const pts2 = useH ? rectifyTrackedPoints(pts2In, H) : pts2In
  const bg = useH ? rectifyRgbaImage(bgIn, W, H_IMG, H) : bgIn
  const seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    if (seen[0] < 0 || seen[1] - seen[0] < 15) throw Error('few_pts')
    got = learnFilm(pts1, fps1, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H: H_IMG } })
  } catch {}
  if (!got) return { fit_ok: false, gate_stat: { accepted: false, reason: 'clip1_fit_failed' }, gate_struct: { accepted: false, reason: 'clip1_fit_failed' } }

  const plankEndsR = obs.plank_ends.map(([a, b]) => [mapPt(a), mapPt(b)])
  const plankClicksR = obs.plank_clicks.map(mapPt)
  const tableClickR = obs.table_click ? mapPt(obs.table_click) : null
  const queriesR = obs.queries.map(q => q.kind === 'start'
    ? { ...q, start_px: mapPt(q.start_px) }
    : { ...q, old_ends: [mapPt(q.old_ends[0]), mapPt(q.old_ends[1])], new_ends: [mapPt(q.new_ends[0]), mapPt(q.new_ends[1])] }
  )

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, plankEndsR), added = []
  plankClicksR.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H_IMG, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (tableClickR && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H_IMG, course.r, at(tableClickR), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = queriesR.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H: H_IMG })
    return { ok: true, uv1: unmapPath(sp.uv), ask_binary: sp.ask_binary, ask_two_part: sp.ask_two_part, max_spread_m: sp.max_spread_m }
  })

  // Paired Clip-2 fusion: EXACT same learnSecond call (draws=12), evaluated under BOTH
  // structural-only AND structural+statistical v3.1.0 gates!
  let gStruct = null, gStat = null, gateStruct = null, gateStat = null
  try {
    const raw2 = learnSecond(got, pts2, fps2, { added, draws: 12 })
    const canon = canonicalizeFusedResult(raw2, { solver_completed: true })
    gateStruct = verifyDualClipFusion(got, canon, { structuralOnly: true })
    gateStat = verifyDualClipFusion(got, canon, { structuralOnly: false })
    if (gateStruct.accepted) gStruct = canon
    if (gateStat.accepted) gStat = canon
  } catch (e) {
    const msg = String(e.message ?? e)
    gateStruct = { accepted: false, reason: msg, rejection_category: 'solver_error' }
    gateStat = { accepted: false, reason: msg, rejection_category: 'solver_error' }
  }

  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, plankEndsR)
    return queriesR.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try {
        const nw = changeCourse(g2, ch2).course
        return unmapPath(run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]))
      } catch { return null }
    })
  }
  return {
    fit_ok: true,
    off_px: +(got.off * got.course.px).toFixed(3),
    gate_struct: { accepted: gateStruct.accepted, reason: gateStruct.reason, category: gateStruct.rejection_category },
    gate_stat: { accepted: gateStat.accepted, reason: gateStat.reason, category: gateStat.rejection_category, clip1_rms_px: gateStat.clip1_rms_px, clip2_rms_px: gateStat.clip2_rms_px },
    queries: q1,
    uvs_struct: roll2(gStruct),
    uvs_stat: roll2(gStat),
  }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  // 1. Pre-fix comparator: exact shipping mcp/film.mjs readFilm()
  const pre1 = await readFilm(`${dir}/${it.mp4_1}`)
  const pre2 = await readFilm(`${dir}/${it.mp4_2}`)
  const preEst = estimateObliqueAnglesFromBallRadius(pre1.points, obs.focal_half, W, H_IMG)

  // 2. Unified local JS pipeline: Pure-JS 2D FFT stabilization (shared reference across Clip 1 & 2!) + optical radius + track cleanup
  const useStab = it.cond.startsWith('shaky')
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: useStab, extractOptical: true, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })
  const optEst = estimateObliqueAnglesFromOpticalRadius(loc1.points, loc1.optical, obs.focal_half, W, H_IMG)

  // Separate JS track-clean-only on raw readFilm() output
  const clean1Only = cleanTrackedPoints(pre1.points).points
  const clean2Only = cleanTrackedPoints(pre2.points).points

  // Build candidate homographies
  const H_opt = optEst.status === 'rectify_supported'
    ? buildImuRectifyHomography(optEst.yawDeg, optEst.pitchDeg, 0, obs.focal_half, W, H_IMG)
    : null
  const H_card = solveHomography4Pt(obs.card_src_noisy, obs.card_dst)
  const H_imu_ctrl = buildImuRectifyHomography(obs.imu_noisy.yaw, obs.imu_noisy.pitch, obs.imu_noisy.roll, obs.focal_half, W, H_IMG)

  // Evaluate workflows on the EXACT same decoded clips
  const wfRaw = evalWorkflow(pre1.points, pre2.points, pre1.empty, pre1.fps, pre2.fps, obs, null)
  const wfCleanOnly = evalWorkflow(clean1Only, clean2Only, pre1.empty, pre1.fps, pre2.fps, obs, null)
  const wfJsFftOnly = evalWorkflow(loc1.rawPoints, loc2.rawPoints, loc1.empty, loc1.fps, loc2.fps, obs, null)
  const wfJsFftClean = evalWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, null)
  const wfOpticalAuto = H_opt
    ? evalWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, H_opt)
    : wfJsFftClean // Clean abstention -> falls back to original (stabilized) forecast with warning!
  const wfCard4Pt = evalWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, H_card)
  const wfImuCtrl = evalWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, H_imu_ctrl)

  out.push({
    panel: it.panel, seed: it.seed, cond: it.cond,
    true_yaw: obs.true_yaw, true_pitch: obs.true_pitch,
    pre_est: preEst, opt_est: optEst,
    stabilization_d1: loc1.stabilization,
    stabilization_d2: loc2.stabilization,
    timing_d1_ms: loc1.timing_ms,
    timing_d2_ms: loc2.timing_ms,
    workflows: {
      pre_fix_raw: wfRaw,
      js_track_clean_only: wfCleanOnly,
      js_fft_stab_only: wfJsFftOnly,
      js_fft_plus_clean: wfJsFftClean,
      js_fft_plus_optical_auto: wfOpticalAuto,
      js_fft_plus_4pt_card_60x40cm: wfCard4Pt,
      oracle_assisted_imu_control: wfImuCtrl,
    },
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} decoded H.264 clip-sets`)
"""


def select_disjoint_seeds(start: int, n: int, exclude_fps: set):
    seeds, s = [], start
    while len(seeds) < n:
        fp = layout_fingerprint(course_id(s))
        if fp not in exclude_fps:
            seeds.append(s)
            exclude_fps.add(fp)
        s += 1
    return seeds


def main():
    p9a = json.load(open(os.path.join(OUT_DIR, "pass9a_self_supervised_oblique.json")))
    dev_seeds = p9a["seeds"][:12]  # Exact 12 seeds from Codex angle.py (incl. 86001, 86002, 86003!)

    # Separate disjoint replication panel from 86500+ (zero layout overlap with train/cal/dev/86000!)
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in p9a["seeds"]}
    )
    rep_seeds = select_disjoint_seeds(86500, 8, used_fps)

    tmp_dir = tempfile.mkdtemp(prefix="neon_p10_vid_")
    js_path = os.path.join(HERE, "_tmp_p10_vid.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_P10_VIDEO)
        jobs = []
        meta = {}
        dev_conds = [
            ("clean_frontal", (0.0, 0.0, 0.0), None),
            ("clean_moderate", (8.0, 5.0, 3.0), None),
            ("clean_severe", (15.0, 10.0, 5.0), None),
            ("shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG),
        ]
        rep_conds = [
            ("clean_frontal", (0.0, 0.0, 0.0), None),
            ("clean_severe", (15.0, 10.0, 5.0), None),
            ("shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG),
        ]

        # Precompute MuJoCo courses once per seed
        course_data = {}
        for seed in sorted(set(dev_seeds + rep_seeds)):
            c = course_id(seed); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
            sh1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            t1 = SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            r_q = np.random.default_rng(seed + 777)
            q_runs = []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                q_runs.append(("start", qi, sf, SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480), None))
            for mi in range(3):
                k = int(r_q.integers(0, len(P) - 1))
                a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
                m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
                d_vec = (b_arr - a_arr) / 2.0
                w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
                d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang), d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
                if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]): d_rot[1] = -0.05 * abs(d_rot[0])
                new_P = [dict(p) for p in P]
                new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
                q_runs.append(("moved", 3 + mi, k, SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P), new_P[k]))
            signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
            see_f = build_camera_for_course(c, 0.0, 0.0, 0.0)
            mx, mz = see_f.camera_meta["mx"], see_f.camera_meta["mz"]
            # Explicitly documented 60 cm x 40 cm planar wall reference rectangle
            card_world = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            card_dst = [[round(float(q), 3) for q in see_f(p)[0][:2] / 2.0] for p in card_world]
            course_data[seed] = (c, P, t1, t2, q_runs, signs, card_world, card_dst)

        for panel, slist, clist in [("dev_86000", dev_seeds, dev_conds), ("rep_86500", rep_seeds, rep_conds)]:
            for seed in slist:
                for cname, angs, pert in clist:
                    jobs.append((panel, seed, cname, angs, pert))

        def _render_job(j):
            panel, seed, cname, (ym, pm, rm), pert = j
            c, P, t1, t2, q_runs, signs, card_world, card_dst = course_data[seed]
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            m1 = f"{panel}_{seed}_{cname}_d1.mp4"
            m2 = f"{panel}_{seed}_{cname}_d2.mp4"
            render_h264_clip_controlled(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, perturbation=pert)
            render_h264_clip_controlled(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, perturbation=pert)

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            plank_ends = [ends(p) for p in P[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            plank_clicks = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]
            r_cal = np.random.default_rng(seed * 37 + len(cname))
            imu_noisy = {"yaw": float(yaw + r_cal.normal(0, 1.5)), "pitch": float(pitch + r_cal.normal(0, 1.5)), "roll": float(roll + r_cal.normal(0, 1.0))}
            card_src_noisy = [[round(float(see(p)[0][0] / 2.0 + r_cal.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + r_cal.normal(0, 1.5)), 3)] for p in card_world]

            q_obs, q_tgt = [], []
            for kind, qid, param, tq, new_pk in q_runs:
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                t_grid = np.arange(241) / 60.0
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                if kind == "start":
                    q_obs.append({"qid": qid, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                else:
                    q_obs.append({"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            obs_f = f"obs_{panel}_{seed}_{cname}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "focal_half": see.camera_meta["focal"] / 2.0, "true_yaw": yaw, "true_pitch": pitch,
                "imu_noisy": imu_noisy, "card_src_noisy": card_src_noisy, "card_dst": card_dst,
                "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"panel": panel, "seed": seed, "cond": cname, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, (panel, seed, cname), {"see": see, "queries": q_tgt}

        man = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            for mrec, key, mval in ex.map(_render_job, jobs):
                man.append(mrec)
                meta[key] = mval
        print(f"Rendered all {len(man)} H.264 clip-pairs (4 workers) in {time.perf_counter()-t0:.1f}s", flush=True)

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = {(r["panel"], r["seed"], r["cond"]): r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        # Score ALL workflows & write raw per-query CSV rows!
        wf_names = [
            "pre_fix_raw", "js_track_clean_only", "js_fft_stab_only", "js_fft_plus_clean",
            "js_fft_plus_optical_auto", "js_fft_plus_4pt_card_60x40cm", "oracle_assisted_imu_control",
        ]
        csv_rows = []
        summary = {
            "dev_seeds": dev_seeds, "rep_seeds": rep_seeds,
            "note": "All video clips are synthetic H.264 renders tracked through actual shipping readFilm/watch — NOT real smartphone footage. IMU control uses known scene-relative yaw (+/-1.5 deg) and is an oracle-assisted control. 4-pt card uses 60x40 cm wall reference (+/-1.5 px taps).",
            "wall_s": round(time.perf_counter() - t0, 1),
            "panels": {},
        }

        for panel, slist, clist in [("dev_86000", dev_seeds, dev_conds), ("rep_86500", rep_seeds, rep_conds)]:
            summary["panels"][panel] = {}
            for cname, _, _ in clist:
                N = len(slist) * 6; cidx = np.arange(N) // 6
                # Angle & observability diagnostics
                pre_statuses = Counter(); opt_statuses = Counter(); opt_reasons = Counter()
                opt_yaw_errs = []; opt_pitch_errs = []; pre_silent_zero_high = 0; opt_silent_zero_high = 0
                timings = {"probe": [], "decode_full": [], "js_fft_align": [], "watch_track": [], "optical_radius": [], "total": []}
                for s in slist:
                    r = rows[(panel, s, cname)]
                    pe, oe = r["pre_est"], r["opt_est"]
                    pre_statuses[pe["status"]] += 1
                    opt_statuses[oe["status"]] += 1
                    if oe.get("reason"): opt_reasons[oe["reason"]] += 1
                    if pe["status"] == "known_frontal" and math.hypot(r["true_yaw"], r["true_pitch"]) >= 5.0:
                        pre_silent_zero_high += 1
                    if oe["status"] == "known_frontal" and math.hypot(r["true_yaw"], r["true_pitch"]) >= 5.0:
                        opt_silent_zero_high += 1
                    if oe["observable"] and oe["yawDeg"] is not None:
                        opt_yaw_errs.append(abs(oe["yawDeg"] - r["true_yaw"]))
                        opt_pitch_errs.append(abs(oe["pitchDeg"] - r["true_pitch"]))
                    for tk in timings:
                        timings[tk].append(r["timing_d1_ms"][tk])

                cres = {
                    "n_courses": len(slist), "total_q": N,
                    "pre_fix_status_counts": dict(pre_statuses),
                    "optical_status_counts": dict(opt_statuses),
                    "optical_abstain_reasons": dict(opt_reasons),
                    "pre_silent_frontal_on_tilted": pre_silent_zero_high,
                    "opt_silent_frontal_on_tilted": opt_silent_zero_high,
                    "opt_accepted_yaw_mae_deg": round(float(np.mean(opt_yaw_errs)), 2) if opt_yaw_errs else None,
                    "opt_accepted_pitch_mae_deg": round(float(np.mean(opt_pitch_errs)), 2) if opt_pitch_errs else None,
                    "median_timing_d1_ms": {tk: round(float(np.median(v)), 1) for tk, v in timings.items()},
                    "workflows": {},
                }

                for wname in wf_names:
                    f1 = np.zeros(N, bool); f2_st = np.zeros(N, bool); f2_sr = np.zeros(N, bool)
                    mt = np.zeros(N, bool); mb = np.zeros(N, bool)
                    fit_ok = acc_st = acc_sr = 0
                    rej_stat = Counter(); rej_struct = Counter()
                    for ci, s in enumerate(slist):
                        r = rows[(panel, s, cname)]; w = r["workflows"][wname]; m = meta[(panel, s, cname)]; see = m["see"]
                        if not w.get("fit_ok"):
                            rej_stat["clip1_fit_failed"] += 1; rej_struct["clip1_fit_failed"] += 1
                            continue
                        fit_ok += 1
                        if w["gate_stat"]["accepted"]: acc_st += 1
                        else: rej_stat[w["gate_stat"]["reason"]] += 1
                        if w["gate_struct"]["accepted"]: acc_sr += 1
                        else: rej_struct[w["gate_struct"]["reason"]] += 1

                        for qi in range(6):
                            g = ci * 6 + qi; q = w["queries"][qi]; tgt = m["queries"][qi]
                            if not q.get("ok"): continue
                            ok1, pk1 = score_3d_plane_m(q["uv1"], tgt["xz_true"], tgt["vis_true"], see)
                            f1[g] = ok1; mb[g] = bool(q["ask_binary"]); mt[g] = bool(q["ask_two_part"])
                            ok2_st, pk2_st = score_3d_plane_m(w["uvs_stat"][qi], tgt["xz_true"], tgt["vis_true"], see) if (w["uvs_stat"] and w["uvs_stat"][qi] is not None) else (ok1, pk1)
                            ok2_sr, pk2_sr = score_3d_plane_m(w["uvs_struct"][qi], tgt["xz_true"], tgt["vis_true"], see) if (w["uvs_struct"] and w["uvs_struct"][qi] is not None) else (ok1, pk1)
                            f2_st[g] = ok2_st; f2_sr[g] = ok2_sr
                            csv_rows.append({
                                "panel": panel, "seed": s, "cond": cname, "workflow": wname, "qid": qi,
                                "fit_ok": 1, "ask_two_part": int(mt[g]), "ok_1f": int(ok1), "pk1_mm": round(pk1, 1),
                                "ok_2f_stat": int(ok2_st), "ok_2f_struct": int(ok2_sr),
                                "gate_stat_reason": w["gate_stat"]["reason"] or "accepted",
                                "gate_struct_reason": w["gate_struct"]["reason"] or "accepted",
                                "opt_status": r["opt_est"]["status"], "opt_yaw": r["opt_est"]["yawDeg"], "opt_pitch": r["opt_est"]["pitchDeg"],
                            })

                    tp_st = np.where(mt, f2_st, f1)
                    tp_sr = np.where(mt, f2_sr, f1)
                    bin_st = np.where(mb, f2_st, f1)
                    cres["workflows"][wname] = {
                        "fit_ok_courses": fit_ok,
                        "gate_stat_accepted_courses": acc_st,
                        "gate_struct_accepted_courses": acc_sr,
                        "gate_stat_rejections": dict(rej_stat),
                        "gate_struct_rejections": dict(rej_struct),
                        "always_one": {"correct": int(f1.sum()), "all30": round(float(f1.mean()), 4)},
                        "always_two_stat": {"correct": int(f2_st.sum()), "all30": round(float(f2_st.mean()), 4), "rescued": int((f2_st & ~f1).sum()), "broken": int((~f2_st & f1).sum())},
                        "always_two_struct": {"correct": int(f2_sr.sum()), "all30": round(float(f2_sr.mean()), 4), "rescued": int((f2_sr & ~f1).sum()), "broken": int((~f2_sr & f1).sum())},
                        "binary_stat": {"correct": int(bin_st.sum()), "all30": round(float(bin_st.mean()), 4), "asked_q": int(mb.sum())},
                        "two_part_stat": {"correct": int(tp_st.sum()), "all30": round(float(tp_st.mean()), 4), "asked_q": int(mt.sum()), "rescued": int((tp_st & ~f1).sum()), "broken": int((~tp_st & f1).sum())},
                        "two_part_struct": {"correct": int(tp_sr.sum()), "all30": round(float(tp_sr.mean()), 4), "asked_q": int(mt.sum()), "rescued": int((tp_sr & ~f1).sum()), "broken": int((~tp_sr & f1).sum())},
                    }
                summary["panels"][panel][cname] = cres
                print(f"\n=== [{panel.upper()} | {cname}] opt_status={dict(opt_statuses)} silent_err={opt_silent_zero_high} yawMAE={cres['opt_accepted_yaw_mae_deg']} pitchMAE={cres['opt_accepted_pitch_mae_deg']} | med_ms={cres['median_timing_d1_ms']['total']}ms (fft={cres['median_timing_d1_ms']['js_fft_align']}, opt={cres['median_timing_d1_ms']['optical_radius']}) ===")
                for wn in wf_names:
                    v = cres["workflows"][wn]
                    print(f"  {wn:30s}: fit={v['fit_ok_courses']:2d}/{len(slist)} | 1f={100*v['always_one']['all30']:5.1f}% | tp_stat={100*v['two_part_stat']['all30']:5.1f}% (+{v['two_part_stat']['rescued']}/-{v['two_part_stat']['broken']}) | tp_struct={100*v['two_part_struct']['all30']:5.1f}% (+{v['two_part_struct']['rescued']}/-{v['two_part_struct']['broken']})")

        out_json = os.path.join(OUT_DIR, "pass10_decoded_video_benchmark.json")
        json.dump(summary, open(out_json, "w"), indent=2)
        out_csv = os.path.join(OUT_DIR, "pass10_decoded_video_rows.csv")
        if csv_rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                wcsv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                wcsv.writeheader()
                wcsv.writerows(csv_rows)
        print(f"\nSaved -> {out_json} & {out_csv} ({summary['wall_s']}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
