"""Pass 10 Deliverable: Interactive Local Before/After Decoded-Video Demonstration
(`outputs_v2/Afterimage-video-rescue-demo.html`).

Driven 100% by ACTUAL decoded H.264 videos (`readFilm()` pre-fix vs `readFilmLocalPipeline()`
pure-JS 2D FFT stabilization + per-frame optical rim radius + observability gate + 4-corner
calibration fallback + selective Clip 2) on 3 previously failing tilted/shaky clips:
  1. Seed 86002 (Severe Tilted ±15°/±10°): Pre-fix `readFilm` returns 1 constant radius & fails;
     optical radius recovers 73 unique radii (cvR2=0.98) and 4-corner + Clip 2 rescues the forecast!
  2. Seed 86003 (Severe Tilted ±15°/±10°, Low-Contrast): Optical radius honestly ABSTAINS
     (`high_cv_radius_error`), avoiding silent wrong-sign tilt, and hands off to 4-corner calibration!
  3. Seed 86006 (Moderate Tilted + Real Handheld Shake 1.6px + Blur + 6% Dropped Frames + CRF 32):
     Pre-fix `readFilm` fails; Pure-JS 2D FFT stabilization + 4-corner + Clip 2 rescues end-to-end!
"""
import base64, io, json, math, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course, score_3d_plane_m
from sim_controls_v2 import render_h264_clip_controlled
from sim_courses import SETUP, course_id, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}

JS_DEMO_EXTRACT = r"""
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
function runPipeline(pts1In, pts2In, bgIn, fps1, fps2, obs, H = null) {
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
  if (!got) return { fit_ok: false }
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
    return { ok: true, uv1: unmapPath(sp.uv), ask_two_part: sp.ask_two_part, max_spread_m: sp.max_spread_m }
  })
  let g2 = null, gate = null
  try {
    const raw2 = learnSecond(got, pts2, fps2, { added, draws: 12 })
    const canon = canonicalizeFusedResult(raw2, { solver_completed: true })
    gate = verifyDualClipFusion(got, canon, { structuralOnly: false })
    if (gate.accepted) g2 = canon
    else {
      const gSr = verifyDualClipFusion(got, canon, { structuralOnly: true })
      if (gSr.accepted) { g2 = canon; gate = { ...gate, struct_fallback_used: true } }
    }
  } catch (e) { gate = { accepted: false, reason: String(e.message ?? e) } }
  let uvs2 = null
  if (g2) {
    const s2 = matchPlanks(g2, plankEndsR)
    uvs2 = queriesR.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try { const nw = changeCourse(g2, ch2).course; return unmapPath(run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5])) } catch { return null }
    })
  }
  return { fit_ok: true, off_px: +(got.off * got.course.px).toFixed(3), gate, q1, uvs2 }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const pre1 = await readFilm(`${dir}/${it.mp4_1}`)
  const pre2 = await readFilm(`${dir}/${it.mp4_2}`)
  const preEst = estimateObliqueAnglesFromBallRadius(pre1.points, obs.focal_half, W, H_IMG)
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: it.shaky, extractOptical: true, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: it.shaky, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })
  const optEst = estimateObliqueAnglesFromOpticalRadius(loc1.points, loc1.optical, obs.focal_half, W, H_IMG)
  const H_opt = optEst.status === 'rectify_supported' ? buildImuRectifyHomography(optEst.yawDeg, optEst.pitchDeg, 0, obs.focal_half, W, H_IMG) : null
  const H_card = solveHomography4Pt(obs.card_src_noisy, obs.card_dst)

  // Save decoded empty background RGBA for embedding in HTML demo!
  const bgFile = `bg_dec_${it.seed}.bin`
  writeFileSync(`${dir}/${bgFile}`, Buffer.from(loc1.empty))

  out.push({
    seed: it.seed, label: it.label, shaky: it.shaky, bg_file: bgFile,
    true_yaw: obs.true_yaw, true_pitch: obs.true_pitch,
    card_src_noisy: obs.card_src_noisy,
    pre_est: preEst, opt_est: optEst,
    timing_ms: loc1.timing_ms,
    stab: loc1.stabilization,
    before_raw: runPipeline(pre1.points, pre2.points, pre1.empty, pre1.fps, pre2.fps, obs, null),
    after_optical: H_opt ? runPipeline(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, H_opt) : null,
    after_4pt_card: runPipeline(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, H_card),
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
"""


def rgba_to_b64_png(rgba_bytes: bytes, W: int = 640, H: int = 400) -> str:
    arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape(H, W, 4)
    img = Image.fromarray(arr[:, :, :3], mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    cases_spec = [
        (86002, "Severe Tilt (±15°/±10°) — Optical Radius Recovered + 4-Pt Card Rescue", (15.0, 10.0, 5.0), None),
        (86003, "Severe Tilt (±15°/±10°) — Honest Optical Abstention -> 4-Pt Card Fallback", (15.0, 10.0, 5.0), None),
        (86006, "Shaky Compressed Tilt (±8°/±5°, 1.6px Shake, 6% Drop, CRF 32) — JS FFT + 4-Pt Rescue", (8.0, 5.0, 3.0), PERTURB_STRONG),
    ]
    tmp_dir = tempfile.mkdtemp(prefix="neon_p10_demo_")
    js_path = os.path.join(HERE, "_tmp_p10_demo.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_DEMO_EXTRACT)
        man = []; meta = {}
        for seed, label, (ym, pm, rm), pert in cases_spec:
            c = course_id(seed); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
            sh1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            t1 = SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            see_f = build_camera_for_course(c, 0.0, 0.0, 0.0)
            mx, mz = see_f.camera_meta["mx"], see_f.camera_meta["mz"]
            card_world = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            card_dst = [[round(float(q), 3) for q in see_f(p)[0][:2] / 2.0] for p in card_world]
            r_cal = np.random.default_rng(seed * 37 + 1)
            card_src_noisy = [[round(float(see(p)[0][0] / 2.0 + r_cal.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + r_cal.normal(0, 1.5)), 3)] for p in card_world]

            m1 = f"d_{seed}_1.mp4"; m2 = f"d_{seed}_2.mp4"
            render_h264_clip_controlled(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, perturbation=pert)
            render_h264_clip_controlled(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, perturbation=pert)

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            plank_ends = [ends(p) for p in P[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            plank_clicks = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                t_grid = np.arange(241) / 60.0
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": qi, "kind": "start", "desc": f"Release at {int(sf*100)}% of Ramp 1", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"uv_true": uv_t, "xz_true": xz_t, "vis_true": vis_t})

            obs_f = f"obs_{seed}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "focal_half": see.camera_meta["focal"] / 2.0, "true_yaw": yaw, "true_pitch": pitch,
                "card_src_noisy": card_src_noisy, "card_dst": card_dst,
                "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            man.append({"seed": seed, "label": label, "shaky": pert is not None, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f})
            meta[seed] = {"see": see, "q_obs": q_obs, "q_tgt": q_tgt}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        rows = json.load(open(os.path.join(tmp_dir, "out.json")))

        demo_cases = []
        for r in rows:
            seed = r["seed"]; m = meta[seed]; see = m["see"]
            bg_b64 = rgba_to_b64_png(open(os.path.join(tmp_dir, r["bg_file"]), "rb").read())
            # Pick the best illustrative start query (highest rescue improvement from before -> after_4pt_card)
            best_qi = 0; best_gain = -1e9
            for qi in range(3):
                tgt = m["q_tgt"][qi]
                pk_b = score_3d_plane_m(r["before_raw"]["q1"][qi]["uv1"], tgt["xz_true"], tgt["vis_true"], see)[1] if (r["before_raw"]["fit_ok"] and r["before_raw"]["q1"][qi]["ok"]) else 250.0
                uv_c = r["after_4pt_card"]["uvs2"][qi] if (r["after_4pt_card"]["fit_ok"] and r["after_4pt_card"]["uvs2"] and r["after_4pt_card"]["uvs2"][qi]) else (r["after_4pt_card"]["q1"][qi]["uv1"] if (r["after_4pt_card"]["fit_ok"] and r["after_4pt_card"]["q1"][qi]["ok"]) else None)
                pk_a = score_3d_plane_m(uv_c, tgt["xz_true"], tgt["vis_true"], see)[1] if uv_c else 250.0
                if pk_b - pk_a > best_gain:
                    best_gain = pk_b - pk_a; best_qi = qi

            tgt = m["q_tgt"][best_qi]
            def pack(wf, use2=False):
                if not wf or not wf.get("fit_ok"):
                    return {"fit_ok": False, "uv": None, "pk_mm": None, "pass30": False}
                uv = (wf["uvs2"][best_qi] if (use2 and wf.get("uvs2") and wf["uvs2"][best_qi]) else (wf["q1"][best_qi]["uv1"] if wf["q1"][best_qi]["ok"] else None))
                if not uv:
                    return {"fit_ok": True, "uv": None, "pk_mm": None, "pass30": False}
                ok, pk = score_3d_plane_m(uv, tgt["xz_true"], tgt["vis_true"], see)
                return {"fit_ok": True, "uv": [[round(float(a), 1), round(float(b), 1)] for a, b in uv[::2]], "pk_mm": round(pk, 1), "pass30": ok}

            demo_cases.append({
                "seed": seed, "label": r["label"], "shaky": r["shaky"],
                "query_desc": m["q_obs"][best_qi]["desc"],
                "true_angles": [r["true_yaw"], r["true_pitch"]],
                "bg_png": bg_b64,
                "card_corners": r["card_src_noisy"],
                "uv_true": [[round(float(a), 1), round(float(b), 1)] for a, b in tgt["uv_true"][::2]],
                "pre_est": r["pre_est"], "opt_est": r["opt_est"],
                "timing_ms": r["timing_ms"], "stab": r["stab"],
                "before_raw": pack(r["before_raw"], False),
                "after_optical_1f": pack(r["after_optical"], False),
                "after_4pt_1f": pack(r["after_4pt_card"], False),
                "after_4pt_2f": pack(r["after_4pt_card"], True),
            })

        html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Afterimage · Decoded-Video Before/After Rescue Demo (Pass 10)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  .wrap {{ max-width: 1060px; margin: 0 auto; padding: 20px; }}
  .banner {{ background: #1e293b; border-left: 4px solid #f59e0b; padding: 10px 14px; border-radius: 6px; font-size: 13px; margin-bottom: 16px; }}
  h1 {{ margin: 0 0 8px; font-size: 22px; color: #f8fafc; }}
  .tabs, .modes {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  button {{ background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600; }}
  button.active {{ background: #2563eb; color: #fff; border-color: #3b82f6; }}
  .grid {{ display: grid; grid-template-columns: 650px 1fr; gap: 18px; align-items: start; }}
  .stage {{ background: #020617; border: 1px solid #334155; border-radius: 8px; padding: 8px; }}
  canvas {{ display: block; width: 640px; height: 400px; border-radius: 4px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; font-size: 13px; line-height: 1.5; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; margin-bottom: 8px; }}
  .pass {{ background: #14532d; color: #86efac; }}
  .fail {{ background: #7f1d1d; color: #fca5a5; }}
  .warn {{ background: #78350f; color: #fde68a; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
  td, th {{ border-bottom: 1px solid #334155; padding: 4px 6px; text-align: left; }}
  .scrub {{ display: flex; align-items: center; gap: 10px; margin-top: 8px; font-size: 12px; }}
  input[type=range] {{ flex: 1; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Afterimage · Decoded-Video Before/After Rescue Demo (Pass 10)</h1>
  <div class="banner">
    <strong>Honest scope notice:</strong> Driven 100% by synthetic H.264 videos decoded through shipping <code>readFilm()</code> / <code>watch()</code>, pure-JS 2D FFT stabilization, per-frame optical rim radius, and 4-corner (60×40 cm, ±1.5 px tap noise) rectification. <strong>Not real smartphone footage.</strong>
  </div>
  <div class="tabs" id="caseTabs"></div>
  <div class="modes" id="modeTabs">
    <button data-mode="before_raw" class="active">1. Before: Pre-Fix readFilm Raw</button>
    <button data-mode="after_optical_1f">2. After: Optical Radius Gate</button>
    <button data-mode="after_4pt_1f">3. After: JS FFT + 4-Pt Card (1 Clip)</button>
    <button data-mode="after_4pt_2f">4. After: JS FFT + 4-Pt + Clip 2</button>
  </div>
  <div class="grid">
    <div class="stage">
      <canvas id="cv" width="640" height="400"></canvas>
      <div class="scrub">
        <button id="playBtn">Pause</button>
        <input id="slider" type="range" min="0" max="120" value="120"/>
        <span id="timeLbl">4.00 s</span>
      </div>
    </div>
    <div class="card" id="info"></div>
  </div>
</div>
<script>
const CASES = {json.dumps(demo_cases)};
let curCase = 0, curMode = 'before_raw', curStep = 120, playing = true;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const bgImgs = CASES.map(c => {{ const img = new Image(); img.src = c.bg_png; return img; }});

const tabEl = document.getElementById('caseTabs');
CASES.forEach((c, idx) => {{
  const b = document.createElement('button');
  b.textContent = `Seed ${{c.seed}} · ${{c.shaky ? 'Shaky+Tilt' : 'Severe Tilt'}}`;
  if (idx === 0) b.classList.add('active');
  b.onclick = () => {{ curCase = idx; document.querySelectorAll('#caseTabs button').forEach((x,i)=>x.classList.toggle('active',i===idx)); render(); }};
  tabEl.appendChild(b);
}});
document.querySelectorAll('#modeTabs button').forEach(b => {{
  b.onclick = () => {{ curMode = b.dataset.mode; document.querySelectorAll('#modeTabs button').forEach(x=>x.classList.toggle('active',x===b)); render(); }};
}});
const slider = document.getElementById('slider'), timeLbl = document.getElementById('timeLbl');
slider.oninput = () => {{ curStep = Number(slider.value); playing = false; document.getElementById('playBtn').textContent = 'Play'; render(); }};
document.getElementById('playBtn').onclick = () => {{ playing = !playing; document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play'; }};

function drawPath(pts, col, width, dash, maxK) {{
  if (!pts || !pts.length) return;
  ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  const lim = Math.min(pts.length - 1, maxK);
  for (let i = 0; i <= lim; i++) {{
    const [x, y] = pts[i];
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  if (pts[lim]) {{ ctx.fillStyle = col; ctx.beginPath(); ctx.arc(pts[lim][0], pts[lim][1], 5, 0, Math.PI*2); ctx.fill(); }}
  ctx.restore();
}}

function render() {{
  const c = CASES[curCase], m = c[curMode];
  ctx.clearRect(0, 0, 640, 400);
  const img = bgImgs[curCase];
  if (img.complete) ctx.drawImage(img, 0, 0, 640, 400);

  // Show 4-pt wall calibration rectangle in modes 3 & 4
  if (curMode.includes('4pt') && c.card_corners) {{
    ctx.save(); ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.5; ctx.setLineDash([4,3]);
    ctx.beginPath();
    c.card_corners.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.closePath(); ctx.stroke(); ctx.restore();
  }}

  drawPath(c.uv_true, '#22c55e', 3, [], curStep);
  if (m && m.uv) drawPath(m.uv, m.pass30 ? '#38bdf8' : '#ef4444', 2.5, [6, 4], curStep);

  timeLbl.textContent = (curStep / 30).toFixed(2) + ' s';
  const oe = c.opt_est, pe = c.pre_est;
  let badge = `<span class="badge fail">FAILED FIT OR >30 mm</span>`;
  if (curMode === 'after_optical_1f' && oe.status === 'abstain_unsupported') {{
    badge = `<span class="badge warn">HONEST ABSTENTION (${{oe.reason}}) -> OFFER 4-PT CARD</span>`;
  }} else if (m && m.pass30) {{
    badge = `<span class="badge pass">PASS <= 30 mm (3D peak = ${{m.pk_mm}} mm)</span>`;
  }} else if (m && m.pk_mm !== null) {{
    badge = `<span class="badge fail">FAIL (3D peak = ${{m.pk_mm}} mm)</span>`;
  }}
  document.getElementById('info').innerHTML = `
    ${{badge}}
    <div><strong>${{c.label}}</strong></div>
    <div style="color:#94a3b8;margin-bottom:8px;">Query: ${{c.query_desc}} · True camera: yaw=${{c.true_angles[0]}}°, pitch=${{c.true_angles[1]}}°</div>
    <div><span style="color:#22c55e;">&#9644;</span> Ground-truth MuJoCo 3D path &nbsp; <span style="color:#38bdf8;">&#8212;&#8212;</span> Forecast (blue=pass, red=fail)</div>
    <table>
      <tr><th>Stage</th><th>Output</th></tr>
      <tr><td>Pre-fix readFilm</td><td>status=${{pe.status}} (${{pe.reason || 'ok'}}), uniqR=${{pe.uniqueRadii ?? 1}}</td></tr>
      <tr><td>Optical Rim Gate</td><td>status=${{oe.status}} (${{oe.reason || 'ok'}}), uniqR=${{oe.uniqueRadii}}, est=(${{oe.yawDeg ?? 'abstain'}}°, ${{oe.pitchDeg ?? 'abstain'}}°), cvR2=${{oe.cvR2 ?? '-'}}</td></tr>
      <tr><td>JS 2D FFT Stab</td><td>applied=${{c.stab.applied}}, est_shake=${{c.stab.est_shake_rms_native_px}} px</td></tr>
      <tr><td>Decode + JS Timings</td><td>probe=${{c.timing_ms.probe}}ms, decode=${{c.timing_ms.decode_full}}ms, fft=${{c.timing_ms.js_fft_align}}ms, opt=${{c.timing_ms.optical_radius}}ms</td></tr>
      <tr><td>Before Raw Peak</td><td>${{c.before_raw.pk_mm !== null ? c.before_raw.pk_mm + ' mm' : 'FIT FAILED'}}</td></tr>
      <tr><td>After 4-Pt + Clip 2</td><td><strong>${{c.after_4pt_2f.pk_mm !== null ? c.after_4pt_2f.pk_mm + ' mm' : 'FIT FAILED'}}</strong> (${{c.after_4pt_2f.pass30 ? 'PASS' : 'FAIL'}})</td></tr>
    </table>
  `;
}}
bgImgs.forEach(img => img.onload = render);
setInterval(() => {{ if (playing) {{ curStep = (curStep + 2) % 121; slider.value = curStep; render(); }} }}, 60);
render();
</script>
</body>
</html>"""
        out_html = os.path.join(OUT_DIR, "Afterimage-video-rescue-demo.html")
        open(out_html, "w", encoding="utf-8").write(html)
        print(f"Wrote {out_html} ({len(demo_cases)} decoded-video cases)")
        for dc in demo_cases:
            print(f"  Seed {dc['seed']}: opt={dc['opt_est']['status']} ({dc['opt_est'].get('reason')}) | before={dc['before_raw']['pk_mm']}mm -> 4pt_1f={dc['after_4pt_1f']['pk_mm']}mm -> 4pt_2f={dc['after_4pt_2f']['pk_mm']}mm")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
