"""Pass 17B (First-Ever Real Decoded H.264 Identical-Demo-1 Twins — 100% Pure-JS Browser Stack, Zero Training!):
Renders 24 real 1280x800 60 fps H.264 MP4s across the 6 matched Identical-Demo-1 twin pairs:
  - Demo 1 MP4 (92% release): visually & kinematically IDENTICAL between Twin A (L1 softening on h_idx)
    and Twin B (L5 hardening on h_idx) because Demo 1 never touches h_idx!
  - Negative-Control Clip 2 MP4 (82% release): still does NOT touch h_idx -> posterior MUST stay wide!
  - Distinguishing Clip 2A & 2B MP4s (35% release): hits h_idx -> Twin A & Twin B diverge!

Decodes EVERY MP4 through `ffmpeg` + shipping `watch()`, detects planks visually via `plankAt()` on the
decoded empty background, recovers scale strictly from a 60x40 cm card width (unwarped frontal), trims
sub-frame release timing via `extractTrimmedTrackSubframe`, snaps contacts via `contact_geometry_snapper.mjs`,
and runs our 100% pure-JS browser-loadable `nonnewtonian_m1_fitter.mjs` v1.2.0 (`perSurfaceContact: true`
vs `global` vs `swapped` + observable-only Bayesian posterior discovering candidate hidden surfaces strictly
from `hit_query - hit_demo1`)!

ZERO GT tracks, ZERO GT geometry, ZERO GT `h_idx`, ZERO Python fitting, ZERO neural training!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_per_scene_headroom import (
    build_exact_torch_world_from_si,
    make_si_planks,
    rollout_torch,
    score_uv_mm,
    select_fresh_dev_seeds,
    simulate_independent_si,
    traj_to_uv_vis,
)
from pass11_tap_sensitivity import score_trajectory_detailed
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_TWINS_H264 = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { plankAt } from '../../src/film-course.js'
import { initPhysics } from '../../src/physics.js'
import { snapWorldContactGeometry } from './export_production/contact_geometry_snapper.mjs'
import {
  buildVisualWorldFromPlanks,
  extractTrimmedTrackSubframe,
  fitNonNewtonianM1AndDrag,
  predictCounterfactualM1AndDrag,
  simulateSiCourseWithDrag,
  startPxToSiS,
  worldPxToSiPlanks,
} from './export_production/nonnewtonian_m1_fitter.mjs'
import { deriveCanonicalCardDestination } from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile, outFile] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))
const W = 640, H_IMG = 400

// Helper: discover which surfaces a rollout touches (observable-only, ZERO GT h_idx!)
function touchedSurfaces(planks, ballR, turn, startS, pxPerM) {
  const hits = new Set([0])
  const xz = simulateSiCourseWithDrag(planks, ballR, turn, startS, pxPerM, { returnXz: true })
  for (let k = 1; k < planks.length; k++) {
    const p = planks[k]
    const ax = p.a[0], az = p.a[1], bx = p.b[0], bz = p.b[1]
    const L = Math.hypot(bx - ax, bz - az)
    const tx = (bx - ax) / L, tz = (bz - az) / L
    let nx = -tz, nz = tx
    if (nz < 0) { nx = -nx; nz = -nz }
    for (let i = 0; i < xz.length; i++) {
      const dx = xz[i][0] - ax, dz = xz[i][1] - az
      const al = dx * tx + dz * tz
      const dn = dx * nx + dz * nz - ballR
      if (al >= -0.02 && al <= L + 0.02 && Math.abs(dn) < 0.018) { hits.add(k); break }
    }
  }
  return hits
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const derived = deriveCanonicalCardDestination(obs.card_taps, 0.60, 0.40)
  const sc = derived.px_per_m

  const locD1 = await readFilmLocalPipeline(`${dir}/${it.mp4_d1}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locNeg = await readFilmLocalPipeline(`${dir}/${it.mp4_neg}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locDA = await readFilmLocalPipeline(`${dir}/${it.mp4_distA}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locDB = await readFilmLocalPipeline(`${dir}/${it.mp4_distB}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })

  const trD1 = extractTrimmedTrackSubframe(locD1.points)
  const trNeg = extractTrimmedTrackSubframe(locNeg.points)
  const trDA = extractTrimmedTrackSubframe(locDA.points)
  const trDB = extractTrimmedTrackSubframe(locDB.points)

  const rPx = (obs.size / 2) * sc
  const at = p => [p[0] - 0.5, p[1] - 0.5]
  const planksRaw = obs.plank_clicks.map(clk => plankAt(locD1.empty, W, H_IMG, rPx, at(clk)))
  const lowY = planksRaw.filter(Boolean).length ? Math.max(...planksRaw.filter(Boolean).flatMap(p => [p.a[1], p.b[1]])) : 220
  const tableRaw = plankAt(locD1.empty, W, H_IMG, rPx, at(obs.table_click), lowY)
  const wInit = buildVisualWorldFromPlanks(planksRaw, tableRaw, obs.table_click, obs.size, obs.inertia, sc)

  // Phase-0 snap using ONLY Demo 1 + the given Clip 2 (no cross-twin leakage!)
  const wSnapD1 = snapWorldContactGeometry(wInit, [trD1.uv]).world
  const wSnapA = snapWorldContactGeometry(wInit, [trD1.uv, trDA.uv]).world
  const wSnapB = snapWorldContactGeometry(wInit, [trD1.uv, trDB.uv]).world

  // 1. M0 (1-demo Demo 1 only)
  const fit1 = fitNonNewtonianM1AndDrag(wSnapD1, sc, [{ uv: trD1.uv, vis: trD1.vis }], {
    allowDrag: false, allowVelocitySlope: false, allowPlank0Edge: true, allowGrip: true, maxEvals: 140,
  })
  const uvM0 = predictCounterfactualM1AndDrag(wSnapD1, sc, fit1, { kind: 'start', startPx: obs.q_start_px }, trD1.uv[0])

  // 2. Pure-JS Global M1 (Demo 1 + Dist Clip 2A / 2B)
  const fitGA = fitNonNewtonianM1AndDrag(wSnapA, sc, [{ uv: trD1.uv, vis: trD1.vis }, { uv: trDA.uv, vis: trDA.vis }], {
    allowDrag: false, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, perSurfaceContact: false, maxEvals: 190,
  })
  const fitGB = fitNonNewtonianM1AndDrag(wSnapB, sc, [{ uv: trD1.uv, vis: trD1.vis }, { uv: trDB.uv, vis: trDB.vis }], {
    allowDrag: false, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, perSurfaceContact: false, maxEvals: 190,
  })
  const uvGA = predictCounterfactualM1AndDrag(wSnapA, sc, fitGA, { kind: 'start', startPx: obs.q_start_px }, trD1.uv[0])
  const uvGB = predictCounterfactualM1AndDrag(wSnapB, sc, fitGB, { kind: 'start', startPx: obs.q_start_px }, trD1.uv[0])

  // 3. Pure-JS Per-Surface M1 (Demo 1 + Dist Clip 2A / 2B)
  const fitPsA = fitNonNewtonianM1AndDrag(wSnapA, sc, [{ uv: trD1.uv, vis: trD1.vis }, { uv: trDA.uv, vis: trDA.vis }], {
    allowDrag: false, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, perSurfaceContact: true, maxEvals: 220,
  })
  const fitPsB = fitNonNewtonianM1AndDrag(wSnapB, sc, [{ uv: trD1.uv, vis: trD1.vis }, { uv: trDB.uv, vis: trDB.vis }], {
    allowDrag: false, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, perSurfaceContact: true, maxEvals: 220,
  })
  const uvPsA = predictCounterfactualM1AndDrag(wSnapA, sc, fitPsA, { kind: 'start', startPx: obs.q_start_px }, trD1.uv[0])
  const uvPsB = predictCounterfactualM1AndDrag(wSnapB, sc, fitPsB, { kind: 'start', startPx: obs.q_start_px }, trD1.uv[0])

  // 4. Observable-Only Bayesian Posterior over Candidate Hidden Surfaces (`hit_query - hit_demo1`, ZERO GT h_idx!)
  const { planks: pBase, rM } = worldPxToSiPlanks(wSnapD1, sc, { resetPhysics: false })
  for (let k = 1; k < pBase.length; k++) pBase[k].e = fit1.params.surfaceE[k]
  const sD1 = startPxToSiS(pBase, trD1.uv[0], sc)
  const sQ = startPxToSiS(pBase, obs.q_start_px, sc)
  const hitD1 = touchedSurfaces(pBase, rM, obs.inertia, sD1, sc)
  const hitQ = touchedSurfaces(pBase, rM, obs.inertia, sQ, sc)
  let candSurfs = [...hitQ].filter(k => !hitD1.has(k) && k > 0)
  if (!candSurfs.length) candSurfs = [1]

  // Build hypothesis bank over candidate hidden surfaces x {softening, neutral, hardening}
  const hyps = []
  for (const hs of candSurfs) {
    for (const [tag, eVal, aVal, bVal] of [
      ['soft', 0.28, -0.35, -0.10],
      ['const', 0.50, 0.0, 0.0],
      ['hard', 0.68, +0.35, +0.16],
    ]) {
      const pH = pBase.map((p, k) => (k === hs ? { ...p, e: eVal } : p))
      const cp = pBase.map((_, k) => (k === hs ? { dE0: 0, alphaVn: aVal, betaSlip: bVal } : { dE0: 0, alphaVn: 0, betaSlip: 0 }))
      hyps.push({ hs, tag, pH, cp })
    }
  }
  const sigmaMm = 10.0
  const trackRmsMm = (uPred, tr) => {
    let s2 = 0, n = 0
    for (let i = 0; i < tr.vis.length; i++) {
      if (!tr.vis[i]) continue
      const d = (Math.hypot(uPred[i][0] - tr.uv[i][0], uPred[i][1] - tr.uv[i][1]) / sc) * 1000.0
      s2 += Math.min(d, 150.0) ** 2; n++
    }
    return Math.sqrt(s2 / Math.max(1, n))
  }
  const evalPosterior = (extraTr) => {
    const logW = hyps.map(h => {
      const u1 = simulateSiCourseWithDrag(h.pH, rM, obs.inertia, sD1, sc, { contactParams: h.cp })
      let rms = trackRmsMm(u1, trD1)
      let ll = -0.5 * (rms / sigmaMm) ** 2
      if (extraTr) {
        const s2 = startPxToSiS(h.pH, extraTr.uv[0], sc)
        const u2 = simulateSiCourseWithDrag(h.pH, rM, obs.inertia, s2, sc, { contactParams: h.cp })
        const r2 = trackRmsMm(u2, extraTr)
        ll += -0.5 * (r2 / sigmaMm) ** 2
      }
      return ll
    })
    const mx = Math.max(...logW)
    const ex = logW.map(v => Math.exp(v - mx))
    const sumE = ex.reduce((a, b) => a + b, 0)
    const w = ex.map(v => v / sumE)
    const ent = -w.reduce((a, p) => a + (p > 1e-12 ? p * Math.log(p) : 0), 0) / Math.max(1e-9, Math.log(w.length))
    // Weighted ensemble query paths
    const qPaths = hyps.map(h => simulateSiCourseWithDrag(h.pH, rM, obs.inertia, sQ, sc, { contactParams: h.cp }))
    return { weights: w, normEntropy: Number(ent.toFixed(4)), qPaths }
  }

  const postD1 = evalPosterior(null)
  const postNeg = evalPosterior(trNeg)
  const postDA = evalPosterior(trDA)
  const postDB = evalPosterior(trDB)

  out.push({
    seed: it.seed, cand_surfs: candSurfs,
    fit_ms_ps: Number(((fitPsA.fitMs + fitPsB.fitMs) / 2).toFixed(1)),
    fit_ms_global: Number(((fitGA.fitMs + fitGB.fitMs) / 2).toFixed(1)),
    uv_m0: uvM0, uv_gA: uvGA, uv_gB: uvGB, uv_psA: uvPsA, uv_psB: uvPsB,
    post_d1: postD1, post_neg: postNeg, post_dA: postDA, post_dB: postDB,
  })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def energy_score_mm(q_paths, weights, xz_true, vis_true, see):
    """Exact trajectory Energy Score in 3D meters (mm) on y=0!"""
    idx = np.where(vis_true)[0]
    M = len(q_paths)
    w = np.asarray(weights, float)
    # Unproject all M member paths on visible frames
    mem_xz = []
    for p in q_paths:
        arr = np.array([see.unproject_y0(p[i][0], p[i][1]) for i in idx], dtype=np.float64)
        mem_xz.append(arr)
    tgt = xz_true[idx]
    t1 = 0.0
    for i in range(M):
        d = np.hypot(mem_xz[i][:, 0] - tgt[:, 0], mem_xz[i][:, 1] - tgt[:, 1]) * 1000.0
        t1 += w[i] * float(np.mean(d))
    t2 = 0.0
    for i in range(M):
        for j in range(M):
            d = np.hypot(mem_xz[i][:, 0] - mem_xz[j][:, 0], mem_xz[i][:, 1] - mem_xz[j][:, 1]) * 1000.0
            t2 += w[i] * w[j] * float(np.mean(d))
    return round(t1 - 0.5 * t2, 2)


def main():
    t0 = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    twin_candidates = select_fresh_dev_seeds(87000, 10, used_fps) + select_fresh_dev_seeds(87200, 12, used_fps)

    selected = []
    for seed in twin_candidates:
        c = course_id(seed); c["fps"] = 60
        see = build_camera_for_course(c, 0.0, 0.0, 0.0)
        sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
        if len(planks) < 3: continue
        ball_r, turn = c["size"] / 2.0, float(c["inertia"])
        w_hi, b_hi, _, fps = build_exact_torch_world_from_si(c, see, planks, 0.92 * L0)
        w_neg, b_neg, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.82 * L0)
        w_dist, b_dist, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.35 * L0)
        w_q, b_q, _, _ = build_exact_torch_world_from_si(c, see, planks, 0.45 * L0)
        _, ev_hi = rollout_torch(w_hi, b_hi, fps, None)
        _, ev_neg = rollout_torch(w_neg, b_neg, fps, None)
        _, ev_dist = rollout_torch(w_dist, b_dist, fps, None)
        _, ev_q = rollout_torch(w_q, b_q, fps, None)
        hit_hi = {e["on"] for e in ev_hi}; hit_neg = {e["on"] for e in ev_neg}
        hit_dist = {e["on"] for e in ev_dist}; hit_q = {e["on"] for e in ev_q}
        cands = [k for k in range(1, len(planks)) if k not in hit_hi and k not in hit_neg and k in hit_dist and k in hit_q]
        if not cands:
            cands = [k for k in range(1, len(planks)) if k in hit_dist and k in hit_q and k not in hit_hi]
        if not cands: continue
        h_idx = cands[0]
        laws_A = ["L0_constant"] * len(planks); laws_A[h_idx] = "L1_softening"
        laws_B = ["L0_constant"] * len(planks); laws_B[h_idx] = "L5_hardening"

        d1_A = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_A, dt=1.0/4800.0)
        d1_B = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_B, dt=1.0/4800.0)
        uv_d1A, vis_d1 = traj_to_uv_vis(see, d1_A); uv_d1B, _ = traj_to_uv_vis(see, d1_B)
        _, d1_diff_mm, _ = score_uv_mm(uv_d1A, uv_d1B, vis_d1, sc)

        neg_A = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_A, dt=1.0/4800.0)
        neg_B = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_B, dt=1.0/4800.0)
        uv_negA, vis_neg = traj_to_uv_vis(see, neg_A); uv_negB, _ = traj_to_uv_vis(see, neg_B)
        _, neg_diff_mm, _ = score_uv_mm(uv_negA, uv_negB, vis_neg, sc)

        dist_A = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_A, dt=1.0/4800.0)
        dist_B = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_B, dt=1.0/4800.0)
        uv_distA, vis_dist = traj_to_uv_vis(see, dist_A); uv_distB, _ = traj_to_uv_vis(see, dist_B)
        _, dist_diff_mm, _ = score_uv_mm(uv_distA, uv_distB, vis_dist, sc)

        q_A = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_A, dt=1.0/4800.0)
        q_B = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_B, dt=1.0/4800.0)
        uv_qA, vis_q = traj_to_uv_vis(see, q_A); uv_qB, _ = traj_to_uv_vis(see, q_B)
        _, q_sep_mm, _ = score_uv_mm(uv_qA, uv_qB, vis_q, sc)

        if d1_diff_mm > 1.0 or q_sep_mm < 40.0: continue
        selected.append({
            "seed": seed, "c": c, "see": see, "sc": sc, "planks": planks, "h_idx": h_idx,
            "d1_A": d1_A, "neg_A": neg_A, "dist_A": dist_A, "dist_B": dist_B, "q_A": q_A, "q_B": q_B,
            "d1_diff_mm": d1_diff_mm, "neg_diff_mm": neg_diff_mm, "dist_diff_mm": dist_diff_mm, "q_sep_mm": q_sep_mm,
        })
        if len(selected) >= 6: break

    tmp_dir = tempfile.mkdtemp(prefix="neon_p17_twins_")
    js_path = os.path.join(HERE, "_tmp_p17_twins.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_TWINS_H264)
        t480 = np.linspace(0.0, 4.0, 1921); t_grid = np.arange(241) / 60.0
        to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

        def _render_pair(item):
            idx, it = item
            c, see, planks = it["c"], it["see"], it["planks"]
            seed = it["seed"]
            m_d1, m_neg, m_dA, m_dB = f"p{idx}_d1.mp4", f"p{idx}_neg.mp4", f"p{idx}_dA.mp4", f"p{idx}_dB.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m_d1), c, see, to480(it["d1_A"]), clip_seed=seed*10+1)
            render_h264_with_visible_card(os.path.join(tmp_dir, m_neg), c, see, to480(it["neg_A"]), clip_seed=seed*10+2)
            render_h264_with_visible_card(os.path.join(tmp_dir, m_dA), c, see, to480(it["dist_A"]), clip_seed=seed*10+3)
            render_h264_with_visible_card(os.path.join(tmp_dir, m_dB), c, see, to480(it["dist_B"]), clip_seed=seed*10+4)

            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_w = [(mx-0.30, mz-0.20, 0.0), (mx+0.30, mz-0.20, 0.0), (mx+0.30, mz+0.20, 0.0), (mx-0.30, mz+0.20, 0.0)]
            r_tap = np.random.default_rng(seed*37 + idx + 11)
            card_taps = [[round(float(see(p)[0][k]/2.0 + r_tap.normal(0.0, 0.75)), 3) for k in range(2)] for p in card_w]
            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2]/2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0])/2.0
            tc = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(e_, 0)] for e_ in pe]

            uv_qA, vis_qA, _ = resample_truth_on_grid(see, to480(it["q_A"]))
            uv_qB, vis_qB, _ = resample_truth_on_grid(see, to480(it["q_B"]))
            xz_qA = np.column_stack([np.interp(t_grid, it["q_A"][:,0], it["q_A"][:,1]), np.interp(t_grid, it["q_A"][:,0], it["q_A"][:,2])])
            xz_qB = np.column_stack([np.interp(t_grid, it["q_B"][:,0], it["q_B"][:,1]), np.interp(t_grid, it["q_B"][:,0], it["q_B"][:,2])])

            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inertia": float(c["inertia"]),
                "card_taps": card_taps, "plank_clicks": pc, "table_click": tc,
                "q_start_px": [round(float(uv_qA[0,0]), 3), round(float(uv_qA[0,1]), 3)],
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"seed": seed, "mp4_d1": m_d1, "mp4_neg": m_neg, "mp4_distA": m_dA, "mp4_distB": m_dB, "obs_file": obs_f}, {
                "see": see, "xz_qA": xz_qA, "xz_qB": xz_qB, "vis_qA": vis_qA, "vis_qB": vis_qB, "it": it,
            }

        man, emap = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for m_it, em in ex.map(_render_pair, enumerate(selected)):
                man.append(m_it); emap[m_it["seed"]] = em

        json.dump(man, open(os.path.join(tmp_dir, "man.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir, "man.json", "out.json"], capture_output=True, text=True, check=False)
        if p.returncode != 0: raise RuntimeError(p.stderr)
        res = json.load(open(os.path.join(tmp_dir, "out.json")))

        rows = []
        for r in res:
            em = emap[r["seed"]]
            see, xzA, xzB, visA, visB = em["see"], em["xz_qA"], em["xz_qB"], em["vis_qA"], em["vis_qB"]
            vis_both = visA & visB
            idx_b = np.where(vis_both)[0]

            def sc(uv, xz, vis):
                return score_trajectory_detailed(uv, xz, vis, see)

            def signed_cos(uvA, uvB):
                pA = np.array([see.unproject_y0(uvA[i][0], uvA[i][1]) for i in idx_b])
                pB = np.array([see.unproject_y0(uvB[i][0], uvB[i][1]) for i in idx_b])
                d_pred = (pB - pA).reshape(-1)
                d_true = (xzB[idx_b] - xzA[idx_b]).reshape(-1)
                den = float(np.linalg.norm(d_pred) * np.linalg.norm(d_true))
                return round(float(np.dot(d_pred, d_true) / den), 4) if den > 1e-9 else 0.0

            s_m0A, s_m0B = sc(r["uv_m0"], xzA, visA), sc(r["uv_m0"], xzB, visB)
            s_gAA, s_gBB = sc(r["uv_gA"], xzA, visA), sc(r["uv_gB"], xzB, visB)
            s_gAB, s_gBA = sc(r["uv_gA"], xzB, visB), sc(r["uv_gB"], xzA, visA)
            s_pAA, s_pBB = sc(r["uv_psA"], xzA, visA), sc(r["uv_psB"], xzB, visB)
            s_pAB, s_pBA = sc(r["uv_psA"], xzB, visB), sc(r["uv_psB"], xzA, visA)

            es_d1 = 0.5 * (energy_score_mm(r["post_d1"]["qPaths"], r["post_d1"]["weights"], xzA, visA, see) +
                           energy_score_mm(r["post_d1"]["qPaths"], r["post_d1"]["weights"], xzB, visB, see))
            es_neg = 0.5 * (energy_score_mm(r["post_neg"]["qPaths"], r["post_neg"]["weights"], xzA, visA, see) +
                            energy_score_mm(r["post_neg"]["qPaths"], r["post_neg"]["weights"], xzB, visB, see))
            es_dist = 0.5 * (energy_score_mm(r["post_dA"]["qPaths"], r["post_dA"]["weights"], xzA, visA, see) +
                             energy_score_mm(r["post_dB"]["qPaths"], r["post_dB"]["weights"], xzB, visB, see))

            # Posterior MAP pass30
            mapA = r["post_dA"]["qPaths"][int(np.argmax(r["post_dA"]["weights"]))]
            mapB = r["post_dB"]["qPaths"][int(np.argmax(r["post_dB"]["weights"]))]
            s_mapA, s_mapB = sc(mapA, xzA, visA), sc(mapB, xzB, visB)

            rows.append({
                "seed": r["seed"], "true_h_idx": em["it"]["h_idx"], "discovered_cands": r["cand_surfs"],
                "fit_ms_ps": r["fit_ms_ps"], "fit_ms_global": r["fit_ms_global"],
                "d1_diff_mm": round(em["it"]["d1_diff_mm"], 2), "neg_diff_mm": round(em["it"]["neg_diff_mm"], 2),
                "dist_diff_mm": round(em["it"]["dist_diff_mm"], 1), "q_sep_mm": round(em["it"]["q_sep_mm"], 1),
                "m0_pass": [s_m0A["pass30"], s_m0B["pass30"]],
                "global": {"cos": signed_cos(r["uv_gA"], r["uv_gB"]), "matched_pk": [s_gAA["peak_mm"], s_gBB["peak_mm"]], "matched_pass": [s_gAA["pass30"], s_gBB["pass30"]], "swapped_pk": [s_gAB["peak_mm"], s_gBA["peak_mm"]], "swapped_pass": [s_gAB["pass30"], s_gBA["pass30"]]},
                "per_surface": {"cos": signed_cos(r["uv_psA"], r["uv_psB"]), "matched_pk": [s_pAA["peak_mm"], s_pBB["peak_mm"]], "matched_pass": [s_pAA["pass30"], s_pBB["pass30"]], "swapped_pk": [s_pAB["peak_mm"], s_pBA["peak_mm"]], "swapped_pass": [s_pAB["pass30"], s_pBA["pass30"]]},
                "posterior": {
                    "entropy": {"d1": r["post_d1"]["normEntropy"], "neg_c2": r["post_neg"]["normEntropy"], "dist_c2": round(0.5*(r["post_dA"]["normEntropy"]+r["post_dB"]["normEntropy"]), 4)},
                    "energy_score_mm": {"d1": round(es_d1, 2), "neg_c2": round(es_neg, 2), "dist_c2": round(es_dist, 2)},
                    "map_dist_pass": [s_mapA["pass30"], s_mapB["pass30"]],
                },
            })

        def agg_mode(k):
            cos_l = [r[k]["cos"] for r in rows]
            mpk = [v for r in rows for v in r[k]["matched_pk"]]
            spk = [v for r in rows for v in r[k]["swapped_pk"]]
            mpass = [v for r in rows for v in r[k]["matched_pass"]]
            spass = [v for r in rows for v in r[k]["swapped_pass"]]
            return {
                "median_signed_cos": round(float(np.median(cos_l)), 4),
                "n_pairs_cos_gt_05": int(sum(c > 0.5 for c in cos_l)),
                "matched_median_peak_mm": round(float(np.median(mpk)), 1),
                "swapped_median_peak_mm": round(float(np.median(spk)), 1),
                "matched_pass30": round(float(np.mean(mpass)), 4),
                "swapped_pass30": round(float(np.mean(spass)), 4),
            }

        out = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "n_twin_pairs": len(rows), "n_mp4s_decoded": len(rows) * 4,
            "training_performed": False,
            "summary": {
                "median_fit_ms_per_surface_js": round(float(np.median([r["fit_ms_ps"] for r in rows])), 1),
                "M0_1demo_pass30": round(float(np.mean([v for r in rows for v in r["m0_pass"]])), 4),
                "BrowserJS_v12_global": agg_mode("global"),
                "BrowserJS_v12_per_surface": agg_mode("per_surface"),
                "posterior_mean_entropy": {
                    "d1_only": round(float(np.mean([r["posterior"]["entropy"]["d1"] for r in rows])), 4),
                    "neg_c2": round(float(np.mean([r["posterior"]["entropy"]["neg_c2"] for r in rows])), 4),
                    "dist_c2": round(float(np.mean([r["posterior"]["entropy"]["dist_c2"] for r in rows])), 4),
                },
                "posterior_median_energy_score_mm": {
                    "d1_only": round(float(np.median([r["posterior"]["energy_score_mm"]["d1"] for r in rows])), 2),
                    "neg_c2": round(float(np.median([r["posterior"]["energy_score_mm"]["neg_c2"] for r in rows])), 2),
                    "dist_c2": round(float(np.median([r["posterior"]["energy_score_mm"]["dist_c2"] for r in rows])), 2),
                },
                "posterior_map_dist_pass30": round(float(np.mean([v for r in rows for v in r["posterior"]["map_dist_pass"]])), 4),
            },
            "rows": rows,
        }
        out_path = os.path.join(OUT_DIR, "pass17_decoded_h264_twins.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out["summary"], indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    main()
