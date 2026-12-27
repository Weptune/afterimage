"""Pass 18 (Workstream 2): Make the Uncertainty Test Capable of Failing!
Part A: Mechanistic diagnostic of all 6 original Pass 17 pairs (preserving 87019 explicitly under
        Failed Controls with its 107.99 mm negative separation, and explaining 87002's 99.94%
        false-certainty geometry-mismatch collapse on an identical negative clip!).
Part B: Strict Fresh Twins Construction Funnel (NO fallback allowing negative clip to hit h_idx;
        renders BOTH A and B rendered H.264 MP4s for d1, neg, and dist; enforces d1<=1mm, neg<=1mm,
        dist>=40mm, query>=40mm on a shared visible window, plus dt vs dt/2 timestep convergence!).
        Evaluates our repaired observable-only Bayesian posterior (unified contact detector +
        model-mismatch abstention guard + heavy-tailed likelihood — zero blind plank-1 fallback!)
        against Unchanged D1 Posterior, Constant Per-Surface Restitution, and Continuous Per-Surface M1.
        Reports BOTH full-trajectory Energy Score AND time-averaged positional Energy Score, mean,
        median, worst case, per-layout gains/losses, abstention coverage, and 0.5/1.0/1.5/2.0s support!

ZERO neural training, ZERO paid compute, ZERO reserved panels (<1000, 2001-2060, 2101-2160, 9001-9060)!
All synthetic videos explicitly labeled as rendered H.264 clips decoded with FFmpeg + shipping watch().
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
CODEX_REVIEW_DIR = os.environ.get("AFTERIMAGE_REVIEW_PASS17", os.path.join(HERE, "data", "review-pass17"))

JS_P18_TWINS = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { plankAt } from '../../src/film-course.js'
import { initPhysics } from '../../src/physics.js'
import { snapWorldContactGeometry } from './export_production/contact_geometry_snapper.mjs'
import {
  adjustPlank0DepartureEdge,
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

// Unified simulator & contact detector: uses EXACT fitted D1 parameters & simulateSiCourseWithDrag({returnContacts:true})!
function buildFittedBasePlanks(wSnap, sc, fit1) {
  const { planks: rawP, rM } = worldPxToSiPlanks(wSnap, sc, { resetPhysics: false })
  const dL0Px = fit1.params.dL0Px ?? 0.0
  const grip = fit1.params.grip ?? 0.55
  const { planks, deltaStartS } = adjustPlank0DepartureEdge(rawP, dL0Px / sc, 0)
  for (let k = 0; k < planks.length; k++) {
    planks[k].grip = grip
    if (k >= 1 && k < fit1.params.surfaceE.length) planks[k].e = fit1.params.surfaceE[k]
  }
  return { rawP, planks, rM, deltaStartS }
}

function trackRmsMm(uPred, tr, sc) {
  let s2 = 0, n = 0
  for (let i = 0; i < tr.vis.length; i++) {
    if (!tr.vis[i]) continue
    const d = (Math.hypot(uPred[i][0] - tr.uv[i][0], uPred[i][1] - tr.uv[i][1]) / sc) * 1000.0
    s2 += Math.min(d, 200.0) ** 2
    n++
  }
  return n > 0 ? Math.sqrt(s2 / n) : 999.0
}

function pairwiseSpreadMm(paths, visMask, sc) {
  let maxD = 0
  for (let a = 0; a < paths.length; a++) {
    for (let b = a + 1; b < paths.length; b++) {
      let s2 = 0, n = 0
      for (let i = 0; i < visMask.length; i++) {
        if (!visMask[i]) continue
        const d = (Math.hypot(paths[a][i][0] - paths[b][i][0], paths[a][i][1] - paths[b][i][1]) / sc) * 1000.0
        s2 += d * d; n++
      }
      if (n > 0) maxD = Math.max(maxD, Math.sqrt(s2 / n))
    }
  }
  return maxD
}

/**
 * Repaired Observable-Only Bayesian Posterior:
 *   1. Uses the EXACT SAME simulator + fitted D1 parameters + contact detector (`returnContacts:true`)
 *      for both candidate discovery (`hit_query - hit_demo1`) and rollouts!
 *   2. Never blindly assumes plank 1 when candidate set is empty — returns `unsupported_no_candidate`!
 *   3. Checks TWO explicit fail-closed epistemic guards on any proposed Clip 2:
 *        (a) `uninformative_clip2`: if all hypotheses predict nearly identical Clip-2 trajectories
 *            (max pairwise RMS spread < 8 mm) or zero candidate-surface contact -> preserve prior!
 *        (b) `model_mismatch_abstain`: if NO hypothesis in the bank explains Clip 2 within physical
 *            fit tolerance (`minRmsClip2 > 28 mm`, e.g. 87002's 58.6 mm geometry-tip mismatch!) ->
 *            preserve prior and report explicit abstention rather than 99.94% false certainty!
 *   4. Uses heavy-tailed Student-t (nu=4, scale=14 mm) log-likelihood so moderate residual noise never
 *      causes extreme overconfidence!
 */
function evaluateRepairedPosterior(wSnapD1, sc, inertia, fit1, trD1, qStartPx, extraTr) {
  const { rawP, planks: pBase, rM, deltaStartS } = buildFittedBasePlanks(wSnapD1, sc, fit1)
  const sD1 = startPxToSiS(rawP, trD1.uv[0], sc) + deltaStartS
  const sQ = startPxToSiS(rawP, qStartPx, sc) + deltaStartS

  const simD1 = simulateSiCourseWithDrag(pBase, rM, inertia, sD1, sc, { returnContacts: true })
  const simQ = simulateSiCourseWithDrag(pBase, rM, inertia, sQ, sc, { returnContacts: true })
  const hitD1 = new Set(simD1.contacts.map(c => c.surfIdx))
  const hitQ = new Set(simQ.contacts.map(c => c.surfIdx))
  const candSurfs = [...hitQ].filter(k => !hitD1.has(k) && k > 0)

  if (candSurfs.length === 0) {
    return {
      status: 'unsupported_no_candidate_surface',
      abstained: true,
      candSurfs: [],
      weights: [1.0],
      normEntropy: 1.0,
      minRmsClip2Mm: null,
      clip2HypSpreadMm: null,
      qPaths: [simQ.uv],
    }
  }

  // Hypothesis bank: candidate hidden surfaces x 5 physically spanned material profiles (including strong softening/hardening)
  const hyps = []
  for (const hs of candSurfs) {
    for (const [tag, eVal, aVal, bVal] of [
      ['soft_strong', 0.22, -0.35, -0.10],
      ['soft_mild', 0.35, -0.18, -0.05],
      ['const_mid', 0.50, 0.0, 0.0],
      ['hard_mild', 0.62, +0.18, +0.08],
      ['hard_strong', 0.72, +0.35, +0.16],
    ]) {
      const pH = pBase.map((p, k) => (k === hs ? { ...p, e: eVal } : p))
      const cp = pBase.map((_, k) => (k === hs ? { dE0: 0, alphaVn: aVal, betaSlip: bVal } : { dE0: 0, alphaVn: 0, betaSlip: 0 }))
      hyps.push({ hs, tag, pH, cp })
    }
  }

  const qPaths = hyps.map(h => simulateSiCourseWithDrag(h.pH, rM, inertia, sQ, sc, { contactParams: h.cp }))
  const uniformW = hyps.map(() => 1.0 / hyps.length)

  // Demo-1 likelihood (heavy-tailed Student-t nu=4, scale=14mm)
  const nu = 4.0, scaleMm = 14.0
  const studentLL = (rms) => -0.5 * (nu + 1.0) * Math.log(1.0 + (rms * rms) / (nu * scaleMm * scaleMm))

  const d1RmsList = hyps.map(h => {
    const u1 = simulateSiCourseWithDrag(h.pH, rM, inertia, sD1, sc, { contactParams: h.cp })
    return trackRmsMm(u1, trD1, sc)
  })
  const d1Spread = pairwiseSpreadMm(
    hyps.map(h => simulateSiCourseWithDrag(h.pH, rM, inertia, sD1, sc, { contactParams: h.cp })),
    trD1.vis, sc
  )
  let logW = d1Spread < 5.0 ? hyps.map(() => 0.0) : d1RmsList.map(studentLL)

  let status = 'demo1_prior_only'
  let abstained = true
  let minRmsClip2Mm = null
  let clip2HypSpreadMm = null

  if (extraTr) {
    const s2 = startPxToSiS(rawP, extraTr.uv[0], sc) + deltaStartS
    const c2Sims = hyps.map(h => simulateSiCourseWithDrag(h.pH, rM, inertia, s2, sc, { contactParams: h.cp, returnContacts: true }))
    const c2Paths = c2Sims.map(s => s.uv)
    const c2RmsList = c2Paths.map(u => trackRmsMm(u, extraTr, sc))
    minRmsClip2Mm = Number(Math.min(...c2RmsList).toFixed(2))
    clip2HypSpreadMm = Number(pairwiseSpreadMm(c2Paths, extraTr.vis, sc).toFixed(2))
    const anyHitCand = c2Sims.some((s, i) => s.contacts.some(c => c.surfIdx === hyps[i].hs))

    if (!anyHitCand || clip2HypSpreadMm < 8.0) {
      status = 'uninformative_clip2_preserve_prior'
      abstained = true
    } else if (minRmsClip2Mm > 28.0) {
      status = 'model_mismatch_abstain_preserve_prior'
      abstained = true
    } else {
      status = 'updated_confident'
      abstained = false
      logW = logW.map((lw, i) => lw + studentLL(c2RmsList[i]))
    }
  }

  const mx = Math.max(...logW)
  const ex = logW.map(v => Math.exp(v - mx))
  const sumE = ex.reduce((a, b) => a + b, 0)
  const weights = sumE > 0 ? ex.map(v => v / sumE) : uniformW
  const normEntropy = -weights.reduce((a, p) => a + (p > 1e-12 ? p * Math.log(p) : 0), 0) / Math.max(1e-9, Math.log(weights.length))

  return {
    status,
    abstained,
    candSurfs,
    weights: weights.map(w => Number(w.toFixed(5))),
    normEntropy: Number(normEntropy.toFixed(4)),
    minRmsClip2Mm,
    clip2HypSpreadMm,
    qPaths,
  }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const derived = deriveCanonicalCardDestination(obs.card_taps, 0.60, 0.40)
  const sc = derived.px_per_m

  // Decode ALL SIX rendered H.264 MP4s (BOTH A and B variants for d1, neg, AND dist!)
  const locD1A = await readFilmLocalPipeline(`${dir}/${it.mp4_d1A}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locD1B = await readFilmLocalPipeline(`${dir}/${it.mp4_d1B}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locNegA = await readFilmLocalPipeline(`${dir}/${it.mp4_negA}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locNegB = await readFilmLocalPipeline(`${dir}/${it.mp4_negB}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locDA = await readFilmLocalPipeline(`${dir}/${it.mp4_distA}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const locDB = await readFilmLocalPipeline(`${dir}/${it.mp4_distB}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })

  // Pass 18 v2.0.0 strict physical-time trimming with explicit decoded FPS!
  const trD1A = extractTrimmedTrackSubframe(locD1A.points, { fps: locD1A.fps })
  const trD1B = extractTrimmedTrackSubframe(locD1B.points, { fps: locD1B.fps })
  const trNegA = extractTrimmedTrackSubframe(locNegA.points, { fps: locNegA.fps })
  const trNegB = extractTrimmedTrackSubframe(locNegB.points, { fps: locNegB.fps })
  const trDA = extractTrimmedTrackSubframe(locDA.points, { fps: locDA.fps })
  const trDB = extractTrimmedTrackSubframe(locDB.points, { fps: locDB.fps })

  const rPx = (obs.size / 2) * sc
  const at = p => [p[0] - 0.5, p[1] - 0.5]
  const planksRaw = obs.plank_clicks.map(clk => plankAt(locD1A.empty, W, H_IMG, rPx, at(clk)))
  const lowY = planksRaw.filter(Boolean).length ? Math.max(...planksRaw.filter(Boolean).flatMap(p => [p.a[1], p.b[1]])) : 220
  const tableRaw = plankAt(locD1A.empty, W, H_IMG, rPx, at(obs.table_click), lowY)
  const wInit = buildVisualWorldFromPlanks(planksRaw, tableRaw, obs.table_click, obs.size, obs.inertia, sc)

  const wSnapD1A = snapWorldContactGeometry(wInit, [trD1A]).world
  const wSnapD1B = snapWorldContactGeometry(wInit, [trD1B]).world
  const wSnapA = snapWorldContactGeometry(wInit, [trD1A, trDA]).world
  const wSnapB = snapWorldContactGeometry(wInit, [trD1B, trDB]).world

  // 1. D1-only constant fit
  const fit1A = fitNonNewtonianM1AndDrag(wSnapD1A, sc, [trD1A], { allowDrag: false, allowVelocitySlope: false, allowPlank0Edge: true, allowGrip: true, maxEvals: 160 })
  const fit1B = fitNonNewtonianM1AndDrag(wSnapD1B, sc, [trD1B], { allowDrag: false, allowVelocitySlope: false, allowPlank0Edge: true, allowGrip: true, maxEvals: 160 })
  const uvM0A = predictCounterfactualM1AndDrag(wSnapD1A, sc, fit1A, { kind: 'start', startPx: obs.q_start_px }, trD1A.uv[0])
  const uvM0B = predictCounterfactualM1AndDrag(wSnapD1B, sc, fit1B, { kind: 'start', startPx: obs.q_start_px }, trD1B.uv[0])

  // 2. Simple fitted constant per-surface restitution on D1 + Dist Clip 2 (matched eval budget = 220!)
  const fitConstA = fitNonNewtonianM1AndDrag(wSnapA, sc, [trD1A, trDA], { allowDrag: false, allowVelocitySlope: false, allowPlank0Edge: true, allowGrip: true, maxEvals: 220 })
  const fitConstB = fitNonNewtonianM1AndDrag(wSnapB, sc, [trD1B, trDB], { allowDrag: false, allowVelocitySlope: false, allowPlank0Edge: true, allowGrip: true, maxEvals: 220 })
  const uvConstA = predictCounterfactualM1AndDrag(wSnapA, sc, fitConstA, { kind: 'start', startPx: obs.q_start_px }, trD1A.uv[0])
  const uvConstB = predictCounterfactualM1AndDrag(wSnapB, sc, fitConstB, { kind: 'start', startPx: obs.q_start_px }, trD1B.uv[0])

  // 3. Continuous Per-Surface M1 (v2.0.0, matched budget = 220!)
  const fitPsA = fitNonNewtonianM1AndDrag(wSnapA, sc, [trD1A, trDA], { allowDrag: false, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, perSurfaceContact: true, maxEvals: 220 })
  const fitPsB = fitNonNewtonianM1AndDrag(wSnapB, sc, [trD1B, trDB], { allowDrag: false, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, perSurfaceContact: true, maxEvals: 220 })
  const uvPsA = predictCounterfactualM1AndDrag(wSnapA, sc, fitPsA, { kind: 'start', startPx: obs.q_start_px }, trD1A.uv[0])
  const uvPsB = predictCounterfactualM1AndDrag(wSnapB, sc, fitPsB, { kind: 'start', startPx: obs.q_start_px }, trD1B.uv[0])

  // 4. Repaired Observable Bayesian Posterior (for BOTH A and B worlds across d1, neg, dist!)
  const postD1A = evaluateRepairedPosterior(wSnapD1A, sc, obs.inertia, fit1A, trD1A, obs.q_start_px, null)
  const postD1B = evaluateRepairedPosterior(wSnapD1B, sc, obs.inertia, fit1B, trD1B, obs.q_start_px, null)
  const postNegA = evaluateRepairedPosterior(wSnapD1A, sc, obs.inertia, fit1A, trD1A, obs.q_start_px, trNegA)
  const postNegB = evaluateRepairedPosterior(wSnapD1B, sc, obs.inertia, fit1B, trD1B, obs.q_start_px, trNegB)
  const postDistA = evaluateRepairedPosterior(wSnapD1A, sc, obs.inertia, fit1A, trD1A, obs.q_start_px, trDA)
  const postDistB = evaluateRepairedPosterior(wSnapD1B, sc, obs.inertia, fit1B, trD1B, obs.q_start_px, trDB)

  // Verify decoded track difference between A and B on d1 and neg!
  const trackMaxDiffMm = (tA, tB) => {
    let mx = 0
    for (let i = 0; i < tA.vis.length; i++) {
      if (!tA.vis[i] || !tB.vis[i]) continue
      const d = (Math.hypot(tA.uv[i][0] - tB.uv[i][0], tA.uv[i][1] - tB.uv[i][1]) / sc) * 1000.0
      if (d > mx) mx = d
    }
    return Number(mx.toFixed(2))
  }

  out.push({
    seed: it.seed,
    decoded_d1_diff_mm: trackMaxDiffMm(trD1A, trD1B),
    decoded_neg_diff_mm: trackMaxDiffMm(trNegA, trNegB),
    decoded_dist_diff_mm: trackMaxDiffMm(trDA, trDB),
    fit_ms_ps: Number(((fitPsA.fitMs + fitPsB.fitMs) / 2).toFixed(1)),
    uv_m0A: uvM0A, uv_m0B: uvM0B,
    uv_constA: uvConstA, uv_constB: uvConstB,
    uv_psA: uvPsA, uv_psB: uvPsB,
    post_d1A: postD1A, post_d1B: postD1B,
    post_negA: postNegA, post_negB: postNegB,
    post_distA: postDistA, post_distB: postDistB,
  })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def trajectory_and_positional_es_mm(q_paths, weights, xz_true, vis_mask, see):
    """Computes BOTH:
      1. Full-trajectory Energy Score (joint L2 distance across the entire trajectory!)
      2. Time-averaged positional Energy Score (mean over visible times of per-frame ES)
    in true 3D meters (mm) on y=0 over the exact common visible window!
    """
    idx = np.where(vis_mask)[0]
    if len(idx) == 0:
        return {"traj_es_mm": None, "pos_es_mm": None}
    M = len(q_paths)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-12, float(w.sum()))
    mem_xz = [np.array([see.unproject_y0(p[i][0], p[i][1]) for i in idx], dtype=np.float64) for p in q_paths]
    tgt = xz_true[idx]

    # Positional ES (time-averaged) & Trajectory ES (RMS L2 norm over entire trajectory!)
    t1_pos, t1_traj = 0.0, 0.0
    for i in range(M):
        d = np.hypot(mem_xz[i][:, 0] - tgt[:, 0], mem_xz[i][:, 1] - tgt[:, 1]) * 1000.0
        t1_pos += w[i] * float(np.mean(d))
        t1_traj += w[i] * float(np.sqrt(np.mean(d * d)))
    t2_pos, t2_traj = 0.0, 0.0
    for i in range(M):
        for j in range(M):
            d = np.hypot(mem_xz[i][:, 0] - mem_xz[j][:, 0], mem_xz[i][:, 1] - mem_xz[j][:, 1]) * 1000.0
            t2_pos += w[i] * w[j] * float(np.mean(d))
            t2_traj += w[i] * w[j] * float(np.sqrt(np.mean(d * d)))
    return {
        "traj_es_mm": round(float(t1_traj - 0.5 * t2_traj), 2),
        "pos_es_mm": round(float(t1_pos - 0.5 * t2_pos), 2),
    }


def run_part_a_original_six_diagnostics():
    """Part A: Preserve all 6 original Pass 17 pairs as diagnostics (NO silent replacement of 87019!).
    Runs our repaired observable Bayesian posterior directly on Codex's saved data0..data5.json!
    """
    js_diag = r"""
import { readFileSync } from 'node:fs'
import {
  adjustPlank0DepartureEdge,
  simulateSiCourseWithDrag,
  startPxToSiS,
  worldPxToSiPlanks,
} from './export_production/nonnewtonian_m1_fitter.mjs'

const dir = process.argv[1]
const out = []
for (let j = 0; j < 6; j++) {
  const rec = JSON.parse(readFileSync(`${dir}/data${j}.json`, 'utf8'))
  const { sc, obs, trD1, trNeg, trDA, trDB, wSnapD1 } = rec.input
  const { fit1 } = rec.fits
  const { planks: rawP, rM } = worldPxToSiPlanks(wSnapD1, sc, { resetPhysics: false })
  const dL0Px = fit1.params.dL0Px ?? 0.0
  const grip = fit1.params.grip ?? 0.55
  const { planks: pBase, deltaStartS } = adjustPlank0DepartureEdge(rawP, dL0Px / sc, 0)
  for (let k = 0; k < pBase.length; k++) {
    pBase[k].grip = grip
    if (k >= 1 && k < fit1.params.surfaceE.length) pBase[k].e = fit1.params.surfaceE[k]
  }
  const sD1 = startPxToSiS(rawP, trD1.uv[0], sc) + deltaStartS
  const sQ = startPxToSiS(rawP, obs.q_start_px, sc) + deltaStartS
  const simD1 = simulateSiCourseWithDrag(pBase, rM, obs.inertia, sD1, sc, { returnContacts: true })
  const simQ = simulateSiCourseWithDrag(pBase, rM, obs.inertia, sQ, sc, { returnContacts: true })
  const hitD1 = new Set(simD1.contacts.map(c => c.surfIdx))
  const hitQ = new Set(simQ.contacts.map(c => c.surfIdx))
  const candSurfs = [...hitQ].filter(k => !hitD1.has(k) && k > 0)

  const trackRmsMm = (uPred, tr) => {
    let s2 = 0, n = 0
    for (let i = 0; i < tr.vis.length; i++) {
      if (!tr.vis[i]) continue
      const d = (Math.hypot(uPred[i][0] - tr.uv[i][0], uPred[i][1] - tr.uv[i][1]) / sc) * 1000.0
      s2 += Math.min(d, 200.0) ** 2; n++
    }
    return n > 0 ? Math.sqrt(s2 / n) : 999.0
  }
  const evalOne = (extraTr) => {
    if (!candSurfs.length) return { status: 'unsupported_no_candidate_surface', normEntropy: 1.0, minRmsMm: null }
    const hyps = []
    for (const hs of candSurfs) {
      for (const [eVal, aVal, bVal] of [[0.22,-0.35,-0.10],[0.35,-0.18,-0.05],[0.50,0,0],[0.62,0.18,0.08],[0.72,0.35,0.16]]) {
        const pH = pBase.map((p, k) => (k === hs ? { ...p, e: eVal } : p))
        const cp = pBase.map((_, k) => (k === hs ? { dE0: 0, alphaVn: aVal, betaSlip: bVal } : { dE0: 0, alphaVn: 0, betaSlip: 0 }))
        hyps.push({ hs, pH, cp })
      }
    }
    const nu = 4.0, scMm = 14.0
    const sLL = r => -0.5 * (nu + 1) * Math.log(1 + (r * r) / (nu * scMm * scMm))
    let logW = hyps.map(() => 0.0)
    let status = 'demo1_prior_only', minRms = null
    if (extraTr) {
      const s2 = startPxToSiS(rawP, extraTr.uv[0], sc) + deltaStartS
      const sims = hyps.map(h => simulateSiCourseWithDrag(h.pH, rM, obs.inertia, s2, sc, { contactParams: h.cp, returnContacts: true }))
      const rmsL = sims.map(s => trackRmsMm(s.uv, extraTr))
      minRms = Number(Math.min(...rmsL).toFixed(2))
      const anyHit = sims.some((s, i) => s.contacts.some(c => c.surfIdx === hyps[i].hs))
      let spread = 0
      for (let a = 0; a < sims.length; a++) for (let b = a + 1; b < sims.length; b++) {
        let s2p = 0, np = 0
        for (let i = 0; i < extraTr.vis.length; i++) if (extraTr.vis[i]) {
          const d = (Math.hypot(sims[a].uv[i][0] - sims[b].uv[i][0], sims[a].uv[i][1] - sims[b].uv[i][1]) / sc) * 1000.0
          s2p += d * d; np++
        }
        if (np > 0) spread = Math.max(spread, Math.sqrt(s2p / np))
      }
      if (!anyHit || spread < 8.0) status = 'uninformative_clip2_preserve_prior'
      else if (minRms > 28.0) status = 'model_mismatch_abstain_preserve_prior'
      else { status = 'updated_confident'; logW = rmsL.map(sLL) }
    }
    const mx = Math.max(...logW)
    const ex = logW.map(v => Math.exp(v - mx))
    const sm = ex.reduce((a, b) => a + b, 0)
    const w = ex.map(v => v / sm)
    const ent = -w.reduce((a, p) => a + (p > 1e-12 ? p * Math.log(p) : 0), 0) / Math.max(1e-9, Math.log(w.length))
    return { status, normEntropy: Number(ent.toFixed(4)), minRmsMm: minRms }
  }
  out.push({
    seed: rec.seed,
    repaired_cand_surfs: candSurfs,
    control_status: rec.seed === 87019 ? 'FAILED_CONTROL_neg_diff_107.99mm_preserved' : 'valid_neg_0mm',
    d1: evalOne(null),
    neg: evalOne(trNeg),
    distA: evalOne(trDA),
    distB: evalOne(trDB),
  })
}
console.log(JSON.stringify(out))
"""
    if not os.path.exists(os.path.join(CODEX_REVIEW_DIR, "data0.json")):
        return None
    p = subprocess.run(["node", "--input-type=module", "-e", js_diag, CODEX_REVIEW_DIR], cwd=HERE, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def main():
    t0 = time.perf_counter()
    part_a_orig = run_part_a_original_six_diagnostics()

    # Part B: Strict Fresh Twins Construction Funnel (seeds 87300+, disjoint from ALL prior panels & locked splits!)
    used_fps = {layout_fingerprint(course_id(s)) for s in (
        list(range(1000, 1240)) + list(range(60000, 60080)) + list(range(65000, 65060))
        + list(range(86000, 86025)) + list(range(86500, 86520))
        + list(range(87000, 87260))
    )}
    cand_seeds = select_fresh_dev_seeds(87300, 60, used_fps)

    funnel = {
        "attempted": 0,
        "rejected_lt_3_planks": 0,
        "rejected_no_strict_hidden_surface_missed_by_d1_and_neg": 0,
        "rejected_d1_diff_gt_1mm": 0,
        "rejected_neg_diff_gt_1mm": 0,
        "rejected_dist_diff_lt_40mm": 0,
        "rejected_q_sep_lt_40mm": 0,
        "rejected_timestep_convergence_gt_1mm": 0,
        "accepted_strict_pairs": 0,
        "excluded_examples": [],
    }
    selected = []
    for seed in cand_seeds:
        funnel["attempted"] += 1
        c = course_id(seed); c["fps"] = 60
        see = build_camera_for_course(c, 0.0, 0.0, 0.0)
        sc = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
        planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
        if len(planks) < 3:
            funnel["rejected_lt_3_planks"] += 1
            continue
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

        # STRICT RULE ONLY — NO FALLBACK ALLOWING `neg` TO HIT `h_idx`!
        cands = [k for k in range(1, len(planks)) if k not in hit_hi and k not in hit_neg and k in hit_dist and k in hit_q]
        if not cands:
            funnel["rejected_no_strict_hidden_surface_missed_by_d1_and_neg"] += 1
            continue
        h_idx = cands[0]
        laws_A = ["L0_constant"] * len(planks); laws_A[h_idx] = "L1_softening"
        laws_B = ["L0_constant"] * len(planks); laws_B[h_idx] = "L5_hardening"

        d1_A = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_A, dt=1.0/4800.0)
        d1_B = simulate_independent_si(planks, ball_r, turn, 0.92 * L0, laws_B, dt=1.0/4800.0)
        uv_d1A, vis_d1A = traj_to_uv_vis(see, d1_A); uv_d1B, vis_d1B = traj_to_uv_vis(see, d1_B)
        _, d1_diff_mm, _ = score_uv_mm(uv_d1A, uv_d1B, vis_d1A & vis_d1B, sc)
        if d1_diff_mm > 1.0:
            funnel["rejected_d1_diff_gt_1mm"] += 1
            funnel["excluded_examples"].append({"seed": seed, "reason": "d1_diff_gt_1mm", "d1_diff_mm": round(d1_diff_mm, 2)})
            continue

        neg_A = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_A, dt=1.0/4800.0)
        neg_B = simulate_independent_si(planks, ball_r, turn, 0.82 * L0, laws_B, dt=1.0/4800.0)
        uv_negA, vis_negA = traj_to_uv_vis(see, neg_A); uv_negB, vis_negB = traj_to_uv_vis(see, neg_B)
        _, neg_diff_mm, _ = score_uv_mm(uv_negA, uv_negB, vis_negA & vis_negB, sc)
        if neg_diff_mm > 1.0:
            funnel["rejected_neg_diff_gt_1mm"] += 1
            funnel["excluded_examples"].append({"seed": seed, "reason": "neg_diff_gt_1mm", "neg_diff_mm": round(neg_diff_mm, 2)})
            continue

        dist_A = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_A, dt=1.0/4800.0)
        dist_B = simulate_independent_si(planks, ball_r, turn, 0.35 * L0, laws_B, dt=1.0/4800.0)
        uv_distA, vis_distA = traj_to_uv_vis(see, dist_A); uv_distB, vis_distB = traj_to_uv_vis(see, dist_B)
        _, dist_diff_mm, _ = score_uv_mm(uv_distA, uv_distB, vis_distA & vis_distB, sc)
        if dist_diff_mm < 40.0:
            funnel["rejected_dist_diff_lt_40mm"] += 1
            funnel["excluded_examples"].append({"seed": seed, "reason": "dist_diff_lt_40mm", "dist_diff_mm": round(dist_diff_mm, 2)})
            continue

        q_A = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_A, dt=1.0/4800.0)
        q_B = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_B, dt=1.0/4800.0)
        uv_qA, vis_qA = traj_to_uv_vis(see, q_A); uv_qB, vis_qB = traj_to_uv_vis(see, q_B)
        _, q_sep_mm, _ = score_uv_mm(uv_qA, uv_qB, vis_qA & vis_qB, sc)
        if q_sep_mm < 40.0:
            funnel["rejected_q_sep_lt_40mm"] += 1
            funnel["excluded_examples"].append({"seed": seed, "reason": "q_sep_lt_40mm", "q_sep_mm": round(q_sep_mm, 2)})
            continue

        # Reference timestep convergence check: dt=1/4800 vs dt/2=1/9600 on BOTH query targets!
        q_A_fine = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_A, dt=1.0/9600.0)
        q_B_fine = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, laws_B, dt=1.0/9600.0)
        uv_qAf, _ = traj_to_uv_vis(see, q_A_fine); uv_qBf, _ = traj_to_uv_vis(see, q_B_fine)
        _, convA_mm, _ = score_uv_mm(uv_qA, uv_qAf, vis_qA, sc)
        _, convB_mm, _ = score_uv_mm(uv_qB, uv_qBf, vis_qB, sc)
        max_conv_mm = max(convA_mm, convB_mm)
        if max_conv_mm > 1.0:
            funnel["rejected_timestep_convergence_gt_1mm"] += 1
            continue

        funnel["accepted_strict_pairs"] += 1
        selected.append({
            "seed": seed, "c": c, "see": see, "sc": sc, "planks": planks, "h_idx": h_idx,
            "d1_A": d1_A, "d1_B": d1_B, "neg_A": neg_A, "neg_B": neg_B,
            "dist_A": dist_A, "dist_B": dist_B, "q_A": q_A, "q_B": q_B,
            "d1_diff_mm": round(d1_diff_mm, 3), "neg_diff_mm": round(neg_diff_mm, 3),
            "dist_diff_mm": round(dist_diff_mm, 1), "q_sep_mm": round(q_sep_mm, 1),
            "max_dt_conv_mm": round(max_conv_mm, 4),
        })
        if len(selected) >= 8:
            break

    tmp_dir = tempfile.mkdtemp(prefix="neon_p18_strict_twins_")
    js_path = os.path.join(HERE, "_tmp_p18_twins.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_P18_TWINS)
        t480 = np.linspace(0.0, 4.0, 1921); t_grid = np.arange(241) / 60.0
        to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

        def _render_pair(item):
            idx, it = item
            c, see, planks, seed = it["c"], it["see"], it["planks"], it["seed"]
            # Render ALL 6 distinct rendered H.264 MP4s (BOTH A and B variants for d1, neg, AND dist!)
            fns = {
                "mp4_d1A": f"p{idx}_d1A.mp4", "mp4_d1B": f"p{idx}_d1B.mp4",
                "mp4_negA": f"p{idx}_negA.mp4", "mp4_negB": f"p{idx}_negB.mp4",
                "mp4_distA": f"p{idx}_dA.mp4", "mp4_distB": f"p{idx}_dB.mp4",
            }
            for ci, (k_fn, k_tr) in enumerate([
                ("mp4_d1A", "d1_A"), ("mp4_d1B", "d1_B"),
                ("mp4_negA", "neg_A"), ("mp4_negB", "neg_B"),
                ("mp4_distA", "dist_A"), ("mp4_distB", "dist_B"),
            ]):
                # Identical grain seed for paired A/B of same clip type so d1A==d1B & negA==negB have matched capture noise!
                g_seed = seed * 10 + (ci // 2) + 1
                render_h264_with_visible_card(os.path.join(tmp_dir, fns[k_fn]), c, see, to480(it[k_tr]), clip_seed=g_seed)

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
            return {"seed": seed, **fns, "obs_file": obs_f}, {
                "see": see, "xz_qA": xz_qA, "xz_qB": xz_qB, "vis_qA": vis_qA, "vis_qB": vis_qB, "it": it,
            }

        man, emap = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for m_it, em in ex.map(_render_pair, enumerate(selected)):
                man.append(m_it); emap[m_it["seed"]] = em

        # Decode & fit across 4 parallel Node shards (fast!)
        shards = [man[i::4] for i in range(4)]
        def _run_node(wi):
            if not shards[wi]: return []
            mf, of = f"m_{wi}.json", f"o_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = [r for wo in ex.map(_run_node, range(4)) for r in wo]

        rows = []
        for r in res:
            em = emap[r["seed"]]
            see, xzA, xzB, visA, visB = em["see"], em["xz_qA"], em["xz_qB"], em["vis_qA"], em["vis_qB"]
            vis_common = visA & visB
            idx_c = np.where(vis_common)[0]

            def sc_both(uvA, uvB):
                sA = score_trajectory_detailed(uvA, xzA, vis_common, see)
                sB = score_trajectory_detailed(uvB, xzB, vis_common, see)
                sA_sw = score_trajectory_detailed(uvA, xzB, vis_common, see)
                sB_sw = score_trajectory_detailed(uvB, xzA, vis_common, see)
                pA = np.array([see.unproject_y0(uvA[i][0], uvA[i][1]) for i in idx_c])
                pB = np.array([see.unproject_y0(uvB[i][0], uvB[i][1]) for i in idx_c])
                dp = (pB - pA).reshape(-1); dt = (xzB[idx_c] - xzA[idx_c]).reshape(-1)
                den = float(np.linalg.norm(dp) * np.linalg.norm(dt))
                cos_v = round(float(np.dot(dp, dt) / den), 4) if den > 1e-9 else 0.0
                return {
                    "cos": cos_v,
                    "matched_pk": [sA["peak_mm"], sB["peak_mm"]],
                    "matched_pass": [sA["pass30"], sB["pass30"]],
                    "swapped_pk": [sA_sw["peak_mm"], sB_sw["peak_mm"]],
                    "swapped_pass": [sA_sw["pass30"], sB_sw["pass30"]],
                    "horizons_A": sA["horizons_mm"], "horizons_B": sB["horizons_mm"],
                }

            es_d1A = trajectory_and_positional_es_mm(r["post_d1A"]["qPaths"], r["post_d1A"]["weights"], xzA, vis_common, see)
            es_d1B = trajectory_and_positional_es_mm(r["post_d1B"]["qPaths"], r["post_d1B"]["weights"], xzB, vis_common, see)
            es_negA = trajectory_and_positional_es_mm(r["post_negA"]["qPaths"], r["post_negA"]["weights"], xzA, vis_common, see)
            es_negB = trajectory_and_positional_es_mm(r["post_negB"]["qPaths"], r["post_negB"]["weights"], xzB, vis_common, see)
            es_distA = trajectory_and_positional_es_mm(r["post_distA"]["qPaths"], r["post_distA"]["weights"], xzA, vis_common, see)
            es_distB = trajectory_and_positional_es_mm(r["post_distB"]["qPaths"], r["post_distB"]["weights"], xzB, vis_common, see)

            # Deterministic constant-restitution ES (single-member delta distribution = trajectory L2 error!)
            es_constA = trajectory_and_positional_es_mm([r["uv_constA"]], [1.0], xzA, vis_common, see)
            es_constB = trajectory_and_positional_es_mm([r["uv_constB"]], [1.0], xzB, vis_common, see)

            horizon_support = {f"{h:.1f}s": bool(int(round(h * 60)) < len(vis_common) and vis_common[int(round(h * 60))]) for h in (0.5, 1.0, 1.5, 2.0)}

            rows.append({
                "seed": r["seed"], "true_h_idx": em["it"]["h_idx"],
                "discovered_cands": r["post_d1A"]["candSurfs"],
                "controls": {
                    "sim_d1_diff_mm": em["it"]["d1_diff_mm"], "sim_neg_diff_mm": em["it"]["neg_diff_mm"],
                    "sim_dist_diff_mm": em["it"]["dist_diff_mm"], "sim_q_sep_mm": em["it"]["q_sep_mm"],
                    "max_dt_conv_mm": em["it"]["max_dt_conv_mm"],
                    "decoded_d1_diff_mm": r["decoded_d1_diff_mm"], "decoded_neg_diff_mm": r["decoded_neg_diff_mm"],
                    "decoded_dist_diff_mm": r["decoded_dist_diff_mm"],
                },
                "visibility": {
                    "common_dur_s": round(max(0, int(vis_common.sum()) - 1) / 60.0, 3),
                    "targetA_dur_s": round(max(0, int(visA.sum()) - 1) / 60.0, 3),
                    "targetB_dur_s": round(max(0, int(visB.sum()) - 1) / 60.0, 3),
                    "horizon_support": horizon_support,
                },
                "m0_1demo": sc_both(r["uv_m0A"], r["uv_m0B"]),
                "const_per_surface": sc_both(r["uv_constA"], r["uv_constB"]),
                "continuous_per_surface": sc_both(r["uv_psA"], r["uv_psB"]),
                "posterior": {
                    "status_neg": [r["post_negA"]["status"], r["post_negB"]["status"]],
                    "status_dist": [r["post_distA"]["status"], r["post_distB"]["status"]],
                    "abstained_neg": [r["post_negA"]["abstained"], r["post_negB"]["abstained"]],
                    "abstained_dist": [r["post_distA"]["abstained"], r["post_distB"]["abstained"]],
                    "entropy_d1": round(0.5 * (r["post_d1A"]["normEntropy"] + r["post_d1B"]["normEntropy"]), 4),
                    "entropy_neg": round(0.5 * (r["post_negA"]["normEntropy"] + r["post_negB"]["normEntropy"]), 4),
                    "entropy_dist": round(0.5 * (r["post_distA"]["normEntropy"] + r["post_distB"]["normEntropy"]), 4),
                    "traj_es_mm": {
                        "d1": round(0.5 * (es_d1A["traj_es_mm"] + es_d1B["traj_es_mm"]), 2),
                        "neg": round(0.5 * (es_negA["traj_es_mm"] + es_negB["traj_es_mm"]), 2),
                        "dist": round(0.5 * (es_distA["traj_es_mm"] + es_distB["traj_es_mm"]), 2),
                        "const_det": round(0.5 * (es_constA["traj_es_mm"] + es_constB["traj_es_mm"]), 2),
                        "delta_dist_vs_d1": round(0.5 * (es_distA["traj_es_mm"] + es_distB["traj_es_mm"]) - 0.5 * (es_d1A["traj_es_mm"] + es_d1B["traj_es_mm"]), 2),
                    },
                    "pos_es_mm": {
                        "d1": round(0.5 * (es_d1A["pos_es_mm"] + es_d1B["pos_es_mm"]), 2),
                        "neg": round(0.5 * (es_negA["pos_es_mm"] + es_negB["pos_es_mm"]), 2),
                        "dist": round(0.5 * (es_distA["pos_es_mm"] + es_distB["pos_es_mm"]), 2),
                        "const_det": round(0.5 * (es_constA["pos_es_mm"] + es_constB["pos_es_mm"]), 2),
                        "delta_dist_vs_d1": round(0.5 * (es_distA["pos_es_mm"] + es_distB["pos_es_mm"]) - 0.5 * (es_d1A["pos_es_mm"] + es_d1B["pos_es_mm"]), 2),
                    },
                },
            })

        def stats(vals):
            arr = np.asarray(vals, float)
            return {"mean": round(float(np.mean(arr)), 2), "median": round(float(np.median(arr)), 2), "worst": round(float(np.max(arr)), 2)}

        neg_false_cert = sum(1 for r in rows for a in r["posterior"]["abstained_neg"] if not a)
        dist_abstain = sum(1 for r in rows for a in r["posterior"]["abstained_dist"] if a)
        n_worlds = 2 * len(rows)

        summary = {
            "n_strict_pairs": len(rows),
            "n_rendered_mp4s_decoded": len(rows) * 6,
            "horizon_support_counts": {h: int(sum(r["visibility"]["horizon_support"][h] for r in rows)) for h in ("0.5s", "1.0s", "1.5s", "2.0s")},
            "neg_false_certainty_count": f"{neg_false_cert}/{n_worlds}",
            "dist_abstention_count": f"{dist_abstain}/{n_worlds}",
            "dist_active_coverage": round(1.0 - dist_abstain / max(1, n_worlds), 4),
            "entropy_mean": {
                "d1": round(float(np.mean([r["posterior"]["entropy_d1"] for r in rows])), 4),
                "neg": round(float(np.mean([r["posterior"]["entropy_neg"] for r in rows])), 4),
                "dist": round(float(np.mean([r["posterior"]["entropy_dist"] for r in rows])), 4),
            },
            "full_trajectory_energy_score_mm": {
                "unchanged_d1": stats([r["posterior"]["traj_es_mm"]["d1"] for r in rows]),
                "neg_clip2": stats([r["posterior"]["traj_es_mm"]["neg"] for r in rows]),
                "dist_clip2": stats([r["posterior"]["traj_es_mm"]["dist"] for r in rows]),
                "const_per_surface_det": stats([r["posterior"]["traj_es_mm"]["const_det"] for r in rows]),
                "layouts_improved_dist_vs_d1": int(sum(r["posterior"]["traj_es_mm"]["delta_dist_vs_d1"] < -0.5 for r in rows)),
                "layouts_worsened_dist_vs_d1": int(sum(r["posterior"]["traj_es_mm"]["delta_dist_vs_d1"] > 0.5 for r in rows)),
            },
            "positional_energy_score_mm": {
                "unchanged_d1": stats([r["posterior"]["pos_es_mm"]["d1"] for r in rows]),
                "neg_clip2": stats([r["posterior"]["pos_es_mm"]["neg"] for r in rows]),
                "dist_clip2": stats([r["posterior"]["pos_es_mm"]["dist"] for r in rows]),
                "const_per_surface_det": stats([r["posterior"]["pos_es_mm"]["const_det"] for r in rows]),
            },
            "point_forecasts": {
                k: {
                    "pass30": round(float(np.mean([v for r in rows for v in r[k]["matched_pass"]])), 4),
                    "n_pass": int(sum(v for r in rows for v in r[k]["matched_pass"])),
                    "swapped_pass30": round(float(np.mean([v for r in rows for v in r[k]["swapped_pass"]])), 4),
                    "median_signed_cos": round(float(np.median([r[k]["cos"] for r in rows])), 4),
                    "peak_mm": stats([v for r in rows for v in r[k]["matched_pk"]]),
                }
                for k in ("m0_1demo", "const_per_surface", "continuous_per_surface")
            },
        }
        out = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "training_performed": False,
            "video_source_disclosure": "Rendered synthetic 1280x800 60fps H.264 MP4s decoded via FFmpeg + shipping watch()",
            "partA_original_6_pass17_diagnostics": part_a_orig,
            "partB_strict_construction_funnel": funnel,
            "partB_summary": summary,
            "partB_rows": rows,
        }
        out_path = os.path.join(OUT_DIR, "pass18_strict_twins_uncertainty.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print("PART A (Original 6 Pass 17 Diagnostics):", json.dumps(part_a_orig, indent=2), flush=True)
        print("PART B FUNNEL:", json.dumps(funnel, indent=2), flush=True)
        print("PART B SUMMARY:", json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    main()
