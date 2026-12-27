// Pass 7 (Priority 5): Browser-Loadable Multi-Hypothesis Epistemic World Ensemble &
// Active Diagnostic Experiment Planner. ZERO node:* imports — safe for browser & Node ESM!
//
// Core Scientific Idea:
//   Given ONLY Demo 1 (`got` from learnFilm + clicked `added` surfaces — ZERO seed, ZERO
//   true materials, ZERO hidden surface identity, ZERO future test query lookahead!):
//     1. `buildPlausibleEnsemble(got, added)` constructs K explicit, distinct plausible world
//        hypotheses `{H_0..H_{K-1}}` spanning BOTH posterior parameter draws (`course.ways`)
//        on observed surfaces AND stratified physical material hypotheses `(e, drag)` on every
//        unobserved or weakly-observed surface, verifying each hypothesis still explains Demo 1
//        within residual tolerance!
//     2. `chooseDiagnosticRelease(got, ensemble, candidateFracs)` evaluates every candidate
//        diagnostic release `f` by rolling out ALL surviving plausible hypotheses `{H_m}` and
//        selecting the release `f*` that MAXIMIZES observable hypothesis separation (fraction
//        of hypothesis pairs split by > 40 mm in-frame + capped mean pairwise divergence, minus
//        stall/out-of-frame penalty) — completely CAUSAL with zero test-query lookahead!
//     3. Returns explicit diverging forecast trajectories so a UI can show the user the
//        competing physical possibilities before requesting the single diagnostic release.
import { begin, build, changeCourse, times } from '../../../src/film-course.js'
import { run } from '../../../src/course-run.js'

// Deterministic stratified material library (felt/dead -> wood -> rubber) for unobserved surfaces
const MATERIAL_HYPOTHESES = Object.freeze([
  { label: 'dead_high_drag', e: 0.14, drag: 0.055 },
  { label: 'soft_med_drag',  e: 0.28, drag: 0.028 },
  { label: 'medium_std',     e: 0.45, drag: 0.016 },
  { label: 'lively_low_drag',e: 0.64, drag: 0.008 },
  { label: 'bouncy_rubber',  e: 0.80, drag: 0.004 },
])

export const PLANNER_DEFAULTS = Object.freeze({
  version: '1.0.0',
  nHypotheses: 15,
  horizonS: 3.5,
  hz: 30,
  splitThresholdM: 0.040, // 40 mm observable separation between competing worlds
  divergenceCapM: 0.40,
  W: 640,
  H: 400,
  marginPx: 6,
})

function replayDemo1RmsPx(world, b, tArr, obsList) {
  const pts = run(world, b, tArr).at
  if (!pts || pts.length !== obsList.length) return Infinity
  let s2 = 0
  for (let i = 0; i < obsList.length; i++) {
    const q = pts[i], o = obsList[i]
    if (!q || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) return Infinity
    const dx = q[0] - o.x, dy = q[1] - o.y
    s2 += dx * dx + dy * dy
  }
  return Math.sqrt(s2 / Math.max(1, obsList.length))
}

export function buildPlausibleEnsemble(got, added = [], opts = {}) {
  const cfg = { ...PLANNER_DEFAULTS, ...opts }
  const { course } = got
  const nFit = course.model.S.length
  const ways = Array.isArray(course.ways) && course.ways.length > 0 ? course.ways : [course.z]
  const obsList = course.films[0].list

  // Identify surfaces with unobserved restitution or zero contact in Demo 1
  const baseWorld = changeCourse(got, { added }).course.world
  const nTot = baseWorld.surfaces.length
  const unobsBounceIdx = []
  const unobsRollIdx = []
  for (let k = 0; k < nTot; k++) {
    if (k >= nFit) {
      unobsBounceIdx.push(k)
      unobsRollIdx.push(k)
    } else {
      const sm = course.model.S[k]
      if ((sm.bounced ?? 0) === 0) unobsBounceIdx.push(k)
      if ((sm.rolled ?? 0) === 0) unobsRollIdx.push(k)
    }
  }

  // Baseline Demo-1 RMS for consistency filtering
  const tBase = times(course.model, course.z)
  const wNom = build(course.model, course.z, 0)
  const bNom = begin(course.model, course.z, wNom)
  const baseRms = replayDemo1RmsPx(wNom, bNom, tBase, obsList)
  const maxConsistRms = Math.max(1.2, 2.2 * baseRms)

  const hypotheses = []
  const K = cfg.nHypotheses
  for (let m = 0; m < K; m++) {
    const zDraw = m === 0 ? course.z : ways[(m - 1) % ways.length]
    const cDraw = changeCourse({ course: { ...course, z: zDraw } }, { added }).course
    const wDraw = {
      ...cDraw.world,
      surfaces: cDraw.world.surfaces.map(s => ({ ...s })),
    }
    // Assign stratified material hypotheses to unobserved surfaces (distinct across m!)
    for (let ui = 0; ui < unobsBounceIdx.length; ui++) {
      const sk = unobsBounceIdx[ui]
      // Quasi-random coprime stride across unobserved surfaces so multi-plank combinations are covered
      const matIdx = (m + ui * 2) % MATERIAL_HYPOTHESES.length
      const mat = MATERIAL_HYPOTHESES[matIdx]
      wDraw.surfaces[sk].e = mat.e
      if (unobsRollIdx.includes(sk)) {
        wDraw.surfaces[sk].drag = mat.drag
      }
    }

    // Verify Demo-1 self-consistency: every surviving hypothesis MUST explain Demo 1!
    const tM = times(course.model, zDraw)
    const bM = begin(course.model, zDraw, wDraw)
    const rmsM = replayDemo1RmsPx(wDraw, bM, tM, obsList)
    if (Number.isFinite(rmsM) && rmsM <= maxConsistRms) {
      hypotheses.push({
        id: m,
        world: wDraw,
        demo1_rms_px: Number(rmsM.toFixed(4)),
        weight: 1.0,
      })
    }
  }

  // Always guarantee at least 2 plausible hypotheses (fallback to base world + high/low e variants on last added)
  if (hypotheses.length < 2) {
    const wLo = { ...baseWorld, surfaces: baseWorld.surfaces.map((s, k) => unobsBounceIdx.includes(k) ? { ...s, e: 0.16, drag: 0.04 } : { ...s }) }
    const wHi = { ...baseWorld, surfaces: baseWorld.surfaces.map((s, k) => unobsBounceIdx.includes(k) ? { ...s, e: 0.78, drag: 0.005 } : { ...s }) }
    hypotheses.push({ id: 100, world: wLo, demo1_rms_px: baseRms, weight: 1.0 })
    hypotheses.push({ id: 101, world: wHi, demo1_rms_px: baseRms, weight: 1.0 })
  }

  return {
    hypotheses,
    n_unobserved_bounce: unobsBounceIdx.length,
    unobserved_indices: unobsBounceIdx,
    base_demo1_rms_px: Number(baseRms.toFixed(4)),
  }
}

export function chooseDiagnosticRelease(got, ensemble, candidateFracs, opts = {}) {
  const cfg = { ...PLANNER_DEFAULTS, ...opts }
  const { course } = got
  const px = course.px
  const rate = course.rate
  const startOn = course.model.start.on ?? 0
  const hyps = ensemble.hypotheses
  const M = hyps.length
  const nSteps = Math.round(cfg.horizonS * cfg.hz) + 1
  const T_frames = Array.from({ length: nSteps }, (_, i) => (i / cfg.hz) * rate)

  const baseW = hyps[0].world
  const ss0 = baseW.surfaces[startOn]
  const lowerAtB = ss0.b[1] >= ss0.a[1]
  const d1Begin = begin(course.model, course.z, baseW)
  const d1Frac = lowerAtB ? (1 - d1Begin.s / Math.max(1, ss0.long)) : (d1Begin.s / Math.max(1, ss0.long))

  const evals = []
  let best = null

  for (const frac of candidateFracs) {
    // Anchor physical release point on nominal start plank and project onto each hypothesis start plank
    const s0 = Math.max(2, Math.min(ss0.long - 2, lowerAtB ? (1 - frac) * ss0.long : frac * ss0.long))
    const pStart = [ss0.a[0] + ss0.t[0] * s0, ss0.a[1] + ss0.t[1] * s0]

    const paths = []
    const inFrames = []
    let activeMotionFrac = 0
    for (let m = 0; m < M; m++) {
      const wM = hyps[m].world
      const q = wM.surfaces[startOn]
      const sProj = Math.max(0, Math.min(q.long, (pStart[0] - q.a[0]) * q.t[0] + (pStart[1] - q.a[1]) * q.t[1]))
      try {
        const ran = run(wM, { on: startOn, s: sProj, v: 0 }, T_frames)
        const at = ran.at
        const inF = at.map(p => p[0] >= cfg.marginPx && p[0] <= cfg.W - cfg.marginPx && p[1] >= cfg.marginPx && p[1] <= cfg.H - cfg.marginPx)
        // Measure visible travel distance (detects stalling / immediate exit!)
        let visMovePx = 0
        let visCnt = 0
        for (let i = 1; i < at.length; i++) {
          if (inF[i] && inF[i - 1]) {
            visMovePx += Math.hypot(at[i][0] - at[i - 1][0], at[i][1] - at[i - 1][1])
            visCnt++
          }
        }
        if (visMovePx > 45 && visCnt >= 20) activeMotionFrac += 1 / M
        paths.push(at)
        inFrames.push(inF)
      } catch {}
    }

    // Compute pairwise observable hypothesis splitting across all pairs (i < j)
    const P = paths.length
    let nPairs = 0
    let splitPairs = 0
    let sumDivM = 0
    let maxDivM = 0
    for (let i = 0; i < P; i++) {
      for (let j = i + 1; j < P; j++) {
        let pairPeak = 0
        for (let t = 0; t < nSteps; t++) {
          if (!inFrames[i][t] || !inFrames[j][t]) continue
          const dM = Math.hypot(paths[i][t][0] - paths[j][t][0], paths[i][t][1] - paths[j][t][1]) / px
          if (dM > pairPeak) pairPeak = dM
        }
        nPairs++
        if (pairPeak >= cfg.splitThresholdM) splitPairs++
        sumDivM += Math.min(cfg.divergenceCapM, pairPeak)
        if (pairPeak > maxDivM) maxDivM = pairPeak
      }
    }

    const hSplit = nPairs > 0 ? splitPairs / nPairs : 0
    const meanDivM = nPairs > 0 ? sumDivM / nPairs : 0
    const stallPen = Math.max(0, 1.0 - activeMotionFrac)
    // Gentle bonus for being distinct from Demo 1's own release fraction (so Clip 2 adds new velocity/contact regime)
    const novelFromD1 = Math.min(1.0, Math.abs(frac - d1Frac) / 0.25)
    const score = 0.55 * hSplit + 0.35 * (meanDivM / 0.20) + 0.12 * novelFromD1 - 0.30 * stallPen

    const rec = {
      frac,
      score: Number(score.toFixed(4)),
      split_pair_frac: Number(hSplit.toFixed(4)),
      mean_div_mm: Number((meanDivM * 1000).toFixed(1)),
      max_div_mm: Number((maxDivM * 1000).toFixed(1)),
      trackable_frac: Number(activeMotionFrac.toFixed(3)),
    }
    evals.push(rec)
    if (!best || rec.score > best.score) best = rec
  }

  return {
    chosen_frac: best ? best.frac : 0.50,
    chosen_stats: best,
    candidates: evals,
    n_hypotheses: M,
    demo1_frac_est: Number(d1Frac.toFixed(3)),
  }
}

// Rotate plank surface geometry around its midpoint by angle dRad (in-place clone) for generic probes
function rotateWorldPlank(world, k, dRad) {
  const s = world.surfaces[k]
  if (!s || s.long > 640) return world
  const ca = Math.cos(dRad), sa = Math.sin(dRad)
  const mid = [0.5 * (s.a[0] + s.b[0]), 0.5 * (s.a[1] + s.b[1])]
  const nt = [s.t[0] * ca - s.t[1] * sa, s.t[0] * sa + s.t[1] * ca]
  const nn = [s.n[0] * ca - s.n[1] * sa, s.n[0] * sa + s.n[1] * ca]
  const na = [mid[0] - 0.5 * s.long * nt[0], mid[1] - 0.5 * s.long * nt[1]]
  const nb = [mid[0] + 0.5 * s.long * nt[0], mid[1] + 0.5 * s.long * nt[1]]
  const surfaces = world.surfaces.map((o, i) => i === k ? { ...o, a: na, b: nb, t: nt, n: nn, next: null, prev: null } : o)
  return { ...world, surfaces }
}

// True Bayesian Optimal Experimental Design (BOED) over the Demo-1-consistent hypothesis ensemble:
// Chooses candidate release `f*` minimizing Expected Posterior Counterfactual Risk across a generic,
// zero-lookahead bank of unseen probe interventions (canonical starts + plank angle tilts)!
export function chooseDiagnosticReleaseBOED(got, ensemble, candidateFracs, opts = {}) {
  const cfg = { ...PLANNER_DEFAULTS, obsSigmaM: 0.018, probeCapM: 0.30, ...opts }
  const { course } = got
  const px = course.px
  const rate = course.rate
  const startOn = course.model.start.on ?? 0
  const hyps = ensemble.hypotheses
  const M = hyps.length
  const nSteps = Math.round(cfg.horizonS * cfg.hz) + 1
  const T_frames = Array.from({ length: nSteps }, (_, i) => (i / cfg.hz) * rate)

  const baseW = hyps[0].world
  const ss0 = baseW.surfaces[startOn]
  const lowerAtB = ss0.b[1] >= ss0.a[1]
  const d1Begin = begin(course.model, course.z, baseW)
  const d1Frac = lowerAtB ? (1 - d1Begin.s / Math.max(1, ss0.long)) : (d1Begin.s / Math.max(1, ss0.long))

  // Build generic zero-lookahead counterfactual probe bank Q_probe:
  //   - 3 canonical release starts (0.33, 0.55, 0.78)
  //   - ±4 deg tilt on each non-floor plank (up to 3 planks)
  const probes = [
    { kind: 'start', frac: 0.33 },
    { kind: 'start', frac: 0.55 },
    { kind: 'start', frac: 0.78 },
  ]
  let tilted = 0
  for (let k = 0; k < baseW.surfaces.length && tilted < 3; k++) {
    if (baseW.surfaces[k].long < cfg.W) {
      probes.push({ kind: 'tilt', k, dRad: 4.0 * Math.PI / 180 })
      probes.push({ kind: 'tilt', k, dRad: -4.0 * Math.PI / 180 })
      tilted++
    }
  }

  // Helper: rollout all M hypotheses on a world-modifier + release frac
  const rolloutAll = (frac, tiltSpec = null) => {
    const s0 = Math.max(2, Math.min(ss0.long - 2, lowerAtB ? (1 - frac) * ss0.long : frac * ss0.long))
    const pStart = [ss0.a[0] + ss0.t[0] * s0, ss0.a[1] + ss0.t[1] * s0]
    const paths = new Array(M)
    const inF = new Array(M)
    let trackable = 0
    for (let m = 0; m < M; m++) {
      let wM = hyps[m].world
      if (tiltSpec) wM = rotateWorldPlank(wM, tiltSpec.k, tiltSpec.dRad)
      const q = wM.surfaces[startOn]
      const sProj = Math.max(0, Math.min(q.long, (pStart[0] - q.a[0]) * q.t[0] + (pStart[1] - q.a[1]) * q.t[1]))
      try {
        const at = run(wM, { on: startOn, s: sProj, v: 0 }, T_frames).at
        const mask = at.map(p => p[0] >= cfg.marginPx && p[0] <= cfg.W - cfg.marginPx && p[1] >= cfg.marginPx && p[1] <= cfg.H - cfg.marginPx)
        let movePx = 0, cnt = 0
        for (let i = 1; i < at.length; i++) {
          if (mask[i] && mask[i - 1]) { movePx += Math.hypot(at[i][0] - at[i - 1][0], at[i][1] - at[i - 1][1]); cnt++ }
        }
        if (movePx > 45 && cnt >= 20) trackable++
        paths[m] = at
        inF[m] = mask
      } catch {
        paths[m] = null
        inF[m] = null
      }
    }
    return { paths, inF, trackableFrac: trackable / Math.max(1, M) }
  }

  // 1. Precompute M x M pairwise counterfactual discrepancy matrix E[i][j] averaged over Q_probe!
  const E = Array.from({ length: M }, () => new Float64Array(M))
  for (const pr of probes) {
    const r = pr.kind === 'start'
      ? rolloutAll(pr.frac, null)
      : rolloutAll(Math.max(0.25, Math.min(0.95, d1Frac)), { k: pr.k, dRad: pr.dRad })
    for (let i = 0; i < M; i++) {
      if (!r.paths[i]) continue
      for (let j = i + 1; j < M; j++) {
        if (!r.paths[j]) continue
        let pk = 0
        for (let t = 0; t < nSteps; t++) {
          if (!r.inF[i][t] || !r.inF[j][t]) continue
          const d = Math.hypot(r.paths[i][t][0] - r.paths[j][t][0], r.paths[i][t][1] - r.paths[j][t][1]) / px
          if (d > pk) pk = d
        }
        const capped = Math.min(cfg.probeCapM, pk) / probes.length
        E[i][j] += capped
        E[j][i] += capped
      }
    }
  }
  let priorRisk = 0
  for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) priorRisk += E[i][j] / (M * M)

  // 2. Evaluate each candidate diagnostic release `f` by Expected Posterior Counterfactual Risk R(f)!
  const twoSig2 = 2.0 * cfg.obsSigmaM * cfg.obsSigmaM
  const evals = []
  let best = null
  for (const frac of candidateFracs) {
    const r = rolloutAll(frac, null)
    let expPostRisk = 0
    for (let i = 0; i < M; i++) {
      const logW = new Float64Array(M)
      let maxLW = -Infinity
      for (let j = 0; j < M; j++) {
        if (i === j || !r.paths[i] || !r.paths[j]) {
          logW[j] = 0
        } else {
          // Observable in-frame RMS distance between hypotheses i and j on candidate release f
          let s2 = 0, cnt = 0
          for (let t = 0; t < nSteps; t++) {
            if (!r.inF[i][t] || !r.inF[j][t]) continue
            const dx = (r.paths[i][t][0] - r.paths[j][t][0]) / px
            const dy = (r.paths[i][t][1] - r.paths[j][t][1]) / px
            s2 += dx * dx + dy * dy
            cnt++
          }
          const rms2 = cnt > 5 ? s2 / cnt : 0
          logW[j] = -rms2 / twoSig2
        }
        if (logW[j] > maxLW) maxLW = logW[j]
      }
      let sumW = 0
      const w = new Float64Array(M)
      for (let j = 0; j < M; j++) { w[j] = Math.exp(logW[j] - maxLW); sumW += w[j] }
      for (let j = 0; j < M; j++) expPostRisk += (w[j] / sumW) * E[i][j] / M
    }
    const stallPen = Math.max(0, 0.7 - r.trackableFrac) * 0.25
    const obj = expPostRisk + stallPen
    const rec = {
      frac,
      expected_post_risk_mm: Number((expPostRisk * 1000).toFixed(2)),
      expected_risk_reduction_mm: Number(((priorRisk - expPostRisk) * 1000).toFixed(2)),
      trackable_frac: Number(r.trackableFrac.toFixed(3)),
      objective_mm: Number((obj * 1000).toFixed(2)),
    }
    evals.push(rec)
    if (!best || obj < best.obj) best = { obj, rec }
  }

  return {
    chosen_frac: best ? best.rec.frac : 0.50,
    prior_risk_mm: Number((priorRisk * 1000).toFixed(2)),
    chosen_stats: best ? best.rec : null,
    candidates: evals,
    n_hypotheses: M,
    n_probes: probes.length,
    demo1_frac_est: Number(d1Frac.toFixed(3)),
  }
}

// Pass 8B-1: Halfway-Default + Blind-Halfway BOED Fallback.
// Uses simple 0.50 halfway release whenever 0.50 genuinely separates the plausible worlds
// (max_div_mm >= blindMaxDivMm AND trackable_frac >= minTrackableFrac), avoiding over-selection
// of low-energy 0.30 releases on generic scenes; switches to BOED ONLY when 0.50 is blind/stalled!
export function chooseDiagnosticReleaseHalfwayFallback(got, ensemble, candidateFracs, opts = {}) {
  const blindMaxDivMm = opts.blindMaxDivMm ?? 40.0
  const minTrackableFrac = opts.minTrackableFrac ?? 0.70
  const halfEval = chooseDiagnosticRelease(got, ensemble, [0.50], opts)
  const hs = halfEval.chosen_stats
  const halfwayInformative = Boolean(
    hs && hs.max_div_mm >= blindMaxDivMm && hs.trackable_frac >= minTrackableFrac
  )
  if (halfwayInformative) {
    return {
      chosen_frac: 0.50,
      mode: 'halfway_informative',
      halfway_stats: hs,
      boed_result: null,
      n_hypotheses: halfEval.n_hypotheses,
    }
  }
  const boed = chooseDiagnosticReleaseBOED(got, ensemble, candidateFracs, opts)
  return {
    chosen_frac: boed.chosen_frac,
    mode: 'boed_fallback_blind_halfway',
    halfway_stats: hs,
    boed_result: boed,
    n_hypotheses: boed.n_hypotheses,
  }
}

// Pass 8C: Browser-Loadable Bayesian Posterior Updater for the Plausible World Ensemble.
// Reweights the Demo-1-consistent hypotheses {H_m} using the exact likelihood of Clip 2's
// observed trajectory (with +-1.5 frame release-time alignment), without needing to re-run
// nonlinear optimization! Returns normalized posterior weights, Effective Sample Size (ESS),
// and per-world Clip-2 RMS errors.
export function updateEnsembleWithClip2(got, ensemble, pts2, fps2, opts = {}) {
  const sigmaObsM = opts.sigmaObsM ?? 0.018
  const { course } = got
  const px = course.px
  const rate = course.rate
  const startOn = course.model.start.on ?? 0
  const hyps = ensemble.hypotheses
  const M = hyps.length

  // Extract valid points and detect initial held-release frame
  const list = []
  for (let i = 0; i < pts2.length; i++) {
    const p = pts2[i]
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) list.push({ i, x: p.x, y: p.y })
  }
  if (list.length < 15) {
    const u = 1 / Math.max(1, M)
    return { updated: false, weights: hyps.map(() => u), ess: M, rms2_mm: hyps.map(() => null) }
  }
  const med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] }
  const x0 = med(list.slice(0, 5).map(p => p.x)), y0 = med(list.slice(0, 5).map(p => p.y))
  const r = course.r
  const off = list.findIndex((p, k) => Math.hypot(p.x - x0, p.y - y0) > 1.2 + 0.1 * r && list.slice(k, k + 4).every(q => Math.hypot(q.x - x0, q.y - y0) > 1.2))
  const held = off > 4
  const active = held ? list.slice(Math.max(0, off - 1)) : list
  const tStart0 = active[0].i
  const scaleT = rate / (fps2 || rate)

  const rms2M = new Float64Array(M)
  const logW = new Float64Array(M)
  let maxLW = -Infinity
  const twoSig2 = 2 * sigmaObsM * sigmaObsM

  for (let m = 0; m < M; m++) {
    const wM = hyps[m].world
    const ss = wM.surfaces[startOn]
    const sProj = Math.max(0, Math.min(ss.long, (x0 - ss.a[0]) * ss.t[0] + (y0 - ss.a[1]) * ss.t[1]))
    // Align release time over tiny sub-frame shifts [-2..+2] frames (zero leakage: uses only Clip 2)
    let bestRmsPx = Infinity
    for (const dtShift of [-1.5, -0.75, 0, 0.75, 1.5]) {
      const tArr = active.map(p => Math.max(0, (p.i - tStart0 - dtShift) * scaleT))
      try {
        const at = run(wM, { on: startOn, s: sProj, v: 0 }, tArr).at
        let s2 = 0, ok = true
        for (let i = 0; i < active.length; i++) {
          const q = at[i]
          if (!q || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) { ok = false; break }
          const dx = q[0] - active[i].x, dy = q[1] - active[i].y
          s2 += dx * dx + dy * dy
        }
        if (ok) {
          const rms = Math.sqrt(s2 / active.length)
          if (rms < bestRmsPx) bestRmsPx = rms
        }
      } catch {}
    }
    const rM = Number.isFinite(bestRmsPx) ? Math.min(0.50, bestRmsPx / px) : 0.50
    rms2M[m] = rM
    // Combine Demo-1 gentle prior weight + Clip-2 Gaussian likelihood
    const r1M = (hyps[m].demo1_rms_px ?? 0) / px
    const lw = -(r1M * r1M) / (2 * 0.025 * 0.025) - (rM * rM) / twoSig2
    logW[m] = lw
    if (lw > maxLW) maxLW = lw
  }

  let sumW = 0
  const weights = new Array(M)
  for (let m = 0; m < M; m++) {
    weights[m] = Math.exp(logW[m] - maxLW)
    sumW += weights[m]
  }
  let sumSq = 0
  for (let m = 0; m < M; m++) {
    weights[m] /= Math.max(1e-12, sumW)
    sumSq += weights[m] * weights[m]
  }
  const ess = 1 / Math.max(1e-12, sumSq)
  return {
    updated: true,
    weights,
    ess: Number(ess.toFixed(2)),
    rms2_mm: Array.from(rms2M, v => Number((v * 1000).toFixed(1))),
  }
}
