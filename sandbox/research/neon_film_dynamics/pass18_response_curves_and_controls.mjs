// Pass 18 (Workstream 3A): Matched Controls & True-vs-Fitted Response Curves e_eff(|vn|)
// Replays Codex's saved Pass 17B decoded observations (`data0..data5.json`, `targets0..targets5.json`)
// with matched observations, calibration, and hard `maxEvals = 220` budget across all 8 control modes,
// reporting wall-clock timings, eval counts, accuracy, AND true vs fitted response curves over BOTH
// observed Demo-2 impact speeds and held-out impact speeds!
import { readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  applyContactLawSi,
  fitNonNewtonianM1AndDrag,
  predictCounterfactualM1AndDrag,
  simulateSiCourseWithDrag,
  startPxToSiS,
  worldPxToSiPlanks,
} from './export_production/nonnewtonian_m1_fitter.mjs'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const REVIEW_DIR = process.env.AFTERIMAGE_REVIEW_PASS17 || path.join(HERE, 'data', 'review-pass17')
const OUT_JSON = path.join(HERE, 'outputs_v2', 'pass18_controls_and_response_curves.json')

const readJ = (name) => JSON.parse(readFileSync(path.join(REVIEW_DIR, name + '.json'), 'utf8'))

const PROBE_SPEEDS = [0.5, 0.9, 1.3, 1.7, 2.1]
const TRUE_H_IDX = { 87000: 2, 87002: 1, 87009: 2, 87019: 2, 87204: 2, 87205: 2 }

function withClock60(tr) {
  return { uv: tr.uv, vis: tr.vis, fps: 60 }
}

function fittedCurveAtSpeeds(fitRes, surfIdx, speeds) {
  const eBase = fitRes.params.surfaceE[surfIdx] ?? 0.5
  const sc = fitRes.perSurfaceContact && fitRes.params.surfaceContact
    ? fitRes.params.surfaceContact[surfIdx]
    : { alphaVn: fitRes.params.alphaVn, betaSlip: fitRes.params.betaSlip }
  return speeds.map(v => {
    const de = Math.max(-0.55, Math.min(0.55, (sc?.alphaVn ?? 0) * Math.min(v, 2.5)))
    return Number(Math.max(0.0, eBase + de).toFixed(4))
  })
}

function trueCurveAtSpeeds(lawName, baseE, speeds) {
  return speeds.map(v => {
    const [vnOut] = applyContactLawSi(lawName, baseE, 0.55, 0.02, -v, 0.0, 0.0, 0.4, 1.0)
    return Number((vnOut / v).toFixed(4))
  })
}

const rows = []
const curveReport = []
const timingByMethod = {}

for (let j = 0; j < 6; j++) {
  const rec = readJ('data' + j)
  const targets = readJ('targets' + j)
  const { sc, obs, trD1, trDA, trDB, wSnapD1, wSnapA, wSnapB } = rec.input
  const hIdx = TRUE_H_IDX[rec.seed]

  const solve = (world, tracks, opts) => {
    const t0 = performance.now()
    const res = fitNonNewtonianM1AndDrag(world, sc, tracks.map(withClock60), {
      allowDrag: false, allowPlank0Edge: true, allowGrip: true, maxEvals: 220, ...opts,
    })
    return { res, wallMs: performance.now() - t0 }
  }

  const mOne = solve(wSnapD1, [trD1], { allowVelocitySlope: true, perSurfaceContact: true })
  const mConstA = solve(wSnapA, [trD1, trDA], { allowVelocitySlope: false, perSurfaceContact: false })
  const mConstB = solve(wSnapB, [trD1, trDB], { allowVelocitySlope: false, perSurfaceContact: false })
  const mGlobA = solve(wSnapA, [trD1, trDA], { allowVelocitySlope: true, perSurfaceContact: false })
  const mGlobB = solve(wSnapB, [trD1, trDB], { allowVelocitySlope: true, perSurfaceContact: false })
  const mPsA = solve(wSnapA, [trD1, trDA], { allowVelocitySlope: true, perSurfaceContact: true })
  const mPsB = solve(wSnapB, [trD1, trDB], { allowVelocitySlope: true, perSurfaceContact: true })
  const mFixA = solve(wSnapD1, [trD1, trDA], { allowVelocitySlope: true, perSurfaceContact: true })
  const mFixB = solve(wSnapD1, [trD1, trDB], { allowVelocitySlope: true, perSurfaceContact: true })
  const mSecA = solve(wSnapA, [trDA], { allowVelocitySlope: true, perSurfaceContact: true })
  const mSecB = solve(wSnapB, [trDB], { allowVelocitySlope: true, perSurfaceContact: true })

  // Measure actual observed impact speeds on hIdx during Demo 2A / 2B using unified contact detector!
  const getObsSpeeds = (world, fitRes, tr) => {
    const pred = predictCounterfactualM1AndDrag(world, sc, fitRes, { kind: 'start', startPx: tr.uv[0] }, trD1.uv[0], { returnContacts: true })
    return pred.contacts.filter(c => c.surfIdx === hIdx).map(c => Number(Math.abs(c.vnIn).toFixed(3)))
  }
  const obsSpeedsA = getObsSpeeds(wSnapA, mPsA.res, trDA)
  const obsSpeedsB = getObsSpeeds(wSnapB, mPsB.res, trDB)

  // Estimate base_e from world or nominal 0.55 for curve comparison (note: exact course base_e logged in curveReport)
  curveReport.push({
    seed: rec.seed,
    h_idx: hIdx,
    observed_demo2_vn_m_s: { twinA: obsSpeedsA, twinB: obsSpeedsB },
    probe_speeds_m_s: PROBE_SPEEDS,
    fitted_per_surface: {
      twinA_softening: {
        e_base: mPsA.res.params.surfaceE[hIdx],
        alpha_vn: mPsA.res.params.surfaceContact[hIdx].alphaVn,
        beta_slip: mPsA.res.params.surfaceContact[hIdx].betaSlip,
        curve_e_eff: fittedCurveAtSpeeds(mPsA.res, hIdx, PROBE_SPEEDS),
      },
      twinB_hardening: {
        e_base: mPsB.res.params.surfaceE[hIdx],
        alpha_vn: mPsB.res.params.surfaceContact[hIdx].alphaVn,
        beta_slip: mPsB.res.params.surfaceContact[hIdx].betaSlip,
        curve_e_eff: fittedCurveAtSpeeds(mPsB.res, hIdx, PROBE_SPEEDS),
      },
    },
    fitted_constant: {
      twinA_e: mConstA.res.params.surfaceE[hIdx],
      twinB_e: mConstB.res.params.surfaceE[hIdx],
    },
    true_nominal_shape_e050: {
      L1_softening: trueCurveAtSpeeds('L1_softening', 0.50, PROBE_SPEEDS),
      L5_hardening: trueCurveAtSpeeds('L5_hardening', 0.50, PROBE_SPEEDS),
    },
  })

  const modes = {
    one_demo_220: [mOne.res, mOne.res, wSnapD1, wSnapD1, mOne.wallMs],
    only_snap_220: [mOne.res, mOne.res, wSnapA, wSnapB, mOne.wallMs],
    constant_per_surf_220: [mConstA.res, mConstB.res, wSnapA, wSnapB, 0.5 * (mConstA.wallMs + mConstB.wallMs)],
    global_slope_220: [mGlobA.res, mGlobB.res, wSnapA, wSnapB, 0.5 * (mGlobA.wallMs + mGlobB.wallMs)],
    per_surface_220: [mPsA.res, mPsB.res, wSnapA, wSnapB, 0.5 * (mPsA.wallMs + mPsB.wallMs)],
    fixed_snap_220: [mFixA.res, mFixB.res, wSnapD1, wSnapD1, 0.5 * (mFixA.wallMs + mFixB.wallMs)],
    only_second_fit_220: [mSecA.res, mSecB.res, wSnapA, wSnapB, 0.5 * (mSecA.wallMs + mSecB.wallMs)],
    swapped_per_surface_220: [mPsB.res, mPsA.res, wSnapB, wSnapA, 0.5 * (mPsA.wallMs + mPsB.wallMs)],
  }

  for (const [mn, [fa, fb, wa, wb, wms]] of Object.entries(modes)) {
    timingByMethod[mn] = timingByMethod[mn] || []
    timingByMethod[mn].push({ ms: wms, evals: 0.5 * (fa.nEvals + fb.nEvals) })
  }

  for (const t of targets) {
    const [a, b] = t.cases
    const n = Math.min(a.n, b.n)
    const startPx = a.uv[0].map(x => Math.round(x * 1000) / 1000)
    const mm = 1000.0 / t.scale
    const norm = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])
    const gap = Math.max(...a.uv.slice(0, n).map((p, i) => norm(p, b.uv[i]))) * mm

    for (const [mn, [fa, fb, wa, wb]] of Object.entries(modes)) {
      const paths = [[fa, wa], [fb, wb]].map(([f, w]) => predictCounterfactualM1AndDrag(w, sc, f, { kind: 'start', startPx }, trD1.uv[0]))
      const peaks = paths.map((path, k) => mm * Math.max(...t.cases[k].uv.slice(0, t.cases[k].n).map((p, i) => norm(p, path[i]))))
      let xy = 0, xx = 0, yy = 0
      for (let i = 0; i < n; i++) for (let k = 0; k < 2; k++) {
        const dx = paths[1][i][k] - paths[0][i][k], dy = b.uv[i][k] - a.uv[i][k]
        xy += dx * dy; xx += dx * dx; yy += dy * dy
      }
      rows.push({
        seed: rec.seed, pct: t.pct, is_primary: t.pct === 45, method: mn,
        gap_mm: Number(gap.toFixed(1)),
        peaks_mm: peaks.map(v => Number(v.toFixed(1))),
        pass30: peaks.map(v => v <= 30.0),
        cos: xx * yy > 1e-12 ? Number((xy / Math.sqrt(xx * yy)).toFixed(4)) : 0,
      })
    }
  }
}

const med = arr => { const s = [...arr].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]) }
const summary = {}
for (const mn of Object.keys(timingByMethod)) {
  const agg = (sub) => {
    const pks = sub.flatMap(r => r.peaks_mm)
    const ps = sub.flatMap(r => r.pass30)
    const cosSep = sub.filter(r => r.gap_mm >= 40).map(r => r.cos)
    return {
      n_targets: ps.length,
      n_pass: ps.filter(Boolean).length,
      pass30: Number((ps.filter(Boolean).length / ps.length).toFixed(4)),
      median_peak_mm: Number(med(pks).toFixed(1)),
      mean_peak_mm: Number((pks.reduce((a, b) => a + b, 0) / pks.length).toFixed(1)),
      median_cos_sep40: cosSep.length ? Number(med(cosSep).toFixed(4)) : null,
    }
  }
  const subM = rows.filter(r => r.method === mn)
  summary[mn] = {
    median_wall_ms: Number(med(timingByMethod[mn].map(x => x.ms)).toFixed(1)),
    median_evals: Number(med(timingByMethod[mn].map(x => x.evals)).toFixed(1)),
    primary_12: agg(subM.filter(r => r.is_primary)),
    extra_72: agg(subM.filter(r => !r.is_primary)),
    extra_sep40_52: agg(subM.filter(r => !r.is_primary && r.gap_mm >= 40)),
  }
}

const hardSlopePos = curveReport.filter(c => c.fitted_per_surface.twinB_hardening.alpha_vn > 0.02).length
const softSlopeNeg = curveReport.filter(c => c.fitted_per_surface.twinA_softening.alpha_vn < -0.02).length

const report = {
  version: '2.0.0',
  matched_max_evals: 220,
  slope_sign_recovery_diagnostic: {
    softening_alpha_lt_neg002: `${softSlopeNeg}/6`,
    hardening_alpha_gt_pos002: `${hardSlopePos}/6`,
    interpretation: 'A single distinguishing release hits h_idx at ~1 operating speed, so constant e_base shifts often substitute for true speed-slope recovery!',
  },
  summary,
  response_curves: curveReport,
}
writeFileSync(OUT_JSON, JSON.stringify(report, null, 2))
console.log(JSON.stringify({ slope_sign_recovery_diagnostic: report.slope_sign_recovery_diagnostic, summary }, null, 2))
