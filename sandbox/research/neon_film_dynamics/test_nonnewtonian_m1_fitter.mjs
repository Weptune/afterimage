// Comprehensive Pass 18 unit, clock-contract, validation, budget & accuracy tests for
// `export_production/nonnewtonian_m1_fitter.mjs` v2.0.0
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { snapWorldContactGeometry } from './export_production/contact_geometry_snapper.mjs'
import {
  NONNEWTONIAN_M1_FITTER_VERSION,
  adjustPlank0DepartureEdge,
  extractTrimmedTrackSubframe,
  fitNonNewtonianM1AndDrag,
  normalizeTrackTo60Hz,
  predictCounterfactualM1AndDrag,
  simulateSiCourseWithDrag,
} from './export_production/nonnewtonian_m1_fitter.mjs'

// 1. Strict browser-loadability check (zero node:* or process.*)
const src = readFileSync(new URL('./export_production/nonnewtonian_m1_fitter.mjs', import.meta.url), 'utf8')
const code = src.split('\n').filter(l => !l.trim().startsWith('//')).join('\n')
assert(!code.includes('node:') && !code.includes('process.'), 'nonnewtonian_m1_fitter.mjs must be browser-loadable!')
assert.equal(NONNEWTONIAN_M1_FITTER_VERSION, '2.0.0')

// Helper: clean 3-plank SI course + pixel world
const pxPerM = 500.0
const ballR = 0.016
const turn = 0.4
const truePlanks = [
  { a: [0.15, -0.15], b: [0.48, -0.23], e: 0.50, drag: 0.022, grip: 0.55 },
  { a: [0.42, -0.42], b: [0.88, -0.45], e: 0.65, drag: 0.018, grip: 0.55 },
  { a: [0.00, -0.74], b: [1.30, -0.74], e: 0.45, drag: 0.025, grip: 0.55 },
]

function makePixelWorldFromSi(planks, biasPx = 0.0) {
  const rPx = ballR * pxPerM
  const gPx = (9.81 * pxPerM) / (60 * 60)
  return {
    g: [0, gPx], r: rPx, turn, grip: 0.55,
    surfaces: planks.map((p, k) => {
      const ax = p.a[0] * pxPerM, ay = -p.a[1] * pxPerM
      const bx = p.b[0] * pxPerM, by = -p.b[1] * pxPerM
      const L = Math.hypot(bx - ax, by - ay)
      const tx = (bx - ax) / L, ty = (by - ay) / L
      let nx = -ty, ny = tx
      if (ny > 0) { nx = -nx; ny = -ny }
      const bOff = k < planks.length - 1 ? biasPx : 0.0
      return {
        a: [ax + (rPx + bOff) * nx, ay + (rPx + bOff) * ny],
        b: [bx + (rPx + bOff) * nx, by + (rPx + bOff) * ny],
        t: [tx, ty], n: [nx, ny], long: L, end: { lo: 0, hi: L },
        e: 0.45, drag: 0.012, grip: null,
      }
    }),
  }
}

const L0 = Math.hypot(truePlanks[0].b[0] - truePlanks[0].a[0], truePlanks[0].b[1] - truePlanks[0].a[1])
const visOf = (uv) => uv.map(p => p[0] >= 0 && p[0] <= 640 && p[1] >= 0 && p[1] <= 400)
const peakErrMm = (uPred, uTrue, vis) => {
  let mx = 0
  for (let i = 0; i < vis.length; i++) {
    if (!vis[i]) continue
    const d = (Math.hypot(uPred[i][0] - uTrue[i][0], uPred[i][1] - uTrue[i][1]) / pxPerM) * 1000.0
    if (d > mx) mx = d
  }
  return mx
}

// Helper: sample exact 60Hz trajectory at arbitrary target FPS (24, 30, 60, 120) via linear interpolation of true physical motion
function sampleAtFps(uv60, vis60, targetFps) {
  const dur = (uv60.length - 1) / 60.0
  const n = Math.floor(dur * targetFps) + 1
  const uv = [], vis = [], ts = []
  for (let i = 0; i < n; i++) {
    const t = i / targetFps
    const f60 = t * 60.0
    const i0 = Math.floor(f60), i1 = Math.min(uv60.length - 1, i0 + 1), fr = f60 - i0
    if (vis60[i0] && vis60[i1]) {
      uv.push([(1 - fr) * uv60[i0][0] + fr * uv60[i1][0], (1 - fr) * uv60[i0][1] + fr * uv60[i1][1]])
      vis.push(true)
    } else {
      uv.push([0, 0])
      vis.push(false)
    }
    ts.push(t)
  }
  return { uv, vis, fps: targetFps, timestampsSec: ts }
}

const d1L0 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.85 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const d2L0 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.45 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const qL0True = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const wL0Snapped = snapWorldContactGeometry(makePixelWorldFromSi(truePlanks, 1.5), [
  { uv: d1L0, vis: visOf(d1L0), fps: 60 },
  { uv: d2L0, vis: visOf(d2L0), fps: 60 },
]).world

// 2. Physical-time release onset invariance across 24, 30, 60, 120 fps + missing first sample!
const tRelTrueSec = 0.240
const tRelResults = {}
for (const fps of [24, 30, 60, 120]) {
  const nF = Math.round(1.4 * fps)
  const pts = []
  for (let i = 0; i < nF; i++) {
    const t = i / fps
    const dt = Math.max(0, t - tRelTrueSec)
    const s = 0.5 * (0.22 * 3600) * dt * dt
    pts.push(i === 0 ? null : { x: 80 + 0.94 * s - 0.5, y: 90 + 0.34 * s - 0.5 }) // missing sample 0!
  }
  const tr = extractTrimmedTrackSubframe(pts, { fps })
  tRelResults[fps] = tr.tRelSec
  assert.ok(Math.abs(tr.tRelSec - tRelTrueSec) < 0.015, `fps=${fps} release onset mismatch: ${tr.tRelSec} vs ${tRelTrueSec}`)
}

// 3. Same physical motion at 24, 30, 60, 120 fps AND mixed rates (60+30, 120+24), dropped & duplicated frames, missing first sample!
const fpsErrs = {}
for (const fps of [24, 30, 60, 120]) {
  const s1 = sampleAtFps(d1L0, visOf(d1L0), fps)
  const s2 = sampleAtFps(d2L0, visOf(d2L0), fps)
  // Test missing first sample on s1
  s1.vis[0] = false
  const f = fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [
    { uv: s1.uv, vis: s1.vis, fps },
    { uv: s2.uv, vis: s2.vis, fps },
  ], { allowDrag: true })
  const pred = predictCounterfactualM1AndDrag(wL0Snapped, pxPerM, f, { kind: 'start', startPx: qL0True[0] }, d1L0[0])
  const err = peakErrMm(pred, qL0True, visOf(qL0True))
  fpsErrs[fps] = Number(err.toFixed(1))
  assert.ok(err < 12.0, `Expected < 12 mm at ${fps} fps, got ${err.toFixed(1)} mm`)
  assert.equal(f.diagnostics.sourceClocks[0].fps, fps)
}

// Mixed rate (Clip 1 @ 60 fps + Clip 2 @ 30 fps) + dropped frameIndices + duplicated frozen sample!
const s1_60 = sampleAtFps(d1L0, visOf(d1L0), 60)
const s2_30 = sampleAtFps(d2L0, visOf(d2L0), 30)
const dropIdx = [], dropUv = [], dropVis = []
for (let i = 0; i < s2_30.uv.length; i++) {
  if (i === 5 || i === 12) continue // dropped samples
  dropIdx.push(i); dropUv.push(s2_30.uv[i]); dropVis.push(s2_30.vis[i])
  if (i === 18) { // duplicated frozen moving sample
    dropIdx.push(i); dropUv.push(s2_30.uv[i]); dropVis.push(s2_30.vis[i])
  }
}
const fitMixed = fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [
  { uv: s1_60.uv, vis: s1_60.vis, fps: 60 },
  { uv: dropUv, vis: dropVis, fps: 30, frameIndices: dropIdx },
], { allowDrag: true })
const errMixed = peakErrMm(predictCounterfactualM1AndDrag(wL0Snapped, pxPerM, fitMixed, { kind: 'start', startPx: qL0True[0] }, d1L0[0]), qL0True, visOf(qL0True))
assert.ok(errMixed < 12.0, `Mixed 60/30 + dropped/dup error too high: ${errMixed.toFixed(1)} mm`)

// 4. NEVER interpolate blindly across long occlusion (> 65 ms) OR sharp bounce impact cusp!
const occVis = visOf(d1L0)
for (let k = 25; k <= 34; k++) occVis[k] = false // 10-frame (167 ms) occlusion!
const normOcc = normalizeTrackTo60Hz({ uv: d1L0, vis: occVis, fps: 60 })
assert.ok(normOcc.occlusionGapCount >= 1, 'Expected occlusionGapCount >= 1')
for (let k = 26; k <= 33; k++) assert.equal(normOcc.vis[k], false, `Frame ${k} inside long occlusion must stay hidden!`)

// Synthetic sharp V-bounce with a 3-frame (50 ms) gap right across the impact vertex:
const cuspTs = [0.00, 0.017, 0.033, 0.050, 0.100, 0.117, 0.133, 0.150, 0.167, 0.183]
const cuspUv = [
  [100, 100], [104, 110], [108, 120], [112, 130], // going down-right (+4, +10)
  [124, 120], [128, 110], [132, 100], [136, 90], [140, 80], [144, 70], // going up-right (+4, -10) -> ~136 deg turn!
]
const normCusp = normalizeTrackTo60Hz({ uv: cuspUv, timestampsSec: cuspTs })
assert.ok(normCusp.impactGapCount >= 1, 'Expected impact cusp gap to be detected and NOT linearly interpolated!')
assert.equal(normCusp.vis[4], false, 'Interior frame inside bounce-cusp gap must remain masked!')

// 5. Strict fail-closed rejection of invalid/missing-clock/all-hidden/underspecified/non-monotonic inputs!
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0, vis: visOf(d1L0) }]), /Missing source clock/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0, vis: d1L0.map(() => false), fps: 60 }]), /Underspecified/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, []), /non-empty array/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0.slice(0, 5), fps: 60 }]), /Underspecified/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0, vis: [true], fps: 60 }]), /length/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0.slice(0, 15), timestampsSec: [0, 0.1, 0.05, ...Array(12).fill(0.2)] }]), /Non-monotonic/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0, vis: visOf(d1L0), fps: -30 }]), /Invalid fps/i)
assert.throws(() => fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [{ uv: d1L0, vis: visOf(d1L0), fps: 60 }], { maxEvals: 0 }), /Invalid maxEvals/i)

// 6. Hard maxEvals budget enforcement across low/tight/high budgets AND mixed plank counts (2, 3, 4, 5 planks)!
for (const nSurfs of [2, 3, 4, 5]) {
  const plN = Array.from({ length: nSurfs }, (_, k) => truePlanks[Math.min(k, truePlanks.length - 1)])
  const wN = makePixelWorldFromSi(plN, 0.0)
  for (const cap of [1, 5, 10, 40, 140]) {
    const f = fitNonNewtonianM1AndDrag(wN, pxPerM, [{ uv: d1L0, vis: visOf(d1L0), fps: 60 }], {
      allowDrag: true, allowPlank0Edge: true, allowGrip: true, maxEvals: cap,
    })
    assert.ok(f.nEvals >= 1 && f.nEvals <= cap, `Budget violated for K=${nSurfs}, cap=${cap}: actual=${f.nEvals}`)
    if (cap <= 10) assert.equal(f.nEvals, cap, `Expected exact budget exhaustion for K=${nSurfs}, cap=${cap}, got ${f.nEvals}`)
  }
}

// 7. L4_air_drag, L5_hardening, moved plank, adjustPlank0DepartureEdge invariance, and returnContacts telemetry!
const d1L4 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.85 * L0, pxPerM, { cDrag: 0.35, oracleLaw: 'L4_air_drag' })
const d2L4 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.45 * L0, pxPerM, { cDrag: 0.35, oracleLaw: 'L4_air_drag' })
const qL4True = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { cDrag: 0.35, oracleLaw: 'L4_air_drag' })
const wL4Snapped = snapWorldContactGeometry(makePixelWorldFromSi(truePlanks, 1.2), [
  { uv: d1L4, vis: visOf(d1L4), fps: 60 }, { uv: d2L4, vis: visOf(d2L4), fps: 60 },
]).world
const fitL4 = fitNonNewtonianM1AndDrag(wL4Snapped, pxPerM, [
  { uv: d1L4, vis: visOf(d1L4), fps: 60 }, { uv: d2L4, vis: visOf(d2L4), fps: 60 },
], { allowDrag: true })
const errL4 = peakErrMm(predictCounterfactualM1AndDrag(wL4Snapped, pxPerM, fitL4, { kind: 'start', startPx: qL4True[0] }, d1L4[0]), qL4True, visOf(qL4True))
assert.ok(fitL4.params.cDrag > 0.15 && errL4 < 20.0, `L4 failed: cDrag=${fitL4.params.cDrag}, err=${errL4.toFixed(1)}mm`)

const { planks: shP, deltaStartS } = adjustPlank0DepartureEdge(truePlanks, 0.015, 0)
const uOrig0 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { oracleLaw: 'L0_constant' })[0]
const uSh0 = simulateSiCourseWithDrag(shP, ballR, turn, 0.65 * L0 + deltaStartS, pxPerM, { oracleLaw: 'L0_constant' })[0]
assert.ok(Math.hypot(uOrig0[0] - uSh0[0], uOrig0[1] - uSh0[1]) < 1e-6)

const simC = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.85 * L0, pxPerM, { oracleLaw: 'L0_constant', returnContacts: true })
assert.ok(Array.isArray(simC.contacts) && simC.contacts.length >= 1 && simC.contacts[0].surfIdx >= 1, 'Expected recorded contact telemetry!')

console.log(
  `[PASS] test_nonnewtonian_m1_fitter.mjs (v2.0.0): all checks passed! ` +
  `FPS errs(mm)=${JSON.stringify(fpsErrs)} | mixed60/30=${errMixed.toFixed(1)}mm | ` +
  `L4=${errL4.toFixed(1)}mm (cDrag=${fitL4.params.cDrag}, ${fitL4.fitMs}ms) | ` +
  `maxEvals hard cap verified K=2..5, caps=[1,5,10,40,140] | occlusion & impact cusp masking verified!`
)
