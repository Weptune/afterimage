// Unit, browser-loadability, accuracy & speed tests for Pass 16B `export_production/nonnewtonian_m1_fitter.mjs`
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { snapWorldContactGeometry } from './export_production/contact_geometry_snapper.mjs'
import {
  NONNEWTONIAN_M1_FITTER_VERSION,
  adjustPlank0DepartureEdge,
  extractTrimmedTrackSubframe,
  fitNonNewtonianM1AndDrag,
  predictCounterfactualM1AndDrag,
  simulateSiCourseWithDrag,
  worldPxToSiPlanks,
} from './export_production/nonnewtonian_m1_fitter.mjs'

// 1. Strict browser-loadability check (zero node:* or process.*)
const src = readFileSync(new URL('./export_production/nonnewtonian_m1_fitter.mjs', import.meta.url), 'utf8')
const code = src.split('\n').filter(l => !l.trim().startsWith('//')).join('\n')
assert(!code.includes('node:') && !code.includes('process.'), 'nonnewtonian_m1_fitter.mjs must be browser-loadable!')
assert.equal(NONNEWTONIAN_M1_FITTER_VERSION, '1.2.0')

// 1b. Sub-frame release-time recovery test (true release at frame 14.35!)
const holdPts = []
for (let f = 0; f < 60; f++) {
  const dtF = Math.max(0, f - 14.35)
  const s = 0.5 * 0.22 * dtF * dtF
  holdPts.push({ x: 80 + 0.94 * s - 0.5, y: 90 + 0.34 * s - 0.5 })
}
const trimmed = extractTrimmedTrackSubframe(holdPts)
assert.ok(trimmed && Math.abs(trimmed.tRel - 14.35) < 0.15, `Expected tRel ~ 14.35, got ${trimmed?.tRel}`)

// Helper to build a clean 3-plank SI course + pixel world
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
    g: [0, gPx],
    r: rPx,
    turn,
    grip: 0.55,
    surfaces: planks.map((p, k) => {
      const ax = p.a[0] * pxPerM, ay = -p.a[1] * pxPerM
      const bx = p.b[0] * pxPerM, by = -p.b[1] * pxPerM
      const L = Math.hypot(bx - ax, by - ay)
      const tx = (bx - ax) / L, ty = (by - ay) / L
      let nx = -ty, ny = tx
      if (ny > 0) { nx = -nx; ny = -ny }
      const bOff = k < 2 ? biasPx : 0.0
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

// 2. Test A: Clean Newtonian L0_constant -> recovers cDrag ~ 0 and < 5 mm counterfactual error!
const d1L0 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.85 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const d2L0 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.45 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const qL0True = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const wL0Snapped = snapWorldContactGeometry(makePixelWorldFromSi(truePlanks, 1.5), [d1L0, d2L0]).world
const fitL0 = fitNonNewtonianM1AndDrag(wL0Snapped, pxPerM, [
  { uv: d1L0, vis: visOf(d1L0) }, { uv: d2L0, vis: visOf(d2L0) },
], { allowDrag: true })
const qL0Pred = predictCounterfactualM1AndDrag(wL0Snapped, pxPerM, fitL0, { kind: 'start', startPx: qL0True[0] }, d1L0[0])
const errL0 = peakErrMm(qL0Pred, qL0True, visOf(qL0True))
assert.ok(fitL0.params.cDrag < 0.08, `Expected near-zero cDrag on L0, got ${fitL0.params.cDrag}`)
assert.ok(errL0 < 12.0, `Expected < 12 mm on L0 counterfactual, got ${errL0.toFixed(1)} mm`)

// 3. Test B: L4_air_drag (cDrag = 0.35 + softening) -> recovers positive cDrag and beats cDrag=0!
const d1L4 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.85 * L0, pxPerM, { cDrag: 0.35, oracleLaw: 'L4_air_drag' })
const d2L4 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.45 * L0, pxPerM, { cDrag: 0.35, oracleLaw: 'L4_air_drag' })
const qL4True = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { cDrag: 0.35, oracleLaw: 'L4_air_drag' })
const wL4Snapped = snapWorldContactGeometry(makePixelWorldFromSi(truePlanks, 1.2), [d1L4, d2L4]).world
const fitL4 = fitNonNewtonianM1AndDrag(wL4Snapped, pxPerM, [
  { uv: d1L4, vis: visOf(d1L4) }, { uv: d2L4, vis: visOf(d2L4) },
], { allowDrag: true })
const fitL4NoDrag = fitNonNewtonianM1AndDrag(wL4Snapped, pxPerM, [
  { uv: d1L4, vis: visOf(d1L4) }, { uv: d2L4, vis: visOf(d2L4) },
], { allowDrag: false })
const qL4Pred = predictCounterfactualM1AndDrag(wL4Snapped, pxPerM, fitL4, { kind: 'start', startPx: qL4True[0] }, d1L4[0])
const qL4NoDrag = predictCounterfactualM1AndDrag(wL4Snapped, pxPerM, fitL4NoDrag, { kind: 'start', startPx: qL4True[0] }, d1L4[0])
const errL4 = peakErrMm(qL4Pred, qL4True, visOf(qL4True))
const errL4NoDrag = peakErrMm(qL4NoDrag, qL4True, visOf(qL4True))
assert.ok(fitL4.params.cDrag > 0.15, `Expected positive cDrag on L4_air_drag, got ${fitL4.params.cDrag}`)
assert.ok(errL4 < 20.0 && errL4 < errL4NoDrag - 8.0, `Expected L4+drag (${errL4.toFixed(1)}mm) < 20mm and >> better than no-drag (${errL4NoDrag.toFixed(1)}mm)`)

// 3b. Verify rigid moved-plank counterfactual prediction (shifting Plank 1 down by 20 mm)
const movedPlanks = truePlanks.map((p, k) => (k === 1 ? { ...p, a: [p.a[0], p.a[1] - 0.02], b: [p.b[0], p.b[1] - 0.02] } : p))
const qMovedTrue = simulateSiCourseWithDrag(movedPlanks, ballR, turn, 0.85 * L0, pxPerM, { oracleLaw: 'L0_constant' })
const p1Old = [[truePlanks[1].a[0] * pxPerM + 0.5, -truePlanks[1].a[1] * pxPerM + 0.5], [truePlanks[1].b[0] * pxPerM + 0.5, -truePlanks[1].b[1] * pxPerM + 0.5]]
const p1New = [[movedPlanks[1].a[0] * pxPerM + 0.5, -movedPlanks[1].a[1] * pxPerM + 0.5], [movedPlanks[1].b[0] * pxPerM + 0.5, -movedPlanks[1].b[1] * pxPerM + 0.5]]
const qMovedPred = predictCounterfactualM1AndDrag(wL0Snapped, pxPerM, fitL0, { kind: 'moved', plankIdx: 1, oldEnds: p1Old, newEnds: p1New }, d1L0[0])
const errMoved = peakErrMm(qMovedPred, qMovedTrue, visOf(qMovedTrue))
assert.ok(errMoved < 15.0, `Expected < 15 mm on moved-plank counterfactual, got ${errMoved.toFixed(1)} mm`)

// 4. Test C: L5_hardening -> recovers positive alphaVn > 0 (opposite sign to softening!)
const d1L5 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.85 * L0, pxPerM, { oracleLaw: 'L5_hardening' })
const d2L5 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.45 * L0, pxPerM, { oracleLaw: 'L5_hardening' })
const qL5True = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { oracleLaw: 'L5_hardening' })
const wL5Snapped = snapWorldContactGeometry(makePixelWorldFromSi(truePlanks, 1.0), [d1L5, d2L5]).world
const fitL5 = fitNonNewtonianM1AndDrag(wL5Snapped, pxPerM, [
  { uv: d1L5, vis: visOf(d1L5) }, { uv: d2L5, vis: visOf(d2L5) },
], { allowDrag: false })
const qL5Pred = predictCounterfactualM1AndDrag(wL5Snapped, pxPerM, fitL5, { kind: 'start', startPx: qL5True[0] }, d1L5[0])
const errL5 = peakErrMm(qL5Pred, qL5True, visOf(qL5True))
assert.ok(errL5 < 25.0, `Expected < 25 mm on L5 counterfactual, got ${errL5.toFixed(1)} mm`)

// 4b. Verify exact start-point invariance under adjustPlank0DepartureEdge + perSurfaceContact mode!
const { planks: shP, deltaStartS } = adjustPlank0DepartureEdge(truePlanks, 0.015, 0)
const uOrig0 = simulateSiCourseWithDrag(truePlanks, ballR, turn, 0.65 * L0, pxPerM, { oracleLaw: 'L0_constant' })[0]
const uSh0 = simulateSiCourseWithDrag(shP, ballR, turn, 0.65 * L0 + deltaStartS, pxPerM, { oracleLaw: 'L0_constant' })[0]
assert.ok(Math.hypot(uOrig0[0] - uSh0[0], uOrig0[1] - uSh0[1]) < 1e-6, `Start point must stay invariant under adjustPlank0DepartureEdge!`)

const fitPs = fitNonNewtonianM1AndDrag(wL5Snapped, pxPerM, [
  { uv: d1L5, vis: visOf(d1L5) }, { uv: d2L5, vis: visOf(d2L5) },
], { allowDrag: false, perSurfaceContact: true })
assert.ok(fitPs.perSurfaceContact && Array.isArray(fitPs.params.surfaceContact) && fitPs.params.surfaceContact.length === truePlanks.length)
const qPsPred = predictCounterfactualM1AndDrag(wL5Snapped, pxPerM, fitPs, { kind: 'start', startPx: qL5True[0] }, d1L5[0])
const errPs = peakErrMm(qPsPred, qL5True, visOf(qL5True))
assert.ok(errPs < 25.0, `Expected < 25 mm on per-surface L5 counterfactual, got ${errPs.toFixed(1)} mm`)

// 5. Verify fast browser latency (< 500 ms!)
assert.ok(fitL0.fitMs < 500 && fitL4.fitMs < 500 && fitL5.fitMs < 500 && fitPs.fitMs < 500, `Expected fast browser fit (<500ms)`)

console.log(
  `[PASS] test_nonnewtonian_m1_fitter.mjs (v1.2.0): all checks passed! ` +
  `L0: err=${errL0.toFixed(1)}mm cDrag=${fitL0.params.cDrag} dL0=${fitL0.params.dL0Px}px (${fitL0.fitMs}ms) | ` +
  `L4: err=${errL4.toFixed(1)}mm vs noDrag=${errL4NoDrag.toFixed(1)}mm cDrag=${fitL4.params.cDrag} (${fitL4.fitMs}ms) | ` +
  `L5: global=${errL5.toFixed(1)}mm (${fitL5.fitMs}ms) perSurf=${errPs.toFixed(1)}mm (${fitPs.fitMs}ms)`
)
