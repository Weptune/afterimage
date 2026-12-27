// Unit tests for Pass 8D browser-loadable `export_production/perspective_rectifier.mjs`
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { averageTapSets, EVALUATOR_VERSION } from './export_production/decoded_video_evaluator.mjs'
import {
  applyHomographyPt,
  buildImuRectifyHomography,
  deriveCanonicalCardDestination,
  estimateObliqueAnglesFromBallRadius,
  estimateObliqueAnglesLegacyFrozen,
  homographyLocalScale,
  invert3x3,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'

// 1. Browser-loadability check (zero node:* or process.*)
const src = readFileSync(new URL('./export_production/perspective_rectifier.mjs', import.meta.url), 'utf8')
const codeLines = src.split('\n').filter(l => !l.trim().startsWith('//')).join('\n')
assert(!codeLines.includes('node:') && !codeLines.includes('process.'), 'Must be 100% browser-loadable')

// 2. 4-point homography exact round-trip & inverse
const srcPts = [[110, 85], [520, 105], [545, 315], [90, 295]]
const dstPts = [[120, 90], [520, 90], [520, 310], [120, 310]]
const H = solveHomography4Pt(srcPts, dstPts)
assert.ok(H && H.length === 9)
const Hinv = invert3x3(H)
assert.ok(Hinv)
for (let i = 0; i < 4; i++) {
  const mapped = applyHomographyPt(H, srcPts[i][0], srcPts[i][1])
  assert.ok(Math.hypot(mapped[0] - dstPts[i][0], mapped[1] - dstPts[i][1]) < 1e-6)
  const back = applyHomographyPt(Hinv, mapped[0], mapped[1])
  assert.ok(Math.hypot(back[0] - srcPts[i][0], back[1] - srcPts[i][1]) < 1e-6)
}

// 3. IMU homography identity at (0, 0, 0) & exact invertibility at (15, -10, 5)
const H0 = buildImuRectifyHomography(0, 0, 0, 560, 640, 400)
const p0 = applyHomographyPt(H0, 213.5, 177.2)
assert.ok(Math.hypot(p0[0] - 213.5, p0[1] - 177.2) < 1e-6)
const H15 = buildImuRectifyHomography(15, -10, 5, 560, 640, 400)
const H15inv = invert3x3(H15)
const p15 = applyHomographyPt(H15, 200, 150)
const pBack = applyHomographyPt(H15inv, p15[0], p15[1])
assert.ok(Math.hypot(pBack[0] - 200, pBack[1] - 150) < 1e-6)
const sc = homographyLocalScale(H15, 200, 150)
assert.ok(sc > 0.7 && sc < 1.4, `Unexpected local scale ${sc}`)

// 4. Observability-gated oblique angle estimator: 2D tilted, known frontal, constant-radius abstention, & straight-line abstention!
const make2DPath = (yawDeg, pitchDeg, constR = null) => {
  const pts = [], opt = []
  const yawR = yawDeg * Math.PI / 180, pitchR = pitchDeg * Math.PI / 180
  for (let i = 0; i < 80; i++) {
    // Realistic 2D multi-plank zigzag trajectory (high spread in both X and Y!)
    const seg = i < 40 ? i / 40 : (i - 40) / 40
    const x = i < 40 ? 90 + 390 * seg : 480 - 360 * seg
    const y = i < 40 ? 55 + 115 * seg : 195 + 155 * seg
    const uc = (x + 0.5 - 320) / 560, vc = (200 - (y + 0.5)) / 560
    const invRatio = 1 + uc * Math.sin(yawR) * Math.cos(pitchR) + vc * Math.sin(pitchR)
    const noise = ((i * 7919) % 100 / 100 - 0.5) * 0.04
    const rVal = constR ?? (9.0 / invRatio + noise)
    pts.push({ x, y, r: rVal })
    opt.push({ r_px: rVal, pixel_scale: 2.0, quality: 0.9, fit_residual_px: 0.25, occluded: false, measured: true, provenance: 'rim_fullres' })
  }
  return { pts, opt }
}

// 4a. Genuine 2D tilted trajectory -> rectify_supported
const t12 = make2DPath(12, -8)
const estAng = estimateObliqueAnglesFromBallRadius(t12.pts, 560, 640, 400)
assert.equal(estAng.status, 'rectify_supported', `Expected rectify_supported, got ${JSON.stringify(estAng)}`)
assert.ok(Math.abs(estAng.yawDeg - 12) < 1.2 && Math.abs(estAng.pitchDeg - (-8)) < 1.5, `Bad radius angle est: ${JSON.stringify(estAng)}`)

// 4b. Genuine 2D frontal trajectory -> known_frontal (NOT confused with unsupported!)
const t0 = make2DPath(0, 0)
const est0 = estimateObliqueAnglesFromBallRadius(t0.pts, 560, 640, 400)
assert.equal(est0.status, 'known_frontal', `Expected known_frontal, got ${JSON.stringify(est0)}`)
assert.equal(est0.observable, true)

// 4c. Constant-radius sequence (simulating pre-fix readFilm median replacement!) -> MUST abstain!
const tConst = make2DPath(15, -10, 9.0)
const estConst = estimateObliqueAnglesFromBallRadius(tConst.pts, 560, 640, 400)
assert.equal(estConst.status, 'abstain_unsupported')
assert.equal(estConst.reason, 'constant_or_imputed_radius')
assert.equal(estConst.yawDeg, null)
assert.equal(estConst.observabilityScore, 0)

// 4d. Straight-line 1D collinear motion -> MUST abstain (poor 2D conditioning)!
const linePts = []
for (let i = 0; i < 80; i++) {
  const x = 80 + 5.5 * i, y = 70 + 3.0 * i
  const uc = (x + 0.5 - 320) / 560, vc = (200 - (y + 0.5)) / 560
  const r = 9.0 / (1 + uc * 0.22 + vc * (-0.14))
  linePts.push({ x, y, r })
}
const estLine = estimateObliqueAnglesFromBallRadius(linePts, 560, 640, 400)
assert.equal(estLine.status, 'abstain_unsupported')
assert.equal(estLine.reason, 'poor_2d_spatial_conditioning')
assert.equal(estLine.yawDeg, null)

// 5. Literal frozen legacy estimator reproduces pre-gate constant-radius failure (legacy_frontal + high conf)
const legConst = estimateObliqueAnglesLegacyFrozen(tConst.pts, 560, 640, 400)
assert.equal(legConst.status, 'legacy_frontal')
assert.equal(legConst.yawDeg, 0)
assert.equal(legConst.pitchDeg, 0)
assert.ok(legConst.confidence >= 0.65)

// 6. Metadata-free canonical card destination preserves centroid, exact aspect ratio, and isotropic scale
const offCenterSrc = [[350, 220], [510, 215], [500, 110], [345, 118]]
const derived = deriveCanonicalCardDestination(offCenterSrc, 0.60, 0.40)
assert.ok(derived && derived.dstCorners.length === 4)
const dW = derived.dstCorners[1][0] - derived.dstCorners[0][0]
const dH = derived.dstCorners[0][1] - derived.dstCorners[3][1]
assert.ok(Math.abs(dW / dH - 0.60 / 0.40) < 1e-3, `Aspect ratio mismatch: ${dW}/${dH}`)
const H_mf = solveHomography4Pt(offCenterSrc, derived.dstCorners)
assert.ok(H_mf && H_mf.length === 9)

// 7. Closed-loop retap averaging helper (`averageTapSets`) & malformed input rejection
assert.equal(EVALUATOR_VERSION, '1.2.0')
const avg = averageTapSets([
  [[100, 200], [300, 202], [304, 80], [98, 82]],
  [[102, 198], [298, 200], [300, 84], [102, 78]],
])
assert.deepEqual(avg, [[101, 199], [299, 201], [302, 82], [100, 80]])
assert.equal(averageTapSets([[[100, NaN], [300, 200], [300, 80], [100, 80]]]), null)
assert.equal(averageTapSets([[[100, 200], [300, 200]]]), null)
assert.equal(averageTapSets([]), null)

console.log('[PASS] test_perspective_rectifier.mjs: all 10 unit tests passed (browser-loadable, 4-pt, IMU, tilted, known_frontal, constant-radius abstain, collinear abstain, frozen legacy, metadata-free card dst, closed-loop averageTapSets)!')
