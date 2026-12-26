// Unit tests for Pass 8D browser-loadable `export_production/perspective_rectifier.mjs`
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  applyHomographyPt,
  buildImuRectifyHomography,
  estimateObliqueAnglesFromBallRadius,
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

// 4. Zero-sensor self-supervised ball-radius oblique angle estimator
const synPts = []
const yawTrue = 12 * Math.PI / 180, pitchTrue = -8 * Math.PI / 180
for (let i = 0; i < 80; i++) {
  const x = 100 + 5.5 * i
  const y = 70 + 3.0 * i + 25 * Math.sin(i / 8)
  const uc = (x + 0.5 - 320) / 560, vc = (200 - (y + 0.5)) / 560
  const invRatio = 1 + uc * Math.sin(yawTrue) * Math.cos(pitchTrue) + vc * Math.sin(pitchTrue)
  synPts.push({ x, y, r: 9.0 / invRatio })
}
const estAng = estimateObliqueAnglesFromBallRadius(synPts, 560, 640, 400)
assert.ok(Math.abs(estAng.yawDeg - 12) < 1.2 && Math.abs(estAng.pitchDeg - (-8)) < 1.5, `Bad radius angle est: ${JSON.stringify(estAng)}`)

console.log('[PASS] test_perspective_rectifier.mjs: all 4 unit tests passed (browser-loadable, 4-pt homography, IMU, zero-sensor radius estimator)!')
