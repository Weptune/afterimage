// Unit tests for Pass 10 browser-loadable `optical_radius_tracker.mjs` and `video_fft_stabilizer.mjs`
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { measureFrameOpticalRadius } from './export_production/optical_radius_tracker.mjs'
import { createFftAligner, shiftRgbaFrame } from './export_production/video_fft_stabilizer.mjs'

// 1. Browser-loadability checks (zero node:* or process.*)
for (const rel of ['./export_production/optical_radius_tracker.mjs', './export_production/video_fft_stabilizer.mjs']) {
  const src = readFileSync(new URL(rel, import.meta.url), 'utf8')
  const code = src.split('\n').filter(l => !l.trim().startsWith('//')).join('\n')
  assert(!code.includes('node:') && !code.includes('process.'), `${rel} must be 100% browser-loadable`)
}

// 2. Optical rim radius accuracy on clean vs motion-blurred vs border-occluded synthetic RGBA ball
const W = 256, H = 192
const makeEmpty = () => {
  const buf = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = 4 * (y * W + x)
      buf[i] = 200; buf[i + 1] = 200; buf[i + 2] = 205; buf[i + 3] = 255
    }
  }
  return buf
}
const drawBall = (empty, cx, cy, rNat, blurSteps = 1, vx = 0, vy = 0) => {
  const buf = new Uint8ClampedArray(empty)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let alphaSum = 0
      for (let s = 0; s < blurSteps; s++) {
        const frac = blurSteps > 1 ? (s / (blurSteps - 1) - 0.5) : 0
        const d = Math.hypot(x - (cx + frac * vx), y - (cy + frac * vy))
        const a = Math.max(0, Math.min(1, (rNat - d + 0.5)))
        alphaSum += a / blurSteps
      }
      if (alphaSum > 0) {
        const i = 4 * (y * W + x)
        buf[i]     = Math.round(empty[i]     * (1 - alphaSum) + 210 * alphaSum)
        buf[i + 1] = Math.round(empty[i + 1] * (1 - alphaSum) + 35  * alphaSum)
        buf[i + 2] = Math.round(empty[i + 2] * (1 - alphaSum) + 35  * alphaSum)
      }
    }
  }
  return buf
}

const empty = makeEmpty()
// 2a. Clean circle (true r_work = 8.4 px -> r_nat = 16.8 px at k=2)
const fClean = drawBall(empty, 120.3, 95.7, 16.8)
const mClean = measureFrameOpticalRadius(fClean, empty, W, H, { x: (120.3 + 0.5) / 2 - 0.5, y: (95.7 + 0.5) / 2 - 0.5, r: 9.0 }, { pixelScale: 2.0 })
assert.equal(mClean.measured, true, `Clean ball must be measured: ${JSON.stringify(mClean)}`)
assert.equal(mClean.provenance, 'rim_fullres')
assert.ok(Math.abs(mClean.r_px - 8.4) < 0.25, `Expected r_px ~ 8.4, got ${mClean.r_px}`)

// 2b. Fast motion-blurred ball (blur streak 14 px horizontally!) -> transverse spokes still recover ~8.4 px!
const fBlur = drawBall(empty, 120.3, 95.7, 16.8, 9, 14.0, 0.0)
const mBlur = measureFrameOpticalRadius(fBlur, empty, W, H, { x: (120.3 + 0.5) / 2 - 0.5, y: (95.7 + 0.5) / 2 - 0.5, r: 9.0 }, { pixelScale: 2.0, velocityWork: [7.0, 0.0] })
assert.equal(mBlur.measured, true)
assert.equal(mBlur.blur_filtered, true)
assert.ok(Math.abs(mBlur.r_px - 8.4) < 0.45, `Blur-filtered transverse radius should stay ~8.4, got ${mBlur.r_px}`)

// 2c. Border-occluded ball -> MUST abstain (`measured === false, occluded === true`)
const fEdge = drawBall(empty, 8.0, 95.0, 16.8)
const mEdge = measureFrameOpticalRadius(fEdge, empty, W, H, { x: 3.75, y: 47.25, r: 8.4 }, { pixelScale: 2.0 })
assert.equal(mEdge.measured, false)
assert.equal(mEdge.occluded, true)
assert.equal(mEdge.r_px, null)

// 3. Pure-JS 2D FFT Phase-Correlation Stabilizer subpixel recovery (with a moving ball distractor!)
const makeScene = (sx, sy, bx, by) => {
  const buf = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = 4 * (y * W + x)
      const u = x - sx, v = y - sy
      const p1 = Math.max(0, Math.min(1, 5 - Math.abs(v - (55 + 0.25 * u)))) * (u > 20 && u < 210 ? 1 : 0)
      const p2 = Math.max(0, Math.min(1, 5 - Math.abs(v - (135 - 0.22 * u)))) * (u > 35 && u < 225 ? 1 : 0)
      let c = 120 + 28 * Math.sin(u * 0.31) * Math.cos(v * 0.27) + 90 * p1 - 75 * p2
      if (Math.hypot(x - bx, y - by) < 8) c = 250 // moving ball distractor!
      c = Math.max(0, Math.min(255, Math.round(c)))
      buf[i] = buf[i + 1] = buf[i + 2] = c; buf[i + 3] = 255
    }
  }
  return buf
}
const refScene = makeScene(0, 0, 40, 40)
// Shift refScene right by +4.3 px and up by -2.7 px via bilinear camera transform, then draw ball at new spot!
const shiftedScene = shiftRgbaFrame(makeScene(0, 0, -99, -99), W, H, -4.3, 2.7)
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (Math.hypot(x - 195, y - 130) < 8) {
  const i = 4 * (y * W + x); shiftedScene[i] = shiftedScene[i+1] = shiftedScene[i+2] = 250
}
const aligner = createFftAligner(refScene, W, H, { maxShiftPx: 10 })
const est = aligner.estimateShift(shiftedScene)
assert.ok(Math.abs(est.dx - 4.3) < 0.4 && Math.abs(est.dy - (-2.7)) < 0.4, `JS 2D FFT shift error: ${JSON.stringify(est)}`)
const unshifted = shiftRgbaFrame(shiftedScene, W, H, est.dx, est.dy)
const resid = aligner.estimateShift(unshifted)
assert.ok(Math.hypot(resid.dx, resid.dy) < 0.35, `Residual shift after warp too large: ${JSON.stringify(resid)}`)

console.log(`[PASS] test_optical_and_fft.mjs: all checks passed (clean r=${mClean.r_px}, blur-filtered r=${mBlur.r_px}, border abstain, JS 2D FFT est=(${est.dx.toFixed(2)}, ${est.dy.toFixed(2)}) -> resid=${Math.hypot(resid.dx, resid.dy).toFixed(2)}px)!`)
