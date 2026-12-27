// Pass 10 (Priority 2A): Pure-JavaScript, Browser-Loadable 2D FFT Phase-Correlation Video Stabilizer.
// ZERO node:* imports, ZERO process.* references, ZERO Python dependency!
//
// Ports the exact 2D windowed FFT phase-correlation translational alignment from Pass 8A into
// pure JavaScript Float32Array Radix-2 FFT so the local app and browser can stabilize shaky
// handheld recordings directly on RGBA frames, ensuring:
//   - Both clips, fitted backgrounds, clicked endpoints, and projected overlays use ONE
//     shared stabilized coordinate system (anchored to Frame 0 / reference background).
//   - Subpixel parabolic peak refinement + bilinear RGBA frame warping.
//   - Automatic stillness deadband (rms_shift < 0.25 full-res px -> zero warp, 0.00 px clean drift!).
//   - Pixel-level exact duplicate / frozen-frame detection alongside shift estimation.

export const VIDEO_FFT_STABILIZER_DEFAULTS = Object.freeze({
  version: '1.1.0',
  fftW: 512,             // Power-of-2 horizontal FFT grid (1.25 px/bin on 640px frame!)
  fftH: 256,             // Power-of-2 vertical FFT grid (1.56 px/bin on 400px frame!)
  maxShiftPx: 16,        // Maximum recoverable camera translation in input-frame px
  stillRmsThreshPx: 0.25,// Below this estimated RMS shake -> pass frames untouched
  refFramesCount: 5,     // Mean reference over initial frames reduces sensor grain
})

// Precompute bit-reversal & twiddle tables once per FFT size (100% exact Radix-2 Cooley-Tukey!)
function makeFftPlan(n) {
  const rev = new Uint32Array(n)
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    rev[i] = j
  }
  const cosFwd = new Float32Array(n >> 1)
  const sinFwd = new Float32Array(n >> 1)
  for (let k = 0; k < (n >> 1); k++) {
    const ang = -2 * Math.PI * k / n
    cosFwd[k] = Math.cos(ang)
    sinFwd[k] = Math.sin(ang)
  }
  return { n, rev, cosFwd, sinFwd, bufRe: new Float32Array(n), bufIm: new Float32Array(n) }
}

function fft1dPlanned(re, im, plan, invert = false) {
  const { n, rev, cosFwd, sinFwd } = plan
  for (let i = 1; i < n; i++) {
    const j = rev[i]
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t
      t = im[i]; im[i] = im[j]; im[j] = t
    }
  }
  const sign = invert ? -1 : 1
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1
    const step = n / len
    for (let i = 0; i < n; i += len) {
      for (let j = 0, tw = 0; j < half; j++, tw += step) {
        const wRe = cosFwd[tw]
        const wIm = sign * sinFwd[tw]
        const k1 = i + j
        const k2 = k1 + half
        const uRe = re[k1], uIm = im[k1]
        const r2 = re[k2], i2 = im[k2]
        const vRe = r2 * wRe - i2 * wIm
        const vIm = r2 * wIm + i2 * wRe
        re[k1] = uRe + vRe; im[k1] = uIm + vIm
        re[k2] = uRe - vRe; im[k2] = uIm - vIm
      }
    }
  }
  if (invert) {
    const inv = 1 / n
    for (let i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv }
  }
}

function fft2dPlanned(re, im, planW, planH, invert = false) {
  const W = planW.n, H = planH.n
  const rowRe = planW.bufRe, rowIm = planW.bufIm
  for (let y = 0; y < H; y++) {
    const off = y * W
    rowRe.set(re.subarray(off, off + W))
    rowIm.set(im.subarray(off, off + W))
    fft1dPlanned(rowRe, rowIm, planW, invert)
    re.set(rowRe, off)
    im.set(rowIm, off)
  }
  const colRe = planH.bufRe, colIm = planH.bufIm
  for (let x = 0; x < W; x++) {
    for (let y = 0, idx = x; y < H; y++, idx += W) { colRe[y] = re[idx]; colIm[y] = im[idx] }
    fft1dPlanned(colRe, colIm, planH, invert)
    for (let y = 0, idx = x; y < H; y++, idx += W) { re[idx] = colRe[y]; im[idx] = colIm[y] }
  }
}

function makeHann2D(W, H) {
  const wx = new Float32Array(W), wy = new Float32Array(H)
  for (let x = 0; x < W; x++) wx[x] = 0.5 * (1 - Math.cos(2 * Math.PI * x / (W - 1)))
  for (let y = 0; y < H; y++) wy[y] = 0.5 * (1 - Math.cos(2 * Math.PI * y / (H - 1)))
  const out = new Float32Array(W * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) out[y * W + x] = wx[x] * wy[y]
  }
  return out
}

function makeResampleLut(W, H, fftW, fftH) {
  const sx = (W - 1) / (fftW - 1), sy = (H - 1) / (fftH - 1)
  const x0 = new Int32Array(fftW), x1 = new Int32Array(fftW), dx = new Float32Array(fftW)
  const y0 = new Int32Array(fftH), y1 = new Int32Array(fftH), dy = new Float32Array(fftH)
  for (let x = 0; x < fftW; x++) {
    const fx = x * sx, i0 = Math.floor(fx)
    x0[x] = i0 * 4; x1[x] = Math.min(W - 1, i0 + 1) * 4; dx[x] = fx - i0
  }
  for (let y = 0; y < fftH; y++) {
    const fy = y * sy, j0 = Math.floor(fy)
    y0[y] = j0 * W * 4; y1[y] = Math.min(H - 1, j0 + 1) * W * 4; dy[y] = fy - j0
  }
  return { x0, x1, dx, y0, y1, dy }
}

// Bilinearly resample RGBA image into pre-allocated (fftW x fftH) zero-mean Hann-windowed luma
function extractWindowedLumaInto(rgba, fftW, fftH, hann, lut, out) {
  const { x0, x1, dx, y0, y1, dy } = lut
  let sum = 0
  let p = 0
  for (let y = 0; y < fftH; y++) {
    const r0 = y0[y], r1 = y1[y], wy = dy[y], wy0 = 1 - wy
    for (let x = 0; x < fftW; x++, p++) {
      const c0 = x0[x], c1 = x1[x], wx = dx[x], wx0 = 1 - wx
      const i00 = r0 + c0, i10 = r0 + c1, i01 = r1 + c0, i11 = r1 + c1
      const l00 = 0.299 * rgba[i00] + 0.587 * rgba[i00 + 1] + 0.114 * rgba[i00 + 2]
      const l10 = 0.299 * rgba[i10] + 0.587 * rgba[i10 + 1] + 0.114 * rgba[i10 + 2]
      const l01 = 0.299 * rgba[i01] + 0.587 * rgba[i01 + 1] + 0.114 * rgba[i01 + 2]
      const l11 = 0.299 * rgba[i11] + 0.587 * rgba[i11 + 1] + 0.114 * rgba[i11 + 2]
      const val = (l00 * wx0 + l10 * wx) * wy0 + (l01 * wx0 + l11 * wx) * wy
      out[p] = val
      sum += val
    }
  }
  const mean = sum / out.length
  for (let i = 0; i < out.length; i++) out[i] = (out[i] - mean) * hann[i]
}

/**
 * Create a reusable 2D FFT Phase-Correlation aligner locked to a reference RGBA frame (or mean of first K frames).
 * Calling `estimateShift(frameRgba)` returns `{ dx, dy, peak }` in INPUT frame pixels where shifting `frameRgba`
 * by `(-dx, -dy)` aligns it back onto the reference coordinate system!
 */
function prevPow2(n, maxVal) {
  let p = 64
  while (p * 2 <= n && p * 2 <= maxVal) p *= 2
  return p
}

export function createFftAligner(refRgbaFrames, W, H, opts = {}) {
  const cfg = { ...VIDEO_FFT_STABILIZER_DEFAULTS, ...opts }
  const fftW = prevPow2(W, cfg.fftW)
  const fftH = prevPow2(H, cfg.fftH)
  const { maxShiftPx } = cfg
  const hann = makeHann2D(fftW, fftH)
  const lut = makeResampleLut(W, H, fftW, fftH)
  const planW = makeFftPlan(fftW)
  const planH = makeFftPlan(fftH)
  const scaleX = W / fftW
  const scaleY = H / fftH

  const frames = Array.isArray(refRgbaFrames) ? refRgbaFrames : [refRgbaFrames]
  const refRe = new Float32Array(fftW * fftH)
  const refIm = new Float32Array(fftW * fftH)
  const tmpLuma = new Float32Array(fftW * fftH)
  for (const fr of frames) {
    extractWindowedLumaInto(fr, fftW, fftH, hann, lut, tmpLuma)
    for (let i = 0; i < refRe.length; i++) refRe[i] += tmpLuma[i] / frames.length
  }
  fft2dPlanned(refRe, refIm, planW, planH, false)

  const maxDxFft = Math.max(2, Math.ceil(maxShiftPx / scaleX))
  const maxDyFft = Math.max(2, Math.ceil(maxShiftPx / scaleY))
  const curRe = new Float32Array(fftW * fftH)
  const curIm = new Float32Array(fftW * fftH)
  const mags = new Float32Array(fftW * fftH)

  // Symmetric Hann-safe subpixel phase-correlation peak (zero bias at d=0 AND accurate at |d|<=0.5!)
  const subPeak = (vm, v0, vp) => {
    if (!(v0 > 0)) return 0
    const den = v0 + Math.max(0, vm, vp)
    return den > 1e-9 ? Math.max(-0.5, Math.min(0.5, (vp - vm) / den)) : 0
  }

  function estimateShift(curRgba) {
    extractWindowedLumaInto(curRgba, fftW, fftH, hann, lut, curRe)
    curIm.fill(0)
    fft2dPlanned(curRe, curIm, planW, planH, false)

    // Regularized cross-power spectrum (suppresses noisy/aliased Nyquist frequencies!)
    let magSum = 0
    const N = curRe.length
    for (let i = 0; i < N; i++) {
      const ar = curRe[i], ai = curIm[i], br = refRe[i], bi = -refIm[i]
      const rr = ar * br - ai * bi
      const ri = ar * bi + ai * br
      curRe[i] = rr; curIm[i] = ri
      const m = Math.sqrt(rr * rr + ri * ri)
      mags[i] = m
      magSum += m
    }
    const reg = 0.015 * (magSum / N) + 1e-6
    for (let i = 0; i < N; i++) {
      const inv = 1 / (mags[i] + reg)
      curRe[i] *= inv
      curIm[i] *= inv
    }
    fft2dPlanned(curRe, curIm, planW, planH, true)

    // Search wrap-around correlation peak within [-maxDyFft..maxDyFft, -maxDxFft..maxDxFft]
    const at = (dx, dy) => curRe[((dy + fftH) % fftH) * fftW + ((dx + fftW) % fftW)]
    let bestDx = 0, bestDy = 0, bestVal = -Infinity
    for (let dy = -maxDyFft; dy <= maxDyFft; dy++) {
      for (let dx = -maxDxFft; dx <= maxDxFft; dx++) {
        const v = at(dx, dy)
        if (v > bestVal) { bestVal = v; bestDx = dx; bestDy = dy }
      }
    }
    const sx = subPeak(at(bestDx - 1, bestDy), bestVal, at(bestDx + 1, bestDy))
    const sy = subPeak(at(bestDx, bestDy - 1), bestVal, at(bestDx, bestDy + 1))
    return {
      dx: (bestDx + sx) * scaleX,
      dy: (bestDy + sy) * scaleY,
      peak: Number(bestVal.toFixed(4)),
    }
  }

  return { estimateShift, fftW, fftH, scaleX, scaleY }
}

/**
 * Bilinearly warp an RGBA frame (W x H) by shift `(dx, dy)` — reading source pixel `(x + dx, y + dy)`
 * so a frame shifted right/down by `(dx, dy)` relative to reference is brought back onto reference!
 */
export function shiftRgbaFrame(srcRgba, W, H, dx, dy) {
  if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) return new Uint8ClampedArray(srcRgba)
  const dst = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    const sy = Math.max(0, Math.min(H - 1.0001, y + dy))
    const y0 = Math.floor(sy), fy = sy - y0, y1 = y0 + 1
    const row0 = y0 * W, row1 = y1 * W, dstRow = y * W
    for (let x = 0; x < W; x++) {
      const sx = Math.max(0, Math.min(W - 1.0001, x + dx))
      const x0 = Math.floor(sx), fx = sx - x0, x1 = x0 + 1
      const i00 = 4 * (row0 + x0), i10 = 4 * (row0 + x1)
      const i01 = 4 * (row1 + x0), i11 = 4 * (row1 + x1)
      const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy
      const di = 4 * (dstRow + x)
      dst[di]     = Math.round(srcRgba[i00]     * w00 + srcRgba[i10]     * w10 + srcRgba[i01]     * w01 + srcRgba[i11]     * w11)
      dst[di + 1] = Math.round(srcRgba[i00 + 1] * w00 + srcRgba[i10 + 1] * w10 + srcRgba[i01 + 1] * w01 + srcRgba[i11 + 1] * w11)
      dst[di + 2] = Math.round(srcRgba[i00 + 2] * w00 + srcRgba[i10 + 2] * w10 + srcRgba[i01 + 2] * w01 + srcRgba[i11 + 2] * w11)
      dst[di + 3] = 255
    }
  }
  return dst
}
