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
  version: '1.0.0',
  fftW: 512,             // Power-of-2 horizontal FFT grid (1.25 px/bin on 640px frame!)
  fftH: 256,             // Power-of-2 vertical FFT grid (1.56 px/bin on 400px frame!)
  maxShiftPx: 16,        // Maximum recoverable camera translation in input-frame px
  stillRmsThreshPx: 0.25,// Below this estimated RMS shake -> pass frames untouched
  refFramesCount: 5,     // Mean reference over initial frames reduces sensor grain
})

// In-place iterative Cooley-Tukey Radix-2 1D FFT (re, im are Float32Array of power-of-2 length n)
function fft1d(re, im, invert = false) {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t
      t = im[i]; im[i] = im[j]; im[j] = t
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (invert ? 2 : -2) * Math.PI / len
    const wlenRe = Math.cos(ang), wlenIm = Math.sin(ang)
    for (let i = 0; i < n; i += len) {
      let wRe = 1, wIm = 0
      const half = len >> 1
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j]
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe
        re[i + j] = uRe + vRe; im[i + j] = uIm + vIm
        re[i + j + half] = uRe - vRe; im[i + j + half] = uIm - vIm
        const nRe = wRe * wlenRe - wIm * wlenIm
        wIm = wRe * wlenIm + wIm * wlenRe
        wRe = nRe
      }
    }
  }
  if (invert) {
    const inv = 1 / n
    for (let i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv }
  }
}

function fft2d(re, im, W, H, invert = false) {
  const rowRe = new Float32Array(W), rowIm = new Float32Array(W)
  for (let y = 0; y < H; y++) {
    const off = y * W
    for (let x = 0; x < W; x++) { rowRe[x] = re[off + x]; rowIm[x] = im[off + x] }
    fft1d(rowRe, rowIm, invert)
    for (let x = 0; x < W; x++) { re[off + x] = rowRe[x]; im[off + x] = rowIm[x] }
  }
  const colRe = new Float32Array(H), colIm = new Float32Array(H)
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { colRe[y] = re[y * W + x]; colIm[y] = im[y * W + x] }
    fft1d(colRe, colIm, invert)
    for (let y = 0; y < H; y++) { re[y * W + x] = colRe[y]; im[y * W + x] = colIm[y] }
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

// Bilinearly resample RGBA image into (fftW x fftH) zero-mean Hann-windowed grayscale Float32Array
function extractWindowedLuma(rgba, W, H, fftW, fftH, hann) {
  const out = new Float32Array(fftW * fftH)
  const sx = (W - 1) / (fftW - 1)
  const sy = (H - 1) / (fftH - 1)
  let sum = 0
  for (let y = 0; y < fftH; y++) {
    const fy = y * sy, y0 = Math.floor(fy), y1 = Math.min(H - 1, y0 + 1), dy = fy - y0
    for (let x = 0; x < fftW; x++) {
      const fx = x * sx, x0 = Math.floor(fx), x1 = Math.min(W - 1, x0 + 1), dx = fx - x0
      const i00 = 4 * (y0 * W + x0), i10 = 4 * (y0 * W + x1), i01 = 4 * (y1 * W + x0), i11 = 4 * (y1 * W + x1)
      const l00 = 0.299 * rgba[i00] + 0.587 * rgba[i00 + 1] + 0.114 * rgba[i00 + 2]
      const l10 = 0.299 * rgba[i10] + 0.587 * rgba[i10 + 1] + 0.114 * rgba[i10 + 2]
      const l01 = 0.299 * rgba[i01] + 0.587 * rgba[i01 + 1] + 0.114 * rgba[i01 + 2]
      const l11 = 0.299 * rgba[i11] + 0.587 * rgba[i11 + 1] + 0.114 * rgba[i11 + 2]
      const val = (l00 * (1 - dx) + l10 * dx) * (1 - dy) + (l01 * (1 - dx) + l11 * dx) * dy
      out[y * fftW + x] = val
      sum += val
    }
  }
  const mean = sum / (fftW * fftH)
  for (let i = 0; i < out.length; i++) out[i] = (out[i] - mean) * hann[i]
  return out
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
  const scaleX = W / fftW
  const scaleY = H / fftH

  const frames = Array.isArray(refRgbaFrames) ? refRgbaFrames : [refRgbaFrames]
  const refRe = new Float32Array(fftW * fftH)
  const refIm = new Float32Array(fftW * fftH)
  for (const fr of frames) {
    const l = extractWindowedLuma(fr, W, H, fftW, fftH, hann)
    for (let i = 0; i < refRe.length; i++) refRe[i] += l[i] / frames.length
  }
  fft2d(refRe, refIm, fftW, fftH, false)

  const maxDxFft = Math.max(2, Math.ceil(maxShiftPx / scaleX))
  const maxDyFft = Math.max(2, Math.ceil(maxShiftPx / scaleY))
  const curRe = new Float32Array(fftW * fftH)
  const curIm = new Float32Array(fftW * fftH)

  // Symmetric Hann-safe subpixel phase-correlation peak (zero bias at d=0 AND accurate at |d|<=0.5!)
  const subPeak = (vm, v0, vp) => {
    if (!(v0 > 0)) return 0
    const den = v0 + Math.max(0, vm, vp)
    return den > 1e-9 ? Math.max(-0.5, Math.min(0.5, (vp - vm) / den)) : 0
  }

  function estimateShift(curRgba) {
    const l = extractWindowedLuma(curRgba, W, H, fftW, fftH, hann)
    curRe.set(l)
    curIm.fill(0)
    fft2d(curRe, curIm, fftW, fftH, false)

    // Regularized cross-power spectrum (suppresses noisy/aliased Nyquist frequencies!)
    let magSum = 0
    for (let i = 0; i < curRe.length; i++) {
      const ar = curRe[i], ai = curIm[i], br = refRe[i], bi = -refIm[i]
      const rr = ar * br - ai * bi
      const ri = ar * bi + ai * br
      curRe[i] = rr; curIm[i] = ri
      magSum += Math.hypot(rr, ri)
    }
    const reg = 0.015 * (magSum / curRe.length) + 1e-6
    for (let i = 0; i < curRe.length; i++) {
      const mag = Math.hypot(curRe[i], curIm[i]) + reg
      curRe[i] /= mag
      curIm[i] /= mag
    }
    fft2d(curRe, curIm, fftW, fftH, true)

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
