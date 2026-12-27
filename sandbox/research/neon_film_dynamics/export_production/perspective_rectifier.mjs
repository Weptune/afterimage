// Pass 8D: Browser-Loadable Planar Homography & IMU Perspective Rectifier for Oblique Cameras.
// ZERO node:* imports and ZERO process.* references — safe for browser ESM & Node!
//
// Pass 8B-2 proved that shipping 2D `learnFilm()` collapses under genuine 3D oblique angles:
//   Frontal (0/0/0 deg): 65.4% (1-film) / 73.3% (Two-Part 45mm)
//   Moderate (+/-8 yaw, +/-5 pitch, +/-3 roll): 20.8% (pk_med 59.6 mm)
//   Severe (+/-15 yaw, +/-10 pitch, +/-5 roll):    1.7% (pk_med 122.0 mm)
//
// This module rectifies oblique tracked points (and optional RGBA background images) into a
// fronto-parallel virtual camera plane via a 3x3 planar homography H (either from a 4-corner
// planar reference rectangle in the scene OR from approximate phone IMU yaw/pitch/roll angles),
// runs shipping 2D physics untouched, and maps predicted trajectories back via H^{-1}!

export const RECTIFIER_VERSION = '1.0.0'

// Solve 8x8 linear system A * x = b via Gaussian elimination with partial pivoting
function solveLinear(A, b) {
  const n = b.length
  const M = A.map((row, i) => [...row, b[i]])
  for (let col = 0; col < n; col++) {
    let piv = col
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r
    }
    if (Math.abs(M[piv][col]) < 1e-12) return null
    if (piv !== col) [M[col], M[piv]] = [M[piv], M[col]]
    const diag = M[col][col]
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / diag
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c]
    }
  }
  const x = new Array(n).fill(0)
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n]
    for (let c = r + 1; c < n; c++) s -= M[r][c] * x[c]
    x[r] = s / M[r][r]
  }
  return x.every(Number.isFinite) ? x : null
}

/**
 * Compute 3x3 planar homography H mapping 4 source points `srcPts` -> 4 destination points `dstPts`.
 * Returns flat 9-element array [h00,h01,h02, h10,h11,h12, h20,h21,1].
 */
export function solveHomography4Pt(srcPts, dstPts) {
  if (!Array.isArray(srcPts) || !Array.isArray(dstPts) || srcPts.length !== 4 || dstPts.length !== 4) return null
  const A = [], b = []
  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i], [u, v] = dstPts[i]
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u)
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v)
  }
  const h = solveLinear(A, b)
  return h ? [...h, 1.0] : null
}

export function invert3x3(H) {
  const [a, b, c, d, e, f, g, h, i] = H
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
  const D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g)
  const G = b * f - c * e, Hc = -(a * f - c * d), I = a * e - b * d
  const det = a * A + b * B + c * C
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null
  return [A / det, D / det, G / det, B / det, E / det, Hc / det, C / det, F / det, I / det]
}

export function applyHomographyPt(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8]
  if (!Number.isFinite(w) || Math.abs(w) < 1e-9) return null
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]
}

/**
 * Local Jacobian scale factor sqrt(|det(d(u,v)/d(x,y))|) of homography H at (x, y),
 * used to rectify the ball's apparent pixel radius `r` consistently with its rectified position!
 */
export function homographyLocalScale(H, x, y) {
  const eps = 1e-2
  const p0 = applyHomographyPt(H, x, y)
  const px = applyHomographyPt(H, x + eps, y)
  const py = applyHomographyPt(H, x, y + eps)
  if (!p0 || !px || !py) return 1.0
  const j00 = (px[0] - p0[0]) / eps, j10 = (px[1] - p0[1]) / eps
  const j01 = (py[0] - p0[0]) / eps, j11 = (py[1] - p0[1]) / eps
  const det = Math.abs(j00 * j11 - j01 * j10)
  return Number.isFinite(det) && det > 1e-6 ? Math.sqrt(det) : 1.0
}

/**
 * Build exact frontal-rectifying homography H (640x400 half-res coordinates) from approximate
 * camera attitude `(yawDeg, pitchDeg, rollDeg)` and focal length `focalHalfPx` (default 560 px
 * for a 640x400 frame). Maps oblique pixels -> fronto-parallel virtual camera pixels!
 */
export function buildImuRectifyHomography(yawDeg, pitchDeg, rollDeg, focalHalfPx = 560, W = 640, H_img = 400) {
  const yaw = yawDeg * Math.PI / 180
  const pitch = pitchDeg * Math.PI / 180
  const roll = rollDeg * Math.PI / 180
  const cy = Math.cos(yaw), sy = Math.sin(yaw)
  const cp = Math.cos(pitch), sp = Math.sin(pitch)
  const cr = Math.cos(roll), sr = Math.sin(roll)

  // R = Rr @ Rp @ Ry in [X, Z, Y] coordinates (matching calibrated pinhole camera convention)
  // Compute R^T to un-rotate oblique ray back into frontal wall-parallel frame!
  const Ry = [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]
  const Rp = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]
  const Rr = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]
  const mul3 = (A, B) => [0, 1, 2].map(i => [0, 1, 2].map(j => A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]))
  const R = mul3(Rr, mul3(Rp, Ry))

  // Project 4 canonical points on the frontal plane y=0 into oblique vs frontal camera to get exact H!
  // Using unit distance dist=1 (purely projective: homography is independent of dist for pure rotation
  // around optical center, or with look-at pivot dist=2.5m matching typical course framing!)
  const dist = 2.5
  const proj = (X, Z, useR) => {
    const cX = useR ? R[0][0] * X + R[0][1] * Z : X
    const cZ = useR ? R[1][0] * X + R[1][1] * Z : Z
    const cY = useR ? R[2][0] * X + R[2][1] * Z : 0
    const s = focalHalfPx / Math.max(0.2, dist + cY)
    return [W / 2 + cX * s, H_img / 2 - cZ * s]
  }
  const worldPts = [[-0.5, -0.3], [0.5, -0.3], [0.5, 0.3], [-0.5, 0.3]]
  const srcPts = worldPts.map(([X, Z]) => proj(X, Z, true))
  const dstPts = worldPts.map(([X, Z]) => proj(X, Z, false))
  return solveHomography4Pt(srcPts, dstPts)
}

/**
 * Rectify a tracked points array (`{x, y, r}` or `null`) via homography H.
 */
export function rectifyTrackedPoints(points, H) {
  return points.map(p => {
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return null
    const q = applyHomographyPt(H, p.x, p.y)
    if (!q) return null
    const sc = homographyLocalScale(H, p.x, p.y)
    return { ...p, x: q[0], y: q[1], r: Number.isFinite(p.r) ? p.r * sc : p.r }
  })
}

/**
 * Bilinear warp of an RGBA background buffer (W x H) by forward homography H (via inverse lookup H^{-1}).
 */
export function rectifyRgbaImage(srcRgba, W, H_img, H) {
  const Hinv = invert3x3(H)
  if (!Hinv) return new Uint8ClampedArray(srcRgba)
  const dst = new Uint8ClampedArray(W * H_img * 4)
  for (let y = 0; y < H_img; y++) {
    for (let x = 0; x < W; x++) {
      const sp = applyHomographyPt(Hinv, x, y)
      const di = 4 * (y * W + x)
      if (!sp) continue
      const sx = Math.max(0, Math.min(W - 1.001, sp[0]))
      const sy = Math.max(0, Math.min(H_img - 1.001, sp[1]))
      const x0 = Math.floor(sx), y0 = Math.floor(sy)
      const fx = sx - x0, fy = sy - y0
      const i00 = 4 * (y0 * W + x0), i10 = i00 + 4, i01 = i00 + 4 * W, i11 = i01 + 4
      const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy
      for (let c = 0; c < 4; c++) {
        dst[di + c] = Math.round(srcRgba[i00 + c] * w00 + srcRgba[i10 + c] * w10 + srcRgba[i01 + c] * w01 + srcRgba[i11 + c] * w11)
      }
    }
  }
  return dst
}

/**
 * Pass 10 (Priority 1): Observability-Gated Oblique Angle Estimator from Measured Per-Frame Optical Radii.
 *
 * Strictly distinguishes three regimes:
 *   1. 'abstain_unsupported': unmeasured/constant/imputed radii, collinear (1D) trajectory,
 *      poor 2D conditioning, high cross-validated radius residual, or high SE(yaw/pitch).
 *      Returns yawDeg=null, pitchDeg=null and recommends original forecast + warning or 4-pt card.
 *   2. 'known_frontal': well-conditioned measured 2D optical radii consistent with frontal view
 *      (|angle| < 3.5 deg, low parameter SE, low held-out CV error).
 *   3. 'rectify_supported': well-conditioned measured 2D optical radii with statistically
 *      supported tilt (|angle| >= 3.5 deg, low SE, positive held-out CV R^2).
 *
 * NEVER uses path length alone as confidence, and NEVER returns silent 0 deg / high confidence
 * when radii are constant, median-replaced, occluded, or collinear!
 */
export function estimateObliqueAnglesFromOpticalRadius(points, opticalList = null, focalHalfPx = 560, W = 640, H_img = 400, opts = {}) {
  const maxYawDeg = opts.maxYawDeg ?? 20.0
  const maxPitchDeg = opts.maxPitchDeg ?? 15.0
  const ridge = opts.ridge ?? 0.001
  const minMeasured = opts.minMeasured ?? 20
  const minQuality = opts.minQuality ?? 0.55
  const minMinorAxis = opts.minMinorAxis ?? 0.020    // >= ~11 px orthogonal std (rejects 1D lines like 86001)
  const maxCondNumber = opts.maxCondNumber ?? 16.0
  const maxCvRmseRel = opts.maxCvRmseRel ?? 0.045
  const maxSeRectifyDeg = opts.maxSeRectifyDeg ?? 3.8
  const maxSeFrontalDeg = opts.maxSeFrontalDeg ?? 2.8
  const minCvR2Rectify = opts.minCvR2Rectify ?? 0.22
  const deadbandDeg = opts.deadbandDeg ?? 3.5

  const abstain = (reason, extra = {}) => ({
    status: 'abstain_unsupported',
    observable: false,
    reason,
    yawDeg: null,
    pitchDeg: null,
    seYawDeg: null,
    sePitchDeg: null,
    observabilityScore: 0,
    fallback: 'keep_original_forecast_with_warning_or_offer_4pt_calibration',
    ...extra,
  })

  if (!Array.isArray(points) || points.length === 0) {
    return abstain('empty_track', { nMeasured: 0, nTotalValid: 0 })
  }

  const rows = []
  let nTotalValid = 0
  let sumQuality = 0
  const hasOpticalArray = Array.isArray(opticalList)

  for (let i = 0; i < points.length; i++) {
    const p = points[i]
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue
    nTotalValid++
    let rMeas = null
    let qMeas = 1.0
    if (hasOpticalArray) {
      const opt = opticalList[i]
      if (!opt || opt.measured !== true || opt.occluded === true) continue
      if (!Number.isFinite(opt.r_px) || opt.r_px < 2.0) continue
      if (Number.isFinite(opt.quality) && opt.quality < minQuality) continue
      rMeas = opt.r_px
      qMeas = Number.isFinite(opt.quality) ? opt.quality : 1.0
    } else {
      // Legacy fallback: only accept raw points[i].r if NOT constant/median-replaced!
      if (!Number.isFinite(p.r) || p.r < 2.0) continue
      rMeas = p.r
    }
    const uc = (p.x + 0.5 - W / 2) / focalHalfPx
    const vc = (H_img / 2 - (p.y + 0.5)) / focalHalfPx
    rows.push({ uc, vc, r: rMeas, invR: 1.0 / rMeas, quality: qMeas })
    sumQuality += qMeas
  }

  const uniqueRadii = new Set(rows.map(q => q.r.toFixed(4))).size
  const rMean = rows.length ? rows.reduce((s, q) => s + q.r, 0) / rows.length : 0
  const rStd = rows.length ? Math.sqrt(rows.reduce((s, q) => s + (q.r - rMean) ** 2, 0) / rows.length) : 0

  if (rows.length < minMeasured) {
    return abstain('insufficient_measured_radii', { nMeasured: rows.length, nTotalValid, uniqueRadii })
  }
  // Reject constant / median-replaced / imputed radius sequences immediately!
  if (uniqueRadii < 5 || rStd < 1e-3) {
    return abstain('constant_or_imputed_radius', {
      nMeasured: rows.length, nTotalValid, uniqueRadii, rStdPx: Number(rStd.toFixed(5)),
    })
  }

  // Check 2D spatial distribution & conditioning (catches 1D straight-line / collinear motion!)
  const meanU = rows.reduce((s, q) => s + q.uc, 0) / rows.length
  const meanV = rows.reduce((s, q) => s + q.vc, 0) / rows.length
  let suu = 0, svv = 0, suv = 0
  for (const q of rows) {
    const du = q.uc - meanU, dv = q.vc - meanV
    suu += du * du; svv += dv * dv; suv += du * dv
  }
  suu /= rows.length; svv /= rows.length; suv /= rows.length
  const tr = suu + svv
  const det = Math.max(0, suu * svv - suv * suv)
  const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det))
  const lamMax = tr / 2 + disc
  const lamMin = Math.max(0, tr / 2 - disc)
  const majorAxis = Math.sqrt(lamMax)
  const minorAxis = Math.sqrt(lamMin)
  const condNum = minorAxis > 1e-9 ? majorAxis / minorAxis : Infinity

  if (minorAxis < minMinorAxis || condNum > maxCondNumber) {
    return abstain('poor_2d_spatial_conditioning', {
      nMeasured: rows.length, nTotalValid, uniqueRadii,
      majorAxis: Number(majorAxis.toFixed(4)),
      minorAxis: Number(minorAxis.toFixed(4)),
      condNumber: Number.isFinite(condNum) ? Number(condNum.toFixed(2)) : null,
    })
  }

  const invSorted = rows.map(q => q.invR).sort((a, b) => a - b)
  const medInv = invSorted[invSorted.length >> 1] || 1.0
  const yNorm = rows.map(q => q.invR / medInv)

  const fitIrls = (subsetIndices) => {
    const w = new Float64Array(subsetIndices.length)
    for (let k = 0; k < subsetIndices.length; k++) w[k] = rows[subsetIndices[k]].quality
    let coef = [1.0, 0.0, 0.0]
    let lastA = null
    for (let iter = 0; iter < 6; iter++) {
      const A = [[0, 0, 0], [0, ridge, 0], [0, 0, ridge]]
      const b = [0, 0, 0]
      for (let k = 0; k < subsetIndices.length; k++) {
        const idx = subsetIndices[k]
        const wk = w[k], x0 = 1.0, x1 = rows[idx].uc, x2 = rows[idx].vc, yk = yNorm[idx]
        A[0][0] += wk * x0 * x0; A[0][1] += wk * x0 * x1; A[0][2] += wk * x0 * x2
        A[1][0] += wk * x1 * x0; A[1][1] += wk * x1 * x1; A[1][2] += wk * x1 * x2
        A[2][0] += wk * x2 * x0; A[2][1] += wk * x2 * x1; A[2][2] += wk * x2 * x2
        b[0] += wk * x0 * yk; b[1] += wk * x1 * yk; b[2] += wk * x2 * yk
      }
      const sol = solveLinear(A, b)
      if (!sol || sol[0] <= 0.1) break
      coef = sol
      lastA = A
      const delta = 0.035
      for (let k = 0; k < subsetIndices.length; k++) {
        const idx = subsetIndices[k]
        const res = Math.abs(yNorm[idx] - (coef[0] + coef[1] * rows[idx].uc + coef[2] * rows[idx].vc))
        w[k] = rows[idx].quality * (res <= delta ? 1.0 : delta / res)
      }
    }
    return { coef, w, A: lastA }
  }

  const allIdx = rows.map((_, i) => i)
  const full = fitIrls(allIdx)
  if (!full.A || full.coef[0] <= 0.1) {
    return abstain('singular_fit', { nMeasured: rows.length, nTotalValid, uniqueRadii })
  }

  // 5-fold interleaved cross-validation for held-out radius error & signal-to-noise R^2
  let cvSqErr = 0, cvSqTot = 0
  const yMeanAll = yNorm.reduce((s, v) => s + v, 0) / yNorm.length
  for (let fold = 0; fold < 5; fold++) {
    const tr = allIdx.filter(i => i % 5 !== fold)
    const te = allIdx.filter(i => i % 5 === fold)
    const f = fitIrls(tr)
    for (const i of te) {
      const pred = f.coef[0] + f.coef[1] * rows[i].uc + f.coef[2] * rows[i].vc
      cvSqErr += (yNorm[i] - pred) ** 2
      cvSqTot += (yNorm[i] - yMeanAll) ** 2
    }
  }
  const cvRmseRel = Math.sqrt(cvSqErr / rows.length)
  const cvR2 = cvSqTot > 1e-12 ? 1.0 - cvSqErr / cvSqTot : 0.0

  // Estimate parameter standard errors from (X^T W X)^{-1} * s^2
  const Ainv = invert3x3([
    full.A[0][0], full.A[0][1], full.A[0][2],
    full.A[1][0], full.A[1][1], full.A[1][2],
    full.A[2][0], full.A[2][1], full.A[2][2],
  ])
  if (!Ainv) return abstain('ill_conditioned_covariance', { nMeasured: rows.length, nTotalValid, uniqueRadii })

  const dof = Math.max(1, rows.length - 3)
  let wRes2 = 0
  for (let k = 0; k < rows.length; k++) {
    const e = yNorm[k] - (full.coef[0] + full.coef[1] * rows[k].uc + full.coef[2] * rows[k].vc)
    wRes2 += full.w[k] * e * e
  }
  const s2 = wRes2 / dof
  const seSu = Math.sqrt(Math.max(0, s2 * Ainv[4])) / full.coef[0]
  const seSv = Math.sqrt(Math.max(0, s2 * Ainv[8])) / full.coef[0]
  const seYawDeg = seSu * 180 / Math.PI
  const sePitchDeg = seSv * 180 / Math.PI

  const su = full.coef[1] / full.coef[0]
  const sv = full.coef[2] / full.coef[0]
  const sinPitch = Math.max(-0.5, Math.min(0.5, sv))
  const pitchRad = Math.asin(sinPitch)
  const sinYaw = Math.max(-0.6, Math.min(0.6, su / Math.max(0.5, Math.cos(pitchRad))))
  const yawRad = Math.asin(sinYaw)
  const yawDeg = Math.max(-maxYawDeg, Math.min(maxYawDeg, yawRad * 180 / Math.PI))
  const pitchDeg = Math.max(-maxPitchDeg, Math.min(maxPitchDeg, pitchRad * 180 / Math.PI))
  const tiltMag = Math.hypot(yawDeg, pitchDeg)
  const meanQuality = sumQuality / rows.length

  const diag = {
    nMeasured: rows.length,
    nTotalValid,
    uniqueRadii,
    meanQuality: Number(meanQuality.toFixed(3)),
    majorAxis: Number(majorAxis.toFixed(4)),
    minorAxis: Number(minorAxis.toFixed(4)),
    condNumber: Number(condNum.toFixed(2)),
    cvRmseRel: Number(cvRmseRel.toFixed(4)),
    cvR2: Number(cvR2.toFixed(4)),
    rawYawDeg: Number(yawDeg.toFixed(2)),
    rawPitchDeg: Number(pitchDeg.toFixed(2)),
    seYawDeg: Number(seYawDeg.toFixed(2)),
    sePitchDeg: Number(sePitchDeg.toFixed(2)),
  }

  if (cvRmseRel > maxCvRmseRel) {
    return abstain('high_cv_radius_error', diag)
  }

  const maxSe = Math.max(seYawDeg, sePitchDeg)
  const obsScore = Number(Math.max(0, Math.min(1, (1 - cvRmseRel / maxCvRmseRel) * (1 - maxSe / 8.0) * meanQuality)).toFixed(3))

  if (tiltMag < deadbandDeg) {
    if (maxSe <= maxSeFrontalDeg) {
      return {
        status: 'known_frontal',
        observable: true,
        reason: null,
        yawDeg: Number(yawDeg.toFixed(2)),
        pitchDeg: Number(pitchDeg.toFixed(2)),
        observabilityScore: obsScore,
        fallback: null,
        ...diag,
      }
    }
    return abstain('uncertain_near_frontal', diag)
  }

  if (maxSe <= maxSeRectifyDeg && cvR2 >= minCvR2Rectify) {
    return {
      status: 'rectify_supported',
      observable: true,
      reason: null,
      yawDeg: Number(yawDeg.toFixed(2)),
      pitchDeg: Number(pitchDeg.toFixed(2)),
      observabilityScore: obsScore,
      fallback: null,
      ...diag,
    }
  }

  return abstain(cvR2 < minCvR2Rectify ? 'low_cv_signal_r2' : 'high_angle_uncertainty', diag)
}

/**
 * Backwards-compatible wrapper for legacy callers passing only `points` (now strictly gated by
 * constant-radius, 2D conditioning, and held-out CV observability!).
 */
export function estimateObliqueAnglesFromBallRadius(points, focalHalfPx = 560, W = 640, H_img = 400, opts = {}) {
  const res = estimateObliqueAnglesFromOpticalRadius(points, null, focalHalfPx, W, H_img, opts)
  return {
    ...res,
    confidence: res.observabilityScore,
    nPts: res.nMeasured ?? 0,
  }
}

/**
 * Literal frozen legacy Pass-9A oblique angle estimator (for honest old-vs-new comparisons ONLY).
 * Reproduces the exact pre-gate Pass-9A behavior: uses raw `points[i].r` without constant-radius
 * or 2D-conditioning abstention, and sets confidence = min(1, nPts / 120).
 */
export function estimateObliqueAnglesLegacyFrozen(points, focalHalfPx = 560, W = 640, H_img = 400, opts = {}) {
  const maxYawDeg = opts.maxYawDeg ?? 20.0
  const maxPitchDeg = opts.maxPitchDeg ?? 15.0
  const ridge = opts.ridge ?? 0.002
  const rows = []
  for (const p of (points || [])) {
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.r) || p.r < 2.0) continue
    const uc = (p.x + 0.5 - W / 2) / focalHalfPx
    const vc = (H_img / 2 - (p.y + 0.5)) / focalHalfPx
    rows.push({ uc, vc, r: p.r, invR: 1.0 / p.r })
  }
  const uniqueRadii = new Set(rows.map(q => q.r.toFixed(4))).size
  if (rows.length < 18) {
    return { status: 'legacy_insufficient_pts', yawDeg: 0, pitchDeg: 0, confidence: 0, nPts: rows.length, uniqueRadii }
  }
  const medInv = [...rows].map(q => q.invR).sort((a, b) => a - b)[rows.length >> 1] || 1.0
  const yNorm = rows.map(q => q.invR / medInv)
  let w = new Float64Array(rows.length).fill(1.0)
  let coef = [1.0, 0.0, 0.0]
  for (let iter = 0; iter < 6; iter++) {
    const A = [[0, 0, 0], [0, ridge, 0], [0, 0, ridge]]
    const b = [0, 0, 0]
    for (let k = 0; k < rows.length; k++) {
      const wk = w[k], x0 = 1.0, x1 = rows[k].uc, x2 = rows[k].vc, yk = yNorm[k]
      A[0][0] += wk * x0 * x0; A[0][1] += wk * x0 * x1; A[0][2] += wk * x0 * x2
      A[1][0] += wk * x1 * x0; A[1][1] += wk * x1 * x1; A[1][2] += wk * x1 * x2
      A[2][0] += wk * x2 * x0; A[2][1] += wk * x2 * x1; A[2][2] += wk * x2 * x2
      b[0] += wk * x0 * yk; b[1] += wk * x1 * yk; b[2] += wk * x2 * yk
    }
    const sol = solveLinear(A, b)
    if (!sol || sol[0] <= 0.1) break
    coef = sol
    const delta = 0.035
    for (let k = 0; k < rows.length; k++) {
      const res = Math.abs(yNorm[k] - (coef[0] + coef[1] * rows[k].uc + coef[2] * rows[k].vc))
      w[k] = res <= delta ? 1.0 : delta / res
    }
  }
  const su = coef[1] / coef[0]
  const sv = coef[2] / coef[0]
  const pitchRad = Math.asin(Math.max(-0.5, Math.min(0.5, sv)))
  const yawRad = Math.asin(Math.max(-0.6, Math.min(0.6, su / Math.max(0.5, Math.cos(pitchRad)))))
  const yawDeg = Math.max(-maxYawDeg, Math.min(maxYawDeg, yawRad * 180 / Math.PI))
  const pitchDeg = Math.max(-maxPitchDeg, Math.min(maxPitchDeg, pitchRad * 180 / Math.PI))
  const confidence = Number(Math.min(1.0, rows.length / 120.0).toFixed(3))
  return {
    status: Math.hypot(yawDeg, pitchDeg) < 3.5 ? 'legacy_frontal' : 'legacy_tilted',
    yawDeg: Number(yawDeg.toFixed(2)),
    pitchDeg: Number(pitchDeg.toFixed(2)),
    confidence,
    nPts: rows.length,
    uniqueRadii,
  }
}

/**
 * Pass 11: Derive canonical rectified destination corners strictly from known physical rectangle
 * dimensions `(widthM, heightM)` and the 4 tapped source corners `srcCorners` — using ZERO
 * simulator camera metadata (`see_f`, focal length, camera distance, or world center)!
 *
 * Declared corner convention (counter-clockwise in world (x, z), matching standard wall card):
 *   0: bottom-left  (-widthM/2, -heightM/2) -> (cx - halfW, cy + halfH) in image pixels (v down)
 *   1: bottom-right (+widthM/2, -heightM/2) -> (cx + halfW, cy + halfH)
 *   2: top-right    (+widthM/2, +heightM/2) -> (cx + halfW, cy - halfH)
 *   3: top-left     (-widthM/2, +heightM/2) -> (cx - halfW, cy - halfH)
 *
 * The declared output convention preserves the tapped rectangle's image centroid `(cx, cy)` and
 * uses an isotropic pixel-per-meter scale derived solely from the tapped edges divided by
 * `(widthM, heightM)`, keeping off-centre cards inside the viewport while guaranteeing metric
 * square pixels and vertical gravity orientation.
 */
export function deriveCanonicalCardDestination(srcCorners, widthM = 0.60, heightM = 0.40) {
  if (!Array.isArray(srcCorners) || srcCorners.length !== 4) return null
  if (!Number.isFinite(widthM) || widthM <= 0 || !Number.isFinite(heightM) || heightM <= 0) return null
  for (const p of srcCorners) {
    if (!Array.isArray(p) || p.length < 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) return null
  }
  const [bl, br, tr, tl] = srcCorners
  const cx = 0.25 * (bl[0] + br[0] + tr[0] + tl[0])
  const cy = 0.25 * (bl[1] + br[1] + tr[1] + tl[1])
  const wBot = Math.hypot(br[0] - bl[0], br[1] - bl[1])
  const wTop = Math.hypot(tr[0] - tl[0], tr[1] - tl[1])
  const hRight = Math.hypot(tr[0] - br[0], tr[1] - br[1])
  const hLeft = Math.hypot(tl[0] - bl[0], tl[1] - bl[1])
  const pxPerM = 0.5 * ((0.5 * (wBot + wTop)) / widthM + (0.5 * (hLeft + hRight)) / heightM)
  if (!Number.isFinite(pxPerM) || pxPerM <= 1e-3) return null
  const halfW = 0.5 * widthM * pxPerM
  const halfH = 0.5 * heightM * pxPerM
  return {
    convention: 'metadata_free_isotropic_centroid_preserving',
    width_m: widthM,
    height_m: heightM,
    centroid_px: [Number(cx.toFixed(3)), Number(cy.toFixed(3))],
    px_per_m: Number(pxPerM.toFixed(3)),
    dstCorners: [
      [Number((cx - halfW).toFixed(3)), Number((cy + halfH).toFixed(3))], // 0: bottom-left
      [Number((cx + halfW).toFixed(3)), Number((cy + halfH).toFixed(3))], // 1: bottom-right
      [Number((cx + halfW).toFixed(3)), Number((cy - halfH).toFixed(3))], // 2: top-right
      [Number((cx - halfW).toFixed(3)), Number((cy - halfH).toFixed(3))], // 3: top-left
    ],
  }
}
