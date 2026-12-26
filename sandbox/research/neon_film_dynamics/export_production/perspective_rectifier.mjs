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
 * Pass 9A: Zero-Sensor, Zero-Reference-Card Self-Supervised Oblique Angle Estimator!
 * Exploits the exact projective sphere-radius invariant of a rigid ball moving in a plane:
 *   1 / r_obs(u, v) = c0 + cu * ((u - W/2) / f) + cv * ((H/2 - v) / f)
 * where cu / c0 ~ sin(yaw)*cos(pitch) and cv / c0 ~ sin(pitch).
 * Fits [c0, cu, cv] via 4-iteration Huber IRLS (robust to tracker radius outliers) with
 * gentle L2 ridge shrinkage toward frontal (0, 0) when vertical/horizontal span is narrow!
 * Returns `{ yawDeg, pitchDeg, confidence, nPts }` in < 0.1 ms.
 */
export function estimateObliqueAnglesFromBallRadius(points, focalHalfPx = 560, W = 640, H_img = 400, opts = {}) {
  const maxYawDeg = opts.maxYawDeg ?? 20.0
  const maxPitchDeg = opts.maxPitchDeg ?? 15.0
  const ridge = opts.ridge ?? 0.002
  const rows = []
  for (let i = 0; i < points.length; i++) {
    const p = points[i]
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.r) || p.r < 2.0) continue
    const uc = (p.x + 0.5 - W / 2) / focalHalfPx
    const vc = (H_img / 2 - (p.y + 0.5)) / focalHalfPx
    rows.push({ uc, vc, invR: 1.0 / p.r })
  }
  if (rows.length < 25) return { yawDeg: 0, pitchDeg: 0, confidence: 0, nPts: rows.length }

  // Normalize target by median invR so ridge regularization is scale-invariant
  const invSorted = rows.map(q => q.invR).sort((a, b) => a - b)
  const medInv = invSorted[invSorted.length >> 1] || 1.0
  const yNorm = rows.map(q => q.invR / medInv)
  const w = new Float64Array(rows.length).fill(1.0)

  let coef = [1.0, 0.0, 0.0]
  for (let iter = 0; iter < 5; iter++) {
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
    // Huber weights (delta = 0.035 in normalized inv-radius ~ 0.3 px)
    const delta = 0.035
    for (let k = 0; k < rows.length; k++) {
      const res = Math.abs(yNorm[k] - (coef[0] + coef[1] * rows[k].uc + coef[2] * rows[k].vc))
      w[k] = res <= delta ? 1.0 : delta / res
    }
  }

  const su = coef[1] / coef[0]
  const sv = coef[2] / coef[0]
  // Exact inverse of (su = sin(yaw)*cos(pitch), sv = sin(pitch))
  const sinPitch = Math.max(-0.5, Math.min(0.5, sv))
  const pitchRad = Math.asin(sinPitch)
  const sinYaw = Math.max(-0.6, Math.min(0.6, su / Math.max(0.5, Math.cos(pitchRad))))
  const yawRad = Math.asin(sinYaw)

  const yawDeg = Math.max(-maxYawDeg, Math.min(maxYawDeg, yawRad * 180 / Math.PI))
  const pitchDeg = Math.max(-maxPitchDeg, Math.min(maxPitchDeg, pitchRad * 180 / Math.PI))
  // Check spatial spread of trajectory to estimate confidence
  const uSpan = Math.max(...rows.map(q => q.uc)) - Math.min(...rows.map(q => q.uc))
  const vSpan = Math.max(...rows.map(q => q.vc)) - Math.min(...rows.map(q => q.vc))
  const confidence = Math.min(1.0, Math.hypot(uSpan, vSpan) / 0.6)
  return {
    yawDeg: Number(yawDeg.toFixed(2)),
    pitchDeg: Number(pitchDeg.toFixed(2)),
    confidence: Number(confidence.toFixed(3)),
    nPts: rows.length,
  }
}
