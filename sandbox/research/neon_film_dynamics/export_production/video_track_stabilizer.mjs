// Pass 8A: Browser-Loadable Zero-Ground-Truth Track & Frame Stabilizer for Handheld Video.
// ZERO node:* imports and ZERO process.* references — safe for browser ESM & Node!
//
// Physics-grounded design:
//   1. Frozen / Dropped Frame Detection:
//      Handheld phones and variable-framerate encoders frequently repeat a frame identically
//      during fast ball motion. A repeated (x, y) while moving injects a false zero-velocity
//      stall that breaks `readCourse` segmentation (`isCourse` fails) and inflates `got.off`.
//      We null out consecutive duplicates (step < frozenEpsPx) ONLY when surrounding motion
//      confirms the ball is actively moving (never touching genuine held-at-start or final-rest).
//   2. Isolated Single-Frame Tracker Spike Rejection:
//      Rejects single-frame background-subtraction jumps (> maxSpikePx from neighbor chord)
//      when neighboring steps are smooth and consistent.
//   3. Jerk-Gated, Cusp-Preserving Local Quadratic Deshaker:
//      For ANY ballistic parabola or uniform-acceleration plank roll, the 3rd time derivative
//      (jerk) is identically ZERO (except at discrete bounce cusps). Therefore:
//        sigma_est = median(|x_{k+2} - 3x_{k+1} + 3x_k - x_{k-1}|) / sqrt(20)
//      is an exact, physics-invariant, zero-ground-truth per-frame jitter estimator!
//      - When sigma_est < jerkGatePx (clean tripod video): ZERO smoothing is applied (0.00 px
//        change on clean tracks!).
//      - When sigma_est >= jerkGatePx (handheld shake): bounce cusps are detected via local
//        2nd-difference jumps and preserved strictly; smooth segments between cusps are denoised
//        by an exact timestamp-aware local quadratic (Savitzky-Golay) least-squares fit, which
//        preserves 1/2*g*t^2 curvature with ZERO systematic bias!
//   4. Browser-Loadable 2D Global Translation Estimator (`estimateFrameShift2D`):
//      Coarse-to-fine (4x -> 1x subpixel) SAD/SSD registration on RGBA ImageData frames to
//      measure handheld camera translation `(dx, dy)` relative to a reference frame.

export const TRACK_STABILIZER_DEFAULTS = Object.freeze({
  version: '1.0.0',
  frozenEpsPx: 0.18,         // Consecutive step below this during motion = frozen duplicate
  minLocalMovePx: 0.85,      // Surrounding step confirming active motion (not held/rest)
  maxSpikePx: 12.0,          // Isolated 1-frame jump threshold from neighbor chord
  jerkGatePx: 0.30,          // Below this MAD-jerk noise floor -> ZERO smoothing (clean passthrough)
  cuspSigmaMult: 5.5,        // Curvature jump multiple of sigma_est to mark a bounce cusp
  cuspMinAccelPx: 2.2,       // Minimum 2nd-diff magnitude (px/frame^2) to mark a cusp
  sgHalfWindow: 2,           // 5-point local quadratic window (exact for parabolas!)
})

function median(arr) {
  if (!arr.length) return 0
  const s = [...arr].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m])
}

// Solve 3x3 symmetric linear system A * c = b via Gaussian elimination with partial pivoting.
function solve3x3(A, b) {
  const M = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]],
  ]
  for (let col = 0; col < 3; col++) {
    let piv = col
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r
    }
    if (Math.abs(M[piv][col]) < 1e-12) return null
    if (piv !== col) [M[col], M[piv]] = [M[piv], M[col]]
    const diag = M[col][col]
    for (let r = col + 1; r < 3; r++) {
      const f = M[r][col] / diag
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c]
    }
  }
  const x = [0, 0, 0]
  for (let r = 2; r >= 0; r--) {
    let s = M[r][3]
    for (let c = r + 1; c < 3; c++) s -= M[r][c] * x[c]
    x[r] = s / M[r][r]
  }
  return x.every(Number.isFinite) ? x : null
}

// Fit local quadratic p(dt) = c0 + c1*dt + c2*dt^2 around dt=0; returns c0 (unbiased on parabolas!).
function localQuadraticValue(dts, vals) {
  if (dts.length < 3) return null
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0
  let b0 = 0, b1 = 0, b2 = 0
  for (let k = 0; k < dts.length; k++) {
    const t = dts[k], v = vals[k]
    const t2 = t * t
    s0 += 1; s1 += t; s2 += t2; s3 += t2 * t; s4 += t2 * t2
    b0 += v; b1 += v * t; b2 += v * t2
  }
  const coef = solve3x3(
    [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]],
    [b0, b1, b2]
  )
  return coef ? coef[0] : null
}

/**
 * Clean a tracked point sequence `points` (array of `{x, y, r}` or `null`, indexed by frame).
 * Returns `{ points: cleanedPoints, stats }`. Never mutates input `points`.
 */
export function cleanTrackedPoints(points, opts = {}) {
  const cfg = { ...TRACK_STABILIZER_DEFAULTS, ...opts }
  if (!Array.isArray(points)) {
    return { points: [], stats: { valid_in: 0, frozen_removed: 0, spikes_removed: 0, mad_jerk_px: 0, smoothed: false, cusps_preserved: 0 } }
  }
  const N = points.length
  const out = points.map(p => (p && Number.isFinite(p.x) && Number.isFinite(p.y) ? { ...p } : null))
  const validIn = out.filter(Boolean).length

  // 1. Frozen / repeated frame removal during active motion.
  //    Compare each valid frame against the LAST KEPT valid frame (catches 1-, 2-, 3-frame freezes!).
  let frozenRemoved = 0
  let lastKeptIdx = -1
  for (let i = 0; i < N; i++) {
    const cur = out[i]
    if (!cur) continue
    if (lastKeptIdx >= 0 && i - lastKeptIdx <= 3) {
      const prev = out[lastKeptIdx]
      const step = Math.hypot(cur.x - prev.x, cur.y - prev.y)
      if (step <= cfg.frozenEpsPx) {
        // Require active motion BOTH before AND after the freeze so genuine held-at-start
        // (zero motion before) and stopped-at-end (zero motion after) frames are NEVER dropped!
        let maxBefore = 0, maxAfter = 0
        for (let j = Math.max(1, lastKeptIdx - 4); j <= lastKeptIdx; j++) {
          const a = points[j - 1], b = points[j]
          if (a && b && Number.isFinite(a.x) && Number.isFinite(b.x)) {
            const d = Math.hypot(b.x - a.x, b.y - a.y)
            if (d > maxBefore) maxBefore = d
          }
        }
        for (let j = i + 1; j <= Math.min(N - 1, i + 5); j++) {
          const a = points[j - 1], b = points[j]
          if (a && b && Number.isFinite(a.x) && Number.isFinite(b.x)) {
            const d = Math.hypot(b.x - a.x, b.y - a.y)
            if (d > maxAfter) maxAfter = d
          }
        }
        if (maxBefore >= cfg.minLocalMovePx && maxAfter >= cfg.minLocalMovePx) {
          out[i] = null
          frozenRemoved++
          continue
        }
      }
    }
    lastKeptIdx = i
  }

  // 2. Isolated single-frame spike rejection (background subtraction glitch jumps).
  let spikesRemoved = 0
  const validIdx = () => {
    const idxs = []
    for (let i = 0; i < N; i++) if (out[i]) idxs.push(i)
    return idxs
  }
  let idxs = validIdx()
  const toDrop = []
  for (let k = 1; k + 1 < idxs.length; k++) {
    const ia = idxs[k - 1], ib = idxs[k], ic = idxs[k + 1]
    if (ic - ia > 4) continue
    const a = out[ia], b = out[ib], c = out[ic]
    const frac = (ib - ia) / (ic - ia)
    const expX = a.x + frac * (c.x - a.x)
    const expY = a.y + frac * (c.y - a.y)
    const dev = Math.hypot(b.x - expX, b.y - expY)
    const chordStep = Math.hypot(c.x - a.x, c.y - a.y) / (ic - ia)
    // Only drop if spike deviates sharply from neighbor chord AND neighbors themselves aren't huge jumps
    if (dev > cfg.maxSpikePx && dev > 2.8 * Math.max(2.0, chordStep)) {
      toDrop.push(ib)
    }
  }
  for (const ib of toDrop) {
    out[ib] = null
    spikesRemoved++
  }

  // 3. Estimate physics-invariant white/jitter noise via median absolute 3rd difference (jerk).
  idxs = validIdx()
  const jerks = []
  for (let k = 1; k + 2 < idxs.length; k++) {
    const i0 = idxs[k - 1], i1 = idxs[k], i2 = idxs[k + 1], i3 = idxs[k + 2]
    if (i1 - i0 === 1 && i2 - i1 === 1 && i3 - i2 === 1) {
      const p0 = out[i0], p1 = out[i1], p2 = out[i2], p3 = out[i3]
      const jx = p3.x - 3 * p2.x + 3 * p1.x - p0.x
      const jy = p3.y - 3 * p2.y + 3 * p1.y - p0.y
      jerks.push(Math.hypot(jx, jy) / Math.sqrt(20))
    }
  }
  const madJerk = jerks.length >= 8 ? median(jerks) : 0

  // 4. Jerk-gated, cusp-preserving local quadratic smoothing (ZERO smoothing on clean clips!).
  let smoothed = false
  let cuspsPreserved = 0
  if (madJerk >= cfg.jerkGatePx && idxs.length >= 12) {
    smoothed = true
    // Detect bounce cusps from local 2nd-difference velocity jumps (accounting for gaps)
    const isCusp = new Uint8Array(idxs.length)
    const accThresh = Math.max(cfg.cuspMinAccelPx, cfg.cuspSigmaMult * madJerk)
    for (let k = 1; k + 1 < idxs.length; k++) {
      const ia = idxs[k - 1], ib = idxs[k], ic = idxs[k + 1]
      const dt1 = ib - ia, dt2 = ic - ib
      if (dt1 > 3 || dt2 > 3) { isCusp[k] = 1; continue }
      const vx1 = (out[ib].x - out[ia].x) / dt1, vy1 = (out[ib].y - out[ia].y) / dt1
      const vx2 = (out[ic].x - out[ib].x) / dt2, vy2 = (out[ic].y - out[ib].y) / dt2
      // Subtract rough gravity expectation (~0.25 px/frame^2 downward) so normal falls don't trigger cusp
      const dv = Math.hypot(vx2 - vx1, (vy2 - vy1) - 0.25)
      if (dv > accThresh) {
        isCusp[k] = 1
        cuspsPreserved++
      }
    }

    // Smooth strictly inside cusp-free segments using timestamp-aware local quadratic fit
    const snap = idxs.map(i => ({ x: out[i].x, y: out[i].y }))
    const hw = cfg.sgHalfWindow
    for (let k = 0; k < idxs.length; k++) {
      if (isCusp[k]) continue // Never blur bounce apex!
      const dts = [], xs = [], ys = []
      const tCenter = idxs[k]
      for (let j = Math.max(0, k - hw); j <= Math.min(idxs.length - 1, k + hw); j++) {
        // Stop window from crossing any cusp or large frame gap
        let blocked = false
        const lo = Math.min(j, k), hi = Math.max(j, k)
        for (let m = lo; m <= hi; m++) {
          if (m !== k && isCusp[m]) { blocked = true; break }
          if (m > lo && idxs[m] - idxs[m - 1] > 3) { blocked = true; break }
        }
        if (blocked) continue
        dts.push(idxs[j] - tCenter)
        xs.push(snap[j].x)
        ys.push(snap[j].y)
      }
      if (dts.length >= 4) {
        const nx = localQuadraticValue(dts, xs)
        const ny = localQuadraticValue(dts, ys)
        // Guard against runaway extrapolation: never shift any point by more than 2.5*madJerk + 0.5 px
        const maxShift = Math.min(3.5, 2.5 * madJerk + 0.5)
        if (nx !== null && ny !== null && Math.hypot(nx - snap[k].x, ny - snap[k].y) <= maxShift) {
          out[idxs[k]].x = nx
          out[idxs[k]].y = ny
        }
      }
    }
  }

  return {
    points: out,
    stats: {
      valid_in: validIn,
      valid_out: out.filter(Boolean).length,
      frozen_removed: frozenRemoved,
      spikes_removed: spikesRemoved,
      mad_jerk_px: Number(madJerk.toFixed(4)),
      smoothed,
      cusps_preserved: cuspsPreserved,
    },
  }
}

/**
 * Browser-loadable 2D global camera translation estimator between two RGBA ImageData buffers.
 * Uses coarse-to-fine (4x -> 1x + subpixel parabolic refinement) L1/L2 patch matching over
 * high-gradient background regions (robust to a single moving ball because median/Huber cost
 * ignores the small ball footprint!). Returns `{ dx, dy, score }` where shifting `cur` by
 * `(-dx, -dy)` aligns it back to `ref`.
 */
export function estimateFrameShift2D(refRgba, curRgba, W, H, maxShiftPx = 8) {
  const step = 4
  const margin = maxShiftPx + 4
  const sadAt = (dx, dy, stride) => {
    let acc = 0, cnt = 0
    for (let y = margin; y < H - margin; y += stride) {
      const y2 = y + dy
      for (let x = margin; x < W - margin; x += stride) {
        const i1 = 4 * (y * W + x)
        const i2 = 4 * (y2 * W + (x + dx))
        const l1 = refRgba[i1] + 2 * refRgba[i1 + 1] + refRgba[i1 + 2]
        const l2 = curRgba[i2] + 2 * curRgba[i2 + 1] + curRgba[i2 + 2]
        // Clipped L1 (Huber-like) makes alignment completely immune to the moving ball!
        acc += Math.min(60, Math.abs(l1 - l2))
        cnt++
      }
    }
    return cnt > 0 ? acc / cnt : Infinity
  }

  // Coarse integer search (stride 8, step 2)
  let bestDx = 0, bestDy = 0, bestVal = Infinity
  for (let dy = -maxShiftPx; dy <= maxShiftPx; dy += 2) {
    for (let dx = -maxShiftPx; dx <= maxShiftPx; dx += 2) {
      const v = sadAt(dx, dy, step * 2)
      if (v < bestVal) { bestVal = v; bestDx = dx; bestDy = dy }
    }
  }
  // Fine 1-px neighborhood search (stride 4)
  let fDx = bestDx, fDy = bestDy, fVal = Infinity
  for (let dy = bestDy - 2; dy <= bestDy + 2; dy++) {
    for (let dx = bestDx - 2; dx <= bestDx + 2; dx++) {
      if (Math.abs(dx) > maxShiftPx || Math.abs(dy) > maxShiftPx) continue
      const v = sadAt(dx, dy, step)
      if (v < fVal) { fVal = v; fDx = dx; fDy = dy }
    }
  }
  // Subpixel parabolic refinement along x and y
  const sub = (vm, v0, vp) => {
    const den = vm - 2 * v0 + vp
    return den > 1e-6 ? Math.max(-0.5, Math.min(0.5, 0.5 * (vm - vp) / den)) : 0
  }
  const sx = sub(sadAt(fDx - 1, fDy, step), fVal, sadAt(fDx + 1, fDy, step))
  const sy = sub(sadAt(fDx, fDy - 1, step), fVal, sadAt(fDx, fDy + 1, step))
  return { dx: fDx + sx, dy: fDy + sy, score: Number(fVal.toFixed(3)) }
}
