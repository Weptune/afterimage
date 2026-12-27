// Pass 10 (Priority 1): Browser-Loadable Per-Frame Optical Rim Radius Extractor.
// ZERO node:* imports and ZERO process.* references — safe for browser ESM & Node!
//
// Why this module exists:
//   Shipping `src/track.js` intentionally replaces per-frame radii with a single global median
//   radius (`closer()` line 398, `whole()` line 417, `follow()` line 237, `link()` line 453) to
//   stabilize center tracking. That destroys the perspective radius gradient needed for oblique
//   camera estimation (`86001` & `86002`: 64–103 true unique radii -> 1 constant tracked radius).
//
// Design:
//   - Leaves the robust center-tracking radius `points[i].r` untouched for `learnFilm()`.
//   - Measures an independent per-frame optical rim radius from native-resolution (or work-res)
//     RGBA frames against the static empty scene using 36-spoke radial half-max color contrast
//     with shadow rejection, transverse motion-blur filtering (spokes perpendicular to velocity
//     have zero shutter-blur elongation!), two-sided occlusion checks, and Tukey biweight IRLS.
//   - Every frame carries explicit metadata:
//       { r_px, pixel_scale, quality, fit_residual_px, provenance, occluded, measured }
//     Low-quality, occluded, border-clipped, or constant/unmeasured frames return `measured: false`
//     and `r_px: null` — never imputed or replaced by a median!

export const OPTICAL_RADIUS_DEFAULTS = Object.freeze({
  version: '1.0.0',
  nSpokes: 72,
  minQuality: 0.50,
  maxFitResidualNativePx: 1.20,
  minInliers: 18,
  minBlurInliers: 10,        // Pure transverse spokes when filtering out shutter motion blur
  minSideInliers: 4,         // Require inliers on BOTH opposing sides (rejects 1-sided occlusion)
  blurSpeedRatio: 0.35,      // Filter motion-aligned spokes when speed_native > 0.35 * r_native
  blurCosMax: 0.42,          // Keep spokes within +-25 deg of true perpendicular to velocity!
  minContrast: 36,
})

const SPOKES_CACHE = new Map()
function getSpokes(n) {
  if (!SPOKES_CACHE.has(n)) {
    const arr = []
    for (let k = 0; k < n; k++) {
      const th = (2 * Math.PI * k) / n
      arr.push([Math.cos(th), Math.sin(th), th])
    }
    SPOKES_CACHE.set(n, arr)
  }
  return SPOKES_CACHE.get(n)
}

function median(arr) {
  if (!arr.length) return 0
  const s = [...arr].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m])
}

// Color difference & shadow test matching src/track.js semantics
function colorFar(f, fk, e, ek) {
  return Math.abs(f[fk] - e[ek]) + Math.abs(f[fk + 1] - e[ek + 1]) + Math.abs(f[fk + 2] - e[ek + 2])
}
function isShadow(f, fk, e, ek) {
  const sf = f[fk] + f[fk + 1] + f[fk + 2]
  const se = e[ek] + e[ek + 1] + e[ek + 2]
  if (se < 60 || sf >= se * 0.92) return false
  const ratio = sf / Math.max(1, se)
  if (ratio < 0.35) return false
  const dr = Math.abs(f[fk] - e[ek] * ratio)
  const dg = Math.abs(f[fk + 1] - e[ek + 1] * ratio)
  const db = Math.abs(f[fk + 2] - e[ek + 2] * ratio)
  return (dr + dg + db) < 22
}

function solve3x3(A) {
  const M = A.map(row => [...row])
  for (let i = 0; i < 3; i++) {
    let p = i
    for (let k = i + 1; k < 3; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k
    if (Math.abs(M[p][i]) < 1e-12) return null
    if (p !== i) [M[i], M[p]] = [M[p], M[i]]
    const diag = M[i][i]
    for (let k = i + 1; k < 3; k++) {
      const f = M[k][i] / diag
      for (let j = i; j < 4; j++) M[k][j] -= f * M[i][j]
    }
  }
  const x = [0, 0, 0]
  for (let i = 2; i >= 0; i--) {
    let s = M[i][3]
    for (let j = i + 1; j < 3; j++) s -= M[i][j] * x[j]
    x[i] = s / M[i][i]
  }
  return x.every(Number.isFinite) ? x : null
}

/**
 * Measure per-frame optical rim radius directly from an RGBA frame & static empty scene.
 *
 * @param {Uint8ClampedArray|Uint8Array} frameRgba - Full/native RGBA frame (W * H * 4)
 * @param {Uint8ClampedArray|Uint8Array} emptyRgba - Static background RGBA (W * H * 4)
 * @param {number} W - Width of frameRgba
 * @param {number} H - Height of frameRgba
 * @param {{x:number, y:number, r:number}} ptWork - Tracked center in work-res coords (e.g. 640x400)
 * @param {object} opts - { pixelScale: k, velocityWork: [vx, vy] }
 */
export function measureFrameOpticalRadius(frameRgba, emptyRgba, W, H, ptWork, opts = {}) {
  const cfg = { ...OPTICAL_RADIUS_DEFAULTS, ...opts }
  const k = Number(opts.pixelScale ?? 1.0)
  const missing = (provenance, occluded = true, extra = {}) => ({
    r_px: null,
    center_optical_px: null,
    pixel_scale: k,
    quality: 0,
    fit_residual_px: null,
    n_inliers: 0,
    n_spokes_tested: 0,
    speed_native_px: 0,
    blur_filtered: false,
    occluded,
    measured: false,
    provenance,
    ...extra,
  })

  if (!frameRgba || !emptyRgba || !ptWork || !Number.isFinite(ptWork.x) || !Number.isFinite(ptWork.y) || !Number.isFinite(ptWork.r) || ptWork.r <= 0) {
    return missing('missing_invalid_input', true)
  }

  const nx = (ptWork.x + 0.5) * k - 0.5
  const ny = (ptWork.y + 0.5) * k - 0.5
  const nr0 = ptWork.r * k
  const pad = Math.max(4, Math.ceil(nr0 * 1.45) + 3)
  if (nx < pad || ny < pad || nx > W - 1 - pad || ny > H - 1 - pad) {
    return missing('missing_border_occluded', true)
  }

  // Velocity vector in native pixels/frame (for transverse motion-blur filtering)
  const vWork = opts.velocityWork ?? [0, 0]
  const vx = (Number(vWork[0]) || 0) * k
  const vy = (Number(vWork[1]) || 0) * k
  const speed = Math.hypot(vx, vy)
  const blurFiltered = speed > cfg.blurSpeedRatio * nr0
  const vHat = blurFiltered ? [vx / speed, vy / speed] : [1, 0]

  const spokesAll = getSpokes(cfg.nSpokes)
  const activeSpokes = blurFiltered
    ? spokesAll.filter(([a, b]) => Math.abs(a * vHat[0] + b * vHat[1]) <= cfg.blurCosMax)
    : spokesAll

  const own = (px, py) => {
    const i = Math.floor(px), j = Math.floor(py), u = px - i, v = py - j
    if (i < 0 || j < 0 || i + 1 >= W || j + 1 >= H) return NaN
    let s = 0
    const coords = [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]
    for (let m = 0; m < 4; m++) {
      const idx = 4 * ((j + coords[m][1]) * W + (i + coords[m][0]))
      s += coords[m][2] * (isShadow(frameRgba, idx, emptyRgba, idx) ? 0 : Math.min(130, colorFar(frameRgba, idx, emptyRgba, idx)))
    }
    return s
  }

  let c = { x: nx, y: ny, r: nr0 }
  let bestFit = null
  const nTested = activeSpokes.length

  for (let round = 0; round < 4; round++) {
    const pts = []
    const lo = Math.max(1.5, c.r - Math.max(4.0, 0.42 * c.r))
    const hi = c.r + Math.max(4.0, 0.42 * c.r)
    for (let sIdx = 0; sIdx < activeSpokes.length; sIdx++) {
      const [a, b, th] = activeSpokes[sIdx]
      const vals = []
      for (let u = hi; u >= lo; u -= 0.5) vals.push(own(c.x + u * a, c.y + u * b))
      if (vals.some(Number.isNaN)) continue
      const tailN = Math.min(5, vals.length)
      let deep = 0
      for (let t = vals.length - tailN; t < vals.length; t++) deep += vals[t]
      deep /= tailN
      if (deep < cfg.minContrast) continue
      // Outer region must be substantially closer to background than ball interior (prevents plank bleed!)
      const outerMean = (vals[0] + vals[1] + (vals[2] ?? vals[1])) / 3
      if (outerMean > 0.45 * deep) continue
      const half = outerMean + 0.5 * (deep - outerMean)
      let hitK = -1
      for (let t = 1; t < vals.length; t++) {
        if (vals[t] >= half && (vals[t + 1] ?? vals[t]) >= half) { hitK = t; break }
      }
      if (hitK < 1) continue
      const frac = (half - vals[hitK - 1]) / Math.max(1e-6, vals[hitK] - vals[hitK - 1])
      const uEdge = hi - 0.5 * (hitK - 1 + Math.max(0, Math.min(1, frac)))
      pts.push({ x: c.x + uEdge * a, y: c.y + uEdge * b, a, b, th })
    }
    const needInliers = blurFiltered ? cfg.minBlurInliers : cfg.minInliers
    if (pts.length < needInliers) break

    let q = { ...c }
    let res = []
    for (let it = 0; it < 12; it++) {
      const D = pts.map(p => {
        const dx = p.x - q.x, dy = p.y - q.y, l = Math.hypot(dx, dy) || 1
        return [dx / l, dy / l, l - q.r]
      })
      res = D.map(d => d[2])
      const usual = Math.max(0.25, 1.48 * median(res.map(Math.abs)))
      const A = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
      for (let m = 0; m < D.length; m++) {
        const [jx, jy, e] = D[m]
        const t = e / (3.0 * usual)
        if (Math.abs(t) >= 1.0) continue
        const w = (1 - t * t) ** 2
        const J = [jx, jy, 1.0]
        for (let r = 0; r < 3; r++) {
          for (let col = 0; col < 3; col++) A[r][col] += w * J[r] * J[col]
          A[r][3] += w * J[r] * e
        }
      }
      for (let r = 0; r < 3; r++) A[r][r] += 1e-6
      const step = solve3x3(A)
      if (!step) break
      q = { x: q.x + step[0], y: q.y + step[1], r: q.r + step[2] }
      if (Math.abs(step[0]) + Math.abs(step[1]) + Math.abs(step[2]) < 0.004) break
    }

    const tol = 0.8 + 0.03 * q.r
    const inliers = []
    let s2 = 0
    for (let m = 0; m < pts.length; m++) {
      const e = Math.abs(res[m])
      if (Number.isFinite(e) && e < tol) {
        inliers.push(pts[m])
        s2 += e * e
      }
    }
    if (Math.hypot(q.x - nx, q.y - ny) > 0.60 * nr0 || q.r < 0.55 * nr0 || q.r > 1.65 * nr0) break
    const rmsIn = inliers.length > 0 ? Math.sqrt(s2 / inliers.length) : Infinity
    const quality = nTested > 0 ? inliers.length / nTested : 0
    const done = Math.hypot(q.x - c.x, q.y - c.y) < 0.05 && Math.abs(q.r - c.r) < 0.03
    c = q
    bestFit = { q, inliers, rmsIn, quality }
    if (done && round >= 1) break
  }

  if (!bestFit) {
    return missing('missing_rim_fit_failed', true, { n_spokes_tested: nTested, speed_native_px: Number(speed.toFixed(2)), blur_filtered: blurFiltered })
  }

  const { q, inliers, rmsIn, quality } = bestFit
  // Check two-sided angular support (prevents 1-sided partial occlusion against a plank!)
  let sidePos = 0, sideNeg = 0
  const perp = blurFiltered ? [-vHat[1], vHat[0]] : [0, 1]
  for (const p of inliers) {
    const s = p.a * perp[0] + p.b * perp[1]
    if (s >= 0) sidePos++; else sideNeg++
  }
  const balanced = sidePos >= cfg.minSideInliers && sideNeg >= cfg.minSideInliers
  const needInliers = blurFiltered ? cfg.minBlurInliers : cfg.minInliers
  const occluded = !balanced || quality < cfg.minQuality || inliers.length < needInliers
  const highRes = !(Number.isFinite(rmsIn) && rmsIn <= cfg.maxFitResidualNativePx)

  if (occluded || highRes) {
    const prov = !balanced ? 'missing_one_sided_occluded' : highRes ? 'missing_high_fit_residual' : 'missing_low_quality'
    return missing(prov, occluded, {
      quality: Number(quality.toFixed(3)),
      fit_residual_px: Number.isFinite(rmsIn) ? Number(rmsIn.toFixed(3)) : null,
      n_inliers: inliers.length,
      n_spokes_tested: nTested,
      speed_native_px: Number(speed.toFixed(2)),
      blur_filtered: blurFiltered,
    })
  }

  return {
    r_px: Number((q.r / k).toFixed(4)),
    center_optical_px: [Number(((q.x + 0.5) / k - 0.5).toFixed(3)), Number(((q.y + 0.5) / k - 0.5).toFixed(3))],
    pixel_scale: k,
    quality: Number(quality.toFixed(3)),
    fit_residual_px: Number(rmsIn.toFixed(3)),
    n_inliers: inliers.length,
    n_spokes_tested: nTested,
    speed_native_px: Number(speed.toFixed(2)),
    blur_filtered: blurFiltered,
    occluded: false,
    measured: true,
    provenance: k > 1.2 ? 'rim_fullres' : 'rim_workres',
  }
}

/**
 * Compute per-frame velocities in work-res coords and extract separate `optical` measurements
 * across all tracked frames from a frame accessor `getFrame(i) -> Promise<Uint8ClampedArray>|Uint8ClampedArray`.
 * Leaves `points[i].r` untouched (center-tracking radius preserved!) and returns `opticalList`.
 */
export async function extractOpticalRadiiSequence(points, getFrame, emptyRgba, W, H, opts = {}) {
  const N = points.length
  const opticalList = new Array(N).fill(null)
  for (let i = 0; i < N; i++) {
    const p = points[i]
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue
    // Local velocity estimate from nearest valid neighbors within +-2 frames
    let vx = 0, vy = 0
    const prev = (i > 0 && points[i - 1]) ? points[i - 1] : (i > 1 && points[i - 2]) ? points[i - 2] : null
    const next = (i + 1 < N && points[i + 1]) ? points[i + 1] : (i + 2 < N && points[i + 2]) ? points[i + 2] : null
    if (prev && next) {
      const dt = (i + 1 < N && points[i + 1] ? 1 : 2) + (i > 0 && points[i - 1] ? 1 : 2)
      vx = (next.x - prev.x) / dt; vy = (next.y - prev.y) / dt
    } else if (next) {
      const dt = (i + 1 < N && points[i + 1]) ? 1 : 2
      vx = (next.x - p.x) / dt; vy = (next.y - p.y) / dt
    } else if (prev) {
      const dt = (i > 0 && points[i - 1]) ? 1 : 2
      vx = (p.x - prev.x) / dt; vy = (p.y - prev.y) / dt
    }
    const frameRgba = await getFrame(i)
    opticalList[i] = measureFrameOpticalRadius(frameRgba, emptyRgba, W, H, p, {
      ...opts,
      velocityWork: [vx, vy],
    })
  }
  return opticalList
}
