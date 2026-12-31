/**
 * Zero-configuration automatic video understanding & multi-explanation simulation bridge
 * for Afterimage Unified Workspace (/workspace).
 *
 * Design principles (AUTOMATIC_SETUP_FOR_NEON.md):
 *   - One local video + one plain-English question -> immediate visual future playback.
 *   - Zero hidden reliance on manual form defaults (#vidW, #vidD, #vidMass, #vidFric, etc.).
 *   - Never invents metres, mass, unseen table edges, or fake in-envelope neural inputs.
 *   - Automatically detects moving object(s), asks for 1 tap when >= 2 plausible objects move,
 *     auto-detects a candidate flat support plane when visible (honestly falling back to
 *     labelled image-space preview when no plane boundary is visible), and scans forward-only
 *     for release detection.
 *   - All video bytes stay strictly local in the browser; original-byte SHA-256 identity and
 *     per-frame source mediaTime verification are reused directly from workspace-video.js.
 */
import { watch } from './track.js'
import {
  FIXED_PREFIX_WINDOW_S,
  MIN_PREFIX_FRAMES,
  applyHomography,
  computePrefixSliceBounds,
  solveHomography,
} from './workspace-video.js'

/**
 * Motion-spaced median background frame (removes moving objects EVEN IF the object sits at rest
 * for > 50% of the clip!). Samples frames evenly by cumulative visual motion rather than raw time
 * so a long stationary resting tail contributes at most 1 sample to the median.
 */
export function computeMedianBackground(frames, W, H) {
  const n = frames.length
  if (!n) return new Uint8ClampedArray(W * H * 4)
  if (n === 1) return new Uint8ClampedArray(frames[0])

  // Compute coarse frame-to-frame motion arc length so stationary tails never dominate the median!
  const cum = new Float64Array(n)
  const stride = Math.max(16, Math.floor((W * H) / 600)) * 4
  for (let i = 1; i < n; i++) {
    const a = frames[i - 1], b = frames[i]
    let d = 0
    for (let o = 0; o < a.length; o += stride) {
      d += Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2])
    }
    cum[i] = cum[i - 1] + d
  }
  const totalMotion = cum[n - 1]
  const k = Math.min(9, n)
  const picks = []
  const usedIdx = new Set()
  for (let i = 0; i < k; i++) {
    let idx
    if (totalMotion > 100) {
      const target = (i * totalMotion) / Math.max(1, k - 1)
      idx = 0
      while (idx < n - 1 && cum[idx] < target) idx++
    } else {
      idx = Math.min(n - 1, Math.round((i * (n - 1)) / Math.max(1, k - 1)))
    }
    while (usedIdx.has(idx) && idx < n - 1) idx++
    if (!usedIdx.has(idx)) {
      usedIdx.add(idx)
      picks.push(frames[idx])
    }
  }
  const m = picks.length
  const out = new Uint8ClampedArray(W * H * 4)
  const buf = new Uint8Array(m)
  const mid = m >> 1
  const total = W * H
  for (let p = 0; p < total; p++) {
    const o = p * 4
    for (let ch = 0; ch < 3; ch++) {
      for (let j = 0; j < m; j++) buf[j] = picks[j][o + ch]
      for (let a = 1; a < m; a++) {
        const v = buf[a]
        let b = a - 1
        while (b >= 0 && buf[b] > v) { buf[b + 1] = buf[b]; b-- }
        buf[b + 1] = v
      }
      out[o + ch] = buf[mid]
    }
    out[o + 3] = 255
  }
  return out
}

/**
 * Extract moving foreground blobs on a 2x-downsampled grid for fast multi-object detection.
 */
function extractBlobsFromFrame(frame, bg, W, H, diffThresh = 58) {
  const s = 2
  const w = Math.floor(W / s), h = Math.floor(H / s)
  const mask = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    const fy = y * s
    for (let x = 0; x < w; x++) {
      const o = (fy * W + x * s) * 4
      const d = Math.abs(frame[o] - bg[o]) + Math.abs(frame[o + 1] - bg[o + 1]) + Math.abs(frame[o + 2] - bg[o + 2])
      if (d > diffThresh) mask[y * w + x] = 1
    }
  }
  const vis = new Uint8Array(w * h)
  const qx = new Int32Array(w * h)
  const qy = new Int32Array(w * h)
  const blobs = []
  const minArea = 5
  const maxArea = Math.floor(w * h * 0.14)

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x
      if (!mask[idx] || vis[idx]) continue
      let head = 0, tail = 0
      qx[tail] = x; qy[tail] = y; tail++
      vis[idx] = 1
      let sumX = 0, sumY = 0, cnt = 0
      let minX = x, maxX = x, minY = y, maxY = y
      let sumR = 0, sumG = 0, sumB = 0
      while (head < tail) {
        const cx = qx[head], cy = qy[head]; head++
        cnt++
        sumX += cx; sumY += cy
        if (cx < minX) minX = cx; if (cx > maxX) maxX = cx
        if (cy < minY) minY = cy; if (cy > maxY) maxY = cy
        const fo = (cy * s * W + cx * s) * 4
        sumR += frame[fo]; sumG += frame[fo + 1]; sumB += frame[fo + 2]
        const nbs = [[cx - 1, cy], [cx + 1, cy], [cx, cy - 1], [cx, cy + 1]]
        for (const [nx, ny] of nbs) {
          if (nx <= 0 || ny <= 0 || nx >= w - 1 || ny >= h - 1) continue
          const ni = ny * w + nx
          if (mask[ni] && !vis[ni]) {
            vis[ni] = 1
            qx[tail] = nx; qy[tail] = ny; tail++
          }
        }
      }
      if (cnt >= minArea && cnt <= maxArea) {
        blobs.push({
          cx: (sumX / cnt) * s,
          cy: (sumY / cnt) * s,
          r: Math.max(5, Math.sqrt((cnt * s * s) / Math.PI)),
          areaPx: cnt * s * s,
          bbox: [minX * s, minY * s, (maxX + 1) * s, (maxY + 1) * s],
          rgb: [sumR / cnt, sumG / cnt, sumB / cnt],
        })
      }
    }
  }
  blobs.sort((a, b) => b.areaPx - a.areaPx)
  return blobs.slice(0, 8)
}

/**
 * Automatically detect moving object candidate tracks across the clip and flag genuine
 * multi-object ambiguity (when >= 2 distinct objects move significantly).
 */
export function detectMovingCandidates(decoded, emptyBg = null) {
  const { frames, timestamps, W, H } = decoded
  const bg = emptyBg || computeMedianBackground(frames, W, H)
  const n = frames.length
  const step = Math.max(1, Math.floor(n / 22))
  const sampleIndices = []
  for (let i = 0; i < n; i += step) sampleIndices.push(i)
  if (sampleIndices.at(-1) !== n - 1) sampleIndices.push(n - 1)

  const tracks = []
  const maxStep = Math.max(40, 0.22 * Math.hypot(W, H))

  for (const fi of sampleIndices) {
    const blobs = extractBlobsFromFrame(frames[fi], bg, W, H, 58)
    const used = new Set()
    for (const tr of tracks) {
      const last = tr.obs.at(-1)
      if (fi - last.i > step * 3) continue
      let bestIdx = -1, bestScore = 1e9
      for (let bi = 0; bi < blobs.length; bi++) {
        if (used.has(bi)) continue
        const b = blobs[bi]
        const dist = Math.hypot(b.cx - last.cx, b.cy - last.cy)
        if (dist > maxStep) continue
        const colDist = Math.hypot(b.rgb[0] - last.rgb[0], b.rgb[1] - last.rgb[1], b.rgb[2] - last.rgb[2])
        const score = dist + 0.35 * colDist
        if (score < bestScore) { bestScore = score; bestIdx = bi }
      }
      if (bestIdx >= 0) {
        used.add(bestIdx)
        tr.obs.push({ i: fi, t: timestamps[fi], ...blobs[bestIdx] })
      }
    }
    for (let bi = 0; bi < blobs.length; bi++) {
      if (used.has(bi)) continue
      tracks.push({ id: tracks.length, obs: [{ i: fi, t: timestamps[fi], ...blobs[bi] }] })
    }
  }

  const minTravelPx = Math.max(18, 0.045 * W)
  const valid = []
  for (const tr of tracks) {
    if (tr.obs.length < 4) continue
    let pathLen = 0
    for (let k = 1; k < tr.obs.length; k++) {
      pathLen += Math.hypot(tr.obs[k].cx - tr.obs[k - 1].cx, tr.obs[k].cy - tr.obs[k - 1].cy)
    }
    const netDisp = Math.hypot(tr.obs.at(-1).cx - tr.obs[0].cx, tr.obs.at(-1).cy - tr.obs[0].cy)
    if (netDisp < minTravelPx && pathLen < minTravelPx * 1.4) continue
    const first = tr.obs[0]
    const medR = tr.obs.reduce((a, o) => a + o.r, 0) / tr.obs.length
    valid.push({
      id: valid.length + 1,
      seed: { i: first.i, x: first.cx, y: first.cy },
      firstFrameIdx: first.i,
      cx: first.cx,
      cy: first.cy,
      radiusPx: Number(medR.toFixed(1)),
      netDispPx: Number(netDisp.toFixed(1)),
      pathLenPx: Number(pathLen.toFixed(1)),
      obs: tr.obs,
    })
  }
  valid.sort((a, b) => b.netDispPx - a.netDispPx)

  if (!valid.length) {
    return { status: 'no_object', bg, candidates: [] }
  }

  // Filter genuinely distinct secondary candidates (spatial separation >= max(24 px, 2.2 * (r0 + r1)))
  const primary = valid[0]
  const distinct = [primary]
  for (let k = 1; k < valid.length; k++) {
    const c = valid[k]
    if (c.netDispPx < 0.28 * primary.netDispPx) continue
    let sepSum = 0, sepCnt = 0
    for (const o1 of c.obs) {
      const match = primary.obs.find(o0 => Math.abs(o0.i - o1.i) <= step)
      if (match) {
        sepSum += Math.hypot(o1.cx - match.cx, o1.cy - match.cy)
        sepCnt++
      }
    }
    const avgSep = sepCnt > 0 ? sepSum / sepCnt : Math.hypot(c.cx - primary.cx, c.cy - primary.cy)
    if (avgSep >= Math.max(24, 2.2 * (primary.radiusPx + c.radiusPx))) {
      distinct.push({ ...c, id: distinct.length + 1 })
    }
  }

  if (distinct.length >= 2) {
    return {
      status: 'ambiguous_object',
      bg,
      candidates: distinct.slice(0, 4),
      reason: `${distinct.length} clearly moving objects detected — tap the one you want to simulate.`,
    }
  }

  return {
    status: 'ok',
    bg,
    selected: primary,
    candidates: [primary],
  }
}

/**
 * Forward-only release frame detection from a sequence of tracked pixel positions & timestamps.
 * Never looks ahead past the detected release onset (safe for blind Clip 2 prefix scans!).
 */
export function detectReleaseIndexForward(points, timestamps) {
  const n = Math.min(points.length, timestamps.length)
  if (n < 4) return 0
  // Compute forward per-step speeds (px/s)
  const speeds = new Array(n).fill(0)
  for (let i = 1; i < n; i++) {
    const p0 = points[i - 1], p1 = points[i]
    const dt = Number(timestamps[i]) - Number(timestamps[i - 1])
    if (p0 && p1 && dt > 1e-4) {
      speeds[i] = Math.hypot(p1.x - p0.x, p1.y - p0.y) / dt
    }
  }
  // If already moving briskly right at the start (frames 1 & 2), release is frame 0!
  const firstValid = points.findIndex(Boolean)
  if (firstValid < 0) return 0
  if (firstValid + 2 < n && speeds[firstValid + 1] > 40 && speeds[firstValid + 2] > 40) {
    return firstValid
  }
  // Otherwise scan forward for first sustained motion onset (2 consecutive frames > 40 px/s)
  for (let i = Math.max(1, firstValid + 1); i < n - 1; i++) {
    if (speeds[i] > 40 && speeds[i + 1] > 40) {
      return Math.max(firstValid, i - 1)
    }
  }
  return firstValid
}

/**
 * 2D Convex Hull (Andrew's monotone chain) returning CCW vertices.
 */
function convexHull2D(pts) {
  if (pts.length <= 3) return pts.slice()
  const sorted = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lo = []
  for (const p of sorted) {
    while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop()
    lo.push(p)
  }
  const hi = []
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i]
    while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop()
    hi.push(p)
  }
  lo.pop(); hi.pop()
  return lo.concat(hi)
}

function polyArea(pts) {
  let a = 0
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length]
    a += p[0] * q[1] - q[0] * p[1]
  }
  return Math.abs(a) * 0.5
}

function pointInConvexQuad(pt, quad) {
  let pos = 0, neg = 0
  for (let i = 0; i < 4; i++) {
    const a = quad[i], b = quad[(i + 1) % 4]
    const c = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
    if (c > 1e-4) pos++
    else if (c < -1e-4) neg++
  }
  return pos === 0 || neg === 0
}

/**
 * Find the maximum-area inscribed 4-vertex quadrilateral from a convex hull, ordered TL -> TR -> BR -> BL.
 */
function maxAreaQuadFromHull(hull) {
  const m = hull.length
  if (m < 4) return null
  // Reduce very dense hulls slightly if needed (keeps exact extremum corners!)
  const H = m > 48
    ? Array.from({ length: 48 }, (_, i) => hull[Math.floor((i * m) / 48)])
    : hull
  const n = H.length
  const triArea = (a, b, c) => Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 0.5

  let bestArea = -1
  let best = null
  for (let i = 0; i < n; i++) {
    for (let k = i + 2; k < n; k++) {
      if (i === 0 && k === n - 1) continue
      let bestJ = i + 1, maxA1 = -1
      for (let j = i + 1; j < k; j++) {
        const a1 = triArea(H[i], H[j], H[k])
        if (a1 > maxA1) { maxA1 = a1; bestJ = j }
      }
      let bestL = (k + 1) % n, maxA2 = -1
      for (let l = k + 1; l < i + n; l++) {
        const li = l % n
        const a2 = triArea(H[k], H[li], H[i])
        if (a2 > maxA2) { maxA2 = a2; bestL = li }
      }
      if (maxA1 + maxA2 > bestArea) {
        bestArea = maxA1 + maxA2
        best = [H[i], H[bestJ], H[k], H[bestL]]
      }
    }
  }
  if (!best) return null

  // Order clockwise starting at top-left (TL, TR, BR, BL)
  const cx = best.reduce((s, p) => s + p[0], 0) / 4
  const cy = best.reduce((s, p) => s + p[1], 0) / 4
  best.sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx))
  // Pick top-left as vertex with minimum (x + 1.3*y)
  let tlIdx = 0, tlScore = 1e9
  for (let i = 0; i < 4; i++) {
    const sc = best[i][0] + 1.3 * best[i][1]
    if (sc < tlScore) { tlScore = sc; tlIdx = i }
  }
  return [0, 1, 2, 3].map(k => best[(tlIdx + k) % 4])
}

/**
 * Automatically detect a flat quadrilateral support plane enclosing the tracked trajectory.
 *
 * CRITICAL HONESTY INVARIANT:
 *   - NEVER invents physical metres (never assumes 6 x 4 m!).
 *   - When a crisp quad is detected, returns `mode: 'plane_relative'` mapping the detected quad
 *     to normalized table coordinates [0..1] x [0..aspectEst].
 *   - When no clean surface boundary is visible, returns `mode: 'image_relative'` honestly.
 */
export function detectSupportPlaneQuad(bgRgba, W, H, trackPx) {
  const imageFallback = (reason) => ({
    mode: 'image_relative',
    scaleKnown: false,
    units: 'frame_fraction',
    cornersPx: null,
    widthUnits: 1.0,
    depthUnits: Number((H / Math.max(1, W)).toFixed(4)),
    aspectEst: Number((H / Math.max(1, W)).toFixed(4)),
    H_px_to_plane: [1 / W, 0, 0, 0, 1 / W, 0, 0, 0, 1],
    H_plane_to_px: [W, 0, 0, 0, W, 0, 0, 0, 1],
    reason,
  })

  if (!bgRgba || !Array.isArray(trackPx) || trackPx.length < 4) {
    return imageFallback('Insufficient track samples to estimate support plane.')
  }

  // Sample background colors from spatially distinct track points AND perpendicular offsets (±20 px)
  // so a sliding object that comes to rest for the second half of the clip NEVER contaminates surface color!
  const samplePts = []
  let lastPt = null
  for (let i = 0; i < trackPx.length; i++) {
    const pt = trackPx[i]
    if (!lastPt || Math.hypot(pt[0] - lastPt[0], pt[1] - lastPt[1]) >= 10) {
      samplePts.push(pt)
      lastPt = pt
    }
  }
  const colorSeeds = []
  for (let i = 0; i < samplePts.length; i++) {
    const [px, py] = samplePts[i]
    colorSeeds.push([px, py])
    const prev = samplePts[Math.max(0, i - 1)]
    const next = samplePts[Math.min(samplePts.length - 1, i + 1)]
    const dx = next[0] - prev[0], dy = next[1] - prev[1]
    const len = Math.hypot(dx, dy)
    if (len > 1) {
      const nx = -dy / len, ny = dx / len
      for (const off of [-22, 22]) {
        const ox = px + nx * off, oy = py + ny * off
        if (ox >= 4 && ox < W - 4 && oy >= 4 && oy < H - 4) colorSeeds.push([ox, oy])
      }
    }
  }
  const rs = [], gs = [], bs = []
  for (const [px, py] of colorSeeds) {
    const ix = Math.max(0, Math.min(W - 1, Math.round(px)))
    const iy = Math.max(0, Math.min(H - 1, Math.round(py)))
    const o = (iy * W + ix) * 4
    rs.push(bgRgba[o]); gs.push(bgRgba[o + 1]); bs.push(bgRgba[o + 2])
  }
  const med = arr => { const s = arr.slice().sort((a, b) => a - b); return s[s.length >> 1] }
  const sr = med(rs), sg = med(gs), sb = med(bs)
  const dists = rs.map((r, i) => Math.abs(r - sr) + Math.abs(gs[i] - sg) + Math.abs(bs[i] - sb)).sort((a, b) => a - b)
  const p80 = dists[Math.min(dists.length - 1, Math.floor(dists.length * 0.8))] || 12
  const tol = Math.max(58, Math.min(96, p80 * 2.8 + 44))

  // Flood-fill connected surface pixels on a 2x-downsampled grid seeded from clean surface points.
  // Allow bridging 1-cell (2 px) thin surface lines/wood grain/grid markings without crossing true edges!
  const s = 2
  const w = Math.floor(W / s), h = Math.floor(H / s)
  const vis = new Uint8Array(w * h)
  const qx = new Int32Array(w * h)
  const qy = new Int32Array(w * h)
  let head = 0, tail = 0
  const isSurf = (x, y) => {
    const o = (y * s * W + x * s) * 4
    return (Math.abs(bgRgba[o] - sr) + Math.abs(bgRgba[o + 1] - sg) + Math.abs(bgRgba[o + 2] - sb)) <= tol
  }
  for (const [px, py] of colorSeeds) {
    const gx = Math.max(0, Math.min(w - 1, Math.round(px / s)))
    const gy = Math.max(0, Math.min(h - 1, Math.round(py / s)))
    const idx = gy * w + gx
    if (!vis[idx] && isSurf(gx, gy)) {
      vis[idx] = 1
      qx[tail] = gx; qy[tail] = gy; tail++
    }
  }
  const boundaryPts = []
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]]
  while (head < tail) {
    const cx = qx[head], cy = qy[head]; head++
    let isEdge = (cx === 0 || cy === 0 || cx === w - 1 || cy === h - 1)
    for (const [dx, dy] of dirs) {
      const nx = cx + dx, ny = cy + dy
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
      const ni = ny * w + nx
      if (isSurf(nx, ny)) {
        if (!vis[ni]) { vis[ni] = 1; qx[tail] = nx; qy[tail] = ny; tail++ }
      } else {
        // Bridge 1-cell thin surface markings (e.g. faint grid lines or seams) if the surface continues right across
        const jx = cx + dx * 2, jy = cy + dy * 2
        if (jx >= 0 && jy >= 0 && jx < w && jy < h && isSurf(jx, jy)) {
          const ji = jy * w + jx
          if (!vis[ji]) { vis[ji] = 1; qx[tail] = jx; qy[tail] = jy; tail++ }
        } else {
          isEdge = true
        }
      }
    }
    if (isEdge) boundaryPts.push([cx * s + 0.5, cy * s + 0.5])
  }

  const surfAreaPx = tail * s * s
  const imgArea = W * H
  const areaFrac = surfAreaPx / Math.max(1, imgArea)
  if (areaFrac < 0.06 || areaFrac > 0.96 || boundaryPts.length < 16) {
    return imageFallback(
      areaFrac > 0.96
        ? 'Surface fills the entire frame with no visible outer table edges; using relative image-space preview.'
        : 'Could not isolate a distinct flat surface boundary; using relative image-space preview.'
    )
  }

  const hull = convexHull2D(boundaryPts)
  const quad = maxAreaQuadFromHull(hull)
  if (!quad) return imageFallback('Could not fit a clean 4-corner surface quad.')

  const qArea = polyArea(quad)
  const fillRatio = surfAreaPx / Math.max(1, qArea)
  if (fillRatio < 0.72 || qArea < 0.06 * imgArea) {
    return imageFallback('Detected surface shape is not a clean rectangle; using relative image-space preview.')
  }

  // Verify >= 90% of tracked points lie inside the detected quad
  let inside = 0
  for (const pt of trackPx) if (pointInConvexQuad(pt, quad)) inside++
  if (inside / trackPx.length < 0.90) {
    return imageFallback('Tracked motion extends beyond candidate surface quad; using relative image-space preview.')
  }

  // Estimate foreshortened visual aspect ratio (explicitly relative, NEVER metres!)
  const topW = Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1])
  const botW = Math.hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1])
  const leftH = Math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1])
  const rightH = Math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1])
  const avgW = Math.max(10, 0.5 * (topW + botW))
  const avgH = Math.max(10, 0.5 * (leftH + rightH))
  // Perspective foreshortening correction factor: when top edge is narrower than bottom edge,
  // depth is foreshortened relative to width, so compensate mildly without claiming metric calibration!
  const perspBoost = Math.max(1.0, Math.min(1.85, botW / Math.max(10, topW)))
  const aspectEst = Number(Math.max(0.4, Math.min(1.6, (avgH / avgW) * Math.sqrt(perspBoost))).toFixed(4))

  const dstPlane = [[0, 0], [1.0, 0], [1.0, aspectEst], [0, aspectEst]]
  const H_px_to_plane = solveHomography(quad, dstPlane)
  const H_plane_to_px = solveHomography(dstPlane, quad)

  return {
    mode: 'plane_relative',
    scaleKnown: false,
    units: 'table_width_fraction',
    cornersPx: quad.map(p => [Number(p[0].toFixed(1)), Number(p[1].toFixed(1))]),
    widthUnits: 1.0,
    depthUnits: aspectEst,
    aspectEst,
    areaFraction: Number(areaFrac.toFixed(3)),
    fillRatio: Number(fillRatio.toFixed(3)),
    H_px_to_plane,
    H_plane_to_px,
    reason: `Automatically detected flat support plane (${Math.round(areaFrac * 100)}% of frame, relative scale — metres not assumed).`,
  }
}

/**
 * Full automatic single-video analysis:
 *   1. Detect moving object(s) & flag multi-object ambiguity (requests 1 tap if ambiguous).
 *   2. Track object across the video & scan forward-only for release onset.
 *   3. Auto-detect support plane quad (or fall back honestly to image-space preview).
 *   4. Project tracked path into relative plane (or calibrated metres ONLY if explicitly provided!).
 *   5. Estimate launch velocity strictly from fixed 0.25 s release prefix.
 */
export async function analyzeVideoAutomatic(decoded, { selectedSeed = null, explicitCalib = null } = {}) {
  const { frames, timestamps, W, H } = decoded

  // Verify per-frame launch timing (reuse same strict PTS discipline!)
  if (Array.isArray(decoded.missingSourcePtsIndices) && decoded.missingSourcePtsIndices.length > 0) {
    const firstMissing = decoded.missingSourcePtsIndices[0]
    if (firstMissing <= 8) {
      throw Error(
        `Missing verified source presentation timestamp on launch frame #${firstMissing + 1}. ` +
        `Use a standard >= 20 fps MP4/WebM recording or open Advanced inspector to enter velocity manually.`
      )
    }
  }

  const candRes = detectMovingCandidates(decoded)
  if (candRes.status === 'no_object') {
    throw Error('No clearly moving object detected in this video. Check that the camera is steady and the object contrasts with the surface.')
  }
  if (candRes.status === 'ambiguous_object' && !selectedSeed) {
    return {
      status: 'ambiguous_object',
      bg: candRes.bg,
      candidates: candRes.candidates,
      reason: candRes.reason,
    }
  }

  const seedObj = selectedSeed || candRes.selected.seed
  const got = await watch(async i => frames[i], frames.length, W, H, {
    at: { i: seedObj.i ?? 0, x: seedObj.x, y: seedObj.y },
    empty: candRes.bg,
    tell: () => {},
  })
  if (!got || !Array.isArray(got.points)) {
    throw Error('Could not track the selected object cleanly across the video.')
  }

  const releaseIdx = detectReleaseIndexForward(got.points, timestamps)
  const tRelease = Number(timestamps[releaseIdx])
  const { cutoffIdx } = computePrefixSliceBounds(timestamps, releaseIdx, FIXED_PREFIX_WINDOW_S)

  // Extract valid tracked pixel points from releaseIdx onward
  const trackedPx = []
  const trackedTs = []
  for (let i = releaseIdx; i < got.points.length; i++) {
    const p = got.points[i]
    if (!p) continue
    trackedPx.push([p.x, p.y])
    trackedTs.push(Number((Number(timestamps[i]) - tRelease).toFixed(4)))
  }
  if (trackedPx.length < 10) {
    throw Error(`Track too short (${trackedPx.length} frames after release). Record at >= 20 fps with an unobstructed view.`)
  }

  // Enforce >= MIN_PREFIX_FRAMES inside fixed 0.25 s release prefix (same low-FPS honesty!)
  const prefixPtsCount = trackedTs.filter(t => t <= FIXED_PREFIX_WINDOW_S + 1e-6).length
  if (prefixPtsCount < MIN_PREFIX_FRAMES) {
    throw Error(
      `Low source FPS: only ${prefixPtsCount} tracked frames inside the 0.25 s release window (minimum ${MIN_PREFIX_FRAMES}). ` +
      `Record at >= 20 fps or open Advanced inspector.`
    )
  }

  // Support plane: use explicit metric calibration ONLY if the user supplied one; otherwise auto-detect relative plane!
  let plane
  if (explicitCalib && explicitCalib.H_px_to_m && explicitCalib.H_m_to_px) {
    plane = {
      mode: 'calibrated_metric',
      scaleKnown: true,
      units: 'meters',
      cornersPx: explicitCalib.cornersPx,
      widthUnits: explicitCalib.widthM,
      depthUnits: explicitCalib.depthM,
      aspectEst: Number((explicitCalib.depthM / Math.max(1e-4, explicitCalib.widthM)).toFixed(4)),
      H_px_to_plane: explicitCalib.H_px_to_m,
      H_plane_to_px: explicitCalib.H_m_to_px,
      reason: `Calibrated metric surface (${explicitCalib.widthM.toFixed(2)} x ${explicitCalib.depthM.toFixed(2)} m).`,
    }
  } else {
    plane = detectSupportPlaneQuad(candRes.bg, W, H, trackedPx)
  }

  // Project tracked path into plane coordinates (relative table units OR calibrated metres)
  const planePtsXZ = []
  const validTs = []
  const validPx = []
  for (let i = 0; i < trackedPx.length; i++) {
    const wp = applyHomography(plane.H_px_to_plane, trackedPx[i])
    if (!wp || !Number.isFinite(wp[0]) || !Number.isFinite(wp[1])) continue
    planePtsXZ.push([Number(wp[0].toFixed(5)), Number(wp[1].toFixed(5))])
    validTs.push(trackedTs[i])
    validPx.push(trackedPx[i])
  }

  // Estimate initial launch velocity STRICTLY from fixed 0.25 s release prefix!
  const pIdx = []
  for (let i = 0; i < validTs.length; i++) {
    if (validTs[i] <= FIXED_PREFIX_WINDOW_S + 1e-6) pIdx.push(i)
    else break
  }
  if (pIdx.length < MIN_PREFIX_FRAMES) {
    throw Error(`Insufficient projected prefix samples (${pIdx.length} < ${MIN_PREFIX_FRAMES}).`)
  }
  const nP = pIdx.length
  const meanT = pIdx.reduce((s, i) => s + validTs[i], 0) / nP
  const meanX = pIdx.reduce((s, i) => s + planePtsXZ[i][0], 0) / nP
  const meanZ = pIdx.reduce((s, i) => s + planePtsXZ[i][1], 0) / nP
  let sTT = 0, sTX = 0, sTZ = 0
  for (const i of pIdx) {
    const dt = validTs[i] - meanT
    sTT += dt * dt
    sTX += dt * (planePtsXZ[i][0] - meanX)
    sTZ += dt * (planePtsXZ[i][1] - meanZ)
  }
  const rawVx = sTX / Math.max(1e-7, sTT)
  const rawVz = sTZ / Math.max(1e-7, sTT)
  const x0 = meanX - rawVx * meanT
  const z0 = meanZ - rawVz * meanT
  const prefixCutoffS = validTs[pIdx.at(-1)]

  return {
    status: 'ok',
    bg: candRes.bg,
    candidates: candRes.candidates,
    selectedSeed: seedObj,
    releaseIdx,
    cutoffIdx,
    tRelease,
    prefixCutoffS,
    plane,
    trackedPx: validPx,
    trackedPlaneXZ: planePtsXZ,
    timestamps: validTs,
    durationS: Number((validTs.at(-1) - validTs[0]).toFixed(4)),
    startPlaneXZ: [Number(x0.toFixed(5)), Number(z0.toFixed(5))],
    rawPrefixVelXZ: [Number(rawVx.toFixed(5)), Number(rawVz.toFixed(5))],
    prefixFramesUsed: nP,
    contentSha256: decoded.contentSha256,
  }
}

/**
 * Strictly CAUSAL forward-only blind prefix tracker for an optional 2nd video.
 *
 * CAUSAL ACCESS INVARIANT:
 *   - Reads `frames[i]` strictly ONE frame at a time starting from i = 0.
 *   - Once release onset is detected, computes `cutoffIdx` (releaseIdx + 0.25 s) and STOPS
 *     immediately at `i === cutoffIdx`.
 *   - Physically NEVER accesses `frames[j]` for any `j > cutoffIdx` (enforced by instrumented
 *     throwing-reader tests!).
 */
export async function trackAutoPrefixBlind(decoded2, plane, emptyBg, { selectedSeed = null } = {}) {
  const { frames, timestamps, W, H } = decoded2
  if (!frames || !timestamps || frames.length < MIN_PREFIX_FRAMES) {
    throw Error(`Clip 2 has fewer than ${MIN_PREFIX_FRAMES} frames.`)
  }
  if (Array.isArray(decoded2.missingSourcePtsIndices) && decoded2.missingSourcePtsIndices.length > 0) {
    const firstMissing = decoded2.missingSourcePtsIndices[0]
    if (firstMissing <= 8) {
      throw Error(`Clip 2 is missing a verified source timestamp on frame #${firstMissing + 1}.`)
    }
  }

  // Strictly causal scan cap (only used if object stays stationary past t=0; stopped immediately once cutoffIdx is known!)
  const maxWaitS = 0.85
  const tStart0 = Number(timestamps[0])
  let releaseIdx = null
  let cutoffIdx = null
  let maxFrameIndexRead = -1

  const causalFrames = []
  const causalPoints = [] // pixel centroids detected causally frame-by-frame
  let lastPt = selectedSeed ? { x: selectedSeed.x, y: selectedSeed.y } : null
  const maxStepPx = Math.max(45, 0.22 * Math.hypot(W, H))

  // Causal single-frame blob tracker using ONLY emptyBg (zero future frames read!)
  for (let i = 0; i < frames.length; i++) {
    if (cutoffIdx !== null && i > cutoffIdx) break
    const tCur = Number(timestamps[i])
    if (releaseIdx === null && (tCur - tStart0) > maxWaitS && i >= MIN_PREFIX_FRAMES) {
      // No delayed launch detected inside opening window; treat frame 0 as release and stop cleanly!
      releaseIdx = 0
      cutoffIdx = computePrefixSliceBounds(timestamps, 0, FIXED_PREFIX_WINDOW_S).cutoffIdx
      if (i > cutoffIdx) break
    }

    const fr = frames[i]
    maxFrameIndexRead = i
    causalFrames.push(fr)

    let pt = null
    if (emptyBg) {
      const blobs = extractBlobsFromFrame(fr, emptyBg, W, H, 50)
      if (blobs.length) {
        if (lastPt) {
          let best = null, bestD = 1e9
          for (const b of blobs) {
            const d = Math.hypot(b.cx - lastPt.x, b.cy - lastPt.y)
            if (d < bestD && d <= maxStepPx) { bestD = d; best = b }
          }
          if (best) pt = { x: best.cx, y: best.cy }
        } else {
          pt = { x: blobs[0].cx, y: blobs[0].cy }
        }
      }
    }
    if (pt) lastPt = pt
    causalPoints.push(pt)

    // Causally decide release onset as soon as 2 consecutive moving steps (> 40 px/s) are observed!
    if (releaseIdx === null && i >= 2) {
      const p0 = causalPoints[i - 2], p1 = causalPoints[i - 1], p2 = causalPoints[i]
      const dt1 = Number(timestamps[i - 1]) - Number(timestamps[i - 2])
      const dt2 = Number(timestamps[i]) - Number(timestamps[i - 1])
      if (p0 && p1 && p2 && dt1 > 1e-4 && dt2 > 1e-4) {
        const s1 = Math.hypot(p1.x - p0.x, p1.y - p0.y) / dt1
        const s2 = Math.hypot(p2.x - p1.x, p2.y - p1.y) / dt2
        if (s1 > 40 && s2 > 40) {
          releaseIdx = (i === 2) ? 0 : (i - 2)
          cutoffIdx = computePrefixSliceBounds(timestamps, releaseIdx, FIXED_PREFIX_WINDOW_S).cutoffIdx
          // Ensure cutoffIdx is never behind frames already read!
          if (cutoffIdx < i) cutoffIdx = i
        }
      }
    }
  }

  if (releaseIdx === null) {
    releaseIdx = 0
    cutoffIdx = computePrefixSliceBounds(timestamps, 0, FIXED_PREFIX_WINDOW_S).cutoffIdx
    // Ensure we read up to cutoffIdx if not yet reached
    for (let i = causalFrames.length; i <= cutoffIdx && i < frames.length; i++) {
      causalFrames.push(frames[i])
      maxFrameIndexRead = i
    }
  }

  // Cutoff declared strictly >= maxFrameIndexRead so EVERY accessed frame is excluded from suffix scoring!
  if (cutoffIdx < maxFrameIndexRead) cutoffIdx = maxFrameIndexRead
  const tRelease = Number(timestamps[releaseIdx])
  const prefFrames = causalFrames.slice(releaseIdx, cutoffIdx + 1)
  const prefTsAbs = timestamps.slice(releaseIdx, cutoffIdx + 1)
  if (prefFrames.length < MIN_PREFIX_FRAMES) {
    throw Error(`Low FPS in Clip 2: only ${prefFrames.length} frames in 0.25 s release prefix (min ${MIN_PREFIX_FRAMES}).`)
  }

  // Refine centroids strictly on the already-read prefix frames ONLY (zero additional frame reads!)
  const seedRel = causalPoints[releaseIdx]
    ? { i: 0, x: causalPoints[releaseIdx].x, y: causalPoints[releaseIdx].y }
    : (selectedSeed ? { i: 0, x: selectedSeed.x, y: selectedSeed.y } : null)
  const gotPref = await watch(async j => prefFrames[j], prefFrames.length, W, H, {
    at: seedRel,
    empty: emptyBg || null,
    tell: () => {},
  })

  const planePtsXZ = []
  const trackedTs = []
  const prefixPx = []
  for (let i = 0; i < gotPref.points.length; i++) {
    const p = gotPref.points[i] || causalPoints[releaseIdx + i]
    if (!p) continue
    const wp = applyHomography(plane.H_px_to_plane, [p.x, p.y])
    if (!wp || !Number.isFinite(wp[0]) || !Number.isFinite(wp[1])) continue
    planePtsXZ.push([Number(wp[0].toFixed(5)), Number(wp[1].toFixed(5))])
    trackedTs.push(Number((Number(prefTsAbs[i]) - tRelease).toFixed(4)))
    prefixPx.push([p.x, p.y])
  }
  if (planePtsXZ.length < MIN_PREFIX_FRAMES) {
    throw Error(`Clip 2 prefix rejected: only ${planePtsXZ.length} tracked detections inside 0.25 s launch window.`)
  }
  const nP = planePtsXZ.length
  const meanT = trackedTs.reduce((a, b) => a + b, 0) / nP
  const meanX = planePtsXZ.reduce((a, p) => a + p[0], 0) / nP
  const meanZ = planePtsXZ.reduce((a, p) => a + p[1], 0) / nP
  let sTT = 0, sTX = 0, sTZ = 0
  for (let i = 0; i < nP; i++) {
    const dt = trackedTs[i] - meanT
    sTT += dt * dt
    sTX += dt * (planePtsXZ[i][0] - meanX)
    sTZ += dt * (planePtsXZ[i][1] - meanZ)
  }
  const rawVx = sTX / Math.max(1e-7, sTT)
  const rawVz = sTZ / Math.max(1e-7, sTT)
  const x0 = meanX - rawVx * meanT
  const z0 = meanZ - rawVz * meanT

  return {
    releaseIdx,
    cutoffIdx,
    maxFrameIndexRead,
    tRelease,
    prefixCutoffS: Number((Number(timestamps[cutoffIdx]) - tRelease).toFixed(4)),
    startPlaneXZ: [Number(x0.toFixed(5)), Number(z0.toFixed(5))],
    rawPrefixVelXZ: [Number(rawVx.toFixed(5)), Number(rawVz.toFixed(5))],
    prefixPx,
    prefixFramesUsed: nP,
  }
}

/**
 * Property-bound plain-English intervention parser for single-video exploration.
 *
 * STRICT INVARIANTS:
 *   - NEVER leaks a multiplier from one property (e.g. "double the friction" or "twice as heavy")
 *     into launch speed!
 *   - NEVER silently turns an unsupported, invalid, or unrecognized typed question into "20% faster"!
 *   - Reserves "20% faster" strictly for initial first-load (`allowDefault: true`) or explicit input.
 *   - Supports unchanged speed ("same speed", "as recorded", "original speed").
 */
export function parseVideoQuestion(rawText, { allowDefault = false } = {}) {
  const txt = String(rawText || '').trim()
  if (!txt) {
    if (allowDefault) {
      return {
        supported: true,
        reason: null,
        suggestedAlternative: null,
        rawQuestion: 'What if I slide it 20% faster?',
        label: '20% faster',
        interpretation: 'Speed ×1.20 (+20% faster) · Angle 0° · Friction ×1.00',
        speedScale: 1.2,
        angleDeltaDeg: 0.0,
        frictionScale: 1.0,
        asksMetricUnits: false,
      }
    }
    return {
      supported: false,
      reason: 'Please enter a what-if question (speed, direction, or surface friction).',
      suggestedAlternative: 'What if I slide it 20% faster?',
      rawQuestion: '',
      label: 'Empty question',
      interpretation: null,
      speedScale: 1.0,
      angleDeltaDeg: 0.0,
      frictionScale: 1.0,
      asksMetricUnits: false,
    }
  }

  const lower = txt.toLowerCase()
  const asksMetricUnits = /\b(metres?|meters?|cm|centimetres?|centimeters?|mm|millimetres?|millimeters?|inches?|feet|ft|m\/s)\b/i.test(txt)

  // 1) Reject unsupported physical properties explicitly (NEVER silently alter speed instead!)
  if (/\b(heavy|heavier|lighter|weight|mass|kg|kilograms?|grams?|pounds?|lbs?)\b/.test(lower)) {
    return {
      supported: false,
      reason: 'Changing object mass/weight is not supported in single-video planar mode (under uniform sliding friction, deceleration is independent of mass unless aerodynamic drag or collisions are modelled).',
      suggestedAlternative: 'What if I double the friction?',
      rawQuestion: txt,
      label: 'Unsupported: mass change',
      interpretation: null,
      speedScale: 1.0,
      angleDeltaDeg: 0.0,
      frictionScale: 1.0,
      asksMetricUnits,
    }
  }
  if (/\b(gravity|moon|mars|bounce|bouncier|restitution|slope|tilted?|ramp|incline|wind|magnet|rope|spring|obstacle|wall|barrier|spin|backspin)\b/.test(lower)) {
    return {
      supported: false,
      reason: 'This single-video preview supports speed, launch direction, and surface friction changes on a flat surface (3D obstacles, slopes, gravity, wind, or spin require the 3D Workspace editor).',
      suggestedAlternative: 'What if I aim 15 degrees left?',
      rawQuestion: txt,
      label: 'Unsupported physical edit',
      interpretation: null,
      speedScale: 1.0,
      angleDeltaDeg: 0.0,
      frictionScale: 1.0,
      asksMetricUnits,
    }
  }
  if (/-\s*\d+\s*%|\b(?:0|zero)\s*(?:%\s*)?(?:speed|velocity|fast|push)\b|\b(?:negative|backwards?)\s+speed\b/.test(lower)) {
    return {
      supported: false,
      reason: 'Invalid launch speed value. Enter a positive speed change (e.g. "20% faster", "30% slower", or "half speed").',
      suggestedAlternative: 'What if I slide it 20% slower?',
      rawQuestion: txt,
      label: 'Invalid speed value',
      interpretation: null,
      speedScale: 1.0,
      angleDeltaDeg: 0.0,
      frictionScale: 1.0,
      asksMetricUnits,
    }
  }

  let speedScale = 1.0
  let angleDeltaDeg = 0.0
  let frictionScale = 1.0
  let matchedSpeed = false
  let matchedAngle = false
  let matchedFriction = false
  let explicitSameSpeed = false

  // Working string: strip each property's matched clause so multipliers NEVER bleed into another property!
  let rem = lower

  // 2) FRICTION clause (parsed & stripped FIRST so "double the friction" NEVER triggers speed!)
  const fricRules = [
    { re: /\b(?:no|zero|without)\s+friction\b|\bfrictionless\b/, val: 0.0 },
    { re: /\b(?:double|twice|2x|2\s*times)\s+(?:the\s+)?(?:surface\s+)?(?:friction|drag|resistance)\b|\b(?:friction|drag|resistance)\s+(?:is\s+)?(?:doubled|twice|2x|2\s*times)\b/, val: 2.0 },
    { re: /\b(?:triple|3x|3\s*times)\s+(?:the\s+)?(?:surface\s+)?(?:friction|drag|resistance)\b/, val: 3.0 },
    { re: /\b(?:half|0\.5x)\s+(?:the\s+)?(?:surface\s+)?(?:friction|drag|resistance)\b|\bcut\s+(?:the\s+)?friction\s+in\s+half\b/, val: 0.5 },
    { re: /(\d+(?:\.\d+)?)\s*x\s+(?:the\s+)?(?:surface\s+)?(?:friction|drag|resistance)\b/, fn: m => Number(m[1]) },
    { re: /(\d+(?:\.\d+)?)\s*%\s*(?:more|higher|extra)\s+(?:surface\s+)?(?:friction|drag|resistance)\b/, fn: m => 1 + Number(m[1]) / 100 },
    { re: /(\d+(?:\.\d+)?)\s*%\s*(?:less|lower)\s+(?:surface\s+)?(?:friction|drag|resistance)\b/, fn: m => 1 - Number(m[1]) / 100 },
    { re: /\b(?:slippery|icy|ice|very\s+smooth)\b/, val: 0.35 },
    { re: /\b(?:smoother|less\s+friction|lower\s+friction|smooth\s+surface)\b/, val: 0.55 },
    { re: /\b(?:rougher|stickier|more\s+friction|higher\s+friction|high\s+friction)\b/, val: 1.65 },
  ]
  for (const rule of fricRules) {
    const m = rem.match(rule.re)
    if (m) {
      const v = rule.fn ? rule.fn(m) : rule.val
      if (!Number.isFinite(v) || v < 0 || v > 5.0) {
        return {
          supported: false,
          reason: `Friction multiplier (${v}) is outside the supported range [0× .. 5×].`,
          suggestedAlternative: 'What if I double the friction?',
          rawQuestion: txt, label: 'Invalid friction value', interpretation: null,
          speedScale: 1.0, angleDeltaDeg: 0.0, frictionScale: 1.0, asksMetricUnits,
        }
      }
      frictionScale = v
      matchedFriction = true
      rem = rem.replace(rule.re, ' ')
      break
    }
  }

  // 3) DIRECTION / ANGLE clause (parsed & stripped before speed)
  const angleRules = [
    { re: /(\d+(?:\.\d+)?)\s*(?:deg|degrees?|°)\s*(?:to\s+the\s+)?(?:left|up|counter-?clockwise)\b/, fn: m => -Number(m[1]) },
    { re: /(\d+(?:\.\d+)?)\s*(?:deg|degrees?|°)\s*(?:to\s+the\s+)?(?:right|down|clockwise)\b/, fn: m => Number(m[1]) },
    { re: /\b(?:aim|push|slide|go|steer)?\s*(?:slightly\s+)?(?:to\s+the\s+)?(?:left|upward|upper\s+lane)\b/, val: -20 },
    { re: /\b(?:avoid|bypass|miss(?:es|ing)?\s+(?:the\s+)?(?:patch|rough))\b/, val: -22 },
    { re: /\b(?:aim|push|slide|go|steer)?\s*(?:slightly\s+)?(?:to\s+the\s+)?(?:right|downward|lower\s+lane)\b/, val: 18 },
    { re: /\b(?:different\s+direction|other\s+way|different\s+angle)\b/, val: -20 },
  ]
  for (const rule of angleRules) {
    const m = rem.match(rule.re)
    if (m) {
      const deg = rule.fn ? rule.fn(m) : rule.val
      if (!Number.isFinite(deg) || Math.abs(deg) > 75) {
        return {
          supported: false,
          reason: `Launch angle change (${deg}°) is outside the supported range [-75° .. +75°].`,
          suggestedAlternative: 'What if I aim 15 degrees left?',
          rawQuestion: txt, label: 'Invalid angle', interpretation: null,
          speedScale: 1.0, angleDeltaDeg: 0.0, frictionScale: 1.0, asksMetricUnits,
        }
      }
      angleDeltaDeg = deg
      matchedAngle = true
      rem = rem.replace(rule.re, ' ')
      break
    }
  }

  // 4) SPEED clause (parsed strictly from remaining text!)
  if (/\b(?:same\s+speed|unchanged(?:\s+speed)?|original\s+(?:speed|launch|slide)|as\s+recorded|no\s+change|1x\s*speed|100%\s*speed)\b/.test(rem)) {
    speedScale = 1.0
    matchedSpeed = true
    explicitSameSpeed = true
  } else {
    const speedRules = [
      { re: /(\d+(?:\.\d+)?)\s*%\s*(?:faster|harder|stronger|more\s+speed)\b/, fn: m => 1 + Number(m[1]) / 100 },
      { re: /(\d+(?:\.\d+)?)\s*%\s*(?:slower|softer|gentler|less\s+speed)\b/, fn: m => 1 - Number(m[1]) / 100 },
      { re: /\b(?:twice|double)\s+(?:as\s+)?(?:fast|hard|strong|the\s+speed|speed)\b|\b(?:double|twice)\s+(?:the\s+)?(?:push|launch|velocity)\b/, val: 2.0 },
      { re: /\b(?:half)\s+(?:as\s+)?(?:fast|hard|the\s+speed|speed)\b|\bhalf\s+speed\b/, val: 0.5 },
      { re: /(\d+(?:\.\d+)?)\s*x\s*(?:faster|speed|harder|as\s+fast|velocity)?\b/, fn: m => Number(m[1]) },
      { re: /\b(?:faster|harder|stronger)\b/, val: 1.2 },
      { re: /\b(?:slower|softer|gentler)\b/, val: 0.8 },
    ]
    for (const rule of speedRules) {
      const m = rem.match(rule.re)
      if (m) {
        const v = rule.fn ? rule.fn(m) : rule.val
        if (!Number.isFinite(v) || v < 0.2 || v > 3.5) {
          return {
            supported: false,
            reason: `Speed multiplier (${v}×) is outside the supported range [0.2× .. 3.5×].`,
            suggestedAlternative: 'What if I slide it 20% faster?',
            rawQuestion: txt, label: 'Invalid speed multiplier', interpretation: null,
            speedScale: 1.0, angleDeltaDeg: 0.0, frictionScale: 1.0, asksMetricUnits,
          }
        }
        speedScale = v
        matchedSpeed = true
        break
      }
    }
  }

  if (!matchedSpeed && !matchedAngle && !matchedFriction) {
    return {
      supported: false,
      reason: `Could not identify a supported change (speed, direction, or surface friction) in "${txt}". Keeping your previous result unchanged.`,
      suggestedAlternative: 'What if I slide it 20% faster?',
      rawQuestion: txt,
      label: 'Unrecognized question',
      interpretation: null,
      speedScale: 1.0,
      angleDeltaDeg: 0.0,
      frictionScale: 1.0,
      asksMetricUnits,
    }
  }

  // Build crisp label & explicit pre-replay interpretation!
  const parts = []
  if (explicitSameSpeed && !matchedAngle && !matchedFriction) {
    parts.push('Same speed')
  } else if (Math.abs(speedScale - 1.0) > 1e-3) {
    const pct = Math.round((speedScale - 1) * 100)
    parts.push(pct > 0 ? `${pct}% faster` : `${Math.abs(pct)}% slower`)
  }
  if (Math.abs(angleDeltaDeg) > 0.5) {
    parts.push(angleDeltaDeg < 0 ? `Aim ${Math.abs(Math.round(angleDeltaDeg))}° left` : `Aim ${Math.round(angleDeltaDeg)}° right`)
  }
  if (matchedFriction && Math.abs(frictionScale - 1.0) > 1e-3) {
    if (frictionScale === 0) parts.push('Zero friction')
    else if (Math.abs(frictionScale - 2.0) < 0.02) parts.push('Double friction')
    else if (Math.abs(frictionScale - 0.5) < 0.02) parts.push('Half friction')
    else parts.push(frictionScale < 0.45 ? 'Slippery surface' : frictionScale < 1 ? `Friction ×${frictionScale.toFixed(2)}` : `Friction ×${frictionScale.toFixed(2)}`)
  }

  const spdDesc = Math.abs(speedScale - 1.0) <= 1e-3 ? '×1.00 (same)' : `×${speedScale.toFixed(2)} (${speedScale > 1 ? '+' : ''}${Math.round((speedScale - 1) * 100)}%)`
  const angDesc = Math.abs(angleDeltaDeg) <= 0.5 ? '0°' : `${angleDeltaDeg < 0 ? Math.abs(Math.round(angleDeltaDeg)) + '° left' : Math.round(angleDeltaDeg) + '° right'}`
  const fricDesc = Math.abs(frictionScale - 1.0) <= 1e-3 ? '×1.00 (observed)' : `×${frictionScale.toFixed(2)}`

  return {
    supported: true,
    reason: null,
    suggestedAlternative: null,
    rawQuestion: txt,
    label: parts.join(' · ') || 'Same speed',
    interpretation: `Speed ${spdDesc} · Angle ${angDesc} · Friction ${fricDesc}`,
    speedScale: Number(speedScale.toFixed(4)),
    angleDeltaDeg: Number(angleDeltaDeg.toFixed(2)),
    frictionScale: Number(frictionScale.toFixed(4)),
    asksMetricUnits,
  }
}

/**
 * Draw the zero-config interactive overlay on the source video canvas:
 *   - Candidate object selection rings (when >= 2 moving objects are ambiguous)
 *   - Auto-detected support plane outline (subtle dashed white when plane_relative)
 *   - Observed Clip 1 path (purple dashed) + observed slowdown highlight (amber)
 *   - Predicted alternative trajectories with live animated ghost puck(s) at `playTimeS`!
 */
export function drawAutoVideoOverlay(
  canvas,
  decoded,
  frameIdx,
  {
    bg = null,
    ambiguousCandidates = null,
    plane = null,
    observedPx = null,
    slowdownPlaneXZ = null,
    forecasts = [],
    playTimeS = null,
    measuredClip2Px = null,
    bannerText = null,
  } = {}
) {
  const ctx = canvas.getContext('2d')
  const { W, H, frames } = decoded
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W
    canvas.height = H
  }
  const idx = Math.max(0, Math.min(frames.length - 1, frameIdx))
  // During animated future playback, show clean background (or selected release frame) so ghost object pops clearly!
  const srcRgba = (playTimeS != null && bg) ? bg : frames[idx]
  ctx.putImageData(new ImageData(srcRgba, W, H), 0, 0)

  // Subtle auto-detected support plane perimeter
  if (plane?.cornersPx && plane.cornersPx.length === 4) {
    ctx.save()
    ctx.strokeStyle = 'rgba(255,255,255,0.65)'
    ctx.lineWidth = 1.6
    ctx.setLineDash([6, 4])
    ctx.beginPath()
    plane.cornersPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.closePath()
    ctx.stroke()
    ctx.setLineDash([])
    ctx.restore()
  }

  // Ambiguous multi-object selection rings (asks user for 1 tap!)
  if (Array.isArray(ambiguousCandidates) && ambiguousCandidates.length >= 2) {
    ctx.save()
    for (const c of ambiguousCandidates) {
      const r = Math.max(16, (c.radiusPx || 12) + 8)
      ctx.strokeStyle = '#ffdf38'
      ctx.lineWidth = 3
      ctx.beginPath(); ctx.arc(c.cx, c.cy, r, 0, Math.PI * 2); ctx.stroke()
      ctx.fillStyle = 'rgba(15,23,30,0.88)'
      ctx.fillRect(c.cx - 12, c.cy - r - 20, 24, 17)
      ctx.fillStyle = '#ffdf38'
      ctx.font = 'bold 12px Inter, sans-serif'
      ctx.fillText(`#${c.id}`, c.cx - 7, c.cy - r - 7)
    }
    ctx.restore()
  }

  // Observed Clip 1 path (subtle dashed purple)
  if (Array.isArray(observedPx) && observedPx.length >= 2) {
    ctx.save()
    ctx.strokeStyle = 'rgba(156, 54, 181, 0.72)'
    ctx.lineWidth = 2.2
    ctx.setLineDash([5, 4])
    ctx.beginPath()
    observedPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.stroke()
    ctx.setLineDash([])
    const end = observedPx.at(-1)
    ctx.fillStyle = 'rgba(156, 54, 181, 0.85)'
    ctx.beginPath(); ctx.arc(end[0], end[1], 4, 0, Math.PI * 2); ctx.fill()
    ctx.restore()
  }

  // Observed slowdown highlight along Clip 1 (amber)
  if (plane?.H_plane_to_px && Array.isArray(slowdownPlaneXZ) && slowdownPlaneXZ.length >= 2) {
    ctx.save()
    ctx.strokeStyle = '#f59e0b'
    ctx.lineWidth = 3.4
    ctx.beginPath()
    let started = false
    for (const p of slowdownPlaneXZ) {
      const uv = applyHomography(plane.H_plane_to_px, [p[0], p[1]])
      if (!uv) continue
      if (!started) { ctx.moveTo(uv[0], uv[1]); started = true } else ctx.lineTo(uv[0], uv[1])
    }
    ctx.stroke()
    ctx.restore()
  }

  // Predicted trajectories & live animated ghost pucks!
  const endpointLabels = []
  if (plane?.H_plane_to_px && Array.isArray(forecasts) && forecasts.length) {
    for (const f of forecasts) {
      const pts = f.path_xz || []
      const ts = f.timestamps || []
      if (pts.length < 2) continue
      const uvPts = []
      for (const p of pts) {
        const uv = applyHomography(plane.H_plane_to_px, [p[0], p[1]])
        if (uv) uvPts.push(uv)
      }
      if (uvPts.length < 2) continue
      ctx.save()
      ctx.strokeStyle = f.color || '#00a88f'
      ctx.lineWidth = f.primary ? 3.2 : 2.5
      if (f.dashed) ctx.setLineDash([6, 4])
      ctx.beginPath()
      uvPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
      ctx.stroke()
      ctx.setLineDash([])

      // Endpoint marker: directional arrowhead if still moving (NEVER draw a fictitious stop dot!), else dot!
      const last = uvPts.at(-1)
      const prev = uvPts[Math.max(0, uvPts.length - 2)]
      if (f.terminal_state === 'still_moving') {
        const ang = Math.atan2(last[1] - prev[1], last[0] - prev[0])
        ctx.fillStyle = f.color || '#00a88f'
        ctx.beginPath()
        ctx.moveTo(last[0] + Math.cos(ang) * 7, last[1] + Math.sin(ang) * 7)
        ctx.lineTo(last[0] + Math.cos(ang + 2.4) * 6, last[1] + Math.sin(ang + 2.4) * 6)
        ctx.lineTo(last[0] + Math.cos(ang - 2.4) * 6, last[1] + Math.sin(ang - 2.4) * 6)
        ctx.closePath()
        ctx.fill()
      } else {
        ctx.fillStyle = f.color || '#00a88f'
        ctx.beginPath(); ctx.arc(last[0], last[1], 4.5, 0, Math.PI * 2); ctx.fill()
      }

      // Animated ghost object at playTimeS!
      if (playTimeS != null && ts.length === uvPts.length) {
        let gUv = uvPts.at(-1)
        if (playTimeS <= ts[0]) {
          gUv = uvPts[0]
        } else {
          for (let i = 1; i < ts.length; i++) {
            if (ts[i] >= playTimeS) {
              const alpha = (playTimeS - ts[i - 1]) / Math.max(1e-6, ts[i] - ts[i - 1])
              gUv = [
                uvPts[i - 1][0] + alpha * (uvPts[i][0] - uvPts[i - 1][0]),
                uvPts[i - 1][1] + alpha * (uvPts[i][1] - uvPts[i - 1][1]),
              ]
              break
            }
          }
        }
        ctx.fillStyle = 'rgba(255,255,255,0.92)'
        ctx.beginPath(); ctx.arc(gUv[0], gUv[1], 8, 0, Math.PI * 2); ctx.fill()
        ctx.strokeStyle = f.color || '#00a88f'
        ctx.lineWidth = 3
        ctx.beginPath(); ctx.arc(gUv[0], gUv[1], 8, 0, Math.PI * 2); ctx.stroke()
      }

      if (f.shortLabel) {
        endpointLabels.push({ x: last[0], y: last[1], color: f.color || '#00a88f', text: f.shortLabel })
      }
      ctx.restore()
    }
  }

  // Optional revealed Clip 2 measured track
  if (Array.isArray(measuredClip2Px) && measuredClip2Px.length >= 2) {
    ctx.save()
    ctx.strokeStyle = '#9c36b5'
    ctx.lineWidth = 3.2
    ctx.beginPath()
    measuredClip2Px.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.stroke()
    const end = measuredClip2Px.at(-1)
    ctx.fillStyle = '#9c36b5'
    ctx.beginPath(); ctx.arc(end[0], end[1], 5, 0, Math.PI * 2); ctx.fill()
    endpointLabels.push({ x: end[0], y: end[1], color: '#9c36b5', text: 'Actual Clip 2' })
    ctx.restore()
  }

  // Clamped non-overlapping endpoint label pills
  if (endpointLabels.length) {
    ctx.save()
    ctx.font = 'bold 10.5px Inter, sans-serif'
    endpointLabels.sort((a, b) => a.y - b.y)
    const placed = []
    for (const item of endpointLabels) {
      const tw = ctx.measureText(item.text).width + 10
      const cx = Math.max(8, Math.min(W - 8, item.x))
      let lx = cx + 8
      if (lx + tw > W - 6) lx = Math.max(6, cx - tw - 8)
      let ly = Math.max(38, Math.min(H - 10, item.y + 4))
      for (let g = 0; g < 10; g++) {
        const clash = placed.find(p => Math.abs(p.ly - ly) < 16 && lx < p.lx + p.tw && lx + tw > p.lx)
        if (!clash) break
        ly = clash.ly + 16
        if (ly > H - 8) ly = Math.max(38, clash.ly - 16)
      }
      placed.push({ lx, ly, tw, item })
    }
    for (const { lx, ly, tw, item } of placed) {
      ctx.fillStyle = 'rgba(15, 23, 30, 0.85)'
      ctx.fillRect(lx - 2, ly - 11, tw, 15)
      ctx.fillStyle = item.color
      ctx.fillRect(lx - 2, ly - 11, 3, 15)
      ctx.fillStyle = '#f8fafc'
      ctx.fillText(item.text, lx + 4, ly - 1)
    }
    ctx.restore()
  }

  if (bannerText) {
    ctx.save()
    ctx.font = 'bold 11px Inter, sans-serif'
    const tw = ctx.measureText(bannerText).width
    ctx.fillStyle = 'rgba(14,28,36,0.86)'
    ctx.fillRect(10, 10, tw + 16, 22)
    ctx.fillStyle = '#e6fff8'
    ctx.fillText(bannerText, 18, 25)
    ctx.restore()
  }
}
