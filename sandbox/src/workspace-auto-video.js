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

  // Compute noise-deadzoned frame-to-frame motion arc length so camera flicker / compression noise
  // across long stationary tails (e.g. 135 resting frames) NEVER dominates the median background!
  const cum = new Float64Array(n)
  const stride = Math.max(8, Math.floor((W * H) / 900)) * 4
  for (let i = 1; i < n; i++) {
    const a = frames[i - 1], b = frames[i]
    let d = 0
    for (let o = 0; o < a.length; o += stride) {
      const pd = Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2])
      if (pd > 42) d += pd - 42
    }
    cum[i] = cum[i - 1] + d
  }
  const totalMotion = cum[n - 1]
  const k = Math.min(9, n)
  const picks = []
  const usedIdx = new Set()
  for (let i = 0; i < k; i++) {
    let idx
    if (totalMotion > 60) {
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

function isShadowLikePixel(frame, bg, o, diffSum) {
  if (diffSum >= 125) return false
  const p = (frame[o] + 4) / (bg[o] + 4)
  const q = (frame[o + 1] + 4) / (bg[o + 1] + 4)
  const r = (frame[o + 2] + 4) / (bg[o + 2] + 4)
  const m = (p + q + r) / 3
  return m > 0.45 && m < 1.04 && (Math.max(p, q, r) - Math.min(p, q, r)) < 0.11
}

/**
 * Extract moving foreground blobs on a 2x-downsampled grid with shadow suppression and
 * close-fragment merging (so split labels/edges on one physical block stay ONE object).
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
      if (d > diffThresh && !isShadowLikePixel(frame, bg, o, d)) mask[y * w + x] = 1
    }
  }
  const vis = new Uint8Array(w * h)
  const qx = new Int32Array(w * h)
  const qy = new Int32Array(w * h)
  const rawBlobs = []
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
        rawBlobs.push({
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

  // Merge closely adjacent fragments (within 10 px bbox gap) belonging to the same physical object!
  const merged = []
  const used = new Uint8Array(rawBlobs.length)
  const pad = 10
  for (let i = 0; i < rawBlobs.length; i++) {
    if (used[i]) continue
    used[i] = 1
    let grp = [rawBlobs[i]]
    let changed = true
    while (changed) {
      changed = false
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
      for (const b of grp) {
        if (b.bbox[0] < x0) x0 = b.bbox[0]
        if (b.bbox[1] < y0) y0 = b.bbox[1]
        if (b.bbox[2] > x1) x1 = b.bbox[2]
        if (b.bbox[3] > y1) y1 = b.bbox[3]
      }
      for (let j = 0; j < rawBlobs.length; j++) {
        if (used[j]) continue
        const o = rawBlobs[j]
        if (o.bbox[0] <= x1 + pad && o.bbox[2] >= x0 - pad && o.bbox[1] <= y1 + pad && o.bbox[3] >= y0 - pad) {
          used[j] = 1
          grp.push(o)
          changed = true
        }
      }
    }
    let totA = 0, sx = 0, sy = 0, sr = 0, sg = 0, sb = 0
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
    for (const b of grp) {
      totA += b.areaPx
      sx += b.cx * b.areaPx; sy += b.cy * b.areaPx
      sr += b.rgb[0] * b.areaPx; sg += b.rgb[1] * b.areaPx; sb += b.rgb[2] * b.areaPx
      if (b.bbox[0] < x0) x0 = b.bbox[0]; if (b.bbox[1] < y0) y0 = b.bbox[1]
      if (b.bbox[2] > x1) x1 = b.bbox[2]; if (b.bbox[3] > y1) y1 = b.bbox[3]
    }
    if (totA <= maxArea * s * s) {
      merged.push({
        cx: sx / totA,
        cy: sy / totA,
        r: Math.max(5, Math.sqrt(totA / Math.PI)),
        areaPx: totA,
        bbox: [x0, y0, x1, y1],
        rgb: [sr / totA, sg / totA, sb / totA],
      })
    }
  }
  merged.sort((a, b) => b.areaPx - a.areaPx)
  return merged.slice(0, 8)
}

/**
 * Extract an RGB Zero-Mean Normalized Cross-Correlation (ZNCC) appearance template around (cx, cy).
 */
export function extractAppearanceTemplate(frame, W, H, cx, cy, halfW = 18, halfH = 14) {
  const hw = Math.max(9, Math.min(34, Math.round(halfW)))
  const hh = Math.max(8, Math.min(22, Math.round(halfH)))
  const ix = Math.max(hw + 1, Math.min(W - hw - 2, Math.round(cx)))
  const iy = Math.max(hh + 1, Math.min(H - hh - 2, Math.round(cy)))
  const tw = hw * 2 + 1
  const th = hh * 2 + 1
  const nPix = tw * th
  const vals = new Float32Array(nPix * 3)
  let mr = 0, mg = 0, mb = 0
  let p = 0
  for (let dy = -hh; dy <= hh; dy++) {
    const rowOff = (iy + dy) * W
    for (let dx = -hw; dx <= hw; dx++) {
      const o = (rowOff + ix + dx) * 4
      const r = frame[o], g = frame[o + 1], b = frame[o + 2]
      vals[p] = r; vals[p + 1] = g; vals[p + 2] = b
      mr += r; mg += g; mb += b
      p += 3
    }
  }
  mr /= nPix; mg /= nPix; mb /= nPix
  let normSq = 0
  for (let k = 0; k < vals.length; k += 3) {
    vals[k] -= mr; vals[k + 1] -= mg; vals[k + 2] -= mb
    normSq += vals[k] * vals[k] + vals[k + 1] * vals[k + 1] + vals[k + 2] * vals[k + 2]
  }
  const norm = Math.sqrt(normSq)
  // Subsampled (stride 2) copy for ultra-fast coarse search!
  const cCoords = []
  const cVals = []
  let cmr = 0, cmg = 0, cmb = 0
  for (let dy = -hh; dy <= hh; dy += 2) {
    const rowOff = (iy + dy) * W
    for (let dx = -hw; dx <= hw; dx += 2) {
      const o = (rowOff + ix + dx) * 4
      cCoords.push(dx, dy)
      cVals.push(frame[o], frame[o + 1], frame[o + 2])
      cmr += frame[o]; cmg += frame[o + 1]; cmb += frame[o + 2]
    }
  }
  const cn = cVals.length / 3
  cmr /= cn; cmg /= cn; cmb /= cn
  let cNormSq = 0
  const cArr = new Float32Array(cVals.length)
  for (let k = 0; k < cVals.length; k += 3) {
    const dr = cVals[k] - cmr, dg = cVals[k + 1] - cmg, db = cVals[k + 2] - cmb
    cArr[k] = dr; cArr[k + 1] = dg; cArr[k + 2] = db
    cNormSq += dr * dr + dg * dg + db * db
  }
  return {
    hw, hh, tw, th,
    cx: ix, cy: iy,
    vals, norm,
    cCoords: new Int16Array(cCoords),
    cVals: cArr,
    cNorm: Math.sqrt(cNormSq),
  }
}

function evalZNCCFull(frame, W, tpl, cx, cy) {
  const { hw, hh, vals, norm } = tpl
  if (norm < 1e-3) return 0
  const nPix = tpl.tw * tpl.th
  let sr = 0, sg = 0, sb = 0
  for (let dy = -hh; dy <= hh; dy++) {
    const rowOff = (cy + dy) * W
    for (let dx = -hw; dx <= hw; dx++) {
      const o = (rowOff + cx + dx) * 4
      sr += frame[o]; sg += frame[o + 1]; sb += frame[o + 2]
    }
  }
  const mr = sr / nPix, mg = sg / nPix, mb = sb / nPix
  let dot = 0, fnSq = 0, p = 0
  for (let dy = -hh; dy <= hh; dy++) {
    const rowOff = (cy + dy) * W
    for (let dx = -hw; dx <= hw; dx++) {
      const o = (rowOff + cx + dx) * 4
      const dr = frame[o] - mr, dg = frame[o + 1] - mg, db = frame[o + 2] - mb
      dot += dr * vals[p] + dg * vals[p + 1] + db * vals[p + 2]
      fnSq += dr * dr + dg * dg + db * db
      p += 3
    }
  }
  if (fnSq < 1e-3) return 0
  return dot / (norm * Math.sqrt(fnSq))
}

function evalZNCCCoarse(frame, W, tpl, cx, cy) {
  const { cCoords, cVals, cNorm } = tpl
  if (cNorm < 1e-3) return 0
  const n = cCoords.length >> 1
  let sr = 0, sg = 0, sb = 0
  for (let k = 0; k < n; k++) {
    const o = ((cy + cCoords[k * 2 + 1]) * W + (cx + cCoords[k * 2])) * 4
    sr += frame[o]; sg += frame[o + 1]; sb += frame[o + 2]
  }
  const mr = sr / n, mg = sg / n, mb = sb / n
  let dot = 0, fnSq = 0
  for (let k = 0; k < n; k++) {
    const o = ((cy + cCoords[k * 2 + 1]) * W + (cx + cCoords[k * 2])) * 4
    const dr = frame[o] - mr, dg = frame[o + 1] - mg, db = frame[o + 2] - mb
    const p = k * 3
    dot += dr * cVals[p] + dg * cVals[p + 1] + db * cVals[p + 2]
    fnSq += dr * dr + dg * dg + db * db
  }
  if (fnSq < 1e-3) return 0
  return dot / (cNorm * Math.sqrt(fnSq))
}

/**
 * Coarse-to-fine ZNCC template match with parabolic subpixel refinement.
 */
export function matchTemplateZNCC(frame, W, H, tpl, cxHint, cyHint, radiusX = 24, radiusY = 20, coarseStep = 2) {
  const xMin = Math.max(tpl.hw + 1, Math.round(cxHint - radiusX))
  const xMax = Math.min(W - tpl.hw - 2, Math.round(cxHint + radiusX))
  const yMin = Math.max(tpl.hh + 1, Math.round(cyHint - radiusY))
  const yMax = Math.min(H - tpl.hh - 2, Math.round(cyHint + radiusY))
  if (xMin > xMax || yMin > yMax) return { x: cxHint, y: cyHint, ncc: 0 }

  let bestX = Math.max(xMin, Math.min(xMax, Math.round(cxHint)))
  let bestY = Math.max(yMin, Math.min(yMax, Math.round(cyHint)))
  let bestScore = -2
  const st = Math.max(1, coarseStep)
  for (let y = yMin; y <= yMax; y += st) {
    for (let x = xMin; x <= xMax; x += st) {
      const sc = st > 1 ? evalZNCCCoarse(frame, W, tpl, x, y) : evalZNCCFull(frame, W, tpl, x, y)
      if (sc > bestScore) { bestScore = sc; bestX = x; bestY = y }
    }
  }

  // Fine 1-pixel refinement in ±2 px neighborhood around coarse peak
  const fx0 = Math.max(tpl.hw + 1, bestX - 2), fx1 = Math.min(W - tpl.hw - 2, bestX + 2)
  const fy0 = Math.max(tpl.hh + 1, bestY - 2), fy1 = Math.min(H - tpl.hh - 2, bestY + 2)
  let peakX = bestX, peakY = bestY, peakScore = -2
  for (let y = fy0; y <= fy1; y++) {
    for (let x = fx0; x <= fx1; x++) {
      const sc = evalZNCCFull(frame, W, tpl, x, y)
      if (sc > peakScore) { peakScore = sc; peakX = x; peakY = y }
    }
  }

  // Parabolic subpixel refinement
  let subX = peakX, subY = peakY
  if (peakX > tpl.hw + 1 && peakX < W - tpl.hw - 2) {
    const sl = evalZNCCFull(frame, W, tpl, peakX - 1, peakY)
    const sr = evalZNCCFull(frame, W, tpl, peakX + 1, peakY)
    const den = 2 * (sl - 2 * peakScore + sr)
    if (Math.abs(den) > 1e-6) subX += Math.max(-0.5, Math.min(0.5, (sl - sr) / den))
  }
  if (peakY > tpl.hh + 1 && peakY < H - tpl.hh - 2) {
    const su = evalZNCCFull(frame, W, tpl, peakX, peakY - 1)
    const sd = evalZNCCFull(frame, W, tpl, peakX, peakY + 1)
    const den = 2 * (su - 2 * peakScore + sd)
    if (Math.abs(den) > 1e-6) subY += Math.max(-0.5, Math.min(0.5, (su - sd) / den))
  }

  return { x: Number(subX.toFixed(2)), y: Number(subY.toFixed(2)), ncc: Number(peakScore.toFixed(4)) }
}

/**
 * Strictly causal cross-clip camera shift estimator (compares Clip 1 static background `bg1`
 * against Clip 2 opening frame `frame2_0` ONLY — ZERO suffix reads!).
 */
export function estimateCameraShiftCausal(bg1, frame2_0, W, H, excludeBox = null) {
  if (!bg1 || !frame2_0) return { dx: 0, dy: 0, confidence: 1, applied: false, inliers: 0 }
  const cols = 4, rows = 3
  const hw = 18, hh = 14
  const shifts = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cx = Math.round(((c + 0.5) / cols) * (W - 60) + 30)
      const cy = Math.round(((r + 0.5) / rows) * (H - 50) + 25)
      if (excludeBox && cx >= excludeBox[0] - 24 && cx <= excludeBox[2] + 24 && cy >= excludeBox[1] - 24 && cy <= excludeBox[3] + 24) {
        continue
      }
      const tile = extractAppearanceTemplate(bg1, W, H, cx, cy, hw, hh)
      if (tile.norm < 180) continue // skip flat untextured tiles
      const m = matchTemplateZNCC(frame2_0, W, H, tile, cx, cy, 26, 20, 2)
      if (m.ncc >= 0.70) {
        shifts.push({ dx: m.x - cx, dy: m.y - cy, ncc: m.ncc })
      }
    }
  }
  if (shifts.length < 2) {
    return { dx: 0, dy: 0, confidence: 0, applied: false, inliers: shifts.length }
  }
  const dxs = shifts.map(s => s.dx).sort((a, b) => a - b)
  const dys = shifts.map(s => s.dy).sort((a, b) => a - b)
  const medDx = dxs[dxs.length >> 1]
  const medDy = dys[dys.length >> 1]
  const inliers = shifts.filter(s => Math.hypot(s.dx - medDx, s.dy - medDy) <= 3.5)
  if (inliers.length < 2) {
    return { dx: 0, dy: 0, confidence: 0, applied: false, inliers: inliers.length }
  }
  const avgDx = inliers.reduce((a, s) => a + s.dx, 0) / inliers.length
  const avgDy = inliers.reduce((a, s) => a + s.dy, 0) / inliers.length
  const avgConf = inliers.reduce((a, s) => a + s.ncc, 0) / inliers.length
  const applied = Math.hypot(avgDx, avgDy) >= 0.6
  return {
    dx: Number(avgDx.toFixed(2)),
    dy: Number(avgDy.toFixed(2)),
    confidence: Number(avgConf.toFixed(3)),
    applied,
    inliers: inliers.length,
  }
}

/**
 * Track an appearance template across a sequence of frames using ZNCC with velocity prediction
 * and explicit lost-track confidence reporting.
 */
export function trackSequenceWithTemplate(frames, W, H, tpl, startIdx, startX, startY) {
  const n = frames.length
  const points = new Array(n).fill(null)
  const confs = new Array(n).fill(0)
  const s0 = Math.max(0, Math.min(n - 1, startIdx))
  const m0 = matchTemplateZNCC(frames[s0], W, H, tpl, startX, startY, 14, 14, 1)
  points[s0] = { x: m0.x, y: m0.y }
  confs[s0] = m0.ncc

  const runDir = (dir) => {
    let lx = m0.x, ly = m0.y, vx = 0, vy = 0
    let lostStreak = 0
    for (let i = s0 + dir; i >= 0 && i < n; i += dir) {
      const predX = lx + vx * 0.7
      const predY = ly + vy * 0.7
      let m = matchTemplateZNCC(frames[i], W, H, tpl, predX, predY, 22, 18, 2)
      if (m.ncc < 0.62) {
        const wider = matchTemplateZNCC(frames[i], W, H, tpl, lx, ly, 44, 34, 2)
        if (wider.ncc > m.ncc) m = wider
      }
      confs[i] = m.ncc
      if (m.ncc >= 0.48) {
        const stepD = Math.hypot(m.x - lx, m.y - ly)
        if (stepD <= Math.max(50, 0.25 * W)) {
          vx = m.x - lx
          vy = m.y - ly
          lx = m.x
          ly = m.y
          points[i] = { x: lx, y: ly }
          lostStreak = 0
          continue
        }
      }
      lostStreak += 1
      vx *= 0.3; vy *= 0.3
      if (lostStreak >= 6) break
    }
  }
  runDir(1)
  runDir(-1)

  const validConfs = confs.filter((c, i) => points[i] !== null)
  const meanConf = validConfs.length ? validConfs.reduce((a, b) => a + b, 0) / validConfs.length : 0
  const minConf = validConfs.length ? Math.min(...validConfs) : 0
  return {
    points,
    confs,
    meanConf: Number(meanConf.toFixed(4)),
    minConf: Number(minConf.toFixed(4)),
    trackedFrac: Number((validConfs.length / Math.max(1, n)).toFixed(4)),
  }
}

/**
 * Automatically detect moving object candidate tracks across the clip and flag genuine
 * multi-object ambiguity (when >= 2 distinct objects move significantly).
 */
export function detectMovingCandidates(decoded, emptyBg = null) {
  const { frames, timestamps, W, H } = decoded
  const bg = emptyBg || computeMedianBackground(frames, W, H)
  const n = frames.length
  const step = n <= 90 ? 1 : 2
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

  const minTravelPx = Math.max(18, 0.042 * W)
  const valid = []
  for (const tr of tracks) {
    if (tr.obs.length < 4) continue
    let pathLen = 0
    for (let k = 1; k < tr.obs.length; k++) {
      pathLen += Math.hypot(tr.obs[k].cx - tr.obs[k - 1].cx, tr.obs[k].cy - tr.obs[k - 1].cy)
    }
    const netDisp = Math.hypot(tr.obs.at(-1).cx - tr.obs[0].cx, tr.obs.at(-1).cy - tr.obs[0].cy)
    const straightness = netDisp / Math.max(1, pathLen)
    const areas = tr.obs.map(o => o.areaPx).sort((a, b) => a - b)
    const medAreaPx = areas[areas.length >> 1]
    if (netDisp < minTravelPx || straightness < 0.45 || medAreaPx < 48) continue
    const first = tr.obs[0]
    const medR = tr.obs.reduce((a, o) => a + o.r, 0) / tr.obs.length
    const medW = tr.obs.reduce((a, o) => a + (o.bbox[2] - o.bbox[0]), 0) / tr.obs.length
    const medH = tr.obs.reduce((a, o) => a + (o.bbox[3] - o.bbox[1]), 0) / tr.obs.length
    valid.push({
      id: valid.length + 1,
      seed: {
        i: first.i,
        x: first.cx,
        y: first.cy,
        halfW: Math.max(10, Math.min(26, Math.round(medW * 0.6))),
        halfH: Math.max(9, Math.min(22, Math.round(medH * 0.6))),
      },
      firstFrameIdx: first.i,
      cx: first.cx,
      cy: first.cy,
      radiusPx: Number(medR.toFixed(1)),
      medAreaPx: Math.round(medAreaPx),
      straightness: Number(straightness.toFixed(3)),
      netDispPx: Number(netDisp.toFixed(1)),
      pathLenPx: Number(pathLen.toFixed(1)),
      rankScore: netDisp * Math.sqrt(Math.min(medAreaPx, 2000)) * straightness,
      obs: tr.obs,
    })
  }
  valid.sort((a, b) => b.rankScore - a.rankScore)

  if (!valid.length) {
    // Fallback for short/self-overlapping slides (e.g. a wide box that slides less than its own width,
    // so the median background keeps the object's middle): find the peak temporal-difference frame
    // `|frames[t] - frames[t - dtStep]|` which is centered right on the moving object and zero on static clips!
    const dtStep = Math.min(6, Math.max(2, Math.floor(n / 12)))
    let bestFrame = -1, bestScore = 0
    const s2 = 2, w2 = Math.floor(W / s2), h2 = Math.floor(H / s2)
    for (let i = dtStep; i < n; i += 2) {
      const a = frames[i - dtStep], b = frames[i]
      let cnt = 0
      for (let y = 2; y < h2 - 2; y += 2) {
        const fy = y * s2
        for (let x = 2; x < w2 - 2; x += 2) {
          const o = (fy * W + x * s2) * 4
          const pd = Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2])
          if (pd > 48) cnt++
        }
      }
      if (cnt > bestScore) { bestScore = cnt; bestFrame = i }
    }
    if (bestFrame >= dtStep && bestScore >= 14) {
      // Extract foreground motion blobs between frames[bestFrame] and frames[bestFrame - dtStep]
      // (lower threshold without aggressive shadow removal so low-contrast silver/white objects still lock!)
      const a = frames[bestFrame - dtStep], b = frames[bestFrame]
      const mask = new Uint8Array(w2 * h2)
      for (let y = 1; y < h2 - 1; y++) {
        const fy = y * s2
        for (let x = 1; x < w2 - 1; x++) {
          const o = (fy * W + x * s2) * 4
          const d = Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2])
          if (d > 48) mask[y * w2 + x] = 1
        }
      }
      // Compute bounding box of the main dense motion cluster around peak frame
      const vis = new Uint8Array(w2 * h2)
      const qx = new Int32Array(w2 * h2), qy = new Int32Array(w2 * h2)
      const mBlobs = []
      for (let y = 1; y < h2 - 1; y++) {
        for (let x = 1; x < w2 - 1; x++) {
          const idx = y * w2 + x
          if (!mask[idx] || vis[idx]) continue
          let head = 0, tail = 0
          qx[tail] = x; qy[tail] = y; tail++; vis[idx] = 1
          let sx = 0, sy = 0, cnt = 0, x0 = x, x1 = x, y0 = y, y1 = y
          while (head < tail) {
            const cx = qx[head], cy = qy[head]; head++
            cnt++; sx += cx; sy += cy
            if (cx < x0) x0 = cx; if (cx > x1) x1 = cx
            if (cy < y0) y0 = cy; if (cy > y1) y1 = cy
            for (const [nx, ny] of [[cx - 1, cy], [cx + 1, cy], [cx, cy - 1], [cx, cy + 1]]) {
              if (nx <= 0 || ny <= 0 || nx >= w2 - 1 || ny >= h2 - 1) continue
              const ni = ny * w2 + nx
              if (mask[ni] && !vis[ni]) { vis[ni] = 1; qx[tail] = nx; qy[tail] = ny; tail++ }
            }
          }
          if (cnt >= 10 && cnt <= w2 * h2 * 0.25) {
            mBlobs.push({ cx: (sx / cnt) * s2, cy: (sy / cnt) * s2, areaPx: cnt * s2 * s2, bbox: [x0 * s2, y0 * s2, (x1 + 1) * s2, (y1 + 1) * s2] })
          }
        }
      }
      if (mBlobs.length) {
        // Merge leading & trailing motion rims within 115 px horizontally (same vertical lane ±28 px)
        // so wide objects (e.g. 100 px pencil box) center on the WHOLE object instead of one rim!
        mBlobs.sort((u, v) => v.areaPx - u.areaPx)
        const main = mBlobs[0]
        let ux0 = main.bbox[0], uy0 = main.bbox[1], ux1 = main.bbox[2], uy1 = main.bbox[3]
        let totA = main.areaPx
        for (let j = 1; j < mBlobs.length; j++) {
          const o = mBlobs[j]
          if (o.bbox[0] <= ux1 + 115 && o.bbox[2] >= ux0 - 115 && o.bbox[1] <= uy1 + 28 && o.bbox[3] >= uy0 - 28) {
            if (o.bbox[0] < ux0) ux0 = o.bbox[0]; if (o.bbox[1] < uy0) uy0 = o.bbox[1]
            if (o.bbox[2] > ux1) ux1 = o.bbox[2]; if (o.bbox[3] > uy1) uy1 = o.bbox[3]
            totA += o.areaPx
          }
        }
        const mcx = 0.5 * (ux0 + ux1)
        const mcy = 0.5 * (uy0 + uy1)
        const hw = Math.max(12, Math.min(34, Math.round((ux1 - ux0) * 0.44)))
        const hh = Math.max(10, Math.min(22, Math.round((uy1 - uy0) * 0.52)))
        // Verify with quick ZNCC that this patch actually slides >= 18 px across the clip (rejects static flicker!)
        const testTpl = extractAppearanceTemplate(frames[bestFrame], W, H, mcx, mcy, hw, hh)
        if (testTpl.norm >= 80) {
          const quick = trackSequenceWithTemplate(frames, W, H, testTpl, bestFrame, mcx, mcy)
          const validPts = quick.points.filter(Boolean)
          if (validPts.length >= 8 && quick.meanConf >= 0.58) {
            const netDisp = Math.hypot(validPts.at(-1).x - validPts[0].x, validPts.at(-1).y - validPts[0].y)
            if (netDisp >= Math.max(18, 0.04 * W)) {
              const cand = {
                id: 1,
                seed: { i: bestFrame, x: mcx, y: mcy, halfW: hw, halfH: hh },
                firstFrameIdx: bestFrame,
                cx: mcx,
                cy: mcy,
                radiusPx: Number(Math.max(8, Math.sqrt(totA / Math.PI)).toFixed(1)),
                medAreaPx: Math.round(totA),
                straightness: 0.9,
                netDispPx: Number(netDisp.toFixed(1)),
                pathLenPx: Number(netDisp.toFixed(1)),
                rankScore: netDisp * Math.sqrt(Math.min(totA, 2000)),
                obs: [],
              }
              return { status: 'ok', bg, selected: cand, candidates: [cand] }
            }
          }
        }
      }
    }
    return { status: 'no_object', bg, candidates: [] }
  }

  // Filter genuinely distinct secondary sliding objects (ignores shadow/edge fragments on the same object!)
  const primary = valid[0]
  const distinct = [primary]
  for (let k = 1; k < valid.length; k++) {
    const c = valid[k]
    if (c.netDispPx < Math.max(28, 0.42 * primary.netDispPx)) continue
    if (c.straightness < 0.55) continue
    if (c.medAreaPx < Math.max(64, 0.25 * primary.medAreaPx)) continue
    let sepSum = 0, sepCnt = 0
    for (const o1 of c.obs) {
      const match = primary.obs.find(o0 => Math.abs(o0.i - o1.i) <= step * 2)
      if (match) {
        sepSum += Math.hypot(o1.cx - match.cx, o1.cy - match.cy)
        sepCnt++
      }
    }
    if (sepCnt < 3) continue
    const avgSep = sepSum / sepCnt
    if (avgSep >= Math.max(36, 2.3 * (primary.radiusPx + c.radiusPx))) {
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
  if (firstValid < 0) return -1
  if (firstValid + 2 < n && speeds[firstValid + 1] > 28 && speeds[firstValid + 2] > 28) {
    return firstValid
  }
  // Otherwise scan forward for first sustained motion onset (2 consecutive frames > 28 px/s)
  for (let i = Math.max(1, firstValid + 1); i < n - 1; i++) {
    if (speeds[i] > 28 && speeds[i + 1] > 28) {
      return Math.max(firstValid, i - 1)
    }
  }
  return -1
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
  if (fillRatio < 0.74 || qArea < 0.14 * imgArea) {
    return imageFallback('Detected surface shape is partial or narrow; using relative image-space preview without edge-exit checks.')
  }

  // Require ALL FOUR outer table corners to lie strictly inside the camera frame (margin >= 10 px):
  // if the surface runs off the image border, outer table edges are NOT visible!
  const borderMargin = 10
  const allCornersInside = quad.every(([x, y]) => x >= borderMargin && x <= W - borderMargin && y >= borderMargin && y <= H - borderMargin)
  if (!allCornersInside) {
    return imageFallback('Surface extends to the camera frame border (outer table edges not fully visible); using image-space preview without edge-exit checks.')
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
  const perspBoost = Math.max(1.0, Math.min(1.85, botW / Math.max(10, topW)))
  const aspectEst = Number(Math.max(0.25, Math.min(1.6, (avgH / avgW) * Math.sqrt(perspBoost))).toFixed(4))
  if (aspectEst < 0.36) {
    return imageFallback('Detected surface looks like a narrow strip on a larger table rather than a full tabletop with drop-off edges; using image-space preview.')
  }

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
  const seedFrameIdx = Math.max(0, Math.min(frames.length - 1, seedObj.i ?? 0))
  let halfW = seedObj.halfW || 18
  let halfH = seedObj.halfH || 14
  if (!seedObj.halfW || !seedObj.halfH) {
    // Estimate object size near user tap from foreground blob if available
    const nearBlobs = extractBlobsFromFrame(frames[seedFrameIdx], candRes.bg, W, H, 50)
    const hit = nearBlobs.find(b => Math.hypot(b.cx - seedObj.x, b.cy - seedObj.y) <= 36)
    if (hit) {
      halfW = Math.max(10, Math.min(26, Math.round((hit.bbox[2] - hit.bbox[0]) * 0.6)))
      halfH = Math.max(9, Math.min(22, Math.round((hit.bbox[3] - hit.bbox[1]) * 0.6)))
    }
  }

  // Extract appearance template and track Clip 1 with ZNCC (falls back to watch() only if template lacks texture!)
  const tpl = extractAppearanceTemplate(frames[seedFrameIdx], W, H, seedObj.x, seedObj.y, halfW, halfH)
  let points = null
  let trackingMeanConf = 1.0
  let trackerKind = 'zncc_appearance'
  if (tpl.norm >= 80) {
    const tRes = trackSequenceWithTemplate(frames, W, H, tpl, seedFrameIdx, seedObj.x, seedObj.y)
    if (tRes.meanConf >= 0.55 && tRes.trackedFrac >= 0.45) {
      points = tRes.points
      trackingMeanConf = tRes.meanConf
    }
  }
  if (!points) {
    trackerKind = 'bg_watch_fallback'
    const got = await watch(async i => frames[i], frames.length, W, H, {
      at: { i: seedFrameIdx, x: seedObj.x, y: seedObj.y },
      empty: candRes.bg,
      tell: () => {},
    })
    if (!got || !Array.isArray(got.points)) {
      throw Error('Could not track the selected object cleanly across the video.')
    }
    points = got.points
  }

  const releaseIdx = detectReleaseIndexForward(points, timestamps)
  if (releaseIdx < 0) {
    throw Error('Could not measure a sliding launch in this video — the object never began sustained motion.')
  }
  const tRelease = Number(timestamps[releaseIdx])
  const { cutoffIdx } = computePrefixSliceBounds(timestamps, releaseIdx, FIXED_PREFIX_WINDOW_S)

  // Verify source presentation timestamps across the ENTIRE consumed release prefix (including delayed releases!)
  if (Array.isArray(decoded.missingSourcePtsIndices) && decoded.missingSourcePtsIndices.length > 0) {
    const startCheck = Math.max(0, releaseIdx - 1)
    const badIdx = decoded.missingSourcePtsIndices.find(idx => idx >= startCheck && idx <= cutoffIdx)
    if (badIdx !== undefined) {
      throw Error(
        `Missing verified source presentation timestamp on launch prefix frame #${badIdx + 1} ` +
        `(release at frame #${releaseIdx + 1}). Use a standard >= 20 fps MP4/WebM recording or open Advanced inspector.`
      )
    }
  }

  // Extract valid tracked pixel points from releaseIdx onward
  const trackedPx = []
  const trackedTs = []
  for (let i = releaseIdx; i < points.length; i++) {
    const p = points[i]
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

  // Compute Clip 1 object bounding box in pixels so Clip 2 camera alignment ignores the moving object zone!
  const xs1 = validPx.map(p => p[0]), ys1 = validPx.map(p => p[1])
  const excludeBox = [Math.min(...xs1) - halfW, Math.min(...ys1) - halfH, Math.max(...xs1) + halfW, Math.max(...ys1) + halfH]
  // Refresh clean appearance template right at releaseIdx (sharp pre-blur view of the object!)
  const relPt = points[releaseIdx] || { x: validPx[0][0], y: validPx[0][1] }
  const cleanTemplate = extractAppearanceTemplate(frames[releaseIdx], W, H, relPt.x, relPt.y, halfW, halfH)

  return {
    status: 'ok',
    bg: candRes.bg,
    template: cleanTemplate.norm >= 80 ? cleanTemplate : tpl,
    excludeBox,
    clip1StartPx: validPx[0],
    trackerKind,
    trackingMeanConf,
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
 * Uses Clip 1's appearance template + causal frame-0 camera alignment when provided (completely
 * immune to background/lighting/camera shifts between takes!), falling back cleanly to blob
 * tracking when invoked standalone without a template.
 *
 * CAUSAL ACCESS INVARIANT:
 *   - Reads `frames[i]` strictly ONE frame at a time starting from i = 0.
 *   - Once release onset is detected, computes `cutoffIdx` (releaseIdx + 0.25 s) and STOPS
 *     immediately at `i === cutoffIdx`.
 *   - Physically NEVER accesses `frames[j]` for any `j > cutoffIdx`.
 */
export async function trackAutoPrefixBlind(
  decoded2,
  plane,
  emptyBg,
  { selectedSeed = null, template = null, clip1StartPx = null, excludeBox = null } = {},
) {
  const { frames, timestamps, W, H } = decoded2
  if (!frames || !timestamps || frames.length < MIN_PREFIX_FRAMES) {
    throw Error(`Clip 2 has fewer than ${MIN_PREFIX_FRAMES} frames.`)
  }
  const missingPtsSet = new Set(Array.isArray(decoded2.missingSourcePtsIndices) ? decoded2.missingSourcePtsIndices : [])
  const useTemplate = Boolean(template && template.norm >= 80)

  let releaseIdx = null
  let cutoffIdx = null
  let maxFrameIndexRead = -1
  let camShift = { dx: 0, dy: 0, confidence: 1, applied: false, inliers: 0 }
  let initNcc = null

  const causalFrames = []
  const causalPoints = []
  const causalConfs = []
  let lastPt = selectedSeed ? { x: selectedSeed.x, y: selectedSeed.y } : null
  const maxStepPx = Math.max(45, 0.22 * Math.hypot(W, H))
  const speedThresh = useTemplate ? 28 : 40

  for (let i = 0; i < frames.length; i++) {
    if (cutoffIdx !== null && i > cutoffIdx) break

    const fr = frames[i]
    maxFrameIndexRead = i
    causalFrames.push(fr)

    let pt = null
    let conf = 1.0
    if (useTemplate) {
      if (i === 0) {
        // Strictly causal camera alignment from bg1 vs Clip 2 frame 0 ONLY!
        camShift = estimateCameraShiftCausal(emptyBg, fr, W, H, excludeBox)
        const hintX = clip1StartPx ? (clip1StartPx[0] + camShift.dx) : (template.cx + camShift.dx)
        const hintY = clip1StartPx ? (clip1StartPx[1] + camShift.dy) : (template.cy + camShift.dy)
        let m = matchTemplateZNCC(fr, W, H, template, hintX, hintY, 68, 52, 2)
        if (m.ncc < 0.72) {
          const full = matchTemplateZNCC(fr, W, H, template, W * 0.5, H * 0.5, Math.floor(W * 0.48), Math.floor(H * 0.48), 3)
          if (full.ncc > m.ncc) m = full
        }
        initNcc = m.ncc
        if (m.ncc >= 0.50) {
          pt = { x: m.x, y: m.y }
          conf = m.ncc
        }
      } else if (lastPt) {
        let m = matchTemplateZNCC(fr, W, H, template, lastPt.x, lastPt.y, 24, 20, 2)
        if (m.ncc < 0.60) {
          const wider = matchTemplateZNCC(fr, W, H, template, lastPt.x, lastPt.y, 44, 34, 2)
          if (wider.ncc > m.ncc) m = wider
        }
        conf = m.ncc
        if (m.ncc >= 0.48 && Math.hypot(m.x - lastPt.x, m.y - lastPt.y) <= maxStepPx) {
          pt = { x: m.x, y: m.y }
        }
      } else {
        // Object hadn't entered yet on frame 0; try locating template in current frame
        const m = matchTemplateZNCC(fr, W, H, template, W * 0.5, H * 0.5, Math.floor(W * 0.48), Math.floor(H * 0.48), 3)
        conf = m.ncc
        if (m.ncc >= 0.55) pt = { x: m.x, y: m.y }
      }
    } else if (emptyBg) {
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
    causalConfs.push(conf)

    // Causally decide release onset as soon as 2 consecutive moving steps exceed threshold!
    if (releaseIdx === null && i >= 2) {
      const p0 = causalPoints[i - 2], p1 = causalPoints[i - 1], p2 = causalPoints[i]
      const dt1 = Number(timestamps[i - 1]) - Number(timestamps[i - 2])
      const dt2 = Number(timestamps[i]) - Number(timestamps[i - 1])
      if (p0 && p1 && p2 && dt1 > 1e-4 && dt2 > 1e-4) {
        const s1 = Math.hypot(p1.x - p0.x, p1.y - p0.y) / dt1
        const s2 = Math.hypot(p2.x - p1.x, p2.y - p1.y) / dt2
        if (s1 > speedThresh && s2 > speedThresh) {
          releaseIdx = (i === 2) ? 0 : (i - 2)
          cutoffIdx = computePrefixSliceBounds(timestamps, releaseIdx, FIXED_PREFIX_WINDOW_S).cutoffIdx
          if (cutoffIdx < i) cutoffIdx = i
        }
      }
    }
  }

  if (releaseIdx === null) {
    throw Error('Launch could not be measured in this recording — the object never began sliding.')
  }
  if (cutoffIdx < maxFrameIndexRead) cutoffIdx = maxFrameIndexRead

  if (missingPtsSet.size > 0) {
    for (let k = Math.max(0, releaseIdx - 1); k <= cutoffIdx; k++) {
      if (missingPtsSet.has(k)) {
        throw Error(
          `Clip 2 is missing a verified source timestamp on consumed prefix frame #${k + 1} ` +
          `(release at frame #${releaseIdx + 1}).`
        )
      }
    }
  }

  const tRelease = Number(timestamps[releaseIdx])
  const prefFrames = causalFrames.slice(releaseIdx, cutoffIdx + 1)
  const prefTsAbs = timestamps.slice(releaseIdx, cutoffIdx + 1)
  if (prefFrames.length < MIN_PREFIX_FRAMES) {
    throw Error(
      `Launch could not be measured: only ${prefFrames.length} frames remained in the 0.25 s release window ` +
      `(minimum ${MIN_PREFIX_FRAMES}, release detected at frame #${releaseIdx + 1}).`
    )
  }

  // Refine centroids strictly on the already-read prefix frames ONLY (zero additional frame reads!)
  let prefPts = causalPoints.slice(releaseIdx, cutoffIdx + 1)
  if (!useTemplate) {
    const seedRel = causalPoints[releaseIdx]
      ? { i: 0, x: causalPoints[releaseIdx].x, y: causalPoints[releaseIdx].y }
      : (selectedSeed ? { i: 0, x: selectedSeed.x, y: selectedSeed.y } : null)
    const gotPref = await watch(async j => prefFrames[j], prefFrames.length, W, H, {
      at: seedRel,
      empty: emptyBg || null,
      tell: () => {},
    })
    prefPts = gotPref.points.map((p, idx) => p || causalPoints[releaseIdx + idx])
  }

  const planePtsXZ = []
  const trackedTs = []
  const prefixPx = []
  const alignedDx = camShift.applied ? camShift.dx : 0
  const alignedDy = camShift.applied ? camShift.dy : 0
  for (let i = 0; i < prefPts.length; i++) {
    const p = prefPts[i]
    if (!p) continue
    const ax = p.x - alignedDx
    const ay = p.y - alignedDy
    const wp = applyHomography(plane.H_px_to_plane, [ax, ay])
    if (!wp || !Number.isFinite(wp[0]) || !Number.isFinite(wp[1])) continue
    planePtsXZ.push([Number(wp[0].toFixed(5)), Number(wp[1].toFixed(5))])
    trackedTs.push(Number((Number(prefTsAbs[i]) - tRelease).toFixed(4)))
    prefixPx.push([ax, ay])
  }
  if (planePtsXZ.length < MIN_PREFIX_FRAMES) {
    throw Error(`Launch could not be measured: only ${planePtsXZ.length} tracked detections inside the 0.25 s release window.`)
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

  const prefConfs = causalConfs.slice(releaseIdx, cutoffIdx + 1)
  const prefixMeanNcc = prefConfs.length ? Number((prefConfs.reduce((a, b) => a + b, 0) / prefConfs.length).toFixed(4)) : 1.0
  const releaseRawPt = causalPoints[releaseIdx] || prefPts[0]

  return {
    releaseIdx,
    cutoffIdx,
    maxFrameIndexRead,
    delayedReleaseUsed: releaseIdx > 0,
    camShift,
    initNcc,
    prefixMeanNcc,
    releaseRawPt,
    tRelease,
    prefixCutoffS: Number((Number(timestamps[cutoffIdx]) - tRelease).toFixed(4)),
    startPlaneXZ: [Number(x0.toFixed(5)), Number(z0.toFixed(5))],
    rawPrefixVelXZ: [Number(rawVx.toFixed(5)), Number(rawVz.toFixed(5))],
    prefixPx,
    prefixFramesUsed: nP,
  }
}

/**
 * Complete-clause, property-bound plain-English intervention parser for single-video exploration.
 *
 * STRICT INVARIANTS:
 *   - Parses the COMPLETE request before simulating — NEVER silently discards an unparsed clause,
 *     contradiction, negation, or unsupported second edit!
 *   - Binds percentage and multiplier changes strictly to their own property (e.g., "reduce friction by 50%"
 *     and "50% less friction" both map identically to frictionScale = 0.5 without touching speed).
 *   - Reserves "20% faster" strictly for initial first-load (`allowDefault: true`) or explicit input.
 *   - Makes explicit when interpreting push-force language ("push twice as hard", "harder") as higher
 *     launch speed is an assumption.
 */
export function parseVideoQuestion(rawText, { allowDefault = false } = {}) {
  const txt = String(rawText || '').trim()
  const makeReject = (label, reason, suggestedAlternative, asksMetricUnits = false) => ({
    supported: false,
    reason,
    suggestedAlternative,
    rawQuestion: txt,
    label,
    interpretation: null,
    pushForceAssumption: false,
    speedScale: 1.0,
    angleDeltaDeg: 0.0,
    frictionScale: 1.0,
    asksMetricUnits,
  })

  if (!txt) {
    if (allowDefault) {
      return {
        supported: true,
        reason: null,
        suggestedAlternative: null,
        rawQuestion: 'What if I slide it 20% faster?',
        label: '20% faster',
        interpretation: 'Speed ×1.20 (+20%) · Angle 0° · Friction ×1.00 (observed)',
        pushForceAssumption: false,
        speedScale: 1.2,
        angleDeltaDeg: 0.0,
        frictionScale: 1.0,
        asksMetricUnits: false,
      }
    }
    return makeReject(
      'Empty question',
      'Please enter a what-if question (speed, direction, or surface friction).',
      'What if I slide it 20% faster?',
      false,
    )
  }

  const lower = txt.toLowerCase()
  const asksMetricUnits = /\b(metres?|meters?|cm|centimetres?|centimeters?|mm|millimetres?|millimeters?|inches?|feet|ft|m\/s)\b/i.test(txt)

  // 1) Reject explicitly unsupported physical properties BEFORE any partial match!
  if (/\b(heavy|heavier|lighter|weight|mass|kg|kilograms?|grams?|pounds?|lbs?)\b/.test(lower)) {
    return makeReject(
      'Unsupported: mass change',
      'Changing object mass/weight is not supported in single-video planar mode (under uniform sliding friction, deceleration is independent of mass unless aerodynamic drag or collisions are modelled).',
      'What if I double the friction?',
      asksMetricUnits,
    )
  }
  if (/\b(gravity|moon|mars|bounce|bouncier|restitution|slope|tilted?|ramp|incline|wind|magnet|rope|spring|obstacle|wall|barrier|bumper|spin|backspin|topspin|bigger|smaller|wider|narrower|taller|shorter|shape|size|oil|water|wet)\b/.test(lower)) {
    return makeReject(
      'Unsupported physical edit',
      'This single-video preview supports speed, launch direction, and surface friction changes on a flat surface (3D obstacles, object size/shape, slopes, gravity, wind, or spin require the 3D Workspace editor).',
      'What if I aim 15 degrees left?',
      asksMetricUnits,
    )
  }
  if (/-\s*\d+\s*%|\b(?:0|zero)\s*(?:%\s*)?(?:speed|velocity|fast|push)\b|\b(?:negative|backwards?)\s+speed\b/.test(lower)) {
    return makeReject(
      'Invalid speed value',
      'Invalid launch speed value. Enter a positive speed change (e.g. "20% faster", "30% slower", or "half speed").',
      'What if I slide it 20% slower?',
      asksMetricUnits,
    )
  }
  // Reject negated edit clauses rather than silently dropping "not"/"don't"!
  if (/\b(?:don'?t|do\s+not|didn'?t|won'?t|wouldn'?t|shouldn'?t|never|not)\s+(?:make\s+(?:it\s+)?|slide\s+(?:it\s+)?|push\s+(?:it\s+)?|go\s+|aim\s+)?(?:\d+(?:\.\d+)?\s*%\s*)?(?:faster|slower|harder|softer|smoother|rougher|slippery|double|triple|halve|half|reduce|increase|lower|raise|cut|left|right|change|alter|modify)\b|\bno\s+(?:faster|slower|harder|softer|smoother|rougher|more\s+friction|less\s+friction)\b/.test(lower)) {
    return makeReject(
      'Negated edit not supported',
      'Negated changes (such as "don\'t" or "not faster") do not specify a single target value. State the exact speed, direction, or friction you want instead.',
      'What if I slide it at the same speed?',
      asksMetricUnits,
    )
  }

  let speedScale = 1.0
  let angleDeltaDeg = 0.0
  let frictionScale = 1.0
  let matchedSpeed = false
  let matchedAngle = false
  let matchedFriction = false
  let explicitSameSpeed = false
  let pushForceAssumption = false

  // Normalize hyphens/unicode minus and preserve a mutable remainder to verify 100% of clauses are handled!
  let rem = lower.replace(/[–—]/g, '-')

  const applyMatchAll = (rules, onVal) => {
    const vals = []
    for (const rule of rules) {
      const gRe = new RegExp(rule.re.source, rule.re.flags.includes('g') ? rule.re.flags : rule.re.flags + 'g')
      let m
      while ((m = gRe.exec(rem)) !== null) {
        const v = rule.fn ? rule.fn(m) : rule.val
        vals.push({ v, rule, text: m[0] })
      }
      if (vals.length) {
        rem = rem.replace(gRe, ' ')
      }
    }
    return onVal(vals)
  }

  // 2) FRICTION clauses (verb-object AND noun-modifier forms treated equivalently, stripped cleanly!)
  const fricNoun = '(?:the\\s+)?(?:surface\\s+)?(?:friction|drag|resistance)'
  const fricRules = [
    { re: new RegExp(`\\b(?:no|zero|without)\\s+${fricNoun}\\b|\\bfrictionless\\b`), val: 0.0 },
    { re: new RegExp(`\\b(?:same|unchanged|original|keep\\s+(?:the\\s+)?same)\\s+${fricNoun}\\b|\\b${fricNoun}\\s+(?:is\\s+|stays\\s+)?(?:the\\s+)?(?:same|unchanged)\\b`), val: 1.0 },
    { re: new RegExp(`\\b(?:reduce|lower|decrease|cut|drop)\\s+${fricNoun}\\s+by\\s+(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => 1 - Number(m[1]) / 100 },
    { re: new RegExp(`\\b(?:increase|raise|boost)\\s+${fricNoun}\\s+by\\s+(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => 1 + Number(m[1]) / 100 },
    { re: new RegExp(`\\b${fricNoun}\\s+(?:is\\s+)?(?:reduced|lowered|decreased|cut|dropped)\\s+by\\s+(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => 1 - Number(m[1]) / 100 },
    { re: new RegExp(`\\b${fricNoun}\\s+(?:is\\s+)?(?:increased|raised|boosted)\\s+by\\s+(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => 1 + Number(m[1]) / 100 },
    { re: new RegExp(`(\\d+(?:\\.\\d+)?)\\s*%\\s*(?:less|lower|reduced)\\s+${fricNoun}\\b`), fn: m => 1 - Number(m[1]) / 100 },
    { re: new RegExp(`(\\d+(?:\\.\\d+)?)\\s*%\\s*(?:more|higher|extra|increased)\\s+${fricNoun}\\b`), fn: m => 1 + Number(m[1]) / 100 },
    { re: new RegExp(`\\b(?:set|make)\\s+${fricNoun}\\s+(?:to\\s+)?(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => Number(m[1]) / 100 },
    { re: new RegExp(`\\b(?:double|twice|2x|2\\s*times)\\s+${fricNoun}\\b|\\b${fricNoun}\\s+(?:is\\s+)?(?:doubled|twice|2x|2\\s*times)\\b`), val: 2.0 },
    { re: new RegExp(`\\b(?:triple|3x|3\\s*times)\\s+${fricNoun}\\b|\\b${fricNoun}\\s+(?:is\\s+)?(?:tripled|3x|3\\s*times)\\b`), val: 3.0 },
    { re: new RegExp(`\\b(?:half|halve|0\\.5x)\\s+${fricNoun}\\b|\\bcut\\s+${fricNoun}\\s+in\\s+half\\b|\\b${fricNoun}\\s+(?:is\\s+)?halved\\b`), val: 0.5 },
    { re: new RegExp(`(\\d+(?:\\.\\d+)?)\\s*x\\s+${fricNoun}\\b|\\b${fricNoun}\\s+(?:by\\s+|to\\s+)?(\\d+(?:\\.\\d+)?)\\s*x\\b`), fn: m => Number(m[1] || m[2]) },
    { re: /\b(?:slippery|icy|ice|very\s+smooth)\b/, val: 0.35 },
    { re: new RegExp(`\\b(?:smoother|less\\s+friction|lower\\s+friction|smooth\\s+surface|reduce\\s+${fricNoun}|lower\\s+${fricNoun})\\b`), val: 0.55 },
    { re: new RegExp(`\\b(?:rougher|stickier|more\\s+friction|higher\\s+friction|high\\s+friction|increase\\s+${fricNoun}|raise\\s+${fricNoun})\\b`), val: 1.65 },
  ]
  const fricCheck = applyMatchAll(fricRules, vals => {
    if (!vals.length) return null
    for (const item of vals) {
      if (!Number.isFinite(item.v) || item.v < 0 || item.v > 5.0) {
        return makeReject('Invalid friction value', `Friction multiplier (${item.v}) is outside the supported range [0× .. 5×].`, 'What if I double the friction?', asksMetricUnits)
      }
    }
    const distinct = vals.filter((x, i) => vals.findIndex(y => Math.abs(y.v - x.v) < 1e-3) === i)
    if (distinct.length > 1) {
      return makeReject('Contradictory friction edits', 'Your question specifies conflicting friction changes. Pick one friction setting.', 'What if I reduce friction by 50%?', asksMetricUnits)
    }
    frictionScale = distinct[0].v
    matchedFriction = true
    return null
  })
  if (fricCheck) return fricCheck

  // 3) DIRECTION / ANGLE clauses (stripped cleanly before speed)
  const angleRules = [
    { re: /\b(?:same|unchanged|original)\s+(?:direction|angle|aim)\b/, val: 0.0 },
    { re: /(\d+(?:\.\d+)?)\s*(?:deg|degrees?|°)\s*(?:to\s+the\s+)?(?:left|up|counter-?clockwise)\b/, fn: m => -Number(m[1]) },
    { re: /(\d+(?:\.\d+)?)\s*(?:deg|degrees?|°)\s*(?:to\s+the\s+)?(?:right|down|clockwise)\b/, fn: m => Number(m[1]) },
    { re: /\b(?:aim|push|slide|go|steer|turn|angle)?\s*(?:it\s+)?(?:slightly\s+)?(?:to\s+the\s+)?(?:left|upward|upper\s+lane)\b/, val: -20 },
    { re: /\b(?:avoid|bypass|miss(?:es|ing)?\s+(?:the\s+)?(?:patch|rough))\b/, val: -22 },
    { re: /\b(?:aim|push|slide|go|steer|turn|angle)?\s*(?:it\s+)?(?:slightly\s+)?(?:to\s+the\s+)?(?:right|downward|lower\s+lane)\b/, val: 18 },
    { re: /\b(?:different\s+direction|other\s+way|different\s+angle)\b/, val: -20 },
  ]
  const angleCheck = applyMatchAll(angleRules, vals => {
    if (!vals.length) return null
    for (const item of vals) {
      if (!Number.isFinite(item.v) || Math.abs(item.v) > 75) {
        return makeReject('Invalid angle', `Launch angle change (${item.v}°) is outside the supported range [-75° .. +75°].`, 'What if I aim 15 degrees left?', asksMetricUnits)
      }
    }
    const distinct = vals.filter((x, i) => vals.findIndex(y => Math.abs(y.v - x.v) < 0.5) === i)
    if (distinct.length > 1) {
      return makeReject('Contradictory direction edits', 'Your question asks to aim in conflicting directions. Pick one launch angle.', 'What if I aim 15 degrees left?', asksMetricUnits)
    }
    angleDeltaDeg = distinct[0].v
    matchedAngle = true
    return null
  })
  if (angleCheck) return angleCheck

  // 4) SPEED / PUSH clauses (verb-object AND modifier forms; push-force words explicitly flagged!)
  const spdNoun = '(?:the\\s+)?(?:launch\\s+|initial\\s+)?(?:speed|velocity)'
  const speedRules = [
    { re: /\b(?:same\s+speed|unchanged(?:\s+speed)?|original\s+(?:speed|launch|slide)|as\s+recorded|no\s+change|1x\s*speed|100%\s*speed)\b/, val: 1.0, same: true },
    { re: new RegExp(`\\b(?:increase|raise|boost)\\s+${spdNoun}\\s+by\\s+(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => 1 + Number(m[1]) / 100 },
    { re: new RegExp(`\\b(?:reduce|lower|decrease|cut|drop)\\s+${spdNoun}\\s+by\\s+(\\d+(?:\\.\\d+)?)\\s*%`), fn: m => 1 - Number(m[1]) / 100 },
    { re: /(\d+(?:\.\d+)?)\s*%\s*(?:faster|more\s+speed|higher\s+speed)\b/, fn: m => 1 + Number(m[1]) / 100 },
    { re: /(\d+(?:\.\d+)?)\s*%\s*(?:harder|stronger)\b/, fn: m => 1 + Number(m[1]) / 100, pushAssume: true },
    { re: /(\d+(?:\.\d+)?)\s*%\s*(?:slower|less\s+speed|lower\s+speed)\b/, fn: m => 1 - Number(m[1]) / 100 },
    { re: /(\d+(?:\.\d+)?)\s*%\s*(?:softer|gentler)\b/, fn: m => 1 - Number(m[1]) / 100, pushAssume: true },
    { re: /\b(?:twice|double)\s+(?:as\s+)?(?:fast|the\s+speed|speed)\b|\b(?:double|twice)\s+(?:the\s+)?(?:launch\s+)?velocity\b/, val: 2.0 },
    { re: /\b(?:twice|double)\s+(?:as\s+)?(?:hard|strong)\b|\b(?:double|twice)\s+(?:the\s+)?push\b/, val: 2.0, pushAssume: true },
    { re: /\b(?:half|halve)\s+(?:as\s+)?(?:fast|the\s+speed|speed)\b|\bhalf\s+speed\b/, val: 0.5 },
    { re: /\b(?:half)\s+(?:as\s+)?(?:hard|strong)\b/, val: 0.5, pushAssume: true },
    { re: /(\d+(?:\.\d+)?)\s*x\s*(?:faster|speed|as\s+fast|velocity)\b/, fn: m => Number(m[1]) },
    { re: /(\d+(?:\.\d+)?)\s*x\s*(?:harder|as\s+hard|stronger)\b/, fn: m => Number(m[1]), pushAssume: true },
    { re: /(\d+(?:\.\d+)?)\s*x\b/, fn: m => Number(m[1]) },
    { re: /\b(?:faster|speed\s+up)\b/, val: 1.2 },
    { re: /\b(?:harder|stronger)\b/, val: 1.2, pushAssume: true },
    { re: /\b(?:slower|slow\s+down)\b/, val: 0.8 },
    { re: /\b(?:softer|gentler)\b/, val: 0.8, pushAssume: true },
  ]
  const speedCheck = applyMatchAll(speedRules, vals => {
    if (!vals.length) return null
    for (const item of vals) {
      if (!Number.isFinite(item.v) || item.v < 0.2 || item.v > 3.5) {
        return makeReject('Invalid speed multiplier', `Speed multiplier (${item.v}×) is outside the supported range [0.2× .. 3.5×].`, 'What if I slide it 20% faster?', asksMetricUnits)
      }
    }
    const distinct = vals.filter((x, i) => vals.findIndex(y => Math.abs(y.v - x.v) < 1e-3) === i)
    if (distinct.length > 1) {
      return makeReject('Contradictory speed edits', 'Your question specifies conflicting launch speeds. Pick one speed change.', 'What if I slide it 20% faster?', asksMetricUnits)
    }
    speedScale = distinct[0].v
    matchedSpeed = true
    explicitSameSpeed = vals.some(x => x.rule.same)
    pushForceAssumption = vals.some(x => x.rule.pushAssume)
    return null
  })
  if (speedCheck) return speedCheck

  // 5) Complete-clause residual audit: strip ONLY harmless conversational filler and reject ANY
  //    remaining unhandled edit, number, or meaningful phrase (NEVER silently simulate a subset!)
  const FILLER_WORDS = new Set([
    'what', 'if', 'happens', 'happen', 'would', 'will', 'could', 'can', 'does', 'do', 'did',
    'i', 'we', 'you', 'it', 'its', 'this', 'that', 'the', 'a', 'an', 'some', 'any',
    'object', 'block', 'box', 'puck', 'ball', 'package', 'piece', 'item', 'thing',
    'surface', 'table', 'tabletop', 'floor', 'desk', 'patch', 'spot', 'area', 'region', 'lane',
    'and', 'with', 'but', 'then', 'also', 'while', 'or', 'so', 'at', 'on', 'to', 'by', 'of', 'in', 'for', 'from', 'into', 'onto', 'across', 'along', 'over', 'off', 'out', 'up', 'down',
    'is', 'are', 'was', 'were', 'be', 'being', 'been', 'become', 'becomes', 'became', 'get', 'gets', 'got',
    'make', 'made', 'making', 'let', 'keep', 'kept', 'stay', 'stays', 'have', 'has', 'had',
    'slide', 'slides', 'sliding', 'slid', 'push', 'pushes', 'pushed', 'pushing', 'launch', 'launches', 'launched',
    'throw', 'throws', 'threw', 'move', 'moves', 'moved', 'moving', 'go', 'goes', 'going', 'went',
    'travel', 'travels', 'roll', 'rolls', 'rolling', 'stop', 'stops', 'stopping', 'fall', 'falls', 'falling',
    'edge', 'end', 'reach', 'reaches', 'hit', 'hits', 'distance', 'far', 'farther', 'further',
    'how', 'many', 'much', 'where', 'when', 'still', 'just', 'only', 'slightly', 'bit', 'little', 'very', 'really',
    'please', 'try', 'instead', 'about', 'around', 'roughly', 'approximately', 'here', 'there', 'now', 'next', 'again',
    'meters', 'metres', 'meter', 'metre', 'cm', 'centimeters', 'centimetres', 'mm', 'millimeters', 'millimetres', 'inches', 'feet', 'ft', 'm', 's',
    'same', 'original', 'recorded', 'current', 'initial', 'as', 'than', 'more', 'less',
  ])
  const cleanedRem = rem.replace(/[^a-z0-9%.]+/g, ' ').trim()
  const leftoverTokens = cleanedRem
    ? cleanedRem.split(/\s+/).filter(tok => {
        if (!tok) return false
        if (/\d|%/.test(tok)) return true
        return !FILLER_WORDS.has(tok)
      })
    : []

  if (!matchedSpeed && !matchedAngle && !matchedFriction) {
    return makeReject(
      'Unrecognized question',
      `Could not identify a supported change (speed, direction, or surface friction) in "${txt}". Keeping your previous result unchanged.`,
      'What if I slide it 20% faster?',
      asksMetricUnits,
    )
  }

  // Build crisp label & suggested rewrite from the understood portion (used if leftoverTokens > 0!)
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
    else parts.push(frictionScale < 0.45 ? 'Slippery surface' : `Friction ×${frictionScale.toFixed(2)}`)
  }

  if (leftoverTokens.length > 0) {
    const rewriteBits = []
    if (Math.abs(speedScale - 1.0) > 1e-3) {
      const pct = Math.round((speedScale - 1) * 100)
      rewriteBits.push(pct > 0 ? `slide it ${pct}% faster` : `slide it ${Math.abs(pct)}% slower`)
    }
    if (Math.abs(angleDeltaDeg) > 0.5) {
      rewriteBits.push(angleDeltaDeg < 0 ? `aim ${Math.abs(Math.round(angleDeltaDeg))} degrees left` : `aim ${Math.round(angleDeltaDeg)} degrees right`)
    }
    if (matchedFriction && Math.abs(frictionScale - 1.0) > 1e-3) {
      rewriteBits.push(frictionScale < 1 ? `reduce friction by ${Math.round((1 - frictionScale) * 100)}%` : `increase friction by ${Math.round((frictionScale - 1) * 100)}%`)
    }
    const suggestion = rewriteBits.length ? `What if I ${rewriteBits.join(' and ')}?` : 'What if I slide it 20% faster?'
    return makeReject(
      'Partially unhandled question',
      `Could not apply part of your request ("${leftoverTokens.join(' ')}"). Keeping your previous result unchanged rather than simulating only part of your question.`,
      suggestion,
      asksMetricUnits,
    )
  }

  const spdDesc = Math.abs(speedScale - 1.0) <= 1e-3 ? '×1.00 (same)' : `×${speedScale.toFixed(2)} (${speedScale > 1 ? '+' : ''}${Math.round((speedScale - 1) * 100)}%)`
  const angDesc = Math.abs(angleDeltaDeg) <= 0.5 ? '0°' : `${angleDeltaDeg < 0 ? Math.abs(Math.round(angleDeltaDeg)) + '° left' : Math.round(angleDeltaDeg) + '° right'}`
  const fricDesc = Math.abs(frictionScale - 1.0) <= 1e-3 ? '×1.00 (observed)' : `×${frictionScale.toFixed(2)}`
  const pushNote = pushForceAssumption ? ' · assumes harder/softer push scales launch speed' : ''

  return {
    supported: true,
    reason: null,
    suggestedAlternative: null,
    rawQuestion: txt,
    label: parts.join(' · ') || 'Same speed',
    interpretation: `Speed ${spdDesc} · Angle ${angDesc} · Friction ${fricDesc}${pushNote}`,
    pushForceAssumption,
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
    measuredClip2TerminalState = null,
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

  // Optional revealed Clip 2 measured track (shows observed stop alongside predicted stop on same frame!)
  if (Array.isArray(measuredClip2Px) && measuredClip2Px.length >= 2) {
    ctx.save()
    ctx.strokeStyle = '#9c36b5'
    ctx.lineWidth = 3.2
    ctx.beginPath()
    measuredClip2Px.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.stroke()
    const end = measuredClip2Px.at(-1)
    ctx.fillStyle = '#ffffff'
    ctx.beginPath(); ctx.arc(end[0], end[1], 7.5, 0, Math.PI * 2); ctx.fill()
    ctx.fillStyle = '#9c36b5'
    ctx.beginPath(); ctx.arc(end[0], end[1], 5, 0, Math.PI * 2); ctx.fill()
    const obsTag = measuredClip2TerminalState === 'rest'
      ? 'Observed stop'
      : (measuredClip2TerminalState === 'edge_exit' ? 'Observed exit' : 'Observed end')
    endpointLabels.push({ x: end[0], y: end[1], color: '#9c36b5', text: obsTag })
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
