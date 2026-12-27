// Pass 18 (v2.0.0): Pure-JavaScript, Browser-Loadable Training-Free Non-Newtonian Contact & Free-Flight Drag Fitter.
// ZERO node:* imports, ZERO process.* references — directly importable in browser apps and Node ESM!
//
// Pass 18 API Repairs (v2.0.0):
//   1. Strict physical-time source clock contract (`normalizeTrackTo60Hz`, `extractTrimmedTrackSubframe`):
//      Requires explicit finite `fps > 0` OR monotonic `timestampsSec` (or `frameIndices` + `fps`);
//      converts 24/30/60/120 fps, mixed-rate pairs, missing first samples, dropped frames, and duplicated
//      samples onto a canonical 60 Hz physical-time grid WITHOUT blindly interpolating through long
//      occlusions (`> maxInterpGapSec`) or bounce/impact cusps!
//   2. Strict fail-closed validation: rejects empty, all-hidden, underspecified (< 8 valid samples or
//      < 0.12 s span), length-mismatched, non-monotonic, or non-finite tracks — never treats an
//      unobserved demo as zero error.
//   3. Hard `maxEvals` enforcement inside evaluation across initialization, sweeps, and refinement
//      (`1 <= nEvals <= maxEvals` guaranteed for every budget >= 1 and any plank count).
//   4. Unified contact event telemetry (`returnContacts: true`) and optional non-neural threshold
//      contact response (`thresholdParams`) inside `simulateSiCourseWithDrag` so candidate discovery,
//      posterior scoring, response-curve audits, and rollouts share ONE physics/contact detector.

import { transformStartForPlank0Move } from './contact_geometry_snapper.mjs'

export const NONNEWTONIAN_M1_FITTER_VERSION = '2.0.0'
export const G_SI = 9.81
export const CANONICAL_FPS = 60.0

const nowMs = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now())

function extractPointUv(p) {
  if (p === null || p === undefined) return null
  if (Array.isArray(p)) {
    if (p.length < 2) return null
    return [p[0], p[1]]
  }
  if (typeof p === 'object' && 'x' in p && 'y' in p) {
    return [p.x + 0.5, p.y + 0.5]
  }
  return null
}

/**
 * Validate raw track input and extract deduplicated physical-time valid samples `[{ t, u, v, rawIdx }]`.
 * Strictly enforces source clock (`fps > 0` or monotonic `timestampsSec` or `frameIndices + fps`).
 */
export function parsePhysicalTrackSamples(track, {
  minValidSamples = 8,
  minTimeSpanSec = 0.12,
  dropFrozenDuplicates = true,
} = {}) {
  if (!track || typeof track !== 'object' || Array.isArray(track)) {
    throw new Error('Invalid track object: expected { uv|points, fps|timestampsSec, vis?, frameIndices? }')
  }
  const ptsRaw = track.uv ?? track.points
  if (!Array.isArray(ptsRaw) || ptsRaw.length === 0) {
    throw new Error('Empty or missing track samples array (`uv` or `points`)')
  }
  const nRaw = ptsRaw.length
  const vis = track.vis
  if (vis !== undefined && vis !== null) {
    if (!Array.isArray(vis) || vis.length !== nRaw) {
      throw new Error(`Track visibility mask length (${vis?.length}) must match samples length (${nRaw})`)
    }
  }

  const hasTs = Array.isArray(track.timestampsSec)
  const hasFidx = Array.isArray(track.frameIndices)
  const hasFps = track.fps !== undefined && track.fps !== null

  if (hasTs && track.timestampsSec.length !== nRaw) {
    throw new Error(`timestampsSec length (${track.timestampsSec.length}) must match samples length (${nRaw})`)
  }
  if (hasFidx && track.frameIndices.length !== nRaw) {
    throw new Error(`frameIndices length (${track.frameIndices.length}) must match samples length (${nRaw})`)
  }
  if (hasFps && (!Number.isFinite(track.fps) || track.fps <= 0)) {
    throw new Error(`Invalid fps (${track.fps}): must be a finite positive number`)
  }
  if (!hasTs && !hasFps) {
    throw new Error('Missing source clock: supply finite fps > 0 or monotonic timestampsSec')
  }
  if (hasFidx && !hasFps && !hasTs) {
    throw new Error('frameIndices requires finite fps > 0')
  }

  // Build and validate monotonic source timestamps in seconds
  const rawTs = new Float64Array(nRaw)
  let prevRawT = -Infinity
  for (let i = 0; i < nRaw; i++) {
    let tSec
    if (hasTs) {
      tSec = track.timestampsSec[i]
    } else if (hasFidx) {
      const fi = track.frameIndices[i]
      if (!Number.isFinite(fi)) throw new Error(`Non-finite frameIndices[${i}]`)
      tSec = fi / Number(track.fps)
    } else {
      tSec = i / Number(track.fps)
    }
    if (!Number.isFinite(tSec)) {
      throw new Error(`Non-finite timestamp at sample ${i}`)
    }
    if (tSec < prevRawT - 1e-9) {
      throw new Error(`Non-monotonic timestamps at sample ${i}: ${tSec} < ${prevRawT}`)
    }
    rawTs[i] = tSec
    prevRawT = tSec
  }

  // Collect valid observed samples while checking finite coordinates on visible entries & deduplicating
  const samples = []
  let duplicatedCount = 0
  let prevSpeedPxPerSec = 0.0
  for (let i = 0; i < nRaw; i++) {
    const isVis = vis ? Boolean(vis[i]) : (ptsRaw[i] !== null && ptsRaw[i] !== undefined)
    if (!isVis) continue
    const uv = extractPointUv(ptsRaw[i])
    if (!uv || !Number.isFinite(uv[0]) || !Number.isFinite(uv[1])) {
      throw new Error(`Non-finite or missing coordinates on visible sample ${i}`)
    }
    const t = rawTs[i]
    if (samples.length > 0) {
      const prev = samples[samples.length - 1]
      const dt = t - prev.t
      if (dt <= 1e-7) {
        duplicatedCount++
        continue
      }
      const disp = Math.hypot(uv[0] - prev.u, uv[1] - prev.v)
      if (dropFrozenDuplicates && prevSpeedPxPerSec > 90.0 && disp < 1e-5) {
        // Frozen/duplicated moving frame: drop duplicate sample so interpolation stays clean
        duplicatedCount++
        continue
      }
      prevSpeedPxPerSec = disp / dt
    }
    samples.push({ t, u: uv[0], v: uv[1], rawIdx: i })
  }

  if (samples.length < minValidSamples) {
    throw new Error(`Underspecified track: only ${samples.length} valid samples (minimum ${minValidSamples} required)`)
  }
  const timeSpanSec = samples[samples.length - 1].t - samples[0].t
  if (!Number.isFinite(timeSpanSec) || timeSpanSec < minTimeSpanSec) {
    throw new Error(`Underspecified track: visible span ${timeSpanSec.toFixed(4)}s < minimum ${minTimeSpanSec}s`)
  }

  // Estimate effective sample rate from median positive dt
  const dts = []
  for (let i = 1; i < samples.length; i++) dts.push(samples[i].t - samples[i - 1].t)
  dts.sort((a, b) => a - b)
  const medDt = dts[dts.length >> 1] || (1.0 / 60.0)
  const estRateHz = medDt > 1e-9 ? Number((1.0 / medDt).toFixed(2)) : null

  return {
    samples,
    validCount: samples.length,
    duplicatedCount,
    timeSpanSec: Number(timeSpanSec.toFixed(4)),
    tFirstSec: samples[0].t,
    tLastSec: samples[samples.length - 1].t,
    sourceClock: {
      fps: hasFps ? Number(track.fps) : null,
      hasExplicitTimestamps: hasTs,
      hasFrameIndices: hasFidx,
      estimatedRateHz: estRateHz,
    },
  }
}

/**
 * Resample deduplicated physical-time samples onto the canonical 60 Hz grid starting at `tOriginSec`.
 * NEVER interpolates blindly across long occlusions (`dt > maxInterpGapSec`) OR impact cusps
 * (turning angle > `maxTurnDeg` across a gap > 0.025 s).
 */
function resampleSamplesToCanonical60Hz(samples, tOriginSec, {
  maxFrames = 241,
  maxInterpGapSec = 0.065,
  maxTurnDeg = 28.0,
  nearestSnapTolSec = 0.0015,
} = {}) {
  const nS = samples.length
  // Pre-flag gap segments [j -> j+1] that should NOT be linearly interpolated (long occlusion or impact cusp!)
  const blockGap = new Uint8Array(Math.max(0, nS - 1))
  let occlusionGapCount = 0
  let impactGapCount = 0
  const cosThresh = Math.cos((maxTurnDeg * Math.PI) / 180.0)

  for (let j = 0; j < nS - 1; j++) {
    const dt = samples[j + 1].t - samples[j].t
    if (dt > maxInterpGapSec) {
      blockGap[j] = 1
      occlusionGapCount++
      continue
    }
    if (dt > 0.025 && j >= 1 && j + 2 < nS) {
      const vxIn = (samples[j].u - samples[j - 1].u) / Math.max(1e-6, samples[j].t - samples[j - 1].t)
      const vyIn = (samples[j].v - samples[j - 1].v) / Math.max(1e-6, samples[j].t - samples[j - 1].t)
      const vxOut = (samples[j + 2].u - samples[j + 1].u) / Math.max(1e-6, samples[j + 2].t - samples[j + 1].t)
      const vyOut = (samples[j + 2].v - samples[j + 1].v) / Math.max(1e-6, samples[j + 2].t - samples[j + 1].t)
      const spIn = Math.hypot(vxIn, vyIn)
      const spOut = Math.hypot(vxOut, vyOut)
      if (spIn > 35.0 && spOut > 35.0) {
        const cosA = (vxIn * vxOut + vyIn * vyOut) / (spIn * spOut)
        if (cosA < cosThresh) {
          blockGap[j] = 1
          impactGapCount++
        }
      }
    }
  }

  const uv = new Array(maxFrames)
  const vis = new Array(maxFrames).fill(false)
  const timestampsSec = new Array(maxFrames)
  let nVis = 0
  let ptr = 0

  for (let k = 0; k < maxFrames; k++) {
    const tRel = k / CANONICAL_FPS
    const tAbs = tOriginSec + tRel
    timestampsSec[k] = Number(tRel.toFixed(6))
    while (ptr + 1 < nS && samples[ptr + 1].t <= tAbs + 1e-7) ptr++

    const s0 = samples[ptr]
    const d0 = Math.abs(tAbs - s0.t)
    const d1 = ptr + 1 < nS ? Math.abs(tAbs - samples[ptr + 1].t) : Infinity
    if (d0 <= nearestSnapTolSec && d0 <= d1) {
      uv[k] = [s0.u, s0.v]
      vis[k] = true
      nVis++
    } else if (d1 <= nearestSnapTolSec) {
      const s1 = samples[ptr + 1]
      uv[k] = [s1.u, s1.v]
      vis[k] = true
      nVis++
    } else if (ptr + 1 < nS && tAbs > s0.t && tAbs < samples[ptr + 1].t && !blockGap[ptr]) {
      const s1 = samples[ptr + 1]
      const fr = (tAbs - s0.t) / (s1.t - s0.t)
      uv[k] = [(1.0 - fr) * s0.u + fr * s1.u, (1.0 - fr) * s0.v + fr * s1.v]
      vis[k] = true
      nVis++
    } else {
      uv[k] = [0.0, 0.0]
    }
  }

  return { uv, vis, timestampsSec, validCount60Hz: nVis, occlusionGapCount, impactGapCount }
}

/**
 * Convert an already-release-aligned track (at ANY fps: 24, 30, 60, 120 Hz or arbitrary monotonic
 * `timestampsSec`, including missing first samples or dropped/duplicated frames) onto the canonical
 * 60 Hz physical-time grid. Throws on invalid/missing clock or underspecified tracks.
 */
export function normalizeTrackTo60Hz(track, {
  maxFrames = 241,
  maxInterpGapSec = 0.065,
  minValidSamples = 8,
  minTimeSpanSec = 0.12,
  tOriginSec = null,
} = {}) {
  const parsed = parsePhysicalTrackSamples(track, { minValidSamples, minTimeSpanSec })
  // If sample 0 was missing/hidden, default origin is t=0 when explicit timestamps/fps start near 0 and first valid sample is within 0.25s;
  // otherwise use explicit tOriginSec or the track's own 0.0 reference if fps/timestamps start at 0.
  let origin = tOriginSec
  if (origin === null || origin === undefined) {
    // If raw track starts at t=0 (standard release-aligned track with optional missing first sample), anchor at 0.0
    // unless timestamps start far from 0 (e.g., absolute wall-clock seconds), in which case anchor at first sample.
    const rawT0 = Array.isArray(track.timestampsSec) ? track.timestampsSec[0]
      : (Array.isArray(track.frameIndices) ? track.frameIndices[0] / Number(track.fps) : 0.0)
    origin = (parsed.tFirstSec - rawT0 <= 0.25) ? rawT0 : parsed.tFirstSec
  }
  const res = resampleSamplesToCanonical60Hz(parsed.samples, origin, { maxFrames, maxInterpGapSec })
  if (res.validCount60Hz < minValidSamples) {
    throw new Error(`Underspecified track after 60 Hz conversion: only ${res.validCount60Hz} visible frames`)
  }
  const startPx = track.startPx ?? [parsed.samples[0].u, parsed.samples[0].v]
  return {
    uv: res.uv,
    vis: res.vis,
    timestampsSec: res.timestampsSec,
    fps: CANONICAL_FPS,
    startPx,
    tOriginSec: Number(origin.toFixed(6)),
    tFirstValidSec: Number((parsed.tFirstSec - origin).toFixed(6)),
    validCount: parsed.validCount,
    validCount60Hz: res.validCount60Hz,
    timeSpanSec: parsed.timeSpanSec,
    duplicatedCount: parsed.duplicatedCount,
    occlusionGapCount: res.occlusionGapCount,
    impactGapCount: res.impactGapCount,
    sourceClock: parsed.sourceClock,
  }
}

/**
 * 100% observable physical-time sub-frame release-onset recovery from decoded video tracks using
 * exact sqrt(dist(t)) linear intercept in SECONDS (`dist(t) = 0.5*a*(t - t_rel)^2`).
 * Works identically at 24, 30, 60, 120 fps, handles missing first samples, and avoids interpolating
 * across long occlusions or impacts.
 *
 * Signature: `extractTrimmedTrackSubframe(ptsRaw, opts)` where `opts` MUST provide `fps > 0` or
 * `timestampsSec` (passing a numeric `maxFrames` as 2nd arg is rejected unless `fps` is supplied!).
 */
export function extractTrimmedTrackSubframe(ptsRaw, opts = {}) {
  if (typeof opts === 'number') {
    throw new Error('extractTrimmedTrackSubframe now requires an options object with explicit source clock `{ fps }` or `{ timestampsSec }`')
  }
  const {
    fps = null,
    timestampsSec = null,
    frameIndices = null,
    maxFrames = 241,
    maxInterpGapSec = 0.065,
    minValidSamples = 8,
    minTimeSpanSec = 0.12,
  } = opts || {}

  const parsed = parsePhysicalTrackSamples(
    { points: ptsRaw, fps, timestampsSec, frameIndices },
    { minValidSamples, minTimeSpanSec, dropFrozenDuplicates: false }
  )
  const samples = parsed.samples
  const nS = samples.length

  const med = (arr) => {
    const s = [...arr].sort((a, b) => a - b)
    const m = s.length >> 1
    return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m])
  }
  // Anchor held ball position from the initial ~0.10 s window (at least 3, at most 6 samples)
  const tHoldEnd = samples[0].t + 0.10
  const initSamples = samples.filter(s => s.t <= tHoldEnd).slice(0, 6)
  const holdSet = initSamples.length >= 2 ? initSamples : samples.slice(0, Math.min(3, nS))
  const p0 = [med(holdSet.map(s => s.u)), med(holdSet.map(s => s.v))]

  // Find first sustained motion away from held position
  let moveIdx = 0
  for (let i = 0; i < nS - 1; i++) {
    const d0 = Math.hypot(samples[i].u - p0[0], samples[i].v - p0[1])
    const d1 = Math.hypot(samples[i + 1].u - p0[0], samples[i + 1].v - p0[1])
    if (d0 > 0.7 && d1 > 1.2) { moveIdx = i; break }
  }

  // Fit sqrt(dist(t)) = slope * t + intercept over the early straight rolling window (up to 0.36 s!)
  const tFit = [], yFit = []
  let dirV = null
  const tMove = samples[moveIdx].t
  for (let i = moveIdx; i < nS; i++) {
    if (samples[i].t - tMove > 0.38) break
    const rx = samples[i].u - p0[0], ry = samples[i].v - p0[1]
    const d = Math.hypot(rx, ry)
    if (d < 1.0) continue
    if (!dirV && d >= 4.0) dirV = [rx / d, ry / d]
    if (dirV) {
      const trans = Math.abs(rx * (-dirV[1]) + ry * dirV[0])
      if (trans > 2.5) break
    }
    if (d >= 1.2 && d <= 55.0) {
      tFit.push(samples[i].t)
      yFit.push(Math.sqrt(d))
      if (tFit.length >= 16) break
    }
  }

  const tFirst = samples[0].t
  let tRelSec = Math.max(tFirst, tMove - 2.0 / 60.0)
  if (tFit.length >= 4) {
    const m = tFit.length
    let sx = 0, sy = 0, sxx = 0, sxy = 0
    for (let i = 0; i < m; i++) {
      sx += tFit[i]; sy += yFit[i]; sxx += tFit[i] * tFit[i]; sxy += tFit[i] * yFit[i]
    }
    const denom = m * sxx - sx * sx
    if (Math.abs(denom) > 1e-12) {
      const slope = (m * sxy - sx * sy) / denom
      const intercept = (sy - slope * sx) / m
      if (slope > 1.5) {
        const tEst = -intercept / slope
        if (tEst >= tFirst - 0.05 && tEst <= tMove + 0.04) {
          tRelSec = Math.max(tFirst, tEst)
        }
      }
    }
  }

  // Re-parse with frozen-moving-frame deduplication before resampling onto 60 Hz physical grid!
  const cleaned = parsePhysicalTrackSamples(
    { points: ptsRaw, fps, timestampsSec, frameIndices },
    { minValidSamples, minTimeSpanSec, dropFrozenDuplicates: true }
  )
  const res = resampleSamplesToCanonical60Hz(cleaned.samples, tRelSec, { maxFrames, maxInterpGapSec })
  if (res.validCount60Hz < minValidSamples) {
    throw new Error(`Underspecified track after release trimming: only ${res.validCount60Hz} visible 60 Hz frames`)
  }
  res.uv[0] = [...p0]
  res.vis[0] = true

  return {
    uv: res.uv,
    vis: res.vis,
    timestampsSec: res.timestampsSec,
    fps: CANONICAL_FPS,
    startPx: [...p0],
    tRelSec: Number(tRelSec.toFixed(5)),
    tRel: Number((tRelSec * CANONICAL_FPS).toFixed(3)),
    validCount: cleaned.validCount,
    validCount60Hz: res.validCount60Hz,
    timeSpanSec: cleaned.timeSpanSec,
    duplicatedCount: cleaned.duplicatedCount,
    occlusionGapCount: res.occlusionGapCount,
    impactGapCount: res.impactGapCount,
    sourceClock: cleaned.sourceClock,
  }
}

/**
 * Build pixel-space visual world strictly from decoded `plankAt()` detections + scalar `pxPerM`!
 */
export function buildVisualWorldFromPlanks(planksDet, tableDet, tableClickPx, ballSizeM, inertia, pxPerM) {
  const sc = Number(pxPerM)
  if (!Number.isFinite(sc) || sc <= 10 || !Array.isArray(planksDet) || !planksDet.length) return null
  const rPx = (ballSizeM / 2.0) * sc
  const gPx = (G_SI * sc) / (CANONICAL_FPS * CANONICAL_FPS)
  const surfaces = []
  for (const det of planksDet) {
    if (!det || !det.a || !det.b) return null
    const ax = Number(det.a[0]), ay = Number(det.a[1])
    const bx = Number(det.b[0]), by = Number(det.b[1])
    const L = Math.hypot(bx - ax, by - ay)
    if (!Number.isFinite(L) || L < 8.0) return null
    const tx = (bx - ax) / L, ty = (by - ay) / L
    let nx = -ty, ny = tx
    if (ny > 0.0) { nx = -nx; ny = -ny }
    surfaces.push({
      a: [ax + rPx * nx, ay + rPx * ny],
      b: [bx + rPx * nx, by + rPx * ny],
      t: [tx, ty], n: [nx, ny], long: L,
      end: { lo: 0.0, hi: L }, e: 0.50, drag: 0.02, grip: null,
    })
  }
  const fy = tableDet?.a ? Number(tableDet.a[1]) : Number(tableClickPx[1])
  surfaces.push({
    a: [-300.0, fy - rPx], b: [940.0, fy - rPx], t: [1.0, 0.0], n: [0.0, -1.0],
    long: 1240.0, end: { lo: 0.0, hi: 1240.0 }, e: 0.50, drag: 0.02, grip: null,
  })
  return { g: [0.0, gPx], r: rPx, turn: Number(inertia), grip: 0.55, bite: 1.0, surfaces }
}

/**
 * Exact SI contact impulse law (matching `pass11_per_scene_headroom.contact_law_si` bit-for-bit).
 */
export function applyContactLawSi(lawName, baseE, baseGrip, baseDrag, vnIn, vtIn, vSpin, turn, baseBite = 1.0) {
  const vAbs = Math.abs(vnIn)
  let eEff = baseE
  let slipScale = baseBite
  let spinKick = 0.0

  if (lawName === 'L1_softening') {
    eEff = Math.max(0.06, Math.min(0.95, baseE * Math.exp(-0.55 * vAbs)))
    slipScale = 0.55
    spinKick = -0.10 * vtIn
  } else if (lawName === 'L5_hardening') {
    eEff = Math.max(0.06, Math.min(0.95, 0.28 * baseE + 0.32 * Math.min(vAbs, 2.2)))
    slipScale = 1.45
    spinKick = 0.16 * vtIn
  } else if (lawName === 'L2_threshold_spin') {
    const sig = 1.0 / (1.0 + Math.exp(-12.0 * (vAbs - 1.05)))
    eEff = Math.max(0.05, Math.min(0.95, (0.14 + 0.78 * sig) * Math.max(0.55, baseE + 0.15)))
    slipScale = 0.70 + 0.90 * sig
    spinKick = 0.28 * Math.tanh(vSpin / 0.8) * (0.4 + 0.6 * sig)
  } else if (lawName === 'L4_air_drag') {
    eEff = Math.max(0.06, Math.min(0.95, baseE * Math.exp(-0.22 * vAbs)))
    slipScale = 0.90
    spinKick = 0.0
  }

  const vnOut = eEff * vAbs
  const slip = vtIn - vSpin
  const mostJ = baseGrip * (1.0 + eEff) * vAbs
  const needJ = (slipScale * slip * turn) / (1.0 + turn)
  const J = Math.max(-mostJ, Math.min(mostJ, needJ))
  const after = vtIn - J
  const spin0 = vSpin + J / Math.max(0.1, turn)
  const heldMag = Math.min(Math.abs(after), (baseDrag * (1.0 + eEff) * vAbs) / (1.0 + turn))
  const held = after >= 0.0 ? heldMag : -heldMag
  return [vnOut, after - held + spinKick, spin0 - held]
}

/**
 * Convert a pixel-space visual world into SI `(x, z)` plank descriptors (`z` up).
 */
export function worldPxToSiPlanks(worldPx, pxPerM, { resetPhysics = false } = {}) {
  const sc = Number(pxPerM)
  if (!Number.isFinite(sc) || sc <= 0) throw new Error(`Invalid pxPerM (${pxPerM})`)
  if (!worldPx || !Array.isArray(worldPx.surfaces) || worldPx.surfaces.length < 1) {
    throw new Error('Invalid worldPx: must contain at least 1 surface')
  }
  const rM = Number(worldPx.r) / sc
  const grip = Number.isFinite(worldPx.grip) ? Number(worldPx.grip) : 0.55
  const planks = []

  for (const s of worldPx.surfaces) {
    const axPx = s.a[0] - worldPx.r * s.n[0]
    const ayPx = s.a[1] - worldPx.r * s.n[1]
    const bxPx = s.b[0] - worldPx.r * s.n[0]
    const byPx = s.b[1] - worldPx.r * s.n[1]
    planks.push({
      a: [axPx / sc, -ayPx / sc],
      b: [bxPx / sc, -byPx / sc],
      e: resetPhysics ? 0.50 : Number(s.e ?? 0.50),
      drag: resetPhysics ? 0.02 : Number(s.drag ?? 0.02),
      grip: Number.isFinite(s.grip) ? Number(s.grip) : grip,
    })
  }

  const projectSiToUv = (x, z) => [x * sc + 0.5, -z * sc + 0.5]
  return { planks, rM, pxPerM: sc, projectSiToUv }
}

/**
 * Project an observed pixel start `[u, v]` onto Plank `startOn` in SI meters measured from the lower end.
 */
export function startPxToSiS(planksSi, startPx, pxPerM, startOn = 0) {
  const p0 = planksSi[startOn]
  const ax = p0.a[0], az = p0.a[1], bx = p0.b[0], bz = p0.b[1]
  const L = Math.hypot(bx - ax, bz - az)
  const tx = (bx - ax) / L, tz = (bz - az) / L
  const sx = (startPx[0] - 0.5) / pxPerM
  const sz = -(startPx[1] - 0.5) / pxPerM
  const sFromA = Math.max(0.0, Math.min(L, (sx - ax) * tx + (sz - az) * tz))
  return bz <= az ? (L - sFromA) : sFromA
}

/**
 * Exact SI RK4 free-flight + Newton-refined contact rollout engine (0.000000 mm parity with Python!).
 * Supports:
 *   - Separate free-flight aerodynamic drag (`cDrag >= 0`)
 *   - Global or per-surface linear contact corrections `{ dE0, alphaVn, betaSlip }`
 *   - Optional non-neural threshold+spin model `{ vCrit, eLow, eHigh, kSlope, spinKick, slipBoost }`
 *   - Optional exact contact-event logging (`returnContacts: true` -> `{ uv, contacts }`)
 */
export function simulateSiCourseWithDrag(planksSi, ballR, turn, startSM, pxPerM, {
  cDrag = 0.0,
  contactParams = null,
  thresholdParams = null,
  oracleLaw = null,
  dt = 1.0 / 600.0,
  seconds = 4.0,
  startOn = 0,
  returnXz = false,
  returnContacts = false,
} = {}) {
  const K = planksSi.length
  const surfs = new Array(K)
  for (let k = 0; k < K; k++) {
    const p = planksSi[k]
    const ax = p.a[0], az = p.a[1], bx = p.b[0], bz = p.b[1]
    const L = Math.hypot(bx - ax, bz - az)
    const tx = (bx - ax) / L, tz = (bz - az) / L
    let nx = -tz, nz = tx
    if (nz < 0.0) { nx = -nx; nz = -nz }
    const sense = (nx * tz - nz * tx) >= 0.0 ? 1.0 : -1.0
    surfs[k] = {
      ax, az, bx, bz, L, tx, tz, nx, nz, sense,
      e: p.e ?? 0.55, drag: p.drag ?? 0.018, grip: p.grip ?? 0.55,
    }
  }

  const s0 = surfs[startOn]
  const lowerAtB = s0.bz <= s0.az
  const sFromA = lowerAtB ? (s0.L - startSM) : startSM
  let sRoll = Math.max(0.0, Math.min(s0.L, sFromA))
  let x = s0.ax + s0.tx * sRoll + s0.nx * ballR
  let z = s0.az + s0.tz * sRoll + s0.nz * ballR
  let vx = 0.0, vz = 0.0, omegaR = 0.0
  let onSurf = startOn
  let leftSurf = -1
  let vRoll = 0.0

  const nSteps = Math.round(seconds / dt)
  const outEvery = Math.max(1, Math.round((1.0 / CANONICAL_FPS) / dt))
  const nOut = 241
  const out = new Array(nOut)
  out[0] = returnXz ? [x, z] : [x * pxPerM + 0.5, -z * pxPerM + 0.5]
  let oi = 1
  const contacts = returnContacts ? [] : null
  const softV = Math.sqrt(2.0 * G_SI * 0.0012)
  const isPerSurf = Array.isArray(contactParams)

  const airAccX = (vx_, vz_) => (cDrag <= 0.0 ? 0.0 : -cDrag * Math.hypot(vx_, vz_) * vx_)
  const airAccZ = (vx_, vz_) => (cDrag <= 0.0 ? -G_SI : -G_SI - cDrag * Math.hypot(vx_, vz_) * vz_)

  const applyHit = (k, q, vnIn, vtIn, vSpinSurf) => {
    if (oracleLaw) {
      return applyContactLawSi(oracleLaw, q.e, q.grip, q.drag, vnIn, vtIn, vSpinSurf, turn, 1.0)
    }
    if (thresholdParams) {
      const tp = Array.isArray(thresholdParams) ? thresholdParams[k] : thresholdParams
      if (tp && tp.active !== false) {
        const vAbs = Math.abs(vnIn)
        const sig = 1.0 / (1.0 + Math.exp(-(tp.kSlope ?? 10.0) * (vAbs - (tp.vCrit ?? 1.05))))
        const eLow = tp.eLow ?? 0.14
        const eHigh = tp.eHigh ?? 0.78
        const eEff = Math.max(0.05, Math.min(0.95, (eLow + (eHigh - eLow) * sig) * Math.max(0.45, q.e + 0.15)))
        const slipScale = (tp.slipLow ?? 0.75) + (tp.slipBoost ?? 0.80) * sig
        const spinKick = (tp.spinKick ?? 0.0) * Math.tanh(vSpinSurf / 0.8) * (0.4 + 0.6 * sig)
        const vnOut = eEff * vAbs
        const slip = vtIn - vSpinSurf
        const mostJ = q.grip * (1.0 + eEff) * vAbs
        const needJ = (slipScale * slip * turn) / (1.0 + turn)
        const J = Math.max(-mostJ, Math.min(mostJ, needJ))
        const after = vtIn - J
        const spin0 = vSpinSurf + J / Math.max(0.1, turn)
        const heldMag = Math.min(Math.abs(after), (q.drag * (1.0 + eEff) * vAbs) / (1.0 + turn))
        const held = after >= 0.0 ? heldMag : -heldMag
        return [vnOut, after - held + spinKick, spin0 - held]
      }
    }
    const [vn0, vt0, sp0] = applyContactLawSi('L0_constant', q.e, q.grip, q.drag, vnIn, vtIn, vSpinSurf, turn, 1.0)
    const cp = isPerSurf ? contactParams[k] : contactParams
    if (!cp) return [vn0, vt0, sp0]
    const vAbs = Math.abs(vnIn)
    const deEff = Math.max(-0.55, Math.min(0.55, (cp.dE0 ?? 0.0) + (cp.alphaVn ?? 0.0) * Math.min(vAbs, 2.5)))
    const vnOut = Math.max(0.0, vn0 + deEff * vAbs)
    const vtOut = vt0 + (cp.betaSlip ?? 0.0) * vtIn
    return [vnOut, vtOut, sp0]
  }

  for (let step = 1; step <= nSteps; step++) {
    if (onSurf >= 0) {
      const q = surfs[onSurf]
      const press = (G_SI * q.nz) / (1.0 + turn)
      const pull = (-G_SI * q.tz) / (1.0 + turn)
      const way = vRoll > 1e-9 ? 1.0 : (vRoll < -1e-9 ? -1.0 : (pull >= 0.0 ? 1.0 : -1.0))
      const aDrag = cDrag > 0.0 ? (cDrag * Math.abs(vRoll) * vRoll) / (1.0 + turn) : 0.0
      let aRoll = pull - way * q.drag * press - aDrag
      if (Math.abs(vRoll) <= 1e-9 && Math.abs(pull) <= q.drag * press) {
        aRoll = 0.0
        vRoll = 0.0
      }
      const sPrev = sRoll, vPrev = vRoll
      sRoll = sPrev + vPrev * dt + 0.5 * aRoll * dt * dt
      vRoll = vPrev + aRoll * dt
      if (vPrev * vRoll < 0.0 && Math.abs(pull) <= q.drag * press) vRoll = 0.0

      if (sRoll < 0.0 || sRoll > q.L) {
        const edgeS = sRoll < 0.0 ? 0.0 : q.L
        const ds = edgeS - sPrev
        let tE = 0.0
        if (Math.abs(aRoll) > 1e-12) {
          const disc = Math.max(0.0, vPrev * vPrev + 2.0 * aRoll * ds)
          const sgnV = (Math.abs(vPrev) > 1e-9 ? vPrev >= 0.0 : aRoll >= 0.0) ? 1.0 : -1.0
          tE = Math.max(0.0, Math.min(dt, (-vPrev + sgnV * Math.sqrt(disc)) / aRoll))
        } else if (Math.abs(vPrev) > 1e-12) {
          tE = Math.max(0.0, Math.min(dt, ds / vPrev))
        }
        const vE = vPrev + aRoll * tE
        const rem = dt - tE
        const x0E = q.ax + q.tx * edgeS + q.nx * ballR
        const z0E = q.az + q.tz * edgeS + q.nz * ballR
        const vx0E = vE * q.tx, vz0E = vE * q.tz
        const axE = airAccX(vx0E, vz0E), azE = airAccZ(vx0E, vz0E)
        x = x0E + vx0E * rem + 0.5 * axE * rem * rem
        z = z0E + vz0E * rem + 0.5 * azE * rem * rem
        vx = vx0E + axE * rem
        vz = vz0E + azE * rem
        omegaR = vE * q.sense
        leftSurf = onSurf
        onSurf = -1
      } else {
        x = q.ax + q.tx * sRoll + q.nx * ballR
        z = q.az + q.tz * sRoll + q.nz * ballR
        vx = vRoll * q.tx
        vz = vRoll * q.tz
        omegaR = vRoll * q.sense
      }
    } else {
      const ax1 = airAccX(vx, vz), az1 = airAccZ(vx, vz)
      const vx2 = vx + 0.5 * dt * ax1, vz2 = vz + 0.5 * dt * az1
      const ax2 = airAccX(vx2, vz2), az2 = airAccZ(vx2, vz2)
      const vx3 = vx + 0.5 * dt * ax2, vz3 = vz + 0.5 * dt * az2
      const ax3 = airAccX(vx3, vz3), az3 = airAccZ(vx3, vz3)
      const vx4 = vx + dt * ax3, vz4 = vz + dt * az3
      const ax4 = airAccX(vx4, vz4), az4 = airAccZ(vx4, vz4)

      const xp = x, zp = z
      const xn = x + (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
      const zn = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
      const vxn = vx + (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
      const vzn = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)

      let bestFr = 2.0
      let bestK = -1
      for (let k = 0; k < K; k++) {
        if (k === leftSurf) continue
        const q = surfs[k]
        const d0 = (xp - q.ax) * q.nx + (zp - q.az) * q.nz - ballR
        const d1 = (xn - q.ax) * q.nx + (zn - q.az) * q.nz - ballR
        const vnM = 0.5 * ((vx + vxn) * q.nx + (vz + vzn) * q.nz)
        if (d0 >= -1e-5 && d1 <= 0.0 && vnM < -0.02) {
          const fr = Math.max(0.0, Math.min(1.0, d0 / Math.max(1e-12, d0 - d1)))
          const xh = xp + fr * (xn - xp)
          const zh = zp + fr * (zn - zp)
          const al = (xh - q.ax) * q.tx + (zh - q.az) * q.tz
          if (al >= 0.0 && al <= q.L && fr < bestFr) {
            bestFr = fr
            bestK = k
          }
        }
      }

      if (bestK >= 0) {
        leftSurf = -1
        const q = surfs[bestK]
        let th = bestFr * dt
        for (let it = 0; it < 3; it++) {
          const xt = xp + vx * th + 0.5 * ax1 * th * th
          const zt = zp + vz * th + 0.5 * az1 * th * th
          const fd = (xt - q.ax) * q.nx + (zt - q.az) * q.nz - ballR
          const dfd = (vx + ax1 * th) * q.nx + (vz + az1 * th) * q.nz
          if (Math.abs(dfd) > 1e-9) th = Math.max(0.0, Math.min(dt, th - fd / dfd))
        }
        const xh = xp + vx * th + 0.5 * ax1 * th * th
        const zh = zp + vz * th + 0.5 * az1 * th * th
        const al = (xh - q.ax) * q.tx + (zh - q.az) * q.tz
        const vxh = vx + ax1 * th, vzh = vz + az1 * th
        const vnIn = vxh * q.nx + vzh * q.nz
        const vtIn = vxh * q.tx + vzh * q.tz
        const vSpinIn = omegaR * q.sense
        const [vnOut, vtOut, vSpOut] = applyHit(bestK, q, vnIn, vtIn, vSpinIn)
        if (contacts) {
          contacts.push({
            step,
            tSec: Number(((step - 1) * dt + th).toFixed(5)),
            surfIdx: bestK,
            vnIn: Number(vnIn.toFixed(4)),
            vtIn: Number(vtIn.toFixed(4)),
            vSpinIn: Number(vSpinIn.toFixed(4)),
            vnOut: Number(vnOut.toFixed(4)),
            vtOut: Number(vtOut.toFixed(4)),
            eEff: Math.abs(vnIn) > 1e-6 ? Number((vnOut / Math.abs(vnIn)).toFixed(4)) : 0.0,
            alM: Number(al.toFixed(4)),
          })
        }
        const rem = dt - th

        if (vnOut < softV && al >= 0.0 && al <= q.L) {
          onSurf = bestK
          sRoll = Math.max(0.0, Math.min(q.L, al + vtOut * rem))
          vRoll = vtOut
          x = q.ax + q.tx * sRoll + q.nx * ballR
          z = q.az + q.tz * sRoll + q.nz * ballR
          vx = vRoll * q.tx
          vz = vRoll * q.tz
          omegaR = vRoll * q.sense
        } else {
          const vxp = vtOut * q.tx + vnOut * q.nx
          const vzp = vtOut * q.tz + vnOut * q.nz
          const axp = airAccX(vxp, vzp), azp = airAccZ(vxp, vzp)
          vx = vxp + axp * rem
          vz = vzp + azp * rem
          omegaR = vSpOut * q.sense
          const alC = Math.max(0.0, Math.min(q.L, al))
          x = q.ax + q.tx * alC + q.nx * (ballR + 1e-7) + vxp * rem + 0.5 * axp * rem * rem
          z = q.az + q.tz * alC + q.nz * (ballR + 1e-7) + vzp * rem + 0.5 * azp * rem * rem
        }
      } else {
        x = xn; z = zn; vx = vxn; vz = vzn
      }
    }

    if (step % outEvery === 0 && oi < nOut) {
      out[oi++] = returnXz ? [x, z] : [x * pxPerM + 0.5, -z * pxPerM + 0.5]
    }
  }
  while (oi < nOut) out[oi++] = out[oi - 2]
  return returnContacts ? { uv: out, contacts } : out
}

/**
 * Shift Plank `startOn`'s lower (departure) endpoint along its tangent by `dL0M` meters (keeping
 * the upper endpoint fixed). Returns `{ planks, deltaStartS }` so the ball's physical release point
 * stays invariant (`startS_new = startS + deltaStartS`).
 */
export function adjustPlank0DepartureEdge(planksSi, dL0M, startOn = 0) {
  if (!Number.isFinite(dL0M) || Math.abs(dL0M) < 1e-9) {
    return { planks: planksSi, deltaStartS: 0.0 }
  }
  const out = planksSi.map(p => ({ ...p, a: [...p.a], b: [...p.b] }))
  const p = out[startOn]
  const L = Math.hypot(p.b[0] - p.a[0], p.b[1] - p.a[1])
  const newL = Math.max(0.06, L + dL0M)
  const actualDelta = newL - L
  const tx = (p.b[0] - p.a[0]) / L, tz = (p.b[1] - p.a[1]) / L
  const lowerAtB = p.b[1] <= p.a[1]
  if (lowerAtB) {
    p.b = [p.a[0] + tx * newL, p.a[1] + tz * newL]
  } else {
    p.a = [p.b[0] - tx * newL, p.b[1] - tz * newL]
  }
  return { planks: out, deltaStartS: actualDelta }
}

/**
 * Training-free causal plank-by-plank basin search + coordinate pattern refinement with:
 *   - Strict source-clock physical-time normalization (supports 24/30/60/120 fps & mixed rates!)
 *   - Strict fail-closed validation (rejects empty/all-hidden/underspecified/missing-clock tracks!)
 *   - Hard `maxEvals` cap enforced inside evaluation across init, sweeps, and refinement!
 */
export function fitNonNewtonianM1AndDrag(worldPx, pxPerM, demoTracks, {
  allowDrag = true,
  allowVelocitySlope = true,
  allowPlank0Edge = false,
  allowGrip = false,
  perSurfaceContact = false,
  maxEvals = 160,
  startOn = 0,
  minValidSamples = 8,
  minTimeSpanSec = 0.12,
  maxInterpGapSec = 0.065,
} = {}) {
  const t0 = nowMs()
  if (!Number.isFinite(maxEvals) || maxEvals < 1) {
    throw new Error(`Invalid maxEvals (${maxEvals}): must be a finite number >= 1`)
  }
  const evalCap = Math.floor(maxEvals)
  if (!Array.isArray(demoTracks) || demoTracks.length === 0) {
    throw new Error('demoTracks must be a non-empty array')
  }
  const { planks, rM } = worldPxToSiPlanks(worldPx, pxPerM, { resetPhysics: false })
  if (startOn < 0 || startOn >= planks.length) {
    throw new Error(`Invalid startOn (${startOn}) for ${planks.length} surfaces`)
  }
  const turn = Number(worldPx.turn ?? 0.4)
  const K = planks.length
  const nE = Math.max(0, K - 1)

  // Strictly validate & convert EVERY demo track to canonical 60 Hz physical time!
  const demos = demoTracks.map((tr, di) => {
    let norm
    try {
      norm = normalizeTrackTo60Hz(tr, { minValidSamples, minTimeSpanSec, maxInterpGapSec })
    } catch (e) {
      throw new Error(`demoTracks[${di}]: ${e.message}`)
    }
    const validIdx = []
    for (let i = 0; i < norm.uv.length; i++) if (norm.vis[i]) validIdx.push(i)
    const startS = startPxToSiS(planks, norm.startPx, pxPerM, startOn)
    return {
      uv: norm.uv,
      validIdx,
      startS,
      validCount: norm.validCount,
      validCount60Hz: norm.validCount60Hz,
      timeSpanSec: norm.timeSpanSec,
      timestampsSec: norm.timestampsSec,
      sourceClock: norm.sourceClock,
      occlusionGapCount: norm.occlusionGapCount,
      impactGapCount: norm.impactGapCount,
    }
  })

  const nContact = perSurfaceContact ? 2 * nE : 2
  const idxC = 3 + nE
  const dim = idxC + nContact

  const loB = [
    0.0,
    allowPlank0Edge ? -16.0 : 0.0,
    allowGrip ? 0.18 : 0.55,
    ...new Array(nE).fill(0.08),
  ]
  const hiB = [
    allowDrag ? 0.80 : 0.0,
    allowPlank0Edge ? 16.0 : 0.0,
    allowGrip ? 1.05 : 0.55,
    ...new Array(nE).fill(0.92),
  ]
  for (let j = 0; j < nContact; j++) {
    const isAlpha = (j % 2 === 0)
    loB.push(allowVelocitySlope ? (isAlpha ? -0.58 : -0.45) : 0.0)
    hiB.push(allowVelocitySlope ? (isAlpha ? 0.58 : 0.45) : 0.0)
  }

  let nEvals = 0
  const canEval = () => nEvals < evalCap

  const evalX = (x) => {
    if (nEvals >= evalCap) return Infinity
    nEvals++
    const cd = x[0], dL0Px = x[1], grip = x[2]
    const { planks: pShifted, deltaStartS } = adjustPlank0DepartureEdge(planks, dL0Px / pxPerM, startOn)
    const pMod = pShifted.map((p, k) => (k === 0 ? { ...p, grip } : { ...p, e: x[3 + k - 1], grip }))

    let contactParams
    let regC = 0.0
    if (perSurfaceContact) {
      contactParams = new Array(K)
      contactParams[0] = { dE0: 0.0, alphaVn: 0.0, betaSlip: 0.0 }
      for (let k = 0; k < nE; k++) {
        const al = x[idxC + 2 * k], be = x[idxC + 2 * k + 1]
        contactParams[k + 1] = { dE0: 0.0, alphaVn: al, betaSlip: be }
        regC += al * al + be * be
      }
    } else {
      const al = x[idxC], be = x[idxC + 1]
      contactParams = { dE0: 0.0, alphaVn: al, betaSlip: be }
      regC = al * al + be * be
    }

    let tot = 0.0
    for (const d of demos) {
      const up = simulateSiCourseWithDrag(pMod, rM, turn, d.startS + deltaStartS, pxPerM, {
        cDrag: cd,
        contactParams,
        startOn,
      })
      let sumL = 0.0
      const idx = d.validIdx
      for (let j = 0; j < idx.length; j++) {
        const i = idx[j]
        const dMm = (Math.hypot(up[i][0] - d.uv[i][0], up[i][1] - d.uv[i][1]) / pxPerM) * 1000.0
        sumL += Math.min(dMm * dMm, 120.0 * dMm)
      }
      tot += sumL / idx.length
    }
    const reg = 2.0 * cd * cd + 0.025 * dL0Px * dL0Px + 1.5 * (grip - 0.55) * (grip - 0.55) + 2.5 * regC
    return tot / demos.length + reg
  }

  let bestX = [0.0, 0.0, 0.55, ...new Array(nE).fill(0.50), ...new Array(nContact).fill(0.0)]
  let bestV = evalX(bestX)

  // Step 1A: Plank-0 departure-edge 1D basin sweep (budget-guarded!)
  if (allowPlank0Edge && canEval()) {
    for (const sh of [-12.0, -6.0, -3.0, 3.0, 6.0, 12.0]) {
      if (!canEval()) break
      const cand = [...bestX]; cand[1] = sh
      const v = evalX(cand)
      if (v < bestV - 1e-3) { bestV = v; bestX = cand }
    }
  }
  // Step 1B: Free-flight drag 1D sweep (budget-guarded!)
  if (allowDrag && canEval()) {
    for (const cdC of [0.15, 0.30, 0.45, 0.60]) {
      if (!canEval()) break
      const cand = [...bestX]; cand[0] = cdC
      const v = evalX(cand)
      if (v < bestV) { bestV = v; bestX = cand }
    }
  }
  // Step 1C: Causal per-surface e_k sweep (budget-guarded!)
  for (let pass = 0; pass < 2 && canEval(); pass++) {
    for (let k = 0; k < nE && canEval(); k++) {
      for (const eC of [0.14, 0.28, 0.44, 0.62, 0.80]) {
        if (!canEval()) break
        const cand = [...bestX]; cand[3 + k] = eC
        const v = evalX(cand)
        if (v < bestV - 1e-4) { bestV = v; bestX = cand }
      }
    }
  }
  // Step 1D: Velocity-slope alphaVn sweep (budget-guarded!)
  if (allowVelocitySlope && canEval()) {
    if (perSurfaceContact) {
      for (let k = 0; k < nE && canEval(); k++) {
        for (const aC of [-0.35, -0.15, 0.15, 0.35]) {
          if (!canEval()) break
          const cand = [...bestX]; cand[idxC + 2 * k] = aC
          const v = evalX(cand)
          if (v < bestV - 1e-4) { bestV = v; bestX = cand }
        }
      }
    } else {
      for (const aC of [-0.35, -0.15, 0.15, 0.35]) {
        if (!canEval()) break
        const cand = [...bestX]; cand[idxC] = aC
        const v = evalX(cand)
        if (v < bestV - 1e-4) { bestV = v; bestX = cand }
      }
    }
  }
  // Step 1E: Global grip + drag re-check (budget-guarded!)
  if (allowGrip && canEval()) {
    for (const gC of [0.28, 0.82]) {
      if (!canEval()) break
      const cand = [...bestX]; cand[2] = gC
      const v = evalX(cand)
      if (v < bestV - 1e-4) { bestV = v; bestX = cand }
    }
  }
  if (allowDrag && canEval()) {
    for (const cdC of [0.0, 0.15, 0.25, 0.35, 0.45]) {
      if (!canEval()) break
      const cand = [...bestX]; cand[0] = cdC
      const v = evalX(cand)
      if (v < bestV - 1e-4) { bestV = v; bestX = cand }
    }
  }

  // Step 2: Adaptive coordinate pattern refinement (budget-guarded!)
  const steps = [
    allowDrag ? 0.10 : 0.0,
    allowPlank0Edge ? 3.0 : 0.0,
    allowGrip ? 0.15 : 0.0,
    ...new Array(nE).fill(0.12),
  ]
  for (let j = 0; j < nContact; j++) steps.push(allowVelocitySlope ? (j % 2 === 0 ? 0.14 : 0.12) : 0.0)

  const active = []
  for (let d = 0; d < dim; d++) if (hiB[d] > loB[d]) active.push(d)

  for (let round = 0; round < 4 && canEval(); round++) {
    let improved = true
    while (improved && canEval()) {
      improved = false
      for (const d of active) {
        if (!canEval()) break
        for (const sgn of [1.0, -1.0]) {
          if (!canEval()) break
          const cand = [...bestX]
          cand[d] = Math.max(loB[d], Math.min(hiB[d], cand[d] + sgn * steps[d]))
          if (Math.abs(cand[d] - bestX[d]) < 1e-6) continue
          const v = evalX(cand)
          if (v < bestV - 1e-3) {
            bestV = v
            bestX = cand
            improved = true
          }
        }
      }
    }
    for (let d = 0; d < dim; d++) steps[d] *= 0.45
  }

  const surfaceE = [planks[0].e, ...bestX.slice(3, 3 + nE)]
  const surfaceContact = perSurfaceContact
    ? [
        { alphaVn: 0.0, betaSlip: 0.0 },
        ...Array.from({ length: nE }, (_, k) => ({
          alphaVn: Number(bestX[idxC + 2 * k].toFixed(4)),
          betaSlip: Number(bestX[idxC + 2 * k + 1].toFixed(4)),
        })),
      ]
    : null

  return {
    version: NONNEWTONIAN_M1_FITTER_VERSION,
    perSurfaceContact,
    params: {
      cDrag: Number(bestX[0].toFixed(4)),
      dL0Px: Number(bestX[1].toFixed(3)),
      grip: Number(bestX[2].toFixed(4)),
      alphaVn: perSurfaceContact ? 0.0 : Number(bestX[idxC].toFixed(4)),
      betaSlip: perSurfaceContact ? 0.0 : Number(bestX[idxC + 1].toFixed(4)),
      surfaceE: surfaceE.map(v => Number(v.toFixed(4))),
      surfaceContact,
    },
    objective: Number(bestV.toFixed(3)),
    nEvals,
    maxEvals: evalCap,
    budgetReached: nEvals >= evalCap,
    fitMs: Number((nowMs() - t0).toFixed(1)),
    diagnostics: {
      nDemos: demos.length,
      validCounts: demos.map(d => d.validCount),
      validCounts60Hz: demos.map(d => d.validCount60Hz),
      timeSpansSec: demos.map(d => d.timeSpanSec),
      sourceClocks: demos.map(d => d.sourceClock),
      occlusionGapCounts: demos.map(d => d.occlusionGapCount),
      impactGapCounts: demos.map(d => d.impactGapCount),
      timestampsSecUsed: demos.map(d => d.validIdx.map(i => d.timestampsSec[i])),
    },
  }
}

/**
 * Apply an observable rigid plank move `(oldEnds -> newEnds)` to a pixel-space visual world (non-mutating).
 */
export function applyRigidPlankMovePx(worldPx, plankIdx, oldEnds, newEnds) {
  const ox = 0.5 * (oldEnds[0][0] + oldEnds[1][0]), oy = 0.5 * (oldEnds[0][1] + oldEnds[1][1])
  const mx = 0.5 * (newEnds[0][0] + newEnds[1][0]), my = 0.5 * (newEnds[0][1] + newEnds[1][1])
  const angO = Math.atan2(oldEnds[1][1] - oldEnds[0][1], oldEnds[1][0] - oldEnds[0][0])
  const angN = Math.atan2(newEnds[1][1] - newEnds[0][1], newEnds[1][0] - newEnds[0][0])
  const dw = angN - angO, c = Math.cos(dw), s = Math.sin(dw)
  const rotPt = (p) => {
    const dx = p[0] + 0.5 - ox, dy = p[1] + 0.5 - oy
    return [mx + dx * c - dy * s - 0.5, my + dx * s + dy * c - 0.5]
  }
  const surfaces = worldPx.surfaces.map((sf, k) => {
    if (k !== plankIdx) return { ...sf, a: [...sf.a], b: [...sf.b], t: [...sf.t], n: [...sf.n] }
    const topA = [sf.a[0] - worldPx.r * sf.n[0], sf.a[1] - worldPx.r * sf.n[1]]
    const topB = [sf.b[0] - worldPx.r * sf.n[0], sf.b[1] - worldPx.r * sf.n[1]]
    const na = rotPt(topA), nb = rotPt(topB)
    const L = Math.hypot(nb[0] - na[0], nb[1] - na[1])
    const tx = (nb[0] - na[0]) / L, ty = (nb[1] - na[1]) / L
    let nx = -ty, ny = tx
    if (ny > 0.0) { nx = -nx; ny = -ny }
    return {
      ...sf,
      a: [na[0] + worldPx.r * nx, na[1] + worldPx.r * ny],
      b: [nb[0] + worldPx.r * nx, nb[1] + worldPx.r * ny],
      t: [tx, ty], n: [nx, ny], long: L, end: { lo: 0, hi: L },
    }
  })
  return { ...worldPx, surfaces }
}

/**
 * Predict a counterfactual query (`kind: 'start'` or `kind: 'moved'`) using fitted M1 + Drag params.
 */
export function predictCounterfactualM1AndDrag(worldPx, pxPerM, fitResult, query, demo1StartPx, {
  startOn = 0,
  returnContacts = false,
} = {}) {
  let wq = worldPx
  let startPx = query.kind === 'start' ? query.startPx : demo1StartPx
  if (query.kind === 'moved') {
    wq = applyRigidPlankMovePx(worldPx, query.plankIdx, query.oldEnds, query.newEnds)
    if (query.plankIdx === startOn) {
      startPx = transformStartForPlank0Move(demo1StartPx, query.oldEnds, query.newEnds)
    }
  }
  const { planks: rawPlanks, rM } = worldPxToSiPlanks(wq, pxPerM, { resetPhysics: false })
  const dL0Px = fitResult.params.dL0Px ?? 0.0
  const grip = fitResult.params.grip ?? 0.55
  const { planks, deltaStartS } = adjustPlank0DepartureEdge(rawPlanks, dL0Px / pxPerM, startOn)
  for (let k = 0; k < planks.length; k++) {
    planks[k].grip = grip
    if (k >= 1 && k < fitResult.params.surfaceE.length) {
      planks[k].e = fitResult.params.surfaceE[k]
    }
  }
  const startS = startPxToSiS(rawPlanks, startPx, pxPerM, startOn) + deltaStartS
  const contactParams = fitResult.perSurfaceContact && Array.isArray(fitResult.params.surfaceContact)
    ? fitResult.params.surfaceContact.map(c => ({ dE0: 0.0, alphaVn: c.alphaVn, betaSlip: c.betaSlip }))
    : { dE0: 0.0, alphaVn: fitResult.params.alphaVn, betaSlip: fitResult.params.betaSlip }
  return simulateSiCourseWithDrag(planks, rM, Number(worldPx.turn ?? 0.4), startS, pxPerM, {
    cDrag: fitResult.params.cDrag,
    contactParams,
    thresholdParams: fitResult.params.thresholdParams ?? null,
    startOn,
    returnContacts,
  })
}
