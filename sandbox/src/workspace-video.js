/**
 * Fixed-camera planar tabletop video observation module for Afterimage Unified Workspace.
 *
 * Reuses existing sandbox/src/track.js (watch) and sandbox/src/fit.js (solve):
 *   - 4-corner planar homography calibration with convexity, area, & reprojection validation.
 *   - Local-only browser decoding & tracking preserving timestamps, axis mapping, units, & confidence.
 *   - Strict rejection of poorly calibrated, occluded, fragmented, or insufficient tracks.
 *   - Bounded early-window initial velocity estimation (explicitly labelled; NEVER fit to outcome).
 *   - Explicit unit, shape, mass, size, & command speed compatibility audit (ZERO auto-rescaling).
 *   - Source-video canvas overlay showing measured track vs. nominal / analytical / neural predictions.
 */
import { watch } from './track.js'
import { solve } from './fit.js'

export const MAX_VIDEO_WIDTH = 480
export const MAX_VIDEO_FRAMES = 240

function cross2(a, b, c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

function quadAreaPx(pts) {
  let s = 0
  for (let i = 0; i < 4; i++) {
    const p = pts[i], q = pts[(i + 1) % 4]
    s += p[0] * q[1] - q[0] * p[1]
  }
  return Math.abs(s) * 0.5
}

/**
 * Solve 3x3 planar homography mapping srcPts[i] -> dstPts[i] (4 point pairs) via DLT + solve().
 */
export function solveHomography(srcPts, dstPts) {
  if (!Array.isArray(srcPts) || srcPts.length !== 4 || !Array.isArray(dstPts) || dstPts.length !== 4) {
    throw Error('Planar homography requires exactly 4 point correspondences.')
  }
  const A = []
  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i]
    const [u, v] = dstPts[i]
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v])
  }
  const h = solve(A)
  if (!h || h.some(v => !Number.isFinite(v))) {
    throw Error('Calibration points are collinear or degenerate; place 4 well-separated corners of a rectangle.')
  }
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]
}

export function applyHomography(H, [x, y]) {
  const w = H[6] * x + H[7] * y + H[8]
  if (!Number.isFinite(w) || Math.abs(w) < 1e-9) return null
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]
}

/**
 * Validate 4 calibration corners & physical surface dimensions and compute forward/inverse homography.
 */
export function calibrateTablePlane(cornersPx, { widthM, depthM, axisMap = 'x_right_z_down', imgW, imgH }) {
  if (!Array.isArray(cornersPx) || cornersPx.length !== 4) {
    throw Error('Click all 4 corners of the flat surface rectangle (TL, TR, BR, BL) before calibrating.')
  }
  const wM = Number(widthM), dM = Number(depthM)
  if (!Number.isFinite(wM) || !Number.isFinite(dM) || wM < 0.3 || wM > 25.0 || dM < 0.3 || dM > 25.0) {
    throw Error('Physical surface dimensions must be finite metres in [0.3, 25.0] m.')
  }
  for (let i = 0; i < 4; i++) {
    const [cx, cy] = cornersPx[i]
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || cx < 0 || cx > imgW || cy < 0 || cy > imgH) {
      throw Error(`Calibration corner ${i + 1} is outside image bounds (${imgW}x${imgH}).`)
    }
  }
  // Reject concave, collinear, or self-intersecting quads!
  const signs = []
  for (let i = 0; i < 4; i++) {
    const c = cross2(cornersPx[i], cornersPx[(i + 1) % 4], cornersPx[(i + 2) % 4])
    if (Math.abs(c) < 1e-2) {
      throw Error('Calibration quad has collinear corners; click 4 distinct corners in clockwise order (TL → TR → BR → BL).')
    }
    signs.push(Math.sign(c))
  }
  if (!signs.every(s => s === signs[0])) {
    throw Error('Calibration quad is concave or self-intersecting; click corners in order around the rectangle perimeter (TL → TR → BR → BL).')
  }
  const area = quadAreaPx(cornersPx)
  const imgArea = Math.max(1, imgW * imgH)
  if (area < 0.02 * imgArea) {
    throw Error(`Calibrated surface covers only ${(100 * area / imgArea).toFixed(1)}% of the frame (minimum 2%). Click the full tabletop corners.`)
  }

  // World coordinates of the 4 clicked corners according to chosen axis mapping (metres, origin at center or TL)
  let dstCorners
  if (axisMap === 'x_left_z_down') {
    dstCorners = [[wM, 0], [0, 0], [0, dM], [wM, dM]]
  } else if (axisMap === 'x_right_z_up') {
    dstCorners = [[0, dM], [wM, dM], [wM, 0], [0, 0]]
  } else {
    // Default: +X right, +Z down along table
    dstCorners = [[0, 0], [wM, 0], [wM, dM], [0, dM]]
  }

  const H_px_to_m = solveHomography(cornersPx, dstCorners)
  const H_m_to_px = solveHomography(dstCorners, cornersPx)

  // Verify round-trip reprojection residual across all 4 corners
  let maxReprojPx = 0
  for (let i = 0; i < 4; i++) {
    const wm = applyHomography(H_px_to_m, cornersPx[i])
    const back = wm ? applyHomography(H_m_to_px, wm) : null
    if (!back) throw Error('Homography inversion failed; check calibration corners.')
    const err = Math.hypot(back[0] - cornersPx[i][0], back[1] - cornersPx[i][1])
    if (err > maxReprojPx) maxReprojPx = err
  }
  if (maxReprojPx > 1.5) {
    throw Error(`Calibration reprojection error too high (${maxReprojPx.toFixed(2)} px > 1.5 px). Re-click corners carefully.`)
  }

  return {
    cornersPx: cornersPx.map(p => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
    dstCornersM: dstCorners,
    widthM: wM,
    depthM: dM,
    axisMap,
    units: 'meters',
    imgW,
    imgH,
    H_px_to_m,
    H_m_to_px,
    reprojErrPx: Number(maxReprojPx.toFixed(4)),
    quadAreaFraction: Number((area / imgArea).toFixed(4)),
  }
}

/**
 * Decode a local video File/Blob into evenly spaced RGBA frames (browser-only, zero upload!).
 */
export async function decodeLocalVideo(file, { targetFps = 30, maxFrames = MAX_VIDEO_FRAMES } = {}) {
  const url = URL.createObjectURL(file)
  const v = document.createElement('video')
  v.muted = true
  v.playsInline = true
  v.preload = 'auto'
  v.src = url
  try {
    await new Promise((ok, bad) => {
      v.onloadeddata = ok
      v.onerror = () => bad(Error('Browser could not decode this video file. Use MP4 (H.264) or WebM.'))
    })
    if (!Number.isFinite(v.duration) || v.duration <= 0) {
      v.currentTime = 1e6
      await new Promise(ok => { v.onseeked = ok })
    }
    const duration = Number(v.duration)
    if (!Number.isFinite(duration) || duration < 0.35) {
      throw Error(`Video duration (${duration?.toFixed?.(2) ?? 0} s) is too short (minimum 0.35 s).`)
    }
    if (duration > 12.0) {
      throw Error(`Video is ${duration.toFixed(1)} s long; trim to <= 12 s covering the single sliding launch.`)
    }
    const srcW = v.videoWidth, srcH = v.videoHeight
    const W = Math.min(MAX_VIDEO_WIDTH, srcW)
    const H = Math.max(2, Math.round((W * srcH) / srcW / 2) * 2)
    const fps = Math.min(60, Math.max(10, Number(targetFps) || 30))
    const count = Math.min(maxFrames, Math.max(12, Math.floor(duration * fps) + 1))

    const canvas = document.createElement('canvas')
    canvas.width = W
    canvas.height = H
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const frames = []
    const timestamps = []

    for (let i = 0; i < count; i++) {
      const t = Math.min(duration - 1e-3, i / fps)
      await new Promise(ok => {
        if (Math.abs(v.currentTime - t) < 1e-4) return ok()
        v.onseeked = () => ok()
        v.currentTime = t
      })
      ctx.drawImage(v, 0, 0, W, H)
      frames.push(new Uint8ClampedArray(ctx.getImageData(0, 0, W, H).data))
      timestamps.push(Number(t.toFixed(4)))
    }
    return { frames, timestamps, fps, duration, W, H, srcW, srcH, fileName: file.name || 'clip.webm' }
  } finally {
    URL.revokeObjectURL(url)
  }
}

/**
 * Estimate initial launch velocity STRICTLY from a bounded early window (NEVER fits full outcome!).
 */
export function estimateInitialVelocityBounded(worldPtsXZ, timestamps, { overrideVel = null, floorFriction = 0.0 } = {}) {
  if (worldPtsXZ.length < 6) {
    throw Error('Too few tracked frames to estimate initial velocity (need >= 6).')
  }
  // Detect motion onset (first frame where object moves > 1.5 cm from initial position)
  let k0 = 0
  for (let i = 0; i < Math.min(worldPtsXZ.length - 5, 25); i++) {
    const d3 = Math.hypot(
      worldPtsXZ[i + 3][0] - worldPtsXZ[i][0],
      worldPtsXZ[i + 3][1] - worldPtsXZ[i][1]
    )
    if (d3 > 0.015) { k0 = i; break }
  }

  const trimmedPts = worldPtsXZ.slice(k0)
  const tBase = timestamps[k0]
  const trimmedTs = timestamps.slice(k0).map(t => Number((t - tBase).toFixed(4)))
  const totalDur = trimmedTs.at(-1) - trimmedTs[0]
  if (trimmedPts.length < 6 || totalDur < 0.30) {
    throw Error('Object barely moved after release (active sliding duration < 0.30 s).')
  }

  if (overrideVel && Number.isFinite(overrideVel[0]) && Number.isFinite(overrideVel[1])) {
    const vx = Number(overrideVel[0]), vz = Number(overrideVel[1])
    return {
      startIndex: k0,
      trimmedPtsXZ: trimmedPts,
      trimmedTs,
      startXZ: [Number(trimmedPts[0][0].toFixed(4)), Number(trimmedPts[0][1].toFixed(4))],
      vel: [Number(vx.toFixed(4)), 0.0, Number(vz.toFixed(4))],
      speedMps: Number(Math.hypot(vx, vz).toFixed(4)),
      source: 'user_recorded_velocity',
      windowS: 0,
      framesUsed: 0,
      label: `User-recorded launch velocity (${vx.toFixed(2)}, ${vz.toFixed(2)}) m/s`,
    }
  }

  // Strictly bounded early window: at most min(0.25 s, 22% of clip), 4..9 frames — ZERO outcome leakage!
  const maxWinS = Math.min(0.25, 0.22 * totalDur)
  let nWin = 0
  for (let i = 0; i < trimmedTs.length; i++) {
    if (trimmedTs[i] <= maxWinS + 1e-6) nWin = i + 1
  }
  nWin = Math.max(4, Math.min(9, nWin, Math.floor(trimmedPts.length * 0.35)))
  const tsW = trimmedTs.slice(0, nWin)
  const ptsW = trimmedPts.slice(0, nWin)
  const meanT = tsW.reduce((a, b) => a + b, 0) / nWin
  const meanX = ptsW.reduce((a, p) => a + p[0], 0) / nWin
  const meanZ = ptsW.reduce((a, p) => a + p[1], 0) / nWin
  let sTT = 0, sTX = 0, sTZ = 0
  for (let i = 0; i < nWin; i++) {
    const dt = tsW[i] - meanT
    sTT += dt * dt
    sTX += dt * (ptsW[i][0] - meanX)
    sTZ += dt * (ptsW[i][1] - meanZ)
  }
  if (sTT < 1e-7) throw Error('Degenerate timestamps in early velocity window.')
  let vx = sTX / sTT
  let vz = sTZ / sTT
  // Compensate midpoint velocity bias from known nominal sliding deceleration over the early window ONLY
  // (v(t) ≈ v0 - mu*g*t along direction u -> adds +mu*g*meanT along initial heading; ZERO outcome leakage!)
  const rawSpd = Math.hypot(vx, vz)
  const mu = Number(floorFriction)
  if (rawSpd > 0.15 && Number.isFinite(mu) && mu > 0.01 && mu < 1.5) {
    const dv = mu * 9.81 * meanT
    vx += (vx / rawSpd) * dv
    vz += (vz / rawSpd) * dv
  }
  const x0 = meanX - (sTX / sTT) * meanT
  const z0 = meanZ - (sTZ / sTT) * meanT
  const spd = Math.hypot(vx, vz)
  if (spd < 0.08) {
    throw Error(`Estimated early-window speed (${spd.toFixed(3)} m/s) is nearly stationary; verify the sliding clip.`)
  }
  const winEnd = tsW.at(-1)
  return {
    startIndex: k0,
    trimmedPtsXZ: trimmedPts,
    trimmedTs,
    startXZ: [Number(x0.toFixed(4)), Number(z0.toFixed(4))],
    vel: [Number(vx.toFixed(4)), 0.0, Number(vz.toFixed(4))],
    speedMps: Number(spd.toFixed(4)),
    source: 'bounded_early_window',
    windowS: Number(winEnd.toFixed(4)),
    framesUsed: nWin,
    label: `Estimated from bounded early window [0.00..${winEnd.toFixed(2)} s] (${nWin} frames, nominal-μ compensated — NOT fit to outcome)`,
  }
}

/**
 * Track a planar sliding object using sandbox/src/track.js (watch), project through calibrated homography H,
 * enforce strict occlusion/coverage rejection gates, and compute bounded early-window initial velocity.
 */
export async function trackAndProjectVideo(decoded, calib, actorSpec, opts = {}) {
  const { frames, timestamps, W, H } = decoded
  const got = await watch(async i => frames[i], frames.length, W, H, {
    at: opts.seed || null,
    tell: opts.tell || (() => {}),
  })
  if (!got || !Array.isArray(got.points)) {
    throw Error('Tracker could not detect a moving object in this video. Click directly on the moving object to seed tracking.')
  }

  const pts = got.points
  const firstIdx = pts.findIndex(Boolean)
  const lastIdx = pts.findLastIndex(Boolean)
  if (firstIdx < 0 || lastIdx - firstIdx < 11) {
    throw Error('Insufficient tracked trajectory (< 12 frames). Ensure high contrast and unobstructed view of the sliding object.')
  }

  const activeLen = lastIdx - firstIdx + 1
  let trackedCount = 0
  let maxGap = 0
  let curGap = 0
  let outsideCount = 0
  const worldPtsXZ = []
  const trackedTs = []
  const trackedPx = []
  const margin = 0.25 * Math.max(calib.widthM, calib.depthM)

  for (let i = firstIdx; i <= lastIdx; i++) {
    const p = pts[i]
    if (!p) {
      curGap += 1
      if (curGap > maxGap) maxGap = curGap
      continue
    }
    curGap = 0
    trackedCount += 1
    const wm = applyHomography(calib.H_px_to_m, [p.x, p.y])
    if (!wm || !Number.isFinite(wm[0]) || !Number.isFinite(wm[1])) continue
    if (wm[0] < -margin || wm[0] > calib.widthM + margin || wm[1] < -margin || wm[1] > calib.depthM + margin) {
      outsideCount += 1
    }
    worldPtsXZ.push(wm)
    trackedTs.push(timestamps[i])
    trackedPx.push([p.x, p.y])
  }

  const trackedFraction = trackedCount / Math.max(1, activeLen)
  const durationS = trackedTs.length >= 2 ? (trackedTs.at(-1) - trackedTs[0]) : 0

  // Strict rejection gates for occluded, fragmented, or poorly calibrated tracks!
  if (trackedCount < 12 || durationS < 0.35) {
    throw Error(`Track rejected: only ${trackedCount} tracked frames (${durationS.toFixed(2)} s < 0.35 s minimum).`)
  }
  if (trackedFraction < 0.65 || maxGap > 8) {
    throw Error(`Track rejected (occluded/fragmented): coverage ${(trackedFraction * 100).toFixed(0)}% (< 65%) or gap ${maxGap} frames (> 8).`)
  }
  if (outsideCount / Math.max(1, worldPtsXZ.length) > 0.20) {
    throw Error(`Track rejected: ${(100 * outsideCount / worldPtsXZ.length).toFixed(0)}% of tracked points lie outside the calibrated tabletop. Re-check 4-corner calibration.`)
  }

  // Smoothness check (median second-difference jitter in metres)
  const jerks = []
  for (let i = 1; i < worldPtsXZ.length - 1; i++) {
    const mx = 0.5 * (worldPtsXZ[i - 1][0] + worldPtsXZ[i + 1][0])
    const mz = 0.5 * (worldPtsXZ[i - 1][1] + worldPtsXZ[i + 1][1])
    jerks.push(Math.hypot(worldPtsXZ[i][0] - mx, worldPtsXZ[i][1] - mz))
  }
  jerks.sort((a, b) => a - b)
  const medJitterM = jerks.length ? jerks[jerks.length >> 1] : 0
  if (medJitterM > 0.08) {
    throw Error(`Track rejected (noisy/jumping detections): median smoothness residual ${(medJitterM * 100).toFixed(1)} cm > 8 cm.`)
  }

  const velEst = estimateInitialVelocityBounded(worldPtsXZ, trackedTs, {
    overrideVel: opts.overrideVel,
    floorFriction: actorSpec?.floorFriction ?? 0.0,
  })
  const actorHalfY = Number(actorSpec.size[1]) * 0.5
  const actorPath3D = velEst.trimmedPtsXZ.map(([x, z]) => [
    Number(x.toFixed(4)),
    Number(actorHalfY.toFixed(4)),
    Number(z.toFixed(4)),
  ])

  const conf = Math.max(0.1, Math.min(1.0,
    trackedFraction * (1 - Math.min(0.4, maxGap / 20)) * (1 - Math.min(0.3, medJitterM / 0.15)) * (1 - Math.min(0.2, calib.reprojErrPx / 3.0))
  ))

  return {
    actorPath3D,
    timestamps: velEst.trimmedTs,
    trackedPx: trackedPx.slice(velEst.startIndex),
    startXZ: velEst.startXZ,
    velEst,
    metrics: {
      totalActiveFrames: activeLen,
      trackedFrames: trackedCount,
      trackedFraction: Number(trackedFraction.toFixed(3)),
      maxGapFrames: maxGap,
      durationS: Number((velEst.trimmedTs.at(-1) - velEst.trimmedTs[0]).toFixed(3)),
      medianJitterM: Number(medJitterM.toFixed(4)),
      reprojErrPx: calib.reprojErrPx,
      trackingConfidence: Number(conf.toFixed(3)),
    },
  }
}

/**
 * Audit unit, shape, mass, size, horizon, and command speed compatibility against frozen v6
 * WITHOUT automatically mutating mass, size, or scale!
 */
export function auditVideoCompatibility(calib, actorSpec, tracked) {
  const issues = []
  const warnings = []
  if (calib.units !== 'meters') issues.push(`Expected meter units, got ${calib.units}.`)
  if (!['Box', 'Cylinder', 'Ball'].includes(actorSpec.kind)) issues.push(`Unsupported actor shape '${actorSpec.kind}'.`)
  if (actorSpec.kind === 'Ball') warnings.push('Ball was not in v6 tabletop training (trained on Box/Cylinder).')
  if (actorSpec.mass < 0.25 || actorSpec.mass > 5.0) {
    issues.push(`Actor mass ${actorSpec.mass} kg is outside v6 envelope [0.25, 5.0] kg (not auto-scaled).`)
  }
  const mx = Math.max(...actorSpec.size), mn = Math.min(...actorSpec.size)
  if (mx > 1.5 || mn < 0.05) {
    issues.push(`Actor size [${actorSpec.size.join(', ')}] m is outside v6 scale [0.05, 1.5] m (not auto-scaled).`)
  }
  if (tracked.velEst.speedMps < 0.8 || tracked.velEst.speedMps > 9.5) {
    issues.push(`Initial speed ${tracked.velEst.speedMps} m/s is outside v6 envelope [0.8, 9.5] m/s.`)
  }
  if (tracked.metrics.durationS < 1.2) {
    issues.push(`Clip duration ${tracked.metrics.durationS} s is short relative to v6 rollout horizon; frozen v6 may abstain on partial coverage.`)
  }
  return {
    v6Compatible: issues.length === 0,
    issues,
    warnings,
  }
}

/**
 * Build a flat unobstructed tabletop scene matching the calibrated surface & actor exactly (zero auto-rescaling!).
 */
export function buildFlatTableSceneFromVideo(calib, actorSpec, tracked, { sourceKind = 'recorded_video_homography', title = null } = {}) {
  const horizonS = Number(Math.max(1.5, Math.min(3.4, Math.max(2.4, tracked.metrics.durationS))).toFixed(2))
  const [sx, sz] = tracked.startXZ
  const [vx, , vz] = tracked.velEst.vel
  const yawDeg = Number(((Math.atan2(vz, vx) * 180) / Math.PI).toFixed(2))
  const endPt = tracked.actorPath3D.at(-1)
  const isSynthetic = /synthetic/i.test(sourceKind)

  return {
    schema_version: 'afterimage_rigid_scene_v1',
    scene_id: isSynthetic ? 'video_synth_integration' : 'video_real_planar',
    title: title || (isSynthetic ? 'Calibrated Video Tabletop (Synthetic Integration Test)' : 'Calibrated Fixed-Camera Tabletop (Real Video)'),
    domain: 'rigid_tabletop',
    gravity: 9.81,
    seconds: horizonS,
    launch_yaw_deg: yawDeg,
    floor: {
      friction: Number(actorSpec.floorFriction ?? 0.21),
      bounce: 0.15,
      slope_deg: 0.0,
      size_xz: [calib.widthM, calib.depthM],
      center_xz: [Number((calib.widthM * 0.5).toFixed(4)), Number((calib.depthM * 0.5).toFixed(4))],
    },
    actor: {
      name: actorSpec.name || 'Tracked Object',
      kind: actorSpec.kind,
      pos: [sx, Number((actorSpec.size[1] * 0.5 + 0.005).toFixed(4)), sz],
      size: [...actorSpec.size],
      mass: Number(actorSpec.mass),
      friction: Number(actorSpec.floorFriction ?? 0.21),
      bounce: 0.35,
      drag: 0.04,
    },
    goal: {
      target_xz: [Number(endPt[0].toFixed(4)), Number(endPt[2].toFixed(4))],
      radius_m: Number(Math.max(0.15, Math.min(0.55, Math.max(actorSpec.size[0], actorSpec.size[2]) * 1.4)).toFixed(3)),
      predicate: 'center_near',
      label: 'Clip Endpoint Marker',
    },
    obstacles: [],
    hazards: [],
    simplifications: [
      `Calibrated 4-corner planar surface: ${calib.widthM.toFixed(2)} x ${calib.depthM.toFixed(2)} m (axis: ${calib.axisMap}, corner reproj ${calib.reprojErrPx} px).`,
      `Initial velocity: ${tracked.velEst.label}.`,
      `Tracking confidence: ${(tracked.metrics.trackingConfidence * 100).toFixed(0)}% (${tracked.metrics.trackedFrames}/${tracked.metrics.totalActiveFrames} frames, max gap ${tracked.metrics.maxGapFrames}).`,
      isSynthetic
        ? 'SYNTHETIC VIDEO INTEGRATION TEST — NOT physical real-world validation.'
        : 'Local fixed-camera video observation on unobstructed flat surface.',
    ],
    source_provenance: {
      source_kind: sourceKind,
      axis_map: calib.axisMap,
      units: calib.units,
      reproj_err_px: calib.reprojErrPx,
      tracking_confidence: tracked.metrics.trackingConfidence,
      v0_source: tracked.velEst.source,
      v0_window_s: tracked.velEst.windowS,
    },
    default_anomaly: 'none',
  }
}

/**
 * Draw source video frame + 4-corner calibration quad + measured track + back-projected model paths!
 */
export function drawVideoOverlay(canvas, decoded, frameIdx, { cornersPx = [], calib = null, measuredPx = null, modelPaths3D = [], seed = null } = {}) {
  const ctx = canvas.getContext('2d')
  const { W, H, frames } = decoded
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W
    canvas.height = H
  }
  const idx = Math.max(0, Math.min(frames.length - 1, frameIdx))
  const img = new ImageData(frames[idx], W, H)
  ctx.putImageData(img, 0, 0)

  // Draw clicked calibration corners & quad
  if (cornersPx.length) {
    ctx.save()
    ctx.strokeStyle = 'rgba(255,255,255,0.92)'
    ctx.lineWidth = 2
    ctx.setLineDash([6, 4])
    ctx.beginPath()
    cornersPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    if (cornersPx.length === 4) ctx.closePath()
    ctx.stroke()
    ctx.setLineDash([])
    const names = ['TL (0,0)', 'TR (+X)', 'BR', 'BL (+Z)']
    cornersPx.forEach(([x, y], i) => {
      ctx.fillStyle = '#00a88f'
      ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill()
      ctx.fillStyle = '#ffffff'
      ctx.font = 'bold 11px Inter, sans-serif'
      ctx.fillText(names[i] || String(i + 1), x + 7, y - 5)
    })
    ctx.restore()
  }

  // Draw seed point if manually clicked
  if (seed) {
    ctx.save()
    ctx.strokeStyle = '#ffbf00'
    ctx.lineWidth = 2
    ctx.beginPath(); ctx.arc(seed.x, seed.y, 9, 0, Math.PI * 2); ctx.stroke()
    ctx.restore()
  }

  // Draw back-projected 3D model predictions (nominal / analytical / neural_v6)
  if (calib && modelPaths3D.length) {
    modelPaths3D.forEach(({ path, color, label, dashed }, mIdx) => {
      if (!path || path.length < 2) return
      ctx.save()
      ctx.strokeStyle = color
      ctx.lineWidth = 2.5
      if (dashed) ctx.setLineDash([5, 4])
      ctx.beginPath()
      let started = false
      let lastPt = null
      for (const p of path) {
        const uv = applyHomography(calib.H_m_to_px, [p[0], p[2]])
        if (!uv) continue
        if (!started) { ctx.moveTo(uv[0], uv[1]); started = true } else ctx.lineTo(uv[0], uv[1])
        lastPt = uv
      }
      ctx.stroke()
      ctx.setLineDash([])
      if (lastPt) {
        ctx.fillStyle = color
        ctx.beginPath(); ctx.arc(lastPt[0], lastPt[1], 4.5, 0, Math.PI * 2); ctx.fill()
        if (label) {
          ctx.font = 'bold 10.5px Inter, sans-serif'
          ctx.fillText(label, lastPt[0] + 6, lastPt[1] + 4 + (mIdx - 1) * 12)
        }
      }
      ctx.restore()
    })
  }

  // Draw measured video track on top (purple)
  if (measuredPx && measuredPx.length >= 2) {
    ctx.save()
    ctx.strokeStyle = '#9c36b5'
    ctx.lineWidth = 3
    ctx.beginPath()
    measuredPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.stroke()
    const end = measuredPx.at(-1)
    ctx.fillStyle = '#9c36b5'
    ctx.beginPath(); ctx.arc(end[0], end[1], 5.5, 0, Math.PI * 2); ctx.fill()
    ctx.fillStyle = '#fff'
    ctx.font = 'bold 10.5px Inter, sans-serif'
    ctx.fillText('Measured', end[0] + 7, end[1] - 4)
    ctx.restore()
  }
}
