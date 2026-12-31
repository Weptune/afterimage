/**
 * Fixed-camera planar tabletop video observation module for Afterimage Unified Workspace.
 *
 * Reuses existing sandbox/src/track.js (watch) and sandbox/src/fit.js (solve):
 *   - 4-corner planar homography calibration with convexity, area, & algebraic consistency check,
 *     PLUS optional independent 5th physical verification mark (explicitly marks calibration
 *     UNCHECKED when no 5th mark is provided; never confuses 4-corner round-trip 0 px with cm accuracy).
 *   - Explicit, stable physical table forward axis (+X / +Z / -X / -Z) across recordings
 *     (NEVER rotates canonical world yaw by Clip 1 throw direction).
 *   - STRICT prefix-only blind launch estimation (fixed 0.25 s window from chosen release frame;
 *     NEVER reads any frame after release + 0.25 s; rejects low FPS instead of lengthening window).
 *   - Strict rejection of poorly calibrated, occluded, fragmented, or noisy tracks.
 *   - Explicit unit, shape, mass, size, & command speed compatibility audit (ZERO auto-rescaling).
 *   - Source-video canvas overlay showing 4 corners, 5th verification mark, measured track,
 *     and back-projected nominal / analytical / neural_v6 predictions.
 */
import { watch } from './track.js'
import { solve } from './fit.js'

export const MAX_VIDEO_WIDTH = 480
export const MAX_VIDEO_FRAMES = 360
export const FIXED_PREFIX_WINDOW_S = 0.25
export const MIN_PREFIX_FRAMES = 4
export const MAX_PHYSICAL_CHECK_ERR_M = 0.15

export const FORWARD_AXIS_TO_YAW_DEG = {
  '+x': 0.0,
  '+z': 90.0,
  '-x': 180.0,
  '-z': -90.0,
}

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
 * Validate 4 calibration corners, physical surface dimensions, and optional independent 5th landmark.
 *
 * NOTE: A 4-point homography has 8 DOF and fits 4 points with ~0 px numerical residual by construction.
 * Physical centimetre accuracy is ONLY checked when an independent 5th landmark (`checkPoint`) is supplied;
 * otherwise `physicalCalibrationChecked` is explicitly `false`.
 */
export function calibrateTablePlane(
  cornersPx,
  {
    widthM,
    depthM,
    axisMap = 'x_right_z_down',
    forwardAxis = '+x',
    imgW,
    imgH,
    checkPoint = null,
    maxPhysicalCheckErrM = MAX_PHYSICAL_CHECK_ERR_M,
  }
) {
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

  let dstCorners
  if (axisMap === 'x_left_z_down') {
    dstCorners = [[wM, 0], [0, 0], [0, dM], [wM, dM]]
  } else if (axisMap === 'x_right_z_up') {
    dstCorners = [[0, dM], [wM, dM], [wM, 0], [0, 0]]
  } else {
    dstCorners = [[0, 0], [wM, 0], [wM, dM], [0, dM]]
  }

  const H_px_to_m = solveHomography(cornersPx, dstCorners)
  const H_m_to_px = solveHomography(dstCorners, cornersPx)

  // Algebraic round-trip consistency check on the 4 defining corners (NOT a physical accuracy metric!)
  let maxAlgebraicPx = 0
  for (let i = 0; i < 4; i++) {
    const wm = applyHomography(H_px_to_m, cornersPx[i])
    const back = wm ? applyHomography(H_m_to_px, wm) : null
    if (!back) throw Error('Homography inversion failed; check calibration corners.')
    const err = Math.hypot(back[0] - cornersPx[i][0], back[1] - cornersPx[i][1])
    if (err > maxAlgebraicPx) maxAlgebraicPx = err
  }
  if (maxAlgebraicPx > 1.5) {
    throw Error(`Homography numerical consistency error too high (${maxAlgebraicPx.toFixed(2)} px > 1.5 px). Re-click corners carefully.`)
  }

  // Optional 5th independent physical verification landmark on the calibrated plane!
  let physicalCalibrationChecked = false
  let physicalCheckErrM = null
  let physicalCheckErrPx = null
  let physicalCheckInfo = null
  if (checkPoint && Array.isArray(checkPoint.px) && Array.isArray(checkPoint.worldM)) {
    const [px, py] = checkPoint.px.map(Number)
    const [wx, wz] = checkPoint.worldM.map(Number)
    if (!Number.isFinite(px) || !Number.isFinite(py) || px < 0 || px > imgW || py < 0 || py > imgH) {
      throw Error('5th calibration check mark pixel is outside image bounds.')
    }
    if (!Number.isFinite(wx) || !Number.isFinite(wz) || wx < 0 || wx > wM || wz < 0 || wz > dM) {
      throw Error(`5th calibration check mark coordinates (${wx}, ${wz}) m must lie inside [0..${wM}] x [0..${dM}] m.`)
    }
    const minCornerDist = Math.min(...dstCorners.map(c => Math.hypot(c[0] - wx, c[1] - wz)))
    if (minCornerDist < 0.05) {
      throw Error('5th calibration check mark must be independent of the 4 corners (>= 5 cm away from every corner).')
    }
    const predM = applyHomography(H_px_to_m, [px, py])
    const predPx = applyHomography(H_m_to_px, [wx, wz])
    if (!predM || !predPx) throw Error('5th calibration check projection failed.')
    physicalCheckErrM = Number(Math.hypot(predM[0] - wx, predM[1] - wz).toFixed(4))
    physicalCheckErrPx = Number(Math.hypot(predPx[0] - px, predPx[1] - py).toFixed(2))
    physicalCalibrationChecked = true
    physicalCheckInfo = {
      px: [Number(px.toFixed(2)), Number(py.toFixed(2))],
      expectedM: [Number(wx.toFixed(4)), Number(wz.toFixed(4))],
      projectedM: [Number(predM[0].toFixed(4)), Number(predM[1].toFixed(4))],
      errM: physicalCheckErrM,
      errPx: physicalCheckErrPx,
    }
    if (physicalCheckErrM > maxPhysicalCheckErrM) {
      throw Error(
        `5th-point physical calibration check FAILED: error ${(physicalCheckErrM * 100).toFixed(1)} cm ` +
        `(${physicalCheckErrPx.toFixed(1)} px) exceeds ${(maxPhysicalCheckErrM * 100).toFixed(0)} cm limit. ` +
        `Re-check the 4 corner clicks and measured surface dimensions.`
      )
    }
  }

  const fwd = Object.prototype.hasOwnProperty.call(FORWARD_AXIS_TO_YAW_DEG, forwardAxis) ? forwardAxis : '+x'
  const tableYawDeg = FORWARD_AXIS_TO_YAW_DEG[fwd]
  const calibrationStatusLabel = physicalCalibrationChecked
    ? `5th-mark spot check (1 location): ${(physicalCheckErrM * 100).toFixed(1)} cm (${physicalCheckErrPx.toFixed(1)} px) — verifies this mark only`
    : 'Physical calibration UNCHECKED (4-corner round trip is algebraic only — add a 5th mark to spot-check cm accuracy)'

  return {
    cornersPx: cornersPx.map(p => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
    dstCornersM: dstCorners,
    widthM: wM,
    depthM: dM,
    axisMap,
    forwardAxis: fwd,
    tableYawDeg,
    units: 'meters',
    imgW,
    imgH,
    H_px_to_m,
    H_m_to_px,
    reprojErrPx: Number(maxAlgebraicPx.toFixed(4)),
    numericalConsistencyPx: Number(maxAlgebraicPx.toFixed(4)),
    quadAreaFraction: Number((area / imgArea).toFixed(4)),
    physicalCalibrationChecked,
    physicalCheckErrM,
    physicalCheckErrPx,
    physicalCheckInfo,
    calibrationStatusLabel,
  }
}

/**
 * Compact JSON-serializable calibration receipt sent to backend for cryptographic binding.
 */
export function calibrationReceiptPayload(calib) {
  return {
    corners_px: calib.cornersPx,
    width_m: calib.widthM,
    depth_m: calib.depthM,
    axis_map: calib.axisMap,
    forward_axis: calib.forwardAxis,
    table_yaw_deg: calib.tableYawDeg,
    units: calib.units,
    physical_calibration_checked: Boolean(calib.physicalCalibrationChecked),
    physical_check_err_m: calib.physicalCheckErrM,
  }
}

function framesPixelEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false
  const a32 = new Uint32Array(a.buffer, a.byteOffset, a.byteLength >> 2)
  const b32 = new Uint32Array(b.buffer, b.byteOffset, b.byteLength >> 2)
  for (let i = 0; i < a32.length; i++) if (a32[i] !== b32[i]) return false
  return true
}

/**
 * Pure-JS RFC 6234 SHA-256 fallback (used only if Web Crypto subtle is unavailable on a non-secure origin).
 */
function sha256FallbackHex(bytes) {
  const K = new Uint32Array([
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
  ])
  const H = new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19])
  const bitLen = bytes.length * 8
  const padLen = ((bytes.length + 9 + 63) >> 6) << 6
  const msg = new Uint8Array(padLen)
  msg.set(bytes)
  msg[bytes.length] = 0x80
  const dv = new DataView(msg.buffer)
  dv.setUint32(padLen - 8, Math.floor(bitLen / 0x100000000), false)
  dv.setUint32(padLen - 4, bitLen >>> 0, false)
  const W = new Uint32Array(64)
  const rrot = (x, n) => (x >>> n) | (x << (32 - n))
  for (let off = 0; off < padLen; off += 64) {
    for (let i = 0; i < 16; i++) W[i] = dv.getUint32(off + i * 4, false)
    for (let i = 16; i < 64; i++) {
      const s0 = rrot(W[i - 15], 7) ^ rrot(W[i - 15], 18) ^ (W[i - 15] >>> 3)
      const s1 = rrot(W[i - 2], 17) ^ rrot(W[i - 2], 19) ^ (W[i - 2] >>> 10)
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0
    }
    let [a, b, c, d, e, f, g, h] = H
    for (let i = 0; i < 64; i++) {
      const S1 = rrot(e, 6) ^ rrot(e, 11) ^ rrot(e, 25)
      const ch = (e & f) ^ (~e & g)
      const t1 = (h + S1 + ch + K[i] + W[i]) >>> 0
      const S0 = rrot(a, 2) ^ rrot(a, 13) ^ rrot(a, 22)
      const maj = (a & b) ^ (a & c) ^ (b & c)
      const t2 = (S0 + maj) >>> 0
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0
    }
    H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0
    H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0
  }
  return Array.from(H, x => x.toString(16).padStart(8, '0')).join('')
}

/**
 * Compute a stable SHA-256 content identity directly from the original local file bytes (zero upload!).
 * Independent of filename, rendering resolution, and decoded frame count.
 * Used STRICTLY for session exposure & evidence bookkeeping — NEVER as a forecast input.
 */
export async function computeFileContentSha256(file) {
  const buf = await file.arrayBuffer()
  const bytes = new Uint8Array(buf)
  let hex
  if (globalThis.crypto?.subtle?.digest) {
    const digest = await globalThis.crypto.subtle.digest('SHA-256', buf)
    hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('')
  } else {
    hex = sha256FallbackHex(bytes)
  }
  return { contentSha256: hex, byteLength: bytes.byteLength }
}

/**
 * Decode a local video File/Blob into unique source frames with true container presentation timestamps
 * via requestVideoFrameCallback (browser-only, zero upload!).
 *
 * INVARIANTS:
 *   - Content identity (`contentSha256`) hashes original local bytes once (independent of filename/WxH/frames).
 *   - NEVER counts skipped duplicate seeks toward verified timing status or frame counts.
 *   - Marks every accepted frame's source PTS verification individually (`frameTimingVerified[k]`).
 *   - Primes frame 0 seek so frame 0 receives a genuine container mediaTime instead of null.
 */
export async function decodeLocalVideo(file, { probeFps = 30, maxFrames = MAX_VIDEO_FRAMES } = {}) {
  const { contentSha256, byteLength } = await computeFileContentSha256(file)
  const url = URL.createObjectURL(file)
  const v = document.createElement('video')
  v.muted = true
  v.playsInline = true
  v.preload = 'auto'
  v.style.cssText = 'position:fixed;left:-9999px;top:-9999px;width:2px;height:2px;opacity:0;pointer-events:none;'
  v.src = url
  document.body.appendChild(v)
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
    const scanFps = Math.min(60, Math.max(15, Number(probeFps) || 30))
    const probeCount = Math.min(maxFrames * 2, Math.max(12, Math.floor(duration * scanFps) + 1))
    const hasRvfc = typeof v.requestVideoFrameCallback === 'function'

    // Prime frame 0: if currentTime is already at 0, seek slightly away first so seeking to 0 triggers
    // both `seeked` and `requestVideoFrameCallback` with frame 0's true container mediaTime!
    if (hasRvfc && Math.abs(v.currentTime) < 1e-4) {
      const primeT = Math.min(0.05, Math.max(0.005, duration * 0.05))
      await new Promise(ok => {
        v.onseeked = () => ok()
        v.currentTime = primeT
      })
    }

    const canvas = document.createElement('canvas')
    canvas.width = W
    canvas.height = H
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const frames = []
    const timestamps = []
    const sourceMediaTimes = []
    const frameTimingVerified = []
    const sourceFrameIds = []
    let rvfcAcceptedCount = 0
    let duplicateSeeksSkipped = 0
    let lastMt = -1
    let mtOrigin = null

    for (let i = 0; i < probeCount && frames.length < maxFrames; i++) {
      // Add a 4 ms seek bias for i > 0 so WebM 1 ms PTS rounding (e.g. 0.067 s vs 2/30 = 0.06667 s)
      // never falls just short of the next 30 fps frame and skips every 3rd frame!
      const tReq = i === 0 ? 0 : Math.min(duration - 1e-3, i / scanFps + 0.004)
      let mt = null
      let rvfcResolve = null
      let rvfcDone = false
      let rvfcHandle = null
      const pRvfc = hasRvfc
        ? new Promise(ok => {
            rvfcResolve = ok
            rvfcHandle = v.requestVideoFrameCallback((_, meta) => {
              if (rvfcDone) return
              rvfcDone = true
              ok(Number.isFinite(meta?.mediaTime) ? Number(meta.mediaTime) : null)
            })
          })
        : Promise.resolve(null)

      if (Math.abs(v.currentTime - tReq) >= 1e-4) {
        await new Promise(ok => {
          v.onseeked = () => ok()
          v.currentTime = tReq
        })
      }
      if (hasRvfc && !rvfcDone) {
        // Start grace timer ONLY AFTER seeked completes so slow VP9 seeks under CPU load never time out early!
        setTimeout(() => {
          if (rvfcDone) return
          rvfcDone = true
          try { v.cancelVideoFrameCallback(rvfcHandle) } catch {}
          rvfcResolve?.(null)
        }, 250)
      }
      mt = await pRvfc

      if (mt !== null) {
        // Skip duplicate seeks that landed on the EXACT same source presentation timestamp!
        // NEVER count skipped seeks toward rvfcAcceptedCount!
        if (lastMt >= 0 && mt <= lastMt + 1e-4) {
          duplicateSeeksSkipped += 1
          continue
        }
        lastMt = mt
        if (mtOrigin === null) mtOrigin = mt
      }

      ctx.drawImage(v, 0, 0, W, H)
      const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, W, H).data)

      // Without rVFC mediaTime, deduplicate bit-identical frames so repeated seeks never inflate frame count!
      if (mt === null && frames.length > 0 && framesPixelEqual(rgba, frames[frames.length - 1])) {
        duplicateSeeksSkipped += 1
        continue
      }

      const relT = mt !== null ? Math.max(0, mt - mtOrigin) : tReq
      if (timestamps.length > 0 && relT <= timestamps[timestamps.length - 1] + 1e-5) {
        duplicateSeeksSkipped += 1
        continue
      }

      const verifiedHere = mt !== null
      if (verifiedHere) rvfcAcceptedCount += 1
      frames.push(rgba)
      timestamps.push(Number(relT.toFixed(4)))
      sourceMediaTimes.push(verifiedHere ? Number(mt.toFixed(4)) : null)
      frameTimingVerified.push(verifiedHere)
      sourceFrameIds.push(frames.length - 1)
    }

    const missingSourcePtsIndices = []
    for (let k = 0; k < frameTimingVerified.length; k++) {
      if (!frameTimingVerified[k]) missingSourcePtsIndices.push(k)
    }
    const timingVerified = hasRvfc && frames.length > 0 && rvfcAcceptedCount === frames.length
    const actualSpan = timestamps.length >= 2 ? (timestamps[timestamps.length - 1] - timestamps[0]) : 0
    const effectiveFps = actualSpan > 0.05 ? Number(((frames.length - 1) / actualSpan).toFixed(2)) : 0

    return {
      frames,
      timestamps,
      sourceMediaTimes,
      frameTimingVerified,
      missingSourcePtsIndices,
      rvfcAcceptedCount,
      sourceFrameIds,
      fps: effectiveFps || scanFps,
      effectiveFps,
      duration: actualSpan || duration,
      W,
      H,
      srcW,
      srcH,
      timingVerified,
      timingSource: timingVerified
        ? 'rvfc_source_media_time'
        : (rvfcAcceptedCount > 0 ? 'partial_source_media_time' : 'unverified_seek_fallback'),
      duplicateSeeksSkipped,
      contentSha256,
      byteLength,
      clipFingerprint: contentSha256,
      fileName: file.name || 'clip.webm',
    }
  } finally {
    v.remove()
    URL.revokeObjectURL(url)
  }
}

/**
 * STRICT prefix-only initial launch velocity estimator.
 *
 * INVARIANTS (tested by prefix-invariance & clock regressions):
 *   1. Uses ONLY a fixed prefix window `prefixWindowS` (default 0.25 s) measured from release
 *      using actual frame timestamps — NEVER a percentage of total clip duration!
 *   2. NEVER reads or depends on any point or timestamp past `t_release + prefixWindowS`.
 *   3. At low FPS where fewer than `MIN_PREFIX_FRAMES` (4) samples exist within `prefixWindowS`,
 *      REFUSES to silently stretch the window — requires user-measured `overrideVel` or rejects!
 */
export function estimateInitialVelocityBounded(
  worldPtsXZ,
  timestamps,
  {
    overrideVel = null,
    floorFriction = 0.0,
    prefixWindowS = FIXED_PREFIX_WINDOW_S,
    releaseOffset = 0,
  } = {}
) {
  if (!Array.isArray(worldPtsXZ) || !Array.isArray(timestamps) || worldPtsXZ.length !== timestamps.length) {
    throw Error('Matched worldPtsXZ and timestamps arrays are required.')
  }
  const k0 = Math.max(0, Math.min(worldPtsXZ.length - 1, Number(releaseOffset) || 0))
  const t0 = Number(timestamps[k0])

  // Select ONLY samples within [t0, t0 + prefixWindowS] — ZERO dependence on total clip length or suffix!
  const ptsW = []
  const tsW = []
  let lastPrefixIdx = k0
  for (let i = k0; i < timestamps.length; i++) {
    const dt = Number(timestamps[i]) - t0
    if (dt < -1e-6) continue
    if (dt <= prefixWindowS + 1e-6) {
      ptsW.push(worldPtsXZ[i])
      tsW.push(Number(dt.toFixed(4)))
      lastPrefixIdx = i
    } else {
      break
    }
  }

  const trimmedPts = worldPtsXZ.slice(k0)
  const trimmedTs = timestamps.slice(k0).map(t => Number((t - t0).toFixed(4)))

  if (overrideVel && Number.isFinite(overrideVel[0]) && Number.isFinite(overrideVel[1])) {
    const vx = Number(overrideVel[0]), vz = Number(overrideVel[1])
    const cutoffS = tsW.length ? tsW.at(-1) : 0.0
    return {
      startIndex: k0,
      cutoffIndex: lastPrefixIdx,
      trimmedPtsXZ: trimmedPts,
      trimmedTs,
      startXZ: [Number(worldPtsXZ[k0][0].toFixed(4)), Number(worldPtsXZ[k0][1].toFixed(4))],
      vel: [Number(vx.toFixed(4)), 0.0, Number(vz.toFixed(4))],
      speedMps: Number(Math.hypot(vx, vz).toFixed(4)),
      source: 'user_recorded_velocity',
      windowS: Number(cutoffS.toFixed(4)),
      prefixCutoffS: Number(cutoffS.toFixed(4)),
      framesUsed: tsW.length,
      label: `User-recorded launch velocity (${vx.toFixed(2)}, ${vz.toFixed(2)}) m/s (cutoff ${cutoffS.toFixed(2)} s)`,
    }
  }

  // Strictly enforce minimum frame count inside fixed prefix window (NO silent window stretching at low FPS!)
  if (ptsW.length < MIN_PREFIX_FRAMES) {
    throw Error(
      `Low FPS or insufficient launch frames: only ${ptsW.length} tracked frames inside fixed ${prefixWindowS.toFixed(2)} s ` +
      `release prefix (minimum ${MIN_PREFIX_FRAMES}). Enter measured launch vx/vz or record at >= 20 fps.`
    )
  }

  const nWin = ptsW.length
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
  if (sTT < 1e-7) throw Error('Degenerate timestamps in fixed release prefix window.')
  const rawVx = sTX / sTT
  const rawVz = sTZ / sTT
  let vx = rawVx
  let vz = rawVz
  // Compensate midpoint velocity bias from known nominal sliding deceleration over the fixed prefix ONLY
  const rawSpd = Math.hypot(rawVx, rawVz)
  const mu = Number(floorFriction)
  if (rawSpd > 0.15 && Number.isFinite(mu) && mu > 0.01 && mu < 1.5) {
    const dv = mu * 9.81 * meanT
    vx += (rawVx / rawSpd) * dv
    vz += (rawVz / rawSpd) * dv
  }
  const x0 = meanX - rawVx * meanT
  const z0 = meanZ - rawVz * meanT
  const spd = Math.hypot(vx, vz)
  if (spd < 0.08) {
    throw Error(`Estimated prefix speed (${spd.toFixed(3)} m/s) is nearly stationary; set release frame right after hand release.`)
  }
  const winEnd = tsW.at(-1)
  return {
    startIndex: k0,
    cutoffIndex: lastPrefixIdx,
    trimmedPtsXZ: trimmedPts,
    trimmedTs,
    startXZ: [Number(x0.toFixed(4)), Number(z0.toFixed(4))],
    vel: [Number(vx.toFixed(4)), 0.0, Number(vz.toFixed(4))],
    speedMps: Number(spd.toFixed(4)),
    source: 'fixed_prefix_only',
    windowS: Number(winEnd.toFixed(4)),
    prefixCutoffS: Number(winEnd.toFixed(4)),
    framesUsed: nWin,
    label: `Strict prefix [0.00..${winEnd.toFixed(2)} s] (${nWin} frames, nominal-μ compensated — ZERO suffix frames read)`,
  }
}

/**
 * Compute exact prefix slice indices [releaseIdx .. cutoffIdx] strictly from actual timestamps.
 */
export function computePrefixSliceBounds(timestamps, releaseIdx = 0, prefixWindowS = FIXED_PREFIX_WINDOW_S) {
  const k0 = Math.max(0, Math.min(timestamps.length - 1, Number(releaseIdx) || 0))
  const t0 = Number(timestamps[k0])
  let cutoffIdx = k0
  for (let i = k0; i < timestamps.length; i++) {
    if (Number(timestamps[i]) - t0 <= prefixWindowS + 1e-6) {
      cutoffIdx = i
    } else {
      break
    }
  }
  return { releaseIdx: k0, cutoffIdx, tRelease: t0, tCutoffAbs: Number(timestamps[cutoffIdx]), cutoffRelS: Number((timestamps[cutoffIdx] - t0).toFixed(4)) }
}

/**
 * BLIND PREFIX-ONLY TRACKER:
 * Reads STRICTLY frames [0 .. cutoffIdx] (where t <= t_release + prefixWindowS).
 * NEVER reads, inspects, or hashes any frame with index > cutoffIdx!
 * Identical prefixes ALWAYS produce bit-for-bit identical startXZ, velEst, and prefixCutoffS
 * regardless of whether the suffix is truncated, reversed, frozen, or replaced!
 */
export async function trackPrefixBlind(decoded, calib, actorSpec, opts = {}) {
  const { frames, timestamps, W, H } = decoded
  const prefixWindowS = opts.prefixWindowS ?? FIXED_PREFIX_WINDOW_S
  const { releaseIdx, cutoffIdx, tRelease } = computePrefixSliceBounds(timestamps, opts.releaseIdx || 0, prefixWindowS)

  // Verify launch-prefix frames and the first unseen frame individually (NEVER trust aggregate skipped-seek counts!)
  const hasPerFrameArr = Array.isArray(decoded.frameTimingVerified) || Array.isArray(decoded.sourceMediaTimes)
  const isFrameVerified = idx => {
    if (Array.isArray(decoded.frameTimingVerified)) return Boolean(decoded.frameTimingVerified[idx])
    if (Array.isArray(decoded.sourceMediaTimes)) return decoded.sourceMediaTimes[idx] !== null && Number.isFinite(decoded.sourceMediaTimes[idx])
    return decoded.timingVerified !== false
  }
  const missingPrefixPtsIndices = []
  for (let i = releaseIdx; i <= cutoffIdx; i++) {
    if (hasPerFrameArr && !isFrameVerified(i)) missingPrefixPtsIndices.push(i)
  }
  const firstUnseenIdx = cutoffIdx + 1 < frames.length ? cutoffIdx + 1 : null
  const firstUnseenTimingVerified = firstUnseenIdx === null ? true : (!hasPerFrameArr || isFrameVerified(firstUnseenIdx))

  if (!opts.overrideVel) {
    if (decoded.timingVerified === false && !hasPerFrameArr) {
      throw Error(
        'Browser could not verify source frame presentation times (requestVideoFrameCallback unavailable). ' +
        'Enter measured launch vx/vz explicitly or use Chromium/Chrome.'
      )
    }
    if (missingPrefixPtsIndices.length > 0) {
      throw Error(
        `Missing verified source presentation timestamp on launch prefix frame(s) ` +
        `[${missingPrefixPtsIndices.map(i => '#' + (i + 1)).join(', ')}]. ` +
        `Automatic launch velocity estimation refuses unverified timestamps; enter measured vx/vz explicitly.`
      )
    }
    if (!firstUnseenTimingVerified) {
      throw Error(
        `First unseen sample after cutoff (frame #${firstUnseenIdx + 1}) lacks a verified source presentation timestamp. ` +
        `Re-encode clip with standard PTS or enter measured launch vx/vz.`
      )
    }
  }

  // Strictly reject any manual seed outside [releaseIdx .. cutoffIdx] — NEVER clamp a post-cutoff seed into the prefix!
  let seedLocal = null
  if (opts.seed && Number.isFinite(opts.seed.x) && Number.isFinite(opts.seed.y)) {
    const seedFrame = Number(opts.seed.i)
    if (!Number.isFinite(seedFrame) || seedFrame < releaseIdx || seedFrame > cutoffIdx) {
      throw Error(
        `Manual seed at frame #${(seedFrame || 0) + 1} lies outside the blind release prefix ` +
        `[#${releaseIdx + 1}..#${cutoffIdx + 1}]. Seed only on a frame inside the 0.25 s release prefix.`
      )
    }
    seedLocal = { i: seedFrame - releaseIdx, x: opts.seed.x, y: opts.seed.y }
  }

  // Strictly slice ONLY frames up to cutoffIdx — suffix pixels physically cannot enter watch()!
  // Also deduplicate any bit-identical repeated frames inside the prefix so transcoded low-FPS duplicates never inflate evidence!
  const rawPrefixFrames = frames.slice(releaseIdx, cutoffIdx + 1)
  const rawPrefixTsAbs = timestamps.slice(releaseIdx, cutoffIdx + 1)
  const prefixFrames = []
  const prefixTsAbs = []
  const srcIdSet = new Set()
  for (let i = 0; i < rawPrefixFrames.length; i++) {
    if (prefixFrames.length > 0 && framesPixelEqual(rawPrefixFrames[i], prefixFrames[prefixFrames.length - 1])) {
      continue
    }
    const sid = decoded.sourceFrameIds ? decoded.sourceFrameIds[releaseIdx + i] : (releaseIdx + i)
    if (srcIdSet.has(sid)) continue
    srcIdSet.add(sid)
    prefixFrames.push(rawPrefixFrames[i])
    prefixTsAbs.push(rawPrefixTsAbs[i])
  }
  if (prefixFrames.length < MIN_PREFIX_FRAMES && !opts.overrideVel) {
    throw Error(
      `Low source FPS or insufficient distinct frames: only ${prefixFrames.length} distinct source frames inside fixed ` +
      `${prefixWindowS.toFixed(2)} s release prefix from frame #${releaseIdx + 1} (minimum ${MIN_PREFIX_FRAMES}). ` +
      `Enter measured launch vx/vz or record at >= 20 fps.`
    )
  }

  if (seedLocal && seedLocal.i >= prefixFrames.length) {
    seedLocal = { ...seedLocal, i: prefixFrames.length - 1 }
  }

  const got = await watch(async i => prefixFrames[i], prefixFrames.length, W, H, {
    at: seedLocal,
    empty: opts.emptyBg || null,
    tell: opts.tell || (() => {}),
  })
  if (!got || !Array.isArray(got.points)) {
    throw Error('Prefix tracker could not detect the moving object inside the 0.25 s release window. Click Seed object on a launch frame.')
  }

  const worldPtsXZ = []
  const trackedTs = []
  const trackedPx = []
  const margin = 0.25 * Math.max(calib.widthM, calib.depthM)
  let outsideCount = 0

  for (let i = 0; i < got.points.length; i++) {
    const p = got.points[i]
    if (!p) continue
    const wm = applyHomography(calib.H_px_to_m, [p.x, p.y])
    if (!wm || !Number.isFinite(wm[0]) || !Number.isFinite(wm[1])) continue
    if (wm[0] < -margin || wm[0] > calib.widthM + margin || wm[1] < -margin || wm[1] > calib.depthM + margin) {
      outsideCount += 1
    }
    worldPtsXZ.push(wm)
    trackedTs.push(Number((prefixTsAbs[i] - tRelease).toFixed(4)))
    trackedPx.push([p.x, p.y])
  }

  if (!opts.overrideVel && worldPtsXZ.length < MIN_PREFIX_FRAMES) {
    throw Error(
      `Prefix track rejected: only ${worldPtsXZ.length} tracked detections inside fixed ${prefixWindowS.toFixed(2)} s ` +
      `release window (minimum ${MIN_PREFIX_FRAMES}). Check lighting, seed the object, or enter measured vx/vz.`
    )
  }
  if (worldPtsXZ.length === 0) {
    throw Error('No valid tracked position inside the release prefix window.')
  }
  if (outsideCount / Math.max(1, worldPtsXZ.length) > 0.25) {
    throw Error('Prefix track lies outside the calibrated tabletop. Re-check 4-corner calibration.')
  }

  // Note: trackedTs are already relative to tRelease (starting near 0), so releaseOffset=0!
  const velEst = estimateInitialVelocityBounded(worldPtsXZ, trackedTs, {
    overrideVel: opts.overrideVel,
    floorFriction: actorSpec?.floorFriction ?? 0.0,
    prefixWindowS,
    releaseOffset: 0,
  })
  // Ensure prefixCutoffS reflects the exact end of the watched prefix window
  const cutoffRelS = Number((prefixTsAbs[prefixTsAbs.length - 1] - tRelease).toFixed(4))
  velEst.prefixCutoffS = cutoffRelS
  velEst.cutoffIndex = cutoffIdx
  velEst.releaseIndex = releaseIdx

  return {
    releaseIdx,
    cutoffIdx,
    tRelease,
    prefixCutoffS: cutoffRelS,
    startXZ: velEst.startXZ,
    velEst,
    launchVelocitySource: opts.overrideVel ? 'manual_override' : 'measured_prefix',
    launchTimingVerified: missingPrefixPtsIndices.length === 0,
    firstUnseenTimingVerified,
    missingPrefixPtsIndices,
    prefixPx: trackedPx,
    prefixWorldXZ: worldPtsXZ,
    prefixTs: trackedTs,
    prefixTrackedCount: worldPtsXZ.length,
    prefixFrameCount: prefixFrames.length,
  }
}

/**
 * Track the full trajectory from `releaseIdx` to end (used for Clip 1 observation AND for Clip 2
 * ONLY AFTER the blind forecast has already been committed & frozen!).
 *
 * When `prebuiltPrefix` is NOT provided (e.g. Clip 1 or standalone helper call), launch velocity is
 * STILL estimated strictly via `trackPrefixBlind` first — guaranteeing zero suffix leakage!
 */
export async function trackAndProjectVideo(decoded, calib, actorSpec, opts = {}) {
  const { frames, timestamps, W, H } = decoded
  const releaseIdx = Math.max(0, Math.min(frames.length - 1, Number(opts.releaseIdx) || 0))
  const tRelease = Number(timestamps[releaseIdx])

  // Step 1: Strictly blind prefix-only initial state & velocity (ZERO suffix pixels read!)
  const prefix = opts.prebuiltPrefix || await trackPrefixBlind(decoded, calib, actorSpec, {
    releaseIdx,
    emptyBg: opts.emptyBg || null,
    seed: opts.seed || null,
    overrideVel: opts.overrideVel || null,
    prefixWindowS: opts.prefixWindowS ?? FIXED_PREFIX_WINDOW_S,
  })

  // Step 2: Full-clip tracking from releaseIdx onward (measurement ONLY — never alters velEst/startXZ!)
  const fullFrames = frames.slice(releaseIdx)
  const fullTsAbs = timestamps.slice(releaseIdx)
  let seedLocal = null
  if (opts.seed && Number.isFinite(opts.seed.x) && Number.isFinite(opts.seed.y)) {
    const localI = Math.max(0, Math.min(fullFrames.length - 1, (opts.seed.i ?? releaseIdx) - releaseIdx))
    seedLocal = { i: localI, x: opts.seed.x, y: opts.seed.y }
  }

  const got = await watch(async i => fullFrames[i], fullFrames.length, W, H, {
    at: seedLocal,
    empty: opts.emptyBg || null,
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
    trackedTs.push(Number((fullTsAbs[i] - tRelease).toFixed(4)))
    trackedPx.push([p.x, p.y])
  }

  const trackedFraction = trackedCount / Math.max(1, activeLen)
  const durationS = trackedTs.length >= 2 ? (trackedTs.at(-1) - trackedTs[0]) : 0

  if (trackedCount < 12 || durationS < 0.35) {
    throw Error(`Track rejected: only ${trackedCount} tracked frames (${durationS.toFixed(2)} s < 0.35 s minimum).`)
  }
  if (trackedFraction < 0.65 || maxGap > 8) {
    throw Error(`Track rejected (occluded/fragmented): coverage ${(trackedFraction * 100).toFixed(0)}% (< 65%) or gap ${maxGap} frames (> 8).`)
  }
  if (outsideCount / Math.max(1, worldPtsXZ.length) > 0.20) {
    throw Error(`Track rejected: ${(100 * outsideCount / worldPtsXZ.length).toFixed(0)}% of tracked points lie outside the calibrated tabletop. Re-check 4-corner calibration.`)
  }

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

  const actorHalfY = Number(actorSpec.size[1]) * 0.5
  const actorPath3D = worldPtsXZ.map(([x, z]) => [
    Number(x.toFixed(4)),
    Number(actorHalfY.toFixed(4)),
    Number(z.toFixed(4)),
  ])

  const conf = Math.max(0.1, Math.min(1.0,
    trackedFraction * (1 - Math.min(0.4, maxGap / 20)) * (1 - Math.min(0.3, medJitterM / 0.15)) * (1 - Math.min(0.2, calib.reprojErrPx / 3.0))
  ))

  const futureSamplesAfterCutoff = trackedTs.filter(t => t > prefix.prefixCutoffS + 1e-6).length

  return {
    actorPath3D,
    timestamps: trackedTs,
    trackedPx,
    startXZ: prefix.startXZ,
    velEst: prefix.velEst,
    prefixCutoffS: prefix.prefixCutoffS,
    releaseIdx,
    cutoffIdx: prefix.cutoffIdx,
    emptyScene: got.empty || null,
    futureSamplesAfterCutoff,
    metrics: {
      totalActiveFrames: activeLen,
      trackedFrames: trackedCount,
      trackedFraction: Number(trackedFraction.toFixed(3)),
      maxGapFrames: maxGap,
      durationS: Number(durationS.toFixed(4)),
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
export function auditVideoCompatibility(calib, actorSpec, tracked, { forecastHorizonS = 2.4 } = {}) {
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
  const covRatio = tracked.metrics.durationS / Math.max(0.5, Number(forecastHorizonS) || 2.4)
  if (covRatio < 0.85) {
    issues.push(`Clip duration ${tracked.metrics.durationS.toFixed(2)} s covers ${Math.round(covRatio * 100)}% of ${Number(forecastHorizonS).toFixed(2)} s forecast horizon (< 85%); frozen v6 will abstain cleanly on partial coverage.`)
  }
  if (!calib.physicalCalibrationChecked) {
    warnings.push(calib.calibrationStatusLabel)
  }
  return {
    v6Compatible: issues.length === 0,
    issues,
    warnings,
  }
}

/**
 * Build a flat unobstructed tabletop scene using the calibrated table's PHYSICAL forward axis
 * (explicit & stable across recordings; NEVER rotated by Clip 1 throw direction!).
 */
export function buildFlatTableSceneFromVideo(
  calib,
  actorSpec,
  tracked,
  { sourceKind = 'recorded_video_homography', title = null, forecastHorizonS = 2.4 } = {}
) {
  const horizonS = Number(Math.max(0.8, Math.min(4.0, Number(forecastHorizonS) || 2.4)).toFixed(2))
  const [sx, sz] = tracked.startXZ
  const endPt = tracked.actorPath3D.at(-1)
  const isSynthetic = /synthetic/i.test(sourceKind)
  const tableYawDeg = Number.isFinite(calib.tableYawDeg) ? calib.tableYawDeg : 0.0

  return {
    schema_version: 'afterimage_rigid_scene_v1',
    scene_id: isSynthetic ? 'video_synth_integration' : 'video_real_planar',
    title: title || (isSynthetic ? 'Calibrated Video Tabletop (Synthetic Integration Test)' : 'Calibrated Fixed-Camera Tabletop (Real Video)'),
    domain: 'rigid_tabletop',
    gravity: 9.81,
    seconds: horizonS,
    launch_yaw_deg: tableYawDeg,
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
      `Calibrated 4-corner planar surface: ${calib.widthM.toFixed(2)} x ${calib.depthM.toFixed(2)} m (axis: ${calib.axisMap}, stable table forward ${calib.forwardAxis} = ${tableYawDeg}°).`,
      calib.calibrationStatusLabel,
      `Initial velocity: ${tracked.velEst.label}.`,
      `Observed duration: ${tracked.metrics.durationS.toFixed(2)} s (forecast horizon ${horizonS.toFixed(2)} s kept separate; zero tail fabrication).`,
      `Tracking confidence: ${(tracked.metrics.trackingConfidence * 100).toFixed(0)}% (${tracked.metrics.trackedFrames}/${tracked.metrics.totalActiveFrames} frames, max gap ${tracked.metrics.maxGapFrames}).`,
      isSynthetic
        ? 'SYNTHETIC VIDEO INTEGRATION TEST — NOT physical real-world validation.'
        : 'Local fixed-camera video observation on unobstructed flat surface.',
    ],
    source_provenance: {
      source_kind: sourceKind,
      axis_map: calib.axisMap,
      forward_axis: calib.forwardAxis,
      table_yaw_deg: tableYawDeg,
      units: calib.units,
      numerical_consistency_px: calib.reprojErrPx,
      physical_calibration_checked: Boolean(calib.physicalCalibrationChecked),
      physical_check_err_m: calib.physicalCheckErrM,
      tracking_confidence: tracked.metrics.trackingConfidence,
      v0_source: tracked.velEst.source,
      v0_window_s: tracked.velEst.windowS,
      observed_duration_s: tracked.metrics.durationS,
    },
    default_anomaly: 'none',
  }
}

/**
 * Draw source video frame + 4-corner calibration quad + 5th check mark + measured track + back-projected model paths!
 */
export function drawVideoOverlay(
  canvas,
  decoded,
  frameIdx,
  {
    cornersPx = [],
    checkMarkPx = null,
    calib = null,
    clip1TrackWorldXZ = null,
    inferredAssumption = null,
    editedAssumption = null,
    measuredPx = null,
    measuredVisibleCount = null,
    prefixPx = null,
    modelPaths3D = [],
    seed = null,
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
  const img = new ImageData(frames[idx], W, H)
  ctx.putImageData(img, 0, 0)

  const projectRect = box => {
    if (!calib || !Array.isArray(box) || box.length !== 4) return null
    const [x0, x1, z0, z1] = box
    const pts = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]].map(p => applyHomography(calib.H_m_to_px, p))
    if (pts.some(p => !p)) return null
    return pts
  }

  // Draw Clip 1 observed motion & assumed vs edited surface boundary BEFORE predictions!
  if (calib && inferredAssumption && Array.isArray(inferredAssumption.box)) {
    const infPts = projectRect(inferredAssumption.box)
    const hasDistinctEdit = Boolean(editedAssumption)
    if (infPts) {
      ctx.save()
      ctx.fillStyle = hasDistinctEdit ? 'rgba(5, 150, 105, 0.08)' : 'rgba(5, 150, 105, 0.16)'
      ctx.strokeStyle = hasDistinctEdit ? 'rgba(5, 150, 105, 0.55)' : '#059669'
      ctx.lineWidth = hasDistinctEdit ? 1.5 : 2.1
      ctx.setLineDash([6, 4])
      ctx.beginPath()
      infPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
      ctx.closePath()
      ctx.fill()
      ctx.stroke()
      ctx.setLineDash([])
      ctx.fillStyle = 'rgba(6, 78, 59, 0.88)'
      const tag = `Assumed patch (+${Number(inferredAssumption.extra_decel || 0).toFixed(1)} m/s²)`
      ctx.font = 'bold 10px Inter, sans-serif'
      const tw = ctx.measureText(tag).width + 8
      const lx = Math.max(6, Math.min(W - tw - 6, infPts[0][0] + 2))
      const ly = Math.max(40, Math.min(H - 12, infPts[0][1] - 4))
      ctx.fillRect(lx - 2, ly - 10, tw, 13)
      ctx.fillStyle = '#d1fae5'
      ctx.fillText(tag, lx + 2, ly - 1)
      ctx.restore()
    }
  }

  // Draw distinct user-edited surface assumption (solid violet/cyan outline) when modified!
  if (calib && editedAssumption && Array.isArray(editedAssumption.box)) {
    const edPts = projectRect(editedAssumption.box)
    if (edPts) {
      ctx.save()
      if (editedAssumption.enabled === false) {
        ctx.strokeStyle = 'rgba(124, 58, 237, 0.55)'
        ctx.lineWidth = 1.6
        ctx.setLineDash([3, 3])
        ctx.beginPath()
        ctx.moveTo(edPts[0][0], edPts[0][1]); ctx.lineTo(edPts[2][0], edPts[2][1])
        ctx.moveTo(edPts[1][0], edPts[1][1]); ctx.lineTo(edPts[3][0], edPts[3][1])
        ctx.stroke()
      } else {
        ctx.fillStyle = 'rgba(124, 58, 237, 0.16)'
        ctx.strokeStyle = '#7c3aed'
        ctx.lineWidth = 2.4
        ctx.beginPath()
        edPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
      }
      const tag = editedAssumption.enabled === false
        ? 'Edited assumption: OFF'
        : `Edited patch (+${Number(editedAssumption.extra_decel || 0).toFixed(1)} m/s²)`
      ctx.font = 'bold 10px Inter, sans-serif'
      const tw = ctx.measureText(tag).width + 8
      const lx = Math.max(6, Math.min(W - tw - 6, edPts[3][0] + 2))
      const ly = Math.max(40, Math.min(H - 10, edPts[3][1] + 12))
      ctx.fillStyle = 'rgba(76, 29, 149, 0.88)'
      ctx.fillRect(lx - 2, ly - 10, tw, 13)
      ctx.fillStyle = '#ede9fe'
      ctx.fillText(tag, lx + 2, ly - 1)
      ctx.restore()
    }
  }

  // Draw Clip 1 observed reference track (thin slate dashed) + observed slowdown segment (solid amber)
  if (calib && Array.isArray(clip1TrackWorldXZ) && clip1TrackWorldXZ.length >= 2) {
    ctx.save()
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.58)'
    ctx.lineWidth = 1.6
    ctx.setLineDash([4, 3])
    ctx.beginPath()
    let started = false
    for (const p of clip1TrackWorldXZ) {
      const uv = applyHomography(calib.H_m_to_px, [p[0], p[1]])
      if (!uv) continue
      if (!started) { ctx.moveTo(uv[0], uv[1]); started = true } else ctx.lineTo(uv[0], uv[1])
    }
    ctx.stroke()
    ctx.setLineDash([])
    ctx.restore()
  }
  if (calib && inferredAssumption && Array.isArray(inferredAssumption.observed_slowdown_points_xz) && inferredAssumption.observed_slowdown_points_xz.length >= 2) {
    ctx.save()
    ctx.strokeStyle = '#f59e0b'
    ctx.lineWidth = 3.4
    ctx.beginPath()
    let started = false
    for (const p of inferredAssumption.observed_slowdown_points_xz) {
      const uv = applyHomography(calib.H_m_to_px, [p[0], p[1]])
      if (!uv) continue
      if (!started) { ctx.moveTo(uv[0], uv[1]); started = true } else ctx.lineTo(uv[0], uv[1])
    }
    ctx.stroke()
    ctx.restore()
  }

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

  // Draw independent 5th physical calibration check mark if placed
  if (checkMarkPx) {
    ctx.save()
    const [cx, cy] = checkMarkPx
    ctx.strokeStyle = '#ffdf38'
    ctx.lineWidth = 2.2
    ctx.beginPath()
    ctx.moveTo(cx - 7, cy); ctx.lineTo(cx + 7, cy)
    ctx.moveTo(cx, cy - 7); ctx.lineTo(cx, cy + 7)
    ctx.stroke()
    ctx.fillStyle = '#ffdf38'
    ctx.font = 'bold 10.5px Inter, sans-serif'
    ctx.fillText('5th check', cx + 8, cy - 4)
    ctx.restore()
  }

  if (seed) {
    ctx.save()
    ctx.strokeStyle = '#ffbf00'
    ctx.lineWidth = 2
    ctx.beginPath(); ctx.arc(seed.x, seed.y, 9, 0, Math.PI * 2); ctx.stroke()
    ctx.restore()
  }

  // Draw back-projected 3D model predictions (ONLY physically valid prefix for invalidated paths; smart non-overlapping labels!)
  const endpointLabels = []
  if (calib && modelPaths3D.length) {
    for (const { path, color, label, dashed, invalidated, invalidTimeS } of modelPaths3D) {
      if (!path || path.length < 2) continue
      ctx.save()
      ctx.strokeStyle = color
      ctx.lineWidth = invalidated ? 2.0 : 2.6
      if (dashed || invalidated) ctx.setLineDash([5, 4])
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
        if (invalidated) {
          // Crisp X marker where forecast became physically invalid (NEVER draws underground tail!)
          ctx.strokeStyle = '#dc2626'
          ctx.lineWidth = 2.4
          ctx.beginPath()
          ctx.moveTo(lastPt[0] - 5, lastPt[1] - 5); ctx.lineTo(lastPt[0] + 5, lastPt[1] + 5)
          ctx.moveTo(lastPt[0] + 5, lastPt[1] - 5); ctx.lineTo(lastPt[0] - 5, lastPt[1] + 5)
          ctx.stroke()
        } else {
          ctx.fillStyle = color
          ctx.beginPath(); ctx.arc(lastPt[0], lastPt[1], 4.5, 0, Math.PI * 2); ctx.fill()
        }
        if (label) {
          const text = invalidated && invalidTimeS != null ? `${label} ✗@${Number(invalidTimeS).toFixed(2)}s` : label
          endpointLabels.push({ x: lastPt[0], y: lastPt[1], color: invalidated ? '#dc2626' : color, text })
        }
      }
      ctx.restore()
    }
  }

  // Draw blind release prefix track (bright magenta) if visible
  if (prefixPx && prefixPx.length >= 2 && (!measuredPx || measuredVisibleCount === 0)) {
    ctx.save()
    ctx.strokeStyle = '#e879f9'
    ctx.lineWidth = 3
    ctx.beginPath()
    prefixPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.stroke()
    const end = prefixPx.at(-1)
    ctx.fillStyle = '#e879f9'
    ctx.beginPath(); ctx.arc(end[0], end[1], 4.5, 0, Math.PI * 2); ctx.fill()
    endpointLabels.push({ x: end[0], y: end[1], color: '#e879f9', text: 'Release prefix' })
    ctx.restore()
  }

  // Draw revealed measured video track on top (purple, optionally progressively revealed during Play!)
  if (measuredPx && measuredPx.length >= 2) {
    const lim = measuredVisibleCount != null ? Math.max(0, Math.min(measuredPx.length, measuredVisibleCount)) : measuredPx.length
    if (lim >= 2) {
      ctx.save()
      ctx.strokeStyle = '#9c36b5'
      ctx.lineWidth = 3.2
      ctx.beginPath()
      for (let i = 0; i < lim; i++) {
        const [x, y] = measuredPx[i]
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
      }
      ctx.stroke()
      const end = measuredPx[lim - 1]
      ctx.fillStyle = '#9c36b5'
      ctx.beginPath(); ctx.arc(end[0], end[1], 5.5, 0, Math.PI * 2); ctx.fill()
      endpointLabels.push({ x: end[0], y: end[1], color: '#9c36b5', text: 'Measured' })
      ctx.restore()
    }
  }

  // Smart non-overlapping endpoint label layout (separates close labels vertically & keeps inside canvas!)
  if (endpointLabels.length) {
    ctx.save()
    ctx.font = 'bold 10.5px Inter, sans-serif'
    endpointLabels.sort((a, b) => a.y - b.y)
    const placed = []
    for (const item of endpointLabels) {
      const tw = ctx.measureText(item.text).width + 8
      const clampedX = Math.max(8, Math.min(W - 8, item.x))
      let lx = clampedX + 8
      if (lx + tw > W - 6) lx = Math.max(6, clampedX - tw - 8)
      let ly = Math.max(38, Math.min(H - 10, item.y + 4))
      for (let guard = 0; guard < 12; guard++) {
        const clash = placed.find(p => Math.abs(p.ly - ly) < 15 && lx < p.lx + p.tw && lx + tw > p.lx)
        if (!clash) break
        ly = clash.ly + 16
        if (ly > H - 8) ly = Math.max(38, clash.ly - 16)
      }
      placed.push({ lx, ly, tw, item })
    }
    for (const { lx, ly, tw, item } of placed) {
      ctx.fillStyle = 'rgba(15, 23, 30, 0.82)'
      ctx.fillRect(lx - 2, ly - 11, tw, 14)
      ctx.fillStyle = item.color
      ctx.fillRect(lx - 2, ly - 11, 3, 14)
      ctx.fillStyle = '#f8fafc'
      ctx.fillText(item.text, lx + 4, ly - 1)
    }
    ctx.restore()
  }

  // Optional status pill on canvas (e.g., "PAUSED AT RELEASE — BLIND FORECAST FROZEN")
  if (bannerText) {
    ctx.save()
    ctx.font = 'bold 11px Inter, sans-serif'
    const tw = ctx.measureText(bannerText).width
    ctx.fillStyle = 'rgba(14,28,36,0.84)'
    ctx.fillRect(10, 10, tw + 16, 22)
    ctx.fillStyle = '#e6fff8'
    ctx.fillText(bannerText, 18, 25)
    ctx.restore()
  }
}
