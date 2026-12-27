// Pass 10 (Priority 1 & 2A): Unified Local Decoded-Video Pipeline (Node + ffmpeg + Pure-JS 2D FFT).
//
// Connects the ENTIRE vertical workflow through actual decoded H.264 video WITHOUT modifying
// shipping `sandbox/src/` or `sandbox/mcp/`:
//   1. Decodes native-resolution RGBA (e.g. 1280x800) AND work-res RGBA (640x400) via ffmpeg,
//      measuring exact startup/probe + full decode latency.
//   2. Optional Pure-JS 2D FFT Phase-Correlation stabilization (`video_fft_stabilizer.mjs`),
//      anchoring BOTH Clip 1 AND Clip 2 (plus fitted background, clicked endpoints, and overlays)
//      to ONE shared reference coordinate frame (`sharedAligner`)!
//   3. Runs shipping `src/track.js` `watch()` untouched for robust ball center tracking (keeping
//      the pre-fix raw `readFilm` path available as an exact comparator).
//   4. Extracts independent per-frame full-resolution optical rim radii (`optical_radius_tracker.mjs`)
//      with quality, pixel scale, provenance, occlusion, and fit residual — NEVER overwriting
//      the robust center-tracking radius `points[i].r`!
//   5. Optional `cleanTrackedPoints()` frozen-frame & spike cleanup (`video_track_stabilizer.mjs`).
import { spawn, spawnSync } from 'node:child_process'
import { closeSync, existsSync, mkdtempSync, openSync, readSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { performance } from 'node:perf_hooks'
import { watch } from '../../../src/track.js'
import { createFftAligner, shiftRgbaFrame, VIDEO_FFT_STABILIZER_DEFAULTS } from './video_fft_stabilizer.mjs'
import { extractOpticalRadiiSequence } from './optical_radius_tracker.mjs'
import { cleanTrackedPoints } from './video_track_stabilizer.mjs'

const tool = name => process.env[name.toUpperCase() + '_PATH'] || name

function probeVideo(file) {
  if (!existsSync(file) || !statSync(file).isFile()) throw Error(`Missing video file: ${file}`)
  const p = spawnSync(tool('ffprobe'), [
    '-v', 'error', '-select_streams', 'v:0',
    '-show_entries', 'stream=width,height,avg_frame_rate:stream_side_data=rotation:format=duration',
    '-of', 'json', file,
  ], { encoding: 'utf8', windowsHide: true })
  if (p.error || p.status) throw Error('ffprobe failed on video')
  const info = JSON.parse(p.stdout)
  const s = info?.streams?.[0]
  if (!s) throw Error('No video stream found')
  const [a, b] = s.avg_frame_rate.split('/')
  const fps = Number(a) / Math.max(1, Number(b))
  const rot = Math.abs(s.side_data_list?.find(d => d.rotation)?.rotation ?? 0) % 180 === 90
  const nativeW = rot ? s.height : s.width
  const nativeH = rot ? s.width : s.height
  return { fps, nativeW, nativeH, duration: Number(info.format?.duration) || 0 }
}

async function decodeRawRgba(file, W, H, fps, outPath) {
  await new Promise((ok, no) => {
    const f = spawn(tool('ffmpeg'), [
      '-v', 'error', '-i', file, '-an',
      '-vf', `fps=${fps}:round=near,scale=${W}:${H}`,
      '-f', 'rawvideo', '-pix_fmt', 'rgba', outPath,
    ], { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] })
    let err = ''
    f.stderr.on('data', c => { err = (err + c).slice(-300) })
    f.on('error', no)
    f.on('close', c => c ? no(Error(`ffmpeg decode failed: ${err}`)) : ok())
  })
}

// Compute pixelwise median static background over K sampled frames (matching src/track.js emptyScene)
function buildMedianEmpty(frames, W, H) {
  const n = frames.length, size = W * H * 4
  const out = new Uint8ClampedArray(size)
  const buf = new Uint8Array(n)
  const mid = n >> 1
  for (let i = 0; i < size; i += 4) {
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < n; k++) buf[k] = frames[k][i + c]
      buf.sort()
      out[i + c] = buf[mid]
    }
    out[i + 3] = 255
  }
  return out
}

/**
 * Decode, optionally JS-FFT stabilize, track via shipping `watch()`, and extract per-frame
 * full-resolution optical rim radii on a local H.264 video file.
 *
 * Pass `sharedAligner` from Clip 1 when decoding Clip 2 so BOTH clips, background, clicks,
 * and overlays remain strictly locked to Clip 1's stabilized coordinate frame!
 */
export async function readFilmLocalPipeline(file, opts = {}) {
  const {
    stabilizeFft = false,
    extractOptical = true,
    cleanTrack = false,
    sharedAligner = null, // { aligner, refW, refH, shiftsApply } from Clip 1!
    workW = 640,
  } = opts

  const t0 = performance.now()
  const meta = probeVideo(file)
  const tProbe = performance.now()

  const W = workW
  const H = Math.round(W * meta.nativeH / meta.nativeW / 2) * 2
  const kNative = Math.min(1280, meta.nativeW) / W
  const natW = Math.round(W * kNative)
  const natH = Math.round(H * kNative)
  const hasNative = kNative > 1.25

  const dir = mkdtempSync(join(tmpdir(), 'afterimage-p10-'))
  const rawWork = join(dir, 'work.rgba')
  const rawNat = join(dir, 'native.rgba')
  let fdWork = null, fdNat = null

  try {
    await decodeRawRgba(file, W, H, meta.fps, rawWork)
    if (hasNative && (extractOptical || true)) {
      await decodeRawRgba(file, natW, natH, meta.fps, rawNat)
    }
    const tDecode = performance.now()

    const workSize = W * H * 4
    const count = Math.floor(statSync(rawWork).size / workSize)
    if (count < 10) throw Error('Video too short after decode')
    fdWork = openSync(rawWork, 'r')
    const readRawWork = i => { const b = new Uint8ClampedArray(workSize); readSync(fdWork, b, 0, workSize, i * workSize); return b }

    const natSize = natW * natH * 4
    if (hasNative && existsSync(rawNat)) fdNat = openSync(rawNat, 'r')
    const readRawNat = i => {
      if (fdNat === null) return readRawWork(i)
      const b = new Uint8ClampedArray(natSize)
      readSync(fdNat, b, 0, natSize, i * natSize)
      return b
    }

    // Optional Pure-JS 2D FFT Phase-Correlation Stabilization (shared coordinate frame across clips!)
    let alignerObj = sharedAligner
    let shiftsWork = Array.from({ length: count }, () => ({ dx: 0, dy: 0 }))
    let fftApplied = false
    let estShakeRmsWorkPx = 0
    const tFft0 = performance.now()

    if (stabilizeFft) {
      if (!alignerObj) {
        const nRef = Math.min(VIDEO_FFT_STABILIZER_DEFAULTS.refFramesCount, count)
        const refs = []
        for (let i = 0; i < nRef; i++) refs.push(readRawWork(i))
        alignerObj = {
          aligner: createFftAligner(refs, W, H, { maxShiftPx: 10 }),
          refW: W,
          refH: H,
        }
      }
      let sumSq = 0
      for (let i = 0; i < count; i++) {
        const sh = alignerObj.aligner.estimateShift(readRawWork(i))
        shiftsWork[i] = sh
        sumSq += sh.dx * sh.dx + sh.dy * sh.dy
      }
      estShakeRmsWorkPx = Math.sqrt(sumSq / count)
      // Apply shift if shake exceeds deadband OR if aligning Clip 2 onto Clip 1's shared reference!
      fftApplied = Boolean(sharedAligner) || estShakeRmsWorkPx >= (VIDEO_FFT_STABILIZER_DEFAULTS.stillRmsThreshPx / 2.0)
    }
    const tFft1 = performance.now()

    // Cached stabilized frame accessors (work-res & full-res share the EXACT same shift vector scaled by kNative!)
    const workCache = new Map()
    const getWorkFrame = i => {
      if (!fftApplied) return readRawWork(i)
      if (!workCache.has(i)) {
        const sh = shiftsWork[i]
        workCache.set(i, shiftRgbaFrame(readRawWork(i), W, H, sh.dx, sh.dy))
      }
      return workCache.get(i)
    }
    const getNatFrame = i => {
      if (!fftApplied) return readRawNat(i)
      const sh = shiftsWork[i]
      return shiftRgbaFrame(readRawNat(i), natW, natH, sh.dx * kNative, sh.dy * kNative)
    }

    // Run shipping src/track.js watch() untouched for robust center tracking!
    const tTrack0 = performance.now()
    const sharpArg = hasNative ? { k: kNative, frame: async i => getNatFrame(i) } : null
    const tracked = await watch(async i => getWorkFrame(i), count, W, H, { sharp: sharpArg })
    const tTrack1 = performance.now()
    if (!tracked.points) throw Error('watch() could not locate moving ball')

    const rawPoints = tracked.points
    let pointsOut = rawPoints
    let cleanStats = null
    if (cleanTrack) {
      const cRes = cleanTrackedPoints(rawPoints)
      pointsOut = cRes.points
      cleanStats = cRes.stats
    }

    // Extract independent per-frame full-resolution optical rim radii (leaving pointsOut[i].r untouched!)
    let optical = null
    const tOpt0 = performance.now()
    if (extractOptical) {
      const nBg = Math.min(11, count)
      const bgSamples = []
      for (let j = 0; j < nBg; j++) {
        bgSamples.push(getNatFrame(Math.floor(j * (count - 1) / Math.max(1, nBg - 1))))
      }
      const emptyNat = buildMedianEmpty(bgSamples, hasNative ? natW : W, hasNative ? natH : H)
      optical = await extractOpticalRadiiSequence(
        pointsOut,
        async i => getNatFrame(i),
        emptyNat,
        hasNative ? natW : W,
        hasNative ? natH : H,
        { pixelScale: hasNative ? kNative : 1.0 }
      )
    }
    const tOpt1 = performance.now()

    return {
      points: pointsOut,
      rawPoints,
      optical,
      empty: tracked.empty,
      fps: meta.fps,
      W,
      H,
      nativeW: hasNative ? natW : W,
      nativeH: hasNative ? natH : H,
      pixelScale: hasNative ? kNative : 1.0,
      count,
      aligner: alignerObj,
      stabilization: {
        requested: stabilizeFft,
        applied: fftApplied,
        est_shake_rms_work_px: Number(estShakeRmsWorkPx.toFixed(3)),
        est_shake_rms_native_px: Number((estShakeRmsWorkPx * kNative).toFixed(3)),
        shared_reference_used: Boolean(sharedAligner),
      },
      cleanStats,
      timing_ms: {
        probe: Number((tProbe - t0).toFixed(1)),
        decode_full: Number((tDecode - tProbe).toFixed(1)),
        js_fft_align: Number((tFft1 - tFft0).toFixed(1)),
        watch_track: Number((tTrack1 - tTrack0).toFixed(1)),
        optical_radius: Number((tOpt1 - tOpt0).toFixed(1)),
        total: Number((tOpt1 - t0).toFixed(1)),
      },
    }
  } finally {
    if (fdWork !== null) closeSync(fdWork)
    if (fdNat !== null) closeSync(fdNat)
    rmSync(dir, { recursive: true, force: true })
  }
}
