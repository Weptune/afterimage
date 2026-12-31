/**
 * Synthetic fixed-camera video integration test for Afterimage Unified Workspace (/workspace).
 *
 * IMPORTANT: Explicitly labelled "Synthetic video integration test — NOT physical validation".
 * Covers:
 *   1. Prefix invariance across 8 suffix mutations + low-FPS rejection + late manual seed rejection.
 *   2. Real 10fps.webm importer test (verifies source frame PTS deduplication rejects repeated seeks!).
 *   3. Collinear 4-corner quad, 5th-mark spot-check rejection (~29 cm), and occluded clip rejection.
 *   4. Blind mode scrubber lock + stale setup invalidation + out-of-envelope mass (0.08 kg) abstention.
 *   5. Non-crossing control pair (0 rough-strip ticks) verifying no spurious rough patch invented.
 *   6. All 4 held-out second launches after the same crossing Clip 1 (setup auto-collapsed):
 *        - Showcase ([4.114, 0, 1.30])
 *        - 20% slower ([3.256, 0, 0.896])
 *        - 20% faster ([4.884, 0, 1.344]) -> verifies inherited-fall invalidation, exclusion from
 *          winner, valid-prefix-only overlay, preserved nominal fall, & separate native replay!
 *        - Bypass / misses strip ([4.114, 0, -0.313])
 *      Each reported alongside the simple Clip 1 displacement replay baseline.
 */
import { spawn } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { chromium } from 'playwright'

const HERE = dirname(fileURLToPath(import.meta.url))
const OUT_DIR = join(HERE, 'test-output', 'workspace-video-e2e')
mkdirSync(OUT_DIR, { recursive: true })

const vidMod = await import(pathToFileURL(join(HERE, 'src', 'workspace-video.js')))

function startServer() {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ['serve.mjs'], {
      cwd: HERE,
      env: { ...process.env, PORT: '0' },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stderr = ''
    child.stderr.on('data', d => { stderr += d.toString() })
    child.stdout.on('data', d => {
      const m = d.toString().match(/http:\/\/127\.0\.0\.1:(\d+)/)
      if (m) resolve({ child, port: Number(m[1]) })
    })
    child.on('exit', code => reject(Error(`serve.mjs exited early (${code}): ${stderr}`)))
  })
}

function assert(cond, msg) {
  if (!cond) throw Error('ASSERTION FAILED: ' + msg)
}

async function clickCanvasPixel(page, vx, vy, vidW, vidH) {
  const box = await page.locator('#vidCanvas').boundingBox()
  assert(box && box.width > 10 && box.height > 10, '#vidCanvas boundingBox missing')
  const cx = box.x + (vx / vidW) * box.width
  const cy = box.y + (vy / vidH) * box.height
  await page.mouse.click(cx, cy)
}

async function simulateExactReferenceLaunches(baseTable) {
  const pyExe = process.env.AFTERIMAGE_PYTHON || 'python'
  const repoRoot = dirname(HERE)
  const script = `
import json, numpy as np
from afterimage_core.workspace_engine import UnifiedWorkspaceService, scene_dict_to_world, world_to_rapier_spec, build_hidden_reference_mechanism
svc = UnifiedWorkspaceService()
try:
    base = ${JSON.stringify(baseTable)}
    w = scene_dict_to_world(base)
    spec_nom = world_to_rapier_spec(w, hidden_mechanism=None)
    spec_ref = world_to_rapier_spec(w, hidden_mechanism=build_hidden_reference_mechanism(w, 'rough_patch'))
    out = {}
    for name, act in [
        ('ctrl1', [4.07, 0.0, 0.319]),
        ('ctrl2', [4.114, 0.0, -0.313]),
        ('cross1', [4.07, 0.0, 1.12]),
        ('cross2', [4.114, 0.0, 1.30]),
        ('slow', [3.256, 0.0, 0.896]),
        ('fast', [4.884, 0.0, 1.344]),
    ]:
        sn = svc.rollout.simulate_one(spec_nom, act, rate_hz=120)
        sr = svc.rollout.simulate_one(spec_ref, act, rate_hz=120)
        max_d = max(float(np.linalg.norm(np.asarray(a) - np.asarray(b))) for a, b in zip(sn['actor_path'], sr['actor_path']))
        out[name] = {
            'action': act,
            'rough_strip_ticks': int(sr.get('diagnostics', {}).get('rough_strip_ticks', 0)),
            'max_path_diff_m': round(max_d, 4),
            'nom_floor_exit': bool(sn.get('floor_exit', False)),
            'actual_path': sr['actor_path'],
            'actual_timestamps': sr['timestamps'],
        }
    print(json.dumps(out))
finally:
    svc.close()
`
  return await new Promise((resolve, reject) => {
    const p = spawn(pyExe, ['-c', script], { cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'] })
    let out = '', err = ''
    p.stdout.on('data', d => { out += d.toString() })
    p.stderr.on('data', d => { err += d.toString() })
    p.on('close', code => {
      if (code !== 0) return reject(Error(`Python ref sim failed (${code}): ${err}`))
      resolve(JSON.parse(out.trim().split('\n').at(-1)))
    })
  })
}

async function synthesizeObliqueWebm(page, { path3D, timestamps, widthM, depthM, cornersPx, checkWorldM = [5.0, 1.0], W = 480, H = 300, fps = 30, occluded = false }) {
  const b64 = await page.evaluate(async ({ path3D, timestamps, widthM, depthM, cornersPx, checkWorldM, W, H, fps, occluded }) => {
    const dst = [[0, 0], [widthM, 0], [widthM, depthM], [0, depthM]]
    const A = []
    for (let i = 0; i < 4; i++) {
      const [x, y] = dst[i], [u, v] = cornersPx[i]
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    }
    for (let i = 0; i < 8; i++) {
      let piv = i
      for (let r = i + 1; r < 8; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r
      ;[A[i], A[piv]] = [A[piv], A[i]]
      const f = A[i][i]
      for (let c = i; c < 9; c++) A[i][c] /= f
      for (let r = 0; r < 8; r++) if (r !== i) {
        const k = A[r][i]
        for (let c = i; c < 9; c++) A[r][c] -= k * A[i][c]
      }
    }
    const Hm = [A[0][8], A[1][8], A[2][8], A[3][8], A[4][8], A[5][8], A[6][8], A[7][8], 1]
    const proj = (xm, zm) => {
      const w = Hm[6] * xm + Hm[7] * zm + Hm[8]
      return [(Hm[0] * xm + Hm[1] * zm + Hm[2]) / w, (Hm[3] * xm + Hm[4] * zm + Hm[5]) / w]
    }

    const dur = Math.min(2.4, Math.max(0.9, timestamps.at(-1)))
    const sampleXZ = t => {
      if (t <= timestamps[0]) return [path3D[0][0], path3D[0][2]]
      if (t >= timestamps.at(-1)) return [path3D.at(-1)[0], path3D.at(-1)[2]]
      let lo = 0, hi = timestamps.length - 1
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1
        if (timestamps[mid] <= t) lo = mid; else hi = mid
      }
      const alpha = (t - timestamps[lo]) / Math.max(1e-6, timestamps[hi] - timestamps[lo])
      return [
        path3D[lo][0] + alpha * (path3D[hi][0] - path3D[lo][0]),
        path3D[lo][2] + alpha * (path3D[hi][2] - path3D[lo][2]),
      ]
    }

    const canvas = document.createElement('canvas')
    canvas.width = W; canvas.height = H
    const ctx = canvas.getContext('2d')
    const stream = canvas.captureStream(fps)
    const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp8') ? 'video/webm;codecs=vp8' : 'video/webm'
    const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 1_500_000 })
    const chunks = []
    rec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data) }
    const done = new Promise(ok => { rec.onstop = ok })
    rec.start()

    const checkPx = proj(checkWorldM[0], checkWorldM[1])

    const drawFrame = (idx, elapsedS) => {
      ctx.fillStyle = '#202b33'
      ctx.fillRect(0, 0, W, H)
      ctx.fillStyle = '#d8ccb8'
      ctx.beginPath()
      cornersPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
      ctx.closePath()
      ctx.fill()

      ctx.strokeStyle = 'rgba(70,60,50,0.18)'
      ctx.lineWidth = 1
      for (let gx = 1; gx < widthM; gx++) {
        const p0 = proj(gx, 0), p1 = proj(gx, depthM)
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke()
      }
      for (let gz = 1; gz < depthM; gz++) {
        const p0 = proj(0, gz), p1 = proj(widthM, gz)
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke()
      }

      for (const [cx, cy] of cornersPx) {
        ctx.fillStyle = '#111111'
        ctx.fillRect(cx - 4, cy - 4, 8, 8)
      }
      ctx.strokeStyle = '#334155'
      ctx.lineWidth = 1.5
      ctx.beginPath()
      ctx.moveTo(checkPx[0] - 4, checkPx[1]); ctx.lineTo(checkPx[0] + 4, checkPx[1])
      ctx.moveTo(checkPx[0], checkPx[1] - 4); ctx.lineTo(checkPx[0], checkPx[1] + 4)
      ctx.stroke()

      const showObj = !occluded || idx < 6
      if (showObj) {
        const t = Math.min(dur, elapsedS)
        const [xm, zm] = sampleXZ(t)
        const c = proj(xm, zm)
        const pR = proj(xm + 0.18, zm)
        const rad = Math.max(7, Math.min(20, Math.hypot(pR[0] - c[0], pR[1] - c[1])))
        ctx.fillStyle = '#c81e1e'
        ctx.beginPath(); ctx.arc(c[0], c[1], rad, 0, Math.PI * 2); ctx.fill()
        ctx.strokeStyle = '#700a0a'; ctx.lineWidth = 1.5; ctx.stroke()
      }
    }

    const tStart = performance.now()
    let idx = 0
    while (true) {
      const elapsedS = (performance.now() - tStart) / 1000
      drawFrame(idx, elapsedS)
      idx += 1
      if (elapsedS >= dur) break
      await new Promise(r => requestAnimationFrame(r))
    }
    rec.stop()
    await done
    const blob = new Blob(chunks, { type: 'video/webm' })
    const buf = new Uint8Array(await blob.arrayBuffer())
    let bin = ''
    for (let i = 0; i < buf.length; i++) bin += String.fromCharCode(buf[i])
    return btoa(bin)
  }, { path3D, timestamps, widthM, depthM, cornersPx, checkWorldM, W, H, fps, occluded })
  return Buffer.from(b64, 'base64')
}

// --- MODULE-LEVEL CHECKS: Prefix invariance (8 mutations), low-FPS rejection, & late manual seed rejection ---
const W = 480, H = 300
const widthM = 6.0, depthM = 4.0
const cornersPx = [[82, 54], [398, 54], [452, 256], [28, 256]]
const checkWorldM = [5.0, 1.0]
const calibDirect = vidMod.calibrateTablePlane(cornersPx, { widthM, depthM, imgW: W, imgH: H })
const checkPxExact = vidMod.applyHomography(calibDirect.H_m_to_px, checkWorldM)

const synthFrames = Array.from({ length: 66 }, (_, i) => {
  const t = i / 30, x = 0.6 + 3.8 * t - 0.9 * t * t
  const [cx, cy] = vidMod.applyHomography(calibDirect.H_m_to_px, [x, 1.4 + 0.2 * t])
  const f = new Uint8ClampedArray(4 * W * H); f.fill(180)
  for (let k = 3; k < f.length; k += 4) f[k] = 255
  for (let y = Math.round(cy) - 9; y <= Math.round(cy) + 9; y++)
    for (let u = Math.round(cx) - 9; u <= Math.round(cx) + 9; u++) f.set([210, 25, 24], 4 * (y * W + u))
  return f
})
const prefixSigs = []
for (const mode of ['normal', 'stillAt20', 'return', 'stopAt40', 'rewind', 'reverse', 'stopAtStart', 'trunc20']) {
  const f = mode === 'trunc20'
    ? synthFrames.slice(0, 20)
    : synthFrames.map((fr, i) => i < 20 || mode === 'normal' ? fr : mode === 'stillAt20' ? synthFrames[19] : mode === 'return' ? synthFrames[Math.abs(40 - i)] : mode === 'stopAt40' ? synthFrames[Math.min(40, i)] : mode === 'rewind' ? synthFrames[(i - 20) % 20] : mode === 'reverse' ? synthFrames[65 - i] : synthFrames[0])
  const pr = await vidMod.trackPrefixBlind({ frames: f, timestamps: f.map((_, i) => i / 30), W, H }, calibDirect, { size: [0.36, 0.3, 0.36], floorFriction: 0.21 })
  prefixSigs.push(JSON.stringify({ start: pr.startXZ, vel: pr.velEst.vel, cutoff: pr.prefixCutoffS }))
}
assert(new Set(prefixSigs).size === 1, `Prefix invariance violated: ${prefixSigs.join(' | ')}`)

// Reject manual seed outside release prefix!
let lateSeedRejected = ''
try {
  await vidMod.trackPrefixBlind(
    { frames: synthFrames, timestamps: synthFrames.map((_, i) => i / 30), W, H },
    calibDirect,
    { size: [0.36, 0.3, 0.36], floorFriction: 0.21 },
    { releaseIdx: 0, seed: { i: 25, x: 240, y: 150 } }
  )
  throw Error('Late manual seed was not rejected!')
} catch (e) {
  lateSeedRejected = e.message
  assert(/outside the blind release prefix/i.test(lateSeedRejected), `Unexpected late seed error: ${lateSeedRejected}`)
}

// Reject missing launch-frame source PTS individually when automatic estimation is requested!
let missingPtsRejected = ''
try {
  const badPts = synthFrames.map((_, i) => (i === 0 ? null : Number((i / 30).toFixed(4))))
  await vidMod.trackPrefixBlind(
    { frames: synthFrames, timestamps: synthFrames.map((_, i) => i / 30), sourceMediaTimes: badPts, W, H },
    calibDirect,
    { size: [0.36, 0.3, 0.36], floorFriction: 0.21 }
  )
  throw Error('Missing frame #1 source PTS was not rejected!')
} catch (e) {
  missingPtsRejected = e.message
  assert(/Missing verified source presentation timestamp.*#1/i.test(missingPtsRejected), `Unexpected missing-PTS error: ${missingPtsRejected}`)
}

// --- LIVE BROWSER E2E INTEGRATION TEST ---
const { child, port } = await startServer()
const browser = await chromium.launch({ headless: true })

try {
  const baseTable = {
    schema_version: 'afterimage_rigid_scene_v1',
    scene_id: 'video_synth_ref',
    title: 'Synthetic Reference Tabletop',
    domain: 'rigid_tabletop',
    gravity: 9.81,
    seconds: 2.2,
    launch_yaw_deg: 0.0,
    floor: { friction: 0.21, bounce: 0.15, slope_deg: 0.0, size_xz: [widthM, depthM], center_xz: [widthM / 2, depthM / 2] },
    actor: { name: 'Tracked Box', kind: 'Box', pos: [0.65, 0.155, 2.0], size: [0.36, 0.30, 0.36], mass: 1.0, friction: 0.21, bounce: 0.35, drag: 0.04 },
    goal: { target_xz: [4.6, 2.0], radius_m: 0.5, predicate: 'center_near', label: 'Goal' },
    obstacles: [],
    hazards: [],
    default_anomaly: 'rough_patch',
  }

  const refs = await simulateExactReferenceLaunches(baseTable)
  assert(refs.ctrl1.rough_strip_ticks === 0 && refs.ctrl2.rough_strip_ticks === 0, 'Control pair must not hit rough strip')
  assert(refs.cross1.rough_strip_ticks > 150 && refs.cross2.rough_strip_ticks > 150, 'Crossing pair must hit rough strip')
  assert(refs.slow.rough_strip_ticks > 100 && refs.fast.rough_strip_ticks > 150 && refs.fast.nom_floor_exit === true, 'Slow & fast launches must hit rough strip & fast nominal must exit floor')

  const page = await browser.newPage({ viewport: { width: 1440, height: 940 } })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))

  await page.goto(`http://127.0.0.1:${port}/workspace`, { waitUntil: 'networkidle' })
  await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 30000 })

  // Render self-contained oblique WebMs for all launches (including a true 10 fps clip — zero external path dependency!)
  const paths = {}
  for (const key of ['ctrl1', 'ctrl2', 'cross1', 'cross2', 'slow', 'fast']) {
    const p = join(OUT_DIR, `${key}_synth.webm`)
    writeFileSync(p, await synthesizeObliqueWebm(page, { path3D: refs[key].actual_path, timestamps: refs[key].actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H }))
    paths[key] = p
  }
  const occPath = join(OUT_DIR, 'occluded_synth.webm')
  writeFileSync(occPath, await synthesizeObliqueWebm(page, { path3D: refs.ctrl1.actual_path, timestamps: refs.ctrl1.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H, occluded: true }))
  const synth10fpsPath = join(OUT_DIR, 'low10fps_synth.webm')
  writeFileSync(synth10fpsPath, await synthesizeObliqueWebm(page, { path3D: refs.ctrl1.actual_path, timestamps: refs.ctrl1.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H, fps: 10 }))

  await page.click('#observeVideoBtn')
  await page.waitForSelector('#videoModal[open]')
  await page.click('#vidToggleAdvancedBtn')
  await page.waitForSelector('#vidAdvancedPanel:not([hidden])')
  await page.selectOption('#vidSourceKind', 'synthetic_video_integration')
  await page.fill('#vidW', String(widthM)); await page.fill('#vidD', String(depthM))
  await page.selectOption('#vidForwardAxis', '+x')
  await page.fill('#vidSx', '0.36'); await page.fill('#vidSy', '0.30'); await page.fill('#vidSz', '0.36')
  await page.fill('#vidFric', '0.21'); await page.fill('#vidHorizon', '2.4')

  // CHECK 1: Self-contained 10 fps WebM through the ACTUAL browser importer (source PTS deduplication!)
  const tenFpsPath = (process.env.AFTERIMAGE_10FPS_WEBM && existsSync(process.env.AFTERIMAGE_10FPS_WEBM))
    ? process.env.AFTERIMAGE_10FPS_WEBM
    : synth10fpsPath
  await page.setInputFiles('#vidClip1Input', tenFpsPath)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && Boolean(window.__afterimageVideo?.decoded1))
  const dec10 = await page.evaluate(() => ({
    fileName: window.__afterimageVideo.decoded1.fileName,
    frames: window.__afterimageVideo.decoded1.frames.length,
    effectiveFps: window.__afterimageVideo.decoded1.effectiveFps,
    timingVerified: window.__afterimageVideo.decoded1.timingVerified,
    missingPts: window.__afterimageVideo.decoded1.missingSourcePtsIndices,
    firstSourcePts: window.__afterimageVideo.decoded1.sourceMediaTimes.slice(0, 6),
    skippedDups: window.__afterimageVideo.decoded1.duplicateSeeksSkipped,
    firstTs: window.__afterimageVideo.decoded1.timestamps.slice(0, 6),
  }))
  for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const err10 = await page.locator('#vidError').textContent()
  assert(/Low source FPS|insufficient distinct frames/i.test(err10), `10fps clip MUST be rejected by real importer! Got: ${err10}`)
  assert(dec10.timingVerified === true && dec10.missingPts.length === 0 && dec10.firstSourcePts[0] !== null && dec10.skippedDups >= 20, `10fps per-frame PTS check failed: ${JSON.stringify(dec10)}`)
  const tenFpsCheck = { tested: true, ...dec10, rejection: err10.trim() }

  // CHECK 2: Collinear quad, wrong 5th mark (~29 cm), and occluded clip (uses cross1 so ctrl1 stays genuinely unseen for 5d!)
  await page.click('#vidResetCorners')
  await page.setInputFiles('#vidClip1Input', paths.cross1)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded1?.fileName === 'cross1_synth.webm')
  for (const [cx, cy] of [[60, 120], [160, 120], [260, 120], [360, 120]]) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const badQuadErr = await page.locator('#vidError').textContent()
  assert(/collinear|degenerate|concave/i.test(badQuadErr), `Collinear quad not rejected: ${badQuadErr}`)

  await page.click('#vidResetCorners')
  for (const [cx, cy] of [[82, 54], [378, 64], [452, 256], [28, 256]]) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidModeCheck')
  await clickCanvasPixel(page, checkPxExact[0], checkPxExact[1], W, H)
  await page.fill('#vidCheckX', String(checkWorldM[0])); await page.fill('#vidCheckZ', String(checkWorldM[1]))
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const bad5thErr = await page.locator('#vidError').textContent()
  assert(/5th-point physical calibration check FAILED/i.test(bad5thErr), `Wrong 5th mark not rejected: ${bad5thErr}`)

  await page.click('#vidResetCorners')
  await page.fill('#vidCheckX', ''); await page.fill('#vidCheckZ', '')
  await page.setInputFiles('#vidClip1Input', occPath)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded1?.fileName === 'occluded_synth.webm')
  for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const occErr = await page.locator('#vidError').textContent()
  assert(/rejected|insufficient|could not detect|Prefix tracker/i.test(occErr), `Occluded clip not rejected: ${occErr}`)

  // Helper: Calibrate & freeze Clip 1
  async function calibrateAndFreezeClip1(clip1File, { massKg = 1.0, use5thCheck = true } = {}) {
    await page.click('#vidResetCorners')
    await page.fill('#vidMass', String(massKg))
    await page.setInputFiles('#vidClip1Input', [])
    await page.setInputFiles('#vidClip1Input', clip1File)
    await page.waitForFunction(() => !window.__afterimageVideo?.busy && Boolean(window.__afterimageVideo?.decoded1))
    for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
    if (use5thCheck) {
      await page.click('#vidModeCheck')
      await clickCanvasPixel(page, checkPxExact[0], checkPxExact[1], W, H)
      await page.fill('#vidCheckX', String(checkWorldM[0])); await page.fill('#vidCheckZ', String(checkWorldM[1]))
    } else {
      await page.fill('#vidCheckX', ''); await page.fill('#vidCheckZ', '')
    }
    await page.click('#vidTrack1Btn')
    await page.waitForSelector('#vidClip1Summary:not([hidden])', { timeout: 25000 })
    const c1Sum = await page.locator('#vidClip1Summary').textContent()
    await page.click('#vidFreeze1Btn')
    await page.waitForFunction(() => !window.__afterimageVideo?.busy && Boolean(window.__afterimageVideo?.frozen), { timeout: 30000 })
    return c1Sum
  }

  // Helper: Run blind Clip 2 forecast + reveal against already-frozen Clip 1!
  async function evaluateClip2(clip2File, { capturePrefix = null } = {}) {
    await page.setInputFiles('#vidClip2Input', [])
    await page.setInputFiles('#vidClip2Input', clip2File)
    await page.waitForFunction(() => !window.__afterimageVideo?.busy && Boolean(window.__afterimageVideo?.decoded2))
    // Verify Blind Mode locks scrubber strictly to release prefix BEFORE commit!
    const scrubMaxBeforeCommit = await page.evaluate(() => Number(document.getElementById('vidScrub').max))
    const totalF = await page.evaluate(() => window.__afterimageVideo.decoded2.frames.length)
    assert(scrubMaxBeforeCommit < 12 && scrubMaxBeforeCommit < totalF - 10, `Blind mode failed to lock scrubber! max=${scrubMaxBeforeCommit}/${totalF}`)

    await page.click('#vidFreeze2Btn')
    await page.waitForSelector('#vidClip2FrozenBox:not([hidden])', { timeout: 30000 })
    const paused = await page.evaluate(() => ({
      tracked2NullBeforePlay: window.__afterimageVideo.tracked2 === null,
      digest: window.__afterimageVideo.lastClip2Commit.prediction_digest,
      contentSha256: window.__afterimageVideo.decoded2.contentSha256,
      cutoffS: window.__afterimageVideo.prefix2.prefixCutoffS,
      frozenV0: window.__afterimageVideo.prefix2.velEst.vel,
      setupCollapsed: !document.getElementById('vidSetupDetails').open,
      disagreementText: document.getElementById('vidDisagreementCard')?.textContent || '',
      hasTechDisclosure: Boolean(document.querySelector('#vidClip2FrozenBox details.vid-tech-details')),
    }))
    assert(paused.tracked2NullBeforePlay === true, 'Suffix must NOT be tracked before Play!')
    assert(paused.setupCollapsed === true, 'Setup details should auto-collapse after Clip 1 freeze!')
    assert(paused.hasTechDisclosure === true, 'Technical details disclosure must exist in frozen box!')
    if (capturePrefix) {
      await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, `${capturePrefix}_paused.png`) })
    }

    await page.click('#vidPlayReveal2Btn')
    await page.waitForSelector('#vidClip2Results:not([hidden])', { timeout: 30000 })
    await page.waitForFunction(() => window.__afterimageVideo?.revealDone === true, { timeout: 15000 })
    const score = await page.evaluate(() => window.__afterimageVideo.lastClip2Score)
    const resultsText = await page.locator('#vidClip2Results').textContent()
    const dec2Pts = await page.evaluate(() => ({
      pts0: window.__afterimageVideo.decoded2.sourceMediaTimes[0],
      missing: window.__afterimageVideo.decoded2.missingSourcePtsIndices.length,
    }))
    assert(dec2Pts.pts0 !== null && dec2Pts.missing === 0, `Clip 2 sourceMediaTimes missing! ${JSON.stringify(dec2Pts)}`)
    if (capturePrefix) {
      await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, `${capturePrefix}_revealed.png`) })
    }
    return { paused, score, resultsText }
  }

  // CHECK 3: Freeze crossing Clip 1 ONCE, verify Clip 1 inferred surface assumption is visible, then evaluate ALL 4 launches!
  await calibrateAndFreezeClip1(paths.cross1, { massKg: 1.0, use5thCheck: true })
  const clip1Check = await page.evaluate(() => ({
    sourcePts0NotNull: window.__afterimageVideo.decoded1.sourceMediaTimes[0] !== null,
    missingPts: window.__afterimageVideo.decoded1.missingSourcePtsIndices.length,
    assumptionVisible: !document.getElementById('vidAssumptionBox').hidden,
    inferredAssumption: window.__afterimageVideo.inferredAssumption,
  }))
  assert(clip1Check.sourcePts0NotNull === true && clip1Check.missingPts === 0, `Clip 1 frame 0 PTS must be verified! ${JSON.stringify(clip1Check)}`)
  assert(clip1Check.assumptionVisible === true && Boolean(clip1Check.inferredAssumption?.observed_slowdown_box), 'Clip 1 inferred assumption must be visible with observed slowdown span!')

  const rShowcase = await evaluateClip2(paths.cross2, { capturePrefix: 'showcase' })
  const rSlow = await evaluateClip2(paths.slow)
  const rFast = await evaluateClip2(paths.fast, { capturePrefix: 'fast_invalidated' })
  const rBypass = await evaluateClip2(paths.ctrl2)

  // Assert per-frame source PTS verified (sourceMediaTimes[0] !== null) + shared time mask across ALL 4 launches!
  for (const [name, r] of [['showcase', rShowcase], ['slow', rSlow], ['fast', rFast], ['bypass', rBypass]]) {
    assert(r.score.attempt_kind === 'blind_first_attempt', `${name} first attempt should be blind_first_attempt`)
    assert(r.score.launch_velocity_source === 'measured_prefix', `${name} should record measured_prefix velocity source`)
    const cn = r.score.common_samples
    assert(cn > 20, `${name} common_samples too small: ${cn}`)
    for (const s of r.score.scores) assert(s.overlap_samples === cn, `${name} ${s.backend} mask mismatch: ${s.overlap_samples} != ${cn}`)
    assert(r.score.baseline_clip1_replay_score?.overlap_samples === cn, `${name} Clip 1 replay mask mismatch!`)
    assert(r.score.native_revised_replay_score?.overlap_samples === cn, `${name} inferred patch replay mask mismatch!`)
    assert(Boolean(r.score.pre_reveal_recommendation?.primary_backend), `${name} missing pre_reveal_recommendation!`)
    assert(Boolean(r.score.lowest_overall_observed?.id), `${name} missing lowest_overall_observed!`)
  }

  // Assert fair single-screen ranking on 20%-faster launch:
  // Nominal exits validly (predicted_fall=true); analytical & neural_v6 invalidated; Nominal MUST NOT say "LOWEST VALID"!
  const fastByBk = Object.fromEntries(rFast.score.scores.map(s => [s.backend, s]))
  assert(fastByBk.nominal.physically_valid === true && fastByBk.nominal.predicted_fall === true, 'Fast nominal must preserve valid native fall!')
  assert(fastByBk.neural_v6.physically_valid === false && fastByBk.neural_v6.excluded_from_winner === true, 'Fast neural_v6 underground fall MUST be invalidated & excluded!')
  assert(fastByBk.analytical.physically_valid === false && fastByBk.analytical.excluded_from_winner === true, 'Fast analytical underground fall MUST be invalidated & excluded!')
  assert(rFast.score.best_primary_backend === 'nominal' && rFast.score.valid_primary_count === 1, 'Expected single valid primary nominal')
  assert(/ONLY VALID PRIMARY/.test(rFast.resultsText) && !/LOWEST VALID/.test(rFast.resultsText), `Fast nominal badge should be ONLY VALID PRIMARY, never LOWEST VALID! Text: ${rFast.resultsText}`)
  assert(/Falls off the table edge/i.test(rFast.paused.disagreementText) && /Stops on the table/i.test(rFast.paused.disagreementText), `Expected pre-reveal consequential disagreement card on fast! Got: ${rFast.paused.disagreementText}`)
  assert(rFast.score.lowest_overall_observed.id === 'native_revised_replay', `Fast lowest observed must be native_revised_replay! Got ${JSON.stringify(rFast.score.lowest_overall_observed)}`)
  assert(rFast.score.native_revised_replay_score.endpoint_err_m < 0.35, `Expected accurate inferred replay on fast, got ${rFast.score.native_revised_replay_score.endpoint_err_m}`)

  // CHECK 4: Editable surface assumption what-if on Bypass (AFTER reveal -> MUST be labelled POST-REVEAL WHAT-IF, NOT BLIND!)
  const bypassFirstDigest = rBypass.score.prediction_digest
  const bypassSha256 = rBypass.paused.contentSha256
  const bypassInferredErr = rBypass.score.native_revised_replay_score.endpoint_err_m
  assert(bypassInferredErr > 0.60, `Expected honest inferred-patch failure on bypass, got ${bypassInferredErr}`)
  await page.evaluate(() => { document.getElementById('vidAssumptionBox').open = true })
  await page.fill('#vidAsmZ0', '2.45')
  await page.dispatchEvent('#vidAsmZ0', 'input')
  await page.click('#vidAsmReplayBtn')
  await page.waitForSelector('#vidWhatIfResult:not([hidden])', { timeout: 15000 })
  const whatIfCheck = await page.evaluate(() => ({
    text: document.getElementById('vidWhatIfResult').textContent,
    wi: window.__afterimageVideo.whatIfReplay,
    inferredUnchanged: window.__afterimageVideo.inferredAssumption.box[2] < 2.0,
    firstReceiptVisible: !document.getElementById('vidFirstReceiptBox').hidden,
    firstReceiptText: document.getElementById('vidFirstReceiptBox').textContent,
  }))
  assert(/POST-REVEAL WHAT-IF \(NOT BLIND\)/i.test(whatIfCheck.text), `Post-reveal what-if must be clearly labelled! Got: ${whatIfCheck.text}`)
  assert(whatIfCheck.wi.edited_after_reveal === true && whatIfCheck.wi.is_blind_forecast === false, 'What-if flags wrong!')
  assert(whatIfCheck.wi.score.endpoint_err_m < 0.30, `Edited Z_min=2.45 should fix bypass what-if! Got ${whatIfCheck.wi.score.endpoint_err_m}`)
  assert(whatIfCheck.inferredUnchanged === true, 'Editing assumption must NOT overwrite inferredAssumption!')
  assert(whatIfCheck.firstReceiptVisible && whatIfCheck.firstReceiptText.includes(bypassFirstDigest.slice(0, 12)), 'First blind receipt must remain visible & preserved!')
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'bypass_edited_whatif.png') })

  // CHECK 5: Exact Codex post-reveal retry, RENAMED copy, EVIDENCE Clip 1 replay, and 3rd UNSEEN clip!
  // 5a) Reveal -> edit velocity -> freeze again WITHOUT reload
  await page.fill('#vidVx2', '4.10')
  await page.fill('#vidVz2', '-0.30')
  await page.click('#vidFreeze2Btn')
  await page.waitForFunction(
    prev => !window.__afterimageVideo?.busy && window.__afterimageVideo?.lastClip2Commit?.prediction_digest !== prev,
    bypassFirstDigest,
    { timeout: 25000 }
  )
  const retryCheck = await page.evaluate(() => ({
    frozenText: document.getElementById('vidClip2FrozenBox').textContent,
    commit: window.__afterimageVideo.lastClip2Commit.committed,
    firstReceiptVisible: !document.getElementById('vidFirstReceiptBox').hidden,
    firstReceiptText: document.getElementById('vidFirstReceiptBox').textContent,
  }))
  assert(retryCheck.commit.attempt_kind === 'exploratory_rerun', `Post-reveal retry MUST be exploratory_rerun! Got ${retryCheck.commit.attempt_kind}`)
  assert(retryCheck.commit.previewed_before_commit === true, 'Post-reveal retry MUST set previewed_before_commit=true!')
  assert(retryCheck.commit.launch_velocity_source === 'manual_override', 'Manual velocity MUST be recorded as manual_override!')
  assert(/EXPLORATORY RERUN \(NOT BLIND/i.test(retryCheck.frozenText) && !/BLIND FORECAST FROZEN/i.test(retryCheck.frozenText), `Retry text lied about blind status! ${retryCheck.frozenText}`)
  assert(retryCheck.firstReceiptVisible && retryCheck.firstReceiptText.includes(bypassFirstDigest.slice(0, 12)), 'Original first blind receipt was lost after retry!')
  await page.fill('#vidVx2', ''); await page.fill('#vidVz2', '')

  // 5b) Exact-byte RENAMED copy (renamed_copy.webm) of already-revealed ctrl2_synth.webm -> MUST match SHA-256 & stay exploratory!
  const renamedPath = join(OUT_DIR, 'renamed_copy.webm')
  copyFileSync(paths.ctrl2, renamedPath)
  await page.setInputFiles('#vidClip2Input', [])
  await page.setInputFiles('#vidClip2Input', renamedPath)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded2?.fileName === 'renamed_copy.webm')
  const renamedSha = await page.evaluate(() => window.__afterimageVideo.decoded2.contentSha256)
  assert(renamedSha === bypassSha256, `Renamed copy must produce identical byte SHA-256! ${renamedSha} != ${bypassSha256}`)
  const reselectInfo = await page.locator('#vidRelease2Info').textContent()
  assert(/ALREADY EXPOSED IN THIS SESSION/i.test(reselectInfo), `Renamed exposed copy must warn! Got: ${reselectInfo}`)
  await page.click('#vidFreeze2Btn')
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.lastClip2Commit?.committed?.recording_content_sha256 === window.__afterimageVideo?.decoded2?.contentSha256, { timeout: 25000 })
  const renamedCheck = await page.evaluate(() => ({
    commit: window.__afterimageVideo.lastClip2Commit.committed,
    frozenText: document.getElementById('vidClip2FrozenBox').textContent,
    firstReceiptText: document.getElementById('vidFirstReceiptBox').textContent,
  }))
  assert(renamedCheck.commit.attempt_kind === 'exploratory_rerun' && renamedCheck.commit.previewed_before_commit === true, `Renamed copy bypassed blind check! ${JSON.stringify(renamedCheck.commit.attempt_kind)}`)
  assert(renamedCheck.commit.edited_assumption?.edited_after_reveal === true, 'Edited assumption on renamed exposed clip must stay edited_after_reveal=true!')
  assert(renamedCheck.firstReceiptText.includes(bypassFirstDigest.slice(0, 12)), 'Renamed copy must preserve original first blind receipt!')

  // 5c) Loading Clip 1 itself (cross1_synth.webm) as Clip 2 -> MUST be refused as blind & labelled IN-SAMPLE RECONSTRUCTION!
  await page.setInputFiles('#vidClip2Input', [])
  await page.setInputFiles('#vidClip2Input', paths.cross1)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded2?.fileName === 'cross1_synth.webm')
  const demoInfo = await page.locator('#vidRelease2Info').textContent()
  assert(/ALREADY IN CLIP 1 EVIDENCE/i.test(demoInfo), `Clip 1 loaded as Clip 2 must warn! Got: ${demoInfo}`)
  await page.click('#vidFreeze2Btn')
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.lastClip2Commit?.committed?.is_in_evidence === true, { timeout: 25000 })
  const demoCheck = await page.evaluate(() => ({
    commit: window.__afterimageVideo.lastClip2Commit.committed,
    frozenText: document.getElementById('vidClip2FrozenBox').textContent,
  }))
  assert(demoCheck.commit.attempt_kind === 'evidence_reconstruction' && demoCheck.commit.is_in_evidence === true && demoCheck.commit.previewed_before_commit === true, `Clip 1 as Clip 2 must be evidence_reconstruction! Got ${demoCheck.commit.attempt_kind}`)
  assert(/IN-SAMPLE RECONSTRUCTION/i.test(demoCheck.frozenText) && !/BLIND FORECAST FROZEN/i.test(demoCheck.frozenText), `Clip 1 replay lied about blind status! ${demoCheck.frozenText}`)

  // 5d) Freeze edited surface assumption for a GENUINELY NEW unseen 3rd clip (ctrl1_synth.webm) -> MUST be blind_first_attempt with pre-reveal frozen edit!
  await page.click('#vidAsmFreezeBtn')
  await page.waitForSelector('#vidAsmFreezeNote:not([hidden])')
  const rThirdNew = await evaluateClip2(paths.ctrl1)
  assert(rThirdNew.score.attempt_kind === 'blind_first_attempt' && rThirdNew.score.previewed_before_commit === false, `New unseen 3rd clip must be blind_first_attempt! Got ${rThirdNew.score.attempt_kind}`)
  assert(rThirdNew.score.edited_assumption_replay_score && rThirdNew.score.edited_assumption_replay_score.edited_after_reveal === false, 'Frozen edited assumption on unseen 3rd clip must be pre-reveal!')
  await page.click('#vidAsmResetBtn')
  const resetZ0 = await page.inputValue('#vidAsmZ0')
  assert(Number(resetZ0) < 2.0, `Reset must restore inferred Z_min, got ${resetZ0}`)

  // CHECK 6: Stale setup invalidation when changing source category after freezing Clip 1!
  await page.evaluate(() => { document.getElementById('vidSetupDetails').open = true })
  await page.selectOption('#vidSourceKind', 'recorded_video_homography')
  const invalidatedFrozen = await page.evaluate(() => window.__afterimageVideo.frozen === null)
  assert(invalidatedFrozen === true, 'Changing source category after freeze MUST invalidate stale frozen state!')
  await page.selectOption('#vidSourceKind', 'synthetic_video_integration')

  // CHECK 7: Out-of-envelope mass (0.08 kg) -> honest neural_v6 ABSTAINED without auto-rescaling + UNCHECKED label
  const lightSum = await calibrateAndFreezeClip1(paths.ctrl1, { massKg: 0.08, use5thCheck: false })
  assert(/Physical calibration UNCHECKED/i.test(lightSum), 'Expected UNCHECKED warning')
  const lightEval = await evaluateClip2(paths.slow)
  const lightV6 = lightEval.score.scores.find(s => s.backend === 'neural_v6')
  assert(lightV6.abstained === true && lightV6.fallback_only === true, '0.08 kg mass MUST cause neural_v6 abstention!')

  assert(errors.length === 0, `Uncaught page errors: ${errors.join('; ')}`)

  const fmtRun = r => ({
    attempt_kind: r.score.attempt_kind,
    launch_velocity_source: r.score.launch_velocity_source,
    frozen_v0: r.paused.frozenV0,
    cutoff_s: r.paused.cutoffS,
    common_samples: r.score.common_samples,
    common_interval_s: r.score.common_interval_s,
    pre_reveal_primary: r.score.pre_reveal_recommendation?.primary_backend,
    best_primary: r.score.best_primary_backend,
    lowest_overall_observed: r.score.lowest_overall_observed,
    scores: r.score.scores.map(s => ({
      backend: s.backend,
      valid: s.physically_valid,
      fall: s.predicted_fall,
      abstained: s.abstained,
      inv_t: s.first_invalid_time_s,
      inv_code: s.invalidity_code,
      end_m: s.endpoint_err_m,
      mean_m: s.mean_traj_err_m,
      raw_end_m: s.raw_endpoint_err_m,
      n: s.overlap_samples,
    })),
    clip1_replay: r.score.baseline_clip1_replay_score,
    native_revised_replay: r.score.native_revised_replay_score,
  })

  const summary = {
    label: 'Synthetic video integration test — NOT physical validation',
    prefix_invariance_8_mutations_identical: true,
    late_seed_rejected: lateSeedRejected,
    missing_launch_pts_rejected: missingPtsRejected,
    real_10fps_importer_check: tenFpsCheck,
    clip1_pts_and_assumption_check: clip1Check,
    degenerate_quad_rejected: badQuadErr.trim(),
    wrong_5th_mark_rejected: bad5thErr.trim(),
    occluded_track_rejected: occErr.trim(),
    post_reveal_retry_marked_exploratory: retryCheck.commit.attempt_kind === 'exploratory_rerun' && retryCheck.commit.previewed_before_commit === true,
    renamed_copy_matched_sha256_and_exploratory: renamedSha === bypassSha256 && renamedCheck.commit.attempt_kind === 'exploratory_rerun',
    evidence_clip1_as_clip2_marked_reconstruction: demoCheck.commit.attempt_kind === 'evidence_reconstruction' && demoCheck.commit.is_in_evidence === true,
    third_unseen_clip_blind_with_frozen_edit: rThirdNew.score.attempt_kind === 'blind_first_attempt' && rThirdNew.score.edited_assumption_replay_score?.edited_after_reveal === false,
    fast_prereveal_disagreement_shown: /Falls off the table edge/i.test(rFast.paused.disagreementText) && /Stops on the table/i.test(rFast.paused.disagreementText),
    bypass_post_reveal_whatif_check: {
      inferred_auto_err_m: bypassInferredErr,
      edited_zmin_245_err_m: whatIfCheck.wi.score.endpoint_err_m,
      is_blind_forecast: whatIfCheck.wi.is_blind_forecast,
      edited_after_reveal: whatIfCheck.wi.edited_after_reveal,
      inferred_preserved: whatIfCheck.inferredUnchanged,
    },
    stale_setup_invalidated_on_source_change: invalidatedFrozen,
    out_of_envelope_mass_0_08kg_abstained: lightV6.abstained,
    four_launch_suite_after_crossing_clip1: {
      showcase: fmtRun(rShowcase),
      slower_20pct: fmtRun(rSlow),
      faster_20pct: fmtRun(rFast),
      bypass_misses_strip: fmtRun(rBypass),
    },
  }
  writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2))
  console.log('WORKSPACE VIDEO INTEGRATION TEST PASSED:')
  console.log(JSON.stringify(summary, null, 2))
} finally {
  await browser.close()
  child.kill()
}
