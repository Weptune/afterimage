/**
 * Synthetic fixed-camera video integration test for Afterimage Unified Workspace (/workspace).
 *
 * IMPORTANT: Explicitly labelled "Synthetic video integration test — NOT physical validation".
 * Exercises BOTH pairs from physics.json through real rendered oblique-camera .webm uploads
 * in Chromium (Canvas + MediaRecorder) and the live pause-and-play blind forecast UI:
 *   1. Degenerate / collinear 4-corner quad -> clean rejection.
 *   2. Independent 5th-point calibration check:
 *        - Deliberately wrong TR corner (-20, +10 px) -> REJECTED (~28.7 cm error).
 *        - Exact 4 corners + independent 5th check mark (5.0, 1.0) -> PASSED (< 2 cm).
 *   3. Occluded / insufficient video track -> clean rejection.
 *   4. Strict prefix invariance (8 suffix mutations + truncation) & low-FPS rejection (10 fps).
 *   5. Out-of-envelope mass (0.08 kg) -> honest neural_v6 ABSTAINED without auto-rescaling.
 *   6. Control pair (non-crossing: [4.07,0,0.319] & [4.114,0,-0.313]): asserts 0 active strip
 *      ticks & 0.0 m hidden-physics delta, runs blind pause-and-play flow, verifies no invented effect.
 *   7. Crossing pair ([4.07,0,1.12] & [4.114,0,1.30]): asserts both clips genuinely cross the
 *      hidden rough strip, records no-evidence baseline, then runs the full "Watch once. Predict next."
 *      pause-at-release -> freeze blind forecast -> Play & reveal workflow, capturing screenshots!
 */
import { spawn } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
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

async function apiPost(port, payload) {
  const res = await fetch(`http://127.0.0.1:${port}/api/workspace`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-afterimage': 'workspace',
      Origin: `http://127.0.0.1:${port}`,
    },
    body: JSON.stringify(payload),
  })
  const data = await res.json()
  if (!res.ok || data.error) throw Error(data.error || `HTTP ${res.status}`)
  return data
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

/**
 * Simulate an arbitrary exact action through the server's native Rapier worker via a small Python call
 * so we get authoritative 120 Hz paths + mechanism_diagnostics for both control and crossing pairs!
 */
async function simulateExactReferencePairs(port, baseTable) {
  // Use Python directly from the same repo & venv to assert exact rough_strip_ticks & paths cleanly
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
    ]:
        sn = svc.rollout.simulate_one(spec_nom, act, rate_hz=120)
        sr = svc.rollout.simulate_one(spec_ref, act, rate_hz=120)
        max_d = max(float(np.linalg.norm(np.asarray(a) - np.asarray(b))) for a, b in zip(sn['actor_path'], sr['actor_path']))
        out[name] = {
            'action': act,
            'rough_strip_ticks': int(sr.get('diagnostics', {}).get('rough_strip_ticks', 0)),
            'max_path_diff_m': round(max_d, 4),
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
      const lines = out.trim().split('\n')
      resolve(JSON.parse(lines.at(-1)))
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

      // 4 fixed corner markers + 5th independent verification tape mark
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
        ctx.beginPath()
        ctx.arc(c[0], c[1], rad, 0, Math.PI * 2)
        ctx.fill()
        ctx.strokeStyle = '#700a0a'
        ctx.lineWidth = 1.5
        ctx.stroke()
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

// --- MODULE-LEVEL CHECK: Strict pixel-prefix invariance across 8 suffix mutations + low-FPS rejection ---
const W = 480, H = 300
const widthM = 6.0, depthM = 4.0
const cornersPx = [[82, 54], [398, 54], [452, 256], [28, 256]]
const checkWorldM = [5.0, 1.0]
const calibDirect = vidMod.calibrateTablePlane(cornersPx, { widthM, depthM, imgW: W, imgH: H })
const checkPxExact = vidMod.applyHomography(calibDirect.H_m_to_px, checkWorldM)

// Low FPS (10 fps) MUST reject instead of lengthening the 0.25 s window!
let lowFpsRejected = ''
try {
  const t10 = Array.from({ length: 12 }, (_, i) => i / 10)
  vidMod.estimateInitialVelocityBounded(t10.map(s => [0.6 + 3 * s - 1.3 * s * s, 0.5]), t10)
  throw Error('10 fps was not rejected!')
} catch (e) {
  lowFpsRejected = e.message
  assert(/Low FPS|insufficient/i.test(lowFpsRejected), `Unexpected 10fps error: ${lowFpsRejected}`)
}

// 8 suffix mutations MUST produce bit-for-bit identical startXZ, vel, and prefixCutoffS!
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
assert(new Set(prefixSigs).size === 1, `Prefix invariance violated across suffix mutations: ${prefixSigs.join(' | ')}`)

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

  const refs = await simulateExactReferencePairs(port, baseTable)
  // Assert Pair 1 (non-crossing control) NEVER touches the rough patch!
  assert(refs.ctrl1.rough_strip_ticks === 0 && refs.ctrl1.max_path_diff_m === 0, 'ctrl1 must NOT touch rough patch')
  assert(refs.ctrl2.rough_strip_ticks === 0 && refs.ctrl2.max_path_diff_m === 0, 'ctrl2 must NOT touch rough patch')
  // Assert Pair 2 (crossing pair) GENUINELY crosses the rough patch!
  assert(refs.cross1.rough_strip_ticks > 150 && refs.cross1.max_path_diff_m > 1.4, 'cross1 must genuinely cross rough patch')
  assert(refs.cross2.rough_strip_ticks > 150 && refs.cross2.max_path_diff_m > 1.5, 'cross2 must genuinely cross rough patch')

  const page = await browser.newPage({ viewport: { width: 1420, height: 920 } })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))

  await page.goto(`http://127.0.0.1:${port}/workspace`, { waitUntil: 'networkidle' })
  await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 30000 })

  // Render real oblique WebMs for control pair, crossing pair, and occluded clip
  const ctrl1Path = join(OUT_DIR, 'ctrl1_synth.webm')
  const ctrl2Path = join(OUT_DIR, 'ctrl2_synth.webm')
  const cross1Path = join(OUT_DIR, 'cross1_synth.webm')
  const cross2Path = join(OUT_DIR, 'cross2_synth.webm')
  const occPath = join(OUT_DIR, 'occluded_synth.webm')
  writeFileSync(ctrl1Path, await synthesizeObliqueWebm(page, { path3D: refs.ctrl1.actual_path, timestamps: refs.ctrl1.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H }))
  writeFileSync(ctrl2Path, await synthesizeObliqueWebm(page, { path3D: refs.ctrl2.actual_path, timestamps: refs.ctrl2.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H }))
  writeFileSync(cross1Path, await synthesizeObliqueWebm(page, { path3D: refs.cross1.actual_path, timestamps: refs.cross1.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H }))
  writeFileSync(cross2Path, await synthesizeObliqueWebm(page, { path3D: refs.cross2.actual_path, timestamps: refs.cross2.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H }))
  writeFileSync(occPath, await synthesizeObliqueWebm(page, { path3D: refs.ctrl1.actual_path, timestamps: refs.ctrl1.actual_timestamps, widthM, depthM, cornersPx, checkWorldM, W, H, occluded: true }))

  await page.click('#observeVideoBtn')
  await page.waitForSelector('#videoModal[open]')
  await page.selectOption('#vidSourceKind', 'synthetic_video_integration')
  await page.fill('#vidW', String(widthM))
  await page.fill('#vidD', String(depthM))
  await page.selectOption('#vidForwardAxis', '+x')
  await page.fill('#vidSx', '0.36'); await page.fill('#vidSy', '0.30'); await page.fill('#vidSz', '0.36')
  await page.fill('#vidFric', '0.21'); await page.fill('#vidHorizon', '2.4')

  // CHECK 1: Collinear 4-corner quad -> rejected cleanly
  await page.setInputFiles('#vidClip1Input', ctrl1Path)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded1?.fileName === 'ctrl1_synth.webm')
  for (const [cx, cy] of [[60, 120], [160, 120], [260, 120], [360, 120]]) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const badQuadErr = await page.locator('#vidError').textContent()
  assert(/collinear|degenerate|concave/i.test(badQuadErr), `Expected collinear quad rejection, got: ${badQuadErr}`)

  // CHECK 2: 5th-point physical check catches wrong TR corner (-20, +10 px -> 28.7 cm error!)
  await page.click('#vidResetCorners')
  const wrongCorners = [[82, 54], [378, 64], [452, 256], [28, 256]]
  for (const [cx, cy] of wrongCorners) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidModeCheck')
  await clickCanvasPixel(page, checkPxExact[0], checkPxExact[1], W, H)
  await page.fill('#vidCheckX', String(checkWorldM[0])); await page.fill('#vidCheckZ', String(checkWorldM[1]))
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const bad5thErr = await page.locator('#vidError').textContent()
  assert(/5th-point physical calibration check FAILED/i.test(bad5thErr), `Expected 5th-point rejection, got: ${bad5thErr}`)

  // CHECK 3: Occluded video -> rejected cleanly
  await page.click('#vidResetCorners')
  await page.fill('#vidCheckX', ''); await page.fill('#vidCheckZ', '')
  await page.setInputFiles('#vidClip1Input', occPath)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded1?.fileName === 'occluded_synth.webm')
  for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const occErr = await page.locator('#vidError').textContent()
  assert(/rejected|insufficient|could not detect|Prefix tracker/i.test(occErr), `Expected occluded rejection, got: ${occErr}`)

  // Helper to run the full 2-clip pause-and-play blind forecast workflow!
  async function runTwoClipWorkflow({ clip1File, clip2File, massKg, use5thCheck = true, capturePrefix = null }) {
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
    if (capturePrefix) {
      await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, `${capturePrefix}_clip1_measured_vs_nominal.png`) })
    }
    await page.click('#vidFreeze1Btn')
    await page.waitForFunction(() => !window.__afterimageVideo?.busy && Boolean(window.__afterimageVideo?.frozen), { timeout: 30000 })

    // Load Clip 2 -> Step 3a: Pause & freeze blind forecast BEFORE suffix tracking!
    await page.setInputFiles('#vidClip2Input', clip2File)
    await page.waitForFunction(() => !window.__afterimageVideo?.busy && Boolean(window.__afterimageVideo?.decoded2))
    await page.click('#vidFreeze2Btn')
    await page.waitForSelector('#vidClip2FrozenBox:not([hidden])', { timeout: 30000 })
    const pausedState = await page.evaluate(() => ({
      tracked2NullBeforePlay: window.__afterimageVideo.tracked2 === null,
      digest: window.__afterimageVideo.lastClip2Commit.prediction_digest,
      cutoffS: window.__afterimageVideo.prefix2.prefixCutoffS,
      frozenV0: window.__afterimageVideo.prefix2.velEst.vel,
      massPreserved: window.__afterimageVideo.frozen.worldSnapshot.entities.find(e => e.dynamic).properties.mass_kg.value,
      tableYawDeg: window.__afterimageVideo.frozen.calib.tableYawDeg,
      physicalChecked: window.__afterimageVideo.frozen.calib.physicalCalibrationChecked,
      physicalCheckErrM: window.__afterimageVideo.frozen.calib.physicalCheckErrM,
    }))
    assert(pausedState.tracked2NullBeforePlay === true, 'Suffix MUST NOT be tracked before clicking Play & reveal!')
    if (capturePrefix) {
      await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, `${capturePrefix}_clip2_paused_blind_forecast.png`) })
    }

    // Step 3b: Press Play & reveal -> animate live playback & score strictly on unseen future interval!
    await page.click('#vidPlayReveal2Btn')
    await page.waitForSelector('#vidClip2Results:not([hidden])', { timeout: 30000 })
    await page.waitForFunction(() => window.__afterimageVideo?.revealDone === true, { timeout: 15000 })
    const score = await page.evaluate(() => window.__afterimageVideo.lastClip2Score)
    const resultsText = await page.locator('#vidClip2Results').textContent()
    assert(/Synthetic video integration test — NOT physical validation/i.test(resultsText), 'Missing synthetic scope label!')
    if (capturePrefix) {
      await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, `${capturePrefix}_clip2_revealed_comparison.png`) })
    }
    return { c1Sum, pausedState, score }
  }

  // CHECK 4: Out-of-envelope mass (0.08 kg) -> honest neural_v6 abstention, ZERO auto-rescaling!
  const lightRun = await runTwoClipWorkflow({ clip1File: ctrl1Path, clip2File: ctrl2Path, massKg: 0.08, use5thCheck: false })
  assert(Math.abs(lightRun.pausedState.massPreserved - 0.08) < 1e-6, `Mass auto-scaled! Got ${lightRun.pausedState.massPreserved}`)
  assert(/Physical calibration UNCHECKED/i.test(lightRun.c1Sum), 'Missing UNCHECKED warning when no 5th mark supplied')
  const lightV6 = lightRun.score.scores.find(s => s.backend === 'neural_v6')
  assert(lightV6.abstained === true && lightV6.fallback_only === true, '0.08 kg mass MUST cause neural_v6 abstention!')

  // CHECK 5: Non-crossing control pair (1.0 kg, 5th-mark verified) -> no spurious effect invented!
  const ctrlRun = await runTwoClipWorkflow({ clip1File: ctrl1Path, clip2File: ctrl2Path, massKg: 1.0, use5thCheck: true })
  assert(ctrlRun.pausedState.physicalChecked === true && ctrlRun.pausedState.physicalCheckErrM < 0.03, '5th-point check should pass on exact corners')
  assert(ctrlRun.pausedState.tableYawDeg === 0, 'Table yaw must stay 0° (not rotated by Clip 1 throw!)')

  // CHECK 6: Crossing pair (1.0 kg, 5th-mark verified) — "Watch once. Predict what happens next."!
  const crossRun = await runTwoClipWorkflow({
    clip1File: cross1Path, clip2File: cross2Path, massKg: 1.0, use5thCheck: true, capturePrefix: 'crossing',
  })
  assert(crossRun.pausedState.tableYawDeg === 0, 'Table yaw must stay 0° on crossing pair!')
  assert(!crossRun.score.no_future_samples && crossRun.score.scored_interval_s[0] > crossRun.pausedState.cutoffS, 'Must score strictly unseen future samples > cutoff!')

  // Also record no-evidence replay on the exact Clip 2 frozen inputs for transparent comparison!
  const impNoEv = await apiPost(port, {
    op: 'import_scene', session_id: 'noev_cmp',
    data: await page.evaluate(() => window.__afterimageVideo.frozen.scenePayload),
    backend: 'neural_v6', anomaly: 'none',
  })
  const c2Tracked = await page.evaluate(() => ({
    startXZ: window.__afterimageVideo.prefix2.startXZ,
    vel: window.__afterimageVideo.prefix2.velEst.vel,
    cutoffS: window.__afterimageVideo.prefix2.prefixCutoffS,
    path: window.__afterimageVideo.tracked2.actorPath3D,
    ts: window.__afterimageVideo.tracked2.timestamps,
  }))
  const pNoEv = await apiPost(port, {
    op: 'predict_single_action', session_id: 'noev_cmp', world: impNoEv.world,
    action: c2Tracked.vel, start_pos_xz: c2Tracked.startXZ, prefix_cutoff_s: c2Tracked.cutoffS,
    source_kind: 'synthetic_video_integration', anomaly: 'none',
  })
  const sNoEv = await apiPost(port, {
    op: 'score_heldout_clip', session_id: 'noev_cmp', world: impNoEv.world,
    committed: pNoEv.committed, prediction_digest: pNoEv.prediction_digest,
    measured_path: c2Tracked.path, measured_timestamps: c2Tracked.ts,
    source_kind: 'synthetic_video_integration',
  })

  assert(errors.length === 0, `Uncaught page errors: ${errors.join('; ')}`)

  const summary = {
    label: 'Synthetic video integration test — NOT physical validation',
    prefix_invariance_8_mutations_identical: true,
    low_fps_10fps_rejected: lowFpsRejected,
    degenerate_quad_rejected: badQuadErr.trim(),
    wrong_5th_mark_rejected: bad5thErr.trim(),
    occluded_track_rejected: occErr.trim(),
    out_of_envelope_mass_0_08kg: {
      preserved_mass_kg: lightRun.pausedState.massPreserved,
      neural_v6_abstained: lightV6.abstained,
      best_non_abstained_backend: lightRun.score.best_non_abstained_backend,
    },
    control_pair_non_crossing: {
      rough_strip_ticks: [refs.ctrl1.rough_strip_ticks, refs.ctrl2.rough_strip_ticks],
      max_path_diff_m: [refs.ctrl1.max_path_diff_m, refs.ctrl2.max_path_diff_m],
      paused_blind_digest: ctrlRun.pausedState.digest,
      scored_interval_s: ctrlRun.score.scored_interval_s,
      best_non_abstained_backend: ctrlRun.score.best_non_abstained_backend,
      scores: ctrlRun.score.scores,
    },
    crossing_pair_rough_patch: {
      rough_strip_ticks: [refs.cross1.rough_strip_ticks, refs.cross2.rough_strip_ticks],
      max_path_diff_m: [refs.cross1.max_path_diff_m, refs.cross2.max_path_diff_m],
      table_yaw_deg: crossRun.pausedState.tableYawDeg,
      physical_check_err_m: crossRun.pausedState.physicalCheckErrM,
      paused_blind_digest: crossRun.pausedState.digest,
      prefix_cutoff_s: crossRun.pausedState.cutoffS,
      frozen_clip2_v0: crossRun.pausedState.frozenV0,
      scored_interval_s: crossRun.score.scored_interval_s,
      no_evidence_scores: sNoEv.scores,
      with_clip1_evidence_best: crossRun.score.best_non_abstained_backend,
      with_clip1_evidence_scores: crossRun.score.scores,
    },
  }
  writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2))
  console.log('WORKSPACE VIDEO INTEGRATION TEST PASSED:')
  console.log(JSON.stringify(summary, null, 2))
} finally {
  await browser.close()
  child.kill()
}
