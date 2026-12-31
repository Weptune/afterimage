/**
 * Synthetic fixed-camera video integration test for Afterimage Unified Workspace (/workspace).
 *
 * IMPORTANT: Explicitly labelled "Synthetic video integration test — NOT physical validation".
 * Synthesizes real oblique-camera .webm videos from native Rapier ground-truth trajectories
 * inside Chromium (Canvas + MediaRecorder), then drives the real /workspace video modal UI:
 *   1. Degenerate / collinear 4-corner calibration quad -> clean rejection.
 *   2. Occluded / insufficient video track -> clean rejection.
 *   3. Out-of-envelope mass (0.08 kg) -> honest neural_v6 abstention (ZERO auto-rescaling).
 *   4. Full 2-clip fixed-camera workflow:
 *        Clip 1 calibrated -> tracked via track.js -> Measured vs Nominal overlay on source video ->
 *        applied & frozen -> held-out Clip 2 tracked through locked homography ->
 *        bounded early-window v0 committed via predict_single_action BEFORE reading outcome ->
 *        scored via score_heldout_clip comparing nominal, analytical, and neural_v6.
 */
import { spawn } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const HERE = dirname(fileURLToPath(import.meta.url))
const OUT_DIR = join(HERE, 'test-output', 'workspace-video-e2e')
mkdirSync(OUT_DIR, { recursive: true })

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

/**
 * Click a normalized video pixel coordinate (vx, vy) on #vidCanvas cleanly using its DOM rect.
 */
async function clickCanvasPixel(page, vx, vy, vidW, vidH) {
  const box = await page.locator('#vidCanvas').boundingBox()
  assert(box && box.width > 10 && box.height > 10, '#vidCanvas boundingBox missing')
  const cx = box.x + (vx / vidW) * box.width
  const cy = box.y + (vy / vidH) * box.height
  await page.mouse.click(cx, cy)
}

/**
 * Record a synthetic oblique-camera .webm clip directly inside Chromium from a 3D Rapier path!
 */
async function synthesizeObliqueWebm(page, { path3D, timestamps, widthM, depthM, cornersPx, W = 480, H = 300, fps = 30, occluded = false }) {
  const b64 = await page.evaluate(async ({ path3D, timestamps, widthM, depthM, cornersPx, W, H, fps, occluded }) => {
    // Solve 3x3 homography dst(m) -> src(px) via Gaussian elimination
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
    const nFrames = Math.floor(dur * fps) + 1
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

    const drawFrame = (idx, elapsedS) => {
      // Static fixed-camera background + oblique flat wooden tabletop
      ctx.fillStyle = '#202b33'
      ctx.fillRect(0, 0, W, H)

      ctx.fillStyle = '#d8ccb8'
      ctx.beginPath()
      cornersPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
      ctx.closePath()
      ctx.fill()

      // Subtle perspective grid lines on the flat table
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

      // 4 fixed corner markers
      for (const [cx, cy] of cornersPx) {
        ctx.fillStyle = '#111111'
        ctx.fillRect(cx - 4, cy - 4, 8, 8)
      }

      // Draw high-contrast sliding crimson puck/box unless occluded!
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
  }, { path3D, timestamps, widthM, depthM, cornersPx, W, H, fps, occluded })
  return Buffer.from(b64, 'base64')
}

const { child, port } = await startServer()
const browser = await chromium.launch({ headless: true })

try {
  // 1. Obtain genuine native Rapier trajectories for Clip 1 & Clip 2 on a 6.0 x 4.0 m flat table under hidden rough_patch!
  const widthM = 6.0, depthM = 4.0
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
  const impRef = await apiPost(port, { op: 'import_scene', session_id: 'synth_gen', data: baseTable, backend: 'nominal', anomaly: 'rough_patch' })
  // Pick two distinct actions from the bank that stay cleanly inside [0.3, 5.7] x [0.3, 3.7] under nominal & rough_patch!
  const safeRoutes = impRef.routes.filter(r => {
    const end = r.path.at(-1)
    const spd = Math.hypot(r.action[0], r.action[2])
    return !r.floor_exit && spd >= 2.8 && spd <= 5.2 && end[0] >= 2.0 && end[0] <= 5.4 && end[2] >= 0.6 && end[2] <= 3.4
  })
  assert(safeRoutes.length >= 2, `Need >= 2 safe tabletop routes, got ${safeRoutes.length}`)
  const rClip1 = safeRoutes.find(r => r.action[2] > 0.15) || safeRoutes[0]
  const rClip2 = safeRoutes.find(r => r.id !== rClip1.id && Math.abs(r.action[2] - rClip1.action[2]) > 0.35) || safeRoutes[1]

  const v1 = await apiPost(port, {
    op: 'verify', session_id: 'synth_gen', world: impRef.world, backend: 'nominal', anomaly: 'rough_patch', reference: true,
    ticket: { action_id: rClip1.id, action: rClip1.action, bound_digest: impRef.bound_digest },
  })
  const v2 = await apiPost(port, {
    op: 'verify', session_id: 'synth_gen', world: impRef.world, backend: 'nominal', anomaly: 'rough_patch', reference: true,
    ticket: { action_id: rClip2.id, action: rClip2.action, bound_digest: impRef.bound_digest },
  })

  // Realistic oblique camera perspective quad inside 480x300 frame (TL, TR, BR, BL)
  const W = 480, H = 300
  const cornersPx = [[82, 54], [398, 54], [452, 256], [28, 256]]

  const page = await browser.newPage({ viewport: { width: 1420, height: 920 } })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))

  await page.goto(`http://127.0.0.1:${port}/workspace`, { waitUntil: 'networkidle' })
  await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 30000 })

  // Synthesize the three real WebM video files locally under sandbox/test-output/workspace-video-e2e/
  const clip1Buf = await synthesizeObliqueWebm(page, { path3D: v1.actual_path, timestamps: v1.actual_timestamps, widthM, depthM, cornersPx, W, H })
  const clip2Buf = await synthesizeObliqueWebm(page, { path3D: v2.actual_path, timestamps: v2.actual_timestamps, widthM, depthM, cornersPx, W, H })
  const occBuf = await synthesizeObliqueWebm(page, { path3D: v1.actual_path, timestamps: v1.actual_timestamps, widthM, depthM, cornersPx, W, H, occluded: true })

  const clip1Path = join(OUT_DIR, 'clip1_synth.webm')
  const clip2Path = join(OUT_DIR, 'clip2_synth.webm')
  const occPath = join(OUT_DIR, 'clip_occluded_synth.webm')
  writeFileSync(clip1Path, clip1Buf)
  writeFileSync(clip2Path, clip2Buf)
  writeFileSync(occPath, occBuf)

  // Open the Fixed-Camera Video Observation modal
  await page.click('#observeVideoBtn')
  await page.waitForSelector('#videoModal[open]')
  await page.selectOption('#vidSourceKind', 'synthetic_video_integration')
  await page.fill('#vidW', String(widthM))
  await page.fill('#vidD', String(depthM))
  await page.fill('#vidSx', '0.36')
  await page.fill('#vidSy', '0.30')
  await page.fill('#vidSz', '0.36')
  await page.fill('#vidFric', '0.21')

  // --- CHECK 1: Degenerate / collinear 4-corner quad MUST be rejected cleanly! ---
  await page.setInputFiles('#vidClip1Input', clip1Path)
  await page.waitForFunction(() => Boolean(window.__afterimageVideo?.decoded1))
  for (const [cx, cy] of [[60, 120], [160, 120], [260, 120], [360, 120]]) {
    await clickCanvasPixel(page, cx, cy, W, H)
  }
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const badQuadErr = await page.locator('#vidError').textContent()
  assert(/collinear|degenerate|concave/i.test(badQuadErr), `Expected collinear quad rejection, got: ${badQuadErr}`)

  // --- CHECK 2: Occluded / insufficient video track MUST be rejected cleanly! ---
  await page.click('#vidResetCorners')
  await page.setInputFiles('#vidClip1Input', occPath)
  await page.waitForFunction(() => window.__afterimageVideo?.decoded1?.fileName === 'clip_occluded_synth.webm')
  for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidError:not([hidden])')
  const occErr = await page.locator('#vidError').textContent()
  assert(/rejected|insufficient|could not detect|barely moved/i.test(occErr), `Expected occluded track rejection, got: ${occErr}`)

  // --- CHECK 3: Out-of-envelope mass (0.08 kg) -> honest neural_v6 ABSTAINED without auto-rescaling! ---
  await page.click('#vidResetCorners')
  await page.fill('#vidMass', '0.08')
  await page.setInputFiles('#vidClip1Input', clip1Path)
  await page.waitForFunction(() => window.__afterimageVideo?.decoded1?.fileName === 'clip1_synth.webm')
  for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidClip1Summary:not([hidden])', { timeout: 25000 })
  const lightSum = await page.locator('#vidClip1Summary').textContent()
  assert(/FROZEN v6 WILL ABSTAIN/i.test(lightSum) && /not auto-scaled/i.test(lightSum), `Expected honest v6 abstention audit, got: ${lightSum}`)
  await page.click('#vidFreeze1Btn')
  await page.waitForFunction(() => Boolean(window.__afterimageVideo?.frozen), { timeout: 30000 })
  const frozenLightMass = await page.evaluate(() => window.__afterimageVideo.frozen.worldSnapshot.entities.find(e => e.dynamic).properties.mass_kg.value)
  assert(Math.abs(frozenLightMass - 0.08) < 1e-6, `Mass must NEVER be auto-scaled! Expected 0.08, got ${frozenLightMass}`)

  await page.setInputFiles('#vidClip2Input', clip2Path)
  await page.waitForFunction(() => Boolean(window.__afterimageVideo?.decoded2))
  await page.click('#vidEval2Btn')
  await page.waitForSelector('#vidClip2Results:not([hidden])', { timeout: 30000 })
  const lightRes = await page.evaluate(() => window.__afterimageVideo.lastClip2Score)
  const lightV6 = lightRes.scores.find(s => s.backend === 'neural_v6')
  assert(lightV6.abstained === true && lightV6.fallback_only === true, '0.08 kg mass MUST cause neural_v6 abstention on Clip 2!')
  assert(lightRes.best_non_abstained_backend === 'nominal' || lightRes.best_non_abstained_backend === 'analytical', 'Winner must come from non-abstained backends!')

  // --- CHECK 4: Full in-envelope 2-clip fixed-camera workflow (1.0 kg Box, bounded early-window v0) ---
  await page.click('#vidResetCorners')
  await page.fill('#vidMass', '1.0')
  await page.setInputFiles('#vidClip1Input', [])
  await page.setInputFiles('#vidClip1Input', clip1Path)
  await page.waitForFunction(() => !window.__afterimageVideo?.busy && window.__afterimageVideo?.decoded1?.fileName === 'clip1_synth.webm')
  for (const [cx, cy] of cornersPx) await clickCanvasPixel(page, cx, cy, W, H)
  await page.click('#vidTrack1Btn')
  await page.waitForSelector('#vidClip1Summary:not([hidden])', { timeout: 25000 })
  const clip1SummaryTxt = await page.locator('#vidClip1Summary').textContent()
  assert(/IN ENVELOPE/i.test(clip1SummaryTxt), `Expected IN ENVELOPE for 1.0 kg Box, got: ${clip1SummaryTxt}`)
  assert(/bounded early window/i.test(clip1SummaryTxt), `Expected explicit bounded early window v0 label, got: ${clip1SummaryTxt}`)

  // Capture Clip 1 Measured vs Nominal source-video overlay screenshot!
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'clip1_overlay_measured_vs_nominal.png') })

  await page.click('#vidFreeze1Btn')
  await page.waitForFunction(() => Boolean(window.__afterimageVideo?.frozen), { timeout: 30000 })
  const frozenBanner = await page.locator('#vidFrozenBanner').textContent()
  assert(/FROZEN after Clip 1/i.test(frozenBanner), `Expected FROZEN banner, got: ${frozenBanner}`)

  // Load held-out Clip 2 (different launch velocity!) & score committed pre-outcome predictions!
  await page.setInputFiles('#vidClip2Input', clip2Path)
  await page.waitForFunction(() => Boolean(window.__afterimageVideo?.decoded2))
  await page.click('#vidEval2Btn')
  await page.waitForSelector('#vidClip2Results:not([hidden])', { timeout: 30000 })

  const clip2ResultsTxt = await page.locator('#vidClip2Results').textContent()
  assert(/Synthetic video integration test — NOT physical validation/i.test(clip2ResultsTxt), `Missing explicit synthetic scope disclaimer: ${clip2ResultsTxt}`)
  const c2Eval = await page.evaluate(() => ({
    calib: window.__afterimageVideo.frozen.calib,
    clip1: {
      velEst: window.__afterimageVideo.tracked1.velEst,
      metrics: window.__afterimageVideo.tracked1.metrics,
    },
    clip2: {
      velEst: window.__afterimageVideo.tracked2.velEst,
      metrics: window.__afterimageVideo.tracked2.metrics,
    },
    commitDigest: window.__afterimageVideo.lastClip2Commit.prediction_digest,
    score: window.__afterimageVideo.lastClip2Score,
  }))
  assert(c2Eval.calib.reprojErrPx < 1.5, `Reproj error too high: ${c2Eval.calib.reprojErrPx}`)
  assert(c2Eval.clip2.velEst.source === 'bounded_early_window', 'Clip 2 v0 must come from bounded early window!')
  assert(c2Eval.score.is_synthetic === true, 'Must flag is_synthetic=true!')
  assert(c2Eval.score.scores.length === 3, 'Must score all 3 backends!')
  for (const sc of c2Eval.score.scores) {
    assert(!sc.abstained, `Backend ${sc.backend} unexpectedly abstained on in-envelope 1.0 kg Box: ${sc.abstention_reason}`)
    assert(Number.isFinite(sc.endpoint_err_m) && Number.isFinite(sc.mean_traj_err_m), `Non-finite error for ${sc.backend}`)
  }

  // Capture Clip 2 held-out overlay + comparison table screenshot!
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'clip2_heldout_comparison.png') })

  assert(errors.length === 0, `Uncaught page errors: ${errors.join('; ')}`)

  const summary = {
    label: 'Synthetic video integration test — NOT physical validation',
    checks: {
      degenerate_quad_rejected: badQuadErr.trim(),
      occluded_track_rejected: occErr.trim(),
      out_of_envelope_mass_0_08kg_abstained_without_rescaling: {
        preserved_mass_kg: frozenLightMass,
        neural_v6_abstained: lightV6.abstained,
        best_non_abstained_backend: lightRes.best_non_abstained_backend,
      },
      in_envelope_two_clip_eval: {
        true_clip1_action: rClip1.action,
        est_clip1_v0: c2Eval.clip1.velEst.vel,
        true_clip2_action: rClip2.action,
        est_clip2_v0: c2Eval.clip2.velEst.vel,
        reproj_err_px: c2Eval.calib.reprojErrPx,
        clip1_tracking_conf: c2Eval.clip1.metrics.trackingConfidence,
        clip2_tracking_conf: c2Eval.clip2.metrics.trackingConfidence,
        prediction_digest: c2Eval.commitDigest,
        best_non_abstained_backend: c2Eval.score.best_non_abstained_backend,
        scores: c2Eval.score.scores,
      },
    },
  }
  writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2))
  console.log('WORKSPACE VIDEO INTEGRATION TEST PASSED:')
  console.log(JSON.stringify(summary, null, 2))
} finally {
  await browser.close()
  child.kill()
}
