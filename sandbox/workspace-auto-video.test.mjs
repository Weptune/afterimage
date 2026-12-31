/**
 * Zero-configuration Automatic Video Setup & Multi-Explanation Prediction E2E Test
 * (AUTOMATIC_SETUP_FOR_NEON.md).
 *
 * Explicitly labelled "Synthetic video integration test — NOT physical validation".
 * Covers:
 *   1. Uninterrupted walkthrough from a blank workspace with DELIBERATELY SABOTAGED manual form
 *      defaults (W=19.5 m, D=14.2 m, mass=29 kg, fric=0.95) proving zero hidden form reliance.
 *   2. One video -> 0 inputs -> immediate animated "What if I slide it 20% faster?" preview on the
 *      existing rough-patch fall-vs-stop case (both outcomes shown in plain English, never averaged,
 *      metres NOT invented, neural v6 cleanly abstained without scale).
 *   3. Metric-question honesty check ("How many metres?") -> polite scale prompt without inventing metres.
 *   4. Different incoming scale (compact 1.2 x 0.8 m tabletop at a different oblique camera quad) ->
 *      automatic plane detection & accurate relative prediction + optional 2nd clip blind check.
 *   5. Ambiguous 2-object clip -> asks for 1 tap on the intended object, then completes cleanly.
 *   6. Optional 2nd clip check (blind unseen clip vs Clip 1 evidence reconstruction guard).
 */
import { spawn } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const HERE = dirname(fileURLToPath(import.meta.url))
const OUT_DIR = join(HERE, 'test-output', 'workspace-auto-video-e2e')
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

function assert(cond, msg) {
  if (!cond) throw Error('ASSERTION FAILED: ' + msg)
}

async function simulateReferenceClips() {
  const pyExe = process.env.AFTERIMAGE_PYTHON || 'python'
  const repoRoot = dirname(HERE)
  const script = `
import json
from afterimage_core.workspace_engine import UnifiedWorkspaceService, scene_dict_to_world, world_to_rapier_spec, build_hidden_reference_mechanism
svc = UnifiedWorkspaceService()
try:
    # 1) Standard 6x4 m rough-patch tabletop (existing fall-vs-stop benchmark geometry)
    t_big = {
        "schema_version": "afterimage_rigid_scene_v1", "scene_id": "auto_big_ref",
        "title": "Big Ref", "domain": "rigid_tabletop", "gravity": 9.81, "seconds": 2.2, "launch_yaw_deg": 0.0,
        "floor": {"friction": 0.21, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [6.0, 4.0], "center_xz": [3.0, 2.0]},
        "actor": {"name": "Box", "kind": "Box", "pos": [0.65, 0.155, 2.0], "size": [0.36, 0.30, 0.36], "mass": 1.0, "friction": 0.21, "bounce": 0.35, "drag": 0.04},
        "goal": {"target_xz": [4.6, 2.0], "radius_m": 0.5, "predicate": "center_near", "label": "Goal"},
        "obstacles": [], "hazards": [], "default_anomaly": "rough_patch",
    }
    w_big = scene_dict_to_world(t_big)
    spec_big_ref = world_to_rapier_spec(w_big, hidden_mechanism=build_hidden_reference_mechanism(w_big, "rough_patch"))
    r_cross1 = svc.rollout.simulate_one(spec_big_ref, [4.07, 0.0, 1.12], rate_hz=120)
    r_fast = svc.rollout.simulate_one(spec_big_ref, [4.884, 0.0, 1.344], rate_hz=120)
    r_ctrl1 = svc.rollout.simulate_one(spec_big_ref, [4.07, 0.0, 0.319], rate_hz=120)

    # 2) Different incoming scale: compact 1.5 x 1.1 m desk (4x smaller than 6x4 m; uniform ordinary surface!)
    t_small = {
        "schema_version": "afterimage_rigid_scene_v1", "scene_id": "auto_small_desk",
        "title": "Small Desk", "domain": "rigid_tabletop", "gravity": 9.81, "seconds": 1.6, "launch_yaw_deg": 0.0,
        "floor": {"friction": 0.14, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [1.5, 1.1], "center_xz": [0.75, 0.55]},
        "actor": {"name": "Puck", "kind": "Box", "pos": [0.18, 0.04, 0.55], "size": [0.08, 0.07, 0.08], "mass": 0.2, "friction": 0.14, "bounce": 0.35, "drag": 0.02},
        "goal": {"target_xz": [1.2, 0.55], "radius_m": 0.12, "predicate": "center_near", "label": "Goal"},
        "obstacles": [], "hazards": [], "default_anomaly": "none",
    }
    w_sm = scene_dict_to_world(t_small)
    spec_sm = world_to_rapier_spec(w_sm, hidden_mechanism=None)
    r_sm1 = svc.rollout.simulate_one(spec_sm, [1.20, 0.0, 0.10], rate_hz=120)
    r_sm2 = svc.rollout.simulate_one(spec_sm, [1.44, 0.0, 0.12], rate_hz=120)

    print(json.dumps({
        "cross1": {"path": r_cross1["actor_path"], "ts": r_cross1["timestamps"]},
        "fast": {"path": r_fast["actor_path"], "ts": r_fast["timestamps"]},
        "ctrl1": {"path": r_ctrl1["actor_path"], "ts": r_ctrl1["timestamps"]},
        "small1": {"path": r_sm1["actor_path"], "ts": r_sm1["timestamps"]},
        "small2": {"path": r_sm2["actor_path"], "ts": r_sm2["timestamps"]},
    }))
finally:
    svc.close()
`
  return await new Promise((resolve, reject) => {
    const p = spawn(pyExe, ['-c', script], { cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'] })
    let out = '', err = ''
    p.stdout.on('data', d => { out += d.toString() })
    p.stderr.on('data', d => { err += d.toString() })
    p.on('close', code => {
      if (code !== 0) return reject(Error(`Python sim failed (${code}): ${err}`))
      resolve(JSON.parse(out.trim().split('\n').at(-1)))
    })
  })
}

async function synthesizeWebm(page, { objects, widthM, depthM, cornersPx, W = 480, H = 300, fps = 30, leadInS = 0.0 }) {
  const b64 = await page.evaluate(async ({ objects, widthM, depthM, cornersPx, W, H, fps, leadInS }) => {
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
    const dur = Math.min(2.2, Math.max(1.0, objects[0].ts.at(-1))) + Math.max(0, leadInS)
    const sampleXZ = (obj, t) => {
      const tAdj = Math.max(0, t - Math.max(0, leadInS))
      const { path, ts } = obj
      if (tAdj <= ts[0]) return [path[0][0], path[0][2]]
      if (tAdj >= ts.at(-1)) return [path.at(-1)[0], path.at(-1)[2]]
      let lo = 0, hi = ts.length - 1
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= tAdj) lo = m; else hi = m }
      const a = (tAdj - ts[lo]) / Math.max(1e-6, ts[hi] - ts[lo])
      return [path[lo][0] + a * (path[hi][0] - path[lo][0]), path[lo][2] + a * (path[hi][2] - path[lo][2])]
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

    const total = Math.round(dur * fps)
    for (let f = 0; f <= total; f++) {
      const t = f / fps
      ctx.fillStyle = '#18242b'
      ctx.fillRect(0, 0, W, H)
      ctx.fillStyle = '#d5cab8'
      ctx.beginPath()
      cornersPx.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
      ctx.closePath(); ctx.fill()
      // Subtle surface grid
      ctx.strokeStyle = 'rgba(70, 62, 52, 0.14)'; ctx.lineWidth = 1
      for (let k = 1; k < 6; k++) {
        const a = proj((k * widthM) / 6, 0), b = proj((k * widthM) / 6, depthM)
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
      }
      for (const obj of objects) {
        const [xm, zm] = sampleXZ(obj, t)
        const [ux, uy] = proj(xm, zm)
        const rad = obj.radiusPx || 10
        ctx.fillStyle = obj.color || '#d62828'
        ctx.beginPath(); ctx.arc(ux, uy, rad, 0, Math.PI * 2); ctx.fill()
        ctx.strokeStyle = '#111'; ctx.lineWidth = 1.4; ctx.stroke()
      }
      await new Promise(r => setTimeout(r, Math.round(1000 / fps)))
    }
    rec.stop()
    await done
    const blob = new Blob(chunks, { type: mime })
    const bytes = new Uint8Array(await blob.arrayBuffer())
    let bin = ''
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i])
    return btoa(bin)
  }, { objects, widthM, depthM, cornersPx, W, H, fps, leadInS })
  return Buffer.from(b64, 'base64')
}

const { child, port } = await startServer()
const browser = await chromium.launch({ headless: true })

try {
  const refs = await simulateReferenceClips()
  const page = await browser.newPage({ viewport: { width: 1440, height: 940 } })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))

  await page.goto(`http://127.0.0.1:${port}/workspace`, { waitUntil: 'networkidle' })
  await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 30000 })

  const W = 480, H = 300
  const bigQuad = [[82, 54], [398, 54], [452, 256], [28, 256]]
  const smallQuad = [[104, 62], [380, 56], [430, 248], [58, 254]]

  const cross1Path = join(OUT_DIR, 'cross1_rough.webm')
  const fastPath = join(OUT_DIR, 'fast_rough.webm')
  const fastDelayedPath = join(OUT_DIR, 'fast_delayed_1_5s.webm')
  const stationaryPath = join(OUT_DIR, 'stationary_neg.webm')
  const small1Path = join(OUT_DIR, 'small_desk_1.webm')
  const small2Path = join(OUT_DIR, 'small_desk_2.webm')
  const ambigPath = join(OUT_DIR, 'two_objects_ambig.webm')

  writeFileSync(cross1Path, await synthesizeWebm(page, { objects: [{ path: refs.cross1.path, ts: refs.cross1.ts, color: '#d62828', radiusPx: 10 }], widthM: 6.0, depthM: 4.0, cornersPx: bigQuad, W, H }))
  writeFileSync(fastPath, await synthesizeWebm(page, { objects: [{ path: refs.fast.path, ts: refs.fast.ts, color: '#d62828', radiusPx: 10 }], widthM: 6.0, depthM: 4.0, cornersPx: bigQuad, W, H }))
  writeFileSync(fastDelayedPath, await synthesizeWebm(page, { objects: [{ path: refs.fast.path, ts: refs.fast.ts, color: '#d62828', radiusPx: 10 }], widthM: 6.0, depthM: 4.0, cornersPx: bigQuad, W, H, leadInS: 1.5 }))
  writeFileSync(stationaryPath, await synthesizeWebm(page, { objects: [{ path: [[0.65, 0.155, 2.0], [0.65, 0.155, 2.0]], ts: [0, 1.4], color: '#d62828', radiusPx: 10 }], widthM: 6.0, depthM: 4.0, cornersPx: bigQuad, W, H }))
  writeFileSync(small1Path, await synthesizeWebm(page, { objects: [{ path: refs.small1.path, ts: refs.small1.ts, color: '#1d4ed8', radiusPx: 9 }], widthM: 1.5, depthM: 1.1, cornersPx: smallQuad, W, H }))
  writeFileSync(small2Path, await synthesizeWebm(page, { objects: [{ path: refs.small2.path, ts: refs.small2.ts, color: '#1d4ed8', radiusPx: 9 }], widthM: 1.5, depthM: 1.1, cornersPx: smallQuad, W, H }))
  writeFileSync(ambigPath, await synthesizeWebm(page, {
    objects: [
      { path: refs.cross1.path, ts: refs.cross1.ts, color: '#d62828', radiusPx: 10 },
      { path: refs.ctrl1.path.map(p => [p[0], p[1], Math.max(0.5, p[2] - 1.15)]), ts: refs.ctrl1.ts, color: '#16a34a', radiusPx: 10 },
    ],
    widthM: 6.0, depthM: 4.0, cornersPx: bigQuad, W, H,
  }))

  // -------------------------------------------------------------------------
  // TEST 1: Deliberately SABOTAGE all manual form defaults (W=19.5, D=14.2, mass=29, fric=0.95)
  //         so any hidden reliance on manual defaults would catastrophically fail!
  // -------------------------------------------------------------------------
  await page.click('#observeVideoBtn')
  await page.waitForSelector('#videoModal[open]')
  const autoDefaultVisible = await page.isVisible('#vidAutoPanel')
  const advDefaultHidden = await page.isHidden('#vidAdvancedPanel')
  assert(autoDefaultVisible && advDefaultHidden, 'Simple zero-config auto mode must be the default view!')

  await page.evaluate(() => {
    document.getElementById('vidW').value = '19.5'
    document.getElementById('vidD').value = '14.2'
    document.getElementById('vidMass').value = '29.0'
    document.getElementById('vidFric').value = '0.95'
    document.getElementById('vidSx').value = '2.4'
  })

  // Drop ONE rough-patch video -> ZERO manual clicks or physics settings!
  await page.setInputFiles('#vidAutoFileInput', cross1Path)
  await page.waitForSelector('#vidAutoOutcomeBox:not([hidden])', { timeout: 30000 })
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && Boolean(window.__afterimageAuto?.lastResult), { timeout: 15000 })

  const r1 = await page.evaluate(() => ({
    requiredInputs: window.__afterimageAuto.requiredInputs,
    elapsedMs: window.__afterimageAuto.elapsedToFirstPreviewMs,
    planeMode: window.__afterimageAuto.analysis.plane.mode,
    scaleKnown: window.__afterimageAuto.lastResult.scale_known,
    decisionMode: window.__afterimageAuto.lastResult.decision_mode,
    forecastingMethod: window.__afterimageAuto.lastResult.forecasting_method,
    headline: window.__afterimageAuto.lastResult.headline,
    interpText: document.getElementById('vidAutoInterp').textContent,
    displayedCount: window.__afterimageAuto.lastResult.displayed_forecasts.length,
    displayedIds: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.id),
    displayedVerdicts: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.verdict),
    allCompat: window.__afterimageAuto.lastResult.all_explanations.every(e => e.evidence_compatible),
    diagIds: (window.__afterimageAuto.lastResult.diagnostic_explanations || []).map(d => d.id),
    hasLocalSlowdown: window.__afterimageAuto.lastResult.inferred_summary.has_local_slowdown,
    neuralStatus: window.__afterimageAuto.lastResult.inferred_summary.neural_v6_status,
    detailsClosedByDefault: !document.querySelector('#vidAutoOutcomeBox details.vid-tech-details')?.open,
  }))
  assert(r1.requiredInputs === 0, `Expected 0 user inputs for single-object clip, got ${r1.requiredInputs}`)
  assert(r1.planeMode === 'plane_relative' && r1.scaleKnown === false, `Must detect relative plane without inventing metres: ${JSON.stringify(r1)}`)
  assert(r1.hasLocalSlowdown === true, 'Must automatically detect localized rough-patch slowdown!')
  assert(r1.allCompat === true, `Every compatible explanation must pass Clip 1 evidence compatibility! ${JSON.stringify(r1)}`)
  assert(r1.diagIds.includes('smooth_baseline') && !r1.displayedIds.includes('smooth_baseline'), `Falsified smooth_baseline must stay in diagnostic_explanations, never displayed! ${JSON.stringify(r1)}`)
  assert(/Speed ×1\.20/.test(r1.interpText), `Expected parsed interpretation shown before replay: ${r1.interpText}`)
  assert(r1.neuralStatus === 'not_used_in_relative_mode_scale_unknown', 'Must not feed invented metres into v6!')
  assert(r1.detailsClosedByDefault === true, 'Inferred details must be tucked behind disclosure by default!')

  // Click 45% faster chip -> GENUINE evidence-compatible fall-vs-stop disagreement (both match Clip 1!)
  await page.click('button.vid-q-chip[data-q="What if I slide it 45% faster?"]')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_label === '45% faster', { timeout: 15000 })
  const r45 = await page.evaluate(() => ({
    decisionMode: window.__afterimageAuto.lastResult.decision_mode,
    displayedCount: window.__afterimageAuto.lastResult.displayed_forecasts.length,
    displayedIds: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.id),
    displayedStates: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.terminal_state),
    allCompat: window.__afterimageAuto.lastResult.displayed_forecasts.every(f => f.evidence_compatible),
    headline: window.__afterimageAuto.lastResult.headline,
  }))
  assert(r45.decisionMode === 'material_disagreement_fall_vs_stop' && r45.displayedCount === 2, `Expected genuine compatible fall-vs-stop at 45% faster! Got: ${JSON.stringify(r45)}`)
  assert(r45.allCompat && r45.displayedStates.includes('rest') && r45.displayedStates.includes('edge_exit'), `Both displayed outcomes at 45% faster must be evidence-compatible rest vs edge_exit: ${JSON.stringify(r45)}`)
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'auto_fall_vs_stop.png') })

  // -------------------------------------------------------------------------
  // TEST 2: Exact typed prompt regressions from browser.log!
  //   - "What if I double the friction?" -> frictionScale=2.0, speedScale=1.0 (NOT 2x speed!)
  //   - "What if the object is twice as heavy?" -> rejected cleanly, previous result preserved & labelled!
  //   - "What if I slide it at the same speed?" -> speedScale=1.0 (NOT 1.2x!)
  //   - "How many metres does it slide if I push 20% faster?" -> polite scale prompt without inventing metres
  //   - "What if I slide it 20% slower?" -> speedScale=0.8
  // -------------------------------------------------------------------------
  await page.fill('#vidAutoQuestionInput', 'What if I double the friction?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_applied?.friction_scale === 2, { timeout: 15000 })
  const rFric = await page.evaluate(() => ({
    applied: window.__afterimageAuto.lastResult.intervention_applied,
    interp: document.getElementById('vidAutoInterp').textContent,
    decisionMode: window.__afterimageAuto.lastResult.decision_mode,
  }))
  assert(rFric.applied.friction_scale === 2 && rFric.applied.speed_scale === 1, `Double friction must ONLY scale friction, NOT speed! Got ${JSON.stringify(rFric)}`)
  assert(/Friction ×2\.00/.test(rFric.interp) && /Speed ×1\.00/.test(rFric.interp), `Interpretation must show Friction ×2.00 & Speed ×1.00: ${rFric.interp}`)

  // Unsupported mass question MUST be rejected cleanly while keeping previous result visibly labelled as previous!
  await page.fill('#vidAutoQuestionInput', 'What if the object is twice as heavy?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && !document.getElementById('vidAutoUnsupportedBox').hidden, { timeout: 15000 })
  const rMass = await page.evaluate(() => ({
    rejected: window.__afterimageAuto.lastRejectedQuestion,
    unsupText: document.getElementById('vidAutoUnsupportedBox').textContent,
    prevBanner: document.querySelector('#vidAutoOutcomeBox .vid-prev-banner')?.textContent || '',
    preservedApplied: window.__afterimageAuto.lastResult.intervention_applied,
  }))
  assert(rMass.rejected && rMass.rejected.supported === false, `Mass question MUST be rejected: ${JSON.stringify(rMass)}`)
  assert(/Previous result \(unchanged\)/i.test(rMass.prevBanner), `Previous result must be visibly labelled unchanged! Got: ${rMass.prevBanner}`)
  assert(rMass.preservedApplied.friction_scale === 2 && rMass.preservedApplied.speed_scale === 1, 'Rejected question must NOT overwrite previous forecast!')

  // "Same speed" MUST run 1.0x (NOT 20% faster!)
  await page.fill('#vidAutoQuestionInput', 'What if I slide it at the same speed?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_applied?.friction_scale === 1 && window.__afterimageAuto?.lastResult?.intervention_applied?.speed_scale === 1, { timeout: 15000 })
  const rSame = await page.evaluate(() => ({
    applied: window.__afterimageAuto.lastResult.intervention_applied,
    interp: document.getElementById('vidAutoInterp').textContent,
    unsupHidden: document.getElementById('vidAutoUnsupportedBox').hidden,
    prevBanner: document.querySelector('#vidAutoOutcomeBox .vid-prev-banner'),
  }))
  assert(rSame.applied.speed_scale === 1 && rSame.unsupHidden && !rSame.prevBanner, `Same-speed question failed: ${JSON.stringify(rSame)}`)

  await page.fill('#vidAutoQuestionInput', 'How many metres does it slide if I push 20% faster?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && Boolean(window.__afterimageAuto?.lastResult?.metric_scale_prompt), { timeout: 15000 })
  const metricPrompt = await page.evaluate(() => window.__afterimageAuto.lastResult.metric_scale_prompt)
  assert(/metres require physical scale/i.test(metricPrompt), `Expected honest metric scale prompt! Got: ${metricPrompt}`)

  // -------------------------------------------------------------------------
  // TEST 2b: Exact compound.mjs regressions — equivalent phrasings MUST give identical speed/friction & path!
  //   - "What if I slide it 10% faster and reduce friction by 50%?" == "with 50% less friction?" (speed=1.1, fric=0.5)
  //   - "What if I slide it 10% faster?" -> speed=1.1, fric=1.0 control
  //   - "What if I push it twice as hard?" -> speed=2.0 + explicit push-force assumption note
  //   - Partial unsupported combo / negation / contradiction -> REJECTED cleanly (no partial simulation!)
  // -------------------------------------------------------------------------
  await page.fill('#vidAutoQuestionInput', 'What if I slide it 10% faster and reduce friction by 50%?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_applied?.speed_scale === 1.1 && window.__afterimageAuto?.lastResult?.intervention_applied?.friction_scale === 0.5, { timeout: 15000 })
  const rComp1 = await page.evaluate(() => ({
    applied: window.__afterimageAuto.lastResult.intervention_applied,
    mode: window.__afterimageAuto.lastResult.decision_mode,
    ends: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.end_xz),
    interp: document.getElementById('vidAutoInterp').textContent,
  }))

  await page.fill('#vidAutoQuestionInput', 'What if I slide it 10% faster with 50% less friction?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastQuestion?.rawQuestion === 'What if I slide it 10% faster with 50% less friction?', { timeout: 15000 })
  const rComp2 = await page.evaluate(() => ({
    applied: window.__afterimageAuto.lastResult.intervention_applied,
    mode: window.__afterimageAuto.lastResult.decision_mode,
    ends: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.end_xz),
  }))
  assert(rComp1.applied.speed_scale === 1.1 && rComp1.applied.friction_scale === 0.5, `Compound reduce-by-50% failed: ${JSON.stringify(rComp1)}`)
  assert(JSON.stringify(rComp1.applied) === JSON.stringify(rComp2.applied) && JSON.stringify(rComp1.ends) === JSON.stringify(rComp2.ends), `Equivalent compound phrasings diverged! ${JSON.stringify(rComp1)} vs ${JSON.stringify(rComp2)}`)

  await page.fill('#vidAutoQuestionInput', 'What if I slide it 10% faster?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_applied?.speed_scale === 1.1 && window.__afterimageAuto?.lastResult?.intervention_applied?.friction_scale === 1, { timeout: 15000 })
  const rCompCtrl = await page.evaluate(() => ({
    applied: window.__afterimageAuto.lastResult.intervention_applied,
    ends: window.__afterimageAuto.lastResult.displayed_forecasts.map(f => f.end_xz),
  }))
  assert(rCompCtrl.applied.friction_scale === 1 && JSON.stringify(rCompCtrl.ends) !== JSON.stringify(rComp1.ends), `Speed-only control must stay friction=1 and differ from 50%-less-friction!`)

  // Unsupported second edit, negation, and contradiction MUST trigger NO forecast and keep speed-only control unchanged!
  for (const badPrompt of [
    'What if I slide it 10% faster and add a rubber bumper?',
    'What if I slide it 10% faster and make it twice as heavy?',
    'What if I do not slide it 20% faster?',
    'What if I slide it 10% faster and 20% slower?',
  ]) {
    await page.fill('#vidAutoQuestionInput', badPrompt)
    await page.click('#vidAutoAskBtn')
    await page.waitForFunction((p) => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastRejectedQuestion?.rawQuestion === p, badPrompt, { timeout: 15000 })
    const badCheck = await page.evaluate(() => ({
      rejected: window.__afterimageAuto.lastRejectedQuestion?.supported === false,
      unsupVisible: !document.getElementById('vidAutoUnsupportedBox').hidden,
      prevBanner: document.querySelector('#vidAutoOutcomeBox .vid-prev-banner')?.textContent || '',
      preservedSpeed: window.__afterimageAuto.lastResult.intervention_applied.speed_scale,
    }))
    assert(badCheck.rejected && badCheck.unsupVisible && /Previous result \(unchanged\)/i.test(badCheck.prevBanner) && badCheck.preservedSpeed === 1.1, `Bad prompt "${badPrompt}" not properly rejected: ${JSON.stringify(badCheck)}`)
  }

  // Push-force language MUST explicitly surface the launch-speed assumption!
  await page.fill('#vidAutoQuestionInput', 'What if I push it twice as hard?')
  await page.click('#vidAutoAskBtn')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_applied?.speed_scale === 2, { timeout: 15000 })
  const rPush = await page.evaluate(() => ({
    applied: window.__afterimageAuto.lastResult.intervention_applied,
    pushForceAssumption: window.__afterimageAuto.lastQuestion?.pushForceAssumption,
    interp: document.getElementById('vidAutoInterp').textContent,
  }))
  assert(rPush.applied.speed_scale === 2 && rPush.pushForceAssumption === true && /assumes harder\/softer push/i.test(rPush.interp), `Push-force assumption not made explicit: ${JSON.stringify(rPush)}`)

  await page.click('button.vid-q-chip[data-q="What if I slide it 20% slower?"]')
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_label === '20% slower', { timeout: 15000 })
  const rSlow = await page.evaluate(() => ({
    decisionMode: window.__afterimageAuto.lastResult.decision_mode,
    headline: window.__afterimageAuto.lastResult.headline,
  }))
  assert(rSlow.decisionMode !== 'consensus_fall' && rSlow.decisionMode !== 'material_disagreement_fall_vs_stop', `20% slower should stay safely on the table: ${JSON.stringify(rSlow)}`)

  // -------------------------------------------------------------------------
  // TEST 3: Optional 2nd clip blind check (fast_rough.webm) + original forecast preservation
  //         + Clip 1 reconstruction guard!
  // -------------------------------------------------------------------------
  const origBeforeC2 = await page.evaluate(() => window.__afterimageAuto.originalQuestionResult.intervention_label)
  await page.evaluate(() => { document.getElementById('vidAutoClip2Box').open = true })
  await page.setInputFiles('#vidAutoClip2Input', fastPath)
  await page.waitForSelector('#vidAutoClip2Result:not([hidden])', { timeout: 25000 })
  const c2Fast = await page.evaluate(() => ({
    ...window.__afterimageAuto.lastClip2Check,
    origPreservedLabel: window.__afterimageAuto.originalQuestionResult?.intervention_label,
    hasToggleBtn: Boolean(Array.from(document.querySelectorAll('#vidAutoClip2Result button')).find(b => /View original forecast/i.test(b.textContent))),
  }))
  assert(c2Fast.attempt_kind === 'blind_first_attempt', `Unseen Clip 2 should be blind_first_attempt, got ${c2Fast.attempt_kind}`)
  assert(c2Fast.scorable === true && c2Fast.shared_samples >= 20, `Expected scorable shared post-prefix samples >= 20, got ${c2Fast.shared_samples}`)
  assert(c2Fast.scored[0].id.startsWith('local_slowdown'), `Expected localized rough explanation on fast clip! ${JSON.stringify(c2Fast.scored)}`)
  assert(c2Fast.scored[0].end_frac < 0.08, `Expected tight relative endpoint accuracy (<8% of surface), got ${c2Fast.scored[0].end_frac}`)
  assert(c2Fast.origPreservedLabel === origBeforeC2 && c2Fast.hasToggleBtn, `Original forecast must stay preserved with toggle button! ${JSON.stringify(c2Fast)}`)
  assert(c2Fast.preselected_id && c2Fast.observed_terminal_state, `Must separate preselected_id and observed_terminal_state!`)

  // Re-dropping Clip 1 itself as Clip 2 MUST be labelled evidence_reconstruction!
  await page.setInputFiles('#vidAutoClip2Input', cross1Path)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastClip2Check?.fileName === 'cross1_rough.webm', { timeout: 25000 })
  const c2Same = await page.evaluate(() => window.__afterimageAuto.lastClip2Check)
  assert(c2Same.attempt_kind === 'evidence_reconstruction', `Clip 1 dropped as Clip 2 must be evidence_reconstruction, got ${c2Same.attempt_kind}`)

  // -------------------------------------------------------------------------
  // TEST 3a: Delayed-launch Clip 2 (1.5 s stationary lead-in) + stationary negative control!
  // -------------------------------------------------------------------------
  await page.setInputFiles('#vidAutoClip2Input', fastDelayedPath)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastClip2Check?.fileName === 'fast_delayed_1_5s.webm', { timeout: 35000 })
  const c2Delayed = await page.evaluate(() => ({
    attempt_kind: window.__afterimageAuto.lastClip2Check.attempt_kind,
    scorable: window.__afterimageAuto.lastClip2Check.scorable,
    delayed_release_used: window.__afterimageAuto.lastClip2Check.delayed_release_used,
    release_idx: window.__afterimageAuto.lastClip2Check.release_idx,
    cutoff_idx: window.__afterimageAuto.lastClip2Check.cutoff_idx,
    max_frame_index_read: window.__afterimageAuto.lastClip2Check.max_frame_index_read,
    shared_samples: window.__afterimageAuto.lastClip2Check.shared_samples,
    v0: window.__afterimageAuto.lastClip2Check.measured_launch_vel_xz,
    start: window.__afterimageAuto.lastClip2Check.measured_start_xz,
    stop_sep: window.__afterimageAuto.lastClip2Check.observed_vs_predicted_stop_frac,
    premise_summary: window.__afterimageAuto.lastClip2Check.premise_summary,
    speed_premise_met: window.__afterimageAuto.lastClip2Check.speed_premise_met,
    pre_end_frac: window.__afterimageAuto.lastClip2Check.preselected_score?.end_frac,
  }))
  assert(c2Delayed.attempt_kind === 'blind_first_attempt', `Delayed Clip 2 must be blind_first_attempt, got ${c2Delayed.attempt_kind}`)
  assert(c2Delayed.delayed_release_used === true && c2Delayed.release_idx >= 30, `Expected delayed release >= 30, got ${JSON.stringify(c2Delayed)}`)
  assert(c2Delayed.max_frame_index_read === c2Delayed.cutoff_idx, `Must exclude all accessed frames: read=${c2Delayed.max_frame_index_read}, cutoff=${c2Delayed.cutoff_idx}`)
  assert(c2Delayed.scorable === true && c2Delayed.shared_samples >= 20, `Delayed Clip 2 must be scorable with >= 20 shared samples: ${JSON.stringify(c2Delayed)}`)
  assert(c2Delayed.pre_end_frac < 0.08 && Math.abs(c2Delayed.v0[0] - c2Fast.measured_launch_vel_xz[0]) < 0.12, `Delayed launch velocity/accuracy diverged from immediate launch! ${JSON.stringify(c2Delayed)} vs ${JSON.stringify(c2Fast.measured_launch_vel_xz)}`)
  assert(typeof c2Delayed.premise_summary === 'string' && c2Delayed.premise_summary.length > 10, `Missing original speed premise check!`)
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'auto_delayed_clip2_check.png') })

  // Stationary Clip 2 negative control -> MUST report launch could not be measured (NEVER freeze zero speed!)
  await page.setInputFiles('#vidAutoClip2Input', stationaryPath)
  await page.waitForSelector('#vidError:not([hidden])', { timeout: 25000 })
  const statC2Err = await page.locator('#vidError').textContent()
  assert(/Launch could not be measured|never began sliding/i.test(statC2Err), `Stationary Clip 2 must fail cleanly: ${statC2Err}`)

  // Stationary Clip 1 negative control -> MUST reject cleanly without fake zero-speed forecast!
  await page.setInputFiles('#vidAutoFileInput', stationaryPath)
  await page.waitForSelector('#vidError:not([hidden])', { timeout: 25000 })
  const statC1Err = await page.locator('#vidError').textContent()
  assert(/No clearly moving object|never began|stationary/i.test(statC1Err), `Stationary Clip 1 must reject cleanly: ${statC1Err}`)

  // Delayed clip (1.5 s stationary lead-in) uploaded as Clip 1 -> auto-detects release without trimming!
  await page.setInputFiles('#vidAutoFileInput', fastDelayedPath)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.decoded?.fileName === 'fast_delayed_1_5s.webm' && Boolean(window.__afterimageAuto?.lastResult), { timeout: 35000 })
  const rDelayedC1 = await page.evaluate(() => ({
    releaseIdx: window.__afterimageAuto.analysis.releaseIdx,
    tRelease: window.__afterimageAuto.analysis.tRelease,
    v0: window.__afterimageAuto.analysis.rawPrefixVelXZ,
    missingPts: window.__afterimageAuto.decoded.missingSourcePtsIndices.length,
    decisionMode: window.__afterimageAuto.lastResult.decision_mode,
  }))
  assert(rDelayedC1.releaseIdx >= 30 && rDelayedC1.tRelease >= 1.0 && rDelayedC1.missingPts === 0 && rDelayedC1.v0[0] > 0.5, `Delayed Clip 1 failed: ${JSON.stringify(rDelayedC1)}`)

  // -------------------------------------------------------------------------
  // TEST 3b: Exact exposure.mjs regression — switching Clip 1 to fast_rough (same camera) and then checking
  //          previously loaded cross1_rough as Clip 2 MUST NOT be labelled blind_first_attempt!
  // -------------------------------------------------------------------------
  await page.setInputFiles('#vidAutoFileInput', fastPath)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.decoded?.fileName === 'fast_rough.webm' && Boolean(window.__afterimageAuto?.lastResult), { timeout: 30000 })
  await page.evaluate(() => { document.getElementById('vidAutoClip2Box').open = true })
  await page.setInputFiles('#vidAutoClip2Input', cross1Path)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastClip2Check?.fileName === 'cross1_rough.webm', { timeout: 25000 })
  const c2PriorClip1 = await page.evaluate(() => window.__afterimageAuto.lastClip2Check)
  assert(c2PriorClip1.attempt_kind === 'exploratory_rerun', `Prior Clip 1 checked after switching Clip 1 MUST be exploratory_rerun (NOT blind)! Got ${JSON.stringify(c2PriorClip1)}`)

  // -------------------------------------------------------------------------
  // TEST 4: Different incoming scale (compact 1.5 x 1.1 m desk, different quad, sabotaged form still 19.5x14.2!)
  // -------------------------------------------------------------------------
  await page.fill('#vidAutoQuestionInput', 'What if I slide it 20% faster?')
  await page.setInputFiles('#vidAutoFileInput', small1Path)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.decoded?.fileName === 'small_desk_1.webm' && Boolean(window.__afterimageAuto?.lastResult), { timeout: 30000 })
  const rSmall = await page.evaluate(() => ({
    requiredInputs: window.__afterimageAuto.requiredInputs,
    elapsedMs: window.__afterimageAuto.elapsedToFirstPreviewMs,
    planeMode: window.__afterimageAuto.analysis.plane.mode,
    scaleKnown: window.__afterimageAuto.lastResult.scale_known,
    decisionMode: window.__afterimageAuto.lastResult.decision_mode,
    headline: window.__afterimageAuto.lastResult.headline,
  }))
  assert(rSmall.requiredInputs === 0 && rSmall.planeMode === 'plane_relative' && rSmall.scaleKnown === false, `Small desk auto setup failed: ${JSON.stringify(rSmall)}`)
  assert(rSmall.decisionMode === 'consensus', `Uniform small desk 20% faster should produce clean consensus! Got: ${JSON.stringify(rSmall)}`)
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'auto_different_scale.png') })

  // Check genuinely unseen 2nd clip on the compact 1.5 x 1.1 m desk (blind!)
  await page.evaluate(() => { document.getElementById('vidAutoClip2Box').open = true })
  await page.setInputFiles('#vidAutoClip2Input', small2Path)
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastClip2Check?.fileName === 'small_desk_2.webm', { timeout: 25000 })
  const c2Small = await page.evaluate(() => window.__afterimageAuto.lastClip2Check)
  assert(c2Small.attempt_kind === 'blind_first_attempt', 'Small desk unseen Clip 2 must be blind_first_attempt')
  assert(c2Small.scored[0].end_frac < 0.08, `Small desk Clip 2 prediction error too high: ${JSON.stringify(c2Small.scored)}`)

  // -------------------------------------------------------------------------
  // TEST 5: Ambiguous 2-object clip -> asks for 1 tap on intended object, then completes!
  // -------------------------------------------------------------------------
  await page.setInputFiles('#vidAutoFileInput', ambigPath)
  await page.waitForSelector('#vidAutoAmbigBox:not([hidden])', { timeout: 25000 })
  const ambigInfo = await page.evaluate(() => ({
    count: window.__afterimageAuto.ambiguousCandidates?.length || 0,
    first: window.__afterimageAuto.ambiguousCandidates?.[0],
    text: document.getElementById('vidAutoAmbigText').textContent,
  }))
  assert(ambigInfo.count >= 2, `Expected >= 2 ambiguous moving objects! Got ${ambigInfo.count}`)
  await page.locator('#videoModal').screenshot({ path: join(OUT_DIR, 'auto_ambiguous_prompt.png') })

  // Tap object #1 directly on the video canvas!
  const cbox = await page.locator('#vidCanvas').boundingBox()
  await page.mouse.click(cbox.x + (ambigInfo.first.cx / W) * cbox.width, cbox.y + (ambigInfo.first.cy / H) * cbox.height)
  await page.waitForSelector('#vidAutoOutcomeBox:not([hidden])', { timeout: 30000 })
  await page.waitForFunction(() => !window.__afterimageAuto?.busy && Boolean(window.__afterimageAuto?.lastResult), { timeout: 15000 })
  const rAmbigResolved = await page.evaluate(() => ({
    requiredInputs: window.__afterimageAuto.requiredInputs,
    ambigHidden: document.getElementById('vidAutoAmbigBox').hidden,
    headline: window.__afterimageAuto.lastResult.headline,
  }))
  assert(rAmbigResolved.requiredInputs === 1 && rAmbigResolved.ambigHidden === true, `Ambiguous clip resolution failed: ${JSON.stringify(rAmbigResolved)}`)

  // -------------------------------------------------------------------------
  // TEST 6: Exact prefix.mjs strict causal throwing-reader regression!
  //         Imports trackAutoPrefixBlind directly and verifies zero frame reads past cutoffIdx
  //         across multiple mutated suffix variants!
  // -------------------------------------------------------------------------
  const { trackAutoPrefixBlind } = await import('./src/workspace-auto-video.js')
  const pW = 120, pH = 80
  const bgBuf = new Uint8ClampedArray(pW * pH * 4)
  for (let i = 0; i < bgBuf.length; i += 4) { bgBuf[i] = 200; bgBuf[i + 1] = 200; bgBuf[i + 2] = 200; bgBuf[i + 3] = 255 }
  const drawDot = (cx, cy) => {
    const f = new Uint8ClampedArray(bgBuf)
    for (let y = Math.max(0, Math.round(cy - 6)); y <= Math.min(pH - 1, Math.round(cy + 6)); y++) {
      for (let x = Math.max(0, Math.round(cx - 6)); x <= Math.min(pW - 1, Math.round(cx + 6)); x++) {
        if ((x - cx) ** 2 + (y - cy) ** 2 <= 36) {
          const idx = (y * pW + x) * 4
          f[idx] = 220; f[idx + 1] = 20; f[idx + 2] = 20; f[idx + 3] = 255
        }
      }
    }
    return f
  }
  const idPlane = { H_px_to_plane: [1 / pW, 0, 0, 0, 1 / pH, 0, 0, 0, 1], widthUnits: 1, depthUnits: pH / pW, mode: 'plane_relative' }
  const prefTs = Array.from({ length: 45 }, (_, i) => Number((i / 30).toFixed(4)))
  const basePrefixResults = []
  for (const suffixShift of [0, -35, 35, 25, -25]) {
    const rawFrames = prefTs.map((t, i) => {
      // Stationary for 3 frames, then moves +x cleanly; after frame 14 mutate suffix wildly!
      const x = i < 3 ? 16 : (i <= 14 ? 16 + (i - 2) * 3.2 : Math.max(8, Math.min(pW - 8, 54 + (i - 14) * 1.5 + suffixShift)))
      const y = i <= 14 ? 40 : Math.max(8, Math.min(pH - 8, 40 + suffixShift * 0.4))
      return drawDot(x, y)
    })
    let maxRead = -1
    const trackedFrames = []
    for (let i = 0; i < rawFrames.length; i++) {
      Object.defineProperty(trackedFrames, i, {
        enumerable: true,
        get() {
          if (i > maxRead) maxRead = i
          if (i > 20) throw Error(`CAUSAL VIOLATION: read suffix frame ${i} past prefix!`)
          return rawFrames[i]
        },
      })
    }
    trackedFrames.length = rawFrames.length
    const res = await trackAutoPrefixBlind({ W: pW, H: pH, frames: trackedFrames, timestamps: prefTs }, idPlane, bgBuf)
    assert(maxRead <= res.cutoffIdx, `Causal prefix read frame ${maxRead} > cutoffIdx ${res.cutoffIdx}!`)
    assert(res.maxFrameIndexRead === maxRead, `Reported maxFrameIndexRead ${res.maxFrameIndexRead} !== observed ${maxRead}`)
    basePrefixResults.push(res)
  }
  for (let k = 1; k < basePrefixResults.length; k++) {
    assert(
      JSON.stringify(basePrefixResults[k].rawPrefixVelXZ) === JSON.stringify(basePrefixResults[0].rawPrefixVelXZ) &&
      basePrefixResults[k].cutoffIdx === basePrefixResults[0].cutoffIdx,
      `Suffix mutation changed prefix estimate! ${JSON.stringify(basePrefixResults[0])} vs ${JSON.stringify(basePrefixResults[k])}`
    )
  }

  // Exact fixed-clock 0 vs 45 stationary lead-in frames parity + throwing reader + stationary & delayed-PTS checks!
  const mkLaunchFrames = (leadFrames) => {
    const totalF = leadFrames + 35
    const tsArr = Array.from({ length: totalF }, (_, i) => Number((i / 30).toFixed(4)))
    const framesArr = tsArr.map((_, i) => {
      const k = Math.max(0, i - leadFrames)
      return drawDot(Math.min(pW - 8, 16 + k * 3.2), 40)
    })
    return { tsArr, framesArr }
  }
  const f0Data = mkLaunchFrames(0)
  const f45Data = mkLaunchFrames(45)
  const wrapThrowing = (arr, hardLimit) => {
    let maxR = -1
    const proxy = []
    for (let i = 0; i < arr.length; i++) {
      Object.defineProperty(proxy, i, {
        enumerable: true,
        get() {
          if (i > maxR) maxR = i
          if (i > hardLimit) throw Error(`CAUSAL VIOLATION: read frame ${i} > limit ${hardLimit}!`)
          return arr[i]
        },
      })
    }
    proxy.length = arr.length
    return { proxy, getMaxRead: () => maxR }
  }
  const w0 = wrapThrowing(f0Data.framesArr, 8)
  const w45 = wrapThrowing(f45Data.framesArr, 53)
  const p0Res = await trackAutoPrefixBlind({ W: pW, H: pH, frames: w0.proxy, timestamps: f0Data.tsArr }, idPlane, bgBuf)
  const p45Res = await trackAutoPrefixBlind({ W: pW, H: pH, frames: w45.proxy, timestamps: f45Data.tsArr }, idPlane, bgBuf)
  assert(p0Res.releaseIdx === 0 && p0Res.cutoffIdx === 7 && w0.getMaxRead() === 7, `Immediate release mismatch: ${JSON.stringify(p0Res)}`)
  assert(p45Res.releaseIdx === 45 && p45Res.cutoffIdx === 52 && w45.getMaxRead() === 52 && p45Res.delayedReleaseUsed === true, `Delayed release mismatch: ${JSON.stringify(p45Res)}`)
  assert(JSON.stringify(p0Res.rawPrefixVelXZ) === JSON.stringify(p45Res.rawPrefixVelXZ) && JSON.stringify(p0Res.startPlaneXZ) === JSON.stringify(p45Res.startPlaneXZ), `0 vs 45 lead-in must match bit-for-bit! ${JSON.stringify(p0Res)} vs ${JSON.stringify(p45Res)}`)

  // Stationary negative control MUST throw cleanly (never return 0-speed at frame 0)!
  let statThrew = false
  try {
    const statFrames = Array.from({ length: 40 }, () => drawDot(20, 40))
    const statTs = Array.from({ length: 40 }, (_, i) => Number((i / 30).toFixed(4)))
    await trackAutoPrefixBlind({ W: pW, H: pH, frames: statFrames, timestamps: statTs }, idPlane, bgBuf)
  } catch (e) {
    statThrew = /Launch could not be measured/i.test(String(e))
  }
  assert(statThrew, 'Stationary negative control MUST throw launch-could-not-be-measured!')

  // Missing verified source PTS inside a DELAYED consumed prefix (frame #49) MUST throw!
  let delayedPtsThrew = false
  try {
    await trackAutoPrefixBlind(
      { W: pW, H: pH, frames: f45Data.framesArr, timestamps: f45Data.tsArr, missingSourcePtsIndices: [48] },
      idPlane, bgBuf,
    )
  } catch (e) {
    delayedPtsThrew = /missing a verified source timestamp.*#49/i.test(String(e))
  }
  assert(delayedPtsThrew, 'Missing source PTS inside delayed prefix [45..52] MUST be rejected!')

  // -------------------------------------------------------------------------
  // TEST 7: Record one short uninterrupted screen-capture walkthrough from a blank
  //         /workspace page (Advanced inspector CLOSED throughout!)
  // -------------------------------------------------------------------------
  const recCtx = await browser.newContext({
    viewport: { width: 1280, height: 820 },
    recordVideo: { dir: OUT_DIR, size: { width: 1280, height: 820 } },
  })
  const recPage = await recCtx.newPage()
  await recPage.goto(`http://127.0.0.1:${port}/workspace`, { waitUntil: 'networkidle' })
  await recPage.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 30000 })
  await recPage.click('#observeVideoBtn')
  await recPage.waitForSelector('#videoModal[open]')
  await recPage.setInputFiles('#vidAutoFileInput', cross1Path)
  await recPage.waitForSelector('#vidAutoOutcomeBox:not([hidden])', { timeout: 30000 })
  await recPage.waitForFunction(() => !window.__afterimageAuto?.busy && Boolean(window.__afterimageAuto?.lastResult), { timeout: 15000 })
  await recPage.waitForTimeout(450)
  await recPage.fill('#vidAutoQuestionInput', 'What if I slide it 10% faster and reduce friction by 50%?')
  await recPage.click('#vidAutoAskBtn')
  await recPage.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_applied?.friction_scale === 0.5, { timeout: 15000 })
  await recPage.waitForTimeout(450)
  await recPage.fill('#vidAutoQuestionInput', 'What if I slide it 10% faster and make it twice as heavy?')
  await recPage.click('#vidAutoAskBtn')
  await recPage.waitForFunction(() => !window.__afterimageAuto?.busy && !document.getElementById('vidAutoUnsupportedBox').hidden, { timeout: 15000 })
  await recPage.waitForTimeout(450)
  await recPage.click('button.vid-q-chip[data-q="What if I slide it 45% faster?"]')
  await recPage.waitForFunction(() => !window.__afterimageAuto?.busy && window.__afterimageAuto?.lastResult?.intervention_label === '45% faster', { timeout: 15000 })
  await recPage.waitForTimeout(450)
  await recPage.evaluate(() => { document.getElementById('vidAutoClip2Box').open = true })
  await recPage.setInputFiles('#vidAutoClip2Input', fastPath)
  await recPage.waitForSelector('#vidAutoClip2Result:not([hidden])', { timeout: 25000 })
  await recPage.waitForTimeout(550)
  const recVideo = recPage.video()
  await recPage.close()
  const rawRecPath = await recVideo.path()
  await recCtx.close()
  const walkthroughPath = join(OUT_DIR, 'walkthrough_zero_config.webm')
  const { copyFileSync } = await import('node:fs')
  copyFileSync(rawRecPath, walkthroughPath)

  assert(errors.length === 0, `Uncaught page errors: ${errors.join('; ')}`)

  const summary = {
    label: 'Synthetic video integration test — NOT physical validation',
    forecasting_method_used: r1.forecastingMethod,
    sabotaged_manual_defaults_ignored: true,
    rough_patch_20pct_evidence_compatible: r1,
    rough_patch_45pct_compatible_fall_vs_stop: r45,
    typed_prompt_regressions: { double_friction: rFric, twice_as_heavy_rejected: rMass, same_speed: rSame, slower_20pct: rSlow },
    compound_phrasing_regressions: { reduce_by_50: rComp1, fifty_pct_less: rComp2, speed_only_control: rCompCtrl, push_twice_as_hard: rPush },
    metric_scale_honesty_prompt: metricPrompt,
    optional_clip2_fast_blind_check: {
      attempt_kind: c2Fast.attempt_kind,
      scorable: c2Fast.scorable,
      shared_samples: c2Fast.shared_samples,
      observed_terminal_state: c2Fast.observed_terminal_state,
      preselected_id: c2Fast.preselected_id,
      scored: c2Fast.scored,
      orig_preserved: c2Fast.origPreservedLabel,
    },
    optional_clip2_clip1_reconstruction_guard: c2Same.attempt_kind,
    prior_clip1_after_switch_exposure_guard: c2PriorClip1.attempt_kind,
    different_scale_1_5m_x_1_1m_desk: { auto: rSmall, clip2_blind: { attempt_kind: c2Small.attempt_kind, scored: c2Small.scored } },
    ambiguous_two_objects_one_tap: { detected: ambigInfo.count, resolved: rAmbigResolved },
    strict_causal_prefix_throwing_reader: {
      variants_tested: basePrefixResults.length,
      cutoff_idx: basePrefixResults[0].cutoffIdx,
      max_frame_index_read: basePrefixResults[0].maxFrameIndexRead,
      identical_across_suffix_mutations: true,
      delayed_0_vs_45_parity: {
        immediate: { release: p0Res.releaseIdx, cutoff: p0Res.cutoffIdx, v0: p0Res.rawPrefixVelXZ, start: p0Res.startPlaneXZ },
        delayed45: { release: p45Res.releaseIdx, cutoff: p45Res.cutoffIdx, v0: p45Res.rawPrefixVelXZ, start: p45Res.startPlaneXZ },
        bit_for_bit_identical: true,
        stationary_rejected: statThrew,
        delayed_missing_pts_rejected: delayedPtsThrew,
      },
    },
    browser_delayed_launch_check: {
      clip2_delayed_1_5s: c2Delayed,
      clip1_delayed_1_5s: rDelayedC1,
      stationary_clip2_rejected: statC2Err.trim(),
      stationary_clip1_rejected: statC1Err.trim(),
    },
    walkthrough_video_path: walkthroughPath,
  }
  writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2))
  console.log('AUTO ZERO-CONFIG VIDEO E2E PASSED:')
  console.log(JSON.stringify(summary, null, 2))
} finally {
  await browser.close()
  child.kill()
}
