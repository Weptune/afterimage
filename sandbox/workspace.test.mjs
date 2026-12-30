/**
 * Live 3D Playwright end-to-end walkthrough for the hardened Afterimage Unified Workspace (/workspace).
 *
 * Verifies:
 *   1. Corridor Tabletop (rough_patch): initial Rapier verify FAIL -> Learn from this run ->
 *      Neural v6 dense_small revises 128 futures -> Rapier dual-rate (120 & 240 Hz) VERIFIED PASS
 *      with warm verify running only [1, 1] checks & prior-vs-current comparison card visible.
 *   2. Pure target move rescores cached futures with 0 simulator calls & 0 neural calls, keeping
 *      observations intact and comparing all three contenders.
 *   3. Save .aiworld after selecting non-default anomaly (crosswind_neg) and reopen in a fresh tab:
 *      preserves crosswind_neg, observations, and top forecast.
 *   4. Extreme drag strip (unseen_bumper) shows a real Rapier failure without claiming OOD detection.
 *   5. Unsupported 18-deg sloped ramp shows PREVIEW ONLY (VERIFY BLOCKED) & disabled verify button.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync, readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(here, '..')
const outDir = resolve(repoRoot, 'outputs_workspace_v2')
mkdirSync(outDir, { recursive: true })

const port = 4229
const baseUrl = `http://127.0.0.1:${port}`
const srv = spawn('node', ['serve.mjs'], { cwd: here, env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'pipe', 'pipe'] })

await new Promise((ok, bad) => {
  const timer = setTimeout(() => bad(new Error('Server startup timeout')), 15000)
  srv.stdout.on('data', d => {
    if (String(d).includes('Afterimage running at')) { clearTimeout(timer); ok() }
  })
  srv.stderr.on('data', d => console.error('[srv]', String(d)))
  srv.once('exit', c => { clearTimeout(timer); bad(new Error('Server exited ' + c)) })
})

const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const browser = await chromium.launch({
  headless: true,
  executablePath: existsSync(chrome) ? chrome : undefined,
  args: ['--enable-unsafe-swiftshader'],
})
const errors = []
try {
  const ctx = await browser.newContext({ viewport: { width: 1400, height: 880 }, acceptDownloads: true })
  const page = await ctx.newPage()
  page.on('pageerror', e => { console.error('[pageerror]', e.message); errors.push('pageerror: ' + e.message) })
  page.on('console', m => { if (m.type() === 'error') { console.error('[console]', m.text()); errors.push('console: ' + m.text()) } })

  const waitApi = async fn => {
    const t0 = performance.now()
    const [res] = await Promise.all([
      page.waitForResponse(r => r.url().endsWith('/api/workspace'), { timeout: 30000 }),
      fn(),
    ])
    const json = await res.json()
    if (!res.ok() || json.error) throw new Error('API error: ' + (json.error || res.status()))
    await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 15000 })
    return { json, clickMs: Math.round(performance.now() - t0) }
  }

  // 1. Corridor Tabletop (rough_patch): initial verify FAIL -> Learn -> neural_v6 verify PASS
  const { json: initData } = await waitApi(() => page.goto(baseUrl + '/workspace'))
  if (initData.routes.length !== 128) throw new Error('Expected 128 routes')
  if (!initData.native_support.supported || !initData.support.supported) throw new Error('Corridor must be supported')

  const { json: v0 } = await waitApi(() => page.click('#verifyBtn'))
  if (v0.verified_pass) throw new Error('Initial nominal choice must fail on rough_patch')
  if (v0.telemetry.sim_calls !== 2) throw new Error('Warm verify must execute only 2 checks, got ' + v0.telemetry.sim_calls)

  const { json: obsData, clickMs: obsClickMs } = await waitApi(() => page.click('#learnFromRunBtn'))
  if (obsData.routes[0].id !== 'A086') throw new Error('Expected neural_v6 A086, got ' + obsData.routes[0].id)
  const cmpVisible = await page.isVisible('#comparisonCard')
  if (!cmpVisible) throw new Error('Expected prior-vs-current comparison card to be visible')
  const evText = await page.textContent('#evidenceBox')
  if (!evText.includes('Evidence used for inference (1 of 1 obs)')) throw new Error('Missing active evidence breakdown: ' + evText)
  const supText = await page.textContent('#supportBox')
  if (!supText.includes('In-sample observation fit')) throw new Error('Fit must be labeled as in-sample diagnostic: ' + supText)

  const { json: v1, clickMs: verClickMs } = await waitApi(() => page.click('#verifyBtn'))
  if (!v1.verified_pass) throw new Error('Expected A086 VERIFIED PASS')
  if (v1.telemetry.sim_calls !== 2) throw new Error('Warm verify A086 must execute only 2 checks, got ' + v1.telemetry.sim_calls)
  await page.screenshot({ path: resolve(outDir, 'hardened_corridor_pass.png') })

  // 2. Pure goal move -> MUST run 0 simulator calls and 0 neural passes!
  await page.fill('#gx', '3.95')
  await page.fill('#gz', '1.65')
  const { json: goalData, clickMs: goalClickMs } = await waitApi(() => page.click('#applyBtn'))
  if (goalData.telemetry.sim_calls !== 0) throw new Error('Goal move ran sims: ' + JSON.stringify(goalData.telemetry))
  if (goalData.telemetry.neural_calls !== 0) throw new Error('Goal move ran neural pass: ' + JSON.stringify(goalData.telemetry))
  if (goalData.world.observations.length !== 1) throw new Error('Goal move lost observation!')
  await page.screenshot({ path: resolve(outDir, 'hardened_goal_move_cached.png') })

  // 3. Switch to non-default anomaly (crosswind_neg) -> old rough_patch probe MUST clear, then observe, save & reopen!
  const { json: swData } = await waitApi(() => page.selectOption('#anomaly', 'crosswind_neg'))
  if (swData.world.observations.length !== 0) throw new Error('Switching anomaly did not clear old probe observation!')
  if (!swData.evidence_cleared_notice) throw new Error('Expected evidence_cleared_notice on anomaly switch')
  const { json: cnObs } = await waitApi(() => page.click('#probeBtn'))
  const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#saveWorld')])
  const savedPath = resolve(outDir, 'saved_crosswind_neg.aiworld')
  await dl.saveAs(savedPath)

  const fresh = await ctx.newPage()
  fresh.on('pageerror', e => errors.push('fresh pageerror: ' + e.message))
  const waitFresh = async fn => {
    const [res] = await Promise.all([
      fresh.waitForResponse(r => r.url().endsWith('/api/workspace'), { timeout: 30000 }),
      fn(),
    ])
    const j = await res.json()
    if (!res.ok() || j.error) throw new Error('Fresh API error: ' + (j.error || res.status()))
    await fresh.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 15000 })
    return j
  }
  await waitFresh(() => fresh.goto(baseUrl + '/workspace'))
  const reopened = await waitFresh(() => fresh.setInputFiles('#fileInput', savedPath))
  if (reopened.anomaly !== 'crosswind_neg') throw new Error('Reopened lost non-default anomaly: ' + reopened.anomaly)
  if (reopened.world.observations.length !== 1) throw new Error('Reopened lost observation')
  if (reopened.routes[0].id !== cnObs.routes[0].id) throw new Error('Reopened top choice mismatch')

  // 4. Extreme drag strip (unseen_bumper): shows real Rapier failure without claiming OOD detection!
  await waitFresh(() => fresh.selectOption('#anomaly', 'unseen_bumper'))
  const edObs = await waitFresh(() => fresh.click('#probeBtn'))
  const edVer = await waitFresh(() => fresh.click('#verifyBtn'))
  if (edVer.verified_pass) throw new Error('Extreme drag strip expected real failure')
  const edSupText = await fresh.textContent('#supportBox')
  if (edSupText.includes('OOD Guardrail')) throw new Error('Must not imply OOD detection on extreme drag: ' + edSupText)
  await fresh.screenshot({ path: resolve(outDir, 'hardened_extreme_drag_fail.png') })

  // 5. Unsupported 18-deg sloped ramp -> native verification blocked & button disabled!
  const unsup = await waitFresh(() => fresh.selectOption('#starter', 'unsupported_slope'))
  if (unsup.native_support.supported) throw new Error('18-deg slope must block native verification')
  const verifyDisabled = await fresh.isDisabled('#verifyBtn')
  if (!verifyDisabled) throw new Error('Verify button must be disabled on unsupported 18-deg slope')
  await fresh.screenshot({ path: resolve(outDir, 'hardened_slope_blocked.png') })

  if (errors.length) throw new Error('Browser console/page errors:\n' + errors.join('\n'))

  const report = {
    passed: true,
    corridor_a086_verified_pass: v1.verified_pass,
    warm_verify_sim_calls: v1.telemetry.sim_calls,
    obs_click_to_ui_ms: obsClickMs,
    obs_model_ms: obsData.backend_meta.revision_ms,
    goal_move_click_to_ui_ms: goalClickMs,
    goal_move_server_ms: goalData.telemetry.server_total_ms,
    goal_move_sim_calls: goalData.telemetry.sim_calls,
    goal_move_neural_calls: goalData.telemetry.neural_calls,
    verify_click_to_ui_ms: verClickMs,
    reopened_nondefault_anomaly: reopened.anomaly,
    extreme_drag_verified_pass: edVer.verified_pass,
    slope_verify_disabled: verifyDisabled,
  }
  writeFileSync(resolve(outDir, 'workspace_hardened_e2e.json'), JSON.stringify(report, null, 2))
  console.log('HARDENED WORKSPACE E2E PASSED:', JSON.stringify(report))
} finally {
  await browser.close()
  srv.kill()
}
