/**
 * Live 3D Playwright end-to-end walkthrough for the hardened Afterimage Unified Workspace (/workspace).
 * Uses ephemeral PORT=0 and writes outputs only under gitignored sandbox/test-output/workspace-e2e/.
 *
 * Verifies:
 *   1. Corridor Tabletop (rough_patch): initial Rapier verify FAIL -> Learn from this run ->
 *      Neural v6 dense_small revises 128 futures -> Rapier dual-rate (120 & 240 Hz) VERIFIED PASS
 *      with warm verify running only [1, 1] checks & prior-vs-current comparison card visible.
 *   2. Pure target move rescores cached futures with 0 simulator calls & 0 neural calls, keeping
 *      observations intact.
 *   3. Interactive 3-planner comparison (#compareAllBtn) on Rotated Workshop (-Crosswind):
 *      replays all unique choices at 120 & 240 Hz, shows predicted vs measured, and invalidates on edit.
 *   4. Save .aiworld after selecting non-default anomaly (crosswind_neg) and reopen in a fresh tab:
 *      preserves crosswind_neg, observations, and top forecast.
 *   5. Extreme drag strip (unseen_bumper) shows a real Rapier failure without claiming OOD detection.
 *   6. Unsupported 18-deg sloped ramp shows PREVIEW ONLY (VERIFY BLOCKED) & disabled verify button.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = resolve(here, 'test-output', 'workspace-e2e')
mkdirSync(outDir, { recursive: true })

// Ephemeral port (PORT=0) so tests never collide with a running workspace server!
const srv = spawn('node', ['serve.mjs'], {
  cwd: here,
  env: { ...process.env, PORT: '0' },
  stdio: ['ignore', 'pipe', 'pipe'],
})

const baseUrl = await new Promise((ok, bad) => {
  const timer = setTimeout(() => bad(new Error('Server startup timeout')), 15000)
  let buf = ''
  srv.stdout.on('data', d => {
    buf += String(d)
    const m = buf.match(/Afterimage running at (http:\/\/127\.0\.0\.1:\d+)/)
    if (m) { clearTimeout(timer); ok(m[1]) }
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
  const ctx = await browser.newContext({ viewport: { width: 1420, height: 880 }, acceptDownloads: true })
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
  if (!await page.isVisible('#comparisonCard')) throw new Error('Expected prior-vs-current comparison card')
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

  // 3. Interactive 3-planner comparison on Rotated Workshop (-Crosswind) + invalidation on edit!
  await waitApi(() => page.selectOption('#starter', 'rotated_workshop_cwneg'))
  await waitApi(() => page.click('#probeBtn'))
  const { json: cmpAll } = await waitApi(() => page.click('#compareAllBtn'))
  if (!await page.isVisible('#compareAllPanel')) throw new Error('Expected #compareAllPanel to be visible')
  if (cmpAll.comparisons.length !== 3) throw new Error('Expected 3 planner comparisons')
  const byBk = Object.fromEntries(cmpAll.comparisons.map(c => [c.backend, c]))
  if (byBk.nominal.measured.verified_pass) throw new Error('Nominal should fail on rotated_workshop crosswind_neg')
  if (!byBk.neural_v6.measured.verified_pass) throw new Error('Neural v6 should pass on rotated_workshop crosswind_neg')
  await page.screenshot({ path: resolve(outDir, 'compare_all_planners_rotated.png') })

  // Moving goal MUST immediately invalidate #compareAllPanel (never show stale verdicts)!
  await page.fill('#gx', '8.25')
  await waitApi(() => page.click('#applyBtn'))
  if (await page.isVisible('#compareAllPanel')) throw new Error('Comparison panel must invalidate and hide on scene edit!')

  // 4. Save .aiworld with non-default anomaly (crosswind_neg) and reopen in fresh tab
  const { json: cnStart } = await waitApi(() => page.selectOption('#starter', 'corridor_split'))
  const { json: swData } = await waitApi(() => page.selectOption('#anomaly', 'crosswind_neg'))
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

  // 5. Extreme drag strip (unseen_bumper): shows real Rapier failure without claiming OOD detection!
  await waitFresh(() => fresh.selectOption('#anomaly', 'unseen_bumper'))
  await waitFresh(() => fresh.click('#probeBtn'))
  const edVer = await waitFresh(() => fresh.click('#verifyBtn'))
  if (edVer.verified_pass) throw new Error('Extreme drag strip expected real failure')
  const edSupText = await fresh.textContent('#supportBox')
  if (edSupText.includes('OOD Guardrail')) throw new Error('Must not imply OOD detection on extreme drag: ' + edSupText)
  await fresh.screenshot({ path: resolve(outDir, 'hardened_extreme_drag_fail.png') })

  // 6. Unsupported 18-deg sloped ramp -> native verification blocked & button disabled!
  const unsup = await waitFresh(() => fresh.selectOption('#starter', 'unsupported_slope'))
  if (unsup.native_support.supported) throw new Error('18-deg slope must block native verification')
  const verifyDisabled = await fresh.isDisabled('#verifyBtn')
  if (!verifyDisabled) throw new Error('Verify button must be disabled on unsupported 18-deg slope')
  await fresh.screenshot({ path: resolve(outDir, 'hardened_slope_blocked.png') })

  if (errors.length) throw new Error('Browser console/page errors:\n' + errors.join('\n'))

  const report = {
    passed: true,
    ephemeral_url: baseUrl,
    corridor_a086_verified_pass: v1.verified_pass,
    warm_verify_sim_calls: v1.telemetry.sim_calls,
    obs_click_to_ui_ms: obsClickMs,
    obs_model_ms: obsData.backend_meta.revision_ms,
    goal_move_click_to_ui_ms: goalClickMs,
    goal_move_server_ms: goalData.telemetry.server_total_ms,
    goal_move_sim_calls: goalData.telemetry.sim_calls,
    goal_move_neural_calls: goalData.telemetry.neural_calls,
    verify_click_to_ui_ms: verClickMs,
    rotated_compare_3_planners: cmpAll.comparisons.map(c => ({
      backend: c.backend,
      action_id: c.action_id,
      verdict: c.verdict_summary,
      rates_dist_m: c.measured.rates.map(r => r.distance_m),
    })),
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
