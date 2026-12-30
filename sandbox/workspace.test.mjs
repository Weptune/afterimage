/**
 * Live 3D Playwright end-to-end test for Afterimage Unified Workspace (/workspace).
 *
 * Verifies:
 *   1. Corridor Tabletop (rough_patch): initial Rapier verify FAIL -> Learn from this run ->
 *      Neural v6 dense_small revises 128 futures -> Rapier dual-rate (120 & 240 Hz) VERIFIED PASS.
 *   2. Interactive scene edit (move goal + obstacle) preserves persistent physical memory & replans.
 *   3. Save .aiworld + reopen in fresh tab retains observations, physical memory, and top forecast.
 *   4. Import arbitrary external custom rigid-body scene (examples/custom-lab-scene.json, +20 deg offset),
 *      run probe & neural revision cleanly.
 *   5. Unsupported sloped/heavy scene honestly shows OUT OF ENVELOPE and Neural v6 abstention.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync, readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = resolve(here, 'test-output', 'workspace')
mkdirSync(outDir, { recursive: true })

const port = 0
let baseUrl
const srv = spawn('node', ['serve.mjs'], { cwd: here, env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'pipe', 'pipe'] })

await new Promise((ok, bad) => {
  const timer = setTimeout(() => bad(new Error('Server startup timeout')), 15000)
  srv.stdout.on('data', d => {
    if (String(d).includes('Afterimage running at')) { baseUrl = String(d).trim().split(' ').at(-1); clearTimeout(timer); ok() }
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
  const ctx = await browser.newContext({ viewport: { width: 1380, height: 860 }, acceptDownloads: true })
  const page = await ctx.newPage()
  page.on('pageerror', e => { console.error('[pageerror]', e.message); errors.push('pageerror: ' + e.message) })
  page.on('console', m => { if (m.type() === 'error') { console.error('[console]', m.text()); errors.push('console: ' + m.text()) } })

  const waitApi = async fn => {
    const [res] = await Promise.all([
      page.waitForResponse(r => r.url().endsWith('/api/workspace'), { timeout: 30000 }),
      fn(),
    ])
    const json = await res.json()
    if (!res.ok() || json.error) throw new Error('API error: ' + (json.error || res.status()))
    await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 15000 })
    return json
  }

  // 1. Load /workspace -> initial corridor_split (rough_patch)
  const initData = await waitApi(() => page.goto(baseUrl + '/workspace'))
  if (initData.routes.length !== 128) throw new Error('Expected 128 routes, got ' + initData.routes.length)
  if (!initData.support.supported) throw new Error('Expected corridor_split in envelope')

  // 2. Verify initial nominal choice in Rapier -> should FAIL on rough patch
  const v0 = await waitApi(() => page.click('#verifyBtn'))
  if (v0.verified_pass) throw new Error('Expected initial nominal choice to fail on rough_patch')
  const v0Text = await page.textContent('#verdict')
  if (!v0Text.includes('VERIFIED FAIL')) throw new Error('Expected VERIFIED FAIL badge, got: ' + v0Text)

  // 3. Click "Learn from this run & revise futures" -> neural_v6 revises all 128 futures!
  const obsData = await waitApi(() => page.click('#learnFromRunBtn'))
  if (!obsData.inference?.surprise_detected) throw new Error('Expected surprise_detected')
  if (obsData.world.physical_memory.length < 1) throw new Error('Expected physical_memory entry')
  if (obsData.backend_meta.abstained) throw new Error('Neural v6 should not abstain on corridor_split')

  // 4. Verify revised neural_v6 top choice in dual-rate Rapier -> VERIFIED PASS!
  const v1 = await waitApi(() => page.click('#verifyBtn'))
  if (!v1.verified_pass) throw new Error('Expected revised neural_v6 choice to PASS in Rapier: ' + JSON.stringify(v1.rates))
  await page.screenshot({ path: resolve(outDir, 'corridor_verified_pass.png') })

  // 5. Interactive scene edit (move goal) -> persistent memory must survive!
  await page.fill('#gx', '3.90')
  await page.fill('#gz', '1.65')
  const editData = await waitApi(() => page.click('#applyBtn'))
  if (editData.world.observations.length !== 1 || editData.world.physical_memory.length < 1) {
    throw new Error('Physical memory did not persist across interactive edit!')
  }

  // 6. Save .aiworld and reopen in a completely fresh page!
  const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#saveWorld')])
  const savedPath = resolve(outDir, 'saved_corridor.aiworld')
  await dl.saveAs(savedPath)
  const savedParsed = JSON.parse(readFileSync(savedPath, 'utf8'))
  if (savedParsed.schema_version !== 'afterimage_aiworld_v2') throw new Error('Wrong saved schema')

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
  if (reopened.world.observations.length !== 1 || reopened.world.physical_memory.length < 1) {
    throw new Error('Reopened .aiworld lost observations or physical memory!')
  }
  if (reopened.routes[0].id !== editData.routes[0].id) {
    throw new Error('Reopened top route mismatch: ' + reopened.routes[0].id + ' vs ' + editData.routes[0].id)
  }

  // 7. Import external custom user scene (+20 deg rotated offset) and run probe + neural revision!
  const customScenePath = resolve(here, 'examples', 'custom-lab-scene.json')
  const customLoaded = await waitFresh(() => fresh.setInputFiles('#fileInput', customScenePath))
  if (!customLoaded.support.supported) throw new Error('Custom lab scene should be in envelope')
  const customObserved = await waitFresh(() => fresh.click('#probeBtn'))
  if (!customObserved.inference?.surprise_detected) throw new Error('Custom scene probe should detect discrepancy')
  if (Math.abs((customObserved.backend_meta.canonical_yaw_deg || 0) - 20.0) > 0.2) {
    throw new Error('Expected canonical_yaw_deg=20.0, got ' + customObserved.backend_meta.canonical_yaw_deg)
  }
  await fresh.screenshot({ path: resolve(outDir, 'custom_imported_scene.png') })

  // 8. Switch to Unsupported Sloped Ramp -> honest OUT OF ENVELOPE abstention!
  const unsup = await waitFresh(() => fresh.selectOption('#starter', 'unsupported_slope'))
  if (unsup.support.supported || !unsup.backend_meta.abstained) {
    throw new Error('Unsupported sloped ramp MUST abstain honestly!')
  }
  const supportText = await fresh.textContent('#supportBox')
  if (!supportText.includes('abstained')) throw new Error('Missing abstention banner: ' + supportText)
  await fresh.screenshot({ path: resolve(outDir, 'unsupported_abstain.png') })

  if (errors.length) throw new Error('Browser console/page errors:\n' + errors.join('\n'))

  const report = {
    passed: true,
    corridor_before: { id: initData.routes[0].id, ref_dist_m: v0.rates[0].distance_m, pass: v0.verified_pass },
    corridor_after_neural_v6: {
      id: obsData.routes[0].id,
      ref_dist_m: v1.rates[0].distance_m,
      pass: v1.verified_pass,
      obs_self_fit_ratio: obsData.backend_meta.obs_self_fit_ratio,
      revision_ms: obsData.backend_meta.revision_ms,
      device: obsData.backend_meta.device,
      checkpoint_sha256: obsData.backend_meta.checkpoint_sha256,
    },
    reopened_memory_preserved: reopened.world.physical_memory.length,
    custom_rotated_scene: {
      canonical_yaw_deg: customObserved.backend_meta.canonical_yaw_deg,
      obs_err_m: customObserved.inference.end_error_m,
      revision_ms: customObserved.backend_meta.revision_ms,
    },
    unsupported_abstained: unsup.backend_meta.abstained,
  }
  writeFileSync(resolve(outDir, 'workspace_e2e_report.json'), JSON.stringify(report, null, 2))
  console.log('UNIFIED WORKSPACE E2E PASSED:', JSON.stringify(report))
} finally {
  await browser.close()
  srv.kill()
}
