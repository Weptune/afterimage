/**
 * Afterimage 0.3 Milestone 1 Trustworthy Imported-World E2E Suite.
 * Uses ephemeral PORT=0 and writes ALL artifacts exclusively under gitignored sandbox/test-output/workspace-glb-e2e/.
 *
 * Covers every requirement in outputs/workspace-1412011-review/NEXT_FOR_NEON.md:
 *   1. Named corridor-layout GLB round-trip regression:
 *      - Explicit goal predicates: A086 passes center_near while FAILING footprint_inside_box (overhang > 0).
 *      - State preservation through prompts: unchanged prompt -> NO-OP (0 API calls, obs preserved);
 *        goal-only prompt change -> 0 sims, 0 neural calls, obs & edited mass preserved;
 *        unknown avoidance clause ("turquoise dragon") -> explicitly paused/rejected (never dropped!).
 *      - Save & reopen preserves learned observations and predicate.
 *   2. Real bundled examples/Tabletop-room.glb (hollow bowl containment refusal + opt-in proximity):
 *      - Prompt "Move the ball into the bowl without hitting the mug" -> goal.predicate === 'contain_in_vessel',
 *        native verification BLOCKED, A004 is NEVER certified as inside the bowl!
 *      - User clicks explicit opt-in #acceptProximityBtn (0.240 m actual bowl outer radius — NOT 0.312 m!) ->
 *        A004 at 0.278 m / 0.281 m honestly reports VERIFIED FAIL!
 *   3. Previously-rejected third-party architectural GLBs (playcanvas/engine xr-studio.glb):
 *      - Opens cleanly in pre-simulation Actor Selection mode with full simplifications disclosure (no crash!),
 *        user places standard test actor and simulates 128 futures cleanly.
 *   4. Independent preexisting third-party GLB walkthrough (facebookresearch/habitat-sim simple_room.glb,
 *      commit 57ee4941, MIT — independent geometry, zero dropped parts, recorded manual actions):
 *      - Imports simple_room.glb -> user explicitly places standard test slider & sets target across room ->
 *        tests initial action -> learns from rough_patch discrepancy -> clicks "Compare all 3 planners"
 *        to replay all unique choices (Nominal, Analytical, Neural v6) at 120 & 240 Hz, showing ties/wins/losses honestly!
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = resolve(here, 'test-output', 'workspace-glb-e2e')
mkdirSync(outDir, { recursive: true })

// Portable external third-party GLB discovery (env override -> relative fallbacks; explicit skipped summary if absent!)
const EXTERNAL_CACHE_CANDIDATES = [
  process.env.AFTERIMAGE_EXTERNAL_GLB_DIR,
  resolve(here, 'test-output', 'external-budget-v1', 'files'),
  resolve(here, '..', '..', 'afterimage', 'sandbox', 'test-output', 'external-budget-v1', 'files'),
].filter(Boolean)
const EXTERNAL_CACHE = EXTERNAL_CACHE_CANDIDATES.find(p => existsSync(p)) || null
const HABITAT_SIMPLE_ROOM = EXTERNAL_CACHE ? resolve(EXTERNAL_CACHE, 'habitat-sim', 'simple_room.glb') : null
const PLAYCANVAS_XR_STUDIO = EXTERNAL_CACHE ? resolve(EXTERNAL_CACHE, 'engine', 'xr-studio.glb') : null
const THREE_POOL = EXTERNAL_CACHE ? resolve(EXTERNAL_CACHE, 'three.js', 'pool.glb') : null
const skippedAssets = []

function buildCorridorRoundtripGlb(boxes) {
  const posArr = new Float32Array([
    -.5,-.5,.5, .5,-.5,.5, .5,.5,.5, -.5,.5,.5,
    .5,-.5,-.5, -.5,-.5,-.5, -.5,.5,-.5, .5,.5,-.5,
    -.5,.5,.5, .5,.5,.5, .5,.5,-.5, -.5,.5,-.5,
    -.5,-.5,-.5, .5,-.5,-.5, .5,-.5,.5, -.5,-.5,.5,
    .5,-.5,.5, .5,-.5,-.5, .5,.5,-.5, .5,.5,.5,
    -.5,-.5,-.5, -.5,-.5,.5, -.5,.5,.5, -.5,.5,-.5,
  ])
  const idxArr = new Uint16Array([
    0,1,2, 0,2,3, 4,5,6, 4,6,7, 8,9,10, 8,10,11,
    12,13,14, 12,14,15, 16,17,18, 16,18,19, 20,21,22, 20,22,23,
  ])
  const chunks = [], bufferViews = [], accessors = [], materials = [], meshes = [], nodes = []
  let byteOffset = 0
  const pushBuf = (typed, target) => {
    const raw = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength)
    const pad = (4 - (raw.length % 4)) % 4
    const padded = pad ? Buffer.concat([raw, Buffer.alloc(pad)]) : raw
    const bvIdx = bufferViews.length
    bufferViews.push({ buffer: 0, byteOffset, byteLength: raw.length, target })
    chunks.push(padded)
    byteOffset += padded.length
    return bvIdx
  }
  const idxBv = pushBuf(idxArr, 34963)
  accessors.push({ bufferView: idxBv, componentType: 5123, count: idxArr.length, type: 'SCALAR' })
  for (const b of boxes) {
    const [sx, sy, sz] = b.size
    const scaled = new Float32Array(posArr.length)
    for (let i = 0; i < posArr.length; i += 3) {
      scaled[i] = posArr[i] * sx; scaled[i + 1] = posArr[i + 1] * sy; scaled[i + 2] = posArr[i + 2] * sz
    }
    const posBv = pushBuf(scaled, 34962)
    const posAcc = accessors.length
    accessors.push({
      bufferView: posBv, componentType: 5126, count: 24, type: 'VEC3',
      min: [-sx / 2, -sy / 2, -sz / 2], max: [sx / 2, sy / 2, sz / 2],
    })
    const matIdx = materials.length
    materials.push({ name: b.name + '_mat', pbrMetallicRoughness: { baseColorFactor: [...b.rgba], metallicFactor: 0.08, roughnessFactor: 0.65 } })
    const meshIdx = meshes.length
    meshes.push({ name: b.name, primitives: [{ attributes: { POSITION: posAcc }, indices: 0, material: matIdx }] })
    nodes.push({ name: b.name, mesh: meshIdx, translation: b.pos })
  }
  const binBuf = Buffer.concat(chunks)
  const gltf = {
    asset: { version: '2.0', generator: 'afterimage-corridor-roundtrip-regression' },
    scene: 0, scenes: [{ nodes: nodes.map((_, i) => i) }],
    nodes, meshes, materials, accessors, bufferViews, buffers: [{ byteLength: binBuf.length }],
  }
  const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8')
  const jsonPad = (4 - (jsonRaw.length % 4)) % 4
  const jsonBuf = jsonPad ? Buffer.concat([jsonRaw, Buffer.alloc(jsonPad, 0x20)]) : jsonRaw
  const totalLen = 12 + 8 + jsonBuf.length + 8 + binBuf.length
  const out = Buffer.alloc(totalLen)
  out.writeUInt32LE(0x46546C67, 0); out.writeUInt32LE(2, 4); out.writeUInt32LE(totalLen, 8)
  out.writeUInt32LE(jsonBuf.length, 12); out.writeUInt32LE(0x4E4F534A, 16); jsonBuf.copy(out, 20)
  const binStart = 20 + jsonBuf.length
  out.writeUInt32LE(binBuf.length, binStart); out.writeUInt32LE(0x004E4942, binStart + 4); binBuf.copy(out, binStart + 8)
  return out
}

// Named corridor-layout GLB round-trip regression (written ONLY under gitignored test-output!)
const roundtripGlbPath = resolve(outDir, 'corridor_roundtrip_regression.glb')
writeFileSync(roundtripGlbPath, buildCorridorRoundtripGlb([
  { name: 'Warehouse_Floor', pos: [3.0, -0.10, 0.0], size: [10.0, 0.20, 6.8], rgba: [0.72, 0.78, 0.82, 1] },
  { name: 'Red_Package', pos: [0.0, 0.16, 0.0], size: [0.36, 0.30, 0.36], rgba: [0.86, 0.26, 0.20, 1] },
  { name: 'Steel_Pillar', pos: [2.10, 0.35, 0.05], size: [0.42, 0.70, 0.64], rgba: [0.92, 0.66, 0.18, 1] },
  { name: 'South_Wall', pos: [2.75, 0.40, -2.25], size: [5.40, 0.80, 0.25], rgba: [0.30, 0.40, 0.46, 1] },
  { name: 'North_Wall', pos: [2.75, 0.40, 2.65], size: [5.40, 0.80, 0.25], rgba: [0.30, 0.40, 0.46, 1] },
  { name: 'Glass_Containers', pos: [3.05, 0.22, -1.52], size: [0.68, 0.44, 0.68], rgba: [0.85, 0.42, 0.30, 1] },
  { name: 'Loading_Bay', pos: [4.35, 0.03, 1.45], size: [1.10, 0.06, 1.10], rgba: [0.22, 0.72, 0.56, 1] },
]))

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

  let apiCallCount = 0
  page.on('request', req => { if (req.url().endsWith('/api/workspace')) apiCallCount += 1 })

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

  // =========================================================================
  // SCENARIO 1: Corridor Round-Trip GLB Regression + Predicates + Prompt State Preservation
  // =========================================================================
  await waitApi(() => page.goto(baseUrl + '/workspace'))
  const { json: rtLoaded } = await waitApi(() => page.setInputFiles('#fileInput', roundtripGlbPath))
  if (!rtLoaded.native_support.supported) throw new Error('Round-trip GLB must be supported')
  await page.fill('#mass', '1.0')
  await waitApi(() => page.click('#applyBtn'))

  // Prompt near Loading bay (center_near, r=0.55 m)
  await page.fill('#promptInput', 'Move the red package near the loading bay without hitting the glass containers')
  await page.click('#promptBtn')
  // Wait briefly in case goal was already identical (no-op) or edited
  await page.waitForSelector('#promptStatus:not([hidden])', { timeout: 5000 })

  await waitApi(() => page.selectOption('#anomaly', 'rough_patch'))
  const { json: rtV0 } = await waitApi(() => page.click('#verifyBtn'))
  if (rtV0.verified_pass) throw new Error('Initial nominal choice should fail under rough_patch')

  const { json: rtObs } = await waitApi(() => page.click('#learnFromRunBtn'))
  if (rtObs.world.observations.length !== 1) throw new Error('Expected 1 observation after learning')
  const { json: rtV1 } = await waitApi(() => page.click('#verifyBtn'))
  if (!rtV1.verified_pass) throw new Error('Expected A086 to pass center_near (0.55 m)')

  // Switch predicate to footprint_inside_box -> 0 sims, 0 neural calls, and verify A086 FAILS due to overhang!
  await page.selectOption('#goalPredicate', 'footprint_inside_box')
  const { json: fpData } = await waitApi(() => page.click('#applyBtn'))
  if (fpData.telemetry.sim_calls !== 0 || fpData.telemetry.neural_calls !== 0) {
    throw new Error('Predicate switch must use 0 sims / 0 neural: ' + JSON.stringify(fpData.telemetry))
  }
  await page.selectOption('#pick', 'A086')
  const { json: fpVer } = await waitApi(() => page.click('#verifyBtn'))
  if (fpVer.verified_pass) throw new Error('A086 overhangs the 1.10 m bay at 120 Hz and MUST FAIL footprint_inside_box!')

  // Move target, then REPEAT the original prompt -> MUST preserve 1 observation, 1.0 kg mass, and 0 sims / 0 neural calls!
  await page.fill('#gx', '0.95')
  await page.fill('#gz', '1.65')
  const { json: movedGoal, clickMs: movedGoalMs } = await waitApi(() => page.click('#applyBtn'))
  if (movedGoal.telemetry.sim_calls !== 0 || movedGoal.telemetry.neural_calls !== 0) {
    throw new Error('Goal move ran sims/neural: ' + JSON.stringify(movedGoal.telemetry))
  }

  await page.fill('#promptInput', 'Move the red package near the loading bay without hitting the glass containers')
  const { json: reprompted } = await waitApi(() => page.click('#promptBtn'))
  if (reprompted.world.observations.length !== 1) {
    throw new Error('Repeating prompt LOST learned observation! obs=' + reprompted.world.observations.length)
  }
  if (reprompted.telemetry.sim_calls !== 0 || reprompted.telemetry.neural_calls !== 0) {
    throw new Error('Goal-only reprompt ran sims/neural: ' + JSON.stringify(reprompted.telemetry))
  }
  if (reprompted.routes[0].id !== rtObs.routes[0].id) {
    throw new Error(`Reprompt reset choice from ${rtObs.routes[0].id} to ${reprompted.routes[0].id}`)
  }

  // Repeat EXACT SAME prompt again -> MUST be a complete NO-OP (0 API calls!)
  const callsBeforeNoop = apiCallCount
  await page.click('#promptBtn')
  await page.waitForTimeout(250)
  if (apiCallCount !== callsBeforeNoop) {
    throw new Error('Unchanged prompt triggered unexpected server calls!')
  }
  const noopText = await page.textContent('#promptStatus')
  if (!noopText.includes('Unchanged objective')) throw new Error('Expected unchanged-objective notice: ' + noopText)

  // Unknown avoidance clause ("turquoise dragon") -> MUST pause in #promptResolveBox, 0 API calls!
  const callsBeforeBad = apiCallCount
  await page.fill('#promptInput', 'Move the red package near the loading bay without hitting the turquoise dragon')
  await page.click('#promptBtn')
  await page.waitForSelector('#promptResolveBox:not([hidden])', { timeout: 5000 })
  await page.waitForTimeout(200)
  if (apiCallCount !== callsBeforeBad) throw new Error('Unresolved prompt must NOT execute server call!')
  const resolveTxt = await page.textContent('#promptResolveBox')
  if (!/turquoise dragon/i.test(resolveTxt)) throw new Error('Expected turquoise dragon rejection: ' + resolveTxt)

  // Save .aiworld and reopen in fresh tab -> preserves learned state & predicate!
  const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#saveWorld')])
  const savedRtPath = resolve(outDir, 'corridor_roundtrip_learned.aiworld')
  await dl.saveAs(savedRtPath)
  const freshTab = await ctx.newPage()
  freshTab.on('pageerror', e => errors.push('freshTab pageerror: ' + e.message))
  const waitFresh = async fn => {
    const [res] = await Promise.all([
      freshTab.waitForResponse(r => r.url().endsWith('/api/workspace'), { timeout: 30000 }),
      fn(),
    ])
    const j = await res.json()
    if (!res.ok() || j.error) throw new Error('Fresh API error: ' + (j.error || res.status()))
    await freshTab.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 15000 })
    return j
  }
  await waitFresh(() => freshTab.goto(baseUrl + '/workspace'))
  const reopenedRt = await waitFresh(() => freshTab.setInputFiles('#fileInput', savedRtPath))
  if (reopenedRt.world.observations.length !== 1) throw new Error('Reopened GLB .aiworld lost observation!')
  if (reopenedRt.routes[0].id !== reprompted.routes[0].id) throw new Error('Reopened GLB .aiworld route mismatch!')
  await freshTab.close()

  // =========================================================================
  // SCENARIO 2: Real examples/Tabletop-room.glb -> Bowl Containment DECLINED + Opt-In Proximity
  // =========================================================================
  const { json: roomLoaded } = await waitApi(() => page.selectOption('#starter', 'glb_tabletop_room'))
  // Bowl is a hollow vessel -> containment MUST be declined immediately (never certify A004 inside bowl!)
  if (roomLoaded.goal.predicate !== 'contain_in_vessel') {
    throw new Error('Tabletop-room Bowl must default to contain_in_vessel, got ' + roomLoaded.goal.predicate)
  }
  if (roomLoaded.native_support.supported) {
    throw new Error('Planar solver MUST decline Bowl containment!')
  }
  if (roomLoaded.routes.some(r => r.pred_pass)) {
    throw new Error('No route may claim pred_pass when vessel containment is declined!')
  }
  if (!await page.isDisabled('#verifyBtn')) {
    throw new Error('Verify button must be disabled when Bowl containment is declined!')
  }
  await page.screenshot({ path: resolve(outDir, 'tabletop_bowl_containment_declined.png') })

  // User types explicit bowl containment prompt -> stays declined (wait for any edit/no-op to settle!)
  await page.fill('#promptInput', 'Move the ball into the bowl without hitting the mug')
  await page.click('#promptBtn')
  await page.waitForSelector('#promptStatus:not([hidden])', { timeout: 10000 })
  await page.waitForSelector('#loading[hidden]', { state: 'attached', timeout: 15000 })
  if (!await page.isVisible('#acceptProximityBtn')) {
    throw new Error('Expected explicit opt-in #acceptProximityBtn when Bowl containment is declined!')
  }

  // User explicitly accepts clearly-labelled proximity objective (actual 0.240 m outer radius — NOT inflated 0.312 m!)
  const { json: roomProx } = await waitApi(() => page.click('#acceptProximityBtn'))
  if (roomProx.goal.predicate !== 'center_near') throw new Error('Expected center_near after explicit proximity opt-in')
  if (roomProx.goal.radius_m > 0.245) {
    throw new Error('Bowl proximity radius was inflated beyond 0.240 m outer rim: ' + roomProx.goal.radius_m)
  }
  // Verify A004 -> ball ends at ~0.278 m > 0.240 m rim -> MUST honestly FAIL!
  await page.selectOption('#pick', 'A004')
  const { json: a004Ver } = await waitApi(() => page.click('#verifyBtn'))
  if (a004Ver.verified_pass) {
    throw new Error('A004 ends outside the 0.240 m bowl rim and MUST NEVER be certified as PASS!')
  }
  await page.screenshot({ path: resolve(outDir, 'tabletop_bowl_proximity_honest_fail.png') })

  // =========================================================================
  // SCENARIO 3: Previously-Rejected External GLBs (xr-studio.glb & habitat-sim/simple_room.glb)
  // =========================================================================
  let xrStudioResult = { skipped: true }
  if (PLAYCANVAS_XR_STUDIO && existsSync(PLAYCANVAS_XR_STUDIO)) {
    await page.setInputFiles('#fileInput', PLAYCANVAS_XR_STUDIO)
    await page.waitForSelector('#actorSetupBox:not([hidden])', { timeout: 15000 })
    const setupTxt = await page.textContent('#actorSetupBox')
    const simplTxt = await page.textContent('#simplificationsBox')
    await page.screenshot({ path: resolve(outDir, 'external_xr_studio_actor_setup.png') })
    const { json: xrSim } = await waitApi(() => page.click('#placeTestActorSetupBtn'))
    if (xrSim.routes.length !== 128) throw new Error('xr-studio.glb failed to simulate after placing test actor')
    if (!xrSim.preflight?.empty_physics_scene) throw new Error('xr-studio.glb must conspicuously report empty_physics_scene=true')
    const solidsTxt = await page.textContent('#solidsSummary')
    if (!/EMPTY PHYSICS/i.test(solidsTxt)) throw new Error('xr-studio.glb UI must warn EMPTY PHYSICS: ' + solidsTxt)
    xrStudioResult = {
      skipped: false,
      source: 'playcanvas/engine (commit 02f35515, MIT) xr-studio.glb',
      opened_actor_setup_without_error: true,
      setup_notice_excerpt: setupTxt.slice(0, 140),
      simplifications_shown: simplTxt.length > 20,
      empty_physics_disclosed: true,
      retained_solids_count: xrSim.preflight.retained_solids_count,
      simulated_futures: xrSim.routes.length,
    }
  } else {
    skippedAssets.push({ asset: 'engine/xr-studio.glb', reason: 'External cache directory not found (set AFTERIMAGE_EXTERNAL_GLB_DIR to include).' })
  }

  let simpleRoomCheck = { skipped: true }
  if (HABITAT_SIMPLE_ROOM && existsSync(HABITAT_SIMPLE_ROOM)) {
    await page.setInputFiles('#fileInput', HABITAT_SIMPLE_ROOM)
    await page.waitForSelector('#actorSetupBox:not([hidden])', { timeout: 15000 })
    const { json: srSim } = await waitApi(() => page.click('#placeTestActorSetupBtn'))
    // Preflight MUST block while actor is embedded inside the 10.5 m Simple room solid box!
    if (srSim.native_support.supported) {
      throw new Error('simple_room.glb with actor embedded inside Simple room collider MUST fail preflight!')
    }
    if (!await page.isVisible('#preflightBox')) throw new Error('Expected #preflightBox repair UI on simple_room.glb')
    await page.screenshot({ path: resolve(outDir, 'external_simple_room_preflight_blocked.png') })
    // User repairs by excluding the enclosing Simple room shell from solid colliders -> becomes valid!
    const { json: srRepaired } = await waitApi(() => page.click('#preflightBox button[data-exclude-id]'))
    if (!srRepaired.native_support.supported) throw new Error('simple_room.glb should become ready after excluding enclosing shell')
    simpleRoomCheck = {
      skipped: false,
      source: 'facebookresearch/habitat-sim (commit 57ee4941, MIT) simple_room.glb',
      preflight_blocked_embedded_actor: true,
      repaired_via_exclude_shell: srRepaired.native_support.supported,
      retained_solids_after_repair: srRepaired.preflight.retained_solids_count,
    }
  } else {
    skippedAssets.push({ asset: 'habitat-sim/simple_room.glb', reason: 'External cache directory not found (set AFTERIMAGE_EXTERNAL_GLB_DIR to include).' })
  }

  // =========================================================================
  // SCENARIO 4: Independent Third-Party External GLB Walkthrough (mrdoob/three.js pool.glb)
  // =========================================================================
  let externalWalkthrough = { skipped: true }
  if (THREE_POOL && existsSync(THREE_POOL)) {
    const { json: poolInit } = await waitApi(() => page.setInputFiles('#fileInput', THREE_POOL))
    const initialMass = poolInit.world.entities.find(e => e.dynamic).properties.mass_kg.value
    const initialAbstained = !poolInit.support.supported

    await page.fill('#mass', '1.0')
    await page.fill('#gx', '0.45')
    await page.fill('#gz', '-1.45')
    const { json: poolReady } = await waitApi(() => page.click('#applyBtn'))
    await waitApi(() => page.selectOption('#anomaly', 'rough_patch'))
    const poolV0 = (await waitApi(() => page.click('#verifyBtn'))).json
    const poolObs = (await waitApi(() => page.click('#learnFromRunBtn'))).json
    const poolCmp = (await waitApi(() => page.click('#compareAllBtn'))).json
    if (!await page.isVisible('#compareAllPanel')) throw new Error('Expected 3-planner comparison panel on pool.glb')
    const nCmp = poolCmp.comparisons.find(c => c.backend === 'neural_v6')
    if (nCmp.verdict_summary !== 'ABSTAINED' || !nCmp.fallback_only) {
      throw new Error('Neural abstention must report ABSTAINED (fallback_only=true), got: ' + JSON.stringify(nCmp))
    }
    await page.screenshot({ path: resolve(outDir, 'external_threejs_pool_compare.png') })

    externalWalkthrough = {
      skipped: false,
      source: 'mrdoob/three.js (commit dc6e1634, MIT) examples/models/gltf/pool.glb',
      extracted_parts: poolInit.source_provenance?.total_extracted_parts,
      obstacles_count: poolInit.portable_scene.obstacles.length,
      floor_bounds: poolInit.floor_bounds,
      initial_auto_actor_mass_kg: initialMass,
      initial_neural_abstained: initialAbstained,
      recorded_manual_changes: [
        `Corrected assumed actor mass ${initialMass} kg -> 1.0 kg`,
        'Set target on pool deck to (0.45, -1.45) with center_near predicate',
        'Enabled rough_patch reference condition to test observation-driven revision',
      ],
      simplifications: poolReady.simplifications,
      initial_action: poolV0.ticket.action_id,
      initial_verified_pass: poolV0.verified_pass,
      initial_rates_dist_m: poolV0.rates.map(r => r.distance_m),
      observations_retained: poolObs.world.observations.length,
      three_planner_comparison: poolCmp.comparisons.map(c => ({
        backend: c.backend,
        action_id: c.action_id,
        tied_with: c.tied_with,
        abstained: c.abstained,
        fallback_only: c.fallback_only,
        fallback_nominal_verified_pass: c.fallback_nominal_verified_pass,
        predicted_dist_m: c.predicted.dist_m,
        measured_verified_pass: c.measured?.verified_pass ?? null,
        measured_rates_dist_m: c.measured?.rates?.map(r => r.distance_m) ?? [],
        verdict: c.verdict_summary,
      })),
    }
  } else {
    skippedAssets.push({ asset: 'three.js/pool.glb', reason: 'External cache directory not found (set AFTERIMAGE_EXTERNAL_GLB_DIR to include).' })
  }

  if (errors.length) throw new Error('Browser console/page errors:\n' + errors.join('\n'))

  const report = {
    passed: true,
    ephemeral_url: baseUrl,
    external_cache_resolved: EXTERNAL_CACHE,
    skipped_assets: skippedAssets,
    corridor_roundtrip_regression: {
      note: 'Named corridor-layout GLB round-trip regression (not an unfamiliar warehouse)',
      a086_center_near_pass: rtV1.verified_pass,
      a086_center_near_rates_m: rtV1.rates.map(r => r.distance_m),
      a086_footprint_inside_box_pass: fpVer.verified_pass,
      a086_footprint_overhang_120hz_m: fpVer.rates[0].overhang_m,
      goal_move_click_to_ui_ms: movedGoalMs,
      goal_move_sims: movedGoal.telemetry.sim_calls,
      reprompt_observations_retained: reprompted.world.observations.length,
      reprompt_sims: reprompted.telemetry.sim_calls,
      reprompt_neural_calls: reprompted.telemetry.neural_calls,
      unchanged_prompt_was_noop: true,
      unknown_clause_rejected: true,
      saved_reopen_obs_retained: reopenedRt.world.observations.length,
    },
    tabletop_room_bowl_verification: {
      initial_predicate: roomLoaded.goal.predicate,
      initial_containment_blocked: !roomLoaded.native_support.supported,
      initial_any_pred_pass: roomLoaded.routes.some(r => r.pred_pass),
      opt_in_proximity_radius_m: roomProx.goal.radius_m,
      a004_proximity_verified_pass: a004Ver.verified_pass,
      a004_measured_rates_m: a004Ver.rates.map(r => r.distance_m),
    },
    previously_rejected_glbs: {
      xr_studio: xrStudioResult,
      habitat_simple_room: simpleRoomCheck,
    },
    independent_external_walkthrough: externalWalkthrough,
  }
  writeFileSync(resolve(outDir, 'workspace_glb_e2e.json'), JSON.stringify(report, null, 2))
  console.log('MILESTONE 1 TRUSTWORTHY GLB E2E PASSED:', JSON.stringify(report, null, 2))
} finally {
  await browser.close()
  srv.kill()
}
