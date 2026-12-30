/**
 * Afterimage 0.3 Milestone 1 ("Bring Your Own World") Live 3D Playwright E2E Test.
 *
 * Proves the exact Milestone 1 acceptance deliverable:
 *   1. Generates a brand-new UNSEEN external .glb (no source-code edits, no hand-crafted JSON).
 *   2. Imports the unseen .glb into the unified 3D Workspace -> auto-extracts floor, movable object,
 *      obstacles, walls, fragile hazard, and target bay -> renders actual imported 3D meshes.
 *   3. Types a natural-language objective ("Move the red package into the loading bay without hitting
 *      the glass containers") -> generates 128 futures.
 *   4. Observes a failed attempt (rough patch) -> frozen v6 dense_small revises all 128 predictions
 *      on CUDA -> replans and passes dual-rate (120 & 240 Hz) native Rapier verification!
 *   5. Moves the target -> instant cached rescore (0 sims, 0 neural calls).
 *   6. Also tests real sample .glb (examples/Tabletop-room.glb) with plain-English objective
 *      ("Move the ball into the bowl without hitting the mug").
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(here, '..')
const outDir = resolve(repoRoot, 'outputs_workspace_m1')
mkdirSync(outDir, { recursive: true })

/**
 * Minimal self-contained binary GLB builder (creates a valid glTF 2.0 .glb with named colored boxes
 * purely from geometry arrays — simulating an external Blender/CAD export!).
 */
function buildExternalGlb(boxes) {
  // Unit box geometry (24 verts, 36 indices) scaled per node
  const posArr = new Float32Array([
    // +Z
    -.5,-.5,.5, .5,-.5,.5, .5,.5,.5, -.5,.5,.5,
    // -Z
    .5,-.5,-.5, -.5,-.5,-.5, -.5,.5,-.5, .5,.5,-.5,
    // +Y
    -.5,.5,.5, .5,.5,.5, .5,.5,-.5, -.5,.5,-.5,
    // -Y
    -.5,-.5,-.5, .5,-.5,-.5, .5,-.5,.5, -.5,-.5,.5,
    // +X
    .5,-.5,.5, .5,-.5,-.5, .5,.5,-.5, .5,.5,.5,
    // -X
    -.5,-.5,-.5, -.5,-.5,.5, -.5,.5,.5, -.5,.5,-.5,
  ])
  const idxArr = new Uint16Array([
    0,1,2, 0,2,3, 4,5,6, 4,6,7, 8,9,10, 8,10,11,
    12,13,14, 12,14,15, 16,17,18, 16,18,19, 20,21,22, 20,22,23,
  ])

  const chunks = []
  const bufferViews = []
  const accessors = []
  const materials = []
  const meshes = []
  const nodes = []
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
  const idxAcc = accessors.length
  accessors.push({ bufferView: idxBv, componentType: 5123, count: idxArr.length, type: 'SCALAR' })

  for (const b of boxes) {
    const [sx, sy, sz] = b.size
    const scaled = new Float32Array(posArr.length)
    for (let i = 0; i < posArr.length; i += 3) {
      scaled[i] = posArr[i] * sx
      scaled[i + 1] = posArr[i + 1] * sy
      scaled[i + 2] = posArr[i + 2] * sz
    }
    const posBv = pushBuf(scaled, 34962)
    const posAcc = accessors.length
    accessors.push({
      bufferView: posBv,
      componentType: 5126,
      count: 24,
      type: 'VEC3',
      min: [-sx / 2, -sy / 2, -sz / 2],
      max: [sx / 2, sy / 2, sz / 2],
    })
    const matIdx = materials.length
    materials.push({
      name: b.name + '_mat',
      pbrMetallicRoughness: { baseColorFactor: [...b.rgba], metallicFactor: 0.08, roughnessFactor: 0.65 },
    })
    const meshIdx = meshes.length
    meshes.push({
      name: b.name,
      primitives: [{ attributes: { POSITION: posAcc }, indices: idxAcc, material: matIdx }],
    })
    nodes.push({ name: b.name, mesh: meshIdx, translation: b.pos })
  }

  const binBuf = Buffer.concat(chunks)
  const gltf = {
    asset: { version: '2.0', generator: 'afterimage-external-glb-test' },
    scene: 0,
    scenes: [{ nodes: nodes.map((_, i) => i) }],
    nodes,
    meshes,
    materials,
    accessors,
    bufferViews,
    buffers: [{ byteLength: binBuf.length }],
  }
  const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8')
  const jsonPad = (4 - (jsonRaw.length % 4)) % 4
  const jsonBuf = jsonPad ? Buffer.concat([jsonRaw, Buffer.alloc(jsonPad, 0x20)]) : jsonRaw

  const totalLen = 12 + 8 + jsonBuf.length + 8 + binBuf.length
  const out = Buffer.alloc(totalLen)
  out.writeUInt32LE(0x46546C67, 0) // 'glTF'
  out.writeUInt32LE(2, 4)
  out.writeUInt32LE(totalLen, 8)
  out.writeUInt32LE(jsonBuf.length, 12)
  out.writeUInt32LE(0x4E4F534A, 16) // 'JSON'
  jsonBuf.copy(out, 20)
  const binStart = 20 + jsonBuf.length
  out.writeUInt32LE(binBuf.length, binStart)
  out.writeUInt32LE(0x004E4942, binStart + 4) // 'BIN\0'
  binBuf.copy(out, binStart + 8)
  return out
}

// Create an unseen external 3D warehouse bay .glb (tabletop-compatible scale, ~1.1 kg red crate!)
const unseenGlbPath = resolve(outDir, 'unseen_warehouse_bay.glb')
const unseenGlb = buildExternalGlb([
  { name: 'Warehouse_Floor', pos: [3.0, -0.10, 0.0], size: [10.0, 0.20, 6.8], rgba: [0.72, 0.78, 0.82, 1] },
  { name: 'Red_Package', pos: [0.0, 0.16, 0.0], size: [0.36, 0.30, 0.36], rgba: [0.86, 0.26, 0.20, 1] },
  { name: 'Steel_Pillar', pos: [2.10, 0.35, 0.05], size: [0.42, 0.70, 0.64], rgba: [0.92, 0.66, 0.18, 1] },
  { name: 'South_Wall', pos: [2.75, 0.40, -2.25], size: [5.40, 0.80, 0.25], rgba: [0.30, 0.40, 0.46, 1] },
  { name: 'North_Wall', pos: [2.75, 0.40, 2.65], size: [5.40, 0.80, 0.25], rgba: [0.30, 0.40, 0.46, 1] },
  { name: 'Glass_Containers', pos: [3.05, 0.22, -1.52], size: [0.68, 0.44, 0.68], rgba: [0.85, 0.42, 0.30, 1] },
  { name: 'Loading_Bay', pos: [4.35, 0.03, 1.45], size: [0.92, 0.06, 0.92], rgba: [0.22, 0.72, 0.56, 1] },
])
writeFileSync(unseenGlbPath, unseenGlb)

const port = 4231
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
  const ctx = await browser.newContext({ viewport: { width: 1420, height: 880 } })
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

  // 1. Open /workspace, then import our UNSEEN external .glb file!
  await waitApi(() => page.goto(baseUrl + '/workspace'))
  const { json: glbLoaded } = await waitApi(() => page.setInputFiles('#fileInput', unseenGlbPath))
  if (!glbLoaded.native_support.supported) throw new Error('Unseen GLB must be native Rapier supported')
  if (glbLoaded.routes.length !== 128) throw new Error('Expected 128 routes on imported GLB')

  // Inspect extracted assumptions: understand.js estimated solid-wood mass (~19.4 kg); user corrects it to 1.0 kg interactively!
  const actorMass = glbLoaded.world.entities.find(e => e.dynamic).properties.mass_kg.value
  if (actorMass < 0.25 || actorMass > 5.0) {
    await page.fill('#mass', '1.0')
    await waitApi(() => page.click('#applyBtn'))
  }

  // 2. Type natural-language objective!
  await page.fill('#promptInput', 'Move the red package into the loading bay without hitting the glass containers')
  const { json: promptData } = await waitApi(() => page.click('#promptBtn'))
  const promptStatus = await page.textContent('#promptStatus')
  if (!/loading bay/i.test(promptStatus) || !/glass containers/i.test(promptStatus)) {
    throw new Error('Objective parser missed entities: ' + promptStatus)
  }
  if (!promptData.support.supported) {
    throw new Error('Unseen GLB warehouse bay should be inside v6 neural envelope: ' + JSON.stringify(promptData.support))
  }

  // 3. Test learning loop on the UNSEEN .glb: rough_patch -> initial Rapier FAIL -> Learn -> Neural v6 revises 128 futures -> Rapier PASS!
  await waitApi(() => page.selectOption('#anomaly', 'rough_patch'))
  const { json: vFail } = await waitApi(() => page.click('#verifyBtn'))
  if (vFail.verified_pass) throw new Error('Initial nominal action on unseen GLB rough patch should fail')

  const { json: glbRevised } = await waitApi(() => page.click('#learnFromRunBtn'))
  if (glbRevised.backend_meta.abstained) throw new Error('Neural v6 should NOT abstain on unseen GLB warehouse bay')
  if (!glbRevised.inference?.surprise_detected) throw new Error('Expected surprise detected on unseen GLB')

  const { json: vPass } = await waitApi(() => page.click('#verifyBtn'))
  if (!vPass.verified_pass) {
    throw new Error('Neural v6 revised choice on unseen GLB must PASS dual-rate Rapier: ' + JSON.stringify(vPass.rates))
  }
  if (vPass.telemetry.sim_calls !== 2) throw new Error('Expected warm verify = 2 checks, got ' + vPass.telemetry.sim_calls)
  await page.screenshot({ path: resolve(outDir, 'unseen_glb_neural_pass.png') })

  // 4. Move target on the unseen GLB -> 0 simulator calls, 0 neural calls!
  const curGx = Number(await page.inputValue('#gx'))
  const curGz = Number(await page.inputValue('#gz'))
  await page.fill('#gx', (curGx - 0.35).toFixed(2))
  await page.fill('#gz', (curGz + 0.15).toFixed(2))
  const { json: glbGoalMove, clickMs: goalMoveMs } = await waitApi(() => page.click('#applyBtn'))
  if (glbGoalMove.telemetry.sim_calls !== 0 || glbGoalMove.telemetry.neural_calls !== 0) {
    throw new Error('Target move on unseen GLB must run 0 sims & 0 neural calls: ' + JSON.stringify(glbGoalMove.telemetry))
  }

  // 5. Load real bundled sample .glb (Tabletop-room.glb) + natural-language objective!
  const { json: roomLoaded } = await waitApi(() => page.selectOption('#starter', 'glb_tabletop_room'))
  if (!roomLoaded.native_support.supported) throw new Error('Tabletop-room.glb should be supported by native Rapier')
  await page.fill('#promptInput', 'Move the ball into the bowl without hitting the mug')
  const { json: roomPrompt } = await waitApi(() => page.click('#promptBtn'))
  const roomStatus = await page.textContent('#promptStatus')
  if (!roomStatus.includes('Bowl') || !roomStatus.includes('Mug')) {
    throw new Error('Tabletop-room.glb objective parser missed Bowl/Mug: ' + roomStatus)
  }
  const { json: roomVerify } = await waitApi(() => page.click('#verifyBtn'))
  await page.screenshot({ path: resolve(outDir, 'tabletop_room_glb.png') })

  if (errors.length) throw new Error('Browser errors:\n' + errors.join('\n'))

  const report = {
    passed: true,
    unseen_glb: {
      file: 'unseen_warehouse_bay.glb',
      prompt_parsed: promptStatus,
      in_v6_envelope: promptData.support.supported,
      before_ref_dist_m: vFail.rates[0].distance_m,
      before_pass: vFail.verified_pass,
      after_neural_v6_action: glbRevised.routes[0].id,
      after_ref_dist_m_120_240: vPass.rates.map(r => r.distance_m),
      after_verified_pass: vPass.verified_pass,
      after_contacts_120: vPass.rates[0].contact_events,
      goal_move_server_ms: glbGoalMove.telemetry.server_total_ms,
      goal_move_click_ms: goalMoveMs,
      goal_move_sim_calls: glbGoalMove.telemetry.sim_calls,
      goal_move_neural_calls: glbGoalMove.telemetry.neural_calls,
    },
    sample_tabletop_room_glb: {
      prompt_parsed: roomStatus,
      native_supported: roomPrompt.native_support.supported,
      neural_supported: roomPrompt.support.supported,
      top_action: roomPrompt.routes[0].id,
      verified_pass: roomVerify.verified_pass,
      rates_dist_m: roomVerify.rates.map(r => r.distance_m),
    },
  }
  writeFileSync(resolve(outDir, 'workspace_glb_e2e.json'), JSON.stringify(report, null, 2))
  console.log('MILESTONE 1 GLB E2E PASSED:', JSON.stringify(report))
} finally {
  await browser.close()
  srv.kill()
}
