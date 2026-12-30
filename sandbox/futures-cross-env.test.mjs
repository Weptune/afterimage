// Cross-Environment Generalization verification suite (Milestone 5).
// Exercises Afterimage Futures across 4 distinct environment kinds:
//   1. Imported 3D GLB scenes (primary tabletop + alternate rearranged/renamed GLB + no-ball auto-add)
//   2. Prompt-built / moving mechanism & contact chain (hinged pendulum relay + procedural prompt world)
//   3. Supported video / recording (FilmPanel real video decode -> Open as world -> Futures + rejected unsupported video)
//   4. Non-projectile articulated controller (Native MuJoCo Sweep arm PD controller + counterfactual mass audit + Futures metadata)

import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { openBrowser, startServer, python as defaultPy, out } from './test-env.mjs'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower, ballFor } from './src/opened.js'
import { buildPrompt } from './src/world-prompt.js'
import { automaticLimits, planner } from './src/planner.js'
import { RapierFuturesBackend } from './src/futures-backend.js'
import { clusterFutures } from './src/futures-cluster.js'
import { interpretFollowUp } from './src/futures-intents.js'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = out('futures-cross-env')
mkdirSync(outDir, { recursive: true })

await initPhysics()

console.log('=== Env 1: Imported 3D GLBs (primary + alternate renamed + no-ball fallback) ===')
for (const [fname, goalText] of [
  ['Tabletop-room.glb', 'Get the ball into the bowl without touching the mug'],
  ['Tabletop-room-alt.glb', 'Get the marble into the dish without touching the cup'],
]) {
  const f = new File([readFileSync(resolve(here, 'examples', fname))], fname)
  const { scene, assets } = await importers.open([f], { root: f, mode: 'world', unit: 'auto', split: 'things' })
  const actor = thrower(scene, assets)
  assert.ok(actor, `Actor found in ${fname}`)
  const aIdx = scene.items.indexOf(actor)
  const prep = RapierFuturesBackend.prepareWorld(scene, aIdx, goalText, assets)
  assert.ok(prep.compiled?.goal, `Goal compiled in ${fname}`)
  const limits = automaticLimits(scene, prep.compiled.goal, 4)
  const plan = planner(scene, prep.compiled.goal, { count: 128, ...limits, seconds: 4 })
  let rows = []
  for (let r = 0; r < 3; r++) {
    const acts = plan(r, rows)
    if (!acts?.length) break
    rows.push(...RapierFuturesBackend.previewBatch(prep, acts, 4))
  }
  const rep = clusterFutures(rows, scene, prep.compiled.goal, aIdx)
  console.log(`   ${fname}: ${rep.totalPassed}/${rep.totalAttempts} passed across ${rep.distinctPassingRoutes} routes (${rep.distinctClusters} total clusters)`)
  assert.ok(rep.totalPassed >= 1, `Expected >= 1 solution on ${fname}`)
}
{
  const f = new File([readFileSync(resolve(here, 'examples', 'Tabletop-room-noball.glb'))], 'Tabletop-room-noball.glb')
  const { scene, assets } = await importers.open([f], { root: f, mode: 'world', unit: 'auto', split: 'things' })
  assert.equal(thrower(scene, assets), null, 'No-ball GLB should have no existing thrower')
  const spare = ballFor(scene, assets)
  assert.ok(spare && spare.kind === 'Ball', 'ballFor must synthesize a valid Ball on clear surface')
  console.log(`   Tabletop-room-noball.glb: auto-synthesized ${spare.name} at [${spare.pos.map(v => v.toFixed(2)).join(', ')}]`)
}

console.log('=== Env 2: Prompt-built world + moving mechanism / contact chain ===')
{
  // 2a. Procedural prompt world with wall & target
  const built = buildPrompt('A red ball, a 1.6 m tall wall 3.5 m away and a blue target 3.5 m beyond the wall. Hit the target without touching the wall.', 42)
  assert.ok(built?.world?.items?.length >= 3, 'Prompt builder must create valid world')
  const actorIdx = built.world.items.findIndex(o => o.dynamic)
  const prep = RapierFuturesBackend.prepareWorld(built.world, actorIdx, built.goal || 'Hit the target without touching the wall', new Map())
  const limits = automaticLimits(built.world, prep.compiled.goal, 4)
  const plan = planner(built.world, prep.compiled.goal, { count: 128, ...limits, seconds: 4 })
  let rows = []
  for (let r = 0; r < 3; r++) {
    const acts = plan(r, rows)
    if (!acts?.length) break
    rows.push(...RapierFuturesBackend.previewBatch(prep, acts, 4))
  }
  const rep = clusterFutures(rows, built.world, prep.compiled.goal, actorIdx)
  console.log(`   Prompt-built wall+target: ${rep.totalPassed}/${rep.totalAttempts} passed, ${rep.distinctClusters} clusters`)
  assert.ok(rep.totalPassed >= 1, 'Expected passing solution on prompt-built scene')

  // 2b. Moving hinged pendulum + domino chain (pendulum-solved.afterimage)
  const pendData = JSON.parse(readFileSync(resolve(here, 'examples/pendulum-solved.afterimage'), 'utf8'))
  const pendScene = pendData.scene
  const pActorIdx = Math.max(0, pendScene.items.findIndex(o => o.dynamic))
  const pGoal = 'Knock over all the dominoes'
  const pPrep = RapierFuturesBackend.prepareWorld(pendScene, pActorIdx, pGoal, new Map())
  const pLimits = automaticLimits(pendScene, pPrep.compiled.goal, 4)
  const pPlan = planner(pendScene, pPrep.compiled.goal, { count: 96, ...pLimits, seconds: 4 })
  let pRows = []
  for (let r = 0; r < 3; r++) {
    const acts = pPlan(r, pRows)
    if (!acts?.length) break
    pRows.push(...RapierFuturesBackend.previewBatch(pPrep, acts, 4))
  }
  const pRep = clusterFutures(pRows, pendScene, pPrep.compiled.goal, pActorIdx)
  const editMass = interpretFollowUp('What if gravity were 6.5?', { world: pendScene, actorIndex: pActorIdx })
  assert.equal(editMass.ok, true)
  console.log(`   Moving hinged pendulum + domino chain: ${pRep.totalPassed}/${pRep.totalAttempts} passed, ${pRep.distinctClusters} clusters`)
  assert.ok(pRep.totalPassed >= 1, 'Expected passing solution on hinged pendulum + domino chain')
}

console.log('=== Env 3 & 4: Real-browser Video (FilmPanel + rejected clip) & Native MuJoCo articulated controller ===')
const pyPath = process.env.AFTERIMAGE_PYTHON || defaultPy
const browser = await openBrowser()
const { server, url } = await startServer({ port: 0, env: { AFTERIMAGE_PYTHON: pyPath } })
try {
  // ---- Env 3: Video learning & rejected unsupported video ----
  const pageFilm = await browser.newPage({ viewport: { width: 1366, height: 768 } })
  pageFilm.setDefaultTimeout(30000)
  await pageFilm.goto(pathToFileURL(resolve(here, 'dist/Afterimage.html')).href + '#film')
  await pageFilm.locator('#boot').waitFor({ state: 'hidden' })
  await pageFilm.locator('.fmDrop').waitFor({ state: 'visible' })

  // 3a. Visibly reject an unsupported / corrupted video file
  const badVideoPath = resolve(outDir, 'unsupported_corrupt.mp4')
  writeFileSync(badVideoPath, Buffer.from('not-a-valid-video-stream'))
  await pageFilm.setInputFiles('#film input[type=file]', badVideoPath)
  await pageFilm.waitForFunction(() => {
    const txt = document.querySelector('#film .fmStatus')?.textContent || ''
    return txt.length > 10
  })
  const rejectMsg = await pageFilm.locator('#film .fmStatus').innerText()
  console.log('   Rejected unsupported clip message:', rejectMsg)
  assert.match(rejectMsg, /cannot play|not|error/i, 'Unsupported clip must be visibly rejected')

  // 3b. Supported real-world video sample ("a full can rolling") -> Learn -> Open as world -> Explore Futures
  await pageFilm.locator('[data-sample="full"]').click()
  await pageFilm.waitForSelector('.fmThing:not([hidden])', { timeout: 120000 })
  await pageFilm.locator('.fmGo').click()
  await pageFilm.waitForSelector('.fmFound:not([hidden])', { timeout: 60000 })
  await pageFilm.locator('.fmOpen').waitFor({ state: 'visible', timeout: 30000 })
  const filmSays = await pageFilm.locator('.fmSays').innerText()
  console.log('   Video learned physics:', filmSays.replace(/\s+/g, ' ').slice(0, 120))
  await pageFilm.screenshot({ path: resolve(outDir, 'shot_env3_video.png') })
  await pageFilm.locator('.fmOpen').click()
  await pageFilm.locator('#explore').waitFor({ state: 'visible' })
  await pageFilm.locator('#explore').click()
  await pageFilm.locator('#futuresInput').waitFor({ state: 'visible' })
  await pageFilm.locator('#futuresInput').fill('What could happen?')
  await pageFilm.locator('#futuresAsk').click()
  await pageFilm.waitForFunction(() => !document.querySelector('#runBatch').hidden && document.querySelectorAll('#ftPaneClusters .ftCard').length >= 1, null, { timeout: 60000 })
  console.log('   Video-derived world explored in Futures cleanly!')
  await pageFilm.close()

  // ---- Env 4: Native MuJoCo articulated controller (Sweep arm PD + mass intervention audit + Futures metadata) ----
  const pageMj = await browser.newPage({ viewport: { width: 1366, height: 768 }, acceptDownloads: true })
  pageMj.setDefaultTimeout(30000)
  await pageMj.goto(url + '/#mujoco')
  await pageMj.waitForFunction(() => document.body.classList.contains('native'), null, { timeout: 30000 })
  assert.equal(await pageMj.locator('#mjTitle').textContent(), 'Sweep arm')

  // Simulate baseline PD controller & run Counterfactual Audit (1.5x load: Fixed replay vs Reactive feedback)
  await pageMj.locator('#mjRun').click()
  await pageMj.waitForFunction(() => document.querySelector('#mjCheck')?.className === 'good' && !document.querySelector('#mjAuditRun').disabled, null, { timeout: 30000 })
  await pageMj.locator('#mjAuditRun').click()
  await pageMj.waitForFunction(() => !document.querySelector('#mjAuditDock').hidden && document.querySelectorAll('#mjAuditCards .auditCard').length >= 3, null, { timeout: 30000 })
  const cardsText = await pageMj.locator('#mjAuditCards').innerText()
  console.log('   MuJoCo articulated audit cards:', cardsText.replace(/\s+/g, ' '))
  assert.match(cardsText, /Fixed replay/i)
  assert.match(cardsText, /Full feedback/i)
  await pageMj.screenshot({ path: resolve(outDir, 'shot_env4_mujoco.png') })

  // Save .aiworld and verify shared Futures metadata envelope!
  const dlP = pageMj.waitForEvent('download')
  await pageMj.locator('#mjSave').click()
  const dl = await dlP
  const savedMj = JSON.parse(readFileSync(await dl.path(), 'utf8'))
  const futExt = savedMj.world.context.extensions.futures
  assert.equal(futExt.format, 'afterimage-futures-session')
  assert.equal(futExt.engine, 'mujoco')
  assert.equal(futExt.capabilities.supportsReactivePolicy, true)
  assert.ok(futExt.branches.some(b => b.editKind === 'fixed_command_replay'), 'Must distinguish fixed command replay')
  assert.ok(futExt.branches.some(b => b.editKind === 'reactive_policy_rerun'), 'Must distinguish reactive closed-loop policy')
  console.log('   MuJoCo .aiworld saved with shared Futures metadata:', futExt.branches.map(b => b.label).join(' | '))
  await pageMj.close()

  console.log('ALL 4 CROSS-ENVIRONMENT GENERALIZATION TESTS PASSED!')
} finally {
  await browser.close()
  server.kill()
}
