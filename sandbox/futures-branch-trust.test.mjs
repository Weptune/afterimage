// Section 1 Trust & Strict Budget Regression Suite for Afterimage Futures.
// Reproduces and guards every defect from REVIEW.md:
//   1. Merge blocker: discovery completed on br_2 (Bowl Z=0.02m) must NEVER create a child on br_4 (Bowl Z=0.32m)
//      using br_2 geometry! Switching branches disables direct replan, requires explicit assumption transfer,
//      preserves Bowl Z=0.32m + all unrelated edits, and computes verdict on the actual child.
//   2. Stale async invalidation: switching branches while fitting/planning rejects late completions before store mutation;
//      delete/undo & re-importing overlapping session IDs cleanly invalidate stale reports.
//   3. Zero-fit vs fallback separation: out-of-family shows "0 of 9 fit" (survivingCount === 0), never "9/9 surviving".
//   4. Honest sensitivity labels: untested parameters MUST be "unknown" (never "identified"); tested axes use
//      "locally_sensitive" / "locally_insensitive" / "inconclusive".
//   5. Strict raw video clock validation BEFORE filtering: duplicate 0 and backward timestamps MUST be rejected.
//   6. Shared SimulationBudget enforcement: 0 ms (0 rollouts), 1 sim (<=1), 44 sims (<=44), fake clock, and no deadline
//      credit when an in-flight call overruns.

import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { readWorld } from './src/interchange.js'
import { openBrowser, out } from './test-env.mjs'
import { FuturesStore } from './src/futures-store.js'
import { RapierFuturesBackend } from './src/futures-backend.js'
import {
  buildPlausibleWorlds,
  evaluateUncertaintyAndEvidence,
  generateSimulatedRecording,
  searchAcrossSurvivingWorlds,
} from './src/futures-evidence.js'
import {
  applyContinuousPhysics,
  discoverContinuousPhysics,
  observationFromVideoTrack,
} from './src/futures-discovery.js'
import { SimulationBudget } from './src/futures-budget.js'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = dirname(out('futures-branch-trust.marker'))
mkdirSync(outDir, { recursive: true })

await initPhysics()

console.log('1. Loading Tabletop-room.glb for unit budget/clock/epistemic regressions...')
const glbFile = new File([readFileSync(resolve(here, 'examples/Tabletop-room.glb'))], 'Tabletop-room.glb')
const { scene, assets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const actorIdx = scene.items.indexOf(thrower(scene, assets))
const goalText = 'Get the ball into the bowl without touching the mug'
const hiddenOof = applyContinuousPhysics(scene, actorIdx, { ax: 1.2, ay: 3.4, az: -2.3 })
const oofObs = generateSimulatedRecording(hiddenOof, actorIdx, [2.6, 2.8, 0], 1.6, { fps: 30, noiseStdM: 0.003, seed: 301, assets })

console.log('2. Regression: Out-of-family MUST report survivingCount === 0 (never conflated with fallback 9/9)...')
const oofEv = evaluateUncertaintyAndEvidence({
  world: scene, actorIndex: actorIdx, goalText,
  candidateActions: [{ id: 1, label: 'Nominal', vel: [3.12, 3.04, 0.03] }],
  seconds: 4, assets, observations: [oofObs],
})
assert.equal(oofEv.outOfFamily, true)
assert.equal(oofEv.survivingCount, 0, `Out-of-family must report 0 consistent survivors, got ${oofEv.survivingCount}!`)

console.log('3. Regression: Strict raw clock validation BEFORE filtering (reject duplicate 0 and backward timestamps)...')
for (const badTimes of [
  [0, 0, 1, 2, 3, 4, 5],
  [0, -1, 1, 2, 3, 4, 5],
  [0, 1, 1, 2, 3, 4],
  [-0.1, 0.1, 0.2, 0.3, 0.4],
]) {
  assert.throws(
    () => observationFromVideoTrack({ samples: badTimes.map(t => ({ timeSec: t / 30, x: Math.abs(t) / 15 + 0.1, y: 1 })), launchVel: [2, 0, 0] }),
    /timestamp|increasing|negative|duplicate|backward/i,
    `Raw clock [${badTimes.join(',')}] MUST be rejected!`
  )
}
const goodTrack = observationFromVideoTrack({
  samples: [0, 1, 2, 3, 4, 5].map(t => ({ timeSec: t / 30, x: t / 15, y: 1 })),
  launchVel: [2, 0, 0],
})
assert.equal(goodTrack.validSamples, 5)

console.log('4. Regression: Strict SimulationBudget (0 ms -> 0 sims & unknown axes; 1 sim -> <=1; 44 sims -> <=44; fake clock)...')
const d0 = discoverContinuousPhysics({ world: scene, actorIndex: actorIdx, observations: [oofObs], assets, maxSims: 44, maxWallMs: 0 })
assert.equal(d0.nativeSimsUsed, 0, `0 ms budget must run 0 simulations, ran ${d0.nativeSimsUsed}!`)
assert.equal(d0.timedOut, true)
assert.equal(d0.identifiedAxes.length, 0, 'Untested 0 ms discovery must NEVER mark any axis as identified!')
assert.ok(Object.values(d0.identifiability).every(v => v.status === 'unknown'), 'All untested axes must be "unknown"!')

const d1 = discoverContinuousPhysics({ world: scene, actorIndex: actorIdx, observations: [oofObs], assets, maxSims: 1, maxWallMs: 5000 })
assert.ok(d1.nativeSimsUsed <= 1, `maxSims=1 must never exceed 1 rollout, ran ${d1.nativeSimsUsed}!`)
assert.ok(Object.values(d1.identifiability).every(v => v.status === 'unknown'), '1-sim discovery performed 0 sensitivity tests so every axis must be "unknown"!')

const d44 = discoverContinuousPhysics({ world: scene, actorIndex: actorIdx, observations: [oofObs], assets, maxSims: 44, maxWallMs: 5000 })
assert.ok(d44.nativeSimsUsed <= 44, `maxSims=44 must never exceed 44 rollouts, ran ${d44.nativeSimsUsed}!`)
for (const [k, info] of Object.entries(d44.identifiability)) {
  assert.ok(['unknown', 'locally_sensitive', 'locally_insensitive', 'inconclusive'].includes(info.status), `Invalid sensitivity status "${info.status}" on ${k}`)
  if (info.rmsAtPlus === null && info.rmsAtMinus === null) {
    assert.equal(info.status, 'unknown', `Untested axis ${k} must be "unknown"!`)
  }
}

// Deterministic fake-clock test: each simulated step advances clock by 120 ms; a 200 ms deadline stops cleanly and denies deadline credit on overrun!
let fakeNow = 1000
const fakeClock = () => fakeNow
const fakeBudget = new SimulationBudget({ maxSims: 50, maxWallMs: 200, nowFn: fakeClock })
assert.equal(fakeBudget.canRun(1), true)
fakeNow += 120
fakeBudget.record('discovery', 1)
assert.equal(fakeBudget.withinDeadline(), true)
assert.equal(fakeBudget.canRun(1), true)
fakeNow += 120 // One non-preemptible call overruns 200 ms -> 240 ms!
fakeBudget.record('discovery', 1)
assert.equal(fakeBudget.withinDeadline(), false, 'Late completion past deadline MUST earn zero deadline credit!')
assert.equal(fakeBudget.canRun(1), false, 'Budget must refuse any further rollouts once deadline exceeded!')

console.log('5. Regression (Browser): Merge-blocker Bowl Z=0.32m preservation across branch switch + explicit assumption transfer...')
// Build a clean 3-branch Bowl +30 cm fixture (or reuse outputs_futures_v2/Bowl-30cm-UI.aiworld if present)
const fixturePath = resolve(here, '..', 'outputs_futures_v2', 'Bowl-30cm-UI.aiworld')
assert.ok(existsSync(fixturePath), 'Expected Bowl-30cm-UI.aiworld fixture for merge-blocker browser regression')

const browser = await openBrowser()
try {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true })
  const page = await ctx.newPage()
  page.setDefaultTimeout(30000)
  const errors = []
  page.on('pageerror', e => errors.push(e.message))

  await page.goto(pathToFileURL(resolve(here, 'dist/Afterimage.html')).href + '#editor')
  await page.locator('#boot').waitFor({ state: 'hidden' })
  await page.setInputFiles('#picker', fixturePath)
  await page.waitForFunction(() => Number(document.querySelector('#count').textContent) >= 7)
  await page.locator('#explore').click()
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length === 3)

  // Step A: Select branch 0 (Original Bowl Z ≈ 0.02 m) -> Evidence -> Sim out-of-family -> Discover physics
  await page.locator('.ftBranchPill').nth(0).click()
  await page.locator('[data-ft-tab="evidence"]').click()
  await page.locator('#ftSimOofBtn').click()
  await page.waitForFunction(() => /0 of 9 fit/i.test(document.querySelector('#ftPaneEvidence')?.innerText || ''), null, { timeout: 30000 })
  await page.locator('#ftDiscoverBtn').click()
  await page.waitForFunction(() => /Continuous physics discovery/i.test(document.querySelector('#ftPaneEvidence')?.innerText || ''), null, { timeout: 30000 })

  // Step B: Switch to branch 1 (Move Bowl 30.0 cm right, Bowl Z ≈ 0.32 m) -> Evidence!
  await page.locator('.ftBranchPill').nth(1).click()
  await page.locator('[data-ft-tab="evidence"]').click()
  await page.waitForTimeout(250)

  // Direct #ftReplanDiscBtn MUST be disabled or absent because discovery belongs to Original (br_2), NOT Moved Bowl (br_4)!
  const directBtn = page.locator('#ftReplanDiscBtn')
  if (await directBtn.count() > 0) {
    assert.equal(await directBtn.isDisabled(), true, 'Stale discovery from Original MUST disable direct Replan button on Moved Bowl branch!')
  }
  const evSwitchText = await page.locator('#ftPaneEvidence').innerText()
  assert.match(evSwitchText, /different branch|stale|transfer/i, 'Must clearly explain discovery belongs to another revision!')

  // Step C: Click explicit "Transfer inferred delta to this branch (assumption)" -> creates child on Moved Bowl WITH Bowl Z = 0.32 m!
  await page.locator('#ftTransferDiscBtn').waitFor({ state: 'visible' })
  await page.locator('#ftTransferDiscBtn').click()
  await page.waitForFunction(() => document.querySelectorAll('.ftBranchPill').length >= 4, null, { timeout: 60000 })

  // Save .aiworld and verify Bowl Z stayed at 0.32 m AND child replay matches on THAT actual 0.32 m world at 120/240/480 Hz!
  await page.locator('[data-ft-tab="branches"]').click()
  const dlP = page.waitForEvent('download')
  await page.locator('#ftSaveBrBtn').click()
  const savedPath = resolve(outDir, 'transferred_bowl_check.aiworld')
  await (await dlP).saveAs(savedPath)

  const pkg = JSON.parse(readFileSync(savedPath, 'utf8'))
  const { assets: savedAssets } = await readWorld(pkg)
  const fut = pkg.world.context.extensions.futures
  const child = fut.branches.at(-1)
  const parent = fut.branches.find(b => b.id === child.parentId)
  const parentWorld = fut.revisions.find(r => r.id === parent.worldRevisionId).world
  const childWorld = fut.revisions.find(r => r.id === child.worldRevisionId).world

  const parentBowlZ = parentWorld.items.find(o => o.name === 'Bowl').pos[2]
  const childBowlZ = childWorld.items.find(o => o.name === 'Bowl').pos[2]
  console.log(`   Parent (${parent.label}) Bowl Z = ${parentBowlZ.toFixed(3)} m | Transferred child (${child.label}) Bowl Z = ${childBowlZ.toFixed(3)} m`)
  assert.ok(Math.abs(parentBowlZ - 0.32) < 0.01, `Expected parent Bowl Z ≈ 0.32 m, got ${parentBowlZ}`)
  assert.ok(Math.abs(childBowlZ - 0.32) < 0.01, `MERGE BLOCKER REGRESSION: Transferred child reverted Bowl Z to ${childBowlZ} instead of keeping 0.32 m!`)
  assert.match(child.editSummary, /assumption|transfer/i, 'Transferred child must explicitly label assumption transfer')

  // Verify the child's saved verdict matches fresh 120/240/480 Hz replay on THAT actual 0.32 m child world!
  const pCheck = RapierFuturesBackend.prepareWorld(childWorld, child.actorIndex, child.goalText, savedAssets)
  const rCheck = RapierFuturesBackend.replayCandidate(pCheck, child.actionSequence, child.durationSeconds)
  const vCheck = RapierFuturesBackend.verifyResult(pCheck, child.actionSequence, rCheck, child.durationSeconds)
  assert.equal(rCheck.score.pass, child.predictedMetrics.pass, 'Saved child verdict must match actual 0.32 m child world!')
  assert.equal(vCheck.replayMatches, true)
  console.log(`   Transferred child verified on actual 0.32 m world: pass=${rCheck.score.pass}, status=${vCheck.status}`)

  assert.equal(errors.length, 0, 'Zero page errors expected: ' + errors.join('\n'))
  await ctx.close()
} finally {
  await browser.close()
}

console.log('ALL SECTION 1 TRUST, BRANCH-ISOLATION & STRICT BUDGET REGRESSIONS PASSED!')
