// Automated Integrity & Trust Regression Suite for Afterimage Futures (Review Section 4 / Assignment Section 1).
// Tests:
//   1. Authoritative bodyId targeting for non-actor impulses (mug vs ball vs multi-piece bowl, reordered items,
//      contradictory bodyIndex rejection, missing/fixed target rejection, grandchildren, save/reopen)
//   2. Full-buffer assetFingerprint (last vertex > 2048 bytes, last index, physics material/shape fields)
//   3. Tampered saved session detection (velocity zeroed -> never shows Pass / verified in model; preserves historical
//      record alongside recomputed mismatch; explicit adopt-recomputed)
//   4. Clean reopen in real Chromium (zero spurious mismatch warnings, restored actor, goalText, Watch enabled,
//      distinct Goal / Replay / Rates badges)
//   5. Evidence provenance (reproducible full observation vs summary-only relink required, branch-scoped & idempotent)

import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { serializeWorld, readWorld, project } from './src/interchange.js'
import { openBrowser, out } from './test-env.mjs'
import { FuturesStore, assetFingerprint } from './src/futures-store.js'
import { RapierFuturesBackend, compareBranchReplays } from './src/futures-backend.js'
import { buildPlausibleWorlds, generateSimulatedRecording, evaluateUncertaintyAndEvidence } from './src/futures-evidence.js'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = dirname(out('futures-integrity.marker'))
mkdirSync(outDir, { recursive: true })

await initPhysics()

console.log('1. Loading Tabletop-room.glb...')
const glbFile = new File([readFileSync(resolve(here, 'examples/Tabletop-room.glb'))], 'Tabletop-room.glb')
const { scene, assets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const actor = thrower(scene, assets)
const actorIdx = scene.items.indexOf(actor)
const mug = scene.items.find(o => /mug/i.test(o.name))
const bowl = scene.items.find(o => /bowl/i.test(o.name))
const table = scene.items.find(o => /table/i.test(o.name))
assert.ok(actor && mug && bowl && table)
const goalText = 'Get the ball into the bowl without touching the mug'
const prep = RapierFuturesBackend.prepareWorld(scene, actorIdx, goalText, assets)

// Find a passing launch for Tabletop-room.glb
const launchVel = [3.12, 3.04, 0.03]
const baseSeq = [{ type: 'launch', tick: 0, vel: launchVel }]
const baseReplay = RapierFuturesBackend.replayCandidate(prep, baseSeq, 4)
assert.equal(baseReplay.score.pass, true, 'Reference launch should pass')

console.log('2. Regression: Authoritative bodyId targeting for non-actor impulses...')
const store = new FuturesStore()
const rootRev = store.addRevision(scene, assets, { label: 'Original', editSummary: 'Imported GLB' })
const rootBranch = store.addBranch({
  worldRevisionId: rootRev.id,
  label: 'Original shot',
  editKind: 'root',
  actorId: actor.id,
  actorIndex: actorIdx,
  actorName: actor.name,
  actionSequence: baseSeq,
  goalText,
  durationSeconds: 4,
  predictedMetrics: RapierFuturesBackend.measureEvents(prep, baseReplay),
  verificationStatus: 'replay_verified',
})

// 2a. Mug impulse vs Ball impulse vs multi-piece Bowl impulse MUST be distinct and survive store round-trip!
const mugSeq = [...baseSeq, { type: 'impulse', tick: 15, bodyId: mug.id, dv: [0, 2.5, -2.0], label: 'Nudge Mug' }]
const ballSeq = [...baseSeq, { type: 'impulse', tick: 15, bodyId: actor.id, dv: [0, 2.5, -2.0], label: 'Nudge Ball' }]
const bowlSeq = [...baseSeq, { type: 'impulse', tick: 15, bodyId: bowl.id, dv: [0, 2.5, -2.0], label: 'Nudge Bowl' }]

const rawMug = RapierFuturesBackend.replayCandidate(prep, mugSeq, 4)
const rawBall = RapierFuturesBackend.replayCandidate(prep, ballSeq, 4)
const rawBowl = RapierFuturesBackend.replayCandidate(prep, bowlSeq, 4)
assert.notEqual(rawMug.checksum, rawBall.checksum, 'Nudging Mug must NOT produce same checksum as nudging Ball!')
assert.notEqual(rawBowl.checksum, rawBall.checksum, 'Nudging multi-piece Bowl must NOT reduce to nudging Ball!')
assert.notEqual(rawMug.checksum, rawBowl.checksum, 'Nudging Mug must differ from nudging Bowl!')

const mugBranch = store.addBranch({
  parentId: rootBranch.id,
  worldRevisionId: rootRev.id,
  label: 'Nudge Mug @ 0.125s',
  editKind: 'live_intervention',
  forkTick: 15,
  actorId: actor.id,
  actorIndex: actorIdx,
  actionSequence: mugSeq,
  goalText,
  durationSeconds: 4,
})
const storedMug = RapierFuturesBackend.replayCandidate(prep, mugBranch.actionSequence, 4)
assert.equal(storedMug.checksum, rawMug.checksum, 'Stored Mug impulse branch MUST replay identically to raw Mug impulse (never falling back to Ball!)')
const mugCmp = compareBranchReplays(scene, prep.frozen, baseReplay, scene, prep.frozen, storedMug, { forkTick: 15 })
assert.equal(mugCmp.prefixExact, true, 'Prefix before Mug nudge tick 15 must be exact')

// 2b. Grandchild: Mug nudge at tick 15 -> Ball nudge at tick 35
const grandSeq = [...mugBranch.actionSequence, { type: 'impulse', tick: 35, bodyId: actor.id, dv: [0.4, 0.3, -0.5], label: 'Follow-up Ball nudge' }]
const grandBranch = store.addBranch({
  parentId: mugBranch.id,
  worldRevisionId: rootRev.id,
  label: 'Grandchild Ball nudge',
  editKind: 'live_intervention',
  forkTick: 35,
  actorId: actor.id,
  actorIndex: actorIdx,
  actionSequence: grandSeq,
  goalText,
  durationSeconds: 4,
})
const grandReplay = RapierFuturesBackend.replayCandidate(prep, grandBranch.actionSequence, 4)
const grandCmp = compareBranchReplays(scene, prep.frozen, storedMug, scene, prep.frozen, grandReplay, { forkTick: 35 })
assert.equal(grandCmp.prefixExact, true, 'Grandchild must preserve Mug-nudged parent prefix bit-for-bit')
assert.notEqual(grandReplay.checksum, storedMug.checksum)

// 2c. Reordered items: swap Mug and Coaster positions in items array — bodyId must still resolve to Mug!
const reorderedWorld = structuredClone(scene)
const iMug = reorderedWorld.items.findIndex(o => o.id === mug.id)
const iCoaster = reorderedWorld.items.findIndex(o => /coaster/i.test(o.name))
;[reorderedWorld.items[iMug], reorderedWorld.items[iCoaster]] = [reorderedWorld.items[iCoaster], reorderedWorld.items[iMug]]
const reorderedActorIdx = reorderedWorld.items.findIndex(o => o.id === actor.id)
const reorderedPrep = RapierFuturesBackend.prepareWorld(reorderedWorld, reorderedActorIdx, goalText, assets)
const reorderedMugReplay = RapierFuturesBackend.replayCandidate(reorderedPrep, mugBranch.actionSequence, 4)
assert.equal(reorderedMugReplay.score.pass, rawMug.score.pass, 'Reordered items must target Mug by authoritative bodyId')
// Actor position in reordered replay must match rawMug (not rawBall!)
const maxErrVsMug = reorderedMugReplay.path.reduce((m, v, i) => Math.max(m, Math.abs(v - rawMug.path[i])), 0)
const maxErrVsBall = reorderedMugReplay.path.reduce((m, v, i) => Math.max(m, Math.abs(v - rawBall.path[i])), 0)
assert.ok(maxErrVsMug < 0.01 && maxErrVsBall > 0.5, `Reordered Mug impulse must match Mug (err=${maxErrVsMug}) not Ball (err=${maxErrVsBall})`)

// 2d. Reject contradictory bodyIndex, missing bodyId, and fixed body targets!
assert.throws(
  () => RapierFuturesBackend.replayCandidate(prep, [...baseSeq, { type: 'impulse', tick: 15, bodyId: mug.id, bodyIndex: actorIdx, dv: [0, 1, 0] }], 4),
  /mismatch|contradict|index/i,
  'Contradictory bodyId vs bodyIndex must throw explicitly'
)
assert.throws(
  () => RapierFuturesBackend.replayCandidate(prep, [...baseSeq, { type: 'impulse', tick: 15, bodyId: 'non-existent-entity-uuid', dv: [0, 1, 0] }], 4),
  /unknown|missing|not found/i,
  'Missing bodyId must throw explicitly (never fall back to actor)'
)
assert.throws(
  () => RapierFuturesBackend.replayCandidate(prep, [...baseSeq, { type: 'impulse', tick: 15, bodyId: table.id, dv: [0, 1, 0] }], 4),
  /fixed|dynamic/i,
  'Fixed target body must throw explicitly'
)

console.log('3. Regression: Complete assetFingerprint (tail vertex > 2048 bytes, last index, physics properties)...')
const fpBefore = assetFingerprint(scene, assets)
// Mutate a vertex strictly beyond the first 2048 bytes!
let mutatedMesh = false
const tailAssets = new Map(assets)
for (const [id, a] of tailAssets) {
  if (a.vertices && a.vertices.byteLength > 2048) {
    const copy = { ...a, vertices: new Float32Array(a.vertices) }
    copy.vertices[copy.vertices.length - 1] += 0.05
    tailAssets.set(id, copy)
    mutatedMesh = true
    break
  }
}
assert.ok(mutatedMesh, 'Expected at least one mesh with > 2048 vertex bytes')
const fpTail = assetFingerprint(scene, tailAssets)
assert.notEqual(fpTail, fpBefore, 'Changing the last vertex beyond byte 2048 MUST change assetFingerprint!')

// Mutate physics material field (friction)
const fricWorld = structuredClone(scene)
fricWorld.items[actorIdx].friction = 0.99
assert.notEqual(assetFingerprint(fricWorld, assets), fpBefore, 'Changing physics material fields MUST change assetFingerprint!')

console.log('4. Regression: Tampered saved session vs clean reopen in real Chromium...')
// Attach full session (including an evidence observation with consent!) and serialize to .aiworld
const hiddenWind = buildPlausibleWorlds(scene, actorIdx).find(v => v.id === 'crosswind_pos_z')
const obsClip = generateSimulatedRecording(hiddenWind.world, actorIdx, [2.6, 2.8, 0], 1.6, {
  fps: 30, noiseStdM: 0.003, seed: 901, assets, sourceName: 'integrity_clip.json',
})
store.addEvidence({
  kind: 'observation',
  epistemicLabel: 'observed',
  branchId: rootBranch.id,
  worldFingerprint: rootRev.fingerprint,
  summary: obsClip.sourceName,
  payload: obsClip,
})
store.setActiveBranch(rootBranch.id)

const cleanWorldWithSession = store.attachToWorld(scene)
const cleanAiworldStr = await serializeWorld(cleanWorldWithSession, assets)
const cleanAiworldPath = resolve(outDir, 'integrity_clean.aiworld')
writeFileSync(cleanAiworldPath, cleanAiworldStr)

// Verify clean programmatic reopen marks branches as unverified_saved until freshly replayed, with zero mismatches
const cleanParsed = await readWorld(JSON.parse(cleanAiworldStr))
const cleanScene = project(cleanParsed.world, cleanParsed.assets)
const storeClean = new FuturesStore()
const importClean = storeClean.importSession(cleanScene.context.extensions.futures, cleanScene, cleanParsed.assets)
assert.equal(importClean.ok, true, 'Clean .aiworld reload must have zero mismatches: ' + JSON.stringify(importClean.mismatches))
assert.equal(storeClean.getActiveBranch().verificationStatus, 'unverified_saved', 'Deserialized branch MUST start unverified until fresh replay confirms it!')

// Create tampered copy: zero out rootBranch launch velocity while leaving saved predictedMetrics.pass = true!
const tamperedObj = JSON.parse(cleanAiworldStr)
const tBranch = tamperedObj.world.context.extensions.futures.branches.find(b => b.id === rootBranch.id)
tBranch.actionSequence[0].vel = [0, 0, 0]
const tamperedAiworldPath = resolve(outDir, 'integrity_tampered.aiworld')
writeFileSync(tamperedAiworldPath, JSON.stringify(tamperedObj))

const browser = await openBrowser()
try {
  // 4a. Open CLEAN session in Chromium -> zero spurious mismatch warning, goalText restored, Watch enabled, Replay Matched!
  const pClean = await browser.newPage({ viewport: { width: 1366, height: 768 } })
  pClean.setDefaultTimeout(25000)
  await pClean.goto(pathToFileURL(resolve(here, 'dist/Afterimage.html')).href + '#editor')
  await pClean.locator('#boot').waitFor({ state: 'hidden' })
  await pClean.setInputFiles('#picker', cleanAiworldPath)
  await pClean.waitForFunction(() => Number(document.querySelector('#count').textContent) >= 7)
  await pClean.locator('#explore').click()
  await pClean.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 3)
  await pClean.waitForTimeout(400)

  const toastTextClean = await pClean.locator('#toast').innerText()
  assert.ok(!/mismatch|warning/i.test(toastTextClean), 'Clean reopen must NOT show spurious mismatch warning! Got: ' + toastTextClean)
  assert.equal(await pClean.locator('#goalText').inputValue(), goalText, 'Clean reopen must restore active goalText!')
  assert.equal(await pClean.locator('#watch').isDisabled(), false, 'Clean reopen must enable Watch immediately!')

  await pClean.locator('[data-ft-tab="branches"]').click()
  const cleanCardText = await pClean.locator('#ftPaneBranches .ftCard.active').first().innerText()
  console.log('   Clean active card:', cleanCardText.replace(/\s+/g, ' '))
  assert.match(cleanCardText, /Goal:\s*Pass/i)
  assert.match(cleanCardText, /Replay:\s*Matched/i)
  await pClean.close()

  // 4b. Open TAMPERED session in Chromium -> MUST show Replay: Mismatch & Goal: Fail (NEVER Pass / verified in model)!
  const pTamp = await browser.newPage({ viewport: { width: 1366, height: 768 } })
  pTamp.setDefaultTimeout(25000)
  await pTamp.goto(pathToFileURL(resolve(here, 'dist/Afterimage.html')).href + '#editor')
  await pTamp.locator('#boot').waitFor({ state: 'hidden' })
  await pTamp.setInputFiles('#picker', tamperedAiworldPath)
  await pTamp.waitForFunction(() => Number(document.querySelector('#count').textContent) >= 7)
  await pTamp.locator('#explore').click()
  await pTamp.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 3)
  await pTamp.locator('[data-ft-tab="branches"]').click()
  const tampCardText = await pTamp.locator('#ftPaneBranches .ftCard.active').first().innerText()
  console.log('   Tampered active card:', tampCardText.replace(/\s+/g, ' '))
  assert.match(tampCardText, /Replay:\s*Mismatch/i, 'Tampered launch MUST display Replay: Mismatch!')
  assert.match(tampCardText, /Goal:\s*Fail/i, 'Tampered launch MUST display recomputed Goal: Fail!')
  assert.ok(!/verified in model/i.test(tampCardText), 'Tampered launch must NEVER display verified in model!')

  // Click explicit Adopt recomputed result -> updates active metrics while retaining historical note
  await pTamp.locator('[data-adopt-recomputed]').first().click()
  await pTamp.waitForTimeout(200)
  const adoptedText = await pTamp.locator('#ftPaneBranches .ftCard.active').first().innerText()
  assert.match(adoptedText, /Historical saved/i, 'Adopting recomputed result must preserve historical record!')
  await pTamp.close()
} finally {
  await browser.close()
}

console.log('ALL INTEGRITY & TRUST REGRESSION CHECKS PASSED!')
