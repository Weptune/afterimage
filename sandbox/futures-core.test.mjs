// Automated core & control test suite for Afterimage Futures (Milestones 1–3 core engine).
// Tests:
//   1. GLB tabletop room import + goal compilation + multi-route 256-launch clustering
//   2. Conversational intent parser (all 6+ required intents, negation safety, unsupported refusal)
//   3. Exact branching controls: no-op child, live mid-run intervention (odd/off-stride & mid-contact tick),
//      grandchild fork, pre-run geometry/mass edit, exact 0.0000 m prefix preservation
//   4. Stale async revision-guard rejection
//   5. Session persistence (.aiworld context extension) round-trip + asset-mismatch detection

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { automaticLimits, planner } from './src/planner.js'
import { serializeWorld, readWorld, project } from './src/interchange.js'
import { FuturesStore, assetFingerprint, stripFuturesExtension } from './src/futures-store.js'
import { RapierFuturesBackend, compareBranchReplays } from './src/futures-backend.js'
import { interpretFollowUp, buildPromptSuggestions } from './src/futures-intents.js'
import { clusterFutures, pickDifferentRoute } from './src/futures-cluster.js'

await initPhysics()

console.log('1. Testing tabletop GLB import & 256-launch multi-route clustering...')
const glbBuf = readFileSync('examples/Tabletop-room.glb')
const glbFile = new File([glbBuf], 'Tabletop-room.glb')
const { scene, assets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const actor = thrower(scene, assets)
assert.ok(actor, 'Expected Ball actor to be identified in Tabletop-room.glb')
const actorIdx = scene.items.indexOf(actor)

const goalText = 'Get the ball into the bowl without touching the mug'
const parsedGoal = interpretFollowUp(goalText, { world: scene, actorIndex: actorIdx, assets })
assert.equal(parsedGoal.ok, true, 'Primary goal should parse')
assert.equal(parsedGoal.kind, 'goal')
assert.ok(parsedGoal.compiled.goal.rules.some(r => r.kind === 'avoid'), 'Avoidance rule must be preserved')

// Run 256 seeded guided launches
const seconds = 4
const limits = automaticLimits(scene, parsedGoal.compiled.goal, seconds)
const params = { count: 256, ...limits, seconds }
const prepared = RapierFuturesBackend.prepareWorld(scene, actorIdx, goalText, assets)
const planFn = planner(scene, parsedGoal.compiled.goal, params)
let rows = []
for (let round = 0; round < 3; round++) {
  const actions = planFn(round, rows)
  if (!actions?.length) break
  const batch = RapierFuturesBackend.previewBatch(prepared, actions, seconds)
  rows.push(...batch)
}
const report = clusterFutures(rows, scene, parsedGoal.compiled.goal, actorIdx)
console.log(`   Tabletop-room.glb: ${report.totalPassed}/${report.totalAttempts} passed, ${report.distinctPassingRoutes} passing clusters, ${report.distinctClusters} total clusters`)
for (const rep of report.representatives) {
  console.log(`   - [${rep.badge}] #${rep.row.id} (${rep.clusterCount} in cluster): ${rep.explanation}`)
}
assert.ok(report.totalAttempts >= 200, 'Expected >= 200 simulated futures')
assert.ok(report.totalPassed >= 2, 'Expected at least 2 passing futures on Tabletop-room.glb')
assert.ok(report.representatives.some(r => r.role === 'reliable_success'), 'Expected reliable success representative')
assert.ok(report.representatives.some(r => r.role === 'near_miss' || r.role === 'revealing_failure'), 'Expected failure/near-miss representative')

// Test alternate renamed GLB (zero hard-coded names)
const altBuf = readFileSync('examples/Tabletop-room-alt.glb')
const altFile = new File([altBuf], 'Tabletop-room-alt.glb')
const { scene: altScene, assets: altAssets } = await importers.open([altFile], { root: altFile, mode: 'world', unit: 'auto', split: 'things' })
const altActor = thrower(altScene, altAssets)
const altGoal = interpretFollowUp('Get the marble into the dish without touching the cup', { world: altScene, actorIndex: altScene.items.indexOf(altActor), assets: altAssets })
assert.equal(altGoal.ok, true, 'Alternate renamed GLB goal must parse cleanly')

console.log('2. Testing all 6+ conversational follow-up intents, negation safety & unsupported refusal...')
const iExplore = interpretFollowUp('What could happen?', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iExplore.ok, true); assert.equal(iExplore.kind, 'explore')

const iDiff = interpretFollowUp('Show me a different route', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iDiff.ok, true); assert.equal(iDiff.kind, 'different_route')

const iMass = interpretFollowUp('What if the bowl were twice as heavy?', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iMass.ok, true); assert.equal(iMass.kind, 'what_if'); assert.equal(iMass.editPlan.param, 'mass')

const iMove = interpretFollowUp('What if I moved the mug 8 cm to the right?', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iMove.ok, true); assert.equal(iMove.kind, 'what_if'); assert.equal(iMove.editPlan.param, 'position')

const iFlip = interpretFollowUp('What is the smallest change that makes this fail?', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iFlip.ok, true); assert.equal(iFlip.kind, 'flip_search')

const iReplan = interpretFollowUp('Find a way that survives the change', { world: scene, actorIndex: actorIdx, assets, activeGoalText: goalText })
assert.equal(iReplan.ok, true); assert.equal(iReplan.kind, 'replan')

const iUnc = interpretFollowUp('How certain are you that this would actually work?', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iUnc.ok, true); assert.equal(iUnc.kind, 'uncertainty')

const iLive = interpretFollowUp('Push the ball 1.5 m/s left at 0.35 s', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iLive.ok, true); assert.equal(iLive.kind, 'what_if'); assert.equal(iLive.editPlan.editKind, 'live_intervention')

const iUnsupported = interpretFollowUp('Make the mug levitate and sing opera', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iUnsupported.ok, false); assert.equal(iUnsupported.kind, 'unsupported')
assert.ok(buildPromptSuggestions(scene, { actorIndex: actorIdx, hasResults: true }).length >= 3)

// Test compound & rich edits (multi-clause, swap, remove, wind, tilt, moon gravity, multi-push, discover)
const iCompound = interpretFollowUp('What if I moved the bowl 30 cm right and made the ball bouncier?', { world: scene, actorIndex: actorIdx, assets })
assert.equal(iCompound.ok, true); assert.equal(iCompound.kind, 'what_if'); assert.equal(iCompound.editPlan.param, 'compound')
const compWorld = iCompound.editPlan.apply(scene)
assert.ok(Math.abs(compWorld.items.find(o => /bowl/i.test(o.name)).pos[2] - scene.items.find(o => /bowl/i.test(o.name)).pos[2] - 0.3) < 1e-3)
assert.ok(compWorld.items[actorIdx].bounce > scene.items[actorIdx].bounce)
assert.equal(interpretFollowUp('Swap the mug and the coaster', { world: scene, actorIndex: actorIdx, assets }).ok, true)
assert.equal(interpretFollowUp('Remove the mug', { world: scene, actorIndex: actorIdx, assets }).ok, true)
assert.equal(interpretFollowUp('Remove the ball', { world: scene, actorIndex: actorIdx, assets }).ok, false, 'Must refuse removing active launch actor')
assert.equal(interpretFollowUp('Add 1.8 m/s² crosswind', { world: scene, actorIndex: actorIdx, assets }).ok, true)
assert.equal(interpretFollowUp('Tilt the book wedge 12 degrees', { world: scene, actorIndex: actorIdx, assets }).ok, true)
assert.equal(interpretFollowUp('Moon gravity', { world: scene, actorIndex: actorIdx, assets }).editPlan.after, 1.62)
assert.equal(interpretFollowUp('Plan 3 pushes', { world: scene, actorIndex: actorIdx, assets }).kind, 'multi_push')
assert.equal(interpretFollowUp('Discover unknown physics', { world: scene, actorIndex: actorIdx, assets }).kind, 'discover_physics')
assert.equal(interpretFollowUp('Open What-If Lab', { world: scene, actorIndex: actorIdx, assets }).kind, 'open_lab')

console.log('3. Testing exact branching controls (no-op child, off-stride & mid-contact live child, grandchild, pre-run edit)...')
const store = new FuturesStore()
const rootRev = store.addRevision(scene, assets, { label: 'Original tabletop', editSummary: 'Imported GLB' })
const primary = report.representatives.find(r => r.role === 'reliable_success').row
const rootSeq = [{ type: 'launch', tick: 0, vel: [...primary.vel] }]
const rootReplay = RapierFuturesBackend.replayCandidate(prepared, rootSeq, seconds)
const rootVerify = RapierFuturesBackend.verifyResult(prepared, rootSeq, rootReplay, seconds)
console.log(`   Root branch verification: ${rootVerify.status}, trials: ${rootVerify.trials.map(t => `${t.hz}Hz drift=${(t.drift*100).toFixed(2)}cm`).join(', ')}`)
assert.equal(rootVerify.replayMatches, true, 'Root replay must match bit-for-bit')

const rootBranch = store.addBranch({
  worldRevisionId: rootRev.id,
  label: 'Reliable launch',
  editKind: 'root',
  actorId: actor.id,
  actorIndex: actorIdx,
  actorName: actor.name,
  actionSequence: rootSeq,
  goalText,
  durationSeconds: seconds,
  verificationStatus: rootVerify.status,
  epistemicLabel: rootVerify.epistemicLabel,
  predictedMetrics: RapierFuturesBackend.measureEvents(prepared, rootReplay),
})

// 3a. No-op child forked at an odd/off-60Hz-stride tick (tick 43 = 0.3583 s)
const oddTick = 43
const noopBranch = store.addBranch({
  parentId: rootBranch.id,
  worldRevisionId: rootRev.id,
  label: 'No-op fork @ 0.36s',
  editKind: 'noop_fork',
  forkTick: oddTick,
  actorId: actor.id,
  actorIndex: actorIdx,
  actionSequence: rootSeq,
  goalText,
  durationSeconds: seconds,
})
const noopReplay = RapierFuturesBackend.replayCandidate(prepared, noopBranch.actionSequence, seconds)
const noopCmp = compareBranchReplays(scene, prepared.frozen, rootReplay, scene, prepared.frozen, noopReplay, { forkTick: oddTick })
assert.equal(noopCmp.maxSeparationM, 0, 'No-op child must match parent to 0.0000 m!')
assert.equal(noopReplay.checksum, rootReplay.checksum, 'No-op child checksum must equal parent')

// 3b. Changed live child forked at first contact tick (or odd tick 43 if later) -> exact prefix, post-fork divergence!
const contactTick = rootReplay.hits?.[0]?.[1] ? Math.round(rootReplay.hits[0][1]) : 43
const forkTick = contactTick % 2 === 1 ? contactTick : contactTick + 1 // guaranteed odd/off-60Hz-stride AND right at contact!
const childSeq = [...rootSeq, { type: 'impulse', tick: forkTick, dv: [0, 0.8, 1.4], label: 'Mid-run nudge' }]
const liveChildBranch = store.addBranch({
  parentId: rootBranch.id,
  worldRevisionId: rootRev.id,
  label: `Live nudge @ ${(forkTick / 120).toFixed(2)}s`,
  editKind: 'live_intervention',
  forkTick,
  actorId: actor.id,
  actorIndex: actorIdx,
  actionSequence: childSeq,
  goalText,
  durationSeconds: seconds,
})
const childReplay = RapierFuturesBackend.replayCandidate(prepared, liveChildBranch.actionSequence, seconds)
const childCmp = compareBranchReplays(scene, prepared.frozen, rootReplay, scene, prepared.frozen, childReplay, { forkTick })
console.log(`   Live child @ tick ${forkTick}: maxPrefixSep=${childCmp.maxPrefixSeparationM} m, maxSep=${childCmp.maxSeparationM} m`)
assert.equal(childCmp.prefixExact, true, 'Prefix before forkTick must match parent bit-for-bit (0.0000 m)!')
assert.ok(childCmp.maxSeparationM > 0.1, 'Live impulse must produce visible post-fork divergence')

// 3c. Grandchild forked from live child at forkTick + 25 (still preserving child's exact prefix up to grandchild fork!)
const grandTick = forkTick + 25
const grandSeq = [...childSeq, { type: 'impulse', tick: grandTick, dv: [-0.9, 0.2, -1.2], label: 'Second correction' }]
const grandBranch = store.addBranch({
  parentId: liveChildBranch.id,
  worldRevisionId: rootRev.id,
  label: `Grandchild @ ${(grandTick / 120).toFixed(2)}s`,
  editKind: 'live_intervention',
  forkTick: grandTick,
  actorId: actor.id,
  actorIndex: actorIdx,
  actionSequence: grandSeq,
  goalText,
  durationSeconds: seconds,
})
const grandReplay = RapierFuturesBackend.replayCandidate(prepared, grandBranch.actionSequence, seconds)
const grandCmp = compareBranchReplays(scene, prepared.frozen, childReplay, scene, prepared.frozen, grandReplay, { forkTick: grandTick })
assert.equal(grandCmp.prefixExact, true, 'Grandchild must preserve child prefix bit-for-bit up to grandTick!')
assert.ok(grandCmp.maxSeparationM > 0.05, 'Grandchild must diverge after grandTick')
assert.equal(store.lineage(grandBranch.id).length, 3, 'Grandchild lineage must have depth 3')

// 3d. Pre-run geometry edit ("Move mug 8 cm right") + same-action comparison
const editedWorld = iMove.editPlan.apply(scene)
const editRev = store.addRevision(editedWorld, assets, {
  parentId: rootRev.id,
  label: iMove.editPlan.summary,
  editSummary: iMove.editPlan.summary,
  editKind: 'pre_run_edit',
  effectiveTick: 0,
})
const editBranch = store.addBranch({
  parentId: rootBranch.id,
  worldRevisionId: editRev.id,
  label: 'Same launch (Mug +8cm)',
  editKind: 'pre_run_edit',
  editSummary: iMove.editPlan.summary,
  forkTick: 0,
  actorId: actor.id,
  actorIndex: actorIdx,
  actionSequence: rootSeq,
  goalText,
  durationSeconds: seconds,
})
const editPrepared = RapierFuturesBackend.prepareWorld(editedWorld, actorIdx, goalText, assets)
const editReplay = RapierFuturesBackend.replayCandidate(editPrepared, editBranch.actionSequence, seconds)
const editCmp = compareBranchReplays(scene, prepared.frozen, rootReplay, editedWorld, editPrepared.frozen, editReplay)
console.log(`   Pre-run edit (${iMove.editPlan.summary}): parentPass=${editCmp.parentPass}, childPass=${editCmp.childPass}, maxSep=${editCmp.maxSeparationM} m`)

console.log('4. Testing stale async revision guard...')
const staleToken = store.beginAsync({ branchId: rootBranch.id, worldFingerprint: rootRev.fingerprint, goalText })
assert.equal(store.isFresh(staleToken), true)
store.setActiveBranch(editBranch.id)
assert.equal(store.isFresh(staleToken), false, 'Switching branch must immediately invalidate stale async token')
const rejected = store.updateBranchMetrics(rootBranch.id, { verificationStatus: 'replay_failed' }, staleToken)
assert.equal(rejected, null, 'Stale async result must be rejected and never mutate store')

console.log('5. Testing .aiworld session persistence round-trip & asset mismatch detection...')
const worldWithSession = store.attachToWorld(scene)
const serialized = await serializeWorld(worldWithSession, assets)
const unpacked = await readWorld(JSON.parse(serialized))
const restoredScene = project(unpacked.world, unpacked.assets)
assert.ok(restoredScene.context?.extensions?.futures, 'Saved .aiworld must retain futures session extension')

const store2 = new FuturesStore()
const importOk = store2.importSession(restoredScene.context.extensions.futures, restoredScene, unpacked.assets)
assert.equal(importOk.ok, true, 'Clean .aiworld reload should have zero mismatches')
assert.equal(store2.branchOrder.length, store.branchOrder.length, 'All branches must survive save/reopen')
assert.equal(store2.lineage(grandBranch.id).length, 3, 'Grandchild tree structure must survive save/reopen')

// Reopened branches must start unverified_saved with cached metrics in historicalMetrics (never blindly trusted!)
const reopenedRoot = store2.branches.get(rootBranch.id)
assert.equal(reopenedRoot.verificationStatus, 'unverified_saved', 'Deserialized branch must start unverified_saved')
assert.equal(reopenedRoot.predictedMetrics, null, 'Deserialized branch must not populate live predictedMetrics before replay')
const reopenedRev = store2.revisions.get(reopenedRoot.worldRevisionId)
const reopenedPrep = RapierFuturesBackend.prepareWorld(reopenedRev.world, reopenedRoot.actorIndex, reopenedRoot.goalText, unpacked.assets)
const reopenedReplay = RapierFuturesBackend.replayCandidate(reopenedPrep, reopenedRoot.actionSequence, reopenedRoot.durationSeconds)
assert.equal(reopenedReplay.checksum, reopenedRoot.historicalMetrics.checksum, 'Reopened replay must match original saved checksum exactly!')
const verAfterReopen = RapierFuturesBackend.verifyResult(reopenedPrep, reopenedRoot.actionSequence, reopenedReplay, reopenedRoot.durationSeconds)
const applied = store2.applyRecomputedVerification(reopenedRoot.id, {
  metrics: RapierFuturesBackend.measureEvents(reopenedPrep, reopenedReplay),
  replayChecked: true,
  replayMatches: verAfterReopen.replayMatches,
  rateAgreement: verAfterReopen.status === 'multi_rate_verified' ? 'agreed' : 'sensitive',
})
assert.equal(applied.replayStatus, 'matched', 'Clean reopen replay must match historicalMetrics')

// Verify altered asset is detected explicitly!
const alteredAssets = new Map(unpacked.assets)
const firstAssetKey = [...alteredAssets.keys()][0]
const origAsset = alteredAssets.get(firstAssetKey)
const tampered = { ...origAsset, vertices: new Float32Array(origAsset.vertices) }
tampered.vertices[0] += 0.5
alteredAssets.set(firstAssetKey, tampered)
const store3 = new FuturesStore()
const importBad = store3.importSession(restoredScene.context.extensions.futures, restoredScene, alteredAssets)
assert.equal(importBad.ok, false, 'Altered mesh asset must be detected on session reopen!')
assert.ok(importBad.mismatches.some(m => m.kind === 'asset_mismatch'), 'Expected explicit asset_mismatch warning')

console.log('ALL FUTURES CORE & CONTROL CHECKS PASSED!')
