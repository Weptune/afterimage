// Automated verification suite for Afterimage Futures Evidence & Learned Ablation (Milestone 4).
// Tests:
//   1. Multi-hypothesis cross-world evaluation ("works in K of M tested variants") & decision-flip detection
//   2. Follow-up observation proposal vs fixed halfway probe
//   3. Freeze timestamped predictions BEFORE Clip 2 arrives
//   4. Simulated recording with hidden truth withheld -> narrows surviving worlds & updates recommendation
//   5. Controls: duplicate-recording invariance, ambiguous clip non-collapse, out-of-family mismatch,
//      invalid/NaN/zero-motion recording rejection, hidden-truth isolation
//   6. Frozen learned world-model on/off paired comparison & local training example separation

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { automaticLimits, planner } from './src/planner.js'
import { RapierFuturesBackend } from './src/futures-backend.js'
import { clusterFutures } from './src/futures-cluster.js'
import {
  buildPlausibleWorlds,
  evaluateUncertaintyAndEvidence,
  freezePredictionsBeforeEvidence,
  generateSimulatedRecording,
  validateObservationRecording,
} from './src/futures-evidence.js'
import { runPairedSearchComparison, buildLocalTrainingExample } from './src/futures-learned.js'
import { emptySystems } from './src/systems.js'

await initPhysics()

console.log('1. Loading Tabletop-room.glb and finding candidate launches...')
const glbBuf = readFileSync('examples/Tabletop-room.glb')
const glbFile = new File([glbBuf], 'Tabletop-room.glb')
const { scene, assets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const actor = thrower(scene, assets)
const actorIdx = scene.items.indexOf(actor)
const goalText = 'Get the ball into the bowl without touching the mug'
const seconds = 3
const prep = RapierFuturesBackend.prepareWorld(scene, actorIdx, goalText, assets)
const limits = automaticLimits(scene, prep.compiled.goal, seconds)
const planFn = planner(scene, prep.compiled.goal, { count: 160, ...limits, seconds })
let rows = []
for (let r = 0; r < 3; r++) {
  const acts = planFn(r, rows)
  if (!acts?.length) break
  rows.push(...RapierFuturesBackend.previewBatch(prep, acts, seconds))
}
const clusters = clusterFutures(rows, scene, prep.compiled.goal, actorIdx)
const candidates = clusters.clusters.filter(c => c.passCount > 0).slice(0, 3).map((c, i) => ({
  id: c.best.id,
  label: i === 0 ? 'Primary route' : `Alternative ${i + 1}`,
  vel: c.best.vel,
}))
assert.ok(candidates.length >= 1, 'Need at least 1 passing candidate on Tabletop-room.glb')

console.log('2. Evaluating pre-evidence cross-world survival & decision-flipping uncertainties...')
const preEval = evaluateUncertaintyAndEvidence({
  world: scene,
  actorIndex: actorIdx,
  goalText,
  candidateActions: candidates,
  seconds,
  assets,
})
console.log(`   Recommended before evidence: ${preEval.recommended.label} (${preEval.recommended.survivalText}), flips=${preEval.decisionFlips.length}`)
assert.ok(preEval.totalVariantCount >= 8, 'Expected >= 8 plausible physical variants')
assert.ok(preEval.recommended.survivalText.includes('tested variants'), 'Must report honest tested-variant count')

// Freeze predictions BEFORE Clip 2
const frozenPre = freezePredictionsBeforeEvidence(preEval, { branchId: 'br_1', goalText })
assert.ok(frozenPre.frozenAt, 'Pre-evidence predictions must have an explicit timestamp')
assert.equal(frozenPre.epistemicLabel, 'simulated')
if (preEval.proposedObservation) {
  console.log(`   Proposed probe: ${preEval.proposedObservation.label} (sep=${(preEval.proposedObservation.meanDecisionSepM * 100).toFixed(1)} cm vs halfway ${(preEval.halfwayBaseline.meanDecisionSepM * 100).toFixed(1)} cm)`)
  assert.ok(preEval.proposedObservation.meanDecisionSepM >= preEval.halfwayBaseline.meanDecisionSepM - 1e-6, 'Proposed probe must be >= fixed halfway baseline')
}

console.log('3. Generating simulated recording from hidden crosswind world (truth withheld from solver)...')
const bank = buildPlausibleWorlds(scene, actorIdx)
const hiddenVariant = bank.find(v => v.id === 'crosswind_pos_z')
const probeVel = preEval.proposedObservation ? preEval.proposedObservation.vel : [2.8, 2.8, 0]
const obsClip = generateSimulatedRecording(hiddenVariant.world, actorIdx, probeVel, 1.8, {
  fps: 30, noiseStdM: 0.003, seed: 404, assets, sourceName: 'Simulated probe (hidden world)',
})
const postEval = evaluateUncertaintyAndEvidence({
  world: scene,
  actorIndex: actorIdx,
  goalText,
  candidateActions: candidates,
  seconds,
  assets,
  observations: [obsClip],
})
const survivors = postEval.hypotheses.filter(h => h.survives).map(h => h.id)
console.log(`   After recording: surviving=${survivors.join(', ')} (outOfFamily=${postEval.outOfFamily})`)
assert.equal(postEval.outOfFamily, false, 'In-family hidden world must not be rejected as out-of-family')
assert.ok(survivors.includes('crosswind_pos_z'), 'True hidden crosswind variant must survive evidence filtering')
assert.ok(survivors.length < preEval.totalVariantCount, 'Informative recording must rule out incompatible hypotheses')

console.log('4. Testing controls: duplicate invariance, ambiguity non-collapse, out-of-family mismatch, invalid inputs...')
// 4a. Duplicate-recording invariance
const dupEval = evaluateUncertaintyAndEvidence({
  world: scene,
  actorIndex: actorIdx,
  goalText,
  candidateActions: candidates,
  seconds,
  assets,
  observations: [obsClip, obsClip],
})
assert.equal(dupEval.observationCount, 1, 'Duplicate recording must be deduplicated')
assert.deepEqual(
  dupEval.hypotheses.map(h => ({ id: h.id, survives: h.survives, rmsM: h.rmsM })),
  postEval.hypotheses.map(h => ({ id: h.id, survives: h.survives, rmsM: h.rmsM })),
  'Duplicate recording must produce identical surviving worlds and RMS errors'
)

// 4b. Ambiguous recording non-collapse: short gentle roll in nominal world (no bounce, no heavy object hit)
//     must NOT falsely collapse rebound & mass hypotheses that produce identical motion!
const gentleObs = generateSimulatedRecording(scene, actorIdx, [0.9, 0.0, 0.0], 0.5, {
  fps: 30, noiseStdM: 0.004, seed: 505, assets, sourceName: 'Short gentle roll (ambiguous)',
})
const ambigEval = evaluateUncertaintyAndEvidence({
  world: scene,
  actorIndex: actorIdx,
  goalText,
  candidateActions: candidates,
  seconds,
  assets,
  observations: [gentleObs],
})
const ambigSurvivors = ambigEval.hypotheses.filter(h => h.survives).map(h => h.id)
console.log(`   Ambiguous clip survivors (${ambigSurvivors.length}): ${ambigSurvivors.join(', ')}`)
assert.ok(ambigSurvivors.length >= 2, 'Ambiguous clip must preserve multiple indistinguishable hypotheses!')

// 4c. Out-of-family mismatch: strong upward anti-gravity world outside all 9 plausible hypotheses
const alienWorld = structuredClone(scene)
alienWorld.systems ??= emptySystems()
alienWorld.systems.fields.push({
  id: 'alien-up',
  type: 'acceleration',
  enabled: true,
  center: [0, 0.5, 0],
  size: [40, 40, 40],
  acceleration: [0, 14.0, 4.5],
})
const alienObs = generateSimulatedRecording(alienWorld, actorIdx, [2.5, 1.0, 0], 1.5, {
  fps: 30, noiseStdM: 0.002, seed: 606, assets, sourceName: 'Unmodeled anti-gravity recording',
})
const alienEval = evaluateUncertaintyAndEvidence({
  world: scene,
  actorIndex: actorIdx,
  goalText,
  candidateActions: candidates,
  seconds,
  assets,
  observations: [alienObs],
})
assert.equal(alienEval.outOfFamily, true, 'Out-of-family recording must trigger honest mismatch warning')
assert.ok(alienEval.outOfFamilyMessage.includes('None of the'), 'Must state clearly that none of the explanations fit')

// 4d. Invalid recording rejections (empty, NaN, non-monotonic, zero-motion)
assert.throws(() => validateObservationRecording({ timestampsSec: [], positions: [], launchVel: [1, 0, 0] }))
assert.throws(() => validateObservationRecording({ timestampsSec: [0.1, 0.2, 0.2, 0.3], positions: [[0,0,0],[1,0,0],[2,0,0],[3,0,0]], launchVel: [1, 0, 0] }))
assert.throws(() => validateObservationRecording({ timestampsSec: [0.1, 0.2, 0.3, 0.4], positions: [[0,0,0],[0,0,0],[0,0,0],[0,0,0]], launchVel: [1, 0, 0] }))
assert.throws(() => validateObservationRecording({ timestampsSec: [0.1, 0.2, 0.3, 0.4], positions: [[NaN,0,0],[1,0,0],[2,0,0],[3,0,0]], launchVel: [1, 0, 0] }))

console.log('5. Testing frozen learned world-model paired comparison & local training example separation...')
// Test on Slide.afterimage (or a primitive world where frozen shot-model / Forecaster is eligible!)
const bankJson = JSON.parse(readFileSync('examples/bank.afterimage', 'utf8'))
const bankScene = bankJson.scene
const cueIdx = bankScene.items.findIndex(o => o.name === 'Cue')
bankScene.items[cueIdx].vel = [0, 0, 0]
const cmp = runPairedSearchComparison(bankScene, cueIdx, 'Hit Goal without touching Barrier', { budget: 48, seconds: 2 })
console.log(`   Paired ablation on bank.afterimage (${cmp.capability.modeLabel}):`)
console.log(`     guided:        pass=${cmp.guided.passed}/${cmp.guided.evaluated}, routes=${cmp.guided.distinctPassingRoutes}, ms=${cmp.guided.elapsedMs}`)
console.log(`     conventional:  pass=${cmp.diverseConventional.passed}/${cmp.diverseConventional.evaluated}, routes=${cmp.diverseConventional.distinctPassingRoutes}, ms=${cmp.diverseConventional.elapsedMs}`)
console.log(`     frozenLearned: pass=${cmp.diverseLearned.passed}/${cmp.diverseLearned.evaluated}, routes=${cmp.diverseLearned.distinctPassingRoutes}, infer=${cmp.diverseLearned.inferenceCalls}, fallback=${cmp.diverseLearned.fallbackUsed}, ms=${cmp.diverseLearned.totalWallMs}`)
assert.ok(cmp.diverseLearned.inferenceCalls > 0 || cmp.diverseLearned.fallbackUsed, 'Must accurately count inference calls or mark fallback')

// Verify training example requires explicit consent & separates labels from model_inputs
assert.throws(() => buildLocalTrainingExample({ world: scene, actorIndex: actorIdx, goalText, actionSequence: [], explicitUserConsent: false }))
const ex = buildLocalTrainingExample({
  world: scene,
  actorIndex: actorIdx,
  goalText,
  actionSequence: [{ type: 'launch', tick: 0, vel: candidates[0].vel }],
  observation: obsClip,
  verifiedOutcome: { pass: true },
  hiddenTruth: { variant: 'crosswind_pos_z' },
  explicitUserConsent: true,
})
assert.ok(ex.model_inputs && ex.evaluation_only_labels)
assert.equal(ex.model_inputs.hiddenTruth, undefined, 'Hidden truth must never appear inside model_inputs')
assert.equal(ex.evaluation_only_labels.hiddenTruth.variant, 'crosswind_pos_z')

console.log('ALL FUTURES EVIDENCE & LEARNED ABLATION CHECKS PASSED!')
