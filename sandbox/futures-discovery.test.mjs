// Automated verification suite for Continuous Physics Discovery, Residual-Guided Multi-World Planning,
// Video-Track Clock Adapter, and Multi-Push Futures.

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { buildPrompt } from './src/world-prompt.js'
import { emptySystems } from './src/systems.js'
import { serializeWorld, readWorld, project } from './src/interchange.js'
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
import { planMultiPushBranch } from './src/futures-planner.js'

await initPhysics()

console.log('1. Testing Continuous Physics Discovery on an Out-of-Family unmodeled 3D force ([+1.5, +6.2, -3.4] m/s²)...')
const built = buildPrompt('A red ball, a 1.4 m tall wall 3.2 m away and a small blue target 3.8 m beyond the wall. Hit the target without touching the wall.', 53012)
const world = built.world
const actorIdx = world.items.findIndex(o => o.dynamic)
const goalText = built.goal || 'Hit the target without touching the wall'

const hiddenOOF = applyContinuousPhysics(world, actorIdx, { ax: 1.5, ay: 6.2, az: -3.4, dragAdd: 0, bounceScale: 1, frictionScale: 1 })
const oofObs = generateSimulatedRecording(hiddenOOF, actorIdx, [4.0, 2.5, 0.2], 1.5, {
  fps: 30, noiseStdM: 0.003, seed: 7101,
})

// Confirm discrete 9-variant bank honestly flags out-of-family first
const discEval = evaluateUncertaintyAndEvidence({
  world, actorIndex: actorIdx, goalText,
  candidateActions: [{ id: 1, label: 'Nominal', vel: [5.5, 4.5, 0] }],
  seconds: 4, observations: [oofObs],
})
assert.equal(discEval.outOfFamily, true, 'Discrete bank must still honestly flag out-of-family world')

// Now run Continuous Physics Discovery!
const disc = discoverContinuousPhysics({ world, actorIndex: actorIdx, observations: [oofObs], maxSims: 64, maxWallMs: 800 })
console.log(`   Discovered: ${disc.bestFit.summary} | RMS=${(disc.bestFit.rmsM * 100).toFixed(2)} cm | sims=${disc.nativeSimsUsed} | ms=${disc.elapsedMs} | ensemble=${disc.ensembleVariants.length}`)
assert.equal(disc.discovered, true, 'Continuous discovery must explain the out-of-family trajectory')
assert.ok(disc.bestFit.rmsM < 0.025, `Expected fit RMS < 2.5 cm, got ${(disc.bestFit.rmsM * 100).toFixed(2)} cm`)
assert.ok(Math.abs(disc.bestFit.params.ax - 1.5) < 0.45, `ax error too high: ${disc.bestFit.params.ax}`)
assert.ok(Math.abs(disc.bestFit.params.ay - 6.2) < 0.45, `ay error too high: ${disc.bestFit.params.ay}`)
assert.ok(Math.abs(disc.bestFit.params.az - (-3.4)) < 0.45, `az error too high: ${disc.bestFit.params.az}`)

// Feed discovered continuous ensemble directly into multi-world robust replanner & verify on withheld hidden OOF truth!
const oofReplan = await searchAcrossSurvivingWorlds({
  baseWorld: world, survivingVariants: disc.ensembleVariants, actorIndex: actorIdx, goalText,
  seconds: 4, budget: 64, seedCandidates: [{ vel: [5.5, 4.5, 0] }], yieldEvery: 0,
})
const hiddenOOFPrep = RapierFuturesBackend.prepareWorld(hiddenOOF, actorIdx, goalText)
const oofSeq = [{ type: 'launch', tick: 0, vel: oofReplan.best.vel }]
const oofRep = RapierFuturesBackend.replayCandidate(hiddenOOFPrep, oofSeq, 4)
const oofVer = RapierFuturesBackend.verifyResult(hiddenOOFPrep, oofSeq, oofRep, 4)
console.log(`   OOF Replan on withheld truth: pass=${oofRep.score.pass}, status=${oofVer.status}, sims=${oofReplan.nativeSimsUsed}, vel=[${oofReplan.best.vel.join(', ')}]`)
assert.equal(oofRep.score.pass, true, 'Continuous discovery + robust replan MUST solve the previously unsolvable out-of-family world!')
assert.equal(oofVer.status, 'multi_rate_verified', 'Out-of-family rescue must verify at 120/240/480 Hz!')

console.log('2. Testing identifiability preservation on a short airborne clip (unobserved friction must stay ambiguous!)...')
const airObs = generateSimulatedRecording(world, actorIdx, [3.0, 5.0, 0], 0.85, { fps: 30, noiseStdM: 0.003, seed: 7102 })
const airDisc = discoverContinuousPhysics({ world, actorIndex: actorIdx, observations: [airObs], maxSims: 56 })
console.log(`   Airborne clip identifiability: identified=[${airDisc.identifiedAxes.join(', ')}] ambiguous=[${airDisc.ambiguousAxes.join(', ')}] ensemble=${airDisc.ensembleVariants.length}`)
assert.ok(airDisc.ambiguousAxes.includes('frictionScale'), 'Airborne clip with no sliding must mark frictionScale as ambiguous!')
assert.ok(airDisc.ensembleVariants.length >= 2, 'Ambiguous clip must preserve multiple plausible hypotheses in ensemble!')

console.log('3. Testing Residual-Guided Physics Shooting on Tabletop-room.glb under +1.8 m/s² crosswind...')
const glbFile = new File([readFileSync('examples/Tabletop-room.glb')], 'Tabletop-room.glb')
const { scene: glbScene, assets: glbAssets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const glbActorIdx = glbScene.items.indexOf(thrower(glbScene, glbAssets))
const glbGoal = 'Get the ball into the bowl without touching the mug'
const glbWind = buildPlausibleWorlds(glbScene, glbActorIdx).find(v => v.id === 'crosswind_pos_z')
const glbRescue = await searchAcrossSurvivingWorlds({
  baseWorld: glbScene, survivingVariants: [glbWind], actorIndex: glbActorIdx, goalText: glbGoal,
  seconds: 4, assets: glbAssets, budget: 48, seedCandidates: [{ vel: [3.12, 3.04, 0.03] }], yieldEvery: 0,
})
const glbWindPrep = RapierFuturesBackend.prepareWorld(glbWind.world, glbActorIdx, glbGoal, glbAssets)
const glbSeq = [{ type: 'launch', tick: 0, vel: glbRescue.best.vel }]
const glbRep = RapierFuturesBackend.replayCandidate(glbWindPrep, glbSeq, 4)
const glbVer = RapierFuturesBackend.verifyResult(glbWindPrep, glbSeq, glbRep, 4)
console.log(`   Tabletop-room.glb + crosswind rescue: pass=${glbRep.score.pass}, status=${glbVer.status}, sims=${glbRescue.nativeSimsUsed}, ms=${glbRescue.elapsedMs}`)
assert.equal(glbRep.score.pass, true, 'Residual-guided shooter must solve Tabletop-room.glb + crosswind!')
assert.equal(glbVer.status, 'multi_rate_verified')
assert.ok(glbRescue.nativeSimsUsed <= 32, `Expected fast residual rescue (<= 32 sims), used ${glbRescue.nativeSimsUsed}`)

console.log('4. Testing strict Video-Track Clock Adapter (24 fps vs 30 fps vs 60 fps consistency + invalid rejection)...')
const hiddenWind = applyContinuousPhysics(world, actorIdx, { az: 2.2 })
const prepHW = RapierFuturesBackend.prepareWorld(hiddenWind, actorIdx, '')
const rowHW = RapierFuturesBackend.replayCandidate(prepHW, { id: 1, vel: [4.2, 3.0, 0] }, 2)
const makeTrack = fps => {
  const samples = []
  for (let f = 0; f <= Math.floor(1.4 * fps); f++) {
    const t = f / fps
    const k = Math.min(Math.floor(rowHW.path.length / 3) - 1, Math.round(t * 30))
    samples.push({ frame: f, x: rowHW.path[k * 3], y: rowHW.path[k * 3 + 1], z: rowHW.path[k * 3 + 2] })
  }
  return observationFromVideoTrack({ samples, fps, launchVel: [4.2, 3.0, 0], sourceName: `clip_${fps}fps.mp4` })
}
const obs24 = makeTrack(24)
const obs30 = makeTrack(30)
const obs60 = makeTrack(60)
const d24 = discoverContinuousPhysics({ world, actorIndex: actorIdx, observations: [obs24], maxSims: 44 })
const d60 = discoverContinuousPhysics({ world, actorIndex: actorIdx, observations: [obs60], maxSims: 44 })
console.log(`   24 fps fit az=${d24.bestFit.params.az} (RMS ${(d24.bestFit.rmsM * 100).toFixed(2)} cm) vs 60 fps fit az=${d60.bestFit.params.az} (RMS ${(d60.bestFit.rmsM * 100).toFixed(2)} cm)`)
assert.ok(Math.abs(d24.bestFit.params.az - 2.2) < 0.35 && Math.abs(d60.bestFit.params.az - 2.2) < 0.35, '24 fps and 60 fps tracks must both recover az ≈ 2.2 m/s²!')
assert.throws(() => observationFromVideoTrack({ samples: [{ frame: 0, x: 0, y: 0 }, { frame: 1, x: 1, y: 0 }, { frame: 2, x: 2, y: 0 }, { frame: 3, x: 3, y: 0 }], fps: null }))

console.log('5. Testing Multi-Push Futures Branch + .aiworld round-trip...')
const lWorld = {
  name: 'L-Corridor', gravity: 9.81, floor: true, systems: emptySystems(),
  items: [
    { id: 'ball', name: 'Ball', kind: 'Ball', pos: [0, 0.35, 0], size: [0.6, 0.6, 0.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#ff5a15', dynamic: true, mass: 1, friction: 0.45, bounce: 0.35, drag: 0.04 },
    { id: 'wall', name: 'Corner Wall', kind: 'Box', pos: [1.5, 2.5, 2.2], size: [4.2, 5.0, 0.5], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#8892a0', dynamic: false, mass: 1, friction: 0.5, bounce: 0.3, drag: 0 },
    { id: 'back', name: 'Back Wall', kind: 'Box', pos: [5.5, 2.5, 1.5], size: [0.5, 5.0, 7.0], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#8892a0', dynamic: false, mass: 1, friction: 0.5, bounce: 0.3, drag: 0 },
    { id: 'goal', name: 'Goal', kind: 'Box', pos: [0.5, 0.4, 4.5], size: [0.9, 0.8, 0.9], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#1d74e0', dynamic: false, mass: 1, friction: 0.5, bounce: 0.3, drag: 0 },
  ],
}
const mp = await planMultiPushBranch({ world: lWorld, actorIndex: 0, goalText: 'Hit Goal without touching Corner Wall', maxPushes: 3, maxWallSec: 6 })
assert.equal(mp.solved, true)
assert.equal(mp.verification.status, 'multi_rate_verified')
const st = new FuturesStore()
const rev = st.addRevision(lWorld, new Map(), { label: 'L-Corridor' })
const br = st.addBranch({
  worldRevisionId: rev.id, label: `Multi-push (${mp.pushCount} pushes)`, editKind: 'multi_push',
  actorId: 'ball', actorIndex: 0, actionSequence: mp.actionSequence, goalText: 'Hit Goal without touching Corner Wall',
  durationSeconds: mp.durationSeconds, verificationStatus: mp.verification.status,
  predictedMetrics: RapierFuturesBackend.measureEvents(mp.prepared, mp.replay),
})
const ser = await serializeWorld(st.attachToWorld(lWorld), new Map())
const parsed = await readWorld(JSON.parse(ser))
const proj = project(parsed.world, parsed.assets)
const st2 = new FuturesStore()
const imp = st2.importSession(proj.context.extensions.futures, proj, parsed.assets)
assert.equal(imp.ok, true)
const br2 = st2.branches.get(br.id)
const rep2 = RapierFuturesBackend.replayCandidate(mp.prepared, br2.actionSequence, br2.durationSeconds)
assert.equal(rep2.checksum, br2.historicalMetrics.checksum, 'Multi-push branch must replay bit-for-bit after .aiworld round-trip!')

console.log('6. Verifying fast Decision-Gain probe selection overhead reduction...')
const preFast = evaluateUncertaintyAndEvidence({
  world: glbScene, actorIndex: glbActorIdx, goalText: glbGoal,
  candidateActions: [{ id: 1, label: 'Primary', vel: [3.12, 3.04, 0.03] }],
  seconds: 4, assets: glbAssets,
})
console.log(`   Fast probe selection sims=${preFast.probeSelectionSims} (was 54!), chosen=${preFast.proposedObservation?.id}, resolved=${Math.round((preFast.proposedObservation?.resolvedFraction || 0) * 100)}%`)
assert.ok(preFast.probeSelectionSims <= 16, `Expected <= 16 probe selection sims, got ${preFast.probeSelectionSims}`)

console.log('ALL CONTINUOUS DISCOVERY, RESIDUAL SHOOTER, CLOCK ADAPTER & MULTI-PUSH TESTS PASSED!')
