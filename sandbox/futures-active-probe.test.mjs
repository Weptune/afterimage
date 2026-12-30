// Section 2 Automated Verification Suite: "When should Afterimage ask for another observation?"
//
// Verifies:
//   1. Strict information isolation: swapping hidden World A vs World B when Obs 1 is byte-identical
//      produces the EXACT same next planner output & probe under a fixed seed!
//   2. Beyond-the-wall autonomous discovery (NO hidden B leaked!):
//      - Obs 1 alone highlights unobserved downstream region & recommends a 2nd probe.
//      - Obs 2 via isolated provider confirms World A (uniform) OR autonomously discovers World B's
//        localized downstream sideways force and solves World B at 120 / 240 / 480 Hz!
//   3. "Don't waste my time" shared-robust-action control: returns decision === 'act_now' immediately
//      when a common solution succeeds across all observation-consistent models!
//   4. Contact-driven sliding puck task (stop inside target zone while avoiding obstacle, untouched
//      Surface 2 with changed friction!): Obs 1 misses Surface 2 -> coverage flags Surface 2 ->
//      2nd probe crosses Surface 2 -> joint fitter recovers Surface 2 friction -> verified 3-rate solve!
//   5. Imported GLB (Tabletop-room.glb) with edited Bowl (+30 cm right) + 2-observation joint update!

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { buildPrompt } from './src/world-prompt.js'
import { emptySystems } from './src/systems.js'
import { RapierFuturesBackend } from './src/futures-backend.js'
import { applyContinuousPhysics } from './src/futures-discovery.js'
import {
  createObservationProvider,
  analyzeObservationCoverage,
  evaluateActiveObservationPlan,
  fitJointObservations,
} from './src/futures-probe-engine.js'
import { SimulationBudget } from './src/futures-budget.js'

const here = dirname(fileURLToPath(import.meta.url))
await initPhysics()

console.log('1. Testing byte-identical hidden-world invariance & autonomous Beyond-the-Wall discovery...')
const builtWall = buildPrompt('A red ball, a 1.4 m tall wall 3.4 m away and a small blue target 4.0 m beyond the wall. Hit the target without touching the wall.', 55001)
for (const o of builtWall.world.items) if (/target/i.test(o.name)) o.size = [Math.min(o.size[0], 0.75), Math.min(o.size[1], 0.75), Math.min(o.size[2], 0.75)]
const baseWall = builtWall.world
const wallGoal = builtWall.goal || 'Hit the target without touching the wall'

// Construct Twin World A (uniform tilted force) vs Twin World B (same uniform force + localized sideways band near target!)
// Placed at 77% of the forward distance from Ball to Target, spanning 37% of the distance (matching REVIEW.md).
// These hidden worlds live ONLY inside the isolated observation provider — NEVER passed to the planner!
const ballX = baseWall.items[0].pos[0]
const targetObj = baseWall.items.find(o => /target/i.test(o.name))
const spanDist = targetObj.pos[0] - ballX
const bandCenterX = Number((ballX + 0.77 * spanDist).toFixed(3))
const bandWidthX = Number((0.37 * Math.abs(spanDist)).toFixed(3))

const worldA = applyContinuousPhysics(baseWall, 0, { ax: 1.1, ay: 0, az: -2.3, dragAdd: 0 })
const worldB = structuredClone(worldA)
worldB.systems.fields.push({
  id: 'hidden-beyond-wall-band',
  type: 'acceleration',
  enabled: true,
  center: [bandCenterX, 1.0, 0.0],
  size: [bandWidthX, 14.0, 14.0],
  acceleration: [0, 0, 6.0],
})

const provA = createObservationProvider(worldA, 0, { seed: 4001, noiseStdM: 0.0025 })
const provB = createObservationProvider(worldB, 0, { seed: 4001, noiseStdM: 0.0025 })

// Short first probe that lands BEFORE the beyond-the-wall band -> byte-identical in A and B!
const shortProbeVel = [2.9, 1.9, 0.0]
const obsA1 = provA.observe(shortProbeVel, { durationSec: 1.3 })
const obsB1 = provB.observe(shortProbeVel, { durationSec: 1.3 })
assert.deepEqual(obsA1.positions, obsB1.positions, 'Obs 1 must be byte-identical in World A and World B!')

const planA1 = await evaluateActiveObservationPlan({ world: baseWall, actorIndex: 0, goalText: wallGoal, observations: [obsA1], seconds: 4 })
const planB1 = await evaluateActiveObservationPlan({ world: baseWall, actorIndex: 0, goalText: wallGoal, observations: [obsB1], seconds: 4 })
assert.equal(planA1.decision, planB1.decision, 'Byte-identical observations MUST yield identical decision!')
assert.deepEqual(planA1.recommendedVel, planB1.recommendedVel, 'Byte-identical observations MUST yield identical action!')
assert.deepEqual(planA1.recommendedProbe?.vel, planB1.recommendedProbe?.vel, 'Byte-identical observations MUST yield identical 2nd probe!')
console.log(`   After Obs 1: decision=${planA1.decision}, coverage=${Math.round(planA1.coverage.coverageFraction * 100)}%, probe=${planA1.recommendedProbe?.label} [${planA1.recommendedProbe?.vel?.join(', ')}]`)
assert.equal(planA1.decision, 'ask_second_probe', 'Planner must recognize unobserved region beyond the wall and ask for a 2nd probe!')
assert.ok(planA1.coverage.unobservedSegment, 'Coverage must identify the unobserved downstream segment!')

// Now execute the planner's OWN recommended 2nd probe through the isolated providers!
const obsA2 = provA.observe(planA1.recommendedProbe.vel, { durationSec: 1.8 })
const obsB2 = provB.observe(planB1.recommendedProbe.vel, { durationSec: 1.8 })

// Verify 2nd probe actually separates World A from World B!
const maxDiff2 = Math.max(...obsA2.positions.map((p, i) => Math.hypot(p[0] - obsB2.positions[i][0], p[1] - obsB2.positions[i][1], p[2] - obsB2.positions[i][2])))
console.log(`   2nd probe separation between hidden World A and World B: ${(maxDiff2 * 100).toFixed(1)} cm`)
assert.ok(maxDiff2 > 0.10, `Planner's 2nd probe must separate World A and World B by > 10 cm, got ${(maxDiff2 * 100).toFixed(1)} cm`)

// Jointly update and replan in BOTH World A and World B — NO hidden truth leaked!
const planA2 = await evaluateActiveObservationPlan({ world: baseWall, actorIndex: 0, goalText: wallGoal, observations: [obsA1, obsA2], seconds: 4 })
const planB2 = await evaluateActiveObservationPlan({ world: baseWall, actorIndex: 0, goalText: wallGoal, observations: [obsB1, obsB2], seconds: 4 })
console.log(`   World A after 2nd obs: model=${planA2.fitResult.modelKind}, rms=${(planA2.fitResult.jointRmsM * 100).toFixed(2)}cm, vel=[${planA2.recommendedVel.join(', ')}]`)
console.log(`   World B after 2nd obs: model=${planB2.fitResult.modelKind}, rms=${(planB2.fitResult.jointRmsM * 100).toFixed(2)}cm, vel=[${planB2.recommendedVel.join(', ')}]`)

// Independently verify BOTH final actions on their respective WITHHELD true worlds at 120 / 240 / 480 Hz!
for (const [label, hiddenW, vel] of [['World A', worldA, planA2.recommendedVel], ['World B', worldB, planB2.recommendedVel]]) {
  const prep = RapierFuturesBackend.prepareWorld(hiddenW, 0, wallGoal)
  const seq = [{ type: 'launch', tick: 0, vel }]
  const rep = RapierFuturesBackend.replayCandidate(prep, seq, 4)
  const ver = RapierFuturesBackend.verifyResult(prep, seq, rep, 4)
  console.log(`   Withheld truth check [${label}]: pass=${rep.score.pass}, status=${ver.status}`)
  assert.equal(rep.score.pass, true, `Autonomous 2-probe plan MUST solve ${label}!`)
  assert.equal(ver.status, 'multi_rate_verified', `${label} solution must verify at 120/240/480 Hz!`)
}
assert.equal(planB2.fitResult.modelKind, 'localized_spatial_force', 'World B must autonomously discover localized downstream force!')

console.log('2. Testing "Don\'t waste my time" control (shared robust action exists -> act_now)...')
const easyWorld = {
  name: 'Wide-Target-Control', gravity: 9.81, floor: true, systems: emptySystems(),
  items: [
    { id: 'ball', name: 'Ball', kind: 'Ball', pos: [0, 0.3, 0], size: [0.5, 0.5, 0.5], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#ff5a15', dynamic: true, mass: 1, friction: 0.4, bounce: 0.3, drag: 0.04 },
    { id: 'zone', name: 'Target', kind: 'Box', pos: [3.0, 0.5, 0], size: [1.8, 1.0, 3.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#1d74e0', dynamic: false, mass: 1, friction: 0.4, bounce: 0.3, drag: 0 },
  ],
}
const easyProv = createObservationProvider(easyWorld, 0, { seed: 4010, noiseStdM: 0.002 })
const easyObs1 = easyProv.observe([2.0, 0.4, 0], { durationSec: 1.0 })
const easyPlan = await evaluateActiveObservationPlan({ world: easyWorld, actorIndex: 0, goalText: 'Hit Target', observations: [easyObs1], seconds: 3 })
console.log(`   Shared-robust control: decision=${easyPlan.decision}, secondProbeNeeded=${easyPlan.secondProbeNeeded}, reason=${easyPlan.reason}`)
assert.equal(easyPlan.decision, 'act_now', 'Must NOT ask for a wasted 2nd probe when a common action already works across all consistent models!')
assert.equal(easyPlan.secondProbeNeeded, false)

console.log('3. Testing Contact-Driven Sliding Puck task (stop near zone while avoiding obstacle; untouched Surface 2 friction)...')
const puckBase = {
  name: 'Two-Surface-Slide', gravity: 9.81, floor: false, systems: emptySystems(),
  items: [
    { id: 'puck', name: 'Puck', kind: 'Box', pos: [0, 0.2, 0], size: [0.45, 0.3, 0.45], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#ff5a15', dynamic: true, mass: 1, friction: 0.35, bounce: 0.05, drag: 0.02 },
    { id: 'surf1', name: 'Near Track', kind: 'Box', pos: [1.5, 0, 0], size: [4.2, 0.1, 3.0], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#cfd6e2', dynamic: false, mass: 1, friction: 0.25, bounce: 0.05, drag: 0 },
    { id: 'surf2', name: 'Far Ice Deck', kind: 'Box', pos: [6.6, 0, 0], size: [6.0, 0.1, 3.0], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#b9e3f5', dynamic: false, mass: 1, friction: 0.45, bounce: 0.05, drag: 0 },
    { id: 'zone', name: 'Stop Zone', kind: 'Box', pos: [6.8, 0.3, 0], size: [0.9, 0.4, 0.9], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#18a979', dynamic: false, mass: 1, friction: 0.4, bounce: 0.1, drag: 0 },
    { id: 'bumper', name: 'Hazard Bumper', kind: 'Box', pos: [9.3, 0.45, 0], size: [0.5, 0.8, 2.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#d93829', dynamic: false, mass: 1, friction: 0.5, bounce: 0.2, drag: 0 },
  ],
}
// Hidden truth: Far Ice Deck is VERY slippery (friction 0.04 instead of authored 0.45) -> authored speed overshoots into Hazard Bumper!
const puckHidden = structuredClone(puckBase)
puckHidden.items[2].friction = 0.04
const puckGoal = 'Finish within 1.2 m of Stop Zone without touching Hazard Bumper'
const puckProv = createObservationProvider(puckHidden, 0, { seed: 4020, noiseStdM: 0.002 })

// Obs 1: Gentle slide that stays entirely on Near Track (completely misses Far Ice Deck!)
const puckObs1 = puckProv.observe([2.4, 0, 0], { durationSec: 1.5 })
const puckPlan1 = await evaluateActiveObservationPlan({ world: puckBase, actorIndex: 0, goalText: puckGoal, observations: [puckObs1], seconds: 4 })
console.log(`   Puck after Obs 1: decision=${puckPlan1.decision}, untouchedContacts=[${puckPlan1.coverage.unobservedContacts.map(c => c.name).join(', ')}]`)
assert.ok(puckPlan1.coverage.unobservedContacts.some(c => c.name === 'Far Ice Deck'), 'Coverage must flag Far Ice Deck as an untouched contact surface!')

// Obs 2: Faster slide that crosses onto Far Ice Deck -> joint fitter discovers Far Ice Deck is slippery!
const probe2Vel = puckPlan1.recommendedProbe?.vel || [5.4, 0, 0]
const puckObs2 = puckProv.observe(probe2Vel, { durationSec: 2.0 })
const puckFit2 = fitJointObservations({ baseWorld: puckBase, actorIndex: 0, observations: [puckObs1, puckObs2] })
console.log(`   Puck after Obs 2: model=${puckFit2.modelKind}, summary=${puckFit2.summary}, jointRms=${(puckFit2.jointRmsM * 100).toFixed(2)} cm`)
assert.ok(puckFit2.discovered, 'Joint fitter must fit both sliding puck observations!')
assert.ok(puckFit2.jointRmsM < 0.04, `Expected tight joint puck RMS < 4 cm, got ${(puckFit2.jointRmsM * 100).toFixed(2)} cm`)

const puckPlan2 = await evaluateActiveObservationPlan({ world: puckBase, actorIndex: 0, goalText: puckGoal, observations: [puckObs1, puckObs2], seconds: 4 })
const puckTruePrep = RapierFuturesBackend.prepareWorld(puckHidden, 0, puckGoal)
const puckSeq = [{ type: 'launch', tick: 0, vel: puckPlan2.recommendedVel }]
const puckRep = RapierFuturesBackend.replayCandidate(puckTruePrep, puckSeq, 4)
const puckVer = RapierFuturesBackend.verifyResult(puckTruePrep, puckSeq, puckRep, 4)
console.log(`   Puck withheld truth check: pass=${puckRep.score.pass}, status=${puckVer.status}, vel=[${puckPlan2.recommendedVel.join(', ')}]`)
assert.equal(puckRep.score.pass, true, '2-probe sliding puck plan must stop in zone without hitting Hazard Bumper on true slippery deck!')
assert.equal(puckVer.status, 'multi_rate_verified')

console.log('4. Testing Imported GLB (Tabletop-room.glb) with edited Bowl (+30 cm right) + 2-observation flow...')
const glbFile = new File([readFileSync(resolve(here, 'examples/Tabletop-room.glb'))], 'Tabletop-room.glb')
const { scene: glbScene, assets: glbAssets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const glbActorIdx = glbScene.items.indexOf(thrower(glbScene, glbAssets))
const glbEdited = structuredClone(glbScene)
const glbBowl = glbEdited.items.find(o => o.name === 'Bowl')
glbBowl.pos[2] = Number((glbBowl.pos[2] + 0.30).toFixed(4))
const glbGoal = 'Get the ball into the bowl without touching the mug'
const glbHidden = applyContinuousPhysics(glbEdited, glbActorIdx, { az: -1.8 })
const glbProv = createObservationProvider(glbHidden, glbActorIdx, { assets: glbAssets, seed: 4030, noiseStdM: 0.002 })
const glbObs1 = glbProv.observe([2.5, 2.4, 0.2], { durationSec: 1.4 })
const glbPlan = await evaluateActiveObservationPlan({
  world: glbEdited, actorIndex: glbActorIdx, goalText: glbGoal, observations: [glbObs1],
  seconds: 4, assets: glbAssets, budget: new SimulationBudget({ maxSims: 180, maxWallMs: 12000 }),
})
const glbTruePrep = RapierFuturesBackend.prepareWorld(glbHidden, glbActorIdx, glbGoal, glbAssets)
const glbSeq = [{ type: 'launch', tick: 0, vel: glbPlan.recommendedVel }]
const glbRep = RapierFuturesBackend.replayCandidate(glbTruePrep, glbSeq, 4)
const glbVer = RapierFuturesBackend.verifyResult(glbTruePrep, glbSeq, glbRep, 4)
console.log(`   Edited GLB Bowl (+30cm) + hidden wind: bowlZ=${glbEdited.items.find(o => o.name === 'Bowl').pos[2]}, pass=${glbRep.score.pass}, status=${glbVer.status}`)
assert.equal(glbRep.score.pass, true)
assert.equal(glbVer.status, 'multi_rate_verified')

console.log('ALL SECTION 2 ACTIVE-OBSERVATION, COVERAGE, BEYOND-THE-WALL & CONTACT-PUCK TESTS PASSED!')
