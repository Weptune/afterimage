// Pillar 1 Unit & Integration Tests: Unmodeled Solid Obstacle & Shifted Geometry Discovery.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { buildPrompt } from './src/world-prompt.js'
import { emptySystems } from './src/systems.js'
import { RapierFuturesBackend } from './src/futures-backend.js'
import { SimulationBudget } from './src/futures-budget.js'
import { searchAcrossSurvivingWorlds } from './src/futures-evidence.js'
import { createObservationProvider, fitJointObservations } from './src/futures-probe-engine.js'
import { detectUnmodeledImpulses, discoverUnmodeledStructure } from './src/futures-structure-discovery.js'

await initPhysics()

console.log('1. Testing Unmodeled Hidden Baffle discovery & autonomous high-arc replanning...')
const b = buildPrompt('A red ball, a 1.3 m tall wall 3.2 m away and a blue target 3.8 m beyond the wall. Hit the target without touching the wall.', 61017)
const baseWorld = b.world
const goalText = b.goal || 'Hit the target without touching the wall'
const targ = baseWorld.items.find(o => /target/i.test(o.name))

// Withheld truth: an invisible solid baffle directly in front of the target (like miss_61017!)
const truthBaffle = structuredClone(baseWorld)
truthBaffle.items.push({
  id: 'hidden-baffle', name: 'Hidden Baffle', kind: 'Box',
  pos: [targ.pos[0] - 0.9, 1.15, 0], size: [0.35, 2.3, 1.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0],
  color: '#999999', dynamic: false, mass: 1, friction: 0.4, bounce: 0.75, drag: 0,
})

const prov = createObservationProvider(truthBaffle, 0, { seed: 9101, noiseStdM: 0.003 })
// Observe a throw that clears the known wall and bounces straight off the hidden baffle!
const obsBounce = prov.observe([6.2, 5.1, 0], { durationSec: 1.8, sourceName: 'Clip hitting hidden baffle' })

const fit = fitJointObservations({
  baseWorld, actorIndex: 0, observations: [obsBounce],
  budget: new SimulationBudget({ maxSims: 80, maxWallMs: 3000 }),
})
console.log(`   Joint fit result: kind=${fit.modelKind}, discovered=${fit.discovered}, rms=${(fit.jointRmsM * 100).toFixed(2)} cm, summary=${fit.summary}`)
assert.equal(fit.discovered, true, 'Unmodeled baffle must be discovered!')
assert.equal(fit.modelKind, 'unmodeled_obstacle', 'Must classify impact discontinuity as unmodeled_obstacle!')
assert.ok(fit.jointRmsM < 0.06, `Reconstructed barrier RMS should be < 6 cm, got ${(fit.jointRmsM * 100).toFixed(2)} cm`)

// Now replan on the discovered world (routing OVER the inferred barrier!) and verify on WITHHELD true baffle world!
const replan = await searchAcrossSurvivingWorlds({
  baseWorld: fit.bestWorld,
  survivingVariants: [{ id: 'struct', label: fit.summary, world: fit.bestWorld }],
  actorIndex: 0, goalText, seconds: 4, budget: 48, yieldEvery: 0,
})
assert.ok(replan.best?.survivesAll, 'Planner must find a route clearing the inferred barrier!')
const truthPrep = RapierFuturesBackend.prepareWorld(truthBaffle, 0, goalText)
const seq = [{ type: 'launch', tick: 0, vel: replan.best.vel }]
const rep = RapierFuturesBackend.replayCandidate(truthPrep, seq, 4)
const ver = RapierFuturesBackend.verifyResult(truthPrep, seq, rep, 4)
console.log(`   Withheld true baffle check: vel=[${replan.best.vel.join(', ')}], pass=${rep.score.pass}, status=${ver.status}`)
assert.equal(rep.score.pass, true, 'Replanned arc must clear the REAL withheld hidden baffle and hit target!')
assert.equal(ver.status, 'multi_rate_verified', 'Detour must verify at 120/240/480 Hz!')

console.log('2. Testing Shifted Existing Obstacle discovery (wall actually 0.65 m closer than modeled)...')
const truthShifted = structuredClone(baseWorld)
const wallIdx = truthShifted.items.findIndex(o => /wall/i.test(o.name))
truthShifted.items[wallIdx].pos[0] -= 0.65
const provShift = createObservationProvider(truthShifted, 0, { seed: 9102, noiseStdM: 0.003 })
const obsShift = provShift.observe([4.2, 1.4, 0], { durationSec: 1.4, sourceName: 'Clip hitting shifted wall' })
const structShift = discoverUnmodeledStructure({
  baseWorld, actorIndex: 0, observations: [obsShift],
  budget: new SimulationBudget({ maxSims: 60, maxWallMs: 3000 }),
})
console.log(`   Shifted obstacle result: kind=${structShift.kind}, discovered=${structShift.discovered}, baseRms=${(structShift.baseRmsM * 100).toFixed(1)}cm -> rms=${(structShift.rmsM * 100).toFixed(2)}cm`)
assert.equal(structShift.discovered, true, 'Must discover shifted obstacle!')
assert.equal(structShift.kind, 'shifted_obstacle', 'Must identify displaced wall as shifted_obstacle!')
assert.ok(structShift.rmsM < 0.05, 'Shifted obstacle fit RMS must be < 5 cm!')

console.log('3. Testing negative control: smooth crosswind MUST NOT hallucinate a fake solid barrier...')
const truthWind = structuredClone(baseWorld)
truthWind.systems = emptySystems()
truthWind.systems.fields.push({ id: 'wind', type: 'acceleration', enabled: true, center: [0, 1, 0], size: [50, 50, 50], acceleration: [1.0, 0, -2.5] })
const provWind = createObservationProvider(truthWind, 0, { seed: 9103, noiseStdM: 0.003 })
const obsWind = provWind.observe([3.2, 2.4, 0], { durationSec: 1.3, sourceName: 'Smooth crosswind clip' })
const prepNom = RapierFuturesBackend.prepareWorld(baseWorld, 0, '')
const rowNom = RapierFuturesBackend.previewBatch(prepNom, [{ id: 1, vel: obsWind.launchVel }], 2)[0]
const falseImps = detectUnmodeledImpulses(obsWind, rowNom, baseWorld, 0)
console.log(`   Smooth crosswind false impulses detected: ${falseImps.length}`)
assert.equal(falseImps.length, 0, 'Smooth acceleration must NOT trigger unmodeled collision impulses!')

console.log('ALL PILLAR 1 UNMODELED OBSTACLE & SHIFTED GEOMETRY DISCOVERY TESTS PASSED!')
