// Pillar 2 Unit & Integration Tests: Joint (v0, physics) & Huber Outlier-Robust Discovery.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { buildPrompt } from './src/world-prompt.js'
import { emptySystems } from './src/systems.js'
import { RapierFuturesBackend } from './src/futures-backend.js'
import { SimulationBudget } from './src/futures-budget.js'
import { searchAcrossSurvivingWorlds, validateObservationRecording } from './src/futures-evidence.js'
import { createObservationProvider } from './src/futures-probe-engine.js'
import { discoverContinuousPhysics } from './src/futures-discovery.js'

await initPhysics()

const b = buildPrompt('A red ball, a 1.4 m tall wall 3.3 m away and a blue target 3.7 m beyond the wall. Hit the target without touching the wall.', 61020)
const baseWorld = b.world
const goalText = b.goal || 'Hit the target without touching the wall'

const truthWorld = structuredClone(baseWorld)
truthWorld.systems = emptySystems()
truthWorld.systems.fields.push({ id: 'true-wind', type: 'acceleration', enabled: true, center: [0, 1, 0], size: [60, 60, 60], acceleration: [-0.6, 2.2, 1.8] })

console.log('1. Testing joint (v0, physics) estimation under 0.25 m/s launch uncertainty + 20% occluded frames (unc_61020)...')
const provUnc = createObservationProvider(truthWorld, 0, { seed: 61320, noiseStdM: 0.0035, launchUncertaintyMps: 0.25 })
const rawObs = provUnc.observe([3.2, 2.3, 0], { durationSec: 1.4, sourceName: 'Noisy uncertain launch + occluded track' })
let s = 61020
const rand = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296 }
const occludedObs = validateObservationRecording({
  ...rawObs,
  positions: rawObs.positions.map((p, i) => (i > 1 && rand() < 0.20 ? null : p)),
})
assert.equal(occludedObs.launchUncertaintyMps, 0.25, 'validateObservationRecording must preserve launchUncertaintyMps!')

const discUnc = discoverContinuousPhysics({
  world: baseWorld, actorIndex: 0, observations: [occludedObs],
  budget: new SimulationBudget({ maxSims: 64, maxWallMs: 3000 }),
})
console.log(`   Joint (v0, a) fit: params=[${discUnc.bestFit.params.ax}, ${discUnc.bestFit.params.ay}, ${discUnc.bestFit.params.az}] (true [-0.6, 2.2, 1.8]), dv0=${JSON.stringify(discUnc.bestFit.estimatedLaunchDeltas[0])}, huberRms=${(discUnc.bestFit.rmsM * 100).toFixed(2)} cm`)
assert.equal(discUnc.discovered, true, 'Must discover physics cleanly under 0.25 m/s launch uncertainty + 20% occlusion!')
assert.ok(Math.abs(discUnc.bestFit.params.az - 1.8) < 0.45, `az should be close to 1.8, got ${discUnc.bestFit.params.az}`)

const planUnc = await searchAcrossSurvivingWorlds({
  baseWorld: discUnc.bestFit.world,
  survivingVariants: [discUnc.ensembleVariants[0]],
  actorIndex: 0, goalText, seconds: 4, budget: 48, yieldEvery: 0,
})
const truthPrep = RapierFuturesBackend.prepareWorld(truthWorld, 0, goalText)
const seqUnc = [{ type: 'launch', tick: 0, vel: planUnc.best.vel }]
const repUnc = RapierFuturesBackend.replayCandidate(truthPrep, seqUnc, 4)
const verUnc = RapierFuturesBackend.verifyResult(truthPrep, seqUnc, repUnc, 4)
console.log(`   Withheld truth check (unc_61020): pass=${repUnc.score.pass}, status=${verUnc.status}`)
assert.equal(repUnc.score.pass, true, 'Joint (v0, a) plan must solve withheld unc_61020 world!')
assert.equal(verUnc.status, 'multi_rate_verified', 'Must verify at 120/240/480 Hz!')

console.log('2. Testing Huber outlier robustness against 3 huge spurious tracker glitches (+1.8 to +2.4 m jumps)...')
const provClean = createObservationProvider(truthWorld, 0, { seed: 61420, noiseStdM: 0.003 })
const obsClean = provClean.observe([3.2, 2.3, 0], { durationSec: 1.4, sourceName: 'Glitchy video track' })
const glitchPos = obsClean.positions.map((p, i) => {
  if (i === 8) return [p[0] + 1.8, p[1] + 1.2, p[2] - 1.5]
  if (i === 17) return [p[0] - 2.1, p[1] + 0.9, p[2] + 2.0]
  if (i === 26) return [p[0] + 1.4, p[1] - 0.5, p[2] + 2.4]
  return p
})
const glitchObs = validateObservationRecording({ ...obsClean, positions: glitchPos })
const discGlitch = discoverContinuousPhysics({
  world: baseWorld, actorIndex: 0, observations: [glitchObs],
  budget: new SimulationBudget({ maxSims: 64, maxWallMs: 3000 }),
})
console.log(`   Huber fit with 3 massive outliers: params=[${discGlitch.bestFit.params.ax}, ${discGlitch.bestFit.params.ay}, ${discGlitch.bestFit.params.az}] (true [-0.6, 2.2, 1.8]), huber=${(discGlitch.bestFit.rmsM * 100).toFixed(2)} cm vs rawL2=${(discGlitch.bestFit.rawRmsM * 100).toFixed(1)} cm`)
assert.ok(discGlitch.bestFit.rawRmsM > 0.40, 'Raw L2 RMS must reflect the 3 giant outliers!')
assert.ok(Math.abs(discGlitch.bestFit.params.ax - (-0.6)) < 0.35, `Huber ax error too large: ${discGlitch.bestFit.params.ax}`)
assert.ok(Math.abs(discGlitch.bestFit.params.ay - 2.2) < 0.35, `Huber ay error too large: ${discGlitch.bestFit.params.ay}`)
assert.ok(Math.abs(discGlitch.bestFit.params.az - 1.8) < 0.35, `Huber az error too large: ${discGlitch.bestFit.params.az}`)
assert.deepEqual(discGlitch.bestFit.estimatedLaunchDeltas[0], [0, 0, 0], 'Zero launch uncertainty must keep dv0 strictly [0, 0, 0]!')

console.log('ALL PILLAR 2 JOINT (v0, PHYSICS) & HUBER OUTLIER-ROBUST TESTS PASSED!')
