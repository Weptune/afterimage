import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView } from './src/world.js'
import { freeze, simulate, checkSensitivity } from './src/branches.js'
import { planner, bestFirst, automaticLimits } from './src/planner.js'
import { compileScenario } from './src/scenario.js'
import { buildPrompt } from './src/world-prompt.js'
import { buildInterventions, compareWorldInterventions } from './src/counterfactual.js'
import { defaultFlipParams, applyParamValue, searchParameterFlips, searchAllParameterFlips } from './src/flip-search.js'
import { computeParallelReplay } from './src/compare-replay.js'

await initPhysics()
const assets = new Map()

function findVerifiedLaunch(world, actorIndex, goalText, seconds = 6) {
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  try {
    const f = freeze(sim, world, actorIndex)
    const comp = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
    f.goal = comp.goal
    const auto = automaticLimits(world, comp.goal, seconds)
    const next = planner(world, comp.goal, { count: 128, seconds, ...auto })
    const rows = []
    for (let round = 0; round < 3; round++) {
      for (const a of next(round, rows)) rows.push(simulate(f, a, seconds, false, 1))
    }
    const passing = rows.slice(1).filter(r => r.score.pass).sort(bestFirst)
    for (const cand of passing.slice(0, 10)) {
      const full = simulate(f, cand, seconds, true, 1)
      const sens = checkSensitivity(f, full, seconds)
      if (sens.every(t => !t.goalChanged)) return { action: { id: cand.id, vel: [...cand.vel] }, passing }
    }
    return { action: passing[0] ? { id: passing[0].id, vel: [...passing[0].vel] } : null, passing }
  } finally {
    sim.free()
  }
}

// 1. Room scene: ball hits only fixed walls/floor/target -> mass MUST report "no effect: never touches a movable body"!
const roomBuilt = buildPrompt('A room with a doorway, a red ball and a blue target. Hit the target through the doorway.', 1)
const roomGoal = 'Hit Target through the doorway'
const { action: roomAct, passing: roomPassing } = findVerifiedLaunch(roomBuilt.world, roomBuilt.actor, roomGoal, roomBuilt.seconds)
assert(roomAct, 'Room doorway must have a 3-rate verified launch')

// Check compareWorldInterventions also labels double_mass cleanly as no effect!
const roomIvs = buildInterventions(roomBuilt.world, roomBuilt.actor)
const ivReport = compareWorldInterventions(roomBuilt.world, roomBuilt.actor, roomGoal, roomAct, roomPassing, roomIvs, roomBuilt.seconds, assets)
const massIv = ivReport.results.find(r => r.id === 'mass-2x')
assert(massIv, 'Room interventions must include mass-2x')
assert.strictEqual(massIv.noEffect, true, 'Room double_mass must be marked noEffect when ball never touches a movable body')
assert.match(massIv.reason, /no effect: never touches a movable body/i)
console.log('[flip-test] Room double_mass:', massIv.reason)

// 2. Full 6-parameter flip search on High arc (ball, 2m tall wall, target behind it)
// Gravity should flip MULTIPLE TIMES (non-monotonic: too low overshoots -> FAIL, middle -> PASS, too high hits wall/falls short -> FAIL)!
const arcBuilt = buildPrompt('A red ball, a 2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', 1)
const { action: arcAct } = findVerifiedLaunch(arcBuilt.world, arcBuilt.actor, arcBuilt.goal, arcBuilt.seconds)
assert(arcAct, 'High arc must have a 3-rate verified launch')

const arcFlips = searchAllParameterFlips(arcBuilt.world, arcBuilt.actor, arcBuilt.goal, arcAct, arcBuilt.seconds, assets)
assert.strictEqual(arcFlips.results.length, 6, 'Must search all 6 parameters (gravity, mass, friction, bounce, wind, obstacle_pos)')

const gRes = arcFlips.results.find(r => r.param === 'gravity')
assert(gRes.flips.length >= 2, `Gravity on High arc must detect >=2 non-monotonic flips (FAIL->PASS->FAIL), got ${gRes.flips.length}: ${JSON.stringify(gRes.flips)}`)
for (const fl of gRes.flips) {
  assert(
    fl.confirmed3Rate || (Array.isArray(fl.rateDisagreementBand) && fl.rateDisagreementBand.length === 2),
    'Every flip must either confirm at 120/240/480 Hz or report an explicit rateDisagreementBand',
  )
  if (fl.confirmed3Rate) {
    assert(fl.leftRates.every(ok => ok === fl.passLo), 'Confirmed left side must agree at 120/240/480 Hz')
    assert(fl.rightRates.every(ok => ok === fl.passHi), 'Confirmed right side must agree at 120/240/480 Hz')
  }
}
console.log('[flip-test] High arc gravity flips:', gRes.flips.map(f => `${f.direction} @ ${f.midpoint} m/s² (confirmed3Rate=${f.confirmed3Rate})`).join(' | '))

const mArc = arcFlips.results.find(r => r.param === 'mass')
assert.strictEqual(mArc.status, 'NO_EFFECT', 'High arc mass must report NO_EFFECT')
assert.match(mArc.noEffectReason, /no effect: never touches a movable body/i)

const wArc = arcFlips.results.find(r => r.param === 'wind')
assert(wArc.flips.length >= 1, 'Crosswind sweep on High arc should find a flip point where ball blows off target')
console.log('[flip-test] High arc wind smallest flip:', wArc.smallestFlip)

// 3. Mass DOES flip when the launched ball hits a movable body (stack of heavy boxes!)
const stackBuilt = buildPrompt('A heavy ball and a stack of 4 boxes. Move at least 3 blocks.', 1)
const { action: stackAct } = findVerifiedLaunch(stackBuilt.world, stackBuilt.actor, stackBuilt.goal, stackBuilt.seconds)
assert(stackAct, 'Stack of boxes must have a verified launch')
const massParam = defaultFlipParams(stackBuilt.world, stackBuilt.actor).find(p => p.id === 'mass')
const stackMassFlip = searchParameterFlips(stackBuilt.world, stackBuilt.actor, stackBuilt.goal, stackAct, stackBuilt.seconds, massParam, assets)
assert.notStrictEqual(stackMassFlip.status, 'NO_EFFECT', 'Stack of boxes mass must NOT be NO_EFFECT because ball hits movable boxes')
console.log('[flip-test] Stack of boxes mass search:', stackMassFlip.status, stackMassFlip.smallestFlip ? `flip @ ${stackMassFlip.smallestFlip.flipValue} kg` : 'no flip in range')

// 4. Side-by-side parallel timeline replay: identical vs modified world
const sameReplay = computeParallelReplay(arcBuilt.world, arcBuilt.world, arcBuilt.actor, arcBuilt.goal, arcAct, arcBuilt.seconds, assets)
assert.strictEqual(sameReplay.firstDivergence, null, 'Identical worlds must have zero divergence')
assert.strictEqual(sameReplay.firstContactDiff, null, 'Identical worlds must have identical contacts')
assert.strictEqual(sameReplay.maxSeparationM, 0)

const gParam = defaultFlipParams(arcBuilt.world, arcBuilt.actor).find(p => p.id === 'gravity')
const flippedWorld = applyParamValue(arcBuilt.world, arcBuilt.actor, gParam, gRes.smallestFlip.flipValue)
const diffReplay = computeParallelReplay(arcBuilt.world, flippedWorld, arcBuilt.actor, arcBuilt.goal, arcAct, arcBuilt.seconds, assets)
assert.strictEqual(diffReplay.orig.pass, true, 'Original world should pass')
assert.strictEqual(diffReplay.mod.pass, false, 'Flipped gravity world should fail')
assert(diffReplay.firstDivergence, 'Flipped world must detect first divergence moment above timestep error')
assert(diffReplay.firstDivergence.distM > diffReplay.thresholdM, 'Divergence must exceed max(1.5 cm, 1.5 * timestepError)')
assert(diffReplay.firstContactDiff, 'Flipped world must detect first contact difference')
assert(diffReplay.firstContactDiff.time > 0 && diffReplay.firstContactDiff.time <= arcBuilt.seconds, `Contact diff time must be in seconds <= horizon, got ${diffReplay.firstContactDiff.time}`)
console.log(
  '[flip-test] Parallel replay:',
  `timestepErr=${(diffReplay.timestepErrorM * 100).toFixed(2)} cm`,
  `firstDiv=${diffReplay.firstDivergence.time}s (${(diffReplay.firstDivergence.distM * 100).toFixed(1)} cm on ${diffReplay.firstDivergence.bodyName})`,
  `firstContactDiff=${diffReplay.firstContactDiff.detail}`,
)

console.log('ALL FLIP-POINT SEARCH & SIDE-BY-SIDE PARALLEL REPLAY TESTS PASSED!')
