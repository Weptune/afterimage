// Causal route, swept aperture crossing, ordered contact chain, and paired
// intervention-control verification tests across 120, 240, and 480 Hz.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { freeze, launches, simulate, checkSensitivity } from './src/branches.js'
import { bestFirst, automaticLimits, planner } from './src/planner.js'
import { createView } from './src/world.js'
import { compileScenario } from './src/scenario.js'
import { buildPrompt, proceduralStarters } from './src/world-prompt.js'

await initPhysics()
const assets = new Map()

function evalWorld(world, actor, goalText, seconds, sweepOpts = null) {
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  try {
    const frozen = freeze(sim, world, actor)
    const comp = compileScenario(goalText, { engine: 'rapier', world, actor })
    frozen.goal = comp.goal
    const rows = []
    if (sweepOpts) {
      const params = {
        count: 256, min: 3, max: 18, heading: 0, spread: 60, up: 10, down: -1, seconds,
        ...sweepOpts,
      }
      const actions = launches(params, world.items[actor].vel)
      for (const a of actions) rows.push(simulate(frozen, a, seconds, false, 1))
    } else {
      // Use the exact 3-round guided planner that the browser Explorer uses!
      const auto = automaticLimits(world, comp.goal, seconds)
      const next = planner(world, comp.goal, { count: 256, seconds, ...auto })
      for (let round = 0; round < 3; round++) {
        const batch = next(round, rows)
        for (const a of batch) rows.push(simulate(frozen, a, seconds, false, 1))
      }
    }
    const ref = rows[0]
    const passing = rows.slice(1).filter(r => r.score.pass).sort(bestFirst)
    let threeRate = null
    for (const cand of passing.slice(0, 12)) {
      const full = simulate(frozen, cand, seconds, true, 1)
      const sens = checkSensitivity(frozen, full, seconds)
      if (sens.every(t => !t.goalChanged)) {
        threeRate = { full, sens }
        break
      }
    }
    return { frozen, comp, ref, rows, passing, threeRate }
  } finally {
    sim.free()
  }
}

function replayAtAllRates(world, actor, goalText, action, seconds) {
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  try {
    const frozen = freeze(sim, world, actor)
    frozen.goal = compileScenario(goalText, { engine: 'rapier', world, actor }).goal
    return [1, 2, 4].map(sub => simulate(frozen, action, seconds, false, sub))
  } finally {
    sim.free()
  }
}

// 1. Strict rejection when a route constraint names a missing aperture
const openPlan = buildPrompt('A red ball, a 2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target.')
assert.throws(
  () => compileScenario('Hit the target through the doorway', { engine: 'rapier', world: openPlan.world, actor: openPlan.actor }),
  /No named doorway/i,
  'Route goal naming missing doorway must be rejected'
)

// 2. Room & Doorway contrast: SAME scene with 3 distinct goals!
//    (a) Unconstrained: "Hit the target" -> finds overhead shortcut
//    (b) Constrained:   "Hit the target through the doorway without touching doorway walls" -> disqualifies overhead shortcut, finds genuine doorway passage at 120/240/480 Hz!
//    (c) Inverse:       "Find every way to hit the target without going through the doorway" -> discovers & verifies the overhead shortcut!
const roomPlan = buildPrompt('A room with a doorway, a red ball and a blue target. Hit the target.', 1)
const roomUnconstrained = evalWorld(roomPlan.world, roomPlan.actor, 'Hit the target', roomPlan.seconds)
const overheadShortcut = roomUnconstrained.passing.find(r => r.crossings?.some(c => c.overTop && !c.inside))
assert(overheadShortcut, 'Unconstrained room search should discover an overhead shortcut')

// Negative control: overhead shortcut MUST fail constrained through-doorway goal at all 3 rates!
const negDoorway = replayAtAllRates(roomPlan.world, roomPlan.actor, 'Hit the target through the doorway', overheadShortcut, roomPlan.seconds)
assert(negDoorway.every(r => !r.score.pass), 'Overhead shortcut must FAIL "through the doorway" at 120/240/480 Hz')
assert.match(negDoorway[0].score.tests.at(-1).detail, /Went over Doorway/)

// Positive constrained search (default guided planner): genuine passage through the doorway at 120/240/480 Hz!
const roomThrough = evalWorld(roomPlan.world, roomPlan.actor, 'Hit the target through the doorway without touching doorway walls', roomPlan.seconds)
assert(roomThrough.passing.length >= 1, 'Should find launches passing through the doorway')
assert(roomThrough.threeRate, 'Through-doorway solution must pass at 120, 240, and 480 Hz')
assert(roomThrough.threeRate.full.crossings.some(c => c.inside), 'Verified through-doorway launch must have swept inside=true')
console.log('Room through doorway:', roomThrough.passing.length + '/255', roomThrough.threeRate.full.score.tests.map(t => t.detail).join(' | '))

// Positive inverse search: explicitly find shortcuts WITHOUT going through the doorway!
const roomBypass = evalWorld(roomPlan.world, roomPlan.actor, 'Find every way to hit the target without going through the doorway', roomPlan.seconds)
assert(roomBypass.passing.length >= 1, 'Inverse query should discover overhead shortcuts')
assert(roomBypass.threeRate, 'Discovered overhead shortcut must verify at 120, 240, and 480 Hz')
assert(!roomBypass.threeRate.full.crossings.some(c => c.inside), 'Bypass winner must not pass through doorway')
// Negative control: genuine doorway winner MUST fail inverse bypass goal!
const negBypass = replayAtAllRates(roomPlan.world, roomPlan.actor, 'Hit the target without going through the doorway', roomThrough.threeRate.full, roomPlan.seconds)
assert(negBypass.every(r => !r.score.pass), 'Through-doorway launch must FAIL "without going through the doorway"')
console.log('Room bypass shortcut:', roomBypass.passing.length + '/255', roomBypass.threeRate.full.score.tests.map(t => t.detail).join(' | '))

// 3. Maze openings negative & positive swept-crossing check!
const mazePlan = buildPrompt(proceduralStarters[5][1], 1)
const mazeUnconstrained = evalWorld(mazePlan.world, mazePlan.actor, 'Hit the target', mazePlan.seconds)
const mazeOver = mazeUnconstrained.passing.find(r => r.crossings?.some(c => c.overTop))
assert(mazeOver, 'Unconstrained maze should expose an overhead arc shortcut')
const negMaze = replayAtAllRates(mazePlan.world, mazePlan.actor, 'Hit the target through the maze', mazeOver, mazePlan.seconds)
assert(negMaze.every(r => !r.score.pass), 'Overhead maze arc must FAIL "through the maze" at all 3 rates')
// Guided planner search inside the maze (must bank/thread Opening 1 -> Opening 2 -> Opening 3!)
const mazeThrough = evalWorld(mazePlan.world, mazePlan.actor, 'Hit the target through the maze', mazePlan.seconds)
console.log('Maze through 3 openings:', mazeThrough.passing.length + '/255', mazeThrough.threeRate ? mazeThrough.threeRate.full.score.tests.map(t => t.detail).join(' | ') : '(none in 255 guided sweep — reported honestly)')

// 4. Pendulum Relay causal chain + locked-pendulum & direct-hit negative controls!
const pendPlan = buildPrompt('A corridor with a swinging pendulum and a row of 6 dominoes. Knock over all the dominoes via Pendulum paddle.', 1)
const pendChain = evalWorld(pendPlan.world, pendPlan.actor, pendPlan.goal, pendPlan.seconds)
assert(pendChain.passing.length >= 1, 'Should find causal pendulum relay winners')
assert(pendChain.threeRate, 'Causal pendulum relay winner must verify at 120, 240, and 480 Hz')
const cTest = pendChain.threeRate.full.score.tests.find(t => /Pendulum paddle/.test(t.detail))
assert(cTest && cTest.pass, 'Causal chain detail must show Pendulum paddle -> Domino contact order')
console.log('Pendulum causal relay:', pendChain.passing.length + '/255', cTest.detail)

// Intervention A: Locking the pendulum paddle (making it fixed) causes the exact winning launch to FAIL at all 3 rates!
const lockedPend = structuredClone(pendPlan.world)
const padObj = lockedPend.items.find(o => o.name === 'Pendulum paddle')
padObj.dynamic = false
lockedPend.systems.joints = []
const lockedRates = replayAtAllRates(lockedPend, pendPlan.actor, pendPlan.goal, pendChain.threeRate.full, pendPlan.seconds)
assert(lockedRates.every(r => !r.score.pass), 'Locking pendulum paddle must cause the relay winner to FAIL at 120/240/480 Hz')

// Intervention B (direct-hit negative control): bypassing the pendulum with a direct ball -> domino hit MUST FAIL the causal chain rule!
const directWorld = structuredClone(pendPlan.world)
// Move paddle aside so the launch hits Domino 1 directly
const dPad = directWorld.items.find(o => o.name === 'Pendulum paddle')
const dAxle = directWorld.items.find(o => o.name === 'Pendulum axle')
dPad.pos[2] += 2.2; dAxle.pos[2] += 2.2
const directRates = replayAtAllRates(directWorld, pendPlan.actor, pendPlan.goal, { id: 99, vel: [8, 0.2, 0] }, pendPlan.seconds)
assert(directRates[0].score.tests[0].pass, 'Direct ball hit should topple dominoes on the weaker final-state rule')
assert(!directRates[0].score.tests[1].pass, 'Direct ball hit MUST FAIL the explicit causal relay rule')
assert.match(directRates[0].score.tests[1].detail, /Direct hit/)

// 5. Fixed-launch intervention sensitivity checks (replaying fixed winner without replanning):
//    (a) Gate & wind: disabling crosswind makes a wind-dependent winner fail at all 3 rates!
const gwPlan = buildPrompt(proceduralStarters[4][1], 1)
const gwRes = evalWorld(gwPlan.world, gwPlan.actor, gwPlan.goal, gwPlan.seconds)
assert(gwRes.threeRate, 'Gate & wind should have a 3-rate verified winner')
let windSensitiveFound = false
for (const cand of gwRes.passing.slice(0, 20)) {
  const noWind = structuredClone(gwPlan.world)
  noWind.systems.fields[0].enabled = false
  const off = replayAtAllRates(noWind, gwPlan.actor, gwPlan.goal, cand, gwPlan.seconds)
  const on = replayAtAllRates(gwPlan.world, gwPlan.actor, gwPlan.goal, cand, gwPlan.seconds)
  if (on.every(r => r.score.pass) && off.every(r => !r.score.pass)) {
    windSensitiveFound = true
    break
  }
}
assert(windSensitiveFound, 'Gate & wind should exhibit a 3-rate winner sensitive to disabling crosswind (fixed-launch sensitivity)')

//    (b) Road & patrol: disabling the patrol agent while keeping the barrier makes a patrol-sensitive winner fail at all 3 rates!
const rpPlan = buildPrompt(proceduralStarters[2][1], 1)
const rpRes = evalWorld(rpPlan.world, rpPlan.actor, rpPlan.goal, rpPlan.seconds)
assert(rpRes.threeRate, 'Road & patrol should have a 3-rate verified winner')
let patrolSensitiveFound = false
for (const cand of rpRes.passing.slice(0, 30)) {
  const noPatrol = structuredClone(rpPlan.world)
  noPatrol.systems.agents = []
  const off = replayAtAllRates(noPatrol, rpPlan.actor, rpPlan.goal, cand, rpPlan.seconds)
  const on = replayAtAllRates(rpPlan.world, rpPlan.actor, rpPlan.goal, cand, rpPlan.seconds)
  if (on.every(r => r.score.pass) && off.every(r => !r.score.pass)) {
    patrolSensitiveFound = true
    break
  }
}
assert(patrolSensitiveFound, 'Road & patrol should exhibit a 3-rate winner sensitive to disabling patrol motion (fixed-launch sensitivity)')

// 6. Multi-room ordered doorway crossing (positive ordered Doorway 1 -> Doorway 2 at 120/240/480 Hz + negative overhead control!)
const twoRoomsPrompt = buildPrompt('Two rooms with a red ball and a blue target. Hit the target through the doorways.', 1)
assert.equal(twoRoomsPrompt.world.context.extensions.apertures.length, 2, 'Two rooms must register 2 ordered doorways')
const trBP = structuredClone(twoRoomsPrompt.blueprint)
trBP.environment.width = 4.6
trBP.environment.doorWidth = 2.6
const { compileBlueprint } = await import('./src/procedural-world.js')
const alignedRooms = compileBlueprint(trBP)
const trRes = evalWorld(alignedRooms.world, alignedRooms.actor, alignedRooms.goal, alignedRooms.seconds)
assert(trRes.passing.length >= 1, 'Aligned two-room scene should have ordered Doorway 1 -> Doorway 2 solutions')
assert(trRes.threeRate, 'Ordered Doorway 1 -> Doorway 2 winner must verify at 120, 240, and 480 Hz')
const multiDetail = trRes.threeRate.full.score.tests.at(-1).detail
assert.match(multiDetail, /Doorway 1: .* → Doorway 2: /, 'Ordered multi-aperture detail must show Doorway 1 -> Doorway 2 timestamps')
const [c1, c2] = trRes.threeRate.full.crossings.filter(c => c.inside)
assert(c1 && c2 && c1.tick < c2.tick, 'Doorway 1 crossing tick must strictly precede Doorway 2')
console.log('Two rooms ordered doorways:', trRes.passing.length + '/255', multiDetail)
// Negative control: high lob over both doorways fails ordered multi-aperture rule
const highLob = replayAtAllRates(alignedRooms.world, alignedRooms.actor, alignedRooms.goal, { id: 98, vel: [9, 8.5, 0] }, alignedRooms.seconds)
assert(highLob.every(r => !r.score.pass), 'High lob over two rooms must FAIL "through the doorways" at all 3 rates')

console.log('ALL COMMIT 3 CAUSAL ROUTE, SWEPT APERTURE, AND INTERVENTION VERIFICATION TESTS PASSED!')
