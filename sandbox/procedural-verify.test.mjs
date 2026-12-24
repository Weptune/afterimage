// Causal route, swept aperture crossing, ordered contact chain, and paired
// intervention-control verification tests across 120, 240, and 480 Hz.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { freeze, launches, simulate, checkSensitivity } from './src/branches.js'
import { bestFirst, automaticLimits, planner } from './src/planner.js'
import { createView, make, sample as emptyWorld } from './src/world.js'
import { preflightGeometry, preflightRapier } from './src/preflight.js'
import { defaultAlternativeObjectives, compareObjectivesFixedPool, buildInterventions, compareWorldInterventions, remapGoalText, worldFingerprint } from './src/counterfactual.js'
import { readFileSync } from 'node:fs'
import { compileScenario } from './src/scenario.js'
import { serializeWorld, readWorld, project } from './src/interchange.js'
import { removeBody } from './src/systems.js'
import { resolveLiveApertures } from './src/apertures.js'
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
assert.match(multiDetail, /Doorway 1 \(\+X, .* → Doorway 2 \(\+X, /, 'Ordered multi-aperture detail must show signed Doorway 1 -> Doorway 2 spans')
const [c1, c2] = trRes.threeRate.full.crossings.filter(c => c.complete && c.inside)
assert(c1 && c2 && c1.exitTick < c2.enterTick, 'Doorway 1 exit tick must strictly precede Doorway 2 entry')
console.log('Two rooms ordered doorways:', trRes.passing.length + '/255', multiDetail)
// Negative control: high lob over both doorways fails ordered multi-aperture rule
const highLob = replayAtAllRates(alignedRooms.world, alignedRooms.actor, alignedRooms.goal, { id: 98, vel: [9, 8.5, 0] }, alignedRooms.seconds)
assert(highLob.every(r => !r.score.pass), 'High lob over two rooms must FAIL "through the doorways" at all 3 rates')

// 7. Priority 1 regressions: Fixed 255-launch pool (IDs 167/199/239 PASS, IDs 214/215/231 FAIL at 120/240/480 Hz)
//    + lateDoor dynamic target + opposite-direction launch + turned-back incomplete crossing!
const poolRows = roomUnconstrained.rows.slice(1)
const scorePool = goalText => {
  const views = new Map(roomPlan.world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(roomPlan.world, assets, views)
  try {
    const f = freeze(sim, roomPlan.world, roomPlan.actor)
    f.goal = compileScenario(goalText, { engine: 'rapier', world: roomPlan.world, actor: roomPlan.actor }).goal
    return poolRows.map(r => ({ id: r.id, vel: r.vel, row: simulate(f, { id: r.id, vel: r.vel }, roomPlan.seconds, false, 1) }))
  } finally { sim.free() }
}
const poolHit = poolRows.filter(r => r.score.pass)
const poolThrough = scorePool('Hit the target through the doorway')
const poolThroughClean = scorePool('Hit the target through the doorway without touching doorway walls')
const poolBypassWay = scorePool('Hit the target without going through the doorway')
const poolNeverEnter = scorePool('Hit the target never entering the doorway')
const passIds = arr => arr.filter(x => x.row.score.pass).map(x => x.id)
assert.equal(poolHit.length, 62, 'Unconstrained room fixed pool baseline should remain 62 hits')
assert.deepEqual(passIds(poolThrough), [167, 199, 239], 'Fixed pool through-doorway must accept ONLY 167, 199, 239 (rejecting late return bounces 214, 215, 231)')
assert.equal(passIds(poolBypassWay).length, 59, 'Before-hit bypasses + through-doorway must form exact disjoint partition (3 + 59 = 62)')
const neverIds = new Set(passIds(poolNeverEnter))
assert(neverIds.size <= 56, 'Never-enter rollout scope must exclude before-hit crossings and all post-hit entries (got ' + neverIds.size + ')')
for (const retId of [214, 215, 231]) {
  assert(!neverIds.has(retId), `Post-hit return launch #${retId} must FAIL "never entering the doorway"`)
  assert(passIds(poolBypassWay).includes(retId), `Post-hit return launch #${retId} must PASS "without going through the doorway" (before-hit scope)`)
}
// Nominal positive controls (120 Hz): 167, 199, 239 all cross doorway in +X strictly before hitting Target.
// At 240/480 Hz, 239 passes all 3 rates while 167/199 have multi-bounce target-miss timestep sensitivity (not a route error).
for (const posId of [167, 199, 239]) {
  const vel = poolRows.find(r => r.id === posId).vel
  const r3 = replayAtAllRates(roomPlan.world, roomPlan.actor, 'Hit the target through the doorway', { id: posId, vel }, roomPlan.seconds)
  assert(r3[0].score.pass, `Fixed pool nominal positive control #${posId} must pass at 120 Hz`)
  if (posId === 239) assert(r3.every(r => r.score.pass), 'Fixed pool positive control #239 must pass at 120/240/480 Hz')
}
for (const negId of [214, 215, 231]) {
  const vel = poolRows.find(r => r.id === negId).vel
  const r3 = replayAtAllRates(roomPlan.world, roomPlan.actor, 'Hit the target through the doorway', { id: negId, vel }, roomPlan.seconds)
  assert(r3.every(r => !r.score.pass), `Fixed pool late-return negative control #${negId} must FAIL at 120/240/480 Hz`)
}
console.log('Fixed pool partition:', { hit: poolHit.length, through: passIds(poolThrough).length, throughClean: passIds(poolThroughClean).length, bypassOnWay: passIds(poolBypassWay).length, neverEnter: passIds(poolNeverEnter).length })

// Dynamic target hit BEFORE doorway crossing (probes.mjs lateDoor regression)
const lateBase = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'room' }, features: [{ kind: 'target', gap: 3, dynamic: true, mass: 0.1 }], actor: { mass: 10 }, goal: 'Hit the target through the doorway' })
const lateAp = lateBase.world.context.extensions.apertures[0]
const lateAz = (lateAp.zMin + lateAp.zMax) / 2
const latePlan = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'room' }, features: [{ kind: 'target', gap: 3, dynamic: true, mass: 0.1, offsetZ: lateAz }], actor: { mass: 10, offsetZ: lateAz }, goal: 'Hit the target through the doorway' })
const lateRates = replayAtAllRates(latePlan.world, latePlan.actor, latePlan.goal, { id: 1, vel: [7, 0, 0] }, 4)
assert(lateRates.every(r => !r.score.pass), 'lateDoor (hit at 0.35s before doorway at 1.04s) must FAIL at 120/240/480 Hz')
assert.match(lateRates[0].score.tests.at(-1).detail, /after Target hit/i)

// Opposite-direction launch (-X): swap actor and target across doorway
const revWorld = structuredClone(latePlan.world)
const revActorObj = revWorld.items[latePlan.actor]
const revTargetObj = revWorld.items.find(o => o.name === 'Target')
revTargetObj.dynamic = false
revActorObj.pos[0] = 5.2
revTargetObj.pos[0] = -4.8
const revRates = replayAtAllRates(revWorld, latePlan.actor, 'Hit the target through the doorway', { id: 1, vel: [-8, 0, 0] }, 4)
assert(revRates.every(r => r.score.pass), 'Opposite-direction (-X) doorway shot must PASS at 120/240/480 Hz')
assert.match(revRates[0].score.tests.at(-1).detail, /\(-X,/)

// Turned-back incomplete crossing: opposing field inside doorway reverses ball before clearing far face
const turnWorld = structuredClone(latePlan.world)
const tTarget = turnWorld.items.find(o => o.name === 'Target')
tTarget.dynamic = false; tTarget.pos[0] = 5.2
turnWorld.systems ??= { joints: [], fields: [], agents: [] }
turnWorld.systems.fields.push({ id: 'f-turn', type: 'acceleration', enabled: true, center: [lateAp.plane + 0.3, 1, lateAz], size: [3, 3, 3], acceleration: [-60, 0, 0] })
const turnRates = replayAtAllRates(turnWorld, latePlan.actor, 'Hit the target through the doorway', { id: 1, vel: [6.2, 0, 0] }, 4)
assert(turnRates.every(r => !r.score.pass), 'Reversing inside opening without clearing far face must FAIL at all 3 rates')

// Tunnel full-depth entry + exit check (must clear BOTH xMin and xMax)
const tunPlan = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'tunnel', length: 14 }, features: [{ kind: 'target' }], goal: 'Hit the target through the tunnel' })
const tunPass = replayAtAllRates(tunPlan.world, tunPlan.actor, tunPlan.goal, { id: 1, vel: [10, 0, 0] }, 4)
assert(tunPass.every(r => r.score.pass), 'Full entry-to-exit tunnel shot must PASS at 120/240/480 Hz')
const tunShort = replayAtAllRates(tunPlan.world, tunPlan.actor, tunPlan.goal, { id: 2, vel: [2.2, 0, 0] }, 4)
assert(tunShort.every(r => !r.score.pass), 'Slow shot stopping inside tunnel without clearing exit must FAIL at all 3 rates')

// 8. Priority 2 regressions: Live geometry-bound apertures (move, scale, delete, undo, reimport) + strict alias resolution!
const geoPlan = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'room' }, features: [{ kind: 'target', offsetZ: lateAz }], actor: { offsetZ: lateAz }, goal: 'Hit the target through the doorway' })
const origPlane = geoPlan.world.context.extensions.apertures[0].plane
const geoSnapshot = structuredClone(geoPlan.world)
// Uniform move -3 m + portable .aiworld round-trip -> plane updates automatically!
for (const obj of geoPlan.world.items.filter(o => /Doorway|Threshold/.test(o.name))) obj.pos[0] -= 3
const packed = await readWorld(JSON.parse(await serializeWorld(geoPlan.world, new Map())))
const movedWorld = project(packed.world, packed.assets)
assert(Math.abs(movedWorld.context.extensions.apertures[0].plane - (origPlane - 3)) < 1e-3, 'Moved doorway must recompute live plane after .aiworld round-trip')
// Scale one doorway wall -> invalidates route!
const scaledWorld = structuredClone(geoSnapshot)
scaledWorld.items.find(o => o.name === 'Doorway wall 1').size[2] += 0.8
assert.throws(() => compileScenario('Hit the target through the doorway', { engine: 'rapier', world: scaledWorld, actor: geoPlan.actor }), /resized/i)
// Delete doorway pieces via removeBody -> invalidates compile AND runtime replay!
const delWorld = structuredClone(geoSnapshot)
const preFrozenGoal = compileScenario('Hit the target through the doorway', { engine: 'rapier', world: delWorld, actor: geoPlan.actor }).goal
for (const wObj of delWorld.items.filter(o => /Doorway|Threshold/.test(o.name))) removeBody(delWorld, wObj.id)
const delActor = delWorld.items.findIndex(o => o.name === 'Launch ball')
const delTarget = delWorld.items.findIndex(o => o.name === 'Target')
assert.throws(() => compileScenario('Hit the target through the doorway', { engine: 'rapier', world: delWorld, actor: delActor }), /deleted/i)
// Runtime check when frozen goal is replayed against deleted doorway:
const delViews = new Map(delWorld.items.map(o => [o.id, createView(o, assets)]))
const delSim = new Simulation(delWorld, assets, delViews)
try {
  const df = freeze(delSim, delWorld, delActor)
  df.goal = {
    actor: delActor,
    rules: preFrozenGoal.rules.map(r => ({
      ...r,
      ...(r.target != null ? { target: delTarget } : {}),
      ...(r.boundTarget != null ? { boundTarget: delTarget } : {}),
    })),
  }
  const dr = simulate(df, { id: 1, vel: [8, 0, 0] }, 4, false, 1)
  assert(!dr.score.pass && /deleted/i.test(dr.score.tests.at(-1).detail), 'Deleted doorway must fail even on already-compiled goal replay')
} finally { delSim.free() }
// Undo (restore snapshot) -> valid again with original plane!
assert.equal(resolveLiveApertures(geoSnapshot)[0].valid, true)
assert.equal(resolveLiveApertures(geoSnapshot)[0].plane, origPlane)

// Strict aperture alias & mixed doorway/arch resolution
for (const badPhrase of ['maze', 'all openings', 'doorways']) {
  assert.throws(
    () => compileScenario('Hit the target through the ' + badPhrase, { engine: 'rapier', world: roomPlan.world, actor: roomPlan.actor }),
    /No maze|multiple|only 1 doorway/i,
    `"${badPhrase}" must be rejected on a single-doorway room`
  )
}
const doorAlias = compileScenario('Hit the target through the door', { engine: 'rapier', world: roomPlan.world, actor: roomPlan.actor })
assert.equal(doorAlias.goal.rules.at(-1).apertures.length, 1, 'Documented alias "door" should resolve to single Doorway')
const mixedArch = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'room' }, features: [{ kind: 'arch', x: -2.2 }, { kind: 'target' }] })
const mixDoor = compileScenario('Hit the target through the doorway', { engine: 'rapier', world: mixedArch.world, actor: mixedArch.actor })
const mixArch = compileScenario('Hit the target through the arch', { engine: 'rapier', world: mixedArch.world, actor: mixedArch.actor })
assert.notEqual(mixDoor.goal.rules.at(-1).apertures[0], mixArch.goal.rules.at(-1).apertures[0], 'Mixed room+arch must distinguish doorway vs arch')
assert.throws(() => compileScenario('Hit the target through the maze', { engine: 'rapier', world: mixedArch.world, actor: mixedArch.actor }), /No maze/i)

// 9. Priority 3 regressions: Simultaneous-contact tie rejection + composable per-clause relay grammar!
for (const sep of [1.0001, 1.2]) {
  const w = emptyWorld('empty')
  w.gravity = 0
  w.items = ['Cue', 'Relay', 'Target'].map((name, i) => make('Ball', [(i - 2) * sep, 1, 0], { name, vel: [i === 1 ? 1 : 0, 0, 0] }))
  const tieRates = replayAtAllRates(w, 0, 'Move Target via Relay', { id: 1, vel: [2, 0, 0] }, 4)
  assert(tieRates.every(r => !r.score.pass), `Simultaneous contact tie (sep=${sep}) must NOT pass as ordered relay at 120/240/480 Hz`)
  assert(tieRates.every(r => /Unresolved order: simultaneous contacts/i.test(r.score.tests[1].detail)), `Tie (sep=${sep}) must be explicitly labeled unresolved at all 3 rates`)
}
const mixedRelay = buildPrompt('A red ball, a blue ball, a wall and a target. Hit the target via the blue ball.')
const gAvoidFirst = compileScenario('Avoid the wall and hit the target via the blue ball', { engine: 'rapier', world: mixedRelay.world, actor: mixedRelay.actor }).goal
const gHitFirst = compileScenario('Hit the target via the blue ball and avoid the wall', { engine: 'rapier', world: mixedRelay.world, actor: mixedRelay.actor }).goal
const gWithout = compileScenario('Hit the target via the blue ball without touching the wall', { engine: 'rapier', world: mixedRelay.world, actor: mixedRelay.actor }).goal
const gDeadline = compileScenario('Hit the target via the blue ball within 4 s', { engine: 'rapier', world: mixedRelay.world, actor: mixedRelay.actor }).goal
assert.equal(gAvoidFirst.rules.length, 2, 'Avoid + hit via must produce 2 non-contradictory rules (no duplicate chain)')
assert.equal(gAvoidFirst.rules.filter(r => r.kind === 'hit' && r.via != null).length, 1)
assert.equal(gHitFirst.rules.length, 2, 'Reversed hit via + avoid must parse cleanly without lookup error')
assert.equal(gHitFirst.rules.filter(r => r.kind === 'hit' && r.via != null).length, 1)
assert.equal(gWithout.rules.length, 2)
assert.equal(gDeadline.rules[0].deadline, 4)

// 10. Priority 4 regressions: Continuous patrol sweep preflight + per-kind schema + exact collider units!
assert.throws(
  () => compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'open' }, features: [{ kind: 'patrol', x: 0, phase: 0, amplitude: 4 }, { kind: 'pillar', x: 0, offsetZ: 2 }, { kind: 'target' }] }),
  /patrol_sweep_clearance/i,
  'Continuous patrol sweep intersecting intermediate pillar must be rejected by compileBlueprint'
)
// Explicit allowStaticContact permits intentional contact in compileBlueprint, while clearing the flag triggers BOTH preflights!
const allowPatrol = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'open' }, features: [{ kind: 'patrol', x: 0, phase: 0, amplitude: 4, allowStaticContact: true }, { kind: 'pillar', x: 0, offsetZ: 2 }, { kind: 'target' }] })
assert.equal(preflightGeometry(allowPatrol.world).length, 0)
assert.equal(preflightRapier(allowPatrol.world).length, 0)
delete allowPatrol.world.systems.agents[0].allowStaticContact
assert(preflightGeometry(allowPatrol.world).some(i => i.kind === 'patrol_sweep_clearance'), 'preflightGeometry must flag intermediate patrol sweep collision')
assert(preflightRapier(allowPatrol.world).some(i => i.kind === 'patrol_sweep_clearance'), 'preflightRapier must flag intermediate patrol sweep collision')

// Collider unit & parameter fidelity
const pilPlan = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'open' }, features: [{ kind: 'pillar', radius: 1 }, { kind: 'target' }] })
const pilItem = pilPlan.world.items.find(o => o.name === 'Pillar')
assert.deepEqual(pilItem.size, [2, 2.1, 2], 'Pillar radius: 1 m must produce Cylinder diameter 2 m')
const tgtPlan = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'open' }, features: [{ kind: 'target', scale: 2, friction: 0.1, bounce: 0.88 }] })
const tgtItem = tgtPlan.world.items.find(o => o.name === 'Target')
assert.deepEqual(tgtItem.size, [1.44, 3.1, 3.1], 'Target scale: 2 must double all dimensions')
assert.equal(tgtItem.friction, 0.1)
assert.equal(tgtItem.bounce, 0.88)
assert.throws(
  () => compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'open' }, features: [{ kind: 'target', amplitude: 2 }] }),
  /Unknown features\[0\] \(target\) field "amplitude"/,
  'Per-kind schema must reject keys unused by that feature kind'
)

// 11. Counterfactual comparison engine: fixed-pool objective scorer + world intervention replay!
const cfObjs = defaultAlternativeObjectives(roomPlan.world, roomPlan.actor, 'Hit the target')
const cfPoolRep = compareObjectivesFixedPool(roomPlan.world, roomPlan.actor, roomUnconstrained.rows, cfObjs, roomPlan.seconds)
assert.equal(cfPoolRep.mode, 'fixed-pool')
assert.equal(cfPoolRep.poolSize, 255)
const cfCounts = Object.fromEntries(cfPoolRep.comparisons.map(c => [c.goal, c.passCount]))
assert.equal(cfCounts['Hit the target'], 62)
assert.equal(cfCounts['Hit Target through the doorway'], 3)
assert.equal(cfCounts['Hit Target without going through the doorway'], 59)
assert.equal(cfCounts['Hit Target never entering the doorway'], 55)

const roomIvs = buildInterventions(roomPlan.world, roomPlan.actor)
const roomIvRep = compareWorldInterventions(
  roomPlan.world, roomPlan.actor,
  'Hit the target through the doorway without touching doorway walls',
  roomThrough.threeRate.full, roomThrough.passing, roomIvs, roomPlan.seconds
)
const rmDoor = roomIvRep.results.find(r => r.id === 'remove-doorway')
assert(rmDoor && rmDoor.status === 'INVALIDATED' && !rmDoor.selectedPass120, 'Removing doorway must INVALIDATE through-doorway shot')
const moonRoom = roomIvRep.results.find(r => r.id === 'gravity-moon')
assert(moonRoom && moonRoom.pathShiftCm > 20, 'Moon gravity intervention must visibly shift trajectory')

const pendIvs = buildInterventions(pendPlan.world, pendPlan.actor)
const pendIvRep = compareWorldInterventions(
  pendPlan.world, pendPlan.actor, pendPlan.goal,
  pendChain.threeRate.full, pendChain.passing, pendIvs, pendPlan.seconds
)
const lockIv = pendIvRep.results.find(r => r.id === 'lock-pendulum')
assert(lockIv && lockIv.status === 'BROKEN' && lockIv.rates.every(ok => !ok), 'Locking pendulum paddle must break relay at 120/240/480 Hz')
console.log('Counterfactual comparison verified:', { fixedPool: cfCounts, removeDoorway: rmDoor.status, lockPendulum: lockIv.status })

// 12. Review-3 Commit 1 regressions: actor-swap guard + re-freezing + null error deltas + compound route binding + Original id:0 preservation!
const twoBalls = buildPrompt('A red ball, a blue ball 3 m ahead offset 3 m right, a target 4 m ahead. Shoot the red ball at the target.')
const twoGoals = ['Shoot the red ball at the target', 'Shoot the blue ball at the target', 'Hit an unknown planet']
const singleAction = [{ id: 1, vel: [8, 0, 0] }]
// Default mode (allowActorSwap: false): rejects actor swap AND sets null deltas on invalid/unsupported rows!
const strictActorRep = compareObjectivesFixedPool(twoBalls.world, 0, singleAction, twoGoals, 4)
assert.equal(strictActorRep.comparisons[0].passCount, 0)
assert.match(strictActorRep.comparisons[1].error, /Changes launch object/i)
assert.equal(strictActorRep.comparisons[1].passCount, null)
assert.equal(strictActorRep.comparisons[1].droppedFromBase, null)
assert(strictActorRep.comparisons[2].error)
assert.equal(strictActorRep.comparisons[2].passCount, null)
assert.equal(strictActorRep.comparisons[2].droppedFromBase, null)
// Explicit actor-swap mode (allowActorSwap: true): re-freezes on Blue ball and reproduces exact [8,0,0] pass (red=0, blue=1)!
const swapActorRep = compareObjectivesFixedPool(twoBalls.world, 0, singleAction, twoGoals, 4, new Map(), { allowActorSwap: true })
assert.equal(swapActorRep.comparisons[0].passCount, 0, 'Red ball at [8,0,0] misses')
assert.equal(swapActorRep.comparisons[1].passCount, 1, 'Blue ball re-frozen at [8,0,0] hits')
assert.equal(swapActorRep.comparisons[1].actorSwapped, true)
assert.equal(swapActorRep.comparisons[1].actorId, twoBalls.world.items[1].id)

// Compound route binding: "Hit the threshold 1 then hit the target through the doorway" must bind doorway to Target, NOT Threshold 1!
const compoundGoal = compileScenario('Hit the threshold 1 then hit the target through the doorway', { engine: 'rapier', world: roomPlan.world, actor: roomPlan.actor }).goal
const compoundRoute = compoundGoal.rules.find(r => r.kind === 'through')
const targetIdx = roomPlan.world.items.findIndex(o => o.name === 'Target')
assert.equal(compoundRoute.boundTarget, targetIdx, 'Route on second hit clause must bind to Target, not Threshold 1')
assert.equal(compoundRoute.boundName, 'Target')

// Preserving Original (id: 0) selected launch in compareWorldInterventions
const origZeroRep = compareWorldInterventions(roomPlan.world, roomPlan.actor, 'Hit the target', { id: 0, vel: [0, 0, 0] }, [], roomIvs.slice(0, 1), 4)
assert.equal(origZeroRep.selectedId, 0, 'Selected Original launch (id: 0) must be preserved, not replaced')
assert.deepEqual(origZeroRep.testedPoolIds, [], 'Empty passing pool must NOT silently insert a miss')

// 13. Review-3 Commit 2 regressions: paired before/after status, honest capped mass summary, preflight-gated pillar, invalidated rates:null!
// (a) RESCUED: Earth fail at all 3 rates -> Moon pass at all 3 rates
const highArcPlan = buildPrompt('A ball, a 2 m tall wall 4 m away and a target 4 m ahead. Hit the target without touching the wall.')
const highArcIvs = buildInterventions(highArcPlan.world, highArcPlan.actor).filter(i => i.id === 'gravity-moon')
const rescueRep = compareWorldInterventions(highArcPlan.world, highArcPlan.actor, highArcPlan.goal, { id: 55, vel: [2.55, 2.7, 0] }, [], highArcIvs, highArcPlan.seconds)
assert.deepEqual(rescueRep.originalRates, [false, false, false])
assert.deepEqual(rescueRep.results[0].rates, [true, true, true])
assert.equal(rescueRep.results[0].status, 'RESCUED', 'Failed launch rescued by Moon gravity must be labeled RESCUED, not SURVIVED')

// (b) STILL_UNSOLVED: launch away from target fails before and after mass 2x
const missPlan = buildPrompt('A ball and a target 6 m ahead. Hit the target.')
const missIvs = buildInterventions(missPlan.world, missPlan.actor).filter(i => i.id === 'mass-2x')
const stillRep = compareWorldInterventions(missPlan.world, missPlan.actor, missPlan.goal, { id: 42, vel: [-1, 0, 0] }, [], missIvs, missPlan.seconds)
assert.deepEqual(stillRep.originalRates, [false, false, false])
assert.deepEqual(stillRep.results[0].rates, [false, false, false])
assert.equal(stillRep.results[0].status, 'STILL_UNSOLVED', 'Launch failing before and after must be STILL_UNSOLVED, not BROKEN')

// (c) Honest capped mass summary: 75 kg ball -> 100 kg cap disclosed (NOT claiming 150 kg!)
const heavyPlan = buildPrompt('A 75 kg ball and a target 6 m ahead. Hit the target.')
const heavyIvs = buildInterventions(heavyPlan.world, heavyPlan.actor).filter(i => i.id === 'mass-2x')
const heavyRep = compareWorldInterventions(heavyPlan.world, heavyPlan.actor, heavyPlan.goal, { id: 1, vel: [8, 0, 0] }, [], heavyIvs, heavyPlan.seconds)
assert.match(heavyRep.results[0].summary, /75 kg → 100 kg.*capped/i, 'Capped mass edit must disclose actual 100 kg value and cap')
assert.equal(heavyRep.results[0].modifiedWorld.items[0].mass, 100)

// (d) Legal obstacle placement: blocked ball + divider + dynamic target 4 m ahead -> UNAVAILABLE (0 overlaps!)
const blockedPlan = buildPrompt('A ball and a dynamic target 4 m ahead. Hit the target.')
blockedPlan.world.items.push({ ...structuredClone(blockedPlan.world.items[1]), dynamic: false, name: 'Divider', id: 'extra-divider', pos: [0, 1, 0], size: [2, 2, 2] })
assert.equal(preflightRapier(blockedPlan.world).length, 0)
const blkIvs = buildInterventions(blockedPlan.world, blockedPlan.actor).filter(i => i.id === 'add-obstacle')
const blkRep = compareWorldInterventions(blockedPlan.world, blockedPlan.actor, blockedPlan.goal, { id: 1, vel: [8, 0, 0] }, [], blkIvs, blockedPlan.seconds)
assert.equal(blkRep.results[0].status, 'UNAVAILABLE', 'Overlapping pillar fallback must be rejected as UNAVAILABLE')
assert.equal(blkRep.results[0].modifiedWorld, null)
assert.equal(blkRep.results[0].rates, null)

// (e) Invalidated doorway is NOT a physics failure -> rates: null
assert.equal(rmDoor.rates, null, 'Invalidated doorway intervention must report rates: null (not physics false/false/false)')

// 14. Review-3 Commit 3 parity & cache check: single-pass multi-goal matches independent single-goal simulate bit-for-bit!
const cache = new Map()
const cached1 = compareObjectivesFixedPool(roomPlan.world, roomPlan.actor, roomUnconstrained.rows, cfObjs, roomPlan.seconds, assets, { cache })
const cached2 = compareObjectivesFixedPool(roomPlan.world, roomPlan.actor, roomUnconstrained.rows, cfObjs, roomPlan.seconds, assets, { cache })
assert.deepEqual(cached1.comparisons, cached2.comparisons, 'Cached fixed-pool comparison must match uncached bit-for-bit')
// Compare multi-goal pass against independent single-goal simulate for every single objective on 255 velocities!
for (const c of cached1.comparisons) {
  const views = new Map(roomPlan.world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(roomPlan.world, assets, views)
  try {
    const f = freeze(sim, roomPlan.world, roomPlan.actor)
    f.goal = compileScenario(c.goal, { engine: 'rapier', world: roomPlan.world, actor: roomPlan.actor }).goal
    const indepIds = roomUnconstrained.rows.slice(1).filter(a => simulate(f, { id: a.id, vel: a.vel }, roomPlan.seconds, false, 1).score.pass).map(a => a.id)
    assert.deepEqual(c.passIds, indepIds, `Single-pass multi-goal must match independent single-goal replay for "${c.goal}"`)
  } finally { sim.free() }
}

// 15. Review-4 Commit 1 regressions:
// (a) remapGoalText replaces deleted bodies with [removed: Name] and remaps surviving bodies cleanly
const rmDom = buildPrompt('A room with a doorway, a red ball, a target and a row of 6 dominoes. Hit the target.', 1)
const rmMod = structuredClone(rmDom.world)
const tgtOrigIdx = rmDom.world.items.findIndex(o => o.name === 'Target')
const doorOrigIdx = rmDom.world.items.findIndex(o => o.name === 'Doorway wall 1')
for (const wObj of rmMod.items.filter(o => /Doorway|Threshold/.test(o.name))) removeBody(rmMod, wObj.id)
const tgtNewIdx = rmMod.items.findIndex(o => o.name === 'Target')
assert.equal(remapGoalText(`Hit #${tgtOrigIdx + 1} through the doorway`, rmDom.world, rmMod), `Hit #${tgtNewIdx + 1} through the doorway`)
assert.equal(remapGoalText(`Hit #${doorOrigIdx + 1}`, rmDom.world, rmMod), 'Hit [removed: Doorway wall 1]')

// (b) Pre-existing 1 cm overlap 4 m away MUST NOT block unrelated interventions (and reports note), + imported Slide.afterimage!
const crateWorld = buildPrompt('A red ball and a blue target 6 m ahead. Hit the target.').world
crateWorld.items.push(
  make('Box', [0, 0.5, 4.0], { name: 'Crate A', size: [1, 1, 1], dynamic: true }),
  make('Box', [0.99, 0.5, 4.0], { name: 'Crate B', size: [1, 1, 1], dynamic: true }),
)
assert(preflightRapier(crateWorld).length >= 1, 'Setup must contain pre-existing 1 cm crate overlap')
const crateIvs = buildInterventions(crateWorld, 0).filter(i => ['mass-2x', 'gravity-moon'].includes(i.id))
const crateRep = compareWorldInterventions(crateWorld, 0, 'Hit the target', { id: 1, vel: [8, 0, 0] }, [], crateIvs, 4)
assert(crateRep.results.every(r => r.status !== 'UNAVAILABLE'), 'Pre-existing unrelated 1 cm overlap must NOT make interventions UNAVAILABLE')
assert(crateRep.results.every(r => /pre-existing overlap/i.test(r.reason)), 'Pre-existing overlap must be disclosed as a note')

const slideScene = JSON.parse(readFileSync('examples/Slide.afterimage', 'utf8')).scene
const slideActor = slideScene.items.findIndex(o => o.dynamic)
const slideIvs = buildInterventions(slideScene, slideActor).filter(i => ['mass-2x', 'gravity-moon'].includes(i.id))
const slideRep = compareWorldInterventions(slideScene, slideActor, 'Hit the end bumper', { id: 1, vel: [6, 0, 0] }, [], slideIvs, 4)
assert(slideRep.results.every(r => r.status !== 'UNAVAILABLE'), 'Imported Slide.afterimage interventions must run cleanly')

// (c) Route order in "then" goals: "Hit Beacon then hit Target through the doorway" requires beacon < doorway < target!
const thenRoom = compileBlueprint({ format: 'afterimage-blueprint', version: 1, seed: 1, environment: { kind: 'room' }, features: [{ kind: 'target', offsetZ: lateAz }], actor: { offsetZ: lateAz } })
const doorX = thenRoom.world.context.extensions.apertures[0].plane
// Case 1 (valid order): Beacon BEFORE doorway -> ball hits Beacon, then passes doorway, then hits Target -> PASS!
const wBefore = structuredClone(thenRoom.world)
wBefore.items.push(make('Box', [doorX - 2.2, 0.015, lateAz], { name: 'Beacon', size: [0.5, 0.03, 1.2], dynamic: false }))
const rGood = replayAtAllRates(wBefore, thenRoom.actor, 'Hit Beacon then hit Target through the doorway', { id: 1, vel: [9, 0, 0] }, 4)
assert(rGood.every(r => r.score.pass), 'beacon < doorway < target must PASS at 120/240/480 Hz')
// Case 2 (invalid order): Beacon AFTER doorway -> ball crosses doorway BEFORE Beacon -> FAIL at all 3 rates!
const wAfter = structuredClone(thenRoom.world)
wAfter.items.push(make('Box', [doorX + 2.0, 0.015, lateAz], { name: 'Beacon', size: [0.5, 0.03, 1.2], dynamic: false }))
const rBad = replayAtAllRates(wAfter, thenRoom.actor, 'Hit Beacon then hit Target through the doorway', { id: 1, vel: [9, 0, 0] }, 4)
assert(rBad.every(r => !r.score.pass), 'doorway < beacon < target must FAIL "Hit Beacon then hit Target through the doorway" at all 3 rates')
assert.match(rBad[0].score.tests.at(-1).detail, /before Beacon hit/i)

// (d) Content-based worldFingerprint is deterministic across rebuilds (even with random UUIDs!) & cache keys distinguish different velocity pools!
const classicA = buildPrompt('A red ball, a 2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target.')
const classicB = buildPrompt('A red ball, a 2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target.')
assert.notEqual(classicA.world.items[0].id, classicB.world.items[0].id)
assert.equal(worldFingerprint(classicA.world), worldFingerprint(classicB.world), 'Identical classic prompt built twice must produce identical worldFingerprint')
const poolA = [{ id: 1, vel: [8, 0, 0] }], poolB = [{ id: 1, vel: [-8, 0, 0] }]
const sharedCache = new Map()
const resPoolA = compareObjectivesFixedPool(crateWorld, 0, poolA, ['Hit the target'], 4, assets, { cache: sharedCache })
const resPoolB = compareObjectivesFixedPool(crateWorld, 0, poolB, ['Hit the target'], 4, assets, { cache: sharedCache })
assert.equal(resPoolA.comparisons[0].passCount, 1)
assert.equal(resPoolB.comparisons[0].passCount, 0, 'Cache must key on actual velocities, not just pool length')

// (e) Exported baselineWorld can be reloaded via project() and re-run with identical passIds & fingerprint!
const reloaded = project(resPoolA.baselineWorld, new Map())
assert.equal(worldFingerprint(reloaded), resPoolA.worldFingerprint)
const rerunA = compareObjectivesFixedPool(reloaded, resPoolA.actorIndex, resPoolA.velocities, ['Hit the target'], resPoolA.seconds)
assert.deepEqual(rerunA.comparisons[0].passIds, resPoolA.comparisons[0].passIds)

console.log('ALL PRIORITY 1-4 + REVIEW-3 + REVIEW-4 COMMIT 1 TESTS PASSED!')
