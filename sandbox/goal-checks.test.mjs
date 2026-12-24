import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { chromium } from 'playwright'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView } from './src/world.js'
import { freeze, simulate } from './src/branches.js'
import { parseGoal, compileStructuredChecks } from './src/language.js'
import { compileScene, SCENE_FORMAT, SCENE_VERSION } from './src/scene-ir.js'

await initPhysics()

function setupAndFreeze(world, actorIndex, goalObj) {
  const views = new Map(world.items.map(o => [o.id, createView(o, new Map())]))
  const sim = new Simulation(world, new Map(), views)
  const frozen = freeze(sim, world, actorIndex)
  sim.free()
  frozen.goal = goalObj
  return frozen
}

function assertAllThreeRates(frozen, vel, expectedPass, label, seconds = 4) {
  const details = []
  for (const substeps of [1, 2, 4]) {
    const hz = 120 * substeps
    const row = simulate(frozen, { id: 1, vel }, seconds, false, substeps)
    details.push(`${hz}Hz=${row.score.pass ? 'PASS' : 'FAIL'} (${row.score.tests[0].detail})`)
    assert.equal(
      row.score.pass,
      expectedPass,
      `${label} expected ${expectedPass ? 'PASS' : 'FAIL'} at ${hz} Hz, got ${row.score.pass} (${row.score.tests[0].detail})`,
    )
  }
  console.log(`  ✓ ${label}: ${details.join(' | ')}`)
}

// =========================================================================
// 1. offSupport: "Knock the cone off the box" (PASS, FAIL, NEAR-MISS @ 120/240/480 Hz)
// =========================================================================
{
  const spec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Cone on box',
    actor: 'ball', goal: 'Knock the cone off the box',
    parts: [
      { id: 'ledge', kind: 'box', name: 'Launch ledge', pos: [-3.0, 0.5, 0], size: [1.4, 1.0, 1.4], color: '#5d6775' },
      { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'ledge' }, radius: 0.28, dynamic: true, mass: 2.0, bounce: 0.25, color: '#df3e36' },
      { id: 'box', kind: 'box', name: 'Box', pos: [0, 0.5, 0], size: [2.4, 1.0, 2.4], friction: 0.85, color: '#4168e0' },
      { id: 'cone', kind: 'cone', name: 'Cone', place: { relation: 'on_top_of', of: 'box', offset: [0, 0] }, radius: 0.22, height: 0.72, dynamic: true, mass: 0.5, friction: 0.85, bounce: 0.1, color: '#fb782d' },
    ],
  }
  const c = compileScene(spec, { runSettle: true, runRapierPreflight: true })
  const goal = parseGoal(spec.goal, c.world, c.actor)
  assert.equal(goal.rules[0].kind, 'offSupport')
  const frozen = setupAndFreeze(c.world, c.actor, goal)
  assertAllThreeRates(frozen, [12.0, 1.8, 0], true, 'offSupport PASS (cone knocked off box onto floor)')
  assertAllThreeRates(frozen, [0, 0, 0], false, 'offSupport FAIL (cone untouched)')
  // Near miss: gentle tap hits & tips the cone onto its side while it stays on top of the wide 2.4m box!
  const nmCone = simulate(frozen, { id: 1, vel: [4.6, 2.1, 0] }, 4, false, 1)
  assert(nmCone.hits.some(([i]) => c.world.items[i].id === 'cone'), 'Near-miss must actually hit the cone')
  assertAllThreeRates(frozen, [4.6, 2.1, 0], false, 'offSupport NEAR-MISS (cone hit & tipped, still resting on box)')
}

// =========================================================================
// 2. onSurface: "Knock the book onto the floor" (PASS, FAIL, NEAR-MISS @ 120/240/480 Hz)
// =========================================================================
{
  const spec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Book on shelf',
    actor: 'ball', goal: 'Knock the book onto the floor',
    parts: [
      { id: 'shelf', kind: 'box', name: 'Shelf', pos: [0, 1.05, 0], size: [3.4, 0.14, 1.4], friction: 0.25, color: '#8a7a68' },
      { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'shelf', offset: [-1.3, 0] }, radius: 0.20, dynamic: true, mass: 1.5, friction: 0.08, bounce: 0.2, color: '#df3e36' },
      { id: 'book', kind: 'box', name: 'Book', place: { relation: 'on_top_of', of: 'shelf', offset: [0.4, 0] }, size: [0.45, 0.22, 0.35], dynamic: true, mass: 0.6, friction: 0.55, bounce: 0.08, color: '#43aa5b' },
    ],
  }
  const c = compileScene(spec, { runSettle: true, runRapierPreflight: true })
  const goal = parseGoal(spec.goal, c.world, c.actor)
  assert.equal(goal.rules[0].kind, 'onSurface')
  assert.equal(goal.rules[0].surface, 'floor')
  const frozen = setupAndFreeze(c.world, c.actor, goal)
  assertAllThreeRates(frozen, [6.5, 0, 0], true, 'onSurface PASS (book knocked off shelf onto floor)')
  assertAllThreeRates(frozen, [0, 0, 0], false, 'onSurface FAIL (book stays untouched)')
  // Near miss: soft nudge hits & slides the book along the shelf without knocking it off onto the floor!
  const nmBook = simulate(frozen, { id: 1, vel: [2.2, 0, 0] }, 4, false, 1)
  assert(nmBook.hits.some(([i]) => c.world.items[i].id === 'book'), 'Near-miss must actually hit the book')
  assertAllThreeRates(frozen, [2.2, 0, 0], false, 'onSurface NEAR-MISS (book hit & slid on shelf, never reached floor)')
}

// =========================================================================
// 3. Exact & at-most counts (PASS, FAIL, NEAR-MISS @ 120/240/480 Hz)
// =========================================================================
{
  const spec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Three pins exact count',
    actor: 'ball', goal: 'Knock over exactly one pin',
    parts: [
      { id: 'ball', kind: 'ball', name: 'Ball', pos: [-2.8, 0.36, 0], radius: 0.36, dynamic: true, mass: 3.0, friction: 0.08, bounce: 0.25, color: '#292b31' },
      { id: 'pin_1', kind: 'domino', name: 'Pin 1', pos: [1.6, 0.45, -1.6], size: [0.2, 0.9, 0.2], dynamic: true, mass: 0.35, friction: 0.35, bounce: 0.2, color: '#f6f6f3' },
      { id: 'pin_2', kind: 'domino', name: 'Pin 2', pos: [1.6, 0.45, 0.0], size: [0.2, 0.9, 0.2], dynamic: true, mass: 0.35, friction: 0.35, bounce: 0.2, color: '#f6f6f3' },
      { id: 'pin_3', kind: 'domino', name: 'Pin 3', pos: [1.6, 0.45, 0.42], size: [0.2, 0.9, 0.2], dynamic: true, mass: 0.35, friction: 0.35, bounce: 0.2, color: '#f6f6f3' },
    ],
  }
  const c = compileScene(spec, { runSettle: true, runRapierPreflight: true })
  const goalExact = parseGoal('Knock over exactly one pin', c.world, c.actor)
  assert.equal(goalExact.rules[0].mode, 'exact')
  assert.equal(goalExact.rules[0].count, 1)
  const frozenExact = setupAndFreeze(c.world, c.actor, goalExact)
  // Aim straight at isolated Pin 1 (z = -1.6) -> knocks over exactly 1 pin!
  assertAllThreeRates(frozenExact, [7.5, 0, -2.72], true, 'exact count PASS (exactly 1 of 3 pins toppled)')
  // Miss all pins -> 0 of 3
  assertAllThreeRates(frozenExact, [0, 0, 0], false, 'exact count FAIL (0 of 3 pins toppled)')
  // Near miss: aim into the close pair Pin 2 + Pin 3 -> knocks over 2 pins (would pass >=1, MUST FAIL exact 1!)
  assertAllThreeRates(frozenExact, [9.0, 0, 0.38], false, 'exact count NEAR-MISS (2 of 3 pins toppled, exceeds exact 1)')

  // At-most count: "Knock over at most 1 pin"
  const goalAtMost = parseGoal('Knock over at most 1 pin', c.world, c.actor)
  assert.equal(goalAtMost.rules[0].mode, 'at_most')
  assert.equal(goalAtMost.rules[0].count, 1)
  const frozenAtMost = setupAndFreeze(c.world, c.actor, goalAtMost)
  assertAllThreeRates(frozenAtMost, [7.5, 0, -2.72], true, 'at_most count PASS (1 of 3 pins <= max 1)')
  assertAllThreeRates(frozenAtMost, [9.0, 0, 0.38], false, 'at_most count NEAR-MISS/FAIL (2 of 3 pins > max 1)')
}

// =========================================================================
// 4. crossGap: "Jump the gap" (PASS, FAIL, NEAR-MISS bounce-in-gap @ 120/240/480 Hz)
// =========================================================================
{
  const spec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Bridge gap jump',
    actor: 'ball', goal: 'Jump the gap',
    parts: [
      { id: 'deck_l', kind: 'box', name: 'Left bridge', pos: [-3.0, 0.5, 0], size: [4.0, 1.0, 2.4], friction: 0.25, bounce: 0.2, color: '#8a7a68' },
      { id: 'deck_r', kind: 'box', name: 'Right bridge', pos: [3.0, 0.5, 0], size: [4.0, 1.0, 2.4], friction: 0.25, bounce: 0.2, color: '#8a7a68' },
      { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'deck_l', offset: [1.0, 0] }, radius: 0.30, dynamic: true, mass: 1.5, friction: 0.15, bounce: 0.95, color: '#df3e36' },
    ],
  }
  const c = compileScene(spec, { runSettle: true, runRapierPreflight: true })
  const goal = parseGoal('Jump the gap', c.world, c.actor)
  assert.equal(goal.rules[0].kind, 'crossGap')
  assert.equal(goal.rules[0].gapMin, -1.0)
  assert.equal(goal.rules[0].gapMax, 1.0)
  const frozen = setupAndFreeze(c.world, c.actor, goal)
  // Clean jump over gap [-1, +1] onto right deck!
  assertAllThreeRates(frozen, [5.0, 4.2, 0], true, 'crossGap PASS (clears gap cleanly without touching ground)')
  // Slow roll falls straight into gap!
  assertAllThreeRates(frozen, [1.5, 0, 0], false, 'crossGap FAIL (falls into gap)')
  // Near miss: bouncy ball dives onto the floor inside the gap and bounces up onto the right deck -> MUST FAIL!
  assertAllThreeRates(frozen, [4.6, -5.5, 0], false, 'crossGap NEAR-MISS (bounces off ground inside gap onto far side)')
}

// =========================================================================
// 5. afterEvent: "Hit the target after the gate opens" (PASS, FAIL, NEAR-MISS @ 120/240/480 Hz)
// =========================================================================
{
  const spec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Hinged gate before target',
    actor: 'ball', goal: 'Hit the target after the gate opens',
    parts: [
      { id: 'post', kind: 'box', name: 'Gate post', pos: [0, 0.9, -1.15], size: [0.22, 1.8, 0.22], color: '#5d6775' },
      { id: 'gate', kind: 'box', name: 'Gate', pos: [0, 0.9, 0], size: [0.16, 1.6, 1.9], dynamic: true, mass: 1.0, friction: 0.1, bounce: 0.2, color: '#efbf36' },
      { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.2, 0.42, 0], radius: 0.4, dynamic: true, mass: 4.5, friction: 0.08, bounce: 0.4, color: '#df3e36' },
      { id: 'target', kind: 'box', name: 'Target', pos: [3.2, 0.9, 0], size: [0.7, 1.8, 1.8], color: '#4168e0' },
    ],
    joints: [
      { type: 'hinge', a: 'gate', b: 'post', pivot: [0, 0.9, -1.0], axis: [0, 1, 0] },
    ],
  }
  const c = compileScene(spec, { runSettle: true, runRapierPreflight: true })
  const goal = parseGoal('Hit the target after the gate opens', c.world, c.actor)
  assert.equal(goal.rules[0].kind, 'afterEvent')
  assert.equal(goal.rules[0].event, 'opens')
  const frozen = setupAndFreeze(c.world, c.actor, goal)
  // Straight shot pushes hinged gate open (>= 20 deg) and continues to hit Target strictly after!
  assertAllThreeRates(frozen, [10.0, 0, 0], true, 'afterEvent PASS (pushes gate open >= 20 deg then hits Target)')
  // Shot aimed wide misses both gate and target!
  assertAllThreeRates(frozen, [4.0, 0, 4.0], false, 'afterEvent FAIL (misses gate and target)')
  // Near miss: high lob flies OVER the closed gate and hits Target while gate is still at 0 deg -> MUST FAIL!
  const nmGate = simulate(frozen, { id: 1, vel: [6.5, 6.4, 0] }, 4, false, 1)
  assert(nmGate.hits.some(([i]) => c.world.items[i].id === 'target'), 'Near-miss lob must actually hit Target over closed gate')
  assertAllThreeRates(frozen, [6.5, 6.4, 0], false, 'afterEvent NEAR-MISS (lob hits Target over closed gate)')
}

// =========================================================================
// 5b. Multi-target offSupport ("Knock exactly 2 cups off the table" — h09)
//     & Multi-target onSurface ("Knock both books onto the floor")
// =========================================================================
{
  const cupSpec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Three cups on table',
    actor: 'ball', goal: 'Knock exactly 2 cups off the table',
    goal_checks: [
      { kind: 'offSupport', subjects: ['cup_1', 'cup_2', 'cup_3'], support: 'tbl', count: 2, mode: 'exact', type: 'cups' },
    ],
    parts: [
      { id: 'tbl', kind: 'box', name: 'Table', pos: [0, 0.45, 0], size: [3.2, 0.9, 2.8], friction: 0.25, color: '#8a7a68' },
      { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'tbl', offset: [-1.2, 0] }, radius: 0.22, dynamic: true, mass: 2.2, friction: 0.08, bounce: 0.2, color: '#df3e36' },
      { id: 'cup_1', kind: 'cylinder', name: 'Cup 1', place: { relation: 'on_top_of', of: 'tbl', offset: [1.1, -0.22] }, radius: 0.14, height: 0.28, dynamic: true, mass: 0.3, friction: 0.35, color: '#f6f6f3' },
      { id: 'cup_2', kind: 'cylinder', name: 'Cup 2', place: { relation: 'on_top_of', of: 'tbl', offset: [1.1, 0.22] }, radius: 0.14, height: 0.28, dynamic: true, mass: 0.3, friction: 0.35, color: '#f6f6f3' },
      { id: 'cup_3', kind: 'cylinder', name: 'Cup 3', place: { relation: 'on_top_of', of: 'tbl', offset: [1.1, 1.1] }, radius: 0.14, height: 0.28, dynamic: true, mass: 0.3, friction: 0.35, color: '#f6f6f3' },
    ],
  }
  const c = compileScene(cupSpec, { runSettle: true, runRapierPreflight: true })
  // Also verify built-in English parser reads "Knock exactly 2 cups off the table" cleanly!
  const parsed = parseGoal('Knock exactly 2 cups off the table', c.world, c.actor)
  assert.equal(parsed.rules[0].kind, 'offSupport')
  assert.equal(parsed.rules[0].subjects.length, 3)
  assert.equal(parsed.rules[0].count, 2)
  assert.equal(parsed.rules[0].mode, 'exact')

  const frozen = setupAndFreeze(c.world, c.actor, parsed)
  // Straight shot between Cup 1 and Cup 2 (z=0) knocks Cup 1 + Cup 2 off while leaving Cup 3 untouched!
  assertAllThreeRates(frozen, [7.5, 0, 0], true, 'multi offSupport PASS (exactly 2 of 3 cups off table)')
  assertAllThreeRates(frozen, [0, 0, 0], false, 'multi offSupport FAIL (0 of 3 cups off table)')
  // Near miss: shot aimed toward Cup 3 only knocks 1 cup off (need exact 2!)
  assertAllThreeRates(frozen, [7.0, 0, 3.85], false, 'multi offSupport NEAR-MISS (only 1 of 3 cups off table, need exact 2)')
}

// =========================================================================
// 5c. Causal domino chain causedBy (h13: "Push the first domino so the last falls")
//     Launching Domino 1 through the air into Domino 5 MUST FAIL (Skipped chain)!
// =========================================================================
{
  const domSpec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Domino causal chain',
    actor: 'dom_1', goal: 'Push the first domino so that the last one falls',
    goal_checks: [
      { kind: 'topple', target: 'dom_5', value: 60, causedBy: ['dom_1', 'dom_2', 'dom_3', 'dom_4', 'dom_5'] },
    ],
    parts: [],
    repeats: [
      { kind: 'row', id: 'dom', count: 5, start: [-1.2, 0.71, 0], step: [0.58, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.5, friction: 0.72, bounce: 0.05, color: '#15a79c' } },
    ],
  }
  const c = compileScene(domSpec, { runSettle: true, runRapierPreflight: true })
  const comp = compileStructuredChecks(domSpec.goal_checks, c.world, c.actor)
  const frozen = setupAndFreeze(c.world, c.actor, comp.goal)
  // PASS: gentle horizontal push tips dom_1 -> dom_2 -> dom_3 -> dom_4 -> dom_5 in exact causal order!
  assertAllThreeRates(frozen, [2.6, 0, 0], true, 'causedBy chain PASS (dom_1 -> dom_2 -> dom_3 -> dom_4 -> dom_5)')
  // FAIL: zero push leaves all standing!
  assertAllThreeRates(frozen, [0, 0, 0], false, 'causedBy chain FAIL (no push)')
  // NEAR-MISS (h13 exploit): high loft launches dom_1 OVER dom_2..dom_4 straight into dom_5!
  const flyRow = simulate(frozen, { id: 1, vel: [2.4, 6.5, 0] }, 4, false, 1)
  assert.equal(flyRow.score.pass, false, 'Flying dom_1 directly into dom_5 must fail causedBy chain (' + flyRow.score.tests[0].detail + ')')
  assert.match(flyRow.score.tests[0].detail, /Skipped chain|Chain broken/i)
  assertAllThreeRates(frozen, [2.4, 6.5, 0], false, 'causedBy chain NEAR-MISS (dom_1 launched over middle dominoes into dom_5)')
}

// =========================================================================
// 6. All 12 required natural English wordings + Ambiguity asks instead of guessing
// =========================================================================
{
  // Build a small multi-object scene to verify every wording parses into the exact expected rule!
  const wSpec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Parser coverage world',
    actor: 'ball', goal: 'Travel 2 m',
    parts: [
      { id: 'plank', kind: 'box', name: 'Plank', pos: [-3.0, 0.4, 0], size: [1.6, 0.8, 1.6], color: '#8a7a68' },
      { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'plank' }, radius: 0.25, dynamic: true, mass: 1.5, color: '#df3e36' },
      { id: 'box1', kind: 'box', name: 'Box 1', pos: [0, 0.5, 0], size: [1.0, 1.0, 1.0], dynamic: true, mass: 2.0, color: '#4168e0' },
      { id: 'box2', kind: 'box', name: 'Box 2', pos: [0, 0.5, 2.0], size: [1.0, 1.0, 1.0], dynamic: true, mass: 2.0, color: '#4168e0' },
      { id: 'cone', kind: 'cone', name: 'Cone', place: { relation: 'on_top_of', of: 'box1' }, radius: 0.2, height: 0.6, dynamic: true, mass: 0.4, color: '#fb782d' },
      { id: 'shelf', kind: 'box', name: 'Shelf', pos: [3.0, 0.8, 0], size: [1.0, 0.14, 2.6], color: '#5d6775' },
      { id: 'book1', kind: 'box', name: 'Book 1', place: { relation: 'on_top_of', of: 'shelf', offset: [0, -0.6] }, size: [0.3, 0.5, 0.15], dynamic: true, mass: 0.3, color: '#43aa5b' },
      { id: 'book2', kind: 'box', name: 'Book 2', place: { relation: 'on_top_of', of: 'shelf', offset: [0, 0.0] }, size: [0.3, 0.5, 0.15], dynamic: true, mass: 0.3, color: '#43aa5b' },
      { id: 'book3', kind: 'box', name: 'Book 3', place: { relation: 'on_top_of', of: 'shelf', offset: [0, 0.6] }, size: [0.3, 0.5, 0.15], dynamic: true, mass: 0.3, color: '#43aa5b' },
      { id: 'bottle1', kind: 'cylinder', name: 'Bottle 1', place: { relation: 'on_top_of', of: 'shelf', offset: [0.3, -0.7] }, radius: 0.08, height: 0.36, dynamic: true, mass: 0.2, color: '#15a79c' },
      { id: 'bottle2', kind: 'cylinder', name: 'Bottle 2', place: { relation: 'on_top_of', of: 'shelf', offset: [0.3, 0.0] }, radius: 0.08, height: 0.36, dynamic: true, mass: 0.2, color: '#15a79c' },
      { id: 'bottle3', kind: 'cylinder', name: 'Bottle 3', place: { relation: 'on_top_of', of: 'shelf', offset: [0.3, 0.7] }, radius: 0.08, height: 0.36, dynamic: true, mass: 0.2, color: '#15a79c' },
      { id: 'barrel', kind: 'cylinder', name: 'Barrel', pos: [-2.0, 0.45, 3.0], radius: 0.3, height: 0.9, dynamic: true, mass: 3.0, color: '#8a7a68' },
      { id: 'crate1', kind: 'box', name: 'Crate 1', pos: [2.0, 0.4, 3.0], size: [0.7, 0.8, 0.7], dynamic: true, mass: 1.0, color: '#efbf36' },
      { id: 'crate2', kind: 'box', name: 'Crate 2', pos: [2.0, 0.4, 4.0], size: [0.7, 0.8, 0.7], dynamic: true, mass: 1.0, color: '#efbf36' },
      { id: 'ladder', kind: 'box', name: 'Ladder', pos: [4.5, 1.0, 2.0], size: [0.15, 2.0, 0.5], dynamic: true, mass: 1.5, color: '#797c86' },
      { id: 'pin1', kind: 'domino', name: 'Pin 1', pos: [4.5, 0.45, -2.0], size: [0.2, 0.9, 0.2], dynamic: true, mass: 0.3, color: '#f6f6f3' },
      { id: 'pin2', kind: 'domino', name: 'Pin 2', pos: [4.5, 0.45, -1.4], size: [0.2, 0.9, 0.2], dynamic: true, mass: 0.3, color: '#f6f6f3' },
      { id: 'target', kind: 'box', name: 'Target', pos: [5.5, 0.8, 0], size: [0.7, 1.6, 1.2], color: '#4168e0' },
      { id: 'gate', kind: 'box', name: 'Gate', pos: [2.0, 0.8, -2.5], size: [0.16, 1.6, 1.2], dynamic: true, mass: 1.0, color: '#efbf36' },
    ],
  }
  const c = compileScene(wSpec, { runSettle: false, runRapierPreflight: false })
  const w = c.world
  const p = txt => parseGoal(txt, w, c.actor)

  assert.equal(p('Knock over exactly one pin').rules[0].mode, 'exact')
  assert.equal(p('Knock the cone off Box 1').rules[0].kind, 'offSupport')
  assert.equal(p('Knock Book 1 onto the floor').rules[0].kind, 'onSurface')
  assert.equal(p('Drop the ball off the plank').rules[0].kind, 'offSupport')
  assert.equal(p('Drop the ball off the plank').rules[0].subject, c.actor)
  assert.equal(p('Swing Crate 1 into the target').rules[0].kind, 'hit')
  assert.equal(w.items[p('Swing Crate 1 into the target').actor].name, 'Crate 1')
  assert.equal(p('Push the barrel into the crates').rules[0].kind, 'hitAny')
  assert.equal(w.items[p('Push the barrel into the crates').actor].name, 'Barrel')
  assert.equal(p('Move at least 1 box').rules[0].kind, 'move')
  assert.equal(p('Move at least 1 box').rules[0].count, 1)
  assert.equal(p('Hit the target after the gate opens').rules[0].kind, 'afterEvent')
  assert.equal(p('Knock the ladder down').rules[0].kind, 'topple')
  assert.equal(w.items[p('Knock the last book over').rules[0].targets[0]].name, 'Book 3')
  const midBottle = p('Knock off the middle bottle')
  assert.equal(midBottle.rules[0].kind, 'offSupport')
  assert.equal(w.items[midBottle.rules[0].subject].name, 'Bottle 2')
  assert.equal(w.items[midBottle.rules[0].support].name, 'Shelf')

  // Ambiguous plural without quantifier MUST ask instead of choosing!
  assert.throws(() => p('Knock over the pins'), /Ambiguous count/i, 'Bare plural pins must ask instead of choosing')
  assert.throws(() => p('Move the boxes'), /Ambiguous count/i, 'Bare plural boxes must ask instead of choosing')
  assert.throws(() => p('Knock over the books'), /Ambiguous count/i, 'Bare plural books must ask instead of choosing')
  console.log('  ✓ All 12 natural English goal wordings + ambiguity clarification passed.')
}

// =========================================================================
// 7. Structured goal_checks in afterimage-scene v1 + Browser 1-click confirmation gate
// =========================================================================
{
  const structuredSpec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Cone off box (assistant checks)',
    actor: 'ball',
    goal: 'Knock the cone off the box without knocking it back on',
    goal_checks: [
      { kind: 'offSupport', subject: 'cone', support: 'box' },
    ],
    claims: [
      { phrase: 'A cone on a box', parts: ['cone'], count: 1, relation: 'on', of: 'box' },
      { phrase: 'a ball on a launch ledge', parts: ['ball'], count: 1, relation: 'on', of: 'ledge' },
    ],
    parts: [
      { id: 'ledge', kind: 'box', name: 'Launch ledge', pos: [-3.0, 0.5, 0], size: [1.4, 1.0, 1.4], color: '#5d6775' },
      { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'ledge' }, radius: 0.28, dynamic: true, mass: 2.0, bounce: 0.25, color: '#df3e36' },
      { id: 'box', kind: 'box', name: 'Box', pos: [0, 0.5, 0], size: [2.0, 1.0, 2.0], friction: 0.85, color: '#4168e0' },
      { id: 'cone', kind: 'cone', name: 'Cone', place: { relation: 'on_top_of', of: 'box', offset: [0, 0] }, radius: 0.22, height: 0.72, dynamic: true, mass: 0.5, friction: 0.85, bounce: 0.1, color: '#fb782d' },
    ],
  }
  const compiled = compileScene(structuredSpec, { runSettle: true, runRapierPreflight: true })
  assert.equal(compiled.goalSource, 'assistant_checks')
  assert.equal(compiled.goal, structuredSpec.goal)
  assert.match(compiled.lines[0], /Cone.*leaves Box.*below its top/)

  // Verify browser UI:
  // (a) Assistant goal_checks shows BOTH "You asked:" and "Afterimage will check:", disables #buildRun until 1 click on #buildConfirmChecks!
  // (b) Built-in parser scene hides #buildConfirmChecksWrap (zero extra click!).
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } })
    const errors = []
    page.on('pageerror', e => errors.push(e.message))
    await page.goto(pathToFileURL('dist/Build-a-world.html').href)
    await page.waitForSelector('#builder[open]')

    // Built-in parser first: no confirmation checkbox required!
    await page.getByRole('button', { name: 'High arc', exact: true }).click()
    await page.waitForFunction(() => document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle'))
    assert.equal(await page.isHidden('#buildConfirmChecksWrap'), true, 'Built-in parser must NOT require extra confirmation click')
    assert.equal(await page.isDisabled('#buildRun'), false, 'Built-in parser must allow Build & search directly')
    const builtInRules = await page.innerText('#buildRules')
    assert.match(builtInRules, /You asked:.*Afterimage will check:/, 'Must show both You asked and Afterimage will check')

    // Type the user's request first, then paste assistant JSON with goal_checks:
    // MUST require 1 click on #buildConfirmChecks (and zero unbuilt-part warnings)!
    await page.fill('#worldText', 'A cone on a box and a ball on a launch ledge. Knock the cone off the box without knocking it back on.')
    await page.waitForTimeout(200)
    await page.fill('#worldText', JSON.stringify(structuredSpec, null, 2))
    await page.waitForFunction(() => document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle') && !document.querySelector('#buildConfirmChecksWrap')?.hidden)
    const structRules = await page.innerText('#buildRules')
    assert.match(structRules, /You asked: Knock the cone off the box without knocking it back on/)
    assert.match(structRules, /Afterimage will check: Cone #4 leaves Box #3 and ends below its top/)
    assert.equal(await page.isHidden('#buildAcceptWrap'), true, 'Matching assistant JSON should have no unbuilt-part warnings')
    assert.equal(await page.isDisabled('#buildRun'), true, 'Assistant goal_checks must block search until 1 confirmation click')

    // 1 click confirms checks and enables search!
    await page.check('#buildConfirmChecks')
    assert.equal(await page.isDisabled('#buildRun'), false, 'Checking #buildConfirmChecks must enable #buildRun')
    await page.click('#buildRun')
    await page.waitForFunction(() => document.querySelector('#evidence')?.textContent.includes('Goal met at 120, 240 and 480 Hz'), null, { timeout: 90000 })
    const interp = await page.innerText('#interpretation')
    assert.match(interp, /You asked: Knock the cone off the box without knocking it back on/)
    assert.match(interp, /Afterimage will check: Cone #4 leaves Box #3/)
    assert.deepEqual(errors, [])
    console.log('  ✓ Browser 1-click confirmation gate + Explorer structured goal_checks search passed.')
  } finally {
    await browser.close()
  }
}

console.log('All 5 new goal checks (pass/fail/near-miss @ 120/240/480 Hz), 12 wordings, ambiguity checks, and structured goal_checks UI passed.')
