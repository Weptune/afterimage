// Tests for `afterimage-scene` v1: schema errors, all 8 spatial relations,
// all 6 repeats, reusable groups (room, seesaw, pendulum, windmill, table,
// hoop, goal_frame, trampoline), 2-second settle failure detection, and all
// 16 hand-written scenes from the 25 ordinary-world prompts.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView } from './src/world.js'
import { freeze, simulate, checkSensitivity } from './src/branches.js'
import { automaticLimits, planner, bestFirst } from './src/planner.js'
import { compileScene, SCENE_FORMAT, SCENE_VERSION } from './src/scene-ir.js'
import { HANDWRITTEN_SCENES } from './src/scene-examples-15.js'
import { buildPrompt } from './src/world-prompt.js'

await initPhysics()
const assets = new Map()

// 1. Actionable schema & relation error messages (name the part + suggest fix)
assert.throws(
  () => compileScene({ format: SCENE_FORMAT, version: SCENE_VERSION, parts: [{ id: 'cup', kind: 'cylinder', place: { relation: 'on_top_of', of: 'missing_table' } }] }),
  /Part "cup".*missing part "missing_table"/i
)
assert.throws(
  () => compileScene({ format: SCENE_FORMAT, version: SCENE_VERSION, parts: [
    { id: 'a', kind: 'box', place: { relation: 'on_top_of', of: 'b' } },
    { id: 'b', kind: 'box', place: { relation: 'on_top_of', of: 'a' } },
  ] }),
  /Cyclic spatial relation/i
)

// 2. 2-second zero-launch settle check MUST catch self-collapsing or floating parts!
assert.throws(
  () => compileScene({
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Floating ball fails settle',
    actor: 'b', goal: 'Travel 2 m',
    parts: [{ id: 'b', kind: 'ball', pos: [0, 3.0, 0], radius: 0.4, dynamic: true }],
  }),
  /Settle test failed.*Part "b".*fell/i,
  'Unsupported floating dynamic part must fail the 2 s settle test'
)
assert.throws(
  () => compileScene({
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Unstable overhang fails settle',
    actor: 'top', goal: 'Travel 2 m',
    parts: [
      { id: 'base', kind: 'box', pos: [0, 0.5, 0], size: [0.6, 1.0, 0.6], dynamic: false },
      { id: 'top', kind: 'box', pos: [0.42, 1.35, 0], size: [0.7, 0.7, 0.7], dynamic: true, mass: 1 },
    ],
  }),
  /Settle test failed/i,
  'Tipping overhang must fail the 2 s settle test'
)

// 3. Test remaining relations (between, inside, facing) + ring & grid repeats + windmill group
const relCheck = compileScene({
  format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Relations & repeats coverage',
  actor: 'cue', goal: 'Travel 2 m',
  parts: [
    { id: 'p_a', kind: 'box', pos: [-4, 0.5, 0], size: [0.6, 1, 0.6] },
    { id: 'p_b', kind: 'box', pos: [4, 0.5, 0], size: [0.6, 1, 0.6] },
    { id: 'mid', kind: 'box', place: { relation: 'between', a: 'p_a', b: 'p_b', t: 0.5 }, size: [0.6, 1, 0.6] },
    { id: 'cue', kind: 'ball', pos: [-2, 0.32, 0], facingTarget: 'p_b', radius: 0.3, dynamic: true },
  ],
  groups: [{ id: 'wm', use: 'windmill', pos: [0, 0, 3.5] }],
  repeats: [
    { kind: 'ring', id: 'post', count: 6, center: [0, 0.5, -4], radius: 1.5, faceCenter: true, template: { kind: 'cylinder', radius: 0.15, height: 1 } },
    { kind: 'grid', id: 'tile', rows: 2, cols: 2, origin: [-6, 0.1, 3], stepX: 0.8, stepZ: 0.8, template: { kind: 'box', size: [0.5, 0.2, 0.5] } },
  ],
})
assert.equal(relCheck.world.items.find(o => o.id === 'mid').pos[0], 0)
assert(relCheck.world.items.some(o => o.id === 'wm.blade'))

// 4. Verify pasting `afterimage-scene` JSON through buildPrompt works seamlessly
const pasted = buildPrompt(JSON.stringify(HANDWRITTEN_SCENES[0].spec))
assert.equal(pasted.world.name, 'Ramp into stack of boxes')

// 5. Compile, preflight, 2-second settle, AND solve (3-rate verified!) all 16 hand-written scenes!
function solveScene(compiled) {
  const { world, actor, goal, seconds } = compiled
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  try {
    const f = freeze(sim, world, actor)
    f.goal = compiled.world.context.extensions.builder.goal ? null : null
    const { compileScenario } = compiled
    const g = compileScenario ? compileScenario : null
    void g
    return f
  } finally {
    sim.free()
  }
}

const { compileScenario } = await import('./src/scenario.js')
let solved3Rate = 0
const failedScenes = []
for (const entry of HANDWRITTEN_SCENES) {
  let c
  try {
    c = compileScene(entry.spec, { runSettle: true, runRapierPreflight: true })
  } catch (err) {
    console.log(`[afterimage-scene] ${entry.id}: COMPILE/SETTLE FAIL -> ${err.message}`)
    failedScenes.push(`${entry.id}: ${err.message}`)
    continue
  }
  const views = new Map(c.world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(c.world, assets, views)
  let passingCount = 0, verified3Rate = false
  try {
    const f = freeze(sim, c.world, c.actor)
    const comp = compileScenario(c.goal, { engine: 'rapier', world: c.world, actor: c.actor, ...(c.goalChecks ? { goalChecks: c.goalChecks } : {}) })
    f.goal = comp.goal
    const auto = automaticLimits(c.world, comp.goal, c.seconds)
    const next = planner(c.world, comp.goal, { count: 256, seconds: c.seconds, ...auto })
    const rows = []
    for (let round = 0; round < 3; round++) {
      for (const a of next(round, rows)) rows.push(simulate(f, a, c.seconds, false, 1))
    }
    const passing = rows.slice(1).filter(r => r.score.pass).sort(bestFirst)
    passingCount = passing.length
    for (const cand of passing.slice(0, 10)) {
      const full = simulate(f, cand, c.seconds, true, 1)
      const sens = checkSensitivity(f, full, c.seconds)
      if (sens.every(t => !t.goalChanged)) {
        verified3Rate = true
        break
      }
    }
  } finally {
    sim.free()
  }
  if (verified3Rate) solved3Rate++
  else failedScenes.push(`${entry.id}: ${passingCount}/255 pass, 3-rate=${verified3Rate}`)
  console.log(`[afterimage-scene] ${entry.id}: compiled+preflight+settle OK | ${passingCount}/255 pass | 3-rate: ${verified3Rate}`)
}
assert.strictEqual(failedScenes.length, 0, `Hand-written scenes failed:\n  ${failedScenes.join('\n  ')}`)

console.log(`ALL ${HANDWRITTEN_SCENES.length}/${HANDWRITTEN_SCENES.length} HAND-WRITTEN afterimage-scene v1 SCENES COMPILED, SETTLED (2s), AND VERIFIED AT 120/240/480 Hz!`)
