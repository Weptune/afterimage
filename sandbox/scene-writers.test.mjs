import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { buildPrompt, starters, proceduralStarters, sceneExamples } from './src/world-prompt.js'
import {
  detectUnsupportedPhysics,
  jsonSceneWriter,
  createLocalModelWriter,
} from './src/scene-writers.js'

await initPhysics()

// 1. Context-aware unsupported physics refusals (refuse actual unsupported physics, NEVER bare words!)
for (const [txt, re] of [
  ['A boat floating on water.', /water|buoyancy|fluid/i],
  ['A silk flag waving in the wind.', /cloth|fabric|flag/i],
  ['A castle with four towers and a catapult. Destroy a tower.', /break|fracture|destroy/i],
  ['A robot arm next to a conveyor belt with parcels.', /robot arm|conveyor/i],
  ['A warehouse with shelves and a forklift. Move the pallet.', /forklift/i],
]) {
  const det = detectUnsupportedPhysics(txt)
  assert(det, `Must detect unsupported physics for "${txt}"`)
  assert.match(det.reason, re)
  assert.throws(() => buildPrompt(txt), re, `buildPrompt must refuse "${txt}"`)
}

// 2. False-positive guard: "Fire the ball", "pool of light", "drone-shaped box" must NOT be refused as thermal/water/drone!
assert.strictEqual(detectUnsupportedPhysics('Fire the ball at the target. A ball and a target 5 m away.'), null)
assert.strictEqual(detectUnsupportedPhysics('A ball in a pool of light and a target.'), null)
assert.strictEqual(detectUnsupportedPhysics('A ball and a drone-shaped box 4 m away.'), null)

const fire1 = buildPrompt('A ball and a target 5 m away. Fire the ball at the target.')
assert.strictEqual(fire1.goal, 'Fire the ball at the target')
assert.strictEqual(fire1.coverage.goalChanged, false)
const fire2 = buildPrompt('Fire the ball at the target. A ball and a target 5 m away.')
assert.strictEqual(fire2.goal, 'Fire the ball at the target')
assert.strictEqual(fire2.coverage.goalChanged, false)

// 3. NEVER silently replace a user's goal or drop unknown objects!
for (const bad of [
  'A room with a doorway, a ball, a target and a giraffe. Hit the giraffe.',
  'A bowling lane with ten pins and a heavy ball. Knock over exactly one pin.',
  'A football pitch with a goal and no goalkeeper. Score a goal.',
  'A ball, a target and a sleeping cat. Hit the target.',
  'An L-shaped corridor with a ball and a target around the corner. Hit the target.',
]) {
  assert.throws(() => buildPrompt(bad), undefined, `Free-text buildPrompt must NOT silently rewrite or drop parts of "${bad}"`)
}

// 4. Every existing classic starter (6/6) and procedural starter (6/6) still builds cleanly with verbatim goal & zero unbuilt items!
for (const [name, prompt] of [...starters, ...proceduralStarters]) {
  const built = buildPrompt(prompt, 1)
  assert(built.world.items.length >= 2, `Starter "${name}" must build`)
  assert.strictEqual(built.coverage.goalChanged, false, `Starter "${name}" must keep goal verbatim`)
  assert.strictEqual(built.coverage.hasUnbuilt, false, `Starter "${name}" must have zero not_understood items (got ${JSON.stringify(built.coverage.items)})`)
}

// 5. All editable scene examples in the "Start from an example" menu compile + settle cleanly
assert(sceneExamples.length >= 15, 'Start-from-example menu must expose >=15 editable afterimage-scene examples')
for (const ex of sceneExamples) {
  const built = buildPrompt(JSON.stringify(ex.spec), 1, { runSettle: true, runRapierPreflight: true })
  assert(built.world.items.length >= 2, `Example "${ex.name}" must compile & pass 2s settle`)
}

// 6. Floating dynamic box in pasted JSON fails 2 s settle test on buildPrompt(..., { runSettle: true })
const floatingJson = JSON.stringify({
  format: 'afterimage-scene', version: 1, name: 'Floating box test', actor: 'box', goal: 'Travel 2 m',
  parts: [{ id: 'box', kind: 'box', name: 'Floating box', pos: [0, 2.5, 0], size: [0.7, 0.7, 0.7], dynamic: true, mass: 1 }],
})
assert.throws(
  () => buildPrompt(floatingJson, 1, { runSettle: true, runRapierPreflight: true }),
  /Settle test failed|fell/i,
  'Floating mid-air box must fail 2 s settle test',
)

// 7. Pasted JSON writer compiles valid JSON and rejects invalid JSON with clear error
const validJson = JSON.stringify({
  format: 'afterimage-scene', version: 1, name: 'Test shot', actor: 'ball', goal: 'Hit Target',
  parts: [
    { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.4, 0], radius: 0.4, dynamic: true, mass: 2 },
    { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.8, 1.4, 1.4] },
  ],
})
const pjOk = await jsonSceneWriter.generate(validJson, { runSettle: true, runRapierPreflight: true })
assert.strictEqual(pjOk.ok, true)
const pjBad = await jsonSceneWriter.generate('{ bad json')
assert.strictEqual(pjBad.ok, false)
assert.match(pjBad.reason, /Invalid JSON/i)

// 8. Local model JSON writer: verify up-to-3 compiler/preflight/settle repair loop using mock backend (NO download)
const seenErrors = []
const mockRepairBackend = async (messages, { attempt }) => {
  if (attempt === 0) {
    return JSON.stringify({
      format: 'afterimage-scene', version: 1, name: 'Overlap draft', actor: 'ball', goal: 'Hit Target',
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [0, 0.4, 0], radius: 0.4, dynamic: true, mass: 2 },
        { id: 'target', kind: 'box', name: 'Target', pos: [0.1, 0.7, 0], size: [0.8, 1.4, 1.4] },
      ],
    })
  }
  seenErrors.push(messages.at(-1).content)
  if (attempt === 1) {
    return JSON.stringify({
      format: 'afterimage-scene', version: 1, name: 'Floating draft', actor: 'ball', goal: 'Hit Target',
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 2.5, 0], radius: 0.4, dynamic: true, mass: 2 },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.8, 1.4, 1.4] },
      ],
    })
  }
  return validJson
}
const mockModelWriter = createLocalModelWriter(mockRepairBackend, { maxRepairs: 3 })
const repaired = await mockModelWriter.generate('A ball and a target. Hit the target.')
assert.strictEqual(repaired.ok, true, 'Model writer should succeed after 2 compiler-guided repairs')
assert.strictEqual(repaired.repairs, 2)
assert.match(seenErrors[0], /overlap/i)
assert.match(seenErrors[1], /settle|fell/i)

console.log('ALL COMMIT 1 HONEST PARSER, COVERAGE, CONTEXT REFUSAL, SETTLE, AND EXAMPLE-MENU TESTS PASSED!')
