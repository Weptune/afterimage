import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { buildPrompt, buildLegacyPrompt } from './src/world-prompt.js'
import {
  detectUnsupportedPhysics,
  createLegacyGrammarWriter,
  localSceneWriter,
  jsonSceneWriter,
  createLocalModelWriter,
} from './src/scene-writers.js'

await initPhysics()

// 1. Unsupported physics must NEVER be silently dropped — must refuse by name
for (const [txt, re] of [
  ['A boat floating on water.', /water|buoyancy|fluid/i],
  ['A silk flag waving in the wind.', /cloth|fabric|flag/i],
  ['A castle with four towers and a catapult. Destroy a tower.', /break|fracture|destroy/i],
  ['A robot arm next to a conveyor belt with parcels.', /robot arm|conveyor/i],
  ['A warehouse with shelves and a forklift. Move the pallet.', /forklift/i],
]) {
  const res = await localSceneWriter.generate(txt)
  assert.strictEqual(res.refused, true, `Must refuse "${txt}"`)
  assert.match(res.reason, re, `Refusal reason must name unsupported physics for "${txt}"`)
  assert.throws(() => buildPrompt(txt), re, `buildPrompt must also refuse "${txt}"`)
}

// 2. Previously refused ordinary prompts now build cleanly in buildPrompt with disclosed assumptions
for (const prompt of [
  'A red ball, a wall 2 m tall and a target behind it. Hit the target without touching the wall.',
  'Two rooms joined by a doorway, a ball and a target. Hit the target.',
  'A long tunnel with a ball and a target at the end. Hit the target.',
  'A windy bridge with a ball and a target. Hit the target.',
  'Low gravity on the Moon, a ball and a target 10 m away. Hit the target.',
  'A bowling lane with ten pins and a heavy ball. Knock over all the pins.',
  'A kitchen table with a cup near the edge. Knock the cup off the table.',
]) {
  const built = buildPrompt(prompt)
  assert(built.world.items.length >= 2, `Expected built world for "${prompt}"`)
  assert(Array.isArray(built.assumptions) && built.assumptions.length >= 1, `Must disclose assumptions for "${prompt}"`)
}

// 3. Pasted JSON writer compiles valid JSON and rejects invalid JSON with clear error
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

// 4. Local model JSON writer: verify up-to-3 compiler/preflight/settle repair loop using mock backend (NO download)
const seenErrors = []
const mockRepairBackend = async (messages, { attempt }) => {
  if (attempt === 0) {
    // Attempt 0: overlapping boxes (preflight catches it!)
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
    // Attempt 1: floating dynamic box (2s settle check catches it!)
    return JSON.stringify({
      format: 'afterimage-scene', version: 1, name: 'Floating draft', actor: 'ball', goal: 'Hit Target',
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 2.5, 0], radius: 0.4, dynamic: true, mass: 2 },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.8, 1.4, 1.4] },
      ],
    })
  }
  // Attempt 2: repaired clean scene!
  return validJson
}
const mockModelWriter = createLocalModelWriter(mockRepairBackend, { maxRepairs: 3 })
const repaired = await mockModelWriter.generate('A ball and a target. Hit the target.')
assert.strictEqual(repaired.ok, true, 'Model writer should succeed after 2 compiler-guided repairs')
assert.strictEqual(repaired.repairs, 2)
assert.match(seenErrors[0], /overlap/i, 'Attempt 1 must receive preflight overlap error')
assert.match(seenErrors[1], /settle|dropped/i, 'Attempt 2 must receive 2s settle error')

// 5. Legacy writer still preserves baseline behavior (classic & procedural starters still work)
const legacy = createLegacyGrammarWriter(buildLegacyPrompt)
const legMaze = await legacy.generate('A maze with a ball and a target. Hit the target through the maze.')
assert.strictEqual(legMaze.ok, true)
const legWall = await legacy.generate('A red ball, a wall 2 m tall and a target behind it. Hit the target without touching the wall.')
assert.strictEqual(legWall.ok, false)

console.log('ALL SCENE WRITER TESTS (refusals, assumptions, pasted JSON, 3-round LLM repair loop, legacy parity) PASSED!')
