import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { buildPrompt, starters, proceduralStarters, sceneExamples } from './src/world-prompt.js'
import {
  detectUnsupportedPhysics,
  jsonSceneWriter,
  createLocalModelWriter,
  buildAiAssistantPrompt,
  buildAiRepairPrompt,
  REQUIREMENTS_JSON_SCHEMA,
  SCENE_JSON_SCHEMA,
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

// 8. Copy-for-AI prompt & repair prompt builders (works today, zero download!)
const aiPrompt = buildAiAssistantPrompt('A shelf with four books and a marble. Knock the last book over.')
assert.match(aiPrompt, /afterimage-scene/)
assert.match(aiPrompt, /attached_by_hinge/)
assert.match(aiPrompt, /Example 1:/)
assert.match(aiPrompt, /Example 3:/)
assert.match(aiPrompt, /A shelf with four books and a marble/)
const repPrompt = buildAiRepairPrompt('A ball and a target.', '{"bad":1}', 'Settle test failed: fell 200 cm')
assert.match(repPrompt, /Settle test failed: fell 200 cm/)
assert.match(repPrompt, /A ball and a target/)

// 9. Two-step schema-constrained local model writer:
//    Step 1 lists requirements (REQUIREMENTS_JSON_SCHEMA)
//    Step 2 writes scene (SCENE_JSON_SCHEMA)
//    Repair loop catches overlap, 2 s settle failure, AND requirement misses (excluded object / missing item)!
const seenStages = []
const seenErrors = []
const mockTwoStepBackend = async (messages, { stage, attempt, schema }) => {
  seenStages.push({ stage, attempt, hasSchema: Boolean(schema) })
  if (stage === 'requirements') {
    assert.strictEqual(schema, REQUIREMENTS_JSON_SCHEMA, 'Step 1 must pass REQUIREMENTS_JSON_SCHEMA')
    return JSON.stringify({
      refused: false, reason: '',
      objects: [{ name: 'Ball', count: 1, kind: 'ball', dynamic: true }, { name: 'Target', count: 1, kind: 'box', dynamic: false }],
      excluded: ['goalkeeper'],
      gravity: 9.81,
      relations: [],
      user_goal: 'Hit Target',
    })
  }
  assert.strictEqual(schema, SCENE_JSON_SCHEMA, 'Step 2 must pass SCENE_JSON_SCHEMA')
  if (attempt === 0) {
    // Attempt 0: overlapping boxes (preflight catches it!)
    return JSON.stringify({
      format: 'afterimage-scene', version: 1, name: 'Overlap draft', gravity: 9.81, actor: 'ball', goal: 'Hit Target', assumptions: [],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [0, 0.4, 0], radius: 0.4, dynamic: true, mass: 2 },
        { id: 'target', kind: 'box', name: 'Target', pos: [0.1, 0.7, 0], size: [0.8, 1.4, 1.4] },
      ],
    })
  }
  seenErrors.push(messages.at(-1).content)
  if (attempt === 1) {
    // Attempt 1: settled & non-overlapping, BUT wrongly included an excluded "Goalkeeper"!
    return JSON.stringify({
      format: 'afterimage-scene', version: 1, name: 'Excluded object draft', gravity: 9.81, actor: 'ball', goal: 'Hit Target', assumptions: [],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.4, 0], radius: 0.4, dynamic: true, mass: 2 },
        { id: 'gk', kind: 'box', name: 'Goalkeeper', pos: [1, 0.7, 0], size: [0.5, 1.4, 0.8] },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.8, 1.4, 1.4] },
      ],
    })
  }
  // Attempt 2: repaired clean scene matching Step 1 requirements!
  return validJson
}
const mockModelWriter = createLocalModelWriter(mockTwoStepBackend, { maxRepairs: 3 })
const repaired = await mockModelWriter.generate('A ball and a target with no goalkeeper. Hit Target.')
assert.strictEqual(repaired.ok, true, 'Two-step model writer should succeed after 2 guided repairs')
assert.strictEqual(repaired.repairs, 2)
assert.strictEqual(seenStages[0].stage, 'requirements')
assert.strictEqual(seenStages[1].stage, 'scene')
assert.match(seenErrors[0], /overlap/i)
assert.match(seenErrors[1], /Excluded "goalkeeper"/i, 'Attempt 2 must receive requirement-miss repair feedback for excluded goalkeeper')

// 10. Review-6 Commit 1: Pasted assistant replies (fenced markdown, surrounding prose, refusal JSON, sentence-vs-JSON coverage, all-noun check, standalone JSON unchecked)
const fencedReply = `Here is the scene you asked for:\n\n\`\`\`json\n${validJson}\n\`\`\`\n\nPaste this into Afterimage!`
const fencedBuilt = buildPrompt(fencedReply)
assert.strictEqual(fencedBuilt.world.name, 'Test shot', 'Must accept fenced JSON with prose before and after')
assert.strictEqual(fencedBuilt.coverage.comparedWithPrompt, false, 'Standalone JSON with no user sentence must NOT claim comparedWithPrompt')
assert.strictEqual(fencedBuilt.coverage.summary, 'Not compared with a description')
assert.strictEqual(fencedBuilt.coverage.items.some(c => c.status === 'built'), false, 'Standalone JSON must NEVER show green built chips')

// Assistant refusal JSON must show the assistant's reason cleanly (never "Unknown blueprint field")
assert.throws(
  () => buildPrompt('Sorry!\n```json\n{"refused": true, "reason": "Water and buoyancy are not supported."}\n```'),
  /Assistant refused: Water and buoyancy are not supported/i,
  'Refusal JSON must display assistant reason cleanly',
)

// Exact Review-6/7 giraffe repro: pasted ball+target JSON without claims held against user's giraffe sentence!
const giraffePrompt = 'A room with a doorway, a ball, a target and a giraffe. Hit the giraffe.'
const giraffeChecked = buildPrompt(fencedReply, 1, { comparePrompt: giraffePrompt })
assert.strictEqual(giraffeChecked.coverage.comparedWithPrompt, true)
assert.strictEqual(giraffeChecked.coverage.hasUnbuilt, true, 'Missing claims + missing giraffe/doorway + changed goal must set hasUnbuilt=true')
assert.strictEqual(giraffeChecked.coverage.goalChanged, true, 'Changed goal must set goalChanged=true')
assert(giraffeChecked.coverage.items.some(c => /This answer was not checked against your sentence/i.test(c.text)), 'Without claims must explicitly say not checked against sentence')
assert(giraffeChecked.coverage.items.some(c => c.status === 'not_understood' && /giraffe/i.test(c.text)), 'Must flag unverified "giraffe"')
assert(giraffeChecked.coverage.items.some(c => c.status === 'not_understood' && /doorway/i.test(c.text)), 'Must flag unverified "doorway"')
assert(giraffeChecked.coverage.items.some(c => c.status === 'not_understood' && /Goal:/i.test(c.text)), 'Must flag changed goal')

// Pasted JSON without claims must NEVER fall back to green!
const extraPartJson = JSON.stringify({
  format: 'afterimage-scene', version: 1, name: 'Extra part', actor: 'ball', goal: 'Hit Target',
  parts: [
    { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.4, 0], radius: 0.4, dynamic: true, mass: 2 },
    { id: 'extra', kind: 'box', name: 'Goalkeeper', pos: [0, 0.7, 0], size: [0.5, 1.4, 0.8], dynamic: true, mass: 3 },
    { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.8, 1.4, 1.4] },
  ],
})
const extraChecked = buildPrompt(extraPartJson, 1, { comparePrompt: 'A ball and a target. Hit Target.' })
assert.strictEqual(extraChecked.coverage.hasUnbuilt, true, 'Answer without claims must block search')
assert.strictEqual(extraChecked.coverage.items.some(c => c.status === 'built'), false, 'Answer without claims must NEVER show green built rows')

// 11. Review-7 Commit 2: AI instructions completeness, fixed examples, repair prompt schema, and "Needs goal checks"
const fullAiPrompt = buildAiAssistantPrompt('A ramp with a crate on it. Slide the crate off.')
for (const checkKind of [
  'hit:', 'avoid:', 'avoidAll:', 'through:', 'inside:', 'near:', 'on:', 'travel:',
  'rise:', 'topple:', 'move:', 'offSupport:', 'onSurface:', 'crossGap:', 'afterEvent:', 'chain:', 'causedBy',
]) {
  assert(fullAiPrompt.includes(checkKind), `buildAiAssistantPrompt must document ${checkKind}`)
}
for (const mech of ['"joints"', '"fields"', '"center"', '"movers"', '"place"', '"repeats"', '"hinge"', '"spherical"']) {
  assert(fullAiPrompt.includes(mech), `buildAiAssistantPrompt must document ${mech}`)
}
// Fixed examples must keep prompt goal verbatim (no silent goal rewrite!)
assert(fullAiPrompt.includes('"goal": "Knock over the stack"'), 'Example 1 must keep "Knock over the stack" verbatim')
assert(fullAiPrompt.includes('"goal": "Knock over all the dominoes"'), 'Example 3 must keep "Knock over all the dominoes" verbatim')
assert(!fullAiPrompt.includes('via Pendulum paddle'), 'Example 3 must NOT add "via Pendulum paddle" to the verbatim goal')
// Repair prompt must also carry the full goal_checks + mechanism reference for fresh chats
const fullRepair = buildAiRepairPrompt('A ball and a box.', '{}', 'Needs goal_checks')
assert(fullRepair.includes('offSupport:') && fullRepair.includes('afterEvent:') && fullRepair.includes('"center"'), 'Repair prompt must include goal_checks and fields/joints schema')

// "Needs goal checks": valid scene whose English goal cannot be parsed STILL compiles and returns needsGoalChecks=true!
const unparsedGoalJson = JSON.stringify({
  format: 'afterimage-scene', version: 1, name: 'Valid scene unparsed goal',
  actor: 'ball', goal: 'Send the sphere soaring gracefully past the mystery monolith',
  parts: [
    { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.4, 0], radius: 0.4, dynamic: true, mass: 2 },
    { id: 'mono', kind: 'box', name: 'Monolith', pos: [3, 1.0, 0], size: [0.8, 2.0, 0.8] },
  ],
})
const softBuilt = buildPrompt(unparsedGoalJson)
assert.strictEqual(softBuilt.needsGoalChecks, true, 'Valid pasted scene with unparsed goal must return needsGoalChecks=true instead of throwing')
assert.strictEqual(softBuilt.world.items.length, 2, 'Scene geometry must still be built and previewable')
assert(softBuilt.goalError && softBuilt.goalError.length > 0, 'Must expose goalError explaining why parser could not read the goal')

console.log('ALL COMMIT 1 (REVIEW 5 + REVIEW 6) + COMMIT 2 (REVIEW 7) WRITER, COPY-FOR-AI, COVERAGE, AND ASSISTANT-PASTE TESTS PASSED!')
