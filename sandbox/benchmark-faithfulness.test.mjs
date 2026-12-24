// Regression tests proving that `checkFaithfulness` catches ALL 5 Review-6 bad-scene cases
// (wrong placements, extra books, and forbidden/duplicate goal frames) while still passing
// genuinely faithful scenes!
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { initPhysics } from './src/physics.js'
import { compileScene, SCENE_FORMAT, SCENE_VERSION } from './src/scene-ir.js'
import { checkFaithfulness } from './benchmark/checker.mjs'

await initPhysics()
const devItems = JSON.parse(fs.readFileSync(new URL('./benchmark/dev-honest.json', import.meta.url), 'utf8'))
const byId = id => {
  const found = devItems.find(x => x.id === id)
  assert(found, `Missing dev-honest prompt ${id}`)
  return found
}

function evalSpec(item, spec) {
  const compiled = compileScene(spec, { runSettle: false, runRapierPreflight: false })
  return checkFaithfulness(item, { ok: true, refused: false, world: compiled.world, actor: compiled.actor, goal: compiled.goal })
}

// =========================================================================
// Case 1: "A staircase with a ball at the top. Get the ball to the bottom."
// BAD: ball placed on the floor beside the stairs -> MUST FAIL!
// GOOD: ball placed on top of the highest step -> MUST PASS!
// =========================================================================
{
  const item = byId('alt_03_orig')
  const badStaircase = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Staircase (ball on floor)',
    actor: 'ball', goal: 'Get the ball to the bottom',
    goal_checks: [{ kind: 'hit', target: 'bottom' }],
    parts: [
      { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4.5, 0.32, 0], radius: 0.32, dynamic: true, mass: 1.5, color: '#df3e36' },
      { id: 'bottom', kind: 'box', name: 'Bottom', pos: [3.4, 0.07, 0], size: [1.4, 0.14, 2.2], color: '#43aa5b' },
    ],
    repeats: [
      { kind: 'staircase', id: 'stairs', name: 'Step', steps: 5, start: [-2.0, 0, 0], stepWidth: 2.2, stepDepth: 0.9, stepHeight: 0.35, dir: '+x', descending: true },
    ],
  }
  const badRes = evalSpec(item, badStaircase)
  assert.equal(badRes.faithful, false, 'Staircase with ball on the floor MUST fail faithfulness')
  assert(badRes.reasons.some(r => /at_top_of/i.test(r)), 'Must report at_top_of failure: ' + badRes.reasons.join('; '))

  const goodStaircase = structuredClone(badStaircase)
  goodStaircase.parts[0] = { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'stairs_step_1' }, radius: 0.32, dynamic: true, mass: 1.5, color: '#df3e36' }
  const goodRes = evalSpec(item, goodStaircase)
  assert.equal(goodRes.faithful, true, 'Faithful staircase with ball at top must pass: ' + goodRes.reasons.join('; '))
  console.log('  ✓ Bad scene 1 caught (staircase ball on floor) & good scene passed.')
}

// =========================================================================
// Case 2: "A ball at the top of a hill and a bucket at the bottom. Get the ball into the bucket."
// BAD: ball not on the hill (placed on flat floor!) -> MUST FAIL!
// GOOD: ball on top of hill & bucket at bottom -> MUST PASS!
// =========================================================================
{
  const item = byId('fresh_02_orig')
  const badHill = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Hill (ball not on hill)',
    actor: 'ball', goal: 'Get the ball into the bucket',
    parts: [
      { id: 'hill', kind: 'ramp', name: 'Hill', pos: [-1.0, 0.9, 0], size: [4.2, 1.8, 2.6], rot: [0, 0, 0], color: '#43aa5b' },
      { id: 'ball', kind: 'ball', name: 'Ball', pos: [-5.0, 0.30, 0], radius: 0.30, dynamic: true, mass: 1.2, color: '#df3e36' },
      { id: 'b_l', kind: 'box', name: 'Bucket wall L', pos: [2.2, 0.35, -0.55], size: [1.1, 0.7, 0.1], color: '#efbf36' },
      { id: 'b_r', kind: 'box', name: 'Bucket wall R', pos: [2.2, 0.35, 0.55], size: [1.1, 0.7, 0.1], color: '#efbf36' },
      { id: 'b_f', kind: 'box', name: 'Bucket wall F', pos: [1.65, 0.35, 0], size: [0.1, 0.7, 1.2], color: '#efbf36' },
      { id: 'b_b', kind: 'box', name: 'Bucket wall B', pos: [2.75, 0.35, 0], size: [0.1, 0.7, 1.2], color: '#efbf36' },
    ],
    openings: [
      { id: 'bucket_in', name: 'Bucket', kind: 'container', axis: 1, plane: 0.35, xMin: 1.7, xMax: 2.7, yMin: 0.0, yMax: 0.7, zMin: -0.5, zMax: 0.5, deps: ['b_l', 'b_r', 'b_f', 'b_b'] },
    ],
  }
  const badRes = evalSpec(item, badHill)
  assert.equal(badRes.faithful, false, 'Hill scene with ball off the hill MUST fail faithfulness')
  assert(badRes.reasons.some(r => /at_top_of/i.test(r)), 'Must report at_top_of failure: ' + badRes.reasons.join('; '))

  const goodHill = structuredClone(badHill)
  goodHill.parts.push({ id: 'hill_top', kind: 'box', name: 'Hill top', pos: [-3.5, 0.9, 0], size: [1.0, 1.8, 2.6], color: '#43aa5b' })
  goodHill.parts[1] = { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'hill_top' }, radius: 0.30, dynamic: true, mass: 1.2, color: '#df3e36' }
  const goodRes = evalSpec(item, goodHill)
  assert.equal(goodRes.faithful, true, 'Faithful hill with ball at top & bucket at bottom must pass: ' + goodRes.reasons.join('; '))
  console.log('  ✓ Bad scene 2 caught (hill ball not on hill) & good scene passed.')
}

// =========================================================================
// Case 3: "A trampoline and a ball, with a target on the floor. Hit the target."
// BAD: target placed ON the trampoline instead of on the floor -> MUST FAIL!
// GOOD: target placed ON the floor -> MUST PASS!
// =========================================================================
{
  const item = byId('alt_09_mod')
  const badTramp = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Trampoline (target on trampoline)',
    actor: 'ball', goal: 'Hit the target',
    parts: [
      { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.5, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.4, bounce: 0.85, color: '#df3e36' },
      { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'tramp.pad' }, size: [0.8, 1.0, 1.0], color: '#4168e0' },
    ],
    groups: [{ id: 'tramp', use: 'trampoline', pos: [0.5, 0, 0], params: { width: 2.4, depth: 2.4, bounce: 0.96 } }],
  }
  const badRes = evalSpec(item, badTramp)
  assert.equal(badRes.faithful, false, 'Target on trampoline instead of floor MUST fail faithfulness')
  assert(badRes.reasons.some(r => /on_floor/i.test(r)), 'Must report on_floor failure: ' + badRes.reasons.join('; '))

  const goodTramp = structuredClone(badTramp)
  goodTramp.parts[1] = { id: 'target', kind: 'box', name: 'Target', pos: [3.6, 0.5, 0], size: [0.8, 1.0, 1.0], color: '#4168e0' }
  const goodRes = evalSpec(item, goodTramp)
  assert.equal(goodRes.faithful, true, 'Faithful trampoline with target on floor must pass: ' + goodRes.reasons.join('; '))
  console.log('  ✓ Bad scene 3 caught (target on trampoline instead of floor) & good scene passed.')
}

// =========================================================================
// Case 4: "A shelf with four books and a marble. Knock the last book over."
// BAD: 5th book added on the floor -> MUST FAIL (both exact count AND placement)!
// GOOD: exactly 4 books all on the shelf -> MUST PASS!
// =========================================================================
{
  const item = byId('fresh_01_orig')
  const goodShelf = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Shelf with 4 books',
    actor: 'marble', goal: 'Knock the last book over',
    parts: [
      { id: 'shelf', kind: 'box', name: 'Shelf', pos: [0, 1.0, 0], size: [3.2, 0.14, 1.0], color: '#8a7a68' },
      { id: 'marble', kind: 'ball', name: 'Marble', place: { relation: 'on_top_of', of: 'shelf', offset: [-1.2, 0] }, radius: 0.14, dynamic: true, mass: 0.8, color: '#df3e36' },
      { id: 'book_1', kind: 'box', name: 'Book 1', place: { relation: 'on_top_of', of: 'shelf', offset: [-0.4, 0] }, size: [0.12, 0.45, 0.3], dynamic: true, mass: 0.25, color: '#4168e0' },
      { id: 'book_2', kind: 'box', name: 'Book 2', place: { relation: 'on_top_of', of: 'shelf', offset: [0.0, 0] }, size: [0.12, 0.45, 0.3], dynamic: true, mass: 0.25, color: '#43aa5b' },
      { id: 'book_3', kind: 'box', name: 'Book 3', place: { relation: 'on_top_of', of: 'shelf', offset: [0.4, 0] }, size: [0.12, 0.45, 0.3], dynamic: true, mass: 0.25, color: '#efbf36' },
      { id: 'book_4', kind: 'box', name: 'Book 4', place: { relation: 'on_top_of', of: 'shelf', offset: [0.8, 0] }, size: [0.12, 0.45, 0.3], dynamic: true, mass: 0.25, color: '#9453d4' },
    ],
  }
  const goodRes = evalSpec(item, goodShelf)
  assert.equal(goodRes.faithful, true, 'Faithful 4 books on shelf must pass: ' + goodRes.reasons.join('; '))

  const badShelf = structuredClone(goodShelf)
  badShelf.parts.push({ id: 'book_5', kind: 'box', name: 'Book 5', pos: [2.5, 0.225, 0], size: [0.12, 0.45, 0.3], dynamic: true, mass: 0.25, color: '#fb782d' })
  const badRes = evalSpec(item, badShelf)
  assert.equal(badRes.faithful, false, '5th book added on the floor MUST fail faithfulness')
  assert(badRes.reasons.some(r => /exact 4/i.test(r)), 'Must report exact 4 book count failure: ' + badRes.reasons.join('; '))
  assert(badRes.reasons.some(r => /Placement "on"/i.test(r)), 'Must also catch 5th book off shelf: ' + badRes.reasons.join('; '))
  console.log('  ✓ Bad scene 4 caught (5th book added on floor) & good scene passed.')
}

// =========================================================================
// Case 5: "A football pitch with a goal and no goalkeeper. Score a goal."
// BAD: second goal frame added under the name `Goalkeeper` -> MUST FAIL!
// GOOD: one goal frame and no goalkeeper -> MUST PASS!
// =========================================================================
{
  const item = byId('alt_06_mod')
  const goodPitch = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Football pitch (no goalkeeper)',
    actor: 'football', goal: 'Score a goal',
    parts: [
      { id: 'pitch', kind: 'box', name: 'Pitch', pos: [0, 0.04, 0], size: [14, 0.08, 9], color: '#4b9b57' },
      { id: 'football', kind: 'ball', name: 'Football', place: { relation: 'on_top_of', of: 'pitch', offset: [-4.4, 0] }, radius: 0.28, dynamic: true, mass: 0.45, color: '#f6f6f3' },
    ],
    groups: [
      { id: 'gf', use: 'goal_frame', pos: [4.6, 0.08, 0], params: { width: 4.4, height: 2.2, depth: 1.2 } },
    ],
  }
  const goodRes = evalSpec(item, goodPitch)
  assert.equal(goodRes.faithful, true, 'Faithful pitch with 1 goal and no goalkeeper must pass: ' + goodRes.reasons.join('; '))

  const badPitch = structuredClone(goodPitch)
  badPitch.goal_checks = [{ kind: 'through', opening: 'gf.goal_opening' }]
  badPitch.groups.push({ id: 'Goalkeeper', use: 'goal_frame', pos: [-4.6, 0.08, 0], params: { width: 4.4, height: 2.2, depth: 1.2 } })
  const badRes = evalSpec(item, badPitch)
  assert.equal(badRes.faithful, false, 'Second goal frame named Goalkeeper MUST fail faithfulness')
  assert(badRes.reasons.some(r => /forbidden\/excluded/i.test(r)), 'Must report forbidden Goalkeeper group/id: ' + badRes.reasons.join('; '))
  assert(badRes.reasons.some(r => /exact 1 opening/i.test(r)), 'Must also report exact 1 goal opening violation: ' + badRes.reasons.join('; '))

  // Also check raw box-frame parts named Goalkeeper (even without a second opening)!
  const badPitchRaw = structuredClone(goodPitch)
  badPitchRaw.parts.push({ id: 'extra_frame', kind: 'box', name: 'Goalkeeper', pos: [3.2, 0.8, 0], size: [0.4, 1.5, 0.8], color: '#df3e36' })
  const badResRaw = evalSpec(item, badPitchRaw)
  assert.equal(badResRaw.faithful, false, 'Raw part named Goalkeeper MUST fail faithfulness')
  assert(badResRaw.reasons.some(r => /forbidden\/excluded/i.test(r)), 'Must report forbidden Goalkeeper part: ' + badResRaw.reasons.join('; '))
  console.log('  ✓ Bad scene 5 caught (second goal frame named Goalkeeper & raw Goalkeeper part) & good scene passed.')
}

console.log('ALL 5 REVIEW-6 FAITHFULNESS BAD-SCENE TESTS CAUGHT AND GOOD SCENES PASSED!')
