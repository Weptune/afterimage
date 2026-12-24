// The Node engine must give what the app's own functions give, on development scenes only.
// Reference paths are written out here from the app's exported functions, not from engine.mjs.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView } from './src/world.js'
import { buildPrompt } from './src/world-prompt.js'
import { freeze, simulate, checkSensitivity } from './src/branches.js'
import { automaticLimits, planner, bestFirst } from './src/planner.js'
import { compareWorldInterventions, buildInterventions } from './src/counterfactual.js'
import { defaultFlipParams, searchParameterFlips } from './src/flip-search.js'
import { runSettleTest } from './src/scene-ir.js'
import { readDocument } from './src/document.js'
import { HANDWRITTEN_SCENES } from './src/scene-examples-15.js'
import { build, search, whatIf, flip, plan, replay, worldFile, safeScene, claimProblems, LIMITS } from './engine.mjs'

await initPhysics()
const assets = new Map(), LAUNCHES = 32
const byId = id => HANDWRITTEN_SCENES.find(s => s.id === id)
const parsed = x => JSON.parse(JSON.stringify(x))

function reference(p, count) {
  const sim = new Simulation(p.world, assets, new Map(p.world.items.map(o => [o.id, createView(o, assets)])))
  const f = freeze(sim, p.world, p.actor)
  sim.free()
  f.goal = p.compiledGoal
  const next = planner(p.world, f.goal, { count, seconds: p.seconds, ...automaticLimits(p.world, f.goal, p.seconds) }), rows = []
  for (let r = 0; r < 3; r++) for (const a of next(r, rows)) rows.push(simulate(f, a, p.seconds))
  const passing = rows.filter(r => r.id && r.score.pass).sort(bestFirst)
  const sure = passing.slice(0, 12).filter(r => checkSensitivity(f, simulate(f, r, p.seconds, true), p.seconds).every(t => !t.goalChanged))
  return { rows, passing, sure: sure.slice(0, 3).map(r => r.id) }
}

// ---------- 1. Build and search agree on every development scene ----------
let compared = 0, solved = 0
for (const s of HANDWRITTEN_SCENES) {
  const p = buildPrompt(JSON.stringify(s.spec), undefined, { comparePrompt: s.prompt })
  const b = await build(s.spec, s.prompt)
  assert(b.handle, s.id + ' builds')
  assert.deepEqual(parsed(b.handle.world.items), parsed(p.world.items), s.id + ' same bodies')
  assert.deepEqual(b.checks, p.lines, s.id + ' same goal checks')
  assert.equal(b.claims.summary, p.claimReport.summary, s.id + ' same claims verdict')
  assert.equal(b.problems.some(x => x.kind === 'settle'), false, s.id + ' settles')
  assert.equal(runSettleTest(p.world, { expectMotionIds: p.expectMotionIds }).length, 0)
  if (p.claimReport.hasUnbuilt) assert.equal(b.ok, false, s.id + ' must not be ok when the app reports unbuilt claims')
  const want = reference(p, LAUNCHES), got = await search(b.handle, { launches: LAUNCHES })
  assert.equal(got.tried, LAUNCHES - 1)
  assert.equal(got.passed120, want.passing.length, s.id + ' same number of working launches')
  assert.deepEqual(got.works.map(w => w.id), want.sure, s.id + ' same confirmed launches')
  for (const w of got.works) {
    assert.deepEqual(w.rates, [true, true, true])
    assert.deepEqual(w.exact, want.rows.find(r => r.id === w.id).vel)
  }
  if (!got.ok) assert(got.closest?.tests.length || got.fragile.length, s.id + ' failure shows the closest miss')
  compared++
  solved += got.ok
}
assert(compared >= 10)
console.log(`Build and search: ${compared} scenes match the app, ${solved} solved with ${LAUNCHES} launches`)

// ---------- 2. What if and flip agree ----------
for (const id of ['icy_car', 'basketball_hoop', 'trampoline_platform']) {
  const s = byId(id), { handle: h } = await build(s.spec, s.prompt)
  const { works, closest } = await search(h, { launches: 48, keep: 1 }), launch = works[0] ?? closest
  const a = { id: launch.id, vel: launch.exact ?? launch.velocity }
  const moon = buildInterventions(h.world, h.actor).filter(x => x.id === 'gravity-moon')
  const app = compareWorldInterventions(h.world, h.actor, h.goal, a, [], moon, h.seconds).results[0]
  const w = await whatIf(h, launch, { kind: 'gravity', value: 1.62 })
  assert.deepEqual([w.status, w.after.rates, w.pathShiftCm], [app.status, app.rates, app.pathShiftCm], id + ' same what-if')
  const param = defaultFlipParams(h.world, h.actor).find(x => x.id === 'gravity')
  const f = (await flip(h, launch, 'gravity')).results[0]
  assert.deepEqual(f, searchParameterFlips(h.world, h.actor, h.goal, a, h.seconds, param), id + ' same flip')
  console.log(`What if and flip: ${id} matches the app (${w.status}, ${f.status})`)
}

// A goal written as goal_checks must give the same flips and what-ifs as the same goal in English.
{
  const s = byId('trampoline_platform')
  const { handle: h } = await build(s.spec, s.prompt), { works } = await search(h, { launches: 48, keep: 1 })
  const { handle: c } = await build({ ...s.spec, goal_checks: [{ kind: 'hit', target: 'target' }] }, s.prompt)
  assert.deepEqual(c.compiledGoal, h.compiledGoal)
  const params = ['gravity', 'mass', 'friction', 'obstacle_pos']
  let flips = 0
  for (const id of params) {
    const x = (await flip(h, works[0], id)).results[0], y = (await flip(c, works[0], id)).results[0]
    assert.equal(y.status, x.status, id)
    const key = f => [f.lo, f.hi, f.flipValue, f.delta, f.confirmed3Rate, f.leftRates, f.rightRates, f.confirmedBothOuter]
    assert.deepEqual(y.flips.map(key), x.flips.map(key), id + ' same flips with goal_checks')
    flips += x.flips.length
  }
  assert(flips > 0, 'the comparison covers at least one flip')
  const [x, y] = [await whatIf(h, works[0], { kind: 'mass', value: 5 }), await whatIf(c, works[0], { kind: 'mass', value: 5 })]
  assert.deepEqual(y, x)
  console.log(`Flips with goal_checks: ${params.length} properties, ${flips} flips identical`)
}

// ---------- 3. Changes the app offers no button for ----------
const crate = (over = {}) => ({
  format: 'afterimage-scene', version: 1, name: 'Fence', actor: 'ball', goal: 'Hit the crate without touching the fence',
  goal_checks: [{ kind: 'hit', target: 'crate' }, { kind: 'avoid', target: 'fence' }],
  claims: [{ phrase: 'A ball', parts: ['ball'] }, { phrase: 'a fence', parts: ['fence'] }, { phrase: 'a crate 6 m away', parts: ['crate'], distance: { from: 'ball', value: 6 } }],
  parts: [
    { id: 'fence', kind: 'box', name: 'Fence', pos: [0, .5, 0], size: [.2, 1, 3] },
    { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, .3, 0], radius: .3, dynamic: true, mass: 1 },
    { id: 'crate', kind: 'box', name: 'Crate', pos: [3, .5, 0], size: [1, 1, 1], dynamic: true, mass: 3 },
  ], ...over,
})
const sentence = 'A ball, a fence and a crate 6 m away. Hit the crate without touching the fence.'
const good = await build(crate(), sentence)
assert.equal(good.ok, true, JSON.stringify(good.problems))
{
  const h = good.handle, { works, withoutLaunch } = await search(h, { launches: 64, enough: 1 })
  assert(works.length && !withoutLaunch)
  const gone = await whatIf(h, works[0], { kind: 'remove', part: 'fence' })
  assert.equal(gone.status, 'INVALIDATED', 'removing a part the goal names invalidates the goal')
  const near = await whatIf(h, works[0], { kind: 'move', part: 'crate', by: [0, 0, 4] })
  assert.equal(near.status, 'BROKEN')
  assert(near.firstContactDifference)
  // Removing an earlier part shifts every index after it. The goal must still look at the crate.
  const extra = crate({ parts: [{ id: 'post', kind: 'box', name: 'Post', pos: [0, .5, 6], size: [.2, 1, .2] }, ...crate().parts] })
  const { handle: shifted } = await build(extra, sentence)
  const same = await whatIf(shifted, works[0], { kind: 'remove', part: 'post' })
  assert.deepEqual([same.status, same.pathShiftCm], ['SURVIVED', 0])
  // offSupport keeps two part numbers. Both must follow their parts.
  const cup = { ...crate(), goal: 'Knock the cup off the box', actor: 'ball', goal_checks: [{ kind: 'offSupport', subject: 'cup', support: 'box' }],
    claims: [{ phrase: 'A ball', parts: ['ball'] }, { phrase: 'a cup on a box', parts: ['cup'], relation: 'on', of: 'box' }, { phrase: 'a box', parts: ['box'] }],
    parts: [{ id: 'post', kind: 'box', name: 'Post', pos: [0, .5, 6], size: [.2, 1, .2] }, { ...crate().parts[1] }, { id: 'box', kind: 'box', name: 'Box', pos: [0, .25, 0], size: [.6, .5, .6] }, { id: 'cup', kind: 'cylinder', name: 'Cup', place: { relation: 'on_top_of', of: 'box' }, radius: .06, height: .2, dynamic: true, mass: .2 }] }
  const c = (await build(cup, 'A ball and a cup on a box. Knock the cup off the box.')).handle, cw = (await search(c, { launches: 64, enough: 1 })).works[0]
  assert(cw, 'the cup scene is solvable')
  assert.equal((await whatIf(c, cw, { kind: 'remove', part: 'post' })).status, 'SURVIVED')
  for (const bad of [{ kind: 'gravity' }, { kind: 'gravity', value: '9' }, { kind: 'mass', value: -1 }, { kind: 'explode' }, { kind: 'move', part: 'nobody', by: [1, 0, 0] }, { kind: 'remove', part: 'ball' }, null])
    await assert.rejects(whatIf(h, works[0], bad), Error)
  await assert.rejects(replay(h, [1, 2]), /velocity/)
  const file = await readDocument(JSON.parse(await worldFile(h, works[0])))
  assert.deepEqual(file.scene.items[h.actor].vel, works[0].exact)
  assert.equal(file.scene.context.extensions.builder.goalChecks.length, 2)
}

// ---------- 4. Problems name the part, the measured value and the wanted value ----------
{
  const parts = crate().parts
  const wrong = async (over, s = sentence) => (await build(crate(over), s)).problems
  const float = await wrong({ parts: parts.map(p => p.id === 'crate' ? { ...p, pos: [3, 2, 0] } : p) })
  assert(float.some(p => p.kind === 'settle' && p.part === 'crate' && /fell \d/.test(p.measured) && p.wanted), JSON.stringify(float))
  const inside = await wrong({ parts: parts.map(p => p.id === 'crate' ? { ...p, pos: [.3, .5, 0] } : p) })
  assert(inside.some(p => p.kind === 'overlap' && /cm/.test(p.measured)))
  const close = await wrong({ parts: parts.map(p => p.id === 'crate' ? { ...p, pos: [1, .5, 0] } : p) })
  assert(close.some(p => p.kind === 'claim' && /measured distance 4\.00 m from Ball, wanted 6 m/.test(p.measured)))
  const slick = await wrong({ parts: parts.map(p => p.id === 'crate' ? { ...p, friction: 1.5 } : p) })
  assert.deepEqual([slick[0].part, slick[0].field, slick[0].measured, slick[0].wanted], ['crate', 'friction', 1.5, '0 to 1'])
  const easier = await wrong({ goal: 'Hit the crate', goal_checks: undefined })
  assert(easier.some(p => p.kind === 'goal' && /Goal changed/.test(p.measured) && p.fix.includes('without touching the fence')))
  assert((await wrong({ claims: undefined }))[0].uncovered.includes('fence'))
  assert((await wrong({}, 'A ball, a fence and a crate 6 m away in water. Hit the crate without touching the fence.')).some(p => p.kind === 'unsupported'))
  assert((await wrong({ parts: parts.map(p => p.id === 'ball' ? { ...p, friciton: .2 } : p) }))[0].fix.includes('Use "friction"'))
  const extra = await build(crate({ parts: parts.map(p => p.id === 'ball' ? { ...p, material: 'rubber' } : p) }), sentence)
  assert(extra.notes.some(n => /ball\.material/.test(n)))
}

// A checker that answers "not checked" must not read as true, and must not read as a fault in the scene.
{
  const claims = [{ phrase: 'a ball in front of it', ok: false, status: 'not checked', reasons: ['cannot measure'] }]
  const held = claimProblems({ hasClaims: true, hasUnbuilt: true, claims, summary: '1 not checked' }, {}, 'ball')
  assert.deepEqual([held.length, held[0].kind, held[0].words], [1, 'not_checked', ['a ball in front of it']])
  assert.deepEqual(claimProblems({ hasClaims: true, hasUnbuilt: false, claims }, {}, 'ball'), [])
}

// ---------- 5. Untrusted input ----------
for (const [bad, why] of [
  ['{"parts":[', /not valid JSON/], [[], /one JSON object/], [null, /one JSON object/],
  [JSON.parse('{"parts":[{"__proto__":{"x":1}}]}'), /forbidden key/], [{ parts: [{ constructor: 1 }] }, /forbidden key/],
  [{ name: '../../etc/passwd' }, /file path/], [{ name: 'C:\\Users\\x' }, /file path/], [{ parts: [{ name: 'https://x.y/z.glb' }] }, /file path/],
  [{ name: '<script>alert(1)</script>' }, /script/], [{ name: 'x'.repeat(3000) }, /2000/],
  [{ name: 'x'.repeat(LIMITS.bytes + 1) }, /limit/], [{ repeats: [{ kind: 'row', count: 1e9 }] }, /limit is 150/],
  [{ repeats: Array(140).fill({ kind: 'grid', rows: 12, cols: 12 }) }, /limit is 150/], [{ groups: Array(100).fill({ use: 'room' }) }, /limit is 150/],
]) assert.throws(() => safeScene(bad), why)
assert.equal({}.x, undefined)
for (const junk of [undefined, 7, 'hello', {}, { format: 'afterimage-scene', version: 1 }, crate({ parts: [null] }), crate({ parts: [{ id: 'a', kind: 'ball', pos: [0, NaN, 0] }] }), crate({ repeats: [5] }), crate({ groups: ['x'] }), crate({ claims: [null, 3] }), crate({ goal_checks: [null] }), crate({ joints: [null] }), crate({ openings: [{ kind: 'hoop' }] })]) {
  const b = await build(junk, sentence)
  assert.equal(b.ok, false)
  assert(b.problems.length && b.problems.every(p => p.fix))
}

// ---------- 6. Planner hook ----------
const p = await plan(good.handle, { seconds: 1, maxPushes: 1 })
assert.equal(typeof p.available, 'boolean')
console.log('Engine tests passed. Multi-push planning available:', p.available)
process.exit(0)
