// Learning what is different about a world from what really happened in it.
// Usage: node learn.test.mjs [causes|recording|pushes|panel ...]
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { initPhysics } from './src/physics.js'
import { Runner, describe, explain, readRecording, roughness, withCause } from './src/learn.js'
import { alternatives, planEither, tellingPush } from './src/learn-plan.js'
import { compileScenario } from './src/scenario.js'
import { drawEffects } from './src/effects.js'
import { make, sample } from './src/world.js'
import { emptySystems } from './src/systems.js'
import { validate, serialize, deserialize } from './src/document.js'
import { openBrowser, out } from './test-env.mjs'

await initPhysics()
const chosen = process.argv.slice(2), want = name => !chosen.length || chosen.includes(name), none = new Map()
const base = { name: 'Room', gravity: 9.81, floor: true, items: [make('Ball', [0, .1, 0], { id: 'ball', name: 'Ball', size: [.2, .2, .2], mass: .4, bounce: .4, drag: .3 }), make('Box', [3, .25, .1], { id: 'crate', name: 'Crate', size: [.5, .5, .5], mass: 2 }), make('Box', [2, .5, -2], { id: 'wall', name: 'Wall', size: [3, 1, .2], dynamic: false })] }
let seed = 11; const next = () => (seed = seed * 16807 % 2147483647) / 2147483647, shake = s => s * Math.sqrt(-2 * Math.log(next())) * Math.cos(6.283 * next())
const times = Array.from({ length: 60 }, (_, i) => (i + 1) / 30)
function record(truth, vel = [3.2, 2, 0], noise = .002) {
  const clip = { launch: { body: 0, vel }, times, bodies: [0, 1] }; clip.tracks = new Runner(none).run(truth, clip).map(t => t.map(p => p.map(v => v + shake(noise)))); clip.noise = roughness(clip); return clip
}
const far = (a, b) => Math.max(...a.map((p, i) => Math.hypot(...p.map((v, k) => v - b[i][k]))))

if (want('causes')) {
  // Each hidden thing is named, and new throws then go where they really would.
  const truths = { nothing: [], wind: [{ kind: 'wind', p: [-1, 1.4] }], magnet: [{ kind: 'magnet', p: [1.6, .3, 1.2, 1.5] }], zone: [{ kind: 'zone', p: [1.5, 0, .9, 1.2, 0, 0, 3] }], friction: [{ kind: 'friction', p: [.05], on: 0 }], weight: [{ kind: 'weight', p: [-1.2], on: 1 }], gravity: [{ kind: 'gravity', p: [-4] }], two: [{ kind: 'wind', p: [0, 1.2] }, { kind: 'weight', p: [1.1], on: 1 }] }
  for (const [name, cause] of Object.entries(truths)) {
    const truth = withCause(base, cause), clip = record(truth), got = await explain(base, [clip], none), kinds = c => c.map(q => q.kind).sort().join()
    assert(kinds(got.found[0].cause) === kinds(cause) || name === 'two' && kinds(got.found[0].cause) === 'wind', name + ': ' + describe(base, got.found[0].cause).join(' ')) // the crate barely moves, so its weight may not show
   ; assert.equal(got.usual, name === 'nothing', name)
    const again = { launch: { body: 0, vel: [2.4, 1.5, .8] }, times, bodies: [0] }, run = new Runner(none), real = run.run(truth, again)[0], learned = run.run(withCause(base, got.found[0].cause), again)[0], before = run.run(base, again)[0]
    // A push in one place is only known where something passed.
    if (!['nothing', 'zone', 'weight', 'two'].includes(name)) assert(far(real, learned) < .15 * far(real, before) + .02, `${name}: a new throw is off by ${far(real, learned)} m, and by ${far(real, before)} m before learning`)
  }
  // Something without a name: a whirl. It may not claim more than it found, and has to do better than not learning.
  const whirl = structuredClone(base); whirl.systems = { ...withCause(base, []).systems, pushes: [{ id: 'w', name: 'W', spots: Array.from({ length: 25 }, (_, i) => { const x = i % 5 - .5, z = Math.floor(i / 5) - 2; return [x, z, -1.6 * z, 0, 1.6 * (x - 1.5)] }), reach: .7, turn: 0, slow: 0 }] }
  const clip = record(whirl), got = await explain(base, [clip], none), top = got.found[0].cause, run = new Runner(none); const left = far(run.run(whirl, clip)[0], run.run(withCause(base, top), clip)[0]) / far(run.run(whirl, clip)[0], run.run(base, clip)[0]); assert(left < .6, `${left} of the difference is left`); assert(left < .1 || !got.explained, 'It does not claim to have explained it')
  console.log('causes: ok')
}

if (want('recording')) {
  const good = { format: 'afterimage-recording', version: 1, launch: { body: 'Ball', vel: [1, 0, 0] }, times: times.slice(0, 8), tracks: { ball: times.slice(0, 8).map(t => [t, .1, 0]) } }
  assert.equal(readRecording(good, base).bodies[0], 0)
  for (const [change, says] of [[{ format: 'x' }, /not a recording/], [{ times: [0, 1] }, /6 to 3,000/], [{ times: [...good.times].reverse() }, /rising/], [{ tracks: {} }, /between 1 and 64/], [{ tracks: { nobody: good.tracks.ball } }, /not in this scene/], [{ tracks: { ball: good.tracks.ball.slice(1) } }, /does not match/], [{ tracks: { ball: good.times.map(() => [1, 'x', 2]) } }, /does not match/], [{ launch: { body: 'Wall', vel: [1, 0, 0] } }, /cannot move/], [{ launch: { body: 'Ball', vel: [1, 0] } }, /three speeds/]]) assert.throws(() => readRecording({ ...good, ...change }, base), says)
  // A launch planned with what was learned works in the real world, where the one planned without does not have to.
  const truth = withCause(base, [{ kind: 'wind', p: [0, 2.2] }]), clip = record(truth), got = await explain(base, [clip], none), ways = alternatives(base, [clip], got.found, none), { goal } = compileScenario('Hit the crate', { engine: 'rapier', world: base, actor: 0 }), plan = planEither(base, ways, 0, goal, none, { clip })
  assert(plan, 'A throw that hits the crate in every version that fits'); assert(plan.works.every(Boolean)); const hit = new Runner(none).run(truth, { launch: { body: 0, vel: plan.vel }, times: [2, 4], bodies: [1] })[0][1]; assert(Math.hypot(hit[0] - 3, hit[2] - .1) > .005, 'It hits the crate in the real world too')
  const push = tellingPush(base, [{ cause: [{ kind: 'wind', p: [0, 1] }], main: true, chance: .5 }, { cause: [{ kind: 'magnet', p: [2, .3, 1.5, 2] }], main: true, chance: .5 }], clip, none); assert(push.tells > .1 && push.vel.every(Number.isFinite), 'A throw that tells two explanations apart')
  console.log('recording: ok')
}

if (want('pushes')) {
  // A learned push is an ordinary part of a world: it is saved, checked, and can be switched off.
  const push = { id: 'found-1', name: 'Learned push', spots: [[0, 0, 0, 0, 2]], reach: 2, turn: 0, slow: 0 }, w = withCause(base, []); w.systems.pushes = [push]; drawEffects(w); validate(w, none)
  const back = await deserialize(new File([await serialize(w, none)], 'w.afterimage')); assert.deepEqual(back.scene.systems.pushes, w.systems.pushes)
  const clip = { launch: { body: 0, vel: [1, 1, 0] }, times: [.3, .6], bodies: [0] }, run = new Runner(none), side = x => run.run(x, clip)[0][1][2], off = structuredClone(w); off.systems.pushes[0].on = false
  assert(side(w) > .1, 'It pushes'); assert(Math.abs(side(off)) < 1e-3, 'Switched off, it does not')
  for (const bad of [{ reach: 0 }, { spots: [[0, 0, 0]] }, { spots: [[0, 0, NaN, 0, 0]] }, { turn: 1e9 }]) { const b = structuredClone(w); Object.assign(b.systems.pushes[0], bad); assert.throws(() => validate(b, none), undefined, JSON.stringify(bad)) }
  console.log('pushes: ok')
}

if (want('panel')) {
  const browser = await openBrowser(), page = await browser.newPage({ viewport: { width: 1360, height: 840 } }), bad = []
  page.on('pageerror', e => bad.push(e.message)); page.on('console', m => { if (m.type() === 'error') bad.push(m.text()) })
  await page.goto(pathToFileURL(new URL('./dist/Afterimage.html', import.meta.url).pathname.replace(/^\/([A-Z]:)/, '$1')).href + '#editor'); await page.click('#learnBtn')
  await page.$eval('#learnPanel', e => { e.dataset.seed = 7 }); await page.click('.lnMystery'); assert.match(await page.textContent('.lnGap'), /from where I expected/)
  await page.click('.lnGo'); await page.waitForSelector('.lnItem', { timeout: 180000 }); assert.match(await page.textContent('.lnItem'), /Fits best|Not clear yet/)
  await page.click('.lnReveal'); assert((await page.textContent('.lnTruth')).length > 10); await page.screenshot({ path: out('learn-found.png') })
  // A new secret starts from nothing: the answer to the last one must not be on screen any more.
  await page.$eval('#learnPanel', e => { e.dataset.seed = 30 }); await page.click('.lnMystery'); assert.equal(await page.textContent('.lnTruth'), ''); assert(await page.isHidden('.lnFound'))
  await page.setInputFiles('.lnFile', { name: 'r.json', mimeType: 'application/json', buffer: Buffer.from('{"a":1}') }); await page.waitForFunction(() => /not a recording/.test(document.querySelector('.lnStatus').textContent))
  await page.click('#learnExit'); assert(await page.isVisible('#learnBtn'))
  // What was found is an ordinary part of a world: change its numbers, take it out, and undo both.
  const w = { ...sample('empty'), items: [make('Ball', [0, 1, 0], { id: 'ball', name: 'Ball' }), make('Box', [2, 1, 0], { id: 'post', name: 'Post', dynamic: false })],
    systems: { ...emptySystems(), magnets: [{ id: 'm', name: 'Found magnet', center: [1, 1, 1], strength: 2, range: 3, falloff: 'linear' }], pushes: [{ id: 'p', name: 'Swerve', spots: [], reach: 1, turn: .75 }],
      links: [{ id: 'l', type: 'spring', a: 'ball', b: 'post', anchorA: [0, 0, 0], anchorB: [0, 0, 0], restLength: 1, stiffness: 20, damping: 0 }], triggers: [{ id: 't', mode: 'once', when: { type: 'time', at: 1 }, do: [{ action: 'off', target: 'm' }] }] } }
  await page.setInputFiles('#picker', { name: 'found.json', mimeType: 'application/json', buffer: Buffer.from(await serialize(w, new Map())) }); await page.click('#worldTab')
  const set = page.locator('[aria-label="Magnet 1 pull"]'); await set.fill('5'); await set.press('Enter'); assert.equal(await page.inputValue('[aria-label="Magnet 1 pull"]'), '5')
  assert.equal(await page.inputValue('[aria-label="Learned push 1 swerve"]'), '0.75'); assert.equal(await page.inputValue('[aria-label="Spring 1 stiffness"]'), '20')
  await page.click('[aria-label="Remove magnets 1"]'); assert.equal(await page.locator('[data-effect="magnets"]').count(), 0); assert.equal(await page.locator('[data-drop="triggers"]').count(), 0)
  await page.click('[aria-label="Remove pushes 1"]'); await page.click('[aria-label="Remove links 1"]'); assert.equal(await page.locator('[data-effect]').count(), 0)
  await page.click('#undo'); await page.click('#undo'); await page.click('#undo'); assert.equal(await page.inputValue('[aria-label="Magnet 1 pull"]'), '5')
  await page.screenshot({ path: out('learn-edit.png') }); assert.deepEqual(bad, []); await browser.close(); console.log('panel: ok')
}
