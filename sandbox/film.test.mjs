// Learning from a video: following something, building its world, testing it, and asking what if.
// Usage: node film.test.mjs [track|world|panel ...]
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { initPhysics } from './src/physics.js'
import { Runner } from './src/learn.js'
import { make } from './src/world.js'
import { asScene, change, freePart, learnFilm, predict } from './src/video-world.js'
import { watch } from './src/track.js'
import { serialize, deserialize, validate } from './src/document.js'
import { openBrowser, out } from './test-env.mjs'

await initPhysics()
const chosen = process.argv.slice(2), want = name => !chosen.length || chosen.includes(name)
const near = (a, b, by, what) => assert(Math.abs(a - b) <= by, `${what}: ${a}, expected ${b} give or take ${by}`)
let seed = 5; const next = () => (seed = seed * 16807 % 2147483647) / 2147483647, shake = s => s * Math.sqrt(-2 * Math.log(next())) * Math.cos(6.283 * next())
const none = new Map(), turned = a => a * Math.PI / 180

// A path as a tracker would give it: the simulated middle of the thing, seen by a camera, in pixels.
function filmed(world, vel, { fps = 60, seconds = 1.5, slow = 1, px = 300, noise = .15, spin = false, skip = () => false } = {}) {
  const n = Math.floor(seconds * fps * slow), times = Array.from({ length: n }, (_, i) => i / fps / slow), o = world.items[0]
  const path = [o.pos, ...new Runner(none).run(world, { launch: { body: 0, vel }, times: times.slice(1), bodies: [0], tracks: [], rolls: spin })[0]]
  return path.filter((_, i) => !skip(i)).map(p => ({ x: 200 + (p[0] - o.pos[0]) * px + shake(noise), y: 300 - (p[1] - o.pos[1]) * px + shake(noise), r: o.size[0] / 2 * px }))
}
const bouncer = (bounce, size = .12) => ({ name: 'b', gravity: 9.81, floor: false, items: [make('Ball', [0, .9, 0], { name: 'Ball', size: [size, size, size], mass: .4, bounce, friction: .3, drag: 0 }), make('Box', [0, -.05, 0], { name: 'Floor', size: [8, .1, 2], dynamic: false, bounce, friction: .3 })] })
function ramp(kind, spread, degrees = 16, grip = .9) {
  const a = turned(degrees), size = .066, r = size / 2 + .01, up = [Math.sin(a), Math.cos(a)], at = -.35
  const thing = make(kind, [at * Math.cos(a) + r * up[0], 1 - at * Math.sin(a) + r * up[1], 0], { name: 'Thing', size: kind === 'Cylinder' ? [size, .11, size] : [size, size, size], rot: kind === 'Cylinder' ? [90, 0, 0] : [0, 0, kind === 'Box' ? -degrees : 0], mass: .3, bounce: 0, friction: grip, drag: 0 })
  if (spread) thing.spread = spread
  return { name: 'r', gravity: 9.81, floor: false, items: [thing, make('Box', [0, 1, 0], { name: 'Ramp', size: [4, .02, .5], rot: [0, 0, -degrees], dynamic: false, bounce: 0, friction: grip })] }
}
const down = (v, degrees = 16) => [v * Math.cos(turned(degrees)), -v * Math.sin(turned(degrees)), 0]
const learn = (points, fps, o) => learnFilm(points, fps, freePart(points), o)

if (want('world')) {
  // How the weight is spread: the same as the formula for a rolling body.
  for (const [kind, own] of [['Cylinder', .5], ['Ball', .4]]) for (const spread of [undefined, 1.67, 2, .05]) {
    const w = ramp(kind, spread), p = new Runner(none).run(w, { times: [.2, .4, .6], bodies: [0] })[0], s = p.map(q => Math.hypot(q[0] - w.items[0].pos[0], q[1] - w.items[0].pos[1]))
    const expected = 9.81 * Math.sin(turned(16)) / (1 + own * (spread ?? 1)); near((s[2] - 2 * s[1] + s[0]) / .04, expected, .025 * expected, `${kind} with spread ${spread ?? 'left out'}`)
  }
  const w = ramp('Cylinder', 2), back = await deserialize(new File([await serialize(w, none)], 'w.afterimage')); assert.equal(back.scene.items[0].spread, 2, 'Saving keeps the spread'); assert.equal(back.scene.items[1].spread, undefined)
  for (const bad of [0, -1, 4, NaN, '1']) assert.throws(() => validate({ ...w, items: [{ ...w.items[0], spread: bad }, w.items[1]] }, none), /Invalid rigid body/)

  // A bouncing ball: the bounce, the size from gravity alone, and the second half from the first.
  for (const bounce of [.6, .8]) {
    const got = learn(filmed(bouncer(bounce), [.5, 0, 0]), 60, { on: 'air', slow: 1 })
    near(got.world.items[0].bounce, bounce, .04, 'Bounce'); near(got.v.size, .12, .006, 'Width judged by how it falls'); assert(got.test.mean < .02, `The unseen half is off by ${got.test.mean} m`)
  }
  // The other way round: a known size gives the slow motion.
  near(learn(filmed(bouncer(.7), [.5, 0, 0], { fps: 30, slow: 8, seconds: .5 }), 30, { on: 'air', size: .12 }).v.slow, 8, .3, 'Slow motion')
  // A film with every fifth picture missing.
  const gaps = learn(filmed(bouncer(.7), [1.6, 2, 0], { fps: 30, slow: 4, seconds: .55, skip: i => i % 5 === 3 }), 30, { on: 'air', size: .12 }); near(gaps.v.slow, 4, .2, 'Slow motion when pictures are missing')

  // Full, solid and hollow are told apart, and one can be turned into another.
  const roll = (spread, v = .4) => filmed(ramp('Cylinder', spread), down(v), { fps: 30, slow: 8, seconds: .55, px: 900, spin: true }), can = { on: 'surface', size: .066, shape: 'Can', slow: 8 }
  const cans = [.05, 1, 2].map(s => learn(roll(s), 30, can)); near(cans[1].world.items[0].spread, 1, .12, 'Solid'); near(cans[2].world.items[0].spread, 2, .25, 'Hollow'); assert(cans[0].world.items[0].spread < .15, 'Full of liquid')
  assert.match(cans[0].says[0], /full can/); assert.match(cans[1].says[0], /solid/); assert.match(cans[2].says[0], /hollow/)
  const instead = predict(cans[0].v, change(cans[0].v, cans[0], { spread: 2 })), real = cans[2].v.path
  near(Math.hypot(instead.at(-1)[0] - cans[0].v.path[0][0], instead.at(-1)[1] - cans[0].v.path[0][1]), Math.hypot(real.at(-1)[0] - real[0][0], real.at(-1)[1] - real[0][1]), .015, 'The full can made hollow goes as far as the hollow one')

  // Grip of something that slides, and the same thing on a steeper slope.
  const slide = d => learn(filmed(ramp('Box', 0, d, .25), down(.2, d), { fps: 60, seconds: .9, px: 300 }), 60, { on: 'surface', size: .066, shape: 'Box', slow: 1 }), a = slide(25), b = slide(35)
  near(a.world.items[0].friction, .25, .03, 'Grip'); const steeper = predict(a.v, change(a.v, a, { tilt: 10 })), k = steeper.length - 1
  near(Math.hypot(...steeper[k].map((x, i) => x - a.v.path[0][i])), Math.hypot(...b.v.path[k + 1].map((x, i) => x - b.v.path[0][i])), .06, 'Ten degrees steeper')

  // Changes do what they say, and leave the learned world alone.
  const before = JSON.stringify(cans[1].world), far = c => { const p = predict(cans[1].v, change(cans[1].v, cans[1], c)).at(-1); return Math.hypot(p[0] - cans[1].v.path[0][0], p[1] - cans[1].v.path[0][1]) }
  assert(far({ tilt: 10 }) > far({}) + .02 && far({ tilt: -10 }) < far({}) && far({ gravity: 1.62 }) < far({})); assert.equal(JSON.stringify(cans[1].world), before)
  const scene = asScene(cans[1].v, cans[1]); validate(scene, none); assert.equal(scene.start, undefined); assert(Math.hypot(...scene.items[0].vel) > .3 && scene.items[0].spin[2] < 0, 'It leaves rolling')
  // Where only the person can know something, it says so.
  assert.throws(() => learn(roll(1), 30, { on: 'surface', shape: 'Can' }), /How wide/); assert.throws(() => freePart([null, null]), /anything moving/)
  console.log('world: ok')
}

if (want('track')) {
  // Pictures drawn here: a ball with its shadow in front of a noisy wall with a dark stripe.
  const W = 320, H = 240, n = 60, wall = new Float32Array(W * H).map((_, i) => 165 + 14 * Math.sin(i * 12.9898) - (i % W > 200 && i % W < 215 ? 70 : 0)), at = i => [40 + 3.7 * i, 200 - 150 * Math.abs(Math.sin(.07 * i + .3))]
  const picture = i => {
    const f = new Uint8ClampedArray(W * H * 4), [bx, by] = at(i)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const k = y * W + x, d = Math.hypot(x - bx, y - by), dark = Math.hypot(x - bx - 16, y - by - 10) < 11 ? .72 : 1, on = Math.min(1, Math.max(0, 11.5 - d)), v = (wall[k] + shake(3)) * dark
      f.set([v * (1 - on) + 215 * on, v * .97 * (1 - on) + 95 * on, v * .9 * (1 - on) + 40 * on, 255], 4 * k)
    }
    return f
  }
  const got = await watch(picture, n, W, H), off = got.points.map((p, i) => p ? Math.hypot(p.x - at(i)[0], p.y - at(i)[1]) : null).filter(v => v !== null)
  assert(off.length >= n - 6, `Seen in ${off.length} of ${n}`); near(off.sort((a, b) => a - b)[off.length >> 1], 0, 1.2, 'Middle of the ball'); near(got.size, 11, 1.3, 'Its radius, without the shadow')
  // The same, filmed by a shaking hand: the places come out as the first picture would have seen them.
  const hand = i => [1, .0018 * Math.sin(.21 * i), 6 * Math.sin(.17 * i), 5 * Math.sin(.11 * i)], big = (x, y) => { const u = (x + 800) * .09, v = (y + 800) * .11; return 130 + 45 * Math.sin(u) * Math.cos(v) + 25 * Math.sin(.31 * x + .2 * y) + 20 * ((Math.floor((x + 800) / 23) + Math.floor((y + 800) / 19)) % 2) }
  const shaken = i => { const f = new Uint8ClampedArray(W * H * 4), [bx, by] = at(i), [a, b, c, d] = hand(i), k = a * a + b * b; for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) { const x = (a * (u - c) + b * (v - d)) / k, y = (a * (v - d) - b * (u - c)) / k, on = Math.min(1, Math.max(0, 11.5 - Math.hypot(x - bx, y - by))), g = big(x, y); f.set([g * (1 - on) + 235 * on, g * (1 - on) + 60 * on, g * (1 - on) + 30 * on, 255], 4 * (v * W + u)) } return f }
  const held = await watch(shaken, n, W, H); assert(held.moves, 'It notices the hand'); assert.equal(got.moves, undefined, 'It leaves a still film alone')
  const slip = held.points.map((p, i) => p ? Math.hypot(p.x - at(i)[0], p.y - at(i)[1]) : null).filter(v => v !== null).sort((a, b) => a - b); assert(slip.length > n - 10 && slip[slip.length >> 1] < 1.5, `Off by ${slip[slip.length >> 1]} pixels, seen in ${slip.length}`)
  // A fast throw: 26 pixels a picture, with some pictures missing, and leaves shaking at the side.
  const real = Array.from({ length: 24 }, (_, i) => i).filter(i => ![4, 9, 10, 15].includes(i)), fast = i => [20 + 12.5 * real[i], 170 - 13 * real[i] + .55 * real[i] ** 2], throwing = i => { const f = new Uint8ClampedArray(W * H * 4), [bx, by] = fast(i); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const leaf = Math.hypot(x - 285 - 5 * Math.sin(2.1 * i), y - 215) < 8 || Math.hypot(x - 262, y - 220 - 4 * Math.cos(1.7 * i)) < 6, g = Math.hypot(x - bx, y - by) < 5 ? 25 : leaf ? 90 : wall[y * W + x] + shake(3); f.set([g, g, g, 255], 4 * (y * W + x)) } return f }
  const flown = await watch(throwing, real.length, W, H), near5 = flown.points.filter((p, i) => p && Math.hypot(p.x - fast(i)[0], p.y - fast(i)[1]) < 2).length; assert(near5 >= real.length - 3, `Followed in ${near5} of ${real.length}`)
  const still = await watch(() => { const f = new Uint8ClampedArray(W * H * 4); f.fill(120); return f }, 20, W, H); assert.equal(still.points, null, 'Nothing moves')
  console.log('track: ok')
}

if (want('panel')) {
  const browser = await openBrowser(), page = await browser.newPage({ viewport: { width: 1360, height: 840 } }), bad = []
  page.on('pageerror', e => bad.push(e.message)); page.on('console', m => { if (m.type() === 'error') bad.push(m.text()) }); page.on('request', r => { if (/^https?:/.test(r.url())) bad.push('Went online: ' + r.url()) })
  await page.goto(pathToFileURL(new URL('./dist/Afterimage.html', import.meta.url).pathname.replace(/^\/([A-Z]:)/, '$1')).href + '#editor')
  await page.click('#learnBtn'); await page.click('.lnFilm'); await page.waitForSelector('#film[open]')
  // Something that is not a video says so and leaves the choice open.
  await page.setInputFiles('#film input[type=file]', { name: 'x.mp4', mimeType: 'video/mp4', buffer: Buffer.from('not a video') }); await page.waitForFunction(() => /cannot play/.test(document.querySelector('.fmStatus').textContent)); assert(await page.isVisible('.fmPick'))
  await page.click('[data-sample=full]'); await page.waitForSelector('.fmThing:not([hidden])', { timeout: 120000 })
  assert.equal(await page.inputValue('.fmOn'), 'surface'); await page.fill('.fmSize', ''); await page.dispatchEvent('.fmSize', 'change'); assert(await page.isDisabled('.fmGo')); assert.match(await page.textContent('.fmHint'), /how big/); await page.fill('.fmSize', '6.6'); await page.dispatchEvent('.fmSize', 'change')
  await page.click('.fmGo'); await page.waitForSelector('.fmFound:not([hidden])', { timeout: 60000 })
  assert.match(await page.textContent('.fmSays'), /full can/); assert.match(await page.textContent('.fmScore'), /Test:.*first half/)
  await page.click('.fmRun'); await page.$eval('.fmTime input', e => { e.value = 60; e.dispatchEvent(new Event('input', { bubbles: true })) }); await page.waitForTimeout(400)
  const blue = () => page.$eval('#film canvas', c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 2] > d[i] + 60 && d[i + 2] > 180) n++; return n })
  const none = await blue(); await page.selectOption('.fmKnobs [data-key=spread]', '2'); await page.waitForTimeout(300); assert(await blue() > none + 200, 'What would happen is drawn over the film'); await page.screenshot({ path: out('film-what-if.png') })
  await page.selectOption('.fmKnobs [data-key=spread]', ''); await page.waitForTimeout(300); assert(await blue() < none + 50)
  await page.click('.fmOpen'); await page.waitForFunction(() => !document.querySelector('#film').open && document.querySelector('#title').textContent === 'From a video'); await page.click('#play'); await page.waitForTimeout(500); await page.click('#play')
  assert.deepEqual(bad, []); await browser.close(); console.log('panel: ok')
}
