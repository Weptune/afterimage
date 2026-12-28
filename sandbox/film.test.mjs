// Learning from a video: following something, building its world, testing it, and asking what if.
// Usage: node film.test.mjs [track|world|strings|arms|ramp|course|blind|panel|playback|planning ...]
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { initPhysics } from './src/physics.js'
import { Runner } from './src/learn.js'
import { make } from './src/world.js'
import { reach, sayReach } from './src/film-aim.js'
import { asScene, change, freePart, fromPicture, kindOf, learnFilm, predict, predictAll } from './src/video-world.js'
import { watch } from './src/track.js'
import { chase } from './src/chase.js'
import { emptySystems } from './src/systems.js'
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

if (want('strings')) {
  // Worlds whose answer is known: what a camera would see of them, in pixels.
  const see = (world, { fps = 60, seconds = 5, slow = 1, px = 500, noise = .15, tilt = 0 } = {}) => {
    const n = Math.floor(seconds * fps * slow), times = Array.from({ length: n - 1 }, (_, i) => (i + 1) / fps / slow), who = world.items.map((o, i) => o.dynamic ? i : -1).filter(i => i >= 0), t = new Runner(none).run(world, { own: true, times, bodies: who, tracks: [] }), c = Math.cos(tilt), q = Math.sin(tilt)
    return who.map((k, i) => [world.items[k].pos, ...t[i]].map(p => { const x = p[0] * px, y = -p[1] * px; return { x: 320 + c * x - q * y + shake(noise), y: 40 + q * x + c * y + shake(noise), r: world.items[k].size[0] / 2 * px } }))
  }
  const ball = (pos, size, mass, more = {}) => make('Ball', pos, { size: [size, size, size], mass, bounce: .7, friction: .2, drag: 0, ...more }), rub = (slow, dry = 0) => [{ id: 'air', spots: [], reach: 1, slow, rub: dry }]
  const hang = (list, slow = .1) => { const items = list.map(({ x = 0, angle, L, size = .07, mass = .1, v = 0 }) => ball([x + L * Math.sin(angle), -L * Math.cos(angle), 0], size, mass, { vel: [v * Math.cos(angle), v * Math.sin(angle), 0] })), hooks = list.map(({ x = 0 }) => make('Box', [x, 0, 0], { size: [.01, .01, .01], dynamic: false })); return { name: 'h', gravity: 9.81, floor: false, items: [...items, ...hooks], systems: { ...emptySystems(), pushes: rub(slow), links: list.map((h, n) => ({ id: 's' + n, type: 'rope', a: hooks[n].id, b: items[n].id, anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: h.L })) } } }
  const go = ([a, ...others], fps, o) => learnFilm(a, fps, [0, a.length - 1], { ...o, others })

  // One on a string. Its length comes out without being told anything, even when the camera is held a little askew.
  const one = go(see(hang([{ angle: -.8, L: .42 }]), { tilt: .03 }), 60, { slow: 1 }); assert.equal(one.v.kind, 'swing'); near(one.v.hang[0].length, .42, .006, 'Length of the string'); assert(one.test.mean < .004, `The unseen half is off by ${one.test.mean} m`)
  // Told its width instead, it finds the slow motion.
  near(go(see(hang([{ angle: .6, L: .3 }]), { fps: 30, slow: 8, seconds: 2 }), 30, { size: .07 }).v.slow, 8, .2, 'Slow motion')
  // A string twice as long, or on the Moon: the same as filming that.
  const longer = predict(one.v, change(one.v, one, { length: 2 })), real = new Runner(none).run(hang([{ angle: -.8, L: .84 }]), { own: true, times: one.v.times.slice(1), bodies: [0], tracks: [] })[0], base = one.v.hang[0].hook
  near(longer[120][0] - base[0], real[120][0], .03, 'A longer string'); const cut = predict(one.v, change(one.v, one, { cut: .5 })); assert(cut.at(-1)[1] < .1 && Math.hypot(cut.at(-1)[0] - base[0], cut.at(-1)[1] - base[1]) > .43, 'When the string breaks it falls to the floor')

  // Two side by side that knock into each other: how the weights compare and how well they bounce.
  for (const [mass, bounce] of [[.1, .7], [.25, .5]]) {
    const w = hang([{ x: -.036, angle: -.7, L: .45 }, { x: .036, angle: 0, L: .45, mass }]); w.items.slice(0, 2).forEach(o => { o.bounce = bounce })
    const got = go(see(w), 60, { slow: 1 }), [a, b] = got.world.items; near(b.mass / a.mass, mass / .1, .12 * mass / .1, 'Second over first weight'); near(a.bounce, bounce, .06, 'How well they bounce'); assert(got.test.mean < .008, `Two on strings, unseen half off by ${got.test.mean} m`)
    assert.match(got.says.join(' '), mass === .1 ? /equally heavy/ : /Ball 2 is 2\.\d times as heavy/); validate(asScene(got.v, got), none)
  }
  // The same on a table, where only a person can say how large things are.
  const table = (m, v) => ({ name: 't', gravity: 9.81, floor: false, items: [ball([0, .01, 0], .02, .1, { vel: [v, 0, 0], spin: [0, 0, -v / .01], bounce: .8, friction: .15 }), ball([.12, .01, 0], .02, m, { bounce: .8, friction: .15 }), make('Box', [0, -.01, 0], { size: [3, .02, .2], dynamic: false, bounce: 0, friction: .15 })], systems: { ...emptySystems(), pushes: rub(0, .05) } })
  const met = see(table(.3, .35), { fps: 30, slow: 8, seconds: 1.1, px: 1500 }), hit = go(met, 30, { size: .02, slow: 8 }); assert.equal(hit.v.kind, 'meet'); near(hit.world.items[1].mass / hit.world.items[0].mass, 3, .45, 'Weights on the table'); assert(hit.off < .001)
  assert.throws(() => go(met, 30, { slow: 8 }), /How wide/)
  const swapped = predictAll(hit.v, change(hit.v, hit, { heavy: 9 })), as = predictAll(hit.v, hit); assert(swapped[0].at(-1)[0] > as[0].at(-1)[0] + .03 && swapped[1].at(-1)[0] > as[1].at(-1)[0] + .02, 'A heavier first ball goes on, and pushes harder')

  // The other way round. Ask for the place where something faster really stops, and it finds that speed again.
  const whole = go(see(table(.3, .35), { fps: 30, slow: 8, seconds: 2.4, px: 1500 }), 30, { size: .02, slow: 8 }), quick = new Runner(none).run(table(.3, .35 * 1.4), { own: true, times: [12], bodies: [1], tracks: [] })[0][0], way = reach(whole.v, whole, [quick[0], 0, 0]); near(way.changes.speed, 1.4, .08, 'How much faster'); assert(way.works); assert.match(sayReach(whole.v, way), /Ball 1 has to leave 1\.\d+ times as fast\. Ball 2 stops there/)
  const drop = reach(one.v, one, predict(one.v, change(one.v, one, { cut: .9 }), [1.1])[0]); assert(drop.works && drop.off < .01, 'When the string has to break'); assert(!reach(one.v, one, [base[0], base[1] + 3, 0]).works, 'It says when there is no way')
  const flying = learn(filmed(bouncer(.7), [1.2, 1.5, 0]), 60, { on: 'air', slow: 1 }), wish = predict(flying.v, change(flying.v, flying, { speed: 1.3, aim: 12 }), [.5])[0], shot = reach(flying.v, flying, wish); assert(shot.works && shot.off < .02, 'A throw that gets there')

  // On a spring: how fast it bobs, and that a heavier one bobs slower.
  const hook = make('Box', [0, 0, 0], { size: [.02, .02, .02], dynamic: false }), weight = make('Box', [0, -.17, 0], { size: [.03, .03, .03], mass: .2, drag: 0 }), spring = { name: 's', gravity: 9.81, floor: false, items: [weight, hook], systems: { ...emptySystems(), pushes: rub(.2), links: [{ id: 'l', type: 'spring', a: hook.id, b: weight.id, anchorA: [0, 0, 0], anchorB: [0, 0, 0], restLength: .1, stiffness: 60 }] } }
  const bob = go(see(spring, { px: 900, seconds: 3 }), 60, { size: .03, slow: 1, shape: 'Box' }); assert.equal(bob.v.kind, 'spring'); near(bob.v.swings, Math.sqrt(60 / .2) / 2 / Math.PI, .03, 'Times a second'); assert(bob.test.mean < .002)
  const turnsIn = p => { let n = 0; for (let i = 2; i < p.length; i++) if ((p[i][1] - p[i - 1][1]) * (p[i - 1][1] - p[i - 2][1]) < 0) n++; return n }; near(turnsIn(predict(bob.v, change(bob.v, bob, { heavy: 4 }))) / turnsIn(predict(bob.v, bob)), .5, .12, 'Four times as heavy bobs half as often')
  // A ball that bounces is not on a spring, and one that rolls is not on a string.
  for (const [w, v, spin] of [[bouncer(.8), [.2, 0, 0], false], [ramp('Cylinder', 1), down(.3), true]]) { const p = filmed(w, v, { spin }); assert.equal(kindOf([p], [0, p.length - 1]), null) }

  // Pictures: two balls that touch, one of them still at first, and a striped block that would slip along its stripes.
  const W = 320, H = 200, n = 50, a = i => [40 + 3.1 * Math.min(i, 30) + .4 * Math.max(0, i - 30), 100], b = i => [157 + 2.6 * Math.max(0, i - 30), 100], c = i => [250, 100 + 22 * Math.sin(.35 * i)]
  const picture = i => { const f = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = [170, 165, 150].map(q => q + 12 * Math.sin(.11 * x) + shake(2)); for (const [at, r, col] of [[a(i), 12, [40, 50, 110]], [b(i), 12, [120, 170, 180]]]) { const on = Math.min(1, Math.max(0, r + .5 - Math.hypot(x - at[0], y - at[1]))); v = v.map((q, k) => q * (1 - on) + col[k] * on) } const [p, q] = c(i); if (Math.abs(x - p) < 11 && Math.abs(y - q) < 16) v = [0, 0, 0].map(() => 110 + 90 * Math.sin(1.1 * (x - p))); f.set([...v, 255], 4 * (y * W + x)) } return f }
  const two = await chase(picture, n, W, H, [{ i: 5, x: a(5)[0] + 3, y: 102 }, { i: 5, x: 154, y: 98 }]); for (const [t, at] of [[two[0], a], [two[1], b]]) { near(t.size, 12, 1.6, 'Radius'); for (let i = 0; i < n; i++) assert(t.points[i] && Math.hypot(t.points[i].x - at(i)[0], t.points[i].y - at(i)[1]) < 2, `Lost at ${i}`) }
  const [stripes] = await chase(picture, n, W, H, [{ i: 0, x: 250, y: 100, r: 9 }]), slid = stripes.points.map((p, i) => p ? Math.abs(p.y - c(i)[1]) : 99).sort((a, b) => a - b); assert(slid[Math.floor(.9 * n)] < 1.5, `The stripes slip by ${slid[Math.floor(.9 * n)]} pixels`)
  console.log('strings: ok')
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
  // The phone makes its pictures brighter and warmer on the way. That is not something that moves.
  const glow = await watch(i => { const f = picture(i), q = 1 + .16 * Math.sin(i / 17); return f.map((v, k) => k % 4 === 3 ? v : v * (k % 4 === 2 ? 2 - q : q)) }, n, W, H), drift = glow.points.map((p, i) => p ? Math.hypot(p.x - at(i)[0], p.y - at(i)[1]) : null).filter(v => v !== null).sort((a, b) => a - b); assert(drift.length >= n - 6 && drift[drift.length >> 1] < 1.2, `In changing light it is off by ${drift[drift.length >> 1]}, seen in ${drift.length}`)
  // A finger holds a small ball from above, then lifts off, and the ball rolls away and comes to rest. The film has twice as many pixels.
  const roll = i => i < 18 ? 40 : Math.min(260, 40 + .11 * (i - 18) ** 2), draw = (i, k) => { const w = W * k, h = H * k, f = new Uint8ClampedArray(w * h * 4), bx = (roll(i) + .5) * k - .5, by = 150.5 * k - .5, up = i < 18 ? 0 : 9 * (i - 17) ** 1.5; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const g = 160 + 12 * Math.sin(x / k * .7 + y / k * .31) + shake(2), on = Math.min(1, Math.max(0, 6.5 * k + .5 - Math.hypot(x - bx, y - by))), tip = Math.min(1, Math.max(0, 5 * k + .5 - Math.hypot(x - bx, Math.max(0, y - (by - 8 * k - up * k))))); let c = [g * (1 - on) + 40 * on, g * (1 - on) + 70 * on, g * (1 - on) + 190 * on]; c = c.map((v, j) => v * (1 - tip) + [215, 160, 130][j] * tip); f.set([...c, 255], 4 * (y * w + x)) } return f }
  const let_go = await watch(i => draw(i, 1), 90, W, H, { sharp: { k: 2, frame: i => draw(i, 2) } }), rest = let_go.points.map((p, i) => p && Math.hypot(p.x - roll(i), p.y - 150)); assert(rest.slice(0, 18).filter(v => v !== null && v < 1).length > 12, 'It knows where the ball is under the finger: ' + rest.slice(0, 18).map(v => v?.toFixed(1))); assert(rest.slice(20).filter(v => v !== null && v < .6).length > 60, 'And where it goes: ' + rest.slice(20).map(v => v?.toFixed(1))); near(let_go.size, 6.5, .5, 'How large it is')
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

if (want('arms')) {
  // Two arms that are known, drawn as a film. Only the last one is followed. The first and the joints have to be worked out.
  const { swingArms } = await import('./src/film-arms.js')
  const W = 320, H = 256, m = [18, 1.77, .075, .0065, .0008, .006, .0002, .0035, 0], N = 420, q = swingArms(m, [2, .02, -1.2, 0], Array.from({ length: N }, (_, i) => i)), O = [160, 125], L = 40, R = 19, frame = i => {
    const f = new Uint8ClampedArray(W * H * 4), [a, b] = q[i], e = [O[0] + L * Math.sin(a), O[1] + L * Math.cos(a)], bars = [[e[0] + R * Math.sin(b), e[1] + R * Math.cos(b), b, 14, 5, [225, 90, 40]], [O[0] + L / 2 * Math.sin(a), O[1] + L / 2 * Math.cos(a), a, L / 2 + 4, 4.5, [95, 70, 55]]]
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const k = 4 * (y * W + x); let c = [200 + (x * 7 + y * 3) % 11, 180, 130 + y / 8]; for (const [cx, cy, t, half, wide, ink] of bars) { const u = (x - cx) * Math.sin(t) + (y - cy) * Math.cos(t), v = (x - cx) * Math.cos(t) - (y - cy) * Math.sin(t), s = Math.max(0, Math.min(1, half - Math.abs(u) + .5)) * Math.max(0, Math.min(1, wide - Math.abs(v) + .5)); c = c.map((p, j) => p + s * (ink[j] - p)) } f.set([...c, 255], k) }
    return f
  }
  const [a, b] = q[120], got = await watch(async i => frame(i), N, W, H, { at: { i: 120, x: O[0] + L * Math.sin(a) + R * Math.sin(b), y: O[1] + L * Math.cos(a) + R * Math.cos(b) }, bar: true })
  assert(got.points.filter(p => p?.whole).length > .6 * N, 'the arm is followed'); const film = learnFilm(got.points, 30, [0, N - 1], { on: 'arms', slow: 4 }), { arms } = film, c = film.test, real = 9.81 * m[1] / m[3] / (120 * 120)
  assert(Math.abs(arms.L / real - 1) < .03, `first arm ${arms.L} instead of ${real}`); assert(Math.abs(film.v.view.x - O[0]) < 1 && Math.abs(film.v.view.y - O[1]) < 1, 'the first joint is found')
  assert(c.kept[25].until > .7 && c.kept[25].until > .6 * Math.min(c.left, c.expected), `right for ${c.kept[25].until} of ${c.left} s, expected ${c.expected}`)
  // Nothing changed is the same again. A longer last arm that starts the same goes elsewhere.
  const t = [.2, .5, 1], far = (a, b) => Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1]))), same = predictAll(film.v, film, t)[0]
  assert(far(same, predictAll(film.v, change(film.v, film, { heavy: 1, length: 1 }), t)[0]) < 1e-9); assert(far(same, predictAll(film.v, change(film.v, film, { length: 1.5 }), t)[0]) > .02)
  const scene = asScene(film.v, film); validate(scene, new Map()); assert.equal(scene.arms, undefined)
  // The scene in the editor starts out the same way, on real hinges.
  const w = new Runner(new Map()).run(scene, { own: true, times: [.05], bodies: [0], tracks: [] })[0][0], [p] = predictAll(film.v, film, [.05])[0], way = [p[0] - p[3], p[1] - p[4]].map(x => x / arms.r), mid = [p[3] + arms.r2 * way[0], p[4] + arms.r2 * way[1]]
  assert(Math.hypot(w[0] - mid[0], w[1] - mid[1]) < .01, 'the hinged scene starts out like the film'); console.log(`arms: ok (right for ${c.kept[25].until.toFixed(1)} of ${c.left.toFixed(1)} s)`)
}

if (want('ramp')) {
  // A ball on a bent ramp and a level table, by the book and not by the code that is tested: it speeds up by 5/7 of g along a slope and the
  // table slows it down by a fixed share of g. Three pieces, corners without loss.
  const { alongRail, letGoFor, placeOn } = await import('./src/film-track.js'), { intact, judgeTry, readTry, sayTry, writeDown } = await import('./src/film-try.js')
  const G = 9.81, px = 520, size = .04, fps = 60, hold = 15, parts = [[.12, 16], [.12, 6]], drag = .05, noise = (s => () => (s = s * 16807 % 2147483647) / 2147483647)(11), way = (up, turned = .015) => {
    // `up` the ramp from its foot. Places in metres along the track, with 0 at the foot, then in the picture, which leans a little.
    let s = -up, v = 0; const out = [], h = 1 / 6000, slope = s => s < -.12 ? 16 : s < 0 ? 6 : 0, put = s => { let x = 0, y = 0, left = s; if (s > 0) x = s; else for (const [long, deg] of [...parts].reverse()) { const l = Math.min(long, -left); x -= l * Math.cos(deg * Math.PI / 180); y += l * Math.sin(deg * Math.PI / 180); left += l; if (left > -1e-12) break } return [180 + px * (x * Math.cos(turned) + y * Math.sin(turned)), 300 - px * (y * Math.cos(turned) - x * Math.sin(turned))] }
    const see = () => { const [x, y] = put(s); out.push({ x: x + .25 * bellOf(noise), y: y + .25 * bellOf(noise), r: size * px / 2 }) }
    for (let i = 0; i < hold; i++) see(); for (let i = 0; i < 400 && (i < 2 || v > 0); i++) { see(); for (let k = 0; k < 100; k++) { const d = slope(s), a = d ? G * Math.sin(d * Math.PI / 180) / 1.4 : -drag * G; v = Math.max(0, v + a * h); s += v * h } } for (let i = 0; i < 20; i++) see(); return { points: out, stop: s, put }
  }, bellOf = n => Math.sqrt(-2 * Math.log(1 - n())) * Math.cos(2 * Math.PI * n())
  const a = way(.2), got = learnFilm(a.points, fps, [0, a.points.length - 1], { size, slow: 1 }), { v, track } = got; assert.equal(v.kind, 'track'); assert.match(got.says.join(' '), /It is let go (19|20|21)(\.\d)? cm up the ramp/); assert(got.test && !got.test.failed && got.test.mean < .02, 'It would have known after half of the film: ' + JSON.stringify(got.test?.failed ?? got.test?.mean))
  for (const up of [.08, .13, .17, .23]) {
    const b = way(up), goal = b.put(b.stop), r = reach(v, got, fromPicture(v, goal)), [x, y] = placeOn(track.rail, r.answer.s), [X, Y] = b.put(-up); assert(r.works, 'There is a way'); near(Math.hypot(x - X, y - Y) / px, 0, .008, `Where to let it go for ${b.stop.toFixed(2)} m`); assert(r.spread > .001 && r.spread < .1); assert.match(sayReach(v, r), /Let it go [\d.]+ cm up the ramp/)
  }
  assert(!reach(v, got, fromPicture(v, a.put(-.1))).works, 'A place on the ramp is refused'); assert.match(sayReach(v, reach(v, got, fromPicture(v, a.put(-.1)))), /on the ramp/)
  // A promise that is written down, and a try in which the hand was 1 cm too high.
  const b = way(.15), r = reach(v, got, fromPicture(v, b.put(b.stop))), kept = await writeDown({ track, answer: r.answer, goal: r.goal, W: 640, H: 400 }); assert(await intact(JSON.parse(JSON.stringify(kept)))); assert(!await intact({ ...kept, goal: kept.goal + 1 }), 'A changed promise shows')
  const good = judgeTry(kept, b.points); near(good.asked, 0, .006, 'It stopped on the mark'); assert(good.held && good.still); assert.match(sayTry(good), /It held/); const off = judgeTry(kept, way(.16).points); near(off.hand, .01, .003, 'The hand was too high'); assert(Math.abs(off.given) < .6 * Math.abs(off.asked), 'From where it was let go, the prediction is better')
  assert.equal(readTry({ rail: track.rail, size, px }, b.points.slice(0, 5)), null); const short = judgeTry(kept, b.points.slice(0, 60)); assert(!short.still); assert.match(sayTry(short), /had not stopped/)
  // Let go exactly at a corner, it must not gain speed out of nothing.
  const { getsTo, rollAlong } = await import('./src/film-track.js'), flat = { ...track.rail, lean: track.rail.lean.map((d, i) => i >= track.rail.first ? -.0032 : d) }, dull = { ...track.m, table: 1e-4, level: .0031 }, foot = track.rail.at[track.rail.first]
  for (let k = -3; k <= 3; k++) assert(Math.max(...rollAlong(flat, dull, foot + k * 1e-3 * (k % 2 ? 1 : 0), 0, Array.from({ length: 60 }, (_, i) => 10 * i + 10)).map(q => Math.abs(q[1]))) < .2, 'From rest at the foot it stays about where it is'); assert(getsTo(track.rail, track.m, foot) < foot + 2)
  // What if, and the scene for the editor.
  const higher = predict(v, change(v, got, { higher: .03 })).at(-1), rough = predict(v, change(v, got, { table: 2 })).at(-1), same = predict(v, got).at(-1); assert(higher[0] > same[0] + .02 && rough[0] < same[0] - .05); const scene = asScene(v, got); validate(scene, none)
  assert.notEqual(kindOf([Array.from({ length: 40 }, (_, i) => ({ x: 20 + 9 * i, y: 90 + 4 * i + .11 * i * i, r: 9 }))], [0, 39]), 'track', 'A throw is not a ramp')
  // The table ends 25 cm from the ramp and the ball falls 60 cm. The fall itself is the ruler, so the size need not be known.
  const { offRail, trackEnds } = await import('./src/film-track.js'), roll = (up, turn = .4, bounce = false) => {
    let s = -up, v = 0, fall = null; const out = [], h = 1 / 6000, put = () => fall ? [fall[0], fall[1]] : s < 0 ? [s * Math.cos(.21), -s * Math.sin(.21)] : [s, 0], see = () => { const [x, y] = put(); out.push({ x: 120 + 400 * x + .25 * bellOf(noise), y: 90 - 400 * y + .25 * bellOf(noise), r: 8 }) }
    for (let i = 0; i < hold; i++) see(); let at = null; for (let i = 0; i < 300; i++) { see(); for (let k = 0; k < 100; k++) { if (fall) { fall[0] += fall[2] * h; fall[1] -= fall[3] * h + G * h * h / 2; fall[3] += G * h; at ??= fall[1] < -.5 ? fall[0] : null; if (fall[1] < -.6) { if (!bounce) return { points: out, at }; fall[1] = -.6; fall[3] *= -.5; bounce--; } } else { v = Math.max(0, v + (s < 0 ? G * Math.sin(.21) / (1 + turn) : -.03 * G) * h); s += v * h; if (s > .25) fall = [s, 0, v, 0] } } } return { points: out, at }
  }
  const e = roll(.2), end = trackEnds(e.points, [0, e.points.length - 1]); near((end.edge[0] - 120) / 400, .25, .006, 'Where the table ends'); const fell = learnFilm(e.points, fps, [0, e.points.length - 1], { size: null, slow: 1 }); assert.equal(fell.v.kind, 'track'); near(fell.v.px, 400, 8, 'Falling is the ruler'); near(fell.v.size, .04, .001, 'So it tells how big the ball is'); assert(fell.test && !fell.test.failed && fell.test.mean < .03, 'It knew the fall beforehand: ' + JSON.stringify(fell.test?.failed ?? fell.test?.mean)); assert.match(fell.says.join(' '), /rolls off the table 2[45] cm from the foot.*After falling/)
  const hop = roll(.2, .4, 2), low = trackEnds(hop.points, [0, hop.points.length - 1]); assert(Math.abs(low.last - end.last) < 3, 'What comes after it hits the floor does not count')
  for (const up of [.14, .17, .24]) { const b = roll(up), spot = fromPicture(fell.v, [120 + 400 * b.at, 90 + 400 * .5]), r = reach(fell.v, fell, spot); assert(r.works); near(r.answer.up, up, .008, 'Where to let it go to hit a cup'); assert(r.spread < .04); assert.match(sayReach(fell.v, r), /should pass within [\d.]+ cm of the mark/); if (up === .17) { const kept = await writeDown({ track: fell.track, answer: r.answer, goal: r.goal, down: r.down, W: 640, H: 400 }); assert(await intact(JSON.parse(JSON.stringify(kept)))); const j = judgeTry(kept, b.points); near(j.asked, 0, .012, 'Into the cup'); assert.match(sayTry(j), /came down/); const gone = judgeTry(kept, b.points.slice(0, -4)); near(gone.asked, 0, .02, 'It vanished in the cup a little earlier') } }
  assert(!reach(fell.v, fell, fromPicture(fell.v, [150, 290])).works, 'A cup under the table'); assert.match(sayReach(fell.v, reach(fell.v, fell, fromPicture(fell.v, [150, 290]))), /under the table/); validate(asScene(fell.v, fell), none)
  // The phone was moved a little between the films.
  const { lineUp } = await import('./src/line-up.js'), W = 320, H = 200, wave = (x, y) => 120 + 40 * Math.sin(x / 17 + y / 31) + 30 * Math.sin(x / 7 - y / 11) + (x > 90 && x < 150 && y > 40 && y < 90 ? 60 : 0) + (y > 140 ? -50 : 0), T = [1.004, .008, 5.3, -3.1], k = T[0] ** 2 + T[1] ** 2, shot = moved => { const f = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const u = moved ? (T[0] * (x - T[2]) + T[1] * (y - T[3])) / k : x, w = moved ? (T[0] * (y - T[3]) - T[1] * (x - T[2])) / k : y, i = 4 * (y * W + x), c = Math.hypot(x - (moved ? 200 : 60), y - 130) < 12 ? 20 : wave(u, w) + 4 * bellOf(noise); f.set([c, c, c, 255], i) } return f }
  const line = lineUp(shot(false), shot(true), W, H); for (const [x, y] of [[10, 10], [310, 190], [160, 100]]) { const p = line.to([x, y]); near(Math.hypot(p[0] - (T[0] * x - T[1] * y + T[2]), p[1] - (T[1] * x + T[0] * y + T[3])), 0, .4, 'The camera moved'); const q = line.back({ x: p[0], y: p[1], r: 5 }); near(Math.hypot(q.x - x, q.y - y), 0, 1e-6, 'And back') }
  const other = new Uint8ClampedArray(W * H * 4).map((_, i) => i % 4 === 3 ? 255 : 255 * noise()); assert.equal(lineUp(shot(false), other, W, H), null, 'Another place is not lined up')
  // Something that stops and stays is not part of the empty scene.
  const { emptyScene } = await import('./src/track.js'), rest = Array.from({ length: 21 }, (_, i) => { const f = shot(false), x = Math.min(250, 40 + 40 * i); for (let q = -9; q <= 9; q++) for (let p = -9; p <= 9; p++) if (p * p + q * q < 81) f.set([230, 60, 30, 255], 4 * ((100 + q) * W + x + p)); return f }), clean = emptyScene(rest, W, H); assert(clean[4 * (100 * W + 250)] < 215 && Math.abs(clean[4 * (100 * W + 250)] - wave(250, 100)) < 14, 'What lies behind a ball that stopped')
  console.log('ramp: ok')
}

if (want('course')) {
  // A ball that falls from plank to plank. The film and what happens after a change both come from MuJoCo.
  const { changeCourse, nameOf, plankAt, runCourse, sayStory, sureFor, topOf } = await import('./src/film-course.js'), { run, surface } = await import('./src/course-run.js'), { default: ex } = await import('./benchmark/course/example.json', { with: { type: 'json' } }), points = ex.points.map(p => p && { x: p[0], y: p[1], r: p[2] }), all = [points.findIndex(Boolean), points.findLastIndex(Boolean)]
  assert.equal(kindOf([points], all), 'course'); const [W, H] = [640, 400], floor = Math.max(...points.filter(Boolean).map(p => p.y)) - 20, empty = new Uint8ClampedArray(W * H * 4)
  // The picture without the ball: a pale wall, a dark table seen from a little above, and the planks.
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const on = ex.planks.some(([a, b]) => { const u = (x - a[0]) / (b[0] - a[0]), top = a[1] + u * (b[1] - a[1]); return u >= 0 && u <= 1 && y >= top && y < top + 5 }); empty.set(on ? [120, 70, 40, 255] : y > floor ? [60, 50, 45, 255] : [205, 205, 200, 255], 4 * (y * W + x)) }
  const got = learnFilm(points, ex.fps, all, { size: ex.size, slow: 1, scene: { empty, W, H } }), { v, course } = got; assert.equal(v.kind, 'course'); assert.match(got.says.join(' '), /3 things.*hollow ball/s); assert(got.off < .002)
  const tops = changeCourse(got).course.world.surfaces.map(s => topOf(course, s)), near = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]), names = tops.map((_, k) => nameOf(course, k)); assert.deepEqual([...names].sort(), ['the first plank', 'the second plank', 'the table'])
  for (const q of ex.questions) {
    let changes = {}; const real = q.path.slice(0, q.path.findIndex(p => p[1] < 4 || p[1] > 636) >>> 0)
    if (q.kind === 'moved') { const k = names.indexOf(['the first plank', 'the second plank'][q.plank]), [a, b] = tops[k], [i, j] = near(a, q.old[0]) < near(a, q.old[1]) ? [0, 1] : [1, 0]; changes = { moved: { [k]: { a: a.map((x, n) => x + q.new[i][n] - q.old[i][n]), b: b.map((x, n) => x + q.new[j][n] - q.old[j][n]) } } } }
    else { const s = changeCourse(got).course.world.surfaces[course.model.start.on]; changes = { at: (real[0][1] - .5 - s.a[0]) * s.t[0] + (real[0][2] - .5 - s.a[1]) * s.t[1] } }
    const now = changeCourse(got, changes), [path] = runCourse(now, real.map(p => p[0])), off = path.map(([x, y], i) => near([course.view.x + x * v.px + .5, course.view.y + (course.view.high - y) * v.px + .5], real[i].slice(1)) / ex.scale), until = sureFor(got, changes), mean = off.reduce((a, b) => a + b) / off.length; assert(mean < (q.kind === 'moved' ? .012 : .005) && until > .8, `${q.kind}: ${mean}, sure for ${until} s`); assert.match(sayStory(got, now, [640, 400]), /^It would go over the first plank, the second plank and then the table\./)
  }
  // A click on a plank finds its ends. A click on the wall finds nothing.
  const p = plankAt(empty, W, H, course.r, ex.planks[1].reduce((s, q) => [s[0] + q[0] / 2, s[1] + q[1] / 2 + 1], [0, 0])), ends = [...ex.planks[1]].sort((a, b) => a[0] - b[0]); assert(near(p.a, ends[0]) < 5 && near(p.b, ends[1]) < 5, JSON.stringify([p, ends])); assert.equal(plankAt(empty, W, H, course.r, [30, 40], 250), null); assert(plankAt(empty, W, H, course.r, [200, floor + 30], 250).table, 'And the table is a table')
  // The end of a plank is there too, and two things in one line meet without a step.
  const plank = surface([100, 100], [200, 100], [0, -1], { drag: .02, e: .5, tip: [true, true], next: null, prev: null }), drop = x => run({ surfaces: [plank], g: [0, .4], r: 10, turn: .4 }, { p: [x, 0], v: [0, 0] }, [40]).events[0]; assert(drop(150) && !drop(150).tip && drop(206).tip && drop(206).p[1] > 100 && !drop(212))
  assert.notEqual(kindOf([Array.from({ length: 60 }, (_, i) => ({ x: 40 + 6 * i, y: 200 + 1.2 * i + .3 * Math.sin(i), r: 20 }))], [0, 59]), 'course', 'Something that rolls straight on is no course')
  console.log('course: ok')
}

if (want('blind')) {
  // What happens later must not change what was said before. The same first part with quite different ends: another motion, other
  // sizes, nothing at all, or a film that stops there. Kind, scale, clock, numbers and places have to be the same to the last digit.
  const { foresee, judge } = await import('./src/film-test.js'), same = (tracks, fps, cut, until, o) => {
    const ends = { changed: tracks.map(t => t.map((p, i) => p && i > cut ? { ...p, x: p.x * .7 + 30, y: 400 - p.y, r: p.r * 1.6 } : p)), blank: tracks.map(t => t.map((p, i) => i > cut ? null : p)), whole: tracks }
    const said = Object.values(ends).map(all => { const f = foresee(all.map(t => t.slice(0, cut + 1)), fps, { cut, until, ...o }); return JSON.stringify([f.on, f.v.px, f.v.rate, f.v.times, f.got.cause ?? null, f.paths, f.sure]) }); assert(said.every(s => s === said[0])); return JSON.parse(said[0])
  }
  const roll = Array.from({ length: 100 }, (_, i) => ({ x: 40 + 10 * i - (i > 49 ? 5 * (i - 49) : 0), y: 200, r: 12 })); same([roll], 60, 49, 99, { size: .1, slow: 1, on: 'surface' })
  const up = Array.from({ length: 201 }, (_, i) => ({ x: 200, y: 200 + 30 * Math.cos(i / 9), r: 10 })); same([up], 60, 100, 200, { size: .033, slow: 1, shape: 'Box', on: 'spring' }); assert.equal(judge([up.slice(0, 101)]), 'spring')
  // Given more than the first part, it refuses.
  assert.throws(() => foresee([roll], 60, { cut: 49, until: 99, on: 'surface' }), /more than the first part/)
  // From the pictures on: the tracker, too, may only see the first part. Asking for a later picture is an error here.
  const W = 200, H = 160, cut = 40, ball = (i, late) => { const f = new Uint8ClampedArray(W * H * 4), x = 20 + 2.2 * i, y = late && i > cut ? 30 : 130 - 4.2 * i + .062 * i * i; for (let q = 0; q < H; q++) for (let p = 0; p < W; p++) { const d = Math.max(0, Math.min(1, 7.5 - Math.hypot(p - x, q - y))), k = 4 * (q * W + p); f.set([[205, 60], [200, 90], [190, 200]].map(([a, b]) => a + (b - a) * d + (p * 7 + q * 13) % 5).concat(255), k) } return f }
  const see = async late => { const got = await watch(async i => { assert(i <= cut, 'The tracker asked for a picture of the second part'); return ball(i, late) }, cut + 1, W, H, { at: { i: 20, x: 64, y: 71 } }); return same([got.points], 60, cut, 70, { slow: 1, on: 'air' }) }
  assert.deepEqual(await see(false), await see(true)); console.log('blind: ok')
}

const playback = want('panel') || want('playback')
const planning = want('panel') || want('planning')
if (playback || planning) {
  const browser = await openBrowser()
  try {
    const page = await browser.newPage({ viewport: { width: 1360, height: 840 } }), bad = []
    page.on('pageerror', e => bad.push(e.message)); page.on('console', m => { if (m.type() === 'error') bad.push(m.text()) }); page.on('request', r => { if (/^https?:/.test(r.url())) bad.push('Went online: ' + r.url()) })
    const app = new URL('./dist/Afterimage.html', import.meta.url).href
    if (playback) {
      console.log('panel: can and invalid file')
      await page.goto(app + '#editor')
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
      console.log('panel: collision')
      // Two things at once: they are both followed, compared, and one can be made heavier.
      await page.goto('about:blank'); await page.goto(app + '#film'); await page.click('[data-sample=two]'); await page.waitForSelector('.fmThing:not([hidden])', { timeout: 120000 }); assert.equal(await page.inputValue('.fmOn'), 'meet'); assert.match(await page.textContent('.fmAlso'), /only one/)
      await page.click('.fmGo'); await page.waitForSelector('.fmFound:not([hidden])', { timeout: 60000 }); assert.match(await page.textContent('.fmSays'), /Ball 1 is [\d.]+ times as heavy as Ball 2/)
      await page.click('.fmRun'); await page.$eval('.fmTime input', e => { e.value = 200; e.dispatchEvent(new Event('input', { bubbles: true })) }); await page.waitForTimeout(400); const before = await blue(); await page.$eval('.fmKnobs [data-key=heavy]', e => { e.value = .1; e.dispatchEvent(new Event('input', { bubbles: true })) }); await page.waitForTimeout(300); assert(await blue() > before + 200, 'Both are drawn again')
      // Asked to stop somewhere, it finds the speed and sets the slider.
      await page.click('.fmAim'); const box = await page.$eval('.fmStage canvas', c => { const b = c.getBoundingClientRect(), k = Math.min(b.width / 640, b.height / 512); return { x: b.left + (b.width - 640 * k) / 2, y: b.top + (b.height - 512 * k) / 2, k } }); await page.mouse.click(box.x + 430 * box.k, box.y + 226 * box.k)
      await page.waitForFunction(() => /Ball 2 stops there/.test(document.querySelector('.fmThen').textContent), null, { timeout: 60000 }); assert(Number(await page.inputValue('.fmKnobs [data-key=speed]')) < .8)
      console.log('panel: double pendulum')
      // A real double pendulum, from its last arm alone.
      await page.goto('about:blank'); await page.goto(app + '#film'); await page.click('[data-sample=arms]'); await page.waitForSelector('.fmThing:not([hidden])', { timeout: 120000 }); assert.equal(await page.inputValue('.fmOn'), 'arms'); assert.equal(await page.getAttribute('.fmTime input', 'max'), '491', 'It counts the pictures of a film right'); assert.equal(await page.textContent('.fmWide'), 'Its length (cm)')
      await page.click('.fmGo'); await page.waitForSelector('.fmFound:not([hidden])', { timeout: 120000 }); assert.match(await page.textContent('.fmSays'), /hidden first arm is 1[789] cm long/); assert(Number((await page.textContent('.fmScore')).match(/stayed with the film for ([\d.]+) s/)?.[1] ?? 9) > 1)
      await page.click('.fmRun'); await page.$eval('.fmTime input', e => { e.value = 80; e.dispatchEvent(new Event('input', { bubbles: true })) }); await page.waitForTimeout(400); const still = await blue(); await page.$eval('.fmKnobs [data-key=length]', e => { e.value = 1.5; e.dispatchEvent(new Event('input', { bubbles: true })) }); await page.waitForTimeout(300); assert(await blue() > still + 200, 'The longer arm is drawn'); await page.screenshot({ path: out('film-arms.png') })
    }
    if (planning) {
      console.log('panel: ramp and prediction download')
      // The whole loop: learn from a ball on a ramp, mark a spot, keep the prediction, then open a film of a try.
      await page.goto('about:blank'); await page.goto(app + '#film'); await page.click('[data-sample=ramp]'); await page.waitForSelector('.fmThing:not([hidden])', { timeout: 180000 }); assert.equal(await page.inputValue('.fmOn'), 'track')
      await page.click('.fmGo'); await page.waitForSelector('.fmFound:not([hidden])', { timeout: 60000 }); assert.match(await page.textContent('.fmSays'), /cm up the ramp.*It stops [45]\d(\.\d)? cm from the foot/s); assert(await page.isHidden('.fmTry')); await page.click('.fmRun')
      await page.$eval('.fmKnobs [data-key=table]', e => { e.value = 2; e.dispatchEvent(new Event('input', { bubbles: true })) }); assert.match(await page.textContent('.fmThen'), /it stops [23]\d cm from the foot of the ramp instead of [45]\d cm/)
      await page.click('.fmAim'); { const b = await page.$eval('.fmStage canvas', c => { const b = c.getBoundingClientRect(), k = Math.min(b.width / 640, b.height / 400); return { x: b.left + (b.width - 640 * k) / 2, y: b.top + (b.height - 400 * k) / 2, k } }); await page.mouse.click(b.x + 420 * b.k, b.y + 262 * b.k) }
      await page.waitForFunction(() => /Let it go [\d.]+ cm up the ramp.*lower than in this film. It should stop within/.test(document.querySelector('.fmThen').textContent), null, { timeout: 60000 }); await page.screenshot({ path: out('film-ramp.png') })
      const [kept] = await Promise.all([page.waitForEvent('download'), page.click('.fmKeep')]), promise = out('prediction.json'); await kept.saveAs(promise); assert.match(await page.textContent('.fmStatus'), /Kept/)
      console.log('panel: planks')
      // A ball on planks: take the second one away from under it, put it back, and add one that catches it.
      await page.goto('about:blank'); await page.goto(app + '#film'); await page.click('[data-sample=planks]'); await page.waitForSelector('.fmThing:not([hidden])', { timeout: 180000 }); assert.equal(await page.inputValue('.fmOn'), 'course')
      await page.click('.fmGo'); await page.waitForSelector('.fmFound:not([hidden])', { timeout: 90000 }); assert.match(await page.textContent('.fmSays'), /touches 4 things.*solid ball.*comes to rest/s); if (await page.textContent('.fmRun') !== 'Play') await page.click('.fmRun')
      { const b = await page.$eval('.fmStage canvas', c => { const b = c.getBoundingClientRect(), k = Math.min(b.width / 640, b.height / 400); return { x: b.left + (b.width - 640 * k) / 2, y: b.top + (b.height - 400 * k) / 2, k } }), go = (x, y) => page.mouse.move(b.x + x * b.k, b.y + y * b.k), drag = async (x, y, X, Y) => { await go(x, y); await page.mouse.down(); for (let i = 1; i < 6; i++) await go(x + (X - x) * i / 5, y + (Y - y) * i / 5); await page.mouse.up() }
        await drag(330, 184, 480, 190); assert.match(await page.textContent('.fmThen'), /over the first plank.*It would miss the second plank/); await page.screenshot({ path: out('film-planks.png') })
        await page.click('.fmUndo'); assert.equal(await page.textContent('.fmThen'), ''); assert(await page.isHidden('.fmUndo'))
        await page.click('.fmPlank'); await page.mouse.click(b.x + 330 * b.k, b.y + 60 * b.k); await page.click('.fmPlank'); await page.mouse.click(b.x + 290 * b.k, b.y + 150 * b.k); assert.match(await page.textContent('.fmThen'), /the first plank, new plank 2/); await page.click('.fmUndo')
        await page.$eval('.fmKnobs [data-key=higher]', e => { e.value = -12; e.dispatchEvent(new Event('input', { bubbles: true })) }); assert.match(await page.textContent('.fmThen'), /It would come to rest/) }
      console.log('panel: prediction replay')
      // Here the try is the same film: the ball is let go too high, and rolls past the mark.
      await page.goto('about:blank'); await page.goto(app + '#film'); await page.setInputFiles('#film input[type=file]', promise); await page.waitForFunction(() => /prediction from/.test(document.querySelector('.fmStatus').textContent))
      await page.setInputFiles('#film input[type=file]', fileURLToPath(new URL('./samples/ramp.webm', import.meta.url))); await page.waitForSelector('.fmJudge:not([hidden])', { timeout: 180000 }); assert.match(await page.textContent('.fmVerdict'), /let go [\d.]+ cm higher than asked, and stopped [\d.]+ cm past the mark.*did not hold/); await page.screenshot({ path: out('film-try.png') })
      await page.setInputFiles('#film input[type=file]', { name: 'x.json', mimeType: 'application/json', buffer: Buffer.from(readFileSync(promise, 'utf8').replace(/"goal": \d/, '"goal": 9')) }); await page.waitForFunction(() => /was changed after it was made/.test(document.querySelector('.fmStatus').textContent))
      await page.click('.fmClose')
    }
    assert.deepEqual(bad, [])
    console.log('panel: ok')
  } finally {
    await browser.close()
  }
}
