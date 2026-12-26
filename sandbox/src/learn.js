// Watch what really happened, find out why the prediction was wrong, and put the cause into the world.
//
// A recording is where some things were at some times after a known launch. A cause is a sentence made of one or
// more parts, such as "a steady wind" or "a magnet over there", with a few numbers each. Every cause is tried by
// running the same physics the app uses. Nothing here is trained.
import R from '@dimforge/rapier3d-compat'
import { Euler, Quaternion } from 'three'
import { Simulation } from './runtime.js'
import { bindMotion, emptySystems, motionRules } from './systems.js'
import { collidersOf } from './physics.js'

const rad = Math.PI / 180, clamp = (v, a, b) => v < a ? a : v > b ? b : v, len = v => Math.hypot(...v)
const add = (a, b, k = 1) => a.map((v, i) => v + k * b[i]), sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a.reduce((n, v, i) => n + v * b[i], 0)
const mean = a => a.reduce((n, v) => n + v, 0) / Math.max(1, a.length)
export const HUGE = 4000

// ---------- running a world as the recording was made ----------

const props = o => [o.size[0], o.mass, o.friction, o.bounce, o.drag ?? 0, o.spread ?? 1, ...o.pos, ...(o.spin ?? [0, 0, 0])]
const sameProps = (a, b) => a.length === b.length && a.every((o, i) => { const p = props(o), q = props(b[i]); return p.every((v, k) => v === q[k]) })

// Holds one built copy of the scene. Forces can change without building it again.
export class Runner {
  constructor(assets = new Map()) { this.assets = assets; this.built = []; this.runs = 0 }
  build(world) {
    const old = this.built.find(b => b.gravity === world.gravity && sameProps(b.items, world.items))
    if (old) return old
    const views = new Map(world.items.map(o => [o.id, { quaternion: new Quaternion().setFromEuler(new Euler(...o.rot.map(v => v * rad), 'XYZ')) }]))
    const sim = new Simulation({ ...world, systems: { ...emptySystems(), joints: (world.systems?.joints ?? []) } }, this.assets, views)
    try {
      const b = { gravity: world.gravity, items: world.items.map(o => ({ size: o.size, mass: o.mass, friction: o.friction, bounce: o.bounce, drag: o.drag, spin: o.spin, spread: o.spread, pos: o.pos })), bytes: sim.world.takeSnapshot(), handles: world.items.map(o => sim.bodies.get(o.id).handle) }
      this.built.unshift(b); this.built.length = Math.min(this.built.length, 3)
      return b
    } finally { sim.free() }
  }
  // Where each watched thing is at each time, and optionally what the thrown one touched.
  run(world, clip, until = Infinity, contacts = null) {
    this.runs++
    const { bytes, handles } = this.build(world), w = R.World.restoreSnapshot(bytes)
    try {
      const bodies = handles.map(h => w.getRigidBody(h)), motion = bindMotion(motionRules(world), bodies), dt = w.timestep
      if (clip.launch) leave(bodies[clip.launch.body], clip, world, world.items[clip.launch.body])
      // A film of several things: each leaves as the world says.
      if (clip.own) world.items.forEach((o, i) => { if (o.dynamic) { bodies[i].setLinvel({ x: o.vel[0], y: o.vel[1], z: o.vel[2] }, true); if (o.spin) bodies[i].setAngvel({ x: o.spin[0], y: o.spin[1], z: o.spin[2] }, true) } })
      const out = clip.bodies.map(() => []), last = clip.bodies.map(i => at(bodies[i])); let step = 0
      for (const t of clip.times) {
        if (t > until) break
        const whole = Math.floor(t / dt + 1e-6)
        while (step < whole) { motion?.(dt, step * dt); w.step(); step++; if (contacts) touch(w, bodies, clip.bodies[0], contacts, step * dt) }
        const part = t / dt - whole
        clip.bodies.forEach((i, k) => {
          const p = at(bodies[i]), v = bodies[i].linvel()
          out[k].push(part > 1e-4 ? [p[0] + v.x * part * dt, p[1] + v.y * part * dt, p[2] + v.z * part * dt] : p)
        })
      }
      return out
    } finally { w.free() }
  }
}
// A film does not say exactly how fast something left, so the first speed can be part of what is worked out.
function leave(b, clip, world, item) {
  const v = clip.launch.vel.map((x, k) => x + (world.start?.[k] ?? 0)); b.setLinvel({ x: v[0], y: v[1], z: v[2] }, true)
  // Already rolling along when the film starts.
  if (clip.rolls) b.setAngvel({ x: v[2] / (item.size[0] / 2), y: 0, z: -v[0] / (item.size[0] / 2) * Math.hypot(v[0], v[1]) / Math.max(1e-6, Math.abs(v[0])) }, true)
}
const at = b => { const p = b.translation(); return [p.x, p.y, p.z] }
function touch(w, bodies, me, list, t) {
  const now = []
  bodies.forEach((b, i) => { if (i !== me) for (const c of collidersOf(bodies[me])) for (const d of collidersOf(b)) w.contactPair(c, d, m => { if (m.numContacts()) now.push(i) }) })
  if (now.length) list.push([t, [...new Set(now)]])
}

// ---------- recordings ----------

// { format: 'afterimage-recording', version: 1, launch: { body, vel }, times: [s], tracks: { body: [[x, y, z] or null] }, noise? }
// A body is named by its id or by a name that only one thing has.
export function readRecording(r, world) {
  if (r?.format !== 'afterimage-recording' || r.version !== 1) throw Error('This is not a recording Afterimage can read.')
  const find = key => {
    const same = world.items.map((o, i) => [o, i]).filter(([o]) => o.id === key || o.name === key)
    if (same.length !== 1) throw Error(same.length ? 'More than one thing is called “' + key + '”. Use its id.' : 'The recording follows “' + key + '”, which is not in this scene.')
    return same[0][1]
  }
  const times = r.times
  if (!Array.isArray(times) || times.length < 6 || times.length > 3000 || times.some((t, i) => !Number.isFinite(t) || t < 0 || i && t <= times[i - 1]) || times.at(-1) > 30) throw Error('A recording needs 6 to 3,000 rising times, at most 30 seconds.')
  const names = Object.keys(r.tracks ?? {})
  if (!names.length || names.length > 64) throw Error('A recording needs between 1 and 64 tracks.')
  const bodies = names.map(find)
  const tracks = names.map(n => {
    const a = r.tracks[n]
    if (!Array.isArray(a) || a.length !== times.length || a.some(p => p !== null && !(Array.isArray(p) && p.length === 3 && p.every(v => Number.isFinite(v) && Math.abs(v) < 1e5)))) throw Error('The track of “' + n + '” does not match its times.')
    return a
  })
  let launch = null
  if (r.launch) {
    if (!Array.isArray(r.launch.vel) || r.launch.vel.length !== 3 || !r.launch.vel.every(Number.isFinite)) throw Error('The launch needs three speeds.')
    launch = { body: find(r.launch.body), vel: r.launch.vel }
    if (!world.items[launch.body].dynamic) throw Error('The launched thing cannot move in this scene.')
  }
  // The thrown thing first: most of the evidence is in its path.
  const order = bodies.map((b, k) => k).sort((a, b) => (bodies[b] === launch?.body) - (bodies[a] === launch?.body))
  const clip = { launch, times: [...times], bodies: order.map(k => bodies[k]), tracks: order.map(k => tracks[k]), noise: r.noise }
  clip.noise = Number.isFinite(r.noise) && r.noise > 0 ? r.noise : roughness(clip)
  return clip
}
// How much the points shake: what is left after a smooth curve through each point's neighbours.
export function roughness(clip) {
  const d = []
  for (const tr of clip.tracks) for (let i = 2; i < tr.length - 2; i++) {
    const p = [-2, -1, 0, 1, 2].map(k => tr[i + k])
    if (p.some(v => !v)) continue
    for (let k = 0; k < 3; k++) d.push(Math.abs(p[0][k] - 4 * p[1][k] + 6 * p[2][k] - 4 * p[3][k] + p[4][k]) / Math.sqrt(70))
  }
  d.sort((a, b) => a - b)
  return Math.max(2e-4, d.length ? d[d.length >> 1] / .6745 : .002)
}

// ---------- what a cause can be ----------

const system = (w, list, rule) => { w.systems[list] = [...(w.systems[list] ?? []), rule] }
const item = (w, i, change) => { w.items[i] = { ...w.items[i], ...change } }
const say = (v, n = 1) => Number(v.toFixed(n)).toString()
const compass = ([x, , z]) => { const a = Math.abs(x) > 2.4 * Math.abs(z) ? '' : z > 0 ? 'front' : 'back', b = Math.abs(z) > 2.4 * Math.abs(x) ? '' : x > 0 ? 'right' : 'left'; return [a, b].filter(Boolean).join(' ') || 'side' }
const place = p => '(' + p.map(v => say(v, 2)).join(', ') + ')'

// Each kind has: names of its numbers, their usual step, their limits, how it changes a world and how it is said.
// `on` is the thing it concerns, when there is one.
export const KINDS = {
  wind: {
    title: 'A steady wind', unit: ['a', 'a'], step: [.5, .5], lo: [-30, -30], hi: [30, 30],
    put: (w, [x, z], on, id) => system(w, 'fields', { id, type: 'acceleration', enabled: true, center: [0, 0, 0], size: [HUGE, HUGE, HUGE], acceleration: [x, 0, z] }),
    words: ([x, z]) => `A steady push of ${say(Math.hypot(x, z))} m/s² towards the ${compass([x, 0, z])}, everywhere.`,
  },
  gravity: {
    title: 'Different gravity', unit: ['a'], step: [.6], lo: [-9.5], hi: [30],
    put: (w, [g], on, id) => system(w, 'fields', { id, type: 'acceleration', enabled: true, center: [0, 0, 0], size: [HUGE, HUGE, HUGE], acceleration: [0, -g, 0] }),
    words: ([g], on, w) => `Things fall at ${say(w.gravity + g)} m/s² here, not ${say(w.gravity, 2)}.`,
  },
  zone: {
    // Centre and size on the floor, then the push. The height is not limited: one path says nothing about it.
    // The physics moves in small steps, so an edge has to shift by more than one of them to make a difference.
    title: 'A push in one place', unit: ['m', 'm', 'm', 'm', 'a', 'a', 'a'], step: [.15, .15, .2, .2, .8, .8, .8], nudge: [.4, .4, .4, .4, .04, .04, .04], lo: [-HUGE, -HUGE, .005, .005, -60, -60, -60], hi: [HUGE, HUGE, 600, 600, 60, 60, 60],
    put: (w, [x, z, sx, sz, ax, ay, az], on, id) => system(w, 'fields', { id, type: 'acceleration', enabled: true, center: [x, 0, z], size: [sx, HUGE, sz], acceleration: [ax, ay, az] }),
    words: ([x, z, sx, sz, ax, ay, az]) => `A push of ${say(Math.hypot(ax, ay, az))} m/s²${Math.abs(ay) > Math.hypot(ax, az) ? (ay > 0 ? ' upwards' : ' downwards') : ' towards the ' + compass([ax, 0, az])} in one area near ${place([x, z])}, about ${say(sx)} by ${say(sz)} m.`,
  },
  magnet: {
    title: 'A hidden magnet', unit: ['m', 'm', 'm', 'N'], step: [.2, .15, .2, .8], lo: [-HUGE, -50, -HUGE, -500], hi: [HUGE, 50, HUGE, 500],
    put: (w, [x, y, z, s], on, id) => system(w, 'magnets', { id, name: 'Found magnet', center: [x, y, z], strength: s, range: 1000, falloff: 'inverse_square' }),
    words: ([x, y, z, s]) => `Something at ${place([x, y, z])} ${s > 0 ? 'pulls' : 'pushes away'} what moves, like a magnet with ${say(Math.abs(s), 2)} N at 1 m.`,
  },
  part_magnet: {
    title: 'A magnetic thing', on: 'other', unit: ['N'], step: [.8], lo: [-500], hi: [500],
    put: (w, [s], on, id) => system(w, 'magnets', { id, name: w.items[on].name + ' magnet', part: w.items[on].id, strength: s, range: 1000, falloff: 'inverse_square' }),
    words: ([s], on, w) => `${w.items[on].name} ${s > 0 ? 'pulls' : 'pushes away'} what moves, like a magnet with ${say(Math.abs(s), 2)} N at 1 m.`,
  },
  air: {
    title: 'Thick air', step: [2], lo: [0], hi: [20],
    put: (w, [d], on, id) => system(w, 'water', { id, name: 'Thick air', center: [0, 0, 0], size: [HUGE, HUGE, HUGE], density: 1.2, drag: d }),
    words: ([d]) => `The air slows things ${say(d)} times as much as usual.`,
  },
  start: {
    title: 'How it left', step: [.05, .05, .05], lo: [-5, -5, 0], hi: [5, 5, 0],
    put: (w, p) => { w.start = p }, words: () => '',
  },
  breeze: {
    // The one push along the ground that a film from the side can show.
    title: 'A steady push', unit: ['a'], step: [.5], lo: [-30], hi: [30],
    put: (w, [x], on, id) => KINDS.wind.put(w, [x, 0], on, id),
    words: ([x]) => `A steady push of ${say(Math.abs(x))} m/s² towards the ${x > 0 ? 'right' : 'left'}, everywhere.`,
  },
  rebound: {
    // Both sides of the knock, since a film cannot tell them apart.
    title: 'How well it bounces', step: [.06], lo: [0], hi: [1],
    put: (w, [b]) => w.items.forEach((o, i) => item(w, i, { bounce: b })),
    words: ([b]) => `It keeps ${say(100 * b, 0)}% of its speed at each bounce.`,
  },
  grip: {
    title: 'How well it grips', step: [.1], lo: [0], hi: [1],
    put: (w, [f]) => w.items.forEach((o, i) => item(w, i, { friction: f })),
    words: ([f]) => `The grip between it and the surface is ${say(f, 2)}.`,
  },
  spread: {
    // In the logarithm. Only shows when something rolls.
    title: 'How its weight is spread', on: 'thrown', step: [.3], lo: [-3.9], hi: [1.09],
    put: (w, [k], on) => item(w, on, { spread: Math.exp(k) }),
    words: ([k], on, w) => { const s = Math.exp(k), o = w.items[on], rim = o.kind === 'Ball' ? 1.67 : 2; return `${o.name} rolls like ${s < .5 ? 'something whose inside does not turn with it, such as a full can' : s < 1.25 ? 'something solid' : s <= 1.15 * rim ? 'something hollow, with its weight at the rim' : 'something hollow that also drags as it rolls'}.` },
  },
  swerve: {
    title: 'Things that curve', unit: ['r'], step: [.25], lo: [-20], hi: [20],
    put: (w, [k], on, id) => system(w, 'pushes', { id, name: 'Swerve', spots: [], reach: 1, turn: k }),
    words: ([k]) => `Things curve to the ${k > 0 ? 'right' : 'left'} as they move, more the faster they go (${say(Math.abs(k), 2)} m/s² for each m/s).`,
  },
  glide: {
    title: 'Speed that changes by itself', unit: ['r'], step: [.2], lo: [-5], hi: [20],
    put: (w, [k], on, id) => system(w, 'pushes', { id, name: k > 0 ? 'Slowing' : 'Boost', spots: [], reach: 1, slow: k }),
    words: ([k]) => k > 0 ? `Moving things are slowed down everywhere (${say(k, 2)} m/s² for each m/s).` : `Moving things keep gaining speed (${say(-k, 2)} m/s² for each m/s).`,
  },
  friction: {
    title: 'Different grip', on: 'touched', step: [.12], lo: [0], hi: [1],
    put: (w, [f], on) => item(w, on, { friction: f }),
    words: ([f], on, w, base) => `${w.items[on].name} has ${f < base.items[on].friction ? 'less' : 'more'} grip: ${say(f, 2)}, not ${say(base.items[on].friction, 2)}.`,
  },
  bounce: {
    title: 'Different bounce', on: 'touched', step: [.1], lo: [0], hi: [1],
    put: (w, [b], on) => item(w, on, { bounce: b }),
    words: ([b], on, w, base) => `${w.items[on].name} is ${b < base.items[on].bounce ? 'less' : 'more'} bouncy: ${say(b, 2)}, not ${say(base.items[on].bounce, 2)}.`,
  },
  roll: {
    title: 'Different rolling drag', on: 'thrown', step: [.4], lo: [0], hi: [20],
    put: (w, [d], on) => item(w, on, { drag: d }),
    words: ([d], on, w) => `${w.items[on].name} loses its spin ${d > 1 ? 'quickly' : 'slowly'} (rolling drag ${say(d, 2)}).`,
  },
  weight: {
    // In the logarithm, so that twice and half as heavy are the same distance away.
    title: 'A different weight', on: 'moving', step: [.35], lo: [-3.5], hi: [3.5],
    put: (w, [k], on) => item(w, on, { mass: clamp(w.items[on].mass * Math.exp(k), .001, 10000) }),
    words: ([k], on, w) => { const m = w.items[on].mass; return `${w.items[on].name} weighs ${m < 1 ? say(1000 * m, 0) + ' g' : say(m, 2) + ' kg'}, ${k < 0 ? 'less' : 'more'} than guessed.` },
  },
  spin: {
    title: 'Thrown with spin', on: 'thrown', step: [6, 6, 6], lo: [-200, -200, -200], hi: [200, 200, 200],
    put: (w, s, on) => item(w, on, { spin: s }),
    words: (s, on, w) => `${w.items[on].name} was spinning when it left: ${say(len(s) / (2 * Math.PI))} turns a second.`,
  },
  tether: {
    // A spring to a hidden point. It needs something fixed to hold on to.
    title: 'A hidden spring', on: 'fixed', unit: ['m', 'm', 'm', 'k', 'm'], step: [.25, .2, .25, .8, .15], lo: [-HUGE, -50, -HUGE, .01, 0], hi: [HUGE, 50, HUGE, 2000, 50],
    put: (w, [x, y, z, k, rest], on, id, thrown) => {
      const o = w.items[on], q = new Quaternion().setFromEuler(new Euler(...o.rot.map(v => v * rad), 'XYZ')).invert(), p = sub([x, y, z], o.pos), v = { x: p[0], y: p[1], z: p[2] }
      const r = new Quaternion(v.x, v.y, v.z, 0), out = q.clone().multiply(r).multiply(q.clone().invert())
      system(w, 'links', { id, name: 'Found spring', type: 'spring', a: o.id, b: w.items[thrown].id, anchorA: [out.x, out.y, out.z], anchorB: [0, 0, 0], restLength: rest, stiffness: k })
    },
    words: ([x, y, z, k, rest], on, w, base, thrown) => `${w.items[thrown].name} is held by a hidden spring at ${place([x, y, z])}: ${say(k, 2)} N for each metre beyond ${say(rest, 2)} m.`,
  },
}

// When no kind above explains it: the push itself, as it was measured along the paths that were seen.
KINDS.unknown = {
  title: 'Something without a name', step: [], lo: [], hi: [],
  put: (w, p, on, id, thrown, data) => system(w, 'pushes', { id, name: 'Learned from recordings', ...data }),
  words: (p, on, w, base, thrown, data) => {
    const most = data.spots.reduce((a, b) => Math.hypot(...b.slice(2)) > Math.hypot(...a.slice(2)) ? b : a, [0, 0, 0, 0, 0]), more = []
    if (Math.abs(data.turn) > .15) more.push(`Things curve to the ${data.turn > 0 ? 'right' : 'left'} as they move.`)
    if (data.slow > .1) more.push('Moving things are slowed down.'); else if (data.slow < -.1) more.push('Moving things are sped up.')
    return ['A push that matches nothing I know by name, so I learned it from the path. It is strongest near ' + place(most.slice(0, 2)) + ', at ' + say(Math.hypot(...most.slice(2))) + ' m/s².', ...more, 'I only know it where something has been thrown.'].join(' ')
  },
}

// Scenes range from a chess board to a street. Steps in metres, m/s² and newtons grow with the path that was seen.
export function scaleOf(world, clip) {
  const tr = clip.tracks[0].filter(Boolean); let path = 0
  for (let i = 3; i < tr.length; i += 3) path += len(sub(tr[i], tr[i - 3]))
  const m = clamp(path / 4, .03, 50), time = Math.max(.2, clip.times.at(-1) - clip.times[0]), a = clamp(path / time ** 2, .15, 20), mass = world.items[clip.bodies[0]].mass
  return { m, a, r: a * time / Math.max(.05, path), N: a * mass / .4 * Math.min(1, m * m), k: a * mass / .4 / m }
}
export const stepOf = (c, k, S) => KINDS[c.kind].step[k] * (S?.[KINDS[c.kind].unit?.[k]] ?? 1)

// The world with a cause put into it. These are ordinary parts of a scene: they can be seen, edited and removed.
export function withCause(base, cause, thrown = 0) {
  const w = { ...base, items: [...base.items], systems: { ...emptySystems(), ...(base.systems ?? {}) } }
  cause.forEach((c, n) => KINDS[c.kind].put(w, c.p, c.on, 'found-' + (n + 1), thrown, c.data))
  return w
}
export const describe = (base, cause, thrown = 0) => { const w = withCause(base, cause, thrown); return cause.length ? cause.map(c => KINDS[c.kind].words(c.p, c.on, w, base, thrown, c.data)) : ['Nothing unusual.'] }

// ---------- where the prediction went wrong ----------

// At each recorded moment, put the thrown thing where it really was and see how it would have moved next. The
// difference is the push that is missing there, whatever it comes from.
export function missingPush(runner, world, clip, gap = null) {
  const { times: t, launch } = clip, track = clip.tracks[0], me = clip.bodies[0], h = gap ?? Math.max(3, Math.round(.14 / ((t.at(-1) - t[0]) / (t.length - 1)))), rows = []
  const { bytes, handles } = runner.build(world), w = R.World.restoreSnapshot(bytes)
  try {
    const bodies = handles.map(k => w.getRigidBody(k)), rules = motionRules(world), dt = w.timestep, motion = bindMotion(rules, bodies), b = bodies[me]
    if (launch) leave(bodies[launch.body], clip, world, world.items[launch.body])
    // A line through a few neighbours gives a steadier place and speed than any single point.
    const near = i => {
      const a = []
      for (let k = Math.max(0, i - 2); k <= Math.min(t.length - 1, i + 2); k++) if (track[k]) a.push(k)
      if (a.length < 3) return null
      const m = mean(a.map(k => t[k])), s = a.reduce((n, k) => n + (t[k] - m) ** 2, 0), c = [0, 1, 2].map(j => mean(a.map(k => track[k][j])))
      const v = [0, 1, 2].map(j => a.reduce((n, k) => n + (t[k] - m) * track[k][j], 0) / s)
      return { p: c.map((x, j) => x + v[j] * (t[i] - m)), v }
    }
    let step = 0
    for (let i = 0; i + h < t.length; i++) {
      const whole = Math.round(t[i] / dt)
      while (step < whole) { motion?.(dt, step * dt); w.step(); step++ }
      const now = near(i), then = near(i + h)
      if (!now || !then) continue
      b.setTranslation({ x: now.p[0], y: now.p[1], z: now.p[2] }, true); b.setLinvel({ x: now.v[0], y: now.v[1], z: now.v[2] }, true)
      const copy = R.World.restoreSnapshot(w.takeSnapshot())
      try {
        const c = handles.map(k => copy.getRigidBody(k)), m = bindMotion(rules, c), touched = [], n = Math.round((t[i + h] - t[i]) / dt)
        for (let s = 0; s < n; s++) { m?.(dt, (step + s) * dt); copy.step(); touch(copy, c, me, touched, 0) }
        const v = c[me].linvel(), T = n * dt, got = at(c[me])
        rows.push({ t: (t[i] + t[i + h]) / 2, i, p: now.p.map((x, k) => (x + then.p[k]) / 2), v: now.v, push: then.v.map((x, k) => (x - [v.x, v.y, v.z][k]) / T), off: then.p.map((x, k) => 2 * (x - got[k]) / T ** 2), touched: [...new Set(touched.flatMap(q => q[1]))] })
      } finally { copy.free() }
    }
  } finally { w.free() }
  return rows
}

// ---------- first guesses, read off the missing push ----------

const square = rows => rows.reduce((n, r) => n + dot(r.push, r.push), 0)
// Best strength k for push = k * f(row), and what is left over.
function along(rows, f) {
  let a = 0, b = 0
  for (const r of rows) { const u = f(r); a += dot(u, u); b += dot(u, r.push) }
  const k = a > 1e-12 ? b / a : 0
  return { k, left: square(rows) - k * b }
}
export function guesses(world, clip, rows, S = scaleOf(world, clip)) {
  const out = [], me = clip.bodies[0], m = world.items[me].mass, n = rows.length
  if (n < 3) return out
  const push = (kind, p, on, left = Infinity) => out.push({ part: { kind, p, ...(on === undefined ? {} : { on }) }, left })
  const all = square(rows), touched = [...new Set(rows.flatMap(r => r.touched))]
  const mid = k => { const a = rows.map(r => r.push[k]).sort((x, y) => x - y); return a[a.length >> 1] }
  push('wind', [mean(rows.map(r => r.push[0])), mean(rows.map(r => r.push[2]))]); push('wind', [mid(0), mid(2)])
  const free = rows.filter(r => !r.touched.length && Math.abs(r.v[1]) > .3)
  push('gravity', [free.length > 2 ? -mean(free.map(r => r.push[1])) : 3]); push('gravity', [-3])
  // One stretch of the path with a steady push, and none before or after it.
  const sum = [[0, 0, 0]]; for (const r of rows) sum.push(add(sum.at(-1), r.push))
  const runs = []
  for (let i = 0; i < n - 2; i++) for (let j = i + 3; j <= n; j++) { const s = sub(sum[j], sum[i]); runs.push({ i, j, a: s.map(v => v / (j - i)), left: all - dot(s, s) / (j - i) }) }
  runs.sort((a, b) => a.left - b.left)
  const kept = []
  for (const r of runs) { if (kept.length > 2) break; if (!kept.some(k => Math.min(k.j, r.j) - Math.max(k.i, r.i) > .6 * Math.max(k.j - k.i, r.j - r.i))) kept.push(r) }
  for (const { i, j, a, left } of kept) {
    const q = rows.slice(i, j).map(r => r.p), lo = [0, 2].map(k => Math.min(...q.map(p => p[k]))), hi = [0, 2].map(k => Math.max(...q.map(p => p[k]))), wide = hi.map((v, k) => v - lo[k])
    // Along the path the edges are seen. Across it they are not, so start wide and start narrow.
    for (const across of [1.6 * S.m, .5 * S.m]) push('zone', [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, Math.max(wide[0], wide[0] > wide[1] ? .1 * S.m : across), Math.max(wide[1], wide[1] >= wide[0] ? .1 * S.m : across), a[0], Math.abs(a[1]) > .5 * len(a) ? a[1] : 0, a[2]], undefined, left)
  }
  // A point that pulls or pushes: try places around the path.
  const P = rows.map(r => r.p), lo = [0, 1, 2].map(k => Math.min(...P.map(p => p[k]))), hi = [0, 1, 2].map(k => Math.max(...P.map(p => p[k]))), reach = Math.max(S.m, .8 * Math.max(hi[0] - lo[0], hi[2] - lo[2])), spots = []
  const pull = c => r => { const d = sub(c, r.p), q = Math.max(.25, len(d)); return d.map(v => v / q ** 3) }
  for (let i = 0; i <= 12; i++) for (let j = 0; j <= 12; j++) for (const y of [lo[1], lo[1] + .5 * S.m, lo[1] + 1.5 * S.m]) {
    const c = [lo[0] - reach + (hi[0] - lo[0] + 2 * reach) * i / 12, y, lo[2] - reach + (hi[2] - lo[2] + 2 * reach) * j / 12], e = along(rows, pull(c))
    spots.push({ c, ...e })
  }
  spots.sort((a, b) => a.left - b.left)
  const far = []
  for (const s of spots) { if (far.length > 4) break; if (far.every(f => len(sub(f.c, s.c)) > .7 * S.m)) far.push(s) }
  for (const s of far) push('magnet', [...s.c, s.k * m], undefined, s.left)
  world.items.map((o, i) => [o, i]).filter(([o, i]) => i !== me).map(([o, i]) => ({ i, ...along(rows, pull(o.pos)) })).sort((a, b) => a.left - b.left).slice(0, 4).forEach(s => push('part_magnet', [s.k * m], s.i, s.left))
  const slow = along(rows, r => r.v.map(v => -v * len(r.v))); push('air', [clamp(slow.k * 20 / .8, .5, 19)], undefined, slow.left)
  { const t = along(rows, r => [-r.v[2], 0, r.v[0]]), g = along(rows, r => r.v.map(v => -v)); push('swerve', [t.k], undefined, t.left); push('glide', [g.k], undefined, g.left) }
  for (const i of [me, ...touched.slice(0, 5)]) { for (const f of [.03, .2, .95]) push('friction', [f], i); for (const b of [.02, .5, .85]) push('bounce', [b], i) }
  push('roll', [.1], me); push('roll', [6], me)
  for (const i of new Set([me, ...clip.bodies, ...touched])) if (world.items[i].dynamic) for (const k of [-1, 1]) push('weight', [k], i)
  for (const s of [[0, 25, 0], [0, -25, 0], [25, 0, 0], [-25, 0, 0], [0, 0, 25], [0, 0, -25]]) push('spin', s, me)
  // A spring pulls in proportion to the distance, which is a straight line in each direction. It has to be tied to something that
  // never moves, not to something that is only held still for this part of the search.
  const anchor = world.items.findIndex((o, i) => !o.dynamic && !o.held && i !== me)
  if (anchor >= 0) {
    const c = mean3(P), dev = P.map(p => sub(p, c)), a = mean3(rows.map(r => r.push)), s2 = dev.reduce((q, d) => q + dot(d, d), 0), k = -dev.reduce((q, d, i) => q + dot(d, sub(rows[i].push, a)), 0) / Math.max(1e-9, s2)
    if (k > .05 * S.k) push('tether', [...add(c, a, 1 / k), k * m, 0], anchor, all * .9)
    for (const k2 of [1, 5]) { const K = k2 * S.a / S.m; push('tether', [...add(c, a, 1 / K), K * m, .3 * S.m], anchor) }
  }
  return out
}
const mean3 = a => [0, 1, 2].map(k => mean(a.map(p => p[k])))

// ---------- fitting ----------

// Squared distance in units of the noise, which grows slowly for points that are far off: one bad bounce late in a
// recording must not outweigh everything before it.
export { weigh }
export function mismatch(runner, world, clips, share = 1) {
  const list = []
  for (const c of clips) {
    const got = runner.run(world, c, c.times[0] + share * (c.times.at(-1) - c.times[0]) + 1e-9)
    got.forEach((tr, k) => tr.forEach((p, i) => { const q = c.tracks[k][i]; if (q) for (let j = 0; j < 3; j++) list.push(Number.isFinite(p[j]) ? (p[j] - q[j]) / (c.tol ? c.tol[k][i] : c.sigma) : 1e4) }))
  }
  return list
}
const SOFT = 12
export const cost = r => { let s = 0; for (const v of r) s += SOFT * SOFT * Math.log1p(v * v / (SOFT * SOFT)); return s / 2 }

function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]])
  for (let i = 0; i < n; i++) {
    let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k
    if (Math.abs(M[p][i]) < 1e-12) return null
    ;[M[i], M[p]] = [M[p], M[i]]
    for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j] }
  }
  return M.map((r, i) => r[n] / r[i])
}
const flat = cause => cause.flatMap(c => c.p)
const shaped = (cause, x) => { let n = 0; return cause.map(c => { const K = KINDS[c.kind], p = c.p.map((_, i) => clamp(x[n + i], K.lo[i], K.hi[i])); n += c.p.length; return { ...c, p } }) }
const nudges = cause => cause.flatMap(c => KINDS[c.kind].nudge ?? c.p.map(() => .04))
const steps = (cause, S) => cause.flatMap(c => c.p.map((_, k) => stepOf(c, k, S)))

// Follow the slope of the mismatch down, starting from a guess.
export function improve(ctx, cause, share, rounds) {
  const { runner, base, clips, thrown } = ctx, res = c => { try { return mismatch(runner, withCause(base, c, thrown), clips, share) } catch { return null } }
  let x = flat(cause), r = res(cause), best = r ? cost(r) : Infinity, damp = .3, J = null
  if (!r) return { cause, cost: Infinity }
  const s = steps(cause, ctx.S), small = nudges(cause)
  for (let round = 0; round < rounds; round++) {
    J = x.map((v, k) => { const y = [...x], h = small[k] * s[k]; y[k] += h; const c = shaped(cause, y), z = flat(c)[k]; if (z === v) { y[k] = v - h; const q = res(shaped(cause, y)); return q?.map((e, i) => (r[i] - e) / h * s[k]) ?? null } const q = res(c); return q?.map((e, i) => (e - r[i]) / h * s[k]) ?? null })
    if (J.some(j => !j || j.length !== r.length)) break
    const w = r.map(v => 1 / (1 + v * v / (SOFT * SOFT))), A = J.map(a => J.map(b => { let t = 0; for (let i = 0; i < r.length; i++) t += w[i] * a[i] * b[i]; return t })), g = J.map(a => { let t = 0; for (let i = 0; i < r.length; i++) t += w[i] * a[i] * r[i]; return -t })
    let moved = false
    for (let tries = 0; tries < 4; tries++) {
      let d = solve(A.map((row, i) => row.map((v, j) => i === j ? v * (1 + damp) + 1e-6 : v)), g)
      // A number that is already at its limit and wants to go further stays there, and the others are worked out without it.
      if (d && ctx.edges) for (let more = 0, out = new Set(); more < 4; more++) {
        const y = flat(shaped(cause, x.map((v, k) => v + 1e-3 * Math.sign(d[k]) * s[k]))), stuck = d.map((v, k) => v && Math.abs(y[k] - x[k]) < 1e-9 * s[k] && !out.has(k) ? k : -1).filter(k => k >= 0); if (!stuck.length) break
        stuck.forEach(k => out.add(k)); const q = solve(A.map((row, i) => row.map((v, j) => out.has(i) || out.has(j) ? +(i === j) : i === j ? v * (1 + damp) + 1e-6 : v)), g.map((v, k) => out.has(k) ? 0 : v)); if (!q) break; d = q
      }
      if (!d) { damp *= 10; continue }
      const c = shaped(cause, x.map((v, k) => v + clamp(d[k], -4, 4) * s[k])), q = res(c), e = q ? cost(q) : Infinity
      if (e < best - 1e-9) { const gain = best - e; x = flat(c); r = q; best = e; damp = Math.max(1e-4, damp / 5); moved = gain > .002 * best + .01; break }
      damp *= 6
    }
    if (!moved) break
  }
  return { cause: shaped(cause, x), cost: best }
}

// Bounces make the mismatch jumpy, and a slope can point nowhere useful. Feel around in both directions as well.
export function feel(ctx, from) {
  const { runner, base, clips, thrown } = ctx, s = steps(from.cause, ctx.S)
  let { cause, cost: best } = from
  for (let k = 0, felt = 0; k < s.length; k++) for (const far of [.5, -.5, .12, -.12, .03, -.03]) {
    const y = flat(cause); y[k] += far * s[k]
    const c = shaped(cause, y); let e = Infinity
    try { e = cost(mismatch(runner, withCause(base, c, thrown), clips)) } catch { /* not a world that runs */ }
    if (e < best - .5) { cause = c; best = e; if (++felt > 12) return { cause, cost: best }; k = -1; break }
  }
  return { cause, cost: best }
}

export const count = clips => clips.reduce((n, c) => n + 3 * c.tracks.reduce((q, t) => q + t.filter(Boolean).length, 0), 0)
// A longer sentence has to earn its extra numbers.
export const price = (cause, n) => cause.length ? cause.reduce((q, c, i) => q + (i ? 10 : 3) + .5 * c.p.length * Math.log(n), 0) : 0

// Every point has its own tolerance. Once things have knocked into each other, a hair's breadth early on becomes a
// hand's breadth later, so what comes after the first knock counts for less.
function weigh(world, clip) {
  const sigma = Math.max(.001, clip.noise), T = clip.times.length, me = world.items[clip.bodies[0]], r = Math.max(...me.size) / 2, L = 4 * scaleOf(world, clip).m, crowd = world.items.filter(o => o.dynamic).length > 8
  // The first moment the thrown thing reaches something else that can move.
  let knock = T
  for (let i = 0; i < T && knock === T; i++) {
    const p = clip.tracks[0][i]
    if (p) world.items.forEach((o, n) => {
      if (!o.dynamic || n === clip.bodies[0]) return
      const k = clip.bodies.indexOf(n), q = clip.tracks[k]?.[i] ?? o.pos, turned = o.rot.some(Boolean) ? Math.hypot(...o.size) / 2 : 0
      if (Math.hypot(...p.map((v, j) => Math.max(0, Math.abs(v - q[j]) - (turned || o.size[j] / 2)))) < r + .01 * L) knock = Math.min(knock, i)
    })
  }
  const from = clip.times[Math.min(knock, T - 1)], late = Math.max(2.5 * sigma, .004 * L)
  const loose = clip.times.map((t, i) => i < knock ? sigma : crowd ? Math.min(.15 * L, late * Math.exp((t - from) / .25)) : late)
  return { ...clip, sigma, knock, tol: clip.tracks.map(() => loose) }
}
// The same clip, only the thrown thing, up to the first knock.
const clean = c => ({ ...c, bodies: [c.bodies[0]], times: c.times.slice(0, c.knock), tracks: [c.tracks[0].slice(0, c.knock)], tol: [c.tol[0].slice(0, c.knock)] })

// Tries causes with one more part than `front` has, looking at the start of the recording first and longer only for
// the guesses that do well.
const E = globalThis.process?.env ?? {}, K3 = +(E.K3 ?? 6), K4 = +(E.K4 ?? 5), KF = +(E.KF ?? 3), KA = +(E.KA ?? 1)
async function search(ctx, front, { only, wide, tell, breathe }) {
  const { runner, base, clips, thrown, S } = ctx, N = count(clips), worth = c => c.cost + price(c.cause, N), size = front[0].cause.length + 1
  const at = (cause, share) => { try { return cost(mismatch(runner, withCause(base, cause, thrown), clips, share)) } catch { return Infinity } }
  // Everything before the first visible difference fits any cause.
  const start = Math.min(...clips.map(c => {
    const got = runner.run(base, c), T = c.times.length; let first = T - 1, held = 0
    for (let i = 0; i < T; i++) { const far = got.some((tr, k) => c.tracks[k][i] && tr[i].some((v, j) => Math.abs(v - c.tracks[k][i][j]) > 4 * c.tol[k][i])); held = far ? held + 1 : 0; if (held > 2) { first = i - 2; break } }
    return first / T
  })), upto = f => Math.min(1, start + (1 - start) * f)
  let pool = []
  for (const from of front) {
    const w = withCause(base, from.cause, thrown)
    for (const c of clips) for (const g of guesses(w, c, missingPush(runner, w, c), S)) {
      // The same kind twice is allowed only where there can be two of them.
      if (from.cause.some(q => q.kind === g.part.kind && (q.on ?? -1) === (g.part.on ?? -1) && !['magnet', 'zone'].includes(q.kind))) continue
      if (only && !only(g.part)) continue
      pool.push({ cause: [...from.cause, g.part] })
    }
    await breathe()
  }
  const plan = [[upto(.35), wide, 0], [upto(.35), wide >> 1, 4], [upto(.65), size > 1 ? K3 : Math.max(6, wide >> 2), 5], [1, size > 1 ? K4 : 5, 8]]
  for (const [stage, [share, keep, rounds]] of plan.entries()) {
    const next = []
    for (const c of pool) {
      next.push(rounds ? improve(ctx, c.cause, share, rounds) : { cause: c.cause, cost: at(c.cause, share) })
      if (next.length % (rounds ? 1 : 8) === 0) { tell({ kind: c.cause.at(-1).kind, part: (stage + next.length / pool.length) / plan.length }); await breathe() }
    }
    if (!next.length) break
    next.sort((a, b) => worth(a) - worth(b))
    // Keep different kinds of explanation alive, not several copies of the best one.
    const kinds = new Map(), last = q => q.cause.at(-1).kind, one = q => q.cause.map(c => c.kind + (c.on ?? '')).join('+'); pool = []
    // Early on every kind gets its best guess looked at properly, however poor it looks raw.
    if (rounds < 5) for (const c of next) if (!pool.some(q => last(q) === last(c))) { pool.push(c); kinds.set(one(c), 1) }
    // Once something fits to within the noise, whatever is far behind it cannot win.
    const enough = rounds && next[0].cost < .5 * N * share * 1.4 + 10 ? worth(next[0]) + (share < 1 ? 60 : 25) : Infinity
    for (const c of next) { if (pool.length >= keep) break; const k = one(c), n = kinds.get(k) ?? 0; if (pool.includes(c) || n >= (share < 1 ? 3 : 1)) continue; kinds.set(k, n + 1); pool.push(c) }
    if (enough < Infinity) pool = pool.filter(c => worth(c) <= enough)
  }
  pool.sort((a, b) => a.cost - b.cost)
  pool = pool.map((c, i) => i < 3 ? feel(ctx, c) : c)
  // Would a shorter sentence do as well?
  if (size > 1) for (const c of pool.slice(0, 3)) for (let i = 0; i < size; i++) pool.push(improve(ctx, c.cause.filter((_, k) => k !== i), 1, 8))
  return pool
}

// With two causes, the first one that is found has bent itself to explain a part of the other. Seen next to a second cause it is closer to the
// truth. So take the parts of the best pairs one at a time, as they are now, and look again for what is missing beside each.
async function again(ctx, got, opts, times = 2) {
  let all = got; const { S, clips } = ctx, N = count(clips), worth = c => c.cost + price(c.cause, N), name = c => c.kind + (c.on ?? ''), tried = new Map()
  for (let n = 0; n < times; n++) {
    const pairs = [...all].filter(c => c.cause.length === 2).sort((a, b) => worth(a) - worth(b)), front = [], was = pairs[0]?.cost ?? Infinity
    for (const c of pairs) for (const part of c.cause) { if (front.length > 3) break; const k = name(part), x = part.p.map((v, i) => Math.round(v / stepOf(part, i, S) * 2)).join(); if (front.some(f => name(f.cause[0]) === k) || tried.get(k) === x) continue; tried.set(k, x); front.push({ cause: [part], cost: 0 }) }
    if (!front.length) break
    all = [...all, ...await search(ctx, front, opts)]; const now = Math.min(...all.map(c => c.cost)); if (opts.enough?.(now) || now > .97 * was) break
  }
  return all
}

// Learn the missing push itself: what it is at spots along the paths, and how it depends on speed. Measure what is
// still missing, add it, and look again, until the whole recording is followed.
function measurePush(ctx, cause, { rounds = 9, reaches = [.3, .6] } = {}) {
  const { runner, base, clips, thrown, S } = ctx; let best = null
  for (const wide of reaches) {
    const reach = wide * S.m, spots = []
    for (const c of clips) for (const p of c.tracks[0]) if (p && spots.length < 70 && spots.every(q => Math.hypot(q[0] - p[0], q[1] - p[2]) > .8 * reach)) spots.push([p[0], p[2]])
    const J = spots.length, size = 3 * J + 2; let W = new Array(size).fill(0), worse = 0
    const part = w => ({ kind: 'unknown', p: [], data: { spots: spots.map((q, j) => [...q, w[3 * j], w[3 * j + 1], w[3 * j + 2]]), reach, turn: w[3 * J], slow: w[3 * J + 1] } })
    let mine = null
    for (let round = 0; round < rounds && worse < 3; round++) {
      const now = [...cause, part(W)]; let e = Infinity, rows = []
      try { const w = withCause(base, now, thrown); e = cost(mismatch(runner, w, clips)); rows = clips.flatMap(c => missingPush(runner, w, c)) } catch { break }
      if (!mine || e < mine.cost - 1) { mine = { cause: now, cost: e, W: [...W] }; worse = 0 } else worse++
      if (e < .5 * count(clips) * 1.15) break
      const A = Array.from({ length: size }, () => new Array(size).fill(0)), b = new Array(size).fill(0)
      for (const r of rows) {
        const f = spots.map(q => Math.exp(-((r.p[0] - q[0]) ** 2 + (r.p[2] - q[1]) ** 2) / (2 * reach * reach))), near = f.map((v, j) => [j, v]).filter(x => x[1] > .01), v = r.v
        // A strange bounce is not a push. Let one loud row count for no more than its neighbours.
        const loud = 1 / (1 + (len(r.push) / (12 * S.a)) ** 2), extra = [[-v[2], -v[0]], [0, -v[1]], [v[0], -v[2]]]
        for (let k = 0; k < 3; k++) {
          const x = [...near.map(([j, q]) => [3 * j + k, q]), [3 * J, extra[k][0]], [3 * J + 1, extra[k][1]]]
          for (const [i, p] of x) { b[i] += loud * p * r.push[k]; for (const [j, q] of x) A[i][j] += loud * p * q }
        }
      }
      const soft = .02 * A.reduce((n, r, i) => Math.max(n, i < 3 * J ? r[i] : 0), 0) + 1e-6
      for (let i = 0; i < size; i++) A[i][i] += i < 3 * J ? soft : soft + .05 * A[i][i]
      const d = solve(A, b); if (!d) break
      const from = worse ? mine.W : W, step = worse ? .35 : 1
      W = from.map((v, i) => v + step * d[i])
    }
    if (mine && (!best || mine.cost < best.cost)) best = mine
  }
  return best
}

// Returns the explanations that still fit, best first. `tell` hears how it is going.
export async function explain(world, clips, assets = new Map(), { tell = () => {}, parts = 2, wide = 26, only: allowed = null, from = [], patience = 25000, unknown = true, breathe = async () => {} } = {}) {
  const began = Date.now(), runner = new Runner(assets), thrown = clips[0].bodies[0], list = clips.map(c => weigh(world, c)), S = scaleOf(world, clips[0]), only = allowed && (p => allowed.includes(p.kind))
  const ctx = { runner, base: world, clips: list, thrown, S }, N = count(list), good = c => c.cost < .5 * N * 1.35 + 10
  // What is left if everything is right: less than one tolerance for each point after a knock, where the tolerance is wide. Something that
  // fits, but not as well as the truth would, may still lack a second cause. So go on looking until it fits like this.
  const left = list => .5 * 3 * list.reduce((n, c) => n + c.tracks.reduce((q, t, k) => q + t.reduce((w, p, i) => w + (p ? (c.sigma / c.tol[k][i]) ** 2 : 0), 0), 0), 0), done = c => c.cost < 1.3 * left(list) + .06 * N + 10
  const rate = (ctx, cause) => { let e = Infinity; try { e = cost(mismatch(runner, withCause(ctx.base, cause, thrown), ctx.clips)) } catch { /* not a world that runs */ } return { cause, cost: e } }
  const seen = new Map(), note = c => { c.total = c.cost + price(c.cause, N); const k = JSON.stringify(c.cause); if (!seen.has(k) || seen.get(k).total > c.total) seen.set(k, c); return c }, ranked = () => [...seen.values()].sort((a, b) => a.total - b.total)
  const none = note(rate(ctx, [])), opts = { only, wide, breathe }
  for (const f of from) if (f.length) note(feel(ctx, improve(ctx, f, 1, 8)))
  // First the clean part of the flight, with everything else held still. It is quick, and nothing in it is chaotic.
  let early = null
  const crowd = world.items.filter(o => o.dynamic).length > 8, plain = !world.systems && list.every(c => c.launch), simple = plain && list.map(clean)
  if (!done(ranked()[0]) && plain && simple.every(c => c.times.length > 7)) {
    const base = { ...world, items: world.items.map((o, i) => i === thrown || !o.dynamic ? o : { ...o, dynamic: false, held: true }) }, small = { ...ctx, base, clips: simple }, n = count(simple), fits = c => c.cost < .5 * n * 1.35 + 8
    // Weights and grip of other things only show in what comes after.
    const here = p => (!only || only(p)) && !(p.kind === 'weight' && p.on !== thrown)
    let front = [rate(small, [])], best = []
    if (!fits(front[0])) for (let size = 1; size <= parts; size++) {
      let got = await search(small, front, { ...opts, only: here, tell: p => tell({ ...p, part: (size - 1 + p.part) / parts * .7 }) })
      if (KA & 1 && size === 2 && !got.some(fits) && Date.now() - began < patience) got = await again(small, got, { ...opts, only: here, enough: e => fits({ cost: e }), tell: p => tell({ ...p, part: .7 }) })
      best = [...best, ...got].sort((a, b) => a.cost + price(a.cause, n) - b.cost - price(b.cause, n)); front = best.filter(c => c.cause.length === size).slice(0, KF)
      if (!front.length || fits(best[0]) || Date.now() - began > patience) break
    }
    const lead = best.length ? best[0].cost + price(best[0].cause, n) : 0
    if (best.length && best[0].cause.length && fits(best[0])) early = best.filter(c => c.cost + price(c.cause, n) < lead + 8).map(c => ({ ...c, total: c.cost + price(c.cause, n) }))
    for (const c of best.filter(c => c.cost + price(c.cause, n) < lead + 14).slice(0, 4)) {
      const whole = note(rate(ctx, c.cause)); if (good(whole)) continue
      const closer = note(improve(ctx, c.cause, 1, 4)); if (!good(closer) && closer.cost < 4 * N) note(feel(ctx, closer))
    }
  }
  if (!good(ranked()[0]) && !(crowd && !early) && unknown && !only) {
    // Nothing with a name does it. Learn the push itself, alone or on top of the closest named cause.
    tell({ kind: 'unknown', part: .95 }); await breathe()
    const top = ranked()[0], c = crowd ? { ...ctx, base: { ...world, items: world.items.map((o, i) => i === thrown || !o.dynamic ? o : { ...o, dynamic: false, held: true }) }, clips: simple } : ctx
    for (const from of top.cause.length && top.cost < .25 * none.cost ? [[], top.cause] : [[]]) { const got = measurePush(c, from); if (got && !crowd) { got.total = got.cost + price(from, N) + 30; seen.set('unknown' + from.length, got) } }
  }
  // Where it first went another way.
  const where = (() => { for (const c of list) { const got = runner.run(world, c)[0], i = got.findIndex((p, k) => c.tracks[0][k] && len(sub(p, c.tracks[0][k])) > 6 * c.sigma); if (i >= 0) return c.tracks[0][i] } return null })()
  // In a crowd, a difference that only shows after the first knock could be almost anything.
  const unclear = crowd && !early && !good(ranked()[0])
  if (!(crowd ? good : done)(ranked()[0]) && !crowd) {
    // Build on the best so far. With many things knocking about, only what they are made of is left to ask.
    const top = ranked()[0], sizes = top.cause.length ? [top.cause.length + 1] : [1, 2]
    let front = [top]
    for (const size of sizes) {
      if (size > parts || Date.now() - began > patience) break
      const got = await search(ctx, front, { ...opts, wide: crowd ? 14 : wide, only: p => (!only || only(p)) && (!crowd || !top.cause.length || ['weight', 'friction', 'bounce'].includes(p.kind)), tell: p => tell({ ...p, part: .7 + .3 * p.part }) })
      got.forEach(note); front = ranked().filter(c => c.cause.length === size).slice(0, 3)
      if (!front.length || done(ranked()[0])) break
    }
  }
  // Two causes together can copy two others closely enough to pass. So look once more around the best pairs, with everything in the recording.
  if (KA & 2 && !crowd && parts > 1 && ranked()[0].cause.length === 2 && Date.now() - began < patience) {
    const top = ranked().filter(c => c.cause.length === 2).slice(0, 6), got = await again(ctx, top, { ...opts, only, wide: 18, tell: p => tell({ ...p, part: .96 }) }, 2); got.forEach(note)
  }
  // Among many things that knock into each other, a cause can be right and still miss what they do afterwards.
  if (unclear) return { explained: false, usual: false, messy: false, unclear, where, n: N, runs: runner.runs, found: [{ cause: [], chance: 1, off: Math.sqrt(2 * none.cost / N) }], before: Math.sqrt(2 * none.cost / N) }
  const messy = !!early && crowd && !good(ranked()[0]), all = messy ? early : ranked(), best = all[0].total, near = all.filter(c => c.total < best + 12), kept = []
  // Leave out what is only a better one with something needless added.
  for (const c of near) { const k = c.cause.map(q => q.kind + (q.on ?? '')); if (!kept.some(b => b.cause.every(q => k.includes(q.kind + (q.on ?? ''))))) kept.push(c) }
  const sum = kept.reduce((n, c) => n + Math.exp(best - c.total), 0)
  return { explained: messy || good(all[0]), messy, usual: good(none), where, n: N, runs: runner.runs, found: kept.map(c => ({ cause: c.cause, chance: Math.exp(best - c.total) / sum, off: Math.sqrt(2 * c.cost / N) })), before: Math.sqrt(2 * none.cost / N) }
}

// ---------- a mystery to practise on ----------

// Something to hide in a scene, sized to fit it. `seed` decides everything.
export function mystery(world, thrown, vel, seed) {
  const next = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
  const between = (a, b) => a + (b - a) * next(), side = () => next() < .5 ? -1 : 1, o = world.items[thrown], v = Math.max(.5, Math.hypot(vel[0], vel[2])), dir = [vel[0] / v, vel[2] / v], T = 2
  // Something this strong moves the end of the path by about a third of its length.
  const a = .55 * v / T, reach = .75 * v * T, turn = between(.35, .65) * Math.PI * side(), across = [dir[0] * Math.cos(turn) - dir[1] * Math.sin(turn), dir[0] * Math.sin(turn) + dir[1] * Math.cos(turn)]
  const ahead = (f, s) => [o.pos[0] + dir[0] * f * reach - dir[1] * s * reach, o.pos[2] + dir[1] * f * reach + dir[0] * s * reach], kind = ['wind', 'magnet', 'zone', 'magnet', 'friction', 'air', 'spin', 'zone'][Math.floor(next() * 8)], k = between(.8, 1.5)
  if (kind === 'wind') return [{ kind, p: [across[0] * a * k, across[1] * a * k] }]
  if (kind === 'magnet') { const s = side() * between(.2, .35), [x, z] = ahead(between(.4, .7), s), r = Math.max(.25, Math.abs(s) * reach); return [{ kind, p: [x, o.pos[1] + between(0, .3) * reach * .3, z, (next() < .75 ? 1 : -1) * 2.2 * k * a * o.mass * r * r] }] }
  if (kind === 'zone') { const [x, z] = ahead(between(.35, .55), 0); return [{ kind, p: [x, z, between(.25, .4) * reach, between(.3, .5) * reach, across[0] * a * 3 * k, 0, across[1] * a * 3 * k] }] }
  if (kind === 'friction') return [{ kind, p: [.02], on: thrown }]
  if (kind === 'air') return [{ kind, p: [between(12, 19)] }]
  return [{ kind, p: [0, 1, 2].map(() => between(-1, 1) * 2.5 * v / Math.max(.05, Math.max(...o.size) / 2)), on: thrown }]
}
