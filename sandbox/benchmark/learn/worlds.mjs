// Rooms with something hidden in them. Everything follows from the seed.
import { make } from '../../src/world.js'
import { ROLL } from '../../src/solids.js'

export const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
export const normal = next => () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next())
const NAMES = ['Red', 'Blue', 'Green', 'Yellow', 'Purple', 'Grey', 'White', 'Black']

// What the scene looks like, with ordinary guesses for weight and grip.
export function room(seed) {
  const next = random(seed), between = (a, b) => a + (b - a) * next(), items = [make('Ball', [0, .1, 0], { name: 'Ball', size: [.2, .2, .2], mass: .4, bounce: .4, drag: ROLL })], used = [[0, 0, .5]]
  const add = (kind, size, dynamic, name) => {
    for (let k = 0; k < 40; k++) {
      const x = between(1.2, 5), z = between(-2.4, 2.4), r = Math.hypot(size[0], size[2]) / 2
      if (used.some(u => Math.hypot(u[0] - x, u[1] - z) < u[2] + r + .25)) continue
      used.push([x, z, r]); items.push(make(kind, [x, size[1] / 2, z], { name, size, dynamic, mass: Number(Math.max(.05, 250 * size[0] * size[1] * size[2]).toPrecision(2)) })); return
    }
  }
  const n = 3 + Math.floor(next() * 3)
  for (let i = 0; i < n; i++) { const w = between(.25, .55), kind = next() < .65 ? 'Box' : 'Cylinder'; add(kind, [w, between(.25, .8), w], true, NAMES[i] + (kind === 'Box' ? ' box' : ' drum')) }
  add('Box', [between(.8, 1.8), between(.3, .8), .15], false, 'Wall'); if (next() < .5) add('Box', [.5, between(.3, .7), .5], false, 'Post')
  return { name: 'Room ' + seed, gravity: 9.81, floor: true, items }
}

const kinds = ['weight', 'friction', 'bounce', 'wind', 'zone', 'magnet', 'part_magnet', 'gravity', 'air', 'spin', 'tether']
export function hidden(world, seed, kind) {
  const next = random(seed), between = (a, b) => a + (b - a) * next(), pick = a => a[Math.floor(next() * a.length)], sign = () => next() < .5 ? -1 : 1
  const movers = world.items.map((o, i) => i).filter(i => i && world.items[i].dynamic), fixed = world.items.findIndex(o => !o.dynamic), a = between(0, 2 * Math.PI)
  switch (kind) {
    case 'weight': return { kind, p: [sign() * between(.7, 1.8)], on: pick(movers) }
    case 'friction': return { kind, p: [next() < .5 ? between(.02, .15) : between(.85, 1)], on: 0 }
    case 'bounce': return { kind, p: [next() < .5 ? between(0, .1) : between(.75, .95)], on: 0 }
    case 'wind': { const s = between(.7, 2.5); return { kind, p: [s * Math.cos(a), s * Math.sin(a)] } }
    case 'zone': { const s = between(2, 5); return { kind, p: [between(1, 3), between(-.8, .8), between(.7, 1.6), between(.7, 1.6), s * Math.cos(a), 0, s * Math.sin(a)] } }
    case 'magnet': return { kind, p: [between(1, 4), between(.1, .6), sign() * between(.5, 1.6), sign() * between(.6, 2)] }
    case 'part_magnet': return { kind, p: [sign() * between(.6, 2)], on: pick(world.items.map((o, i) => i).slice(1)) }
    case 'gravity': return { kind, p: [next() < .5 ? between(-6, -3) : between(4, 9)] }
    case 'air': return { kind, p: [between(8, 19)] }
    case 'spin': return { kind, p: [between(-10, 10), between(-60, 60), between(-60, 60)], on: 0 }
    case 'tether': return { kind, p: [between(-.5, 1.5), between(.3, 1.2), sign() * between(.3, 1.2), between(.6, 2), between(.2, .8)], on: fixed }
  }
}
// A case: what everyone sees, and what is really there. One in eight has nothing hidden, one in four has two things.
export function hiddenWorld(seed) {
  const next = random(seed * 7 + 1), world = room(seed), r = next(), first = kinds[seed % kinds.length], cause = []
  if (r > .125) cause.push(hidden(world, seed * 13 + 5, first))
  if (r > .75) cause.push(hidden(world, seed * 17 + 3, kinds.filter(k => k !== first)[Math.floor(next() * (kinds.length - 1))]))
  const push = () => { const s = 2.6 + 2.4 * next(), a = (next() * 2 - 1) * .55; return [s * Math.cos(a), 2.4 * next(), s * Math.sin(a)] }
  return { world, cause, launch: push(), later: [push(), push(), push()] }
}
