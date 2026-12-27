import * as T from 'three'
import { Simulation } from './runtime.js'
import { createView } from './world.js'
import { collidersOf } from './physics.js'

// How deep a thing may be sunk and still count as set down: a fifth of its height, as with logs and stones that
// someone pushed into the ground for looks.
const slack = i => Math.min(.3, Math.max(.01, .15 * Math.min(...i.size), .2 * i.size[1]))
// How far each movable thing is sunk into something else, and into what.
function sunk(sim, movable, items) {
  const span = i => { const c = collidersOf(sim.bodies.get(i.id)), r = Math.hypot(...i.size) / 2; return { i, c, r } }, all = items.map(span), out = []
  for (const a of all) {
    if (!movable.includes(a.i)) continue
    let deep = 0, into = null
    for (const b of all) {
      if (a === b || Math.hypot(...a.i.pos.map((v, k) => v - b.i.pos[k])) > a.r + b.r) continue
      for (const p of a.c) for (const q of b.c) { const c = p.contactCollider(q, 0); if (c && -c.distance > deep) { deep = -c.distance; into = b.i } }
    }
    if (deep > slack(a.i)) out.push({ i: a.i, into })
  }
  return out
}

// People set things down by eye, so a chess piece is often a millimetre or two inside its board. Physics would
// push it out with a jolt. Raise such things until they rest on what is under them, the lowest first.
export function raise(sim, movable, items) {
  const low = i => i.pos[1] - i.size[1] / 2, parts = new Map(items.map(i => [i, collidersOf(sim.bodies.get(i.id))])), r = i => Math.hypot(...i.size) / 2
  for (const a of [...movable].sort((x, y) => low(x) - low(y))) {
    const most = slack(a), from = a.pos[1], under = items.filter(b => b !== a && low(b) < low(a) && Math.hypot(...a.pos.map((v, k) => v - b.pos[k])) < r(a) + r(b))
    for (let n = 0; n < 8; n++) {
      let up = 0
      for (const b of under) for (const p of parts.get(a)) for (const q of parts.get(b)) {
        const c = p.contactCollider(q, 0)
        if (c && c.distance < 0 && Math.abs(c.normal1.y) > .7) up = Math.max(up, -c.distance / Math.abs(c.normal1.y))
      }
      if (up < 1e-5) break
      if (a.pos[1] + up - from > most) { a.pos[1] = from; break }
      a.pos[1] += up
      sim.bodies.get(a.id).setTranslation({ x: a.pos[0], y: a.pos[1], z: a.pos[2] }, false); sim.world.propagateModifiedBodyPositionsToColliders()
    }
    sim.bodies.get(a.id).setTranslation({ x: a.pos[0], y: a.pos[1], z: a.pos[2] }, false); sim.world.propagateModifiedBodyPositionsToColliders()
  }
}

// Run a freshly read scene for two seconds. Whatever cannot stand by itself is held in place, since a
// lamp on the ceiling or a chair sunk into the floor would otherwise start the world with a jolt.
export async function settle(scene, assets, tick, seconds = 2) {
  const held = [], hold = (item, why) => { item.dynamic = false; held.push({ name: item.name, why }) }
  const half = i => i.size.map(v => v / 2)
  for (let round = 0; round < 12; round++) {
    const movable = scene.items.filter(i => i.dynamic)
    if (!movable.length) break
    const views = new Map(scene.items.map(o => [o.id, createView(o, assets)])), sim = new Simulation(scene, assets, views)
    const early = new Map(), at = i => { const p = sim.bodies.get(i.id).translation(); return [p.x, p.y, p.z] }
    try {
      if (!round) {
        // Things modelled inside one another would burst apart, and every step would be slow.
        raise(sim, movable, scene.items)
        const deep = sunk(sim, movable, scene.items)
        if (deep.length) { for (const { i, into } of deep) hold(i, 'sunk into ' + into.name); continue }
      }
      const shifted = () => movable.map(i => { const p = at(i), q = new T.Quaternion(...Object.values((({ x, y, z, w }) => ({ x, y, z, w }))(sim.bodies.get(i.id).rotation()))), q0 = new T.Quaternion().setFromEuler(new T.Euler(...i.rot.map(v => v * Math.PI / 180)))
        return { i, turn: assets.get(i.asset)?.round ? 0 : q.angleTo(q0), far: Math.hypot(...p.map((v, k) => v - i.pos[k])) } })
        .filter(m => m.far > Math.max(.02, .12 * Math.max(...m.i.size)) || m.turn > .35)
      let moved = []
      // Stop early where something has already gone. The next round starts without it.
      for (let t = 0; t < seconds * 60 && !moved.length; t++) {
        sim.step()
        if (t === 11) for (const i of movable) early.set(i, i.pos[1] - at(i)[1])
        if (t % 20 === 19) { moved = shifted(); await tick?.(held.length) }
      }
      if (!moved.length) break
      // Free fall for a fifth of a second is 19.6 cm. Hold the lowest of a falling pile. The rest may then stand.
      const falling = moved.filter(m => early.get(m.i) > .15).map(m => m.i)
      const over = (a, b) => [0, 2].every(k => Math.abs(a.pos[k] - b.pos[k]) < half(a)[k] + half(b)[k]) && a.pos[1] > b.pos[1]
      const first = falling.filter(a => !falling.some(b => b !== a && over(a, b)))
      if (first.length) first.forEach(i => hold(i, 'nothing under it'))
      // Then the ones that moved most, since they may have knocked the others.
      else { const most = Math.max(...moved.map(m => m.far + m.turn)); moved.filter(m => round > (movable.length > 24 ? 1 : 7) || m.far + m.turn > .5 * most).forEach(m => hold(m.i, m.turn > .35 ? 'it would tip over' : 'it would slide or jump')) }
    } finally { sim.free() }
  }
  return held
}
