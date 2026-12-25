import * as T from 'three'
import { Simulation } from './runtime.js'
import { createView } from './world.js'

// Run a freshly read scene for two seconds. Whatever cannot stand by itself is held in place, since a
// lamp on the ceiling or a chair sunk into the floor would otherwise start the world with a jolt.
export function settle(scene, assets, seconds = 2) {
  const held = [], hold = (item, why) => { item.dynamic = false; held.push({ name: item.name, why }) }
  const half = i => i.size.map(v => v / 2)
  for (let round = 0; round < 12; round++) {
    const movable = scene.items.filter(i => i.dynamic)
    if (!movable.length) break
    const views = new Map(scene.items.map(o => [o.id, createView(o, assets)])), sim = new Simulation(scene, assets, views)
    const early = new Map(), at = i => { const p = sim.bodies.get(i.id).translation(); return [p.x, p.y, p.z] }
    try {
      const shifted = () => movable.map(i => { const p = at(i), q = new T.Quaternion(...Object.values((({ x, y, z, w }) => ({ x, y, z, w }))(sim.bodies.get(i.id).rotation()))), q0 = new T.Quaternion().setFromEuler(new T.Euler(...i.rot.map(v => v * Math.PI / 180)))
        return { i, turn: assets.get(i.asset)?.round ? 0 : q.angleTo(q0), far: Math.hypot(...p.map((v, k) => v - i.pos[k])) } })
        .filter(m => m.far > Math.max(.02, .12 * Math.max(...m.i.size)) || m.turn > .35)
      let moved = []
      // Stop early where something has already gone. The next round starts without it.
      for (let t = 0; t < seconds * 60 && !moved.length; t++) {
        sim.step()
        if (t === 11) for (const i of movable) early.set(i, i.pos[1] - at(i)[1])
        if (t % 20 === 19) moved = shifted()
      }
      if (!moved.length) break
      // Free fall for a fifth of a second is 19.6 cm. Hold the lowest of a falling pile. The rest may then stand.
      const falling = moved.filter(m => early.get(m.i) > .15).map(m => m.i)
      const over = (a, b) => [0, 2].every(k => Math.abs(a.pos[k] - b.pos[k]) < half(a)[k] + half(b)[k]) && a.pos[1] > b.pos[1]
      const first = falling.filter(a => !falling.some(b => b !== a && over(a, b)))
      if (first.length) first.forEach(i => hold(i, 'nothing under it'))
      // Then the ones that moved most, since they may have knocked the others.
      else { const most = Math.max(...moved.map(m => m.far + m.turn)); moved.filter(m => round > 7 || m.far + m.turn > .5 * most).forEach(m => hold(m.i, m.turn > .35 ? 'it would tip over' : 'it would slide or jump')) }
    } finally { sim.free() }
  }
  return held
}
