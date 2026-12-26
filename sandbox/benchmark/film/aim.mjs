// node benchmark/film/aim.mjs TRACKS_FOLDER. The question the other way round, checked with real films: learn from one film of
// two steel balls, then ask how fast the first has to be so that the second gets to where it really got in another film.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { initPhysics } from '../../src/physics.js'
import { filmWorld, learnMore } from '../../src/film-worlds.js'
import { reach } from '../../src/film-aim.js'

await initPhysics()
const dir = process.argv[2], mid = a => [...a].sort((p, q) => p - q)[a.length >> 1], films = readdirSync(dir).filter(f => /^collision.*json$/.test(f)).map(f => ({ name: f.slice(0, -5), group: f.replace(/-\d+\.json/, '') }))
for (const f of films) { const d = JSON.parse(readFileSync(join(dir, f.name + '.json'))); f.v = filmWorld(d.tracks, d.fps, [0, d.n - 1], 'meet', { size: /small_hits/.test(f.group) ? .008 : .012, slow: 8 }); f.got = learnMore(f.v); f.speed = f.got.world.items[0].vel[0] }
const rows = []
for (const A of films) for (const B of films) {
  if (A === B || A.group !== B.group) continue
  // What the balls are like comes from A, where they lie at first from B.
  const put = world => { const w = structuredClone(world); B.v.world.items.forEach((o, i) => { if (o.dynamic) { w.items[i].pos[0] = o.pos[0]; w.items[i].vel = [i ? 0 : A.speed, 0, 0]; w.items[i].spin = [0, 0, i ? 0 : -A.speed / (w.items[i].size[0] / 2)] } }); return w }
  const last = B.v.paths[1].findLastIndex(Boolean), spot = B.v.paths[1][last], time = B.v.times[last], ask = world => reach({ ...A.v, paths: B.v.paths, path: B.v.path }, { world: put(world), vel: [0, 0, 0] }, spot, { time }).changes.speed * A.speed
  const plain = structuredClone(A.v.world); plain.systems.pushes = []; const r = { from: A.name, to: B.name, real: B.speed, found: ask(A.got.world), plain: ask(plain) }; rows.push(r)
  console.log(`${r.from} -> ${r.to}: really ${(100 * r.real).toFixed(1)} cm/s, worked out ${(100 * r.found).toFixed(1)}, without learning ${(100 * r.plain).toFixed(1)}`)
}
const off = k => rows.map(r => Math.abs(r[k] / r.real - 1)); console.log(`${rows.length} pairs. Off by median ${(100 * mid(off('found'))).toFixed(0)}% (worst ${(100 * Math.max(...off('found'))).toFixed(0)}%), without learning ${(100 * mid(off('plain'))).toFixed(0)}%, closer after learning in ${rows.filter(r => Math.abs(r.found - r.real) < Math.abs(r.plain - r.real)).length}`)
