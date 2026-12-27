// node benchmark/film/aim.mjs TRACKS_FOLDER [--out aim.json]. The question the other way round, checked with real films. Learn from one film
// of two steel balls. Then ask how fast the first has to be so that the second gets to where it really was at the end of another
// film. The answer is compared with a speed that was measured without any model: a straight line or a parabola through the places
// of the first ball in that film before it touches the second, in pixels for each picture. From that film the program gets
// where both balls are in the first picture, and the last place and time of the second.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { initPhysics } from '../../src/physics.js'
import { filmWorld, learnMore } from '../../src/film-worlds.js'
import { reach } from '../../src/film-aim.js'
import { curve } from '../../src/video-world.js'

await initPhysics()
const dir = process.argv[2], out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : null, median = a => { const s = [...a].sort((p, q) => p - q), n = s.length >> 1; return s.length % 2 ? s[n] : (s[n - 1] + s[n]) / 2 }
const films = readdirSync(dir).filter(f => /^collision.*json$/.test(f)).map(f => ({ name: f.slice(0, -5), group: f.replace(/-\d+\.json/, '') }))
for (const f of films) {
  const d = JSON.parse(readFileSync(join(dir, f.name + '.json'))); f.fps = d.fps * 8; f.v = filmWorld(d.tracks, d.fps, [0, d.n - 1], 'meet', { size: /small_hits/.test(f.group) ? .008 : .012, slow: 8 }); f.got = learnMore(f.v)
  // Nothing but places: when the second ball begins to move, they touch.
  const [a, b] = d.tracks, first = f.v.frames[0], at = b.slice(first, first + 8).filter(Boolean), x0 = median(at.map(p => p.x)), touch = b.findIndex((p, i) => i > first && p && Math.abs(p.x - x0) > 1.5 && b.slice(i, i + 5).every(q => !q || Math.abs(q.x - x0) > 1.2)), use = []; for (let i = first; i < touch - 3; i++) if (a[i]) use.push(i)
  const t = use.map(i => (i - first) / f.fps), x = use.map(i => a[i].x), fit = curve(t, x, use.length > 40 ? 2 : 1); let last = -1; b.forEach((p, i) => { if (p) last = i })
  Object.assign(f, { speed: fit.slope(0), scatter: fit.off, pictures: use.length, start: [fit.at(0), x0], end: [b[last].x, (last - first) / f.fps] })
}
const rows = []
for (const A of films) for (const B of films) {
  if (A === B || A.group !== B.group) continue
  // What the balls are like comes from A, where they lie at first from B. Everything else stays in the world of A.
  const px = A.v.px, own = A.got.world.items[0].vel[0], dx = B.start[0], place = x => (x - dx) / px, put = world => { const w = structuredClone(world), base = w.items[0].pos[0]; w.items.forEach((o, i) => { if (o.dynamic) { o.pos[0] = base + place(B.start[i]); o.vel = [i ? 0 : own, 0, 0]; o.spin = [0, 0, i ? 0 : -own / (o.size[0] / 2)] } }); return { w, base } }
  const ask = world => { const { w, base } = put(world), spot = [base + place(B.end[0]), w.items[1].pos[1], 0], path = [[base + place(B.start[1]), w.items[1].pos[1], 0]], r = reach({ ...A.v, paths: [[w.items[0].pos], path], path: [w.items[0].pos] }, { world: w, vel: [0, 0, 0] }, spot, { time: B.end[1] }); return r.changes.speed * own * px }
  const plain = structuredClone(A.v.world); plain.systems.pushes = []; const r = { from: A.name, to: B.name, measured: B.speed, pictures: B.pictures, scatter: B.scatter, found: ask(A.got.world), plain: ask(plain) }; rows.push(r)
  console.log(`${r.from} -> ${r.to}: measured ${r.measured.toFixed(0)} pixels/s, worked out ${r.found.toFixed(0)}, without learning ${r.plain.toFixed(0)}`)
}
const off = (k, s = rows) => s.map(r => Math.abs(r[k] / r.measured - 1)), pc = v => (100 * v).toFixed(0) + '%', each = [...new Set(rows.map(r => r.to))].map(n => rows.filter(r => r.to === n))
console.log(`${rows.length} pairs of ${films.length} films. Off by median ${pc(median(off('found')))} (worst ${pc(Math.max(...off('found')))}), without learning ${pc(median(off('plain')))}, closer after learning in ${rows.filter(r => Math.abs(r.found - r.measured) < Math.abs(r.plain - r.measured)).length}`)
console.log(`Each film asked about counted once (${each.length}): off by median ${pc(median(each.map(s => median(off('found', s)))))}, without learning ${pc(median(each.map(s => median(off('plain', s)))))}. By group: ${[...new Set(films.map(f => f.group))].map(g => `${g} ${pc(median(off('found', rows.filter(r => r.from.startsWith(g)))))}`).join(', ')}`)
if (out) writeFileSync(out, JSON.stringify(rows, null, 1))
