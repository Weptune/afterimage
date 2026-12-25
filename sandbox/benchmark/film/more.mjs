// node benchmark/film/more.mjs TRACKS_FOLDER [--dev] [--out more.json]. Things on strings and springs, and two that collide.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { initPhysics } from '../../src/physics.js'
import { KINDS, Runner, feel, improve, withCause } from '../../src/learn.js'
import { filmWorld, kindOf, learnMore, runMore } from '../../src/film-worlds.js'

await initPhysics()
const dir = process.argv[2], dev = process.argv.includes('--dev'), out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : null
// What the program is told about each group. `string` is what the makers of the film measured, and it is not told.
const groups = {
  Pendulum_pendulum_20: { slow: 1, string: .5 }, Pendulum_pendulum_45: { slow: 1, string: .5 }, Pendulum_pendulum_90: { slow: 1, string: .5 },
  Two_Moving_Pendulum_One_Static_pendulum_20: { slow: 1, string: .5 }, Two_Moving_Pendulum_One_Static_pendulum_45: { slow: 1, string: .5 }, Two_Moving_Pendulum_One_Static_pendulum_90: { slow: 1, string: .5 },
  Two_Moving_Pendulums_pendulum_20: { slow: 1, string: .5 }, Two_Moving_Pendulums_pendulum_45: { slow: 1, string: .5 }, Two_Moving_Pendulums_pendulum_90: { slow: 1, string: .5 },
  holonomic_pendulum: { size: .03 }, spring: { size: .03, slow: 8, shape: 'Box' },
  collision_big_hits_small: { size: .012, slow: 8 }, collision_equal: { size: .012, slow: 8 }, collision_small_hits_big: { size: .008, slow: 8 },
}
const DEV = { holonomic_pendulum: n => n < 6, spring: n => n < 3, collision_big_hits_small: n => n < 2, collision_equal: n => n < 1, collision_small_hits_big: n => n < 2 }
const mid = a => [...a].sort((p, q) => p - q)[a.length >> 1], mean = a => a.reduce((n, v) => n + v, 0) / a.length, mm = v => (1000 * v).toFixed(1), dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])
const films = readdirSync(dir).filter(f => f.endsWith('.json')).map(f => f.slice(0, -5)).map(name => { const [, group, take] = name.match(/^(.*)[-_](\d+)$/); return { name, group, take: Number(take) } }).filter(f => groups[f.group] && (DEV[f.group] ?? (n => n < 4))(f.take) === dev)
const open = f => { const d = JSON.parse(readFileSync(join(dir, f.name + '.json'))), range = [0, Math.min(d.n, 900) - 1]; return { ...d, range, kind: kindOf(d.tracks, range) } }
const errors = (v, p) => v.paths.flatMap((path, n) => path.flatMap((q, i) => q && i >= v.learned ? [dist(q, p[n][i - 1])] : []))
const rows = [], whole = {}
for (const f of films) {
  const row = { ...f }; rows.push(row)
  try {
    const d = open(f), { string, ...o } = groups[f.group]; row.kind = d.kind; if (!d.kind) throw Error('not recognised')
    const v = filmWorld(d.tracks, d.fps, d.range, d.kind, { ...o, learnFrom: .5 }), before = withCause(v.world, v.cause, 0), plain = runMore(v, before), was = errors(v, plain)
    // The other way to go on: do again what it did in the last whole swing of the part that was seen.
    let again = null; if (v.swings && !v.two) { const T = Math.round(v.rate / v.swings), path = v.paths[0]; again = mean(path.flatMap((q, i) => { if (!q || i < v.learned) return []; const k = i - T * Math.ceil((i - v.learned + 1) / T); return path[k] ? [dist(q, path[k])] : [] })) }
    const got = learnMore(v), now = errors(v, runMore(v, got.world)), scale = v.wide ?? 1
    row.ahead = Math.max(...v.paths.map(p => { const s = p.slice(v.learned).filter(Boolean); return s.slice(1).reduce((n, q, i) => n + dist(q, s[i]), 0) }))
    Object.assign(row, { frames: v.frames.length, learned: mean(now), most: Math.max(...now), before: mean(was) * scale, again: again && again * scale, seconds: v.times.at(-1) - v.times[v.learned - 1] })
    const all = filmWorld(d.tracks, d.fps, d.range, d.kind, o), full = learnMore(all, { known: got.cause }); whole[f.name] = { v: all, got: full, d, o }
    Object.assign(row, { strings: all.hang?.map(h => h.length), truth: string, slow: all.slow, swings: all.swings, ratio: all.two && full.cause.some(c => c.kind === 'weight') ? full.world.items[0].mass / full.world.items[1].mass : null, bounce: full.world.items[0].bounce, fit: full.off, says: full.says })
  } catch (e) { row.failed = e.message }
  const r = row; console.log(r.failed ? `${r.name}: FAILED ${r.failed}` : `${r.name}: ${r.kind}, ${r.seconds.toFixed(1)} s and ${(100 * r.ahead).toFixed(0)} cm ahead | off ${mm(r.learned)} mm, most ${mm(r.most)}, before learning ${mm(r.before)}${r.again ? `, last swing again ${mm(r.again)}` : ''}${r.strings ? ` | strings ${r.strings.map(s => (100 * s).toFixed(1)).join(' ')} cm` : ''}${r.ratio ? ` | first/second weight ${r.ratio.toFixed(2)}, bounce ${r.bounce.toFixed(2)}` : ''}`)
}

// Another film with the same things. What they are like comes from film A. From film B only how it starts.
function carry(A, B, { swap = false } = {}) {
  const from = A.got.world, { d, o } = B, v = filmWorld(d.tracks, d.fps, d.range, d.kind, o), world = structuredClone(v.world), two = v.paths.length > 1
  const pick = n => A.v.paths.length > 1 ? from.items[swap ? 1 - n : n] : from.items[0], hung = v.kind === 'swing'
  if (hung) { const L = n => from.systems.links[A.v.paths.length > 1 && swap ? 1 - n : A.v.paths.length > 1 ? n : 0].length; world.systems.links.forEach((l, n) => { l.length = L(n) }); v.cause[0].data = { hang: v.hang.map((h, n) => ({ ...h, length: L(n) })) } }
  for (let n = 0; n < v.paths.length; n++) { const p = pick(n); world.items[n].mass = p.mass; world.items[n].bounce = p.bounce; world.items[n].size = p.size }
  world.systems.pushes = from.systems.pushes.map((p, k) => p.only ? { ...p, only: [world.items[swap ? 1 - k : k].id] } : p)
  // For things on strings everything is compared as places on the arc of film A's string.
  const seen = v.paths.map((path, n) => path.map(q => { if (!q || !hung) return q; const h = v.hang[n], a = Math.atan2(q[0] - h.hook[0], h.hook[1] - q[1]), L = world.systems.links[n].length; return [h.hook[0] + L * Math.sin(a), h.hook[1] - L * Math.cos(a), 0] }))
  const first = hung ? 12 : Math.max(12, (v.touch ?? 60) - v.frames[0] - 3), sigma = .001, clip = { own: true, times: v.times.slice(1, first), bodies: v.clip.bodies, tracks: seen.map(p => p.slice(1, first)), sigma }, tol = clip.tracks.map(t => t.map(() => sigma)), ctx = { runner: new Runner(new Map()), edges: true, base: world, clips: [{ ...clip, tol }], thrown: 0, S: { m: 1, a: 1, r: 1, N: 1, k: 1 } }
  // Strings go on for long. Five seconds after the start is far enough to tell.
  const last = hung ? v.times.findIndex(t => t > 5) + 1 || v.times.length + 1 : v.times.length + 1
  const start = feel(ctx, improve(ctx, [v.cause[0]], 1, 12)).cause, after = w => { const p = runMore(v, w); return mean(seen.flatMap((path, n) => path.flatMap((q, i) => q && i >= Math.max(first, v.touch ? v.touch - v.frames[0] : 0) && i < last ? [dist(q, p[n][i - 1])] : []))) }
  const right = withCause(world, start, 0), flat = structuredClone(right); if (two) { flat.items[1].mass = flat.items[0].mass; for (const i of [0, 1]) flat.items[i].bounce = 1 }
  const S = seen.map(p => p.slice(first, last).filter(Boolean)), ahead = Math.max(...S.map(s => s.slice(1).reduce((n, q, i) => n + dist(q, s[i]), 0)))
  return { off: after(right), guess: two ? after(flat) : null, ahead }
}
const pairs = [], ask = (title, a, b, options) => { const list = []; for (const A of films.filter(f => a.test(f.group) && whole[f.name])) for (const B of films.filter(f => b.test(f.group) && whole[f.name] && f !== A)) { try { list.push({ title, from: A.name, to: B.name, ...carry(whole[A.name], whole[B.name], options) }) } catch (e) { list.push({ title, from: A.name, to: B.name, failed: e.message }) } } pairs.push(...list); const ok = list.filter(p => !p.failed); if (ok.length) console.log(`${title}: ${ok.length} pairs, off by median ${mm(mid(ok.map(p => p.off)))} mm on average over ${(100 * mid(ok.map(p => p.ahead))).toFixed(0)} cm${ok[0].guess === null ? '' : `; equal weights and a perfect bounce ${mm(mid(ok.map(p => p.guess)))} mm, worse in ${ok.filter(p => p.guess > p.off).length}`}${list.length > ok.length ? `; ${list.length - ok.length} failed` : ''}`) }

console.log('\n1. Second half from the first half, medians')
const families = { 'One thing on a string (IRIS)': /^Pendulum/, 'A ball on a rod (Morpheus)': /^holo/, 'A weight on a spring': /^spring/, 'Two on strings, one let go': /One_Static/, 'Two on strings, both let go': /Pendulums/, 'Two on a ruler': /^collision/ }
for (const [name, g] of Object.entries(families)) { const all = rows.filter(r => g.test(r.group)), s = all.filter(r => !r.failed); if (s.length) console.log(`  ${name}: ${s.length} of ${all.length} films, off ${mm(mid(s.map(r => r.learned)))} mm over ${(100 * mid(s.map(r => r.ahead))).toFixed(0)} cm (${(100 * mid(s.map(r => r.learned / r.ahead))).toFixed(1)}%), before learning ${mm(mid(s.map(r => r.before)))}${s[0].again ? `, last swing again ${mm(mid(s.map(r => r.again)))} (better than that in ${s.filter(r => r.learned < r.again).length})` : ''}, better than before in ${s.filter(r => r.learned < r.before).length}`) }
console.log('2. How long the strings are, really 50 cm to the ball'); for (const [name, g] of Object.entries(families)) { const s = rows.filter(r => !r.failed && r.truth && g.test(r.group)).flatMap(r => r.strings); if (s.length) console.log(`  ${name}: median ${(100 * mid(s)).toFixed(1)} cm, from ${(100 * Math.min(...s)).toFixed(1)} to ${(100 * Math.max(...s)).toFixed(1)}`) }
console.log('3. How many times as heavy the first is'); for (const g of Object.keys(groups)) { const s = rows.filter(r => !r.failed && r.group === g && r.ratio); if (s.length) console.log(`  ${g}: ${s.map(r => r.ratio.toFixed(2)).join(' ')}`) }
console.log('4. Other films of the same things')
ask('Let go from 45 degrees, asked about 20 and 90', /^Pendulum_pendulum_45/, /^Pendulum_pendulum_(20|90)/); ask('One was let go. What if both were', /One_Static/, /Pendulums/); ask('Both were let go. What if only one was', /Pendulums/, /One_Static/)
ask('The big one hit the small one. What if the small one hits the big one', /big_hits_small/, /small_hits_big/, { swap: true }); ask('The other way round', /small_hits_big/, /big_hits_small/, { swap: true })
console.log('Failed:', rows.filter(r => r.failed).length, 'of', rows.length); if (out) writeFileSync(out, JSON.stringify({ rows, pairs }, null, 1))
