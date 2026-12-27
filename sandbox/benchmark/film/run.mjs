// node benchmark/film/run.mjs TRACKS_FOLDER [--dev] [--out results.json]. See README.md.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { initPhysics } from '../../src/physics.js'
import { Runner, feel, improve, scaleOf, weigh } from '../../src/learn.js'
import { change, curve, freePart, learnVideo, predict, videoWorld } from '../../src/video-world.js'

await initPhysics()
const dir = process.argv[2], dev = process.argv.includes('--dev'), out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : null
const groups = {
  bouncing_ball: { size: .04, on: 'air' }, projectile: { size: .04, on: 'air' }, falling_ball: { size: .04, on: 'air' }, falling_apple: { size: .07, on: 'air' },
  rolling_full_can: { size: .066, shape: 'Can', slow: 8, on: 'surface' }, rolling_empty_can: { size: .066, shape: 'Can', slow: 8, on: 'surface' }, rolling_orange: { size: .07, slow: 8, on: 'surface' },
  Falling_ball_big: { slow: 1, on: 'air', truth: .22 }, Falling_ball_mid: { slow: 1, on: 'air', truth: .14 }, Falling_ball_small: { slow: 1, on: 'air', truth: .08 },
}
const mid = a => [...a].sort((p, q) => p - q)[a.length >> 1], mean = a => a.reduce((n, v) => n + v, 0) / a.length, cm = v => (100 * v).toFixed(1)
const films = readdirSync(dir).filter(f => f.endsWith('.json')).map(f => f.slice(0, -5)).map(name => { const [, group, take] = name.match(/^(.*)[-_](\d+)$/); return { name, group, take: Number(take) } }).filter(f => groups[f.group] && (f.group.startsWith('F') ? f.take <= 3 : f.take <= 2) === dev).sort((a, b) => a.group < b.group ? -1 : a.group > b.group ? 1 : a.take - b.take)
const read = f => JSON.parse(readFileSync(join(dir, f.name + '.json'))), rows = [], whole = {}
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])
for (const f of films) {
  const d = read(f), { truth, ...o } = groups[f.group], row = { ...f }; rows.push(row)
  try {
    const range = freePart(d.points), v = videoWorld(d.points, d.fps, range, { ...o, learnFrom: .5, bottom: d.H }), got = learnVideo(v), p = predict(v, got), raw = predict(v, { world: v.world, vel: v.clip.launch.vel })
    const t = v.times.slice(0, v.learned), cx = curve(t, v.path.slice(0, v.learned).map(q => q[0]), 2), cy = curve(t, v.path.slice(0, v.learned).map(q => q[1]), 2), late = v.path.map((_, i) => i).slice(v.learned)
    row.ahead = late.slice(1).reduce((n, i) => n + dist(v.path[i], v.path[i - 1]), 0); row.learned = mean(late.map(i => dist(p[i - 1], v.path[i]))); row.before = mean(late.map(i => dist(raw[i - 1], v.path[i]))); row.curve = mean(late.map(i => dist([cx.at(v.times[i]), cy.at(v.times[i])], v.path[i])))
    const all = videoWorld(d.points, d.fps, range, { ...o, bottom: d.H }), full = learnVideo(all); whole[f.name] = { v: all, got: full }
    Object.assign(row, { frames: range[1] - range[0] + 1, size: all.size, slow: all.slow, hits: all.hits.length, slope: all.slope, spread: full.world.items[0].spread ?? null, bounce: full.world.items[0].bounce, says: full.says, fit: full.off, truth })
  } catch (e) { row.failed = e.message }
}
// The same things rolling again. Only how fast it goes at the start is taken from the new film's first 10 pictures.
const again = []
for (const a of films) for (const b of films) {
  const A = whole[a.name], B = whole[b.name]; if (!A || !B || a === b || !/_can$/.test(a.group) || !/_can$/.test(b.group)) continue
  const same = a.group === b.group, spread = same ? A.got.world.items[0].spread : b.group.includes('empty') ? 2 : .05
  // The world of the first film: its ramp and its can. From the new film only the first 10 places, to know how fast it left.
  const base = structuredClone(A.got.world), from = base.items[0].pos, seen = B.v.path.map(q => q.map((x, k) => x - B.v.path[0][k] + from[k])), first = curve(B.v.times.slice(0, 10), seen.slice(0, 10).map(q => q[0]), 1), rise = curve(B.v.times.slice(0, 10), seen.slice(0, 10).map(q => q[1]), 1); base.items[0].spread = spread
  const clip = weigh(base, { ...B.v.clip, launch: { body: 0, vel: [first.slope(0), rise.slope(0), 0] }, times: B.v.times.slice(1, 10), tracks: [seen.slice(1, 10)] }), ctx = { runner: new Runner(new Map()), base, clips: [clip], thrown: 0, S: scaleOf(base, clip) }
  const start = feel(ctx, improve(ctx, [{ kind: 'start', p: [0, 0, 0] }], 1, 10)).cause[0].p, vel = clip.launch.vel.map((x, k) => x + start[k])
  const off = spread => { const w = structuredClone(base); w.items[0].spread = spread; const p = predict(B.v, { world: w, vel }); return seen.slice(10).map((q, i) => dist(p[i + 9], q)) }
  const good = off(spread), other = same ? null : off(A.got.world.items[0].spread)
  again.push({ from: a.name, to: b.name, same, ahead: dist(B.v.path.at(-1), B.v.path[10]), end: good.at(-1), mean: mean(good), unchanged: other?.at(-1) })
}
for (const r of rows) console.log(r.failed ? `${r.name}: FAILED ${r.failed}` : `${r.name}: ahead ${cm(r.ahead)} cm | learned ${cm(r.learned)} before ${cm(r.before)} curve ${cm(r.curve)} | ${cm(r.size)} cm wide${r.truth ? ' (really ' + cm(r.truth) + ')' : ''}, slowed ${r.slow.toFixed(1)}, ${r.hits} bounces${r.spread ? ', spread ' + r.spread.toFixed(2) : ''} | ${r.says.join(' ')}`)
console.log('\n1. Second half from the first half: median error in cm (share of the path still to come)')
for (const g of [...new Set(rows.map(r => r.group)), 'all']) { const s = rows.filter(r => !r.failed && (g === 'all' || r.group === g)); if (s.length) console.log(`  ${g.padEnd(18)} ${String(s.length).padStart(3)} films  learned ${cm(mid(s.map(r => r.learned)))} (${(100 * mid(s.map(r => r.learned / r.ahead))).toFixed(1)}%)  before ${cm(mid(s.map(r => r.before)))} (${(100 * mid(s.map(r => r.before / r.ahead))).toFixed(1)}%)  curve ${cm(mid(s.map(r => r.curve)))} (${(100 * mid(s.map(r => r.curve / r.ahead))).toFixed(1)}%)  better than before in ${s.filter(r => r.learned < r.before).length}, than the curve in ${s.filter(r => r.learned < r.curve).length}`) }
console.log('2. Width of the IRIS balls'); for (const g of ['big', 'mid', 'small']) { const s = rows.filter(r => !r.failed && r.group === 'Falling_ball_' + g); if (s.length) console.log(`  ${g}: median ${cm(mid(s.map(r => r.size)))} cm, really ${cm(s[0].truth)}; all ${s.map(r => cm(r.size)).join(' ')}`) }
console.log('3. How it rolls (1 is solid, 2 a tube, near 0 a full can)'); for (const g of ['rolling_full_can', 'rolling_orange', 'rolling_empty_can']) console.log(`  ${g}: ${rows.filter(r => !r.failed && r.group === g).map(r => r.spread.toFixed(2)).join(' ')}`)
for (const same of [true, false]) { const s = again.filter(r => r.same === same); if (s.length) console.log(`${same ? '4. Another film of the same can' : '5. What if it were the other can'}: ${s.length} pairs, off at the end by median ${cm(mid(s.map(r => r.end)))} cm of ${cm(mid(s.map(r => r.ahead)))} cm${same ? '' : `; without the change ${cm(mid(s.map(r => r.unchanged)))} cm`}`) }
console.log('Failed:', rows.filter(r => r.failed).length, 'of', rows.length); if (out) writeFileSync(out, JSON.stringify({ rows, again }, null, 1))
