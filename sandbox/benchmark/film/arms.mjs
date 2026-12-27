// node benchmark/film/arms.mjs TRACKS_FOLDER [--out arms.json]. Real double pendulums. Only the last arm is followed.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { armWorld, learnArms, learnFilmArms, runArms } from '../../src/film-arms.js'

const dir = process.argv[2], out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : null, slow = 4, rows = [], pairs = []
const films = readdirSync(dir).filter(f => /^double_pendulum-\d+\.json$/.test(f)).map(f => ({ name: f.slice(0, -5), ...JSON.parse(readFileSync(join(dir, f))) })), cm = v => (100 * v).toFixed(1)
// Without learning: two even bars of the same stuff, as large as in the picture, nothing that rubs, and the best start for that.
function plain(f, pace) {
  const v = armWorld(f.points, f.fps, [0, f.n - 1], { slow, learnFrom: .5 }), { g, long, wide } = v, l2 = g.r + long / 2 + wide / 2, r2 = l2 / 2 - wide / 2, I = l2 * l2 / 12 + r2 * r2, m = (g.L + wide) / l2, G = pace * g.L
  const known = [(m * ((g.L + wide) ** 2 / 12 + g.L ** 2 / 4) + g.L ** 2) / I, g.L * r2 / I, G * (m * g.L / 2 + g.L) / I, G * r2 / I].map(Math.log).concat([0, 0, 0, 0, 0]), B = learnArms(v, { known, hold: true, draws: 0 }), { rate, px, high, L, r } = B.arms, t = v.used.map(q => (q.i - v.start) / rate), p = runArms(B.world, t)[0], e = v.used.map((q, i) => Math.hypot((q.p[0] - g.x) / px - p[i][0], high - (q.p[1] - g.y) / px - p[i][1])), N = v.learned, lost = e.findIndex((x, i) => i >= N && x > .25 * (L + r))
  return (lost < 0 ? t.at(-1) : t[lost]) - t[N - 1]
}
for (const f of films) {
  const { arms, off, test: c } = learnFilmArms(f.points, f.fps, [0, f.n - 1], { slow }), r = { film: f.name, first: arms.L, last: arms.r + arms.half, off, sure: c.sure, kept: c.kept, unseen: c.unseen, mean: c.mean, whole: c.whole, plain: plain(f, arms.m[3] / arms.m[1]) }; rows.push(r)
  console.log(`${f.name}: arms ${cm(r.first)} and ${cm(r.last)} cm | second half: stayed within a quarter of its reach for ${r.kept.toFixed(2)} of ${r.unseen.toFixed(2)} s, had expected ${r.sure.toFixed(2)} s, without learning ${r.plain.toFixed(2)} s | off ${cm(r.whole)} cm on average over all of it`)
}
// What was learned from one film, asked about another one that was let go differently. From that one only the beginning.
for (const a of films) for (const b of films) if (a !== b) {
  const read = (f, o) => armWorld(f.points, f.fps, [0, f.n - 1], { slow, ...o }), one = read(a), A = learnArms(one, { draws: 0 })
  for (const share of [.15]) {
    const v = read(b, { learnFrom: share, like: { g: one.g, z: A.cause } }), B = learnArms(v, { known: A.cause, hold: true }), { rate, px, high, L, r } = B.arms, t = v.used.map(q => (q.i - v.start) / rate), p = runArms(B.world, t)[0]
    const e = v.used.map((q, i) => Math.hypot((q.p[0] - v.g.x) / px - p[i][0], high - (q.p[1] - v.g.y) / px - p[i][1])), N = v.learned, lost = e.findIndex((x, i) => i >= N && x > .25 * (L + r)), row = { from: a.name, to: b.name, seen: t[N - 1], sure: B.ahead, kept: (lost < 0 ? t.at(-1) : t[lost]) - t[N - 1], left: t.at(-1) - t[N - 1] }; pairs.push(row)
    console.log(`${a.name} → ${b.name}: saw ${row.seen.toFixed(2)} s of it, then right for ${row.kept.toFixed(2)} of ${row.left.toFixed(2)} s, had expected ${row.sure.toFixed(2)} s`)
  }
}
if (out) writeFileSync(out, JSON.stringify({ rows, pairs }, null, 1))
