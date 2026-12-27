// node benchmark/film/cans.mjs FILMS_FOLDER TRACKS_FOLDER [--out cans.json]. What if it were the other can? Everything about the ramp, the scale and
// the can comes from film A. Of film B the program gets exactly ten pictures, really cut off there, and one click. They only say
// where the can starts and how fast. The clock is the one of the camera: 240 pictures a second, none put back in.
import { spawnSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { initPhysics } from '../../src/physics.js'
import { chase } from '../../src/chase.js'
import { Runner, feel, improve, scaleOf, weigh } from '../../src/learn.js'
import { freePart, fromPicture, learnVideo, predict, toPicture, videoWorld } from '../../src/video-world.js'

await initPhysics()
const [films, tracks] = process.argv.slice(2), out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : null, FIRST = 10, W = 640
const middle = a => { const s = [...a].sort((p, q) => p - q), n = s.length >> 1; return s.length % 2 ? s[n] : (s[n - 1] + s[n]) / 2 }, cuts = JSON.parse(readFileSync(new URL('./cuts.json', import.meta.url)))
const names = Object.keys(cuts).filter(n => /_can-/.test(n)), whole = {}, begin = {}
for (const n of names) {
  const d = JSON.parse(readFileSync(join(tracks, n + '.json'))), range = freePart(d.points), v = videoWorld(d.points, 30, range, { size: .066, shape: 'Can', slow: 8, on: 'surface', bottom: d.H }); whole[n] = { v, got: learnVideo(v), points: d.points, last: range[1] }
  // The place to click is where the can is in the fifth picture.
  const p = d.points[4] ?? d.points.find(Boolean), S = W * d.H * 4, raw = spawnSync('ffmpeg', ['-v', 'error', '-i', join(films, n + '.mp4'), '-frames:v', String(FIRST), '-vf', `scale=${W}:${d.H}`, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 1e9 }).stdout
  const [g] = await chase(async i => new Uint8ClampedArray(raw.buffer, raw.byteOffset + i * S, S), FIRST, W, d.H, [{ i: 4, x: Math.round(p.x), y: Math.round(p.y) }]); begin[n] = g.points
}
const rows = []
for (const a of names) for (const b of names) {
  if (a === b) continue
  const kind = n => /empty/.test(n) ? 'empty' : 'full', same = kind(a) === kind(b), A = whole[a], seen = begin[b].map((p, i) => p && { i, q: fromPicture(A.v, [p.x, p.y]) }).filter(Boolean); if (seen.length < 6) { rows.push({ from: a, to: b, failed: true }); continue }
  const rate = A.v.rate, t = seen.map(s => (s.i - seen[0].i) / rate), world = structuredClone(A.got.world), can = world.items[0], tilt = A.v.slope * Math.PI / 180, along = [Math.cos(tilt), Math.sin(tilt)], on = A.v.world.items[0].pos
  // The can stays on the ramp of film A. Only how far along it is comes from B.
  const far = seen.map(s => (s.q[0] - on[0]) * along[0] + (s.q[1] - on[1]) * along[1]), place = s => [on[0] + s * along[0], on[1] + s * along[1], 0], m = t.reduce((x, y) => x + y, 0) / t.length, f = far.reduce((x, y) => x + y, 0) / far.length
  const ask = spread => {
    const w = structuredClone(world); w.items[0].spread = spread
    // Start and speed that explain the ten places best, rolling as this can does: along the ramp it speeds up evenly.
    const pull = 9.81 * Math.abs(Math.sin(tilt)) / (1 + (spread === undefined ? .5 : spread / 2)) * -Math.sign(tilt), z = far.map((x, k) => x - .5 * pull * t[k] ** 2), zm = z.reduce((x, y) => x + y, 0) / z.length, v = t.reduce((s, x, k) => s + (x - m) * (z[k] - zm), 0) / t.reduce((s, x) => s + (x - m) ** 2, 0), s0 = zm - v * m
    w.items[0].pos = place(s0); const vel = [v * along[0], v * along[1], 0], times = []; for (let i = seen[0].i + 1; i <= whole[b].last; i++) times.push((i - seen[0].i) / rate)
    const p = predict({ ...A.v, clip: { ...A.v.clip, launch: { body: 0, vel } } }, { world: w, vel }, times), e = p.map((q, k) => { const r = whole[b].points[seen[0].i + 1 + k], [x, y] = toPicture(A.v, q); return r && Math.hypot(r.x - x, r.y - y) / A.v.px }), left = e.slice(FIRST - 1 - seen[0].i).filter(x => x !== null && x !== undefined); return { end: left.at(-1), mean: left.reduce((x, y) => x + y, 0) / left.length }
  }
  const learned = A.got.world.items[0].spread, told = same ? learned : kind(b) === 'empty' ? 2 : .05, r = whole[b].points, q = r[whole[b].last] ?? r.findLast(Boolean), p = r[FIRST - 1] ?? r.find(Boolean)
  rows.push({ from: a, to: b, same, ahead: Math.hypot(q.x - p.x, q.y - p.y) / A.v.px, changed: ask(told), as_it_was: same ? undefined : ask(learned) })
}
for (const same of [false, true]) { const s = rows.filter(r => !r.failed && r.same === same), cm = v => (100 * v).toFixed(1); console.log(`${same ? 'Another film of the same can' : 'What if it were the other can'}: ${s.length} pairs from ${names.length} films. At the end off by median ${cm(middle(s.map(r => r.changed.end)))} cm (worst ${cm(Math.max(...s.map(r => r.changed.end)))}) of ${cm(middle(s.map(r => r.ahead)))} cm${same ? '' : `. Without the change ${cm(middle(s.map(r => r.as_it_was.end)))} cm. Closer with the change in ${s.filter(r => r.changed.end < r.as_it_was.end).length}`}`)
  for (const r of s) if (!same) console.log(`  ${r.from} -> ${r.to}: ${cm(r.changed.end)} cm, without the change ${cm(r.as_it_was.end)}`) }
console.log('Failed:', rows.filter(r => r.failed).length); if (out) writeFileSync(out, JSON.stringify(rows, null, 1))
