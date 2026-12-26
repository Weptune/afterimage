// Afterimage learns a course from one film and says what happens from four other places on the first plank. It gets the film and the width of
// the ball. The real runs come from MuJoCo and are only used to score.  node benchmark/course/score.mjs FOLDER [seed ...]
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { runCourse, changeCourse, nameOf } from '../../src/film-course.js'
import { kindOf, learnFilm, halves } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { readFilm } from '../../mcp/film.mjs'
await initPhysics()
const [dir, ...only] = process.argv.slice(2), seeds = only.length ? only : readdirSync(dir).filter(f => /^\d+\.json$/.test(f)).map(f => f.slice(0, -5)).sort((a, b) => a - b), mid = a => [...a].sort((x, y) => x - y)[a.length >> 1], rows = []
for (const seed of seeds) {
  const { c, truth, trials, scale } = JSON.parse(readFileSync(`${dir}/${seed}.json`)), row = { seed: Number(seed), fps: c.fps, planks: c.planks.length - 1, tries: [] }, t0 = performance.now()
  try {
    const f = await readFilm(`${dir}/${seed}.mp4`, { half: (p, o) => { const seen = [p.findIndex(Boolean), p.findLastIndex(Boolean)]; return halves([p, ...o], seen) } }), seen = [f.points.findIndex(Boolean), f.points.findLastIndex(Boolean)], miss = f.points.map((p, i) => p && truth[i] ? Math.hypot(p.x + .5 - truth[i][0], p.y + .5 - truth[i][1]) : NaN).filter(Number.isFinite)
    row.track = mid(miss); row.worst = Math.max(...miss); row.kind = kindOf([f.points], seen)
    const got = learnFilm(f.points, f.fps, seen, { size: c.size, slow: 1, on: 'course', test: only.length > 0, prefix: f.prefix, cut: f.cut, scene: { empty: f.empty, W: f.W, H: f.H } }), { course } = got, w = changeCourse(got).course.world; row.fit = got.off * course.px; row.scale = course.px / scale; row.surfaces = w.surfaces.length
    if (only.length) console.log(got.says.join(' '), got.v.notes.join(' '), w.surfaces.map((s, k) => `${nameOf(course, k)} ${s.a.map(Math.round)}-${s.b.map(Math.round)} e ${s.e.toFixed(2)} d ${s.drag.toFixed(3)}`).join(' | '), got.test && (got.test.failed ?? [got.test.after?.mean, got.test.mean, got.test.off].join(' ')))
    const on = w.surfaces[course.model.start.on ?? 0]
    for (const t of trials) {
      // As long as the ball is in the picture.
      const end = t.path.findIndex(p => p[1] < 4 || p[1] > 636 || p[2] > 396), real = end < 0 ? t.path : t.path.slice(0, end), at = (real[0][1] - .5 - on.a[0]) * on.t[0] + (real[0][2] - .5 - on.a[1]) * on.t[1], [path] = runCourse(changeCourse(got, { at }), real.map(p => p[0])), px = course.px, there = path.map(([x, y]) => [course.view.x + x * px, course.view.y + (course.view.high - y) * px]), off = there.map((p, i) => Math.hypot(p[0] + .5 - real[i][1], p[1] + .5 - real[i][2]) / scale), bad = off.findIndex(v => v > .03)
      row.tries.push({ share: t.share, mean: off.reduce((a, b) => a + b) / off.length, end: off.at(-1), until: real[bad < 0 ? real.length - 1 : bad][0], whole: real.at(-1)[0], all: bad < 0 })
    }
  } catch (e) { row.failed = e.message; if (only.length) console.log(e.stack) }
  row.ms = Math.round(performance.now() - t0); rows.push(row); console.log(seed, row.fps + 'fps', row.planks + ' planks', row.kind, row.failed ?? `track ${row.track.toFixed(2)} worst ${row.worst.toFixed(1)} fit ${row.fit.toFixed(2)} px scale ${row.scale.toFixed(3)} things ${row.surfaces} | cm off ${row.tries.map(q => (100 * q.mean).toFixed(1) + (q.all ? '' : `(${q.until.toFixed(1)}/${q.whole.toFixed(1)}s)`)).join(' ')}`, row.ms + ' ms')
}
const all = rows.flatMap(r => r.tries); if (all.length) console.log(`films ${rows.length}, not learned ${rows.filter(r => r.failed).length}, tries ${all.length}: mean off median ${(100 * mid(all.map(q => q.mean))).toFixed(2)} cm, end off median ${(100 * mid(all.map(q => q.end))).toFixed(1)} cm, within 3 cm the whole way ${all.filter(q => q.all).length}`)
if (!only.length) writeFileSync(`${dir}/score.json`, JSON.stringify(rows))
