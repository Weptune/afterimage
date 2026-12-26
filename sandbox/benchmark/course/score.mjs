// Afterimage learns a course from one film. Then it says what happens from other places, and when a plank is somewhere else. It gets the film, the width
// of the ball, one click on each plank that the ball never touched, and how the plank was moved. The real runs come from MuJoCo and only score.
// node benchmark/course/score.mjs FOLDER [seed ...]      With KEEP=1 the tracks are kept in the folder and used again.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, nameOf, plankAt, runCourse, sureFor, topOf } from '../../src/film-course.js'
import { halves, kindOf, learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { readFilm } from '../../mcp/film.mjs'
await initPhysics()
const [dir, ...only] = process.argv.slice(2), seeds = only.length ? only : readdirSync(dir).filter(f => /^\d+\.json$/.test(f)).map(f => f.slice(0, -5)).sort((a, b) => a - b), mid = a => a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : NaN, rows = [], near = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])
async function open(seed) {
  const file = `${dir}/${seed}`; if (process.env.KEEP && existsSync(file + '.track')) return { ...JSON.parse(readFileSync(file + '.track')), empty: new Uint8ClampedArray(readFileSync(file + '.raw')) }
  const { points, fps, W, H, empty, prefix, cut } = await readFilm(file + '.mp4', { half: process.env.BLIND ? (p, o) => halves([p, ...o], [p.findIndex(Boolean), p.findLastIndex(Boolean)]) : null }); if (process.env.KEEP) { writeFileSync(file + '.track', JSON.stringify({ points, fps, W, H, prefix, cut })); writeFileSync(file + '.raw', Buffer.from(empty)) } return { points, fps, W, H, empty, prefix, cut }
}
for (const seed of seeds) {
  const { c, truth, questions, planks, clicks, scale } = JSON.parse(readFileSync(`${dir}/${seed}.json`)), row = { seed: Number(seed), fps: c.fps, planks: c.planks.length - 1, tries: [] }; let t0 = performance.now()
  try {
    const f = await open(seed), seen = [f.points.findIndex(Boolean), f.points.findLastIndex(Boolean)], miss = f.points.map((p, i) => p && truth[i] ? Math.hypot(p.x + .5 - truth[i][0], p.y + .5 - truth[i][1]) : NaN).filter(Number.isFinite); row.track = mid(miss); row.kind = kindOf([f.points], seen); row.follow = Math.round(performance.now() - t0); t0 = performance.now()
    const got = learnFilm(f.points, f.fps, seen, { size: c.size, slow: 1, on: 'course', test: !!process.env.BLIND, prefix: f.prefix, cut: f.cut, scene: { empty: f.empty, W: f.W, H: f.H } }), { course } = got, w = changeCourse(got).course.world; row.ms = Math.round(performance.now() - t0); row.fit = got.off * course.px; row.scale = course.px / scale; row.things = w.surfaces.length; row.notes = got.v.notes
    // Which of the planks does it know? The others are clicked, once each.
    const tops = w.surfaces.map(s => topOf(course, s)), at = p => p.map(v => v - .5), same = planks.map(([a, b]) => { const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]), i = w.surfaces.findIndex((s, k) => { if (s.long > f.W) return false; const [p, q] = tops[k], u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2, d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long; return d < 9 && u > -.2 && u < 1.2 }); return i < 0 ? null : i }), added = [], lost = []
    planks.forEach((_, k) => { if (same[k] !== null) return; const p = plankAt(f.empty, f.W, f.H, course.r, at(clicks[k])); if (p) { same[k] = w.surfaces.length + added.length; added.push(p) } else lost.push(k) }); row.clicked = added.length; row.lost = lost.length
    if (only.length) console.log(got.says.join(' '), got.v.notes.join(' '), '\n' + w.surfaces.map((s, k) => `${nameOf(course, k)} ${tops[k].map(p => p.map(Math.round)).join(' - ')} e ${s.e.toFixed(2)} d ${s.drag.toFixed(3)}`).join('\n'), '\ntrue', planks.map(p => p.map(q => q.map(Math.round)).join(' - ')).join(' | '), 'clicked', added.map(p => [p.a, p.b].map(q => q.map(Math.round)).join(' - ')).join(' | '))
    if (only.length && got.test) console.log('blind', got.test.failed ?? `off ${(100 * got.test.mean).toFixed(1)} cm over ${(100 * got.test.ahead).toFixed(0)} cm`); if (got.test) row.blind = got.test.failed ?? { mean: got.test.mean, ahead: got.test.ahead }
    const ask = (q, changes) => {
      // As long as the ball is in the picture.
      const end = q.path.findIndex(p => p[1] < 4 || p[1] > 636 || p[2] > 396), real = end < 0 ? q.path : q.path.slice(0, end), here = changeCourse(got, changes).course.world.surfaces[course.model.start.on ?? 0], s = q.kind === 'start' ? (real[0][1] - .5 - here.a[0]) * here.t[0] + (real[0][2] - .5 - here.a[1]) * here.t[1] : null, before = s === null ? (course.start - 14) / c.fps : 0, now = changeCourse(got, { ...changes, at: s }), /* it was let go in picture 14; where the ball was seen only later, the learned run begins later */ [path] = runCourse(now, real.map(p => Math.max(0, p[0] - before))), off = path.map(([x, y], i) => near([course.view.x + x * course.px + .5, course.view.y + (course.view.high - y) * course.px + .5], real[i].slice(1)) / scale), bad = off.findIndex(v => v > .03)
      return { mean: off.reduce((a, b) => a + b) / off.length, sure: Math.min(real.at(-1)[0], sureFor(got, { ...changes, at: s })), before, kept: bad < 0 ? Infinity : real[bad][0], end: off.at(-1), until: real[bad < 0 ? real.length - 1 : bad][0], whole: real.at(-1)[0], all: bad < 0, far: real.slice(1).reduce((n, p, i) => n + near(p.slice(1), real[i].slice(1)), 0) / scale }
    }
    for (const q of questions) {
      if (q.kind === 'start') { row.tries.push({ kind: 'untold', ...ask(q, {}) }, { kind: 'start', ...ask(q, { added }) }); continue }
      const k = same[q.plank]; if (k === null) { row.tries.push({ kind: 'moved', all: false, mean: 1, end: 1, lost: true }); continue }
      const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length], flip = near(mine.a, at(q.old[0])) > near(mine.a, at(q.old[1])), [i, j] = flip ? [1, 0] : [0, 1], to = { a: mine.a.map((v, n) => v + q.new[i][n] - q.old[i][n]), b: mine.b.map((v, n) => v + q.new[j][n] - q.old[j][n]) }
      const now = k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }; row.tries.push({ kind: 'moved', plank: q.plank, ...ask(q, now), stay: ask(q, { added }).mean })
    }
  } catch (e) { row.failed = e.message; for (const q of questions) for (const kind of q.kind === 'start' ? ['untold', 'start'] : ['moved']) row.tries.push({ kind, failed: true, all: false, mean: Infinity, end: Infinity }); if (only.length) console.log(e.stack) }
  const show = kind => row.tries.filter(q => q.kind === kind).map(q => q.failed || q.lost ? '-' : (100 * q.mean).toFixed(1) + (q.all ? '' : `(${q.until.toFixed(1)}/${q.whole.toFixed(1)}s)`)).join(' ')
  rows.push(row); console.log(seed, row.fps + 'fps', row.planks + 'p', row.kind, row.failed ?? `track ${row.track.toFixed(2)} fit ${row.fit.toFixed(2)} px, clicked ${row.clicked}${row.lost ? ' lost ' + row.lost : ''} | start ${show('start')} | moved ${show('moved')}`)
}
const all = rows.flatMap(r => r.tries)
for (const [kind, text] of [['untold', 'let go elsewhere, no clicks'], ['start', 'let go elsewhere'], ['moved', 'plank moved']]) { const q = all.filter(t => t.kind === kind), ok = q.filter(t => Number.isFinite(t.mean)); if (q.length) console.log(`${text}: ${q.length} asked, ${q.length - ok.length} no answer, mean off median ${(100 * mid(q.map(t => t.mean))).toFixed(2)} cm, within 3 cm all the way ${q.filter(t => t.all).length}${kind === 'moved' ? `, if nothing had been moved ${(100 * mid(ok.filter(t => t.stay !== undefined).map(t => t.stay))).toFixed(1)} cm` : ''}`) }
for (const kind of ['start', 'moved']) { const q = all.filter(t => t.kind === kind && t.sure !== undefined), whole = q.filter(t => t.sure >= t.whole - .02); console.log(`${kind}: sure to the end ${whole.length}, of these right ${whole.filter(t => t.all).length}; the prediction held for as long as it was sure ${q.filter(t => t.kept >= t.sure).length} of ${q.length}; sure for ${(100 * q.reduce((s, t) => s + t.sure, 0) / q.reduce((s, t) => s + t.whole, 0)).toFixed(0)}% of the time, really right for ${(100 * q.reduce((s, t) => s + Math.min(t.kept, t.whole), 0) / q.reduce((s, t) => s + t.whole, 0)).toFixed(0)}%`) }
if (!only.length) writeFileSync(`${dir}/score.json`, JSON.stringify(rows))
