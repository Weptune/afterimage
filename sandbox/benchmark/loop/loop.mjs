// The part of the loop test that is Afterimage. It gets films and nothing else, except the size of the ball and the spot that
// was clicked. One request a line on stdin, one answer a line on stdout. loop.py plays the person and the world.
import { createInterface } from 'node:readline'
import { spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { reach, sayReach } from '../../src/film-aim.js'
import { alongRail, comesTo, getsTo, placeOn } from '../../src/film-track.js'
import { judgeTry, readTry, sayTry, writeDown } from '../../src/film-try.js'
import { lineUp } from '../../src/line-up.js'
import { fromPicture, kindOf, learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { readFilm } from '../../mcp/film.mjs'

await initPhysics()
const first = file => { const r = spawnSync('ffmpeg', ['-v', 'error', '-i', file, '-frames:v', '1', '-vf', 'scale=640:400', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 1e8 }).stdout; return new Uint8ClampedArray(r) }
const films = new Map()
// Places are counted from the middle of the first pixel. The person counts from the edge of the picture.
const centre = o => { for (const k of ['let_go', 'length', 'height', 'book']) if (o[k]) o[k] = o[k].map(q => q + .5); return o }
const jobs = {
  async learn({ film, size, click }) {
    const f = await readFilm(film, { click }), seen = [f.points.findIndex(Boolean), f.points.findLastIndex(Boolean)], judged = kindOf([f.points], seen)
    const got = learnFilm(f.points, f.fps, seen, { size, slow: 1, on: 'track', test: false }), { track } = got, foot = track.rail.at[track.rail.first], end = readTry({ rail: track.rail, size: track.size, px: track.px }, f.points)
    films.set(film, { got, W: f.W, H: f.H, end, points: f.points }); return { judged, end: track.rail.end !== undefined, says: got.says, off: got.off, px: track.px, seen, foot: placeOn(track.rail, foot), from: placeOn(track.rail, track.from[0]), still: end?.still, m: track.m }
  },
  // Where to let it go so that it stops at `spot` (a place in the picture).
  async ask({ film, spot }) {
    const { got, W, H, end } = films.get(film), { v, track } = got, { rail, px } = track, r = reach(v, got, fromPicture(v, spot.map(q => q - .5))), foot = rail.at[rail.first], out = { says: sayReach(v, r), works: r.works, unseen: r.unseen, spread: r.spread, let_go: placeOn(rail, r.answer.s) }
    if (r.works) out.promise = await writeDown({ track, answer: r.answer, goal: r.goal, down: r.down, W, H })
    // What someone with a tape measure would do. Twice as far up the ramp: twice as far out. Or: twice as high above the table.
    if (track.rail.end !== undefined) {
      // Off a table: how far it flies grows with its speed, so with the root of how high it started. Or, by the book: all height becomes speed, for a solid ball.
      const flown = getsTo(rail, track.m, track.from[0], r.down) - rail.end, want = r.goal - rail.end, low = placeOn(rail, foot)[1], high = s => low - placeOn(rail, s)[1], back = need => { let a = foot - 4 * (foot - track.from[0]), b = foot; for (let i = 0; i < 40; i++) { const c = (a + b) / 2; if (high(c) > need) a = c; else b = c } return placeOn(rail, (a + b) / 2) }
      out.length = placeOn(rail, foot - (foot - track.from[0]) * want / flown); out.height = back(high(track.from[0]) * (want / flown) ** 2); out.book = back(7 * want ** 2 / 20 / r.down); return centre(out)
    }
    const far = end.to - foot, want = r.goal - foot, up = s => { const [x, y] = placeOn(rail, s), [X, Y] = placeOn(rail, foot), t = rail.lean?.at(-1) ?? 0; return (Y - y) + (x - X) * 0 }, from = track.from[0], share = want / far
    out.length = placeOn(rail, foot - (foot - from) * share); const need = up(from) * share; let a = foot - 2.5 * (foot - from), b = foot; for (let i = 0; i < 40; i++) { const c = (a + b) / 2; if (up(c) > need) a = c; else b = c } out.height = placeOn(rail, (a + b) / 2); return centre(out)
  },
  async judge({ film, first: was, promise }) {
    const f = await readFilm(film, {}), line = lineUp(first(was), first(film), 640, 400), j = judgeTry(promise, line ? f.points.map(line.back) : f.points)
    return { ...j, lined: !!line, m: line?.m, says: j && sayTry(j) }
  },
}
for await (const text of createInterface({ input: process.stdin })) { let out; try { const { op, ...job } = JSON.parse(text); out = await jobs[op](job) } catch (e) { out = { failed: e.message } } console.log(JSON.stringify(out)) }
