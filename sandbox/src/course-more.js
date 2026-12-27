// More than one film of the same planks. What the second one shows is put together with the first: the same planks, the same ball, only let go somewhere
// else. And before that: which film would teach the most?
import { run } from './course-run.js'
import { EACH, HEAD, begin, build, changeCourse, courseOf, times, under } from './film-course.js'
import { bell, explainBest, random, solve } from './fit.js'

const dot = (a, b) => a[0] * b[0] + a[1] * b[1], sub = (a, b) => [a[0] - b[0], a[1] - b[1]], add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]], mid = a => [...a].sort((x, y) => x - y)[a.length >> 1], EXTRA = 2, NOISE = .5

// What each number may usually be, how small a step tells something about it, and its limits. As in the first fit.
function limits(course, films) {
  const { model, known, z, inside } = course, prior = [[known ? Math.log(known) : z[0], known ? .03 : .3], inside ? [inside === 'hollow' ? .667 : .4, .02] : [z[1] > .54 ? .667 : .4, .05], null, null, model.start.on !== null ? [0, 1] : null, [0, .015], [1, .08], [.6, .2]], size = [1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-5, 1e-4, 1e-4], low = [-Infinity, .3, -Infinity, model.held ? 0 : -Infinity, -Infinity, -.1, .4, .08], high = [Infinity, 1, Infinity, Infinity, Infinity, .1, 1.6, 1.5]
  for (const o of model.S) { prior.push([0, o.loose ? 3 : .8], [0, o.loose && !o.level ? .03 : o.level ? .008 : Math.max(.004, 2 * Math.min(.05, o.sure ?? .004))], [.02, .03], [.45, .3], [0, .4 * model.r + 1]); size.push(1e-3, 1e-5, 1e-5, 1e-4, 1e-3); low.push(-5, -.5, 0, .01, -2 * model.r); high.push(5, .5, .4, .98, 2 * model.r) }
  for (let i = 1; i < films.length; i++) { prior.push(null, null); size.push(1e-3, 1e-3); low.push(-Infinity, 0); high.push(Infinity, Infinity) } return { prior, size, low, high }
}
const place = (model, i) => HEAD + EACH * model.S.length + EXTRA * (i - 1)
// Where the ball is in each picture of film `i`, for one set of numbers.
function played(model, film, i, z, w) { if (!i) return run(w, begin(model, z, w), times(model, z)).at; const k = place(model, i), s = z[k] - w.surfaces[film.on].from; return run(w, { on: film.on, s: Math.max(0, Math.min(w.surfaces[film.on].long, s)), v: 0 }, film.t.map(t => Math.max(0, t - z[k + 1]))).at }

// The ball held somewhere on one of the planks and let go: when it starts to move and from where.
function letGo(list, course) {
  const x = mid(list.slice(0, 5).map(p => p.x)), y = mid(list.slice(0, 5).map(p => p.y)), off = list.findIndex((p, k) => Math.hypot(p.x - x, p.y - y) > 1.2 + .1 * course.r && list.slice(k, k + 4).every(q => Math.hypot(q.x - x, q.y - y) > 1.2)); if (off < 0) return null
  const w = build(course.model, course.z, 0); let best = null; w.surfaces.forEach((q, k) => { const d = sub([x, y], q.a), s = dot(d, q.t), h = Math.abs(dot(d, q.n)); if (s > -8 && s < q.long + 8 && (!best || h < best.h)) best = { h, k, s } }); if (!best || best.h > 8) return null
  const q = w.surfaces[best.k], pull = Math.abs(dot(w.g, q.t)) / (1 + w.turn), first = list[off].i - Math.sqrt(2.4 / Math.max(1e-3, pull)), keep = list.slice(Math.max(0, off - 24)); return { on: best.k, s: q.from + best.s, list: keep, tau: Math.max(0, first - keep[0].i) }
}
// `points`: the second film as the tracker saw it, in the picture of the first one. `added`: planks that were clicked before.
export function learnSecond(got, points, fps, { added = [], draws = 14 } = {}) {
  let { course } = got, z = [...course.z], ways = course.ways.map(w => [...w]), model = { ...course.model, S: course.model.S.map(o => ({ ...o })) }; const list = points.map((p, i) => p && { i: i * course.films[0].fps / fps, x: p.x, y: p.y }).filter(Boolean); if (!course.films[0].fps) throw Error('The first film does not say how fast it is.')
  const insert = (o, five) => { const k = HEAD + EACH * model.S.length; model.S.push(o); z.splice(k, 0, ...five); ways.forEach((w, n) => w.splice(k, 0, 0, 0, five[2] * Math.exp(.6 * Math.sin(5 * n)), Math.max(.08, Math.min(.85, five[3] + .2 * Math.cos(7 * n + 1))), 0)) }, avg = k => model.S.reduce((s, _, i) => s + course.z[HEAD + EACH * i + k], 0) / course.model.S.length, e = avg(3), drag = avg(2)
  for (const p of added) { const s = under(p, model.r), half = s.long / 2, m = add(s.a, s.t, half); insert({ m, t: s.t, n: s.n, lo: -half, hi: half, end: { lo: -half, hi: half }, sure: .006, loose: true, level: Math.abs(s.t[1]) < .01 ? Math.sign(s.t[0]) || 1 : undefined, bounced: 0, rolled: 0 }, [0, 0, drag, e, 0]) }
  // Something else that it runs into, which nobody knew about.
  const own = courseOf(points, fps, [points.findIndex(Boolean), points.findLastIndex(Boolean)], { size: null, slow: null }), here = build(model, z, 0)
  // Where a plank that was only clicked lies exactly, the ball says that lands on it.
  model.S.forEach((k, i) => { if (!k.loose) return; for (const o of own?.S ?? []) { const p = o.hits[0]?.p ?? o.m, d = sub(p, k.m), s = dot(d, k.t); if (Math.abs(dot(d, k.n)) > 14 || s < k.lo - 8 || s > k.hi + 8) continue; const rolled = o.places.length > 8 && o.hi - o.lo > 2.5 * model.r && Math.abs(o.t[0] * k.t[1] - o.t[1] * k.t[0]) < .2; if (rolled) { const f = dot(o.t, k.t) < 0 ? -1 : 1, t = [f * o.t[0], f * o.t[1]], c = dot(sub(k.m, o.m), t); k.m = add(o.m, t, c); k.t = t; k.n = o.n } else k.m = add(k.m, k.n, dot(d, k.n)); break } })
  for (const o of own?.S ?? []) { const m = add(o.m, o.t, (o.lo + o.hi) / 2), near = here.surfaces.some(q => { const d = sub(m, q.a), s = dot(d, q.t); return Math.abs(dot(d, q.n)) < 7 && s > -12 && s < q.long + 12 }); if (!near && dot(o.n, [0, -1]) > .7 && (o.hits.length || o.places.length > 8)) insert({ m: o.m, t: o.t, n: o.n, lo: o.lo, hi: o.hi, end: o.end, sure: o.sure, bounced: o.bounced }, [0, 0, drag, o.bounced ? o.e : e, 0]) }
  const start = letGo(list, { ...course, model, z }); if (!start) throw Error('In this film I do not see the ball being let go on one of the planks.')
  const film = { list: start.list, on: start.on, fps, t: start.list.map(p => p.i - start.list[0].i) }, films = [...course.films, film]; z.push(start.s, start.tau); ways.forEach(w => w.push(start.s, start.tau))
  const L = limits({ ...course, model, z }, films), obs = films.map(f => f.list.flatMap(p => [p.x, p.y])), noise = random(29), n01 = bell(noise)
  const misses = (obs, share = 1) => z => { const w = build(model, z, 0), out = []; for (let i = 0; i < films.length; i++) { const p = played(model, films[i], i, z, w), n = i === films.length - 1 ? Math.max(20, Math.round(share * films[i].list.length)) : films[i].list.length; for (let k = 0; k < n; k++) { const q = p[k]; if (!q || !Number.isFinite(q[0] + q[1])) return null; out.push(Math.max(-80, Math.min(80, q[0] - obs[i][2 * k])), Math.max(-80, Math.min(80, q[1] - obs[i][2 * k + 1]))) } } return out }, options = { ...L, sigma: .6 }
  // How it bounces off what it touches for the first time is not known, so start from several guesses.
  let best = null; const old = course.model.S.length; for (const by of [1, .6, 1.5, .35, 1.9]) { let f = { z: z.map((v, j) => j >= HEAD + EACH * old && j < place(model, 1) && (j - HEAD) % EACH === 3 ? Math.min(.95, v * by) : v) }; for (const share of [.35, .5, .65, .8, 1]) f = explainBest(f.z, misses(obs, share), { ...options, rounds: share < 1 ? 12 : 40 }) ?? f; if (f.e !== undefined && (!best || f.e < best.e)) best = f; if (best?.off < .45) break }
  // Once more from the other ways to explain the first film.
  for (let k = 0; k < Math.min(6, ways.length) && !(best?.off < .6); k++) { let f = { z: ways[k] }; for (const share of [.35, .6, .8, 1]) f = explainBest(f.z, misses(obs, share), { ...options, rounds: share < 1 ? 12 : 40 }) ?? f; if (f.e !== undefined && (!best || f.e < best.e)) best = f }
  globalThis.SHOW?.({ model, films, best, build, played, list });
  if (!best || best.off > 2.5) throw Error('I cannot explain both films with the same planks. Did something move in between?')
  const left = Math.max(.3, Math.min(1.5, best.off)), next = []
  for (let k = 0; k < draws; k++) { const shaken = films.map((f, i) => { let e = [n01(), n01()], was = 0; return f.list.flatMap(p => { const w = Math.exp(-(p.i - was) / 6), q = Math.sqrt(Math.max(0, 1 - w * w)); was = p.i; e = e.map(v => w * v + q * n01()); return [p.x + left * e[0], p.y + left * e[1]] }) }), f = explainBest(best.z, misses(shaken), { ...options, prior: L.prior.map((q, j) => q && [Math.max(L.low[j], Math.min(L.high[j], q[0] + .7 * q[1] * n01())), q[1]]), rounds: 8 }); if (f) next.push(f.z) }
  const now = { ...course, model, z: best.z, ways: next, films }; return { ...got, course: now, world: changeCourse({ course: now }).world, off: best.off / course.px }
}

// How much a film from each of `starts` (places on the first plank, along it) would tell about the questions. Every number of the course is known more or less well. A film
// makes some of them better known, and that makes the answers better known. This works out by how much, before anything is filmed.
export function tellsMost(got, starts, { changes = {}, added = [], W = 640, H = 400, asks = null, seconds = 4 } = {}) {
  const { course } = got, { model, z, films } = course, rate = course.rate, L = limits(course, films), n = HEAD + EACH * model.S.length, extra = added.length * 2, N = n + extra, T = Array.from({ length: Math.round(seconds * 60) }, (_, i) => (i + 1) * rate / 60)
  // Only the numbers of the world count, and those of planks that were clicked: how well it bounces there and how much they hold it back.
  const world = (y, ch) => { const c = changeCourse({ course: { ...course, z: [...y.slice(0, n), ...z.slice(n)] } }, { ...ch, added }).course.world; added.forEach((_, k) => { const q = c.surfaces[model.S.length + k]; q.e = Math.max(.02, Math.min(.95, y[n + 2 * k])); q.drag = Math.max(0, y[n + 2 * k + 1]) }); return c }, zero = changeCourse(got, { added }).course.world, y0 = [...z.slice(0, n), ...added.flatMap((_, k) => [zero.surfaces[model.S.length + k].e, zero.surfaces[model.S.length + k].drag])], step = [...L.size.slice(0, n), ...added.flatMap(() => [1e-3, 1e-4])], room = [...L.prior.slice(0, n).map(p => p ? p[1] : Infinity), ...added.flatMap(() => [.2, .02])]
  const on = model.start.on ?? 0, base = zero.surfaces[on], spot = s => add(base.a, base.t, s)
  // The path from a place, up to where it leaves the picture.
  const path = (y, s, ch) => { const w = world(y, ch), q = w.surfaces[on], at = ch.moved?.[on] ? s : dot(sub(spot(s), q.a), q.t); return run(w, { on, s: Math.max(0, Math.min(q.long, at)), v: 0 }, T).at }, until = p => { const i = p.findIndex(q => q[0] < 0 || q[0] > W || q[1] > H); return i < 0 ? p.length : i }
  // How the path changes with each number. Where a small change makes it go somewhere else altogether, one cannot count on it.
  const slopes = (s, ch) => { const p = path(y0, s, ch), m = until(p), rows = []; for (let j = 0; j < N; j++) { if (j >= 2 && j <= 4) { rows.push(null); continue } const h = Math.min(room[j] * .05, 30 * step[j]), a = [...y0], b = [...y0]; a[j] += h; b[j] -= h; const u = path(a, s, ch), v = path(b, s, ch); rows.push(Array.from({ length: 2 * m }, (_, i) => (u[i >> 1][i & 1] - v[i >> 1][i & 1]) / 2 / h)) } return { rows, m, p } }
  const info = (D, sigma) => { const A = Array.from({ length: N }, () => new Array(N).fill(0)); for (let i = 0; i < D.m * 2; i++) { let far = 0; for (let j = 0; j < N; j++) if (D.rows[j]) far += (D.rows[j][i] * Math.min(room[j], 1e3)) ** 2; const w = 1 / (sigma * sigma + .02 * far); for (let a = 0; a < N; a++) { if (!D.rows[a]) continue; const u = D.rows[a][i] * w; for (let b = a; b < N; b++) if (D.rows[b]) A[a][b] += u * D.rows[b][i] } } for (let a = 0; a < N; a++) for (let b = 0; b < a; b++) A[a][b] = A[b][a]; return A }
  const plus = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j])), seen = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => i === j ? (i >= 2 && i <= 4 ? 1e6 : Number.isFinite(room[i]) ? 1 / room[i] ** 2 : 1e-6) : 0)); let known = seen
  // Pictures that follow each other are off in the same way, so a few of them count as one.
  const SIGMA = 1.1; for (const [i, f] of films.entries()) { const w = zero.surfaces[on], s = i ? z[place(model, i)] - w.from : z[2] - w.from; known = plus(known, info(slopes(s, {}), SIGMA)) }
  const ask = (asks ?? [...[.3, .5, .7, .9].map(u => ({ s: base.long * u, changes: {} }))]).map(q => slopes(q.s, q.changes ?? {})), spread = A => { let sum = 0; const inv = []; for (let k = 0; k < N; k++) { const col = solve(A.map((r, i) => [...r, i === k ? 1 : 0])); if (!col) return Infinity; inv.push(col) } for (const D of ask) { let t = 0; const every = Math.max(1, Math.floor(D.m / 40)); let c = 0; for (let i = 0; i < D.m; i += every) for (const x of [0, 1]) { let v = 0; for (let a = 0; a < N; a++) if (D.rows[a]) for (let b = 0; b < N; b++) if (D.rows[b]) v += D.rows[a][2 * i + x] * inv[b][a] * D.rows[b][2 * i + x]; t += Math.log1p(Math.max(0, v) / 4); c++ } sum += t / Math.max(1, c) } return sum / ask.length }
  const now = spread(known), out = starts.map(s => { const D = slopes(s, {}); return { s, left: spread(plus(known, info(D, SIGMA))) } }); return { now, list: out }
}
