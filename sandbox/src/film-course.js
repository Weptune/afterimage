// A film of one ball on a course of planks, tables and floors. Reads the course from the path, then fits everything together: where the
// planks lie, how they hold the ball back, how it bounces off each, how hard it is pulled. After that it can be let go anywhere on
// it, or the planks can be moved.
import { run, surface } from './course-run.js'
import { merged, pullOf, readCourse, stretches, without } from './course-read.js'
import { bell, explainBest, random } from './fit.js'
import { emptySystems } from './systems.js'
import { make } from './world.js'

const G = 9.81, dot = (a, b) => a[0] * b[0] + a[1] * b[1], sub = (a, b) => [a[0] - b[0], a[1] - b[1]], add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]], len = a => Math.hypot(a[0], a[1])
const mid = a => { const s = [...a].filter(Number.isFinite).sort((x, y) => x - y); return s[s.length >> 1] }

// Everything that is fitted, as a list of numbers: the pull, how the ball is filled, how it starts (three), how crooked the camera is, how well
// it is gripped in a knock (two), and five numbers for each surface.
export const HEAD = 8, EACH = 5
export function build(c, z, wider = 0) {
  const g = [Math.exp(z[0]) * Math.sin(z[5]), Math.exp(z[0]) * Math.cos(z[5])], S = c.S.map((o, k) => {
    const [h, w, drag, e, end] = z.slice(HEAD + EACH * k, HEAD + EACH * (k + 1)), t = o.level ? [o.level * Math.cos(z[5] - w), -o.level * Math.sin(z[5] - w)] : [o.t[0] * Math.cos(w) - o.t[1] * Math.sin(w), o.t[0] * Math.sin(w) + o.t[1] * Math.cos(w)], m = add(o.m, o.n, h), lo = o.end?.lo !== undefined ? o.end.lo + end : o.lo - (o.more ?? 25) - wider, hi = o.end?.hi !== undefined ? o.end.hi + end : o.hi + (o.more ?? 25) + wider
    return surface(add(m, t, lo), add(m, t, hi), o.n, { drag, e, lo: 0, hi: 0, next: null, prev: null, from: lo, tip: [o.end?.lo !== undefined, o.end?.hi !== undefined] })
  })
  // Surfaces that go on into each other meet where they cross.
  for (const { a, b } of c.links) { const p = S[a], q = S[b], D = p.t[0] * q.t[1] - p.t[1] * q.t[0]; if (Math.abs(D) < 1e-6) continue; const w = sub(q.a, p.a), s = (w[0] * q.t[1] - w[1] * q.t[0]) / D, x = add(p.a, p.t, s), u = dot(sub(x, q.a), q.t), pHi = s > p.long / 2, qLo = u < q.long / 2; if (pHi) { p.long = s; p.next = b } else { p.from += s; p.a = x; p.long -= s; p.prev = b } if (qLo) { q.from += u; q.a = x; q.long -= u; q.prev = a } else { q.long = u; q.next = a } }
  return { surfaces: S, g, r: c.r, turn: z[1], bite: z[6], grip: z[7] }
}
export function begin(c, z, world) { return c.start.on !== null ? { on: c.start.on, s: z[2] - world.surfaces[c.start.on].from, v: c.held ? 0 : z[3] } : { p: [z[2], z[3]], v: [c.start.v[0], z[4]] } }
export const times = (c, z) => c.held ? c.t.map(t => Math.max(0, t - z[3])) : c.t

export function courseOf(points, fps, [from, to], more = {}) {
  const c = readAll(points, fps, [from, to], more); if (!c || isCourse(c)) return c
  // Near the edge of the picture, or in somebody's hand, the end of a film often makes no sense. Then what comes before may.
  const ends = c.joints.map(q => Math.floor(q.t)).filter(t => t > from + .55 * (to - from)).reverse().slice(0, 4); for (const t of ends) { const d = readAll(points, fps, [from, t - 1], more); if (isCourse(d)) return { ...d, cut: t, until: more.until ?? to } } return c
}
function readAll(points, fps, [from, to], more = {}) {
  const { size = null, slow = null, until = null, look = null } = more;
  let list = []; for (let i = from; i <= to; i++) if (points[i]) list.push({ i, x: points[i].x, y: points[i].y }); if (list.length < 20) return null; const r = mid(points.slice(from, to + 1).filter(Boolean).map(p => p.r))
  // Held at first?
  const x0 = mid(list.slice(0, 5).map(p => p.x)), y0 = mid(list.slice(0, 5).map(p => p.y)), off = list.findIndex((p, k) => Math.hypot(p.x - x0, p.y - y0) > 1.2 + .1 * r && list.slice(k, k + 4).every(q => Math.hypot(q.x - x0, q.y - y0) > 1.2)), held = off > 4, all = list; if (held) list = list.slice(Math.max(0, off - 1))
  const rate = slow ? fps * slow : null, known = size && rate ? G * (2 * r / size) / rate ** 2 : null, seen = pullOf(list), rough = known && seen && Math.abs(seen / known - 1) < .2 ? seen : known ?? seen; if (!rough) return null
  // One percent too little pull is several pixels in a long fall. The right one needs the fewest pieces to explain the film.
  let g = rough, least = Infinity; for (let k = -8; k <= 8; k++) { const q = rough * (1 + .01 * k), { cost } = stretches(list, [0, q], {}); if (cost < least - 1e-6) { least = cost; g = q } }
  // Several ways to read it. Which one is right shows when everything is put together.
  const reads = []; for (const least of [3, 6]) for (const ends of [true, false]) for (const join of [1, 2.2, .5]) for (const same of [true, false]) { const q = readCourse(list, [0, g], r, { join, same, ends, least }), key = q.parts.map(p => p.on).join() + '|' + q.S.map(o => o.hits.map(h => h.from).join()).join(';') + '|' + q.parts.length; if (q.parts[0] && !reads.some(o => o.key === key)) reads.push({ ...q, key }) }
  if (!reads.length) return null; const read = reads[0], first = read.parts[0]
  return { ...read, reads, list: held ? all.slice(Math.max(0, off - 24)) : list, r, g, known, held, rest: [x0, y0], first, size, slow, rate, fps, look, inside: more.inside ?? null, middle: more.W ? more.W / 2 : 320, until: until ?? to }
}
// Is this a course at all, and not a throw or a slide? It has rolled somewhere, touched at least two things, and either flown far enough to
// be sure of it or rolled over two that do not lie in one line.
export const isCourse = c => { if (!c) return false; const roll = c.parts.filter(p => p.kind === 'roll' && p.on !== null && p.line), air = c.parts.filter(p => p.kind === 'air'), n = c.parts.reduce((s, p) => s + p.n, 0), all = c.list.length; const flown = air.some(p => c.g * p.n * p.n / 8 > Math.max(2.5, .15 * c.r)), far = c.S.filter(o => o.places.length > 7 && o.hi - o.lo > 2 * c.r), bent = far.some(o => far.some(q => Math.abs(o.t[0] * q.t[1] - o.t[1] * q.t[0]) > .12))
  return roll.length > 0 && (flown || bent) && c.S.length > (flown ? 0 : 1) && c.S.length < 9 && c.odd < 4 + .05 * n && c.S.every(o => dot(o.n, [0, -1]) > .3) && c.parts.length < 26 }

export function learnCourse(c, { draws = 14, tell = () => {} } = {}) {
  // A quick look at each way to read it, and then the best one properly. Every surface has to earn its place.
  // In the picture it can be seen which knocks were on the same plank, so that comes first.
  const known = new Map(), look = c.look && (o => { const key = [...o.m, ...o.t, o.lo, o.hi, o.places?.length].map(v => Math.round(50 * v)).join(); if (!known.has(key)) known.set(key, c.look(o)); return known.get(key) })
  const seen = q => { for (let again = true; again;) { again = false; const L = q.S.map(o => { const v = look(o); return v && { ...v, m: v.turned?.m ?? o.m, t: v.turned?.t ?? o.t, n: v.turned?.n ?? o.n } })
    for (let a = 0; a < L.length && !again; a++) for (let b = a + 1; b < L.length && !again; b++) { // Where it only turned round or lay for a moment, the direction says nothing: it belongs to the plank it lies on.
      { const [i, j] = q.S[a].hi - q.S[a].lo > q.S[b].hi - q.S[b].lo ? [a, b] : [b, a], o = q.S[j], P = L[i]; if (P && o.hi - o.lo < 3.5 * c.r) { const d = sub(add(o.m, o.t, (o.lo + o.hi) / 2), P.m), s = dot(d, P.t); if (Math.abs(dot(d, P.n)) < 2.5 && s > P.lo && s < P.hi) { q = merged(q, Math.min(i, j), Math.max(i, j)); again = true; continue } } }
      const p = L[a], w = L[b]; if (!p || !w) continue; const d = sub(w.m, p.m), s = dot(d, p.t), far = Math.abs(dot(d, p.n)); if (Math.abs(p.t[0] * w.t[1] - p.t[1] * w.t[0]) < .035 && far < 3 + .012 * Math.abs(s) && s > p.lo - 8 && s < p.hi + 8) { q = merged(q, a, b); again = true } } }
    // Planks that it only ran into with their end.
    for (const w of q.tips ?? []) { const near = q.S.some((o, i) => { const v = look(o), m = v?.turned?.m ?? o.m, t = v?.turned?.t ?? o.t, n = v?.turned?.n ?? o.n; return [o.end?.lo ?? v?.lo, o.end?.hi ?? v?.hi].some(s => s !== undefined && Math.hypot(m[0] + s * t[0] - c.r * n[0] - w.e[0], m[1] + s * t[1] - c.r * n[1] - w.e[1]) < 12) }); if (near || !c.look.end) continue; const v = c.look.end(w); if (v) q = { ...q, S: [...q.S, { m: v.m, t: v.t, n: v.n, lo: v.lo + 4, hi: v.hi - 4, end: { lo: v.lo, hi: v.hi }, sure: .02, places: [], hits: [], e: .45, bounced: 0 }] } } return q }
  if (look) { const more = c.reads.map(seen), key = q => q.parts.map(p => p.on).join() + '|' + q.S.map(o => o.hits.map(h => h.from).join()).join(';'), all = [...more, ...c.reads]; c = { ...c, look, reads: all.filter((q, i) => all.findIndex(p => key(p) === key(q)) === i) } }
  const n = c.reads.length, rate = q => { try { const f = fitCourse({ ...c, ...q, g: c.g, first: q.parts[0], ends: look }, { draws: 0 }); return { q, e: f.e + 14 * q.S.length, off: f.off } } catch { return { q, e: Infinity } } }
  let tried = c.reads.map((q, i) => { tell({ part: .2 * (i + 1) / n }); return rate(q) }).sort((a, b) => a.e - b.e)
  // Two that lie in one line may be one.
  for (let round = 0; round < 4; round++) {
    const more = []; for (const { q } of tried.slice(0, 2)) q.S.forEach((o, k) => { if (o.places.length < 8 && k !== q.parts[0].on && q.S.length > 1) more.push(rate(without(q, k))) })
    for (const { q } of tried.slice(0, 2)) for (let a = 0; a < q.S.length; a++) for (let b = a + 1; b < q.S.length; b++) { const o = q.S[a], w = q.S[b], long = o.hi - o.lo >= w.hi - w.lo ? o : w, d = Math.abs(dot(sub(w.m, o.m), long.n)), far = Math.abs(dot(sub(w.m, o.m), long.t)); if (d < 5 + .25 * far && Math.abs(o.t[0] * w.t[1] - o.t[1] * w.t[0]) < .35) more.push(rate(merged(q, a, b))) }
    const was = tried[0].e; tried = [...tried, ...more].sort((a, b) => a.e - b.e).slice(0, 6); tell({ part: .2 + .05 * round }); if (!(tried[0].e < was - .5)) break
  }
  // The quick look can be wrong about which is best when none is good yet.
  const hard = (q, draws) => fitCourse({ ...c, ...q, g: c.g, first: q.parts[0], ends: c.look }, { draws, hard: true, tell: p => tell({ part: .4 + .6 * p.part }) }); let { q } = tried[0]
  if (!(tried[0].off < .6)) { let best = null; for (const o of tried.slice(0, 4)) { try { const f = hard(o.q, 0), e = f.e + 14 * o.q.S.length; if (!best || e < best.e) best = { e, q: o.q }; if (f.off < .6) break } catch {} } q = best?.q ?? q }
  return hard(q, draws)
}
function fitCourse(c, { draws, tell = () => {}, hard = false }) {
  const S = c.S.map(o => ({ m: o.m, t: o.t, n: o.n, lo: o.lo, hi: o.hi, end: o.end, sure: o.sure, bounced: o.bounced, rolled: o.places.length, places: o.places, hits: o.hits })), links = []
  // How far a plank goes on beyond where the ball touched it can often be seen in the picture.
  // What is seen of a plank is its front edge, a little nearer to the camera than the line the ball rolls on, so it looks a little larger, away from the
  // middle of the picture. How much shows at an end off which the ball rolled: there both are known.
  const seen = c.ends ? S.map(o => c.ends(o)) : [], shift = seen.flatMap((q, k) => { const o = S[k]; if (!q || q.turned || o.end === undefined) return []; return ['lo', 'hi'].filter((key, i) => o.end[key] !== undefined && q[key] !== undefined && !q.border[i] && Math.abs(q[key] - o.end[key]) < 22).map(key => { const x = o.m[0] + o.t[0] * o.end[key] - c.middle, y = o.m[0] + o.t[0] * q[key] - c.middle; return Math.abs(x) > 40 ? y / x - 1 : NaN }) }).filter(Number.isFinite), nearer = Math.max(0, Math.min(.09, shift.length ? mid(shift) : .035)), true1 = (o, s) => { const x = o.m[0] + o.t[0] * s - c.middle; return s - x * nearer / (1 + nearer) / (o.t[0] || 1) }
  if (c.ends) S.forEach((o, k) => { let q = seen[k]; if (!q) return; if (q.turned) { const at = p => dot(sub(p, q.turned.m), q.turned.t), move = v => v === undefined ? v : at(add(o.m, o.t, v)), end = o.end && { lo: move(o.end.lo), hi: move(o.end.hi) }, [lo, hi] = [move(o.lo), move(o.hi)]; Object.assign(o, q.turned, { lo, hi, end }) } if (!q.border[0] && !q.exact) q = { ...q, lo: true1(o, q.lo) }; if (!q.border[1] && !q.exact) q = { ...q, hi: true1(o, q.hi) }; if (o.end?.lo === undefined && q.lo !== undefined) o.end = { ...o.end, lo: Math.min(o.lo, q.lo) }; if (o.end?.hi === undefined && q.hi !== undefined) o.end = { ...o.end, hi: Math.max(o.hi, q.hi) }; o.looked = true })
  // A table and a floor are level, and which way that is, the falling says.
  const floor = Math.max(...S.map(o => o.m[1])), rolledOff = c.S.map(o => o.end); S.forEach((o, k) => { if (c.ends && Math.abs(o.t[1]) < .06 && o.m[1] > floor - 6) { /* Below everything, a table or the floor goes on, unless the ball was seen to fall off it. */ if (rolledOff[k]?.lo === undefined) o.end = { ...o.end, lo: Math.min(o.end?.lo ?? 0, o.lo - 2000) }; if (rolledOff[k]?.hi === undefined) o.end = { ...o.end, hi: Math.max(o.end?.hi ?? 0, o.hi + 2000) } } if (Math.abs(o.t[1]) < .06 && (o.across || o.m[1] > floor - 6 && o.hi - o.lo > 3 * c.r) && o.sure > .002) o.level = o.t[0] < 0 ? -1 : 1 })
  // The front of a plank is nearer to the camera than the line the ball rolls on, so it looks a little longer than it is. Where the ball went past, there is none.
  if (c.ends) S.forEach(o => { if (!o.end) return; for (let k = 1; k < c.list.length; k++) { const a = c.list[k - 1], b = c.list[k], d = p => dot(sub([p.x, p.y], o.m), o.n), s = p => dot(sub([p.x, p.y], o.m), o.t), da = d(a), db = d(b); if (b.i - a.i > 3 || !(da > 0 && db <= 0)) continue; /* Really through, not only a little too low in a knock. */ let deep = 0; for (let j = k; j < c.list.length && d(c.list[j]) <= 0; j++) deep = Math.min(deep, d(c.list[j])); if (deep > -c.r) continue; const at = s(a) + (s(b) - s(a)) * da / (da - db); if (at > o.hi + .6 * c.r && at < o.end.hi + 1) o.end.hi = Math.max(o.hi, at - 1); if (at < o.lo - .6 * c.r && at > o.end.lo - 1) o.end.lo = Math.min(o.lo, at + 1) }
    // Nor does the ball go through the end of it. Where it touched the end it stays just as near.
    for (const [key, way, last] of [['hi', 1, o.hi], ['lo', -1, o.lo]]) if (o.end[key] !== undefined) for (const p of c.list) { const s = (dot(sub([p.x, p.y], o.m), o.t) - o.end[key]) * way, h = dot(sub([p.x, p.y], o.m), o.n) + c.r; if (h > .9 * c.r || h <= -c.r || s < -.5 * c.r || s >= c.r) continue; const need = Math.sqrt(c.r * c.r - h * h) - s; if (need > 0) o.end[key] = way > 0 ? Math.max(last, o.end[key] - need) : Math.min(last, o.end[key] + need) } })
  S.forEach(o => { delete o.places; delete o.hits })
  c.S.forEach((o, a) => { for (const l of o.link ?? []) if (!links.some(q => q.a === a && q.b === l.to || q.b === a && q.a === l.to)) links.push({ a, b: l.to }) })
  const on = c.first.kind === 'roll' ? c.first.on ?? null : null, o = on !== null ? S[on] : null, t0 = c.list[0].i, model = { S, links, r: c.r, held: c.held && on !== null, start: { on }, t: c.list.map(p => p.i - t0) }, obs = c.list.flatMap(p => [p.x, p.y]), g = c.g
  const s0 = o ? dot(sub(c.held ? c.rest : [c.list[0].x, c.list[0].y], o.m), o.t) : 0, v0 = o ? dot(c.first.fit.v, o.t) : 0; if (!o) model.start.v = [...c.first.fit.v]
  // When was it let go? It must have been a little before it was seen to move.
  const gone = c.held ? c.list.findIndex(p => Math.hypot(p.x - c.rest[0], p.y - c.rest[1]) > 1.2 + .1 * c.r) : 0, slide = o ? Math.abs(g * o.t[1]) / 1.4 : g, tau = c.held ? Math.max(0, model.t[Math.max(0, gone)] - Math.sqrt(2.4 / Math.max(1e-3, slide))) : 0
  const z = [Math.log(g), .42, ...o ? [s0, model.held ? tau : v0, 0] : [c.list[0].x, c.list[0].y, c.first.fit.v[1]], 0, 1, .6], prior = [[Math.log(c.known ?? g), c.known ? .03 : .3], [.45, .12], null, null, o ? [0, 1] : null, [0, .015], [1, .08], [.6, .2]], size = [1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-5, 1e-4, 1e-4], low = [-Infinity, .3, -Infinity, model.held ? 0 : -Infinity, -Infinity, -.1, .4, .08], high = [Infinity, 1, Infinity, Infinity, Infinity, .1, 1.6, 1.5]
  S.forEach((q, k) => {
    // How it holds the ball back shows in how its speed changes there.
    const drags = c.parts.filter(p => p.on === k && p.kind === 'roll' && p.line && p.n > 8).map(p => { const way = Math.sign(dot(p.fit.v, q.t) + dot(p.fit.a, q.t) * p.n / 2) || 1; return [(g * q.t[1] / 1.42 - dot(p.fit.a, q.t)) * way / (g * Math.abs(q.n[1]) / 1.42), p.n] }), drag = drags.length ? drags.reduce((s, [d, n]) => s + d * n, 0) / drags.reduce((s, [, n]) => s + n, 0) : .02
    z.push(0, 0, Math.max(.001, Math.min(.25, drag)), Math.max(.03, Math.min(.9, q.bounced ? c.S[k].e : .35)), 0); prior.push([0, .8], [0, q.level ? .008 : Math.max(.004, 2 * q.sure)], [.02, .03], [.45, .3], [0, .4 * c.r + 1]); size.push(1e-3, 1e-5, 1e-5, 1e-4, 1e-3); low.push(-5, -.5, 0, .01, -2 * c.r); high.push(5, .5, .4, .98, 2 * c.r)
  })
  const upto = share => Math.max(12, Math.round(share * model.t.length)), misses = (obs, n) => z => { const w = build(model, z), T = times(model, z).slice(0, n), p = run(w, begin(model, z, w), T).at, out = new Array(2 * n); for (let i = 0; i < n; i++) { const q = p[i]; if (!q || !Number.isFinite(q[0] + q[1])) return null; out[2 * i] = Math.max(-80, Math.min(80, q[0] - obs[2 * i])); out[2 * i + 1] = Math.max(-80, Math.min(80, q[1] - obs[2 * i + 1])) } return out }
  // Whether it hops once more or starts to roll is a matter of a hair, and a fit cannot cross that by small steps. So start from several
  // guesses of how well it bounces, go through the film from the front, and shake what comes out if it is not good yet.
  const options = { prior, size, low, high, sigma: .6 }, dice = random(13), n01 = bell(dice), steps = [.3, .5, .7, .85, 1], still = z => z.map((v, j) => Math.max(low[j], Math.min(high[j], v))); let best = null
  const climb = (z, list) => { let f = { z }; for (const share of list) f = explainBest(f.z, misses(obs, upto(share)), { ...options, rounds: share < 1 ? 14 : 40 }) ?? f; if (f.e !== undefined && (!best || f.e < best.e)) best = f }
  for (const [k, by] of [1, .65, 1.4].entries()) { climb(still(z.map((v, j) => j >= HEAD && (j - HEAD) % EACH === 3 ? v * by : v)), steps); tell({ part: .1 * (k + 1) }); if (!draws && !hard || best?.off < .4) break }
  if (!best) throw Error('I could not work out this course.')
  if (draws || hard) for (let k = 0; k < 8 && best.off > .45; k++) { const from = best.z; climb(still(from.map((v, j) => { const j2 = (j - HEAD) % EACH; return j < HEAD ? v : j2 === 0 ? v + .5 * n01() : j2 === 1 ? v + .4 * prior[j][1] * n01() : j2 === 2 ? v * Math.exp(.4 * n01()) : j2 === 3 ? v * Math.exp(.25 * n01()) : v + .5 * n01() })), k % 2 ? [.6, 1] : [1]); tell({ part: .3 + .1 * k / 8 }) }
  // Most balls are either solid or a thin shell, and one film alone often cannot tell them from something in between. So these come first.
const KIND = { solid: [.4, .012], hollow: [.667, .02] }, tell2 = c.inside && KIND[c.inside], kinds = tell2 ? [] : [{ prior, e: best.e + 5, best }]; if (hard) { for (const [name, [v, d]] of Object.entries(KIND)) { if (tell2 && name !== c.inside) continue; const own = prior.map((q, j) => j === 1 ? [v, d] : q); let f = explainBest(best.z.map((q, j) => j === 1 ? v : q), misses(obs, model.t.length), { ...options, prior: own }); if (tell2 && !(f?.off < 1.2)) { const was = best; best = null; for (const by of [1, .65, 1.4]) climb(still(z.map((v2, j) => j === 1 ? v : j >= HEAD && (j - HEAD) % EACH === 3 ? v2 * by : v2)), steps); best ??= was; f = explainBest(best.z.map((q, j) => j === 1 ? v : q), misses(obs, model.t.length), { ...options, prior: own }) ?? f } if (f) kinds.push({ name, prior: own, e: f.e, best: f }) } kinds.sort((a, b) => a.e - b.e) } if (kinds.length) best = kinds[0].best; else kinds.push({ prior, e: best.e, best })
  const among = kinds.filter(q => q.e < kinds[0].e + 6), unclear = among.some(q => q.name === 'solid') && among.some(q => q.name === 'hollow')
  const left = Math.max(.3, Math.min(1.5, best.off)), ways = []
  for (let k = 0; k < draws; k++) { let e = [n01(), n01()], was = 0; const shaken = model.t.flatMap((t, i) => { const w = Math.exp(-(t - was) / 6), q = Math.sqrt(1 - w * w); was = t; e = e.map(v => w * v + q * n01()); return [obs[2 * i] + left * e[0], obs[2 * i + 1] + left * e[1]] }), kind = among[k % among.length], p = kind.prior.map(q => q && [q[0] + q[1] * n01() * .7, q[1]]), f = explainBest(kind.best.z, misses(shaken, model.t.length), { ...options, prior: p.map((q, j) => q && low[j] > -Infinity ? [Math.max(low[j], q[0]), q[1]] : q), rounds: 8 }); if (f) ways.push(f.z); tell({ part: .4 + .6 * (k + 1) / draws }) }
  return { unclear, model, z: best.z, e: best.e, off: best.off, ways, t0 }
}

// How far a plank goes on, seen in the picture without the ball. Under the line where it touched there is the colour of the plank, and above
// it something else. Follow that both ways until it ends. A table seen from above has the same colour on both sides: then follow that colour.
// If the ball only bounced there, the picture also says how steep the plank is. `empty` is that picture (RGBA). Where the ball lay for long, at
// the places in `lay`, it may still be in it.
export function plankEnds(empty, W, H, r, lay = []) {
  const at = (x, y) => { const a = Math.floor(x), b = Math.floor(y); if (a < 0 || b < 0 || a >= W - 1 || b >= H - 1) return null; const i = 4 * (b * W + a), u = x - a, v = y - b; return [0, 1, 2].map(k => (empty[i + k] * (1 - u) + empty[i + 4 + k] * u) * (1 - v) + (empty[i + 4 * W + k] * (1 - u) + empty[i + 4 * W + 4 + k] * u) * v) }
  const far = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2])
  const follow = (m, t, n, lo, hi, level) => {
    const look = (s, d) => { const p = add(add(m, t, s), n, -d); return at(p[0], p[1]) }, mean = l => l.some(v => !v) ? null : [0, 1, 2].map(k => l.reduce((n, v) => n + v[k], 0) / l.length)
    const under = s => mean([look(s, r + 2), look(s, r + 3), look(s, r + 4)]), over = s => mean([look(s, r - 3), look(s, r - 4)]), seen = []; for (let s = lo; s <= hi; s += 1) { const u = under(s), v = over(s); if (u && v) seen.push({ u, c: far(u, v) }) } if (seen.length < 5) return null
    const contrast = mid(seen.map(q => q.c)), usual = [0, 1, 2].map(k => mid(seen.map(q => q.u[k]))), rough = [...seen.map(q => far(q.u, usual))].sort((a, b) => a - b)[Math.floor(.9 * seen.length)], same = contrast < 45 && level, room = Math.max(same ? 75 : 38, 1.5 * rough), most = same ? 12 : 5; if (contrast < 30 && !level) return null; 
    const go = way => { let s = way > 0 ? hi : lo, last = s, miss = 0, now = usual; for (let n = 0; n < 2 * W && miss < most; n++) { s += way; const u = under(s), v = over(s); if (!u || !v) return { end: s, border: true }; { const p = add(m, t, s); if (lay.some(q => Math.hypot(p[0] - q.x, p[1] - q.y) < 1.6 * r)) continue } if (Math.min(far(u, now), far(u, usual)) < room && (same || far(u, v) > .35 * contrast)) { last = s; miss = 0; now = now.map((q, k) => .9 * q + .1 * u[k]) } else miss++ } return { end: last, border: false } }
    const a = go(-1), b = go(1); return { lo: a.end - (a.border ? 300 : 0), hi: b.end + (b.border ? 300 : 0), long: b.end - a.end, contrast, border: [a.border, b.border] }
  }
  // Go along the plank from where it was touched, a pixel at a time, and stay on it: it may be only a few pixels thick, and a line that is a hair too steep
  // would soon slip off. `wide`: the part to start from. Gives how far it goes both ways, and the line through its top.
  const trace = (m, t, n, lo, hi) => {
    const look = (s, d) => { const p = add(add(m, t, s), n, -d); return at(p[0], p[1]) }, D = [r + 1.5, r + 2.5, r + 3.5], part = (s, o) => { const l = D.map(d => look(s, d + o)); return l.some(v => !v) ? null : l }, seen = []; for (let s = lo; s <= hi; s += 1) { const l = part(s, 0); if (l) seen.push(l) } if (seen.length < 4) return null
    const usual = D.map((_, i) => [0, 1, 2].map(k => mid(seen.map(l => l[i][k])))), miss = (l, now) => l.reduce((v, c, i) => v + far(c, now[i]), 0) / l.length, own = seen.map(l => miss(l, usual)).sort((a, b) => a - b)[Math.floor(.8 * seen.length)]
    // How much it stands out from what is above and below it where it was touched.
    const out = []; for (let s = lo; s <= hi; s += 2) for (const d of [r - 3, r - 5]) { const v = look(s, d); if (v) out.push(Math.min(...usual.map(c => far(v, c)))) } const stands = mid(out) ?? 0, room = Math.max(12, own * 2, Math.min(60, .45 * stands)); if (stands < 16) return null
    const line = [], go = way => { let s = way > 0 ? hi : lo, last = s, lost = 0, off = 0, now = usual.map(c => [...c]); for (let i = 0; i < 2 * W && lost < 5; i++) { s += way; let best = null; for (const o of [0, -.5, .5, -1, 1]) { if (Math.abs(off + .5 * o) > 1.2 + .055 * Math.max(0, s > hi ? s - hi : lo - s)) continue; const l = part(s, off + o); if (!l) { if (!o) return { end: last, border: true }; continue } const v = miss(l, now) + 3 * Math.abs(o); if (!best || v < best.v) best = { v, o, l } } if (best && best.v < room) { last = s; lost = 0; off += .5 * best.o; line.push([s, off]); now = now.map((c, k) => c.map((q, j) => .95 * q + .05 * best.l[k][j])) } else lost++ } return { end: last, border: false } }
    const a = go(-1), b = go(1); return { lo: a.end - (a.border ? 300 : 0), hi: b.end + (b.border ? 300 : 0), border: [a.border, b.border], line }
  }
  const finer = (q, m, t, n, lo, hi) => { if (!q || q.border[0] && q.border[1]) return q; const f = trace(m, t, n, lo, hi); return f && f.hi - f.lo > .5 * (hi - lo) ? { ...q, lo: f.lo, hi: f.hi, border: f.border, long: f.hi - f.lo } : q }
  const see = o => {
    const flat = Math.abs(o.t[1]) < .06, wide = o.hi - o.lo, side = o.t[0] < 0 ? -1 : 1; if (o.places?.length > 8 && wide > 2 * r || wide > 6 * r) { const q = follow(o.m, o.t, o.n, Math.min(o.lo, o.hi - 6), Math.max(o.hi, o.lo + 6), flat), f = q && q.border[0] && q.border[1] ? q : finer(q ?? { border: [false, false] }, o.m, o.t, o.n, Math.min(o.lo, o.hi - 6), Math.max(o.hi, o.lo + 6)); if (f?.lo !== undefined || wide > 6 * r) return f?.lo !== undefined ? f : null }
    // Only touched in a place or two. Turn a line around that place until it lies on an edge that goes on the longest.
    const p = o.hits?.length ? o.hits[0].p : o.m, flip = side; let best = null
    // Something level that goes on right across the picture is a table or the floor.
    if (Math.abs(o.t[1]) < .3) { const t = flat ? o.t : [side, 0], q = follow(p, t, flat ? o.n : [0, -1], -5, 5, true); if (q && q.long > .6 * W) return { ...q, turned: { m: p, t, n: flat ? o.n : [0, -1], sure: .012, across: true } } }
    const rate = a => { const t = [flip * Math.cos(a), flip * Math.sin(a)], n = [Math.sin(a), -Math.cos(a)], q = follow(p, t, n, -5, 5, false); return q && { ...q, t, n, a, m: p, score: Math.min(q.long, 400) + .02 * q.contrast } }, first = Math.atan2(flip * o.t[1], flip * o.t[0])
    for (let d = -.5; d <= .5; d += .01) { const q = rate(first + d); if (q && Math.abs(q.a) < 1.1 && (!best || q.score > best.score)) best = q }
    // The same with something that stays on the plank as it goes, and then turned to where it really went.
    for (let d = -.52; d <= .52; d += .04) {
      let a = first + d, f = null; for (let k = 0; k < 3; k++) { if (Math.abs(a) > 1.1) { f = null; break } const t = [flip * Math.cos(a), flip * Math.sin(a)], n = [Math.sin(a), -Math.cos(a)]; f = trace(p, t, n, -4, 4); if (!f || f.line.length < 12) { f = null; break } let x = 0, y = 0, xx = 0, xy = 0; const N = f.line.length; for (const [s, o] of f.line) { x += s / N; y += o / N } for (const [s, o] of f.line) { xx += (s - x) ** 2; xy += (s - x) * (o - y) } const u = xy / xx; f = { ...f, a, t, n, m: p, long: f.hi - f.lo, rms: Math.sqrt(f.line.reduce((v, [s, o]) => v + (o - y - u * (s - x)) ** 2, 0) / N) }; if (Math.abs(u) < .002) break; a += flip * Math.atan(u) }
      if (f && f.rms < .6 && !(f.border[0] && f.border[1]) && f.long > 3 * r && (!best || f.long > 1.12 * best.long)) best = { ...f, traced: true }
    }
    if (best?.traced) return { lo: best.lo, hi: best.hi, border: best.border, turned: { m: p, t: best.t, n: best.n, sure: .004 } }
    if (best && best.long > 3 * r) { const near = []; for (let d = -.03; d <= .03; d += .0025) { const q = rate(best.a + d); if (q) near.push(q) } const top = Math.max(...near.map(q => q.long)), good = near.filter(q => q.long > .96 * top), a = good.reduce((s, q) => s + q.a, 0) / good.length; best = rate(a) ?? best; best = finer(best, p, best.t, best.n, Math.max(best.lo, -20), Math.min(best.hi, 20)); return { lo: best.lo, hi: best.hi, border: best.border, turned: { m: p, t: best.t, n: best.n, sure: .004 } } }
    return follow(p, o.t, o.n, -5, 5, Math.abs(o.t[1]) < .06)
  }
  // It ran into the end `e` of something, coming from the side of `n`. What is it the end of? A line that goes on from there, away from the ball.
  see.end = ({ e, n: from }) => {
    let best = null; for (const way of Math.abs(from[0]) > .25 ? [-Math.sign(from[0])] : [1, -1]) for (let d = -.6; d <= .6; d += .01) for (const lift of [-3, 0, 3]) { const t = [way * Math.cos(d), way * Math.sin(d)], n = [way * t[1], -way * t[0]], m = add(add(add(e, t, 14), n, r), [0, lift]), q = follow(m, t, n, -5, 5, false); if (!q || q.border[0] && q.border[1] || q.long < 3 * r || Math.abs(q.lo + 14) > 9) continue; const score = Math.min(q.long, 400) + .02 * q.contrast - 2 * Math.abs(q.lo + 14); if (!best || score > best.score) best = { ...q, m, t, n, score } }
    if (!best) return null; const flip = best.t[0] < 0; return flip ? { m: best.m, t: [-best.t[0], -best.t[1]], n: best.n, lo: -best.hi, hi: -best.lo } : { m: best.m, t: best.t, n: best.n, lo: best.lo, hi: best.hi }
  }
  // Something with two ends in the picture and another colour all round is a plank and does not go on for ever, whatever the search along the line says.
  const known = new Map(), whole = p => { const key = p.map(v => Math.round(v / 3)).join(); if (!known.has(key)) known.set(key, plankAt(empty, W, H, r, p, Infinity)); return known.get(key) }, checked = o => {
    let q = see(o); const p = o.hits?.length ? o.hits[0].p : o.m, m = q?.turned?.m ?? o.m, t = q?.turned?.t ?? o.t, n = q?.turned?.n ?? o.n, b = whole(add(p, n, -r - 1)); if (!b?.alone) {
      // A line in the wood of a table is no plank: below it there is just more of the same.
      if (q?.turned && !q.turned.across && (q.border[0] || q.border[1])) { const same = []; for (let x = -40; x <= 40; x += 8) { const e = add(p, t, x), u = at(...add(e, n, -r - 3)), v = at(...add(e, n, -r - 16)); if (u && v) same.push(far(u, v) < 45) } if (same.filter(Boolean).length > .8 * same.length) q = { lo: -300 - W, hi: 300 + W, long: W, border: [true, true], turned: { m: p, t: [t[0] < 0 ? -1 : 1, 0], n: [0, -1], sure: .012, across: true } } }
      return q
    }
    const [lo, hi] = [b.a, b.b].map(e => dot(sub(e, m), t)).sort((x, y) => x - y); if (q && Math.abs(q.lo - lo) < 8 && Math.abs(q.hi - hi) < 8) return q
    const l = under({ a: b.a, b: b.b }, r), f = dot(l.t, t) < 0 ? -1 : 1, u = [f * l.t[0], f * l.t[1]]; if (Math.abs(dot(sub(p, l.a), l.n)) > 6 || lo > 6 || hi < -6) return q
    const c = add(l.a, u, dot(sub(p, l.a), u)), e = [b.a, b.b].map(e => dot(sub(e, c), u)).sort((x, y) => x - y); return { lo: e[0], hi: e[1], border: [false, false], exact: true, turned: { m: c, t: u, n: l.n, sure: .004 } }
  }
  return Object.assign(checked, { end: see.end })
}

// A plank seen exactly from the side is a line, two or three pixels thick: another colour than what is above and below it, all the way along.
const mean = v => v.reduce((a, b) => a + b, 0) / v.length
function thinAt(empty, W, H, r, x, y) {
  const px = (u, v) => { const a = Math.floor(v), f = v - a, i = 4 * (a * W + Math.round(u)), j = i + 4 * W; return [0, 1, 2].map(k => empty[i + k] * (1 - f) + empty[j + k] * f) }, off = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]), fits = (u, v) => u >= 1 && u < W - 1 && v > 7 && v < H - 9
  // How much it differs there from both sides.
  const sharp = (u, v) => { if (!fits(u, v)) return 0; const c = px(u, v); return Math.min(off(c, px(u, v - 5)), off(c, px(u, v + 5))) }; let best = null
  for (let d = -8; d <= 8; d++) for (let a = -45; a <= 45; a++) { const t = Math.tan(a * Math.PI / 180); let s = 0, n = 0; for (let k = -4; k <= 4; k++) { const v = sharp(x + k * r / 2, y + d + t * k * r / 2); s += Math.min(v, 90); n += v > 24 } const value = s / 9 - 1.5 * Math.abs(d); if (n >= 7 && (!best || value > best.value)) best = { value, u: t, v: y + d - t * x } }
  if (!best) return null
  // Along it, both ways, with its direction put right on the way.
  const on = [], at = u => { let b = null; for (let d = -2; d <= 2; d += .5) { const v = best.u * u + best.v + d, s = sharp(u, v) - 2 * Math.abs(d); if (!b || s > b.s) b = { s, v } } return b }, refit = () => { if (on.length < 12) return; const mu = mean(on.map(q => q[0])), mv = mean(on.map(q => q[1])), u = on.reduce((s, q) => s + (q[0] - mu) * (q[1] - mv), 0) / on.reduce((s, q) => s + (q[0] - mu) ** 2, 0); best.u = u; best.v = mv - u * mu }
  for (const way of [1, -1]) { let gone = 0; for (let u = Math.round(x) + (way > 0 ? 0 : -1), k = 0; gone < Math.max(8, r) && u > 0 && u < W - 1; u += way, k++) { const b = at(u); if (b.s > 24) { on.push([u, b.v]); gone = 0 } else gone++; if (k % 10 === 9) refit() } }
  refit(); const X = on.map(q => q[0]).sort((a, b) => a - b), lo = X[0], hi = X.at(-1); if (!X.length || hi - lo < Math.max(4 * r, 24) || X.length < .75 * (hi - lo)) return null
  // Its upper edge: where the colour is halfway.
  const E = []; for (let u = lo + 3; u < hi - 3; u += 3) { const v = best.u * u + best.v, c = px(u, v), o = px(u, v - 5), all = off(c, o); if (all < 24) continue; let q = 0; while (q < 5 && off(px(u, v - q), o) > all / 2) q += .25; E.push(q) } const up = E.length ? mid(E) : 1
  return { a: [lo, best.u * lo + best.v - up], b: [hi, best.u * hi + best.v - up], alone: lo > 12 && hi < W - 13 }
}
// The plank that somebody clicked, in the picture without the ball: the two ends of the line along which a ball would touch it, in pixels, or null if there
// is nothing long and straight there. It is the patch of one colour under the click, or a few pixels above or below it. Below `low`, the lowest plank that
// is known, it may be the table.
export function plankAt(empty, W, H, r, [x, y], low = Infinity) {
  const at = i => [empty[4 * i], empty[4 * i + 1], empty[4 * i + 2]], off = (i, c) => Math.abs(empty[4 * i] - c[0]) + Math.abs(empty[4 * i + 1] - c[1]) + Math.abs(empty[4 * i + 2] - c[2]), done = []
  const patch = (x, y, room) => {
    x = Math.round(x); y = Math.round(y); if (x < 1 || y < 1 || x > W - 2 || y > H - 2) return null; const from = y * W + x; const seen = done.find(p => p.room === room && p.in.has(from)); if (seen) return seen.is
    const near = [-W - 1, -W, -W + 1, -1, 0, 1, W - 1, W, W + 1].map(d => at(from + d)), c = [0, 1, 2].map(k => mid(near.map(v => v[k]))); if (off(from, c) > room) return null
    const own = new Set([from]), list = [from]; for (let k = 0; k < list.length && list.length < 26 * W; k++) { const q = list[k], u = q % W, now = at(q); for (const [w, ok] of [[q - 1, u > 0], [q + 1, u < W - 1], [q - W, q >= W], [q + W, q < W * (H - 1)]]) if (ok && !own.has(w) && off(w, c) < room && off(w, now) < .75 * room) { own.add(w); list.push(w) } } const own1 = { room, in: own, is: null }; done.push(own1); if (list.length >= 26 * W || list.length < 30) return null
    // Is it long, thin and straight?
    const top = new Map(), under = new Map(); for (const q of list) { const u = q % W, v = (q - u) / W; if (!(top.get(u) <= v)) top.set(u, v); if (!(under.get(u) >= v)) under.set(u, v) } const X = [...top.keys()].sort((a, b) => a - b), thick = mid(X.map(u => under.get(u) - top.get(u) + 1)), long = X.at(-1) - X[0]
    if (long < Math.max(4 * r, 24) || thick > .3 * long || thick > 3 * r + 6) return null
    const line = V => { let best = null; const n = X.length; for (let k = 0; k < 80; k++) { const i = Math.floor(n * ((k * .618) % 1) * .4), j = n - 1 - Math.floor(n * ((k * .382) % 1) * .4), u = (V.get(X[j]) - V.get(X[i])) / (X[j] - X[i]), v = V.get(X[i]) - u * X[i], on = X.filter(q => Math.abs(V.get(q) - u * q - v) < 1.1).length; if (!best || on > best.on) best = { u, v, on } } return best }, t = line(top), b = line(under); if (Math.abs(t.u) > 1.2 || t.on < .55 * X.length && b.on < .55 * X.length || t.on < .35 * X.length) return null
    // As far as it stays as thick as it is.
    const good = X.filter(q => Math.abs(top.get(q) - t.u * q - t.v) < 2.2 || Math.abs(under.get(q) - b.u * q - b.v) < 2.2); const upX = X.filter(q => Math.abs(top.get(q) - t.u * q - t.v) < 1.6), downX = X.filter(q => Math.abs(under.get(q) - b.u * q - b.v) < 1.6)
    return own1.is = { room, lo: good[0], hi: good.at(-1), t, b, thick, long: good.at(-1) - good[0], up: [upX[0], upX.at(-1)], down: [downX[0], downX.at(-1)] }
  }
  let best = null; for (const room of [30, 48]) for (let d = 0; d <= 14; d++) for (const s of d ? [d, -d] : [0]) { const p = patch(x, y + s, room); if (!p) continue; const v = p.long - 6 * Math.max(0, d - 3) + (room === 30 ? 10 : 0); if (!best || v > best.v) best = { ...p, v, room } }
  if (best) {
    // Its front may have the same direction as its top or its underside, which is seen beside it. A ball touches the middle of the top where that can be seen, and else the upper edge.
    const m = (best.lo + best.hi) / 2, beside = side => { let b = null; for (const room of [30, 48]) for (const d of [2, 3, 4]) { const q = patch(m, side < 0 ? best.t.u * m + best.t.v - d : best.b.u * m + best.b.v + d, room); if (q && Math.abs(q.t.u - best.t.u) < .06 && Math.min(q.hi, best.hi) - Math.max(q.lo, best.lo) > .7 * Math.max(q.long, best.long) && (!b || q.long > b.long + 4)) b = q } return b }, above = beside(-1), below = beside(1), upper = above ?? best, lower = above ? best : below, y0 = upper.t.u * m + upper.t.v, edge = { ...upper.t, v: upper.t.v - .5 }
    // Of a plank below the camera the top is seen, and the ball runs along its middle. Of one above the camera the underside is seen, and the middle is as much lower than the edge as half of that.
    const line = !lower ? edge : y0 > .5 * H ? { u: (upper.t.u + upper.b.u) / 2, v: (upper.t.v + upper.b.v) / 2 } : { u: edge.u, v: edge.v + Math.min(r, ((lower.b.u - lower.t.u) * m + lower.b.v - lower.t.v + 1) / 2) }
    // Its ends, too, are halfway between those of the edge in front and the one at the back.
    const strip = y0 > .5 * H ? upper : lower, [lo, hi] = lower ? [0, 1].map(k => Math.abs(strip.up[k] - strip.down[k]) < 1.5 * r ? (strip.up[k] + strip.down[k]) / 2 : [upper.lo, upper.hi][k]) : [upper.lo, upper.hi]
    // Is there something else all round it?
    const c = (u, v) => { u = Math.round(u); v = Math.round(v); return u < 1 || v < 1 || u > W - 2 || v > H - 2 ? null : [0, 1, 2].map(k => mid([-W, -1, 0, 1, W].map(d => empty[4 * (v * W + u + d) + k]))) }, far = (a, b) => a && b && Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]) > 40, all = [upper, lower].filter(Boolean), y1 = u => ((upper.t.u + upper.b.u) * u + upper.t.v + upper.b.v) / 2, own = [.2, .35, .5, .65, .8].map(k => upper.lo + k * (upper.hi - upper.lo)), base = (lower ?? upper).b, most = l => l.filter(Boolean).length > .6 * l.length
    const alone = far(c(upper.lo - 9, y1(upper.lo - 9)), c(upper.lo + 9, y1(upper.lo + 9))) && far(c(upper.hi + 9, y1(upper.hi + 9)), c(upper.hi - 9, y1(upper.hi - 9))) && most(own.map(u => all.every(q => far(c(u, base.u * u + base.v + 6), c(u, ((q.t.u + q.b.u) * u + q.t.v + q.b.v) / 2)))))
    return { a: [lo, line.u * lo + line.v], b: [hi, line.u * hi + line.v], alone }
  }
  const thin = thinAt(empty, W, H, r, x, y); if (thin) return thin
  // On a table seen from a little above there is no edge. It is taken to go on right across the picture, at the height that was clicked.
  if (y < low) return null; const R = 6, f = plankEnds(empty, W, H, R)({ m: [x, y - R], t: [1, 0], n: [0, -1], lo: 0, hi: 0, places: [], hits: [{ p: [x, y - R] }] }); return f?.turned?.across && f.border[0] && f.border[1] ? { a: [-300, y], b: [W + 300, y], table: true } : null
}

// For the test: up to which picture does it have to see, so that it has touched everything there is? Null if nothing is left then.
export function halfCourse(points, [from, to]) {
  const c = courseOf(points, 30, [from, to]); if (!isCourse(c) || c.cut) return null; const first = new Map(); c.parts.forEach(p => { if (p.on !== null && p.on !== undefined && !first.has(p.on)) first.set(p.on, p.first) }); c.joints.forEach(q => { if (q.on !== undefined && q.on !== null) first.set(q.on, Math.min(first.get(q.on) ?? Infinity, q.t)) })
  const last = c.list.at(-1).i, need = Math.ceil(Math.max(...first.values())) + 7, cut = Math.max(Math.floor((c.list[0].i + last) / 2), need); return last - cut < 12 ? null : cut
}

// ---------- everything the app needs, as for other films ----------

const say = (v, n = 1) => Number(v.toFixed(n)).toString(), WIDE = 150, NAMES = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth']
const worldOf = (course, z = course.z) => build(course.model, z, course.model.S.some(o => o.looked) ? 0 : WIDE)
export function learnFilmCourse(points, fps, range, { tell, size = null, slow = null, until = null, scene = null, inside = null } = {}) {
  const r = mid(points.filter(Boolean).map(p => p.r)); let c = courseOf(points, fps, range, { size, slow, until, inside, W: scene?.W, look: scene ? plankEnds(scene.empty, scene.W, scene.H, r, [points[range[0]], points.slice(range[0], range[1] + 1).findLast(Boolean)].filter(p => p && points.filter(q => q && Math.hypot(q.x - p.x, q.y - p.y) < .5 * r).length > .25 * points.length)) : null }); if (!isCourse(c)) throw Error('This does not look like a ball that goes over planks or a table.')
  let got = learnCourse(c, { tell }), odd = null
  // Something in it that this cannot explain? Then only what came before that.
  if (got.off > 1.6) { const w = build(got.model, got.z, 0), at = run(w, begin(got.model, got.z, w), times(got.model, got.z)).at, bad = c.list.findIndex((_, k) => [0, 1, 2].every(j => { const p = c.list[k + j], q = at[k + j]; return !p || !q || Math.hypot(p.x - q[0], p.y - q[1]) > 4 })), cut = bad > 0 ? c.list[bad].i : 0, d = bad > 20 ? courseOf(points, fps, [range[0], cut - 1], { size, slow, until: until ?? range[1], inside, W: scene?.W, look: c.look }) : null; if (isCourse(d)) { const next = learnCourse(d, { tell }); if (next.off < 1) { got = next; odd = cut; c = d } } }
  if (got.off > 2.5) throw Error('I see the ball fall from plank to plank, but I cannot explain its path well enough to say what would happen.')
  const { model, z } = got, g = Math.exp(z[0]); let { rate } = c, px = size ? 2 * r / size : null; const notes = []; if (odd ?? c.cut) notes.push(`What happens after ${say(((odd ?? c.cut) - range[0]) / fps)} s I cannot explain, so I learned from what comes before.`)
  // Falling is a ruler and a clock at once: from either the size or the speed of the film it gives the other.
  if (rate) { const seen = g * rate * rate / G; if (px && Math.abs(seen / px - 1) > .12) notes.push(`From how it falls, the ball would be ${say(200 * r / seen)} cm wide. Is the size right?`); px = seen } else if (px) { rate = Math.sqrt(G * px / g); const by = rate / fps; if (by > .8 && by < 1.25) rate = fps; else notes.push(by > 1 ? `The film looks slowed down ${by.toFixed(1)} times, judging by how the ball falls.` : 'The film looks sped up, or the size is not right.') } else throw Error('Give the width or the slow motion. From one I can work out the other.')
  const start = got.t0 + (model.held ? z[3] : 0), last = until ?? c.list.at(-1).i, frames = []; for (let i = Math.ceil(start); i <= last; i++) frames.push(i)
  const low = Math.max(...c.list.map(p => p.y)), wide = 2 * r / px, view = { type: 'up', x: c.list[0].x, y: low, high: wide / 2, px }, course = { model, z, ways: got.ways, rate, px, r, view, size: wide, start, known: c.known ?? null, inside, films: [{ fps, list: c.list.map(p => ({ i: p.i, x: p.x, y: p.y })) }] }, there = p => [(p.x - view.x) / px, view.high - (p.y - view.y) / px, 0], at = new Map(c.list.map(p => [p.i, p])), path = frames.map(i => at.has(i) ? there(at.get(i)) : null)
  const w = worldOf(course), ran = run(w, begin(model, z, w), [c.list.at(-1).i - got.t0]), hits = ran.events.filter(e => e.kind === 'hit'), first = [...new Set(hits.map(e => e.on))], cm = v => say(100 * v / px, v / px < .1 ? 1 : 0), order = [...new Set([course.model.start.on, ...ran.events.map(e => e.on), ...w.surfaces.keys()])].filter(k => k !== null && k !== undefined), says = [`It touches ${w.surfaces.length > 1 ? w.surfaces.length + ' things' : 'one thing'}: ${order.map(k => [w.surfaces[k], k]).map(([s, k]) => Math.abs(s.t[1]) < .035 ? 'something level' : `a plank that goes down ${say(Math.asin(Math.abs(s.t[1])) * 180 / Math.PI, 0)}°`).join(', ')}.`]
  if (got.unclear && !inside) says.push('From this film I cannot tell whether the ball is solid or hollow. If you know, say so.'); else if (z[1] > .56) says.push('It rolls like a hollow ball.'); else if (z[1] < .47) says.push('It rolls like a solid ball.')
  first.slice(0, 5).forEach(k => says.push(`After hitting ${nameOf(course, k)} it keeps ${say(100 * w.surfaces[k].e, 0)}% of its speed.`)); if (ran.end.still) says.push('It comes to rest.')
  if (model.S.some(o => !o.looked)) notes.push('Where some of the planks end cannot be seen, so I take them to go on a little.')
  const world = sceneOf(course); return { v: { kind: 'course', count: 1, frames, times: frames.map(i => (i - start) / rate), paths: [path], path, px, rate, slow: rate / fps, size: wide, r: [r], view, world, notes, clip: { bodies: [0] }, learned: frames.length, straight: false, hits: [], touch: null }, world, vel: [0, 0, 0], cause: null, says, off: got.off / px, noise: 1 / px, others: [], runs: 0, course }
}
// The order in which the ball gets to them.
export function orderOf(course) { const w = worldOf(course); return [...new Set([course.model.start.on, ...run(w, begin(course.model, course.z, w), [2000]).events.map(e => e.on), ...w.surfaces.keys()])].filter(k => k !== null && k !== undefined) }
// What to call them.
export function nameOf(course, k) {
  const S = course.model.S, n = S.length; if (k >= n) return course.added > 1 ? `new plank ${k - n + 1}` : 'the new plank'
  const w = worldOf(course), flat = i => S[i].level || Math.abs(w.surfaces[i].t[1]) < .035, table = S.reduce((b, o, i) => flat(i) && (b < 0 || o.m[1] > S[b].m[1]) ? i : b, -1); if (k === table) return 'the table'
  const order = orderOf(course).filter(i => i !== table)
  return order.length === 1 ? 'the plank' : `the ${NAMES[order.indexOf(k)] ?? order.indexOf(k) + 1 + 'th'} plank`
}
// What happens, in order: which ones it touches, and where it ends up. `edge` is how far the picture goes.
export function storyOf({ course }, [W, H]) {
  const w = course.world ?? worldOf(course), b = course.begin ?? begin(course.model, course.z, w), { rate } = course, got = run(w, b, Array.from({ length: 1200 }, (_, i) => i * rate / 60)), out = got.at.findIndex(p => p[0] < 0 || p[0] > W || p[1] > H), until = out < 0 ? Infinity : out * rate / 60
  const touched = []; if (b.on !== undefined) touched.push(b.on); for (const e of got.events) if (e.t < until && e.kind === 'hit' && touched.at(-1) !== e.on) touched.push(e.on)
  return { touched, out: out >= 0 ? got.at[out][1] > H ? 'below' : got.at[out][0] < 0 ? 'left' : 'right' : null, still: got.end.still && out < 0, at: got.end.p, on: got.end.on }
}
// For how long is this sure? Until everything that explains the film as well as this no longer agrees within `near` metres, or the ball gets lower than
// anything it touched in the film. In seconds, and Infinity if it stays sure.
export function sureFor(learned, changes = {}, { near = .015, share = .9, seconds = 5 } = {}) {
  const { course } = learned, fps = 60, T = Array.from({ length: seconds * fps }, (_, i) => (i + 1) * course.rate / fps), main = changeCourse(learned, changes).course, b = main.begin, from = b.on !== undefined ? add(main.world.surfaces[b.on].a, main.world.surfaces[b.on].t, b.s) : null
  const go = c => run(c.world, c.begin, T).at, path = go(main), low = Math.max(...course.model.S.map(o => Math.max(o.m[1] + o.t[1] * o.lo, o.m[1] + o.t[1] * o.hi)), ...(changes.added ?? []).map(p => Math.max(p.a[1], p.b[1]))) + course.r
  const others = course.ways.map((z, k) => { const c = changeCourse({ course: { ...course, z } }, { ...changes, guess: k }).course; if (from && c.begin.on !== undefined) { const q = c.world.surfaces[c.begin.on]; c.begin = { ...c.begin, s: Math.max(0, Math.min(q.long, dot(sub(from, q.a), q.t))) } } return go(c) }).filter(Boolean)
  for (let i = 0; i < T.length; i++) { const p = path[i]; if (p[1] > low) return i / fps; const off = others.map(q => Math.hypot(q[i][0] - p[0], q[i][1] - p[1]) / course.px).sort((a, b) => a - b); if (off.length && off[Math.min(off.length - 1, Math.floor(share * off.length))] > near) return i / fps }
  return Infinity
}
export function sayStory(was, now, size) {
  const list = k => k.length < 2 ? k.join('') : k.slice(0, -1).join(', ') + ' and then ' + k.at(-1), a = storyOf(was, size), b = storyOf(now, size), name = k => nameOf(now.course, k), missed = [...new Set(a.touched)].filter(k => !b.touched.includes(k)), px = now.course.px, cm = (b.at[0] - a.at[0]) / px * 100, far = Math.abs(cm)
  const says = [b.touched.length > 1 ? `It would go over ${list(b.touched.map(name))}.` : 'It would touch nothing else.']; if (missed.length) says.push(`It would miss ${list(missed.map(name)).replace(' and then ', ' and ')}.`)
  says.push(b.still ? a.still ? far < .3 ? 'It would come to rest in the same place.' : `It would come to rest ${far.toFixed(far < 10 ? 1 : 0)} cm further to the ${cm > 0 ? 'right' : 'left'}.` : 'It would come to rest in the picture.' : b.out === 'below' ? 'It would fall out of the picture.' : `It would leave the picture on the ${b.out ?? 'side'}.`)
  return says.join(' ')
}
// The places over time, in the world of the editor.
export function runCourse({ course }, times) { const w = course.world ?? worldOf(course), { px, view, rate } = course, p = run(w, course.begin ?? begin(course.model, course.z, w), times.map(t => t * rate)).at; return [p.map(([x, y]) => [(x - view.x) / px, view.high - (y - view.y) / px, 0])] }
// The line along the top of a plank, from end to end, in pixels, and back to the line the middle of the ball follows.
export const topOf = (course, s) => [add(s.a, s.n, -course.r), add(s.b, s.n, -course.r)]
export const under = ({ a, b }, r, more) => { const s = surface(a, b, [0, -1]); return surface(add(a, s.n, r), add(b, s.n, r), s.n, more) }
// How far down the lowest of them reaches, in pixels.
export const lowest = c => Math.max(...c.world.surfaces.filter(s => s.long < 700).flatMap(s => topOf(c, s).map(p => p[1])))
// What if: let go higher up (metres along the plank), a plank somewhere else (`moved`: for each number the two ends of its top, in pixels), new
// planks (`added`), a ball that bounces better, surfaces that hold it back more, another planet.
export function changeCourse(learned, { higher = 0, at = null, bounce = 1, drag = 1, gravity = G, moved = {}, added = [], guess = null, spread, inside = spread && .4 * spread } = {}) {
  const c = { ...learned.course }, w = worldOf(c), s0 = begin(c.model, c.z, w), f = gravity / G, mean = k => w.surfaces.reduce((s, q) => s + q[k], 0) / w.surfaces.length, usual = { e: mean('e'), drag: mean('drag') }; w.g = w.g.map(v => v * f); if (inside) w.turn = { solid: .4, hollow: .667 }[inside] ?? inside
  for (const [k, to] of Object.entries(moved)) { const s = w.surfaces[k]; if (!s || !to) continue; const q = under(to, c.r); Object.assign(s, { a: q.a, b: q.b, t: q.t, n: q.n, long: q.long, next: null, prev: null }); for (const o of w.surfaces) { if (o.next === Number(k)) o.next = null; if (o.prev === Number(k)) o.prev = null } }
  // How it bounces off something it never touched is a guess. `guess` gives other guesses.
  if (guess !== null) { usual.e = Math.max(.08, Math.min(.85, usual.e + .2 * Math.cos(7 * guess + 1))); usual.drag *= Math.exp(.6 * Math.sin(5 * guess)) }
  for (const to of added) w.surfaces.push(under(to, c.r, { ...usual, lo: 0, hi: 0, next: null, prev: null }))
  for (const s of w.surfaces) { s.e = Math.min(.97, s.e * bounce); s.drag *= drag }
  const b = s0.on !== undefined ? { on: s0.on, s: at ?? s0.s - higher * c.px * (w.surfaces[s0.on].t[1] >= 0 ? 1 : -1), v: higher || at !== null ? 0 : s0.v } : s0; if (b.on !== undefined) b.s = Math.max(0, Math.min(w.surfaces[b.on].long, b.s))
  const course = { ...c, world: w, begin: b, added: added.length }; return { world: { ...sceneOf(course), gravity }, course, vel: [0, 0, 0] }
}
function sceneOf(course) {
  const { view, px, size, r } = course, w = course.world ?? worldOf(course), b = course.begin ?? begin(course.model, course.z, w), there = ([x, y]) => [(x - view.x) / px, view.high - (y - view.y) / px], p = b.p ?? add(w.surfaces[b.on].a, w.surfaces[b.on].t, b.s), items = [make('Ball', [...there(p), 0], { name: 'Ball', size: [size, size, size], mass: Number(Math.max(.002, 500 * size ** 3).toPrecision(2)), bounce: .5, friction: .8, drag: 0, color: '#ff783d', vel: b.v && b.p ? [b.v[0] * course.rate / px, -b.v[1] * course.rate / px, 0] : [0, 0, 0] })]
  w.surfaces.forEach((s, k) => { const long = Math.min(s.long, 3 * px), mid0 = s.long > 3 * px ? add(s.a, s.t, Math.max(long / 2, Math.min(s.long - long / 2, dot(sub(p, s.a), s.t)))) : add(s.a, s.t, s.long / 2), thick = .01, c = there(add(mid0, s.n, -(r + thick * px / 2))), a = Math.atan2(-s.t[1], s.t[0]); items.push(make('Box', [...c, 0], { name: Math.abs(s.t[1]) < .035 ? 'Floor ' + (k + 1) : 'Plank ' + (k + 1), size: [long / px, thick, Math.max(.06, 3 * size)], rot: [0, 0, (Math.abs(a) > Math.PI / 2 ? a - Math.sign(a) * Math.PI : a) * 180 / Math.PI], dynamic: false, bounce: Number(s.e.toFixed(2)), friction: .8, color: '#b98d5a' })) })
  return { name: 'From a video', gravity: G, floor: false, items, systems: emptySystems() }
}
// Where to let it go on the first plank so that it stops at, or passes, a place in the picture. Looks at every start, because on a course a little higher can
// mean somewhere else altogether. `room` is how near counts, in pixels.
export function letGoOnCourse(course, goal, planks = {}, { room = Math.max(4, .5 * course.r) } = {}) {
  const worldOf = (c, z = c.z) => changeCourse({ course: { ...c, z } }, planks).course.world, w = worldOf(course), first = begin(course.model, course.z, w); if (first.on === undefined) return null; const q = w.surfaces[first.on], long = 14 * course.rate, times = Array.from({ length: 900 }, (_, i) => long * (i + 1) / 900 * ((i + 1) / 900)), ways = course.ways.map(z => { const w = worldOf(course, z); return { w, s: s => { const p = add(q.a, q.t, s), o = w.surfaces[first.on]; return dot(sub(p, o.a), o.t) } } })
  const rate = (w, s) => { const got = run(w, { on: first.on, s, v: 0 }, times), e = got.end; let off = e.still ? Math.hypot(e.p[0] - goal[0], e.p[1] - goal[1]) : Infinity, how = 'stops'; if (off > room) got.at.forEach((p, i) => { if (!i) return; const a = got.at[i - 1], d = sub(p, a), l = dot(d, d), u = l ? Math.max(0, Math.min(1, dot(sub(goal, a), d) / l)) : 0, m = add(a, d, u), h = Math.hypot(m[0] - goal[0], m[1] - goal[1]); if (h < off) { off = h; how = 'passes' } }); return { off, how } }
  const list = []; for (let i = 0; i <= 240; i++) { const s = q.long * i / 240; list.push({ s, ...rate(w, s) }) } let best = null
  for (const c of [...list].sort((a, b) => a.off - b.off).slice(0, 8)) { let now = c, step = q.long / 240; while (step > .02) { const up = [now.s - step, now.s + step].filter(s => s >= 0 && s <= q.long).map(s => ({ s, ...rate(w, s) })).sort((a, b) => a.off - b.off)[0]; if (up && up.off < now.off - 1e-6) now = up; else step /= 2.5 }
    if (now.off > room) { if (!best || !best.works && now.off < best.off) best = { ...now, works: false, sure: 0 }; continue }
    // How often does it work, over everything that explains the film as well, and with a hand that is not exact?
    let n = 0, ok = 0; for (const { w, s } of ways) for (const h of [-.0015, 0, .0015]) { n++; if (rate(w, s(now.s) + h * course.px).off <= 2 * room) ok++ } const sure = n ? ok / n : null; if (!best || !best.works || (sure ?? 0) > (best.sure ?? 0) + .02) best = { ...now, works: true, sure } }
  const foot = q.t[1] > 0 ? q.long : 0; return { ...best, up: Math.abs(foot - best.s) / course.px, moved: (q.t[1] > 0 ? first.s - best.s : best.s - first.s) / course.px, place: add(q.a, q.t, best.s) }
}
