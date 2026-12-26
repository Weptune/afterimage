// A film of one ball on a course of planks, tables and floors. Reads the course from the path, then fits everything together: where the
// planks lie, how they hold the ball back, how it bounces off each, how hard it is pulled. After that it can be let go anywhere on
// it, or the planks can be moved.
import { run, surface } from './course-run.js'
import { pullOf, readCourse } from './course-read.js'
import { bell, explainBest, random } from './fit.js'

const G = 9.81, dot = (a, b) => a[0] * b[0] + a[1] * b[1], sub = (a, b) => [a[0] - b[0], a[1] - b[1]], add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]], len = a => Math.hypot(a[0], a[1])
const mid = a => { const s = [...a].filter(Number.isFinite).sort((x, y) => x - y); return s[s.length >> 1] }

// Everything that is fitted, as a list of numbers: the pull, how the ball is filled, how it starts, and five numbers for each surface.
const HEAD = 5, EACH = 5
export function build(c, z, wider = 0) {
  const g = [0, Math.exp(z[0])], up = [0, -1], S = c.S.map((o, k) => {
    const [h, w, drag, e, end] = z.slice(HEAD + EACH * k, HEAD + EACH * (k + 1)), t = [o.t[0] * Math.cos(w) - o.t[1] * Math.sin(w), o.t[0] * Math.sin(w) + o.t[1] * Math.cos(w)], m = add(o.m, o.n, h), lo = o.end?.lo !== undefined ? o.end.lo + end : o.lo - (o.more ?? 25) - wider, hi = o.end?.hi !== undefined ? o.end.hi + end : o.hi + (o.more ?? 25) + wider
    return surface(add(m, t, lo), add(m, t, hi), Math.abs(dot(o.n, up)) > .2 ? [o.n[0], o.n[1]] : o.n, { drag, e, lo: 0, hi: 0, next: null, prev: null, from: lo })
  })
  // Surfaces that go on into each other meet where they cross.
  for (const { a, b } of c.links) { const p = S[a], q = S[b], D = p.t[0] * q.t[1] - p.t[1] * q.t[0]; if (Math.abs(D) < 1e-6) continue; const w = sub(q.a, p.a), s = (w[0] * q.t[1] - w[1] * q.t[0]) / D, x = add(p.a, p.t, s), u = dot(sub(x, q.a), q.t), pHi = s > p.long / 2, qLo = u < q.long / 2; if (pHi) { p.long = s; p.next = b } else { p.from += s; p.a = x; p.long -= s; p.prev = b } if (qLo) { q.from += u; q.a = x; q.long -= u; q.prev = a } else { q.long = u; q.next = a } }
  return { surfaces: S, g, r: c.r, turn: z[1] }
}
export function begin(c, z, world) { return c.start.on !== null ? { on: c.start.on, s: z[2] - world.surfaces[c.start.on].from, v: c.held ? 0 : z[3] } : { p: [z[2], z[3]], v: [c.start.v[0], z[4]] } }
const times = (c, z) => c.held ? c.t.map(t => Math.max(0, t - z[3])) : c.t

export function courseOf(points, fps, [from, to], { size = null, slow = null, until = null } = {}) {
  let list = []; for (let i = from; i <= to; i++) if (points[i]) list.push({ i, x: points[i].x, y: points[i].y }); if (list.length < 20) return null; const r = mid(points.slice(from, to + 1).filter(Boolean).map(p => p.r))
  // Held at first?
  const x0 = mid(list.slice(0, 5).map(p => p.x)), y0 = mid(list.slice(0, 5).map(p => p.y)), off = list.findIndex((p, k) => Math.hypot(p.x - x0, p.y - y0) > 1.2 + .1 * r && list.slice(k, k + 4).every(q => Math.hypot(q.x - x0, q.y - y0) > 1.2)), held = off > 4, all = list; if (held) list = list.slice(Math.max(0, off - 1))
  const rate = slow ? fps * slow : null, known = size && rate ? G * (2 * r / size) / rate ** 2 : null, seen = pullOf(list), g = known && seen && Math.abs(seen / known - 1) < .2 ? seen : known ?? seen; if (!g) return null
  const read = readCourse(list, [0, g], r), first = read.parts[0]; if (!first) return null
  return { ...read, list: held ? all.slice(Math.max(0, off - 24)) : list, r, g, known, held, rest: [x0, y0], first, size, slow, rate, fps, until: until ?? to }
}
// Is this a course at all, and not a throw or a slide? It has rolled somewhere, and flown, and touched at least two things.
export const isCourse = c => { if (!c) return false; const roll = c.parts.filter(p => p.kind === 'roll' && p.on !== null && p.line), air = c.parts.filter(p => p.kind === 'air'), n = c.parts.reduce((s, p) => s + p.n, 0), all = c.list.length; return roll.length > 0 && air.length > 0 && c.S.length > 1 && c.S.length < 9 && c.odd < 4 + .05 * n && c.S.every(o => dot(o.n, [0, -1]) > .3) && c.parts.length < 26 }

export function learnCourse(c, { draws = 14, tell = () => {} } = {}) {
  const S = c.S.map(o => ({ m: o.m, t: o.t, n: o.n, lo: o.lo, hi: o.hi, end: o.end, sure: o.sure, bounced: o.bounced, rolled: o.places.length })), links = []
  c.S.forEach((o, a) => { for (const l of o.link ?? []) if (!links.some(q => q.a === a && q.b === l.to || q.b === a && q.a === l.to)) links.push({ a, b: l.to }) })
  const on = c.first.kind === 'roll' ? c.first.on ?? null : null, o = on !== null ? S[on] : null, t0 = c.list[0].i, model = { S, links, r: c.r, held: c.held && on !== null, start: { on }, t: c.list.map(p => p.i - t0) }, obs = c.list.flatMap(p => [p.x, p.y]), g = c.g
  const s0 = o ? dot(sub(c.held ? c.rest : [c.list[0].x, c.list[0].y], o.m), o.t) : 0, v0 = o ? dot(c.first.fit.v, o.t) : 0; if (!o) model.start.v = [...c.first.fit.v]
  // When was it let go? It must have been a little before it was seen to move.
  const gone = c.held ? c.list.findIndex(p => Math.hypot(p.x - c.rest[0], p.y - c.rest[1]) > 1.2 + .1 * c.r) : 0, slide = o ? Math.abs(g * o.t[1]) / 1.4 : g, tau = c.held ? Math.max(0, model.t[Math.max(0, gone)] - Math.sqrt(2.4 / Math.max(1e-3, slide))) : 0
  const z = [Math.log(g), .42, ...o ? [s0, model.held ? tau : v0, 0] : [c.list[0].x, c.list[0].y, c.first.fit.v[1]]], prior = [[Math.log(c.known ?? g), c.known ? .03 : .3], [.45, .12], null, null, o ? [0, 1] : null], size = [1e-4, 1e-4, 1e-3, 1e-3, 1e-3], low = [-Infinity, .3, -Infinity, model.held ? 0 : -Infinity, -Infinity], high = [Infinity, 1, Infinity, Infinity, Infinity]
  S.forEach((q, k) => {
    // How it holds the ball back shows in how its speed changes there.
    const drags = c.parts.filter(p => p.on === k && p.kind === 'roll' && p.line && p.n > 8).map(p => { const way = Math.sign(dot(p.fit.v, q.t) + dot(p.fit.a, q.t) * p.n / 2) || 1; return [(g * q.t[1] / 1.42 - dot(p.fit.a, q.t)) * way / (g * Math.abs(q.n[1]) / 1.42), p.n] }), drag = drags.length ? drags.reduce((s, [d, n]) => s + d * n, 0) / drags.reduce((s, [, n]) => s + n, 0) : .02
    z.push(0, 0, Math.max(.001, Math.min(.25, drag)), Math.max(.03, Math.min(.9, q.bounced ? c.S[k].e : .35)), 0); prior.push([0, .8], [0, Math.max(.004, 2 * q.sure)], [.02, .03], [.45, .3], [0, .4 * c.r + 1]); size.push(1e-3, 1e-5, 1e-5, 1e-4, 1e-3); low.push(-5, -.5, 0, .01, -2 * c.r); high.push(5, .5, .4, .98, 2 * c.r)
  })
  const upto = share => Math.max(12, Math.round(share * model.t.length)), misses = (obs, n) => z => { const w = build(model, z), T = times(model, z).slice(0, n), p = run(w, begin(model, z, w), T).at, out = new Array(2 * n); for (let i = 0; i < n; i++) { const q = p[i]; if (!q || !Number.isFinite(q[0] + q[1])) return null; out[2 * i] = Math.max(-80, Math.min(80, q[0] - obs[2 * i])); out[2 * i + 1] = Math.max(-80, Math.min(80, q[1] - obs[2 * i + 1])) } return out }
  const options = { prior, size, low, high, sigma: .6 }; let best = { z }, k = 0; const steps = [.3, .5, .7, .85, 1]
  for (const share of steps) { const f = explainBest(best.z, misses(obs, upto(share)), { ...options, rounds: share < 1 ? 14 : 40 }); if (f) best = f; tell({ part: .4 * ++k / steps.length }) }
  if (best.off === undefined) throw Error('I could not work out this course.')
  const dice = random(13), n01 = bell(dice), left = Math.max(.3, Math.min(1.5, best.off)), ways = []
  for (let k = 0; k < draws; k++) { let e = [n01(), n01()], was = 0; const shaken = model.t.flatMap((t, i) => { const w = Math.exp(-(t - was) / 6), q = Math.sqrt(1 - w * w); was = t; e = e.map(v => w * v + q * n01()); return [obs[2 * i] + left * e[0], obs[2 * i + 1] + left * e[1]] }), p = prior.map(q => q && [q[0] + q[1] * n01() * .7, q[1]]), f = explainBest(best.z, misses(shaken, model.t.length), { ...options, prior: p.map((q, j) => q && low[j] > -Infinity ? [Math.max(low[j], q[0]), q[1]] : q), rounds: 8 }); if (f) ways.push(f.z); tell({ part: .4 + .6 * (k + 1) / draws }) }
  return { model, z: best.z, off: best.off, ways, t0 }
}
