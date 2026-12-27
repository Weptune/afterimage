// What did the ball do in this film: when did it roll, when did it fly, where did it knock into something? And so, where are the planks and
// the floor? Works on the places of the middle of the ball alone.
import { surface } from './course-run.js'
import { solve } from './fit.js'

const mid = a => { const s = [...a].sort((x, y) => x - y), n = s.length >> 1; return s.length % 2 ? s[n] : (s[n - 1] + s[n]) / 2 }, dot = (a, b) => a[0] * b[0] + a[1] * b[1], sub = (a, b) => [a[0] - b[0], a[1] - b[1]], add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]], len = a => Math.hypot(a[0], a[1])

// Fits p + v t + a t² / 2 to a growing stretch, t counted from its first picture. With `g`, the pull is known.
class Fit {
  constructor() { this.n = 0; this.T = new Float64Array(5); this.X = new Float64Array(6); this.q = 0 }
  push(t, x, y) { let p = 1; for (let k = 0; k < 5; k++) { this.T[k] += p; if (k < 3) { this.X[k] += p * x; this.X[k + 3] += p * y } p *= t } this.q += x * x + y * y; this.n++ }
  // The pull is known: then what is left is a straight line in time.
  air(g) {
    const [a, b, c, d, e] = this.T, D = a * c - b * b, out = { p: [0, 0], v: [0, 0], a: g, off: this.q }; if (D < 1e-9) return null
    for (let k = 0; k < 2; k++) { const h = g[k] / 2, y0 = this.X[3 * k] - h * c, y1 = this.X[3 * k + 1] - h * d, p = (c * y0 - b * y1) / D, v = (a * y1 - b * y0) / D; out.p[k] = p; out.v[k] = v; out.off += -2 * h * this.X[3 * k + 2] + h * h * e - p * y0 - v * y1 }
    out.off = Math.max(0, out.off); return out
  }
  free() {
    const [a, b, c, d, e] = this.T, m = a * (c * e - d * d) - b * (b * e - c * d) + c * (b * d - c * c); if (this.n < 4 || m < 1e-6) return null; const out = { p: [0, 0], v: [0, 0], a: [0, 0], off: this.q }
    for (let k = 0; k < 2; k++) {
      const [x, y, z] = [this.X[3 * k], this.X[3 * k + 1], this.X[3 * k + 2]], p = (x * (c * e - d * d) - b * (y * e - d * z) + c * (y * d - c * z)) / m, v = (a * (y * e - z * d) - x * (b * e - c * d) + c * (b * z - c * y)) / m, h = (a * (c * z - d * y) - b * (b * z - c * y) + x * (b * d - c * c)) / m
      out.p[k] = p; out.v[k] = v; out.a[k] = 2 * h; out.off -= p * x + v * y + h * z
    }
    out.off = Math.max(0, out.off); return out
  }
}
export const at = (f, t) => [0, 1].map(k => f.p[k] + f.v[k] * (t - f.t0) + f.a[k] * (t - f.t0) ** 2 / 2), speedAt = (f, t) => [0, 1].map(k => f.v[k] + f.a[k] * (t - f.t0))

// How hard things fall in this film, in pixels for each picture squared, from the stretches that bend the most.
export function pullOf(list) {
  const seen = []; for (const n of [6, 8, 11, 16, 23, 32, 45]) for (let i = 0; i + n <= list.length; i++) { if (list[i + n - 1].i - list[i].i > n) continue; const f = new Fit(); for (let k = i; k < i + n; k++) f.push(list[k].i - list[i].i, list[k].x, list[k].y); const q = f.free(); if (q && Math.sqrt(q.off / n) < (n > 11 ? .45 : .7) && Math.abs(q.a[0]) < .12 * q.a[1] + .05) seen.push({ g: q.a[1], w: n * n * n }) }
  if (seen.length < 4) return null; seen.sort((a, b) => a.g - b.g); let best = null
  for (const { g } of seen) { if (g < .08) continue; let w = 0, s = 0, high = 0; for (const q of seen) { const d = (q.g - g) / (.06 * g); if (Math.abs(d) < 1) { w += q.w; s += q.w * q.g } else if (q.g > g) high += q.w } const v = w - 1.5 * high; if (!best || v > best.v) best = { v, g: s / w } }
  return best?.g ?? null
}

// The whole film as a chain of stretches in which it flies or rolls straight on, as few as will do.
export function stretches(list, g, { noise = .3 } = {}) {
  const N = list.length, cost = new Array(N + 1).fill(Infinity), from = new Array(N + 1).fill(null); cost[0] = 0
  for (let i = 0; i < N; i++) {
    if (!Number.isFinite(cost[i])) continue; const f = new Fit(), t0 = list[i].i; let bad = 0, n = 0, past = 0, flies = null
    for (let j = i; j < N && bad < 6; j++) {
      // One place that is off while the next one is right again is a slip of the tracker, not a knock.
      if (flies && n >= 4 && j + 1 < N) { const off = k => len(sub(at(flies, list[k].i - t0), [list[k].x, list[k].y])); if (off(j) > 1.1 && off(j + 1) < .75 && past < 3) { past++; continue } }
      f.push(list[j].i - t0, list[j].x, list[j].y); n++; const s2 = noise * noise; let least = Infinity
      const put = (kind, fit, c) => { c += 13 * past; least = Math.min(least, c); if (cost[i] + c < cost[j + 1]) { cost[j + 1] = cost[i] + c; from[j + 1] = { i, kind, fit: { ...fit, t0 } } } }
      if (n >= 3) { const q = f.air(g); flies = q && Math.sqrt(q.off / n) < .6 ? { ...q, t0: 0 } : null; if (q) put('air', q, q.off / s2 + 15) }
      if (n >= 4) {
        const q = f.free(); if (q) {
          // It rolls along a line: then the speed changes along the way it goes and not across.
          const T = list[j].i - t0, a = at({ ...q, t0: 0 }, 0), b = at({ ...q, t0: 0 }, T), way = sub(b, a), l = len(way), across = l > 2 ? Math.abs(way[0] * q.a[1] - way[1] * q.a[0]) / l * T * T / 8 : len(q.a) * T * T / 8, fall = len(sub(q.a, g)) < .12 * len(g) && n < 12
          put('roll', q, q.off / s2 + 19 + (across / .25) ** 2 + (fall ? 30 : 0) + (n < 6 && i && j < N - 1 ? 18 : 0) + (n < 12 && l > 2 && Math.abs(dot(way, g)) > .7 * l * len(g) ? 40 : 0))
        }
      }
      // A stretch that has become this poor does not get better again.
      if (n > 8 && least > 60 + 6 * n) bad++
    }
    // A place that fits nowhere, such as a blurred one in a knock.
    if (cost[i] + 13 < cost[i + 1]) { cost[i + 1] = cost[i] + 13; from[i + 1] = { i, kind: 'odd' } }
  }
  const out = []; for (let j = N; j > 0; j = from[j].i) out.unshift({ ...from[j], first: list[from[j].i].i, last: list[j - 1].i, n: j - from[j].i, places: list.slice(from[j].i, j) })
  // A few places between two knocks may also be no more than a blur.
  const main = out.filter(s => s.kind !== 'odd'), keep = least => { const parts = main.filter((p, i) => p.n >= least || !i); return { parts, odd: out.length - parts.length, cost: cost[N] } }; return { ...keep(0), keep }
}

// When one stretch ends and the next begins, and where: the moment at which both say the same place.
export function between(a, b) {
  const lo = a.last - .5, hi = b.first + .5; let best = null; for (let k = 0; k <= 60; k++) { const t = lo + (hi - lo) * k / 60, p = at(a.fit, t), q = at(b.fit, t), d = len(sub(p, q)); if (!best || d < best.d) best = { t, d, p: [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2] } }
  return { ...best, before: speedAt(a.fit, best.t), after: speedAt(b.fit, best.t) }
}
// The straight line through places.
function lineOf(places) { const n = places.length, m = [0, 0]; for (const p of places) { m[0] += p.x / n; m[1] += p.y / n } let xx = 0, xy = 0, yy = 0; for (const p of places) { const a = p.x - m[0], b = p.y - m[1]; xx += a * a; xy += a * b; yy += b * b } const w = Math.atan2(2 * xy, xx - yy) / 2, t = [Math.cos(w), Math.sin(w)], s = places.map(p => dot([p.x - m[0], p.y - m[1]], t)); return { m, t, lo: Math.min(...s), hi: Math.max(...s), sure: Math.sqrt(12 / n) * .3 / Math.max(1, Math.max(...s) - Math.min(...s)) } }

// Planks, table, floor: from where it rolled and where it knocked. Each with the part that was seen and what is known of its ends.
// `join`: how easily a knock counts as one on a plank that is known already. `same`: whether knocks in one line are the same thing. There is not always
// one right answer, so the caller tries several and keeps what explains the film best.
export function readCourse(list, g, r, options = {}) {
  const { join: easy = 1, same: together = true, ends = true, least = 3 } = options
  const up = [-g[0] / len(g), -g[1] / len(g)], { parts, odd, cost } = stretches(list, g, options).keep(least), joints = parts.slice(1).map((b, k) => between(parts[k], b)), S = [], tips = [], room = 1.3 + .05 * r
  const side = (t, v) => { let n = [-t[1], t[0]]; if (dot(n, v) < 0) n = [-n[0], -n[1]]; return n }
  // Surfaces it rolled on, longest first.
  parts.forEach((p, k) => { if (p.kind === 'roll') { const L = p.places, far = Math.hypot(L.at(-1).x - L[0].x, L.at(-1).y - L[0].y); p.line = far > Math.max(4, .5 * r) ? lineOf(L) : null } })
  const join = (k, line, p) => { const o = S[k], pts = [...o.places, ...p.places]; o.places = pts; Object.assign(o, lineOf(pts)); }
  for (const p of parts.filter(p => p.line).sort((a, b) => (b.line.hi - b.line.lo) - (a.line.hi - a.line.lo))) {
    const { m, t, lo, hi } = p.line, k = S.findIndex(o => { const d = side(o.t, up), bend = Math.abs(o.t[0] * t[1] - o.t[1] * t[0]); return bend < .025 + 2.5 * (o.sure + p.line.sure) && [lo, hi].every(q => Math.abs(dot(sub(add(m, t, q), o.m), d)) < room) && dot(sub(m, o.m), o.t) > o.lo - 60 && dot(sub(m, o.m), o.t) < o.hi + 60 })
    if (k >= 0) { join(k, p.line, p); p.on = k } else { S.push({ ...p.line, n: side(t, up), places: [...p.places], hits: [] }); p.on = S.length - 1 }
  }
  S.forEach(o => { o.n = side(o.t, up) })
  // It lies still, or hardly moves: on whatever is under it.
  for (const p of parts) if (p.kind === 'roll' && p.on === undefined) { const c = [mid(p.places.map(q => q.x)), mid(p.places.map(q => q.y))], k = S.findIndex(o => Math.abs(dot(sub(c, o.m), o.n)) < 1.5 * room); p.on = k >= 0 ? k : null; p.still = c }
  // Knocks: a fall that ends in another fall, or in rolling.
  const loose = []
  joints.forEach((q, k) => {
    const a = parts[k], b = parts[k + 1]; q.from = k; if (a.kind !== 'air') return
    const kick = sub(q.after, q.before); if (len(kick) < .25 * len(g) * 3 && b.kind === 'air') return
    if (b.kind === 'roll' && b.on !== null && b.on !== undefined) { q.on = b.on; S[b.on].hits.push(q); return }
    const fit = S.map((o, i) => ({ i, d: Math.abs(dot(sub(q.p, o.m), o.n)), s: dot(sub(q.p, o.m), o.t), o })).filter(({ d, s, o }) => { const far = Math.max(0, o.lo - s, s - o.hi), way = dot(kick, o.n) / len(kick); return d < easy * (1.7 * room + Math.min(20, (.006 + 2 * o.sure) * far)) && (far < 40 || way > .9 && !(o.end?.hi !== undefined && s > o.hi) && !(o.end?.lo !== undefined && s < o.lo)) && way > .5 && dot(q.before, o.n) < 0 && dot(q.after, o.n) > -1 }).sort((x, y) => x.d - y.d)[0]
    // Thrown to the side more than up: it ran into the end of something.
    const steep = dot(kick, up) / len(kick); if (ends && !fit && steep < .72 && steep > -.35 && dot(q.before, kick) < 0) { q.tip = true; const n = [kick[0] / len(kick), kick[1] / len(kick)]; tips.push({ p: q.p, n, e: [q.p[0] - r * n[0], q.p[1] - r * n[1]], q }); return }
    if (fit) { q.on = fit.i; S[fit.i].hits.push(q) } else loose.push(q)
  })
  // Knocks into something it never rolled on. The surface gripped the ball, so along it the speed changed little: that gives the direction.
  while (loose.length) {
    const q = loose.shift(), kick = sub(q.after, q.before); let n = [kick[0] / len(kick), kick[1] / len(kick)]
    // Several in one line are the same thing, for example a floor.
    const same = !together ? [] : loose.filter(w => { const d = sub(w.p, q.p), l = len(d); return l > 6 && Math.abs(dot(d, n)) / l < .2 && dot(sub(w.after, w.before), n) > .8 * len(sub(w.after, w.before)) }); let t = [-n[1], n[0]]
    if (same.length) { const far = same.reduce((x, y) => len(sub(y.p, q.p)) > len(sub(x.p, q.p)) ? y : x), d = sub(far.p, q.p); t = [d[0] / len(d), d[1] / len(d)] } else if (Math.abs(dot(n, up)) > .985) t = [-up[1], up[0]]
    n = side(t, n); const all = [q, ...same], s = all.map(w => dot(sub(w.p, q.p), t)); all.forEach(w => { w.on = S.length; const i = loose.indexOf(w); if (i >= 0) loose.splice(i, 1) })
    S.push({ m: q.p, t, n, lo: Math.min(...s), hi: Math.max(...s), sure: .1, places: [], hits: all })
  }
  return finish({ parts, joints, S, odd, cost, g, r, tips })
}
// The same reading with two surfaces taken for one.
export function merged(read, a, b) {
  const to = k => k === null || k === undefined ? k : k === b ? a : k > b ? k - 1 : k, parts = read.parts.map(p => ({ ...p, on: to(p.on) })), joints = read.joints.map(q => ({ ...q, on: to(q.on) })), up = [-read.g[0] / len(read.g), -read.g[1] / len(read.g)]
  const S = read.S.filter((_, k) => k !== b).map((o, k) => {
    const hits = joints.filter(q => q.on === k && q.before && read.S.some(w => w.hits.some(h => h.from === q.from))), places = k === a ? [...read.S[a].places, ...read.S[b].places] : o.places; if (k !== a) return { m: o.m, t: o.t, n: o.n, lo: o.lo, hi: o.hi, sure: o.sure, places, hits }
    const all = [...places, ...hits.map(q => ({ x: q.p[0], y: q.p[1] }))], l = lineOf(all), wide = l.hi - l.lo > 6 ? l : { ...l, t: read.S[a].t }, d = [-wide.t[1], wide.t[0]]; return { ...wide, n: dot(d, up) < 0 ? [-d[0], -d[1]] : d, places, hits }
  })
  return finish({ ...read, parts, joints, S })
}
// The same reading without one of them: the ball may only have rolled over an end just there.
export function without(read, k) { const to = i => i === null || i === undefined || i === k ? null : i > k ? i - 1 : i; return { ...read, S: read.S.filter((_, i) => i !== k), parts: read.parts.map(p => ({ ...p, on: to(p.on) })), joints: read.joints.map(q => ({ ...q, on: to(q.on) })) } }
function finish(read) {
  const { parts, joints, S, g } = read
  // How much of each was touched, how it bounces, and which ends were seen: where the ball rolled off.
  S.forEach((o, i) => {
    for (const q of o.hits) { const s = dot(sub(q.p, o.m), o.t); o.lo = Math.min(o.lo, s); o.hi = Math.max(o.hi, s) }
    const e = o.hits.map(q => [-dot(q.after, o.n) / dot(q.before, o.n), -dot(q.before, o.n)]).filter(([e, v]) => e > .05 && e < 1.05 && v > .8 * len(g)); o.e = e.length ? Math.min(.95, e.reduce((s, [q, v]) => s + q * v, 0) / e.reduce((s, [, v]) => s + v, 0)) : .3; o.bounced = e.length
    parts.forEach((p, k) => { if (p.on !== i || p.kind !== 'roll' || !parts[k + 1]) return; const q = joints[k], b = parts[k + 1], s = dot(sub(q.p, o.m), o.t), way = dot(q.before, o.t); if (b.kind === 'air') { if (way > 0) o.end = { hi: s, ...o.end?.lo !== undefined ? { lo: o.end.lo } : {} }; else o.end = { lo: s, ...o.end?.hi !== undefined ? { hi: o.end.hi } : {} } } else if (b.on !== i && b.on !== null) (o.link ??= []).push({ to: b.on, s, way }) })
  })
  return read
}
