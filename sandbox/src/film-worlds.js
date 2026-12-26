// More kinds of worlds that a film from the side can show: something swinging on a string, a weight bobbing on a
// spring, and two things that run into each other, on a table or on two strings. video-world.js calls this.
import { make } from './world.js'
import { emptySystems } from './systems.js'
import { KINDS, Runner, cost, count, feel, improve, mismatch, withCause } from './learn.js'

export const G = 9.81
const mid = a => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN }
const sum = a => a.reduce((n, v) => n + v, 0), mean = a => sum(a) / Math.max(1, a.length), clamp = (v, a, b) => v < a ? a : v > b ? b : v
const say = (v, n = 1) => Number(v.toFixed(n)).toString()

// ---------- small fits ----------

// The circle through points that lie on part of one, by its middle and radius.
export function circle(x, y) {
  const mx = mean(x), my = mean(y), u = x.map(v => v - mx), v = y.map(q => q - my), S = (a, b, c) => sum(a.map((p, i) => p * b[i] * (c ? c[i] : 1)))
  const uu = S(u, u), vv = S(v, v), uv = S(u, v), p = .5 * (S(u, u, u) + S(u, v, v)), q = .5 * (S(v, v, v) + S(v, u, u)), d = uu * vv - uv * uv
  if (!(Math.abs(d) > 1e-9)) return null
  let c = { x: mx + (p * vv - q * uv) / d, y: my + (q * uu - p * uv) / d }; c.r = mean(x.map((a, i) => Math.hypot(a - c.x, y[i] - c.y)))
  for (let round = 0; round < 30; round++) {
    const A = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], off = x.map((a, i) => Math.hypot(a - c.x, y[i] - c.y) - c.r), wide = Math.max(.15, 2.5 * mid(off.map(Math.abs)))
    x.forEach((a, i) => { const h = Math.hypot(a - c.x, y[i] - c.y) || 1, J = [(c.x - a) / h, (c.y - y[i]) / h, -1], w = 1 / (1 + (off[i] / wide) ** 2); for (let j = 0; j < 3; j++) { for (let k = 0; k < 3; k++) A[j][k] += w * J[j] * J[k]; A[j][3] -= w * J[j] * off[i] } })
    const s = solve(A); if (!s) break; c = { x: c.x + s[0], y: c.y + s[1], r: c.r + s[2] }; if (Math.hypot(...s) < 1e-4) break
  }
  return { ...c, off: Math.sqrt(mean(x.map((a, i) => (Math.hypot(a - c.x, y[i] - c.y) - c.r) ** 2))) }
}
// Two short arcs say little about how long each string is. But things that hang side by side mostly hang from the same
// height on strings of the same length, so lean towards that as far as the arcs allow.
function sideBySide(arcs) {
  const start = arcs.map(a => a.c); let v = start.flatMap(c => [c.x, c.y, c.r]); const R = mean(start.map(c => c.r)), f = v => {
    const out = []; arcs.forEach(({ p }, n) => { const w = Math.sqrt(12 / p.x.length) / .5; p.x.forEach((x, i) => out.push(w * (Math.hypot(x - v[3 * n], p.y[i] - v[3 * n + 1]) - v[3 * n + 2]))) })
    out.push((v[2] - v[5]) / (.025 * R), (v[1] - v[4]) / (.025 * R)); return out
  }, soft = r => sum(r.map(q => 2 * Math.log1p(q * q / 4)))
  let r = f(v), e = soft(r), damp = 1e-3
  for (let n = 0; n < 60; n++) {
    const J = v.map((_, k) => { const y = [...v]; y[k] += .01; return f(y).map((q, i) => (q - r[i]) / .01) }), w = r.map(q => 1 / (1 + q * q / 4)), A = J.map((a, i) => [...J.map((b, j) => sum(w.map((u, m) => u * a[m] * b[m])) * (i === j ? 1 + damp : 1)), -sum(w.map((u, m) => u * a[m] * r[m]))]), d = solve(A); if (!d) break
    const y = v.map((q, k) => q + d[k]), q = f(y), g = soft(q); if (g < e) { const small = e - g < 1e-7 * e; v = y; r = q; e = g; damp = Math.max(1e-7, damp / 5); if (small) break } else if ((damp *= 10) > 1e6) break
  }
  arcs.forEach((a, n) => { a.c = { x: v[3 * n], y: v[3 * n + 1], r: v[3 * n + 2], off: a.c.off } })
}
function solve(A) {
  const n = A.length, M = A.map(r => [...r])
  for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; if (Math.abs(M[p][i]) < 1e-14) return null; [M[i], M[p]] = [M[p], M[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j] } }
  return M.map((r, i) => r[n] / r[i])
}
// Something that is always pulled back to one place: q'' = -k·pull(q - rest) - slow·q'. Stretches of a recording share
// k, slow and rest. Each has its own beginning. `parts` holds { t, q, k } where k multiplies the shared strength.
function oscillator(parts, bend, [k0, slow0, rest0]) {
  const run = (p, [k, slow, rest], [q0, v0]) => {
    const out = [q0]; let q = q0, v = v0; const a = (q, v) => -k * p.k * bend(q - rest) - slow * v
    for (let i = 1; i < p.t.length; i++) { const n = Math.max(1, Math.ceil((p.t[i] - p.t[i - 1]) * 2)), h = (p.t[i] - p.t[i - 1]) / n; for (let s = 0; s < n; s++) { const a1 = a(q, v), v2 = v + h / 2 * a1, a2 = a(q + h / 2 * v, v2), v3 = v + h / 2 * a2, a3 = a(q + h / 2 * v2, v3), v4 = v + h * a3, a4 = a(q + h * v3, v4); q += h / 6 * (v + 2 * v2 + 2 * v3 + v4); v += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4) } out.push(q) }
    return out
  }
  const off = (p, all, at) => { const m = run(p, all, at); return p.q.map((v, i) => (m[i] - v) / p.noise) }, soft = r => sum(r.map(v => 4.5 * Math.log1p(v * v / 9)))
  // The best beginning of one stretch for given shared numbers.
  const settle = (p, all, at, rounds) => { let r = off(p, all, at), e = soft(r); for (let n = 0; n < rounds; n++) { const h = [.3 * p.noise, .3 * p.noise / Math.max(1, .2 * p.t.length)], J = h.map((d, j) => { const b = [...at]; b[j] += d; const q = off(p, all, b); return q.map((v, i) => (v - r[i]) / d) }), w = r.map(v => 1 / (1 + v * v / 9)), A = [0, 1].map(i => [...[0, 1].map(j => sum(w.map((v, m) => v * J[i][m] * J[j][m]))), -sum(w.map((v, m) => v * J[i][m] * r[m]))]), d = solve(A); if (!d) break; const b = [at[0] + d[0], at[1] + d[1]], q = off(p, all, b), f = soft(q); if (!(f < e)) break; const small = e - f < 1e-4 * e; at = b; r = q; e = f; if (small) break } return { at, e } }
  let all = [k0, slow0, rest0], at = parts.map(p => { const n = Math.min(5, p.t.length - 1); return [p.q[0], (p.q[n] - p.q[0]) / (p.t[n] - p.t[0])] }), e = Infinity
  const total = (all, at, rounds) => { let e = 0; const next = parts.map((p, i) => { const s = settle(p, all, at[i], rounds); e += s.e; return s.at }); return { e, at: next } }
  let now = total(all, at, 12); e = now.e; at = now.at
  let size = [.04 * k0, .15 * Math.sqrt(k0 * parts[0].k), .05 * Math.max(...parts.map(p => Math.max(...p.q) - Math.min(...p.q)))]
  for (let n = 0; n < 60 && size.some((s, j) => s > [1e-5 * k0, 1e-5 * Math.sqrt(k0 * parts[0].k), 1e-6][j]); n++) {
    // A slope and a curve for each number, then a step in all three at once.
    const f = (d) => total(all.map((v, j) => v + d[j]), at, 3), g = [0, 0, 0], H = [0, 0, 0], ups = []
    for (let j = 0; j < 3; j++) { const d = [0, 0, 0]; d[j] = size[j]; const a = f(d); d[j] = -size[j]; const b = f(d); ups.push(a, b); g[j] = (a.e - b.e) / (2 * size[j]); H[j] = (a.e + b.e - 2 * e) / size[j] ** 2 }
    const d = g.map((v, j) => H[j] > 0 ? clamp(-v / H[j], -3 * size[j], 3 * size[j]) : -Math.sign(v) * size[j]), tries = [[d, f(d)], ...[0, 1, 2].flatMap(j => [1, -1].map((s, m) => { const q = [0, 0, 0]; q[j] = s * size[j]; return [q, ups[2 * j + m]] }))].sort((a, b) => a[1].e - b[1].e)[0]
    if (tries[1].e < e - 1e-7) { const gain = e - tries[1].e; all = all.map((v, j) => v + tries[0][j]); at = tries[1].at; e = tries[1].e; if (gain < 1e-5 * e) size = size.map(s => s / 2) } else size = size.map(s => s / 4)
  }
  const left = parts.flatMap((p, i) => { const m = run(p, all, at[i]); return p.q.map((v, k) => m[k] - v) })
  return { k: all[0], slow: all[1], rest: all[2], at, off: Math.sqrt(mean(left.map(v => v * v))), typical: 1.48 * mid(left.map(Math.abs)) }
}

// ---------- what kind of film is it ----------

const list = (points, from, to) => { const i = [], x = [], y = []; for (let k = from; k <= to; k++) if (points[k]) { i.push(k); x.push(points[k].x); y.push(points[k].y) } return { i, x, y } }
const radius = points => mid(points.filter(Boolean).map(p => p.r))
const spread = a => a.length ? Math.max(...a) - Math.min(...a) : 0
// How often it turns round along its own path.
function turns(q) { const wide = .12 * spread(q); let n = 0, way = 0, top = q[0]; for (const v of q) { if (way >= 0 && v < top - wide) { if (way) n++; way = -1; top = v } else if (way <= 0 && v > top + wide) { if (way) n++; way = 1; top = v } else if (way > 0 ? v > top : way < 0 ? v < top : false) top = v } return n }
const angles = (p, c) => p.x.map((v, k) => Math.atan2(v - c.x, p.y[k] - c.y))

// The tracks without places that are clearly not on the line or the arc the rest is on, and where to stop if it was lost.
function tidy(tracks, [from, to], kind) {
  const out = tracks.map(t => {
    const p = list(t, from, to), r = radius(t); let off
    if (kind === 'meet') { const half = mid(p.x), a = p.x.map((v, k) => v < half ? p.y[k] : NaN), b = p.x.map((v, k) => v > half ? p.y[k] : NaN), xa = mid(p.x.filter(v => v < half)), xb = mid(p.x.filter(v => v > half)), far = xb - xa > 4 * r, m = far ? (mid(b) - mid(a)) / (xb - xa) : 0, y0 = mid(p.y.map((v, k) => v - m * p.x[k])); off = p.x.map((v, k) => Math.abs(p.y[k] - m * v - y0)) }
    else { const c = circle(p.x, p.y); if (!c) return t; off = p.x.map((v, k) => Math.abs(Math.hypot(v - c.x, p.y[k] - c.y) - c.r)) }
    const bad = new Set(p.i.filter((_, k) => off[k] > .45 * r)); return bad.size < .4 * p.i.length ? t.map((q, i) => bad.has(i) ? null : q) : t
  })
  let end = to; for (const t of out) for (let i = from, lost = 0; i <= to; i++) { lost = t[i] ? 0 : lost + 1; if (lost > 8 && i > from + .3 * (to - from) && t.slice(i, to + 1).filter(Boolean).length < .3 * (to + 1 - i)) { end = Math.min(end, i - lost); break } }
  return { tracks: out, to: end }
}
// 'swing', 'spring', 'meet' or null for everything that video-world.js reads by itself.
export function kindOf(tracks, [from, to]) {
  const all = tracks.map(t => list(t, from, to)); if (all.some(p => p.i.length < 12)) return null
  if (all.length > 1) {
    const arcs = all.map((p, k) => spread(p.x) > 2 * radius(tracks[k]) && circle(p.x, p.y)), flat = all.every((p, k) => { const m = mid(p.y), r = radius(tracks[k]); return p.y.filter(v => Math.abs(v - m) < .4 * r + .03 * spread(p.x)).length > .8 * p.y.length })
    // A flat arc fits a circle much better than a line.
    const bent = arcs.some((c, k) => c && c.y < mid(all[k].y) && mid(all[k].x.map((v, i) => Math.abs(Math.hypot(v - c.x, all[k].y[i] - c.y) - c.r))) < .4 * mid(all[k].y.map(v => Math.abs(v - mid(all[k].y)))) && spread(all[k].y) > .3 * radius(tracks[k]) && c.r < 4.5 * spread(all[k].x))
    return flat && !bent ? 'meet' : arcs.some(c => c && c.y < mid(all[0].y)) ? 'swing' : null
  }
  const [p] = all, r = radius(tracks[0]), wx = spread(p.x), wy = spread(p.y)
  const c = circle(p.x, p.y), above = c && c.y < Math.min(...p.y) + .4 * c.r && c.r < 40 * wx
  if (above && wx > .5 * wy && c.off < .04 * wx + .5 && turns(angles(p, c)) >= 2 && wx > r) return 'swing'
  // Something that bounces spends most of its time high up. On a spring it is above the middle as long as below.
  const high = p.y.filter(v => v < (Math.max(...p.y) + Math.min(...p.y)) / 2).length / p.y.length
  if (wy > 1.5 * wx && turns(p.y) >= 3 && high > .38 && high < .62) { const s = bob(p); if (s && s.off < .12 * wy) return 'spring' }
  return null
}

// ---------- reading them ----------

// When it is let go: the last moment it hung still before it first moved fast.
export function release(points, [from, to]) {
  const p = list(points, from, to), step = p.i.map((_, k) => { const a = Math.max(0, k - 2), b = Math.min(p.i.length - 1, k + 2); return Math.hypot(p.x[b] - p.x[a], p.y[b] - p.y[a]) / (p.i[b] - p.i[a]) }), top = [...step].sort((a, b) => b - a)[Math.floor(.03 * step.length)]
  // Held means still for a while. A swing also stops at each end, but only for a moment.
  const first = step.findIndex(v => v > .5 * top); let k = first; while (k > 0 && step[k - 1] > .16 * top) k--
  const held = step.slice(Math.max(0, k - 17), Math.max(0, k - 2)), still = held.filter(v => v < .12 * top).length
  return p.i[held.length > 2 && still > .65 * held.length && (still > 8 || k < 18) ? k : 0]
}
const apart = (tracks, i) => { const [a, b] = tracks.map(t => t[i]); return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : Infinity }
// Stretches in which the two do not touch. Fast ones can meet and part between two pictures: then the distance has a
// sharp lowest point.
function alone(tracks, from, to, near) { if (tracks.length < 2) return [[from, to]]; const out = []; let a = null; for (let i = from; i <= to + 1; i++) { const g = apart(tracks, i), low = g < 1.7 * near && g < apart(tracks, i - 1) && g <= apart(tracks, i + 1) && g < apart(tracks, i - 3) - .02 * near && g < apart(tracks, i + 3) - .02 * near, free = i <= to && g > near && !low; if (free && a === null) a = i; if (!free && a !== null) { if (i - a > 13) out.push([a + 2, i - 3]); a = null } } return out }

function readSwing(tracks, from, to) {
  const near = 1.08 * sum(tracks.map(radius)), arcs = tracks.map(t => { const p = list(t, from, to); return { p, c: circle(p.x, p.y) } })
  if (arcs.length > 1) sideBySide(arcs)
  const parts = [], free = alone(tracks, from, to, near)
  arcs.forEach(({ c }, n) => { for (const [a, b] of free) { const p = list(tracks[n], a, b); if (p.i.length < 8) continue; const q = angles(p, c); parts.push({ n, t: p.i.map(v => v), q, k: 100 / c.r, noise: .5 / c.r }) } })
  if (!parts.length) throw Error('The two are never apart long enough to see how they swing.')
  // A first idea of how fast it swings, from how hard it speeds up at each place. Only stretches in which it moves say something.
  let up = 0, down = 0; for (const p of parts) for (let i = 4; i < p.t.length - 4; i++) { const a = (p.q[i + 4] - 2 * p.q[i] + p.q[i - 4]) / 16, s = p.k * Math.sin(p.q[i]); up -= a * s; down += s * s }
  const k0 = up / down; if (!(k0 > 0)) throw Error('This does not swing back and forth by itself.')
  const best = [1, .85, 1.18].map(f => oscillator(parts, Math.sin, [k0 * f, 0, 0])).sort((a, b) => a.typical - b.typical)[0]
  return { arcs, parts, ...best, pull: 100 * best.k, near }
}
function bob(p) {
  const w = turns(p.y); if (w < 2) return null
  const half = (p.i.at(-1) - p.i[0]) / w, k0 = (Math.PI / half) ** 2, part = [{ t: p.i, q: p.y, k: 1, noise: .5 }]
  return [1, .9, 1.12].map(f => oscillator(part, v => v, [k0 * f, 0, mean(p.y)])).sort((a, b) => a.off - b.off)[0]
}

// ---------- parts of an explanation that only these worlds have ----------

const many = v => new Array(8).fill(v)
Object.assign(KINDS, {
  // In proportion to how fast it goes, always equally hard, as when it rubs, and with the square of the speed, as in air.
  slows: { title: 'What slows it down', step: [.1, .05, .05], lo: [0, 0, 0], hi: [20, 20, 20], words: () => '',
    put: (w, [slow, rub, air], on, id) => { w.systems.pushes = [...(w.systems.pushes ?? []), { id, name: 'Slowing', spots: [], reach: 1, slow, rub, air }] } },
  // Where on its circle each one starts, and how fast.
  swing: { title: 'How it was let go', step: [.02, .1, .02, .1], lo: many(-30), hi: many(30), words: () => '',
    put: (w, p, on, id, thrown, data) => data.hang.forEach((h, n) => { const a = h.angle + p[2 * n], v = h.length * p[2 * n + 1]; w.items[n] = { ...w.items[n], pos: [h.hook[0] + h.length * Math.sin(a), h.hook[1] - h.length * Math.cos(a), 0], vel: [v * Math.cos(a), v * Math.sin(a), 0] } }) },
  // How hard everything falls in the picture, which is to say how large everything is.
  pull: { title: 'How large it is', step: [.02], lo: [-.35], hi: [.35], words: () => '', put: (w, [k]) => { w.gravity *= Math.exp(k) } },
  // Rolling things are slowed down always equally hard, each in its own way.
  rolls: { title: 'What slows them down', step: [.02, .02], lo: [0, 0], hi: [20, 20], words: () => '',
    put: (w, p, on, id) => { w.systems.pushes = [...(w.systems.pushes ?? []), ...p.map((rub, n) => ({ id: id + '-' + n, name: w.items[n].name + ' rolling', spots: [], reach: 1, rub, only: [w.items[n].id] }))] } },
  // The same for a spring, and how stiff it is (in the logarithm).
  bob: { title: 'A spring', step: [.05, .05, .02], lo: many(-30), hi: many(30), words: () => '',
    put: (w, [y, vy, k], on, id, thrown, { size }) => { const o = w.items[0], l = w.systems.links[0]; w.items[0] = { ...o, pos: [o.pos[0], o.pos[1] + y * size, 0], vel: [o.vel[0], vy * size * 10, 0] }; w.systems.links = [{ ...l, stiffness: l.stiffness * Math.exp(k) }] } },
  // Two things on a table.
  roll2: { title: 'How they roll', step: [.02, .02], lo: many(-30), hi: many(30), words: () => '',
    put: (w, p, on, id, thrown, { speed }) => p.forEach((v, n) => { const o = w.items[n]; w.items[n] = { ...o, vel: [v * speed, 0, 0], spin: [0, 0, -v * speed / (o.size[0] / 2)] } }) },
})

// ---------- building the world ----------

export function filmWorld(tracks, fps, [from, to], kind, { size = null, slow = null, learnFrom = 1, names = null, bottom = null, shape = 'Ball' } = {}) {
  const r = tracks.map(radius), notes = [], two = tracks.length > 1
  if (kind !== 'spring') ({ tracks, to } = tidy(tracks, [from, to], kind))
  if (kind !== 'meet') { const at = tracks.map(t => release(t, [from, to])); from = Math.max(...at) }
  while (from < to && tracks.some(t => !t[from])) from++
  // They touch where the distance between them stops getting smaller. That also says how large they are, better than an edge.
  let touch = null, solid = r
  if (two) { const gap = []; for (let i = from; i <= to; i++) gap.push(apart(tracks, i)); const low = kind === 'meet' ? 2 * Math.sqrt(r[0] * r[1]) : r[0] + r[1]
    for (let k = 3; k < gap.length - 3 && touch === null; k++) if (gap[k] < 1.6 * low && gap[k] <= Math.min(...gap.slice(k - 3, k + 4)) + .15) { touch = from + k; const near = Math.min(1.06, gap[k] / low); solid = r.map(v => v * clamp(near, .7, 1.3)) } }
  const end = Math.max(from + 11, Math.round(from + learnFrom * (to - from))), color = ['#ff783d', '#4f7df3'], called = names ?? (two ? ['Ball 1', 'Ball 2'] : [shape === 'Box' ? 'Weight' : 'Ball'])
  if (end > to) throw Error('The part of the film is too short.')
  if (touch !== null && touch > end - 5) { touch = null; solid = r }
  const frames = []; for (let i = from; i <= to; i++) frames.push(i)
  let px, rate, world, clip, view, there, cause, more = {}, links = []
  const mass = n => Number((Math.max(.05, 500 * (2 * solid[0] / px) ** 3) * (solid[n] / solid[0]) ** 3).toPrecision(2))
  const ball = (n, pos, extra = {}) => make(shape === 'Box' && !two ? 'Box' : 'Ball', pos, { name: called[n], size: [0, 1, 2].map(() => 2 * solid[n] / px), mass: mass(n), bounce: .8, friction: .2, drag: 0, color: color[n], ...extra })
  if (kind === 'swing') {
    const m = readSwing(tracks, from, end)
    // It swings by falling, so like everything that falls it is a ruler and a clock.
    if (size && !slow) { slow = Math.sqrt(G * 2 * r[0] / size / m.pull) / fps; if (slow > .8 && slow < 1.25) slow = 1; else notes.push(slow > 1 ? `The film looks slowed down ${slow.toFixed(1)} times, judging by how it swings.` : `The film looks sped up, or the size is not right.`) }
    slow ??= 1; rate = fps * slow; px = m.pull * rate * rate / G
    const hooks = m.arcs.map(a => a.c), c0 = hooks[0], tilt = m.rest, turn = (dx, dy) => [dx * Math.cos(tilt) - dy * Math.sin(tilt), dx * Math.sin(tilt) + dy * Math.cos(tilt)]
    const long = Math.max(...hooks.map(c => c.r)) / px, high = Math.max(1.25 * long + r[0] / px, bottom ? (bottom - c0.y) / px : 0)
    there = p => { const [x, d] = turn((p.x - c0.x) / px, (p.y - c0.y) / px); return [x, high - d, 0] }
    view = { type: 'turn', x: c0.x, y: c0.y, tilt, high, px }
    const hang = hooks.map((c, n) => { const s = m.parts.findIndex(p => p.n === n), at = m.at[s], first = tracks[n][from], hook = there(c); return { hook, length: c.r / px, angle: Math.atan2(first.x - c.x, first.y - c.y) - tilt, speed: m.parts[s].t[0] - from < 4 ? at[1] * rate : 0 } })
    const items = [...hang.map((h, n) => ball(n, [h.hook[0] + h.length * Math.sin(h.angle), h.hook[1] - h.length * Math.cos(h.angle), 0])), ...hang.map((h, n) => make('Box', h.hook, { name: two ? `Hook ${n + 1}` : 'Hook', size: [.02, .02, .02].map(v => v * Math.max(.4, h.length * 2)), dynamic: false, color: '#59606b' }))]
    links = hang.map((h, n) => ({ id: 'string-' + (n + 1), name: two ? `String ${n + 1}` : 'String', type: 'rope', a: items[hang.length + n].id, b: items[n].id, anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: h.length }))
    world = { name: 'From a video', gravity: G, floor: true, items, systems: { ...emptySystems(), links } }
    cause = [{ kind: 'swing', p: hang.flatMap(h => [0, h.speed]), data: { hang } }, { kind: 'pull', p: [0] }, { kind: 'slows', p: [clamp(m.slow * rate, 0, 5), 0, 0] }]
    const wide = m.arcs.map(({ p, c }) => spread(angles(p, c)) * 90 / Math.PI)
    notes.push(hangs(hang))
    more = { hang, swings: rate * Math.sqrt(m.pull / hooks[0].r) / (2 * Math.PI), wide }
  } else if (kind === 'spring') {
    if (!size) throw Error('How wide is the thing in the film? A spring does not tell how large things are.')
    slow ??= 1; rate = fps * slow; px = 2 * r[0] / size
    const p = list(tracks[0], from, end), m = bob(p); if (!m) throw Error('It has to go up and down at least once.')
    const stiff = m.k * rate * rate, sag = G / stiff, x0 = mid(p.x), long = Math.max(1.6 * sag, sag + 6 * r[0] / px, spread(p.y) / px + 4 * r[0] / px), rest = long - sag, high = Math.max(1.8 * long + spread(p.y) / px, .3)
    there = q => [(q.x - x0) / px, high - long - (q.y - m.rest) / px, 0]; view = { type: 'up', x: x0, y: m.rest, high: high - long, px }
    // Only up and down is followed. What little it swings is left out.
    const flat = there; there = q => { const w = flat(q); return [0, w[1], 0] }; more.side = p.x.map(v => (v - x0) / px)
    const first = tracks[0][from], thing = ball(0, there(first), { name: called[0] === 'Ball' ? 'Weight' : called[0] }), hook = make('Box', [0, high, 0], { name: 'Hook', size: [3 * r[0] / px, .4 * r[0] / px, 2 * r[0] / px], dynamic: false, color: '#59606b' })
    links = [{ id: 'spring-1', name: 'Spring', type: 'spring', a: hook.id, b: thing.id, anchorA: [0, 0, 0], anchorB: [0, 0, 0], restLength: rest, stiffness: stiff * thing.mass, damping: 0 }]
    world = { name: 'From a video', gravity: G, floor: true, items: [thing, hook], systems: { ...emptySystems(), links } }
    cause = [{ kind: 'bob', p: [0, -m.at[0][1] * rate / (r[0] * 10), 0], data: { size: r[0] / px } }, { kind: 'slows', p: [clamp(m.slow * rate, 0, 5), 0, 0] }]
    notes.push(`It goes up and down ${say(Math.sqrt(stiff) / (2 * Math.PI), 2)} times a second. The spring is stretched by ${say(100 * sag, 1)} cm when it hangs still.`)
    more = { ...more, swings: Math.sqrt(stiff) / (2 * Math.PI), sag }
  } else {
    if (!size) throw Error('How wide is the first thing in the film? Nothing falls in it, so I cannot tell.')
    slow ??= 1; rate = fps * slow; px = 2 * r[0] / size
    const all = tracks.map(t => list(t, from, end)), x = all.flatMap(p => p.x), y = all.flatMap((p, n) => p.y.map(v => v - mid(p.y))), mx = mean(x), tilt = Math.atan(sum(x.map((v, k) => (v - mx) * y[k])) / sum(x.map(v => (v - mx) ** 2))), c = Math.cos(tilt), s = Math.sin(tilt), O = tracks[0][from]
    const along = p => ((p.x - O.x) * c + (p.y - O.y) * s) / px, side = all.map(p => mid(p.x.map((v, k) => -(v - O.x) * s + (p.y[k] - O.y) * c)))
    there = (p, n = 0) => [along(p), solid[n] / px, 0]; view = { type: 'line', x: O.x, y: O.y, tilt, side, px }
    const items = tracks.map((t, n) => ball(n, there(t[from], n), { friction: .15, bounce: .9 })), far = tracks.flatMap(t => list(t, from, to).x.map((v, k) => v / px)), wide = 3 * spread(far) + 1
    items.push(make('Box', [0, -.01, 0], { name: 'Table', size: [2 * wide, .02, Math.max(.2, 12 * r[0] / px)], dynamic: false, bounce: 0, friction: .15, color: '#c9a26d' }))
    world = { name: 'From a video', gravity: G, floor: false, items, systems: emptySystems() }
    const speeds = all.map((p, n) => { const k = Math.max(4, Math.min(14, p.i.length >> 1)), hit = touch === null ? -1 : p.i.findIndex(i => i >= touch - 2), e = hit > 5 ? Math.min(hit, k * 3) : k; return (along({ x: p.x[e], y: p.y[e] }) - along({ x: p.x[0], y: p.y[0] })) / ((p.i[e] - p.i[0]) / rate) }), speed = Math.max(...speeds.map(Math.abs), 1e-3)
    cause = [{ kind: 'roll2', p: speeds.map(v => v / speed), data: { speed } }, { kind: 'rolls', p: [.03, .03] }]
    more = { speeds }
    notes.push(touch !== null ? 'They run into each other.' : 'They do not touch in this part.')
  }
  // What the first knock tells: how heavy each is, and how well they bounce off each other.
  if (two && touch !== null) { cause.push({ kind: 'weight', on: 1, p: [Math.log(1)] }, { kind: 'knock', p: [.8] }, ...kind === 'swing' ? [{ kind: 'reach', p: [0] }] : []) }
  const times = frames.map(i => (i - from) / rate), paths = tracks.map((t, n) => frames.map(i => t[i] ? there(t[i], n) : null)), cut = end - from + 1
  clip = { own: true, times: times.slice(1, cut), bodies: tracks.map((_, n) => n), tracks: paths.map(p => p.slice(1, cut)), noise: Math.max(.0004, .45 / px, .02 * r[0] / px) }
  return { kind, count: tracks.length, world, clip, cause, times, paths, path: paths[0], frames, px, rate, slow, size: 2 * r[0] / px, r, notes, view, straight: false, slope: null, hits: [], sway: [], learned: cut, touch, two, ...more }
}
// How near their middles come before they touch. An edge in a film is not sharp enough to say.
KINDS.reach = { title: 'How large they are', step: [.03], lo: [-.2], hi: [.2], words: () => '', put: (w, [k]) => w.items.forEach((o, i) => { if (o.dynamic) w.items[i] = { ...o, size: o.size.map(v => v * Math.exp(k)) } }) }
KINDS.knock = { title: 'How well they bounce off each other', step: [.06], lo: [0], hi: [1], put: (w, [b]) => w.items.forEach((o, i) => { if (o.dynamic) w.items[i] = { ...o, bounce: b } }), words: ([b]) => `They keep ${say(100 * b, 0)}% of their speed when they knock into each other.` }

// Where a place in the world is in the picture. `n` is which of the two things it is.
export function placeIn({ type, x, y, tilt, high, px, side }, [a, b], n = 0) {
  const c = Math.cos(tilt ?? 0), s = Math.sin(tilt ?? 0)
  if (type === 'turn') { const d = high - b; return [x + (a * c + d * s) * px, y + (-a * s + d * c) * px] }
  if (type === 'line') return [x + a * px * c - side[n] * s, y + a * px * s + side[n] * c]
  return [x + a * px, y + (high - b) * px]
}

// And back again: which place in the world a place in the picture is.
export function placeOut({ type, x, y, tilt, high, px }, [p, q]) {
  const c = Math.cos(tilt ?? 0), s = Math.sin(tilt ?? 0), a = (p - x) / px, b = (q - y) / px
  if (type === 'turn') return [a * c - b * s, high - (a * s + b * c), 0]
  if (type === 'line') return [a * c + b * s, 0, 0]
  return [a, high - b, 0]
}

// ---------- learning ----------

export function learnMore(v, { tell = () => {}, known = null } = {}) {
  const runner = new Runner(new Map()), sigma = Math.max(.0006, v.clip.noise)
  // Two that keep knocking into each other for long soon tell nothing new, and every try has to run through all of it.
  const enough = v.two && v.kind === 'swing' ? Math.max(40, v.clip.times.findIndex(t => t > 6.5)) : Infinity, some = enough > 40 && enough < v.clip.times.length ? { ...v.clip, times: v.clip.times.slice(0, enough), tracks: v.clip.tracks.map(t => t.slice(0, enough)) } : v.clip
  const clip = { ...some, sigma, knock: some.times.length, tol: some.tracks.map(t => t.map(() => sigma)) }
  const ctx = { runner, edges: true, base: v.world, clips: [clip], thrown: 0, S: { m: 1, a: 1, r: 1, N: 1, k: 1 } }, n = count([clip]) * 2 / 3
  // Only some of the numbers can be read from the beginning. The rest are held as they are until the film can tell.
  const fit = (cause, share, rounds, held = []) => { const c = cause.filter(q => !held.includes(q.kind)), ctx2 = { ...ctx, base: withCause(v.world, cause.filter(q => held.includes(q.kind)), 0) }, got = improve(ctx2, c, share, rounds); let k = 0; return { cause: cause.map(q => held.includes(q.kind) ? q : got.cause[k++]), cost: got.cost } }
  const T = clip.times.length + 1, first = v.touch === null ? 1 : clamp((v.touch - v.frames[0]) / T, 6 / T, 1); let best = null
  if (v.touch === null) { best = fit(v.cause, T > 90 ? .4 : 1, 8, ['slows', 'pull']); best = fit(best.cause, 1, 12); best = feel(ctx, best) }
  else {
    // Before the first knock nothing says how heavy they are. Try a few guesses just after it, and go on with the best.
    const before = fit(v.cause, first * .97, 10, ['slows', 'pull', 'weight', 'knock', 'reach', ...first * T < 40 ? ['rolls'] : []]).cause, short = Math.min(1, first + Math.max(.12, 14 / T)), tries = []
    for (const k of [0, -1, 1]) for (const b of [.85, .4]) { tell({ part: .3 * tries.length / 6 }); tries.push(fit(before.map(c => c.kind === 'weight' ? { ...c, p: [k] } : c.kind === 'knock' ? { ...c, p: [b] } : c), short, 7, ['slows', 'pull'])) }
    tries.sort((a, b) => a.cost - b.cost)
    // What fitted the first half is a good place to start from.
    if (known && known.length === v.cause.length) best = feel(ctx, fit(v.cause.map((c, i) => ({ ...c, p: known[i].p })), 1, 12))
    if (!best || best.cost > 1.5 * n) for (const [i, t] of tries.slice(0, best ? 1 : 2).entries()) { let c = t.cause; for (const share of [.3, .5, .75].filter(s => s > short * 1.15)) { tell({ part: .3 + .7 * (i + share) / 2 }); c = fit(c, share, 6, share < .5 ? ['slows', 'pull'] : []).cause } const got = fit(c, 1, 10); if (!best || got.cost < best.cost) best = got; if (best.cost < 1.5 * n) break }
    best = feel(ctx, best)
  }
  const world = withCause(v.world, best.cause, 0), says = [], w = world.items; grow(v, world)
  if (v.two && best.cause.some(c => c.kind === 'weight')) { const q = w[1].mass / w[0].mass; says.push(q > .87 && q < 1.15 ? `${w[0].name} and ${w[1].name} are equally heavy.` : q > 1 ? `${w[1].name} is ${say(q, 1)} times as heavy as ${w[0].name}.` : `${w[0].name} is ${say(1 / q, 1)} times as heavy as ${w[1].name}.`); says.push(KINDS.knock.words(best.cause.find(c => c.kind === 'knock').p)) }
  const slow = best.cause.find(c => c.kind === 'slows')?.p
  return { world, vel: [0, 0, 0], cause: best.cause, says, off: Math.sqrt(2 * best.cost / n) * sigma, noise: sigma, others: [], runs: runner.runs }
}
// If things swing faster or slower than the size of the picture was thought to mean, everything is smaller or larger.
function grow(v, world) {
  const s = v.kind === 'swing' ? G / world.gravity : 1; v.wide = s; if (s === 1) return
  world.gravity = G; const by = a => a.map(q => q * s)
  world.items = world.items.map(o => ({ ...o, pos: by(o.pos), size: by(o.size), vel: by(o.vel) })); world.systems = { ...world.systems, links: world.systems.links.map(l => ({ ...l, length: l.length * s })), pushes: world.systems.pushes.map(p => ({ ...p, rub: p.rub * s, air: p.air / s })) }
  v.paths = v.paths.map(t => t.map(p => p && by(p))); v.path = v.paths[0]; v.px /= s; v.size *= s; v.view = { ...v.view, high: v.view.high * s, px: v.view.px / s }
  v.hang = v.hang.map(h => ({ ...h, hook: by(h.hook), length: h.length * s })); v.notes = v.notes.map(t => t.startsWith('They hang') || t.startsWith('It hangs') ? hangs(v.hang) : t)
}
const hangs = hang => hang.length > 1 ? `They hang on strings of ${hang.map(h => say(100 * h.length, 0)).join(' and ')} cm.` : `It hangs ${say(100 * hang[0].length, 0)} cm below its hook, judging by how it swings.`
export const runMore = (v, world, times = v.times.slice(1)) => new Runner(new Map()).run(world, { own: true, times, bodies: v.clip.bodies, tracks: [] })

// First the test, on the part it has not seen, then all of it. The same shape as learnFilm in video-world.js.
export function learnFilmMore(tracks, fps, range, kind, { test = true, tell, ...options } = {}) {
  let check = null
  if (test) {
    const v = filmWorld(tracks, fps, range, kind, { ...options, learnFrom: .5 }), got = learnMore(v, { tell: p => tell?.({ part: .4 * p.part }) }), p = runMore(v, got.world), off = [], ahead = []
    v.paths.forEach((path, n) => { const late = path.slice(v.learned), before = path.slice(0, v.learned).findLast(Boolean); let last = before, far = 0; late.forEach((q, i) => { if (!q) return; const m = p[n][v.learned + i - 1]; off.push(Math.hypot(q[0] - m[0], q[1] - m[1])); if (last) far += Math.hypot(q[0] - last[0], q[1] - last[1]); last = q }); ahead.push(far) })
    if (off.length) check = { v, got, mean: mean(off), most: Math.max(...off), ahead: Math.max(...ahead) }
  }
  const v = filmWorld(tracks, fps, range, kind, options); return { v, ...learnMore(v, { known: check?.got.cause, tell: p => tell?.({ part: check ? .4 + .6 * p.part : p.part }) }), test: check }
}
// What if: a longer string, another weight, the Moon, a string that breaks after `cut` seconds.
export function changeMore(v, learned, { length, gravity, heavy, stiff, speed, bounce, cut } = {}) {
  const w = structuredClone(learned.world), all = w.items.filter(o => o.dynamic), at = k => k === 'swing' && v.kind === k
  if (gravity !== undefined) w.gravity = gravity
  if (speed !== undefined) { const o = all[0]; o.vel = o.vel.map(x => x * speed); if (o.spin) o.spin = o.spin.map(x => x * speed) }
  if (bounce !== undefined) for (const o of all) o.bounce = bounce
  // On a spring it is the weight itself. Of two things it is the first.
  if (heavy !== undefined) all[0].mass *= heavy
  if (stiff !== undefined) for (const l of w.systems.links) l.stiffness *= stiff
  if (length !== undefined && at('swing')) w.systems.links.forEach((l, n) => { const o = all[n], hook = w.items.find(i => i.id === l.a); l.length *= length; o.pos = o.pos.map((x, k) => hook.pos[k] + (x - hook.pos[k]) * length); if (o.pos[1] - o.size[1] / 2 < .02 || hook.pos[1] - l.length - o.size[1] / 2 < .02) w.floor = false })
  if (cut !== undefined) w.systems.triggers = w.systems.links.slice(0, 1).map(l => ({ id: 'cut', name: 'The string breaks', when: { type: 'time', at: cut }, mode: 'once', do: [{ target: l.id, action: 'break' }] }))
  return { world: w, vel: [0, 0, 0] }
}
