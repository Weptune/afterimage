// Two arms joined end to end, as in a double pendulum, from a film in which only the last one was followed. Where the
// hidden joints are, how long and how heavy the arms are, and what rubs. Then what they do next, and for how long
// anyone could know that. video-world.js calls this.
import { make } from './world.js'
import { emptySystems } from './systems.js'

const G = 9.81, sum = a => a.reduce((n, v) => n + v, 0), mean = a => sum(a) / Math.max(1, a.length), clamp = (v, a, b) => v < a ? a : v > b ? b : v
const mid = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN }
const say = (v, n = 1) => Number(v.toFixed(n)).toString(), wrap = a => a - 2 * Math.PI * Math.round(a / (2 * Math.PI))
function solve(A) {
  const n = A.length, M = A.map(r => [...r])
  for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; if (Math.abs(M[p][i]) < 1e-13) return null; [M[i], M[p]] = [M[p], M[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j] } }
  return M.map((r, i) => r[n] / r[i])
}
// Least squares for rows [a1, a2, …, target].
const line = rows => { const n = rows[0].length - 1; return solve(Array.from({ length: n }, (_, i) => Array.from({ length: n + 1 }, (_, j) => sum(rows.map(r => r[i] * r[j]))))) }

// ---------- where the joints are ----------

// The bar's middle c and direction u say where its joint is: c - r·u. That joint goes round the first one on a circle.
// Which end of the bar is which is not known, but it does not change from one picture to the next.
function joints(list) {
  const mx = mean(list.map(p => p.x)), my = mean(list.map(p => p.y)), S = Math.max(...list.map(p => Math.hypot(p.x - mx, p.y - my))), q = list.map(p => ({ i: p.i, c: [(p.x - mx) / S, (p.y - my) / S], u: [Math.cos(p.angle), Math.sin(p.angle)] }))
  const runs = []; let run = [], a = 0, v = 0
  for (const p of q) {
    const last = run.at(-1), gap = last ? p.i - last.i : 0, t = Math.atan2(p.u[1], p.u[0]); if (last && gap > 4) { runs.push(run); run = [] }
    if (run.length) { const want = a + v * gap, d = t - want, near = want + d - Math.PI * Math.round(d / Math.PI); v = (near - a) / gap; a = near } else { a = t; v = 0 }
    run.push({ ...p, u: [Math.cos(a), Math.sin(a)] })
  }
  runs.push(run)
  const off = ({ c, u }, [x, y, r, L]) => { const e = [1, -1].map(s => Math.hypot(c[0] - s * r * u[0] - x, c[1] - s * r * u[1] - y) - L); return Math.abs(e[0]) < Math.abs(e[1]) ? e[0] : e[1] }
  let best = null; const long = runs.filter(r => r.length > 9).flatMap(r => { const out = [r]; for (let k = 0; k + 24 < r.length; k += 12) out.push(r.slice(k, k + 24)); return out })
  for (const r of long) {
    const s = line(r.map(({ c, u }) => [2 * (c[0] * u[0] + c[1] * u[1]), 2 * c[0], 2 * c[1], -2 * u[0], -2 * u[1], 1, c[0] ** 2 + c[1] ** 2])); if (!s) continue
    const at = [s[1], s[2], Math.abs(s[0])], L = Math.sqrt(Math.max(0, s[5] - s[0] ** 2 + s[1] ** 2 + s[2] ** 2)); if (!(L > .1 && L < 3 && at[2] < 3)) continue
    let g = [...at, L], e = 0
    for (let n = 0; n < 40; n++) { const f = q.map(p => off(p, g)), wide = Math.max(.004, 1.5 * mid(f.map(Math.abs))), w = f.map(v => 1 / (1 + (v / wide) ** 2) ** 2), J = g.map((_, k) => { const h = [...g]; h[k] += 1e-5; return q.map((p, i) => (off(p, h) - f[i]) / 1e-5) }), d = solve(J.map((a, i) => [...J.map((b, j) => sum(w.map((v, m) => v * a[m] * b[m])) + (i === j ? 1e-9 : 0)), -sum(w.map((v, m) => v * a[m] * f[m]))])); if (!d) break; g = g.map((v, k) => v + clamp(d[k], -.2, .2)); if (Math.hypot(...d) < 1e-7) break }
    e = q.filter(p => Math.abs(off(p, g)) < .02).length / q.length; if (g[2] > .02 && g[3] > .05 && (!best || e > best.e)) best = { g, e }
  }
  if (!best || best.e < .5) return null
  const [x, y, r, L] = best.g; return { x: mx + S * x, y: my + S * y, r: S * r, L: S * L, share: best.e, off: S * mid(q.map(p => Math.abs(off(p, best.g)))) }
}
// The angles of both arms in one picture, from straight down. Nothing when both ends of the bar could be the joint.
function pose(p, g) {
  const ways = [1, -1].map(s => { const u = [s * Math.cos(p.angle), s * Math.sin(p.angle)], e = [p.x - g.r * u[0] - g.x, p.y - g.r * u[1] - g.y]; return { off: Math.abs(Math.hypot(...e) - g.L), at: [Math.atan2(e[0], e[1]), Math.atan2(u[0], u[1])] } }).filter(w => w.off < .035 * g.L)
  return ways.length === 1 ? ways[0].at : null
}

// ---------- how they move ----------

// With the turning weight of the last arm as 1: `a` that of the first arm with the last one on its end, `b` how strongly
// the two pull on each other, g1 and g2 how hard gravity turns each, and what rubs in each joint, dry and with the speed.
function pull(m, y, o) {
  const [a, b, g1, g2, d1, v1, d2, v2, tilt] = m, D = y[0] - y[2], c = b * Math.cos(D), s = b * Math.sin(D), r = y[1] - y[3], soft = .02 * Math.sqrt(g2 / .007)
  const t2 = v2 * r + d2 * Math.tanh(r / soft), t1 = v1 * y[1] + d1 * Math.tanh(y[1] / soft), A = -s * y[3] * y[3] - g1 * Math.sin(y[0] - tilt) - t1 - t2, B = s * y[1] * y[1] - g2 * Math.sin(y[2] - tilt) + t2, q = a - c * c
  o[0] = y[1]; o[1] = (A - c * B) / q; o[2] = y[3]; o[3] = (a * B - c * A) / q
}
// Both angles at each of the times. `from` is [angle 1, speed 1, angle 2, speed 2] at time 0.
export function swingArms(m, from, times) {
  let y = [...from], t = 0; const k = [0, 1, 2, 3].map(() => [0, 0, 0, 0]), z = [0, 0, 0, 0], step = .25 * Math.sqrt(.007 / m[3]), out = []
  for (const T of times) {
    const n = Math.max(1, Math.ceil((T - t) / step)), h = (T - t) / n
    if (h > 0) for (let i = 0; i < n; i++) { pull(m, y, k[0]); for (const [q, w] of [[0, .5], [1, .5], [2, 1]]) { for (let j = 0; j < 4; j++) z[j] = y[j] + w * h * k[q][j]; pull(m, z, k[q + 1]) } for (let j = 0; j < 4; j++) y[j] += h / 6 * (k[0][j] + 2 * k[1][j] + 2 * k[2][j] + k[3][j]) }
    t = T; out.push([y[0], y[2], y[1], y[3]])
  }
  return out
}

// ---------- from a film ----------

const place = (g, q) => [g.x + g.L * Math.sin(q[0]) + g.r * Math.sin(q[1]), g.y + g.L * Math.cos(q[0]) + g.r * Math.cos(q[1])]
// How far a try is from the film, one number for each coordinate, in pixels.
function misses(z, d, n) {
  const m = numbers(z); if (!(m[0] > m[1] ** 2 * 1.02)) return null
  const run = swingArms(m, z.slice(9), d.t.slice(0, n)), out = []; for (let i = 0; i < n; i++) { const p = place(d.g, run[i]); out.push(p[0] - d.p[i][0], p[1] - d.p[i][1]) }
  return out.every(Number.isFinite) ? out : null
}
const numbers = z => [...z.slice(0, 4).map(Math.exp), ...z.slice(4, 8).map(v => Math.max(0, v)), z[8]]
function fit(z, d, n, rounds) {
  const sigma = 1, soft = r => sum(r.map(v => 4 * Math.log1p(v * v / 4))), prior = z => d.prior.map(([v, s], j) => s ? (z[j] - v) / s : 0), all = z => { const r = misses(z, d, n); return r && { r, q: prior(z), e: soft(r) + sum(prior(z).map(v => v * v)) } }
  let now = all(z), damp = 1e-2; if (!now) return null
  const size = [1e-4, 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-6, 1e-5, 1e-6]; let A = null
  for (let round = 0; round < rounds; round++) {
    const J = z.map((v, j) => { const y = [...z]; y[j] += size[j]; const r = misses(y, d, n); return r ? r.map((v, i) => (v - now.r[i]) / size[j]) : now.r.map(() => 0) }), w = now.r.map(v => 1 / (1 + v * v / 4)), stuck = z.map((v, j) => j > 3 && j < 8 && v <= 0)
    A = J.map((a, i) => J.map((b, j) => { let s = 0; for (let m = 0; m < w.length; m++) s += w[m] * a[m] * b[m]; return s + (i === j && d.prior[i][1] ? 1 / d.prior[i][1] ** 2 : 0) }))
    const g = J.map((a, i) => { let s = 0; for (let m = 0; m < w.length; m++) s += w[m] * a[m] * now.r[m]; return s + (d.prior[i][1] ? now.q[i] / d.prior[i][1] : 0) }); let better = false
    for (let k = 0; k < 7; k++) {
      // What rubs can not be less than nothing.
      const held = stuck.map((s, j) => s && g[j] > 0), step = solve(A.map((r, i) => held[i] ? [...r.map((_, j) => i === j ? 1 : 0), 0] : [...r.map((v, j) => held[j] ? 0 : v * (i === j ? 1 + damp : 1)), -g[i]])); if (!step) { damp *= 10; continue }
      const y = z.map((v, j) => j > 3 && j < 8 ? Math.max(0, v + step[j]) : v + step[j]), next = all(y)
      if (next && next.e < now.e) { better = now.e - next.e > 1e-4 * now.e; z = y; now = next; damp = Math.max(1e-7, damp / 6); break } damp *= 5
    }
    if (!better) break
  }
  return { z, A, off: Math.sqrt(mean(now.r.map(v => v * v)) * 2), e: now.e }
}

// How two arms can be drawn and weighed as bars: where the last one begins, and how the first one's weight lies.
function bars(m, g, long) {
  const eq = g.L / m[1], end = g.r + long / 2, f = e => ((end + e) ** 2 / 12 + ((end - e) / 2) ** 2) / ((end - e) / 2) - eq; let lo = 0, hi = .6 * end
  // Turning weight over pull is largest for a bar that hangs from its middle. Find how far this one goes on past its joint.
  if (f(lo) * f(hi) < 0) for (let i = 0; i < 50; i++) { const e = (lo + hi) / 2; if (f(lo) * f(e) <= 0) hi = e; else lo = e } else hi = Math.abs(f(lo)) < Math.abs(f(hi)) ? 0 : hi
  const e = hi, r2 = (end - e) / 2; return { e, r2, end, carried: m[1] * g.L / r2 }
}

export function armWorld(points, fps, [from, to], { size = null, slow = null, learnFrom = 1, like = null } = {}) {
  // `like` is another film of the same arms from the same place, already read: then a short beginning is enough.
  const seen = points.map((p, i) => p && i >= from && i <= to && p.whole ? { ...p, i } : null).filter(Boolean); if (seen.length < 40) throw Error('The arm is hidden too often to follow it. Click the last arm, in a picture where all of it can be seen.')
  const span = seen.at(-1).i - seen[0].i, stop = seen[0].i + learnFrom * span, half = seen.filter(p => p.i <= stop), g = like?.g ?? joints(half); if (!g) throw Error('I can’t find the joint that this arm turns round. It has to be the last of two arms, seen from the side.')
  const long = mid(half.map(p => p.long)), wide = mid(half.map(p => p.wide)), all = seen.map(p => ({ i: p.i, p: [p.x, p.y], at: pose(p, g) })).filter(q => q.at), early = all.filter(q => q.i <= stop)
  // Speeds and how they change, from five pictures in a row. Every such row says something about all four numbers.
  const by = new Map(early.map(q => [q.i, q])), one = [], two = [], turning = (i, w = 2) => { const l = []; for (let k = -w; k <= w; k++) { const q = by.get(i + k); if (!q) return null; l.push(q.at) } return [0, 1].map(j => { const a = l.map(v => l[w][j] + wrap(v[j] - l[w][j])), s = line(a.map((v, k) => [1, k - w, (k - w) ** 2, v])); return { q: s[0], v: s[1], a: 2 * s[2] } }) }
  for (const { i } of early) { const t = turning(i); if (!t) continue; const [A, B] = t, D = A.q - B.q; two.push([A.a * Math.cos(D) - Math.sin(D) * A.v ** 2, Math.sin(B.q), -B.a]); one.push([A.a, B.a * Math.cos(D) + Math.sin(D) * B.v ** 2, Math.sin(A.q)]) }
  if (two.length < 12 && !like) throw Error('It has to be seen for a longer time without a break.')
  const [b, g2] = like ? [1, 3].map(j => Math.exp(like.z[j])) : line(two), [a, g1] = like ? [0, 2].map(j => Math.exp(like.z[j])) : line(one.map(r => [r[0], r[2], -b * r[1]])) ?? []; if (!(b > 0 && g2 > 0)) throw Error('These arms do not move as two arms that swing freely.')
  const start = early.find(q => turning(q.i + 1, 1) && by.get(q.i + 2)); if (!start) throw Error('It has to be seen for a longer time without a break.')
  const v = turning(start.i + 1, 1), used = all.filter(q => q.i >= start.i), guess = [Math.max(a > 0 ? a : 0, 1.3 * b * b + 1), b, g1 > 0 ? g1 : 3 * g2, g2].map(Math.log)
  const z = [...guess, 0, 0, 0, 0, 0, v[0].q - v[0].v, v[0].v, v[1].q - v[1].v, v[1].v], rub = .4 * Math.sqrt(g2) * .1
  const d = { g, t: used.map(q => q.i - start.i), p: used.map(q => q.p), prior: [[guess[0], .7], [guess[1], .3], [guess[2], .7], [guess[3], .3], [0, .4 * g2], [0, rub * 2], [0, .2 * g2], [0, rub * 2], [0, .03], [0, 0], [0, 0], [0, 0], [0, 0]] }
  return { kind: 'arms', count: 1, points, fps, g, long, wide, d, z, start: start.i, learned: used.filter(q => q.i <= stop).length, last: to, size, slow, used, options: { size, slow } }
}

export function learnArms(v, { tell = () => {}, known = null, hold = false, draws = 14 } = {}) {
  // With `hold` the arms are the ones in `known`, from another film, and only how they were let go is new.
  const { learned: N } = v, d = hold ? { ...v.d, prior: v.d.prior.map(([p, s], j) => j < 9 ? [known[j], [1e-3, 1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6, 1e-4][j]] : [p, s]) } : v.d; let z = known ? [...known.slice(0, 9), ...v.z.slice(9)] : v.z, best = null, n = Math.min(N, 12)
  // A small error at the start is a large one later. So first explain a short piece, then ever more of it.
  for (;;) { const s = fit(best?.z ?? z, d, n, n === N ? 40 : 14); if (!s) break; best = s; tell({ part: n / N }); if (n === N) break; n = Math.min(N, Math.max(n + 4, Math.round(n * 1.22))) }
  if (!best) throw Error('I could not explain how these arms move.')
  const m = numbers(best.z), { g } = v
  // They swing by falling, so they are a ruler and a clock: gravity over the length of the first arm is g2 / b.
  let { slow } = v.options; const pace = m[3] / m[1], notes = []
  if (v.options.size && !slow) { const L = v.options.size * g.L / v.long; slow = Math.sqrt(G / L / pace) / v.fps; if (slow > .8 && slow < 1.25) slow = 1; else notes.push(slow > 1 ? `The film looks slowed down ${slow.toFixed(1)} times, judging by how the arms swing.` : 'The film looks sped up, or the size is not right.') }
  slow ??= 1; const rate = v.fps * slow, L = G / (pace * rate * rate), px = g.L / L
  const bar = bars(m, g, v.long), arms = { m, from: best.z.slice(9), rate, px, L, r: g.r / px, half: v.long / 2 / px, r2: bar.r2 / px, e: bar.e / px, carried: bar.carried, high: 0 }
  const reach = arms.L + arms.r + arms.half; arms.high = 1.25 * reach
  // Which other numbers explain the film as well, and how far apart they all get. Twice that, because the real arms also do
  // things that these numbers leave out.
  // Errors of a film last for a few pictures. So shift the film by such errors, as large as those that are left, and learn again.
  const dice = random(7), bell = () => Math.sqrt(-2 * Math.log(1 - dice())) * Math.cos(6.2832 * dice()), size = Math.max(.3, best.off / 1.41), ways = Array.from({ length: draws }, () => {
    let e = [bell(), bell()], last = 0; const p = d.p.map((q, i) => { const k = Math.exp(-(d.t[i] - last) / 8); last = d.t[i]; e = e.map(x => k * x + Math.sqrt(1 - k * k) * bell()); return [q[0] + size * e[0], q[1] + size * e[1]] })
    return fit(best.z, { ...d, p }, N, 12)?.z
  }).filter(Boolean)
  const end = v.last - v.start, grid = Array.from({ length: Math.floor(end / 2) }, (_, i) => 2 * i), main = swingArms(m, best.z.slice(9), grid).map(q => place(g, q)), others = ways.map(y => { const k = numbers(y); return k[0] > 1.02 * k[1] ** 2 ? swingArms(k, y.slice(9), grid).map(q => place(g, q)) : null }).filter(Boolean)
  const apart = grid.map((_, i) => { const a = others.map(o => Math.hypot(o[i][0] - main[i][0], o[i][1] - main[i][1])).sort((p, q) => p - q); return 2 * (a[Math.floor(.7 * a.length)] ?? 0) }), first = apart.findIndex((a, i) => a > .25 * (g.L + g.r) && grid[i] > d.t[N - 1])
  arms.sure = (first < 0 ? end : grid[first]) / rate; arms.all = first < 0
  const ahead = arms.sure - d.t[N - 1] / rate, cm = q => say(100 * q, q < .1 ? 1 : 0), says = [`The hidden first arm is ${cm(arms.L)} cm long from joint to joint. The last one is ${cm(arms.r + arms.half)} cm long.`]
  return { world: sceneOf(arms), vel: [0, 0, 0], cause: best.z, says, notes, arms, off: best.off / px, noise: 1 / px, others: [], ahead, runs: 0 }
}
const random = s => () => (s = s * 16807 % 2147483647) / 2147483647

// The same two arms as a scene of the editor: two bars on hinges, on a stand.
function sceneOf(arms) {
  const { L, r2, e, high, from, m, rate, carried } = arms, wide = .1 * L, len2 = 2 * (r2 + e), one = [Math.sin(from[0]), -Math.cos(from[0])], two = [Math.sin(from[2]), -Math.cos(from[2])], elbow = [L * one[0], high + L * one[1]], turn = from[1] * rate, turn2 = from[3] * rate
  // `carried` is the last arm's weight on the end of the first, for a turning weight of 1. So one weight sets them all.
  const M2 = .05, B = M2 * L * L / carried, heavy = Math.max(.2 * M2, (m[2] * rate * rate * B / G - M2 * L) / (L / 2))
  const at = (x, y) => [x, y, 0], bar = (name, pos, len, way, mass, color, z, spin, vel) => make('Box', at(...pos), { name, size: [wide, len, wide * .6], rot: [0, 0, Math.atan2(way[0], -way[1]) * 180 / Math.PI], mass: Number(Math.max(.001, mass).toPrecision(3)), color, friction: 0, bounce: 0, spin: [0, 0, spin], vel: [...vel, 0], ...z })
  const v1 = [L / 2 * turn * Math.cos(from[0]), L / 2 * turn * Math.sin(from[0])], v2 = [L * turn * Math.cos(from[0]) + r2 * turn2 * Math.cos(from[2]), L * turn * Math.sin(from[0]) + r2 * turn2 * Math.sin(from[2])]
  const last = bar('Last arm', [elbow[0] + r2 * two[0], elbow[1] + r2 * two[1]], len2, two, M2, '#ff783d', {}, turn2, v2), first = bar('First arm', [L / 2 * one[0], high + L / 2 * one[1]], L + wide, one, heavy, '#7a5a46', {}, turn, v1), post = make('Box', [0, high / 2, -wide], { name: 'Stand', size: [wide, high, wide * .6], dynamic: false, color: '#b9b4a6', friction: 0 })
  const joints = [{ id: 'joint-1', type: 'hinge', a: post.id, b: first.id, anchorA: [0, high / 2, wide], anchorB: [0, L / 2, 0], axis: [0, 0, 1] }, { id: 'joint-2', type: 'hinge', a: first.id, b: last.id, anchorA: [0, -L / 2, 0], anchorB: [0, r2, 0], axis: [0, 0, 1] }]
  return { name: 'From a video', gravity: G, floor: true, items: [last, first, post], systems: { ...emptySystems(), joints }, arms }
}

// Where the middle of the last arm is, and in the same row where the joint between the two arms is.
export function runArms(world, times) {
  const { m, from, rate, L, r, high } = world.arms; return [swingArms(m, from, times.map(t => t * rate)).map(q => { const x = L * Math.sin(q[0]), y = high - L * Math.cos(q[0]); return [x + r * Math.sin(q[1]), y - r * Math.cos(q[1]), 0, x, y] })]
}
// What if: a heavier or longer last arm, another planet, let go somewhere else.
export function changeArms(learned, { heavy = 1, length = 1, gravity = G, turn1 = 0, turn2 = 0, smooth = 0 } = {}) {
  const w = structuredClone(learned.world), o = w.arms, k = gravity / G, q = o.carried, [a, b, g1, g2, d1, v1, d2, v2, tilt] = o.m, s = length, h = heavy * s * s
  // Everything is given for the last arm's turning weight, so that one becomes 1 again.
  o.m = [(a - q + heavy * q) / h, b * heavy * s / h, k * (g1 + (heavy - 1) * q * g2 / b) / h, k * g2 * heavy * s / h, ...[d1, v1, d2, v2].map(x => x * (1 - smooth) / h), tilt]
  o.r *= s; o.half *= s; o.r2 *= s; o.e *= s; o.carried = q * heavy / h; o.from = [o.from[0] + turn1 * Math.PI / 180, o.from[1], o.from[2] + turn2 * Math.PI / 180, o.from[3]]
  return { world: { ...sceneOf(o), gravity }, vel: [0, 0, 0] }
}

export function learnFilmArms(points, fps, range, { test = true, tell, ...options } = {}) {
  // Everything that is shown and scored needs the same things as other films: places in metres, and when.
  const read = (v, got) => {
    const { rate, px, high } = got.arms, { g } = v, there = p => [(p[0] - g.x) / px, high - (p[1] - g.y) / px, 0], frames = []; for (let i = v.start; i <= v.last; i++) frames.push(i); const at = new Map(v.used.map(q => [q.i, q.p]))
    const path = frames.map(i => at.has(i) ? there(at.get(i)) : null); return { kind: 'arms', count: 1, frames, times: frames.map(i => (i - v.start) / rate), paths: [path], path, px, rate, slow: rate / fps, size: 2 * got.arms.half, r: [v.wide / 2], view: { type: 'up', x: g.x, y: g.y, high, px }, world: got.world, notes: got.notes, clip: { bodies: [0] }, learned: v.used[v.learned - 1].i - v.start + 1, swings: rate * Math.sqrt(got.arms.m[3]) / 6.283, straight: false, hits: [], touch: null, long: v.long / 2 }
  }
  let check = null
  if (test) {
    const raw = armWorld(points, fps, range, { ...options, learnFrom: .5 }), got = learnArms(raw, { tell: p => tell?.({ part: .4 * p.part }) }), v = read(raw, got), p = runArms(got.world, v.times)[0], T = v.times[v.learned - 1], reach = got.arms.L + got.arms.r, off = [], all = []
    let lost = null, far = 0, last = null; v.path.forEach((q, i) => { if (!q || i < v.learned) return; const e = Math.hypot(q[0] - p[i][0], q[1] - p[i][1]); all.push(e); if (lost === null && e > .25 * reach) lost = v.times[i] - T; if (v.times[i] <= Math.max(got.arms.sure, T + .05)) { off.push(e); if (last) far += Math.hypot(q[0] - last[0], q[1] - last[1]) } last = q })
    if (all.length) check = { v, got, mean: mean(off), most: Math.max(...off), ahead: far, sure: Math.max(0, got.ahead), kept: lost ?? v.times.at(-1) - T, lost: lost !== null, unseen: v.times.at(-1) - T, whole: mean(all) }
  }
  const raw = armWorld(points, fps, range, options), got = learnArms(raw, { tell: p => tell?.({ part: check ? .4 + .6 * p.part : p.part }) })
  return { v: read(raw, got), ...got, test: check }
}
