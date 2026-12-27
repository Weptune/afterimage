// From a path in a video to a world that can be asked questions. The camera looks from the side, at right angles to
// the motion. The world is upright: x to the right, y up, and nothing moves towards the camera.
import { changeArms, learnFilmArms, runArms } from './film-arms.js'
import { changeCourse, halfCourse, learnFilmCourse, runCourse } from './film-course.js'
import { changeTrack, learnFilmTrack, runTrack, trackEnds } from './film-track.js'
import { drawEffects } from './effects.js'
import { tryHalf } from './film-test.js'
import { make } from './world.js'
import { Runner, cost, count, feel, improve, mismatch, price, scaleOf, weigh, withCause, describe } from './learn.js'
import { G, changeMore, kindOf, learnFilmMore, placeIn, placeOut, runMore } from './film-worlds.js'

export { G, kindOf }
const mid = a => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN }
const wide = a => Math.max(...a) - Math.min(...a)
// A line (deg 1) or parabola (deg 2) through points, least squares.
export function curve(t, v, deg) {
  const n = deg + 1, m = t.reduce((a, b) => a + b, 0) / t.length, A = Array.from({ length: n }, () => new Array(n + 1).fill(0))
  t.forEach((x, k) => { const p = Array.from({ length: n }, (_, i) => (x - m) ** i); for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i][j] += p[i] * p[j]; A[i][n] += p[i] * v[k] } })
  for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = A[k][i] / A[i][i]; for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j] } }
  const c = A.map((r, i) => r[n] / r[i]), at = x => c.reduce((s, q, i) => s + q * (x - m) ** i, 0), slope = x => c.slice(1).reduce((s, q, i) => s + (i + 1) * q * (x - m) ** i, 0)
  return { at, slope, bend: 2 * (c[2] ?? 0), off: Math.sqrt(t.reduce((s, x, k) => s + (v[k] - at(x)) ** 2, 0) / t.length) }
}

// ---------- reading the path ----------

const seen = (points, from, to) => {
  const f = [], x = [], y = []; for (let i = from; i <= to; i++) if (points[i]) { f.push(i); x.push(points[i].x); y.push(points[i].y) }
  return { f: steady(f, x, y), i: f, x, y }
}
// Films that were converted or sped up often miss frames: the thing then makes steps of two or three times the length
// among even ones. Put the missing time back. `f` becomes the time in frames, starting where it did.
function steady(f, x, y) {
  // Sideways, something in the air goes on at the same speed, so every step is one, two or three times the same length.
  const side = f.map((v, k) => k ? x[k] - x[k - 1] : NaN).slice(1), way = Math.sign(x.at(-1) - x[0]), size = side.map(v => v * way).sort((a, b) => a - b)
  if (side.length > 6 && size[Math.floor(.1 * size.length)] > 4) {
    let best = null
    for (const from of size.slice(0, Math.ceil(.6 * size.length))) for (let u = .94 * from; u <= 1.06 * from; u += .01 * from) {
      const n = side.map(v => Math.max(1, Math.round(v * way / u))), miss = side.map((v, k) => Math.abs(v * way / u - n[k])), good = miss.filter(m => m < .2).length / side.length, worth = good - mid(miss)
      if (good > .8 && (!best || worth > best.worth + (u < best.u ? .06 : 0))) best = { u, n, worth }
    }
    if (best && best.n.filter((n, k) => n > f[k + 1] - f[k]).length > 2) { const out = [f[0]]; best.n.forEach(n => out.push(out.at(-1) + n)); return out }
  }
  const step = f.map((v, k) => k ? Math.hypot(x[k] - x[k - 1], y[k] - y[k - 1]) / (v - f[k - 1]) : NaN), out = [f[0]], jumps = f.map(() => 1); let odd = 0, clear = 0, all = 0
  for (let k = 1; k < f.length; k++) {
    // The size of a single step around here. Some of the steps nearby may be double ones too, so not the middle one.
    const near = step.slice(Math.max(1, k - 5), k + 6).sort((a, b) => a - b), one = near[Math.floor(.3 * near.length)], q = step[k] / one; if (!(one > 1.5)) continue
    all++; const n = Math.round(q); if (Math.abs(q - n) < .13 * n + .04) clear++; if (n > 1 && n < 5 && step[k] - one > 3 && Math.abs(q - n) < .35) { jumps[k] = n; odd++ }
  }
  // One odd step is more likely a slip of the tracker, and steps of every size mean something else is going on.
  const real = odd >= 3 && clear > .75 * all
  for (let k = 1; k < f.length; k++) out.push(out[k - 1] + (f[k] - f[k - 1]) * (real ? jumps[k] : 1))
  return out
}
// Where it knocks on something below it: it was going down, and a moment later it is going up.
function knocks({ f, y }, r) {
  const hits = []
  for (let k = 3; k < f.length - 3; k++) {
    if (y[k] < Math.max(...y.slice(Math.max(0, k - 4), k + 5)) || hits.length && k - hits.at(-1) < 5) continue
    // It has to come down onto it, and leave again by a good part of its own size.
    let up = 0, down = 0
    for (let i = k; i < f.length && y[i] <= y[k] + .1 * r; i++) up = Math.max(up, y[k] - y[i])
    for (let i = k; i >= 0 && y[i] <= y[k] + .1 * r; i--) down = Math.max(down, y[k] - y[i])
    const p = Math.max(0, k - 5), q = Math.min(f.length - 1, k + 5), before = (y[k] - y[p]) / (f[k] - f[p]), after = (y[k] - y[q]) / (f[q] - f[k])
    if (up > .8 * r && down > .8 * r && before > 0 && after > 0 && before + after > .06 * r) hits.push(k)
  }
  return hits
}
// The part of a film where the thing is on its own: after the hand lets go, and before it stops or leaves.
export function freePart(points) {
  const from = points.findIndex(Boolean), to = points.findLastIndex(Boolean)
  if (from < 0) throw Error('I could not find anything moving in this video.')
  const { f, i, x, y } = seen(points, from, to)
  const r = mid(points.filter(Boolean).map(p => p.r)), hits = knocks({ f, y }, r)
  let a = 0, b = f.length - 1
  if (hits.length) {
    // Between knocks it falls freely, and always equally hard. A hand does not.
    const tight = .1 * r + .6, arc = (a, b) => { if (b - a < 5) return null; const c = curve(f.slice(a, b), y.slice(a, b), 2); return c.bend > 0 && c.off < tight ? c.bend : null }
    const arcs = hits.map((h, n) => arc(h + 1, hits[n + 1] ?? Math.min(f.length, h + 1 + Math.round(.8 * (h - (hits[n - 1] ?? 0)))))), usual = mid(arcs.map(v => v ?? NaN)), same = v => v && v > .7 * usual && v < 1.4 * usual
    // The longest time it went on like that.
    let one = 0, z = 0, most = 0; for (let n = 0; n < arcs.length; n++) if (same(arcs[n])) { let m = n; while (m < hits.length - 1 && same(arcs[m + 1])) m++; const long = (hits[m + 1] ?? hits[m]) - hits[n]; if (long > most) { most = long; one = n; z = m } n = m }
    const h = hits[one], ok = n => { const v = arc(n, h); return v && (!(usual > 0) || same(v)) }
    // The longest stretch before it that was one free fall.
    a = one ? hits[one - 1] + 1 : 0; while (a < h - 6 && !ok(a)) a++
    if (a > 0) a = Math.min(Math.max(0, h - 6), a + 1)
    if (h < 6 || a >= h - 6) a = Math.min(h + 1, b - 8)
    // The end: nothing is learned from lying still.
    const last = hits[z]; b = Math.min(b, hits[z + 1] ?? b, last + Math.max(6, Math.round((last - (hits[z - 1] ?? a)) * .8)))
    // Too little of it was clean. Take what there is: the person can cut it.
    if (b - a < 12) { a = Math.max(0, hits[0] - 25); b = Math.min(f.length - 1, hits.at(-1) + 12) }
  } else {
    const step = k => Math.hypot(x[Math.min(k + 3, x.length - 1)] - x[Math.max(0, k - 3)], y[Math.min(k + 3, y.length - 1)] - y[Math.max(0, k - 3)]) / (f[Math.min(k + 3, f.length - 1)] - f[Math.max(0, k - 3)]), fast = Math.max(...f.map((_, k) => step(k)))
    while (a < b - 8 && step(a) < .04 * fast) a++
    // Something that speeds up along a slope ends with a knock: take it up to its fastest moment.
    const top = f.findIndex((_, k) => step(k) === fast); if (top > a + 12 && step(b) < .5 * fast) b = Math.max(a + 8, top - 3)
  }
  return [i[a], i[b]]
}

// How hard it falls: the middle value, where a long flight counts for more than a hop.
function steadyBend(parts) { const s = parts.map(p => [p.up.bend, (p.b - p.a) ** 2]).sort((a, b) => a[0] - b[0]), all = s.reduce((n, p) => n + p[1], 0); let n = 0; for (const [bend, w] of s) if ((n += w) >= all / 2) return bend }

// What kind of motion is this, and where does it touch something? In pixels and frames.
export function readMotion(points, [from, to], on = null) {
  const { f, x, y } = seen(points, from, to)
  if (f.length < 8) throw Error('The thing is only seen in ' + f.length + ' frames. I need at least 8.')
  const radius = mid(points.slice(from, to + 1).filter(Boolean).map(p => p.r)), hits = knocks({ f, y }, radius)
  // Is the whole path one straight line that is not upright? Then it runs on something.
  const mx = x.reduce((a, b) => a + b, 0) / x.length, my = y.reduce((a, b) => a + b, 0) / y.length
  let xx = 0, xy = 0, yy = 0; x.forEach((v, k) => { xx += (v - mx) ** 2; xy += (v - mx) * (y[k] - my); yy += (y[k] - my) ** 2 })
  const a = .5 * Math.atan2(2 * xy, xx - yy), along = x.map((v, k) => (v - mx) * Math.cos(a) + (y[k] - my) * Math.sin(a)), off = x.map((v, k) => -(v - mx) * Math.sin(a) + (y[k] - my) * Math.cos(a))
  const straight = on ? on === 'surface' : !hits.length && Math.abs(Math.sin(a)) < .996 && Math.sqrt(off.reduce((s, v) => s + v * v, 0) / off.length) < Math.max(.012 * wide(along), .6)
  // In the air between knocks. The knock itself falls between two frames: find it where the two curves meet.
  const parts = straight ? [] : [0, ...hits].map((a, i) => [a + (i ? 1 : 0), (hits[i] ?? f.length) - 1]).filter(([a, b]) => b - a > 4).map(([a, b]) => ({ a, b, up: curve(f.slice(a, b + 1), y.slice(a, b + 1), 2) }))
  const floor = hits.map(h => { const p = parts.find(q => q.b === h - 1), q = parts.find(q => q.a === h + 1); if (!p || !q) return NaN; let lo = f[h] - 1.5, hi = f[h] + 1.5; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; p.up.at(m) < q.up.at(m) ? lo = m : hi = m } return p.up.at(lo) })
  // How much of its speed it keeps, from how fast it comes and goes.
  const keeps = mid(hits.map(h => { const p = parts.find(q => q.b === h - 1), q = parts.find(q => q.a === h + 1), e = p && q ? -q.up.slope(f[h]) / p.up.slope(f[h]) : NaN; return e > .05 && e < 1 ? e : NaN }))
  // Something that also moves a little towards the camera or away from it seems to land at different heights.
  const levels = hits.map((h, i) => [f[h], floor[i]]).filter(q => Number.isFinite(q[1]))
  // Speeds at the first knock, in pixels a frame.
  const p0 = parts.find(q => q.b === hits[0] - 1), q0 = parts.find(q => q.a === hits[0] + 1), knock = p0 && q0 ? [p0.up.slope(f[hits[0]]), -q0.up.slope(f[hits[0]])] : null
  return { f, x, y, radius, hits, keeps, levels, knock, straight, angle: a, parts, low: hits.length ? mid(floor) || mid(hits.map(k => y[k])) : null, bend: parts.length ? steadyBend(parts) : null }
}

// ---------- building the world ----------

const between = (list, at) => { if (!list.length) return 0; let i = list.findIndex(q => q[0] >= at); if (i < 0) return list.at(-1)[1]; if (!i) return list[0][1]; const [a, u] = list[i - 1], [b, w] = list[i]; return u + (w - u) * (at - a) / (b - a) }

// Something that falls freely is its own ruler and clock: it falls at 9.81 m/s². So of the size of the thing (metres
// across) and how many times the film is slowed down, one is enough. On a slope both are needed.
export function videoWorld(points, fps, range, { size = null, shape = 'Ball', slow = null, learnFrom = 1, name = null, width = null, on = null, bottom = null } = {}) {
  // `learnFrom` keeps the end of the film out of everything below, so that it can be used as a test.
  const whole = seen(points, ...range), cut = Math.max(8, Math.round(learnFrom * whole.f.length)), m = readMotion(points, [range[0], whole.i[Math.min(cut, whole.f.length) - 1]], on ?? (readMotion(points, range).straight ? 'surface' : 'air')), across = 2 * m.radius, notes = []
  // Everything here falls equally hard. If the parts of the path do not, a hand is still in it, or it was followed badly.
  const time = m.parts.reduce((n, q) => n + q.b - q.a, 0), even = m.parts.filter(q => q.up.bend > .6 * m.bend && q.up.bend < 1.6 * m.bend).reduce((n, q) => n + q.b - q.a, 0)
  if (!m.straight && (!(m.bend > 0) || even < .6 * time)) throw Error('This does not look like one thing falling and bouncing freely. Choose where it starts and ends, or click the thing again.')
  const falls = m.bend > 0, known = !!(size && slow)
  let measured = null
  if (falls && size && !slow) { slow = Math.sqrt(G * across / size / m.bend) / fps; if (slow > .8 && slow < 1.25) slow = 1; else notes.push(slow > 1 ? `The film looks slowed down ${slow.toFixed(1)} times, judging by how things fall.` : `The film looks sped up, or the size is not right: things fall ${(1 / slow ** 2).toFixed(1)} times as hard as they should.`) }
  slow ??= 1
  const rate = fps * slow
  // How it falls is the better ruler even when the size was given: an edge in a film is never sharp.
  const told = size, fallen = falls ? across * G / (m.bend * rate * rate) : null
  if (fallen) { size = fallen; if (!told) notes.push(`It is ${(100 * size).toFixed(size < .1 ? 1 : 0)} cm across, judging by how it falls.`); else if (known && (fallen > 1.3 * told || fallen < told / 1.3)) notes.push(`Judging by how it falls it would be ${(100 * size).toFixed(size < .1 ? 1 : 0)} cm across, not ${(100 * told).toFixed(1)}. Is the slow motion right?`) }
  if (!size) throw Error('How wide is the thing in the film? Nothing falls freely in it, so I cannot tell.')
  const px = across / size, r = size / 2
  if (falls && told) measured = m.bend * rate * rate / (across / told)
  const kind = { Can: 'Cylinder', Box: 'Box' }[shape] ?? 'Ball', X = m.x.map(v => (v - m.x[0]) / px), t = whole.f.map(i => (i - m.f[0]) / rate)
  const thing = make(kind, [0, 0, 0], { name: name ?? { Can: 'Can', Box: 'Box' }[shape] ?? 'Ball', size: kind === 'Cylinder' ? [size, width ?? 1.7 * size, size] : [size, size, size], rot: kind === 'Cylinder' ? [90, 0, 0] : [0, 0, 0], mass: Number(Math.max(.002, 500 * size ** 3).toPrecision(2)), bounce: m.straight ? 0 : .5, friction: m.straight && kind !== 'Box' ? .9 : .3, drag: 0, color: '#ff783d' })
  const items = [thing]
  let Y, slope = null, sway = []
  if (m.straight) {
    // The path runs one radius above a surface. Put a plank there.
    const tilt = -m.angle, long = wide(X.map((v, k) => v * Math.cos(tilt) - (m.y[k] - m.y[0]) / px * Math.sin(tilt))) + 12 * r, more = 3 * long, thick = Math.max(.5 * r, .01)
    const cx = (m.x.reduce((a, b) => a + b, 0) / m.x.length - m.x[0]) / px, cy = -(m.y.reduce((a, b) => a + b, 0) / m.y.length - m.y[0]) / px, sink = r + thick / 2, lift = Math.abs(more / 2 * Math.sin(tilt)) + 2 * thick + sink - cy
    slope = tilt * 180 / Math.PI
    items.push(make('Box', [cx + sink * Math.sin(tilt), cy + lift - sink * Math.cos(tilt), 0], { name: Math.abs(slope) < 1.5 ? 'Table' : 'Ramp', size: [more, thick, 5 * size], rot: [0, 0, slope], dynamic: false, bounce: 0, friction: thing.friction, color: '#c9a26d' }))
    if (kind === 'Box') thing.rot = [0, 0, slope]
    Y = m.y.map(v => -(v - m.y[0]) / px + lift)
    // Exactly on the plank, whatever the first frame says.
    const off = -(X[0] - cx) * Math.sin(tilt) + (Y[0] - cy - lift) * Math.cos(tilt); thing.pos = [X[0] + off * Math.sin(tilt), Y[0] - off * Math.cos(tilt), 0]
    notes.push(Math.abs(slope) < 1.5 ? 'It moves along something level.' : `It moves down a slope of ${Math.abs(slope).toFixed(0)}°.`)
  } else {
    const low = m.low ?? Math.max(Math.max(...m.y) + 3 * m.radius, bottom ?? 0), span = Math.max(1.5, 8 * wide(X), 1.5 * wide(m.y) / px)
    sway = m.levels.map(([f, l]) => [(f - m.f[0]) / rate, (low - l) / px]); Y = m.y.map((v, k) => (low - v) / px + r - between(sway, t[k])); thing.pos = [X[0], Y[0], 0]
    // The simulation holds a thing on the floor for one of its steps before it lets go. So its flights, drawn on, would
    // meet a little below the floor. Raise the floor by that much, so that they meet where the filmed ones do.
    const [v1, v2] = (m.knock ?? [0, 0]).map(v => v * rate / px), late = v1 > 0 && v2 > 0 ? v1 * v2 / (v1 + v2) / 120 : 0
    items.push(make('Box', [(Math.min(...X) + Math.max(...X)) / 2, late - .05, 0], { name: 'Floor', size: [span, .1, Math.max(.4, .25 * span)], dynamic: false, bounce: .5, friction: .3, color: '#c9a26d' }))
    notes.push(m.hits.length ? `It bounces ${m.hits.length === 1 ? 'once' : m.hits.length === 2 ? 'twice' : m.hits.length + ' times'}.` : 'It flies freely.')
  }
  const all = whole.x.map((v, k) => [(v - m.x[0]) / px, Y[0] + between(sway, 0) - (whole.y[k] - m.y[0]) / px - between(sway, t[k]), 0]), first = Math.max(6, Math.min(m.hits[0] ?? cut, cut, 14)), deg = 2, sx = curve(t.slice(0, first), X.slice(0, first), m.straight ? deg : 1), sy = curve(t.slice(0, first), Y.slice(0, first), deg)
  if (!m.straight) thing.pos = [sx.at(0), sy.at(0), 0]
  const clip = { launch: { body: 0, vel: [sx.slope(0), sy.slope(0), 0] }, times: t.slice(1, cut), bodies: [0], tracks: [all.slice(1, cut)], noise: Math.max(.0005, .5 / px, .02 * r), rolls: m.straight && kind !== 'Box' }
  return { world: { name: 'From a video', gravity: G, floor: false, items }, clip, times: t, path: all, frames: whole.i, px, origin: [m.x[0], m.y[0]], zero: [X[0], Y[0]], rate, slow, size, notes, straight: m.straight, slope, hits: m.hits, keeps: m.keeps, sway, falls: measured, known, learned: Math.min(cut, whole.f.length) }
}
// Back to the picture: where a place in the world is, in the pixels of the tracked film.
export const toPicture = (v, [x, y], t = 0, n = 0) => v.kind ? placeIn(v.view, [x, y], n) : [v.origin[0] + (x - v.zero[0]) * v.px, v.origin[1] - (y - v.zero[1] + between(v.sway, t) - between(v.sway, 0)) * v.px]
export const fromPicture = (v, [p, q], t = 0) => v.kind ? placeOut(v.view, [p, q]) : [v.zero[0] + (p - v.origin[0]) / v.px, v.zero[1] - (q - v.origin[1]) / v.px - between(v.sway, t) + between(v.sway, 0), 0]

// ---------- learning from it ----------

// What an ordinary film leaves open: how fast it left, and what it is like. Then, whether anything else is going on.
export function learnVideo(v, { tell = () => {}, more = true } = {}) {
  const runner = new Runner(new Map()), clip = weigh(v.world, v.clip), S = scaleOf(v.world, v.clip), n = count([clip]) * 2 / 3
  const ctx = { runner, base: v.world, clips: [clip], thrown: 0, S }, start = { kind: 'start', p: [0, 0, 0] }, fit = c => { for (const share of v.hits.length > 1 ? [.3, .6] : []) c = improve(ctx, c, share, 6).cause; return feel(ctx, improve(ctx, c, 1, 14)) }
  const plain = v.straight ? v.world.items[0].kind === 'Box' ? [{ kind: 'grip', p: [.3] }] : [{ kind: 'spread', p: [0], on: 0 }] : v.hits.some(h => h < v.learned) ? [{ kind: 'rebound', p: [v.keeps || .6] }] : []
  const tries = [[start, ...plain]]
  if (more) for (const extra of v.straight ? [] : [{ kind: 'air', p: [3] }, { kind: 'breeze', p: [.3] }]) tries.push([start, ...plain, extra])
  // A film has slow errors of its own (the lens, the angle, blur), which an extra cause would happily explain. So one
  // only counts if it takes away more than half of what is left.
  const found = tries.map((c, i) => { tell({ part: i / tries.length }); const g = fit(c); return { ...g, total: g.cost + price(g.cause, n) } }), first = found[0]
  const sensible = ({ kind, p }) => kind === 'air' ? p[0] > 1.5 && p[0] < 15 : Math.hypot(...p) > .2
  for (const c of found.slice(1)) if (c.cost > .4 * first.cost || !sensible(c.cause.at(-1))) c.total = Infinity
  found.sort((a, b) => a.total - b.total)
  const best = found[0], base = cost(mismatch(runner, withCause(v.world, [], 0), [clip])), known = best.cause.filter(c => c.kind !== 'start'), learned = settle(v.world, best.cause)
  return { world: learned.world, vel: learned.vel(v.clip.launch.vel), cause: best.cause, says: known.length ? describe(v.world, known, 0) : [], off: Math.sqrt(2 * best.cost / n) * clip.sigma, usual: Math.sqrt(2 * base / n) * clip.sigma, noise: clip.sigma, others: found.slice(1, 4).filter(c => c.total < best.total + 8), runs: runner.runs }
}
// The world with what was learned in it, as something that can be saved, and how fast the thing really left.
export function settle(world, cause) {
  const w = withCause(world, cause, 0), more = w.start ?? [0, 0, 0]; delete w.start
  return { world: w, vel: vel => vel.map((x, k) => x + more[k]) }
}
export function predict(v, learned, times = v.times.slice(1)) { return v.kind === 'arms' ? runArms(learned.world, times)[0] : v.kind === 'track' ? runTrack(learned, times)[0] : v.kind === 'course' ? runCourse(learned, times)[0] : v.kind ? runMore(v, learned.world, times)[0] : new Runner(new Map()).run(learned.world, { ...v.clip, launch: { body: 0, vel: learned.vel }, times, tracks: [] })[0] }

// The same for every thing in the film.
export const predictAll = (v, learned, times = v.times.slice(1)) => v.kind === 'arms' ? runArms(learned.world, times) : v.kind === 'track' ? runTrack(learned, times) : v.kind === 'course' ? runCourse(learned, times) : v.kind ? runMore(v, learned.world, times) : [predict(v, learned, times)]

// Learn from a film, and first try whether it would have known: see film-test.js. `others` holds the path of a second
// thing. `on` says what kind of film it is: air, surface, swing, spring, meet, arms, track or course. `prefix` holds the tracks of
// a tracker that saw only the pictures up to `cut`.
// What the film shows is cut in two for the test: where it is learned from, up to which picture, and what is predicted. A ball that rolls off
// a table is learned from up to the edge, and the fall is predicted. On a course it has to have touched everything first.
export function halves(tracks, range, on = null) {
  const kind = on ?? (tracks.length === 1 ? kindOf(tracks, range) : null); if (kind === 'course') return { range, cut: halfCourse(tracks[0], range), edge: false }
  const e = kind === 'track' && trackEnds(tracks[0], range); return e ? { range: [range[0], e.last], cut: e.cut, edge: true } : { range, cut: Math.floor((range[0] + range[1]) / 2), edge: false }
}
export function learnFilm(points, fps, range, { test = true, others = [], prefix = null, cut = null, trimmed = false, auto = false, tell, ...options } = {}) {
  const tracks = [points, ...others]
  // A track may end in a fall, and what comes after it hits the floor does not count. Where the table ends can be seen in the picture, so the test may know it.
  if (options.on === 'track' || !options.on && !others.length && kindOf(tracks, range) === 'track') { const e = trackEnds(points, range); if (e) { range = [range[0], e.last]; cut ??= e.cut; options = { ...options, edge: e.edge } } }
  const course = options.on === 'course' || !options.on && !others.length && kindOf(tracks, range) === 'course'; if (course) { cut ??= halfCourse(points, range); test &&= cut !== null }
  const check = test ? tryHalf(tracks, fps, range, { ...options, scene: options.early ?? options.scene, prefix, cut, trimmed, auto, tell: p => tell?.({ part: .4 * p.part }) }) : null, more = { ...options, tell: p => tell?.({ part: check ? .4 + .6 * p.part : p.part }) }
  if (options.on === 'arms') return { ...learnFilmArms(points, fps, range, more), test: check }
  if (options.on === 'track' || !options.on && !others.length && kindOf(tracks, range) === 'track') return { ...learnFilmTrack(points, fps, range, more), test: check }
  if (course) return { ...learnFilmCourse(points, fps, range, more), test: check }
  const kind = ['swing', 'spring', 'meet'].includes(options.on) ? options.on : options.on && !others.length ? null : kindOf(tracks, range)
  if (kind) return { ...learnFilmMore(tracks, fps, range, kind, { ...more, known: check?.got?.cause }), test: check }
  if (others.length) throw Error('Two things have to hang on strings side by side, or run into each other on something level.')
  const v = videoWorld(points, fps, range, options); return { v, ...learnVideo(v), test: check }
}

// ---------- what if ----------

const turnBy = ([x, y, z], a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a), z]
// The same start with something changed. `tilt` is how much steeper the slope is, in degrees, `speed` multiplies how
// fast it left, `aim` turns the throw (degrees, up is positive), and the rest replaces what was learned.
export function change(v, learned, changes = {}) {
  if (v.kind === 'arms') return changeArms(learned, changes)
  if (v.kind === 'track') return changeTrack(learned, changes)
  if (v.kind === 'course') return changeCourse(learned, changes)
  if (v.kind) return changeMore(v, learned, changes)
  const { tilt = 0, speed = 1, aim = 0, spread, bounce, grip, gravity } = changes
  const world = structuredClone(learned.world), [thing, ground] = world.items; let vel = learned.vel.map(x => x * speed)
  if (v.straight && tilt) {
    const a = (v.slope > 0 ? 1 : -1) * tilt * Math.PI / 180, arm = ground.pos.map((p, k) => p - thing.pos[k])
    ground.pos = turnBy(arm, a).map((p, k) => p + thing.pos[k]); ground.rot = [0, 0, ground.rot[2] + a * 180 / Math.PI]; if (thing.kind === 'Box') thing.rot = [...ground.rot]
    vel = turnBy(vel, a)
  }
  if (!v.straight && aim) vel = turnBy(vel, (vel[0] < 0 ? -1 : 1) * aim * Math.PI / 180)
  if (spread !== undefined) thing.spread = spread
  if (bounce !== undefined) for (const o of world.items) o.bounce = bounce
  if (grip !== undefined) for (const o of world.items) o.friction = grip
  if (gravity !== undefined) world.gravity = gravity
  return { world, vel }
}
// A scene for the editor, with the thing leaving as it did in the film.
export function asScene(v, learned) {
  const world = structuredClone(learned.world), o = world.items[0], round = v => Number(v.toFixed(4)); if (v.kind === 'arms') { delete world.arms; return world }
  if (v.kind) { for (const i of world.items) { for (const k of ['pos', 'size', 'vel']) i[k] = i[k].map(round); if (i.kind === 'Ball') i.size = i.size.map(() => i.size[0]); if (i.spin) i.spin = i.spin.map(round) } for (const l of world.systems.links ?? []) for (const k of ['length', 'restLength', 'stiffness']) if (l[k] !== undefined) l[k] = round(l[k]); drawEffects(world); return world }
  o.vel = learned.vel.map(round); if (v.clip.rolls) o.spin = [0, 0, round(-Math.sign(o.vel[0]) * Math.hypot(...o.vel) / (o.size[0] / 2))]
  world.items.forEach(i => { i.pos = i.pos.map(round); i.size = i.kind === 'Ball' ? i.size : i.size.map(round); i.rot = i.rot.map(round) })
  return world
}
