// A ball that is let go on a ramp, rolls down, and goes on over a table until it stops. Seen from the side in one film. The path
// of its middle shows the shape of the track. How it speeds up and slows down says what pulls and what drags. Then the
// question the other way round: where does it have to be let go so that it stops at a certain place?
import { make } from './world.js'
import { emptySystems } from './systems.js'
import { bell, explainBest, random } from './fit.js'

const G = 9.81, clamp = (v, a, b) => v < a ? a : v > b ? b : v, mean = a => a.reduce((n, v) => n + v, 0) / Math.max(1, a.length)
const mid = a => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN }
const say = (v, n = 1) => Number(v.toFixed(n)).toString()

// ---------- the shape ----------

// The path as a few straight pieces, as many as it needs. `list` holds places in order along x.
function pieces(list, r) {
  const wide = Math.max(3, .35 * r), bins = new Map(); for (const p of list) { const k = Math.round(p.x / wide); if (!bins.has(k)) bins.set(k, []); bins.get(k).push(p) }
  const nodes = [...bins.entries()].sort((a, b) => a[0] - b[0]).map(([, l]) => ({ x: mid(l.map(p => p.x)), y: mid(l.map(p => p.y)), n: Math.min(4, l.length) })), N = nodes.length; if (N < 6) return null
  // Best chain of pieces from left to right. Each piece is a line of its own through its places. Then neighbours are joined where they cross.
  const X = [0], Y = [0], XX = [0], XY = [0], YY = [0], W = [0]; nodes.forEach((p, i) => { X.push(X[i] + p.n * p.x); Y.push(Y[i] + p.n * p.y); XX.push(XX[i] + p.n * p.x * p.x); XY.push(XY[i] + p.n * p.x * p.y); YY.push(YY[i] + p.n * p.y * p.y); W.push(W[i] + p.n) })
  const fit = (i, j) => { const w = W[j] - W[i], x = (X[j] - X[i]) / w, y = (Y[j] - Y[i]) / w, xx = (XX[j] - XX[i]) / w - x * x, xy = (XY[j] - XY[i]) / w - x * y, yy = (YY[j] - YY[i]) / w - y * y, m = xx > 1e-9 ? xy / xx : 0; return { m, c: y - m * x, e: Math.max(0, w * (yy - m * xy)) } }
  const sigma = .16 + .004 * r, cost = new Array(N + 1).fill(Infinity), from = new Array(N + 1).fill(0); cost[0] = 0
  for (let j = 3; j <= N; j++) for (let i = 0; i <= j - 3; i++) { const v = cost[i] + fit(i, j).e / sigma ** 2 + 12; if (v < cost[j]) { cost[j] = v; from[j] = i } }
  const cuts = []; for (let j = N; j > 0; j = from[j]) cuts.unshift([from[j], j]); const lines = cuts.map(([i, j]) => ({ ...fit(i, j), a: nodes[i].x, b: nodes[j - 1].x })), knots = [[lines[0].a, lines[0].m * lines[0].a + lines[0].c]]
  for (let k = 1; k < lines.length; k++) { const p = lines[k - 1], q = lines[k], x = Math.abs(p.m - q.m) > 1e-4 ? (q.c - p.c) / (p.m - q.m) : (p.b + q.a) / 2, z = x > p.a - wide && x < q.b + wide ? clamp(x, (p.a + p.b) / 2, (q.a + q.b) / 2) : (p.b + q.a) / 2; knots.push([z, (p.m * z + p.c + q.m * z + q.c) / 2]) }
  const l = lines.at(-1); knots.push([l.b, l.m * l.b + l.c]); return { knots, off: Math.sqrt(lines.reduce((s, p) => s + p.e, 0) / W[N]) }
}
// The same as a line along which places are counted: at each corner how far along it is, and how steep each piece goes down.
function rail(knots) {
  const at = [0], down = []; for (let i = 1; i < knots.length; i++) { const dx = knots[i][0] - knots[i - 1][0], dy = knots[i][1] - knots[i - 1][1], l = Math.hypot(dx, dy); at.push(at[i - 1] + l); down.push(dy / l) }
  return { knots, at, down }
}
export function placeOn({ knots, at }, s) { let k = 0; while (k < at.length - 2 && s > at[k + 1]) k++; const u = (s - at[k]) / (at[k + 1] - at[k]); return [0, 1].map(j => knots[k][j] + u * (knots[k + 1][j] - knots[k][j])) }
export function alongRail({ knots, at }, [x, y]) {
  let best = Infinity, s = 0
  for (let k = 0; k < at.length - 1; k++) { const [a, b] = knots[k], dx = knots[k + 1][0] - a, dy = knots[k + 1][1] - b, l = at[k + 1] - at[k], u = ((x - a) * dx + (y - b) * dy) / (l * l), v = clamp(u, k ? 0 : -Infinity, k < at.length - 2 ? 1 : Infinity), d = Math.hypot(x - a - v * dx, y - b - v * dy); if (d < best) { best = d; s = at[k] + v * l } }
  return s
}

// ---------- how it rolls ----------

// `m`: how hard gravity pulls along a piece that goes straight down (already less for a thing that has to be set spinning), what rubs on the
// ramp and on the table, always the same, what grows with the speed, and how much a corner takes compared with a ball that
// keeps only what a sharp corner lets it keep. All in lengths of the rail and in units of the times.
// `level` is how much the camera was turned: the picture may show a table going up that is flat.
export function rollAlong(rail, { pull, ramp, table, air, corner, turn = .4, level = 0 }, s, v, times) {
  const { at, first } = rail, down = rail.lean.map(d => Math.sin(Math.asin(clamp(d, -1, 1)) + level)), n = down.length, drag = k => k >= first ? table : ramp, out = []; let t = 0, k = 0, rest = false; while (k < n - 1 && s >= at[k + 1]) k++
  const step = .5 * Math.max(1e-9, times.length > 1 ? (times.at(-1) - times[0]) / (times.length - 1) : times[0])
  for (const T of times) {
    let guard = 0
    while (t < T - 1e-12 && !rest && guard++ < 4000) {
      const way = v > 1e-12 ? 1 : v < -1e-12 ? -1 : Math.sign(down[k]) || 1, d = drag(k), push = pull * down[k]; if (Math.abs(v) <= 1e-12 && Math.abs(push) <= d) { rest = true; break }
      const a = push - way * d - air * v; let h = Math.min(step, T - t), stop = false, over = 0
      // It stops before the end of this step?
      if (v * a < 0 && -v / a < h) { h = -v / a; stop = true }
      // Or gets to the next corner first?
      const edge = way > 0 ? k < n - 1 ? at[k + 1] : Infinity : k > 0 ? at[k] : -Infinity, gone = v * h + a * h * h / 2
      if (way > 0 ? s + gone >= edge : s + gone < edge) { const D = edge - s, root = v * v + 2 * a * D, q = root >= 0 ? 2 * D / (v + way * Math.sqrt(root)) : h; if (q >= 0 && q <= h + 1e-12) { h = Math.min(h, q); over = way; stop = false } }
      s += v * h + a * h * h / 2; v = stop ? 0 : v + a * h; t += h
      if (over) { s = edge; const b = Math.asin(clamp(down[k], -1, 1)), c = Math.asin(clamp(down[k + over], -1, 1)), bend = over * (b - c); if (bend > 0) v *= Math.max(0, 1 - corner * (1 - (Math.cos(bend) + turn) / (1 + turn))); k += over }
      if (h < 1e-12 && !over && !stop) break
    }
    if (rest) v = 0; t = Math.max(t, T); out.push([s, v])
  }
  return out
}
// Where it ends up after being let go at `s` without a push. Counted in the same units; `long` is how long to wait.
export function comesTo(rail, m, s, v = 0, long = 4000) { const times = Array.from({ length: 400 }, (_, i) => (i + 1) * long / 400); const p = rollAlong(rail, m, s, v, times); return { s: p.at(-1)[0], still: p.at(-1)[1] === 0, when: times[p.findIndex(q => q[1] === 0 && q[0] === p.at(-1)[0])] ?? Infinity } }

// ---------- from a film ----------

const names = ['pull', 'ramp', 'table', 'air', 'corner'], numbers = (z, turn) => ({ pull: Math.exp(z[0]), ramp: z[1], table: z[2], air: z[3], corner: z[4], turn, level: z[7] })
// The shape of the track in a film, or null if this is something else, such as a throw.
export function readTrack(points, [from, to]) {
  const list = []; for (let i = from; i <= to; i++) if (points[i]) list.push({ i, x: points[i].x, y: points[i].y }); if (list.length < 12) return null
  const r = mid(points.slice(from, to + 1).filter(Boolean).map(p => p.r)), way = Math.sign(list.at(-1).x - list[0].x) || 1, wide = Math.abs(list.at(-1).x - list[0].x); if (wide < 4 * r) return null
  // It goes one way, apart from a little shaking.
  let far = -Infinity, back = 0; for (const p of list) { far = Math.max(far, way * p.x); back = Math.max(back, far - way * p.x) } if (back > .12 * wide + r) return null
  const shape = pieces(list.map(p => ({ ...p, x: way * p.x })), r)
  // A finger that lifts off, or a last tremble, can bend the path a little at its ends. Such a bit goes on as the piece next to it.
  if (shape) for (const [end, step] of [[0, 1], [-1, -1]]) {
    const q = shape.knots, [a, b, c] = [0, 1, 2].map(k => q.at(end + step * k)); if (q.length < 4 || Math.abs(b[0] - a[0]) > Math.max(8, .8 * r)) continue
    const m = (c[1] - b[1]) / (c[0] - b[0]); if (end === 0 && (b[1] - a[1]) / (b[0] - a[0]) > m + .02) continue
    a[1] = b[1] + m * (a[0] - b[0]); q.splice(end === 0 ? 1 : -2, 1)
  }
  if (!shape || shape.knots.length < 3 || shape.off > .06 * r + .8) return null
  const R = rail(shape.knots.map(([x, y]) => [way * x, y])), first = R.down[0], last = R.down.at(-1); if (!(first > last + .05)) return null
  // Something thrown also goes down, but ever steeper. A track gets flatter.
  let up = 0, on = 0; for (let k = 1; k < R.down.length; k++) { const d = R.down[k] - R.down[k - 1]; if (d > 0) up += d; else on -= d } if (up > .35 * on) return null
  // The table is where it goes on just as at the end.
  let k = R.down.length - 1; while (k > 0 && Math.abs(R.down[k - 1] - last) < .045) k--; R.first = k
  // A table is flat. If it looks bent in the picture, that is the lens. So for the rolling it leans the same everywhere.
  const even = (R.knots.at(-1)[1] - R.knots[k][1]) / (R.at.at(-1) - R.at[k]); R.lean = R.down.map((d, i) => i >= k ? even : d); return { rail: R, r, way, list, off: shape.off }
}
export function trackWorld(points, fps, [from, to], { size = null, slow = null, until = null } = {}) {
  const got = readTrack(points, [from, to]); if (!got) throw Error('This does not look like something that rolls down a ramp and out over a table.')
  const { rail, r, list } = got, s = list.map(p => alongRail(rail, [p.x, p.y])), still = 1.2
  // Held at first? Then it starts without a push, at a moment between two pictures that has to be worked out.
  const top = mid(s.slice(0, 5)), leaves = s.findIndex((v, k) => v - top > still + .1 * r && s.slice(k, k + 4).every(q => q - top > still)), held = leaves > 4, begin = held ? Math.max(0, leaves - 24) : 0
  return { got, fps, size, slow, top, s: s.slice(begin), t: list.slice(begin).map(p => p.i - list[begin].i), start: list[begin].i, held, last: until ?? to, r, rail }
}
export function learnTrack(v, { draws = 16, tell = () => {}, turn = .4 } = {}) {
  const { rail, s, t, held, r } = v, slow = v.slow ?? null, rate = slow ? v.fps * slow : null, near = s.slice(0, Math.min(s.length, 8)), notes = []
  // How hard it should be pulled, if both the size and the speed of the film are known. Otherwise only roughly from how it starts.
  const px0 = v.size ? 2 * r / v.size : null, tell0 = px0 && rate ? G * px0 / rate ** 2 / (1 + turn) : null, k0 = Math.max(2, Math.floor(.25 * s.length)), fast = Math.max(...s.slice(1).map((q, i) => (q - s[i]) / (t[i + 1] - t[i])))
  let up = 0, down = 0; { const foot = s.findIndex(q => q > rail.at[Math.max(1, rail.first)]), n = foot > 8 ? foot : Math.min(s.length, 20), T = t.slice(0, n), S = s.slice(0, n); for (let i = 0; i < n; i++) { up += (S[i] - S[0]) * T[i] ** 2 / 2; down += (T[i] ** 2 / 2) ** 2 } } const seen = Math.max(1e-6, up / down) / Math.max(.02, rail.down[0])
  const pull = tell0 ?? seen, moment = z => held ? { v: 0, times: times.map(q => Math.max(0, q - z[6])) } : { v: z[6], times }, moves = held ? s.findIndex((q, i) => q - v.top > 1.2 + .1 * r && s.slice(i, i + 4).every(w => w - v.top > 1.2)) : 0, at0 = held ? [v.top, Math.max(0, t[Math.max(0, moves)] - Math.sqrt(2 * Math.max(1, s[Math.max(0, moves)] - v.top) / Math.max(1e-6, .9 * pull * rail.down[0])))] : [s[0], Math.max(0, (near.at(-1) - near[0]) / (t[near.length - 1] || 1) / 2)], sd = Math.max(.6, .03 * r), times = t.slice(1), g = pull
  const o = { prior: [[Math.log(pull), tell0 ? .12 : .6], [.006 * g, .01 * g], [.04 * g, .06 * g], [0, .005 * g / fast], [1, .3], null, null, [0, .018]], low: [Math.log(pull) - 2, 0, 0, 0, 0, -Infinity, 0, -.09], high: [Math.log(pull) + 2, .3 * g, .6 * g, .3 * g / fast, 3, Infinity, Infinity, .09], size: [1e-4, 1e-5 * g, 1e-5 * g, 1e-5 * g / fast, 1e-3, 1e-3, held ? 1e-3 : 1e-5 * fast, 1e-5], sigma: sd, rounds: 40 }
  const stopped = s.length > 12 && Math.max(...s.slice(-6)) - Math.min(...s.slice(-6)) < 1.5 && rail.at.length > rail.first + 1
  const misses = obs => z => { const q = moment(z), p = rollAlong(rail, numbers(z, turn), z[5], q.v, q.times); const own = numbers(z, turn), lean = own.pull * Math.sin(Math.asin(clamp(rail.lean.at(-1), -1, 1)) + own.level); return [z[5] - obs[0], ...p.map((q, i) => q[0] - obs[i + 1]), stopped ? 4 * sd * Math.max(0, 1.15 * Math.abs(lean) - own.table) / (.003 * g) : 0] }, start = d => [Math.log(pull), .006 * g, d * g, 0, 1, ...at0, 0]
  // It lies still at the end: then the table has to hold it, however little it leans.
  let best = null; for (const d of [.02, .06, .14]) { const f = explainBest(start(d), misses(s), o); if (f && (!best || f.e < best.e)) best = f } if (!best) throw Error('I could not explain how it rolls.')
  tell({ part: .4 })
  // Other numbers that explain the film about as well: shift the film by errors like those that are left, and doubt what was assumed.
  const dice = random(11), n01 = bell(dice), left = Math.max(.35, best.off), ways = []
  for (let k = 0; k < draws; k++) { let e = n01(), was = 0; const obs = s.map((q, i) => { const w = Math.exp(-(t[i] - was) / 10); was = t[i]; e = w * e + Math.sqrt(1 - w * w) * n01(); return q + left * e }), prior = o.prior.map((p, j) => p && [j === 0 || j > 4 ? p[0] + p[1] * n01() : Math.max(0, p[0] + p[1] * n01()), p[1]]), f = explainBest(best.z, misses(obs), { ...o, prior, rounds: 14 }); if (f) ways.push(f.z); tell({ part: .4 + .6 * (k + 1) / draws }) }
  // The ball falls as it rolls down, so it is a ruler and a clock, if it is a solid ball.
  const m = numbers(best.z, turn); let R = rate, px = px0
  if (!R) { if (!px) throw Error('Give the width or the slow motion. From one I can work out the other.'); R = Math.sqrt(G * px / m.pull / (1 + turn)); const by = R / v.fps; if (by > .8 && by < 1.25) R = v.fps; else notes.push(by > 1 ? `The film looks slowed down ${by.toFixed(1)} times, judging by how the ball rolls.` : 'The film looks sped up, or the size is not right.') }
  px ??= m.pull * (1 + turn) * R * R / G
  return { m, z: best.z, off: best.off, ways: ways.map(z => ({ ...numbers(z, turn), s: z[5], v: held ? 0 : z[6] })), begins: held ? best.z[6] : 0, rate: R, px, notes }
}

// Everything the app needs, as for other films.
export function learnFilmTrack(points, fps, range, { tell, ...options } = {}) {
  const raw = trackWorld(points, fps, range, options), got = learnTrack(raw, { tell }), { rate, px, m } = got, { rail } = raw, low = Math.max(...rail.knots.map(k => k[1])), size = 2 * raw.r / px, high = size / 2 + .02, view = { type: 'up', x: rail.knots[rail.first]?.[0] ?? rail.knots[0][0], y: low, high, px }
  const track = { rail, m, ways: got.ways, from: [got.z[5], raw.held ? 0 : got.z[6]], rate, px, view, size, held: raw.held }, world = sceneOf(track), frames = [], start = raw.start + got.begins; for (let i = Math.ceil(start); i <= raw.last; i++) frames.push(i)
  const at = new Map(raw.got.list.map(p => [p.i, p])), there = p => [(p.x - view.x) / px, high - (p.y - view.y) / px, 0], path = frames.map(i => at.has(i) ? there(at.get(i)) : null), g = m.pull * (1 + m.turn), cm = v => say(100 * v / px, v / px < .1 ? 1 : 0), foot = rail.at[rail.first]
  const end = comesTo(rail, m, ...track.from), says = [`It is let go ${cm(foot - got.z[5])} cm up the ramp, which goes down ${say((Math.asin(clamp((placeOn(rail, foot)[1] - placeOn(rail, got.z[5])[1]) / (foot - got.z[5]), -1, 1)) + m.level) * 180 / Math.PI, 0)}°.`, end.still ? `It stops ${cm(end.s - foot)} cm from the foot of the ramp.` : 'It does not stop on this table.', `The table holds it back with ${say(100 * (m.table / g + Math.max(0, -rail.lean.at(-1) - m.level)), 1)}% of its weight.`]
  return { v: { kind: 'track', count: 1, frames, times: frames.map(i => (i - start) / rate), paths: [path], path, px, rate, slow: rate / fps, size, r: [raw.r], view, world, notes: got.notes, clip: { bodies: [0] }, learned: frames.length, straight: false, hits: [], touch: null }, world, vel: [0, 0, 0], cause: null, says, off: got.off / px, noise: 1 / px, others: [], runs: 0, track }
}
// The ball on planks, for the editor.
function sceneOf({ rail, view, size, px, from, m, rate }) {
  const there = ([x, y]) => [(x - view.x) / px, view.high - (y - view.y) / px], r = size / 2, thick = .012, start = there(placeOn(rail, from[0])), items = [make('Ball', [...start, 0], { name: 'Ball', size: [size, size, size], mass: Number(Math.max(.002, 500 * size ** 3).toPrecision(2)), bounce: 0, friction: .8, drag: 0, color: '#ff783d' })], ends = rail.knots.map(there), way = Math.sign(ends.at(-1)[0] - ends[0][0]) || 1
  ends[0] = [0, 1].map(j => ends[0][j] + (ends[0][j] - ends[1][j]) * .25); ends[ends.length - 1] = [0, 1].map(j => ends.at(-1)[j] + (ends.at(-1)[j] - ends.at(-2)[j]) * .6)
  for (let k = 1; k < ends.length; k++) { const [a, b] = [ends[k - 1], ends[k]], long = Math.hypot(b[0] - a[0], b[1] - a[1]), t = Math.atan2(b[1] - a[1], b[0] - a[0]), up = [-Math.sin(t) * way, Math.cos(t) * way], d = r + thick / 2; items.push(make('Box', [(a[0] + b[0]) / 2 - up[0] * d, (a[1] + b[1]) / 2 - up[1] * d, 0], { name: k > rail.first ? 'Table' : rail.first > 1 ? 'Ramp ' + k : 'Ramp', size: [long + .3 * thick, thick, Math.max(.08, 4 * size)], rot: [0, 0, t * 180 / Math.PI], dynamic: false, bounce: 0, friction: .8, color: k > rail.first ? '#c9a26d' : '#b98d5a' })) }
  // The table's drag as an ordinary push against the motion. It is the same for the ramp here, which makes little difference.
  return { name: 'From a video', gravity: G, floor: false, items, systems: { ...emptySystems(), pushes: [{ id: 'drag', name: 'Rolling drag', spots: [], reach: 1, rub: Number((m.table * rate * rate / px * 1).toFixed(4)) }] } }
}
export function runTrack({ track }, times) { const { rail, m, from, rate, view, px } = track, p = rollAlong(rail, m, ...from, times.map(t => t * rate)); return [p.map(([s]) => { const [x, y] = placeOn(rail, s); return [(x - view.x) / px, view.high - (y - view.y) / px, 0] })] }
// What if: let go further up, a table that holds it back more, another ball, another planet.
export function changeTrack(learned, { higher = 0, table = 1, inside, gravity = G, at = null } = {}) {
  const track = structuredClone(learned.track ?? learned.world.track), { m, px } = track; track.from = at !== null ? [at, 0] : [track.from[0] - higher * px, higher ? 0 : track.from[1]]; m.table *= table * gravity / G; m.ramp *= gravity / G; m.pull *= gravity / G
  if (inside !== undefined) { const turn = { solid: .4, hollow: .667 }[inside] ?? inside, k = (1 + m.turn) / (1 + turn); m.pull *= k; m.table *= k; m.ramp *= k; m.turn = turn }
  return { world: { ...sceneOf(track), gravity, track }, track, vel: [0, 0, 0] }
}

// ---------- the question the other way round ----------

// Where to let it go, without a push, so that its middle stops at `goal` (a place along the rail). Every way that explains the film as
// well gives its own answer for where it then stops: that says how sure this is.
export function letGoFor(track, goal, { most = null } = {}) {
  const { rail, m, ways, px } = track, foot = rail.at[rail.first], top = most ?? Math.min(0, foot - 2.6 * (foot - track.from[0])), stop = (m, s) => comesTo(rail, m, s).s
  const find = m => { let a = top, b = foot; if (stop(m, a) < goal) return { s: a, short: true }; if (stop(m, b) > goal) return { s: b, long: true }; for (let i = 0; i < 40; i++) { const c = (a + b) / 2; if (stop(m, c) > goal) a = c; else b = c } return { s: (a + b) / 2 } }
  const best = find(m); if (best.short || best.long) return { ...best, reaches: stop(m, best.s), works: false }
  const ends = ways.map(w => stop(w, best.s)).sort((a, b) => a - b), pick = q => ends[Math.round(q * (ends.length - 1))]
  // Room for what these numbers leave out, and for a hand that is not exact: three millimetres up the ramp count too. Above where it
  // started in the film, nothing is known about the ramp except that it probably goes on.
  const hand = Math.abs(stop(m, best.s - .003 * px) - stop(m, best.s + .003 * px)) / 2, above = Math.max(0, track.from[0] - best.s), blind = above ? .2 * Math.abs(stop(m, best.s) - stop(m, track.from[0])) : 0, spread = ends.length > 4 ? Math.hypot(1.3 * Math.max(goal - pick(.1), pick(.9) - goal), hand, blind) : null
  return { s: best.s, works: true, ends, spread, hand, foot, up: (foot - best.s) / px, moved: (track.from[0] - best.s) / px }
}
