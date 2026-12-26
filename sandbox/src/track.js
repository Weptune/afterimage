import { chase, shakes } from './chase.js'
import { followBar } from './bar.js'
import { candidates, smoothest } from './round.js'
import { steadier } from './steady.js'
import { solve } from './fit.js'

// Follow one moving thing through a video from a camera that stands still, or that a hand holds. No trained network: what differs from the
// empty scene, has the colours of the thing that was clicked, and is near where it should be by now.

const BINS = 8, bin = (r, g, b) => (r * BINS >> 8) * BINS * BINS + (g * BINS >> 8) * BINS + (b * BINS >> 8)
const far = (a, i, b, j) => Math.abs(a[i] - b[j]) + Math.abs(a[i + 1] - b[j + 1]) + Math.abs(a[i + 2] - b[j + 2])

// A shadow is the same place, only darker: every colour loses the same share.
const shade = (a, i, b, j) => {
  const p = (a[i] + 4) / (b[j] + 4), q = (a[i + 1] + 4) / (b[j + 1] + 4), r = (a[i + 2] + 4) / (b[j + 2] + 4), m = (p + q + r) / 3
  return m > .42 && m < 1.02 && Math.max(p, q, r) - Math.min(p, q, r) < .1
}

// The scene without the moving thing: the middle value of each pixel over time. Where something is in front of a pixel for a
// good part of the time, take the colour that comes back most often instead: a thing that moves shows ever different ones.
export function emptyScene(frames, W, H) {
  const out = new Uint8ClampedArray(W * H * 4), n = frames.length, v = new Uint8Array(n), near = (a, b, i) => Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]) < 26
  for (let i = 0; i < W * H * 4; i += 4) {
    for (let c = 0; c < 3; c++) { for (let k = 0; k < n; k++) v[k] = frames[k][i + c]; v.sort(); out[i + c] = v[n >> 1] }
    out[i + 3] = 255; let same = 0; for (let k = 0; k < n; k++) if (near(frames[k], out, i)) same++
    if (same > .75 * n) continue
    let most = same, best = -1; for (let k = 0; k < n; k++) { let m = 0; for (let q = 0; q < n; q++) if (near(frames[k], frames[q], i)) m++; if (m > most) { most = m; best = k } }
    if (best >= 0) for (let c = 0; c < 3; c++) { let sum = 0, m = 0; for (let q = 0; q < n; q++) if (near(frames[best], frames[q], i)) { sum += frames[q][i + c]; m++ } out[i + c] = sum / m }
  }
  return n < 8 ? out : lifted(frames, out, W, H)
}
// Something that comes to rest, or that lies still for long before it goes, is in one place for most of the film, and ends up in
// the empty scene. Compare the start with the end: where they differ, one of the two shows the thing and the other what is behind
// it. The one with the thing has an edge around that place. The other has not.
function lifted(frames, out, W, H) {
  const N = W * H, ends = [frames.slice(0, 3), frames.slice(-3)].map(f => { const m = new Uint8ClampedArray(4 * N); for (let i = 0; i < 4 * N; i++) { const a = f[0][i], b = f[1][i], c = f[2][i]; m[i] = Math.max(Math.min(a, b), Math.min(Math.max(a, b), c)) } return m }), seen = new Uint8Array(N), [A, B] = ends, on = k => far(A, 4 * k, B, 4 * k) > 60
  for (let s = 0; s < N; s++) if (!seen[s] && on(s)) {
    const stack = [s], list = []; seen[s] = 1
    while (stack.length) { const k = stack.pop(), x = k % W; list.push(k); for (const t of [x + 1 < W ? k + 1 : -1, x ? k - 1 : -1, k + W < N ? k + W : -1, k >= W ? k - W : -1]) if (t >= 0 && !seen[t] && on(t)) { seen[t] = 1; stack.push(t) } }
    if (list.length < 20 || list.length > N / 12) continue
    const mine = new Set(list), edge = [0, 0]; let n = 0
    for (const k of list) { const x = k % W, y = (k - x) / W; for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { if (mine.has(k + dx + dy * W)) continue; const u = x + 3 * dx, v = y + 3 * dy, p = x - 2 * dx, q = y - 2 * dy; if (u < 0 || v < 0 || u >= W || v >= H || p < 0 || q < 0 || p >= W || q >= H || mine.has(v * W + u)) continue; n++; ends.forEach((f, j) => { edge[j] += Math.min(150, far(f, 4 * (q * W + p), f, 4 * (v * W + u))) }) } }
    if (n < 8 || Math.max(...edge) < 1.4 * Math.min(...edge)) continue
    const thing = edge[0] > edge[1] ? A : B, bare = edge[0] > edge[1] ? B : A; let wrong = 0; for (const k of list) if (far(out, 4 * k, thing, 4 * k) < far(out, 4 * k, bare, 4 * k)) wrong++
    if (wrong < .3 * list.length) continue
    // Its soft rim and its shadow too, a little beyond.
    const wide = new Set(list); for (let j = 0; j < 4; j++) for (const k of [...wide]) { const x = k % W; if (x + 1 < W) wide.add(k + 1); if (x) wide.add(k - 1); if (k + W < N) wide.add(k + W); if (k >= W) wide.add(k - W) }
    for (const k of wide) for (let c = 0; c < 3; c++) out[4 * k + c] = bare[4 * k + c]
  }
  return out
}

// The thing under a click: the connected patch that stands out from the empty scene, or else shares its colour.
export function pick(frame, empty, W, H, x, y) {
  x = Math.round(x); y = Math.round(y)
  const at = (px, py) => 4 * (py * W + px), grow = same => {
    const seen = new Uint8Array(W * H), stack = [[x, y]], list = []
    seen[y * W + x] = 1
    while (stack.length && list.length < W * H / 6) {
      const [a, b] = stack.pop(); list.push([a, b])
      for (const [c, d] of [[a + 1, b], [a - 1, b], [a, b + 1], [a, b - 1]]) if (c >= 0 && d >= 0 && c < W && d < H && !seen[d * W + c] && same(at(c, d))) { seen[d * W + c] = 1; stack.push([c, d]) }
    }
    return list
  }
  let list = empty && far(frame, at(x, y), empty, at(x, y)) > 45 ? grow(i => far(frame, i, empty, i) > 45) : []
  // A stripe on it may look like what is behind it. Then start next to the click, if that takes in the click as well.
  if (empty && list.length < 9) {
    const u = x, w = y; let near = null; for (let j = -8; j <= 8; j++) for (let i = -8; i <= 8; i++) if (u + i >= 0 && w + j >= 0 && u + i < W && w + j < H && far(frame, at(u + i, w + j), empty, at(u + i, w + j)) > 45 && (!near || i * i + j * j < near[2])) near = [u + i, w + j, i * i + j * j]
    if (near) { [x, y] = near; const l = grow(i => far(frame, i, empty, i) > 45), k = w * W + u; if (l.length >= 9 && l.length < W * H / 6 && inside(l.map(([a, b]) => b * W + a), W).includes(k)) list = l; else [x, y] = [u, w] }
  }
  if (list.length < 9) { const s = at(x, y), c = [frame[s], frame[s + 1], frame[s + 2]]; list = grow(i => Math.abs(frame[i] - c[0]) + Math.abs(frame[i + 1] - c[1]) + Math.abs(frame[i + 2] - c[2]) < 70) }
  if (list.length < 9 || list.length >= W * H / 6) return null
  for (const k of inside(list.map(([a, b]) => b * W + a), W)) list.push([k % W, Math.floor(k / W)])
  const m = [0, 1].map(k => list.reduce((n, p) => n + p[k], 0) / list.length)
  return { x: m[0], y: m[1], r: Math.max(2, Math.sqrt(list.length / Math.PI)), area: list.length, pixels: list }
}

// The holes in a patch: what lies between its pixels both along its row and along its column, such as the dark opening
// of a can or a bright spot on a ball.
function inside(mine, w) {
  const own = new Set(mine), rows = new Map(), cols = new Map(), out = [], reach = (m, k, v) => { const r = m.get(k); if (!r) m.set(k, [v, v]); else { if (v < r[0]) r[0] = v; if (v > r[1]) r[1] = v } }
  for (const k of mine) { const x = k % w, y = (k - x) / w; reach(rows, y, x); reach(cols, x, y) }
  for (const [y, [a, b]] of rows) for (let x = a + 1; x < b; x++) { const c = cols.get(x); if (c && y > c[0] && y < c[1] && !own.has(y * w + x)) out.push(y * w + x) }
  return out
}

// Round things have a sharp edge, with the empty scene (or their shadow on it) outside. Finding that edge gives the
// middle and the size far better than the patch, which gains the shadow and loses what looks like the background.
// `flat` is height over width: films are often squeezed, and a round thing shows by how much.
const SPOKES = Array.from({ length: 48 }, (_, k) => [Math.cos(k * Math.PI / 24), Math.sin(k * Math.PI / 24)])
function cut(f, W, H, { x, y, r }) {
  const R = Math.ceil(2.1 * r + 4), x0 = Math.max(0, Math.round(x) - R), y0 = Math.max(0, Math.round(y) - R), w = Math.min(W, Math.round(x) + R) - x0, h = Math.min(H, Math.round(y) + R) - y0, d = new Uint8ClampedArray(w * h * 4)
  for (let j = 0; j < h; j++) d.set(f.subarray(4 * ((y0 + j) * W + x0), 4 * ((y0 + j) * W + x0 + w)), 4 * j * w)
  return { d, x0, y0, w, h }
}
function edge({ d: f, x0, y0, w, h }, empty, W, x, y, r, flat) {
  const gap = Math.max(1.5, .08 * r); let s = 0, n = 0
  for (const [c, q] of SPOKES) {
    const ax = Math.round(x + (r + gap) * c), ay = Math.round(y + (r * flat + gap) * q), bx = Math.round(x + (r - gap) * c), by = Math.round(y + (r * flat - gap) * q)
    if (ax < x0 || ay < y0 || ax >= x0 + w || ay >= y0 + h || bx < x0 || by < y0 || bx >= x0 + w || by >= y0 + h) continue
    const a = 4 * ((ay - y0) * w + ax - x0), b = 4 * ((by - y0) * w + bx - x0), e = 4 * (ay * W + ax), away = far(f, a, empty, e), clean = away < 36 || shade(f, a, empty, e) ? 1 : Math.max(0, 1 - (away - 36) / 50), m = 4 * (by * W + bx), full = far(f, b, empty, m) < 30 ? .25 : shade(f, b, empty, m) ? .5 : 1
    n++; s += clean * full * Math.min(1, far(f, a, f, b) / 70)
  }
  return n > 30 ? s / n : 0
}
function ring(piece, empty, W, at, sizes, flats, reach) {
  let best = { x: at.x, y: at.y, r: sizes[0], flat: flats[0], s: -1 }
  const look = (x, y, r, flat) => { const s = edge(piece, empty, W, x, y, r, flat); if (s > best.s) best = { x, y, r, flat, s } }, step = Math.max(1, reach / 5)
  for (const flat of flats) for (const r of sizes) for (let dx = -reach; dx <= reach; dx += step) for (let dy = -reach; dy <= reach; dy += step) look(at.x + dx, at.y + dy, r, flat)
  for (const q of [step / 2, step / 4]) { const c = best; for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) look(c.x + i * q, c.y + j * q, c.r, c.flat) }
  if (sizes.length > 1) return best
  // The middle of all the places that are about as good is steadier than the single best one.
  let w = 0, sx = 0, sy = 0; for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) { const x = best.x + i * .6, y = best.y + j * .6, s = Math.max(0, edge(piece, empty, W, x, y, best.r, best.flat) - .85 * best.s); w += s; sx += s * x; sy += s * y }
  return w ? { ...best, x: sx / w, y: sy / w } : best
}
// From the middle outwards, where does the thing stop? Halfway between how much it stands out inside and outside.
function reachOf({ d: f, x0, y0, w, h }, empty, W, { x, y, r, flat }) {
  const out = [[], []]
  SPOKES.forEach(([c, q], k) => {
    const side = Math.abs(c) > .82 ? 0 : Math.abs(q) > .82 ? 1 : -1; if (side < 0) return
    const v = []; for (let u = .5; u < 1.45; u += .02) {
      const px = Math.round(x + u * r * c), py = Math.round(y + u * r * flat * q); if (px < x0 || py < y0 || px >= x0 + w || py >= y0 + h) return
      const a = 4 * ((py - y0) * w + px - x0), e = 4 * (py * W + px); v.push(shade(f, a, empty, e) ? 0 : Math.min(120, far(f, a, empty, e)))
    }
    out[side].push(v)
  })
  return out.map(list => {
    if (list.length < 4) return NaN
    const p = list[0].map((_, i) => list.reduce((n, v) => n + v[i], 0) / list.length), top = Math.max(...p.slice(8, 30)), base = Math.min(...p.slice(30))
    for (let i = p.length - 1; i > 0; i--) if (p[i - 1] >= (top + base) / 2) return .5 + .02 * i
    return NaN
  })
}
// The exact middle, from the edge all round it.
async function settle(frame, path, empty, W, H, r, flat, tell) {
  const out = new Array(path.length).fill(null), good = []
  for (let i = 0; i < path.length; i++) if (path[i]) { const p = path[i], g = ring(cut(await frame(i), W, H, { ...p, r }), empty, W, p, [r], [flat], .35 * r); out[i] = { x: g.x, y: g.y, r, s: g.s }; good.push(g.s); tell(i) }
  const usual = middle(good.concat(0)); return out.map((p, i) => p && (p.s > .45 * usual ? { x: p.x, y: p.y, r } : { x: path[i].x, y: path[i].y, r }))
}
const middle = a => [...a].sort((p, q) => p - q)[a.length >> 1]
// Look at the edge in some frames to learn the size and the shape. The patch moves more evenly than an edge found anew in
// each frame, so it keeps saying where the thing is, moved by as much as the two differ.
function sharpen(out, pieces, empty, W, r0) {
  const all = out.map((p, i) => p ? i : -1).filter(i => i >= 0), at = all.filter(i => pieces[i]), n = Math.min(15, at.length), range = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1))
  const tries = Array.from({ length: n }, (_, k) => at[Math.floor((k + .5) * at.length / n)]).map(i => { let g = ring(pieces[i], empty, W, out[i], range(.6, 1.2, 13).map(k => k * r0), range(.76, 1.24, 9), .5 * r0); g = ring(pieces[i], empty, W, g, range(.94, 1.06, 7).map(k => k * g.r), range(g.flat - .045, g.flat + .045, 5), 2); const [u, v] = reachOf(pieces[i], empty, W, g); return { ...g, i, r: u * g.r, flat: v / u * g.flat } }).filter(t => t.r > 0 && t.flat > 0).sort((a, b) => b.s - a.s).slice(0, Math.ceil(.6 * n))
  if (tries.length < 3 || middle(tries.map(t => t.s)) < .42) return null
  const r = middle(tries.map(t => t.r)), flat = middle(tries.map(t => t.flat)), good = middle(tries.map(t => t.s))
  // The patch with its shadow and the one without have different middles.
  const near = {}; for (const bare of [true, false, undefined]) { const s = tries.filter(t => out[t.i].bare === bare), u = s.length > 2 ? s : tries; near[bare] = ['x', 'y'].map(k => middle(u.map(t => t[k] - out[t.i][k]))) }
  // Where the edge is clear it says best where the thing is. Elsewhere the middle of the patch has to do, moved by as
  // much as the two usually differ.
  // A can seen at an angle has two round ends. So go from picture to picture and stay with the edge that was found first.
  const patch = out.map(p => p && { x: p.x + near[p.bare][0], y: p.y + near[p.bare][1], r }), here = [...patch]
  if (r >= 5) {
    const first = [...tries].sort((p, q) => q.s - p.s)[0].i, at = i => ring(pieces[i], empty, W, patch[i], [r], [flat], .45 * r), from = at(first); here[first] = { x: from.x, y: from.y, r }
    for (const way of [1, -1]) for (let i = first + way, last = first, lost = 0; i >= 0 && i < out.length; i += way) {
      if (!patch[i]) continue
      const guess = { x: here[last].x + patch[i].x - patch[last].x, y: here[last].y + patch[i].y - patch[last].y }, look = (p, far = lost > 5 ? .45 : .2) => ring(pieces[i], empty, W, p, [r], [flat], far * r)
      let g = look(lost > 5 ? patch[i] : guess)
      // A hand that lets go is part of the patch and pulls its middle away. The thing itself goes on as it did.
      if (!(g.s > .6 * good) && lost < 6) { const b = here[last], a = here[last - 2 * way], k = (i - last) / 2, h = look(a ? { x: b.x + k * (b.x - a.x), y: b.y + k * (b.y - a.y) } : b, .45); if (h.s > g.s) g = h }
      if (g.s > .6 * good) { here[i] = { x: g.x, y: g.y, r }; lost = 0 } else { here[i] = { ...guess, r, lost: true }; lost++ }
      last = i
    }
  }
  // At the ends there is nothing to say that a guess is right, for example while a hand still covers it.
  for (const way of [1, -1]) for (let i = way > 0 ? 0 : here.length - 1; i >= 0 && i < here.length && (!here[i] || here[i].lost); i += way) here[i] = null
  // A slip shows as a place that does not fit between the ones before and after it.
  const off = here.map((p, i) => { const q = [-3, -2, -1, 1, 2, 3].map(k => here[i + k]).filter(Boolean); return p && q.length > 4 ? Math.hypot(...['x', 'y'].map(k => { const a = [here[i - 2], here[i - 1], here[i + 1], here[i + 2]]; return a.every(Boolean) ? p[k] - (4 * (a[1][k] + a[2][k]) - a[0][k] - a[3][k]) / 6 : 0 })) : 0 }), usual = middle(off.filter(v => v > 0).concat(0))
  for (const i of all) out[i] = off[i] > Math.max(8 * usual, .3 * r) && off[i] >= Math.max(off[i - 1] ?? 0, off[i + 1] ?? 0) ? null : here[i]
  return { flat, sure: good, r }
}

// How much more often each colour appears on the thing than around it.
function palette(frame, W, H, spot) {
  const on = new Float32Array(BINS ** 3), off = new Float32Array(BINS ** 3), own = new Set(spot.pixels.map(([a, b]) => b * W + a)), R = Math.ceil(3 * spot.r + 6)
  let n = 0, m = 0
  for (let y = Math.max(0, Math.floor(spot.y - R)); y < Math.min(H, spot.y + R); y++) for (let x = Math.max(0, Math.floor(spot.x - R)); x < Math.min(W, spot.x + R); x++) {
    const i = 4 * (y * W + x), b = bin(frame[i], frame[i + 1], frame[i + 2])
    if (own.has(y * W + x)) { on[b]++; n++ } else { off[b]++; m++ }
  }
  return { on: on.map(v => v / Math.max(1, n)), off: off.map(v => v / Math.max(1, m)) }
}

// frame(i) returns RGBA pixels, or a promise of them. Returns [{ x, y, r } or null] for each frame.
export async function follow(frame, count, W, H, seed, { empty = null, tell = () => {} } = {}) {
  const first = await frame(seed.i), spot = pick(first, empty, W, H, seed.x, seed.y)
  if (!spot) throw Error('I could not tell what you clicked from the background. Click the middle of it, in a frame where it stands out.')
  // Its shadow follows it around. Leave that out, unless the thing itself looks like a shadow, such as a grey stone on
  // a grey road.
  const lit = empty && spot.pixels.filter(([a, b]) => !shade(first, 4 * (b * W + a), empty, 4 * (b * W + a))).length > .45 * spot.pixels.length
  const colours = palette(first, W, H, spot), out = new Array(count).fill(null); out[seed.i] = { x: spot.x, y: spot.y, r: spot.r }
  const pieces = new Array(count).fill(null); if (empty) pieces[seed.i] = cut(first, W, H, spot)
  const weight = (f, i, bare) => {
    const b = bin(f[i], f[i + 1], f[i + 2]), p = colours.on[b], c = p / (p + colours.off[b] + .004), d = empty ? far(f, i, empty, i) : 60
    return Math.min(1, Math.max(0, (d - 18) / 40)) * (empty && !shade(f, i, empty, i) ? .5 + .5 * c : (.25 + .75 * c) * (bare ? .28 : 1))
  }
  for (const way of [1, -1]) {
    let last = { ...out[seed.i] }, v = [0, 0], lost = 0
    for (let i = seed.i + way; i >= 0 && i < count; i += way) {
      const f = await frame(i), gx = last.x + v[0] * (lost + 1), gy = last.y + v[1] * (lost + 1), R = Math.ceil(Math.max(3 * spot.r, 14) + .8 * Math.hypot(...v) + 10 * lost + (i === seed.i + way ? 6 * spot.r : 0))
      const x0 = Math.max(0, Math.floor(gx - R)), x1 = Math.min(W, Math.ceil(gx + R)), y0 = Math.max(0, Math.floor(gy - R)), y1 = Math.min(H, Math.ceil(gy + R)), w = x1 - x0, h = y1 - y0
      let best = null
      // First without its shadow. If that leaves too little, with it.
      if (w > 2 && h > 2) for (const bare of lit ? [true, false] : [false]) {
        if (best) break
        const q = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) q[y * w + x] = weight(f, 4 * ((y + y0) * W + x + x0), bare)
        // Connected patches of likely pixels. Pick the one with the right size nearest to where it should be.
        const seen = new Uint8Array(w * h)
        for (let s = 0; s < w * h; s++) if (!seen[s] && q[s] > .45) {
          const stack = [s], mine = []; let m = 0, sx = 0, sy = 0, n = 0, edge = false; seen[s] = 1
          while (stack.length) {
            const k = stack.pop(), x = k % w, y = (k - x) / w; mine.push(k); m += q[k]; sx += q[k] * x; sy += q[k] * y; n++
            if (x + x0 === 0 || y + y0 === 0 || x + x0 === W - 1 || y + y0 === H - 1) edge = true
            for (const t of [x + 1 < w ? k + 1 : -1, x ? k - 1 : -1, y + 1 < h ? k + w : -1, y ? k - w : -1]) if (t >= 0 && !seen[t] && q[t] > .3) { seen[t] = 1; stack.push(t) }
          }
          if (n < .2 * spot.area || edge) continue
          for (const k of inside(mine, w)) { m += .8; sx += .8 * (k % w); sy += .8 * Math.floor(k / w); n++ }
          const size = n / spot.area; if (size < .3 || size > 3) continue
          const x = sx / m + x0, y = sy / m + y0, away = Math.hypot(x - gx, y - gy), cost = away / (R + 1) + .5 * Math.abs(Math.log(size))
          if (!best || cost < best.cost) best = { x, y, r: Math.sqrt(n / Math.PI), cost, bare }
        }
      }
      tell(Math.abs(i - seed.i))
      if (!best) { if (++lost > 6) break; continue }
      const now = [(best.x - last.x) / (lost + 1), (best.y - last.y) / (lost + 1)]; v = i === seed.i + way ? now : [0, 1].map(k => .7 * now[k] + .3 * v[k])
      last = { x: best.x, y: best.y, r: best.r }; out[i] = { ...last, bare: best.bare }; lost = 0; if (empty) pieces[i] = cut(f, W, H, last)
    }
  }
  const round = empty && spot.r > 5 ? sharpen(out, pieces, empty, W, spot.r) : null
  // Before a hand lets go, and after something has come to rest behind something, a part of the edge can still be seen where it should be.
  if (round && round.r >= 5) for (const way of [-1, 1]) {
    let i = way < 0 ? out.findIndex(Boolean) : out.findLastIndex(Boolean), last = out[i], before = out[i - way], lost = 0; if (!last || !before) continue
    let v = [last.x - before.x, last.y - before.y]; for (i += way; i >= 0 && i < count && lost < 3; i += way) {
      const f = await frame(i), look = (x, y, far) => ring(cut(f, W, H, { x, y, r: round.r }), empty, W, { x, y }, [round.r], [round.flat], far * round.r), a = look(last.x + v[0], last.y + v[1], .45), b = look(last.x, last.y, .3), g = a.s > b.s ? a : b
      if (!(g.s > .6 * round.sure) || g.x < round.r || g.y < round.r || g.x > W - round.r || g.y > H - round.r) { lost++; continue }
      const n = lost + 1; v = [(g.x - last.x) / n, (g.y - last.y) / n]; if (Math.hypot(...v) < .06 * round.r) v = [0, 0]; last = { x: g.x, y: g.y, r: round.r }; out[i] = { ...last }; lost = 0
    }
  }
  return { points: out, size: round?.r ?? spot.r, round }
}

// Everything in a picture that stands out from the empty scene, as compact patches.
export function patches(pixels, empty, W, H, least) {
  const seen = new Uint8Array(W * H), list = [], on = k => far(pixels, 4 * k, empty, 4 * k) > 60
  for (let s = 0; s < W * H; s++) if (!seen[s] && on(s)) {
    const stack = [s]; let n = 0, sx = 0, sy = 0, x0 = W, x1 = 0, y0 = H, y1 = 0, sum = 0; seen[s] = 1
    while (stack.length) {
      const k = stack.pop(), x = k % W, y = (k - x) / W; n++; sx += x; sy += y; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); sum += Math.min(200, far(pixels, 4 * k, empty, 4 * k))
      for (const t of [x + 1 < W ? k + 1 : -1, x ? k - 1 : -1, y + 1 < H ? k + W : -1, y ? k - W : -1]) if (t >= 0 && !seen[t] && on(t)) { seen[t] = 1; stack.push(t) }
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1
    if (n > least && n < W * H / 12 && x0 > 0 && y0 > 0 && x1 < W - 1 && y1 < H - 1) list.push({ x: sx / n, y: sy / n, n, full: n / (w * h), long: Math.max(w / h, h / w), sum: sum / n })
  }
  return list
}

// Something fast is far away in the next picture, and nothing near its last place says which patch it is. But a thrown
// thing goes on smoothly. Start from any three patches that could be one throw, go on both ways, and keep the longest.
export function link(all) {
  const N = all.length, like = (a, b) => Math.abs(Math.log(a.n / b.n)) < .9
  // Films that were converted miss single pictures, so the time that has really passed (t) can be one more than the count.
  const at = (path, t) => { const p = path.slice(-5), T = p.map(q => q.t - t); return { x: curveAt(T, p.map(q => q.x), p.length > 3 ? 2 : 1), y: curveAt(T, p.map(q => q.y), 2) } }
  const grow = (path, way) => {
    for (let i = path.at(-1).i + way, miss = 0; i >= 0 && i < N && miss < 4; i += way) {
      const last = path.at(-1); let best = null, near = 1
      for (const late of [0, 1]) {
        const t = last.t + (i - last.i) + way * late, g = at(path, t), room = 5 + .2 * Math.hypot(g.x - last.x, g.y - last.y) / (late + 1)
        for (const q of all[i]) if (like(q, last)) { const d = Math.hypot(q.x - g.x, q.y - g.y) / room + .3 * late; if (d < near) { near = d; best = { ...q, i, t } } }
      }
      if (best) { path.push(best); miss = 0 } else miss++
    }
    return path
  }
  let best = null, most = 0
  for (let a = 0; a < N - 2; a++) for (const p of all[a]) for (let b = a + 1; b <= Math.min(a + 2, N - 2); b++) for (const q of all[b]) {
    const far = Math.hypot(q.x - p.x, q.y - p.y) / (b - a), size = Math.sqrt(p.n / Math.PI); if (!like(p, q) || far < .4 * size || far > 25 * size) continue
    for (let c = b + 1; c <= Math.min(b + 2, N - 1); c++) for (const r of all[c]) {
      if (!like(q, r) || best?.some(m => m.i === b && m.x === q.x)) continue
      for (const [u, v] of [[0, 0], [1, 0], [0, 1]]) {
        const k = (c - b + v) / (b - a + u), dx = r.x - q.x - k * (q.x - p.x), dy = r.y - q.y - k * (q.y - p.y), f = far / (u + 1); if (Math.abs(dx) > 3 + .12 * f || Math.abs(dy) > 5 + .35 * f) continue
        const later = grow([{ ...p, i: a, t: a }, { ...q, i: b, t: b + u }, { ...r, i: c, t: c + u + v }], 1), path = grow([...later].reverse(), -1), worth = travelled(path)
        if (worth > most) { most = worth; best = path }
      }
    }
  }
  return best && best.length > 5 ? best.sort((a, b) => a.i - b.i) : null
}
// How much a path is worth: the pictures it is seen in, if it really goes somewhere.
function travelled(path) {
  const p = path.filter(Boolean); if (p.length < 3) return 0
  const r = p[0].r ?? Math.sqrt(middle(p.map(q => q.n)) / Math.PI), wide = Math.hypot(...['x', 'y'].map(k => Math.max(...p.map(q => q[k])) - Math.min(...p.map(q => q[k])))); return p.length * Math.min(1, wide / (10 * r))
}
// Least squares of degree 0 to 2, read off at t = 0.
function curveAt(t, v, deg) {
  const n = deg + 1, A = Array.from({ length: n }, () => new Array(n + 1).fill(0)); t.forEach((x, k) => { for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i][j] += x ** (i + j); A[i][n] += x ** i * v[k] } })
  for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = A[k][i] / A[i][i]; for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j] } }
  return A[0][n] / A[0][0]
}

// Guess what is worth following: a compact patch that stands out from the empty scene and is in a new place each time.
// `few` holds some frames in order as [{ i, pixels }]. Returns { i, x, y } or null.
export function spotMover(few, empty, W, H) {
  const all = few.map(({ i, pixels }) => patches(pixels, empty, W, H, W * H / 20000 + 8).map(p => ({ i, ...p })))
  let best = null
  all.forEach((list, k) => { for (const b of list) {
    // How many of the other frames have a patch of the same size somewhere else?
    let match = 0, moved = 0
    all.forEach((other, q) => { if (q === k) return; const c = other.filter(o => Math.abs(Math.log(o.n / b.n)) < .5).sort((p, r) => Math.hypot(p.x - b.x, p.y - b.y) - Math.hypot(r.x - b.x, r.y - b.y))[0]; if (c) { match++; moved = Math.max(moved, Math.hypot(c.x - b.x, c.y - b.y)) } })
    const value = (match + 1) * b.full * (b.sum / 100) / Math.max(1, b.long / 2) * Math.min(1, moved / (.12 * W)) * Math.min(1, Math.sqrt(b.n / (W * H / 500)))
    if (!best || value > best.value) best = { ...b, value }
  } })
  if (!(best?.value > 0)) return null
  // Of all the frames that show it, start from one where it stands out and has its usual size.
  const same = all.flat().filter(o => Math.abs(Math.log(o.n / best.n)) < .5 && Math.abs(o.full - best.full) < .2), n = middle(same.map(o => o.n)), clear = o => o.full * o.sum / 100 - Math.abs(Math.log(o.n / n)), pick = same.reduce((a, o) => clear(o) > clear(a) ? o : a, best)
  // Other pictures to start from, in case something else touches it in this one.
  const more = [...new Map(same.sort((a, b) => clear(a) - clear(b)).map(o => [o.i, o])).values()].filter(o => o.i !== pick.i).sort((a, b) => clear(b) - clear(a)).slice(0, 3).map(({ i, x, y }) => ({ i, x, y }))
  return { i: pick.i, x: pick.x, y: pick.y, more }
}

// The whole job for a film: the empty scene, what moves, and where it is in every picture. `at` is where to look instead
// of guessing what moves: { i, x, y }. frame(i) gives RGBA pixels, or a promise of them.
export async function watch(picture, count, W, H, options = {}) {
  const even = steadyLight(await picture(0), W, H), seen = new Map(), sharp = options.sharp
  // One picture at a time is asked for, and most are asked for more than once.
  const of = async i => { const f = await picture(i); if (!seen.has(i)) seen.set(i, even.of(f)); return even.made(f, seen.get(i)) }
  return single(await watchEven(of, count, W, H, sharp ? { ...options, sharp: { ...sharp, frame: async i => { if (!seen.has(i)) await of(i); return even.made(await sharp.frame(i), seen.get(i)) } } } : options), picture)
}
// Phones now and then leave out a picture, and whoever reads the film shows the one before it again. The thing seems to stand still for a moment then.
// Such a repeat says nothing about where it is, so it does not count.
async function single(got, picture) {
  for (const P of got.points ? [got.points, ...got.others ?? []] : []) for (let i = P.length - 2; i > 0; i--) {
    const a = P[i - 1], p = P[i], b = P[i + 1] ?? P[i + 2]; if (!a || !p || !b || Math.hypot(p.x - a.x, p.y - a.y) > .3 || Math.hypot(b.x - p.x, b.y - p.y) < 1) continue
    const f = (await picture(i - 1)).slice(), g = await picture(i); let same = true; for (let k = 0; k < f.length && same; k += 52) same = f[k] === g[k]; if (same) P[i] = null
  } return got
}
// A phone changes how bright its pictures are while it films. Then everything differs a little from the empty scene. How much brighter each
// colour is than in the first picture shows in most of the picture, whatever moves in it.
function steadyLight(first, W, H) {
  const at = []; for (let j = 0; j < 24; j++) for (let i = 0; i < 36; i++) at.push(4 * (Math.floor((j + .5) * H / 24) * W + Math.floor((i + .5) * W / 36)))
  return {
    of(f) { const by = [0, 1, 2].map(c => { const q = []; for (const k of at) if (first[k + c] > 25 && first[k + c] < 225 && f[k + c] < 250) q.push((f[k + c] + .5) / (first[k + c] + .5)); if (q.length < 100) return 1; q.sort((a, b) => a - b); return q[q.length >> 1] }); return by.some(v => Math.abs(v - 1) > .02) ? by : null },
    made(f, by) { if (!by) return f; const o = new Uint8ClampedArray(f.length), T = by.map(v => Uint8ClampedArray.from({ length: 256 }, (_, i) => i / v)); for (let i = 0; i < f.length; i += 4) { o[i] = T[0][f[i]]; o[i + 1] = T[1][f[i + 1]]; o[i + 2] = T[2][f[i + 2]]; o[i + 3] = 255 } return o },
  }
}
async function watchEven(picture, count, W, H, options = {}) {
  // Is the camera still? Look at a few pictures, in order. Then hold every picture to the first one if it is not.
  const { tell = () => {} } = options, first = await picture(0), hand = steadier(first, W, H), still = m => Math.max(...[[0, 0], [W, 0], [0, H], [W, H]].map(([x, y]) => { const q = hand.back(m, x, y); return Math.hypot(q[0] - x, q[1] - y) })) < 1.2
  let shaky = 0, seen = 0; const n = Math.min(10, count)
  if (hand.places >= 10) for (let k = 1; k < n; k++) { tell(.1 * k / n, 'look'); const f = await picture(Math.floor(k * (count - 1) / (n - 1))), m = hand.move(f, true); if (m) { seen++; if (!still(m) && hand.helps(f, m)) shaky++ } }
  if (shaky < 3 || seen < 5) return track(picture, count, W, H, options)
  const calm = steadier(first, W, H), moves = [[1, 0, 0, 0]]; for (let i = 1; i < count; i++) { tell(.1 + .4 * i / count, 'hold'); moves.push(calm.move(await picture(i)) ?? moves[i - 1]) }
  const held = p => { const [a, b, c, d] = moves[p.i], x = p.x - c, y = p.y - d, k = a * a + b * b; return { ...p, x: (a * x + b * y) / k, y: (a * y - b * x) / k } }, at = options.at && (Array.isArray(options.at) ? options.at.map(held) : held(options.at))
  return { ...await track(async i => calm.hold(await picture(i), moves[i]), count, W, H, { ...options, sharp: null, at, tell: (p, doing) => tell(.5 + .5 * p, doing) }), moves }
}
// Where the edge is along lines from the middle, to a fraction of a pixel, and the circle that fits these places best. Some lines cross a
// shadow or a finger, or something with the same colour: they lie off the circle and count for nothing.
function rim({ d: f, x0, y0, w, h }, empty, W, { x, y, r, flat }, known = false) {
  const own = (px, py) => {
    const i = Math.floor(px), j = Math.floor(py), u = px - i, v = py - j; if (i < x0 || j < y0 || i + 1 >= x0 + w || j + 1 >= y0 + h) return NaN; let s = 0
    for (const [a, b, q] of [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]) { const k = 4 * ((j + b - y0) * w + i + a - x0), e = 4 * ((j + b) * W + i + a); s += q * (shade(f, k, empty, e) ? 0 : Math.min(130, far(f, k, empty, e))) } return s
  }
  let c = { x, y, r }, fit = null
  for (let round = 0; round < 4; round++) {
    const P = [], lo = Math.max(1, c.r - Math.max(4, .4 * c.r)), hi = c.r + Math.max(3.5, .35 * c.r)
    for (const [a, b] of SPOKES) {
      const v = []; for (let u = hi; u >= lo; u -= .5) v.push(own(c.x + u * a, c.y + u * flat * b)); if (v.some(Number.isNaN)) continue
      const deep = v.slice(-5).reduce((n, q) => n + q, 0) / 5; if (deep < 40) continue; const half = deep / 2, k = v.findIndex((q, i) => q >= half && (v[i + 1] ?? q) >= half); if (k < 1) continue
      const u = hi - .5 * (k - 1 + (half - v[k - 1]) / Math.max(1e-6, v[k] - v[k - 1])); P.push([c.x + u * a, (c.y + u * flat * b)])
    }
    if (P.length < 14) return fit
    let q = { ...c }, off = []
    for (let it = 0; it < 12; it++) {
      const D = P.map(([a, b]) => { const dx = a - q.x, dy = (b - q.y) / flat, l = Math.hypot(dx, dy) || 1; return [dx / l, dy / l, l - q.r] }); off = D.map(d => d[2]); const usual = Math.max(.25, 1.48 * middle(off.map(Math.abs))), A = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
      for (const [a, b, e] of D) { const t = e / (3 * usual); if (Math.abs(t) >= 1) continue; const g = (1 - t * t) ** 2, J = [a, b / flat, known ? 0 : 1]; for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) A[i][j] += g * J[i] * J[j]; A[i][3] += g * J[i] * e } }
      for (let i = 0; i < 3; i++) A[i][i] += 1e-6 + (i === 2 && known ? 1 : 0); const s = solve(A); if (!s) return fit; q = { x: q.x + s[0], y: q.y + s[1], r: q.r + s[2] }; if (Math.abs(s[0]) + Math.abs(s[1]) < .004) break
    }
    const sure = off.filter(e => Math.abs(e) < .8 + .03 * q.r).length / SPOKES.length; if (Math.hypot(q.x - x, q.y - y) > .6 * r || q.r < .55 * r || q.r > 1.6 * r) return fit
    const done = Math.hypot(q.x - c.x, q.y - c.y) < .05; c = q; fit = { ...q, flat, sure }; if (done && round) break
  }
  return fit
}

// Small round things are only a few pixels wide in the small pictures that everything works with. If the film has larger ones, look
// there again, only around where it was found. `sharp` is { k, frame(i) } with pictures that are k times as large.
async function closer(got, { k, frame }, count, W, H, tell) {
  const P = got.points, w = Math.round(W * k), h = Math.round(H * k), big = p => ({ x: (p.x + .5) * k - .5, y: (p.y + .5) * k - .5, r: p.r * k }), small = v => (v + .5) / k - .5, seen = P.map((p, i) => p ? i : -1).filter(i => i >= 0), n = 11, some = []; if (seen.length < 12) return got
  for (let j = 0; j < n; j++) { tell(.3 * j / n); some.push((await frame(Math.floor(j * (count - 1) / (n - 1)))).slice()) }
  const empty = emptyScene(some, w, h), pieces = new Map(), R0 = got.round.r * k; some.length = 0
  for (const [j, i] of seen.entries()) { tell(.3 + .5 * j / seen.length); pieces.set(i, cut(await frame(i), w, h, { ...big(P[i]), r: R0 })) }
  // First how large it is, then where it is.
  const flat = got.round.flat, all = seen.map(i => rim(pieces.get(i), empty, w, { ...big(P[i]), r: R0, flat })), good = all.filter(g => g && g.sure > .6); if (good.length < .4 * seen.length) return got
  const out = P.map(() => null), r = middle(good.map(g => g.r)), late = seen.map((i, j) => { tell(.8 + .2 * j / seen.length); 
    // Two ways to see the middle: from a circle through the edge, and from how well a disc fills the place. Each has its own small errors.
    const g = rim(pieces.get(i), empty, w, { ...all[j] ?? big(P[i]), r, flat }, true), d = ring(pieces.get(i), empty, w, g ?? big(P[i]), [r], [flat], .25 * r), a = g && g.sure > .4, b = d.s > .5, both = a && b && Math.hypot(g.x - d.x, g.y - d.y) < .2 * r, q = both ? { x: (g.x + d.x) / 2, y: (g.y + d.y) / 2 } : a ? g : d; return { i, ok: a || b, x: small(q.x), y: small(q.y) }
  })
  // Where the edge cannot be seen well, move the old place by as much as the ones before and after it were moved.
  late.forEach((q, j) => { if (q.ok) { out[q.i] = { x: q.x, y: q.y, r: r / k }; return } const near = late.slice(Math.max(0, j - 5), j + 6).filter(p => p.ok), p = P[q.i]; if (near.length > 2) out[q.i] = { x: p.x + middle(near.map(a => a.x - P[a.i].x)), y: p.y + middle(near.map(a => a.y - P[a.i].y)), r: r / k } })
  if (late.filter(q => q.ok).length < .6 * seen.length) return got
  return { ...got, points: out, size: r / k, round: { ...got.round, r: r / k } }
}
// A pale ball in front of a pale wall: only its bright side stands out in one picture, so the place found is off to that side, always by the
// same amount. Lay many pictures over each other, with that place in the middle, and the whole disc comes out of the noise.
async function whole(got, frame, W, H) {
  const { points: P, empty, round } = got; if (!P || !empty || got.others) return got; const { r: small, flat } = round ?? { r: 1.45 * got.size, flat: 1 }, r = Math.max(6.5, small), seen = P.map((p, i) => p ? i : -1).filter(i => i >= 0); if (seen.length < 16 || small < 3) return got
  const R = Math.ceil(2.2 * r), n = 2 * R + 1, few = Array.from({ length: 31 }, (_, k) => seen[Math.floor((k + .5) * seen.length / 31)]).filter((v, k, a) => a.indexOf(v) === k), all = Array.from({ length: n * n }, () => [])
  for (const i of few) { const f = await frame(i), { x, y } = P[i], a = Math.floor(x), b = Math.floor(y), u = x - a, v = y - b; for (let q = -R; q <= R; q++) for (let p = -R; p <= R; p++) { let s = 0; if (a + p < 0 || b + q < 0 || a + p + 1 >= W || b + q + 1 >= H) continue; for (const [c, d, w] of [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]) { const k = 4 * ((b + q + d) * W + a + p + c); s += w * Math.min(120, far(f, k, empty, k)) } all[(q + R) * n + p + R].push(s) } }
  const M = all.map(v => v.length > 6 ? middle(v) : NaN), rest = []; for (let q = -R; q <= R; q++) for (let p = -R; p <= R; p++) { const l = Math.hypot(p, q / flat); if (l > 1.75 * r && l < 2.15 * r && Number.isFinite(M[(q + R) * n + p + R])) rest.push(M[(q + R) * n + p + R]) } if (rest.length < 20) return got
  const base = middle(rest), soft = 2 + .25 * base, at = (x, y) => { const a = Math.floor(x + R), b = Math.floor(y + R), u = x + R - a, v = y + R - b; if (a < 0 || b < 0 || a + 1 >= n || b + 1 >= n) return NaN; return (M[b * n + a] * (1 - u) + M[b * n + a + 1] * u) * (1 - v) + (M[(b + 1) * n + a] * (1 - u) + M[(b + 1) * n + a + 1] * u) * v }
  const rate = (x, y, r) => { let s = 0, k = 0; for (const [c, q] of SPOKES) { const i1 = at(x + (r - 1) * c, y + (r - 1) * flat * q), i2 = at(x + (r - 2) * c, y + (r - 2) * flat * q), o1 = at(x + (r + 1) * c, y + (r + 1) * flat * q), o2 = at(x + (r + 2) * c, y + (r + 2) * flat * q), v = i1 + i2 + o1 + o2; if (!Number.isFinite(v)) continue; k++; s += Math.max(0, Math.min(2.6, Math.log((Math.max(0, (i1 + i2) / 2 - base) + soft) / (Math.max(0, (o1 + o2) / 2 - base) + soft)))) } return k > .7 * SPOKES.length ? s / k : 0 }
  let best = { x: 0, y: 0, r: small, s: rate(0, 0, small) }; const was = best.s; for (let x = -.6; x <= .601; x += .1) for (let y = -.6; y <= .601; y += .1) for (let k = round ? .85 * small / r : .6; k <= (round ? 1.61 : 1.4); k += .05) { const s = rate(x * r, y * r, k * r); if (s > best.s) best = { x: x * r, y: y * r, r: k * r, s } }
  for (const h of [.05 * r, .02 * r]) { const c = best; for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) for (let k = -2; k <= 2; k++) { const s = rate(c.x + i * h, c.y + j * h, c.r + k * h); if (s > best.s) best = { x: c.x + i * h, y: c.y + j * h, r: c.r + k * h, s } } }
  // Only if it was clearly off to one side and there is an edge all the way round the new place. Things that are not round, or already found well, stay as they are.
  const round1 = SPOKES.filter(([c, q]) => Math.log((Math.max(0, at(best.x + (best.r - 1.5) * c, best.y + (best.r - 1.5) * flat * q) - base) + soft) / (Math.max(0, at(best.x + (best.r + 1.5) * c, best.y + (best.r + 1.5) * flat * q) - base) + soft)) > .4).length / SPOKES.length
  if (best.s < 1.6 || best.s < 1.25 * was || round1 < .95 || Math.hypot(best.x, best.y) < .25 * small) return got
  // Blur spreads the edge a little outwards.
  best.r *= .94; const moved = P.map(p => p && { ...p, x: p.x + best.x, y: p.y + best.y, r: best.r }), fine = []
  // Now that its size is known, the side that does stand out is enough to say where it is in each picture.
  for (const i of seen) { const p = moved[i], g = ring(cut(await frame(i), W, H, p), empty, W, p, [best.r], [flat], .35 * best.r); fine.push({ i, ...g }) } const usual = middle(fine.map(g => g.s)); if (usual > .2) for (const g of fine) if (g.s > .55 * usual) { moved[g.i].x = g.x; moved[g.i].y = g.y }
  return { ...got, points: moved, size: best.r, round: { flat, ...round, r: best.r } }
}
async function track(frame, count, W, H, options = {}) {
  const { sharp = null, tell = () => {} } = options, got = await whole(await find(frame, count, W, H, { ...options, tell: (p, doing) => tell(sharp ? .7 * p : p, doing) }), frame, W, H)
  return sharp && sharp.k > 1.3 && got.round && got.round.r < 14 && !got.others ? closer(got, sharp, count, W, H, p => tell(.7 + .3 * p, 'follow')) : got
}
async function find(frame, count, W, H, { at = null, empty = null, bar = false, tell = () => {} } = {}) {
  if (bar && Array.isArray(at)) at = at[0]
  if (Array.isArray(at)) { if (at.length === 1) at = at[0]; else { let n = 0; const all = await chase(frame, count, W, H, at, { tell: () => tell(Math.min(1, ++n / count), 'follow') }); return { empty, at: at[0], points: all[0].points, others: all.slice(1).map(t => t.points), size: all[0].size, round: null } } }
  const clicked = !!at; if (!empty) { const n = Math.min(41, count), some = []; for (let k = 0; k < n; k++) { tell(.3 * k / n, 'look'); some.push(await frame(Math.floor(k * (count - 1) / Math.max(1, n - 1)))) } empty = emptyScene(some, W, H) }
  // An arm that turns: its direction counts as well as its place.
  if (bar) { if (!at) throw Error('Click the middle of the last arm.'); const got = await followBar(frame, count, W, H, at, { empty, tell: p => tell(.3 + .7 * p, 'follow') }); return { empty, at, ...got } }
  let seeds = []; if (!at) { const n = Math.min(12, count), few = []; for (let k = 0; k < n; k++) { tell(.3 + .15 * k / n, 'look'); const i = Math.floor((k + .5) * count / n); few.push({ i, pixels: await frame(i) }) } at = spotMover(few, empty, W, H); seeds = at?.more ?? [] }
  // While following, also note everything that stands out in each picture.
  const all = Array.from({ length: count }, () => null), note = async i => { const f = await frame(i); all[i] ??= patches(f, empty, W, H, 12).sort((a, b) => b.n * b.sum - a.n * a.sum).slice(0, 14); return f }
  let n = 0, got = null; if (at) try { got = await follow(i => { tell(.45 + .55 * Math.min(1, ++n / count), 'follow'); return clicked ? frame(i) : note(i) }, count, W, H, at, { empty }) } catch (e) { if (e.message === 'stopped') throw e }
  const poor = p => { const from = p.findIndex(Boolean), to = p.findLastIndex(Boolean); return from < 0 ? 9 : shakes(p) / 1.2 + 4 * (1 - p.filter(Boolean).length / count) }
  if (!clicked) for (const seed of seeds) {
    if (got && poor(got.points) < 1.2) break
    let next = null; try { next = await follow(i => { tell(.75, 'follow'); return frame(i) }, count, W, H, seed, { empty }) } catch (e) { if (e.message === 'stopped') throw e }
    if (next && poor(next.points) < .8 * poor(got?.points ?? [])) { got = next; at = seed }
  }
  // Now that it is known that it is round and how large, look for it anew in all pictures.
  if (got?.round) {
    const { r, flat } = got.round, all = []; for (let i = 0; i < count; i++) { tell(.75 + .2 * i / count, 'follow'); all.push(candidates(await frame(i), empty, W, H, r, flat)) }
    const { path } = smoothest(all, r), usual = middle(path.filter(Boolean).map(p => p.s).concat(0)), sure = path.map(p => p && p.s > .5 * usual ? p : null)
    // What was followed evenly already stays as it is.
    if (sure.filter(Boolean).length > .7 * got.points.filter(Boolean).length) { const here = await settle(frame, sure, empty, W, H, r, flat, i => tell(.95 + .05 * i / count, 'follow')); if (poor(got.points) > .6 && poor(here) < .8 * poor(got.points)) got = { ...got, points: here } }
  }
  // It may have followed the wrong thing, or lost it on the way. Look whether something flies through more of the film.
  if (!clicked && !(got && travelled(got.points) > .7 * count)) {
    for (let i = 0; i < count; i++) if (!all[i]) { tell(.99, 'follow'); await note(i) }
    const path = link(all)
    if (path && travelled(path) > 1.15 * (got ? travelled(got.points) : 0)) { const size = Math.sqrt(middle(path.map(p => p.n)) / Math.PI), points = new Array(count).fill(null); for (const p of path) points[p.i] = { x: p.x, y: p.y, r: size }; return { empty, at: path[path.length >> 1], points, size, round: null } }
  }
  // What was clicked may stay in one place all the time, be tied to something, or have colours like what is behind it.
  // Then follow it by what it looks like instead.
  if (clicked && poor(got?.points ?? []) > .7) { let n = 0; const [t] = await chase(frame, count, W, H, [at], { empty, tell: () => tell(Math.min(1, .5 + ++n / count / 2), 'follow') }); if (poor(t.points) < .7 * poor(got?.points ?? [])) got = { points: t.points, size: t.size, round: null } }
  if (!got) return { empty, points: null }
  return { empty, at, ...got }
}
