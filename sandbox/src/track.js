// Follow one moving thing through a video from a camera that stands still. No trained network: what differs from the
// empty scene, has the colours of the thing that was clicked, and is near where it should be by now.

const BINS = 8, bin = (r, g, b) => (r * BINS >> 8) * BINS * BINS + (g * BINS >> 8) * BINS + (b * BINS >> 8)
const far = (a, i, b, j) => Math.abs(a[i] - b[j]) + Math.abs(a[i + 1] - b[j + 1]) + Math.abs(a[i + 2] - b[j + 2])

// A shadow is the same place, only darker: every colour loses the same share.
const shade = (a, i, b, j) => {
  const p = (a[i] + 4) / (b[j] + 4), q = (a[i + 1] + 4) / (b[j + 1] + 4), r = (a[i + 2] + 4) / (b[j + 2] + 4), m = (p + q + r) / 3
  return m > .42 && m < 1.02 && Math.max(p, q, r) - Math.min(p, q, r) < .1
}

// The scene without the moving thing: the middle value of each pixel over time.
export function emptyScene(frames, W, H) {
  const out = new Uint8ClampedArray(W * H * 4), n = frames.length, v = new Uint8Array(n)
  for (let i = 0; i < W * H * 4; i++) {
    if (i % 4 === 3) { out[i] = 255; continue }
    for (let k = 0; k < n; k++) v[k] = frames[k][i]
    v.sort(); out[i] = v[n >> 1]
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
  if (r >= 8.5) {
    const first = [...tries].sort((p, q) => q.s - p.s)[0].i, at = i => ring(pieces[i], empty, W, patch[i], [r], [flat], .45 * r), from = at(first); here[first] = { x: from.x, y: from.y, r }
    for (const way of [1, -1]) for (let i = first + way, last = first, lost = 0; i >= 0 && i < out.length; i += way) {
      if (!patch[i]) continue
      const guess = { x: here[last].x + patch[i].x - patch[last].x, y: here[last].y + patch[i].y - patch[last].y }, g = ring(pieces[i], empty, W, lost > 5 ? patch[i] : guess, [r], [flat], (lost > 5 ? .45 : .2) * r)
      if (g.s > .6 * good) { here[i] = { x: g.x, y: g.y, r }; lost = 0 } else { here[i] = { ...guess, r }; lost++ }
      last = i
    }
  }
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
  return { points: out, size: round?.r ?? spot.r, round }
}

// Guess what is worth following: a compact patch that stands out from the empty scene and is in a new place each time.
// `few` holds some frames in order as [{ i, pixels }]. Returns { i, x, y } or null.
export function spotMover(few, empty, W, H) {
  const all = few.map(({ i, pixels }) => {
    const seen = new Uint8Array(W * H), list = [], on = k => far(pixels, 4 * k, empty, 4 * k) > 60
    for (let s = 0; s < W * H; s++) if (!seen[s] && on(s)) {
      const stack = [s]; let n = 0, sx = 0, sy = 0, x0 = W, x1 = 0, y0 = H, y1 = 0, sum = 0; seen[s] = 1
      while (stack.length) {
        const k = stack.pop(), x = k % W, y = (k - x) / W; n++; sx += x; sy += y; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); sum += Math.min(200, far(pixels, 4 * k, empty, 4 * k))
        for (const t of [x + 1 < W ? k + 1 : -1, x ? k - 1 : -1, y + 1 < H ? k + W : -1, y ? k - W : -1]) if (t >= 0 && !seen[t] && on(t)) { seen[t] = 1; stack.push(t) }
      }
      const w = x1 - x0 + 1, h = y1 - y0 + 1
      if (n > W * H / 20000 + 8 && n < W * H / 12 && x0 > 0 && y0 > 0 && x1 < W - 1 && y1 < H - 1) list.push({ i, x: sx / n, y: sy / n, n, full: n / (w * h), long: Math.max(w / h, h / w), sum: sum / n })
    }
    return list
  })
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
  return { i: pick.i, x: pick.x, y: pick.y }
}

// The whole job for a film: the empty scene, what moves, and where it is in every picture. `at` is where to look instead
// of guessing what moves: { i, x, y }. frame(i) gives RGBA pixels, or a promise of them.
export async function watch(frame, count, W, H, { at = null, empty = null, tell = () => {} } = {}) {
  if (!empty) { const n = Math.min(21, count), all = []; for (let k = 0; k < n; k++) { tell(.3 * k / n, 'look'); all.push(await frame(Math.floor(k * (count - 1) / Math.max(1, Math.min(20, count - 1))))) } empty = emptyScene(all, W, H) }
  if (!at) { const n = Math.min(12, count), few = []; for (let k = 0; k < n; k++) { tell(.3 + .15 * k / n, 'look'); const i = Math.floor((k + .5) * count / n); few.push({ i, pixels: await frame(i) }) } at = spotMover(few, empty, W, H) }
  if (!at) return { empty, points: null }
  let n = 0; return { empty, at, ...await follow(i => { tell(.45 + .55 * ++n / count, 'follow'); return frame(i) }, count, W, H, at, { empty }) }
}
