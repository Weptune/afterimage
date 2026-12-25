// Follow one moving thing through a video from a camera that stands still. No trained network: what differs from the
// empty scene, has the colours of the thing that was clicked, and is near where it should be by now.

const BINS = 8, bin = (r, g, b) => (r * BINS >> 8) * BINS * BINS + (g * BINS >> 8) * BINS + (b * BINS >> 8)
const far = (a, i, b, j) => Math.abs(a[i] - b[j]) + Math.abs(a[i + 1] - b[j + 1]) + Math.abs(a[i + 2] - b[j + 2])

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
  const m = [0, 1].map(k => list.reduce((n, p) => n + p[k], 0) / list.length)
  return { x: m[0], y: m[1], r: Math.max(2, Math.sqrt(list.length / Math.PI)), area: list.length, pixels: list }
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
  const colours = palette(first, W, H, spot), out = new Array(count).fill(null); out[seed.i] = { x: spot.x, y: spot.y, r: spot.r }
  const weight = (f, i) => {
    const b = bin(f[i], f[i + 1], f[i + 2]), p = colours.on[b], c = p / (p + colours.off[b] + .004), d = empty ? far(f, i, empty, i) : 60
    return Math.min(1, Math.max(0, (d - 18) / 40)) * (.25 + .75 * c)
  }
  for (const way of [1, -1]) {
    let last = { ...out[seed.i] }, v = [0, 0], lost = 0
    for (let i = seed.i + way; i >= 0 && i < count; i += way) {
      const f = await frame(i), gx = last.x + v[0] * (lost + 1), gy = last.y + v[1] * (lost + 1), R = Math.ceil(Math.max(3 * spot.r, 14) + .8 * Math.hypot(...v) + 10 * lost + (i === seed.i + way ? 6 * spot.r : 0))
      const x0 = Math.max(0, Math.floor(gx - R)), x1 = Math.min(W, Math.ceil(gx + R)), y0 = Math.max(0, Math.floor(gy - R)), y1 = Math.min(H, Math.ceil(gy + R)), w = x1 - x0, h = y1 - y0
      let best = null
      if (w > 2 && h > 2) {
        const q = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) q[y * w + x] = weight(f, 4 * ((y + y0) * W + x + x0))
        // Connected patches of likely pixels. Pick the one with the right size nearest to where it should be.
        const seen = new Uint8Array(w * h)
        for (let s = 0; s < w * h; s++) if (!seen[s] && q[s] > .45) {
          const stack = [s]; let m = 0, sx = 0, sy = 0, n = 0, edge = false; seen[s] = 1
          while (stack.length) {
            const k = stack.pop(), x = k % w, y = (k - x) / w; m += q[k]; sx += q[k] * x; sy += q[k] * y; n++
            if (x + x0 === 0 || y + y0 === 0 || x + x0 === W - 1 || y + y0 === H - 1) edge = true
            for (const t of [x + 1 < w ? k + 1 : -1, x ? k - 1 : -1, y + 1 < h ? k + w : -1, y ? k - w : -1]) if (t >= 0 && !seen[t] && q[t] > .3) { seen[t] = 1; stack.push(t) }
          }
          const size = n / spot.area; if (size < .3 || size > 3 || edge) continue
          const x = sx / m + x0, y = sy / m + y0, away = Math.hypot(x - gx, y - gy), cost = away / (R + 1) + .5 * Math.abs(Math.log(size))
          if (!best || cost < best.cost) best = { x, y, r: Math.sqrt(n / Math.PI), cost }
        }
      }
      tell(Math.abs(i - seed.i))
      if (!best) { if (++lost > 6) break; continue }
      const now = [(best.x - last.x) / (lost + 1), (best.y - last.y) / (lost + 1)]; v = i === seed.i + way ? now : [0, 1].map(k => .7 * now[k] + .3 * v[k])
      out[i] = { x: best.x, y: best.y, r: best.r }; last = out[i]; lost = 0
    }
  }
  return { points: out, size: spot.r }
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
    const value = (match + 1) * b.full * (b.sum / 100) / Math.max(1, b.long / 2) * Math.min(1, moved / (.04 * W)) * Math.min(1, b.n / (W * H / 4000))
    if (!best || value > best.value) best = { ...b, value }
  } })
  return best?.value > 0 ? { i: best.i, x: best.x, y: best.y } : null
}
