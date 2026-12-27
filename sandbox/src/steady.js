// A film from a hand is never quite still. Find how each picture has moved, turned and grown compared with the first
// one, from many small textured places, most of which belong to the scene and not to the thing that moves.

const grey = (f, W, H) => { const g = new Float32Array(W * H); for (let i = 0; i < W * H; i++) g[i] = .3 * f[4 * i] + .59 * f[4 * i + 1] + .11 * f[4 * i + 2]; return g }
const half = (g, W, H) => { const w = W >> 1, h = H >> 1, o = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const k = 2 * y * W + 2 * x; o[y * w + x] = (g[k] + g[k + 1] + g[k + W] + g[k + W + 1]) / 4 } return o }
const middle = a => [...a].sort((p, q) => p - q)[a.length >> 1]
const R = 7 // a place is 15 pixels wide

// Corners: places whose picture changes in both directions, spread over the whole scene.
function corners(g, W, H) {
  const out = [], cols = 12, rows = 8
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    let best = null
    for (let y = Math.max(R + 2, Math.floor(r * H / rows)); y < Math.min(H - R - 2, (r + 1) * H / rows); y += 3) for (let x = Math.max(R + 2, Math.floor(c * W / cols)); x < Math.min(W - R - 2, (c + 1) * W / cols); x += 3) {
      let xx = 0, yy = 0, xy = 0
      for (let j = -4; j <= 4; j += 2) for (let i = -4; i <= 4; i += 2) { const k = (y + j) * W + x + i, a = g[k + 1] - g[k - 1], b = g[k + W] - g[k - W]; xx += a * a; yy += b * b; xy += a * b }
      const s = (xx + yy - Math.sqrt((xx - yy) ** 2 + 4 * xy * xy)) / 2; if (!best || s > best.s) best = { x, y, s }
    }
    if (best && best.s > 250) out.push(best)
  }
  return out
}
// Where a small place of one picture is in another, near a guess. Null when nothing there is like it.
function find(a, b, W, H, x, y, gx, gy, reach) {
  const off = (u, v) => { if (u < R || v < R || u >= W - R || v >= H - R) return Infinity; let s = 0, m = 0; for (let j = -R; j <= R; j += 2) for (let i = -R; i <= R; i += 2) m += b[(v + j) * W + u + i] - a[(y + j) * W + x + i]; m /= 64; for (let j = -R; j <= R; j += 2) for (let i = -R; i <= R; i += 2) s += Math.abs(b[(v + j) * W + u + i] - a[(y + j) * W + x + i] - m); return s / 64 }
  if (x < R || y < R || x >= W - R || y >= H - R) return null
  let best = Infinity, u = 0, v = 0; const cx = Math.round(gx), cy = Math.round(gy)
  for (let j = -reach; j <= reach; j++) for (let i = -reach; i <= reach; i++) { const s = off(cx + i, cy + j); if (s < best) { best = s; u = cx + i; v = cy + j } }
  if (best > 9) return null
  const part = (l, r) => Number.isFinite(l + r) && l + r > 2 * best ? (l - r) / (2 * (l + r - 2 * best)) : 0
  return [u + part(off(u - 1, v), off(u + 1, v)), v + part(off(u, v - 1), off(u, v + 1))]
}
// Turn, size and shift that take the places in the first picture to where they are now: x' = a x - b y + c, y' = b x + a y + d.
function fit(pairs) {
  let use = pairs, m = null
  for (let k = 0; k < 6; k++) {
    if (use.length < 6) return null
    const n = use.length, mean = i => use.reduce((s, p) => s + p[i], 0) / n, [px, py, qx, qy] = [0, 1, 2, 3].map(mean); let c = 0, s = 0, d = 0
    for (const p of use) { const x = p[0] - px, y = p[1] - py, u = p[2] - qx, v = p[3] - qy; c += x * u + y * v; s += x * v - y * u; d += x * x + y * y }
    const a = c / d, b = s / d; m = [a, b, qx - a * px + b * py, qy - b * px - a * py]
    const err = pairs.map(p => Math.hypot(m[0] * p[0] - m[1] * p[1] + m[2] - p[2], m[1] * p[0] + m[0] * p[1] + m[3] - p[3])), limit = Math.max(.6, 2.2 * middle(err)); use = pairs.filter((_, i) => err[i] < limit)
  }
  return use.length >= .4 * pairs.length ? m : null
}

export function steadier(first, W, H) {
  const g0 = grey(first, W, H), h0 = half(g0, W, H), q0 = half(h0, W >> 1, H >> 1), places = corners(g0, W, H); let last = [1, 0, 0, 0]
  const to = (m, x, y) => [m[0] * x - m[1] * y + m[2], m[1] * x + m[0] * y + m[3]]
  return {
    places: places.length,
    // The move of this picture against the first. Give the pictures in order: each starts from the one before.
    move(f, wide = false) {
      if (places.length < 10) return null
      const g = grey(f, W, H), h = half(g, W, H), q = half(h, W >> 1, H >> 1), pairs = []
      for (const { x, y } of places) {
        const [gx, gy] = to(last, x, y), a = find(q0, q, W >> 2, H >> 2, x >> 2, y >> 2, gx / 4, gy / 4, wide ? 12 : 4) ?? [gx / 4, gy / 4], b = find(h0, h, W >> 1, H >> 1, x >> 1, y >> 1, 2 * a[0], 2 * a[1], 3); if (!b) continue
        const c = find(g0, g, W, H, x, y, 2 * b[0], 2 * b[1], 2); if (c) pairs.push([x, y, ...c])
      }
      const m = fit(pairs); if (m) last = m; return m
    },
    // The picture as the first one would have seen it. What lies outside is taken from the first.
    hold(f, m) {
      const o = new Uint8ClampedArray(W * H * 4)
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const u = m[0] * x - m[1] * y + m[2], v = m[1] * x + m[0] * y + m[3], i = Math.floor(u), j = Math.floor(v), k = 4 * (y * W + x)
        if (i < 0 || j < 0 || i >= W - 1 || j >= H - 1) { o[k] = first[k]; o[k + 1] = first[k + 1]; o[k + 2] = first[k + 2]; o[k + 3] = 255; continue }
        const s = u - i, t = v - j, e = 4 * (j * W + i), A = (1 - s) * (1 - t), B = s * (1 - t), C = (1 - s) * t, D = s * t
        for (let c = 0; c < 3; c++) o[k + c] = A * f[e + c] + B * f[e + 4 + c] + C * f[e + 4 * W + c] + D * f[e + 4 * W + 4 + c]
        o[k + 3] = 255
      }
      return o
    },
    // How different this picture is from the first one, as it is and when held. The middle value, so that the thing that
    // moves does not count.
    helps(f, m) {
      const a = [], b = []
      for (let y = 6; y < H - 6; y += 5) for (let x = 6; x < W - 6; x += 5) {
        const k = 4 * (y * W + x), [u, v] = to(m, x, y), i = Math.floor(u), j = Math.floor(v); if (i < 0 || j < 0 || i >= W - 1 || j >= H - 1) continue
        const s = u - i, t = v - j, e = 4 * (j * W + i) + 1, held = (1 - s) * (1 - t) * f[e] + s * (1 - t) * f[e + 4] + (1 - s) * t * f[e + 4 * W] + s * t * f[e + 4 * W + 4]
        a.push(Math.abs(f[k + 1] - first[k + 1])); b.push(Math.abs(held - first[k + 1]))
      }
      const high = v => { v.sort((p, q) => p - q); let s = 0; const from = v.length >> 1, till = Math.floor(.9 * v.length); for (let i = from; i < till; i++) s += v[i]; return s / Math.max(1, till - from) }
      return high(b) < .75 * high(a)
    },
    back: to,
  }
}
