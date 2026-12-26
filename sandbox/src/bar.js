import { pick } from './track.js'

// Follow a bar of one colour that turns as it moves, such as the last arm of a machine: where its middle is, which way it
// lies, and how much of it can be seen. frame(i) gives RGBA pixels, or a promise of them. `empty` is the scene without it.
const middle = a => [...a].sort((p, q) => p - q)[a.length >> 1]
export async function followBar(frame, count, W, H, seed, { empty = null, tell = () => {} } = {}) {
  const first = await frame(seed.i), spot = pick(first, null, W, H, seed.x, seed.y); if (!spot) throw Error('Click the middle of the arm, in a picture where its colour stands out.')
  // Its colour, without the edge, where the background shines through.
  const own = new Set(spot.pixels.map(([x, y]) => y * W + x)), deep = [...own].filter(k => own.has(k - 1) && own.has(k + 1) && own.has(k - W) && own.has(k + W)), use = deep.length > 12 ? deep : [...own], c = [0, 1, 2].map(j => middle(use.map(k => first[4 * k + j]))), shine = Math.hypot(...c)
  const out = new Array(count).fill(null)
  // How much of a pixel is the bar: a moving edge is a mix of the bar and of what is behind it.
  const share = (f, k) => {
    const r = f[k], g = f[k + 1], b = f[k + 2], light = (r * c[0] + g * c[1] + b * c[2]) / (shine * shine), away = Math.hypot(r - light * c[0], g - light * c[1], b - light * c[2])
    if (light > .55 && light < 1.6 && away < .1 * shine) return 1
    if (!empty) return 0
    const e = [0, 1, 2].map(j => c[j] - empty[k + j]), n = e[0] * e[0] + e[1] * e[1] + e[2] * e[2]; if (n < 1600) return 0
    const m = ((r - empty[k]) * e[0] + (g - empty[k + 1]) * e[1] + (b - empty[k + 2]) * e[2]) / n
    return m > .1 && Math.hypot(r - empty[k] - m * e[0], g - empty[k + 1] - m * e[1], b - empty[k + 2] - m * e[2]) < .12 * shine ? Math.min(1, m) : 0
  }
  const look = (f, near, reach) => {
    const x0 = Math.max(0, Math.floor(near.x - reach)), x1 = Math.min(W, Math.ceil(near.x + reach)), y0 = Math.max(0, Math.floor(near.y - reach)), y1 = Math.min(H, Math.ceil(near.y + reach)), w = x1 - x0, h = y1 - y0; if (w < 3 || h < 3) return null
    const q = new Float32Array(w * h), seen = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) q[y * w + x] = share(f, 4 * ((y + y0) * W + x + x0))
    let best = null
    for (let s = 0; s < w * h; s++) if (!seen[s] && q[s] > .6) {
      const stack = [s]; let m = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0; seen[s] = 1
      while (stack.length) { const k = stack.pop(), x = k % w, y = (k - x) / w, v = q[k]; m += v; sx += v * x; sy += v * y; xx += v * x * x; yy += v * y * y; xy += v * x * y; for (const t of [x + 1 < w ? k + 1 : -1, x ? k - 1 : -1, y + 1 < h ? k + w : -1, y ? k - w : -1]) if (t >= 0 && !seen[t] && q[t] > .25) { seen[t] = 1; stack.push(t) } }
      if (m < .12 * spot.area || m > 1.8 * spot.area) continue
      const x = sx / m, y = sy / m, a = xx / m - x * x, b = yy / m - y * y, d = xy / m - x * y, u = Math.hypot(a - b, 2 * d), p = { x: x + x0, y: y + y0, angle: .5 * Math.atan2(2 * d, a - b), long: Math.sqrt(6 * (a + b + u)), wide: Math.sqrt(Math.max(0, 6 * (a + b - u))), area: m }
      const cost = Math.abs(Math.log(m / spot.area)) + Math.hypot(p.x - near.x, p.y - near.y) / reach; if (!best || cost < best.cost) best = { ...p, cost }
    }
    return best
  }
  const size = Math.sqrt(spot.area); let done = 0
  for (const way of [1, -1]) {
    let last = { x: spot.x, y: spot.y }, v = [0, 0], lost = 0
    for (let i = way > 0 ? seed.i : seed.i - 1; i >= 0 && i < count; i += way) {
      const f = await frame(i), p = look(f, { x: last.x + v[0] * (lost + 1), y: last.y + v[1] * (lost + 1) }, 1.6 * size + 1.2 * Math.hypot(...v) + size * lost); tell(++done / count)
      if (!p) { lost++; continue }
      v = i === seed.i ? v : [(p.x - last.x) / (lost + 1), (p.y - last.y) / (lost + 1)]; lost = 0; last = p; out[i] = p
    }
  }
  // Where something hides part of it, its middle and its direction are not those of the whole bar.
  const all = out.filter(Boolean), top = (k, s) => { const a = all.map(p => p[k]).sort((p, q) => p - q); return a[Math.floor(s * (a.length - 1))] }, area = top('area', .6), long = top('long', .6), wide = top('wide', .5)
  return { points: out.map(p => p && { x: p.x, y: p.y, r: wide / 2, angle: p.angle, long: p.long, wide: p.wide, whole: Math.abs(p.area / area - 1) < .07 && Math.abs(p.long / long - 1) < .05 }), long, wide }
}
