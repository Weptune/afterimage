// A second look at round things, once it is known how large they are and what the empty scene looks like. In each picture,
// find the few discs that stand out most from the empty scene, wherever they are. Then choose one in each picture so that
// they make one motion: something that is only ever pushed or pulled a little, except where it knocks into something.
const disc = (r, flat, rows) => Array.from({ length: rows }, (_, k) => { const a = -1 + 2 * k / rows, b = -1 + 2 * (k + 1) / rows, m = (a + b) / 2, w = r * Math.sqrt(1 - m * m); return [a * r * flat, b * r * flat, w] })
const sumOf = (I, w, x0, y0, x1, y1) => I[y1 * w + x1] - I[y0 * w + x1] - I[y1 * w + x0] + I[y0 * w + x0]

export function candidates(f, empty, W, H, r, flat, most = 7) {
  // How much each pixel stands out, added up so that the sum over any rectangle takes four look-ups.
  const w = W + 1, I = new Float64Array(w * (H + 1))
  for (let y = 0; y < H; y++) { let row = 0; for (let x = 0; x < W; x++) { const i = 4 * (y * W + x), d = Math.abs(f[i] - empty[i]) + Math.abs(f[i + 1] - empty[i + 1]) + Math.abs(f[i + 2] - empty[i + 2]); row += d < 16 ? 0 : Math.min(1, (d - 16) / 70); I[(y + 1) * w + x + 1] = I[y * w + x + 1] + row } }
  const inner = disc(.93 * r, flat, 7), one = disc(1.1 * r, flat, 7), two = disc(1.45 * r, flat, 9), add = (shape, cx, cy) => { let s = 0, n = 0; for (const [a, b, h] of shape) { const x0 = Math.max(0, Math.round(cx - h)), x1 = Math.min(W, Math.round(cx + h)), y0 = Math.max(0, Math.round(cy + a)), y1 = Math.min(H, Math.round(cy + b)); if (x1 > x0 && y1 > y0) { s += sumOf(I, w, x0, y0, x1, y1); n += (x1 - x0) * (y1 - y0) } } return [s, n] }
  const full = Math.PI * (.93 * r) ** 2 * flat, step = Math.max(1, Math.round(r / 7)), cols = Math.floor(W / step), rows = Math.floor(H / step), S = new Float32Array(cols * rows)
  // Most places are empty. One look at the square around the disc says so.
  const wide = Math.ceil(.93 * r + 1), high = Math.ceil(.93 * r * flat + 1), bare = (x, y) => sumOf(I, w, Math.max(0, x - wide), Math.max(0, y - high), Math.min(W, x + wide), Math.min(H, y + high)) < .18 * full - 1e-6
  const score = (x, y) => { if (bare(x, y)) return 0; const [a, n] = add(inner, x, y); if (n < .6 * full || a < .3 * n) return 0; const [b, m] = add(one, x, y), [c, q] = add(two, x, y); return a / n - .8 * (c - b) / Math.max(1, q - m) }
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) S[j * cols + i] = score(i * step, j * step)
  const list = []; for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) { const s = S[j * cols + i]; if (s < .18) continue; let top = true; for (let v = -2; v <= 2 && top; v++) for (let u = -2; u <= 2; u++) { const a = i + u, b = j + v; if (a >= 0 && b >= 0 && a < cols && b < rows && S[b * cols + a] > s) { top = false; break } } if (top) list.push({ x: i * step, y: j * step, s }) }
  return list.sort((a, b) => b.s - a.s).slice(0, most)
}
// The smoothest way through one candidate for each picture, or none. States are pairs, so that it can count changes of speed.
export function smoothest(all, r) {
  const N = all.length, MISS = .55, bad = a => Math.min(1.6, (a / (.16 * r + 2.2)) ** 2 * .25)
  // A path may begin anywhere, skip up to five pictures, and end anywhere.
  const best = all.map(l => l.map(() => new Map())); let end = null
  for (let i = 0; i < N; i++) for (let k = 0; k < all[i].length; k++) {
    const p = all[i][k], here = best[i][k]; here.set('new', { v: p.s, from: null, i, k })
    for (let g = 1; g <= 6 && i - g >= 0; g++) for (let q = 0; q < all[i - g].length; q++) {
      const o = all[i - g][q], vx = (p.x - o.x) / g, vy = (p.y - o.y) / g; if (Math.hypot(vx, vy) > 5 * r + 12) continue; let top = null
      for (const c of best[i - g][q].values()) { const turn = c.from ? bad(Math.hypot(vx - c.vx, vy - c.vy)) : .1 + .02 * Math.hypot(vx, vy) / r, v = c.v + p.s - MISS * (g - 1) - turn; if (!top || v > top.v) top = { v, from: c, vx, vy, i, k } }
      if (top) here.set(g + ':' + q, top)
    }
    // Only the best few are worth keeping.
    if (here.size > 8) { const keep = [...here.entries()].sort((a, b) => b[1].v - a[1].v).slice(0, 8); here.clear(); for (const [a, b] of keep) here.set(a, b) }
    for (const c of here.values()) if (!end || c.v > end.v) end = c
  }
  const out = new Array(N).fill(null); for (let c = end; c; c = c.from) out[c.i] = all[c.i][c.k]; return { path: out, worth: end?.v ?? 0 }
}
