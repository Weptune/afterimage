// The phone was put back almost in the same place. How has the picture moved since? Compares the two pictures as a whole, from
// coarse to fine, and leaves out what differs, such as the ball and a hand. The answer is a turn, a size and a shift that take
// places of the first picture to where they are now: x' = a x - b y + c, y' = b x + a y + d.
import { solve } from './fit.js'
import { steadier } from './steady.js'

const grey = (f, n) => { const g = new Float32Array(n); for (let i = 0; i < n; i++) g[i] = .3 * f[4 * i] + .59 * f[4 * i + 1] + .11 * f[4 * i + 2]; return g }
const half = ({ g, w, h }) => { const W = w >> 1, H = h >> 1, o = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const k = 2 * y * w + 2 * x; o[y * W + x] = (g[k] + g[k + 1] + g[k + w] + g[k + w + 1]) / 4 } return { g: o, w: W, h: H } }
const middle = a => { const s = Float32Array.from(a).sort(); return s[s.length >> 1] ?? Infinity }

// One size of the pictures. Steps towards the move that makes them the same, then says how much still differs. The light may have changed.
function closer(A, B, m, steps) {
  const { g: a, w, h } = A, { g: b } = B, every = Math.max(1, Math.round(Math.sqrt(w * h / 14000))); let off = Infinity, used = 0
  for (let n = 0; n <= steps; n++) {
    const rows = [], diff = []
    for (let y = 2; y < h - 2; y += every) for (let x = 2; x < w - 2; x += every) {
      const k = y * w + x, u = m[0] * x - m[1] * y + m[2], v = m[1] * x + m[0] * y + m[3], i = Math.floor(u), j = Math.floor(v); if (i < 1 || j < 1 || i >= w - 2 || j >= h - 2) continue
      const s = u - i, t = v - j, q = j * w + i, at = q => (1 - s) * (1 - t) * b[q] + s * (1 - t) * b[q + 1] + (1 - s) * t * b[q + w] + s * t * b[q + w + 1], gx = (at(q + 1) - at(q - 1)) / 2, gy = (at(q + w) - at(q - w)) / 2; rows.push([x, y, gx, gy]); diff.push(at(q) - a[k])
    }
    if (diff.length < 500) return { m, off: Infinity, used: 0 }
    const light = middle(diff), usual = Math.max(.6, 1.48 * middle(diff.map(d => Math.abs(d - light)))), limit = 4 * usual; off = usual; used = diff.length
    if (n === steps) break
    const M = Array.from({ length: 5 }, () => new Array(5).fill(0)), z = new Array(5).fill(0)
    rows.forEach(([x, y, gx, gy], k) => { const d = diff[k] - light; if (Math.abs(d) > limit) return; const wt = (1 - (d / limit) ** 2) ** 2, J = [(gx * x + gy * y) / w, (gy * x - gx * y) / w, gx, gy, 1]; for (let i = 0; i < 5; i++) { z[i] -= wt * J[i] * d; for (let j = i; j < 5; j++) M[i][j] += wt * J[i] * J[j] } })
    for (let i = 0; i < 5; i++) { for (let j = 0; j < i; j++) M[i][j] = M[j][i]; M[i][i] += 1e-6 * M[i][i] + 1e-6 }
    const s = solve(M.map((r, i) => [...r, z[i]])); if (!s || !s.every(Number.isFinite)) break; m = [m[0] + s[0] / w, m[1] + s[1] / w, m[2] + s[2], m[3] + s[3]]; if (Math.max(Math.abs(s[0]), Math.abs(s[1]), Math.abs(s[2]), Math.abs(s[3])) < .003) steps = n + 1
  }
  return { m, off, used }
}
// Null when the two pictures have too little in common.
export function lineUp(was, now, W, H) {
  const sizes = [[{ g: grey(was, W * H), w: W, h: H }], [{ g: grey(now, W * H), w: W, h: H }]]; for (const s of sizes) while (s.length < 5 && s.at(-1).w > 40) s.push(half(s.at(-1)))
  const [A, B] = sizes, guess = steadier(was, W, H).move(now, true), starts = [[1, 0, 0, 0], ...guess ? [guess] : []], level = (m, k) => [m[0], m[1], m[2] / 2 ** k, m[3] / 2 ** k]
  for (const [c, d] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) starts.push([1, 0, .05 * W * c, .05 * W * d])
  // Which start is right shows in the smallest pictures.
  const top = A.length - 1, down = (m, k, till, steps) => { let r = { m }; for (; k >= till; k--) { r = closer(A[k], B[k], r.m, steps); if (k > till) r.m = [r.m[0], r.m[1], 2 * r.m[2], 2 * r.m[3]] } return r }
  const best = starts.map(m => down(level(m, top), top, top - 1, 25)).reduce((p, q) => q.off < p.off ? q : p), last = top - 1, { m, off, used } = down([best.m[0], best.m[1], 2 * best.m[2], 2 * best.m[3]], last - 1, 0, 12), grown = Math.hypot(m[0], m[1])
  // Do they fit, compared with how much is in the picture?
  const usual = middle(A[0].g), spread = middle(A[0].g.map(v => Math.abs(v - usual))); if (!(grown > .7 && grown < 1.4) || Math.abs(m[1]) > .3 || off > Math.max(8, .5 * spread) || !used) return null
  const k = grown * grown
  return { m, grown, off, back: p => p && { ...p, x: (m[0] * (p.x - m[2]) + m[1] * (p.y - m[3])) / k, y: (m[0] * (p.y - m[3]) - m[1] * (p.x - m[2])) / k, r: p.r / grown }, to: ([x, y]) => [m[0] * x - m[1] * y + m[2], m[1] * x + m[0] * y + m[3]] }
}
