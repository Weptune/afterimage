// A ball that rolls off the end of a table. Where the table ends, seen from the path alone, and how it falls from there.
import { solve } from './fit.js'

const mid = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] }
// Least squares for v = c0 + c1 u + c2 u². Returns the numbers and the usual distance from the curve.
function bow(u, v, deg = 2) {
  const n = deg + 1, A = Array.from({ length: n }, () => new Array(n + 1).fill(0)), o = u[0], w = Math.max(1, u.at(-1) - o)
  u.forEach((x, k) => { const q = Array.from({ length: n }, (_, i) => ((x - o) / w) ** i); for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i][j] += q[i] * q[j]; A[i][n] += q[i] * v[k] } })
  const c = solve(A); if (!c) return null; const at = x => c.reduce((s, a, i) => s + a * ((x - o) / w) ** i, 0)
  return { at, speed: x => c.reduce((s, a, i) => s + (i ? i * a * ((x - o) / w) ** (i - 1) / w : 0), 0), bend: deg > 1 ? 2 * c[2] / w ** 2 : 0, off: mid(v.map((q, k) => Math.abs(q - at(u[k])))) }
}
// `list`: places { i, x, y } in order. Finds the last part in which it falls freely after it rolled, or null. `n` counts the places
// before the fall, `last` is the last one before it hits something.
export function dropOff(list, r) {
  const N = list.length; if (N < 16) return null
  // Down to where it first turns back up, or to the end.
  const start = list[0].y; let low = 0; for (let k = 1; k < N; k++) { if (list[k].y > list[low].y) low = k; else if (list[low].y - list[k].y > Math.max(4, .5 * r) && list[low].y - start > 3 * r) break }
  // A fall is a curve in time that bends the same everywhere. Go back from the end for as long as it stays one.
  // It may lie on the floor, or slow down in a cup, before the end: then try a little earlier. The longest fall counts.
  let best = null
  for (const blur of [0, .05]) if (!best || best.last < low - 3) for (let end = low; end >= low - 40 && end > 10 && !(best && best.last > end + 3); end--) {
    let from = null, fit = null
    for (let k = end - 4; k >= 6; k--) {
      const part = list.slice(k, end + 1), u = part.map(p => p.i), y = bow(u, part.map(p => p.y)), x = bow(u, part.map(p => p.x), 1); if (!y || !x) break
      // What is fast is blurred, and a place or two may be seen badly. But the first ones have to fit as well as the rest: there the table ends.
      const off = part.map(p => Math.hypot(p.y - y.at(p.i), p.x - x.at(p.i))), fast = Math.hypot(part.at(-1).x - part[0].x, part.at(-1).y - part[0].y) / (part.at(-1).i - part[0].i), room = .9 + .06 * r + blur * Math.max(0, fast - 6), usual = [...off].sort((a, b) => a - b)[Math.floor(.85 * (off.length - 1))]; if (usual > room || (off[0] + off[1]) / 2 > room || Math.max(...off) > 4 * room) { if (part.length < 7) from = null; break }
      if (y.bend > 0) { from = k; fit = { y, x } }
    }
    if (from === null || end - from < 4 || list[end].y - list[from].y < 2.5 * r) continue
    // The table may be short, so look back only as far as it is level.
    // It must have been rolling before, about level, at the same speed, and not held in a hand.
    let long = 12, before; do { before = list.slice(Math.max(0, from - long), from - 1); long -= 2 } while (long > 5 && before.length > 5 && Math.abs(bow(before.map(p => p.i), before.map(p => p.y), 1).speed(0)) > .12 * Math.abs(fit.x.speed(0))); if (before.length < 5) continue
    const u = before.map(p => p.i), x = bow(u, before.map(p => p.x), 1), y = bow(u, before.map(p => p.y), 1), i = list[from].i, vx = fit.x.speed(i); if (Math.abs(vx) < .15 * r / 4 || Math.abs(x.speed(i) - vx) > .3 * Math.abs(vx) || Math.abs(y.speed(i)) > .25 * Math.abs(vx)) continue
    // It leaves the table level, so the root of how deep it has fallen grows evenly from the moment when it was over the edge.
    const deep = list.slice(from, end + 1).map(p => ({ i: p.i, d: p.y - y.at(p.i) })).filter(q => q.d > 3); if (deep.length < 4) continue
    let W = 0, T = 0, D = 0, tt = 0, td = 0; for (const { i, d } of deep) { const q = Math.sqrt(2 * d); W += d; T += d * i; D += d * q } T /= W; D /= W; for (const { i, d } of deep) { tt += d * (i - T) ** 2; td += d * (i - T) * (Math.sqrt(2 * d) - D) }
    const root = td / tt, t = T - D / root; if (!(root > 0) || t > deep[0].i || t < i - 25) continue
    const got = { n: list.filter(p => p.i < t - .5).length, last: end, t, x: fit.x.at(t), y: y.at(t), bend: root * root }; if (!best || got.last - got.n > best.last - best.n) best = got
  }
  return best
}

// From the edge on: how far along the table's line and how far below it the middle of the ball is, `t` after it was over the edge with speed
// v. `g` pulls down, `along` a little along the line if the camera or the table leans. A slow ball first turns over the edge while it still touches it.
export function fallFrom(v, g, r, turn, along = 0) {
  let t0 = 0, x = 0, y = 0, vx = v, vy = 0; const path = []
  if (v * v < g * r) {
    let a = 1e-3, w = v / r; const h = Math.min(.05, .002 * Math.sqrt(r / g) * 10)
    for (let k = 0; k < 4000 && g * Math.cos(a) > r * w * w && a < 1.5; k++) { w += h * g * Math.sin(a) / r / (1 + turn); a += h * w; t0 += h; path.push([t0, r * Math.sin(a), r * (1 - Math.cos(a))]) }
    x = r * Math.sin(a); y = r * (1 - Math.cos(a)); vx = r * w * Math.cos(a); vy = r * w * Math.sin(a)
  }
  return {
    at(t) { if (t < t0) { const p = path.find(q => q[0] >= t) ?? [0, 0, 0]; return [p[1], p[2]] } const s = t - t0; return [x + vx * s + along * s * s / 2, y + vy * s + g * s * s / 2] },
    // Along the line, when it is `down` below it.
    deep(down) { if (down <= y) return path.find(q => q[2] >= down)?.[1] ?? x; const s = (-vy + Math.sqrt(vy * vy + 2 * g * (down - y))) / g; return x + vx * s + along * s * s / 2 },
  }
}
