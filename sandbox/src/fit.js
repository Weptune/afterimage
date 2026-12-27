// Small helpers for explaining numbers that were measured: a line through rows, and the search for the numbers that
// explain them best (damped least squares, in which a few bad measurements count for little).
export function solve(A) {
  const n = A.length, M = A.map(r => [...r])
  for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; if (Math.abs(M[p][i]) < 1e-13) return null; [M[i], M[p]] = [M[p], M[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j] } }
  return M.map((r, i) => r[n] / r[i])
}
export const random = s => () => (s = s * 16807 % 2147483647) / 2147483647
export const bell = next => () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next())

// misses(z) gives one number for each measurement, or null if z makes no sense. prior[j] = [usual value, how far off it can
// easily be], or null. low[j] and high[j] are limits. size[j] is a small step for the slopes.
export function explainBest(z, misses, { prior, low, high, size, sigma = 1, rounds = 40 }) {
  const n = z.length, soft = r => { let s = 0; for (const v of r) s += 4 * Math.log1p((v / sigma) ** 2 / 4); return s }, off = z => z.map((v, j) => prior[j] ? (v - prior[j][0]) / prior[j][1] : 0), hold = z => z.map((v, j) => Math.max(low?.[j] ?? -Infinity, Math.min(high?.[j] ?? Infinity, v)))
  const all = z => { const r = misses(z); if (!r || !r.every(Number.isFinite)) return null; const q = off(z); return { r, q, e: soft(r) + q.reduce((s, v) => s + v * v, 0) } }
  z = hold(z); let now = all(z), damp = 1e-2; if (!now) return null
  for (let round = 0; round < rounds; round++) {
    const J = z.map((v, j) => { for (const s of [1, -1]) { const y = [...z]; y[j] += s * size[j]; if (y[j] > (high?.[j] ?? Infinity) || y[j] < (low?.[j] ?? -Infinity)) continue; const r = misses(y); if (r) return r.map((v, i) => (v - now.r[i]) / (s * size[j])) } return now.r.map(() => 0) }), w = now.r.map(v => 1 / (sigma * sigma + v * v / 4))
    const A = J.map((a, i) => J.map((b, j) => { let s = 0; for (let m = 0; m < w.length; m++) s += w[m] * a[m] * b[m]; return s + (i === j && prior[i] ? 1 / prior[i][1] ** 2 : 0) })), g = J.map((a, i) => { let s = 0; for (let m = 0; m < w.length; m++) s += w[m] * a[m] * now.r[m]; return s + (prior[i] ? now.q[i] / prior[i][1] : 0) }); let better = false
    for (let k = 0; k < 8; k++) {
      // A number at its limit that wants to go further stays there.
      const held = z.map((v, j) => v <= (low?.[j] ?? -Infinity) && g[j] > 0 || v >= (high?.[j] ?? Infinity) && g[j] < 0), step = solve(A.map((r, i) => held[i] ? [...r.map((_, j) => i === j ? 1 : 0), 0] : [...r.map((v, j) => held[j] ? 0 : v * (i === j ? 1 + damp : 1)), -g[i]])); if (!step) { damp *= 10; continue }
      const y = hold(z.map((v, j) => v + step[j])), next = all(y); if (next && next.e < now.e) { better = now.e - next.e > 1e-4 * now.e + 1e-9; z = y; now = next; damp = Math.max(1e-7, damp / 6); break } damp *= 5
    }
    if (!better) break
  }
  return { z, e: now.e, off: Math.sqrt(now.r.reduce((s, v) => s + v * v, 0) / Math.max(1, now.r.length)) }
}
