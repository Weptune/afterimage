import { pick } from './track.js'

// Follow one or more things that were pointed at, by what they look like. Unlike the way in track.js this needs no empty
// scene, so it also works for things that lie still at first, stay in one place, or touch each other.
// seeds: [{ i, x, y, r? }]. Two solid things are never in the same place, which keeps them apart when they meet.

const middle = a => [...a].sort((p, q) => p - q)[a.length >> 1]
// What it looks like: colours at up to 420 places in a disc a little wider than the thing.
function learnLook(f, W, H, s) {
  // Around the thing (`own` is how far it reaches) the background changes as it moves, so that counts for less.
  const R = 1.12 * s.r, q = s.flat ?? 1, step = Math.max(1, Math.sqrt(Math.PI * R * R * q / 420)), spots = []
  for (let y = -R * q; y <= R * q; y += step) for (let x = -R; x <= R; x += step) if (x * x + y * y / (q * q) <= R * R) {
    const px = Math.round(s.x + x), py = Math.round(s.y + y); if (px < 0 || py < 0 || px >= W || py >= H) continue
    const k = 4 * (py * W + px); spots.push([px - Math.round(s.x), py - Math.round(s.y), f[k], f[k + 1], f[k + 2], x * x + y * y / (q * q) > .94 * s.own * s.own ? 45 : 160])
  }
  return { spots, dx: s.x - Math.round(s.x), dy: s.y - Math.round(s.y) }
}
function differs(f, W, H, look, x, y) {
  let sum = 0, n = 0
  for (const [dx, dy, r, g, b, most] of look.spots) {
    const px = x + dx, py = y + dy; if (px < 0 || py < 0 || px >= W || py >= H) { sum += 60; n++; continue }
    const k = 4 * (py * W + px); sum += Math.min(most, Math.abs(f[k] - r) + Math.abs(f[k + 1] - g) + Math.abs(f[k + 2] - b)); n++
  }
  return sum / n
}
// Between whole pixels the lowest point is where a parabola through three neighbours has its bottom.
const between = (a, b, c) => { const d = a - 2 * b + c; return d > 1e-6 ? Math.max(-.6, Math.min(.6, .5 * (a - c) / d)) : 0 }

// The round thing under a click: the circle around it with the strongest edge all the way round.
const SPOKES = Array.from({ length: 32 }, (_, k) => [Math.cos(k * Math.PI / 16), Math.sin(k * Math.PI / 16)])
export function snap(f, W, H, x, y, most = W / 9) {
  const at = (px, py) => { const a = Math.round(px), b = Math.round(py); return a < 0 || b < 0 || a >= W || b >= H ? -1 : 4 * (b * W + a) }
  // Outside has to differ from inside in the same way everywhere, as light and dark spots on a shiny ball do not.
  const D = new Float32Array(96), edge = (cx, cy, r, flat = 1) => {
    const g = Math.max(1.4, .09 * r); let n = 0, mr = 0, mg = 0, mb = 0
    for (const [c, q] of SPOKES) { const a = at(cx + (r + g) * c, cy + (r * flat + g) * q), b = at(cx + (r - g) * c, cy + (r * flat - g) * q); if (a < 0 || b < 0) continue; mr += D[n] = f[a] - f[b]; mg += D[n + 1] = f[a + 1] - f[b + 1]; mb += D[n + 2] = f[a + 2] - f[b + 2]; n += 3 }
    const m = Math.hypot(mr, mg, mb) || 1; let s = 0, weak = 32 - n / 3
    for (let k = 0; k < n; k += 3) { const d = (D[k] * mr + D[k + 1] * mg + D[k + 2] * mb) / m; s += Math.max(-60, Math.min(170, d)); if (d < 16) weak++ }
    return s / 32 - 1.2 * weak
  }
  let best = { s: -Infinity }
  for (let r = 4; r <= most; r *= 1.09) { const reach = .8 * r, step = Math.max(1, .13 * r); for (let dy = -reach; dy <= reach; dy += step) for (let dx = -reach; dx <= reach; dx += step) { if (dx * dx + dy * dy > reach * reach) continue; const s = edge(x + dx, y + dy, r) - 10 * Math.hypot(dx, dy) / r; if (s > best.s) best = { s, x: x + dx, y: y + dy, r, flat: 1 } } }
  const round = best
  // Films are often squeezed, and then a round thing is taller than wide. Clear edges show by how much.
  for (const flat of [.7, .78, .86, 1.12, 1.24, 1.38, 1.5]) for (let q = .72; q < 1.35; q *= 1.07) for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) { const u = .12 * round.r, s = edge(round.x + i * u, round.y + j * u, round.r * q, flat) - 5 * Math.abs(Math.log(flat)); if (s > best.s) best = { s, x: round.x + i * u, y: round.y + j * u, r: round.r * q, flat } }
  for (const k of [1, .5, .25]) { const c = best, u = Math.max(.35, .1 * c.r * k), w = c.flat === 1 ? [0] : [-1, 0, 1]; for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) for (let q = -2; q <= 2; q++) for (const z of w) { const flat = c.flat + .05 * k * z, s = edge(c.x + i * u, c.y + j * u, c.r + q * u * .7, flat) - 5 * Math.abs(Math.log(flat)); if (s > best.s) best = { s, x: c.x + i * u, y: c.y + j * u, r: c.r + q * u * .7, flat } } }
  return best.s > 15 ? best : null
}

// How much a path shakes: what is left after a smooth curve through each point's neighbours, in all but the worst tenth.
export function shakes(points) {
  const e = []; for (let i = 2; i < points.length - 2; i++) { const q = points.slice(i - 2, i + 3); if (q.every(Boolean)) e.push(Math.hypot(...['x', 'y'].map(k => q[0][k] - 4 * q[1][k] + 6 * q[2][k] - 4 * q[3][k] + q[4][k])) / 8.37) }
  return e.length ? e.sort((a, b) => a - b)[Math.floor(.9 * e.length)] : 0
}
export async function chase(frame, count, W, H, seeds, options = {}) {
  let best = await once(frame, count, W, H, seeds, options)
  // A path that shakes means that it slides along itself, as stripes do. Then look at more of it, ends included.
  const pace = p => { const v = []; for (let i = 1; i < p.length; i++) if (p[i] && p[i - 1]) v.push(Math.hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y)); return v.length ? v.sort((a, b) => a - b)[Math.floor(.9 * v.length)] : 0 }
  // Fast things shake more, because of the blur and of pictures that are missing.
  // `match` is how well it fits, as a share of how other places nearby fit.
  const rough = g => Math.max(...g.map(t => shakes(t.points) / Math.max(1, .05 * t.size, .22 * pace(t.points)))) + .02 * (count - Math.min(...g.map(t => t.points.filter(Boolean).length))), match = g => Math.max(...g.map(t => middle(t.off.filter(v => v !== null).concat(0))))
  const bad = g => rough(g) + 3 * Math.max(0, match(g) - .5)
  if (bad(best) > .9) for (const more of [1.45, 1.9]) { const next = await once(frame, count, W, H, seeds, { ...options, more }); if (bad(next) < .8 * bad(best)) best = next }
  return best
}
async function once(frame, count, W, H, seeds, { empty = null, tell = () => {}, more = 1 } = {}) {
  const things = []
  for (const s of seeds) {
    const f = await frame(s.i); let { x, y, r, flat } = s
    if (!r) { const p = snap(f, W, H, x, y) ?? pick(f, empty, W, H, x, y); if (p && p.r > 3 && Math.hypot(p.x - x, p.y - y) < 1.2 * p.r) ({ x, y, r, flat = 1 } = p); else r = W / 36 }
    // Stripes look the same a little further along. Take in more of it until every small shift can be seen.
    let look = null
    for (const wide of [1, 1.2, 1.45]) { look = learnLook(f, W, H, { x, y, r: more * wide * r, own: more > 1 ? 9 * r : r, flat }); const X = Math.round(x), Y = Math.round(y), far = Math.max(2, .2 * r); if (Math.min(...SPOKES.filter((_, k) => k % 4 === 0).map(([c, q]) => differs(f, W, H, look, X + Math.round(far * c), Y + Math.round(far * q)))) > 16) break }
    things.push({ i: s.i, x, y, r, flat, look, out: new Array(count).fill(null), off: new Array(count).fill(null) })
  }
  const only = things.length === 1
  // Everything starts where it was pointed at. With more than one, first bring them all to the same picture.
  const go = async (list, from, way, stop) => {
    for (let i = from; i >= 0 && i < count && i !== stop; i += way) {
      const f = await frame(i); tell(i)
      const found = list.map(t => {
        const q = t.now, late = q.lost + 1, gx = q.x + q.v[0] * late, gy = q.y + q.v[1] * late, R = Math.min(90, Math.ceil(5 + .35 * t.r + .9 * Math.hypot(...q.v) + 5 * q.lost)), tries = []
        const cx = Math.round(gx - t.look.dx), cy = Math.round(gy - t.look.dy)
        for (let y = -R; y <= R; y += 2) for (let x = -R; x <= R; x += 2) if (x * x + y * y <= R * R) tries.push([cx + x, cy + y, differs(f, W, H, t.look, cx + x, cy + y) + 9 * Math.hypot(x, y) / R])
        tries.sort((a, b) => a[2] - b[2])
        // What a place that is not the thing looks like. If the best one is hardly better, the thing is not there.
        t.other = tries.length > 20 ? tries[Math.floor(.7 * tries.length)][2] : Infinity
        // Lost for a few pictures: look everywhere, coarsely, for something that is clearly it.
        if (q.lost > 2 && q.lost % 3 === 0) { const all = [], hop = Math.max(2, Math.round(t.r / 3)); for (let y = 0; y < H; y += hop) for (let x = 0; x < W; x += hop) all.push([x, y, differs(f, W, H, t.look, x, y)]); all.sort((a, b) => a[2] - b[2]); if (all[0][2] < .62 * all[all.length >> 1][2]) { t.far = true; return { t, tries: all.slice(0, 60) } } }
        t.far = false; return { t, tries: tries.slice(0, 60) }
      })
      // Two solid things: the best pair of places that do not overlap.
      let chosen = found.map(o => o.tries[0])
      if (found.length === 2) {
        const [a, b] = found, need = .9 * (a.t.r + b.t.r); let best = Infinity
        for (const p of a.tries) for (const q of b.tries) { const s = p[2] + q[2]; if (s < best && Math.hypot(p[0] - q[0], p[1] - q[1]) >= need) { best = s; chosen = [p, q] } }
      }
      found.forEach(({ t }, k) => {
        let [x, y] = chosen[k]; const at = (x, y) => differs(f, W, H, t.look, x, y); let low = at(x, y)
        for (let more = true, n = 0; more && n < 6; n++) { more = false; for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]]) { const v = at(x + a, y + b); if (v < low - 1e-9) { low = v; x += a; y += b; more = true; break } } }
        const sure = [...t.fits].sort((a, b) => a - b)[Math.floor(.3 * t.fits.length)] ?? 0, limit = Math.max(.62, Math.min(.8, 1.5 * sure)), usual = t.costs.length > 5 ? middle(t.costs.slice(-40)) : 25, q = t.now
        if (low > Math.max(48, 2.6 * usual) || !t.far && low / t.other > limit) { q.lost++; if (q.lost > 3) q.v = q.v.map(v => .7 * v); return }
        const p = { x: x + between(at(x - 1, y), low, at(x + 1, y)) + t.look.dx, y: y + between(at(x, y - 1), low, at(x, y + 1)) + t.look.dy }, now = [(p.x - q.x) / (q.lost + 1), (p.y - q.y) / (q.lost + 1)]
        t.costs.push(low); t.fits.push(low / Math.min(400, t.other)); q.v = t.far ? [0, 0] : [0, 1].map(j => .75 * now[j] + .25 * q.v[j]); q.x = p.x; q.y = p.y; q.lost = 0; t.out[i] = { ...p, r: t.r }; t.off[i] = low / Math.min(400, t.other)
      })
    }
  }
  const fresh = t => { t.costs = []; t.fits = []; t.now = { x: t.x, y: t.y, v: [0, 0], lost: 0 } }
  const common = things[0].i
  for (const t of things) { fresh(t); if (t.i !== common) { await go([t], t.i, Math.sign(common - t.i), common); t.x = t.now.x; t.y = t.now.y; t.out.fill(null) } }
  for (const way of [1, -1]) { things.forEach(fresh); await go(things, common, way, null) }
  return things.map(t => ({ points: t.out, size: t.r, flat: t.flat ?? 1, off: t.off, only }))
}
