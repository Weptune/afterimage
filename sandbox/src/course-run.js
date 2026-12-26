// A ball on a course: planks, tables, floors and walls seen from the side, in one plane. It rolls, falls, lands, bounces and rolls on.
// Everything is about the middle of the ball, so each surface is a line that lies one radius above the real one, and the ball is a point.
// Between two events the way is a formula, so the moment of each event is exact and nothing depends on a time step.
const dot = (a, b) => a[0] * b[0] + a[1] * b[1], add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]], len = a => Math.hypot(a[0], a[1])

// A surface: from a to b, with the ball on the side of n. `drag` slows a rolling ball, as a part of the pull towards the surface. `e` is how much
// speed is left after a bounce. `next` and `prev` are the surfaces that go on from its ends, if any.
export function surface(a, b, up, more = {}) {
  const l = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / l, (b[1] - a[1]) / l]; let n = [-t[1], t[0]]; if (dot(n, up) < 0) n = [-n[0], -n[1]]
  return { a: [...a], b: [...b], t, n, long: l, drag: 0, e: .4, ...more }
}
// When a flying ball runs into the end of a plank: the first time at which its middle is `r` away from the point `e`, coming nearer. The way it
// flies is bent only by `g`. `off`: it has just left this very end.
function tip(p, v, g, e, r, most, off) {
  const at = T => { const x = p[0] + v[0] * T + g[0] * T * T / 2 - e[0], y = p[1] + v[1] * T + g[1] * T * T / 2 - e[1]; return x * x + y * y - r * r }
  // Only while it is above or below that point. It hardly speeds up sideways, so that is easy to say.
  let lo = 0, hi = most; if (Math.abs(v[0]) > 1e-9) { const a = (e[0] - 1.2 * r - p[0]) / v[0], b = (e[0] + 1.2 * r - p[0]) / v[0]; lo = Math.max(lo, .93 * Math.min(a, b)); hi = Math.min(hi, 1.07 * Math.max(a, b)) } else if (Math.abs(p[0] - e[0]) > 1.2 * r) return null
  if (!(hi > lo)) return null; { const y0 = p[1] + v[1] * lo + g[1] * lo * lo / 2 - e[1], y1 = p[1] + v[1] * hi + g[1] * hi * hi / 2 - e[1], up = g[1] ? -v[1] / g[1] : -1, y2 = up > lo && up < hi ? p[1] + v[1] * up / 2 - e[1] : y0; if (Math.min(y0, y1, y2) > r || Math.max(y0, y1, y2) < -r) return null }
  const n = 14; let before = lo, was = at(lo), free = !off || was > 1e-3 * r * r; if (free && was <= 0) free = false
  for (let i = 1; i <= n; i++) { const T = lo + (hi - lo) * i / n, now = at(T); if (!free) { free = now > 0; before = T; was = now; continue } if (now < 0) { let a = before, b = T; for (let k = 0; k < 30; k++) { const c = (a + b) / 2; if (at(c) < 0) b = c; else a = c } return a } before = T; was = now } return null
}
// The first time after `from` at which a + b t + c t² gets to zero from above.
function down(a, b, c, from) {
  const roots = []; if (Math.abs(c) < 1e-14) { if (Math.abs(b) > 1e-14) roots.push(-a / b) } else { const d = b * b - 4 * a * c; if (d < 0) return null; const q = -.5 * (b + (b < 0 ? -1 : 1) * Math.sqrt(d)); roots.push(q / c); if (q) roots.push(a / q) }
  let best = null; for (const t of roots) if (t >= from && b + 2 * c * t < 0 && (best === null || t < best)) best = t; return best
}
// `world`: { surfaces, g: [x, y] (the pull), r, turn (.4 for a solid ball), loss (at a bend that is not smooth) }. `start`: { p, v, spin } in the
// air or { on, s, v } on a surface. Returns the places at `times` and what happened: { at, events, end }.
export function run(world, start, times, { most = 60, until = Infinity } = {}) {
  const { surfaces: S, g, r, turn = .4 } = world, G = len(g), out = [], events = [], soft = Math.sqrt(2 * G * (world.hop ?? .7))
  let t = 0, k = 0, mode = start.on !== undefined ? 'roll' : 'air', p = start.p, v = start.v, u = start.spin ?? 0, j = start.on, s = start.s, bored = 0, left = null
  const place = (j, s) => add(S[j].a, S[j].t, s), stop = Math.min(until, times.at(-1) ?? 0)
  const give = (till, where) => { while (k < times.length && times[k] <= till + 1e-12) out[k] = where(times[k] - t), k++ }
  for (let n = 0; n < most && t < stop; n++) {
    if (mode === 'air') {
      let hit = null
      S.forEach((q, i) => {
        // Just off this one: it has to rise a little before it can come back.
        const d = [p[0] - q.a[0], p[1] - q.a[1]], h = dot(d, q.n), vn = dot(v, q.n), gn = dot(g, q.n) / 2, T = down(h, vn, gn, i === left ? 1e-7 : h < -.6 ? Infinity : -1e-9); if (T === null || hit && T >= hit.T) return
        const w = [p[0] + v[0] * T + g[0] * T * T / 2, p[1] + v[1] * T + g[1] * T * T / 2], along = dot([w[0] - q.a[0], w[1] - q.a[1]], q.t); if (along < -(q.lo ?? 0) || along > q.long + (q.hi ?? 0)) return; hit = { T: Math.max(0, T), i, w, along }
      })
      S.forEach((q, i) => { if (!q.tip) return; for (const k of [0, 1]) { if (!q.tip[k] || (k ? q.next : q.prev) != null) continue; const c = k ? q.b : q.a, e = [c[0] - r * q.n[0], c[1] - r * q.n[1]], T = tip(p, v, g, e, r, Math.min(hit ? hit.T : Infinity, stop - t), i === left); if (T === null || hit && T >= hit.T) continue; const w = [p[0] + v[0] * T + g[0] * T * T / 2, p[1] + v[1] * T + g[1] * T * T / 2], n = [(w[0] - e[0]) / r, (w[1] - e[1]) / r], sense = Math.sign(q.n[0] * q.t[1] - q.n[1] * q.t[0]) || 1; hit = { T, i, w, along: k ? q.long : 0, own: { ...q, n, t: [-n[1] * sense, n[0] * sense] } } } })
      const T = hit ? hit.T : Infinity, P = p, V = v; give(t + Math.min(T, stop - t), q => [P[0] + V[0] * q + g[0] * q * q / 2, P[1] + V[1] * q + g[1] * q * q / 2])
      if (!hit || t + T >= stop) { v = add(v, g, stop - t); p = place && add(add(P, V, stop - t), g, (stop - t) ** 2 / 2); t = stop; break }
      t += T; const q = hit.own ?? S[hit.i], w = add(v, g, T), vn = dot(w, q.n), vt = dot(w, q.t), sense = Math.sign(q.n[0] * q.t[1] - q.n[1] * q.t[0]) || 1, spun = u * sense
      // The surface grips the ball: afterwards it turns as fast as it moves along.
      const slip = vt - spun, most = (q.grip ?? world.grip ?? .6) * (1 + q.e) * Math.abs(vn), need = (world.bite ?? 1) * slip * turn / (1 + turn), J = Math.abs(need) <= most ? need : Math.sign(slip) * most, after = vt - J, spin0 = spun + J / turn, up = -q.e * vn
      // What holds a rolling ball back also does so in the moment of the knock, when it is pressed on hard.
      const held = Math.min(Math.abs(after), q.drag * (1 + q.e) * Math.abs(vn) / (1 + turn)) * Math.sign(after), along = after - held, spin = spin0 - held
      events.push({ kind: 'hit', ...hit.own ? { tip: true } : {}, t, on: hit.i, s: hit.along, p: hit.w, vn, vt, up }); p = hit.w; left = hit.i; bored = t - (events.at(-2)?.t ?? -1) < 1e-6 ? bored + 1 : 0
      if (hit.own) { const go = Math.max(up, .02 * Math.sqrt(G * r)); v = [along * q.t[0] + go * q.n[0], along * q.t[1] + go * q.n[1]]; u = spin * sense } else if (up < soft || bored > 6) { mode = 'roll'; j = hit.i; s = Math.max(0, Math.min(q.long, hit.along)); v = along; u = along } else { v = [along * q.t[0] + up * q.n[0], along * q.t[1] + up * q.n[1]]; u = spin * sense }
      continue
    }
    // Rolling on surface j at s with speed v along it.
    const q = S[j], pull = dot(g, q.t) / (1 + turn), press = -dot(g, q.n) / (1 + turn); if (press <= 0) { mode = 'air'; p = place(j, s); v = [v * q.t[0], v * q.t[1]]; left = j; continue }
    const way = v > 1e-9 ? 1 : v < -1e-9 ? -1 : Math.sign(pull) || 1, rub = q.drag * press; if (Math.abs(v) <= 1e-9 && Math.abs(pull) <= rub) { const w = place(j, s); give(stop, () => w); events.push({ kind: 'rest', t, on: j, s, p: w }); return { at: out, events, end: { still: true, p: w, on: j, s, t } } }
    const a = pull - way * rub, D = (way > 0 ? q.long : 0) - s, root = v * v + 2 * a * D; let T = Infinity, over = false
    if (v * a < 0) T = -v / a
    if (root >= 0) { const e = Math.abs(D) < 1e-9 ? 0 : 2 * D / (v + way * Math.sqrt(root)); if (e >= 0 && e <= T + 1e-12) { T = e; over = true } }
    const s0 = s, v0 = v; give(t + Math.min(T, stop - t), x => place(j, s0 + v0 * x + a * x * x / 2)); if (t + T >= stop) { const x = stop - t; s = s0 + v0 * x + a * x * x / 2; v = v0 + a * x; t = stop; p = place(j, s); break }
    t += T; s = s0 + v0 * T + a * T * T / 2; v = over ? v0 + a * T : 0; if (!over) continue
    // At an end. Either another surface goes on from here, or the ball leaves.
    const on = way > 0 ? q.next : q.prev, here = place(j, way > 0 ? q.long : 0)
    if (on !== undefined && on !== null) {
      const o = S[on], near = Math.hypot(o.a[0] - here[0], o.a[1] - here[1]) <= Math.hypot(o.b[0] - here[0], o.b[1] - here[1]), dir = near ? o.t : [-o.t[0], -o.t[1]], was = [way * q.t[0], way * q.t[1]], c = dot(was, dir), rises = dot(dir, q.n) > 0, bend = Math.acos(Math.max(-1, Math.min(1, c)))
      // Where it bends away downwards a fast ball flies on.
      if (rises || bend < .02 || v * v < G * r * Math.cos(bend) * 1.0) { const loss = rises && bend > .02 ? 1 - (world.loss ?? 1) * (1 - (c + turn) / (1 + turn)) : 1; v = Math.abs(v) * Math.max(0, loss) * (near ? 1 : -1); j = on; s = near ? 0 : o.long; continue }
    }
    events.push({ kind: 'edge', t, on: j, v: Math.abs(v), p: here }); mode = 'air'; left = j; p = here; const speed = Math.abs(v), flat = [way * q.t[0], way * q.t[1]], sense = Math.sign(q.n[0] * q.t[1] - q.n[1] * q.t[0]) || 1; u = v * sense
    // A slow ball first turns over the edge while it still touches it.
    const fall = -dot(g, q.n), slope = dot(g, flat)
    if (speed * speed < fall * r) {
      // x: how far it has turned over the edge, w: how fast, c: how fast it spins. The further over, the less it is pressed on, until it slips and then lets go.
      let x = 1e-3, w = Math.max(1e-4, speed / r), c = w, T = 0; const h = .02 * Math.sqrt(r / G), P0 = here, way2 = [[0, 0]], grip = q.grip ?? world.grip ?? .6
      for (let m = 0; m < 4000 && x < 1.5; m++) { const N = fall * Math.cos(x) - slope * Math.sin(x) - r * w * w; if (N <= 0) break; const along = fall * Math.sin(x) + slope * Math.cos(x), hold = along * turn / (1 + turn), f = c >= w - 1e-6 * w && Math.abs(hold) <= grip * N ? hold : grip * N; w += h * (along - f) / r; c = f === hold ? w : Math.min(w, c + h * f / turn / r); if (w <= 0) break; x += h * w; T += h; way2.push([T, x]) }
      const angle = y => { let i = way2.findIndex(m => m[0] >= y); if (i < 0) return x; if (!i) return 0; const [a, p] = way2[i - 1], [b, q] = way2[i]; return p + (q - p) * (y - a) / (b - a) }, spot = x => add(add(P0, flat, r * Math.sin(x)), q.n, -r * (1 - Math.cos(x))); give(t + Math.min(T, stop - t), y => spot(angle(y))); t += T; p = spot(x); v = add([r * w * Math.cos(x) * flat[0], r * w * Math.cos(x) * flat[1]], q.n, -r * w * Math.sin(x)); u = r * c * Math.sign(u || 1)
    } else v = [speed * flat[0], speed * flat[1]]
  }
  if (mode === 'roll') p = place(j, s); while (k < times.length) out[k++] = p
  return { at: out, events, end: { still: false, p, v, on: mode === 'roll' ? j : null, s, t } }
}
