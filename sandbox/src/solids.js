// Splits a triangle mesh into a few convex pieces, so that a table keeps the space under it and a cup stays
// open. A single convex hull would fill both. The pieces are used for collisions only, never for drawing.
import { Vector3 } from 'three'
import { ConvexHull } from 'three/addons/math/ConvexHull.js'

const MAX_PIECES = 16

function hullOf(points) {
  if (points.length < 4) return null
  const hull = new ConvexHull()
  try { hull.setFromPoints(points) } catch { return null }
  const planes = [], corners = new Set()
  for (const f of hull.faces) {
    planes.push([f.normal.x, f.normal.y, f.normal.z, f.constant])
    let e = f.edge
    do { corners.add(e.head().point); e = e.next } while (e !== f.edge)
  }
  const faces = hull.faces.map(f => [f.edge.head().point, f.edge.next.head().point, f.edge.next.next.head().point])
  return planes.length >= 4 ? { planes, faces, corners: [...corners] } : null
}

// Cut a triangle by the plane x[axis] = at and keep one side.
function clip(poly, axis, at, side) {
  const out = []
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length], da = (a[axis] - at) * side, db = (b[axis] - at) * side
    if (da >= 0) out.push(a)
    if ((da > 0 && db < 0) || (da < 0 && db > 0)) { const t = da / (da - db); out.push(a.map((v, k) => v + t * (b[k] - v))) }
  }
  return out
}

// Which cells of a grid hold surface, and which can be reached from outside without crossing it.
function voxels(polys, lo, size, n) {
  const h = Math.max(...size) / n, dim = size.map(s => Math.max(1, Math.ceil(s / h - 1e-6))), at = (x, y, z) => x + dim[0] * (y + dim[1] * z)
  const cell = new Uint8Array(dim[0] * dim[1] * dim[2]) // 0 unknown, 1 surface, 2 outside
  const put = p => cell[at(...p.map((v, k) => Math.min(dim[k] - 1, Math.max(0, Math.floor((v - lo[k]) / h)))))] = 1
  for (const poly of polys) for (let k = 1; k + 1 < poly.length; k++) {
    const [a, b, c] = [poly[0], poly[k], poly[k + 1]], far = Math.max(...[[a, b], [b, c], [c, a]].map(([p, q]) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])))
    const m = Math.min(400, Math.max(1, Math.ceil(far / h * 2)))
    for (let i = 0; i <= m; i++) for (let j = 0; i + j <= m; j++) put([0, 1, 2].map(q => (a[q] * i + b[q] * j + c[q] * (m - i - j)) / m))
  }
  // Air comes in from the sides and the top. Scans and game models often have no bottom, because nobody sees
  // it, and are still solid things standing on a floor.
  const stack = []
  const visit = (x, y, z) => { if (x < 0 || y < 0 || z < 0 || x >= dim[0] || y >= dim[1] || z >= dim[2]) return; const i = at(x, y, z); if (!cell[i]) { cell[i] = 2; stack.push([x, y, z]) } }
  for (let x = 0; x < dim[0]; x++) for (let y = 0; y < dim[1]; y++) for (let z = 0; z < dim[2]; z++)
    if (!x || !z || x === dim[0] - 1 || y === dim[1] - 1 || z === dim[2] - 1) visit(x, y, z)
  while (stack.length) { const [x, y, z] = stack.pop(); visit(x + 1, y, z); visit(x - 1, y, z); visit(x, y + 1, z); visit(x, y - 1, z); visit(x, y, z + 1); visit(x, y, z - 1) }
  const open = [], kept = { surface: 0, inside: 0 }
  for (let z = 0; z < dim[2]; z++) for (let y = 0; y < dim[1]; y++) for (let x = 0; x < dim[0]; x++) {
    const v = cell[at(x, y, z)]
    if (v === 2) open.push([lo[0] + (x + .5) * h, lo[1] + (y + .5) * h, lo[2] + (z + .5) * h])
    else kept[v ? 'surface' : 'inside']++
  }
  // Open space that is not next to the surface, looked up by position.
  const clear = p => {
    const c = p.map((v, k) => Math.min(dim[k] - 1, Math.max(0, Math.floor((v - lo[k]) / h))))
    for (let x = c[0] - 1; x <= c[0] + 1; x++) for (let y = c[1] - 1; y <= c[1] + 1; y++) for (let z = c[2] - 1; z <= c[2] + 1; z++)
      if (x >= 0 && y >= 0 && z >= 0 && x < dim[0] && y < dim[1] && z < dim[2] && cell[at(x, y, z)] === 1) return false
    return cell[at(...c)] === 2 ? at(...c) : false
  }
  return { open, h, kept, clear }
}

// How fast a rolling thing slows in an opened scene, as angular damping per second. A push of 1 m/s then rolls
// about 1.3 m, like a tennis ball on carpet. A guess, and editable. Without it a ball rolls for half a minute.
export const ROLL = 2

// A modelled ball is made of flat faces and would settle onto one of them. True when every corner is as far
// from the middle as the rest.
export function isRound({ vertices, size }) {
  const r = Math.max(...size) / 2
  if (vertices.length < 120 || Math.min(...size) < 1.94 * r) return false
  for (let i = 0; i < vertices.length; i += 3) if (Math.abs(Math.hypot(vertices[i], vertices[i + 1], vertices[i + 2]) / r - 1) > .03) return false
  return true
}

// True when every corner is a corner of the box around it. A real box is faster and steadier than a hull.
export function isBox({ vertices, size }) {
  for (let i = 0; i < vertices.length; i++) if (Math.abs(Math.abs(vertices[i]) - size[i % 3] / 2) > .004 * size[i % 3]) return false
  return true
}

// Merge corners that share a small cell. Collision pieces need the outline of a detailed model, not every triangle.
function simplify(vertices, indices, cell) {
  const id = new Map(), of = new Uint32Array(vertices.length / 3), sum = []
  for (let i = 0; i < of.length; i++) {
    const p = [vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]], k = Math.floor(p[0] / cell + 5e5) + (Math.floor(p[1] / cell + 5e5) + Math.floor(p[2] / cell + 5e5) * 2 ** 17) * 2 ** 17
    let c = id.get(k)
    if (c === undefined) { id.set(k, c = sum.length); sum.push([0, 0, 0, 0]) }
    for (let j = 0; j < 3; j++) sum[c][j] += p[j]
    sum[c][3]++; of[i] = c
  }
  const seen = new Set(), out = [], n = sum.length
  for (let i = 0; i < indices.length; i += 3) {
    const t = [of[indices[i]], of[indices[i + 1]], of[indices[i + 2]]]
    if (t[0] === t[1] || t[1] === t[2] || t[0] === t[2]) continue
    const [a, b, c] = [...t].sort((x, y) => x - y), k = a * n * n + b * n + c
    if (!seen.has(k)) { seen.add(k); out.push(...t) }
  }
  return { vertices: Float32Array.from(sum.flatMap(q => [q[0] / q[3], q[1] / q[3], q[2] / q[3]])), indices: Uint32Array.from(out), of }
}

// Contacts get slow with many corners. Keep the outermost one in each of about 40 directions.
const AROUND = [...Array.from({ length: 42 }, (_, i) => { const y = 1 - 2 * (i + .5) / 42, r = Math.sqrt(1 - y * y), a = i * 2.399963; return [r * Math.cos(a), y, r * Math.sin(a)] }),
  // Almost straight up and down, for the corners of a flat top or bottom, where things stand.
  ...[-1, 1].flatMap(y => Array.from({ length: 12 }, (_, i) => [.03 * Math.cos(i * Math.PI / 6 + .1), y, .03 * Math.sin(i * Math.PI / 6 + .1)])),
  ...[-1, 0, 1].flatMap(x => [-1, 0, 1].flatMap(y => [-1, 0, 1].map(z => [x, y, z]))).filter(d => d.some(Boolean))]
// Points are [x, y, z]. Directions follow the proportions of the piece, or a wide flat board loses a corner of its top.
function outer(points) {
  const lo = [0, 1, 2].map(k => points.reduce((m, p) => Math.min(m, p[k]), Infinity)), w = [0, 1, 2].map(k => 1 / Math.max(1e-9, points.reduce((m, p) => Math.max(m, p[k]), -Infinity) - lo[k])), out = new Set()
  for (const [x, y, z] of AROUND) {
    const a = x * w[0], b = y * w[1], c = z * w[2]; let best = null, far = -Infinity
    for (const p of points) { const d = p[0] * a + p[1] * b + p[2] * c; if (d > far) { far = d; best = p } }
    out.add(best)
  }
  return [...out]
}
const fewer = corners => { const p = corners.map(c => [c.x, c.y, c.z]); return p.length <= 42 ? p : outer(p) }

// Scanned bottoms are slightly uneven, and a shape on three bumps rocks and falls. Give the lowest part a flat
// base with the outline of everything near the bottom.
function based(corners, bottom, tall) {
  const low = corners.filter(c => c.y < bottom + .025 * tall)
  if (low.length < 3) return null
  return Array.from({ length: 12 }, (_, i) => { const a = i * Math.PI / 6, x = Math.cos(a), z = Math.sin(a); const c = low.reduce((m, p) => p.x * x + p.z * z > m.x * x + m.z * z ? p : m); return [c.x, bottom, c.z] })
}

// Volume and balance point of a hull. The physics engine works these out in single precision, which goes
// wrong for pieces a few centimetres across, and then a mug on a table takes off.
function heft(hull) {
  const o = hull.faces[0][0]; let volume = 0; const at = [0, 0, 0]
  for (const [a, b, c] of hull.faces) {
    const p = [a, b, c].map(v => [v.x - o.x, v.y - o.y, v.z - o.z]), [q, r, s] = p
    const v = (q[0] * (r[1] * s[2] - r[2] * s[1]) + q[1] * (r[2] * s[0] - r[0] * s[2]) + q[2] * (r[0] * s[1] - r[1] * s[0])) / 6
    volume += v
    for (let k = 0; k < 3; k++) at[k] += v * (q[k] + r[k] + s[k]) / 4
  }
  return { volume: Math.abs(volume), center: volume ? at.map((v, k) => v / volume + [o.x, o.y, o.z][k]) : [o.x, o.y, o.z] }
}

// Points that nearly coincide make faces with no area, and those make contacts that kick.
function tidy(points, long) {
  const out = []
  for (const p of points) if (!out.some(q => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < .004 * long)) out.push(p)
  return new Float32Array(out.flat())
}
// The physics engine finds contacts between two loose convex shapes badly when they are small: a chess piece on
// a board tips over by itself. Between a box or a cylinder and anything else it does not. So a piece that is
// nearly one of those becomes one. Returns {center, half}, with axis for a cylinder, or null.
export function plain(p, volume) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < p.length; i++) { lo[i % 3] = Math.min(lo[i % 3], p[i]); hi[i % 3] = Math.max(hi[i % 3], p[i]) }
  const size = hi.map((v, k) => v - lo[k]), all = size[0] * size[1] * size[2], shape = { center: lo.map((v, k) => (v + hi[k]) / 2), half: size.map(v => v / 2) }
  if (volume > .93 * all) return shape
  const axis = [1, 0, 2].find(k => { const [a, b] = [0, 1, 2].filter(j => j !== k).map(j => size[j]); return Math.abs(a - b) < .03 * a })
  return axis !== undefined && volume > .93 * Math.PI / 4 * all && volume < 1.04 * Math.PI / 4 * all ? { ...shape, axis } : null
}

// A lighter copy of detailed scenery, for collisions only. Anything resting on many tiny triangles is slow.
export function lighter({ vertices, indices, size }, coarse) {
  let out = { vertices, indices }
  for (const [n, most] of coarse ? [[300, 3000], [160, 6000], [90, 12000], [60, 18000]] : [[500, 9000], [300, 15000], [180, 60000], [100, 60000]]) { if (out.indices.length <= most) break; const less = simplify(vertices, indices, Math.max(...size) / n); if (!less.indices.length) break; out = less }
  return out
}

// Triangles that share corners belong together. People model a fence as separate planks, and those are better
// pieces than any cut through the whole fence.
function islandsOf(tris, eps) {
  const id = new Map(), up = [], root = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i }
  const of = tris.map(t => {
    const c = t.map(p => { const k = p.map(v => Math.round(v / eps)).join(); if (!id.has(k)) { id.set(k, up.length); up.push(up.length) } return id.get(k) })
    up[root(c[1])] = root(c[0]); up[root(c[2])] = root(c[0]); return c[0]
  })
  const out = new Map()
  tris.forEach((t, i) => { const r = root(of[i]); if (!out.has(r)) out.set(r, []); out.get(r).push(t) })
  return [...out.values()]
}
// Joins those parts, always the two that together enclose the least extra space, until few enough are left.
// Null when much of the model is loose flat faces, which enclose nothing by themselves.
function parted(tris, long, most, points) {
  const isles = islandsOf(tris, 1e-4 * long)
  if (isles.length < 2 || isles.length > 600) return null
  const area = polys => polys.reduce((n, [a, b, c]) => n + Math.hypot((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]), (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]), (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])), 0)
  const part = (polys, corners) => { const hull = hullOf(corners); return hull && { polys, hull, volume: heft(hull).volume, lo: [0, 1, 2].map(k => Math.min(...hull.corners.map(c => c.getComponent(k)))), hi: [0, 1, 2].map(k => Math.max(...hull.corners.map(c => c.getComponent(k)))) } }
  let parts = [], flat = 0
  for (const polys of isles) { const q = part(polys, points(polys)); if (q && q.volume > 1e-9 * long ** 3) parts.push(q); else flat += area(polys) }
  if (parts.length < 2 || flat > .03 * area(tris)) return null
  const gap = (a, b) => Math.hypot(...[0, 1, 2].map(k => Math.max(0, a.lo[k] - b.hi[k], b.lo[k] - a.hi[k])))
  const both = (a, b) => { const q = part(null, [...a.hull.corners, ...b.hull.corners]); return q && { a, b, q, extra: q.volume - a.volume - b.volume } }
  const near = (a, n) => parts.filter(b => b !== a).map(b => [gap(a, b), b]).sort((x, y) => x[0] - y[0]).slice(0, n).map(x => x[1])
  const merge = m => { m.q.polys = [...m.a.polys, ...m.b.polys]; parts = parts.filter(x => x !== m.a && x !== m.b); parts.push(m.q); return m.q }
  while (parts.length > 100) { const a = parts.reduce((m, x) => x.volume < m.volume ? x : m), m = both(a, near(a, 1)[0]); if (!m) return null; merge(m) }
  let pairs = []; const have = new Set(), number = new Map(), no = x => { if (!number.has(x)) number.set(x, number.size); return number.get(x) }
  const add = a => { for (const b of near(a, 6)) { const k = [no(a), no(b)].sort((x, y) => x - y).join(); if (have.has(k)) continue; have.add(k); const m = both(a, b); if (m) pairs.push(m) } }
  parts.forEach(add)
  const total = parts.reduce((n, x) => n + x.volume, 0)
  while (parts.length > 1 && pairs.length) {
    const m = pairs.reduce((x, y) => y.extra < x.extra ? y : x)
    if (parts.length <= most && m.extra > .002 * total) break
    const made = merge(m); pairs = pairs.filter(x => x.a !== m.a && x.b !== m.a && x.a !== m.b && x.b !== m.b); add(made)
  }
  return parts.length > 1 && parts.length <= most ? parts : null
}

// vertices and indices as Float32Array and Uint32Array. detail is the share of the shape that may stay
// wrongly filled in. Returns {pieces: [Float32Array], filled, volume}: filled is that share, and volume an
// estimate of the solid part in the same units cubed.
export function convexPieces(vertices, indices, { detail = .03, grid = 28, limit = MAX_PIECES } = {}) {
  const full = vertices; let to = null // every corner of the model, and which corner of the thinned model stands for it
  if (indices.length > 6e3) {
    const a = [Infinity, Infinity, Infinity], b = [-Infinity, -Infinity, -Infinity]
    vertices.forEach((v, i) => { a[i % 3] = Math.min(a[i % 3], v); b[i % 3] = Math.max(b[i % 3], v) })
    const long = Math.max(...b.map((v, k) => v - a[k]))
    if (long > 0) for (const n of [90, 60, 40, 30]) {
      const less = simplify(vertices, indices, long / n)
      if (less.indices.length) { to = to ? to.map(i => less.of[i]) : less.of; ({ vertices, indices } = less) }
      if (indices.length <= 6e3) break
    }
  }
  const V = i => [vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]], tris = []
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < indices.length; i += 3) {
    const t = [V(indices[i]), V(indices[i + 1]), V(indices[i + 2])]
    tris.push(t)
    for (const p of t) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]) }
  }
  const size = hi.map((v, k) => v - lo[k]), long = Math.max(...size)
  if (!(long > 0) || Math.min(...size) < 1e-5 * long) return { pieces: [], filled: 0, volume: 0 }
  // Points a little apart keep a flat face from failing as a hull.
  const points = polys => { const seen = new Map(); for (const p of polys) for (const q of p) { const key = q.map(v => Math.round(v / long * 5e3)).join(); if (!seen.has(key)) seen.set(key, new Vector3(...q)) } return [...seen.values()] }
  const { open, h, kept, clear } = voxels(tris, lo, size, grid), cell = h ** 3
  const make = (polys, near, from = {}) => {
    const hull = hullOf(points(polys))
    if (!hull) return null
    // Open cells well inside the hull are space that this piece would wrongly fill.
    // Neighbouring points mostly fail at the same plane, so that one is tried first.
    const P = hull.planes, wrong = [], gap = -.3 * h
    let last = 0
    for (const p of near) {
      const q = P[last]
      if (q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - q[3] >= gap) continue
      let k = 0
      while (k < P.length && P[k][0] * p[0] + P[k][1] * p[1] + P[k][2] * p[2] - P[k][3] < gap) k++
      if (k === P.length) wrong.push(p); else last = k
    }
    // A thin sheet across a gap, such as a wall between two table legs, holds no whole cell. Its surface shows it.
    const seen = new Map()
    for (const [a, b, c] of hull.faces) {
      const m = Math.min(60, Math.ceil(Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)) / h))
      for (let i = 0; i <= m; i++) for (let j = 0; i + j <= m; j++) {
        const p = [0, 1, 2].map(k => (a.getComponent(k) * i + b.getComponent(k) * j + c.getComponent(k) * (m - i - j)) / m), id = clear(p)
        if (id !== false) seen.set(id, p)
      }
    }
    return { polys, hull, near: wrong, wrong: [...wrong, ...seen.values()], isle: from.isle, lo: from.lo ?? [-Infinity, -Infinity, -Infinity], hi: from.hi ?? [Infinity, Infinity, Infinity] }
  }
  const first = make(tris, open)
  if (!first) return { pieces: [], filled: 0, volume: 0 }
  const allowed = detail * (kept.surface + kept.inside + first.wrong.length), before = first.wrong.length
  const refine = done => {
  let left = 0 // what no cut can improve
  while (done.length < limit && done.reduce((n, p) => n + p.wrong.length, 0) > allowed) {
    done.sort((a, b) => b.wrong.length - a.wrong.length)
    const part = done[0]
    let best = null
    for (let axis = 0; axis < 3; axis++) {
      const c = part.hull.corners.map(p => p.getComponent(axis)), a = Math.min(...c), b = Math.max(...c)
      if (b - a < 1.5 * h) continue
      // Cut in even steps, and where the empty space begins and ends.
      const w = part.wrong.map(p => p[axis]), cuts = new Set([.25, .5, .75].map(f => a + f * (b - a)))
      if (w.length) { cuts.add(Math.min(...w) - .5 * h); cuts.add(Math.max(...w) + .5 * h) }
      for (const at of cuts) {
        if (at - a < .4 * h || b - at < .4 * h) continue
        const halves = [-1, 1].map(side => {
          const polys = part.polys.map(p => clip(p, axis, at, side)).filter(p => p.length > 2)
          const from = { isle: part.isle, lo: [...part.lo], hi: [...part.hi] }; from[side < 0 ? 'hi' : 'lo'][axis] = at
          return polys.length ? make(polys, part.near.filter(p => (p[axis] - at) * side >= 0), from) : undefined
        })
        if (halves.includes(null)) continue
        const kids = halves.filter(Boolean), rest = kids.reduce((n, p) => n + p.wrong.length, 0)
        if (!best || rest < best.rest) best = { rest, kids }
      }
    }
    // One cut through the middle of a bowl changes little, but the next ones do.
    if (!best) { left += part.wrong.length; part.wrong = []; continue }
    done.splice(0, 1, ...best.kids)
  }
  return { done, left, solid: done.reduce((n, p) => n + heft(p.hull).volume, 0) }
  }
  let { done, left, solid } = refine([first])
  // The parts it was modelled in, kept when they hug the model more closely.
  const own = done.length > 1 && parted(tris, long, limit, points), parts = own ? own.map(q => make(q.polys, open, { isle: to && new Set(q.polys.flat().map(p => p.join())) })) : [null]
  if (!parts.includes(null)) { const other = refine(parts); if (other.solid < .97 * solid) ({ done, left } = other) }
  // Thinning moves corners inwards by a few millimetres, enough to make a flat top uneven and tip what stands on
  // it. So the cuts come from the thinned model, and the outline of each piece from the real corners.
  if (to) {
    const name = Array.from({ length: vertices.length / 3 }, (_, i) => V(i).join())
    for (const p of done) {
      const near = p.hull.corners.map(c => [c.x, c.y, c.z])
      for (let i = 0; i < full.length; i += 3) {
        if (full[i] < p.lo[0] || full[i] > p.hi[0] || full[i + 1] < p.lo[1] || full[i + 1] > p.hi[1] || full[i + 2] < p.lo[2] || full[i + 2] > p.hi[2]) continue
        if (!p.isle || p.isle.has(name[to[i / 3]])) near.push([full[i], full[i + 1], full[i + 2]])
      }
      const hull = hullOf(outer(near).map(c => new Vector3(...c)))
      if (hull) p.hull = hull
    }
    for (let i = 0; i < full.length; i++) { lo[i % 3] = Math.min(lo[i % 3], full[i]); size[i % 3] = Math.max(size[i % 3], full[i] - lo[i % 3]) }
  }
  const now = left + done.reduce((n, p) => n + p.wrong.length, 0)
  return {
    pieces: done.map(p => {
      const base = based(p.hull.corners, lo[1], size[1]), rest = fewer(p.hull.corners)
      return tidy([...(base ?? []), ...base ? rest.filter(c => c[1] >= lo[1] + .025 * size[1]) : rest], long)
    }),
    hefts: done.map(p => heft(p.hull)),
    filled: now / Math.max(1, kept.surface + kept.inside + before), before: before / Math.max(1, kept.surface + kept.inside + before),
    volume: (kept.inside + kept.surface * .5) * cell,
  }
}
