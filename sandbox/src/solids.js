// Splits a triangle mesh into a few convex pieces, so that a table keeps the space under it and a cup stays
// open. A single convex hull would fill both. The pieces are used for collisions only, never for drawing.
import { Vector3 } from 'three'
import { ConvexHull } from 'three/addons/math/ConvexHull.js'

const MAX_PIECES = 32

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
  const stack = []
  const visit = (x, y, z) => { if (x < 0 || y < 0 || z < 0 || x >= dim[0] || y >= dim[1] || z >= dim[2]) return; const i = at(x, y, z); if (!cell[i]) { cell[i] = 2; stack.push([x, y, z]) } }
  for (let x = 0; x < dim[0]; x++) for (let y = 0; y < dim[1]; y++) for (let z = 0; z < dim[2]; z++)
    if (!x || !y || !z || x === dim[0] - 1 || y === dim[1] - 1 || z === dim[2] - 1) visit(x, y, z)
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

// vertices and indices as Float32Array and Uint32Array. detail is the share of the shape that may stay
// wrongly filled in. Returns {pieces: [Float32Array], filled, volume}: filled is that share, and volume an
// estimate of the solid part in the same units cubed.
export function convexPieces(vertices, indices, { detail = .03, grid = 28, limit = MAX_PIECES } = {}) {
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
  const make = (polys, near) => {
    const hull = hullOf(points(polys))
    if (!hull) return null
    // Open cells well inside the hull are space that this piece would wrongly fill.
    const wrong = near.filter(p => hull.planes.every(([a, b, c, d]) => a * p[0] + b * p[1] + c * p[2] - d < -.3 * h))
    // A thin sheet across a gap, such as a wall between two table legs, holds no whole cell. Its surface shows it.
    const seen = new Map()
    for (const [a, b, c] of hull.faces) {
      const m = Math.min(60, Math.ceil(Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)) / h))
      for (let i = 0; i <= m; i++) for (let j = 0; i + j <= m; j++) {
        const p = [0, 1, 2].map(k => (a.getComponent(k) * i + b.getComponent(k) * j + c.getComponent(k) * (m - i - j)) / m), id = clear(p)
        if (id !== false) seen.set(id, p)
      }
    }
    return { polys, hull, near: wrong, wrong: [...wrong, ...seen.values()] }
  }
  const first = make(tris, open)
  if (!first) return { pieces: [], filled: 0, volume: 0 }
  const allowed = detail * (kept.surface + kept.inside + first.wrong.length)
  const done = [first], before = first.wrong.length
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
          return polys.length ? make(polys, part.near.filter(p => (p[axis] - at) * side >= 0)) : undefined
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
  const now = left + done.reduce((n, p) => n + p.wrong.length, 0)
  return {
    pieces: done.map(p => new Float32Array(p.hull.corners.flatMap(c => [c.x, c.y, c.z]))),
    filled: now / Math.max(1, kept.surface + kept.inside + before), before: before / Math.max(1, kept.surface + kept.inside + before),
    volume: (kept.inside + kept.surface * .5) * cell,
  }
}
