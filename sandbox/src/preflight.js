// Physical layout preflight checks:
//   1. Synchronous OBB/sphere/floor/sweep clearance check (runs inside compileBlueprint before WASM init).
//   2. Exact Rapier `contactCollider` preflight (runs in Builder UI and verification tests).
import { collidersOf } from './physics.js'
import { Euler, Quaternion, Vector3 } from 'three'
import { Simulation } from './runtime.js'
import { createView } from './world.js'

// The deepest contact between two bodies, over all their pieces.
function deepest(a, b) {
  let worst = null
  for (const p of collidersOf(a)) for (const q of collidersOf(b)) {
    const c = p.contactCollider(q, 0)
    if (c && (!worst || c.distance < worst.distance)) worst = c
  }
  return worst
}

const rad = Math.PI / 180
const quatOf = rot => new Quaternion().setFromEuler(new Euler(rot[0] * rad, rot[1] * rad, rot[2] * rad, 'XYZ'))

function bodyAxes(item) {
  const q = quatOf(item.rot)
  return [
    new Vector3(1, 0, 0).applyQuaternion(q),
    new Vector3(0, 1, 0).applyQuaternion(q),
    new Vector3(0, 0, 1).applyQuaternion(q),
  ]
}

// Compute exact world-space AABB for any rotated box/cylinder/cone/ball/ramp
export function worldAABB(item) {
  const [sx, sy, sz] = item.size
  if (item.kind === 'Ball') {
    const r = sx / 2
    return {
      min: [item.pos[0] - r, item.pos[1] - r, item.pos[2] - r],
      max: [item.pos[0] + r, item.pos[1] + r, item.pos[2] + r],
    }
  }
  const [ax, ay, az] = bodyAxes(item)
  const hx = sx / 2, hy = sy / 2, hz = sz / 2
  const ex = Math.abs(ax.x) * hx + Math.abs(ay.x) * hy + Math.abs(az.x) * hz
  const ey = Math.abs(ax.y) * hx + Math.abs(ay.y) * hy + Math.abs(az.y) * hz
  const ez = Math.abs(ax.z) * hx + Math.abs(ay.z) * hy + Math.abs(az.z) * hz
  return {
    min: [item.pos[0] - ex, item.pos[1] - ey, item.pos[2] - ez],
    max: [item.pos[0] + ex, item.pos[1] + ey, item.pos[2] + ez],
  }
}

// Exact sphere-vs-OBB penetration depth (> 0 means penetrating)
function sphereObbPenetration(sphere, box) {
  const r = sphere.size[0] / 2
  const qInv = quatOf(box.rot).invert()
  const local = new Vector3(
    sphere.pos[0] - box.pos[0],
    sphere.pos[1] - box.pos[1],
    sphere.pos[2] - box.pos[2],
  ).applyQuaternion(qInv)
  const hx = box.size[0] / 2, hy = box.size[1] / 2, hz = box.size[2] / 2
  const cx = Math.max(-hx, Math.min(hx, local.x))
  const cy = Math.max(-hy, Math.min(hy, local.y))
  const cz = Math.max(-hz, Math.min(hz, local.z))
  const dx = local.x - cx, dy = local.y - cy, dz = local.z - cz
  const dist = Math.hypot(dx, dy, dz)
  if (dist > 0) return r - dist
  // Sphere center inside box
  const penX = hx - Math.abs(local.x)
  const penY = hy - Math.abs(local.y)
  const penZ = hz - Math.abs(local.z)
  return r + Math.min(penX, penY, penZ)
}

// Exact Separating Axis Theorem (SAT) OBB-vs-OBB penetration depth (> 0 means penetrating)
function obbObbPenetration(a, b) {
  const axesA = bodyAxes(a), axesB = bodyAxes(b)
  const hA = [a.size[0] / 2, a.size[1] / 2, a.size[2] / 2]
  const hB = [b.size[0] / 2, b.size[1] / 2, b.size[2] / 2]
  const diff = new Vector3(b.pos[0] - a.pos[0], b.pos[1] - a.pos[1], b.pos[2] - a.pos[2])

  const testAxes = [...axesA, ...axesB]
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const c = new Vector3().crossVectors(axesA[i], axesB[j])
      const len = c.length()
      if (len > 1e-5) testAxes.push(c.divideScalar(len))
    }
  }
  let minOverlap = Infinity
  for (const axis of testAxes) {
    const projA = hA[0] * Math.abs(axis.dot(axesA[0])) + hA[1] * Math.abs(axis.dot(axesA[1])) + hA[2] * Math.abs(axis.dot(axesA[2]))
    const projB = hB[0] * Math.abs(axis.dot(axesB[0])) + hB[1] * Math.abs(axis.dot(axesB[1])) + hB[2] * Math.abs(axis.dot(axesB[2]))
    const dist = Math.abs(diff.dot(axis))
    const overlap = projA + projB - dist
    if (overlap <= 0) return 0
    if (overlap < minOverlap) minOverlap = overlap
  }
  return minOverlap
}

// Compute exact world-space 6 vertices of a Ramp triangular prism.
// Matches physics.js collider: (-w/2,-h/2,±d/2), (-w/2,+h/2,±d/2), (+w/2,-h/2,±d/2).
function rampVertices(item) {
  const [w, h, d] = item.size
  const hx = w / 2, hy = h / 2, hz = d / 2
  const q = quatOf(item.rot)
  const [px, py, pz] = item.pos
  const pts = [
    [-hx, -hy, -hz], [-hx, hy, -hz], [hx, -hy, -hz],
    [-hx, -hy, hz], [-hx, hy, hz], [hx, -hy, hz],
  ]
  return pts.map(([x, y, z]) => {
    const v = new Vector3(x, y, z).applyQuaternion(q)
    v.x += px; v.y += py; v.z += pz
    return v
  })
}

// Exact convex support interval [min, max] of any primitive along unit axis `u`.
function supportInterval(item, u, cachedVerts = null) {
  const c = item.pos[0] * u.x + item.pos[1] * u.y + item.pos[2] * u.z
  const [w, h, d] = item.size
  if (item.kind === 'Ball') {
    const r = w / 2
    return [c - r, c + r]
  }
  if (item.kind === 'Ramp') {
    const verts = cachedVerts || rampVertices(item)
    let lo = Infinity, hi = -Infinity
    for (const v of verts) {
      const p = v.x * u.x + v.y * u.y + v.z * u.z
      if (p < lo) lo = p
      if (p > hi) hi = p
    }
    return [lo, hi]
  }
  const [ax, ay, az] = bodyAxes(item)
  if (item.kind === 'Cylinder') {
    const r = w / 2, hy = h / 2
    const dotY = u.dot(ay)
    const radProj = r * Math.sqrt(Math.max(0, 1 - dotY * dotY))
    const ext = hy * Math.abs(dotY) + radProj
    return [c - ext, c + ext]
  }
  if (item.kind === 'Cone') {
    const r = w / 2, hy = h / 2
    const dotY = u.dot(ay)
    const radProj = r * Math.sqrt(Math.max(0, 1 - dotY * dotY))
    const tip = c + hy * dotY
    const base = c - hy * dotY
    return [Math.min(tip, base - radProj), Math.max(tip, base + radProj)]
  }
  const ext = (w / 2) * Math.abs(u.dot(ax)) + (h / 2) * Math.abs(u.dot(ay)) + (d / 2) * Math.abs(u.dot(az))
  return [c - ext, c + ext]
}

// Exact closest-point sphere vs Ramp wedge penetration (> 0 means penetrating).
function sphereRampPenetration(sphere, ramp) {
  const r = sphere.size[0] / 2
  const [w, h, d] = ramp.size
  const hx = w / 2, hy = h / 2, hz = d / 2
  const qInv = quatOf(ramp.rot).invert()
  const p = new Vector3(
    sphere.pos[0] - ramp.pos[0],
    sphere.pos[1] - ramp.pos[1],
    sphere.pos[2] - ramp.pos[2],
  ).applyQuaternion(qInv)

  // Clamp Z to prism depth
  const cz = Math.max(-hz, Math.min(hz, p.z))
  const dz = p.z - cz

  // 2D right triangle vertices in local XY: A=(-hx,-hy), B=(-hx,hy), C=(hx,-hy)
  // Slope outward normal in XY: (h, w) / hypot(h, w); line equation: h*(x - hx) + w*(y + hy) = 0
  const sLen = Math.hypot(h, w)
  const nx = h / sLen, ny = w / sLen
  const dLeft = -hx - p.x           // <= 0 inside
  const dBot = -hy - p.y            // <= 0 inside
  const dSlope = (p.x - hx) * nx + (p.y + hy) * ny // <= 0 inside

  if (dLeft <= 0 && dBot <= 0 && dSlope <= 0) {
    // Sphere center inside 2D triangle cross-section
    const inZ = hz - Math.abs(p.z)
    if (inZ >= 0) {
      const in2D = Math.min(-dLeft, -dBot, -dSlope)
      return r + Math.min(in2D, inZ)
    }
    return r - Math.abs(dz)
  }

  // Closest point on triangle boundary edges: AB, AC, BC
  const closestSeg = (ax, ay, bx, by) => {
    const ex = bx - ax, ey = by - ay
    const lenSq = ex * ex + ey * ey
    const t = lenSq > 1e-12 ? Math.max(0, Math.min(1, ((p.x - ax) * ex + (p.y - ay) * ey) / lenSq)) : 0
    const qx = ax + t * ex, qy = ay + t * ey
    return (p.x - qx) * (p.x - qx) + (p.y - qy) * (p.y - qy)
  }
  const dist2DSq = Math.min(
    closestSeg(-hx, -hy, -hx, hy),
    closestSeg(-hx, -hy, hx, -hy),
    closestSeg(-hx, hy, hx, -hy),
  )
  return r - Math.sqrt(dist2DSq + dz * dz)
}

function shapeFeatureAxes(item) {
  const axes = bodyAxes(item)
  if (item.kind === 'Ramp') {
    const [w, h] = item.size
    const q = quatOf(item.rot)
    const slopeNormal = new Vector3(h, w, 0).normalize().applyQuaternion(q)
    const slopeEdge = new Vector3(w, -h, 0).normalize().applyQuaternion(q)
    return { normals: [...axes, slopeNormal], edges: [...axes, slopeEdge] }
  }
  if (item.kind === 'Cylinder' || item.kind === 'Cone') {
    return { normals: [axes[1], axes[0], axes[2]], edges: [axes[1]] }
  }
  return { normals: axes, edges: axes }
}

// Exact convex SAT penetration using real wedge/cylinder/cone/box support functions.
function convexSatPenetration(a, b) {
  const vertsA = a.kind === 'Ramp' ? rampVertices(a) : null
  const vertsB = b.kind === 'Ramp' ? rampVertices(b) : null
  const fA = shapeFeatureAxes(a)
  const fB = shapeFeatureAxes(b)

  const testAxes = [...fA.normals, ...fB.normals]
  const pushAxis = v => {
    const len = v.length()
    if (len > 1e-5) testAxes.push(v.divideScalar(len))
  }
  for (const eA of fA.edges) {
    for (const eB of fB.edges) {
      pushAxis(new Vector3().crossVectors(eA, eB))
    }
  }
  // Include center-to-center axis and vertex-to-axis radial directions for cylinders/cones against polytopes
  const cA = new Vector3(...a.pos), cB = new Vector3(...b.pos)
  pushAxis(cB.clone().sub(cA))
  const addCylRadialAxes = (cyl, polyVerts) => {
    const ay = bodyAxes(cyl)[1]
    const hy = cyl.size[1] / 2
    const cCyl = new Vector3(...cyl.pos)
    for (const v of polyVerts) {
      const rel = v.clone().sub(cCyl)
      const proj = Math.max(-hy, Math.min(hy, rel.dot(ay)))
      const onAxis = cCyl.clone().addScaledVector(ay, proj)
      pushAxis(v.clone().sub(onAxis))
      // Perpendicular radial component
      const radial = rel.clone().addScaledVector(ay, -rel.dot(ay))
      pushAxis(radial)
    }
  }
  const boxVerts = item => {
    const [ax, ay, az] = bodyAxes(item)
    const hx = item.size[0] / 2, hy = item.size[1] / 2, hz = item.size[2] / 2
    const out = []
    for (const sx of [-hx, hx]) for (const sy of [-hy, hy]) for (const sz of [-hz, hz]) {
      out.push(new Vector3(
        item.pos[0] + ax.x * sx + ay.x * sy + az.x * sz,
        item.pos[1] + ax.y * sx + ay.y * sy + az.y * sz,
        item.pos[2] + ax.z * sx + ay.z * sy + az.z * sz,
      ))
    }
    return out
  }
  if ((a.kind === 'Cylinder' || a.kind === 'Cone') && (b.kind === 'Ramp' || b.kind === 'Box' || b.kind === 'Domino')) {
    addCylRadialAxes(a, vertsB || boxVerts(b))
  }
  if ((b.kind === 'Cylinder' || b.kind === 'Cone') && (a.kind === 'Ramp' || a.kind === 'Box' || a.kind === 'Domino')) {
    addCylRadialAxes(b, vertsA || boxVerts(a))
  }

  let minOverlap = Infinity
  for (const axis of testAxes) {
    const [minA, maxA] = supportInterval(a, axis, vertsA)
    const [minB, maxB] = supportInterval(b, axis, vertsB)
    const overlap = Math.min(maxA, maxB) - Math.max(minA, minB)
    if (overlap <= 0) return 0
    if (overlap < minOverlap) minOverlap = overlap
  }
  return minOverlap === Infinity ? 0 : minOverlap
}

export function pairPenetration(a, b) {
  if (a.kind === 'Ball' && b.kind === 'Ball') {
    const d = Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2])
    return (a.size[0] / 2 + b.size[0] / 2) - d
  }
  if (a.kind === 'Ball' && b.kind === 'Ramp') return sphereRampPenetration(a, b)
  if (b.kind === 'Ball' && a.kind === 'Ramp') return sphereRampPenetration(b, a)
  if (a.kind === 'Ball' && (b.kind === 'Box' || b.kind === 'Domino')) return sphereObbPenetration(a, b)
  if (b.kind === 'Ball' && (a.kind === 'Box' || a.kind === 'Domino')) return sphereObbPenetration(b, a)
  if (a.kind === 'Ramp' || b.kind === 'Ramp' || a.kind === 'Cylinder' || b.kind === 'Cylinder' || a.kind === 'Cone' || b.kind === 'Cone') {
    return convexSatPenetration(a, b)
  }
  return obbObbPenetration(a, b)
}

function isComplexShapePair(a, b) {
  const nonBox = k => k === 'Ramp' || k === 'Cone' || k === 'Cylinder'
  const rotated = o => Array.isArray(o.rot) && o.rot.some(v => Math.abs(v) > 1e-3)
  return nonBox(a.kind) || nonBox(b.kind) || rotated(a) || rotated(b)
}

function floorMinY(item) {
  return supportInterval(item, new Vector3(0, 1, 0))[0]
}

function isJointed(world, idA, idB) {
  return Boolean(world.systems?.joints?.some(j => (j.a === idA && j.b === idB) || (j.a === idB && j.b === idA)))
}

// Synchronous analytical preflight check:
//   - dynamic-dynamic and dynamic-static penetrations > tol (excluding directly jointed pairs)
//   - dynamic-floor penetration
//   - patrol sweep endpoints against fixed static obstacles (excluding floor/road/terrain support slabs beneath)
export function preflightGeometry(world, { tol = 0.004, deferComplexToRapier = false } = {}) {
  const issues = []
  const items = world.items
  for (let i = 0; i < items.length; i++) {
    const a = items[i]
    if (a.dynamic && world.floor) {
      const minY = floorMinY(a)
      if (minY < -tol) {
        issues.push({ kind: 'floor', a: a.name, b: 'Floor', depth: Number((-minY).toFixed(4)) })
      }
    }
    for (let j = i + 1; j < items.length; j++) {
      const b = items[j]
      if (!a.dynamic && !b.dynamic) continue
      if (isJointed(world, a.id, b.id)) continue
      if (deferComplexToRapier && isComplexShapePair(a, b)) continue
      const pen = pairPenetration(a, b)
      if (pen > tol) {
        issues.push({ kind: 'overlap', a: a.name, b: b.name, depth: Number(pen.toFixed(4)) })
      }
    }
  }
  // Check continuous patrol sweep corridor [origin - amplitude, origin + amplitude] against prohibited static obstacles
  for (const ag of world.systems?.agents ?? []) {
    if (ag.type !== 'patrol' || ag.allowStaticContact) continue
    const body = items.find(o => o.id === ag.body)
    if (!body) continue
    const sweptPos = [...body.pos]
    sweptPos[ag.axis] = ag.origin
    const sweptSize = [...body.size]
    sweptSize[ag.axis] = body.size[ag.axis] + 2 * ag.amplitude
    const sweptProbe = { ...body, pos: sweptPos, size: sweptSize }
    const bodyBB = worldAABB(body)
    for (const other of items) {
      if (other.id === body.id || other.dynamic) continue
      if (isJointed(world, body.id, other.id)) continue
      // Skip flat support slabs strictly underneath the patrol body (floor/road/terrain decks)
      const oBB = worldAABB(other)
      if (oBB.max[1] <= bodyBB.min[1] + 0.005) continue
      const pen = pairPenetration(sweptProbe, other)
      if (pen > tol) {
        issues.push({
          kind: 'patrol_sweep_clearance',
          a: body.name,
          b: other.name,
          depth: Number(pen.toFixed(4)),
          range: [Number((ag.origin - ag.amplitude).toFixed(3)), Number((ag.origin + ag.amplitude).toFixed(3))],
        })
      }
    }
  }
  return issues
}

// Exact Rapier collider preflight (requires initPhysics() already called).
export function preflightRapier(world, { tol = 0.005, assets = new Map() } = {}) {
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  const issues = []
  try {
    const items = world.items
    for (let i = 0; i < items.length; i++) {
      const a = items[i]
      if (a.dynamic && world.floor) {
        const minY = floorMinY(a)
        if (minY < -tol) {
          issues.push({ kind: 'floor', a: a.name, b: 'Floor', depth: Number((-minY).toFixed(4)) })
        }
      }
      for (let j = i + 1; j < items.length; j++) {
        const b = items[j]
        if (!a.dynamic && !b.dynamic) continue
        if (isJointed(world, a.id, b.id)) continue
        const contact = deepest(sim.bodies.get(a.id), sim.bodies.get(b.id))
        if (contact && contact.distance < -tol) {
          issues.push({ kind: 'overlap', a: a.name, b: b.name, depth: Number((-contact.distance).toFixed(4)) })
        }
      }
    }
    // Continuous patrol sweep clearance check in Rapier (dense sub-width stepping along entire excursion)
    for (const ag of world.systems?.agents ?? []) {
      if (ag.type !== 'patrol' || ag.allowStaticContact) continue
      const body = items.find(o => o.id === ag.body)
      if (!body) continue
      const rb = sim.bodies.get(body.id)
      const orig = rb.translation()
      const bodyBB = worldAABB(body)
      const span = 2 * ag.amplitude
      const stepLen = Math.max(0.15, Math.min(0.45, body.size[ag.axis] * 0.45))
      const steps = Math.max(4, Math.ceil(span / stepLen))
      const flagged = new Set()
      for (let k = 0; k <= steps; k++) {
        const u = -1 + (2 * k) / steps
        const next = { x: orig.x, y: orig.y, z: orig.z }
        next['xyz'[ag.axis]] = ag.origin + u * ag.amplitude
        rb.setTranslation(next, true)
        sim.world.propagateModifiedBodyPositionsToColliders()
        for (const other of items) {
          if (other.id === body.id || other.dynamic || flagged.has(other.id)) continue
          if (isJointed(world, body.id, other.id)) continue
          const oBB = worldAABB(other)
          if (oBB.max[1] <= bodyBB.min[1] + 0.005) continue
          const contact = deepest(rb, sim.bodies.get(other.id))
          if (contact && contact.distance < -tol) {
            flagged.add(other.id)
            issues.push({
              kind: 'patrol_sweep_clearance',
              a: body.name,
              b: other.name,
              depth: Number((-contact.distance).toFixed(4)),
              atAxisCoord: Number(next['xyz'[ag.axis]].toFixed(3)),
            })
          }
        }
      }
      rb.setTranslation(orig, true)
      sim.world.propagateModifiedBodyPositionsToColliders()
    }
  } finally {
    sim.free()
  }
  return issues
}
