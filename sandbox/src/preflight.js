// Physical layout preflight checks:
//   1. Synchronous OBB/sphere/floor/sweep clearance check (runs inside compileBlueprint before WASM init).
//   2. Exact Rapier `contactCollider` preflight (runs in Builder UI and verification tests).
import { Euler, Quaternion, Vector3 } from 'three'
import { Simulation } from './runtime.js'
import { createView } from './world.js'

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

export function pairPenetration(a, b) {
  if (a.kind === 'Ball' && b.kind === 'Ball') {
    const d = Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2])
    return (a.size[0] / 2 + b.size[0] / 2) - d
  }
  if (a.kind === 'Ball') return sphereObbPenetration(a, b)
  if (b.kind === 'Ball') return sphereObbPenetration(b, a)
  return obbObbPenetration(a, b)
}

function isJointed(world, idA, idB) {
  return Boolean(world.systems?.joints?.some(j => (j.a === idA && j.b === idB) || (j.a === idB && j.b === idA)))
}

// Synchronous analytical preflight check:
//   - dynamic-dynamic and dynamic-static penetrations > tol (excluding directly jointed pairs)
//   - dynamic-floor penetration
//   - patrol sweep endpoints against fixed static obstacles (excluding floor/road/terrain support slabs beneath)
export function preflightGeometry(world, { tol = 0.004 } = {}) {
  const issues = []
  const items = world.items
  for (let i = 0; i < items.length; i++) {
    const a = items[i]
    if (a.dynamic && world.floor) {
      const bb = worldAABB(a)
      if (bb.min[1] < -tol) {
        issues.push({ kind: 'floor', a: a.name, b: 'Floor', depth: Number((-bb.min[1]).toFixed(4)) })
      }
    }
    for (let j = i + 1; j < items.length; j++) {
      const b = items[j]
      if (!a.dynamic && !b.dynamic) continue
      if (isJointed(world, a.id, b.id)) continue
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
export function preflightRapier(world, { tol = 0.005 } = {}) {
  const assets = new Map()
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  const issues = []
  try {
    const items = world.items
    for (let i = 0; i < items.length; i++) {
      const a = items[i]
      if (a.dynamic && world.floor) {
        const bb = worldAABB(a)
        if (bb.min[1] < -tol) {
          issues.push({ kind: 'floor', a: a.name, b: 'Floor', depth: Number((-bb.min[1]).toFixed(4)) })
        }
      }
      const ca = sim.bodies.get(a.id).collider(0)
      for (let j = i + 1; j < items.length; j++) {
        const b = items[j]
        if (!a.dynamic && !b.dynamic) continue
        if (isJointed(world, a.id, b.id)) continue
        const cb = sim.bodies.get(b.id).collider(0)
        const contact = ca.contactCollider(cb, 0)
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
      const ca = rb.collider(0)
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
          const contact = ca.contactCollider(sim.bodies.get(other.id).collider(0), 0)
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
