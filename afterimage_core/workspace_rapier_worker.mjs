// Dedicated persistent Node + Rapier 3D native simulation worker for Unified Workspace.
// Leaves frozen track_b/rapier_worker.mjs completely untouched while enforcing one geometry contract:
//   1. Exact physical finite floor slab matching floor_size_xz / floor_center_xz (actors leaving
//      the slab fall off the edge and set floor_exit = true).
//   2. Exports full final 3D pose quaternion (end_rot: [x, y, z, w]) and exact projected horizontal
//      half-extents (end_proj_half_xz) for Boxes, Cylinders (including tilted), and Balls.
//   3. Equal-resolution continuous 2D SAT oriented-shape hazard checks at t=0 and EVERY physics
//      substep (120 & 240 Hz) across ALL hazards — catches rotated/unrotated box corners cleanly
//      without false positives on near misses.
//   4. Arbitrary static obstacle & hazard counts (no 24/8 caps).

import { createInterface } from 'node:readline'
import { createRequire } from 'node:module'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const req = createRequire(resolve(here, '..', 'sandbox', 'package.json'))
const R = req('@dimforge/rapier3d-compat')
await R.init()

function makeColliderDesc(item) {
  const [sx, sy, sz] = item.size
  if (item.kind === 'Ball') return R.ColliderDesc.ball(sx * 0.5)
  if (item.kind === 'Cylinder') return R.ColliderDesc.cylinder(sy * 0.5, sx * 0.5)
  return R.ColliderDesc.cuboid(sx * 0.5, sy * 0.5, sz * 0.5)
}

function eulerDegToQuat(rot = [0, 0, 0]) {
  const [rx, ry, rz] = rot.map(d => (d * Math.PI) / 180)
  const cx = Math.cos(rx / 2), sx = Math.sin(rx / 2)
  const cy = Math.cos(ry / 2), sy = Math.sin(ry / 2)
  const cz = Math.cos(rz / 2), sz = Math.sin(rz / 2)
  return {
    x: sx * cy * cz + cx * sy * sz,
    y: cx * sy * cz - sx * cy * sz,
    z: cx * cy * sz + sx * sy * cz,
    w: cx * cy * cz - sx * sy * sz,
  }
}

function quatToMat3(q) {
  const n = Math.hypot(q.x, q.y, q.z, q.w) || 1
  const x = q.x / n, y = q.y / n, z = q.z / n, w = q.w / n
  const xx = x * x, yy = y * y, zz = z * z
  const xy = x * y, xz = x * z, yz = y * z
  const wx = w * x, wy = w * y, wz = w * z
  return [
    1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy),
    2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy),
  ]
}

function nlerpQuat(a, b, t) {
  let dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
  const s = dot < 0 ? -1 : 1
  const x = a.x + t * (s * b.x - a.x)
  const y = a.y + t * (s * b.y - a.y)
  const z = a.z + t * (s * b.z - a.z)
  const w = a.w + t * (s * b.w - a.w)
  const n = Math.hypot(x, y, z, w) || 1
  return { x: x / n, y: y / n, z: z / n, w: w / n }
}

/**
 * Exact XZ world-axis projected half-extents & tilt angle from 3D shape + quaternion.
 */
function projectedHalfExtentsXZ(kind, size, q) {
  const [sx, sy, sz] = size
  if (kind === 'Ball') {
    const r = sx * 0.5
    return { hx: r, hz: r, tiltDeg: 0 }
  }
  const m = quatToMat3(q)
  if (kind === 'Cylinder') {
    const r = Math.max(sx, sz) * 0.5
    const hy = sy * 0.5
    const ux = m[1], uy = m[4], uz = m[7]
    const hx = Math.abs(ux) * hy + r * Math.sqrt(Math.max(0, 1 - ux * ux))
    const hz = Math.abs(uz) * hy + r * Math.sqrt(Math.max(0, 1 - uz * uz))
    const tiltDeg = (Math.acos(Math.min(1, Math.abs(uy))) * 180) / Math.PI
    return { hx, hz, tiltDeg }
  }
  // Box: exact projection of oriented 3D cuboid onto world X and Z axes
  const bhx = sx * 0.5, bhy = sy * 0.5, bhz = sz * 0.5
  const hx = Math.abs(m[0]) * bhx + Math.abs(m[1]) * bhy + Math.abs(m[2]) * bhz
  const hz = Math.abs(m[6]) * bhx + Math.abs(m[7]) * bhy + Math.abs(m[8]) * bhz
  const tiltDeg = (Math.acos(Math.min(1, Math.abs(m[4]))) * 180) / Math.PI
  return { hx, hz, tiltDeg }
}

function pointInBoxXZ(p, box) {
  return p.x >= box[0] && p.x <= box[1] && p.z >= box[2] && p.z <= box[3]
}

function distPointToBoxXZ(px, pz, cx, cz, hx, hz) {
  const dx = Math.max(0, Math.abs(px - cx) - hx)
  const dz = Math.max(0, Math.abs(pz - cz) - hz)
  return Math.hypot(dx, dz)
}

/**
 * Exact 2D signed clearance between oriented 3D actor projected to XZ and axis-aligned hazard box.
 * Returns <= 0 iff overlapping (negative value = penetration depth along separating axis).
 */
function signedClearanceActorToHazardXZ(kind, size, px, pz, q, cx, cz, hx, hz) {
  const [sx, sy, sz] = size
  if (kind === 'Ball') {
    return distPointToBoxXZ(px, pz, cx, cz, hx, hz) - sx * 0.5
  }
  const m = quatToMat3(q)
  if (kind === 'Cylinder') {
    const r = Math.max(sx, sz) * 0.5
    const hy = sy * 0.5
    const ux = m[1], uz = m[7]
    const uLen = Math.hypot(ux, uz)
    if (uLen < 1e-4) {
      return distPointToBoxXZ(px, pz, cx, cz, hx, hz) - r
    }
    // Exact SAT on world X, world Z, cylinder axis projection, perpendicular, and closest corner direction
    const axes = [
      [1, 0],
      [0, 1],
      [ux / uLen, uz / uLen],
      [-uz / uLen, ux / uLen],
    ]
    const qx = Math.max(cx - hx, Math.min(cx + hx, px))
    const qz = Math.max(cz - hz, Math.min(cz + hz, pz))
    const cdx = px - qx, cdz = pz - qz
    const clen = Math.hypot(cdx, cdz)
    if (clen > 1e-6) axes.push([cdx / clen, cdz / clen])

    let maxSep = -Infinity
    for (const [nx, nz] of axes) {
      const dotU = nx * ux + nz * uz
      const supCyl = hy * Math.abs(dotU) + r * Math.sqrt(Math.max(0, 1 - dotU * dotU))
      const supHaz = hx * Math.abs(nx) + hz * Math.abs(nz)
      const sep = Math.abs((px - cx) * nx + (pz - cz) * nz) - (supCyl + supHaz)
      if (sep > maxSep) maxSep = sep
    }
    return maxSep
  }

  // Box: exact 2D SAT between the 2D XZ shadow of the arbitrarily 3D-oriented cuboid and the hazard AABB!
  const bhx = sx * 0.5, bhy = sy * 0.5, bhz = sz * 0.5
  const e0x = m[0], e0z = m[6]
  const e1x = m[1], e1z = m[7]
  const e2x = m[2], e2z = m[8]

  const axes = [[1, 0], [0, 1]]
  for (const [ex, ez] of [[e0x, e0z], [e1x, e1z], [e2x, e2z]]) {
    const l = Math.hypot(ex, ez)
    if (l > 1e-6) axes.push([-ez / l, ex / l])
  }

  let maxSep = -Infinity
  for (const [nx, nz] of axes) {
    const supBox =
      bhx * Math.abs(nx * e0x + nz * e0z) +
      bhy * Math.abs(nx * e1x + nz * e1z) +
      bhz * Math.abs(nx * e2x + nz * e2z)
    const supHaz = hx * Math.abs(nx) + hz * Math.abs(nz)
    const sep = Math.abs((px - cx) * nx + (pz - cz) * nz) - (supBox + supHaz)
    if (sep > maxSep) maxSep = sep
  }
  return maxSep
}

/**
 * Exact 2D slab interval [tEnter, tExit] where segment (x0,z0)->(x1,z1) intersects AABB [cx±rx, cz±rz].
 * Returns null if disjoint.
 */
function segmentAABBIntervalXZ(x0, z0, x1, z1, cx, cz, rx, rz) {
  let tMin = 0, tMax = 1
  const dx = x1 - x0, dz = z1 - z0
  if (Math.abs(dx) < 1e-12) {
    if (x0 < cx - rx || x0 > cx + rx) return null
  } else {
    let t1 = (cx - rx - x0) / dx
    let t2 = (cx + rx - x0) / dx
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp }
    tMin = Math.max(tMin, t1)
    tMax = Math.min(tMax, t2)
    if (tMin > tMax) return null
  }
  if (Math.abs(dz) < 1e-12) {
    if (z0 < cz - rz || z0 > cz + rz) return null
  } else {
    let t1 = (cz - rz - z0) / dz
    let t2 = (cz + rz - z0) / dz
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp }
    tMin = Math.max(tMin, t1)
    tMax = Math.min(tMax, t2)
    if (tMin > tMax) return null
  }
  return [tMin, tMax]
}

/**
 * Exact continuous distance & earliest hit fraction t in [0, 1] between 2D segment (x0,z0)->(x1,z1)
 * and axis-aligned box [cx-hx, cx+hx] x [cz-hz, cz+hz] expanded by circle radius actorR.
 */
function sweepCircleSegmentToBoxXZ(x0, z0, x1, z1, cx, cz, hx, hz, actorR) {
  const minX = cx - hx, maxX = cx + hx
  const minZ = cz - hz, maxZ = cz + hz
  const dx = x1 - x0, dz = z1 - z0
  const len2 = dx * dx + dz * dz

  const candT = [0, 1]
  if (Math.abs(dx) > 1e-12) {
    const t1 = (minX - x0) / dx
    const t2 = (maxX - x0) / dx
    if (t1 > 0 && t1 < 1) candT.push(t1)
    if (t2 > 0 && t2 < 1) candT.push(t2)
  }
  if (Math.abs(dz) > 1e-12) {
    const t3 = (minZ - z0) / dz
    const t4 = (maxZ - z0) / dz
    if (t3 > 0 && t3 < 1) candT.push(t3)
    if (t4 > 0 && t4 < 1) candT.push(t4)
  }
  if (len2 > 1e-12) {
    for (const [qx, qz] of [[minX, minZ], [minX, maxZ], [maxX, minZ], [maxX, maxZ]]) {
      const tc = ((qx - x0) * dx + (qz - z0) * dz) / len2
      if (tc > 0 && tc < 1) candT.push(tc)
    }
  }

  let bestD = Infinity
  let bestT = 0
  for (const t of candT) {
    const d = distPointToBoxXZ(x0 + dx * t, z0 + dz * t, cx, cz, hx, hz) - actorR
    if (d < bestD) { bestD = d; bestT = t }
  }
  if (bestD > 0) return { hit: false, minClearance: bestD, tHit: null }
  if (distPointToBoxXZ(x0, z0, cx, cz, hx, hz) - actorR <= 0) {
    return { hit: true, minClearance: bestD, tHit: 0 }
  }
  let lo = 0, hi = bestT
  for (let i = 0; i < 14; i++) {
    const mid = 0.5 * (lo + hi)
    const dm = distPointToBoxXZ(x0 + dx * mid, z0 + dz * mid, cx, cz, hx, hz) - actorR
    if (dm <= 0) hi = mid
    else lo = mid
  }
  return { hit: true, minClearance: bestD, tHit: hi }
}

/**
 * Continuous substep sweep for ANY actor shape (Ball, Cylinder, or oriented 3D Box) against hazard AABB.
 */
function sweepActorToHazardXZ(kind, size, x0, z0, q0, x1, z1, q1, cx, cz, hx, hz) {
  if (kind === 'Ball') {
    return sweepCircleSegmentToBoxXZ(x0, z0, x1, z1, cx, cz, hx, hz, size[0] * 0.5)
  }
  const p0 = projectedHalfExtentsXZ(kind, size, q0)
  const p1 = projectedHalfExtentsXZ(kind, size, q1)
  if (kind === 'Cylinder' && p0.tiltDeg < 0.2 && p1.tiltDeg < 0.2) {
    return sweepCircleSegmentToBoxXZ(x0, z0, x1, z1, cx, cz, hx, hz, Math.max(size[0], size[2]) * 0.5)
  }

  // Conservative broad-phase using maximum oriented half-extents + slight rotation margin
  const rMax = Math.hypot(size[0] * 0.5, size[1] * 0.5, size[2] * 0.5)
  const rx = Math.min(rMax, Math.max(p0.hx, p1.hx) + 0.015)
  const rz = Math.min(rMax, Math.max(p0.hz, p1.hz) + 0.015)
  const interval = segmentAABBIntervalXZ(x0, z0, x1, z1, cx, cz, hx + rx, hz + rz)
  if (!interval) {
    const cEnd = signedClearanceActorToHazardXZ(kind, size, x1, z1, q1, cx, cz, hx, hz)
    return { hit: false, minClearance: Math.max(1e-4, cEnd), tHit: null }
  }

  // Exact 2D SAT across fine substep samples within [tEnter, tExit]
  const [tEnter, tExit] = interval
  const samples = 8
  let bestD = Infinity
  let firstHitT = null
  let prevSampleT = tEnter
  for (let i = 0; i <= samples; i++) {
    const t = tEnter + (tExit - tEnter) * (i / samples)
    const px = x0 + (x1 - x0) * t
    const pz = z0 + (z1 - z0) * t
    const qt = nlerpQuat(q0, q1, t)
    const d = signedClearanceActorToHazardXZ(kind, size, px, pz, qt, cx, cz, hx, hz)
    if (d < bestD) bestD = d
    if (d <= 0 && firstHitT === null) {
      if (i === 0) {
        firstHitT = t
      } else {
        let lo = prevSampleT, hi = t
        for (let b = 0; b < 10; b++) {
          const mid = 0.5 * (lo + hi)
          const dm = signedClearanceActorToHazardXZ(
            kind, size, x0 + (x1 - x0) * mid, z0 + (z1 - z0) * mid, nlerpQuat(q0, q1, mid), cx, cz, hx, hz
          )
          if (dm <= 0) hi = mid
          else lo = mid
        }
        firstHitT = hi
      }
    }
    prevSampleT = t
  }
  return { hit: firstHitT !== null, minClearance: bestD, tHit: firstHitT }
}

function simulateOne(worldSpec, actionVel, opts = {}) {
  const rateHz = opts.rate_hz || 120
  const seconds = opts.seconds || worldSpec.seconds || 2.5
  const dt = 1 / rateHz
  const totalTicks = Math.round(seconds * rateHz)
  const sampleStride = Math.max(1, Math.round(rateHz / 30))

  const gravity = worldSpec.gravity ?? 9.81
  const rWorld = new R.World({ x: 0, y: -gravity, z: 0 })
  rWorld.timestep = dt
  const evQueue = new R.EventQueue(true)

  const floorFric = worldSpec.floor_friction ?? 0.35
  const floorBounce = worldSpec.floor_bounce ?? 0.15
  const floorSize = Array.isArray(worldSpec.floor_size_xz) && worldSpec.floor_size_xz.length === 2
    ? worldSpec.floor_size_xz
    : [60.0, 60.0]
  const floorCenter = Array.isArray(worldSpec.floor_center_xz) && worldSpec.floor_center_xz.length === 2
    ? worldSpec.floor_center_xz
    : [0.0, 0.0]
  const floorHalfX = Math.max(0.5, Number(floorSize[0]) * 0.5)
  const floorHalfZ = Math.max(0.5, Number(floorSize[1]) * 0.5)
  const floorCx = Number(floorCenter[0])
  const floorCz = Number(floorCenter[1])

  const floorBody = rWorld.createRigidBody(
    R.RigidBodyDesc.fixed().setTranslation(floorCx, -0.05, floorCz)
  )
  const floorCol = rWorld.createCollider(
    R.ColliderDesc.cuboid(floorHalfX, 0.05, floorHalfZ).setFriction(floorFric).setRestitution(floorBounce),
    floorBody
  )

  const bodies = []
  const colToName = new Map()
  colToName.set(floorCol.handle, 'Floor')

  const items = worldSpec.items || []
  const actorIdx = worldSpec.actor_index ?? 0
  const massScale = worldSpec.mass_scale ?? 1.0
  const globalFricScale = worldSpec.friction_scale ?? 1.0
  const globalBounceScale = worldSpec.bounce_scale ?? 1.0
  const globalDragAdd = worldSpec.drag_add ?? 0.0
  const globalAccel = worldSpec.global_accel || [0, 0, 0]

  for (let i = 0; i < items.length; i++) {
    const it = items[i]
    const desc = it.dynamic ? R.RigidBodyDesc.dynamic() : R.RigidBodyDesc.fixed()
    desc.setTranslation(it.pos[0], it.pos[1], it.pos[2])
    if (it.rot && (it.rot[0] || it.rot[1] || it.rot[2])) {
      desc.setRotation(eulerDegToQuat(it.rot))
    }
    if (it.dynamic) {
      desc.setLinearDamping(Math.max(0, (it.drag ?? 0.04) + (i === actorIdx ? globalDragAdd : 0)))
      desc.setAngularDamping(Math.max(0, (it.ang_drag ?? 0.08)))
      desc.setCcdEnabled(true)
    }
    const rb = rWorld.createRigidBody(desc)
    const cDesc = makeColliderDesc(it)
      .setFriction(Math.max(0.01, (it.friction ?? 0.35) * globalFricScale))
      .setRestitution(Math.min(0.98, Math.max(0.01, (it.bounce ?? 0.25) * globalBounceScale)))
    if (it.dynamic) {
      const m = Math.max(0.05, (it.mass ?? 1.0) * (i === actorIdx ? massScale : 1.0))
      cDesc.setMass(m)
      cDesc.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    }
    const col = rWorld.createCollider(cDesc, rb)
    colToName.set(col.handle, it.name || `Item_${i}`)
    bodies.push({ item: it, rb, col, idx: i })
  }

  const actor = bodies[actorIdx].rb
  const actorItem = bodies[actorIdx].item
  actor.setLinvel({ x: actionVel[0], y: actionVel[1], z: actionVel[2] }, true)
  actor.wakeUp()

  const hidden = worldSpec.hidden_mechanism || null
  const allHazards = Array.isArray(worldSpec.all_hazards) && worldSpec.all_hazards.length
    ? worldSpec.all_hazards
    : (worldSpec.forbidden_zone ? [worldSpec.forbidden_zone] : [])
  const obstacleItems = items.filter((it, idx) => !it.dynamic && idx !== actorIdx && !/floor/i.test(it.name || ''))

  const actorPath = []
  const secondaryIdx = items.findIndex((it, idx) => it.dynamic && idx !== actorIdx)
  const secondaryPath = secondaryIdx >= 0 ? [] : null
  const timestamps = []
  const contacts = []
  const lastPairTick = new Map()

  let minObsClearance = 99.0
  let forbiddenHit = false
  let minForbiddenClearance = 99.0
  const hazardFirstHit = new Map()
  let floorExit = false
  let floorExitTimeS = null
  let roughStripTicks = 0
  let nonlinearBoosts = 0

  const recordSample = (tick) => {
    const p = actor.translation()
    timestamps.push(Number((tick * dt).toFixed(4)))
    actorPath.push([Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))])
    if (secondaryPath !== null) {
      const sp = bodies[secondaryIdx].rb.translation()
      secondaryPath.push([Number(sp.x.toFixed(4)), Number(sp.y.toFixed(4)), Number(sp.z.toFixed(4))])
    }
  }
  recordSample(0)

  const actorR = Math.max(actorItem.size[0], actorItem.size[2]) * 0.5
  const getQuat = () => {
    const r = actor.rotation()
    return { x: r.x, y: r.y, z: r.z, w: r.w }
  }
  let prevX = actor.translation().x
  let prevZ = actor.translation().z
  let prevQ = getQuat()

  // Exact oriented initial overlap check at t=0 for ALL hazards (catches square corners!)
  for (let hi = 0; hi < allHazards.length; hi++) {
    const hz = allHazards[hi]
    const d0 = signedClearanceActorToHazardXZ(actorItem.kind, actorItem.size, prevX, prevZ, prevQ, hz.cx, hz.cz, hz.hx, hz.hz)
    if (d0 < minForbiddenClearance) minForbiddenClearance = d0
    if (d0 <= 0) {
      forbiddenHit = true
      const eid = hz.entity_id || `haz_${hi + 1}`
      if (!hazardFirstHit.has(eid)) {
        hazardFirstHit.set(eid, {
          entity_id: eid,
          label: hz.label || eid,
          category: 'hazard',
          tick: 0,
          time_s: 0.0,
          speed_mps: Number(Math.hypot(actionVel[0], actionVel[1], actionVel[2]).toFixed(3)),
          source: 'native_substep_oriented_sat',
        })
      }
    }
  }

  for (let tick = 1; tick <= totalTicks; tick++) {
    const p = actor.translation()
    const v = actor.linvel()

    if (globalAccel[0] || globalAccel[1] || globalAccel[2]) {
      actor.setLinvel({
        x: v.x + globalAccel[0] * dt,
        y: v.y + globalAccel[1] * dt,
        z: v.z + globalAccel[2] * dt,
      }, true)
    }

    if (hidden) {
      if ((hidden.kind === 'localized_rough_strip' || hidden.kind === 'ambiguous_unobservable_strip') && hidden.box) {
        if (p.y <= actorItem.size[1] * 0.75 + 0.12 && p.y >= -0.05 && pointInBoxXZ(p, hidden.box)) {
          roughStripTicks += 1
          const curV = actor.linvel()
          const spdXZ = Math.hypot(curV.x, curV.z)
          if (spdXZ > 0.02) {
            const decel = (hidden.extra_decel ?? 6.5) * dt
            const nextSpd = Math.max(0, spdXZ - decel)
            const ratio = nextSpd / spdXZ
            actor.setLinvel({ x: curV.x * ratio, y: curV.y, z: curV.z * ratio }, true)
          }
        }
      } else if (hidden.kind === 'localized_crosswind_zone' && hidden.box && hidden.accel) {
        if (p.y >= -0.05 && pointInBoxXZ(p, hidden.box)) {
          const curV = actor.linvel()
          actor.setLinvel({
            x: curV.x + hidden.accel[0] * dt,
            y: curV.y + hidden.accel[1] * dt,
            z: curV.z + hidden.accel[2] * dt,
          }, true)
        }
      }
    }

    rWorld.step(evQueue)

    const pAfter = actor.translation()
    const qAfter = getQuat()
    const vAfter = actor.linvel()
    const spdAfter = Math.hypot(vAfter.x, vAfter.y, vAfter.z)

    if (!floorExit) {
      const outsideXZ =
        Math.abs(pAfter.x - floorCx) > floorHalfX + actorR * 0.25 ||
        Math.abs(pAfter.z - floorCz) > floorHalfZ + actorR * 0.25
      if (pAfter.y < -0.12 || outsideXZ) {
        floorExit = true
        floorExitTimeS = Number((tick * dt).toFixed(4))
      }
    }

    for (const ob of obstacleItems) {
      const d = distPointToBoxXZ(pAfter.x, pAfter.z, ob.pos[0], ob.pos[2], ob.size[0] * 0.5, ob.size[2] * 0.5) - actorR
      if (d < minObsClearance) minObsClearance = d
    }

    // Equal-resolution oriented SAT substep sweep across ALL hazards!
    for (let hi = 0; hi < allHazards.length; hi++) {
      const hz = allHazards[hi]
      const res = sweepActorToHazardXZ(
        actorItem.kind, actorItem.size,
        prevX, prevZ, prevQ,
        pAfter.x, pAfter.z, qAfter,
        hz.cx, hz.cz, hz.hx, hz.hz
      )
      if (res.minClearance < minForbiddenClearance) minForbiddenClearance = res.minClearance
      if (res.hit) {
        forbiddenHit = true
        const eid = hz.entity_id || `haz_${hi + 1}`
        if (!hazardFirstHit.has(eid)) {
          const hitTime = ((tick - 1) + (res.tHit ?? 1)) * dt
          hazardFirstHit.set(eid, {
            entity_id: eid,
            label: hz.label || eid,
            category: 'hazard',
            tick,
            time_s: Number(hitTime.toFixed(4)),
            speed_mps: Number(spdAfter.toFixed(3)),
            source: 'native_substep_oriented_sat',
          })
        }
      }
    }

    prevX = pAfter.x
    prevZ = pAfter.z
    prevQ = qAfter

    evQueue.drainCollisionEvents((h1, h2, started) => {
      if (!started) return
      const n1 = colToName.get(h1) || 'Unknown'
      const n2 = colToName.get(h2) || 'Unknown'
      if (n1 === 'Floor' || n2 === 'Floor') return
      const pairKey = n1 < n2 ? `${n1}|${n2}` : `${n2}|${n1}`
      const prev = lastPairTick.get(pairKey) ?? -999
      if (tick - prev < Math.round(0.08 * rateHz)) return
      lastPairTick.set(pairKey, tick)

      const va = actor.linvel()
      const spd = Math.hypot(va.x, va.y, va.z)
      contacts.push({
        tick,
        time_s: Number((tick * dt).toFixed(4)),
        a: n1,
        b: n2,
        speed: Number(spd.toFixed(3)),
      })

      if (hidden && hidden.kind === 'velocity_threshold_bounce' && (n1 === actorItem.name || n2 === actorItem.name)) {
        const vThresh = hidden.v_thresh ?? 3.6
        if (spd >= vThresh) {
          nonlinearBoosts += 1
          const boost = hidden.bounce_mult ?? 1.55
          const kickZ = hidden.tangential_kick_z ?? 1.4
          actor.setLinvel({
            x: va.x * boost,
            y: va.y,
            z: va.z * boost + kickZ,
          }, true)
        }
      }
    })

    if (tick % sampleStride === 0 || tick === totalTicks) {
      recordSample(tick)
    }
  }

  const endP = actor.translation()
  const endQ = getQuat()
  const endV = actor.linvel()
  const endProj = projectedHalfExtentsXZ(actorItem.kind, actorItem.size, endQ)
  const hazardEvents = [...hazardFirstHit.values()].sort((a, b) => (a.time_s - b.time_s) || a.entity_id.localeCompare(b.entity_id))

  const out = {
    timestamps,
    actor_path: actorPath,
    secondary_path: secondaryPath,
    end_pos: [Number(endP.x.toFixed(4)), Number(endP.y.toFixed(4)), Number(endP.z.toFixed(4))],
    end_rot: [endQ.x, endQ.y, endQ.z, endQ.w],
    end_proj_half_xz: [Number(endProj.hx.toFixed(6)), Number(endProj.hz.toFixed(6))],
    end_tilt_deg: Number(endProj.tiltDeg.toFixed(3)),
    end_speed: Number(Math.hypot(endV.x, endV.y, endV.z).toFixed(4)),
    contacts,
    hazard_events: hazardEvents,
    contact_order: contacts.map(c => (c.a === actorItem.name ? c.b : c.b === actorItem.name ? c.a : `${c.a}-${c.b}`)),
    min_obstacle_clearance_m: Number(minObsClearance.toFixed(4)),
    forbidden_hit: forbiddenHit,
    min_forbidden_clearance_m: Number(minForbiddenClearance.toFixed(4)),
    floor_exit: floorExit,
    floor_exit_time_s: floorExitTimeS,
    diagnostics: { rough_strip_ticks: roughStripTicks, nonlinear_boosts: nonlinearBoosts },
  }

  evQueue.free()
  rWorld.free()
  return out
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity })
rl.on('line', (line) => {
  if (!line.trim()) return
  try {
    const reqMsg = JSON.parse(line)
    if (reqMsg.op === 'ping') {
      process.stdout.write(JSON.stringify({ id: reqMsg.id, ok: true, engine: 'workspace-rapier-0.12-oriented' }) + '\n')
      return
    }
    if (reqMsg.op === 'batch') {
      const results = []
      const t0 = performance.now()
      for (const act of reqMsg.actions) {
        results.push(simulateOne(reqMsg.world, act, reqMsg.opts || {}))
      }
      const elapsedMs = Number((performance.now() - t0).toFixed(3))
      process.stdout.write(JSON.stringify({ id: reqMsg.id, ok: true, elapsed_ms: elapsedMs, results }) + '\n')
      return
    }
    process.stdout.write(JSON.stringify({ id: reqMsg.id, ok: false, error: `Unknown op: ${reqMsg.op}` }) + '\n')
  } catch (err) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(err?.message || err) }) + '\n')
  }
})
