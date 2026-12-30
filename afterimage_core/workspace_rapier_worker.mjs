// Dedicated persistent Node + Rapier 3D native simulation worker for Unified Workspace.
// Leaves frozen track_b/rapier_worker.mjs completely untouched while fixing:
//   1. Exact physical finite floor slab matching floor_size_xz / floor_center_xz (objects leaving
//      the slab fall off the edge and set floor_exit = true).
//   2. Equal-resolution continuous swept segment-to-box hazard checks at EVERY physics substep
//      (120 Hz and 240 Hz) across ALL hazards regardless of entity ID or list order.
//   3. Arbitrary static obstacle & hazard counts (no 24/8 caps).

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

function pointInBoxXZ(p, box) {
  return p.x >= box[0] && p.x <= box[1] && p.z >= box[2] && p.z <= box[3]
}

function distPointToBoxXZ(px, pz, cx, cz, hx, hz) {
  const dx = Math.max(0, Math.abs(px - cx) - hx)
  const dz = Math.max(0, Math.abs(pz - cz) - hz)
  return Math.hypot(dx, dz)
}

/**
 * Exact continuous distance & earliest hit fraction t in [0, 1] between 2D segment (x0,z0)->(x1,z1)
 * and axis-aligned box [cx-hx, cx+hx] x [cz-hz, cz+hz] expanded by circle radius actorR.
 */
function sweepSegmentToBoxXZ(x0, z0, x1, z1, cx, cz, hx, hz, actorR) {
  const minX = cx - hx, maxX = cx + hx
  const minZ = cz - hz, maxZ = cz + hz

  // Fast AABB reject on expanded bounding box
  const segMinX = Math.min(x0, x1), segMaxX = Math.max(x0, x1)
  const segMinZ = Math.min(z0, z1), segMaxZ = Math.max(z0, z1)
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
    const corners = [
      [minX, minZ], [minX, maxZ], [maxX, minZ], [maxX, maxZ],
    ]
    for (const [qx, qz] of corners) {
      const tc = ((qx - x0) * dx + (qz - z0) * dz) / len2
      if (tc > 0 && tc < 1) candT.push(tc)
    }
  }

  let bestD = Infinity
  let bestT = 0
  for (const t of candT) {
    const d = distPointToBoxXZ(x0 + dx * t, z0 + dz * t, cx, cz, hx, hz) - actorR
    if (d < bestD) {
      bestD = d
      bestT = t
    }
  }

  if (bestD > 0) {
    return { hit: false, minClearance: bestD, tHit: null }
  }
  // Quick check: if already intersecting at t=0
  if (distPointToBoxXZ(x0, z0, cx, cz, hx, hz) - actorR <= 0) {
    return { hit: true, minClearance: bestD, tHit: 0 }
  }
  // Convexity of distPointToBoxXZ along segment guarantees monotone entry on [0, bestT]
  let lo = 0, hi = bestT
  for (let i = 0; i < 14; i++) {
    const mid = 0.5 * (lo + hi)
    const dm = distPointToBoxXZ(x0 + dx * mid, z0 + dz * mid, cx, cz, hx, hz) - actorR
    if (dm <= 0) hi = mid
    else lo = mid
  }
  return { hit: true, minClearance: bestD, tHit: hi }
}

function simulateOne(worldSpec, actionVel, opts = {}) {
  const rateHz = opts.rate_hz || 120
  const seconds = opts.seconds || worldSpec.seconds || 2.5
  const dt = 1 / rateHz
  const totalTicks = Math.round(seconds * rateHz)
  const sampleStride = Math.max(1, Math.round(rateHz / 30)) // 30 Hz trajectory output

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

  // Exact physical finite floor slab matching visible floor dimensions!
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
  // Normalize ALL hazards equally (never privilege sorted first hazard!)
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
  let prevX = actor.translation().x
  let prevZ = actor.translation().z

  // Check initial overlap at t=0 for all hazards
  for (let hi = 0; hi < allHazards.length; hi++) {
    const hz = allHazards[hi]
    const d0 = distPointToBoxXZ(prevX, prevZ, hz.cx, hz.cz, hz.hx, hz.hz) - actorR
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
          source: 'native_substep_segment',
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
    const vAfter = actor.linvel()
    const spdAfter = Math.hypot(vAfter.x, vAfter.y, vAfter.z)

    // Finite physical floor boundary check (actor fell off slab or exited slab XZ footprint)
    if (!floorExit) {
      const outsideXZ =
        Math.abs(pAfter.x - floorCx) > floorHalfX + actorR * 0.25 ||
        Math.abs(pAfter.z - floorCz) > floorHalfZ + actorR * 0.25
      if (pAfter.y < -0.12 || outsideXZ) {
        floorExit = true
        floorExitTimeS = Number((tick * dt).toFixed(4))
      }
    }

    // Track minimum clearances to static obstacles
    for (const ob of obstacleItems) {
      const d = distPointToBoxXZ(pAfter.x, pAfter.z, ob.pos[0], ob.pos[2], ob.size[0] * 0.5, ob.size[2] * 0.5) - actorR
      if (d < minObsClearance) minObsClearance = d
    }

    // Equal-resolution continuous segment check for EVERY hazard on EVERY physics substep!
    for (let hi = 0; hi < allHazards.length; hi++) {
      const hz = allHazards[hi]
      const res = sweepSegmentToBoxXZ(prevX, prevZ, pAfter.x, pAfter.z, hz.cx, hz.cz, hz.hx, hz.hz, actorR)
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
            source: 'native_substep_segment',
          })
        }
      }
    }

    prevX = pAfter.x
    prevZ = pAfter.z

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
  const endV = actor.linvel()
  const hazardEvents = [...hazardFirstHit.values()].sort((a, b) => (a.time_s - b.time_s) || a.entity_id.localeCompare(b.entity_id))

  const out = {
    timestamps,
    actor_path: actorPath,
    secondary_path: secondaryPath,
    end_pos: [Number(endP.x.toFixed(4)), Number(endP.y.toFixed(4)), Number(endP.z.toFixed(4))],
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
      process.stdout.write(JSON.stringify({ id: reqMsg.id, ok: true, engine: 'workspace-rapier-0.12' }) + '\n')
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
