// Persistent Node + Rapier 3D native simulation worker for Track B tabletop domain.
// Communicates via newline-delimited JSON on stdin/stdout (zero per-call startup overhead).
// Supports dynamic non-sphere shapes (Box, Cylinder, Ball), movable secondary objects,
// static obstacles, forbidden hazard zones, localized rough strips, nonlinear velocity-threshold
// contact impulses, localized crosswind bands, hidden/shifted obstacles, contact-order logging,
// and 120 / 240 Hz verification.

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

  // Floor collider
  const floorBody = rWorld.createRigidBody(R.RigidBodyDesc.fixed().setTranslation(0, -0.05, 0))
  const floorCol = rWorld.createCollider(
    R.ColliderDesc.cuboid(30, 0.05, 30).setFriction(floorFric).setRestitution(floorBounce),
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
  const forbidden = worldSpec.forbidden_zone || null // { cx, cz, hx, hz }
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

  for (let tick = 1; tick <= totalTicks; tick++) {
    const p = actor.translation()
    const v = actor.linvel()

    // Global fitted/world acceleration
    if (globalAccel[0] || globalAccel[1] || globalAccel[2]) {
      actor.setLinvel({
        x: v.x + globalAccel[0] * dt,
        y: v.y + globalAccel[1] * dt,
        z: v.z + globalAccel[2] * dt,
      }, true)
    }

    // Hidden continuous spatial mechanisms (ONLY present inside evaluator's privileged truth!)
    if (hidden) {
      if ((hidden.kind === 'localized_rough_strip' || hidden.kind === 'ambiguous_unobservable_strip') && hidden.box) {
        if (p.y <= actorItem.size[1] * 0.75 + 0.12 && pointInBoxXZ(p, hidden.box)) {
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
        if (pointInBoxXZ(p, hidden.box)) {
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
    // Track minimum clearances to static obstacles and forbidden zone
    for (const ob of obstacleItems) {
      const d = distPointToBoxXZ(pAfter.x, pAfter.z, ob.pos[0], ob.pos[2], ob.size[0] * 0.5, ob.size[2] * 0.5) - actorR
      if (d < minObsClearance) minObsClearance = d
    }
    if (forbidden) {
      const df = distPointToBoxXZ(pAfter.x, pAfter.z, forbidden.cx, forbidden.cz, forbidden.hx, forbidden.hz) - actorR
      if (df < minForbiddenClearance) minForbiddenClearance = df
      if (df <= 0) forbiddenHit = true
    }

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

      // Hidden nonlinear velocity-threshold contact response!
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
  const out = {
    timestamps,
    actor_path: actorPath,
    secondary_path: secondaryPath,
    end_pos: [Number(endP.x.toFixed(4)), Number(endP.y.toFixed(4)), Number(endP.z.toFixed(4))],
    end_speed: Number(Math.hypot(endV.x, endV.y, endV.z).toFixed(4)),
    contacts,
    contact_order: contacts.map(c => (c.a === actorItem.name ? c.b : c.b === actorItem.name ? c.a : `${c.a}-${c.b}`)),
    min_obstacle_clearance_m: Number(minObsClearance.toFixed(4)),
    forbidden_hit: forbiddenHit,
    min_forbidden_clearance_m: Number(minForbiddenClearance.toFixed(4)),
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
      process.stdout.write(JSON.stringify({ id: reqMsg.id, ok: true, engine: 'rapier-0.12' }) + '\n')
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
