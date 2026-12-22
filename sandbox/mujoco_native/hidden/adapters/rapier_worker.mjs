// Minimal persistent Rapier 3D WASM worker for the engine-agnostic World contract (Task 0).
// Loads real sandbox .afterimage editor scenes with exact physics.js solver settings (120 Hz).
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import R from '@dimforge/rapier3d-compat'

await R.init()

function eulerToQuat([rx = 0, ry = 0, rz = 0]) {
  const rad = Math.PI / 180
  const cx = Math.cos(rx * rad / 2), sx = Math.sin(rx * rad / 2)
  const cy = Math.cos(ry * rad / 2), sy = Math.sin(ry * rad / 2)
  const cz = Math.cos(rz * rad / 2), sz = Math.sin(rz * rad / 2)
  return {
    x: sx * cy * cz + cx * sy * sz,
    y: cx * sy * cz - sx * cy * sz,
    z: cx * cy * sz + sx * sy * cz,
    w: cx * cy * cz - sx * sy * sz,
  }
}

function makeCollider(item) {
  const [w, h, d] = item.size
  switch (item.kind) {
    case 'Ball': return R.ColliderDesc.ball(w / 2)
    case 'Cylinder': return R.ColliderDesc.cylinder(h / 2, w / 2)
    case 'Cone': return R.ColliderDesc.cone(h / 2, w / 2)
    case 'Ramp': {
      const corners = []
      for (const z of [-d / 2, d / 2]) corners.push(-w / 2, -h / 2, z, -w / 2, h / 2, z, w / 2, -h / 2, z)
      return R.ColliderDesc.convexHull(new Float32Array(corners))
    }
    default: return R.ColliderDesc.cuboid(w / 2, h / 2, d / 2)
  }
}

let scene = null
let world = null
let bodies = []
let handleToIndex = new Map()
let eventQueue = null
let stepCount = 0
let launchIdx = 0

function buildWorld() {
  if (world) { world.free(); world = null }
  if (eventQueue) { eventQueue.free(); eventQueue = null }
  world = new R.World({ x: 0, y: -scene.gravity, z: 0 })
  const p = world.integrationParameters
  world.timestep = 1 / 120
  p.numSolverIterations = 2
  p.numInternalPgsIterations = 4
  p.allowedLinearError = 0
  p.predictionDistance = 0.0001
  eventQueue = new R.EventQueue(true)
  bodies = []
  handleToIndex = new Map()
  if (scene.floor) {
    const fc = world.createCollider(R.ColliderDesc.cuboid(500, 0.10, 500).setTranslation(0, -0.10, 0).setFriction(0.65))
    handleToIndex.set(fc.handle, -1)
  }
  for (let i = 0; i < scene.items.length; i++) {
    const item = scene.items[i]
    const desc = item.dynamic ? R.RigidBodyDesc.dynamic() : R.RigidBodyDesc.fixed()
    desc.setTranslation(...item.pos).setRotation(eulerToQuat(item.rot || [0, 0, 0]))
    if (item.dynamic) desc.setCcdEnabled(true).setLinvel(...(item.vel || [0, 0, 0])).setAngularDamping(0.08)
    const body = world.createRigidBody(desc)
    const shape = makeCollider(item)
      .setMass(item.mass ?? 1)
      .setFriction(item.friction ?? 0.5)
      .setRestitution(item.bounce ?? 0.2)
      .setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    const col = world.createCollider(shape, body)
    handleToIndex.set(col.handle, i)
    bodies.push({ item, body, col })
  }
  stepCount = 0
}

function observe(contacts = []) {
  const positions = []
  const velocities = []
  for (const b of bodies) {
    const t = b.body.translation()
    const v = b.body.linvel()
    positions.push([t.x, t.y, t.z])
    velocities.push([v.x, v.y, v.z])
  }
  return {
    step: stepCount,
    t: stepCount / 120,
    positions,
    velocities,
    contacts,
    names: bodies.map(b => b.item.name),
  }
}

const rl = createInterface({ input: process.stdin })
rl.on('line', line => {
  if (!line.trim()) return
  try {
    const req = JSON.parse(line)
    if (req.op === 'load') {
      const raw = JSON.parse(readFileSync(req.path, 'utf8'))
      scene = raw.scene || raw
      launchIdx = req.launch_idx ?? scene.items.findIndex(it => it.dynamic)
      if (launchIdx < 0) launchIdx = 0
      buildWorld()
      process.stdout.write(JSON.stringify({ ok: true, obs: observe(), launch_idx: launchIdx }) + '\n')
    } else if (req.op === 'reset') {
      buildWorld()
      process.stdout.write(JSON.stringify({ ok: true, obs: observe() }) + '\n')
    } else if (req.op === 'act') {
      const [vx, vy, vz] = req.action
      if (req.set_vel !== false && stepCount === 0) {
        bodies[launchIdx].body.setLinvel({ x: vx, y: vy, z: vz }, true)
      }
      const steps = req.steps || 1
      const hits = []
      const seen = new Set()
      for (let k = 0; k < steps; k++) {
        world.step(eventQueue)
        stepCount++
        eventQueue.drainCollisionEvents((h1, h2, started) => {
          if (!started) return
          const a = handleToIndex.get(h1)
          const b = handleToIndex.get(h2)
          if (a === undefined || b === undefined || a < 0 || b < 0) return
          const key = a < b ? `${a}:${b}` : `${b}:${a}`
          if (!seen.has(key)) { seen.add(key); hits.push([Math.min(a, b), Math.max(a, b)]) }
        })
      }
      process.stdout.write(JSON.stringify({ ok: true, obs: observe(hits) }) + '\n')
    } else if (req.op === 'observe') {
      process.stdout.write(JSON.stringify({ ok: true, obs: observe() }) + '\n')
    } else if (req.op === 'save') {
      const snap = Array.from(world.takeSnapshot())
      process.stdout.write(JSON.stringify({ ok: true, snap, step: stepCount }) + '\n')
    } else if (req.op === 'restore') {
      if (world) world.free()
      world = R.World.restoreSnapshot(new Uint8Array(req.snap))
      stepCount = req.step
      // Rebuild body handles by iterating in order
      bodies = bodies.map((b, idx) => ({ ...b, body: world.getRigidBody(b.body.handle) }))
      process.stdout.write(JSON.stringify({ ok: true, obs: observe() }) + '\n')
    } else {
      process.stdout.write(JSON.stringify({ error: `Unknown op ${req.op}` }) + '\n')
    }
  } catch (err) {
    process.stdout.write(JSON.stringify({ error: String(err && err.stack || err) }) + '\n')
  }
})
