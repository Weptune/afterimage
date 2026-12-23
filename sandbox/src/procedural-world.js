// Seeded, composable procedural world engine for Afterimage.
// Compiles validated JSON blueprints (or structured procedural prompts) into
// editable, deterministic 3D Rapier worlds with rooms, corridors, mazes, terrain,
// roads, bridges, tunnels, articulated joints, wind/boost fields, and moving obstacles.
import { Euler, Quaternion, Vector3 } from 'three'
import { make, sample } from './world.js'
import { emptySystems } from './systems.js'
import { validate } from './document.js'
import { compileScenario } from './scenario.js'
import { emptyContext } from './context.js'

export const BLUEPRINT_FORMAT = 'afterimage-blueprint'
export const BLUEPRINT_VERSION = 1

export const COLORS = {
  red: '#df3e36', orange: '#fb782d', yellow: '#efbf36', gold: '#e5a823',
  green: '#43aa5b', teal: '#15a79c', blue: '#4168e0', purple: '#9453d4',
  pink: '#e9539d', black: '#292b31', gray: '#797c86', white: '#f6f6f3',
}

const ARCH = {
  wall: '#d8d5cd',
  trim: '#5d6775',
  dark: '#383e48',
  road: '#3b4049',
  curb: '#d4d1c9',
  curbRed: '#c84b28',
  terrainA: '#8ea37a',
  terrainB: '#81976e',
  bridge: '#5a6678',
  rail: '#e0a93b',
  gate: '#d96b27',
  patrol: '#df3e36',
  goalie: '#158f86',
  paddle: '#3767e6',
  wind: '#4ea8de',
  boost: '#2db37a',
}

const fail = msg => { throw Error(msg) }

// Deterministic 32-bit PRNG (Mulberry32) so identical (blueprint, seed) produces identical worlds.
export function rng(seed = 1) {
  let a = (Math.trunc(Number(seed) || 1) >>> 0) || 1
  return () => {
    a = (a + 0x6D2B79F5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x))
const round4 = x => Math.round(x * 1e4) / 1e4
const quatOf = rot => new Quaternion().setFromEuler(new Euler(...rot.map(d => d * Math.PI / 180), 'XYZ'))

function localAnchor(body, worldPt) {
  return new Vector3(...worldPt)
    .sub(new Vector3(...body.pos))
    .applyQuaternion(quatOf(body.rot).invert())
    .toArray()
    .map(round4)
}

function makeHinge(id, a, b, worldPivot, axisVec) {
  return {
    id,
    type: 'hinge',
    a: a.id,
    b: b.id,
    anchorA: localAnchor(a, worldPivot),
    anchorB: localAnchor(b, worldPivot),
    axis: axisVec,
  }
}

const VALID_ENVS = new Set([
  'open', 'room', 'rooms', 'corridor', 'maze', 'hills', 'valley', 'terrain',
  'road', 'curved_road', 'bridge', 'tunnel',
])

const VALID_FEATURES = new Set([
  'wall', 'pillar', 'ramp', 'arch', 'bridge', 'tunnel', 'dominoes', 'tower',
  'pendulum', 'gate', 'seesaw', 'windmill', 'patrol', 'goalie', 'wind',
  'updraft', 'boost', 'target', 'ball', 'box', 'cylinder',
])

export function validateBlueprint(bp) {
  if (!bp || typeof bp !== 'object') fail('Blueprint must be a JSON object.')
  if (bp.format !== BLUEPRINT_FORMAT || bp.version !== BLUEPRINT_VERSION)
    fail(`Unsupported blueprint format. Expected format="${BLUEPRINT_FORMAT}" and version=${BLUEPRINT_VERSION}.`)
  const seed = bp.seed ?? 1
  if (!Number.isInteger(seed) || seed < 1 || seed > 999999) fail('Seed must be an integer between 1 and 999,999.')
  const gravity = bp.gravity ?? 9.81
  if (!Number.isFinite(gravity) || gravity < 0 || gravity > 30) fail('Gravity must be between 0 and 30 m/s².')
  const env = bp.environment ?? { kind: 'open' }
  if (!env || typeof env !== 'object' || !VALID_ENVS.has(env.kind))
    fail(`Unknown environment kind "${env?.kind}". Use one of: ${[...VALID_ENVS].join(', ')}.`)
  if (bp.features !== undefined && !Array.isArray(bp.features)) fail('Blueprint features must be a list.')
  for (const f of bp.features ?? []) {
    if (!f || typeof f !== 'object' || !VALID_FEATURES.has(f.kind))
      fail(`Unknown feature kind "${f?.kind}".`)
  }
  return bp
}

// Compute the continuous ground profile (y, z, slopeDeg, yawDeg) along the world spine x in [-L/2, +L/2].
function createSpine(env, rand) {
  const length = clamp(Number(env.length) || 14, 8, 36)
  const width = clamp(Number(env.width) || 6.4, 3.6, 16)
  const halfL = length / 2
  const hillH = clamp(Number(env.hillHeight) || 1.15, 0.3, 3.5)
  const phase = (rand() - 0.5) * 0.65
  const curveSign = rand() < 0.5 ? 1 : -1
  const curveAmp = clamp(Number(env.curve) || 1.75, 0.4, 4.5) * curveSign
  const deckH = clamp(Number(env.deckHeight) || 1.35, 0.6, 3.2)

  function groundY(x) {
    const u = clamp((x + halfL) / length, 0, 1)
    if (env.kind === 'hills') {
      // Smooth double-hump rolling terrain, flat at start & finish pads
      const envMask = Math.sin(Math.PI * u) ** 1.4
      return round4(0.18 + hillH * envMask * (0.55 + 0.45 * Math.sin(2.5 * Math.PI * u + phase)))
    }
    if (env.kind === 'valley') {
      const dip = Math.sin(Math.PI * u) ** 1.6
      return round4(0.18 + hillH * (1 - 0.85 * dip))
    }
    if (env.kind === 'terrain') {
      const envMask = Math.sin(Math.PI * u) ** 1.2
      return round4(0.18 + hillH * envMask * (0.5 + 0.35 * Math.sin(2 * Math.PI * u + phase) + 0.2 * Math.cos(4 * Math.PI * u - phase)))
    }
    if (env.kind === 'bridge') {
      return round4(deckH)
    }
    if (env.kind === 'road' || env.kind === 'curved_road') {
      return 0.14
    }
    return 0
  }

  function centerZ(x) {
    const u = clamp((x + halfL) / length, 0, 1)
    if (env.kind === 'curved_road') {
      return round4(curveAmp * Math.sin(Math.PI * u))
    }
    return 0
  }

  return { length, width, halfL, hillH, deckH, curveAmp, groundY, centerZ }
}

export function compileBlueprint(rawBlueprint, seedOverride) {
  const bp = structuredClone(rawBlueprint)
  if (seedOverride !== undefined) bp.seed = Math.max(1, Math.min(999999, Math.trunc(Number(seedOverride) || 1)))
  validateBlueprint(bp)

  const seed = bp.seed ?? 1
  const rand = rng(seed)
  const env = bp.environment ?? { kind: 'open' }
  const spine = createSpine(env, rand)
  const world = { ...sample('empty'), gravity: bp.gravity ?? 9.81, floor: true, systems: emptySystems() }
  const items = world.items
  let idSeq = 0
  const nextId = (prefix = 'p') => `${prefix}-${++idSeq}`
  const add = (kind, pos, opts = {}) => {
    const o = make(kind, pos.map(round4), { id: nextId('b'), dynamic: false, ...opts })
    items.push(o)
    return o
  }

  const wallH = clamp(Number(env.wallHeight) || 2.5, 1.2, 5.0)
  const wallT = 0.28
  const halfW = spine.width / 2
  const halfL = spine.halfL

  // --- 1. Build base architectural / terrain / road environment ---
  if (env.kind === 'room' || env.kind === 'rooms') {
    const nPartitions = env.kind === 'rooms' ? 2 : 1
    // Outer perimeter walls (back, front, left, right)
    add('Box', [-halfL, wallH / 2, 0], { name: 'Back wall', size: [wallT, wallH, spine.width + wallT], color: ARCH.wall })
    add('Box', [halfL, wallH / 2, 0], { name: 'End wall', size: [wallT, wallH, spine.width + wallT], color: ARCH.wall })
    for (const side of [-1, 1]) {
      add('Box', [0, wallH / 2, side * halfW], {
        name: side < 0 ? 'Left wall' : 'Right wall',
        size: [spine.length, wallH, wallT],
        color: ARCH.wall,
      })
    }
    // Interior doorway partitions with seeded doorway openings + header lintel
    const doorW = clamp(Number(env.doorWidth) || 2.35, 1.4, spine.width - 1.2)
    const doorH = clamp(wallH * 0.72, 1.5, wallH - 0.35)
    for (let p = 0; p < nPartitions; p++) {
      const px = nPartitions === 1 ? (rand() - 0.5) * 1.2 : (-halfL + spine.length * ((p + 1) / (nPartitions + 1)))
      const maxShift = Math.max(0, halfW - doorW / 2 - 0.55)
      const doorZ = round4((rand() * 2 - 1) * maxShift * (p % 2 === 0 ? 1 : -1))
      const leftSpan = (doorZ - doorW / 2) - (-halfW + wallT / 2)
      const rightSpan = (halfW - wallT / 2) - (doorZ + doorW / 2)
      if (leftSpan > 0.2) {
        add('Box', [px, wallH / 2, -halfW + wallT / 2 + leftSpan / 2], {
          name: `Doorway wall ${p * 2 + 1}`,
          size: [wallT, wallH, leftSpan],
          color: ARCH.trim,
        })
      }
      if (rightSpan > 0.2) {
        add('Box', [px, wallH / 2, halfW - wallT / 2 - rightSpan / 2], {
          name: `Doorway wall ${p * 2 + 2}`,
          size: [wallT, wallH, rightSpan],
          color: ARCH.trim,
        })
      }
      const lintelH = wallH - doorH
      if (lintelH > 0.15) {
        add('Box', [px, doorH + lintelH / 2, doorZ], {
          name: `Doorway header ${p + 1}`,
          size: [wallT, lintelH, doorW],
          color: ARCH.trim,
        })
      }
      // Subtle threshold accent strip on floor
      add('Box', [px, 0.015, doorZ], {
        name: `Threshold ${p + 1}`,
        size: [0.34, 0.03, doorW - 0.06],
        color: ARCH.rail,
      })
    }
  } else if (env.kind === 'corridor' || env.kind === 'maze') {
    const cWallH = clamp(Number(env.wallHeight) || 2.0, 1.1, 4.0)
    // Side walls + far end wall (angled corner banks in maze mode)
    for (const side of [-1, 1]) {
      add('Box', [0, cWallH / 2, side * halfW], {
        name: side < 0 ? 'Left corridor wall' : 'Right corridor wall',
        size: [spine.length, cWallH, wallT],
        color: ARCH.wall,
        bounce: 0.72,
        friction: 0.12,
      })
    }
    add('Box', [halfL, cWallH / 2, 0], {
      name: 'End wall',
      size: [wallT, cWallH, spine.width + wallT],
      color: ARCH.wall,
      bounce: 0.72,
    })
    const nBaffles = env.baffles !== undefined ? clamp(Number(env.baffles), 0, 5) : (env.kind === 'maze' ? 3 : 2)
    const startSide = rand() < 0.5 ? -1 : 1
    for (let i = 0; i < nBaffles; i++) {
      const bx = -halfL + spine.length * (0.28 + (i + 0.5) * (0.50 / nBaffles))
      const side = i % 2 === 0 ? startSide : -startSide
      // Guarantee >= 2.55 m clear gap so every maze/corridor has a verifiable open route
      const gapW = clamp(2.55 + rand() * 0.55, 2.55, spine.width * 0.62)
      const bLen = Math.max(0.8, spine.width - wallT - gapW)
      const bz = side * (halfW - wallT / 2 - bLen / 2)
      add('Box', [bx, cWallH / 2, bz], {
        name: `Baffle ${i + 1}`,
        size: [wallT, cWallH, bLen],
        color: ARCH.trim,
        bounce: 0.75,
        friction: 0.1,
      })
      if (env.kind === 'maze') {
        // Angled corner bumper opposite the baffle opening to reward clean bank shots
        add('Box', [bx, cWallH * 0.42, -side * (halfW - 0.52)], {
          name: `Corner bank ${i + 1}`,
          size: [1.05, cWallH * 0.84, 0.22],
          rot: [0, side * 32, 0],
          color: ARCH.rail,
          bounce: 0.82,
          friction: 0.08,
        })
      }
    }
  } else if (env.kind === 'hills' || env.kind === 'valley' || env.kind === 'terrain') {
    const segs = 12
    const dx = spine.length / segs
    const slabH = 0.22
    for (let i = 0; i < segs; i++) {
      const x0 = -halfL + i * dx
      const x1 = x0 + dx
      const y0 = spine.groundY(x0)
      const y1 = spine.groundY(x1)
      const segLen = Math.hypot(dx, y1 - y0) + 0.06
      const slopeDeg = Math.atan2(y1 - y0, dx) * 180 / Math.PI
      const mx = (x0 + x1) / 2
      const my = (y0 + y1) / 2 - slabH / 2
      add('Box', [mx, Math.max(slabH / 2, my), 0], {
        name: `Terrain ${i + 1}`,
        size: [segLen, slabH, spine.width],
        rot: [0, 0, slopeDeg],
        color: i % 2 === 0 ? ARCH.terrainA : ARCH.terrainB,
        friction: 0.35,
        bounce: 0.25,
      })
      // Subtle low terrain curbs so rolling shots stay on course
      for (const side of [-1, 1]) {
        add('Box', [mx, Math.max(0.2, (y0 + y1) / 2 + 0.14), side * (halfW + 0.12)], {
          name: `Berm ${i + 1}${side < 0 ? 'L' : 'R'}`,
          size: [segLen, 0.32, 0.22],
          rot: [0, 0, slopeDeg],
          color: ARCH.trim,
          bounce: 0.6,
        })
      }
    }
  } else if (env.kind === 'road' || env.kind === 'curved_road') {
    const segs = env.kind === 'curved_road' ? 10 : 6
    const dx = spine.length / segs
    const roadW = clamp(spine.width * 0.72, 3.2, 7.5)
    for (let i = 0; i < segs; i++) {
      const x0 = -halfL + i * dx
      const x1 = x0 + dx
      const z0 = spine.centerZ(x0)
      const z1 = spine.centerZ(x1)
      const segLen = Math.hypot(dx, z1 - z0) + 0.12
      const yawDeg = -Math.atan2(z1 - z0, dx) * 180 / Math.PI
      const mx = (x0 + x1) / 2
      const mz = (z0 + z1) / 2
      add('Box', [mx, 0.07, mz], {
        name: `Road ${i + 1}`,
        size: [segLen, 0.14, roadW],
        rot: [0, yawDeg, 0],
        color: ARCH.road,
        friction: 0.32,
        bounce: 0.22,
        ...(i === 1 || i === segs - 2 ? { detail: 'track' } : {}),
      })
      // Guardrails along both road edges (offset perpendicular to road heading)
      const radYaw = yawDeg * Math.PI / 180
      const nx = Math.sin(radYaw), nz = Math.cos(radYaw)
      const railOff = roadW / 2 + 0.14
      for (const side of [-1, 1]) {
        add('Box', [mx + side * nx * railOff, 0.36, mz + side * nz * railOff], {
          name: `Guardrail ${i + 1}${side < 0 ? 'L' : 'R'}`,
          size: [segLen, 0.56, 0.22],
          rot: [0, yawDeg, 0],
          color: i % 2 === 0 ? ARCH.curb : ARCH.curbRed,
          bounce: 0.65,
        })
      }
    }
  } else if (env.kind === 'bridge') {
    const dH = spine.deckH
    const deckLen = spine.length * 0.30
    const spanLen = spine.length - 2 * deckLen
    const bridgeW = clamp(spine.width * 0.52, 2.5, 4.6)
    // Start deck & finish deck
    add('Box', [-halfL + deckLen / 2, dH / 2, 0], { name: 'Start deck', size: [deckLen, dH, spine.width], color: ARCH.wall, friction: 0.35 })
    add('Box', [halfL - deckLen / 2, dH / 2, 0], { name: 'Finish deck', size: [deckLen, dH, spine.width], color: ARCH.wall, friction: 0.35 })
    // Bridge deck + support piers + side handrails
    add('Box', [0, dH - 0.14, 0], { name: 'Bridge deck', size: [spanLen + 0.16, 0.28, bridgeW], color: ARCH.bridge, friction: 0.3, detail: 'track' })
    for (const px of [-spanLen * 0.32, spanLen * 0.32]) {
      for (const side of [-1, 1]) {
        add('Box', [px, (dH - 0.28) / 2, side * (bridgeW / 2 - 0.2)], {
          name: 'Bridge pier',
          size: [0.34, Math.max(0.2, dH - 0.28), 0.34],
          color: ARCH.dark,
        })
      }
    }
    for (const side of [-1, 1]) {
      add('Box', [0, dH + 0.32, side * (bridgeW / 2 + 0.1)], {
        name: side < 0 ? 'Left rail' : 'Right rail',
        size: [spanLen + 0.2, 0.58, 0.16],
        color: ARCH.rail,
        bounce: 0.6,
      })
    }
  } else if (env.kind === 'tunnel') {
    const tW = clamp(spine.width * 0.62, 3.0, 6.0)
    const tH = clamp(Number(env.wallHeight) || 2.4, 1.8, 4.0)
    const tLen = spine.length * 0.54
    for (const side of [-1, 1]) {
      add('Box', [0, tH / 2, side * (tW / 2 + 0.14)], {
        name: side < 0 ? 'Tunnel wall L' : 'Tunnel wall R',
        size: [tLen, tH, 0.28],
        color: ARCH.trim,
        bounce: 0.68,
      })
    }
    const ribs = 4
    for (let i = 0; i < ribs; i++) {
      const rx = -tLen / 2 + (i + 0.5) * (tLen / ribs)
      add('Box', [rx, tH + 0.14, 0], {
        name: `Tunnel arch ${i + 1}`,
        size: [0.55, 0.28, tW + 0.56],
        color: i % 2 === 0 ? ARCH.dark : ARCH.rail,
      })
    }
  }

  // --- 2. Place launch actor cleanly at the start zone ---
  const actorSpec = bp.actor ?? { kind: 'Ball', color: COLORS.red, mass: 2.0 }
  const aKind = actorSpec.kind || 'Ball'
  const aScale = clamp(Number(actorSpec.scale) || 1, 0.55, 1.6)
  const aSize = (aKind === 'Ball' ? [1, 1, 1] : [0.86, 0.86, 0.86]).map(v => round4(v * aScale))
  const startX = -halfL + Math.min(2.1, spine.length * 0.15)
  const startZ = spine.centerZ(startX) + (Number(actorSpec.offsetZ) || 0)
  const startY = spine.groundY(startX) + aSize[1] / 2 + 0.01
  const actorBody = add(aKind, [startX, startY, startZ], {
    name: actorSpec.name || (aKind === 'Ball' ? 'Launch ball' : aKind),
    size: aSize,
    color: actorSpec.color || COLORS.red,
    dynamic: true,
    mass: clamp(Number(actorSpec.mass) || 2.0, 0.1, 50),
    bounce: clamp(Number(actorSpec.bounce ?? 0.52), 0, 0.95),
    friction: clamp(Number(actorSpec.friction ?? 0.35), 0.02, 1),
  })
  const actorIndex = items.indexOf(actorBody)

  // --- 3. Place procedural features & articulated mechanisms along the spine ---
  const rawFeatures = Array.isArray(bp.features) && bp.features.length
    ? bp.features
    : [{ kind: 'target', color: COLORS.blue }]

  // Ensure a sensible feature layout along [startX + 2.4, halfL - 1.5]
  const featStart = startX + Math.max(2.6, spine.length * 0.20)
  const featEnd = halfL - Math.min(1.8, spine.length * 0.14)
  const nFeat = rawFeatures.length
  const placedX = []
  const featureX = (f, idx) => {
    if (Number.isFinite(f.x)) return clamp(f.x, -halfL + 1, halfL - 1)
    // Interconnected mechanism coupling: dominoes right after a pendulum sit in its strike arc!
    if (f.kind === 'dominoes' && idx > 0 && rawFeatures[idx - 1].kind === 'pendulum' && placedX[idx - 1] !== undefined) {
      const cnt = clamp(Number(f.count) || 6, 3, 12)
      const sp = clamp(Number(f.spacing) || 0.56, 0.36, 1.1)
      return clamp(placedX[idx - 1] + 1.38 + ((cnt - 1) * sp) / 2, -halfL + 1.5, halfL - 1.0)
    }
    if (nFeat === 1) return featEnd
    return featStart + (featEnd - featStart) * (idx / (nFeat - 1))
  }

  let hasTarget = false
  let hasDominoes = false
  let hasTower = false
  let avoidName = null

  for (const [idx, f] of rawFeatures.entries()) {
    const fx = featureX(f, idx)
    placedX[idx] = fx
    const fz = spine.centerZ(fx) + (Number(f.offsetZ) || 0)
    const gy = spine.groundY(fx)

    if (f.kind === 'target') {
      hasTarget = true
      const th = clamp(Number(f.height) || 1.55, 0.5, 4.0)
      const tw = clamp(Number(f.width) || 0.72, 0.35, 3.0)
      const td = clamp(Number(f.depth) || 1.55, 0.5, 4.0)
      add('Box', [fx, gy + th / 2, fz], {
        name: f.name || 'Target',
        size: [tw, th, td],
        color: f.color || COLORS.blue,
        dynamic: Boolean(f.dynamic),
        mass: f.mass ?? 1.5,
      })
    } else if (f.kind === 'wall') {
      const wh = clamp(Number(f.height) || 1.85, 0.4, 5.0)
      const wd = clamp(Number(f.depth) || Math.min(3.4, spine.width * 0.56), 0.6, 8.0)
      const wObj = add('Box', [fx, gy + wh / 2, fz], {
        name: f.name || 'Wall',
        size: [0.32, wh, wd],
        color: f.color || ARCH.trim,
      })
      avoidName ??= wObj.name
    } else if (f.kind === 'pillar') {
      const ph = clamp(Number(f.height) || 2.1, 0.6, 5.0)
      const pr = clamp(Number(f.radius) || 0.75, 0.3, 2.0)
      const pObj = add('Cylinder', [fx, gy + ph / 2, fz], {
        name: f.name || 'Pillar',
        size: [pr, ph, pr],
        color: f.color || ARCH.trim,
      })
      avoidName ??= pObj.name
    } else if (f.kind === 'ramp') {
      add('Ramp', [fx, gy + 0.45, fz], {
        name: f.name || 'Ramp',
        size: [2.3, 0.9, 1.8],
        rot: [0, 180, 0],
        color: f.color || COLORS.yellow,
        friction: 0.25,
      })
    } else if (f.kind === 'arch' || f.kind === 'tunnel') {
      const aW = clamp(Number(f.width) || 2.4, 1.4, 5.0)
      const aH = clamp(Number(f.height) || 2.1, 1.3, 4.0)
      for (const side of [-1, 1]) {
        add('Box', [fx, gy + aH / 2, fz + side * (aW / 2 + 0.16)], {
          name: `Arch post ${idx + 1}${side < 0 ? 'L' : 'R'}`,
          size: [0.34, aH, 0.32],
          color: ARCH.trim,
        })
      }
      add('Box', [fx, gy + aH + 0.16, fz], {
        name: `Arch beam ${idx + 1}`,
        size: [0.38, 0.32, aW + 0.64],
        color: ARCH.rail,
      })
    } else if (f.kind === 'bridge') {
      const bLen = clamp(Number(f.length) || 3.4, 1.8, 7.0)
      const bW = clamp(Number(f.width) || 2.2, 1.4, 4.0)
      add('Box', [fx, gy + 0.16, fz], {
        name: 'Bridge span',
        size: [bLen, 0.22, bW],
        color: ARCH.bridge,
        detail: 'track',
      })
      for (const side of [-1, 1]) {
        add('Box', [fx, gy + 0.44, fz + side * (bW / 2 + 0.09)], {
          name: `Bridge rail ${side < 0 ? 'L' : 'R'}`,
          size: [bLen, 0.38, 0.14],
          color: ARCH.rail,
        })
      }
    } else if (f.kind === 'dominoes') {
      hasDominoes = true
      const count = clamp(Number(f.count) || 6, 3, 12)
      const spacing = clamp(Number(f.spacing) || 0.56, 0.36, 1.1)
      const domColors = ['#1565c0', '#1885c4', '#16a3b8', '#22b59c', '#6ec47e', '#e3ba46', '#f28b3c', '#e65545']
      const startDomX = fx - ((count - 1) * spacing) / 2
      for (let d = 0; d < count; d++) {
        const dxPos = startDomX + d * spacing
        const dgy = spine.groundY(dxPos)
        add('Domino', [dxPos, dgy + 0.72, fz], {
          name: `Domino ${d + 1}`,
          size: [0.18, 1.42, 0.86],
          dynamic: true,
          mass: 0.48,
          friction: 0.72,
          bounce: 0.05,
          color: f.color || domColors[d % domColors.length],
        })
      }
    } else if (f.kind === 'tower') {
      hasTower = true
      const layers = clamp(Number(f.count) || 4, 2, 7)
      for (let ly = 0; ly < layers; ly++) {
        add('Box', [fx, gy + 0.43 + ly * 0.865, fz], {
          name: `Block ${ly + 1}`,
          size: [0.86, 0.86, 0.86],
          dynamic: true,
          mass: 0.55,
          friction: 0.52,
          color: f.color || (ly % 2 === 0 ? COLORS.blue : COLORS.teal),
        })
      }
    } else if (f.kind === 'pendulum') {
      // Full gantry frame + hinged swinging paddle on Z axis (verified alignment!)
      const frameH = 2.85
      const spanZ = 2.1
      const axleY = gy + frameH
      const axle = add('Box', [fx, axleY, fz], { name: 'Pendulum axle', size: [0.34, 0.34, spanZ + 0.32], color: ARCH.dark })
      for (const side of [-1, 1]) {
        add('Box', [fx, gy + frameH / 2, fz + side * (spanZ / 2)], { name: 'Pendulum upright', size: [0.24, frameH, 0.24], color: ARCH.trim })
        add('Box', [fx, gy + 0.1, fz + side * (spanZ / 2)], { name: 'Pendulum foot', size: [1.3, 0.2, 0.34], color: ARCH.dark })
        add('Cylinder', [fx, axleY, fz + side * (spanZ / 2 + 0.18)], { name: 'Pendulum hub', size: [0.24, 0.24, 0.24], rot: [90, 0, 0], color: ARCH.rail })
      }
      const paddleH = frameH - 0.35
      const paddle = add('Box', [fx, axleY - paddleH / 2, fz], {
        name: 'Pendulum paddle',
        size: [0.30, paddleH, 1.15],
        dynamic: true,
        mass: 2.2,
        friction: 0.25,
        bounce: 0.25,
        color: f.color || ARCH.paddle,
      })
      world.systems.joints.push(makeHinge(nextId('j'), paddle, axle, [fx, axleY, fz], [0, 0, 1]))
    } else if (f.kind === 'gate') {
      // Side-hinged swinging gate on Y axis
      const gateH = 1.65
      const gateW = clamp(Number(f.width) || 1.9, 1.1, 3.2)
      const side = rand() < 0.5 ? -1 : 1
      const postZ = fz + side * (gateW / 2 + 0.16)
      const post = add('Cylinder', [fx, gy + gateH / 2, postZ], {
        name: 'Gate post',
        size: [0.24, gateH + 0.2, 0.24],
        color: ARCH.dark,
      })
      const panel = add('Box', [fx, gy + gateH / 2 + 0.04, fz], {
        name: 'Swinging gate',
        size: [0.22, gateH - 0.08, gateW],
        dynamic: true,
        mass: 1.4,
        friction: 0.15,
        bounce: 0.3,
        color: f.color || ARCH.gate,
      })
      world.systems.joints.push(makeHinge(nextId('j'), panel, post, [fx, gy + gateH / 2, postZ], [0, 1, 0]))
    } else if (f.kind === 'seesaw') {
      // Fulcrum + hinged balance plank on Z axis + payload block on far end
      const pivotY = gy + 0.62
      const base = add('Box', [fx, gy + 0.31, fz], { name: 'Seesaw fulcrum', size: [0.42, 0.62, 1.55], color: ARCH.dark })
      const plank = add('Box', [fx, pivotY, fz], {
        name: 'Seesaw beam',
        size: [3.4, 0.18, 1.25],
        dynamic: true,
        mass: 2.2,
        friction: 0.45,
        bounce: 0.12,
        color: f.color || COLORS.yellow,
      })
      world.systems.joints.push(makeHinge(nextId('j'), plank, base, [fx, pivotY, fz], [0, 0, 1]))
      add('Box', [fx + 1.25, pivotY + 0.46, fz], {
        name: 'Payload block',
        size: [0.7, 0.7, 0.7],
        dynamic: true,
        mass: 0.55,
        color: COLORS.orange,
      })
      hasTower = true
    } else if (f.kind === 'windmill') {
      // Spinning horizontal sweeper hinged on vertical hub with initial spin
      const hubH = 1.2
      const hub = add('Cylinder', [fx, gy + hubH / 2, fz], { name: 'Windmill hub', size: [0.34, hubH, 0.34], color: ARCH.dark })
      const blade = add('Box', [fx, gy + 0.72, fz], {
        name: 'Spinning blade',
        size: [0.24, 0.42, 3.0],
        dynamic: true,
        mass: 3.2,
        bounce: 0.45,
        spin: [0, (rand() < 0.5 ? 1 : -1) * 2.6, 0],
        color: f.color || COLORS.purple,
      })
      world.systems.joints.push(makeHinge(nextId('j'), blade, hub, [fx, gy + 0.72, fz], [0, 1, 0]))
    } else if (f.kind === 'patrol') {
      // Deterministic sinusoidal moving obstacle sweeping across Z
      const amp = clamp(Number(f.amplitude) || Math.min(2.1, spine.width * 0.33), 0.7, 4.5)
      const freq = clamp(Number(f.frequency) || 0.45, 0.15, 1.5)
      const phase = round4(Number.isFinite(f.phase) ? f.phase : (rand() * Math.PI * 2))
      const startPatrolZ = fz + amp * Math.sin(phase)
      const bH = 1.25
      const blocker = add('Box', [fx, gy + bH / 2 + 0.01, startPatrolZ], {
        name: f.name || 'Moving barrier',
        size: [0.44, bH, 1.25],
        dynamic: true,
        mass: 8.0,
        friction: 0.02,
        bounce: 0.25,
        color: f.color || ARCH.patrol,
      })
      world.systems.agents.push({
        id: nextId('a'),
        type: 'patrol',
        body: blocker.id,
        axis: 2,
        origin: round4(fz),
        amplitude: round4(amp),
        frequency: round4(freq),
        phase,
        limit: 48,
      })
      avoidName ??= blocker.name
    } else if (f.kind === 'goalie') {
      // Closed-loop active defender tracking the launch actor along Z
      const bH = 1.35
      const goalie = add('Box', [fx, gy + bH / 2 + 0.01, fz], {
        name: f.name || 'Defender',
        size: [0.42, bH, 1.15],
        dynamic: true,
        mass: 7.0,
        friction: 0.02,
        bounce: 0.25,
        color: f.color || ARCH.goalie,
      })
      world.systems.agents.push({
        id: nextId('a'),
        type: 'follow',
        body: goalie.id,
        target: actorBody.id,
        axis: 2,
        limit: clamp(Number(f.limit) || 14, 3, 40),
      })
      avoidName ??= goalie.name
    } else if (f.kind === 'wind' || f.kind === 'updraft' || f.kind === 'boost') {
      const isUp = f.kind === 'updraft'
      const isBoost = f.kind === 'boost'
      const dirSign = f.dir === 'left' ? -1 : f.dir === 'right' ? 1 : (rand() < 0.5 ? 1 : -1)
      const strength = clamp(Number(f.strength) || (isBoost ? 14 : isUp ? 11.5 : 6.5), 2, 24)
      const acc = isBoost ? [strength, 0, 0] : isUp ? [0, strength, 0] : [0, 0, dirSign * strength]
      const zW = clamp(spine.width * 0.9, 3.0, 10.0)
      const xW = clamp(Number(f.length) || 3.4, 1.6, 8.0)
      world.systems.fields.push({
        id: nextId('f'),
        type: 'acceleration',
        enabled: true,
        center: [round4(fx), round4(gy + 1.8), round4(fz)],
        size: [round4(xW), 3.6, round4(zW)],
        acceleration: acc.map(round4),
      })
      // Clean visual floor pad marking the active field zone
      add('Box', [fx, gy + 0.025, fz], {
        name: isBoost ? 'Boost pad' : isUp ? 'Updraft pad' : 'Wind zone',
        size: [xW, 0.05, Math.min(2.6, zW * 0.7)],
        color: isBoost ? ARCH.boost : ARCH.wind,
        detail: 'track',
      })
    } else if (f.kind === 'ball' || f.kind === 'box' || f.kind === 'cylinder') {
      const k = f.kind[0].toUpperCase() + f.kind.slice(1)
      const sz = k === 'Ball' ? [1, 1, 1] : k === 'Cylinder' ? [0.8, 1.08, 0.8] : [0.86, 0.86, 0.86]
      add(k, [fx, gy + sz[1] / 2, fz], {
        name: f.name || k,
        size: sz,
        dynamic: f.dynamic ?? true,
        mass: f.mass ?? 1.5,
        color: f.color || COLORS.orange,
      })
    }
  }

  // Drop empty systems when unused so simple worlds remain minimal
  const hasSystems = world.systems.joints.length || world.systems.fields.length || world.systems.agents.length
  if (!hasSystems) delete world.systems

  // Ensure unique numbered names for repeated names
  const counts = {}, seen = {}
  for (const o of items) counts[o.name] = (counts[o.name] ?? 0) + 1
  for (const o of items) {
    const key = o.name
    if (counts[key] > 1) o.name += ' ' + (seen[key] = (seen[key] ?? 0) + 1)
  }

  const suggested = !bp.goal?.trim()
  let goal = bp.goal?.trim()
  if (!goal) {
    if (hasTarget) goal = avoidName ? `Hit the target without touching ${avoidName}` : 'Hit the target'
    else if (hasDominoes) goal = 'Knock over all the dominoes'
    else if (hasTower) goal = 'Move at least 2 blocks'
    else goal = 'Travel 4 m'
  }
  if (goal.length > 320) fail('Use at most 320 characters for the goal.')

  const compiled = compileScenario(goal, { engine: 'rapier', world, actor: actorIndex })
  const deadline = Math.max(...compiled.goal.rules.map(r => r.deadline ?? 0))
  const seconds = [4, 6, 10].find(s => s >= Math.max(deadline, env.kind === 'maze' || env.kind === 'curved_road' ? 5 : 4)) || 6

  const envLabel = env.kind.replace('_', ' ')
  world.name = bp.name || (envLabel[0].toUpperCase() + envLabel.slice(1) + ' · Seed ' + seed)

  const builderMeta = {
    source: bp._source || JSON.stringify(bp),
    seed,
    blueprint: bp,
    goal,
    actor: items[compiled.goal.actor].id,
  }
  delete builderMeta.blueprint._source
  world.context = { ...emptyContext(), extensions: { builder: builderMeta } }
  validate(world, new Map())
  return {
    world,
    actor: compiled.goal.actor,
    goal,
    lines: compiled.lines,
    suggested,
    seconds,
    seed,
    blueprint: builderMeta.blueprint,
  }
}

// High-level natural-language parser for procedural environments, terrain, roads,
// rooms, corridors, mazes, mechanisms, and moving obstacles. Returns null when
// the prompt uses only the classic 1D object-list grammar so world-prompt.js
// handles all existing prompts identically!
const ENV_PATTERNS = [
  ['rooms', /\b(?:two|multi|connected)\s+rooms?\b/],
  ['room', /\b(?:room|enclosure|chamber)\b/],
  ['maze', /\bmaze\b/],
  ['corridor', /\b(?:corridor|hallway|alley|gauntlet|chicane)\b/],
  ['curved_road', /\b(?:curved|winding|banked|s-curve)\s+(?:road|track|highway)\b/],
  ['road', /\b(?:road|track|lane)\b/],
  ['hills', /\b(?:hilly|hills|rolling\s+terrain|rolling\s+hills)\b/],
  ['valley', /\bvalley\b/],
  ['terrain', /\bterrain\b/],
  ['bridge', /\bbridge\b/],
  ['tunnel', /\btunnel\b/],
]

const MECH_KEYWORDS = /\b(pendulum|swinging\s+gate|hinged\s+gate|hinged\s+door|swinging\s+door|seesaw|balance\s+beam|windmill|spinner|spinning\s+blade|moving\s+(?:barrier|obstacle|gate|blocker)|patrolling\s+(?:barrier|obstacle|gate|blocker)|patrol|goalie|defender|crosswind|wind\s+zone|wind|updraft|boost\s+pad|boost|doorway|archway|arch|pillar)\b/

export function tryParseProceduralPrompt(source, seed = 1) {
  const trimmed = source.trim()
  if (!trimmed || trimmed.length > 640) return null
  const sentences = trimmed.replace(/[.?!]+$/, '').split(/(?:[.!?]\s+|\n+|\s*;\s*|\s+goal:\s*)/i)
  if (sentences.length > 2) return null
  let [sceneRaw, goalRaw] = sentences
  let scene = sceneRaw.toLowerCase().replace(/\s+/g, ' ').trim()

  // Extract optional inline seed ("seed 4")
  let effSeed = seed
  scene = scene.replace(/(?:,\s*|\s+)seed\s+(\d+)\b/, (_, n) => {
    effSeed = clamp(Number(n), 1, 999999)
    return ''
  })

  // Detect if this prompt asks for any procedural environment or mechanism
  let envKind = null
  for (const [kind, re] of ENV_PATTERNS) {
    if (re.test(scene)) { envKind = kind; break }
  }
  const hasMech = MECH_KEYWORDS.test(scene)
  if (!envKind && !hasMech) return null

  // Reject clearly unsupported freeform prompts that contain none of our supported domain concepts
  if (/\b(car|boat|airplane|human|person|city|forest|ocean|river|water|fluid|fire)\b/.test(scene)) {
    fail('Unsupported object in procedural prompt. Supported environments: room, rooms, corridor, maze, hills, valley, terrain, road, curved road, bridge, tunnel; mechanisms: pendulum, hinged gate, seesaw, windmill, moving barrier, defender, wind, updraft, boost pad.')
  }

  // Parse gravity
  let gravity = 9.81
  scene = scene.replace(/(?:,?\s*(?:in|with|under)\s+|,\s*)(?:(moon|earth|mars)\s+gravity|gravity\s+(?:of\s+)?(\d*\.?\d+)(?:\s*m\/s[²2])?)/, (_, planet, n) => {
    gravity = planet ? { moon: 1.62, earth: 9.81, mars: 3.71 }[planet] : clamp(Number(n), 0, 30)
    return ''
  })

  // Parse actor attributes (color, mass, bouncy, small/large)
  const actor = { kind: 'Ball', color: COLORS.red, mass: 2.2, bounce: 0.55 }
  const ballMatch = scene.match(/\b((?:(?:heavy|light|bouncy|small|large|\d*\.?\d+\s*kg|red|orange|yellow|gold|green|teal|blue|purple|pink|black|gray|white)\s+)*)(?:ball|sphere)\b/)
  if (ballMatch) {
    const mods = ballMatch[1]
    for (const [cname, hex] of Object.entries(COLORS)) {
      if (new RegExp(`\\b${cname}\\b`).test(mods)) actor.color = hex
    }
    if (/\bheavy\b/.test(mods)) actor.mass = 5
    else if (/\blight\b/.test(mods)) actor.mass = 0.4
    const kgM = mods.match(/(\d*\.?\d+)\s*kg/)
    if (kgM) actor.mass = clamp(Number(kgM[1]), 0.1, 50)
    if (/\bbouncy\b/.test(mods)) actor.bounce = 0.86
    if (/\bsmall\b/.test(mods)) actor.scale = 0.72
    if (/\blarge\b/.test(mods)) actor.scale = 1.35
  }
  if (envKind === 'maze' || envKind === 'corridor') actor.bounce = Math.max(actor.bounce, 0.82)

  // Parse ordered features by their appearance index in the prompt!
  const found = []
  const pushFeat = (regex, build) => {
    const m = regex.exec(scene)
    if (m) found.push([m.index, build(m)])
  }

  pushFeat(/\b(crosswind|wind(?:\s+zone)?)\b/, () => ({ kind: 'wind' }))
  pushFeat(/\bupdraft\b/, () => ({ kind: 'updraft' }))
  pushFeat(/\bboost(?:\s+pad)?\b/, () => ({ kind: 'boost' }))
  pushFeat(/\b(?:swinging\s+)?pendulum\b/, () => ({ kind: 'pendulum' }))
  pushFeat(/\b(?:hinged|swinging)\s+(?:gate|door)\b/, () => ({ kind: 'gate' }))
  pushFeat(/\b(?:seesaw|balance\s+beam)\b/, () => ({ kind: 'seesaw' }))
  pushFeat(/\b(?:windmill|spinner|spinning\s+blade)\b/, () => ({ kind: 'windmill' }))
  pushFeat(/\b(?:moving|patrolling)\s+(?:barrier|obstacle|gate|blocker)\b|\bpatrol\b/, () => ({ kind: 'patrol' }))
  pushFeat(/\b(?:goalie|defender)\b/, () => ({ kind: 'goalie' }))
  pushFeat(/\b(?:archway|arch)\b/, () => ({ kind: 'arch' }))
  if (envKind && envKind !== 'bridge') pushFeat(/\bbridge\b/, () => ({ kind: 'bridge' }))
  pushFeat(/\bramp\b/, () => ({ kind: 'ramp' }))
  pushFeat(/\bpillar\b/, () => ({ kind: 'pillar' }))
  pushFeat(/\b(?:row\s+of\s+)?(\d+)\s+domino(?:es)?\b|\bdominoes\b/, m => ({ kind: 'dominoes', count: m[1] ? Number(m[1]) : 6 }))
  pushFeat(/\b(?:stack|tower)\s+of\s+(\d+)\s+(?:boxes|blocks|cubes)\b|\btower\b/, m => ({ kind: 'tower', count: m[1] ? Number(m[1]) : 4 }))

  const targetMatch = /\b((?:red|orange|yellow|gold|green|teal|blue|purple|pink|black|gray|white)\s+)?target\b/.exec(scene)
  if (targetMatch) {
    const tColor = targetMatch[1] ? COLORS[targetMatch[1].trim()] : COLORS.blue
    found.push([targetMatch.index + 1000, { kind: 'target', color: tColor }])
  }

  found.sort((a, b) => a[0] - b[0])
  const features = found.map(([, f]) => f)

  // If no explicit terminal feature was named, add a clear Target at the end of the environment
  if (!features.some(f => ['target', 'dominoes', 'tower', 'seesaw'].includes(f.kind))) {
    features.push({ kind: 'target', color: COLORS.blue })
  }

  // Choose natural environment dimensions based on feature count
  const effEnv = envKind || 'open'
  const baseLen = effEnv === 'maze' ? 15 : effEnv === 'rooms' ? 16 : effEnv === 'hills' || effEnv === 'terrain' ? 15 : 14
  const length = clamp(baseLen + Math.max(0, features.length - 2) * 1.8, 12, 26)
  const width = effEnv === 'corridor' || effEnv === 'maze' ? 5.6 : effEnv === 'curved_road' ? 7.2 : 6.6
  const hasRelayChain = features.some(f => f.kind === 'pendulum') && features.some(f => f.kind === 'dominoes')

  return {
    format: BLUEPRINT_FORMAT,
    version: BLUEPRINT_VERSION,
    seed: effSeed,
    gravity,
    environment: {
      kind: effEnv,
      length,
      width,
      ...(effEnv === 'corridor' && hasRelayChain ? { baffles: 0 } : {}),
    },
    actor,
    features,
    ...(goalRaw?.trim() ? { goal: goalRaw.trim() } : {}),
    _source: trimmed,
  }
}

export const proceduralStarters = [
  ['Room & doorway', 'A room with a doorway, a red ball and a blue target. Hit the target.'],
  ['Hill & bridge', 'A hilly terrain with a bridge, a red ball and a yellow target. Hit the target.'],
  ['Road & patrol', 'A curved road with a moving barrier, a heavy blue ball and a yellow target. Hit the target without touching Moving barrier.'],
  ['Pendulum relay', 'A corridor with a swinging pendulum and a row of 6 dominoes. Knock over all the dominoes.'],
  ['Gate & wind', 'A bridge with a crosswind, a hinged gate, a purple ball and a green target. Hit the target.'],
  ['Maze corridor', 'A maze with a bouncy red ball and a gold target. Hit the target.'],
]
