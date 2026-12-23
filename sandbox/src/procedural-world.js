// Seeded, composable procedural world engine for Afterimage.
// Compiles strictly validated JSON blueprints (or phrase-verified procedural prompts)
// into editable, deterministic 3D Rapier worlds with rooms, corridors, mazes, terrain,
// roads, bridges, tunnels, articulated joints, wind/boost fields, and moving obstacles.
import { Euler, Quaternion, Vector3 } from 'three'
import { make, sample } from './world.js'
import { emptySystems } from './systems.js'
import { validate } from './document.js'
import { compileScenario } from './scenario.js'
import { emptyContext } from './context.js'
import { pairPenetration, preflightGeometry } from './preflight.js'
import { buildAperture, syncLiveApertures } from './apertures.js'

export const BLUEPRINT_FORMAT = 'afterimage-blueprint'
export const BLUEPRINT_VERSION = 1
export const MAX_SEED = 999999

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

const AMOUNTS = 'zero one two three four five six seven eight nine ten eleven twelve'.split(' ')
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
  'updraft', 'boost', 'target', 'ball', 'box', 'cylinder', 'cone',
])

const VALID_ACTOR_KINDS = new Set(['Ball', 'Box', 'Cylinder', 'Cone', 'Domino'])
const RGB_RE = /^#[0-9a-f]{6}$/i

const ROOT_KEYS = new Set(['format', 'version', 'seed', 'gravity', 'name', 'environment', 'actor', 'features', 'goal', '_source', '_defaults'])
const ENV_BASE_KEYS = ['kind', 'length', 'width']
const ENV_KEYS_BY_KIND = {
  open: new Set(ENV_BASE_KEYS),
  room: new Set([...ENV_BASE_KEYS, 'wallHeight', 'doorWidth']),
  rooms: new Set([...ENV_BASE_KEYS, 'wallHeight', 'doorWidth']),
  corridor: new Set([...ENV_BASE_KEYS, 'wallHeight', 'baffles']),
  maze: new Set([...ENV_BASE_KEYS, 'wallHeight', 'baffles']),
  hills: new Set([...ENV_BASE_KEYS, 'hillHeight']),
  valley: new Set([...ENV_BASE_KEYS, 'hillHeight']),
  terrain: new Set([...ENV_BASE_KEYS, 'hillHeight']),
  road: new Set(ENV_BASE_KEYS),
  curved_road: new Set([...ENV_BASE_KEYS, 'curve']),
  bridge: new Set([...ENV_BASE_KEYS, 'deckHeight']),
  tunnel: new Set([...ENV_BASE_KEYS, 'wallHeight']),
}
const ACTOR_KEYS = new Set(['kind', 'name', 'color', 'mass', 'scale', 'bounce', 'friction', 'offsetZ'])
const FEAT_BASE = ['kind', 'name', 'x', 'gap', 'offsetZ']
const FEATURE_KEYS_BY_KIND = {
  target: new Set([...FEAT_BASE, 'color', 'dynamic', 'mass', 'scale', 'width', 'height', 'depth', 'friction', 'bounce']),
  wall: new Set([...FEAT_BASE, 'color', 'scale', 'width', 'height', 'depth', 'friction', 'bounce']),
  pillar: new Set([...FEAT_BASE, 'color', 'dynamic', 'mass', 'scale', 'height', 'radius', 'friction', 'bounce']),
  ramp: new Set([...FEAT_BASE, 'color', 'scale', 'length', 'height', 'width', 'friction', 'bounce']),
  arch: new Set([...FEAT_BASE, 'color', 'width', 'height']),
  tunnel: new Set([...FEAT_BASE, 'color', 'width', 'height', 'length']),
  bridge: new Set([...FEAT_BASE, 'color', 'width', 'length', 'friction']),
  dominoes: new Set([...FEAT_BASE, 'color', 'count', 'spacing', 'mass', 'scale', 'friction', 'bounce']),
  tower: new Set([...FEAT_BASE, 'color', 'count', 'mass', 'scale', 'friction', 'bounce']),
  pendulum: new Set([...FEAT_BASE, 'color', 'mass', 'friction', 'bounce']),
  gate: new Set([...FEAT_BASE, 'color', 'width', 'mass', 'friction', 'bounce']),
  seesaw: new Set([...FEAT_BASE, 'color', 'length', 'mass', 'friction', 'bounce']),
  windmill: new Set([...FEAT_BASE, 'color', 'length', 'mass', 'bounce']),
  patrol: new Set([...FEAT_BASE, 'color', 'mass', 'amplitude', 'frequency', 'phase', 'limit', 'allowStaticContact', 'friction', 'bounce']),
  goalie: new Set([...FEAT_BASE, 'color', 'mass', 'limit', 'friction', 'bounce']),
  wind: new Set([...FEAT_BASE, 'length', 'strength', 'dir']),
  updraft: new Set([...FEAT_BASE, 'length', 'strength']),
  boost: new Set([...FEAT_BASE, 'length', 'strength']),
  ball: new Set([...FEAT_BASE, 'color', 'dynamic', 'mass', 'scale', 'radius', 'count', 'spacing', 'friction', 'bounce']),
  box: new Set([...FEAT_BASE, 'color', 'dynamic', 'mass', 'scale', 'width', 'height', 'depth', 'count', 'spacing', 'friction', 'bounce']),
  cylinder: new Set([...FEAT_BASE, 'color', 'dynamic', 'mass', 'scale', 'radius', 'height', 'count', 'spacing', 'friction', 'bounce']),
  cone: new Set([...FEAT_BASE, 'color', 'dynamic', 'mass', 'scale', 'radius', 'height', 'count', 'spacing', 'friction', 'bounce']),
}

function checkKeys(obj, allowed, ctx) {
  for (const k of Object.keys(obj)) {
    if (!allowed.has(k)) fail(`Unknown ${ctx} field "${k}".`)
  }
}

function checkNum(val, lo, hi, label, { integer = false, gtZero = false } = {}) {
  if (typeof val !== 'number' || !Number.isFinite(val)) fail(`${label} must be a finite number.`)
  if (integer && !Number.isInteger(val)) fail(`${label} must be an integer.`)
  if (gtZero && val <= 0) fail(`${label} must be strictly positive (got ${val}).`)
  if (val < lo || val > hi) fail(`${label} must be between ${lo} and ${hi} (got ${val}).`)
  return val
}

function checkBool(val, label) {
  if (typeof val !== 'boolean') fail(`${label} must be a boolean (true or false).`)
  return val
}

function checkColor(val, label) {
  if (typeof val !== 'string' || !RGB_RE.test(val)) fail(`${label} must be a 6-digit hex color like "#4168e0".`)
  return val
}

export function validateBlueprint(bp) {
  if (!bp || typeof bp !== 'object' || Array.isArray(bp)) fail('Blueprint must be a JSON object.')
  checkKeys(bp, ROOT_KEYS, 'blueprint')
  if (bp.format !== BLUEPRINT_FORMAT || bp.version !== BLUEPRINT_VERSION)
    fail(`Unsupported blueprint format. Expected format="${BLUEPRINT_FORMAT}" and version=${BLUEPRINT_VERSION}.`)
  if (bp.seed !== undefined) checkNum(bp.seed, 1, MAX_SEED, 'seed', { integer: true })
  if (bp.gravity !== undefined) checkNum(bp.gravity, 0, 30, 'gravity')
  if (bp.name !== undefined && (typeof bp.name !== 'string' || !bp.name.trim() || bp.name.length > 80))
    fail('Blueprint name must be a non-empty string up to 80 characters.')
  if (bp.goal !== undefined && (typeof bp.goal !== 'string' || bp.goal.length > 320))
    fail('Blueprint goal must be a string up to 320 characters.')

  if (bp.environment !== undefined) {
    const env = bp.environment
    if (!env || typeof env !== 'object' || Array.isArray(env)) fail('environment must be an object.')
    if (typeof env.kind !== 'string' || !VALID_ENVS.has(env.kind))
      fail(`Unknown environment kind "${env.kind}". Use one of: ${[...VALID_ENVS].join(', ')}.`)
    checkKeys(env, ENV_KEYS_BY_KIND[env.kind], `environment (${env.kind})`)
    const len = env.length !== undefined ? checkNum(env.length, 6, 40, 'environment.length') : 14
    const wid = env.width !== undefined ? checkNum(env.width, 3.2, 20, 'environment.width') : 6.4
    if (env.wallHeight !== undefined) checkNum(env.wallHeight, 0.8, 6.0, 'environment.wallHeight')
    if (env.doorWidth !== undefined) {
      const dw = checkNum(env.doorWidth, 1.0, 12.0, 'environment.doorWidth')
      if (dw >= wid - 0.6) fail(`environment.doorWidth (${dw} m) must be smaller than environment.width - 0.6 m (${(wid - 0.6).toFixed(2)} m).`)
    }
    if (env.curve !== undefined) checkNum(env.curve, -5, 5, 'environment.curve')
    if (env.hillHeight !== undefined) checkNum(env.hillHeight, 0.2, 4.0, 'environment.hillHeight')
    if (env.deckHeight !== undefined) checkNum(env.deckHeight, 0.4, 4.0, 'environment.deckHeight')
    if (env.baffles !== undefined) checkNum(env.baffles, 0, 6, 'environment.baffles', { integer: true })
    if (len < 6) fail('environment.length must be at least 6 m.')
  }

  if (bp.actor !== undefined) {
    const a = bp.actor
    if (!a || typeof a !== 'object' || Array.isArray(a)) fail('actor must be an object.')
    checkKeys(a, ACTOR_KEYS, 'actor')
    if (a.kind !== undefined && (typeof a.kind !== 'string' || !VALID_ACTOR_KINDS.has(a.kind)))
      fail(`Unsupported actor.kind "${a.kind}". Use Ball, Box, Cylinder, Cone or Domino.`)
    if (a.name !== undefined && (typeof a.name !== 'string' || !a.name.trim() || a.name.length > 60))
      fail('actor.name must be a non-empty string up to 60 characters.')
    if (a.color !== undefined) checkColor(a.color, 'actor.color')
    if (a.mass !== undefined) checkNum(a.mass, 0.05, 100, 'actor.mass', { gtZero: true })
    if (a.scale !== undefined) checkNum(a.scale, 0.4, 2.5, 'actor.scale', { gtZero: true })
    if (a.bounce !== undefined) checkNum(a.bounce, 0, 1, 'actor.bounce')
    if (a.friction !== undefined) checkNum(a.friction, 0, 1, 'actor.friction')
    if (a.offsetZ !== undefined) checkNum(a.offsetZ, -10, 10, 'actor.offsetZ')
  }

  if (bp.features !== undefined) {
    if (!Array.isArray(bp.features)) fail('Blueprint features must be a list.')
    if (bp.features.length > 24) fail('Use at most 24 features per blueprint.')
    for (const [i, f] of bp.features.entries()) {
      const ctx = `features[${i}]`
      if (!f || typeof f !== 'object' || Array.isArray(f)) fail(`${ctx} must be an object.`)
      if (typeof f.kind !== 'string' || !VALID_FEATURES.has(f.kind))
        fail(`Unknown ${ctx}.kind "${f.kind}".`)
      checkKeys(f, FEATURE_KEYS_BY_KIND[f.kind], `${ctx} (${f.kind})`)
      if (f.allowStaticContact !== undefined) checkBool(f.allowStaticContact, `${ctx}.allowStaticContact`)
      if (f.name !== undefined && (typeof f.name !== 'string' || !f.name.trim() || f.name.length > 60))
        fail(`${ctx}.name must be a non-empty string up to 60 characters.`)
      if (f.color !== undefined) checkColor(f.color, `${ctx}.color`)
      if (f.dynamic !== undefined) checkBool(f.dynamic, `${ctx}.dynamic`)
      if (f.mass !== undefined) checkNum(f.mass, 0.05, 100, `${ctx}.mass`, { gtZero: true })
      if (f.scale !== undefined) checkNum(f.scale, 0.4, 2.5, `${ctx}.scale`, { gtZero: true })
      if (f.bounce !== undefined) checkNum(f.bounce, 0, 1, `${ctx}.bounce`)
      if (f.friction !== undefined) checkNum(f.friction, 0, 1, `${ctx}.friction`)
      if (f.x !== undefined) checkNum(f.x, -40, 40, `${ctx}.x`)
      if (f.gap !== undefined) checkNum(f.gap, 0.4, 30, `${ctx}.gap`, { gtZero: true })
      if (f.offsetZ !== undefined) checkNum(f.offsetZ, -15, 15, `${ctx}.offsetZ`)
      if (f.width !== undefined) checkNum(f.width, 0.2, 12, `${ctx}.width`, { gtZero: true })
      if (f.height !== undefined) checkNum(f.height, 0.2, 8, `${ctx}.height`, { gtZero: true })
      if (f.depth !== undefined) checkNum(f.depth, 0.2, 12, `${ctx}.depth`, { gtZero: true })
      if (f.length !== undefined) checkNum(f.length, 0.5, 16, `${ctx}.length`, { gtZero: true })
      if (f.radius !== undefined) checkNum(f.radius, 0.15, 3, `${ctx}.radius`, { gtZero: true })
      if (f.count !== undefined) checkNum(f.count, 1, 20, `${ctx}.count`, { integer: true })
      if (f.spacing !== undefined) checkNum(f.spacing, 0.25, 4, `${ctx}.spacing`, { gtZero: true })
      if (f.amplitude !== undefined) checkNum(f.amplitude, 0.2, 8, `${ctx}.amplitude`, { gtZero: true })
      if (f.frequency !== undefined) checkNum(f.frequency, 0.05, 3, `${ctx}.frequency`, { gtZero: true })
      if (f.phase !== undefined) checkNum(f.phase, -100, 100, `${ctx}.phase`)
      if (f.limit !== undefined) checkNum(f.limit, 1, 200, `${ctx}.limit`, { gtZero: true })
      if (f.strength !== undefined) checkNum(f.strength, 0.5, 30, `${ctx}.strength`, { gtZero: true })
      if (f.dir !== undefined && !['left', 'right'].includes(f.dir))
        fail(`${ctx}.dir must be "left" or "right".`)
    }
  }
  return bp
}

// Compute the continuous ground profile (y, z) along the world spine x in [-L/2, +L/2].
function createSpine(env, rand, varied) {
  const length = env.length ?? 14
  let width = env.width
  if (width === undefined) {
    if (env.kind === 'corridor') {
      width = round4(5.2 + rand() * 1.2)
      varied.push('corridor width')
    } else {
      width = 6.4
    }
  }
  const halfL = length / 2
  const hillH = env.hillHeight ?? (['hills', 'valley', 'terrain'].includes(env.kind) ? round4(0.95 + rand() * 0.45) : 1.15)
  if (env.hillHeight === undefined && ['hills', 'valley', 'terrain'].includes(env.kind)) varied.push('hill height')
  const phase = (rand() - 0.5) * 0.65
  if (['hills', 'terrain'].includes(env.kind)) varied.push('terrain phase')
  const curveSign = env.curve !== undefined ? (env.curve >= 0 ? 1 : -1) : (rand() < 0.5 ? 1 : -1)
  const curveAmp = (env.curve !== undefined ? Math.abs(env.curve) : round4(1.35 + rand() * 0.8)) * curveSign
  if (env.kind === 'curved_road' && env.curve === undefined) varied.push('road curve')
  const deckH = env.deckHeight ?? (env.kind === 'bridge' ? round4(1.05 + rand() * 0.55) : 1.35)
  if (env.kind === 'bridge' && env.deckHeight === undefined) varied.push('bridge height')

  function groundY(x) {
    const u = clamp((x + halfL) / length, 0, 1)
    if (env.kind === 'hills') {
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
    if (env.kind === 'bridge') return round4(deckH)
    if (env.kind === 'road' || env.kind === 'curved_road') return 0.14
    return 0
  }

  function centerZ(x) {
    const u = clamp((x + halfL) / length, 0, 1)
    if (env.kind === 'curved_road') return round4(curveAmp * Math.sin(Math.PI * u))
    return 0
  }

  return { length, width, halfL, hillH, deckH, curveAmp, groundY, centerZ }
}

export function compileBlueprint(rawBlueprint, seedOverride) {
  const bp = structuredClone(rawBlueprint)
  if (seedOverride !== undefined) {
    checkNum(seedOverride, 1, MAX_SEED, 'seed', { integer: true })
    bp.seed = seedOverride
  }
  validateBlueprint(bp)

  const defaults = [...(bp._defaults ?? [])]
  const warnings = []
  const varied = []
  const apertures = []
  const explicitIds = new Set()
  const seed = bp.seed ?? 1
  const rand = rng(seed)
  const env = bp.environment ?? { kind: 'open' }
  const spine = createSpine(env, rand, varied)
  const world = { ...sample('empty'), gravity: bp.gravity ?? 9.81, floor: true, systems: emptySystems() }
  const items = world.items
  let idSeq = 0
  const nextId = (prefix = 'p') => `${prefix}-${++idSeq}`
  const add = (kind, pos, opts = {}) => {
    const o = make(kind, pos.map(round4), { id: nextId('b'), dynamic: false, ...opts })
    items.push(o)
    return o
  }

  // Lift a dynamic body just above any overlapping static support surface (terrain slope/seam/road/deck)
  function settleOnSupport(body) {
    if (!body.dynamic) return
    let lifted = 0
    for (let iter = 0; iter < 60; iter++) {
      let maxPen = 0
      for (const other of items) {
        if (other.id === body.id || other.dynamic) continue
        if (world.systems.joints.some(j => (j.a === body.id && j.b === other.id) || (j.a === other.id && j.b === body.id))) continue
        const pen = pairPenetration(body, other)
        if (pen > maxPen) maxPen = pen
      }
      if (maxPen <= 0.0005) break
      const step = Math.min(0.08, maxPen + 0.004)
      body.pos[1] = round4(body.pos[1] + step)
      lifted += step
    }
    if (lifted > 0.015) warnings.push(`Adjusted ${body.name} height +${(lifted * 100).toFixed(1)} cm for slope clearance.`)
  }

  // Compute maximum safe lateral sweep amplitude inside fixed walls/guardrails at body's x/y using continuous swept box
  function safePatrolAmplitude(body, originZ, requestedAmp, isExplicit, allowStaticContact = false) {
    if (allowStaticContact) return requestedAmp
    const checkClear = amp => {
      const swept = { ...body, pos: [body.pos[0], body.pos[1], originZ], size: [body.size[0], body.size[1], body.size[2] + 2 * amp] }
      const bMinY = body.pos[1] - body.size[1] / 2
      for (const other of items) {
        if (other.id === body.id || other.dynamic) continue
        if (other.pos[1] + other.size[1] / 2 <= bMinY + 0.005) continue
        if (pairPenetration(swept, other) > 0.002) return false
      }
      return true
    }
    if (checkClear(requestedAmp)) return requestedAmp
    if (isExplicit) fail(`Moving barrier sweep (±${requestedAmp.toFixed(2)} m) collides with surrounding walls or guardrails.`)
    let amp = requestedAmp
    while (amp > 0.25 && !checkClear(amp)) amp = round4(amp - 0.12)
    if (!checkClear(amp)) amp = 0.2
    if (amp < requestedAmp) warnings.push(`Reduced moving barrier sweep to ±${amp.toFixed(2)} m to clear road guardrails.`)
    return amp
  }

  const wallH = env.wallHeight ?? 2.5
  const wallT = 0.28
  const halfW = spine.width / 2
  const halfL = spine.halfL

  const partitionXs = []
  // --- 1. Build base architectural / terrain / road environment ---
  if (env.kind === 'room' || env.kind === 'rooms') {
    const nPartitions = env.kind === 'rooms' ? 2 : 1
    add('Box', [-halfL, wallH / 2, 0], { name: 'Back wall', size: [wallT, wallH, spine.width + wallT], color: ARCH.wall })
    add('Box', [halfL, wallH / 2, 0], { name: 'End wall', size: [wallT, wallH, spine.width + wallT], color: ARCH.wall })
    for (const side of [-1, 1]) {
      add('Box', [0, wallH / 2, side * halfW], {
        name: side < 0 ? 'Left wall' : 'Right wall',
        size: [spine.length, wallH, wallT],
        color: ARCH.wall,
      })
    }
    const doorW = env.doorWidth ?? Math.min(2.35, spine.width - 1.2)
    const doorH = clamp(wallH * 0.72, 1.5, wallH - 0.35)
    for (let p = 0; p < nPartitions; p++) {
      const px = nPartitions === 1 ? (rand() - 0.5) * 1.2 : (-halfL + spine.length * ((p + 1) / (nPartitions + 1)))
      partitionXs.push(px)
      const maxShift = Math.max(0, halfW - doorW / 2 - 0.55)
      const doorZ = round4((rand() * 2 - 1) * maxShift * (p % 2 === 0 ? 1 : -1))
      if (p === 0) varied.push('doorway position')
      const leftSpan = (doorZ - doorW / 2) - (-halfW + wallT / 2)
      const rightSpan = (halfW - wallT / 2) - (doorZ + doorW / 2)
      const doorWallIds = []
      if (leftSpan > 0.2) {
        const w1 = add('Box', [px, wallH / 2, -halfW + wallT / 2 + leftSpan / 2], {
          name: `Doorway wall ${p * 2 + 1}`,
          size: [wallT, wallH, leftSpan],
          color: ARCH.trim,
        })
        doorWallIds.push(w1.id)
      }
      if (rightSpan > 0.2) {
        const w2 = add('Box', [px, wallH / 2, halfW - wallT / 2 - rightSpan / 2], {
          name: `Doorway wall ${p * 2 + 2}`,
          size: [wallT, wallH, rightSpan],
          color: ARCH.trim,
        })
        doorWallIds.push(w2.id)
      }
      const lintelH = wallH - doorH
      if (lintelH > 0.15) {
        const hdr = add('Box', [px, doorH + lintelH / 2, doorZ], {
          name: `Doorway header ${p + 1}`,
          size: [wallT, lintelH, doorW],
          color: ARCH.trim,
        })
        doorWallIds.push(hdr.id)
      }
      const thr = add('Box', [px, 0.015, doorZ], {
        name: `Threshold ${p + 1}`,
        size: [0.34, 0.03, doorW - 0.06],
        color: ARCH.rail,
      })
      doorWallIds.push(thr.id)
      apertures.push(buildAperture({
        id: nextId('ap'),
        name: nPartitions === 1 ? 'Doorway' : `Doorway ${p + 1}`,
        kind: 'doorway',
        axis: 0,
        plane: px,
        xMin: px - wallT / 2,
        xMax: px + wallT / 2,
        yMin: 0,
        yMax: doorH,
        zMin: doorZ - doorW / 2,
        zMax: doorZ + doorW / 2,
        wallTop: wallH,
        wallIds: doorWallIds,
        items,
      }))
    }
  } else if (env.kind === 'corridor' || env.kind === 'maze') {
    const cWallH = env.wallHeight ?? 2.0
    const corrSideIds = []
    for (const side of [-1, 1]) {
      const cw = add('Box', [0, cWallH / 2, side * halfW], {
        name: side < 0 ? 'Left corridor wall' : 'Right corridor wall',
        size: [spine.length, cWallH, wallT],
        color: ARCH.wall,
        bounce: 0.72,
        friction: 0.12,
      })
      corrSideIds.push(cw.id)
    }
    add('Box', [halfL, cWallH / 2, 0], {
      name: 'End wall',
      size: [wallT, cWallH, spine.width + wallT],
      color: ARCH.wall,
      bounce: 0.72,
    })
    const nBaffles = env.baffles !== undefined ? env.baffles : (env.kind === 'maze' ? 3 : 2)
    if (nBaffles > 0) varied.push('baffle openings')
    const startSide = rand() < 0.5 ? -1 : 1
    for (let i = 0; i < nBaffles; i++) {
      const bx = -halfL + spine.length * (0.28 + (i + 0.5) * (0.50 / nBaffles))
      partitionXs.push(bx)
      const side = i % 2 === 0 ? startSide : -startSide
      const gapW = clamp(2.55 + rand() * 0.55, 2.55, spine.width * 0.62)
      const bLen = Math.max(0.8, spine.width - wallT - gapW)
      const bz = side * (halfW - wallT / 2 - bLen / 2)
      const baf = add('Box', [bx, cWallH / 2, bz], {
        name: `Baffle ${i + 1}`,
        size: [wallT, cWallH, bLen],
        color: ARCH.trim,
        bounce: 0.75,
        friction: 0.1,
      })
      // Register exact navigable baffle opening (below baffle top cWallH) bound to baffle + corridor walls
      const openZMin = side < 0 ? (-halfW + wallT / 2 + bLen) : (-halfW + wallT / 2)
      const openZMax = side < 0 ? (halfW - wallT / 2) : (halfW - wallT / 2 - bLen)
      apertures.push(buildAperture({
        id: nextId('ap'),
        name: `Opening ${i + 1}`,
        kind: 'opening',
        axis: 0,
        plane: bx,
        xMin: bx - wallT / 2,
        xMax: bx + wallT / 2,
        yMin: 0,
        yMax: cWallH,
        zMin: openZMin,
        zMax: openZMax,
        wallTop: cWallH,
        wallIds: [baf.id, ...corrSideIds],
        items,
      }))
      if (env.kind === 'maze') {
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
    add('Box', [-halfL + deckLen / 2, dH / 2, 0], { name: 'Start deck', size: [deckLen, dH, spine.width], color: ARCH.wall, friction: 0.35 })
    add('Box', [halfL - deckLen / 2, dH / 2, 0], { name: 'Finish deck', size: [deckLen, dH, spine.width], color: ARCH.wall, friction: 0.35 })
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
    const tH = env.wallHeight ?? 2.4
    const tLen = spine.length * 0.54
    const tunIds = []
    for (const side of [-1, 1]) {
      const tw = add('Box', [0, tH / 2, side * (tW / 2 + 0.14)], {
        name: side < 0 ? 'Tunnel wall L' : 'Tunnel wall R',
        size: [tLen, tH, 0.28],
        color: ARCH.trim,
        bounce: 0.68,
      })
      tunIds.push(tw.id)
    }
    const ribs = 4
    for (let i = 0; i < ribs; i++) {
      const rx = -tLen / 2 + (i + 0.5) * (tLen / ribs)
      const rib = add('Box', [rx, tH + 0.14, 0], {
        name: `Tunnel arch ${i + 1}`,
        size: [0.55, 0.28, tW + 0.56],
        color: i % 2 === 0 ? ARCH.dark : ARCH.rail,
      })
      tunIds.push(rib.id)
    }
    apertures.push(buildAperture({
      id: nextId('ap'),
      name: 'Tunnel',
      kind: 'tunnel',
      axis: 0,
      plane: 0,
      xMin: -tLen / 2,
      xMax: tLen / 2,
      yMin: 0,
      yMax: tH,
      zMin: -tW / 2,
      zMax: tW / 2,
      wallTop: tH + 0.28,
      wallIds: tunIds,
      items,
    }))
  }

  // --- 2. Place launch actor cleanly at the start zone ---
  const actorSpec = bp.actor ?? { kind: 'Ball', color: COLORS.red, mass: 2.0 }
  if (!bp.actor) defaults.push('Added default red launch ball')
  const aKind = actorSpec.kind ?? 'Ball'
  const aScale = actorSpec.scale ?? 1
  const baseActorSize = aKind === 'Ball' ? [1, 1, 1] : aKind === 'Cylinder' ? [0.8, 1.08, 0.8] : aKind === 'Cone' ? [0.94, 1.12, 0.94] : [0.86, 0.86, 0.86]
  const aSize = baseActorSize.map(v => round4(v * aScale))
  const startX = -halfL + Math.min(2.1, spine.length * 0.15)
  const startZ = spine.centerZ(startX) + (actorSpec.offsetZ ?? 0)
  const startY = spine.groundY(startX) + aSize[1] / 2 + 0.01
  const actorBody = add(aKind, [startX, startY, startZ], {
    name: actorSpec.name ?? (aKind === 'Ball' ? 'Launch ball' : aKind),
    size: aSize,
    color: actorSpec.color ?? COLORS.red,
    dynamic: true,
    mass: actorSpec.mass ?? 2.0,
    bounce: actorSpec.bounce ?? 0.52,
    friction: actorSpec.friction ?? 0.35,
  })
  settleOnSupport(actorBody)
  const actorIndex = items.indexOf(actorBody)
  const expectMotionIds = new Set()
  const startSlope = Math.abs(spine.groundY(startX + 0.25) - spine.groundY(startX - 0.25)) / 0.5
  if (startSlope > 0.08) {
    expectMotionIds.add(actorBody.id)
    warnings.push(`Launch object starts on sloped terrain (${(Math.atan(startSlope) * 180 / Math.PI).toFixed(1)}°; rolls if unlaunched).`)
  }

  // --- 3. Place procedural features & articulated mechanisms along the spine ---
  let rawFeatures = Array.isArray(bp.features) ? bp.features : []
  if (!rawFeatures.length) {
    rawFeatures = [{ kind: 'target', color: COLORS.blue }]
    defaults.push('Added default blue target')
  }

  const featStart = startX + Math.max(2.6, spine.length * 0.20)
  const featEnd = halfL - Math.min(1.8, spine.length * 0.14)
  const nFeat = rawFeatures.length
  const placedX = []
  const placedZ = []
  const featureX = (f, idx) => {
    if (f.x !== undefined) return f.x
    if (f.gap !== undefined) {
      const refX = idx > 0 ? placedX[idx - 1] : startX
      const nextX = round4(refX + f.gap)
      if (nextX > halfL - 0.6) fail(`Feature "${f.kind}" at ${nextX.toFixed(2)} m exceeds environment end (${(halfL - 0.6).toFixed(2)} m). Increase environment length or shorten the distance.`)
      return nextX
    }
    if (f.kind === 'dominoes' && idx > 0 && rawFeatures[idx - 1].kind === 'pendulum' && placedX[idx - 1] !== undefined) {
      const cnt = f.count ?? 6
      const sp = f.spacing ?? round4(0.50 + rand() * 0.12)
      f._resolvedSpacing = sp
      if (f.spacing === undefined) varied.push('domino spacing')
      return clamp(placedX[idx - 1] + 1.38 + ((cnt - 1) * sp) / 2, -halfL + 1.5, halfL - 1.0)
    }
    if (nFeat === 1) return featEnd
    let base = featStart + (featEnd - featStart) * (idx / (nFeat - 1))
    if (f.kind === 'pendulum') {
      base = round4(base + (rand() - 0.5) * 0.8)
      varied.push('pendulum offset')
    } else if (f.kind === 'gate') {
      base = round4(base + (rand() - 0.5) * 0.9)
      varied.push('gate position')
    }
    // Deterministically nudge implicit placements clear of partition/baffle walls
    if (partitionXs.length) {
      for (const px of partitionXs) {
        if (Math.abs(base - px) < 0.72) {
          const shifted = round4(px + (base >= px ? 0.85 : -0.85))
          warnings.push(`Shifted implicit ${f.kind} clear of partition wall (${base.toFixed(2)} → ${shifted.toFixed(2)} m).`)
          base = shifted
        }
      }
    }
    return clamp(base, -halfL + 2.2, halfL - 1.5)
  }

  let hasTarget = false
  let hasDominoes = false
  let hasTower = false
  let avoidName = null

  for (const [idx, f] of rawFeatures.entries()) {
    const fx = featureX(f, idx)
    placedX[idx] = fx
    let fz = spine.centerZ(fx) + (f.offsetZ ?? 0)
    if (f.offsetZ === undefined && f.kind === 'pendulum') {
      fz = round4(fz + (rand() - 0.5) * 0.8)
    } else if (f.offsetZ === undefined && f.kind === 'dominoes' && idx > 0 && rawFeatures[idx - 1].kind === 'pendulum') {
      fz = placedZ[idx - 1] ?? fz
    }
    placedZ[idx] = fz
    const gy = spine.groundY(fx)
    const isExplicitPos = f.x !== undefined || f.gap !== undefined || f.offsetZ !== undefined

    if (f.kind === 'target') {
      hasTarget = true
      const sc = f.scale ?? 1
      const th = round4((f.height ?? 1.55) * sc)
      const tw = round4((f.width ?? 0.72) * sc)
      const td = round4((f.depth ?? 1.55) * sc)
      add('Box', [fx, gy + th / 2, fz], {
        name: f.name ?? 'Target',
        size: [tw, th, td],
        color: f.color ?? COLORS.blue,
        dynamic: f.dynamic ?? false,
        mass: f.mass ?? 1.5,
        friction: f.friction ?? 0.55,
        bounce: f.bounce ?? 0.12,
      })
    } else if (f.kind === 'wall') {
      const sc = f.scale ?? 1
      const ww = round4((f.width ?? 0.32) * sc)
      const wh = round4((f.height ?? 1.85) * sc)
      const wd = round4((f.depth ?? Math.min(3.4, spine.width * 0.56)) * sc)
      const wObj = add('Box', [fx, gy + wh / 2, fz], {
        name: f.name ?? 'Wall',
        size: [ww, wh, wd],
        color: f.color ?? ARCH.trim,
        friction: f.friction ?? 0.55,
        bounce: f.bounce ?? 0.12,
      })
      avoidName ??= wObj.name
    } else if (f.kind === 'pillar') {
      const sc = f.scale ?? 1
      const ph = round4((f.height ?? 2.1) * sc)
      // Pillar radius is in metres -> Cylinder collider size uses full diameter = 2 * radius!
      const diam = round4((f.radius ?? 0.375) * 2 * sc)
      const pObj = add('Cylinder', [fx, gy + ph / 2, fz], {
        name: f.name ?? 'Pillar',
        size: [diam, ph, diam],
        color: f.color ?? ARCH.trim,
        dynamic: f.dynamic ?? false,
        mass: f.mass ?? 2.5,
        friction: f.friction ?? 0.55,
        bounce: f.bounce ?? 0.12,
      })
      avoidName ??= pObj.name
    } else if (f.kind === 'ramp') {
      const sc = f.scale ?? 1
      const rLen = round4((f.length ?? 2.3) * sc)
      const rH = round4((f.height ?? 0.9) * sc)
      const rW = round4((f.width ?? 1.8) * sc)
      add('Ramp', [fx, gy + rH / 2, fz], {
        name: f.name ?? 'Ramp',
        size: [rLen, rH, rW],
        rot: [0, 180, 0],
        color: f.color ?? COLORS.yellow,
        friction: f.friction ?? 0.25,
        bounce: f.bounce ?? 0.12,
      })
    } else if (f.kind === 'arch' || f.kind === 'tunnel') {
      const aW = f.width ?? 2.4
      const aH = f.height ?? 2.1
      const aLen = f.kind === 'tunnel' ? (f.length ?? 2.8) : 0.38
      const archIds = []
      for (const side of [-1, 1]) {
        const post = add('Box', [fx, gy + aH / 2, fz + side * (aW / 2 + 0.16)], {
          name: `${f.kind === 'tunnel' ? 'Tunnel' : 'Arch'} post ${idx + 1}${side < 0 ? 'L' : 'R'}`,
          size: [f.kind === 'tunnel' ? aLen : 0.34, aH, 0.32],
          color: ARCH.trim,
        })
        archIds.push(post.id)
      }
      const beam = add('Box', [fx, gy + aH + 0.16, fz], {
        name: `${f.kind === 'tunnel' ? 'Tunnel roof' : 'Arch beam'} ${idx + 1}`,
        size: [aLen, 0.32, aW + 0.64],
        color: ARCH.rail,
      })
      archIds.push(beam.id)
      apertures.push(buildAperture({
        id: nextId('ap'),
        name: f.name ?? (f.kind === 'tunnel' ? 'Tunnel' : 'Arch'),
        kind: f.kind,
        axis: 0,
        plane: fx,
        xMin: fx - aLen / 2,
        xMax: fx + aLen / 2,
        yMin: gy,
        yMax: gy + aH,
        zMin: fz - aW / 2,
        zMax: fz + aW / 2,
        wallTop: gy + aH + 0.32,
        wallIds: archIds,
        items,
      }))
    } else if (f.kind === 'bridge') {
      const bLen = f.length ?? 3.4
      const bW = f.width ?? 2.2
      add('Box', [fx, gy + 0.16, fz], {
        name: 'Bridge span',
        size: [bLen, 0.22, bW],
        color: ARCH.bridge,
        friction: f.friction ?? 0.5,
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
      const count = f.count ?? 6
      const spacing = f._resolvedSpacing ?? f.spacing ?? 0.56
      const domColors = ['#1565c0', '#1885c4', '#16a3b8', '#22b59c', '#6ec47e', '#e3ba46', '#f28b3c', '#e65545']
      const startDomX = fx - ((count - 1) * spacing) / 2
      const domSc = f.scale ?? 1
      const domSz = [0.18, 1.42, 0.86].map(v => round4(v * domSc))
      for (let d = 0; d < count; d++) {
        const dxPos = startDomX + d * spacing
        const dgy = spine.groundY(dxPos)
        const dom = add('Domino', [dxPos, dgy + domSz[1] / 2 + 0.01, fz], {
          name: `Domino ${d + 1}`,
          size: domSz,
          dynamic: true,
          mass: f.mass ?? 0.48,
          friction: f.friction ?? 0.72,
          bounce: f.bounce ?? 0.05,
          color: f.color ?? domColors[d % domColors.length],
        })
        settleOnSupport(dom)
      }
    } else if (f.kind === 'tower') {
      hasTower = true
      const layers = f.count ?? 4
      const bs = round4(0.86 * (f.scale ?? 1))
      for (let ly = 0; ly < layers; ly++) {
        add('Box', [fx, gy + bs / 2 + ly * (bs + 0.005), fz], {
          name: `Block ${ly + 1}`,
          size: [bs, bs, bs],
          dynamic: true,
          mass: f.mass ?? 0.55,
          friction: f.friction ?? 0.52,
          bounce: f.bounce ?? 0.12,
          color: f.color ?? (ly % 2 === 0 ? COLORS.blue : COLORS.teal),
        })
      }
    } else if (f.kind === 'pendulum') {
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
        mass: f.mass ?? 2.2,
        friction: f.friction ?? 0.25,
        bounce: f.bounce ?? 0.25,
        color: f.color ?? ARCH.paddle,
      })
      world.systems.joints.push(makeHinge(nextId('j'), paddle, axle, [fx, axleY, fz], [0, 0, 1]))
    } else if (f.kind === 'gate') {
      const gateH = 1.65
      const gateW = f.width ?? 1.9
      const side = rand() < 0.5 ? -1 : 1
      varied.push('gate side')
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
        mass: f.mass ?? 1.4,
        friction: f.friction ?? 0.15,
        bounce: f.bounce ?? 0.3,
        color: f.color ?? ARCH.gate,
      })
      world.systems.joints.push(makeHinge(nextId('j'), panel, post, [fx, gy + gateH / 2, postZ], [0, 1, 0]))
    } else if (f.kind === 'seesaw') {
      const pivotY = gy + 0.62
      const base = add('Box', [fx, gy + 0.31, fz], { name: 'Seesaw fulcrum', size: [0.42, 0.62, 1.55], color: ARCH.dark })
      const plank = add('Box', [fx, pivotY, fz], {
        name: 'Seesaw beam',
        size: [f.length ?? 3.4, 0.18, 1.25],
        dynamic: true,
        mass: f.mass ?? 2.2,
        friction: f.friction ?? 0.45,
        bounce: f.bounce ?? 0.12,
        color: f.color ?? COLORS.yellow,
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
      const hubH = 1.2
      const hub = add('Cylinder', [fx, gy + hubH / 2, fz], { name: 'Windmill hub', size: [0.34, hubH, 0.34], color: ARCH.dark })
      const blade = add('Box', [fx, gy + 0.72, fz], {
        name: 'Spinning blade',
        size: [0.24, 0.42, f.length ?? 3.0],
        dynamic: true,
        mass: f.mass ?? 3.2,
        bounce: f.bounce ?? 0.45,
        spin: [0, (rand() < 0.5 ? 1 : -1) * 2.6, 0],
        color: f.color ?? COLORS.purple,
      })
      world.systems.joints.push(makeHinge(nextId('j'), blade, hub, [fx, gy + 0.72, fz], [0, 1, 0]))
    } else if (f.kind === 'patrol') {
      const reqAmp = f.amplitude ?? Math.min(2.0, spine.width * 0.30)
      const freq = f.frequency ?? 0.45
      const phase = round4(f.phase ?? (rand() * Math.PI * 2))
      if (f.phase === undefined) varied.push('patrol phase')
      const bH = 1.25
      const blocker = add('Box', [fx, gy + bH / 2 + 0.01, fz], {
        name: f.name ?? 'Moving barrier',
        size: [0.44, bH, 1.25],
        dynamic: true,
        mass: f.mass ?? 8.0,
        friction: f.friction ?? 0.02,
        bounce: f.bounce ?? 0.25,
        color: f.color ?? ARCH.patrol,
      })
      settleOnSupport(blocker)
      const amp = safePatrolAmplitude(blocker, fz, reqAmp, f.amplitude !== undefined, Boolean(f.allowStaticContact))
      blocker.pos[2] = round4(fz + amp * Math.sin(phase))
      settleOnSupport(blocker)
      world.systems.agents.push({
        id: nextId('a'),
        type: 'patrol',
        body: blocker.id,
        axis: 2,
        origin: round4(fz),
        amplitude: round4(amp),
        frequency: round4(freq),
        phase,
        limit: f.limit ?? 48,
        ...(f.allowStaticContact ? { allowStaticContact: true } : {}),
      })
      avoidName ??= blocker.name
    } else if (f.kind === 'goalie') {
      const bH = 1.35
      const goalie = add('Box', [fx, gy + bH / 2 + 0.01, fz], {
        name: f.name ?? 'Defender',
        size: [0.42, bH, 1.15],
        dynamic: true,
        mass: f.mass ?? 7.0,
        friction: f.friction ?? 0.02,
        bounce: f.bounce ?? 0.25,
        color: f.color ?? ARCH.goalie,
      })
      world.systems.agents.push({
        id: nextId('a'),
        type: 'follow',
        body: goalie.id,
        target: actorBody.id,
        axis: 2,
        limit: f.limit ?? 14,
      })
      avoidName ??= goalie.name
    } else if (f.kind === 'wind' || f.kind === 'updraft' || f.kind === 'boost') {
      const isUp = f.kind === 'updraft'
      const isBoost = f.kind === 'boost'
      const dirSign = f.dir === 'left' ? -1 : f.dir === 'right' ? 1 : (rand() < 0.5 ? 1 : -1)
      const strength = f.strength ?? (isBoost ? round4(12 + rand() * 4) : isUp ? round4(10 + rand() * 3) : round4(5.2 + rand() * 3.2))
      if (f.dir === undefined && !isUp && !isBoost) varied.push('wind direction')
      if (f.strength === undefined) varied.push('field strength')
      const acc = isBoost ? [strength, 0, 0] : isUp ? [0, strength, 0] : [0, 0, dirSign * strength]
      const zW = clamp(spine.width * 0.9, 3.0, 10.0)
      const xW = f.length ?? 3.4
      world.systems.fields.push({
        id: nextId('f'),
        type: 'acceleration',
        enabled: true,
        center: [round4(fx), round4(gy + 1.8), round4(fz)],
        size: [round4(xW), 3.6, round4(zW)],
        acceleration: acc.map(round4),
      })
      add('Box', [fx, gy + 0.025, fz], {
        name: isBoost ? 'Boost pad' : isUp ? 'Updraft pad' : 'Wind zone',
        size: [xW, 0.05, Math.min(2.6, zW * 0.7)],
        color: isBoost ? ARCH.boost : ARCH.wind,
        detail: 'track',
      })
    } else if (f.kind === 'ball' || f.kind === 'box' || f.kind === 'cylinder' || f.kind === 'cone') {
      const k = f.kind[0].toUpperCase() + f.kind.slice(1)
      const sc = f.scale ?? 1
      let baseSz = k === 'Ball' ? [1, 1, 1] : k === 'Cylinder' ? [0.8, 1.08, 0.8] : k === 'Cone' ? [0.94, 1.12, 0.94] : [0.86, 0.86, 0.86]
      if (f.radius !== undefined) {
        const d = f.radius * 2
        baseSz = k === 'Ball' ? [d, d, d] : [d, f.height ?? baseSz[1], d]
      } else if (k === 'Box') {
        baseSz = [f.width ?? baseSz[0], f.height ?? baseSz[1], f.depth ?? baseSz[2]]
      } else if (f.height !== undefined) {
        baseSz = [baseSz[0], f.height, baseSz[2]]
      }
      const sz = baseSz.map(v => round4(v * sc))
      const cnt = f.count ?? 1
      const sp = f.spacing ?? (sz[0] + 0.45)
      for (let j = 0; j < cnt; j++) {
        const px = fx + (cnt > 1 ? (j - (cnt - 1) / 2) * sp : 0)
        const pgy = spine.groundY(px)
        const obj = add(k, [px, pgy + sz[1] / 2 + 0.01, fz], {
          name: f.name ?? k,
          size: sz,
          dynamic: f.dynamic ?? true,
          mass: f.mass ?? 1.5,
          bounce: f.bounce ?? (k === 'Ball' ? 0.55 : 0.15),
          friction: f.friction ?? 0.4,
          color: f.color ?? COLORS.orange,
        })
        if (isExplicitPos) explicitIds.add(obj.id)
        else settleOnSupport(obj)
      }
    }
  }

  const hasSystems = world.systems.joints.length || world.systems.fields.length || world.systems.agents.length
  if (!hasSystems) delete world.systems

  // Ensure unique numbered names for repeated names
  const counts = {}, seen = {}
  for (const o of items) counts[o.name] = (counts[o.name] ?? 0) + 1
  for (const o of items) {
    const key = o.name
    if (counts[key] > 1) o.name += ' ' + (seen[key] = (seen[key] ?? 0) + 1)
  }

  // Synchronous physical layout preflight: reject overlapping explicit placements and verify floor/sweep clearance!
  const issues = preflightGeometry(world, { tol: 0.005 })
  if (issues.length) {
    const top = issues[0]
    if (top.kind === 'patrol_sweep_clearance') {
      fail(`Patrol sweep conflict: ${top.a} sweep intersects ${top.b} by ${(top.depth * 100).toFixed(1)} cm (${top.kind}). Adjust positions, amplitude, or set allowStaticContact: true.`)
    }
    fail(`Initial physical conflict: ${top.a} overlaps ${top.b} by ${(top.depth * 100).toFixed(1)} cm (${top.kind}). Adjust positions or dimensions.`)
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

  const cleanBp = structuredClone(bp)
  delete cleanBp._source
  delete cleanBp._defaults
  cleanBp.seed = seed

  const uniqueVaried = [...new Set(varied)]
  const variation = { fixed: uniqueVaried.length === 0, parameters: uniqueVaried }
  apertures.sort((a, b) => a.plane - b.plane)
  // Attach apertures to world.context BEFORE compileScenario so route goals ("through the doorway") can validate against them!
  const prelimExt = {
    ...(apertures.length ? { apertures } : {}),
  }
  world.context = { ...emptyContext(), extensions: prelimExt }

  const compiled = compileScenario(goal, { engine: 'rapier', world, actor: actorIndex })
  const deadline = Math.max(0, ...compiled.goal.rules.map(r => r.deadline ?? 0))
  const minHorizon = Math.max(deadline, env.kind === 'maze' || env.kind === 'curved_road' ? 5 : 4)
  const seconds = [4, 6, 10].find(s => s >= minHorizon)
  if (!seconds) fail('Use a deadline of 10 seconds or less.')

  const envLabel = env.kind.replace('_', ' ')
  world.name = bp.name || (envLabel[0].toUpperCase() + envLabel.slice(1) + ' · Seed ' + seed)

  const builderMeta = {
    source: bp._source || JSON.stringify(cleanBp, null, 2),
    seed,
    blueprint: cleanBp,
    variation,
    ...(warnings.length ? { warnings } : {}),
    goal,
    actor: items[compiled.goal.actor].id,
  }
  world.context = { ...emptyContext(), extensions: { builder: builderMeta, ...prelimExt } }
  validate(world, new Map())
  return {
    world,
    actor: compiled.goal.actor,
    goal,
    lines: compiled.lines,
    suggested,
    seconds,
    seed,
    defaults,
    warnings,
    variation,
    blueprint: cleanBp,
    expectMotionIds,
  }
}

// Strict phrase-consuming procedural natural-language parser.
// Every clause must be recognized; negations are respected, explicit distances
// and multiple objects are preserved, and unsupported phrases fail explicitly.
const ENV_HEADS = [
  ['rooms', /^(?:a )?(?:two|multi|connected) rooms?(?: with(?: a)? doorways?)?$/],
  ['room', /^(?:a )?(?:room|enclosure|chamber)(?: with(?: a)? doorways?)?$/],
  ['maze', /^(?:a )?maze(?: corridor)?$/],
  ['corridor', /^(?:a )?(?:corridor|hallway|alley|gauntlet|chicane)$/],
  ['curved_road', /^(?:a )?(?:curved|winding|banked|s-curve) (?:road|track|highway)$/],
  ['road', /^(?:a )?(?:straight )?(?:road|track|lane)$/],
  ['hills', /^(?:a )?(?:hilly terrain|rolling hills|rolling terrain|hills)$/],
  ['valley', /^(?:a )?valley(?: terrain)?$/],
  ['terrain', /^(?:a )?terrain$/],
  ['bridge', /^(?:a )?bridge$/],
  ['tunnel', /^(?:a )?tunnel$/],
]

const PROCEDURAL_DETECT = /\b(two rooms|multi rooms|room|enclosure|chamber|maze|corridor|hallway|alley|gauntlet|chicane|curved road|winding road|banked track|road|track|hilly|hills|valley|terrain|bridge|tunnel|pendulum|swinging gate|hinged gate|hinged door|swinging door|seesaw|balance beam|windmill|spinner|spinning blade|moving barrier|moving obstacle|moving gate|moving blocker|patrolling barrier|patrolling obstacle|patrolling gate|patrolling blocker|patrol|goalie|defender|crosswind|wind zone|wind|updraft|boost pad|boost|doorway|archway|arch|pillar)\b/

const COLOR_WORDS = Object.keys(COLORS).join('|')
const LEN_RE = '(\\d*\\.?\\d+)\\s*(cm|m)'
const LATERAL_END = new RegExp(' (?:offset )?' + LEN_RE + ' (?:to the )?(left|right)$')
const GAP_END = new RegExp(' ' + LEN_RE + ' (?:away|ahead|beyond|after|further)$')
const SPACING_END = new RegExp(' (?:spaced )?' + LEN_RE + ' apart$')

function parseMeters(n, u) {
  const m = Number(n) / (u === 'cm' ? 100 : 1)
  if (!Number.isFinite(m) || m < 0.2 || m > 35) fail(`Distance ${m} m must be between 0.2 m and 35 m.`)
  return round4(m)
}

function parseModifiers(raw) {
  let text = raw.replace(/^(?:a|an|the) /, '').trim()
  const mods = {}
  let m
  if ((m = text.match(LATERAL_END))) {
    mods.offsetZ = parseMeters(m[1], m[2]) * (m[3] === 'right' ? 1 : -1)
    text = text.slice(0, m.index).trim()
  }
  if ((m = text.match(GAP_END))) {
    mods.gap = parseMeters(m[1], m[2])
    text = text.slice(0, m.index).trim()
  }
  if ((m = text.match(SPACING_END))) {
    mods.spacing = parseMeters(m[1], m[2])
    text = text.slice(0, m.index).trim()
  }
  // Consume leading count, mass, height, and adjectives strictly from left to right
  const colorRe = new RegExp(`^(${COLOR_WORDS}) `)
  let changed = true
  while (changed) {
    changed = false
    if ((m = text.match(/^(\d+) /))) {
      mods.count = Number(m[1]); text = text.slice(m[0].length); changed = true
    } else if ((m = text.match(/^(\d*\.?\d+)\s*kg /))) {
      mods.mass = Number(m[1]); text = text.slice(m[0].length); changed = true
    } else if ((m = text.match(new RegExp('^' + LEN_RE + ' (?:high|tall) ')))) {
      mods.height = parseMeters(m[1], m[2]); text = text.slice(m[0].length); changed = true
    } else if ((m = text.match(colorRe))) {
      if (mods.color) fail(`Specify only one color in "${raw}".`)
      mods.color = COLORS[m[1]]; text = text.slice(m[0].length); changed = true
    } else if ((m = text.match(/^(heavy|light|bouncy|slippery|small|large|fixed|static|dynamic) /))) {
      const w = m[1]
      if (w === 'heavy') mods.mass = 5
      else if (w === 'light') mods.mass = 0.4
      else if (w === 'bouncy') mods.bounce = 0.86
      else if (w === 'slippery') mods.friction = 0.08
      else if (w === 'small') mods.scale = 0.72
      else if (w === 'large') mods.scale = 1.35
      else if (w === 'fixed' || w === 'static') mods.dynamic = false
      else if (w === 'dynamic') mods.dynamic = true
      text = text.slice(m[0].length); changed = true
    }
  }
  return { head: text.trim(), mods }
}

function parseProceduralClause(clause, envKind) {
  const c = clause.trim()
  if (!c) return null

  // Explicit negations: "no wind", "without wind", "no baffles", "no doorway", etc.
  const neg = c.match(/^(?:no|without(?: a| any)?) (.+)$/)
  if (neg) {
    const what = neg[1].trim()
    if (/^(?:crosswind|wind(?: zone)?|updraft|boost(?: pad)?)$/.test(what)) return { negate: 'wind' }
    if (/^(?:baffles?|obstacles?|moving barrier|patrol)$/.test(what)) return { negate: 'baffles' }
    fail(`Unsupported negation "${c}". You can exclude wind or baffles, or omit items you don't want.`)
  }

  // Environment head clauses
  for (const [kind, re] of ENV_HEADS) {
    if (re.test(c)) return { env: kind }
  }
  if (/^(?:a )?doorways?$/.test(c)) {
    if (envKind === 'room' || envKind === 'rooms') return { noop: true }
    return { feature: { kind: 'arch' } }
  }

  // Extract modifiers + canonical noun head
  const { head, mods } = parseModifiers(c)
  const attach = base => {
    const out = { ...base }
    for (const k of ['color', 'mass', 'scale', 'bounce', 'friction', 'dynamic', 'gap', 'offsetZ', 'height', 'spacing', 'count']) {
      if (mods[k] !== undefined) out[k] = mods[k]
    }
    return out
  }

  if (/^(?:ball|sphere)s?$/.test(head)) {
    const cnt = mods.count ?? 1
    if (head.endsWith('s') && mods.count === undefined) fail(`Give a count for "${c}", like "2 balls".`)
    if (cnt > 1) return { feature: attach({ kind: 'ball', count: cnt }) }
    return { ball: attach({ kind: 'Ball' }) }
  }
  if (/^target$/.test(head)) return { feature: attach({ kind: 'target' }) }
  if (/^(?:wall|barrier)$/.test(head)) return { feature: attach({ kind: 'wall' }) }
  if (/^pillar$/.test(head)) return { feature: attach({ kind: 'pillar' }) }
  if (/^ramp$/.test(head)) return { feature: attach({ kind: 'ramp' }) }
  if (/^(?:archway|arch)$/.test(head)) return { feature: attach({ kind: 'arch' }) }
  if (/^bridge$/.test(head)) return { feature: attach({ kind: 'bridge' }) }
  if (/^tunnel$/.test(head)) return { feature: attach({ kind: 'tunnel' }) }
  if (/^(?:(?:row|line) of )?(?:(\d+) )?domino(?:es)?$/.test(head)) {
    const m = head.match(/(\d+)/)
    const cnt = mods.count ?? (m ? Number(m[1]) : 6)
    return { feature: attach({ kind: 'dominoes', count: cnt }) }
  }
  if (/^(?:(?:stack|tower) of )?(?:(\d+) )?(?:box|boxes|block|blocks|cube|cubes|tower)$/.test(head)) {
    const m = head.match(/(\d+)/)
    if (/(?:stack|tower)/.test(head) || m || (mods.count && mods.count > 1)) {
      const cnt = mods.count ?? (m ? Number(m[1]) : 4)
      return { feature: attach({ kind: 'tower', count: cnt }) }
    }
    return { feature: attach({ kind: 'box' }) }
  }
  if (/^(?:cylinder|cylinders)$/.test(head)) return { feature: attach({ kind: 'cylinder' }) }
  if (/^(?:cone|cones)$/.test(head)) return { feature: attach({ kind: 'cone' }) }
  if (/^(?:swinging )?pendulum$/.test(head)) return { feature: attach({ kind: 'pendulum' }) }
  if (/^(?:hinged|swinging) (?:gate|door)$/.test(head)) return { feature: attach({ kind: 'gate' }) }
  if (/^(?:seesaw|balance beam)$/.test(head)) return { feature: attach({ kind: 'seesaw' }) }
  if (/^(?:(?:spinning )?windmill|spinner|spinning blade)$/.test(head)) return { feature: attach({ kind: 'windmill' }) }
  if (/^(?:(?:moving|patrolling) (?:barrier|obstacle|gate|blocker)|patrol)$/.test(head)) return { feature: attach({ kind: 'patrol' }) }
  if (/^(?:goalie|defender)$/.test(head)) return { feature: attach({ kind: 'goalie' }) }
  if (/^(?:crosswind|wind(?: zone)?)$/.test(head)) return { feature: attach({ kind: 'wind' }) }
  if (/^updraft$/.test(head)) return { feature: attach({ kind: 'updraft' }) }
  if (/^boost(?: pad)?$/.test(head)) return { feature: attach({ kind: 'boost' }) }

  fail(`I can’t build “${c}”. Use supported environments (room, corridor, maze, hills, valley, terrain, road, curved road, bridge, tunnel), mechanisms (pendulum, hinged gate, seesaw, windmill, moving barrier, defender, crosswind, updraft, boost pad) or objects (ball, box, cylinder, cone, dominoes, tower, wall, ramp, target).`)
}

export function extractInlineSeed(source) {
  const m = String(source || '').match(/(?:,\s*|\s+)seed\s+(\d+)\b/i)
  return m ? Number(m[1]) : null
}

export function tryParseProceduralPrompt(source, seed = 1) {
  const trimmed = source.trim()
  if (!trimmed || trimmed.length > 640) return null
  const sentences = trimmed.replace(/[.?!]+$/, '').split(/(?:[.!?]\s+|\n+|\s*;\s*|\s+goal:\s*)/i)
  if (sentences.length > 2) return null
  let [sceneRaw, goalRaw] = sentences
  let scene = sceneRaw.toLowerCase().replace(/\s+/g, ' ').trim()
    .replace(/^(?:please )?(?:make|build|create|place|add|put|set up) /, '')
    .replace(/^(?:a )?(?:scene|world) with /, '')
    .replace(/\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/g, s => {
      // Preserve "two rooms" as a special phrase before converting numbers
      return String(AMOUNTS.indexOf(s))
    })
    .replace(/\b2 rooms?\b/g, 'two rooms')
    .replace(/\bgrey\b/g, 'gray')
    .replace(/(cm|m)-tall\b/g, '$1 tall')
    .replace(/(\d)\s*met(?:er|re)s?\b/g, '$1 m')
    .replace(/(\d)\s*centimet(?:er|re)s?\b/g, '$1 cm')

  // Extract optional inline seed ("seed 4")
  let effSeed = seed
  const seedMatch = scene.match(/(?:,\s*|\s+)seed\s+(\d+)\b/)
  if (seedMatch) {
    effSeed = checkNum(Number(seedMatch[1]), 1, MAX_SEED, 'seed', { integer: true })
    scene = scene.replace(seedMatch[0], '').trim()
  }

  // Only route to procedural parser when procedural environments or mechanisms are present
  if (!PROCEDURAL_DETECT.test(scene)) return null

  // Extract trailing gravity clause
  let gravity = 9.81
  scene = scene.replace(/(?:,?\s*(?:in|with|under)\s+|,\s*)(?:(moon|earth|mars)\s+gravity|gravity\s+(?:of\s+)?(\d*\.?\d+)(?:\s*m\/s[²2])?)$/, (_, planet, n) => {
    gravity = planet ? { moon: 1.62, earth: 9.81, mars: 3.71 }[planet] : checkNum(Number(n), 0, 30, 'gravity')
    return ''
  }).trim()

  // Split into clauses strictly (preserving "a room with a doorway" as room + doorway)
  const clauses = scene.split(/\s*,\s*(?:and |then )?| (?:and then|and|then|with|facing|followed by) /).map(s => s.trim()).filter(Boolean)

  let envKind = null
  let actor = null
  const features = []
  const negations = new Set()
  const defaults = []

  for (const clause of clauses) {
    const parsed = parseProceduralClause(clause, envKind)
    if (!parsed || parsed.noop) continue
    if (parsed.negate) {
      negations.add(parsed.negate)
      continue
    }
    if (parsed.env) {
      if (!envKind) envKind = parsed.env
      else if (parsed.env === 'bridge' || parsed.env === 'tunnel') features.push({ kind: parsed.env })
      else fail(`Choose one primary environment (got both "${envKind}" and "${parsed.env}").`)
      continue
    }
    if (parsed.ball) {
      if (!actor) {
        actor = { kind: 'Ball', color: COLORS.red, mass: 2.2, bounce: 0.55, ...parsed.ball }
        delete actor.gap
      } else {
        // Second (or later) ball becomes an explicit ball feature — never silently dropped!
        features.push({ ...parsed.ball, kind: 'ball' })
      }
      continue
    }
    if (parsed.feature) {
      features.push(parsed.feature)
    }
  }

  // Apply explicit negations and check contradictions
  if (negations.has('wind') && features.some(f => ['wind', 'updraft', 'boost'].includes(f.kind))) {
    fail('Contradictory prompt: wind was both requested and excluded.')
  }

  if (!actor) {
    actor = { kind: 'Ball', color: COLORS.red, mass: 2.2, bounce: 0.55 }
    defaults.push('Added default red launch ball')
  }
  const effEnv = envKind || 'open'
  if ((effEnv === 'maze' || effEnv === 'corridor') && actor.bounce === 0.55) {
    actor.bounce = 0.82
  }

  if (!features.length) {
    features.push({ kind: 'target', color: COLORS.blue })
    defaults.push('Added default blue target')
  } else if (!features.some(f => ['target', 'dominoes', 'tower', 'seesaw', 'ball', 'box', 'cylinder', 'cone'].includes(f.kind))) {
    features.push({ kind: 'target', color: COLORS.blue })
    defaults.push('Added default blue target')
  }

  // Compute environment length respecting any explicit feature gaps!
  const explicitGapSum = features.reduce((acc, f) => acc + (f.gap ?? 0), 0)
  const baseLen = effEnv === 'maze' ? 15 : effEnv === 'rooms' ? 16 : effEnv === 'hills' || effEnv === 'terrain' ? 15 : 14
  const neededLen = explicitGapSum > 0 ? Math.max(baseLen, explicitGapSum + 4.8) : baseLen + Math.max(0, features.length - 2) * 1.8
  const length = clamp(round4(neededLen), 8, 36)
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
      ...(effEnv === 'corridor' && (hasRelayChain || negations.has('baffles')) ? { baffles: 0 } : {}),
    },
    actor,
    features,
    ...(goalRaw?.trim() ? { goal: goalRaw.trim() } : {}),
    _source: trimmed,
    _defaults: defaults,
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
