// Open, composable `afterimage-scene` v1 scene IR compiler.
// Replaces fixed environment/feature presets with arbitrary 3D parts, spatial
// relations, geometric repeats, reusable declarative groups, first-class
// multi-axis openings, joints, force fields, moving controllers, collision
// preflight, and a mandatory 2-second zero-launch settle check.
import { Euler, Quaternion, Vector3 } from 'three'
import { make, sample, createView } from './world.js'
import { emptySystems } from './systems.js'
import { validate } from './document.js'
import { compileScenario } from './scenario.js'
import { emptyContext } from './context.js'
import { buildAperture } from './apertures.js'
import { worldAABB, preflightGeometry, preflightRapier } from './preflight.js'
import { Simulation } from './runtime.js'
import { BUILTIN_GROUPS } from './scene-groups.js'
import { drawEffects } from './effects.js'

export const SCENE_FORMAT = 'afterimage-scene'
export const SCENE_VERSION = 1

const rad = Math.PI / 180
const r4 = x => Math.round(x * 1e4) / 1e4
const quatOf = rot => new Quaternion().setFromEuler(new Euler(rot[0] * rad, rot[1] * rad, rot[2] * rad, 'XYZ'))

const KIND_MAP = {
  ball: 'Ball', box: 'Box', cylinder: 'Cylinder', cone: 'Cone', ramp: 'Ramp', domino: 'Domino',
}
const DEFAULT_SIZE = {
  Ball: [0.6, 0.6, 0.6],
  Box: [1, 1, 1],
  Cylinder: [0.6, 1.0, 0.6],
  Cone: [0.6, 0.9, 0.6],
  Ramp: [2.2, 0.9, 1.8],
  Domino: [0.18, 1.42, 0.86],
}
const VALID_RELATIONS = new Set([
  'on_top_of', 'next_to', 'between', 'inside', 'facing', 'at_edge_of',
  'attached_by_hinge', 'attached_by_ball_joint', 'hanging_from',
])
const VALID_REPEATS = new Set(['row', 'stack', 'ring', 'grid', 'triangle', 'staircase', 'chain'])
const VALID_OPENING_KINDS = new Set(['doorway', 'opening', 'arch', 'tunnel', 'hoop', 'pocket', 'goal', 'container'])
const RGB_RE = /^#[0-9a-f]{6}$/i

const ROOT_KEYS = new Set([
  'format', 'version', 'name', 'gravity', 'floor', 'actor', 'goal', 'goal_checks', 'claims',
  'parts', 'repeats', 'groups', 'definitions', 'openings', 'joints', 'fields', 'movers',
  'links', 'water', 'surfaces', 'magnets', 'triggers',
  'assumptions', '_source',
])

const fail = msg => { throw Error(msg) }

// Fields a part can have. A misspelled one would change the physics without a word.
export const PART_KEYS = new Set(['id', 'kind', 'name', 'pos', 'rot', 'size', 'radius', 'height', 'width', 'depth', 'scale', 'place', 'facingTarget',
  'dynamic', 'mass', 'density', 'held', 'friction', 'bounce', 'color', 'vel', 'spin', 'expectMotion'])
const MEANT = {
  position: 'pos', location: 'pos', center: 'pos', centre: 'pos', rotation: 'rot', angle: 'rot', orientation: 'rot', dimensions: 'size', diameter: 'radius',
  type: 'kind', shape: 'kind', weight: 'mass', restitution: 'bounce', bounciness: 'bounce', velocity: 'vel', colour: 'color', fixed: 'dynamic', static: 'dynamic', movable: 'dynamic',
}
const near1 = (a, b) => { // one letter added, dropped or changed, or two neighbours swapped
  if (a === b || Math.abs(a.length - b.length) > 1) return a === b
  let i = 0
  while (a[i] === b[i]) i++
  return a.slice(i + 1) === b.slice(i + 1) || a.slice(i) === b.slice(i + 1) || a.slice(i + 1) === b.slice(i) ||
    a[i] === b[i + 1] && a[i + 1] === b[i] && a.slice(i + 2) === b.slice(i + 2)
}
function checkPartKeys(part, label) {
  for (const key of Object.keys(part ?? {})) {
    if (PART_KEYS.has(key)) continue
    const meant = (Object.hasOwn(MEANT, key.toLowerCase()) && MEANT[key.toLowerCase()]) || (key.length > 3 && ([...PART_KEYS].find(k => near1(key.toLowerCase(), k.toLowerCase())) ?? MEANT[Object.keys(MEANT).find(k => near1(key.toLowerCase(), k))]))
    if (meant) fail(`${label} has "${key}", which is not a field. Use "${meant}"${meant === 'radius' ? ' (half the diameter)' : meant === 'dynamic' ? ' (true if it can move)' : ''}.`)
  }
}
const MAX_REPEATS = 200

function checkVec3(v, label) {
  if (!Array.isArray(v) || v.length !== 3 || !v.every(n => typeof n === 'number' && Number.isFinite(n))) {
    fail(`${label} must be a 3-number array [x, y, z].`)
  }
  return v
}

function checkNum(v, lo, hi, label, { integer = false, gtZero = false } = {}) {
  if (typeof v !== 'number' || !Number.isFinite(v)) fail(`${label} must be a finite number.`)
  if (integer && !Number.isInteger(v)) fail(`${label} must be an integer.`)
  if (gtZero && v <= 0) fail(`${label} must be > 0 (got ${v}).`)
  if (v < lo || v > hi) fail(`${label} must be between ${lo} and ${hi} (got ${v}).`)
  return v
}

function normalizeSize(part, kind, label) {
  let sz
  if (part.size !== undefined) {
    sz = checkVec3(part.size, `${label}.size`).map(n => checkNum(n, 0.02, 80, `${label}.size`, { gtZero: true }))
    if (kind === 'Ball') sz = [sz[0], sz[0], sz[0]]
  } else if (part.radius !== undefined) {
    const d = checkNum(part.radius, 0.01, 20, `${label}.radius`, { gtZero: true }) * 2
    const h = part.height !== undefined ? checkNum(part.height, 0.02, 40, `${label}.height`, { gtZero: true }) : (kind === 'Ball' ? d : DEFAULT_SIZE[kind][1])
    sz = kind === 'Ball' ? [d, d, d] : [d, h, d]
  } else {
    sz = [...DEFAULT_SIZE[kind]]
    if (part.width !== undefined) sz[0] = checkNum(part.width, 0.02, 80, `${label}.width`, { gtZero: true })
    if (part.height !== undefined) sz[1] = checkNum(part.height, 0.02, 80, `${label}.height`, { gtZero: true })
    if (part.depth !== undefined) sz[2] = checkNum(part.depth, 0.02, 80, `${label}.depth`, { gtZero: true })
  }
  if (part.scale !== undefined) {
    const sc = checkNum(part.scale, 0.1, 10, `${label}.scale`, { gtZero: true })
    sz = sz.map(v => r4(v * sc))
  }
  return sz.map(r4)
}

function localAnchor(body, worldPt) {
  return new Vector3(...worldPt)
    .sub(new Vector3(...body.pos))
    .applyQuaternion(quatOf(body.rot).invert())
    .toArray()
    .map(r4)
}

// The axis of a joint in each body's own frame. Bodies turned differently need both.
function localAxes(a, b, worldAxis, label) {
  const len = Math.hypot(...checkVec3(worldAxis, `${label}.axis`))
  if (len < 1e-5) fail(`${label}.axis must be non-zero.`)
  const r7 = x => Math.round(x * 1e7) / 1e7
  const local = o => o.rot.some(v => v !== 0)
    ? new Vector3(...worldAxis).divideScalar(len).applyQuaternion(quatOf(o.rot).invert()).toArray().map(r7)
    : worldAxis.map(v => r7(v / len))
  const axis = local(a), axisB = local(b)
  return Math.hypot(...axis.map((v, i) => v - axisB[i])) < 1e-4 ? { axis } : { axis, axisB }
}

function volumeOf(kind, [w, h, d]) {
  return { Ball: Math.PI * w ** 3 / 6, Cylinder: Math.PI * w * w * h / 4, Cone: Math.PI * w * w * h / 12, Ramp: w * h * d / 2 }[kind] ?? w * h * d
}

function massOf(p, kind, size, id) {
  if (p.density !== undefined) {
    if (p.mass !== undefined) fail(`Part "${id}" has both mass and density. Give one.`)
    const density = checkNum(p.density, 0.1, 25000, `Part "${id}".density`, { gtZero: true })
    return Math.max(0.001, Math.min(10000, r4(density * volumeOf(kind, size))))
  }
  return p.mass !== undefined ? checkNum(p.mass, 0.01, 200, `Part "${id}".mass`, { gtZero: true }) : 1.0
}

function transformPoint(pt, origin, rotDeg) {
  const v = new Vector3(...pt)
  if (rotDeg && rotDeg.some(a => a !== 0)) v.applyQuaternion(quatOf(rotDeg))
  return [r4(v.x + origin[0]), r4(v.y + origin[1]), r4(v.z + origin[2])]
}

function combineRot(baseRot, groupRot) {
  if (!groupRot || !groupRot.some(a => a !== 0)) return [...(baseRot ?? [0, 0, 0])]
  const q = quatOf(groupRot).multiply(quatOf(baseRot ?? [0, 0, 0]))
  const e = new Euler().setFromQuaternion(q, 'XYZ')
  return [r4(e.x / rad), r4(e.y / rad), r4(e.z / rad)]
}

export function validateSceneSpec(spec) {
  if (!spec || typeof spec !== 'object' || Array.isArray(spec)) fail('Scene must be a JSON object.')
  for (const k of Object.keys(spec)) {
    if (!ROOT_KEYS.has(k)) fail(`Unknown scene field "${k}". Allowed root fields: ${[...ROOT_KEYS].filter(x => !x.startsWith('_')).join(', ')}.`)
  }
  if (spec.format !== SCENE_FORMAT || spec.version !== SCENE_VERSION) {
    fail(`Expected format="${SCENE_FORMAT}" and version=${SCENE_VERSION}.`)
  }
  if (spec.gravity !== undefined) checkNum(spec.gravity, 0, 30, 'gravity')
  if (spec.floor !== undefined && typeof spec.floor !== 'boolean') fail('floor must be a boolean.')
  if (spec.name !== undefined && (typeof spec.name !== 'string' || !spec.name.trim())) fail('name must be a non-empty string.')
  if (spec.goal !== undefined && (typeof spec.goal !== 'string' || spec.goal.length > 320)) fail('goal must be a string up to 320 chars.')
  for (const arrKey of ['parts', 'repeats', 'groups', 'openings', 'joints', 'fields', 'movers', 'links', 'water', 'surfaces', 'magnets', 'triggers', 'goal_checks', 'claims']) {
    if (spec[arrKey] !== undefined && !Array.isArray(spec[arrKey])) fail(`"${arrKey}" must be an array.`)
  }
}

// Expand built-in and inline reusable group instances into raw parts, joints, openings, fields, movers.
function expandGroups(spec) {
  const parts = structuredClone(spec.parts ?? [])
  const joints = structuredClone(spec.joints ?? [])
  const openings = structuredClone(spec.openings ?? [])
  const fields = structuredClone(spec.fields ?? [])
  const movers = structuredClone(spec.movers ?? [])
  const links = structuredClone(spec.links ?? [])
  const water = structuredClone(spec.water ?? [])
  const surfaces = structuredClone(spec.surfaces ?? [])
  const magnets = structuredClone(spec.magnets ?? [])
  const triggers = structuredClone(spec.triggers ?? [])
  const defs = spec.definitions ?? {}

  for (const [gi, g] of (spec.groups ?? []).entries()) {
    const label = `groups[${gi}]`
    if (!g || typeof g !== 'object') fail(`${label} must be an object.`)
    const gId = g.id ?? `grp_${gi + 1}`
    const pos = g.pos ? checkVec3(g.pos, `${label}.pos`) : [0, 0, 0]
    const rot = g.rot ? checkVec3(g.rot, `${label}.rot`) : [0, 0, 0]
    let expanded
    if (typeof g.use === 'string' && Object.hasOwn(BUILTIN_GROUPS, g.use)) {
      expanded = BUILTIN_GROUPS[g.use](g.params ?? {})
    } else if (typeof g.use === 'string' && Object.hasOwn(defs, g.use)) {
      expanded = structuredClone(defs[g.use])
    } else {
      fail(`${label}.use "${g.use}" is unknown. Built-in groups: ${Object.keys(BUILTIN_GROUPS).join(', ')}, or define it under "definitions".`)
    }
    const prefix = id => `${gId}.${id}`
    const idMap = new Map()
    for (const p of expanded.parts ?? []) {
      const nid = prefix(p.id)
      idMap.set(p.id, nid)
      const np = {
        ...p,
        id: nid,
        pos: p.pos ? transformPoint(p.pos, pos, rot) : undefined,
        rot: combineRot(p.rot, rot),
      }
      if (np.place?.of && idMap.has(np.place.of)) np.place = { ...np.place, of: idMap.get(np.place.of) }
      if (np.place?.to && idMap.has(np.place.to)) np.place = { ...np.place, to: idMap.get(np.place.to) }
      parts.push(np)
    }
    for (const j of expanded.joints ?? []) {
      const nj = {
        ...j,
        ...(j.id ? { id: prefix(j.id) } : {}),
        a: idMap.get(j.a) ?? j.a,
        b: idMap.get(j.b) ?? j.b,
        pivot: j.pivot ? transformPoint(j.pivot, pos, rot) : undefined,
        axis: j.axis && rot.some(a => a !== 0)
          ? new Vector3(...j.axis).applyQuaternion(quatOf(rot)).normalize().toArray().map(r4)
          : j.axis,
      }
      joints.push(nj)
    }
    const part = id => idMap.get(id) ?? id
    const place = v => v ? transformPoint(v, pos, rot) : undefined
    for (const l of expanded.links ?? []) {
      links.push({ ...l, id: l.id && prefix(l.id), a: part(l.a), b: part(l.b), pointA: place(l.pointA), pointB: place(l.pointB) })
    }
    for (const w of expanded.water ?? []) water.push({ ...w, id: w.id && prefix(w.id), center: place(w.center) })
    for (const f of expanded.surfaces ?? []) surfaces.push({ ...f, id: f.id && prefix(f.id), part: part(f.part) })
    for (const g of expanded.magnets ?? []) magnets.push({ ...g, id: g.id && prefix(g.id), part: g.part && part(g.part), center: place(g.center), only: g.only?.map(part) })
    const own = new Set(['joints', 'fields', 'movers', 'links', 'water', 'surfaces', 'magnets'].flatMap(k => (expanded[k] ?? []).map(o => o.id)))
    const ref = id => idMap.get(id) ?? (own.has(id) ? prefix(id) : id)
    for (const t of expanded.triggers ?? []) {
      triggers.push({ ...t, id: t.id && prefix(t.id), do: t.do?.map(d => ({ ...d, target: ref(d.target) })),
        when: { ...t.when, body: t.when?.body && ref(t.when.body), target: t.when?.target && ref(t.when.target), center: place(t.when?.center) } })
    }
    for (const op of expanded.openings ?? []) {
      if (rot.some(a => a !== 0)) {
        // Only axis-aligned 0°/180° group transforms preserve axis-aligned opening slabs cleanly; otherwise compute from transformed bounds.
        const cMin = transformPoint([op.xMin, op.yMin, op.zMin], pos, rot)
        const cMax = transformPoint([op.xMax, op.yMax, op.zMax], pos, rot)
        const ax = op.axis ?? 0
        const pPt = transformPoint([ax === 0 ? op.plane : 0, ax === 1 ? op.plane : 0, ax === 2 ? op.plane : 0], pos, rot)
        openings.push({
          ...op,
          id: prefix(op.id),
          plane: pPt[ax],
          xMin: Math.min(cMin[0], cMax[0]), xMax: Math.max(cMin[0], cMax[0]),
          yMin: Math.min(cMin[1], cMax[1]), yMax: Math.max(cMin[1], cMax[1]),
          zMin: Math.min(cMin[2], cMax[2]), zMax: Math.max(cMin[2], cMax[2]),
          wallTop: r4((op.wallTop ?? op.yMax) + pos[1]),
          deps: (op.deps ?? []).map(d => idMap.get(d) ?? d),
        })
      } else {
        const ax = op.axis ?? 0
        const dPlane = ax === 1 ? pos[1] : ax === 2 ? pos[2] : pos[0]
        openings.push({
          ...op,
          id: prefix(op.id),
          plane: r4(op.plane + dPlane),
          xMin: r4(op.xMin + pos[0]), xMax: r4(op.xMax + pos[0]),
          yMin: r4(op.yMin + pos[1]), yMax: r4(op.yMax + pos[1]),
          zMin: r4(op.zMin + pos[2]), zMax: r4(op.zMax + pos[2]),
          wallTop: r4((op.wallTop ?? op.yMax) + pos[1]),
          deps: (op.deps ?? []).map(d => idMap.get(d) ?? d),
        })
      }
    }
    for (const f of expanded.fields ?? []) {
      fields.push({
        ...f,
        id: prefix(f.id ?? 'field'),
        center: transformPoint(f.center, pos, rot),
      })
    }
    for (const m of expanded.movers ?? []) {
      movers.push({
        ...m,
        id: prefix(m.id ?? 'mover'),
        body: idMap.get(m.body) ?? m.body,
        target: m.target ? (idMap.get(m.target) ?? m.target) : undefined,
      })
    }
  }
  return { parts, joints, openings, fields, movers, links, water, surfaces, magnets, triggers }
}

// Expand declarative repeat generators (row, stack, ring, grid, triangle, staircase, chain) into standard parts.
function expandRepeats(repeats, outParts, outJoints) {
  if ((repeats?.length ?? 0) > MAX_REPEATS) fail(`Use at most ${MAX_REPEATS} repeats (got ${repeats.length}).`)
  for (const [ri, rep] of (repeats ?? []).entries()) {
    const label = `repeats[${ri}]`
    if (!rep || typeof rep !== 'object') fail(`${label} must be an object.`)
    if (!VALID_REPEATS.has(rep.kind)) {
      fail(`${label}.kind "${rep.kind}" is unsupported. Use: ${[...VALID_REPEATS].join(', ')}.`)
    }
    const prefix = rep.id ?? `rep_${ri + 1}`
    const tpl = rep.template ?? {}
    checkPartKeys(tpl, `${label}.template`)
    if (rep.kind !== 'staircase' && rep.kind !== 'chain') {
      const kNorm = String(tpl.kind ?? '').toLowerCase()
      if (!Object.hasOwn(KIND_MAP, kNorm)) fail(`${label}.template.kind "${tpl.kind}" must be one of: ${Object.keys(KIND_MAP).join(', ')}.`)
    }

    if (rep.kind === 'row') {
      const count = checkNum(rep.count, 1, 60, `${label}.count`, { integer: true })
      const start = rep.start ? checkVec3(rep.start, `${label}.start`) : [0, 0, 0]
      let step = rep.step ? checkVec3(rep.step, `${label}.step`) : null
      if (!step) {
        const spacing = checkNum(rep.spacing ?? 1, 0.05, 20, `${label}.spacing`, { gtZero: true })
        const ax = rep.axis === 'z' || rep.axis === 2 ? 2 : rep.axis === 'y' || rep.axis === 1 ? 1 : 0
        step = [ax === 0 ? spacing : 0, ax === 1 ? spacing : 0, ax === 2 ? spacing : 0]
      }
      for (let i = 0; i < count; i++) {
        const p = {
          ...structuredClone(tpl),
          id: `${prefix}_${i + 1}`,
          name: `${tpl.name ?? prefix} ${i + 1}`,
          pos: [r4(start[0] + i * step[0]), r4(start[1] + i * step[1]), r4(start[2] + i * step[2])],
        }
        if (rep.onTopOf) {
          p.place = { relation: 'on_top_of', of: rep.onTopOf, offset: [r4(start[0] + i * step[0]), r4(start[2] + i * step[2])], gap: rep.gap ?? 0.002 }
          delete p.pos
        }
        outParts.push(p)
      }
    } else if (rep.kind === 'stack') {
      const count = checkNum(rep.count, 1, 20, `${label}.count`, { integer: true })
      const kind = KIND_MAP[String(tpl.kind).toLowerCase()]
      const sz = normalizeSize(tpl, kind, `${label}.template`)
      const gap = checkNum(rep.gap ?? 0.003, 0, 0.2, `${label}.gap`)
      const base = rep.base ? checkVec3(rep.base, `${label}.base`) : [0, 0, 0]
      for (let i = 0; i < count; i++) {
        const id = `${prefix}_${i + 1}`
        const p = {
          ...structuredClone(tpl),
          id,
          name: `${tpl.name ?? prefix} ${i + 1}`,
          size: sz,
        }
        if (i === 0 && rep.onTopOf) {
          p.place = { relation: 'on_top_of', of: rep.onTopOf, offset: [base[0], base[2]], gap }
        } else if (i > 0) {
          p.place = { relation: 'on_top_of', of: `${prefix}_${i}`, offset: [0, 0], gap }
        } else {
          p.pos = [r4(base[0]), r4(base[1] + sz[1] / 2 + gap), r4(base[2])]
        }
        outParts.push(p)
      }
    } else if (rep.kind === 'ring') {
      const count = checkNum(rep.count, 2, 48, `${label}.count`, { integer: true })
      const center = checkVec3(rep.center ?? [0, 0.5, 0], `${label}.center`)
      const radius = checkNum(rep.radius, 0.1, 30, `${label}.radius`, { gtZero: true })
      const startDeg = rep.startAngle ?? 0
      for (let i = 0; i < count; i++) {
        const deg = startDeg + (360 * i) / count
        const ang = deg * rad
        const px = r4(center[0] + Math.cos(ang) * radius)
        const pz = r4(center[2] + Math.sin(ang) * radius)
        const rot = rep.faceCenter ? [0, r4(-deg), 0] : [...(tpl.rot ?? [0, 0, 0])]
        outParts.push({
          ...structuredClone(tpl),
          id: `${prefix}_${i + 1}`,
          name: `${tpl.name ?? prefix} ${i + 1}`,
          pos: [px, r4(center[1]), pz],
          rot,
        })
      }
    } else if (rep.kind === 'grid') {
      const rows = checkNum(rep.rows, 1, 12, `${label}.rows`, { integer: true })
      const cols = checkNum(rep.cols, 1, 12, `${label}.cols`, { integer: true })
      const origin = checkVec3(rep.origin ?? [0, 0.5, 0], `${label}.origin`)
      const stepX = checkNum(rep.stepX ?? 1, 0.05, 20, `${label}.stepX`, { gtZero: true })
      const stepZ = checkNum(rep.stepZ ?? 1, 0.05, 20, `${label}.stepZ`, { gtZero: true })
      let idx = 0
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          idx++
          const px = r4(origin[0] + (r - (rows - 1) / 2) * stepX)
          const pz = r4(origin[2] + (c - (cols - 1) / 2) * stepZ)
          const p = {
            ...structuredClone(tpl),
            id: `${prefix}_${idx}`,
            name: `${tpl.name ?? prefix} ${idx}`,
            pos: [px, r4(origin[1]), pz],
          }
          if (rep.onTopOf) {
            p.place = { relation: 'on_top_of', of: rep.onTopOf, offset: [px, pz], gap: rep.gap ?? 0.002 }
            delete p.pos
          }
          outParts.push(p)
        }
      }
    } else if (rep.kind === 'triangle') {
      // Standard bowling-pin / pool-ball triangular rack: 1 + 2 + ... + rows items!
      const rows = checkNum(rep.rows, 1, 8, `${label}.rows`, { integer: true })
      const apex = checkVec3(rep.apex ?? [0, 0.5, 0], `${label}.apex`)
      const spacingX = checkNum(rep.spacingX ?? 0.5, 0.05, 10, `${label}.spacingX`, { gtZero: true })
      const spacingZ = checkNum(rep.spacingZ ?? 0.5, 0.05, 10, `${label}.spacingZ`, { gtZero: true })
      const dirSign = rep.dir === '-x' ? -1 : 1
      let idx = 0
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c <= r; c++) {
          idx++
          const px = r4(apex[0] + dirSign * r * spacingX)
          const pz = r4(apex[2] + (c - r / 2) * spacingZ)
          const p = {
            ...structuredClone(tpl),
            id: `${prefix}_${idx}`,
            name: `${tpl.name ?? prefix} ${idx}`,
            pos: [px, r4(apex[1]), pz],
          }
          if (rep.onTopOf) {
            p.place = { relation: 'on_top_of', of: rep.onTopOf, offset: [px, pz], gap: rep.gap ?? 0.002 }
            delete p.pos
          }
          outParts.push(p)
        }
      }
    } else if (rep.kind === 'chain') {
      // Rods pinned end to end, from a part (`from`) to an optional load (`to`).
      const count = checkNum(rep.count, 1, 40, `${label}.count`, { integer: true })
      const start = checkVec3(rep.start, `${label}.start`)
      const piece = checkNum(rep.linkLength ?? 0.3, 0.05, 3, `${label}.linkLength`, { gtZero: true })
      const dir = new Vector3(...checkVec3(rep.dir ?? [0, -1, 0], `${label}.dir`))
      if (dir.length() < 1e-5) fail(`${label}.dir must be non-zero.`)
      dir.normalize()
      const turn = new Euler().setFromQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, -1, 0), dir), 'XYZ')
      const thick = checkNum(rep.thickness ?? Math.min(0.09, piece * 0.3), 0.01, 0.5, `${label}.thickness`, { gtZero: true })
      const along = d => [0, 1, 2].map(k => r4(start[k] + dir.getComponent(k) * d))
      const joint = (a, b, d) => outJoints.push({
        id: `${prefix}_pin_${outJoints.length + 1}`, type: 'spherical', a, b, pivot: along(d),
        ...(rep.breakForce !== undefined ? { breakForce: rep.breakForce } : {}),
      })
      for (let i = 0; i < count; i++) {
        outParts.push({
          mass: 0.2, friction: 0.4, color: '#8a8f98', ...structuredClone(tpl), kind: 'cylinder', dynamic: true,
          id: `${prefix}_${i + 1}`, name: `${tpl.name ?? rep.name ?? 'Chain link'} ${i + 1}`,
          size: [thick, piece, thick], pos: along((i + 0.5) * piece),
          rot: [r4(turn.x / rad), r4(turn.y / rad), r4(turn.z / rad)],
        })
        if (i || rep.from) joint(`${prefix}_${i + 1}`, i ? `${prefix}_${i}` : rep.from, i * piece)
      }
      if (rep.to) joint(rep.to, `${prefix}_${count}`, count * piece)
    } else if (rep.kind === 'staircase') {
      const steps = checkNum(rep.steps, 2, 24, `${label}.steps`, { integer: true })
      const start = checkVec3(rep.start ?? [0, 0, 0], `${label}.start`)
      const stepW = checkNum(rep.stepWidth ?? 2.4, 0.2, 20, `${label}.stepWidth`, { gtZero: true })
      const stepD = checkNum(rep.stepDepth ?? 0.9, 0.2, 10, `${label}.stepDepth`, { gtZero: true })
      const stepH = checkNum(rep.stepHeight ?? 0.35, 0.05, 3, `${label}.stepHeight`, { gtZero: true })
      const dir = rep.dir ?? '+x'
      const desc = Boolean(rep.descending)
      for (let i = 0; i < steps; i++) {
        const level = desc ? (steps - i) : (i + 1)
        const h = r4(level * stepH)
        let px = start[0], pz = start[2], sx = stepD, sz = stepW
        if (dir === '+x') px = r4(start[0] + (i + 0.5) * stepD)
        else if (dir === '-x') px = r4(start[0] - (i + 0.5) * stepD)
        else if (dir === '+z') { pz = r4(start[2] + (i + 0.5) * stepD); sx = stepW; sz = stepD }
        else if (dir === '-z') { pz = r4(start[2] - (i + 0.5) * stepD); sx = stepW; sz = stepD }
        else fail(`${label}.dir must be "+x", "-x", "+z", or "-z".`)
        outParts.push({
          id: `${prefix}_step_${i + 1}`,
          kind: 'box',
          name: `${rep.name ?? 'Step'} ${i + 1}`,
          pos: [px, r4(start[1] + h / 2), pz],
          size: [r4(sx), h, r4(sz)],
          dynamic: false,
          friction: tpl.friction ?? 0.4,
          bounce: tpl.bounce ?? 0.12,
          color: tpl.color ?? (i % 2 === 0 ? '#c9c6be' : '#b8b5ad'),
        })
      }
    }
  }
}

// `tank: true` surrounds the water with four walls, so nothing drifts out.
function addTank(w, i, outParts) {
  const label = `water[${i}]`
  w.id ??= `water_${i + 1}`
  checkVec3(w.center, `${label}.center`)
  checkVec3(w.size, `${label}.size`).forEach(n => checkNum(n, 0.1, 200, `${label}.size`, { gtZero: true }))
  if (!w.tank) return
  const [x, y, z] = w.center, [sx, sy, sz] = w.size, t = 0.14, rim = 0.12
  const wall = (id, pos, size, more = {}) => outParts.push({
    id: `${w.id}_${id}`, kind: 'box', name: `${w.name ?? 'Pool'} ${id.replace('_', ' ')}`, pos: pos.map(r4), size: size.map(r4),
    color: '#c4ccd4', friction: 0.4, ...more,
  })
  const h = sy + rim, cy = y + rim / 2
  wall('wall_1', [x, cy, z - sz / 2 - t / 2], [sx + 2 * t, h, t])
  wall('wall_2', [x, cy, z + sz / 2 + t / 2], [sx + 2 * t, h, t])
  wall('wall_3', [x - sx / 2 - t / 2, cy, z], [t, h, sz])
  wall('wall_4', [x + sx / 2 + t / 2, cy, z], [t, h, sz])
  if (y - sy / 2 > 0.05) wall('bottom', [x, y - sy / 2 - t / 2, z], [sx + 2 * t, t, sz + 2 * t])
}

// Resolve all part poses & spatial relations in topological order so every relation
// reads exact compiled AABBs of its referenced parents.
function resolveParts(rawParts, outJoints, outLinks) {
  const byId = new Map()
  for (const [i, p] of rawParts.entries()) {
    const label = `parts[${i}]`
    if (!p || typeof p !== 'object') fail(`${label} must be an object.`)
    const id = String(p.id ?? `part_${i + 1}`)
    checkPartKeys(p, `Part "${id}"`)
    if (byId.has(id)) fail(`Duplicate part id "${id}". Give every part a unique id.`)
    const kNorm = String(p.kind ?? '').toLowerCase()
    if (!Object.hasOwn(KIND_MAP, kNorm)) {
      fail(`Part "${id}" has unknown kind "${p.kind}". Use: ${Object.keys(KIND_MAP).join(', ')}.`)
    }
    const kind = KIND_MAP[kNorm]
    const size = normalizeSize(p, kind, `Part "${id}"`)
    const rot = p.rot !== undefined ? checkVec3(p.rot, `Part "${id}".rot`).map(r4) : [0, 0, 0]
    if (p.color !== undefined && (typeof p.color !== 'string' || !RGB_RE.test(p.color))) {
      fail(`Part "${id}".color "${p.color}" must be a 6-digit hex color like "#4168e0".`)
    }
    byId.set(id, { ...p, id, _kind: kind, _size: size, _rot: rot })
  }

  const resolved = new Map()
  const visiting = new Set()

  function resolveOne(id) {
    if (resolved.has(id)) return resolved.get(id)
    if (visiting.has(id)) fail(`Cyclic spatial relation involving part "${id}". Break the placement cycle so one part has explicit coordinates.`)
    const p = byId.get(id)
    if (!p) fail(`Referenced part "${id}" does not exist. Defined parts: ${[...byId.keys()].slice(0, 12).join(', ')}.`)
    visiting.add(id)

    let pos = p.pos ? checkVec3(p.pos, `Part "${id}".pos`).map(r4) : null
    let rot = [...p._rot]
    const sz = p._size

    const place = p.place
    if (place) {
      if (!VALID_RELATIONS.has(place.relation)) {
        fail(`Part "${id}" uses unknown relation "${place.relation}". Use: ${[...VALID_RELATIONS].join(', ')}.`)
      }
      const needParent = pid => {
        if (!pid || !byId.has(pid)) {
          fail(`Part "${id}" relation "${place.relation}" references missing part "${pid}". Define "${pid}" first or pick an existing part ID.`)
        }
        return resolveOne(pid)
      }
      // Estimate half-extents of this part at current rot
      const selfHalf = () => {
        const tmp = { kind: p._kind, pos: [0, 0, 0], size: sz, rot }
        const bb = worldAABB(tmp)
        return [bb.max[0], bb.max[1], bb.max[2]]
      }
      if (place.relation === 'on_top_of') {
        const parent = needParent(place.of)
        const pBB = worldAABB(parent)
        const [hx, hy, hz] = selfHalf()
        const [ox, oz] = place.offset ?? [0, 0]
        const gap = place.gap ?? 0.002
        pos = [r4(parent.pos[0] + ox), r4(pBB.max[1] + hy + gap), r4(parent.pos[2] + oz)]
      } else if (place.relation === 'at_edge_of') {
        const parent = needParent(place.of)
        const pBB = worldAABB(parent)
        const [hx, hy, hz] = selfHalf()
        const side = place.side ?? '+x'
        const inset = place.inset ?? Math.max(hx, hz) + 0.04
        const gap = place.gap ?? 0.002
        const along = place.along ?? 0
        let x = parent.pos[0], z = parent.pos[2]
        if (side === '+x') { x = pBB.max[0] - inset; z = parent.pos[2] + along }
        else if (side === '-x') { x = pBB.min[0] + inset; z = parent.pos[2] + along }
        else if (side === '+z') { z = pBB.max[2] - inset; x = parent.pos[0] + along }
        else if (side === '-z') { z = pBB.min[2] + inset; x = parent.pos[0] + along }
        else fail(`Part "${id}" at_edge_of side must be "+x", "-x", "+z", or "-z".`)
        pos = [r4(x), r4(pBB.max[1] + hy + gap), r4(z)]
      } else if (place.relation === 'next_to') {
        const parent = needParent(place.of)
        const pBB = worldAABB(parent)
        const [hx, hy, hz] = selfHalf()
        const side = place.side ?? '+x'
        const gap = place.gap ?? 0.25
        let x = parent.pos[0], z = parent.pos[2]
        if (side === '+x') x = pBB.max[0] + hx + gap
        else if (side === '-x') x = pBB.min[0] - hx - gap
        else if (side === '+z') z = pBB.max[2] + hz + gap
        else if (side === '-z') z = pBB.min[2] - hz - gap
        else fail(`Part "${id}" next_to side must be "+x", "-x", "+z", or "-z".`)
        const align = place.alignY ?? 'ground'
        const y = align === 'center' ? parent.pos[1] : align === 'top' ? (pBB.max[1] - hy) : (pBB.min[1] + hy)
        pos = [r4(x), r4(y), r4(z)]
      } else if (place.relation === 'between') {
        const a = needParent(place.a), b = needParent(place.b)
        const t = checkNum(place.t ?? 0.5, 0, 1, `Part "${id}".place.t`)
        const off = place.offset ?? [0, 0, 0]
        const [, hy] = selfHalf()
        const x = a.pos[0] + (b.pos[0] - a.pos[0]) * t + off[0]
        const z = a.pos[2] + (b.pos[2] - a.pos[2]) * t + off[2]
        const y = place.groundY !== undefined ? (place.groundY + hy + off[1]) : (hy + 0.002 + off[1])
        pos = [r4(x), r4(y), r4(z)]
      } else if (place.relation === 'inside') {
        const parent = needParent(place.of)
        const pBB = worldAABB(parent)
        const [, hy] = selfHalf()
        const off = place.offset ?? [0, 0, 0]
        pos = [r4(parent.pos[0] + off[0]), r4(pBB.min[1] + hy + 0.002 + off[1]), r4(parent.pos[2] + off[2])]
      } else if (place.relation === 'facing') {
        const tgt = needParent(place.target)
        if (!pos) fail(`Part "${id}" with relation "facing" also requires "pos" (or use facingTarget alongside another relation).`)
        const yaw = -Math.atan2(tgt.pos[2] - pos[2], tgt.pos[0] - pos[0]) / rad
        rot = [rot[0], r4(yaw), rot[2]]
      } else if (place.relation === 'hanging_from') {
        const parent = needParent(place.of)
        const pBB = worldAABB(parent)
        const [, hy] = selfHalf()
        const off = place.offset ?? [0, 0]
        const length = checkNum(place.length ?? 1, 0.05, 50, `Part "${id}".place.length`, { gtZero: true })
        const top = [r4(parent.pos[0] + off[0]), r4(pBB.min[1]), r4(parent.pos[2] + off[1])]
        pos = [top[0], r4(top[1] - length - hy), top[2]]
        outLinks.push({
          id: place.id ?? `${id}_rope`, name: place.name, type: 'rope', a: id, b: parent.id, length,
          pointA: [pos[0], r4(pos[1] + hy), pos[2]], pointB: top,
          ...(place.breakForce !== undefined ? { breakForce: place.breakForce } : {}),
        })
      } else if (place.relation === 'attached_by_hinge' || place.relation === 'attached_by_ball_joint') {
        const parent = needParent(place.to)
        const pBB = worldAABB(parent)
        const off = place.offset ?? [0, 0, 0]
        let pivot
        if (Array.isArray(place.pivot)) pivot = checkVec3(place.pivot, `Part "${id}".place.pivot`)
        else if (place.pivot === 'top') pivot = [parent.pos[0], pBB.max[1], parent.pos[2]]
        else if (place.pivot === 'bottom') pivot = [parent.pos[0], pBB.min[1], parent.pos[2]]
        else pivot = [...parent.pos]
        if (!pos) pos = [r4(pivot[0] + off[0]), r4(pivot[1] + off[1]), r4(pivot[2] + off[2])]
        outJoints.push({
          type: place.relation === 'attached_by_hinge' ? 'hinge' : 'spherical',
          a: id,
          b: parent.id,
          pivot: pivot.map(r4),
          ...(place.relation === 'attached_by_hinge' ? { axis: place.axis ?? [0, 0, 1] } : {}),
        })
      }
    }

    if (p.facingTarget) {
      const tgt = resolveOne(p.facingTarget)
      if (!pos) fail(`Part "${id}" needs "pos" or "place" before "facingTarget".`)
      const yaw = -Math.atan2(tgt.pos[2] - pos[2], tgt.pos[0] - pos[0]) / rad
      rot = [rot[0], r4(yaw), rot[2]]
    }

    if (!pos) fail(`Part "${id}" must specify either "pos" [x, y, z] or a spatial "place" relation.`)

    const body = make(p._kind, pos, {
      id,
      name: p.name ?? id,
      size: sz,
      rot,
      dynamic: p.dynamic ?? false,
      mass: massOf(p, p._kind, sz, id),
      friction: p.friction !== undefined ? checkNum(p.friction, 0, 1, `Part "${id}".friction`) : 0.45,
      bounce: p.bounce !== undefined ? checkNum(p.bounce, 0, 1, `Part "${id}".bounce`) : (p._kind === 'Ball' ? 0.55 : 0.12),
      color: p.color ?? '#797c86',
      vel: p.vel !== undefined ? checkVec3(p.vel, `Part "${id}".vel`).map(r4) : [0, 0, 0],
      ...(p.spin !== undefined ? { spin: checkVec3(p.spin, `Part "${id}".spin`).map(r4) } : {}),
    })
    body._expectMotion = Boolean(p.expectMotion || (p.vel && p.vel.some(v => v !== 0)) || (p.spin && p.spin.some(v => v !== 0)))
    visiting.delete(id)
    resolved.set(id, body)
    return body
  }

  const ordered = []
  for (const id of byId.keys()) ordered.push(resolveOne(id))
  return { ordered, resolved }
}

// 2-second zero-launch settle stability check: catches falling, drifting, tilting, or exploding parts!
export function runSettleTest(world, { seconds = 2, expectMotionIds = new Set(), maxDrift = 0.10, maxDrop = 0.15, maxTiltDeg = 18 } = {}) {
  const assets = new Map()
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(world, assets, views)
  const issues = []
  try {
    const controlled = new Set((world.systems?.agents ?? []).map(a => a.body))
    const init = new Map()
    for (const o of world.items) {
      if (!o.dynamic) continue
      const b = sim.bodies.get(o.id)
      const p = b.translation(), q = b.rotation()
      init.set(o.id, { o, p: [p.x, p.y, p.z], q: { x: q.x, y: q.y, z: q.z, w: q.w } })
    }
    const totalSteps = Math.round(seconds * 60)
    let exploded = null
    for (let s = 0; s < totalSteps; s++) {
      sim.step()
      for (const [id, info] of init.entries()) {
        const b = sim.bodies.get(id)
        const p = b.translation(), v = b.linvel()
        if (![p.x, p.y, p.z, v.x, v.y, v.z].every(Number.isFinite) || Math.hypot(v.x, v.y, v.z) > 35) {
          exploded = { kind: 'explode', id, name: info.o.name, time: r4((s + 1) / 60), fix: `Part "${id}" (${info.o.name}) exploded during settle; check overlaps or joint anchors.` }
          break
        }
      }
      if (exploded) break
    }
    if (exploded) return [exploded]

    const upVec = q => [2 * (q.x * q.y - q.z * q.w), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z + q.x * q.w)]
    for (const [id, info] of init.entries()) {
      if (expectMotionIds.has(id) || controlled.has(id)) continue
      const b = sim.bodies.get(id)
      const p = b.translation(), q = b.rotation()
      const drop = info.p[1] - p.y
      const drift = Math.hypot(p.x - info.p[0], p.z - info.p[2])
      const u0 = upVec({ ...info.q, w: -info.q.w }), u1 = upVec({ ...q, w: -q.w })
      const dot = Math.max(-1, Math.min(1, u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2]))
      const tiltDeg = Math.acos(dot) * 180 / Math.PI
      if (drop > maxDrop) {
        issues.push({
          kind: 'fell', id, name: info.o.name, drop: r4(drop),
          fix: `Part "${id}" (${info.o.name}) fell ${(drop * 100).toFixed(1)} cm during the 2 s settle test. Place it on a support using place: { relation: "on_top_of", ... } or lower its Y.`,
        })
      } else if (drift > maxDrift) {
        issues.push({
          kind: 'drifted', id, name: info.o.name, drift: r4(drift),
          fix: `Part "${id}" (${info.o.name}) drifted ${(drift * 100).toFixed(1)} cm on its own during settle. Level its support, increase friction, or set expectMotion: true if intentional.`,
        })
      } else if (tiltDeg > maxTiltDeg) {
        issues.push({
          kind: 'tilted', id, name: info.o.name, tiltDeg: r4(tiltDeg),
          fix: `Part "${id}" (${info.o.name}) tipped ${tiltDeg.toFixed(1)}° on its own during settle. Center it over its support or widen its base.`,
        })
      }
    }
  } finally {
    sim.free()
  }
  return issues
}

export function compileScene(spec, { runSettle = true, runRapierPreflight = true, allowUnparsedGoal = false } = {}) {
  validateSceneSpec(spec)
  const { parts, joints, openings, fields, movers, links, water, surfaces, magnets, triggers } = expandGroups(spec)
  for (const [i, w] of water.entries()) addTank(w, i, parts)
  expandRepeats(spec.repeats, parts, joints)
  if (!parts.length) fail('Scene has no parts. Add at least one part, repeat, or group.')

  const { ordered, resolved } = resolveParts(parts, joints, links)
  const expectMotionIds = new Set()
  const items = ordered.map(b => {
    if (b._expectMotion) expectMotionIds.add(b.id)
    const clean = { ...b }
    delete clean._expectMotion
    return clean
  })

  const world = sample('empty')
  world.name = spec.name?.trim() || 'Custom scene'
  world.gravity = spec.gravity ?? 9.81
  world.floor = spec.floor ?? true
  world.items = items
  world.systems = emptySystems()

  let sysSeq = 0
  const nextSys = p => `${p}-${++sysSeq}`

  const expect = body => { if (body?.dynamic) expectMotionIds.add(body.id) }
  for (const [ji, j] of joints.entries()) {
    const label = `joints[${ji}]`
    const a = resolved.get(j.a), b = resolved.get(j.b)
    if (!a || !b) fail(`${label} references missing body "${!a ? j.a : j.b}".`)
    if (!a.dynamic && !b.dynamic) fail(`${label} connects two static bodies ("${j.a}", "${j.b}"); make one dynamic.`)
    const pivot = j.pivot ? checkVec3(j.pivot, `${label}.pivot`) : a.pos
    const type = { ball: 'spherical', prismatic: 'slider', weld: 'fixed' }[j.type] ?? j.type
    if (!['hinge', 'spherical', 'fixed', 'slider'].includes(type)) {
      fail(`${label}.type "${j.type}" unsupported. Use "hinge", "spherical", "slider" or "fixed".`)
    }
    const turns = type === 'hinge', moves = type === 'slider'
    const out = {
      id: j.id ?? nextSys('j'), type, a: a.id, b: b.id,
      anchorA: localAnchor(a, pivot), anchorB: localAnchor(b, pivot),
    }
    if (turns || moves) {
      Object.assign(out, localAxes(a, b, j.axis ?? (moves ? [1, 0, 0] : [0, 0, 1]), label))
      // A slider also keeps the two bodies' relative turn, which needs both frames.
      if (moves && quatOf(a.rot).angleTo(quatOf(b.rot)) > 1e-3) out.axisB ??= out.axis
    } else if (j.limits || j.motor) fail(`${label}: limits and motors need a hinge or a slider.`)
    if (j.limits !== undefined) {
      if (!Array.isArray(j.limits) || j.limits.length !== 2) fail(`${label}.limits must be [low, high] (${turns ? 'degrees' : 'metres'} from the starting pose).`)
      const [lo, hi] = j.limits.map(v => checkNum(v, turns ? -180 : -100, turns ? 180 : 100, `${label}.limits`))
      if (!(lo <= 0 && hi >= 0 && lo < hi)) fail(`${label}.limits must be [low, high] with low ≤ 0 ≤ high, because the starting pose is 0.`)
      out.limits = turns ? [lo * rad, hi * rad] : [lo, hi]
    }
    if (j.motor !== undefined) {
      const strength = j.motor.maxTorque ?? j.motor.maxForce ?? 50
      out.motor = {
        speed: checkNum(j.motor.speed, -100, 100, `${label}.motor.speed`),
        maxForce: checkNum(strength, 1e-3, 1e5, `${label}.motor.${turns ? 'maxTorque' : 'maxForce'}`, { gtZero: true }),
        on: j.motor.on ?? true,
      }
      if (out.motor.on) { expect(a); expect(b) }
    }
    for (const key of ['breakForce', 'breakTorque']) {
      if (j[key] !== undefined) out[key] = checkNum(j[key], 1e-3, 1e7, `${label}.${key}`, { gtZero: true })
    }
    world.systems.joints.push(out)
  }

  const names = new Map(items.map(o => [o.id, o.name]))
  const system = (list, row) => (world.systems[list] ??= []).push(row)
  for (const [li, l] of links.entries()) {
    const label = `links[${li}]`
    if (!['rope', 'spring'].includes(l.type)) fail(`${label}.type "${l.type}" unsupported. Use "rope" or "spring".`)
    const a = resolved.get(l.a), b = resolved.get(l.b)
    if (!a || !b || a === b) fail(`${label} must connect two different parts ("${l.a}", "${l.b}").`)
    if (!a.dynamic && !b.dynamic) fail(`${label} connects two static bodies ("${l.a}", "${l.b}"); make one dynamic.`)
    const pa = l.pointA ? checkVec3(l.pointA, `${label}.pointA`) : a.pos
    const pb = l.pointB ? checkVec3(l.pointB, `${label}.pointB`) : b.pos
    const gap = Math.hypot(...pa.map((v, i) => v - pb[i]))
    const row = {
      id: l.id ?? nextSys(l.type), type: l.type, name: l.name ?? `${l.type === 'rope' ? 'Rope' : 'Spring'} to ${names.get(a.id)}`,
      a: a.id, b: b.id, anchorA: localAnchor(a, pa), anchorB: localAnchor(b, pb),
    }
    if (l.type === 'rope') {
      // Anchors are rounded to 0.1 mm, so a taut rope may measure a hair long.
      row.length = l.length !== undefined ? checkNum(l.length, 0.02, 200, `${label}.length`, { gtZero: true }) : r4(gap + (l.slack ?? 0) + 0.0001)
      if (row.length < gap - 0.005) fail(`${label} is ${row.length} m long but its ends start ${r4(gap)} m apart. Lengthen it or move the parts closer.`)
      if (row.length > gap + 0.05) { expect(a); expect(b) }
    } else {
      row.stiffness = checkNum(l.stiffness ?? 100, 0.01, 1e5, `${label}.stiffness`, { gtZero: true })
      row.damping = checkNum(l.damping ?? 0, 0, 1e4, `${label}.damping`)
      row.restLength = l.restLength !== undefined ? checkNum(l.restLength, 0, 200, `${label}.restLength`) : r4(gap)
      expect(a); expect(b)
    }
    if (l.breakForce !== undefined) row.breakForce = checkNum(l.breakForce, 1e-3, 1e7, `${label}.breakForce`, { gtZero: true })
    system('links', row)
  }

  for (const [wi, w] of water.entries()) {
    const label = `water[${wi}]`
    const row = {
      id: w.id, name: w.name ?? 'Water', center: w.center.map(r4), size: w.size.map(r4),
      density: checkNum(w.density ?? 1000, 1, 25000, `${label}.density`),
      drag: checkNum(w.drag ?? 1, 0, 20, `${label}.drag`),
      ...(w.current ? { current: checkVec3(w.current, `${label}.current`).map(r4) } : {}),
      ...(w.on === false ? { on: false } : {}),
    }
    system('water', row)
    // Anything above or in the water may bob, sink or drift on its own.
    for (const o of items) {
      const inside = [0, 2].every(k => Math.abs(o.pos[k] - w.center[k]) < w.size[k] / 2 + o.size[k] / 2)
      if (inside && o.pos[1] < w.center[1] + w.size[1] / 2 + o.size[1]) expect(o)
    }
  }

  const touches = (o, base) => {
    const a = worldAABB(o), b = worldAABB(base)
    return [0, 1, 2].every(k => a.min[k] <= b.max[k] + 0.02 && a.max[k] >= b.min[k] - 0.02)
  }
  const SIDES = { '+x': [1, 0, 0], '-x': [-1, 0, 0], '+z': [0, 0, 1], '-z': [0, 0, -1] }
  for (const [si, f] of surfaces.entries()) {
    const label = `surfaces[${si}]`, base = resolved.get(f.part)
    if (!base) fail(`${label}.part "${f.part}" does not exist.`)
    const row = { id: f.id ?? nextSys('surface'), type: f.type, part: base.id }
    if (f.type === 'conveyor') {
      if (base.dynamic) fail(`${label}: the belt "${f.part}" must be a fixed part (dynamic: false).`)
      if (!SIDES[f.direction ?? '+x']) fail(`${label}.direction must be "+x", "-x", "+z" or "-z", in the belt's own frame.`)
      row.speed = checkNum(f.speed ?? 1, -20, 20, `${label}.speed`)
      row.direction = SIDES[f.direction ?? '+x']
    } else if (f.type === 'bouncy') {
      if (f.launchSpeed !== undefined && f.restitution !== undefined) fail(`${label}: give launchSpeed or restitution, not both.`)
      if (f.restitution !== undefined) row.restitution = checkNum(f.restitution, 0, 1, `${label}.restitution`)
      else row.launch = checkNum(f.launchSpeed ?? 6, 0.1, 60, `${label}.launchSpeed`)
    } else if (f.type === 'icy') {
      row.grip = checkNum(f.friction ?? 0.02, 0, 1, `${label}.friction`)
    } else if (f.type === 'sticky') {
      row.grip = checkNum(f.friction ?? 1.2, 0, 10, `${label}.friction`)
      row.strength = checkNum(f.strength ?? 30, 0, 1e5, `${label}.strength`)
    } else fail(`${label}.type "${f.type}" unsupported. Use "conveyor", "bouncy", "icy" or "sticky".`)
    if (f.on === false) row.on = false
    system('surfaces', row)
    if (f.type === 'conveyor' || row.launch !== undefined) for (const o of items) if (o !== base && touches(o, resolved.get(base.id))) expect(o)
  }
  for (const [gi, g] of magnets.entries()) {
    const label = `magnets[${gi}]`
    if ((g.part === undefined) === (g.center === undefined)) fail(`${label} needs either "part" or "center".`)
    if (g.part !== undefined && !resolved.has(g.part)) fail(`${label}.part "${g.part}" does not exist.`)
    for (const id of g.only ?? []) if (!resolved.get(id)?.dynamic) fail(`${label}.only "${id}" must be a dynamic part.`)
    const falloff = g.falloff ?? 'inverse_square'
    if (!['constant', 'linear', 'inverse_square'].includes(falloff)) fail(`${label}.falloff must be "constant", "linear" or "inverse_square".`)
    system('magnets', {
      id: g.id ?? nextSys('magnet'), ...(g.name ? { name: g.name } : {}),
      ...(g.part !== undefined ? { part: g.part } : { center: checkVec3(g.center, `${label}.center`).map(r4) }),
      strength: checkNum(g.strength ?? 20, -1e5, 1e5, `${label}.strength`), range: checkNum(g.range ?? 3, 0.05, 200, `${label}.range`, { gtZero: true }),
      falloff, ...(g.only ? { only: g.only } : {}), ...(g.on === false ? { on: false } : {}),
    })
    const centre = g.center ?? resolved.get(g.part).pos
    if (g.on !== false) for (const o of items) {
      if (o.id !== g.part && (!g.only || g.only.includes(o.id)) && Math.hypot(...o.pos.map((v, k) => v - centre[k])) < (g.range ?? 3)) expect(o)
    }
  }

  for (const [fi, f] of fields.entries()) {
    world.systems.fields.push({
      id: f.id ?? nextSys('f'),
      type: 'acceleration',
      enabled: f.enabled ?? true,
      center: checkVec3(f.center, `fields[${fi}].center`).map(r4),
      size: checkVec3(f.size, `fields[${fi}].size`).map(n => checkNum(n, 0.05, 80, `fields[${fi}].size`, { gtZero: true })),
      acceleration: checkVec3(f.acceleration, `fields[${fi}].acceleration`).map(r4),
    })
  }

  for (const [mi, m] of movers.entries()) {
    const body = resolved.get(m.body)
    if (!body?.dynamic) fail(`movers[${mi}].body "${m.body}" must reference a dynamic part.`)
    const ax = m.axis === 'x' || m.axis === 0 ? 0 : m.axis === 'y' || m.axis === 1 ? 1 : 2
    if (m.type === 'follow') {
      const tgt = resolved.get(m.target)
      if (!tgt || tgt.id === body.id) fail(`movers[${mi}].target "${m.target}" must reference another part.`)
      world.systems.agents.push({
        id: m.id ?? nextSys('a'),
        type: 'follow',
        body: body.id,
        target: tgt.id,
        axis: ax,
        limit: checkNum(m.limit ?? 14, 1, 200, `movers[${mi}].limit`, { gtZero: true }),
        ...(m.on === false ? { enabled: false } : {}),
      })
    } else if (m.type === 'patrol') {
      world.systems.agents.push({
        id: m.id ?? nextSys('a'),
        type: 'patrol',
        body: body.id,
        axis: ax,
        origin: r4(m.origin ?? body.pos[ax]),
        amplitude: checkNum(m.amplitude ?? 1.5, 0.05, 25, `movers[${mi}].amplitude`, { gtZero: true }),
        frequency: checkNum(m.frequency ?? 0.45, 0.05, 4, `movers[${mi}].frequency`, { gtZero: true }),
        phase: r4(m.phase ?? 0),
        limit: checkNum(m.limit ?? 48, 1, 200, `movers[${mi}].limit`, { gtZero: true }),
        ...(m.on === false ? { enabled: false } : {}),
        ...(m.allowStaticContact ? { allowStaticContact: true } : {}),
      })
    } else {
      fail(`movers[${mi}].type "${m.type}" unsupported. Use "patrol" or "follow".`)
    }
  }

  // Triggers come last, because they refer to everything above.
  const all = Object.values(world.systems).flat()
  const lookup = (ref, label) => {
    const id = String(ref ?? '')
    const hits = all.filter(o => o.id === id || o.name === id)
    if (hits.length) return [hits[0].id]
    const pins = all.filter(o => o.id.startsWith(`${id}_pin_`))
    if (pins.length) return pins.map(o => o.id)
    fail(`${label} "${id}" is not the id of a joint, rope, field, mover, water, surface or magnet.`)
  }
  for (const [ti, t] of triggers.entries()) {
    const label = `triggers[${ti}]`, w = t.when ?? {}
    const kinds = ['touch', 'zone', 'time', 'broken'].filter(k => w[k] !== undefined || w.type === k)
    if (kinds.length !== 1) fail(`${label}.when needs one of: "touch" (a part to press), "zone" {center, size}, "time" in seconds, or "broken" (a rope or joint).`)
    const type = kinds[0], value = w[type]
    const when = { type }
    if (type === 'time') when.at = checkNum(value ?? w.at, 0, 60, `${label}.when.time`)
    else if (type === 'broken') when.target = lookup(value ?? w.target, `${label}.when.broken`)[0]
    else {
      const by = w.by ?? w.body
      if (by !== undefined && by !== 'any') {
        if (!resolved.get(by)?.dynamic) fail(`${label}.when.by "${by}" must be a dynamic part, or leave it out for any part.`)
        when.body = by
      }
      if (type === 'touch') {
        when.target = value ?? w.target
        if (!resolved.has(when.target)) fail(`${label}.when.touch "${when.target}" does not exist.`)
      } else {
        const z = typeof value === 'object' ? value : w
        when.center = checkVec3(z.center, `${label}.when.zone.center`).map(r4)
        when.size = checkVec3(z.size, `${label}.when.zone.size`).map(n => checkNum(n, 0.02, 200, `${label}.when.zone.size`, { gtZero: true }))
      }
    }
    if (!Array.isArray(t.do) || !t.do.length) fail(`${label}.do must list at least one action.`)
    const actions = t.do.flatMap((d, k) => {
      const at = `${label}.do[${k}]`
      const action = { open: 'on', start: 'on', close: 'off', stop: 'off', cut: 'break' }[d.action] ?? d.action
      if (action === 'release') {
        const o = resolved.get(d.target)
        if (!o?.dynamic) fail(`${at}: "${d.target}" must be a dynamic part. It is held still until released.`)
        if (o.id === spec.actor) fail(`${at}: the launch object cannot also be held.`)
        if (type === 'time') expect(o)
        return [{ action, target: o.id }]
      }
      if (!['on', 'off', 'toggle', 'break'].includes(action)) fail(`${at}.action "${d.action}" unsupported. Use on, off, toggle, open, release or break.`)
      return lookup(d.target, `${at}.target`).map(target => {
        const o = all.find(x => x.id === target)
        const joint = world.systems.joints.includes(o), link = world.systems.links?.includes(o)
        if (action === 'break' ? !joint && !link : link || joint && !o.motor) {
          fail(`${at}: "${d.target}" ${action === 'break' ? 'is not a joint or rope, so it cannot break' : 'has no motor to switch'}.`)
        }
        if (type === 'time') { expect(resolved.get(o.a)); expect(resolved.get(o.b)); expect(resolved.get(o.body)) }
        return { action, target }
      })
    })
    system('triggers', { id: t.id ?? nextSys('trigger'), ...(t.name ? { name: t.name } : {}), when, mode: t.mode ?? 'once', do: actions })
  }

  if (Object.values(world.systems).every(rows => !rows.length)) delete world.systems
  drawEffects(world)

  const apertures = []
  for (const [oi, op] of openings.entries()) {
    if (!VALID_OPENING_KINDS.has(op.kind)) {
      fail(`openings[${oi}].kind "${op.kind}" invalid. Use: ${[...VALID_OPENING_KINDS].join(', ')}.`)
    }
    const deps = (op.deps ?? []).filter(id => resolved.has(id))
    if (!deps.length) {
      fail(`openings[${oi}] ("${op.name}") must list at least one valid supporting part ID in "deps" so geometry edits update or invalidate the opening.`)
    }
    if (op.axis !== undefined && ![0, 1, 2].includes(op.axis)) fail(`openings[${oi}].axis must be 0 (x), 1 (y) or 2 (z).`)
    for (const k of ['x', 'y', 'z']) {
      const lo = op[k + 'Min'], hi = op[k + 'Max']
      if (lo != null && hi != null && !(lo < hi)) fail(`openings[${oi}] ("${op.name ?? op.kind}"): ${k}Min must be below ${k}Max.`)
    }
    apertures.push(buildAperture({
      id: op.id ?? nextSys('ap'),
      name: op.name ?? op.kind,
      kind: op.kind,
      axis: op.axis ?? 0,
      plane: op.plane,
      xMin: op.xMin, xMax: op.xMax,
      yMin: op.yMin, yMax: op.yMax,
      zMin: op.zMin, zMax: op.zMax,
      wallTop: op.wallTop ?? op.yMax,
      expectedDir: op.expectedDir ?? null,
      wallIds: deps,
      items,
    }))
  }

  // Resolve launch actor
  let actorIndex = -1
  if (spec.actor !== undefined) {
    actorIndex = items.findIndex(o => o.id === spec.actor || o.name === spec.actor)
    if (actorIndex < 0) fail(`actor "${spec.actor}" does not match any part ID or name.`)
    if (!items[actorIndex].dynamic) fail(`actor "${spec.actor}" must be dynamic: true.`)
  } else {
    actorIndex = items.findIndex(o => o.dynamic)
    if (actorIndex < 0) fail('Scene needs at least one dynamic part to launch (set dynamic: true on your launch object).')
  }

  // Attach apertures + builder metadata before goal compilation
  const cleanSpec = structuredClone(spec)
  delete cleanSpec._source
  world.context = {
    ...emptyContext(),
    extensions: {
      ...(apertures.length ? { apertures } : {}),
      builder: {
        source: spec._source ?? JSON.stringify(cleanSpec, null, 2),
        scene: cleanSpec,
        goal: spec.goal ?? '',
        actor: items[actorIndex].id,
        assumptions: spec.assumptions ?? [],
      },
    },
  }

  validate(world, new Map())

  // 1. Synchronous geometry preflight (exact wedge/cylinder/cone SAT; when Rapier preflight
  // also runs, defer complex/rotated pairs to Rapier's exact GJK/EPA contactCollider)
  const geomIssues = preflightGeometry(world, { tol: 0.005, deferComplexToRapier: runRapierPreflight })
  if (geomIssues.length) {
    const top = geomIssues[0]
    fail(`Collision preflight failed: "${top.a}" overlaps "${top.b}" by ${(top.depth * 100).toFixed(1)} cm (${top.kind}). Separate them or adjust height/placement.`)
  }

  // 2. Exact Rapier preflight (when physics WASM is loaded)
  if (runRapierPreflight) {
    const rapIssues = preflightRapier(world, { tol: 0.006 })
    if (rapIssues.length) {
      const top = rapIssues[0]
      fail(`Rapier collision preflight failed: "${top.a}" overlaps "${top.b}" by ${(top.depth * 100).toFixed(1)} cm (${top.kind}). Separate them or adjust placement.`)
    }
  }

  // 3. 2-second zero-launch settle stability check
  let settleIssues = []
  if (runSettle) {
    settleIssues = runSettleTest(world, { seconds: 2, expectMotionIds })
    if (settleIssues.length) {
      fail(`Settle test failed (2 s zero launch): ${settleIssues[0].fix}`)
    }
  }

  // 4. Compile goal (either assistant-provided structured goal_checks or built-in English parser).
  // When allowUnparsedGoal is true and ONLY the goal wording fails, still return the compiled 3D world
  // with needsGoalChecks: true so the UI previews the scene and offers the repair prompt!
  const goal = spec.goal?.trim() || 'Travel 3 m'
  const hasChecks = Array.isArray(spec.goal_checks) && spec.goal_checks.length > 0
  let compiled = null, goalError = null
  try {
    compiled = compileScenario(goal, {
      engine: 'rapier',
      world,
      actor: actorIndex,
      ...(hasChecks ? { goalChecks: spec.goal_checks } : {}),
    })
  } catch (err) {
    if (!allowUnparsedGoal || hasChecks) throw err
    goalError = err.message
  }
  const needsGoalChecks = Boolean(goalError)
  const goalSource = needsGoalChecks ? 'needs_checks' : hasChecks ? 'assistant_checks' : 'parser'
  world.context.extensions.builder.goal = goal
  world.context.extensions.builder.goalSource = goalSource
  if (hasChecks) world.context.extensions.builder.goalChecks = structuredClone(spec.goal_checks)
  const deadline = compiled ? Math.max(0, ...compiled.goal.rules.map(r => r.deadline ?? 0)) : 0
  const seconds = [4, 6, 10].find(s => s >= Math.max(4, deadline)) ?? 6

  return {
    world,
    actor: actorIndex,
    goal,
    compiledGoal: compiled ? compiled.goal : null,
    goalSource,
    needsGoalChecks,
    ...(goalError ? { goalError } : {}),
    ...(hasChecks ? { goalChecks: structuredClone(spec.goal_checks) } : {}),
    lines: compiled ? compiled.lines : [],
    seconds,
    scene: cleanSpec,
    expectMotionIds,
    settleIssues,
    assumptions: spec.assumptions ?? [],
    variation: { fixed: true, parameters: [] },
    warnings: [],
    defaults: spec.assumptions ?? [],
  }
}
