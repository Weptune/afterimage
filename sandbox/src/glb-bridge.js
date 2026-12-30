/**
 * Zero-JSON 3D Model (.glb/.gltf/.obj/.stl/.fbx) -> Afterimage Unified Workspace Extractor
 * + Natural-Language Objective Parser.
 *
 * Reuses sandbox/src/import.js (GLTFLoader + Draco + Meshopt + understand.js semantic decomposition)
 * so external 3D environments require ZERO source-code modifications or hand-crafted JSON.
 */
import * as T from 'three'
import { unpack, placeThings, ext, stem, formats } from './import.js'
import { isRound } from './solids.js'

export const MODEL_FORMATS = new Set(formats)

const WALL_RE = /\b(wall|rail|ledge|fence|border|bumper|cushion|curb|guard|barrier_wall|backstop)\b/i
const GOAL_RE = /\b(bowl|dish|bay|target|goal|pad|dock|zone|tray|basket|bin|cup_goal|slot)\b/i
const ACTOR_RE = /\b(ball|marble|puck|package|parcel|crate|slider|box|cube|block|can|bottle)\b/i
const HAZARD_RE = /\b(fragile|glass|beaker|hazard|forbidden|mug|vase|goblet)\b/i
const FLOOR_RE = /\b(table|tabletop|floor|ground|desk|board|stage|platform|slab|surface|counter|countertop)\b/i

function slug(name, idx) {
  const clean = String(name || 'part').toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 20)
  return `glb_${idx + 1}_${clean || 'obj'}`
}

function inferColliderKind(part, size) {
  const [sx, sy, sz] = size
  const mn = Math.min(sx, sy, sz), mx = Math.max(sx, sy, sz)
  if (/\b(ball|marble|sphere|orb)\b/i.test(part.name) || (isRound(part) && mx / Math.max(1e-4, mn) < 1.32)) {
    return 'Ball'
  }
  if (/\b(cylinder|puck|can|cup|mug|bowl|dish|barrel|drum|pillar_round)\b/i.test(part.name) || (isRound(part) && Math.abs(sx - sz) / Math.max(1e-4, Math.max(sx, sz)) < 0.22)) {
    return 'Cylinder'
  }
  return 'Box'
}

/**
 * Unpack an external 3D file (.glb/.gltf/.obj/.stl/...) into editable Workspace parts + visual meshes.
 */
export async function extractGlbToWorkspaceImport(files) {
  const fileList = Array.from(files)
  if (!fileList.length) throw Error('Select a 3D model file (.glb, .gltf, .obj, .stl).')
  const suffix = ext(fileList[0].name)
  if (!MODEL_FORMATS.has(suffix)) {
    throw Error(`Unsupported 3D format '.${suffix}'. Supported: ${[...MODEL_FORMATS].join(', ')}.`)
  }
  const source = await unpack(fileList, 'things')
  const { entries, found } = await placeThings(source, suffix, 'auto')
  if (!entries.length) throw Error('No visible 3D parts could be extracted from this model.')

  // 1. Detect primary horizontal support surface (tabletop / floor)
  let supportIdx = -1
  let bestFloorScore = -1
  const rawMeta = entries.map(({ asset, item }, i) => {
    const [sx, sy, sz] = item.size
    const area = sx * sz
    const flatness = area / Math.max(0.001, sy * Math.max(sx, sz))
    const bottomY = item.pos[1] - sy * 0.5
    const topY = item.pos[1] + sy * 0.5
    const nameMatch = FLOOR_RE.test(item.name) || FLOOR_RE.test(asset.name)
    return { i, asset, item, sx, sy, sz, area, flatness, bottomY, topY, nameMatch }
  })

  for (const m of rawMeta) {
    if (rawMeta.length === 1) break
    const isFlatWide = m.sx > 0.6 && m.sz > 0.6 && m.sy < Math.min(m.sx, m.sz) * 0.45
    const score = (m.nameMatch ? 10 : 0) + (isFlatWide ? m.area * 2.0 + Math.min(8, m.flatness) : 0) - m.bottomY * 4.0
    if ((m.nameMatch || isFlatWide) && score > bestFloorScore) {
      bestFloorScore = score
      supportIdx = m.i
    }
  }

  const support = supportIdx >= 0 ? rawMeta[supportIdx] : null
  const supportTopY = support ? support.topY : 0.0

  // Compute floor extent & center
  const allBox = new T.Box3()
  for (const m of rawMeta) {
    allBox.union(new T.Box3().setFromCenterAndSize(
      new T.Vector3(m.item.pos[0], m.item.pos[1], m.item.pos[2]),
      new T.Vector3(m.sx, m.sy, m.sz),
    ))
  }
  const allSize = allBox.getSize(new T.Vector3())
  const allCenter = allBox.getCenter(new T.Vector3())
  const floorSizeXZ = support
    ? [Math.max(2.0, Number(support.sx.toFixed(3))), Math.max(2.0, Number(support.sz.toFixed(3)))]
    : [Math.max(4.0, Number((allSize.x * 1.4).toFixed(3))), Math.max(4.0, Number((allSize.z * 1.4).toFixed(3)))]
  const floorCenterXZ = support
    ? [Number(support.item.pos[0].toFixed(3)), Number(support.item.pos[2].toFixed(3))]
    : [Number(allCenter.x.toFixed(3)), Number(allCenter.z.toFixed(3))]

  // 2. Build editable part descriptors (keeping original Three.js visual meshes!)
  const parts = []
  for (const m of rawMeta) {
    const t = found.things[m.i]
    const relY = m.item.pos[1] - supportTopY
    const kind = inferColliderKind(m.asset, [m.sx, m.sy, m.sz])
    const isFloor = (m.i === supportIdx)
    const thinWall = !isFloor && Math.max(m.sx, m.sz) / Math.max(0.01, Math.min(m.sx, m.sz)) > 4.5 && Math.max(m.sx, m.sz) > floorSizeXZ[0] * 0.45

    let role = 'obstacle'
    if (isFloor) role = 'floor'
    else if (WALL_RE.test(m.item.name) || WALL_RE.test(m.asset.name) || thinWall) role = 'wall'
    else if (GOAL_RE.test(m.item.name) || GOAL_RE.test(m.asset.name)) role = 'goal_candidate'
    else if (HAZARD_RE.test(m.item.name) || HAZARD_RE.test(m.asset.name)) role = 'hazard'

    // Clone visual group centered at origin and scaled by found.unit so it sits cleanly at part.pos!
    const vis = m.asset.model.clone(true)
    vis.scale.setScalar(found.unit)

    parts.push({
      id: slug(m.item.name || m.asset.name, m.i),
      name: (m.item.name || m.asset.name || `Part ${m.i + 1}`).slice(0, 44),
      rawName: m.asset.name || m.item.name,
      kind,
      role,
      suggestedMovable: Boolean(t?.moves) && !isFloor,
      whyStatic: t?.why || null,
      pos: [
        Number(m.item.pos[0].toFixed(4)),
        Number((isFloor ? relY : Math.max(m.sy * 0.5, relY)).toFixed(4)),
        Number(m.item.pos[2].toFixed(4)),
      ],
      size: [Number(m.sx.toFixed(4)), Number(m.sy.toFixed(4)), Number(m.sz.toFixed(4))],
      mass: Number(Math.max(0.05, Math.min(25.0, t?.mass || 0.8)).toFixed(3)),
      friction: 0.21,
      bounce: kind === 'Ball' ? 0.45 : 0.35,
      drag: kind === 'Ball' ? 0.06 : 0.04,
      visual: vis,
    })
  }

  // 3. Pick default primary movable actor & primary goal target cleanly
  const nonFloor = parts.filter(p => p.role !== 'floor')
  if (!nonFloor.length) throw Error('Imported 3D model only contains a single floor/surface mesh with no movable object.')

  // Prefer explicit actor-named movable object, else smallest movable object, else smallest non-wall object
  let actorPart =
    nonFloor.find(p => p.suggestedMovable && ACTOR_RE.test(p.name) && p.role !== 'goal_candidate' && p.role !== 'wall') ||
    nonFloor.filter(p => p.suggestedMovable && p.role !== 'goal_candidate' && p.role !== 'wall')
      .sort((a, b) => (a.size[0] * a.size[1] * a.size[2]) - (b.size[0] * b.size[1] * b.size[2]))[0] ||
    nonFloor.find(p => p.role !== 'wall' && p.role !== 'goal_candidate') ||
    nonFloor[0]
  actorPart.role = 'actor'

  // Pick goal target: first goal_candidate != actor, else open spot on floor ahead of actor
  let goalPart = nonFloor.find(p => p.id !== actorPart.id && p.role === 'goal_candidate') || null
  if (goalPart) {
    goalPart.role = 'goal'
  }
  // Demote any secondary goal_candidate back to obstacle
  for (const p of nonFloor) {
    if (p.role === 'goal_candidate') p.role = 'obstacle'
  }

  const title = `${stem(fileList[0].name)} (Imported ${suffix.toUpperCase()})`
  return {
    sourceFileName: fileList[0].name,
    format: suffix,
    title,
    unitMetres: found.unit,
    unitFrom: found.unitFrom,
    floorSizeXZ,
    floorCenterXZ,
    supportTopY,
    parts,
  }
}

/**
 * Convert an editable GLB import state into an authoritative 'afterimage_rigid_scene_v1' payload.
 */
export function buildSceneFromImportedGlb(imp, opts = {}) {
  const actor = imp.parts.find(p => p.role === 'actor')
  if (!actor) throw Error('Select one object as the movable Actor before simulating.')

  const goalPart = imp.parts.find(p => p.role === 'goal')
  const goalXZ = opts.goalXZ
    ? opts.goalXZ
    : goalPart
      ? [goalPart.pos[0], goalPart.pos[2]]
      : [
          Number((imp.floorCenterXZ[0] + imp.floorSizeXZ[0] * 0.28).toFixed(3)),
          Number((imp.floorCenterXZ[1]).toFixed(3)),
        ]
  const goalRadius = opts.goalRadiusM
    ? opts.goalRadiusM
    : goalPart
      ? Number(Math.max(0.24, Math.min(0.75, Math.max(goalPart.size[0], goalPart.size[2]) * 0.65)).toFixed(3))
      : Number(Math.max(0.28, Math.min(0.58, imp.floorSizeXZ[0] * 0.08)).toFixed(3))
  const goalLabel = opts.goalLabel || (goalPart ? goalPart.name : 'Target Zone')

  // Align canonical launch axis with the table/room's natural corridor axis (away from actor into floor interior)
  const dxRoom = imp.floorCenterXZ[0] - actor.pos[0]
  const dzRoom = imp.floorCenterXZ[1] - actor.pos[2]
  let launchYawDeg = 0.0
  if (imp.floorSizeXZ[1] > imp.floorSizeXZ[0] * 1.15) {
    launchYawDeg = dzRoom >= 0 ? 90.0 : -90.0
  } else {
    launchYawDeg = dxRoom >= 0 ? 0.0 : 180.0
  }

  const obstacles = []
  const hazards = []
  for (const p of imp.parts) {
    if (p.role === 'floor' || p.role === 'actor' || p.role === 'goal') continue
    if (p.role === 'hazard') {
      hazards.push({
        id: p.id,
        name: p.name,
        cx: p.pos[0],
        cz: p.pos[2],
        hx: Number(Math.max(0.08, p.size[0] * 0.5).toFixed(4)),
        hz: Number(Math.max(0.08, p.size[2] * 0.5).toFixed(4)),
      })
    } else {
      obstacles.push({
        id: p.id,
        name: p.name,
        kind: p.kind === 'Ball' ? 'Ball' : p.kind === 'Cylinder' ? 'Cylinder' : 'Box',
        role: p.role === 'wall' ? 'wall' : 'obstacle',
        pos: [p.pos[0], Math.max(p.size[1] * 0.5, p.pos[1]), p.pos[2]],
        size: [Math.max(0.04, p.size[0]), Math.max(0.04, p.size[1]), Math.max(0.04, p.size[2])],
        rot: [0, 0, 0],
        friction: p.friction,
        bounce: p.role === 'wall' ? 0.68 : 0.55,
      })
    }
  }

  return {
    schema_version: 'afterimage_rigid_scene_v1',
    scene_id: `glb_${stem(imp.sourceFileName).toLowerCase().replace(/[^a-z0-9]+/g, '_').slice(0, 24)}`,
    title: imp.title,
    domain: 'rigid_tabletop',
    gravity: 9.81,
    seconds: 2.4,
    launch_yaw_deg: launchYawDeg,
    floor: {
      friction: 0.21,
      bounce: 0.15,
      slope_deg: 0.0,
      size_xz: imp.floorSizeXZ,
      center_xz: imp.floorCenterXZ,
    },
    actor: {
      name: actor.name,
      kind: actor.kind,
      pos: [actor.pos[0], Number((actor.size[1] * 0.5 + 0.005).toFixed(4)), actor.pos[2]],
      size: [Math.max(0.05, actor.size[0]), Math.max(0.05, actor.size[1]), Math.max(0.05, actor.size[2])],
      mass: actor.mass,
      friction: actor.friction,
      bounce: actor.bounce,
      drag: actor.drag,
    },
    goal: {
      target_xz: goalXZ,
      radius_m: goalRadius,
      label: goalLabel,
    },
    obstacles: obstacles.slice(0, 24),
    hazards: hazards.slice(0, 8),
    default_anomaly: opts.anomaly || 'none',
  }
}

/**
 * Parse a plain-English objective against the current scene's named objects.
 * Examples:
 *   "Get the ball into the bowl without hitting the mug"
 *   "Move the marble to the dish without touching the cup"
 *   "Reach (3.9, 1.6) without hitting the center pillar"
 */
export function parseWorkspaceObjective(promptText, world, importedGlb = null) {
  const raw = String(promptText || '').trim()
  if (!raw) return { ok: false, error: 'Type an objective, e.g. "Get the ball into the bowl without hitting the mug".' }
  const lower = raw.toLowerCase()

  // Collect searchable entity entries (prefer importedGlb parts when active so even target/bowl meshes match!)
  const pool = importedGlb
    ? importedGlb.parts.filter(p => p.role !== 'floor').map(p => ({ id: p.id, name: p.name, pos: p.pos, size: p.size, role: p.role }))
    : (world?.entities || []).map(e => ({
        id: e.entity_id,
        name: e.name,
        pos: e.pose.slice(0, 3),
        size: e.size,
        role: e.dynamic ? 'actor' : e.kind === 'goal_zone' ? 'goal' : e.kind === 'hazard_zone' ? 'hazard' : 'obstacle',
      }))

  const findMention = segment => {
    if (!segment) return null
    const seg = segment.toLowerCase()
    // Longest entity name match first, then individual word match
    const sorted = [...pool].sort((a, b) => b.name.length - a.name.length)
    for (const item of sorted) {
      const nm = item.name.toLowerCase()
      if (nm.length >= 2 && seg.includes(nm)) return item
    }
    for (const item of sorted) {
      const toks = item.name.toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 3)
      if (toks.some(tok => new RegExp(`\\b${tok}s?\\b`).test(seg))) return item
    }
    return null
  }

  // Split avoid clause ("without hitting/touching ...", "avoiding ...", "avoid ...")
  const avoidSplit = lower.split(/\b(?:without\s+(?:hitting|touching|colliding\s+with)|avoiding|avoid)\b/i)
  const mainClause = avoidSplit[0] || ''
  const avoidClause = avoidSplit.slice(1).join(' ')

  const result = { ok: true, actorId: null, goalPart: null, goalXz: null, avoidIds: [], notes: [] }

  // 1. Check explicit coordinates "(x, z)" in main clause
  const coordMatch = mainClause.match(/\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)/)
  if (coordMatch) {
    result.goalXz = [Number(coordMatch[1]), Number(coordMatch[2])]
    result.notes.push(`Target → (${result.goalXz[0]}, ${result.goalXz[1]})`)
  }

  // 2. Match actor + destination phrase: "<move/get/send> <actor> <into/to/onto/in> <goal>"
  const destSplit = mainClause.split(/\b(?:into|onto|to|toward|towards|reach|inside)\b/i)
  if (destSplit.length >= 2) {
    const actorMention = findMention(destSplit[0])
    if (actorMention) {
      result.actorId = actorMention.id
      result.notes.push(`Actor → ${actorMention.name}`)
    }
    const goalMention = findMention(destSplit.slice(1).join(' '))
    if (goalMention && goalMention.id !== result.actorId) {
      result.goalPart = goalMention
      result.goalXz = [Number(goalMention.pos[0].toFixed(3)), Number(goalMention.pos[2].toFixed(3))]
      result.notes.push(`Target → ${goalMention.name} (${result.goalXz[0]}, ${result.goalXz[1]})`)
    }
  } else {
    const singleMention = findMention(mainClause)
    if (singleMention && !result.goalXz) {
      result.goalPart = singleMention
      result.goalXz = [Number(singleMention.pos[0].toFixed(3)), Number(singleMention.pos[2].toFixed(3))]
      result.notes.push(`Target → ${singleMention.name}`)
    }
  }

  // 3. Match avoided objects in avoidClause
  if (avoidClause) {
    for (const item of pool) {
      if (item.id === result.actorId || item.id === result.goalPart?.id) continue
      const nm = item.name.toLowerCase()
      const toks = nm.split(/[^a-z0-9]+/).filter(w => w.length >= 3)
      if ((nm.length >= 2 && avoidClause.includes(nm)) || toks.some(t => new RegExp(`\\b${t}s?\\b`).test(avoidClause))) {
        result.avoidIds.push(item.id)
        result.notes.push(`Avoid → ${item.name}`)
      }
    }
  }

  if (!result.goalXz && !result.avoidIds.length && !result.actorId) {
    const names = pool.slice(0, 6).map(p => p.name).join(', ')
    return {
      ok: false,
      error: `Could not match any object or coordinate in "${raw}". Try naming scene objects (${names}) or coordinates like (3.9, 1.5).`,
    }
  }
  result.summary = result.notes.join(' · ')
  return result
}
