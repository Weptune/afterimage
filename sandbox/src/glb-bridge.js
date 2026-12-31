/**
 * Zero-JSON 3D Model (.glb/.gltf/.obj/.stl/.fbx) -> Afterimage Unified Workspace Extractor
 * + Strict Natural-Language Objective Parser with Explicit Predicates & Simplification Disclosure.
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
const VESSEL_RE = /\b(bowl|dish|cup|mug|basket|bucket|pot|vase|goblet|bin|tray)\b/i
const FLAT_BOX_GOAL_RE = /\b(bay|pad|dock|zone|mat|platform|area|square|box|slot)\b/i
const ACTOR_RE = /\b(ball|marble|puck|package|parcel|crate|slider|box|cube|block|can|bottle)\b/i
const HAZARD_RE = /\b(fragile|glass|beaker|hazard|forbidden|mug|vase|goblet)\b/i
const FLOOR_RE = /\b(table|tabletop|floor|ground|desk|board|stage|platform|slab|surface|counter|countertop)\b/i

const MAX_NATIVE_ACTOR_DIM_M = 5.0
const MAX_AUTO_ACTOR_DIM_M = 2.5
const MIN_ACTOR_DIM_M = 0.03

const STOP_WORDS = new Set([
  'the', 'a', 'an', 'any', 'all', 'this', 'that', 'my', 'our', 'of', 'on', 'at', 'by', 'for', 'with',
  'move', 'get', 'send', 'slide', 'launch', 'push', 'roll', 'put', 'place', 'shoot', 'throw', 'deliver',
  'hit', 'hitting', 'touch', 'touching', 'collide', 'colliding', 'bump', 'bumping', 'strike', 'striking',
  'contact', 'contacting', 'avoid', 'avoiding', 'without', 'fully', 'completely', 'entirely', 'fit',
  'near', 'close', 'next', 'to', 'into', 'onto', 'in', 'inside', 'toward', 'towards', 'reach', 'from',
  'please', 'can', 'you', 'make', 'sure', 'it', 'goes', 'lands', 'stops', 'stays',
])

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

export function isPartValidActorSize(part) {
  if (!part || !Array.isArray(part.size)) return false
  const mx = Math.max(...part.size)
  const mn = Math.min(...part.size)
  return mx <= MAX_NATIVE_ACTOR_DIM_M && mn >= MIN_ACTOR_DIM_M
}

/**
 * Unpack an external 3D file (.glb/.gltf/.obj/.stl/...) into editable Workspace parts + visual meshes.
 * Never rejects an environment solely because no small movable actor was auto-detected; instead flags
 * needsActorSelection so the user can choose an actor or place a standard test actor before simulating.
 */
export async function extractGlbToWorkspaceImport(files, opts = {}) {
  const fileList = Array.from(files)
  if (!fileList.length) throw Error('Select a 3D model file (.glb, .gltf, .obj, .stl).')
  const suffix = ext(fileList[0].name)
  if (!MODEL_FORMATS.has(suffix)) {
    throw Error(`Unsupported 3D format '.${suffix}'. Supported: ${[...MODEL_FORMATS].join(', ')}.`)
  }
  const upAxis = opts.upAxis === 'z' ? 'z' : 'y'
  const source = await unpack(fileList, 'things')
  const { entries, found } = await placeThings(source, suffix, 'auto')
  if (!entries.length) throw Error('No visible 3D parts could be extracted from this model.')

  // 1. Detect primary horizontal support surface (tabletop / floor), honoring optional Z-up -> Y-up reorientation
  let supportIdx = -1
  let bestFloorScore = -1
  const rawMeta = entries.map(({ asset, item }, i) => {
    const rawPos = item.pos
    const rawSize = item.size
    // Rotate -90 deg around X when source asset is Z-up: (x, y, z) -> (x, z, -y)
    const pos = upAxis === 'z' ? [rawPos[0], rawPos[2], -rawPos[1]] : [rawPos[0], rawPos[1], rawPos[2]]
    const [sx, sy, sz] = upAxis === 'z' ? [rawSize[0], rawSize[2], rawSize[1]] : rawSize
    const area = sx * sz
    const flatness = area / Math.max(0.001, Math.max(0.01, sy) * Math.max(sx, sz))
    const bottomY = pos[1] - sy * 0.5
    const topY = pos[1] + sy * 0.5
    const nameMatch = FLOOR_RE.test(item.name) || FLOOR_RE.test(asset.name)
    return { i, asset, item: { ...item, pos, size: [sx, sy, sz] }, sx, sy, sz, area, flatness, bottomY, topY, nameMatch }
  })

  for (const m of rawMeta) {
    if (rawMeta.length === 1) break
    const isFlatWide = m.sx > 0.6 && m.sz > 0.6 && m.sy < Math.min(m.sx, m.sz) * 0.45
    const score = (m.nameMatch ? 12 : 0) + (isFlatWide ? m.area * 2.0 + Math.min(10, m.flatness) : 0) - m.bottomY * 4.0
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
    ? [Math.max(1.5, Math.min(60.0, Number(support.sx.toFixed(3)))), Math.max(1.5, Math.min(60.0, Number(support.sz.toFixed(3))))]
    : [Math.max(2.5, Math.min(60.0, Number((allSize.x * 1.4).toFixed(3)))), Math.max(2.5, Math.min(60.0, Number((allSize.z * 1.4).toFixed(3))))]
  const floorCenterXZ = support
    ? [Number(support.item.pos[0].toFixed(3)), Number(support.item.pos[2].toFixed(3))]
    : [Number(allCenter.x.toFixed(3)), Number(allCenter.z.toFixed(3))]

  // 2. Build editable part descriptors (keeping original Three.js visual meshes, zero silent caps!)
  const parts = []
  const elevatedParts = []
  const oversizedParts = []
  for (const m of rawMeta) {
    const t = found.things[m.i]
    const relY = m.item.pos[1] - supportTopY
    const kind = inferColliderKind(m.asset, [m.sx, m.sy, m.sz])
    const isFloor = (m.i === supportIdx)
    const thinWall = !isFloor && Math.max(m.sx, m.sz) / Math.max(0.01, Math.min(m.sx, m.sz)) > 4.5 && Math.max(m.sx, m.sz) > floorSizeXZ[0] * 0.45
    const nm = (m.item.name || m.asset.name || `Part ${m.i + 1}`).slice(0, 44)
    const isVessel = !isFloor && (VESSEL_RE.test(nm) || VESSEL_RE.test(m.asset.name))

    let role = 'obstacle'
    if (isFloor) role = 'floor'
    else if (WALL_RE.test(nm) || WALL_RE.test(m.asset.name) || thinWall) role = 'wall'
    else if (GOAL_RE.test(nm) || GOAL_RE.test(m.asset.name)) role = 'goal_candidate'
    else if (HAZARD_RE.test(nm) || HAZARD_RE.test(m.asset.name)) role = 'hazard'

    const bottomRel = relY - m.sy * 0.5
    if (!isFloor && bottomRel > 0.15) {
      elevatedParts.push(`${nm} (y=${bottomRel.toFixed(2)} m above floor)`)
    }
    if (!isFloor && Math.max(m.sx, m.sy, m.sz) > MAX_NATIVE_ACTOR_DIM_M) {
      oversizedParts.push(`${nm} (${Math.max(m.sx, m.sy, m.sz).toFixed(2)} m)`)
    }

    const vis = m.asset.model.clone(true)
    vis.scale.setScalar(found.unit)
    if (upAxis === 'z') {
      const wrap = new T.Group()
      vis.rotation.x = -Math.PI / 2
      wrap.add(vis)
      m._vis = wrap
    } else {
      m._vis = vis
    }

    parts.push({
      id: slug(nm, m.i),
      name: nm,
      rawName: m.asset.name || m.item.name,
      kind,
      role,
      isVessel,
      isUserAdded: false,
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
      visual: m._vis,
    })
  }

  // 3. Pick default primary movable actor ONLY among valid actor-sized non-floor parts!
  const nonFloor = parts.filter(p => p.role !== 'floor')
  const validAutoActors = nonFloor.filter(
    p => Math.max(...p.size) <= MAX_AUTO_ACTOR_DIM_M && Math.min(...p.size) >= MIN_ACTOR_DIM_M
  )

  let actorPart =
    validAutoActors.find(p => p.suggestedMovable && ACTOR_RE.test(p.name) && p.role !== 'goal_candidate' && p.role !== 'wall') ||
    validAutoActors.find(p => ACTOR_RE.test(p.name) && p.role !== 'goal_candidate' && p.role !== 'wall') ||
    validAutoActors.filter(p => p.suggestedMovable && p.role !== 'goal_candidate' && p.role !== 'wall')
      .sort((a, b) => (a.size[0] * a.size[1] * a.size[2]) - (b.size[0] * b.size[1] * b.size[2]))[0] ||
    validAutoActors.find(p => p.role !== 'wall' && p.role !== 'goal_candidate') ||
    validAutoActors[0] ||
    null

  let needsActorSelection = false
  let actorSelectionReason = null
  if (actorPart) {
    actorPart.role = 'actor'
  } else {
    needsActorSelection = true
    actorSelectionReason = nonFloor.length
      ? `No extracted part fits the movable actor size limit (<= ${MAX_AUTO_ACTOR_DIM_M} m auto / <= ${MAX_NATIVE_ACTOR_DIM_M} m max). Oversized parts: ${oversizedParts.join(', ') || 'none'}. Select a valid part or place a standard test actor before simulating.`
      : 'Imported 3D model contains only a floor/surface mesh. Place a standard test actor on the floor before simulating.'
  }

  // Pick goal target: first goal_candidate != actor
  let goalPart = nonFloor.find(p => (!actorPart || p.id !== actorPart.id) && p.role === 'goal_candidate') || null
  if (goalPart) {
    goalPart.role = 'goal'
  }
  for (const p of nonFloor) {
    if (p.role === 'goal_candidate') p.role = 'obstacle'
  }

  const simplifications = [
    `Extracted ${parts.length} parts (${nonFloor.length} non-floor); zero parts silently capped or dropped.`,
    'Planar tabletop solver approximates non-floor solids as primitive Box/Cylinder/Ball colliders on a flat horizontal slab.',
  ]
  if (elevatedParts.length) {
    simplifications.push(`Elevated/multi-level geometry not modeled vertically in planar mode: ${elevatedParts.slice(0, 5).join(', ')}${elevatedParts.length > 5 ? ` (+${elevatedParts.length - 5} more)` : ''}.`)
  }
  if (oversizedParts.length) {
    simplifications.push(`Architectural/oversized meshes (> ${MAX_NATIVE_ACTOR_DIM_M} m, treated as static): ${oversizedParts.slice(0, 5).join(', ')}.`)
  }
  if (goalPart?.isVessel) {
    simplifications.push(`Target '${goalPart.name}' is a hollow vessel: its mesh is removed from planar collision geometry and 3D rim/containment is declined unless you explicitly accept center proximity.`)
  }

  const title = `${stem(fileList[0].name)} (Imported ${suffix.toUpperCase()})`
  return {
    sourceFileName: fileList[0].name,
    sourceFiles: fileList,
    upAxis,
    format: suffix,
    title,
    unitMetres: found.unit,
    unitFrom: found.unitFrom,
    floorSizeXZ,
    floorCenterXZ,
    supportTopY,
    parts,
    needsActorSelection,
    actorSelectionReason,
    simplifications,
    manualChanges: upAxis === 'z' ? ['User re-oriented imported model from Z-up to Y-up.'] : [],
  }
}

/**
 * Explicitly place a standard movable test actor on an open spot inside the imported floor bounds
 * (for architectural/room GLBs that contain no movable small object). Recorded transparently in manualChanges.
 */
export function addStandardTestActor(imp, opts = {}) {
  for (const p of imp.parts) {
    if (p.role === 'actor') p.role = 'obstacle'
  }
  const existingIdx = imp.parts.findIndex(p => p.id === 'user_test_actor')
  if (existingIdx >= 0) imp.parts.splice(existingIdx, 1)

  const [fx, fz] = imp.floorSizeXZ
  const [cx, cz] = imp.floorCenterXZ
  const size = opts.size || [0.36, 0.30, 0.36]
  const mass = opts.mass ?? 1.0
  const kind = opts.kind || 'Box'

  // Pick a clear start spot on the floor (preferring left/negative side along longest floor axis, avoiding existing obstacles)
  const statics = imp.parts.filter(p => p.role !== 'floor' && p.role !== 'goal')
  const candidates = opts.posXZ
    ? [opts.posXZ]
    : [
        [cx - fx * 0.28, cz],
        [cx - fx * 0.22, cz - fz * 0.18],
        [cx - fx * 0.22, cz + fz * 0.18],
        [cx, cz - fz * 0.28],
        [cx, cz + fz * 0.28],
        [cx, cz],
      ]

  const isFree = ([px, pz]) => {
    if (Math.abs(px - cx) > fx * 0.45 || Math.abs(pz - cz) > fz * 0.45) return false
    for (const s of statics) {
      // Ignore enclosing giant room shells when checking floor-level collisions
      if (Math.max(...s.size) > MAX_NATIVE_ACTOR_DIM_M) continue
      const dx = Math.abs(px - s.pos[0]) - (s.size[0] * 0.5 + size[0] * 0.5 + 0.08)
      const dz = Math.abs(pz - s.pos[2]) - (s.size[2] * 0.5 + size[2] * 0.5 + 0.08)
      if (dx < 0 && dz < 0) return false
    }
    return true
  }

  const chosen = candidates.find(isFree) || [cx - fx * 0.25, cz]
  const actor = {
    id: 'user_test_actor',
    name: opts.name || 'Test Slider',
    rawName: 'user_test_actor',
    kind,
    role: 'actor',
    isVessel: false,
    isUserAdded: true,
    suggestedMovable: true,
    whyStatic: null,
    pos: [Number(chosen[0].toFixed(3)), Number((size[1] * 0.5 + 0.005).toFixed(4)), Number(chosen[1].toFixed(3))],
    size: [...size],
    mass,
    friction: 0.21,
    bounce: 0.38,
    drag: 0.04,
    visual: null,
  }
  imp.parts.unshift(actor)
  imp.needsActorSelection = false
  imp.actorSelectionReason = null
  const note = `User placed standard ${kind} test actor (${size[0]}x${size[1]}x${size[2]} m, ${mass} kg) at (${actor.pos[0]}, ${actor.pos[2]}).`
  imp.manualChanges = [...(imp.manualChanges || []), note]
  return actor
}

/**
 * Convert an editable GLB import state into an authoritative 'afterimage_rigid_scene_v1' payload.
 */
export function buildSceneFromImportedGlb(imp, opts = {}) {
  const actor = imp.parts.find(p => p.role === 'actor')
  if (!actor) throw Error('Select a valid object as the movable Actor (or place a test actor) before simulating.')
  if (!isPartValidActorSize(actor)) {
    throw Error(
      `Selected actor '${actor.name}' has dimensions [${actor.size.join(', ')}] m outside simulator actor limit [${MIN_ACTOR_DIM_M}, ${MAX_NATIVE_ACTOR_DIM_M}] m. Select a smaller object or place a standard test actor.`
    )
  }

  const goalPart = imp.parts.find(p => p.role === 'goal')
  const goalXZ = opts.goalXZ
    ? opts.goalXZ
    : goalPart
      ? [goalPart.pos[0], goalPart.pos[2]]
      : [
          Number((imp.floorCenterXZ[0] + imp.floorSizeXZ[0] * 0.26).toFixed(3)),
          Number((imp.floorCenterXZ[1] + imp.floorSizeXZ[1] * 0.14).toFixed(3)),
        ]

  // Honest geometric target dimensions — NEVER inflate bowl/target radius beyond actual mesh!
  const goalHalfExtents = opts.goalHalfExtentsXZ
    ? opts.goalHalfExtentsXZ
    : goalPart
      ? [
          Number(Math.max(0.08, goalPart.size[0] * 0.5).toFixed(4)),
          Number(Math.max(0.08, goalPart.size[2] * 0.5).toFixed(4)),
        ]
      : [
          Number(Math.max(0.28, Math.min(0.58, imp.floorSizeXZ[0] * 0.08)).toFixed(4)),
          Number(Math.max(0.28, Math.min(0.58, imp.floorSizeXZ[0] * 0.08)).toFixed(4)),
        ]
  const goalRadius = opts.goalRadiusM
    ? opts.goalRadiusM
    : goalPart
      ? Number(Math.max(0.08, Math.max(goalPart.size[0], goalPart.size[2]) * 0.5).toFixed(4))
      : goalHalfExtents[0]
  const goalLabel = opts.goalLabel || (goalPart ? goalPart.name : 'Target Zone')
  const isVessel = opts.isVessel !== undefined ? Boolean(opts.isVessel) : Boolean(goalPart?.isVessel)
  const goalPredicate = opts.goalPredicate || (isVessel ? 'contain_in_vessel' : 'center_near')

  // Align canonical launch axis with the table/room's natural corridor axis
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
  const activeSimpls = [...(imp.simplifications || [])]
  for (const p of imp.parts) {
    if (p.role === 'floor' || p.role === 'actor' || p.role === 'goal') continue
    if (p.role === 'excluded') {
      activeSimpls.push(`User excluded '${p.name}' (${p.size[0].toFixed(2)}x${p.size[2].toFixed(2)} m) from solid box collider (visual only).`)
      continue
    }
    if (p.role === 'hazard') {
      hazards.push({
        id: p.id,
        name: p.name,
        cx: p.pos[0],
        cz: p.pos[2],
        hx: Number(Math.max(0.05, p.size[0] * 0.5).toFixed(4)),
        hz: Number(Math.max(0.05, p.size[2] * 0.5).toFixed(4)),
      })
    } else {
      // Skip enclosing room-wide shells that encompass the actor at t=0, and disclose explicitly!
      const enclosesActor =
        Math.abs(actor.pos[0] - p.pos[0]) < p.size[0] * 0.5 &&
        Math.abs(actor.pos[2] - p.pos[2]) < p.size[2] * 0.5 &&
        Math.max(p.size[0], p.size[2]) > Math.max(imp.floorSizeXZ[0], imp.floorSizeXZ[1]) * 0.75
      if (enclosesActor) {
        activeSimpls.push(`Shell mesh '${p.name}' (${p.size[0].toFixed(2)}x${p.size[2].toFixed(2)} m) encloses actor start as a hollow room shell; omitted from solid box collider (walls not modeled as hollow mesh).`)
        continue
      }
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

  for (const mc of (imp.manualChanges || [])) {
    if (!activeSimpls.includes(mc)) activeSimpls.push(mc)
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
      size: [Math.max(0.04, actor.size[0]), Math.max(0.04, actor.size[1]), Math.max(0.04, actor.size[2])],
      mass: actor.mass,
      friction: actor.friction,
      bounce: actor.bounce,
      drag: actor.drag,
    },
    goal: {
      target_xz: goalXZ,
      radius_m: goalRadius,
      half_extents_xz: goalHalfExtents,
      predicate: goalPredicate,
      is_vessel: isVessel,
      proximity_override_accepted: Boolean(opts.proximityOverrideAccepted),
      label: goalLabel,
    },
    obstacles,
    hazards,
    simplifications: activeSimpls,
    source_provenance: {
      source_file: imp.sourceFileName,
      format: imp.format,
      unit_metres: imp.unitMetres,
      unit_from: imp.unitFrom,
      total_extracted_parts: imp.parts.length,
      manual_changes: [...(imp.manualChanges || [])],
    },
    default_anomaly: opts.anomaly || 'none',
  }
}

function cleanPhraseTokens(phrase) {
  return String(phrase || '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(w => w.length >= 2 && !STOP_WORDS.has(w))
}

function matchEntitiesInPhrase(phrase, pool) {
  const seg = String(phrase || '').toLowerCase().trim()
  if (!seg) return { matches: [], meaningful: false }
  const qToks = cleanPhraseTokens(seg)
  if (!qToks.length) return { matches: [], meaningful: false }

  // 1. Exact full-name substring match (longest names first)
  const exactHits = []
  for (const item of pool) {
    const nm = item.name.toLowerCase()
    if (nm.length >= 2 && seg.includes(nm)) {
      exactHits.push({ item, score: 100 + nm.length })
    }
  }
  if (exactHits.length) {
    exactHits.sort((a, b) => b.score - a.score)
    const bestScore = exactHits[0].score
    const top = exactHits.filter(h => h.score === bestScore).map(h => h.item)
    return { matches: top, meaningful: true }
  }

  // 2. Token overlap scoring
  const scored = []
  for (const item of pool) {
    const iToks = item.name.toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 2)
    let hits = 0
    for (const qt of qToks) {
      if (iToks.some(it => it === qt || it + 's' === qt || qt + 's' === it)) hits += 1
    }
    if (hits > 0) scored.push({ item, score: hits / Math.max(1, iToks.length) + hits * 0.5 })
  }
  if (!scored.length) return { matches: [], meaningful: true }
  scored.sort((a, b) => b.score - a.score)
  const best = scored[0].score
  const top = scored.filter(s => Math.abs(s.score - best) < 1e-6).map(s => s.item)
  return { matches: top, meaningful: true }
}

/**
 * Strictly parse a plain-English objective against the current scene's named objects.
 * - Explicitly distinguishes center_near, center_inside_box, footprint_inside_box, and contain_in_vessel.
 * - Refuses to silently drop unresolved or ambiguous actor, target, or avoidance clauses!
 */
export function parseWorkspaceObjective(promptText, world, importedGlb = null) {
  const raw = String(promptText || '').trim()
  if (!raw) return { ok: false, error: 'Type an objective, e.g. "Move the red package into the loading bay without hitting the glass containers".' }
  const lower = raw.toLowerCase()

  const pool = importedGlb
    ? importedGlb.parts.filter(p => p.role !== 'floor').map(p => ({
        id: p.id, name: p.name, pos: p.pos, size: p.size, role: p.role, isVessel: Boolean(p.isVessel),
      }))
    : (world?.entities || []).map(e => ({
        id: e.entity_id,
        name: e.name,
        pos: e.pose.slice(0, 3),
        size: e.size,
        role: e.dynamic ? 'actor' : e.kind === 'goal_zone' ? 'goal' : e.kind === 'hazard_zone' ? 'hazard' : 'obstacle',
        isVessel: VESSEL_RE.test(e.name),
      }))

  const avoidRe = /\b(?:without\s+(?:hitting|touching|colliding\s+with|striking|bumping)|avoiding|avoid)\b/i
  const avoidIdx = lower.search(avoidRe)
  const mainClause = avoidIdx >= 0 ? raw.slice(0, avoidIdx).trim() : raw
  const avoidRaw = avoidIdx >= 0 ? raw.slice(avoidIdx).replace(avoidRe, '').trim() : ''

  const unresolved = []
  const ambiguous = []
  const result = {
    ok: true,
    rawPrompt: raw,
    actorId: null,
    actorPart: null,
    goalPart: null,
    goalXz: null,
    goalRadiusM: null,
    goalHalfExtentsXZ: null,
    goalPredicate: 'center_near',
    isVesselTarget: false,
    avoidIds: [],
    avoidParts: [],
    notes: [],
  }

  // 1. Check explicit coordinates "(x, z)" in main clause
  const coordMatch = mainClause.match(/\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)/)
  if (coordMatch) {
    result.goalXz = [Number(coordMatch[1]), Number(coordMatch[2])]
    result.goalPredicate = 'center_near'
    result.notes.push(`Target → (${result.goalXz[0]}, ${result.goalXz[1]}) [center_near]`)
  }

  // 2. Match actor + destination phrase + predicate wording
  const destMatch = mainClause.match(/\b(fully\s+inside|completely\s+inside|entirely\s+inside|fit\s+inside|into|inside|onto|near|close\s+to|next\s+to|to|toward|towards|reach)\b/i)
  let destVerb = ''
  if (destMatch) {
    destVerb = destMatch[1].toLowerCase()
    const actorPhrase = mainClause.slice(0, destMatch.index).trim()
    const targetPhrase = mainClause.slice(destMatch.index + destMatch[0].length).replace(/\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)/, '').trim()

    const actorRes = matchEntitiesInPhrase(actorPhrase, pool)
    if (actorRes.meaningful) {
      if (actorRes.matches.length === 1) {
        result.actorId = actorRes.matches[0].id
        result.actorPart = actorRes.matches[0]
        result.notes.push(`Actor → ${actorRes.matches[0].name}`)
      } else if (actorRes.matches.length > 1) {
        ambiguous.push({ clause: 'actor', phrase: actorPhrase, matches: actorRes.matches.map(m => ({ id: m.id, name: m.name })) })
      } else {
        unresolved.push({ clause: 'actor', phrase: actorPhrase })
      }
    }

    if (!coordMatch) {
      const targetPool = pool.filter(p => p.id !== result.actorId)
      const targetRes = matchEntitiesInPhrase(targetPhrase, targetPool)
      if (targetRes.meaningful) {
        if (targetRes.matches.length === 1) {
          const gp = targetRes.matches[0]
          result.goalPart = gp
          result.goalXz = [Number(gp.pos[0].toFixed(4)), Number(gp.pos[2].toFixed(4))]
          result.goalHalfExtentsXZ = [Number(Math.max(0.08, gp.size[0] * 0.5).toFixed(4)), Number(Math.max(0.08, gp.size[2] * 0.5).toFixed(4))]
          result.goalRadiusM = Number(Math.max(0.08, Math.max(gp.size[0], gp.size[2]) * 0.5).toFixed(4))
          result.isVesselTarget = Boolean(gp.isVessel)

          if (/fully|completely|entirely|fit/.test(destVerb)) {
            result.goalPredicate = gp.isVessel ? 'contain_in_vessel' : 'footprint_inside_box'
          } else if (/\b(into|inside)\b/.test(destVerb)) {
            result.goalPredicate = gp.isVessel ? 'contain_in_vessel' : (FLAT_BOX_GOAL_RE.test(gp.name) ? 'center_inside_box' : 'center_near')
          } else if (/\bonto\b/.test(destVerb)) {
            result.goalPredicate = 'center_inside_box'
          } else {
            result.goalPredicate = 'center_near'
          }
          result.notes.push(`Target → ${gp.name} (${result.goalXz[0]}, ${result.goalXz[1]}) [${result.goalPredicate}]`)
        } else if (targetRes.matches.length > 1) {
          ambiguous.push({ clause: 'target', phrase: targetPhrase, matches: targetRes.matches.map(m => ({ id: m.id, name: m.name })) })
        } else {
          unresolved.push({ clause: 'target', phrase: targetPhrase })
        }
      }
    }
  } else if (!coordMatch) {
    const singleRes = matchEntitiesInPhrase(mainClause, pool)
    if (singleRes.matches.length === 1) {
      const gp = singleRes.matches[0]
      result.goalPart = gp
      result.goalXz = [Number(gp.pos[0].toFixed(4)), Number(gp.pos[2].toFixed(4))]
      result.goalHalfExtentsXZ = [Number(Math.max(0.08, gp.size[0] * 0.5).toFixed(4)), Number(Math.max(0.08, gp.size[2] * 0.5).toFixed(4))]
      result.goalRadiusM = Number(Math.max(0.08, Math.max(gp.size[0], gp.size[2]) * 0.5).toFixed(4))
      result.isVesselTarget = Boolean(gp.isVessel)
      result.goalPredicate = gp.isVessel ? 'contain_in_vessel' : 'center_near'
      result.notes.push(`Target → ${gp.name} [${result.goalPredicate}]`)
    } else if (singleRes.matches.length > 1) {
      ambiguous.push({ clause: 'target', phrase: mainClause, matches: singleRes.matches.map(m => ({ id: m.id, name: m.name })) })
    } else if (singleRes.meaningful) {
      unresolved.push({ clause: 'target', phrase: mainClause })
    }
  }

  // 3. Strictly resolve EVERY avoid phrase (never silently ignore an unknown avoid object!)
  if (avoidRaw) {
    const avoidItems = avoidRaw.split(/,|(?:\band\b)|(?:\bor\b)|(?:\bnor\b)/i).map(s => s.trim()).filter(Boolean)
    const avoidPool = pool.filter(p => p.id !== result.actorId && p.id !== result.goalPart?.id)
    for (const seg of avoidItems) {
      const res = matchEntitiesInPhrase(seg, avoidPool)
      if (!res.meaningful) continue
      if (res.matches.length === 1) {
        const hit = res.matches[0]
        if (!result.avoidIds.includes(hit.id)) {
          result.avoidIds.push(hit.id)
          result.avoidParts.push(hit)
          result.notes.push(`Avoid → ${hit.name}`)
        }
      } else if (res.matches.length > 1) {
        ambiguous.push({ clause: 'avoid', phrase: seg, matches: res.matches.map(m => ({ id: m.id, name: m.name })) })
      } else {
        unresolved.push({ clause: 'avoid', phrase: seg })
      }
    }
  }

  const availableNames = pool.map(p => p.name)
  if (unresolved.length || ambiguous.length) {
    const msgs = []
    for (const u of unresolved) {
      msgs.push(`Unknown ${u.clause} object "${u.phrase}" (not found in scene).`)
    }
    for (const a of ambiguous) {
      msgs.push(`Ambiguous ${a.clause} "${a.phrase}" matches multiple objects: ${a.matches.map(m => m.name).join(', ')}.`)
    }
    return {
      ok: false,
      error: `${msgs.join(' ')} Available scene objects: ${availableNames.slice(0, 10).join(', ')}.`,
      unresolved,
      ambiguous,
      availableNames,
      partial: result,
    }
  }

  if (!result.goalXz && !result.avoidIds.length && !result.actorId) {
    return {
      ok: false,
      error: `Could not match any object or coordinate in "${raw}". Available scene objects: ${availableNames.slice(0, 8).join(', ')}.`,
      unresolved: [{ clause: 'objective', phrase: raw }],
      ambiguous: [],
      availableNames,
    }
  }

  result.summary = result.notes.join(' · ')
  return result
}
