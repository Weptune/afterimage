// Live geometry-bound aperture representation and strict resolution.
// Every procedural opening (doorway, maze baffle opening, arch, tunnel) stores
// its supporting body IDs and reference pose/size so moving, scaling, deleting,
// undoing, or reimporting a world updates or invalidates route verification.

const round4 = x => Math.round(x * 1e4) / 1e4
const maxDiff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])))

export function buildAperture({ id, name, kind, axis = 0, plane, xMin, xMax, yMin, yMax, zMin, zMax, wallTop, expectedDir = null, wallIds = [], items = [] }) {
  const byId = new Map(items.map(o => [o.id, o]))
  const required = wallIds.filter(wid => byId.has(wid))
  const refPos = {}, refSize = {}, refRot = {}
  for (const wid of required) {
    const o = byId.get(wid)
    refPos[wid] = [...o.pos]
    refSize[wid] = [...o.size]
    refRot[wid] = [...o.rot]
  }
  const baseBox = {
    plane: round4(plane),
    xMin: round4(xMin),
    xMax: round4(xMax),
    yMin: round4(yMin),
    yMax: round4(yMax),
    zMin: round4(zMin),
    zMax: round4(zMax),
    wallTop: round4(wallTop ?? yMax),
  }
  return {
    id,
    name,
    kind,
    axis,
    ...(expectedDir != null ? { expectedDir } : {}),
    ...baseBox,
    valid: true,
    deps: { required, refPos, refSize, refRot, baseBox },
  }
}

export function resolveLiveAperture(ap, world) {
  if (!ap) return null
  const deps = ap.deps
  if (!deps || !Array.isArray(deps.required) || !deps.required.length) {
    return {
      ...ap,
      valid: false,
      invalidReason: `${ap.name || 'Opening'} has no supporting geometry references — rebuild the world to verify this route.`,
    }
  }
  const byId = new Map((world.items ?? []).map(o => [o.id, o]))
  const missing = deps.required.filter(id => !byId.has(id))
  if (missing.length) {
    return {
      ...ap,
      valid: false,
      deleted: true,
      invalidReason: `${ap.name} geometry was deleted (${missing.length} supporting piece${missing.length === 1 ? '' : 's'} removed) — rebuild the opening before verifying this route.`,
    }
  }
  // Check whether all supporting bodies preserved orientation, size, and rigid relative layout.
  let refDelta = null
  for (const id of deps.required) {
    const cur = byId.get(id)
    const rPos = deps.refPos[id], rSize = deps.refSize[id], rRot = deps.refRot[id]
    if (maxDiff(cur.rot, rRot) > 0.5) {
      return {
        ...ap,
        valid: false,
        invalidReason: `${ap.name} supporting body “${cur.name}” was rotated — rebuild the opening before verifying this route.`,
      }
    }
    if (maxDiff(cur.size, rSize) > 0.002) {
      return {
        ...ap,
        valid: false,
        invalidReason: `${ap.name} supporting body “${cur.name}” was resized — rebuild the opening before verifying this route.`,
      }
    }
    const delta = [cur.pos[0] - rPos[0], cur.pos[1] - rPos[1], cur.pos[2] - rPos[2]]
    if (!refDelta) refDelta = delta
    else if (maxDiff(delta, refDelta) > 0.005) {
      return {
        ...ap,
        valid: false,
        invalidReason: `${ap.name} supporting pieces moved out of alignment (“${cur.name}”) — move all pieces together or rebuild the opening.`,
      }
    }
  }
  const [dx, dy, dz] = refDelta || [0, 0, 0]
  const dPlane = ap.axis === 1 ? dy : ap.axis === 2 ? dz : dx
  const b = deps.baseBox
  return {
    ...ap,
    plane: round4(b.plane + dPlane),
    xMin: round4(b.xMin + dx),
    xMax: round4(b.xMax + dx),
    yMin: round4(b.yMin + dy),
    yMax: round4(b.yMax + dy),
    zMin: round4(b.zMin + dz),
    zMax: round4(b.zMax + dz),
    wallTop: round4(b.wallTop + dy),
    valid: true,
    deleted: false,
    invalidReason: null,
  }
}

export function resolveLiveApertures(world) {
  const raw = world?.context?.extensions?.apertures
  if (!Array.isArray(raw) || !raw.length) return []
  return raw.map(ap => resolveLiveAperture(ap, world))
}

export function syncLiveApertures(world) {
  const raw = world?.context?.extensions?.apertures
  if (!Array.isArray(raw) || !raw.length) return []
  const live = raw.map(ap => resolveLiveAperture(ap, world))
  world.context.extensions.apertures = live
  return live
}

// Reject a "through" opening that the actor can physically NEVER fully clear:
//  1) Opening narrower than the actor along either perpendicular axis.
//  2) Vertical downward opening (axis=1, expectedDir=-1) whose bottom face yMin is too close
//     to the floor or a container bottom beneath it for the actor to fully exit the slab.
export function checkOpeningClearance(ap, actorItem, world) {
  if (!ap || !actorItem) return { ok: true }
  const ax = ap.axis ?? 0
  const mins = [ap.xMin, ap.yMin, ap.zMin]
  const maxs = [ap.xMax, ap.yMax, ap.zMax]
  const aSize = actorItem.size || [0.6, 0.6, 0.6]
  const axisNames = ['X', 'Y', 'Z']

  for (let k = 0; k < 3; k++) {
    if (k === ax) continue
    const span = maxs[k] - mins[k]
    if (span + 0.05 < aSize[k]) {
      return {
        ok: false,
        reason: `Opening “${ap.name}” (${axisNames[k]} span ${span.toFixed(2)} m) is narrower than ${actorItem.name} (${aSize[k].toFixed(2)} m) and can never be cleared.`,
      }
    }
  }

  const expDir = ap.expectedDir ?? (ax === 1 ? -1 : 1)
  if (ax === 1 && expDir < 0) {
    const actorH = aSize[1]
    // Find highest static floor/bottom directly beneath the opening's XZ footprint
    let supportTop = world?.floor === false ? -Infinity : 0
    for (const o of world?.items || []) {
      if (o.dynamic) continue
      const oxMin = o.pos[0] - o.size[0] / 2, oxMax = o.pos[0] + o.size[0] / 2
      const ozMin = o.pos[2] - o.size[2] / 2, ozMax = o.pos[2] + o.size[2] / 2
      const overlapX = Math.min(oxMax, ap.xMax) - Math.max(oxMin, ap.xMin)
      const overlapZ = Math.min(ozMax, ap.zMax) - Math.max(ozMin, ap.zMin)
      const topY = o.pos[1] + o.size[1] / 2
      // Only consider floors/bottoms that span a substantial fraction of the opening's interior (not side walls!)
      const apW = Math.max(0.05, ap.xMax - ap.xMin), apD = Math.max(0.05, ap.zMax - ap.zMin)
      if (overlapX > apW * 0.45 && overlapZ > apD * 0.45 && topY <= ap.yMin + 0.05) {
        if (topY > supportTop) supportTop = topY
      }
    }
    if (Number.isFinite(supportTop)) {
      const neededYMin = supportTop + actorH
      if (ap.yMin < neededYMin - 0.01) {
        return {
          ok: false,
          reason: `Opening “${ap.name}” (yMin ${ap.yMin.toFixed(2)} m) cannot be fully cleared downward by ${actorItem.name} (${actorH.toFixed(2)} m tall) above the floor/bottom (top ${supportTop.toFixed(2)} m; need yMin ≥ ${neededYMin.toFixed(2)} m). Thin the opening slab to the top rim or use a “Finish inside ${ap.name}” goal.`,
        }
      }
    }
  }

  return { ok: true }
}
