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
