// Shared spatial placement & geometry measurement primitives used by BOTH
// the benchmark faithfulness checker (`benchmark/checker.mjs`) and the live
// AI-answer claims verifier (`src/claims.js`).
import { worldAABB } from './preflight.js'

export const distXZ = (a, b) => Math.hypot(a[0] - b[0], a[2] - b[2])
export const dist3D = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

export function aabbGap(a, b) {
  const dx = Math.max(0, a.min[0] - b.max[0], b.min[0] - a.max[0])
  const dy = Math.max(0, a.min[1] - b.max[1], b.min[1] - a.max[1])
  const dz = Math.max(0, a.min[2] - b.max[2], b.min[2] - a.max[2])
  return Math.hypot(dx, dy, dz)
}

// Seen from above, do two parts overlap, give or take `room`?
const overlapsXZ = (a, b, room) => [0, 2].every(k => a.min[k] <= b.max[k] + Math.min(room, (a.max[k] - a.min[k]) / 2) && a.max[k] >= b.min[k] - Math.min(room, (a.max[k] - a.min[k]) / 2))

export function groupAABB(list) {
  let minX = Infinity, minY = Infinity, minZ = Infinity
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
  for (const o of list) {
    const bb = worldAABB(o)
    if (bb.min[0] < minX) minX = bb.min[0]
    if (bb.min[1] < minY) minY = bb.min[1]
    if (bb.min[2] < minZ) minZ = bb.min[2]
    if (bb.max[0] > maxX) maxX = bb.max[0]
    if (bb.max[1] > maxY) maxY = bb.max[1]
    if (bb.max[2] > maxZ) maxZ = bb.max[2]
  }
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2],
  }
}

// Height of the surface of `b` under the point (x, z). A ramp is read along its slope.
function topAt(b, x, z) {
  const bb = worldAABB(b)
  if (b.kind !== 'Ramp' || Math.abs(b.rot?.[0] || 0) > 1 || Math.abs(b.rot?.[2] || 0) > 1) return bb.max[1]
  const yaw = (b.rot?.[1] || 0) * Math.PI / 180, dx = x - b.pos[0], dz = z - b.pos[2]
  return bb.min[1] + b.size[1] * Math.max(0, Math.min(1, 0.5 - (dx * Math.cos(yaw) - dz * Math.sin(yaw)) / b.size[0]))
}

export function isRestingOn(a, b, { allowSlope = false } = {}) {
  if (a === b) return false
  const aBB = worldAABB(a), bBB = worldAABB(b)
  const inX = a.pos[0] >= bBB.min[0] - 0.05 && a.pos[0] <= bBB.max[0] + 0.05
  const inZ = a.pos[2] >= bBB.min[2] - 0.05 && a.pos[2] <= bBB.max[2] + 0.05
  if (!inX || !inZ) return false
  if (allowSlope && b.kind === 'Ramp') {
    const top = topAt(b, a.pos[0], a.pos[2]), slope = b.size[1] / b.size[0]
    // On a slope the lowest corner sits below the surface height at the centre.
    return aBB.min[1] >= top - 0.05 - slope * (aBB.max[0] - aBB.min[0]) && aBB.min[1] <= top + 0.30
  }
  if (allowSlope) return aBB.min[1] >= bBB.min[1] + 0.02 && aBB.min[1] <= bBB.max[1] + 0.08
  return aBB.min[1] >= bBB.max[1] - 0.06 && aBB.min[1] <= bBB.max[1] + 0.08
}

// Measure whether body A is strictly inside an enclosure formed by either an opening
// OR a set of surrounding boundary parts (e.g., a ring of stones/posts or container walls).
export function isInsideEnclosure(a, bList, openingMatch = null) {
  if (openingMatch) {
    const p = a.pos
    return p[0] >= openingMatch.xMin - 0.05 && p[0] <= openingMatch.xMax + 0.05 &&
      p[1] >= openingMatch.yMin - 0.08 && p[1] <= openingMatch.yMax + 0.25 &&
      p[2] >= openingMatch.zMin - 0.05 && p[2] <= openingMatch.zMax + 0.05
  }
  if (!bList || !bList.length) return false
  if (bList.length === 1) {
    const bb = worldAABB(bList[0])
    const p = a.pos
    const low = worldAABB(a).min[1]
    return p[0] >= bb.min[0] && p[0] <= bb.max[0] && p[2] >= bb.min[2] && p[2] <= bb.max[2] && low >= bb.min[1] - 0.05 && low <= bb.max[1] + 0.08
  }
  // Compute centroid and inner clearance of surrounding parts in XZ (works for rings, pens, buckets, rooms)
  const cx = bList.reduce((s, o) => s + o.pos[0], 0) / bList.length
  const cz = bList.reduce((s, o) => s + o.pos[2], 0) / bList.length
  const gBB = groupAABB(bList)
  // Must be inside overall XZ bounding box of boundary parts
  if (a.pos[0] < gBB.min[0] || a.pos[0] > gBB.max[0] || a.pos[2] < gBB.min[2] || a.pos[2] > gBB.max[2]) {
    return false
  }
  if (worldAABB(a).min[1] > gBB.max[1] + 0.05 || worldAABB(a).max[1] < gBB.min[1]) return false
  // For ring-like enclosures (>= 3 parts around a centroid), also require distXZ(a, centroid) <= max inner radius
  const radii = bList.map(o => distXZ(o.pos, [cx, 0, cz]))
  const minR = Math.min(...radii), maxR = Math.max(...radii)
  const distA = distXZ(a.pos, [cx, 0, cz])
  if (bList.length >= 3 && minR > 0.25 && maxR / Math.max(0.01, minR) <= 2.2) {
    return distA <= maxR - 0.05
  }
  return true
}

// Evaluate a named spatial relation between resolved body lists (aList, bList, cList).
// Returns { ok: boolean, detail: string }.
export function evaluateRelation(relRaw, aList, bList, cList, {
  items = [],
  actor = null,
  openings = [],
  sys = { joints: [], fields: [], agents: [] },
  mode = 'all',
  maxGap = 1.2,
  minLevels = 2,
  refBody = null,
  openingB = null,
  openingC = null,
} = {}) {
  const rel = String(relRaw || '').toLowerCase().replace(/[\s-]+/g, '_')
  if (rel === 'absent' || rel === 'excluded') {
    const ok = aList.length === 0
    return { ok, detail: ok ? 'absent' : `found ${aList.length} excluded part(s)` }
  }
  if (!aList.length) return { ok: false, detail: `no subject parts found for "${rel}"` }

  if (rel === 'on_floor' || rel === 'on_ground') {
    const checkOne = a => {
      const aBB = worldAABB(a)
      if (aBB.min[1] > 0.08) return false
      const onRaised = items.some(b => {
        if (b === a) return false
        const bBB = worldAABB(b)
        if (bBB.max[1] <= 0.05) return false
        return a.pos[0] >= bBB.min[0] - 0.08 && a.pos[0] <= bBB.max[0] + 0.08 &&
          a.pos[2] >= bBB.min[2] - 0.08 && a.pos[2] <= bBB.max[2] + 0.08 &&
          aBB.min[1] >= bBB.max[1] - 0.12
      })
      return !onRaised
    }
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return { ok, detail: ok ? 'on floor' : `${aList.map(o => `${o.name} (bottom y=${worldAABB(o).min[1].toFixed(2)} m)`).join(', ')} not on floor` }
  }

  if (rel === 'on' || rel === 'on_top_of' || rel === 'resting_on' || rel === 'on_slope') {
    if (!bList.length) return { ok: false, detail: `support missing for "${rel}"` }
    const allowSlope = rel === 'on_slope' || bList.some(b => b.kind === 'Ramp' || /ramp|hill|slope|board|terrain/i.test(b.name || ''))
    const checkOne = a => bList.some(b => isRestingOn(a, b, { allowSlope }))
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return {
      ok,
      detail: ok
        ? (rel === 'on_slope' ? 'on slope' : 'on support')
        : `${aList.map(o => o.name).join(', ')} not resting on ${bList.map(o => o.name).slice(0, 4).join(', ')}`,
    }
  }

  if (rel === 'at_top_of' || rel === 'on_top') {
    if (!bList.length) return { ok: false, detail: 'missing surface for at_top_of' }
    const bWithTop = bList.map(b => ({ b, bb: worldAABB(b) }))
    const maxTop = Math.max(...bWithTop.map(x => x.bb.max[1]))
    if (maxTop < 0.20) return { ok: false, detail: `support has no elevated top (max y=${maxTop.toFixed(2)} m)` }
    const topParts = bWithTop.filter(x => x.bb.max[1] >= maxTop - 0.16)
    const ok = aList.some(a => {
      const aBB = worldAABB(a)
      if (aBB.min[1] < maxTop - 0.22 || aBB.min[1] < 0.18) return false
      return topParts.some(({ b, bb }) =>
        a.pos[0] >= bb.min[0] - 0.30 && a.pos[0] <= bb.max[0] + 0.30 &&
        a.pos[2] >= bb.min[2] - 0.30 && a.pos[2] <= bb.max[2] + 0.30 &&
        aBB.min[1] <= bb.max[1] + 0.25 && a !== b)
    })
    return {
      ok,
      detail: ok ? `at top (y=${maxTop.toFixed(2)} m)` : `${aList.map(o => `${o.name} (bottom y=${worldAABB(o).min[1].toFixed(2)} m)`).join(', ')} not at top (y=${maxTop.toFixed(2)} m)`,
    }
  }

  if (rel === 'at_bottom_of') {
    if (!bList.length) return { ok: false, detail: 'missing slope/stairs for at_bottom_of' }
    const bWithTop = bList.map(b => ({ b, bb: worldAABB(b) }))
    const maxTop = Math.max(...bWithTop.map(x => x.bb.max[1]))
    const minTop = Math.min(...bWithTop.map(x => x.bb.max[1]))
    const lowParts = bWithTop.filter(x => x.bb.max[1] <= minTop + 0.35)
    const ok = aList.some(a => {
      const aBB = worldAABB(a)
      if (aBB.min[1] > Math.max(0.30, maxTop * 0.45)) return false
      return lowParts.some(({ bb }) => aabbGap(aBB, bb) <= 3.5)
    })
    return { ok, detail: ok ? 'at bottom' : `${aList.map(o => o.name).join(', ')} not at bottom` }
  }

  if (rel === 'in_front_of' || rel === 'behind') {
    const refObj = refBody || actor
    if (!bList.length || !refObj) return { ok: false, detail: `missing reference or target for "${rel}"` }
    const bCenter = groupAABB(bList).center
    const vx = bCenter[0] - refObj.pos[0], vz = bCenter[2] - refObj.pos[2]
    const lenSq = vx * vx + vz * vz
    if (lenSq < 0.04) return { ok: false, detail: `reference and target coincide for "${rel}"` }
    const checkOne = a => {
      const t = ((a.pos[0] - refObj.pos[0]) * vx + (a.pos[2] - refObj.pos[2]) * vz) / lenSq
      return rel === 'in_front_of' ? (t > 0.05 && t < 0.98) : (t > 1.02)
    }
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return { ok, detail: ok ? rel.replaceAll('_', ' ') : `${aList.map(o => o.name).join(', ')} not ${rel.replaceAll('_', ' ')} ${bList[0].name}` }
  }

  if (rel === 'between') {
    const bPts = openingB
      ? [{ pos: [(openingB.xMin + openingB.xMax) / 2, (openingB.yMin + openingB.yMax) / 2, (openingB.zMin + openingB.zMax) / 2] }]
      : (bList.length ? [{ pos: groupAABB(bList).center }] : [])
    const cPts = openingC
      ? [{ pos: [(openingC.xMin + openingC.xMax) / 2, (openingC.yMin + openingC.yMax) / 2, (openingC.zMin + openingC.zMax) / 2] }]
      : (cList.length ? [{ pos: groupAABB(cList).center }] : [])
    // Also support bList having >=2 items when cList is empty (e.g. "between two ramps")
    const endB = bPts.length ? bPts : (bList.length >= 2 ? [bList[0]] : [])
    const endC = cPts.length ? cPts : (bList.length >= 2 ? [bList[bList.length - 1]] : [])
    if (!endB.length || !endC.length) return { ok: false, detail: 'missing two endpoints for "between"' }
    const bPos = endB[0].pos, cPos = endC[0].pos
    const vx = cPos[0] - bPos[0], vz = cPos[2] - bPos[2]
    const lenSq = vx * vx + vz * vz
    if (lenSq < 0.16) return { ok: false, detail: 'endpoints coincide for "between"' }
    const len = Math.sqrt(lenSq)
    const checkOne = a => {
      const t = ((a.pos[0] - bPos[0]) * vx + (a.pos[2] - bPos[2]) * vz) / lenSq
      const px = bPos[0] + t * vx, pz = bPos[2] + t * vz
      const perp = Math.hypot(a.pos[0] - px, a.pos[2] - pz)
      return t >= 0.06 && t <= 0.94 && perp <= Math.max(1.8, len * 0.45)
    }
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return { ok, detail: ok ? 'between' : `${aList.map(o => o.name).join(', ')} not between endpoints` }
  }

  if (rel === 'inside' || rel === 'outside') {
    const checkOne = a => isInsideEnclosure(a, bList, openingB)
    const rawOk = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    const ok = rel === 'inside' ? rawOk : !rawOk
    return {
      ok,
      detail: ok ? rel : `${aList.map(o => o.name).join(', ')} is ${rel === 'inside' ? 'outside' : 'inside'} the enclosure`,
    }
  }

  if (rel === 'above' || rel === 'hanging_above') {
    if (!bList.length) return { ok: false, detail: `missing reference for "${rel}"` }
    const joints = sys.joints || []
    const checkOne = a => {
      if (rel === 'hanging_above' && !joints.some(j => j.a === a.id || j.b === a.id)) return false
      const aBB = worldAABB(a)
      return bList.some(b => {
        const bBB = worldAABB(b)
        return aBB.min[1] >= bBB.max[1] - 0.05 && overlapsXZ(aBB, bBB, 0.3)
      })
    }
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return { ok, detail: ok ? rel.replaceAll('_', ' ') : `${aList.map(o => o.name).join(', ')} not ${rel.replaceAll('_', ' ')}` }
  }

  if (rel === 'below' || rel === 'under') {
    if (!bList.length) return { ok: false, detail: `missing reference for "${rel}"` }
    const checkOne = a => {
      const aBB = worldAABB(a)
      return bList.some(b => {
        const bBB = worldAABB(b)
        return aBB.max[1] <= bBB.min[1] + 0.05 && overlapsXZ(aBB, bBB, 0.3)
      })
    }
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return { ok, detail: ok ? rel : `${aList.map(o => o.name).join(', ')} not ${rel}` }
  }

  if (rel === 'leaning_on' || rel === 'leaning_against') {
    if (!bList.length) return { ok: false, detail: 'missing support for leaning_on' }
    const ok = aList.some(a => {
      const tiltMag = Math.hypot(a.rot?.[0] || 0, a.rot?.[2] || 0)
      if (tiltMag < 5) return false
      const aBB = worldAABB(a)
      return bList.some(b => b !== a && aabbGap(aBB, worldAABB(b)) <= 0.08)
    })
    return { ok, detail: ok ? 'leaning against support' : `${aList.map(o => o.name).join(', ')} not tilted against support` }
  }

  if (rel === 'stacked') {
    const ys = aList.map(o => o.pos[1]).sort((x, y) => x - y)
    let levels = 1
    for (let i = 1; i < ys.length; i++) if (ys[i] - ys[i - 1] >= 0.12) levels++
    const ok = levels >= minLevels
    return { ok, detail: ok ? `stacked (${levels} levels)` : `only ${levels} vertical level(s), needed >=${minLevels}` }
  }

  if (rel === 'across' || rel === 'spanning') {
    if (bList.length < 2) return { ok: false, detail: 'need >=2 supports for across' }
    const ok = aList.some(a => {
      const aBB = worldAABB(a)
      const touched = bList.filter(b => {
        const bBB = worldAABB(b)
        const ovX = aBB.max[0] >= bBB.min[0] - 0.1 && aBB.min[0] <= bBB.max[0] + 0.1
        const ovZ = aBB.max[2] >= bBB.min[2] - 0.1 && aBB.min[2] <= bBB.max[2] + 0.1
        const onTop = aBB.min[1] >= bBB.max[1] - 0.15 && aBB.min[1] <= bBB.max[1] + 0.20
        return ovX && ovZ && onTop
      })
      return touched.length >= 2
    })
    return { ok, detail: ok ? 'across supports' : `${aList.map(o => o.name).join(', ')} does not span across 2 supports` }
  }

  if (rel === 'on_far_side') {
    if (bList.length < 2 || !actor) return { ok: false, detail: 'need >=2 bridge/deck sections and an actor' }
    const sorted = [...bList].sort((u, v) => distXZ(actor.pos, u.pos) - distXZ(actor.pos, v.pos))
    const far = sorted[sorted.length - 1]
    const ok = aList.some(a => isRestingOn(a, far))
    return { ok, detail: ok ? `on far side (${far.name})` : `${aList.map(o => o.name).join(', ')} not on far side (${far.name})` }
  }

  if (rel === 'around_corner') {
    if (!actor) return { ok: false, detail: 'missing actor for around_corner' }
    const ok = aList.some(a => Math.abs(a.pos[0] - actor.pos[0]) >= 1.2 && Math.abs(a.pos[2] - actor.pos[2]) >= 1.2)
    return { ok, detail: ok ? 'around corner' : `${aList.map(o => o.name).join(', ')} in straight line with actor` }
  }

  if (rel === 'next_to' || rel === 'beside' || rel === 'near') {
    if (!bList.length) return { ok: false, detail: `missing neighbor for "${rel}"` }
    const checkOne = a => bList.some(b => b !== a && aabbGap(worldAABB(a), worldAABB(b)) <= maxGap)
    const ok = mode === 'any' ? aList.some(checkOne) : aList.every(checkOne) || (aList.length > 1 && aabbGap(groupAABB(aList), groupAABB(bList)) <= maxGap)
    return { ok, detail: ok ? rel.replaceAll('_', ' ') : `${aList.map(o => o.name).join(', ')} too far from ${bList[0].name}` }
  }

  return { ok: false, detail: `unknown relation "${relRaw}"` }
}
