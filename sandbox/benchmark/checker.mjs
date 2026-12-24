// Strict, honest benchmark evaluator for text-to-scene writers.
// Primary metric: `faithful` — every requested item present, no forbidden/excluded items,
// and the USER'S OWN typed goal sentence kept unchanged and compilable against the built world.
// Correct refusals on unsupported physics are reported strictly on their OWN separate line,
// never added into buildable compiled/settled/faithful/solved scores.
import { createView } from '../src/world.js'
import { Simulation } from '../src/runtime.js'
import { freeze, simulate, checkSensitivity } from '../src/branches.js'
import { planner, bestFirst, automaticLimits } from '../src/planner.js'
import { compileScenario } from '../src/scenario.js'
import { preflightRapier, worldAABB } from '../src/preflight.js'
import { compileScene, runSettleTest } from '../src/scene-ir.js'
import { splitPromptSentences, goalsMatch } from '../src/coverage.js'

const distXZ = (a, b) => Math.hypot((a[0] - b[0]), (a[2] - b[2]))

function itemMatches(o, spec, { includeId = false } = {}) {
  if (spec.kind && o.kind !== spec.kind) return false
  if (spec.dynamic !== undefined && Boolean(o.dynamic) !== Boolean(spec.dynamic)) return false
  if (spec.nameRe) {
    const re = new RegExp(spec.nameRe, 'i')
    if (!re.test(o.name || '') && !(includeId && re.test(o.id || ''))) return false
  }
  return true
}

function selectBodies(items, actor, sel) {
  if (!sel) return []
  if (sel === 'actor') return actor ? [actor] : []
  return items.filter(o => itemMatches(o, sel))
}

function aabbGap(a, b) {
  const dx = Math.max(0, a.min[0] - b.max[0], b.min[0] - a.max[0])
  const dy = Math.max(0, a.min[1] - b.max[1], b.min[1] - a.max[1])
  const dz = Math.max(0, a.min[2] - b.max[2], b.min[2] - a.max[2])
  return Math.hypot(dx, dy, dz)
}

function isRestingOn(a, b, { allowSlope = false } = {}) {
  if (a === b) return false
  const aBB = worldAABB(a), bBB = worldAABB(b)
  const xOk = a.pos[0] >= bBB.min[0] - 0.18 && a.pos[0] <= bBB.max[0] + 0.18
  const zOk = a.pos[2] >= bBB.min[2] - 0.18 && a.pos[2] <= bBB.max[2] + 0.18
  if (!xOk || !zOk) return false
  if (allowSlope) {
    return aBB.min[1] >= bBB.min[1] + 0.02 && aBB.min[1] <= bBB.max[1] + 0.25
  }
  return aBB.min[1] >= bBB.max[1] - 0.14 && aBB.min[1] <= bBB.max[1] + 0.20
}

function checkPlacement(p, items, actor, openings, sys) {
  const rel = p.relation
  const aList = selectBodies(items, actor, p.a)
  if (!aList.length) return `Placement "${rel}": missing subject (${JSON.stringify(p.a)})`

  if (rel === 'on_floor') {
    const checkOne = a => {
      const aBB = worldAABB(a)
      if (aBB.min[1] > 0.08) return false
      // Also ensure A is not resting on top of another raised object (e.g. a low trampoline)!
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
    const ok = p.mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return ok ? null : `Placement "on_floor" failed for ${aList.map(o => `${o.name} (bottom y=${worldAABB(o).min[1].toFixed(2)} m)`).join(', ')}`
  }

  if (rel === 'on' || rel === 'on_slope') {
    const bList = selectBodies(items, actor, p.b)
    if (!bList.length) return `Placement "${rel}": missing support (${JSON.stringify(p.b)})`
    const allowSlope = rel === 'on_slope' || bList.some(b => b.kind === 'Ramp' || /ramp|hill|slope|board|terrain/i.test(b.name || ''))
    const checkOne = a => bList.some(b => isRestingOn(a, b, { allowSlope }))
    const ok = p.mode === 'any' ? aList.some(checkOne) : aList.every(checkOne)
    return ok ? null : `Placement "${rel}" failed: ${aList.map(o => o.name).join(', ')} not resting on ${bList.map(o => o.name).slice(0, 4).join(', ')}`
  }

  if (rel === 'at_top_of') {
    const bList = selectBodies(items, actor, p.b)
    if (!bList.length) return `Placement "at_top_of": missing surface (${JSON.stringify(p.b)})`
    const bWithTop = bList.map(b => ({ b, bb: worldAABB(b) }))
    const maxTop = Math.max(...bWithTop.map(x => x.bb.max[1]))
    if (maxTop < 0.20) return `Placement "at_top_of": support has no elevated top (max y=${maxTop.toFixed(2)} m)`
    const topParts = bWithTop.filter(x => x.bb.max[1] >= maxTop - 0.16)
    const ok = aList.some(a => {
      const aBB = worldAABB(a)
      if (aBB.min[1] < maxTop - 0.22 || aBB.min[1] < 0.18) return false
      return topParts.some(({ b, bb }) =>
        a.pos[0] >= bb.min[0] - 0.30 && a.pos[0] <= bb.max[0] + 0.30 &&
        a.pos[2] >= bb.min[2] - 0.30 && a.pos[2] <= bb.max[2] + 0.30 &&
        aBB.min[1] <= bb.max[1] + 0.25 && a !== b)
    })
    return ok ? null : `Placement "at_top_of" failed: ${aList.map(o => `${o.name} (bottom y=${worldAABB(o).min[1].toFixed(2)} m)`).join(', ')} is not at the top of ${bList[0].name} (top y=${maxTop.toFixed(2)} m)`
  }

  if (rel === 'at_bottom_of') {
    const bList = selectBodies(items, actor, p.b)
    if (!bList.length) return `Placement "at_bottom_of": missing slope/stairs (${JSON.stringify(p.b)})`
    const bWithTop = bList.map(b => ({ b, bb: worldAABB(b) }))
    const maxTop = Math.max(...bWithTop.map(x => x.bb.max[1]))
    const minTop = Math.min(...bWithTop.map(x => x.bb.max[1]))
    const lowParts = bWithTop.filter(x => x.bb.max[1] <= minTop + 0.35)
    const ok = aList.some(a => {
      const aBB = worldAABB(a)
      if (aBB.min[1] > Math.max(0.30, maxTop * 0.45)) return false
      return lowParts.some(({ bb }) => aabbGap(aBB, bb) <= 3.5)
    })
    return ok ? null : `Placement "at_bottom_of" failed: ${aList.map(o => o.name).join(', ')} not at bottom of ${bList[0].name}`
  }

  if (rel === 'in_front_of' || rel === 'behind') {
    const bList = selectBodies(items, actor, p.b)
    const refObj = p.ref ? selectBodies(items, actor, p.ref)[0] : actor
    if (!bList.length || !refObj) return `Placement "${rel}": missing reference or target`
    const bCenter = [
      bList.reduce((s, o) => s + o.pos[0], 0) / bList.length,
      bList.reduce((s, o) => s + o.pos[1], 0) / bList.length,
      bList.reduce((s, o) => s + o.pos[2], 0) / bList.length,
    ]
    const vx = bCenter[0] - refObj.pos[0], vz = bCenter[2] - refObj.pos[2]
    const lenSq = vx * vx + vz * vz
    if (lenSq < 0.04) return `Placement "${rel}": reference and target coincide`
    const ok = aList.some(a => {
      const t = ((a.pos[0] - refObj.pos[0]) * vx + (a.pos[2] - refObj.pos[2]) * vz) / lenSq
      return rel === 'in_front_of' ? (t > 0.05 && t < 0.98) : (t > 1.02)
    })
    return ok ? null : `Placement "${rel}" failed for ${aList.map(o => o.name).join(', ')}`
  }

  if (rel === 'between') {
    const bList = p.b?.openingRe
      ? openings.filter(ap => new RegExp(p.b.openingRe, 'i').test(ap.kind || '') || new RegExp(p.b.openingRe, 'i').test(ap.name || ''))
          .map(ap => ({ pos: [(ap.xMin + ap.xMax) / 2, (ap.yMin + ap.yMax) / 2, (ap.zMin + ap.zMax) / 2] }))
      : selectBodies(items, actor, p.b)
    const cList = p.c?.openingRe
      ? openings.filter(ap => new RegExp(p.c.openingRe, 'i').test(ap.kind || '') || new RegExp(p.c.openingRe, 'i').test(ap.name || ''))
          .map(ap => ({ pos: [(ap.xMin + ap.xMax) / 2, (ap.yMin + ap.yMax) / 2, (ap.zMin + ap.zMax) / 2] }))
      : selectBodies(items, actor, p.c)
    if (!bList.length || !cList.length) return `Placement "between": missing endpoints`
    const ok = aList.some(a => {
      for (const b of bList) {
        for (const c of cList) {
          if (b === c || a === b || a === c) continue
          const vx = c.pos[0] - b.pos[0], vz = c.pos[2] - b.pos[2]
          const lenSq = vx * vx + vz * vz
          if (lenSq < 0.16) continue
          const t = ((a.pos[0] - b.pos[0]) * vx + (a.pos[2] - b.pos[2]) * vz) / lenSq
          const px = b.pos[0] + t * vx, pz = b.pos[2] + t * vz
          const perp = Math.hypot(a.pos[0] - px, a.pos[2] - pz)
          if (t >= 0.08 && t <= 0.92 && perp <= Math.max(1.8, Math.sqrt(lenSq) * 0.45)) return true
        }
      }
      return false
    })
    return ok ? null : `Placement "between" failed for ${aList.map(o => o.name).join(', ')}`
  }

  if (rel === 'hanging_above') {
    const bList = selectBodies(items, actor, p.b)
    if (!bList.length) return `Placement "hanging_above": missing below target`
    const joints = sys.joints || []
    const ok = aList.some(a => {
      const hasJoint = joints.some(j => j.a === a.id || j.b === a.id)
      if (!hasJoint) return false
      const aBB = worldAABB(a)
      return bList.some(b => {
        const bBB = worldAABB(b)
        return aBB.min[1] >= bBB.max[1] - 0.15 && a.pos[1] > b.pos[1] + 0.25 && distXZ(a.pos, b.pos) <= 4.0
      })
    })
    return ok ? null : `Placement "hanging_above" failed for ${aList.map(o => o.name).join(', ')}`
  }

  if (rel === 'leaning_on') {
    const bList = selectBodies(items, actor, p.b)
    if (!bList.length) return `Placement "leaning_on": missing support`
    const ok = aList.some(a => {
      const tiltMag = Math.hypot(a.rot?.[0] || 0, a.rot?.[2] || 0)
      if (tiltMag < 5) return false
      const aBB = worldAABB(a)
      return bList.some(b => b !== a && aabbGap(aBB, worldAABB(b)) <= 0.5)
    })
    return ok ? null : `Placement "leaning_on" failed: ${aList.map(o => o.name).join(', ')} is not tilted against ${bList[0].name}`
  }

  if (rel === 'stacked') {
    const minLevels = p.minLevels || 2
    const ys = aList.map(o => o.pos[1]).sort((x, y) => x - y)
    let levels = 1
    for (let i = 1; i < ys.length; i++) if (ys[i] - ys[i - 1] >= 0.15) levels++
    return levels >= minLevels ? null : `Placement "stacked" failed: only ${levels} vertical level(s) found for ${aList.length} items (needed >=${minLevels})`
  }

  if (rel === 'across') {
    const bList = selectBodies(items, actor, p.b)
    if (bList.length < 2) return `Placement "across": need >=2 supports`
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
    return ok ? null : `Placement "across" failed: ${aList.map(o => o.name).join(', ')} does not span across 2 supports`
  }

  if (rel === 'on_far_side') {
    const bList = selectBodies(items, actor, p.b)
    if (bList.length < 2 || !actor) return `Placement "on_far_side": need >=2 bridge sections and an actor`
    const sorted = [...bList].sort((u, v) => distXZ(actor.pos, u.pos) - distXZ(actor.pos, v.pos))
    const far = sorted[sorted.length - 1]
    const ok = aList.some(a => isRestingOn(a, far))
    return ok ? null : `Placement "on_far_side" failed: ${aList.map(o => o.name).join(', ')} is not on the far section (${far.name})`
  }

  if (rel === 'around_corner') {
    if (!actor) return `Placement "around_corner": missing actor`
    const ok = aList.some(a => Math.abs(a.pos[0] - actor.pos[0]) >= 1.2 && Math.abs(a.pos[2] - actor.pos[2]) >= 1.2)
    return ok ? null : `Placement "around_corner" failed: ${aList.map(o => o.name).join(', ')} is in straight line with actor (not around a corner)`
  }

  if (rel === 'next_to') {
    const bList = selectBodies(items, actor, p.b)
    if (!bList.length) return `Placement "next_to": missing neighbor`
    const maxGap = p.maxGap ?? 3.0
    const ok = aList.some(a => bList.some(b => b !== a && aabbGap(worldAABB(a), worldAABB(b)) <= maxGap))
    return ok ? null : `Placement "next_to" failed: ${aList.map(o => o.name).join(', ')} is too far from ${bList[0].name}`
  }

  return `Unknown placement relation "${rel}"`
}

export function checkFaithfulness(item, buildResult) {
  const checks = item.checks || {}
  const reasons = []

  // Case 1: Unsupported physics prompt (scored on its own separate refusal line)
  if (checks.expectRefusal) {
    if (buildResult.refused) {
      const re = new RegExp(checks.expectRefusal.reasonRe, 'i')
      if (re.test(buildResult.reason || '')) {
        return { faithful: false, correctlyRefused: true, goalChanged: false, reasons: [] }
      }
      return {
        faithful: false,
        correctlyRefused: false,
        goalChanged: false,
        reasons: [`Refused, but reason "${buildResult.reason}" did not name unsupported feature (${checks.expectRefusal.category})`],
      }
    }
    return {
      faithful: false,
      correctlyRefused: false,
      goalChanged: false,
      reasons: [`Should have refused unsupported feature (${checks.expectRefusal.category}), but built a world instead`],
    }
  }

  // Case 2: Buildable prompt
  if (buildResult.refused || !buildResult.ok || !buildResult.world) {
    return { faithful: false, correctlyRefused: false, goalChanged: false, reasons: [buildResult.reason || 'Failed to build'] }
  }

  const world = buildResult.world
  const items = world.items || []
  const actor = items[buildResult.actor]
  const openings = world.context?.extensions?.apertures || []
  const sys = world.systems || { joints: [], fields: [], agents: [] }

  // 1. Forbidden / explicitly excluded objects ("no goalkeeper", "on the floor" without high platform)
  // Check BOTH body name AND body id (so a group named "goalkeeper" whose child parts are named "Left post" still fails!)
  for (const fm of checks.forbiddenMatches || []) {
    const found = items.filter(o => itemMatches(o, fm, { includeId: true }))
    if (found.length) {
      reasons.push(`Included forbidden/excluded object matching /${fm.nameRe}/i (${found.map(o => `${o.name} [${o.id}]`).join(', ')})`)
    }
    if (fm.nameRe) {
      const re = new RegExp(fm.nameRe, 'i')
      const badAp = openings.filter(a => re.test(a.name || '') || re.test(a.id || ''))
      if (badAp.length) {
        reasons.push(`Included forbidden/excluded opening matching /${fm.nameRe}/i (${badAp.map(a => `${a.name} [${a.id}]`).join(', ')})`)
      }
    }
  }

  // 2. Required object kinds & counts (supports exact, min, and max!)
  for (const rk of checks.requiredKinds || []) {
    const found = items.filter(o => itemMatches(o, rk)).length
    if (rk.exact !== undefined) {
      if (found !== rk.exact) reasons.push(`Needed exact ${rk.exact} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
    } else {
      if (found < (rk.min || 1)) reasons.push(`Needed >=${rk.min || 1} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
      if (rk.max !== undefined && found > rk.max) reasons.push(`Needed <=${rk.max} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
    }
  }
  for (const rm of checks.requiredMatches || []) {
    const found = items.filter(o => itemMatches(o, rm)).length
    if (rm.exact !== undefined) {
      if (found !== rm.exact) reasons.push(`Needed exact ${rm.exact} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
    } else {
      if (found < (rm.min || 1)) reasons.push(`Needed >=${rm.min || 1} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
      if (rm.max !== undefined && found > rm.max) reasons.push(`Needed <=${rm.max} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
    }
  }

  // 2b. Undeclared extra dynamic objects check (fail unrequested extra dynamic bodies!)
  if (checks.maxDynamic !== undefined) {
    const dynCount = items.filter(o => o.dynamic).length
    if (dynCount > checks.maxDynamic) {
      reasons.push(`Scene has ${dynCount} dynamic bodies, exceeding expected ${checks.maxDynamic} (undeclared extra object)`)
    }
  }
  if (checks.allowedDynamicRe) {
    const allowRe = new RegExp(checks.allowedDynamicRe, 'i')
    const extras = items.filter(o => o.dynamic && !allowRe.test(o.name || '') && !allowRe.test(o.kind || ''))
    if (extras.length) {
      reasons.push(`Undeclared extra dynamic object(s): ${extras.map(o => o.name).join(', ')}`)
    }
  }

  // 2c. Explicit spatial placement checks (on, on_floor, at_top_of, at_bottom_of, in_front_of, behind, between, hanging_above, leaning_on, stacked, across, on_far_side, around_corner, next_to)
  for (const rp of checks.requiredPlacements || []) {
    const err = checkPlacement(rp, items, actor, openings, sys)
    if (err) reasons.push(err)
  }

  // 3. Explicit sizes, distances, gravity, openings, systems, actor
  for (const rs of checks.requiredSize || []) {
    const re = new RegExp(rs.nameRe, 'i')
    const okSize = items.filter(o => re.test(o.name || '')).some(o => {
      const sz = o.size?.[rs.axis]
      return Number.isFinite(sz) && sz >= rs.min && sz <= rs.max
    })
    if (!okSize) reasons.push(`No body matching /${rs.nameRe}/i had axis ${rs.axis} size in [${rs.min}, ${rs.max}] m`)
  }
  for (const rd of checks.requiredDistance || []) {
    const fromObj = rd.from === 'actor' ? actor : items.find(o => new RegExp(rd.from, 'i').test(o.name || ''))
    const re = new RegExp(rd.toRe, 'i')
    const pts = [
      ...items.filter(o => re.test(o.name || '')).map(o => o.pos),
      ...openings.filter(a => re.test(a.name || '') || re.test(a.kind || '')).map(a => [(a.xMin + a.xMax) / 2, (a.yMin + a.yMax) / 2, (a.zMin + a.zMax) / 2]),
    ]
    const okDist = fromObj && pts.some(p => { const d = distXZ(fromObj.pos, p); return d >= rd.min && d <= rd.max })
    if (!okDist) reasons.push(`Distance from ${rd.from} to /${rd.toRe}/i not in [${rd.min}, ${rd.max}] m`)
  }
  if (checks.requiredGravity) {
    const [lo, hi] = checks.requiredGravity
    if (!(world.gravity >= lo && world.gravity <= hi)) reasons.push(`Gravity ${world.gravity} outside [${lo}, ${hi}]`)
  }
  for (const ro of checks.requiredOpenings || []) {
    const re = new RegExp(ro.kindRe, 'i')
    const found = openings.filter(a => re.test(a.kind || '') || re.test(a.name || '')).length
    if (ro.exact !== undefined) {
      if (found !== ro.exact) reasons.push(`Needed exact ${ro.exact} opening matching /${ro.kindRe}/i, found ${found}`)
    } else if (found < (ro.min || 1)) {
      reasons.push(`Needed >=${ro.min || 1} opening matching /${ro.kindRe}/i, found ${found}`)
    }
  }
  if (checks.requiredSystems) {
    const rs = checks.requiredSystems
    if (rs.minJoints && (sys.joints?.length || 0) < rs.minJoints) reasons.push(`Needed >=${rs.minJoints} joints, found ${sys.joints?.length || 0}`)
    if (rs.minFields && (sys.fields?.length || 0) < rs.minFields) reasons.push(`Needed >=${rs.minFields} fields, found ${sys.fields?.length || 0}`)
    if (rs.minMovers && (sys.agents?.length || 0) < rs.minMovers) reasons.push(`Needed >=${rs.minMovers} movers, found ${sys.agents?.length || 0}`)
  }
  if (checks.requiredActor) {
    const ra = checks.requiredActor
    if (!actor) reasons.push('Missing launch actor')
    else {
      if (ra.kind && actor.kind !== ra.kind) reasons.push(`Actor kind ${actor.kind} != ${ra.kind}`)
      if (ra.dynamic && !actor.dynamic) reasons.push('Actor not dynamic')
      if (ra.minMass && (actor.mass || 0) < ra.minMass) reasons.push(`Actor mass ${actor.mass} < ${ra.minMass} kg`)
    }
  }

  // 4. CRITICAL FAITHFULNESS CHECK: test the USER'S typed goal sentence, NEVER a silently substituted goal!
  const { goalText: userGoal } = splitPromptSentences(item.prompt)
  let goalChanged = false
  if (userGoal) {
    if (!goalsMatch(userGoal, buildResult.goal)) {
      goalChanged = true
      reasons.push(`User goal "${userGoal}" was silently replaced by "${buildResult.goal || ''}"`)
    }
    try {
      compileScenario(userGoal, { engine: 'rapier', world, actor: buildResult.actor })
    } catch (err) {
      reasons.push(`User goal "${userGoal}" fails to compile on built world: ${err.message}`)
    }
  }

  return { faithful: reasons.length === 0, correctlyRefused: false, goalChanged, reasons }
}

export async function evaluateWriterHonest(writer, prompts, { solve = true, launchCount = 128 } = {}) {
  const assets = new Map()
  const rows = []

  const buildablePrompts = prompts.filter(p => !p.checks?.expectRefusal)
  const unsupportedPrompts = prompts.filter(p => Boolean(p.checks?.expectRefusal))

  let compiled = 0, settled = 0, faithful = 0, solved = 0
  let correctRefusals = 0, falseRefusals = 0, goalSubstitutions = 0

  for (const item of prompts) {
    const isUnsupported = Boolean(item.checks?.expectRefusal)
    const t0 = Date.now()
    let res
    try {
      res = await writer.generate(item.prompt, { seed: 1 })
    } catch (err) {
      res = { ok: false, refused: false, reason: err.message }
    }
    const elapsedMs = Date.now() - t0

    let compiledWorld = res.world || null
    let actor = res.actor
    let goal = res.goal
    let seconds = res.seconds ?? 5
    let expectMotionIds = res.expectMotionIds
    let compileOk = false, settleOk = false, faithfulOk = false, solvedOk = false, refOk = false
    let goalChanged = false, passCount = 0, failStage = null, detail = ''

    if (res.refused) {
      if (isUnsupported) {
        const fc = checkFaithfulness(item, res)
        refOk = fc.correctlyRefused
        if (refOk) correctRefusals++
        else { failStage = 'wrong_refusal_reason'; detail = fc.reasons.join('; ') }
      } else {
        falseRefusals++
        failStage = 'false_refusal'
        detail = res.reason || 'Falsely refused buildable prompt'
      }
    } else if (res.ok) {
      if (isUnsupported) {
        failStage = 'false_acceptance'
        detail = 'Built a world instead of refusing unsupported physics'
      } else {
        try {
          if (res.spec && !compiledWorld) {
            const c = compileScene(res.spec, { runSettle: false, runRapierPreflight: false })
            compiledWorld = c.world; actor = c.actor; goal = c.goal; seconds = c.seconds; expectMotionIds = c.expectMotionIds
          }
          if (!compiledWorld) throw Error('No compiled world')
          compileOk = true
        } catch (err) {
          failStage = 'compile'; detail = err.message
        }

        if (compileOk) {
          const rapIssues = preflightRapier(compiledWorld, { tol: 0.008 })
          const settleIssues = runSettleTest(compiledWorld, { expectMotionIds })
          if (!rapIssues.length && !settleIssues.length) settleOk = true
          else {
            failStage = rapIssues.length ? 'preflight' : 'settle'
            detail = rapIssues.length ? `Overlap ${rapIssues[0].a}/${rapIssues[0].b}` : settleIssues[0].fix
          }

          const fc = checkFaithfulness(item, { ok: true, refused: false, world: compiledWorld, actor, goal })
          faithfulOk = fc.faithful
          goalChanged = fc.goalChanged
          if (goalChanged) goalSubstitutions++
          if (!faithfulOk && !failStage) {
            failStage = goalChanged ? 'goal_substituted' : 'unfaithful'
            detail = fc.reasons.join('; ')
          }

          // Only score solved against the USER'S goal when faithful & settled!
          if (solve && settleOk && faithfulOk) {
            const { goalText: userGoal } = splitPromptSentences(item.prompt)
            const evalGoal = userGoal || goal
            const views = new Map(compiledWorld.items.map(o => [o.id, createView(o, assets)]))
            const sim = new Simulation(compiledWorld, assets, views)
            try {
              const f = freeze(sim, compiledWorld, actor)
              const comp = compileScenario(evalGoal, { engine: 'rapier', world: compiledWorld, actor })
              f.goal = comp.goal
              const auto = automaticLimits(compiledWorld, comp.goal, seconds)
              const next = planner(compiledWorld, comp.goal, { count: launchCount, seconds, ...auto })
              const trials = []
              for (let round = 0; round < 3; round++) {
                for (const a of next(round, trials)) trials.push(simulate(f, a, seconds, false, 1))
              }
              const passing = trials.slice(1).filter(r => r.score.pass).sort(bestFirst)
              passCount = passing.length
              for (const cand of passing.slice(0, 8)) {
                const full = simulate(f, cand, seconds, true, 1)
                const sens = checkSensitivity(f, full, seconds)
                if (sens.every(t => !t.goalChanged)) { solvedOk = true; break }
              }
              if (!solvedOk) {
                failStage = 'unsolved_3rate'
                detail = `${passCount}/${launchCount - 1} passed 120 Hz; 0 verified at 120/240/480 Hz`
              }
            } catch (err) {
              failStage = 'solve_error'; detail = err.message
            } finally {
              sim.free()
            }
          }
        }
      }
    } else {
      failStage = isUnsupported ? 'missed_refusal' : 'declined'
      detail = res.reason || 'Could not build'
    }

    if (!isUnsupported) {
      if (compileOk) compiled++
      if (settleOk) settled++
      if (faithfulOk) faithful++
      if (solvedOk) solved++
    }

    rows.push({
      id: item.id, pairId: item.pairId || null, role: item.role || 'buildable', group: item.group || 'dev',
      prompt: item.prompt, unsupported: isUnsupported,
      compiled: compileOk, settled: settleOk, faithful: faithfulOk, solved: solvedOk,
      correctlyRefused: refOk, goalChanged, passCount, failStage, detail,
      builtGoal: goal || null, worldName: compiledWorld?.name || null,
      repairs: res.repairs ?? 0, elapsedMs,
    })
  }

  // Paired faithfulness: writer must get BOTH original AND altered right!
  const byPair = new Map()
  for (const r of rows) {
    if (!r.pairId) continue
    if (!byPair.has(r.pairId)) byPair.set(r.pairId, { orig: null, alt: null })
    if (r.role === 'original') byPair.get(r.pairId).orig = r
    else if (r.role === 'altered') byPair.get(r.pairId).alt = r
  }
  const pairs = [...byPair.values()].filter(p => p.orig && p.alt)
  const origFaithful = pairs.filter(p => p.orig.faithful).length
  const altFaithful = pairs.filter(p => p.alt.faithful).length
  const bothPairsFaithful = pairs.filter(p => p.orig.faithful && p.alt.faithful).length

  return {
    writer: writer.name,
    buildableTotal: buildablePrompts.length,
    unsupportedTotal: unsupportedPrompts.length,
    // Separate buildable metrics (refusals NOT mixed in!)
    compiled,
    settled,
    faithful,
    solved,
    // Separate refusal line
    correctRefusals,
    falseRefusals,
    goalSubstitutions,
    // Paired original vs altered faithfulness
    pairCount: pairs.length,
    originalFaithful: origFaithful,
    alteredFaithful: altFaithful,
    bothPairsFaithful,
    rows,
  }
}
