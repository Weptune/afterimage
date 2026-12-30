// Physics-guided residual shooting & multi-push branch planning for Afterimage Futures.
//
// 1. residualSteerProposals(): Given a simulated trajectory on a hypothesis world and its
//    compiled goal, computes signed 3D miss vectors to the target object (plus obstacle-clearance
//    nudges when an avoid rule triggers) to generate ballistic/first-order velocity corrections:
//      dv ≈ alpha * (targetPos - closestApproachPos) / t_closest
//    Works for single-world in-place replanning AND multi-world robust search across K surviving
//    hypotheses, converging on narrow 3D cavities (e.g. hollow GLB bowls under crosswind) in a
//    handful of simulations instead of hundreds of blind guesses.
//
// 2. planMultiPushBranch(): Wraps Afterimage's multi-push planner (planPushes) to turn multi-push
//    solutions into first-class Futures actionSequences (launch + timed set_vel pushes) verified
//    at 120 / 240 / 480 Hz inside RapierFuturesBackend.

import { planPushes } from './plan-search.js'
import { RapierFuturesBackend } from './futures-backend.js'

const round3 = x => Number(x.toFixed(3))

// Extract primary target item index (and whether it's an 'inside'/'on' cavity target) plus avoided indices from goal.
export function extractGoalTargets(world, goal) {
  const targets = []
  const avoids = []
  if (!goal?.rules?.length) return { targets, avoids }
  for (const r of goal.rules) {
    if (['hit', 'inside', 'on', 'onSurface', 'near', 'topple', 'move', 'fall', 'fallOff'].includes(r.kind)) {
      if (Number.isInteger(r.target)) {
        const item = world.items[r.target]
        if (item) targets.push({ index: r.target, item, kind: r.kind, isCavity: Boolean(item.cavity) || r.kind === 'inside' })
      }
      if (Array.isArray(r.targets)) {
        for (const idx of r.targets) {
          const item = world.items[idx]
          if (item) targets.push({ index: idx, item, kind: r.kind, isCavity: Boolean(item.cavity) || r.kind === 'inside' })
        }
      }
    }
    if (r.kind === 'hitAll' && Array.isArray(r.targets)) {
      for (const idx of r.targets) {
        const item = world.items[idx]
        if (item) targets.push({ index: idx, item, kind: 'hitAll', isCavity: Boolean(item.cavity) })
      }
    }
    if (r.kind === 'avoid' && Number.isInteger(r.target)) {
      avoids.push(r.target)
    }
    if (r.kind === 'avoidAll' && Array.isArray(r.targets)) {
      for (const idx of r.targets) avoids.push(idx)
    }
  }
  return { targets, avoids }
}

// Compute the closest-approach signed 3D miss vector from a 30 Hz simulated actor path to the primary target.
export function computeClosestMiss(path, world, goal) {
  const { targets, avoids } = extractGoalTargets(world, goal)
  if (!targets.length || !path || path.length < 6) return null
  const primary = targets[0]
  const [tx, ty, tz] = primary.item.pos
  // For hollow bowls / inside goals, aim slightly above the interior center so the ball arcs cleanly over the rim.
  const aimY = primary.isCavity ? ty + Math.max(0.06, (primary.item.size?.[1] || 0.14) * 0.45) : ty
  const nPts = Math.floor(path.length / 3)
  let bestDist = Infinity
  let bestK = 1
  for (let k = 1; k < nPts; k++) {
    const px = path[k * 3], py = path[k * 3 + 1], pz = path[k * 3 + 2]
    const d = Math.hypot(tx - px, aimY - py, tz - pz)
    if (d < bestDist) {
      bestDist = d
      bestK = k
    }
  }
  const tBest = Math.max(0.25, bestK / 30)
  const px = path[bestK * 3], py = path[bestK * 3 + 1], pz = path[bestK * 3 + 2]
  return {
    targetName: primary.item.name,
    isCavity: primary.isCavity,
    avoids,
    inferredIndices: world.items.map((o, i) => o.inferred ? i : -1).filter(i => i >= 0),
    tBest,
    distM: bestDist,
    err: [tx - px, aimY - py, tz - pz],
  }
}

// Generate physics-guided next velocity proposals from a simulated attempt on one or more hypothesis worlds.
// Accepts an array of { world, goal, row } (length 1 for single-world, length K for multi-world!).
export function residualSteerProposals(vel, variantOutcomes, { maxSpeed = 16 } = {}) {
  const proposals = []
  const clipVel = v => {
    const spd = Math.hypot(v[0], v[1], v[2])
    if (!Number.isFinite(spd) || spd < 0.05) return [0.5, 0.5, 0]
    if (spd > maxSpeed) {
      const s = maxSpeed / spd
      return [round3(v[0] * s), round3(v[1] * s), round3(v[2] * s)]
    }
    return [round3(v[0]), round3(v[1]), round3(v[2])]
  }

  const failing = variantOutcomes.filter(o => !o.row?.score?.pass)
  if (!failing.length) return proposals

  // Check if any failing rollout touched an avoided obstacle
  let hitAvoid = false
  const misses = []
  for (const f of failing) {
    const miss = computeClosestMiss(f.row.path, f.world, f.goal)
    if (miss) {
      const touchedAvoid = (f.row.hits || []).some(([idx]) => miss.avoids.includes(idx) || miss.inferredIndices?.includes(idx))
      if (touchedAvoid) hitAvoid = true
      misses.push({ ...miss, touchedAvoid, loss: f.row.score?.loss ?? miss.distM })
    }
  }
  if (!misses.length) return proposals

  // 1. Consensus mean correction across all failing hypotheses (for multi-world alignment)
  const meanStep = [0, 0, 0]
  for (const m of misses) {
    meanStep[0] += m.err[0] / m.tBest
    meanStep[1] += m.err[1] / m.tBest
    meanStep[2] += m.err[2] / m.tBest
  }
  meanStep[0] /= misses.length
  meanStep[1] /= misses.length
  meanStep[2] /= misses.length

  // Full-gain and damped-gain ballistic steps
  for (const alpha of [0.95, 0.65, 1.25]) {
    const dv = [meanStep[0] * alpha, meanStep[1] * alpha * 0.7, meanStep[2] * alpha]
    // Clamp crazy huge jumps when a ball bounced far away
    const mag = Math.hypot(dv[0], dv[1], dv[2])
    const cap = 3.2
    const scale = mag > cap ? cap / mag : 1
    proposals.push(clipVel([vel[0] + dv[0] * scale, vel[1] + dv[1] * scale, vel[2] + dv[2] * scale]))
  }

  // High-arc variant for cavity targets (clear rim / drop steeply into a bowl!)
  if (misses[0].isCavity) {
    const dv = [meanStep[0] * 0.8, Math.max(0.35, meanStep[1] * 0.5 + 0.45), meanStep[2] * 0.85]
    const mag = Math.hypot(dv[0], dv[1], dv[2])
    const scale = mag > 3.2 ? 3.2 / mag : 1
    proposals.push(clipVel([vel[0] + dv[0] * scale, vel[1] + dv[1] * scale, vel[2] + dv[2] * scale]))
  }

  // If an avoided obstacle (e.g. Mug or Wall) was hit, add vertical clearance + lateral dodge proposals
  if (hitAvoid) {
    proposals.push(clipVel([vel[0] + meanStep[0] * 0.5, vel[1] + 0.95, vel[2] + meanStep[2] * 0.7]))
    proposals.push(clipVel([vel[0] + meanStep[0] * 0.5, vel[1] + 0.35, vel[2] + meanStep[2] * 0.6 + 0.65]))
    proposals.push(clipVel([vel[0] + meanStep[0] * 0.5, vel[1] + 0.35, vel[2] + meanStep[2] * 0.6 - 0.65]))
  }

  // 2. If K > 1 failing hypotheses, also propose steering specifically for the worst-loss hypothesis
  if (misses.length > 1) {
    misses.sort((a, b) => b.loss - a.loss)
    const w = misses[0]
    const dv = [w.err[0] / w.tBest * 0.85, w.err[1] / w.tBest * 0.6, w.err[2] / w.tBest * 0.85]
    const mag = Math.hypot(dv[0], dv[1], dv[2])
    const scale = mag > 3.2 ? 3.2 / mag : 1
    proposals.push(clipVel([vel[0] + dv[0] * scale, vel[1] + dv[1] * scale, vel[2] + dv[2] * scale]))
  }

  return proposals
}

// Exact closed-form ballistic launch proposals from actor start to primary target under a hypothesis
// world's own gravity + global acceleration fields:
//   v0(T) = (pTarget - pStart) / T - 0.5 * a_net * T
// Sweeping flight times T naturally generates low direct arcs AND high wall-clearing arcs while
// cancelling arbitrary discovered 3D crosswinds, headwinds, table tilts, and buoyancy/lift!
export function ballisticFieldProposals(world, actorIndex, goal, { maxSpeed = 16 } = {}) {
  const actor = world?.items?.[actorIndex]
  const { targets } = extractGoalTargets(world, goal)
  if (!actor || !targets.length) return []
  const primary = targets[0]
  const p0 = actor.pos
  const pT = [
    primary.item.pos[0],
    primary.isCavity ? primary.item.pos[1] + Math.max(0.06, (primary.item.size?.[1] || 0.14) * 0.45) : primary.item.pos[1],
    primary.item.pos[2],
  ]
  const aNet = [0, -(world.gravity ?? 9.81), 0]
  const spanX = Math.max(1.0, Math.abs(pT[0] - p0[0]))
  for (const f of world.systems?.fields || []) {
    if (f.enabled !== false && f.type === 'acceleration' && Array.isArray(f.acceleration)) {
      const fSizeX = Number(f.size?.[0] ?? 50)
      const weight = fSizeX >= 20 ? 1.0 : Math.max(0.18, Math.min(0.65, fSizeX / spanX))
      aNet[0] += Number(f.acceleration[0] || 0) * weight
      aNet[1] += Number(f.acceleration[1] || 0) * weight
      aNet[2] += Number(f.acceleration[2] || 0) * weight
    }
  }
  const dragBoost = 1 + Math.min(0.6, Math.max(0, (actor.drag ?? 0.08) - 0.08) * 0.55)
  const times = [0.55, 0.72, 0.92, 1.15, 1.42, 1.72, 2.05, 2.45]
  // If an inferred barrier was discovered along the flight path, add high-clearance arcs to clear its top!
  const hasInferredBarrier = world.items.some(o => o.inferred)
  const out = []
  // For flat ground-level stopping/near goals, prepend closed-form friction-slide speeds v = sqrt(2 * mu * g * d)
  const horizDist = Math.hypot(pT[0] - p0[0], pT[2] - p0[2])
  if (!primary.isCavity && primary.kind === 'near' && Math.abs(pT[1] - p0[1]) < 0.65 && horizDist > 0.4) {
    const ux = (pT[0] - p0[0]) / horizDist
    const uz = (pT[2] - p0[2]) / horizDist
    const gAbs = Math.max(1, Math.abs(aNet[1]))
    for (const mu of [0.16, 0.32, 0.52]) {
      const spd = Math.min(maxSpeed, Math.sqrt(2 * mu * gAbs * horizDist))
      out.push([round3(ux * spd), 0, round3(uz * spd)])
    }
  }
  const sweepTimes = hasInferredBarrier ? [2.15, 2.38, 1.85, 1.50, 1.15, 0.92, 0.72, 0.55] : times
  for (const T of sweepTimes) {
    const vx = ((pT[0] - p0[0]) / T - 0.5 * aNet[0] * T) * dragBoost
    const vy = ((pT[1] - p0[1]) / T - 0.5 * aNet[1] * T) * (1 + (dragBoost - 1) * 0.5)
    const vz = ((pT[2] - p0[2]) / T - 0.5 * aNet[2] * T) * dragBoost
    const spd = Math.hypot(vx, vy, vz)
    if (Number.isFinite(spd) && spd > 0.2 && spd <= maxSpeed) {
      out.push([round3(vx), round3(vy), round3(vz)])
    }
  }
  if (hasInferredBarrier) {
    // Also seed steeper high-clearance arcs that clear an obstacle right in front of the target
    for (const T of [2.25, 2.45]) {
      const vx = ((pT[0] - p0[0]) / T - 0.5 * aNet[0] * T) * (dragBoost + 0.08)
      const vy = Math.min(11.9, ((pT[1] - p0[1]) / T - 0.5 * aNet[1] * T) * (1 + (dragBoost - 1) * 0.5) + 0.9)
      const vz = ((pT[2] - p0[2]) / T - 0.5 * aNet[2] * T) * dragBoost
      if (Math.hypot(vx, vy, vz) <= maxSpeed) out.unshift([round3(vx), round3(vy), round3(vz)])
    }
  }
  return out
}

// Run Afterimage's multi-push planner and package the solved plan as a verified Futures actionSequence!
export async function planMultiPushBranch({
  world,
  actorIndex,
  goalText,
  assets = new Map(),
  maxPushes = 3,
  maxWallSec = 8,
  stepSeconds = 3.5,
  seed = 1,
  signal = null,
  onProgress = null,
}) {
  const prepared = RapierFuturesBackend.prepareWorld(world, actorIndex, goalText, assets)
  if (!prepared.compiled?.goal) throw Error(prepared.goalError || 'Goal failed to compile for multi-push planning.')
  const actorId = world.items[actorIndex]?.id ?? null

  const res = await planPushes(world, prepared.compiled.goal, {
    maxPushes,
    seconds: maxWallSec,
    stepSeconds,
    seed,
    signal,
    onProgress,
    assets,
  })

  if (!res.solved || !res.pushes?.length) {
    return {
      solved: false,
      reason: res.reason || 'No multi-push plan found within budget.',
      stats: res.stats,
      closest: res.closest || null,
      actionSequence: null,
      replay: null,
      verification: null,
    }
  }

  // Convert pushes [{ vel, at }] into a canonical Futures actionSequence:
  //   push 0 (at = 0)  -> { type: 'launch', tick: 0, vel }
  //   push k (at > 0)  -> { type: 'set_vel', tick: Math.round(at * 120), bodyId: actorId, vel, label: 'Push k+1' }
  const actionSequence = res.pushes.map((p, idx) => {
    const tick = Math.max(0, Math.round(Number(p.at || 0) * 120))
    if (idx === 0 && tick === 0) {
      return { type: 'launch', tick: 0, vel: p.vel.map(round3), label: 'Push 1 (launch)' }
    }
    return {
      type: 'set_vel',
      tick: Math.max(1, tick),
      bodyId: actorId,
      vel: p.vel.map(round3),
      label: `Push ${idx + 1} @ ${Number(p.at).toFixed(2)} s`,
    }
  })

  const durationSeconds = Math.max(4, Math.ceil(res.seconds || 6))
  const replay = RapierFuturesBackend.replayCandidate(prepared, actionSequence, durationSeconds)
  const verification = RapierFuturesBackend.verifyResult(prepared, actionSequence, replay, durationSeconds)

  return {
    solved: Boolean(replay.score?.pass && verification.replayMatches),
    pushCount: res.pushes.length,
    durationSeconds,
    oddness: res.oddness,
    robustness: res.robustness,
    reason: res.reason,
    stats: res.stats,
    actionSequence,
    prepared,
    replay,
    verification,
  }
}
