// Frozen learned world-model & analytical coarse-screening ablation + local training example exporter.
//
// Strictly separates ranker classes so non-neural analytical coarse rollouts are NEVER credited to a neural model:
//   - shot_mlp:             actual frozen neural MLP in learned.js / shot-model.json (isNeural = true)
//   - coarse_learned:       Forecaster with a non-null learned contact network (isNeural = true)
//   - coarse_analytical:    Forecaster with net = null (non-neural analytical coarse rollout, isNeural = false)
//   - coarse_mesh_proxy:    opt-in experimental bounding-stand-in proxy for imported meshes + analytical Forecaster,
//                           always verified in native Rapier (isNeural = false, isProxy = true)
//   - fallback_conventional: no ranker applies; falls back to conventional velocity-spread order (isNeural = false)
//
// Matched ablation rules:
//   - Identical shared proposal bank, identical velocity-spacing thresholds, identical native Rapier budget.
//   - Individual 120 / 240 / 480 Hz verification on every method's winning launch.
//   - Separate setup, inference, fallback, native simulation, and verification timings.

import { eligible, forecast } from './learned.js'
import { notCovered, Forecaster } from './world-model.js'
import { shotFrame } from './shot-features.js'
import { planner, automaticLimits } from './planner.js'
import { RapierFuturesBackend } from './futures-backend.js'
import { clusterFutures } from './futures-cluster.js'
import { canonicalWorldFingerprint } from './futures-store.js'

const round1 = x => Number(x.toFixed(1))

// Build an explicit bounding-stand-in proxy world for imported GLB meshes so coarse analytical screening
// can be tested on imported worlds without ever claiming native mesh fidelity.
// Rejects any non-mesh unsupported feature (unsupported systems, joints, goal rules) explicitly!
export function buildCoarseMeshProxy(world, goal = null) {
  const rawReason = notCovered(world, goal)
  if (!rawReason) {
    return { supported: false, reason: 'World is already covered natively without mesh proxy.', proxyWorld: null, proxiedItems: [], caveats: [] }
  }
  if (!/imported meshes|shape/i.test(rawReason)) {
    return { supported: false, reason: `Mesh proxy cannot bypass non-geometry exclusion (${rawReason}).`, proxyWorld: null, proxiedItems: [], caveats: [] }
  }
  const proxyWorld = structuredClone(world)
  const proxiedItems = []
  const caveats = []
  for (const o of proxyWorld.items) {
    if (o.asset && !o.box) {
      const hadCavity = Boolean(o.cavity)
      const hadPieces = Boolean(o.pieces?.length)
      // Remove unsupported mesh-only fields and replace with explicit bounding stand-in
      delete o.asset
      delete o.pieces
      delete o.cavity
      delete o.spread
      o.box = true
      if (!['Ball', 'Box', 'Domino', 'Cylinder', 'Cone', 'Ramp'].includes(o.kind)) {
        o.kind = 'Box'
      }
      proxiedItems.push({ id: o.id, name: o.name, proxyKind: o.kind, hadCavity, hadPieces })
      if (hadCavity) {
        caveats.push(`"${o.name}" has a hollow cavity approximated by a solid bounding ${o.kind} stand-in`)
      } else if (hadPieces) {
        caveats.push(`"${o.name}" has multi-piece convex geometry approximated by a single ${o.kind} bounding box`)
      }
    }
  }
  const postReason = notCovered(proxyWorld, goal)
  if (postReason) {
    return {
      supported: false,
      reason: `Proxy world still unsupported after mesh replacement (${postReason}).`,
      proxyWorld: null,
      proxiedItems,
      caveats,
    }
  }
  return {
    supported: true,
    reason: null,
    proxyWorld,
    proxiedItems,
    caveats,
  }
}

// Check which frozen neural or analytical screening capability applies to (world, goal, seconds).
export function learnedCapability(world, goal, seconds = 4, { coarseNet = null, allowMeshProxy = false } = {}) {
  const shotOk = Boolean(goal && eligible(world, goal, seconds))
  const wmReason = goal ? notCovered(world, goal) : 'no goal'
  const wmOk = Boolean(goal && !wmReason)
  const proxyInfo = (!shotOk && !wmOk && allowMeshProxy && goal) ? buildCoarseMeshProxy(world, goal) : null
  const proxyOk = Boolean(proxyInfo?.supported)

  let rankerKind = 'fallback_conventional'
  let isNeural = false
  let modeLabel = `Fallback to conventional physics (${wmReason})`
  if (shotOk) {
    rankerKind = 'shot_mlp'
    isNeural = true
    modeLabel = 'Frozen neural shot-model MLP + Rapier'
  } else if (wmOk && coarseNet) {
    rankerKind = 'coarse_learned'
    isNeural = true
    modeLabel = 'Frozen coarse learned Forecaster + Rapier'
  } else if (wmOk) {
    rankerKind = 'coarse_analytical'
    isNeural = false
    modeLabel = 'Non-neural analytical coarse Forecaster (net = null) + Rapier'
  } else if (proxyOk) {
    rankerKind = 'coarse_mesh_proxy'
    isNeural = false
    modeLabel = `Experimental non-neural coarse mesh proxy (${proxyInfo.proxiedItems.length} proxied) + native Rapier`
  }

  return {
    shotModelEligible: shotOk,
    worldModelEligible: wmOk,
    worldModelReason: wmReason,
    coarseNetAttached: Boolean(coarseNet),
    meshProxyEligible: proxyOk,
    meshProxyInfo: proxyInfo,
    rankerKind,
    isNeural,
    usable: shotOk || wmOk || proxyOk,
    modeLabel,
  }
}

// Greedy velocity-spread selector with explicit spacing schedule.
// Used IDENTICALLY for both conventional and ranked methods so threshold asymmetry cannot bias results!
function selectSpaced(orderedVels, limit, spacingSchedule) {
  const picked = []
  for (const gap of spacingSchedule) {
    for (const vel of orderedVels) {
      if (picked.length >= limit) break
      if (picked.includes(vel)) continue
      if (gap > 0 && picked.some(v => Math.hypot(v[0] - vel[0], v[1] - vel[1], v[2] - vel[2]) <= gap)) continue
      picked.push(vel)
    }
    if (picked.length >= limit) break
  }
  return picked
}

// Run a strictly controlled, paired comparison on identical proposal bank, identical spacing schedule,
// identical Rapier preview budget, and individual 120 / 240 / 480 Hz winner verification:
//   - guided:              3-round adaptive Rapier planner
//   - diverseConventional: shared bank in original order + spacing schedule
//   - diverseRanked:       exact same shared bank sorted by active ranker + IDENTICAL spacing schedule
export function runPairedSearchComparison(world, actorIndex, goalText, {
  budget = 64,
  seconds = 4,
  assets = new Map(),
  spacingSchedule = [0.8, 0.25, 0],
  coarseNet = null,
  allowMeshProxy = false,
  verifyWinner = true,
} = {}) {
  const tSetup0 = performance.now()
  const prepared = RapierFuturesBackend.prepareWorld(world, actorIndex, goalText, assets)
  if (!prepared.compiled?.goal) throw Error(prepared.goalError || 'Goal failed to compile.')
  const goal = prepared.compiled.goal
  const limits = automaticLimits(world, goal, seconds)
  const params = { count: budget, ...limits, seconds }
  const cap = learnedCapability(world, goal, seconds, { coarseNet, allowMeshProxy })

  // Shared candidate bank for diverseConventional vs diverseRanked
  const bankSize = Math.max(128, budget * 4)
  const sharedBank = planner(world, goal, { ...params, count: bankSize })(0, []).slice(1).map(a => a.vel)
  const actorVel = [...(world.items[actorIndex]?.vel || [0, 0, 0])]
  const setupMs = round1(performance.now() - tSetup0)

  function verifyMethodWinner(rows) {
    if (!verifyWinner) {
      return { verifiedPass: null, rateAgreement: 'not_checked', verifyMs: 0, winnerId: null }
    }
    const winners = rows.filter(r => r.id !== 0 && r.score?.pass)
    if (!winners.length) {
      return { verifiedPass: false, rateAgreement: 'not_checked', verifyMs: 0, winnerId: null }
    }
    const tV0 = performance.now()
    // Verify top passing candidates (up to 3) at 120 / 240 / 480 Hz
    let agreedWinner = null
    let bestVer = null
    for (const cand of winners.slice(0, 3)) {
      const seq = [{ type: 'launch', tick: 0, vel: [...cand.vel] }]
      const replay = RapierFuturesBackend.replayCandidate(prepared, seq, seconds)
      const ver = RapierFuturesBackend.verifyResult(prepared, seq, replay, seconds)
      if (!bestVer) bestVer = { cand, ver }
      if (ver.replayMatches && ver.status === 'multi_rate_verified') {
        agreedWinner = { cand, ver }
        break
      }
    }
    const verifyMs = round1(performance.now() - tV0)
    const chosen = agreedWinner || bestVer
    const rateAgreement = chosen.ver.status === 'multi_rate_verified'
      ? 'agreed'
      : chosen.ver.status === 'rate_sensitive'
        ? 'sensitive'
        : 'not_checked'
    return {
      verifiedPass: Boolean(agreedWinner),
      rateAgreement,
      verifyMs,
      winnerId: chosen.cand.id,
    }
  }

  function evalMethod(name, actions, meta = {}) {
    const tSim0 = performance.now()
    const rows = RapierFuturesBackend.previewBatch(prepared, actions.slice(0, budget), seconds)
    const nativeMs = round1(performance.now() - tSim0)
    const clusters = clusterFutures(rows, world, goal, actorIndex)
    const firstPassIdx = rows.findIndex(r => r.id !== 0 && r.score?.pass)
    const ver = verifyMethodWinner(rows)
    const inferenceMs = meta.inferenceMs ?? 0
    const fallbackMs = meta.fallbackMs ?? 0
    const totalWallMs = round1(setupMs + inferenceMs + fallbackMs + nativeMs + ver.verifyMs)
    return {
      method: name,
      budget,
      spacingSchedule: [...spacingSchedule],
      evaluated: rows.length,
      passed: clusters.totalPassed,
      verifiedPass: ver.verifiedPass,
      rateAgreement: ver.rateAgreement,
      winnerId: ver.winnerId,
      distinctPassingRoutes: clusters.distinctPassingRoutes,
      distinctClusters: clusters.distinctClusters,
      firstPassAt: firstPassIdx >= 0 ? firstPassIdx + 1 : null,
      bestLoss: Number(Math.min(...rows.filter(r => r.id !== 0).map(r => r.score?.loss ?? 99)).toFixed(4)),
      timings: {
        setupMs,
        inferenceMs,
        fallbackMs,
        nativeMs,
        verifyMs: ver.verifyMs,
        totalWallMs,
      },
      elapsedMs: nativeMs,
      totalWallMs,
      ...meta,
    }
  }

  // 1. Guided planner (3-round adaptive Rapier planner)
  const tGuided0 = performance.now()
  const gPlan = planner(world, goal, params)
  let gRows = []
  for (let round = 0; round < 3 && gRows.length < budget; round++) {
    const acts = gPlan(round, gRows)
    if (!acts?.length) break
    const slice = acts.slice(0, budget - gRows.length)
    gRows.push(...RapierFuturesBackend.previewBatch(prepared, slice, seconds))
  }
  const gNativeMs = round1(performance.now() - tGuided0)
  const gClusters = clusterFutures(gRows, world, goal, actorIndex)
  const gFirstIdx = gRows.findIndex(r => r.id !== 0 && r.score?.pass)
  const gVer = verifyMethodWinner(gRows)
  const gTotalMs = round1(setupMs + gNativeMs + gVer.verifyMs)
  const guided = {
    method: 'guided_planner',
    rankerKind: 'guided_planner',
    isNeural: false,
    budget,
    evaluated: gRows.length,
    passed: gClusters.totalPassed,
    verifiedPass: gVer.verifiedPass,
    rateAgreement: gVer.rateAgreement,
    winnerId: gVer.winnerId,
    distinctPassingRoutes: gClusters.distinctPassingRoutes,
    distinctClusters: gClusters.distinctClusters,
    firstPassAt: gFirstIdx >= 0 ? gFirstIdx + 1 : null,
    bestLoss: Number(Math.min(...gRows.filter(r => r.id !== 0).map(r => r.score?.loss ?? 99)).toFixed(4)),
    timings: {
      setupMs,
      inferenceMs: 0,
      fallbackMs: 0,
      nativeMs: gNativeMs,
      verifyMs: gVer.verifyMs,
      totalWallMs: gTotalMs,
    },
    elapsedMs: gNativeMs,
    totalWallMs: gTotalMs,
    neuralForwardPasses: 0,
    analyticalRollouts: 0,
    inferenceCalls: 0,
    fallbackUsed: false,
  }

  // 2. Diverse conventional (exact shared bank in original order + IDENTICAL spacingSchedule)
  const convVels = selectSpaced(sharedBank, budget - 1, spacingSchedule)
  const convActions = [{ id: 0, vel: actorVel }, ...convVels.map((vel, i) => ({ id: i + 1, vel }))]
  const diverseConventional = evalMethod('diverse_conventional', convActions, {
    rankerKind: 'conventional_spaced',
    isNeural: false,
    neuralForwardPasses: 0,
    analyticalRollouts: 0,
    inferenceCalls: 0,
    fallbackUsed: false,
    inferenceMs: 0,
    fallbackMs: 0,
    rankOverheadMs: 0,
  })

  // 3. Diverse ranked (exact same sharedBank, exact same spacingSchedule, strictly separated attribution!)
  let neuralForwardPasses = 0
  let analyticalRollouts = 0
  let fallbackUsed = false
  let inferenceMs = 0
  let fallbackMs = 0
  let orderedVels = sharedBank
  const rankerKind = cap.rankerKind
  const isNeural = cap.isNeural

  const tRank0 = performance.now()
  if (rankerKind === 'shot_mlp') {
    const frame = shotFrame(world, goal)
    const avoid = goal.rules.some(r => r.kind === 'avoid')
    const scored = sharedBank.map((vel, idx) => {
      neuralForwardPasses += 1
      const f = frame.features(vel)
      const pred = forecast(f)
      const prob = pred.hit * (avoid ? 1 - pred.barrier : 1)
      return { vel, score: prob, idx }
    }).sort((a, b) => b.score - a.score || a.idx - b.idx)
    orderedVels = scored.map(c => c.vel)
    inferenceMs = round1(performance.now() - tRank0)
  } else if (rankerKind === 'coarse_learned' || rankerKind === 'coarse_analytical') {
    const fc = new Forecaster(world, actorIndex, goal, coarseNet || null)
    const scored = []
    for (let idx = 0; idx < sharedBank.length; idx++) {
      const vel = sharedBank[idx]
      analyticalRollouts += 1
      const r = fc.run(vel, Math.min(seconds, 3))
      if (coarseNet && r) neuralForwardPasses += Math.max(1, (r.hits || []).length)
      const score = r ? ((r.score?.pass ? 2.0 : 0) - (r.score?.loss ?? 10)) : -999
      scored.push({ vel, score, idx })
    }
    scored.sort((a, b) => b.score - a.score || a.idx - b.idx)
    orderedVels = scored.map(c => c.vel)
    inferenceMs = round1(performance.now() - tRank0)
  } else if (rankerKind === 'coarse_mesh_proxy' && cap.meshProxyInfo?.proxyWorld) {
    const fc = new Forecaster(cap.meshProxyInfo.proxyWorld, actorIndex, goal, null)
    const scored = []
    for (let idx = 0; idx < sharedBank.length; idx++) {
      const vel = sharedBank[idx]
      analyticalRollouts += 1
      const r = fc.run(vel, Math.min(seconds, 3))
      const score = r ? ((r.score?.pass ? 2.0 : 0) - (r.score?.loss ?? 10)) : -999
      scored.push({ vel, score, idx })
    }
    scored.sort((a, b) => b.score - a.score || a.idx - b.idx)
    orderedVels = scored.map(c => c.vel)
    inferenceMs = round1(performance.now() - tRank0)
  } else {
    fallbackUsed = true
    fallbackMs = round1(performance.now() - tRank0)
  }

  // Apply the IDENTICAL spacingSchedule used by diverseConventional!
  const rankedVels = fallbackUsed ? convVels : selectSpaced(orderedVels, budget - 1, spacingSchedule)
  const rankedActions = [{ id: 0, vel: actorVel }, ...rankedVels.map((vel, i) => ({ id: i + 1, vel }))]
  const diverseRanked = evalMethod(`diverse_${rankerKind}`, rankedActions, {
    rankerKind,
    rankerUsed: rankerKind,
    isNeural,
    isProxy: rankerKind === 'coarse_mesh_proxy',
    neuralForwardPasses,
    analyticalRollouts,
    inferenceCalls: neuralForwardPasses + analyticalRollouts,
    fallbackUsed,
    inferenceMs,
    fallbackMs,
    rankOverheadMs: round1(inferenceMs + fallbackMs),
    proxyCaveats: rankerKind === 'coarse_mesh_proxy' ? (cap.meshProxyInfo?.caveats || []) : [],
  })

  return {
    worldName: world.name,
    worldFingerprint: canonicalWorldFingerprint(world),
    goalText,
    spacingSchedule: [...spacingSchedule],
    capability: cap,
    guided,
    diverseConventional,
    diverseRanked,
    // Backward-compatible alias; callers should inspect diverseRanked.rankerKind & isNeural!
    diverseLearned: diverseRanked,
  }
}

// Export a reusable local training example JSON with strict separation of
// model_inputs vs evaluation_only_labels (hidden truth / post-decision outcomes).
// Never auto-exports private user uploads; must be explicitly triggered by user/caller.
export function buildLocalTrainingExample({
  world,
  actorIndex,
  goalText,
  actionSequence,
  observation = null,
  verifiedOutcome = null,
  hiddenTruth = null,
  explicitUserConsent = false,
}) {
  if (!explicitUserConsent) {
    throw Error('Training example export requires explicit user consent (never auto-includes private uploads).')
  }
  const cleanWorld = structuredClone(world)
  if (cleanWorld.context?.extensions?.futures) delete cleanWorld.context.extensions.futures
  return {
    format: 'afterimage-local-training-example',
    version: 1,
    createdAt: new Date().toISOString(),
    model_inputs: {
      worldFingerprint: canonicalWorldFingerprint(cleanWorld),
      worldName: cleanWorld.name,
      gravity: cleanWorld.gravity,
      floor: cleanWorld.floor,
      actorIndex,
      goalText,
      actionSequence: structuredClone(actionSequence || []),
      items: cleanWorld.items.map(o => ({
        id: o.id,
        name: o.name,
        kind: o.kind,
        pos: [...o.pos],
        size: [...o.size],
        rot: [...o.rot],
        dynamic: o.dynamic,
        mass: o.mass,
        friction: o.friction,
        bounce: o.bounce,
      })),
      observedTrack: observation
        ? {
            digest: observation.digest,
            sourceKind: observation.sourceKind,
            timestampsSec: [...observation.timestampsSec],
            positions: structuredClone(observation.positions),
            launchVel: [...observation.launchVel],
          }
        : null,
    },
    evaluation_only_labels: {
      verifiedOutcome: verifiedOutcome ? structuredClone(verifiedOutcome) : null,
      hiddenTruth: hiddenTruth ? structuredClone(hiddenTruth) : null,
    },
  }
}
