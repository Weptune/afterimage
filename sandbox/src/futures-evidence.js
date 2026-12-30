// Evidence-conditioned world modeling for Afterimage Futures.
// Answers: "Which unknown fact about this world would make me choose a different action?"
//
// Strictly distinguishes epistemic categories:
//   - observed: measured positions/timestamps from a recording or video
//   - inferred: surviving physical hypotheses filtered by fit to observations
//   - simulated: forward rollouts under a hypothesis
//   - verified_in_model: multi-rate (120/240/480 Hz) verified rollouts in the current model
//
// Never converts variant counts into calibrated real-world probabilities.
// Preserves ambiguity when observations do not distinguish competing hypotheses.
// Deduplicates identical recordings so duplicate uploads never collapse uncertainty.

import { RapierFuturesBackend } from './futures-backend.js'
import { EPISTEMIC_LABELS } from './futures-store.js'
import { emptySystems } from './systems.js'
import { deviation } from './branches.js'
import { automaticLimits, planner } from './planner.js'
import { residualSteerProposals, ballisticFieldProposals } from './futures-planner.js'
import { SimulationBudget, clampToFeasibleLaunch } from './futures-budget.js'

const round3 = x => Number(x.toFixed(3))
const round4 = x => Number(x.toFixed(4))

function fnv1a(str) {
  let h = 2166136261 >>> 0
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i)
    h = Math.imul(h, 16777619) >>> 0
  }
  return h.toString(16).padStart(8, '0')
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)) }

function cloneWorldWith(world, mutate) {
  const next = structuredClone(world)
  mutate(next)
  return next
}

// Build a clean, defensible bank of plausible physical variants around the current world.
// Covers rebound, surface friction, air drag / damping, hidden lateral force, and target/obstacle mass.
export function buildPlausibleWorlds(world, actorIndex = 0) {
  const actor = world.items[actorIndex]
  const others = world.items.filter((_, i) => i !== actorIndex)
  const movables = others.filter(o => o.dynamic)
  const actorPos = actor?.pos || [0, 0.5, 0]

  const variants = [
    {
      id: 'nominal',
      label: 'Nominal (authored)',
      category: 'baseline',
      assumption: 'Current world properties as authored.',
      world: structuredClone(world),
    },
    {
      id: 'high_bounce',
      label: 'Higher rebound (+0.28)',
      category: 'rebound',
      assumption: 'Surfaces & actor bounce noticeably more strongly (+0.28 restitution).',
      world: cloneWorldWith(world, w => {
        for (const o of w.items) o.bounce = clamp((o.bounce ?? 0.4) + 0.28, 0.05, 0.94)
      }),
    },
    {
      id: 'low_bounce',
      label: 'Damped rebound (0.4×)',
      category: 'rebound',
      assumption: 'Impacts lose more energy (restitution scaled to 40%).',
      world: cloneWorldWith(world, w => {
        for (const o of w.items) o.bounce = clamp((o.bounce ?? 0.4) * 0.4, 0.02, 0.9)
      }),
    },
    {
      id: 'low_friction',
      label: 'Slippery surfaces (0.3× friction)',
      category: 'friction',
      assumption: 'Rolling/sliding friction is much lower (30% of authored).',
      world: cloneWorldWith(world, w => {
        for (const o of w.items) o.friction = clamp((o.friction ?? 0.5) * 0.3, 0.04, 1.2)
      }),
    },
    {
      id: 'high_friction',
      label: 'Grippy surfaces (1.8× friction)',
      category: 'friction',
      assumption: 'Surfaces grip strongly (friction raised to 1.8× + 0.15).',
      world: cloneWorldWith(world, w => {
        for (const o of w.items) o.friction = clamp((o.friction ?? 0.5) * 1.8 + 0.15, 0.1, 1.4)
      }),
    },
    {
      id: 'crosswind_pos_z',
      label: 'Hidden side drift (+Z, 1.8 m/s²)',
      category: 'hidden_force',
      assumption: 'Unmodeled lateral acceleration (+1.8 m/s² along +Z, e.g. draft or table tilt).',
      world: cloneWorldWith(world, w => {
        w.systems ??= emptySystems()
        w.systems.fields.push({
          id: 'hyp-wind-pos-z',
          type: 'acceleration',
          enabled: true,
          center: [actorPos[0], actorPos[1], actorPos[2]],
          size: [40, 40, 40],
          acceleration: [0, 0, 1.8],
        })
      }),
    },
    {
      id: 'crosswind_neg_z',
      label: 'Hidden side drift (−Z, 1.8 m/s²)',
      category: 'hidden_force',
      assumption: 'Unmodeled lateral acceleration (−1.8 m/s² along −Z, e.g. draft or table tilt).',
      world: cloneWorldWith(world, w => {
        w.systems ??= emptySystems()
        w.systems.fields.push({
          id: 'hyp-wind-neg-z',
          type: 'acceleration',
          enabled: true,
          center: [actorPos[0], actorPos[1], actorPos[2]],
          size: [40, 40, 40],
          acceleration: [0, 0, -1.8],
        })
      }),
    },
    {
      id: 'headwind_drag',
      label: 'Headwind / extra air resistance',
      category: 'drag',
      assumption: 'Extra resistance slowing forward motion (−1.4 m/s² opposing +X and higher damping).',
      world: cloneWorldWith(world, w => {
        const a = w.items[actorIndex]
        if (a) a.drag = clamp((a.drag ?? 0.08) + 0.45, 0.08, 3.0)
        w.systems ??= emptySystems()
        w.systems.fields.push({
          id: 'hyp-drag-x',
          type: 'acceleration',
          enabled: true,
          center: [actorPos[0], actorPos[1], actorPos[2]],
          size: [40, 40, 40],
          acceleration: [-1.4, 0, 0],
        })
      }),
    },
  ]

  if (movables.length) {
    variants.push({
      id: 'heavy_objects',
      label: 'Heavier movable objects (2× mass)',
      category: 'mass',
      assumption: 'Other movable objects are twice as heavy as estimated.',
      world: cloneWorldWith(world, w => {
        w.items.forEach((o, i) => {
          if (i !== actorIndex && o.dynamic) o.mass = clamp(o.mass * 2, 0.01, 10000)
        })
      }),
    })
  }

  return variants
}

// Validate an uploaded or generated trajectory observation.
// Requires explicit finite strictly-increasing timestamps (seconds) and 3D positions (m).
export function validateObservationRecording(raw) {
  if (!raw || typeof raw !== 'object') throw Error('Recording must be a JSON object.')
  const times = raw.timestampsSec || raw.times
  const positions = raw.positions || raw.track
  const vel = raw.launchVel || raw.vel || raw.launch?.vel
  if (!Array.isArray(times) || !Array.isArray(positions)) {
    throw Error('Recording must include "timestampsSec" (array of seconds) and "positions" (array of [x,y,z] in meters).')
  }
  if (times.length < 4 || times.length !== positions.length) {
    throw Error(`Recording requires at least 4 matching timestamp/position samples (got ${times.length} times, ${positions.length} positions).`)
  }
  if (!Array.isArray(vel) || vel.length !== 3 || !vel.every(Number.isFinite)) {
    throw Error('Recording must include a finite 3D launch velocity ("launchVel": [vx, vy, vz] in m/s).')
  }
  let prevT = -1
  let validCount = 0
  let totalDisp = 0
  for (let i = 0; i < times.length; i++) {
    const t = Number(times[i])
    const p = positions[i]
    if (!Number.isFinite(t) || t < 0) throw Error(`Invalid timestamp at sample ${i}.`)
    if (t <= prevT) throw Error(`Timestamps must be strictly increasing (sample ${i}: ${t} <= ${prevT}).`)
    prevT = t
    if (p === null) continue
    if (!Array.isArray(p) || p.length !== 3 || !p.every(Number.isFinite)) {
      throw Error(`Invalid 3D position at sample ${i}.`)
    }
    if (validCount > 0) {
      const prevP = positions[i - 1]
      if (prevP) totalDisp += Math.hypot(p[0] - prevP[0], p[1] - prevP[1], p[2] - prevP[2])
    }
    validCount += 1
  }
  if (validCount < 4) throw Error(`Too few visible samples (${validCount}); need at least 4 valid 3D samples.`)
  if (totalDisp < 0.02) throw Error('Observed trajectory has almost zero motion (< 2 cm total displacement); cannot identify physics.')

  const durationSec = times[times.length - 1]
  const digest = 'obs-' + fnv1a(JSON.stringify({
    v: vel.map(x => Number(x.toFixed(4))),
    t: times.map(x => Number(x.toFixed(4))),
    p: positions.map(pt => pt ? pt.map(x => Number(x.toFixed(4))) : null),
  }))

  return {
    digest,
    sourceName: String(raw.sourceName || raw.name || 'Uploaded recording'),
    sourceKind: String(raw.sourceKind || 'trajectory_json'),
    epistemicLabel: EPISTEMIC_LABELS.OBSERVED,
    launchVel: vel.map(Number),
    timestampsSec: times.map(Number),
    positions: positions.map(p => p ? p.map(Number) : null),
    durationSec: round4(durationSec),
    validSamples: validCount,
    totalSamples: times.length,
    noiseM: Number.isFinite(raw.noiseM) && raw.noiseM > 0 ? Number(raw.noiseM) : 0.012,
    launchUncertaintyMps: Number.isFinite(raw.launchUncertaintyMps) && raw.launchUncertaintyMps > 0 ? Number(raw.launchUncertaintyMps) : 0,
  }
}

// Sample a 30 Hz simulated path Float32Array at an arbitrary physical timestamp (seconds).
function samplePathAtTime(path, timeSec) {
  const nPts = Math.floor(path.length / 3)
  if (nPts === 0) return [0, 0, 0]
  const f = clamp(timeSec * 30, 0, nPts - 1)
  const i0 = Math.floor(f)
  const i1 = Math.min(nPts - 1, i0 + 1)
  const a = f - i0
  return [
    path[i0 * 3] + a * (path[i1 * 3] - path[i0 * 3]),
    path[i0 * 3 + 1] + a * (path[i1 * 3 + 1] - path[i0 * 3 + 1]),
    path[i0 * 3 + 2] + a * (path[i1 * 3 + 2] - path[i0 * 3 + 2]),
  ]
}

// Score how closely a simulated trajectory matches an observation on the exact recording timestamps.
// Returns standard L2 RMS alongside Huber-robust error (resistant to spurious tracker outlier frames) and inlier fraction.
export function scoreTrajectoryAgainstObservation(simPath, obs) {
  let sumSq = 0
  let sumHuber = 0
  let peakM = 0
  let count = 0
  let inliers = 0
  const delta = Math.max(0.08, (obs.noiseM || 0.012) * 4.5)
  for (let i = 0; i < obs.timestampsSec.length; i++) {
    const p = obs.positions[i]
    if (!p) continue
    const pred = samplePathAtTime(simPath, obs.timestampsSec[i])
    const d = Math.hypot(pred[0] - p[0], pred[1] - p[1], pred[2] - p[2])
    sumSq += d * d
    // Scaled Huber loss whose sqrt equals d for inliers (d <= delta) and grows linearly for outliers (d > delta)
    sumHuber += d <= delta ? d * d : delta * (2 * d - delta)
    if (d <= delta) inliers += 1
    if (d > peakM) peakM = d
    count += 1
  }
  const rmsM = count > 0 ? Math.sqrt(sumSq / count) : Infinity
  const huberM = count > 0 ? Math.sqrt(sumHuber / count) : Infinity
  return {
    rmsM: round4(rmsM),
    huberM: round4(huberM),
    peakM: round4(peakM),
    inlierFraction: count > 0 ? round4(inliers / count) : 0,
    samplesScored: count,
  }
}

// Generate a synthetic simulated recording from a hidden world variant (truth withheld from solver!).
// Used for controlled experiments and interactive demos; always labeled as simulated-observation.
export function generateSimulatedRecording(hiddenWorld, actorIndex, launchVel, seconds = 2.5, { fps = 30, noiseStdM = 0.004, seed = 101, assets = new Map(), sourceName = 'Simulated observation (truth hidden)' } = {}) {
  const prep = RapierFuturesBackend.prepareWorld(hiddenWorld, actorIndex, '', assets)
  const row = RapierFuturesBackend.replayCandidate(prep, { id: 1, vel: launchVel }, Math.max(1, Math.ceil(seconds)))
  let s = (seed >>> 0) || 1
  const rand = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return (s + 0.5) / 4294967296 }
  const gauss = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand())

  const steps = Math.max(6, Math.floor(seconds * fps))
  const timestampsSec = []
  const positions = []
  for (let k = 1; k <= steps; k++) {
    const t = Number((k / fps).toFixed(4))
    const p = samplePathAtTime(row.path, t)
    timestampsSec.push(t)
    positions.push([
      round4(p[0] + noiseStdM * gauss()),
      round4(p[1] + noiseStdM * gauss()),
      round4(p[2] + noiseStdM * gauss()),
    ])
  }
  return validateObservationRecording({
    sourceName,
    sourceKind: 'simulated_recording',
    launchVel,
    timestampsSec,
    positions,
    noiseM: Math.max(0.008, noiseStdM * 2.5),
  })
}

// Evaluate candidate actions across plausible worlds, filter by observations,
// identify decision-flipping uncertainties, and propose ONE revealing probe vs a fixed halfway probe.
export function evaluateUncertaintyAndEvidence({
  world,
  actorIndex,
  goalText,
  candidateActions,
  seconds = 4,
  assets = new Map(),
  observations = [],
  variants = null,
  budget = null,
}) {
  const bank = variants || buildPlausibleWorlds(world, actorIndex)
  const canUse = (phase = 'obsFit') => {
    if (!budget) return true
    if (!budget.canRun(1)) return false
    budget.record(phase, 1)
    return true
  }
  // Deduplicate observations by content digest (duplicate-recording invariance!)
  const dedupedObs = []
  const seenDigests = new Set()
  for (const raw of observations) {
    const obs = raw.digest ? raw : validateObservationRecording(raw)
    if (seenDigests.has(obs.digest)) continue
    seenDigests.add(obs.digest)
    dedupedObs.push(obs)
  }

  const preparedBank = bank.map(v => ({
    ...v,
    prepared: RapierFuturesBackend.prepareWorld(v.world, actorIndex, goalText, assets),
  }))

  // 1. Score each hypothesis against all unique observations (if any)
  let nativeSimsUsed = 0
  const hypothesisFits = preparedBank.map(v => {
    if (!dedupedObs.length) {
      return {
        id: v.id,
        label: v.label,
        category: v.category,
        assumption: v.assumption,
        rmsM: null,
        peakM: null,
        survives: true,
        fitStatus: 'untested',
      }
    }
    const perObs = dedupedObs.map(obs => {
      const simSec = Math.max(1, Math.ceil(obs.durationSec))
      if (!canUse('obsFit')) return { rmsM: Infinity, peakM: Infinity, samplesScored: 0 }
      nativeSimsUsed += 1
      const row = RapierFuturesBackend.previewBatch(v.prepared, [{ id: 1, vel: obs.launchVel }], simSec)[0]
      return scoreTrajectoryAgainstObservation(row.path, obs)
    })
    const meanRms = perObs.reduce((s, r) => s + r.rmsM, 0) / perObs.length
    const maxPeak = Math.max(...perObs.map(r => r.peakM))
    return {
      id: v.id,
      label: v.label,
      category: v.category,
      assumption: v.assumption,
      rmsM: round4(meanRms),
      peakM: round4(maxPeak),
      survives: true,
      fitStatus: 'scored',
    }
  })

  let outOfFamily = false
  let minRmsM = null
  if (dedupedObs.length) {
    const noiseFloor = Math.max(0.018, ...dedupedObs.map(o => o.noiseM * 2.5))
    minRmsM = Math.min(...hypothesisFits.map(h => h.rmsM))
    const hardLimit = Math.max(0.08, noiseFloor * 3.5)
    if (minRmsM > hardLimit) {
      outOfFamily = true
      for (const h of hypothesisFits) {
        h.survives = false
        h.fitStatus = 'rejected_mismatch'
      }
    } else {
      const band = Math.max(noiseFloor, minRmsM * 1.45 + 0.012)
      for (const h of hypothesisFits) {
        h.survives = h.rmsM <= band
        h.fitStatus = h.survives ? 'surviving' : 'ruled_out'
      }
    }
  }

  const survivingIds = new Set(hypothesisFits.filter(h => h.survives).map(h => h.id))
  const consistentCount = survivingIds.size
  // Keep fallback evaluation bank strictly separate from hypotheses consistent with the recording!
  const evalVariants = outOfFamily
    ? preparedBank
    : preparedBank.filter(v => survivingIds.has(v.id))
  const fallbackEvaluatedCount = outOfFamily ? preparedBank.length : 0

  // 2. Evaluate each candidate action across all evaluation variants
  const actionEvaluations = (candidateActions || []).map((cand, idx) => {
    const vel = cand.vel || [0, 0, 0]
    const perVariant = evalVariants.map(v => {
      if (!canUse('probeSelect')) {
        return { variantId: v.id, label: v.label, category: v.category, pass: false, loss: 99, failReason: 'Budget reached' }
      }
      nativeSimsUsed += 1
      const row = RapierFuturesBackend.previewBatch(v.prepared, [{ id: cand.id ?? (idx + 1), vel }], seconds)[0]
      const failReason = row.score?.pass
        ? null
        : (row.score?.tests || []).filter(t => !t.pass).map(t => t.detail).join(' · ') || 'Goal unmet'
      return {
        variantId: v.id,
        label: v.label,
        category: v.category,
        pass: Boolean(row.score?.pass),
        loss: round4(row.score?.loss ?? 0),
        failReason,
      }
    })
    const passCount = perVariant.filter(x => x.pass).length
    const totalCount = perVariant.length
    return {
      actionId: cand.id ?? (idx + 1),
      label: cand.label || `Launch #${cand.id ?? (idx + 1)}`,
      role: cand.role || 'candidate',
      vel: [...vel],
      passCount,
      totalCount,
      survivalText: `${passCount} of ${totalCount} tested variants`,
      perVariant,
      failingVariantIds: perVariant.filter(x => !x.pass).map(x => x.variantId),
      passingVariantIds: perVariant.filter(x => x.pass).map(x => x.variantId),
    }
  })

  const rankedActions = [...actionEvaluations].sort((a, b) =>
    b.passCount - a.passCount ||
    Math.hypot(...a.vel) - Math.hypot(...b.vel)
  )
  const recommended = rankedActions[0] || null
  const runnerUp = rankedActions[1] || null

  // 3. Identify decision-flipping uncertainties
  const decisionFlips = []
  if (recommended && evalVariants.length > 1) {
    for (const pv of recommended.perVariant) {
      if (pv.pass) continue
      const betterAlt = rankedActions.find(a => a !== recommended && a.perVariant.some(x => x.variantId === pv.variantId && x.pass))
      decisionFlips.push({
        variantId: pv.variantId,
        label: pv.label,
        category: pv.category,
        recommendedFailReason: pv.failReason,
        alternativeActionId: betterAlt ? betterAlt.actionId : null,
        alternativeLabel: betterAlt ? betterAlt.label : null,
        flipsDecision: Boolean(betterAlt),
        summary: betterAlt
          ? `If "${pv.label}" holds, ${recommended.label} fails (${pv.failReason}) while ${betterAlt.label} succeeds.`
          : `If "${pv.label}" holds, ${recommended.label} fails (${pv.failReason}); none of the tested alternatives pass it either.`,
      })
    }
  }

  // 4. Fast Decision-Gain Active Probe Selection vs fixed halfway & fast-roll probes
  let proposedObservation = null
  let halfwayBaseline = null
  let fastProbeBaseline = null
  let probeNativeSimsUsed = 0

  if (recommended && decisionFlips.length > 0 && evalVariants.length >= 2) {
    const flipSet = new Set(decisionFlips.map(f => f.variantId))
    const passSet = new Set(recommended.passingVariantIds)
    const probeSec = Math.min(1.2, seconds)

    const vRec = recommended.vel
    const halfwayVel = clampToFeasibleLaunch([vRec[0] * 0.5, Math.max(0, vRec[1] * 0.5), vRec[2] * 0.5])
    const spd = Math.max(1.5, Math.hypot(vRec[0], vRec[2]))
    const ang = Math.atan2(vRec[2], vRec[0])

    // Select compact decision-critical frontier: up to 1 representative per failing category + 1 passing anchor (max 4 variants!)
    const passingAnchor = evalVariants.find(v => passSet.has(v.id)) || evalVariants[0]
    const seenCats = new Set()
    const frontier = [passingAnchor]
    for (const v of evalVariants) {
      if (v.id === passingAnchor.id) continue
      if (flipSet.has(v.id) && !seenCats.has(v.category)) {
        seenCats.add(v.category)
        frontier.push(v)
        if (frontier.length >= 4) break
      }
    }
    if (frontier.length < 2) frontier.push(evalVariants.find(v => v.id !== passingAnchor.id))

    const probePool = [
      { id: 'fast_roll', label: 'Low fast roll probe (excites friction, drag & drift)', vel: clampToFeasibleLaunch([Math.cos(ang) * spd * 1.15, 0.1, Math.sin(ang) * spd * 1.15]) },
      { id: 'bounce_drop', label: 'Bounce & drift probe (excites rebound, friction & drift)', vel: clampToFeasibleLaunch([Math.cos(ang) * spd * 0.7, Math.max(2.2, vRec[1] + 1.5), Math.sin(ang) * spd * 0.7]) },
      { id: 'high_arc_drift', label: 'High-arc flight probe (maximizes flight time for drift/drag)', vel: clampToFeasibleLaunch([Math.cos(ang) * spd * 0.75, Math.max(3.2, vRec[1] + 2.4), Math.sin(ang) * spd * 0.75]) },
    ]

    const sepThresholdM = 0.045
    const scoreProbe = probe => {
      const paths = new Map()
      for (const v of frontier) {
        if (!canUse('probeSelect')) return null
        probeNativeSimsUsed += 1
        const r = RapierFuturesBackend.previewBatch(v.prepared, [{ id: 1, vel: probe.vel }], probeSec)[0]
        paths.set(v.id, r.path)
      }
      let sumCross = 0, nCross = 0, minCross = Infinity, maxCross = 0, resolvedPairs = 0
      for (let i = 0; i < frontier.length; i++) {
        for (let j = i + 1; j < frontier.length; j++) {
          const a = frontier[i], b = frontier[j]
          const d = deviation(paths.get(a.id), paths.get(b.id))
          sumCross += d
          nCross += 1
          if (d >= sepThresholdM) resolvedPairs += 1
          if (d < minCross) minCross = d
          if (d > maxCross) maxCross = d
        }
      }
      const meanSepM = nCross > 0 ? sumCross / nCross : 0
      const resolvedFrac = nCross > 0 ? resolvedPairs / nCross : 0
      const decisionGainScore = resolvedFrac * 2.0 + Math.min(0.6, minCross) + 0.15 * Math.min(1.5, meanSepM)
      return {
        ...probe,
        probeSec,
        frontierIds: frontier.map(v => v.id),
        resolvedFraction: round4(resolvedFrac),
        decisionGainScore: round4(decisionGainScore),
        meanDecisionSepM: round4(meanSepM),
        minDecisionSepM: Number.isFinite(minCross) ? round4(minCross) : 0,
        maxDecisionSepM: round4(maxCross),
        predictedPaths: Object.fromEntries([...paths.entries()].map(([k, p]) => [k, Array.from(p.slice(0, 63), round3)])),
      }
    }

    const scoredProbes = probePool.map(scoreProbe).filter(Boolean)
    halfwayBaseline = scoreProbe({ id: 'halfway', label: 'Fixed halfway probe (50% speed)', vel: halfwayVel })
    fastProbeBaseline = scoredProbes.find(p => p.id === 'fast_roll') || null
    const allScored = [...scoredProbes, ...(halfwayBaseline ? [halfwayBaseline] : [])]
    if (allScored.length) {
      const best = allScored.sort((a, b) =>
        b.decisionGainScore - a.decisionGainScore || b.meanDecisionSepM - a.meanDecisionSepM
      )[0]
      const halfSep = halfwayBaseline?.meanDecisionSepM ?? 0
      proposedObservation = {
        ...best,
        gainOverHalfwayM: round4(best.meanDecisionSepM - halfSep),
        explanation: `Recommended test "${best.label}" resolves ${Math.round(best.resolvedFraction * 100)}% of decision-critical pairs (${(best.meanDecisionSepM * 100).toFixed(1)} cm avg separation vs ${(halfSep * 100).toFixed(1)} cm for fixed halfway).`,
      }
    }
  }

  return {
    epistemicLabel: dedupedObs.length ? EPISTEMIC_LABELS.INFERRED : EPISTEMIC_LABELS.SIMULATED,
    observationCount: dedupedObs.length,
    observationDigests: dedupedObs.map(o => o.digest),
    outOfFamily,
    outOfFamilyMessage: outOfFamily
      ? `0 of ${hypothesisFits.length} fit — None of the ${hypothesisFits.length} tested physical explanations fit the recording (closest RMS error ${(minRmsM * 100).toFixed(1)} cm). Fallback bank is shown separately; run Continuous Physics Discovery or inspect assumptions.`
      : null,
    // Strictly consistent survivor count (0 when outOfFamily === true; never conflated with fallback bank!)
    survivingCount: consistentCount,
    consistentCount,
    fallbackEvaluatedCount,
    totalVariantCount: hypothesisFits.length,
    fitSummaryText: `${consistentCount} of ${hypothesisFits.length} fit`,
    ambiguous: !outOfFamily && consistentCount > 1,
    hypotheses: hypothesisFits,
    rankedActions,
    recommended,
    runnerUp,
    decisionFlips,
    proposedObservation,
    halfwayBaseline,
    fastProbeBaseline,
    nativeSimsUsed: nativeSimsUsed + probeNativeSimsUsed,
    fitAndEvalSims: nativeSimsUsed,
    probeSelectionSims: probeNativeSimsUsed,
  }
}

// Multi-world robust search directly across ALL surviving hypotheses.
// Never declares the first survivor as truth: every candidate action is evaluated on every surviving variant,
// returning the best robust action, tradeoffs, and the worst-case counterexample when no universal solution exists.
// Supports both candidate budget and hard native-simulation / wall-clock caps, plus async yielding for UI responsiveness.
export async function searchAcrossSurvivingWorlds({
  baseWorld,
  survivingVariants,
  actorIndex,
  goalText,
  seconds = 4,
  assets = new Map(),
  budget = 96,
  maxNativeSims = Infinity,
  maxWallMs = Infinity,
  simBudget = null,
  seedCandidates = [],
  yieldEvery = 8,
  isCancelled = null,
}) {
  const localBudget = simBudget || new SimulationBudget({ maxSims: maxNativeSims, maxWallMs })
  const startSims = localBudget.simsUsed
  const startElapsed = localBudget.elapsedMs()
  if (!survivingVariants?.length) {
    return {
      best: null,
      tradeoffs: [],
      candidatesEvaluated: 0,
      nativeSimsUsed: 0,
      elapsedMs: 0,
      cancelled: false,
      timedOut: localBudget.timedOut,
      outOfFamily: true,
    }
  }
  if (!localBudget.canRun(survivingVariants.length)) {
    return {
      best: null,
      tradeoffs: [],
      candidatesEvaluated: 0,
      nativeSimsUsed: 0,
      elapsedMs: Number((localBudget.elapsedMs() - startElapsed).toFixed(1)),
      cancelled: false,
      timedOut: localBudget.timedOut,
      budgetExhausted: localBudget.exhausted,
      survivingVariantIds: survivingVariants.map(v => v.id),
    }
  }

  const preparedVariants = survivingVariants.map(v => ({
    ...v,
    prepared: RapierFuturesBackend.prepareWorld(v.world, actorIndex, goalText, assets),
  }))
  const refPrep = preparedVariants[0].prepared
  if (!refPrep.compiled?.goal) throw Error(refPrep.goalError || 'Goal failed to compile for multi-world search.')

  const K = preparedVariants.length
  const maxCandsBySim = Number.isFinite(localBudget.remainingSims()) ? Math.max(0, Math.floor(localBudget.remainingSims() / K)) : budget
  const candLimit = Math.min(budget, maxCandsBySim)

  // Build proposal pool round-robin from the planner on EVERY surviving variant (plus any seed candidates)
  // so that actions tuned to crosswind, drag, friction, or bounce hypotheses are genuinely represented!
  const proposalQueues = preparedVariants.map(v => {
    const goal = v.prepared.compiled.goal
    const limits = automaticLimits(v.world, goal, seconds)
    const count = Math.max(64, Math.ceil(candLimit * 2.5))
    const acts = planner(v.world, goal, { count, ...limits, seconds })(0, []).slice(1)
    return acts.map(a => a.vel)
  })

  const pool = []
  const pushUnique = (vel, minDist = 0.08) => {
    if (!Array.isArray(vel) || vel.length !== 3 || !vel.every(Number.isFinite)) return false
    const clamped = clampToFeasibleLaunch(vel)
    if (minDist > 0 && pool.some(u => Math.hypot(u[0] - clamped[0], u[1] - clamped[1], u[2] - clamped[2]) < minDist)) return false
    pool.push(clamped)
    return true
  }
  for (const sc of seedCandidates) {
    const v = sc.vel || sc
    pushUnique(v, 0.05)
    // Include structured directional offsets around seed candidates so lateral drift, headwind, and rebound shifts are covered
    for (const off of [
      [0, 0, -1.2], [0, 0, 1.2], [0, 0, -2.0], [0, 0, 2.0],
      [0.9, 0.4, 0], [1.6, 0.6, 0], [-0.7, 0.7, 0],
      [0.5, 0.3, -1.2], [0.5, 0.3, 1.2], [0, 1.1, 0],
    ]) {
      pushUnique([v[0] + off[0], v[1] + off[1], v[2] + off[2]], 0.1)
    }
  }

  // Round-robin interleave across all surviving variants
  let cursor = 0
  const stage1Target = Math.max(1, Math.floor(candLimit * 0.65))
  while (pool.length < stage1Target) {
    let added = false
    for (const q of proposalQueues) {
      if (cursor < q.length) {
        if (pushUnique(q[cursor], 0.14)) added = true
        if (pool.length >= stage1Target) break
      }
    }
    cursor += 1
    if (!added && cursor > 512) break
  }
  // Fill any remainder with tighter spacing
  cursor = 0
  while (pool.length < stage1Target) {
    let added = false
    for (const q of proposalQueues) {
      if (cursor < q.length) {
        if (pushUnique(q[cursor], 0.02)) added = true
        if (pool.length >= stage1Target) break
      }
    }
    cursor += 1
    if (!added && cursor > 512) break
  }

  let cancelled = false
  const evaluated = []

  const evalReserve = localBudget.safetyReserveMs(K)
  const evalCandidate = (rawVel, idx) => {
    if (!localBudget.canRun(K, evalReserve)) return null
    const vel = clampToFeasibleLaunch(rawVel)
    const perVariant = []
    const variantOutcomes = []
    let passCount = 0
    let maxLoss = 0
    let sumLoss = 0
    let worstCounterexample = null
    for (const v of preparedVariants) {
      localBudget.record('replan', 1)
      const row = RapierFuturesBackend.previewBatch(v.prepared, [{ id: idx + 1, vel }], seconds)[0]
      variantOutcomes.push({ world: v.world, goal: v.prepared.compiled.goal, row })
      const pass = Boolean(row.score?.pass)
      const loss = Number.isFinite(row.score?.loss) ? row.score.loss : 99
      const failReason = pass
        ? null
        : (row.score?.tests || []).filter(t => !t.pass).map(t => t.detail).join(' · ') || 'Goal unmet'
      if (pass) passCount += 1
      if (loss > maxLoss) maxLoss = loss
      sumLoss += loss
      const item = {
        variantId: v.id,
        label: v.label,
        pass,
        loss: round4(loss),
        failReason,
      }
      perVariant.push(item)
      if (!pass && (!worstCounterexample || loss > worstCounterexample.loss)) {
        worstCounterexample = item
      }
    }
    return {
      vel: [...vel],
      passCount,
      totalCount: K,
      survivesAll: passCount === K,
      maxLoss: round4(maxLoss),
      meanLoss: round4(sumLoss / K),
      speed: round3(Math.hypot(vel[0], vel[1], vel[2])),
      perVariant,
      variantOutcomes,
      worstCounterexample,
    }
  }

  const rankComparator = (a, b) =>
    b.passCount - a.passCount ||
    a.maxLoss - b.maxLoss ||
    a.meanLoss - b.meanLoss ||
    a.speed - b.speed

  // Stage 0: Best-First physics-guided residual shooting directly from closed-form ballistic seeds + seedCandidates!
  // Always expands the lowest-loss candidate on the frontier using signed 3D miss-vector feedback
  // (dv ≈ alpha * err / t_closest), reaching depth 6+ rapidly to solve narrow cavities & strong forces!
  const ballisticSeeds = []
  for (const v of preparedVariants.slice(0, 3)) {
    for (const bv of ballisticFieldProposals(v.world, actorIndex, v.prepared.compiled.goal)) {
      if (!ballisticSeeds.some(u => Math.hypot(u[0] - bv[0], u[1] - bv[1], u[2] - bv[2]) < 0.15)) {
        ballisticSeeds.push(bv)
      }
    }
  }
  const seedStarts = [
    ...ballisticSeeds.slice(0, 8),
    ...(seedCandidates.length ? seedCandidates.slice(0, 2).map(sc => sc.vel || sc) : pool.slice(0, 2)),
  ]
  const residualQueue = seedStarts.map((v, idx) => ({ vel: v, priority: idx * 0.05 }))
  let residualSteps = 0
  const maxResidualSteps = Math.min(28, Math.max(10, Math.floor(candLimit * 0.45)))
  while (residualQueue.length && residualSteps < maxResidualSteps) {
    if (isCancelled?.()) { cancelled = true; break }
    if (evaluated.length >= candLimit || !localBudget.canRun(K, evalReserve)) break
    residualQueue.sort((a, b) => a.priority - b.priority)
    const candVel = clampToFeasibleLaunch(residualQueue.shift().vel)
    if (evaluated.some(e => Math.hypot(e.vel[0] - candVel[0], e.vel[1] - candVel[1], e.vel[2] - candVel[2]) < 0.03)) continue
    const ev = evalCandidate(candVel, evaluated.length)
    if (!ev) break
    evaluated.push(ev)
    residualSteps += 1
    if (ev.survivesAll) {
      break
    }
    const steered = residualSteerProposals(ev.vel, ev.variantOutcomes)
    for (let si = 0; si < steered.length; si++) {
      const sv = clampToFeasibleLaunch(steered[si])
      if (!evaluated.some(e => Math.hypot(e.vel[0] - sv[0], e.vel[1] - sv[1], e.vel[2] - sv[2]) < 0.03)) {
        residualQueue.push({ vel: sv, priority: ev.meanLoss + si * 0.08 })
      }
    }
    if (yieldEvery > 0 && evaluated.length % yieldEvery === 0) {
      await new Promise(r => setTimeout(r, 0))
    }
  }

  // Stage 1: Evaluate diverse round-robin candidates across all surviving worlds (stop immediately on multi-world universal pass!)
  const alreadyUniversal = evaluated.some(e => e.survivesAll)
  const stage1Limit = alreadyUniversal ? (K === 1 ? Math.min(pool.length, 6) : 0) : pool.length
  for (let i = 0; i < stage1Limit; i++) {
    if (isCancelled?.()) { cancelled = true; break }
    if (evaluated.length >= candLimit || !localBudget.canRun(K, evalReserve)) break
    if (evaluated.some(e => Math.hypot(e.vel[0] - pool[i][0], e.vel[1] - pool[i][1], e.vel[2] - pool[i][2]) < 0.04)) continue
    const ev = evalCandidate(pool[i], evaluated.length)
    if (!ev) break
    evaluated.push(ev)
    if (!alreadyUniversal && ev.survivesAll) break
    if (!ev.survivesAll && ev.meanLoss < 0.65 && evaluated.length + 2 <= candLimit && localBudget.canRun(2 * K, localBudget.safetyReserveMs(2 * K))) {
      const steered = residualSteerProposals(ev.vel, ev.variantOutcomes).slice(0, 2)
      for (const sv of steered) {
        if (!localBudget.canRun(K, evalReserve)) break
        if (evaluated.some(e => Math.hypot(e.vel[0] - sv[0], e.vel[1] - sv[1], e.vel[2] - sv[2]) < 0.03)) continue
        const sev = evalCandidate(sv, evaluated.length)
        if (!sev) break
        evaluated.push(sev)
        if (sev.survivesAll) break
      }
      if (evaluated.some(e => e.survivesAll)) break
    }
    if (yieldEvery > 0 && (i + 1) % yieldEvery === 0) {
      await new Promise(r => setTimeout(r, 0))
    }
  }

  // Stage 2: Local multi-world refinement around the top candidates (strictly bounded by localBudget!)
  const refineSteps = [
    [0.45, 0, 0], [-0.45, 0, 0],
    [0, 0.45, 0], [0, -0.45, 0],
    [0, 0, 0.55], [0, 0, -0.55],
    [0.22, 0.22, 0.3], [-0.22, 0.22, -0.3],
    [0.22, -0.15, -0.3], [-0.22, 0.15, 0.3],
    [0.14, 0, 0.18], [-0.14, 0, -0.18],
    [0, 0.18, 0.2], [0, 0.18, -0.2],
  ]

  let refineRound = 0
  while (!cancelled && !evaluated.some(e => e.survivesAll) && evaluated.length < candLimit && localBudget.canRun(K, evalReserve) && refineRound < 3) {
    evaluated.sort(rankComparator)
    const anchors = evaluated.slice(0, Math.min(4, evaluated.length))
    const scale = refineRound === 0 ? 1.0 : refineRound === 1 ? 0.5 : 0.25
    let progressed = false
    for (const anchor of anchors) {
      for (const d of refineSteps) {
        if (isCancelled?.()) { cancelled = true; break }
        if (evaluated.length >= candLimit || !localBudget.canRun(K, evalReserve)) break
        const candVel = clampToFeasibleLaunch([
          anchor.vel[0] + d[0] * scale,
          anchor.vel[1] + d[1] * scale,
          anchor.vel[2] + d[2] * scale,
        ])
        if (evaluated.some(e => Math.hypot(e.vel[0] - candVel[0], e.vel[1] - candVel[1], e.vel[2] - candVel[2]) < 0.04)) continue
        const ev = evalCandidate(candVel, evaluated.length)
        if (!ev) break
        evaluated.push(ev)
        progressed = true
        if (yieldEvery > 0 && evaluated.length % yieldEvery === 0) {
          await new Promise(r => setTimeout(r, 0))
        }
      }
      if (cancelled || evaluated.length >= candLimit || !localBudget.canRun(K, evalReserve)) break
    }
    if (!progressed) break
    refineRound += 1
  }

  const stripEval = e => e ? ({
    vel: e.vel,
    passCount: e.passCount,
    totalCount: e.totalCount,
    survivesAll: e.survivesAll,
    maxLoss: e.maxLoss,
    meanLoss: e.meanLoss,
    speed: e.speed,
    perVariant: e.perVariant,
    worstCounterexample: e.worstCounterexample,
  }) : null

  evaluated.sort(rankComparator)
  const best = stripEval(evaluated[0] || null)
  const tradeoffs = []
  for (const e of evaluated) {
    if (tradeoffs.length >= 3) break
    if (tradeoffs.some(t => Math.hypot(t.vel[0] - e.vel[0], t.vel[1] - e.vel[1], t.vel[2] - e.vel[2]) < 0.35)) continue
    tradeoffs.push(stripEval(e))
  }

  return {
    best,
    tradeoffs,
    candidatesEvaluated: evaluated.length,
    nativeSimsUsed: localBudget.simsUsed - startSims,
    elapsedMs: Number((localBudget.elapsedMs() - startElapsed).toFixed(1)),
    cancelled,
    timedOut: localBudget.timedOut,
    budgetExhausted: localBudget.exhausted,
    budgetSnapshot: localBudget.snapshot(),
    survivingVariantIds: preparedVariants.map(v => v.id),
  }
}

// Create an immutable timestamped pre-evidence prediction record (frozen BEFORE Clip 2 arrives!).
export function freezePredictionsBeforeEvidence(evaluation, meta = {}) {
  return Object.freeze({
    frozenAt: new Date().toISOString(),
    epistemicLabel: EPISTEMIC_LABELS.SIMULATED,
    purpose: 'pre_evidence_frozen_prediction',
    branchId: meta.branchId || null,
    worldFingerprint: meta.worldFingerprint || null,
    goalText: meta.goalText || '',
    recommendedActionId: evaluation.recommended?.actionId ?? null,
    recommendedVel: evaluation.recommended?.vel ? [...evaluation.recommended.vel] : null,
    recommendedSurvival: evaluation.recommended?.survivalText ?? null,
    proposedProbe: evaluation.proposedObservation
      ? {
          id: evaluation.proposedObservation.id,
          label: evaluation.proposedObservation.label,
          vel: [...evaluation.proposedObservation.vel],
          probeSec: evaluation.proposedObservation.probeSec,
          meanDecisionSepM: evaluation.proposedObservation.meanDecisionSepM,
          predictedPaths: evaluation.proposedObservation.predictedPaths,
        }
      : null,
    survivingHypothesisIds: evaluation.hypotheses.filter(h => h.survives).map(h => h.id),
  })
}
