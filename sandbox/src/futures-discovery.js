// Continuous Physics Discovery & Local Sensitivity Ensemble Engine for Afterimage Futures.
//
// Strictly honors:
//   - Shared SimulationBudget (0 ms -> 0 rollouts, maxSims=1 -> <=1, maxSims=44 -> <=44, zero extra grace)
//   - Honest 4-state sensitivity statuses: 'unknown' | 'locally_sensitive' | 'locally_insensitive' | 'inconclusive'
//     (never calls an untested parameter "identified", never conflates local sensitivity with global uniqueness)
//   - Strict raw video clock validation BEFORE any relative shift or sample filtering
//   - Safe whitelisted inferred-delta transfer (`applyInferredDeltaToWorld`) onto any compatible revision
//     without ever overwriting the target revision's geometry or unrelated edits!

import { RapierFuturesBackend } from './futures-backend.js'
import { scoreTrajectoryAgainstObservation, validateObservationRecording } from './futures-evidence.js'
import { EPISTEMIC_LABELS } from './futures-store.js'
import { SimulationBudget } from './futures-budget.js'
import { emptySystems } from './systems.js'

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
const round3 = x => Number(x.toFixed(3))
const round4 = x => Number(x.toFixed(4))

export const DEFAULT_CONTINUOUS_PARAMS = Object.freeze({
  ax: 0,
  ay: 0,
  az: 0,
  dragAdd: 0,
  bounceScale: 1,
  frictionScale: 1,
})

// Apply a whitelisted continuous physical parameter delta onto a cloned world cleanly.
// Preserves ALL object positions, rotations, sizes, and unrelated edits on `baseWorld`.
export function applyContinuousPhysics(baseWorld, actorIndex, params, { fieldId = 'discovered-accel-field' } = {}) {
  const w = structuredClone(baseWorld)
  const p = { ...DEFAULT_CONTINUOUS_PARAMS, ...params }
  const actor = w.items[actorIndex]
  const actorPos = actor?.pos || [0, 0.5, 0]

  if (Math.abs(p.bounceScale - 1) > 1e-3) {
    for (const o of w.items) {
      o.bounce = clamp((o.bounce ?? 0.4) * p.bounceScale, 0.02, 0.96)
    }
  }
  if (Math.abs(p.frictionScale - 1) > 1e-3) {
    for (const o of w.items) {
      o.friction = clamp((o.friction ?? 0.5) * p.frictionScale, 0.02, 1.8)
    }
  }
  if (actor && p.dragAdd > 1e-3) {
    // Note: in physics.js, item.drag controls angular/linear damping; keep explicit translational drag separate when modeled.
    actor.drag = clamp((actor.drag ?? 0.08) + p.dragAdd, 0.02, 3.5)
  }
  w.systems ??= emptySystems()
  w.systems.fields = (w.systems.fields || []).filter(f => f.id !== fieldId)
  if (Math.hypot(p.ax, p.ay, p.az) > 0.02) {
    w.systems.fields.push({
      id: fieldId,
      type: 'acceleration',
      enabled: true,
      center: [actorPos[0], actorPos[1], actorPos[2]],
      size: [50, 50, 50],
      acceleration: [round3(p.ax), round3(p.ay), round3(p.az)],
    })
  }
  return w
}

// Explicitly transfer ONLY the whitelisted inferred physical delta (and optional localized zones)
// onto a DIFFERENT target world revision (preserving every geometry edit on `targetWorld`!).
export function applyInferredDeltaToWorld(targetWorld, actorIndex, deltaSpec) {
  if (!deltaSpec) return structuredClone(targetWorld)
  let next = applyContinuousPhysics(targetWorld, actorIndex, deltaSpec.params || deltaSpec)
  if (Array.isArray(deltaSpec.localFields) && deltaSpec.localFields.length) {
    next.systems ??= emptySystems()
    next.systems.fields = (next.systems.fields || []).filter(f => !String(f.id || '').startsWith('discovered-local-'))
    for (const lf of deltaSpec.localFields) {
      next.systems.fields.push(structuredClone(lf))
    }
  }
  return next
}

export function describeContinuousParams(p) {
  const parts = []
  if (Math.hypot(p.ax || 0, p.ay || 0, p.az || 0) > 0.12) {
    parts.push(`accel [${round3(p.ax)}, ${round3(p.ay)}, ${round3(p.az)}] m/s²`)
  }
  if ((p.dragAdd || 0) > 0.06) parts.push(`+damping ${round3(p.dragAdd)}`)
  if (Math.abs((p.bounceScale ?? 1) - 1) > 0.08) parts.push(`bounce ${round3(p.bounceScale)}×`)
  if (Math.abs((p.frictionScale ?? 1) - 1) > 0.1) parts.push(`friction ${round3(p.frictionScale)}×`)
  return parts.length ? parts.join(' · ') : 'Near nominal physics'
}

function samplePath30Hz(path, timeSec) {
  const nPts = Math.floor(path.length / 3)
  if (!nPts) return [0, 0, 0]
  const f = clamp(timeSec * 30, 0, nPts - 1)
  const i0 = Math.floor(f), i1 = Math.min(nPts - 1, i0 + 1), a = f - i0
  return [
    path[i0 * 3] + a * (path[i1 * 3] - path[i0 * 3]),
    path[i0 * 3 + 1] + a * (path[i1 * 3 + 1] - path[i0 * 3 + 1]),
    path[i0 * 3 + 2] + a * (path[i1 * 3 + 2] - path[i0 * 3 + 2]),
  ]
}

// Huber-weighted IRLS closed-form residual estimator over smooth flight segment:
//   - When maxDv === 0: fits delta_p(t) ≈ 0.5 * delta_a * t^2 with Huber outlier rejection (immune to tracker glitches!)
//   - When maxDv > 0:   jointly solves 2x2 normal equations per axis for delta_p(t) ≈ delta_v0 * t + 0.5 * delta_a * t^2
//                       cleanly separating initial launch-velocity error from true physical acceleration!
function estimateJointVelAccelStep(simPath, obs, maxT = 0.75, maxDv = 0) {
  const pts = []
  for (let i = 0; i < obs.timestampsSec.length; i++) {
    const t = obs.timestampsSec[i]
    const p = obs.positions[i]
    if (!p || t < 0.05 || t > maxT) continue
    const sim = samplePath30Hz(simPath, t)
    pts.push({ t, h: 0.5 * t * t, rx: p[0] - sim[0], ry: p[1] - sim[1], rz: p[2] - sim[2] })
  }
  if (pts.length < 3) return { ax: 0, ay: 0, az: 0, dv: [0, 0, 0] }

  const delta = Math.max(0.08, (obs.noiseM || 0.012) * 4.5)
  const weights = new Array(pts.length).fill(1)
  let a = [0, 0, 0]
  let dv = [0, 0, 0]

  const solveJoint = maxDv > 1e-4 && pts.length >= 5
  for (let iter = 0; iter < 3; iter++) {
    if (solveJoint) {
      let s11 = 0, s12 = 0, s22 = 0
      const b1 = [0, 0, 0], b2 = [0, 0, 0]
      for (let i = 0; i < pts.length; i++) {
        const { t, h, rx, ry, rz } = pts[i]
        const w = weights[i]
        s11 += w * t * t
        s12 += w * t * h
        s22 += w * h * h
        b1[0] += w * t * rx; b1[1] += w * t * ry; b1[2] += w * t * rz
        b2[0] += w * h * rx; b2[1] += w * h * ry; b2[2] += w * h * rz
      }
      // Small ridge regularization on dv0 proportional to 1/maxDv^2 prevents ill-conditioning on very short clips
      const reg = 0.015 / Math.max(0.04, maxDv * maxDv)
      const s11r = s11 + reg
      const det = s11r * s22 - s12 * s12
      if (det > 1e-7) {
        for (let axis = 0; axis < 3; axis++) {
          const dvRaw = (s22 * b1[axis] - s12 * b2[axis]) / det
          const aRaw = (s11r * b2[axis] - s12 * b1[axis]) / det
          dv[axis] = clamp(dvRaw, -maxDv, maxDv)
          a[axis] = clamp(aRaw, -12, 12)
        }
      }
    } else {
      let den = 0
      const num = [0, 0, 0]
      for (let i = 0; i < pts.length; i++) {
        const { h, rx, ry, rz } = pts[i]
        const w = weights[i] * h
        num[0] += w * rx; num[1] += w * ry; num[2] += w * rz
        den += w * h
      }
      if (den > 1e-6) {
        a = [clamp(num[0] / den, -12, 12), clamp(num[1] / den, -12, 12), clamp(num[2] / den, -12, 12)]
      }
    }
    for (let i = 0; i < pts.length; i++) {
      const { t, h, rx, ry, rz } = pts[i]
      const ex = rx - (dv[0] * t + a[0] * h)
      const ey = ry - (dv[1] * t + a[1] * h)
      const ez = rz - (dv[2] * t + a[2] * h)
      const r = Math.hypot(ex, ey, ez)
      weights[i] = r <= delta ? 1 : delta / r
    }
  }

  return {
    ax: round3(a[0]),
    ay: round3(a[1]),
    az: round3(a[2]),
    dv: dv.map(round3),
  }
}

// Discover continuous physical parameters from one or more validated observations directly in Rapier,
// strictly respecting a shared SimulationBudget (zero extra grace, zero hidden rollouts at 0 ms),
// and labeling every parameter axis honestly as:
//   'unknown' | 'locally_sensitive' | 'locally_insensitive' | 'inconclusive'.
export function discoverContinuousPhysics({
  world,
  actorIndex,
  observations,
  assets = new Map(),
  maxSims = 56,
  maxWallMs = 500,
  budget = null,
  nowFn = () => performance.now(),
  reserveSensitivitySims = 12,
}) {
  const localBudget = budget || new SimulationBudget({ maxSims, maxWallMs, nowFn })
  const startSims = localBudget.simsUsed
  const startElapsed = localBudget.elapsedMs()

  if (!observations?.length) {
    throw Error('discoverContinuousPhysics requires at least one validated observation.')
  }
  const obsList = observations.map(o => (o.digest ? o : validateObservationRecording(o)))
  const simSecs = obsList.map(o => Math.max(1, Math.ceil(o.durationSec)))
  const noiseFloor = Math.max(0.016, ...obsList.map(o => (o.noiseM || 0.012) * 2.2))
  const keys = ['ax', 'ay', 'az', 'dragAdd', 'bounceScale', 'frictionScale']
  const probeDeltas = { ax: 0.45, ay: 0.45, az: 0.45, dragAdd: 0.35, bounceScale: 0.45, frictionScale: 0.5 }
  const costPerEval = obsList.length

  // Strict immediate exit if budget cannot afford even a single evaluation (e.g. maxWallMs = 0 or maxSims = 0)!
  const makeUnknownIdent = params => Object.fromEntries(keys.map(k => [k, {
    value: params[k],
    status: 'unknown',
    probeDelta: probeDeltas[k],
    acceptBandM: round4(noiseFloor),
    rmsAtPlus: null,
    rmsAtMinus: null,
  }]))

  if (!localBudget.canRun(costPerEval)) {
    const fallbackW = structuredClone(world)
    return {
      discovered: false,
      timedOut: localBudget.timedOut,
      budgetExhausted: localBudget.exhausted,
      epistemicLabel: EPISTEMIC_LABELS.SIMULATED,
      bestFit: {
        params: { ...DEFAULT_CONTINUOUS_PARAMS },
        rmsM: null,
        peakM: null,
        summary: 'Not evaluated (budget or deadline reached)',
        world: fallbackW,
      },
      acceptBandM: round4(noiseFloor),
      identifiability: makeUnknownIdent(DEFAULT_CONTINUOUS_PARAMS),
      sensitiveAxes: [],
      insensitiveAxes: [],
      inconclusiveAxes: [],
      unknownAxes: [...keys],
      // Backward-compatible aliases (strictly never include 'unknown'!)
      identifiedAxes: [],
      ambiguousAxes: [],
      ensembleVariants: [],
      nativeSimsUsed: 0,
      elapsedMs: Number((localBudget.elapsedMs() - startElapsed).toFixed(1)),
      budgetSnapshot: localBudget.snapshot(),
    }
  }

  const evalReserve = localBudget.safetyReserveMs(costPerEval)
  const maxDvPerObs = obsList.map(o => o.launchUncertaintyMps > 0 ? Math.min(1.2, o.launchUncertaintyMps * 2.6) : 0)
  let currentDv = obsList.map(() => [0, 0, 0])

  function evalParams(rawParams, phase = 'discovery', dvOverride = null) {
    if (!localBudget.canRun(costPerEval, evalReserve)) return null
    const dvList = dvOverride || currentDv
    const p = {
      ax: clamp(round3(rawParams.ax ?? 0), -12, 12),
      ay: clamp(round3(rawParams.ay ?? 0), -12, 12),
      az: clamp(round3(rawParams.az ?? 0), -12, 12),
      dragAdd: clamp(round3(rawParams.dragAdd ?? 0), 0, 2.8),
      bounceScale: clamp(round3(rawParams.bounceScale ?? 1), 0.1, 2.4),
      frictionScale: clamp(round3(rawParams.frictionScale ?? 1), 0.05, 2.4),
    }
    const modW = applyContinuousPhysics(world, actorIndex, p)
    const prep = RapierFuturesBackend.prepareWorld(modW, actorIndex, '', assets)
    let sumRms = 0
    let sumHuber = 0
    let maxPeak = 0
    let firstPath = null
    for (let i = 0; i < obsList.length; i++) {
      localBudget.record(phase, 1)
      const dv = dvList[i] || [0, 0, 0]
      const vSim = [obsList[i].launchVel[0] + dv[0], obsList[i].launchVel[1] + dv[1], obsList[i].launchVel[2] + dv[2]]
      const row = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel: vSim }], simSecs[i])[0]
      if (i === 0) firstPath = row.path
      const sc = scoreTrajectoryAgainstObservation(row.path, obsList[i])
      sumRms += sc.rmsM
      sumHuber += sc.huberM
      if (sc.peakM > maxPeak) maxPeak = sc.peakM
    }
    return {
      params: p,
      rmsM: round4(sumHuber / obsList.length), // Huber-robust objective resists 1-3 spurious tracker glitches!
      rawRmsM: round4(sumRms / obsList.length),
      peakM: round4(maxPeak),
      dvPerObs: dvList.map(v => [...v]),
      world: modW,
      firstPath,
    }
  }

  // Reserve a small slice for local sensitivity probing ONLY if total remaining budget is large enough (>= 20 sims)
  const sensReserve = localBudget.remainingSims() >= 20 ? Math.min(reserveSensitivitySims, Math.floor(localBudget.remainingSims() * 0.3)) : 0
  const canFitMore = () => localBudget.remainingSims() >= sensReserve + costPerEval && localBudget.canRun(costPerEval, evalReserve)

  // 1. Evaluate nominal & run up to 4 fast closed-form Huber-weighted residual updates on [ax, ay, az] (+ bounded dv0 if launch uncertain!)
  //    Starting at maxT = 0.35 s catches pure pre-bounce free-flight on tabletops before any collision!
  let best = evalParams(DEFAULT_CONTINUOUS_PARAMS, 'discovery')
  const windows = maxDvPerObs[0] > 0 ? [0.65, 1.0, 1.4, 1.6] : [0.35, 0.55, 1.0, 1.4]
  for (const maxT of windows) {
    if (!best || best.rmsM <= noiseFloor * 0.4 || !canFitMore()) break
    const step = estimateJointVelAccelStep(best.firstPath, obsList[0], maxT, maxDvPerObs[0])
    if (Math.hypot(step.ax, step.ay, step.az) < 0.02 && Math.hypot(...step.dv) < 0.015) continue
    const nextDv = currentDv.map((v, idx) => idx === 0 && maxDvPerObs[0] > 0
      ? [
          clamp(round3(v[0] + step.dv[0]), -maxDvPerObs[0], maxDvPerObs[0]),
          clamp(round3(v[1] + step.dv[1]), -maxDvPerObs[0], maxDvPerObs[0]),
          clamp(round3(v[2] + step.dv[2]), -maxDvPerObs[0], maxDvPerObs[0]),
        ]
      : [...v]
    )
    const cand = evalParams({
      ...best.params,
      ax: best.params.ax + step.ax,
      ay: best.params.ay + step.ay,
      az: best.params.az + step.az,
    }, 'discovery', nextDv)
    if (cand && cand.rmsM < best.rmsM) {
      best = cand
      currentDv = cand.dvPerObs
    }
  }

  // Only try material/damping quick starts if accel seed alone did NOT already achieve a clean fit
  if (best && best.rmsM > Math.max(noiseFloor * 1.4, 0.03) && canFitMore()) {
    const quickStarts = [
      { ...best.params, dragAdd: 0.35 },
      { ...best.params, bounceScale: 0.45 },
      { ...best.params, bounceScale: 1.65 },
      { ...best.params, frictionScale: 0.35 },
    ]
    for (const qs of quickStarts) {
      if (!canFitMore()) break
      const cand = evalParams(qs, 'discovery')
      if (cand && cand.rmsM < best.rmsM - 0.005) best = cand
    }
  }

  // 2. Coordinate-pattern refinement (strictly gated by canFitMore())
  const schedules = [
    { ax: 0.9, ay: 0.9, az: 0.9, dragAdd: 0.35, bounceScale: 0.35, frictionScale: 0.4 },
    { ax: 0.28, ay: 0.28, az: 0.28, dragAdd: 0.14, bounceScale: 0.15, frictionScale: 0.18 },
    { ax: 0.08, ay: 0.08, az: 0.08, dragAdd: 0.05, bounceScale: 0.06, frictionScale: 0.07 },
  ]
  for (const steps of schedules) {
    if (!best || best.rmsM <= noiseFloor * 0.45 || !canFitMore()) break
    for (const k of keys) {
      if (!canFitMore()) break
      const curVal = best.params[k]
      const step = steps[k]
      const plus = evalParams({ ...best.params, [k]: curVal + step }, 'discovery')
      if (plus && plus.rmsM < best.rmsM - 0.001) {
        best = plus
        if (canFitMore()) {
          const extra = evalParams({ ...best.params, [k]: best.params[k] + step * 0.8 }, 'discovery')
          if (extra && extra.rmsM < best.rmsM - 0.001) best = extra
        }
        continue
      }
      if (!canFitMore()) break
      const minus = evalParams({ ...best.params, [k]: curVal - step }, 'discovery')
      if (minus && minus.rmsM < best.rmsM - 0.001) {
        best = minus
        if (canFitMore()) {
          const extra = evalParams({ ...best.params, [k]: best.params[k] - step * 0.8 }, 'discovery')
          if (extra && extra.rmsM < best.rmsM - 0.001) best = extra
        }
      }
    }
  }

  // 3. Honest per-parameter local sensitivity probing (strictly within remaining budget — ZERO extra grace!)
  const acceptBand = Math.max(noiseFloor, best.rmsM * 1.45 + 0.012)
  const hardLimit = Math.max(0.085, noiseFloor * 3.8)
  const discovered = best.rmsM <= hardLimit

  const identifiability = {}
  const ensembleVariants = [
    {
      id: 'discovered_best',
      label: `Discovered fit (${describeContinuousParams(best.params)})`,
      category: 'discovered_continuous',
      assumption: `Continuous fit to recording (RMS ${(best.rmsM * 100).toFixed(1)} cm): ${describeContinuousParams(best.params)}.`,
      params: { ...best.params },
      rmsM: best.rmsM,
      peakM: best.peakM,
      world: best.world,
    },
  ]

  for (const k of keys) {
    const d = probeDeltas[k]
    const cur = best.params[k]
    let hiPt = null, loPt = null
    if (localBudget.canRun(costPerEval * 2, localBudget.safetyReserveMs(costPerEval * 2))) {
      hiPt = evalParams({ ...best.params, [k]: cur + d }, 'sensitivity')
      // Only run negative probe if the clamped value actually differs from cur (e.g. dragAdd=0 cannot go < 0)
      const loTarget = k === 'dragAdd' ? Math.max(0, cur - d) : k === 'bounceScale' ? Math.max(0.1, cur - d) : k === 'frictionScale' ? Math.max(0.05, cur - d) : cur - d
      if (Math.abs(loTarget - cur) > 1e-4) {
        loPt = evalParams({ ...best.params, [k]: loTarget }, 'sensitivity')
      }
    }

    let status = 'unknown'
    if (hiPt && loPt) {
      const hiInside = hiPt.rmsM <= acceptBand
      const loInside = loPt.rmsM <= acceptBand
      if (!hiInside && !loInside) status = 'locally_sensitive'
      else if (hiInside && loInside) status = 'locally_insensitive'
      else status = 'inconclusive'
    } else if (hiPt || loPt) {
      // Only one direction testable (e.g. boundary at dragAdd=0)
      const pt = hiPt || loPt
      status = pt.rmsM <= acceptBand ? 'locally_insensitive' : 'inconclusive'
    }

    identifiability[k] = {
      value: cur,
      status,
      probeDelta: d,
      acceptBandM: round4(acceptBand),
      rmsAtPlus: hiPt?.rmsM ?? null,
      rmsAtMinus: loPt?.rmsM ?? null,
    }

    if ((status === 'locally_insensitive' || status === 'inconclusive') && discovered && ensembleVariants.length < 4 && ['bounceScale', 'frictionScale', 'dragAdd'].includes(k)) {
      const alt = (hiPt && hiPt.rmsM <= acceptBand) ? hiPt : (loPt && loPt.rmsM <= acceptBand) ? loPt : null
      if (alt) {
        ensembleVariants.push({
          id: `discovered_alt_${k}`,
          label: `Plausible alt (${k}: ${describeContinuousParams(alt.params)})`,
          category: 'discovered_ambiguous_axis',
          assumption: `Consistent with recording (RMS ${(alt.rmsM * 100).toFixed(1)} cm) because "${k}" is ${status.replace('_', ' ')} for this clip.`,
          params: { ...alt.params },
          rmsM: alt.rmsM,
          peakM: alt.peakM,
          world: alt.world,
        })
      }
    }
  }

  const sensitiveAxes = keys.filter(k => identifiability[k].status === 'locally_sensitive')
  const insensitiveAxes = keys.filter(k => identifiability[k].status === 'locally_insensitive')
  const inconclusiveAxes = keys.filter(k => identifiability[k].status === 'inconclusive')
  const unknownAxes = keys.filter(k => identifiability[k].status === 'unknown')

  return {
    discovered,
    timedOut: localBudget.timedOut,
    budgetExhausted: localBudget.exhausted,
    epistemicLabel: EPISTEMIC_LABELS.INFERRED,
    bestFit: {
      params: { ...best.params },
      rmsM: best.rmsM,
      rawRmsM: best.rawRmsM,
      peakM: best.peakM,
      estimatedLaunchDeltas: best.dvPerObs,
      summary: describeContinuousParams(best.params),
      world: best.world,
    },
    acceptBandM: round4(acceptBand),
    identifiability,
    sensitiveAxes,
    insensitiveAxes,
    inconclusiveAxes,
    unknownAxes,
    // Strictly never report 'unknown' axes as identified!
    identifiedAxes: sensitiveAxes,
    ambiguousAxes: [...insensitiveAxes, ...inconclusiveAxes],
    ensembleVariants,
    nativeSimsUsed: localBudget.simsUsed - startSims,
    elapsedMs: Number((localBudget.elapsedMs() - startElapsed).toFixed(1)),
    budgetSnapshot: localBudget.snapshot(),
  }
}

// Strict physical-clock adapter converting a real 2D/3D video track with explicit source FPS or timestamps
// into a validated Futures observation!
// Validates EVERY raw timestamp in original order BEFORE shifting or dropping t=0 — rejecting duplicate,
// negative, NaN, or backward timestamps immediately with clear errors.
export function observationFromVideoTrack({
  samples,
  fps = null,
  launchVel = null,
  zPlane = 0,
  scale = 1,
  coordinateFrame = 'world_m',
  launchUncertaintyMps = 0,
  sourceName = 'Decoded video track',
  noiseM = 0.018,
}) {
  if (!Array.isArray(samples) || samples.length < 4) {
    throw Error('Video track requires at least 4 samples.')
  }
  if (!Number.isFinite(scale) || scale <= 0) {
    throw Error('Video track scale must be a positive finite number.')
  }
  const rawTimes = []
  const rawPositions = []
  let prevRawT = -Infinity

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]
    if (!s || typeof s !== 'object') throw Error(`Invalid video sample object at index ${i}.`)
    let t
    if (s.timeSec !== undefined) {
      t = Number(s.timeSec)
      if (!Number.isFinite(t)) throw Error(`Non-finite timestamp at sample ${i}.`)
    } else if (s.frame !== undefined && Number.isFinite(fps) && fps > 0) {
      const fr = Number(s.frame)
      if (!Number.isFinite(fr)) throw Error(`Non-finite frame index at sample ${i}.`)
      t = Number((fr / fps).toFixed(6))
    } else {
      throw Error(`Video sample ${i} requires finite timeSec or (frame + positive fps).`)
    }
    if (t < 0) throw Error(`Negative timestamp (${t} s) at sample ${i}; raw clock must be non-negative.`)
    if (t <= prevRawT) {
      throw Error(`Non-increasing or duplicate raw timestamp at sample ${i} (${t} <= ${prevRawT}).`)
    }
    prevRawT = t
    rawTimes.push(t)

    if (s.occluded || s.pos === null || (!Number.isFinite(s.x) && !Array.isArray(s.pos))) {
      rawPositions.push(null)
      continue
    }
    const x = (Array.isArray(s.pos) ? Number(s.pos[0]) : Number(s.x)) * scale
    const y = (Array.isArray(s.pos) ? Number(s.pos[1]) : Number(s.y)) * scale
    const z = (Array.isArray(s.pos) ? Number(s.pos[2] ?? zPlane) : Number(s.z ?? zPlane)) * scale
    if (![x, y, z].every(Number.isFinite)) {
      throw Error(`Non-finite coordinates at video sample ${i}.`)
    }
    rawPositions.push([round4(x), round4(y), round4(z)])
  }

  const t0 = rawTimes[0]
  const relTimes = rawTimes.map(t => round4(t - t0))

  let vel = launchVel
  if (!vel) {
    const validIdx = []
    for (let i = 0; i < rawPositions.length && validIdx.length < 3; i++) {
      if (rawPositions[i]) validIdx.push(i)
    }
    if (validIdx.length < 2) throw Error('Cannot estimate launch velocity: fewer than 2 visible samples.')
    const i0 = validIdx[0], i1 = validIdx[1]
    const dt = relTimes[i1] - relTimes[i0]
    if (!(dt > 1e-4)) throw Error('Cannot estimate launch velocity: non-positive dt between initial samples.')
    const p0 = rawPositions[i0], p1 = rawPositions[i1]
    vel = [round3((p1[0] - p0[0]) / dt), round3((p1[1] - p0[1]) / dt), round3((p1[2] - p0[2]) / dt)]
  }

  // Drop only the initial t = 0 launch sample if present (since strictly positive timestamps follow t = 0)
  const outTimes = []
  const outPos = []
  for (let i = 0; i < relTimes.length; i++) {
    if (i === 0 && relTimes[0] === 0) continue
    outTimes.push(relTimes[i])
    outPos.push(rawPositions[i])
  }

  const validated = validateObservationRecording({
    sourceName,
    sourceKind: 'video_track',
    launchVel: vel,
    timestampsSec: outTimes,
    positions: outPos,
    noiseM: Math.max(0.008, Number(noiseM) + Number(launchUncertaintyMps || 0) * 0.04),
  })
  return {
    ...validated,
    coordinateFrame,
    scale,
    sourceFps: fps,
    launchUncertaintyMps: Number(launchUncertaintyMps || 0),
  }
}
