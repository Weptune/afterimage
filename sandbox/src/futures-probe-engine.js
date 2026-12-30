// Active Observation & Spatial/Contact Extrapolation Engine for Afterimage Futures.
//
// Answers: "When should Afterimage act now vs ask for a second observation?"
//
// Design principles:
//   1. Strict information isolation: `createObservationProvider` exposes ONLY `observe(vel)` returning
//      observable trajectory samples + declared clock/noise/units. Hidden worlds, fields, labels, or
//      A/B membership NEVER enter the planner.
//   2. Observation coverage vs probability: explicitly maps which 3D segments, contact surfaces, and
//      speed ranges of a planned route fall outside observed evidence.
//   3. General bounded spatial & contact uncertainty: constructs plausible unobserved-region force
//      hypotheses and untouched-surface material hypotheses strictly outside observed support, always
//      including "no missing mechanism" (baseline fit). Zero hard-coded scene geometry or forces.
//   4. Act-immediately-when-safe: tries a common robust solution across all consistent hypotheses FIRST.
//      Only asks for a 2nd probe when alternatives genuinely flip the decision.
//   5. Joint multi-observation fitting: when a 2nd observation contradicts the uniform baseline in a
//      newly visited region or untouched surface, jointly fits localized downstream acceleration OR
//      per-surface friction/bounce against ALL observations while preserving the 1st observation's fit!

import { RapierFuturesBackend } from './futures-backend.js'
import { deviation } from './branches.js'
import { emptySystems } from './systems.js'
import { SimulationBudget, isFeasibleLaunch, clampToFeasibleLaunch } from './futures-budget.js'
import {
  scoreTrajectoryAgainstObservation,
  validateObservationRecording,
  generateSimulatedRecording,
  searchAcrossSurvivingWorlds,
} from './futures-evidence.js'
import {
  discoverContinuousPhysics,
  applyContinuousPhysics,
  describeContinuousParams,
} from './futures-discovery.js'
import { ballisticFieldProposals } from './futures-planner.js'
import { discoverUnmodeledStructure } from './futures-structure-discovery.js'
import { EPISTEMIC_LABELS } from './futures-store.js'

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
const round3 = x => Number(x.toFixed(3))
const round4 = x => Number(x.toFixed(4))

// 1. Isolated Observation Provider — the ONLY interface through which synthetic/simulated
//    observations can be acquired during active-experimentation loops or benchmarks.
export function createObservationProvider(hiddenWorld, actorIndex, {
  assets = new Map(),
  fps = 30,
  noiseStdM = 0.0035,
  seed = 101,
  defaultDurationSec = 1.6,
  coordinateFrame = 'world_m',
  launchUncertaintyMps = 0,
} = {}) {
  let callIndex = 0
  let s = (seed >>> 0) || 1
  const rand = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return (s + 0.5) / 4294967296 }
  const gauss = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand())

  return Object.freeze({
    observe(launchVel, { durationSec = defaultDurationSec, sourceName = null } = {}) {
      if (!isFeasibleLaunch(launchVel)) {
        throw Error(`Observation provider rejected infeasible launch velocity [${(launchVel || []).join(', ')}].`)
      }
      callIndex += 1
      const actualVel = launchUncertaintyMps > 0
        ? launchVel.map(v => round4(v + launchUncertaintyMps * gauss()))
        : [...launchVel]
      const rec = generateSimulatedRecording(hiddenWorld, actorIndex, actualVel, durationSec, {
        fps,
        noiseStdM,
        seed: seed + callIndex * 97,
        assets,
        sourceName: sourceName || `Observation #${callIndex} (${fps} Hz)`,
      })
      return {
        ...rec,
        // Report the commanded launchVel (with declared launchUncertaintyMps) so the solver never sees hidden jitter!
        launchVel: launchVel.map(Number),
        coordinateFrame,
        sourceFps: fps,
        launchUncertaintyMps,
        noiseM: Math.max(rec.noiseM, noiseStdM * 2.5 + launchUncertaintyMps * 0.04),
      }
    },
    getTrialCount() { return callIndex },
  })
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

// 2. General Observation Coverage & Extrapolation Analyzer.
//    Keeps coverage strictly distinct from probability.
export function analyzeObservationCoverage({
  world,
  actorIndex,
  planRow,
  observations = [],
  assets = new Map(),
  spatialRadiusM = 0.55,
}) {
  const obsPoints = []
  let obsMaxSpeed = 0
  let obsMinX = Infinity, obsMaxX = -Infinity
  let obsMinZ = Infinity, obsMaxZ = -Infinity
  const observedContactIndices = new Set()

  for (const obs of observations) {
    let prevP = null, prevT = null
    for (let i = 0; i < obs.positions.length; i++) {
      const p = obs.positions[i]
      const t = obs.timestampsSec[i]
      if (!p) continue
      obsPoints.push(p)
      if (p[0] < obsMinX) obsMinX = p[0]
      if (p[0] > obsMaxX) obsMaxX = p[0]
      if (p[2] < obsMinZ) obsMinZ = p[2]
      if (p[2] > obsMaxZ) obsMaxZ = p[2]
      if (prevP && t > prevT) {
        const spd = Math.hypot(p[0] - prevP[0], p[1] - prevP[1], p[2] - prevP[2]) / (t - prevT)
        if (spd > obsMaxSpeed) obsMaxSpeed = spd
      }
      prevP = p; prevT = t
    }
    // Check which surfaces the observed launch contacted in the current model
    const prep = RapierFuturesBackend.prepareWorld(world, actorIndex, '', assets)
    const simSec = Math.max(1, Math.ceil(obs.durationSec))
    const obsSim = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel: obs.launchVel }], simSec)[0]
    for (const [idx] of obsSim.hits || []) observedContactIndices.add(idx)
  }

  const path = planRow?.path || new Float32Array(0)
  const nPts = Math.floor(path.length / 3)
  const coveredMask = new Array(nPts).fill(false)
  let coveredCount = 0
  let planMaxSpeed = 0
  let maxGapFromObsM = 0

  for (let k = 0; k < nPts; k++) {
    const px = path[k * 3], py = path[k * 3 + 1], pz = path[k * 3 + 2]
    if (k > 0) {
      const spd = Math.hypot(px - path[(k - 1) * 3], py - path[(k - 1) * 3 + 1], pz - path[(k - 1) * 3 + 2]) * 30
      if (spd > planMaxSpeed) planMaxSpeed = spd
    }
    if (!obsPoints.length) continue
    let minD = Infinity
    for (const op of obsPoints) {
      const d = Math.hypot(px - op[0], py - op[1], pz - op[2])
      if (d < minD) minD = d
    }
    if (minD > maxGapFromObsM) maxGapFromObsM = minD
    // Covered if close to an observed 3D sample OR within the observed horizontal X/Z span with tight margin
    const inObsSpan = px >= obsMinX - 0.35 && px <= obsMaxX + 0.35 && pz >= obsMinZ - 0.45 && pz <= obsMaxZ + 0.45 && minD <= spatialRadiusM * 1.65
    if (minD <= spatialRadiusM || inObsSpan) {
      coveredMask[k] = true
      coveredCount += 1
    }
  }

  // Extract the longest contiguous unobserved segment along the planned path (ignoring settled end tail)
  let bestRun = null
  let curStart = -1
  for (let k = 1; k < nPts; k++) {
    const moving = Math.hypot(path[k * 3] - path[(k - 1) * 3], path[k * 3 + 1] - path[(k - 1) * 3 + 1], path[k * 3 + 2] - path[(k - 1) * 3 + 2]) > 0.005
    if (!coveredMask[k] && moving) {
      if (curStart < 0) curStart = k
    } else if (curStart >= 0) {
      const len = k - curStart
      if (!bestRun || len > bestRun.len) bestRun = { start: curStart, end: k - 1, len }
      curStart = -1
    }
  }
  if (curStart >= 0) {
    const len = nPts - curStart
    if (!bestRun || len > bestRun.len) bestRun = { start: curStart, end: nPts - 1, len }
  }

  let unobservedSegment = null
  if (bestRun && bestRun.len >= 3) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity
    const ptsFlat = []
    for (let k = bestRun.start; k <= bestRun.end; k++) {
      const x = path[k * 3], y = path[k * 3 + 1], z = path[k * 3 + 2]
      ptsFlat.push(x, y, z)
      if (x < minX) minX = x; if (x > maxX) maxX = x
      if (y < minY) minY = y; if (y > maxY) maxY = y
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
    }
    unobservedSegment = {
      startIdx: bestRun.start,
      endIdx: bestRun.end,
      startTimeSec: round3(bestRun.start / 30),
      endTimeSec: round3(bestRun.end / 30),
      minPos: [round3(minX), round3(minY), round3(minZ)],
      maxPos: [round3(maxX), round3(maxY), round3(maxZ)],
      centerPos: [round3((minX + maxX) / 2), round3((minY + maxY) / 2), round3((minZ + maxZ) / 2)],
      spanPos: [round3(Math.max(0.8, maxX - minX + 0.4)), round3(Math.max(4.0, maxY - minY + 4.0)), round3(Math.max(2.5, maxZ - minZ + 2.0))],
      pointsFlat: ptsFlat,
    }
  }

  // Identify planned contacts on surfaces NEVER touched in any observation
  const unobservedContacts = []
  const seenUnobs = new Set()
  for (const [idx, tick] of planRow?.hits || []) {
    if (idx === actorIndex || observedContactIndices.has(idx) || seenUnobs.has(idx)) continue
    seenUnobs.add(idx)
    const item = world.items[idx]
    if (item) {
      unobservedContacts.push({ index: idx, id: item.id, name: item.name, tick, timeSec: round3(tick / 120) })
    }
  }

  const coverageFraction = nPts > 0 ? round3(coveredCount / nPts) : 0
  const speedExtrapolation = obsMaxSpeed > 0.2 ? round3(planMaxSpeed / obsMaxSpeed) : null

  const reasons = []
  if (!observations.length) {
    reasons.push('No observations recorded yet; entire planned route relies on authored assumptions.')
  } else {
    if (unobservedSegment) {
      const distUnobs = Math.hypot(
        unobservedSegment.maxPos[0] - unobservedSegment.minPos[0],
        unobservedSegment.maxPos[2] - unobservedSegment.minPos[2]
      )
      reasons.push(`Observed evidence covers ${Math.round(coverageFraction * 100)}% of the planned path; ${distUnobs.toFixed(1)} m of travel (${unobservedSegment.startTimeSec}–${unobservedSegment.endTimeSec} s) enters unobserved space.`)
    }
    if (unobservedContacts.length) {
      reasons.push(`Plan depends on untouched surface${unobservedContacts.length > 1 ? 's' : ''}: ${unobservedContacts.map(c => c.name).join(', ')}.`)
    }
    if (speedExtrapolation && speedExtrapolation > 1.45) {
      reasons.push(`Planned peak speed (${planMaxSpeed.toFixed(1)} m/s) is ${speedExtrapolation.toFixed(1)}× faster than observed (${obsMaxSpeed.toFixed(1)} m/s).`)
    }
    if (!reasons.length) {
      reasons.push(`Observed recordings cover ${Math.round(coverageFraction * 100)}% of the planned route and its key contacts.`)
    }
  }

  return {
    observationCount: observations.length,
    coverageFraction,
    obsBounds: obsPoints.length ? { minX: round3(obsMinX), maxX: round3(obsMaxX), minZ: round3(obsMinZ), maxZ: round3(obsMaxZ) } : null,
    maxGapFromObsM: round3(maxGapFromObsM),
    obsMaxSpeed: round3(obsMaxSpeed),
    planMaxSpeed: round3(planMaxSpeed),
    speedExtrapolation,
    unobservedSegment,
    unobservedContacts,
    plainExplanation: reasons.join(' '),
  }
}

// 3. General Spatial & Contact-Dependent Uncertainty Model (strictly outside observed support,
//    always including "No missing mechanism" baseline, with ZERO hard-coded scene knowledge!).
export function buildExtrapolationHypotheses({
  fittedWorld,
  actorIndex,
  coverage,
  observations = [],
  assets = new Map(),
  budget = null,
}) {
  const candidates = [
    {
      id: 'baseline_no_missing',
      label: 'No missing mechanism (current fit)',
      category: 'baseline',
      assumption: 'Current fitted physics holds everywhere along the route.',
      world: structuredClone(fittedWorld),
    },
  ]

  // A. Spatial downstream uncertainty box (strictly clipped outside observed X bounds so Observation 1 stays consistent!)
  const seg = coverage?.unobservedSegment
  if (seg && coverage.maxGapFromObsM > 0.45) {
    const obsB = coverage.obsBounds
    let boxMinX = seg.minPos[0]
    let boxMaxX = seg.maxPos[0] + 0.8
    if (obsB && seg.centerPos[0] > obsB.maxX) {
      boxMinX = Math.max(boxMinX, obsB.maxX + 0.18)
    } else if (obsB && seg.centerPos[0] < obsB.minX) {
      boxMaxX = Math.min(boxMaxX, obsB.minX - 0.18)
    }
    const widthX = Math.max(0.9, boxMaxX - boxMinX)
    const center = [round3((boxMinX + boxMaxX) / 2), seg.centerPos[1], seg.centerPos[2]]
    const size = [round3(widthX), 14, round3(Math.max(4.5, seg.spanPos[2] + 2.0))]

    const spatialAlts = [
      { id: 'local_force_pos_z', label: 'Unobserved lateral force (+Z in downstream region)', accel: [0, 0, 5.2] },
      { id: 'local_force_neg_z', label: 'Unobserved lateral force (−Z in downstream region)', accel: [0, 0, -5.2] },
      { id: 'local_force_drag_x', label: 'Unobserved braking/headwind in downstream region', accel: [-4.0, 0, 0] },
    ]
    for (const sa of spatialAlts) {
      const w = structuredClone(fittedWorld)
      w.systems ??= emptySystems()
      w.systems.fields.push({
        id: `hyp-${sa.id}`,
        type: 'acceleration',
        enabled: true,
        center,
        size,
        acceleration: sa.accel,
      })
      candidates.push({
        id: sa.id,
        label: sa.label,
        category: 'spatial_extrapolation',
        assumption: `Localized force [${sa.accel.join(', ')}] m/s² inside unobserved downstream region x ∈ [${round3(boxMinX)}, ${round3(boxMaxX)}].`,
        zone: { center, size },
        world: w,
      })
    }
  }

  // B. Untouched contact-surface material uncertainty (per-surface friction & bounce!)
  for (const uc of (coverage?.unobservedContacts || []).slice(0, 2)) {
    const baseItem = fittedWorld.items[uc.index]
    if (!baseItem) continue
    const fric0 = baseItem.friction ?? 0.5
    const bnc0 = baseItem.bounce ?? 0.4
    const matAlts = [
      { id: `surf_${uc.index}_high_fric`, label: `Higher friction on untouched ${uc.name}`, mutate: o => { o.friction = clamp(fric0 * 2.4 + 0.35, 0.1, 1.8) } },
      { id: `surf_${uc.index}_low_fric`, label: `Slippery untouched ${uc.name}`, mutate: o => { o.friction = clamp(fric0 * 0.2, 0.02, 1.2) } },
      { id: `surf_${uc.index}_low_bounce`, label: `Damped rebound on untouched ${uc.name}`, mutate: o => { o.bounce = clamp(bnc0 * 0.25, 0.02, 0.9) } },
    ]
    for (const ma of matAlts) {
      const w = structuredClone(fittedWorld)
      ma.mutate(w.items[uc.index])
      candidates.push({
        id: ma.id,
        label: ma.label,
        category: 'contact_extrapolation',
        assumption: `Surface "${uc.name}" was never contacted in observed clips; its friction/bounce may differ.`,
        targetSurfaceIndex: uc.index,
        world: w,
      })
    }
  }

  // Filter strictly against ALL existing observations so only genuinely observation-consistent hypotheses survive!
  if (!observations.length) return candidates
  const noiseFloor = Math.max(0.018, ...observations.map(o => (o.noiseM || 0.012) * 2.5))
  const consistent = []
  let baseRms = 0
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i]
    if (i > 0 && budget && !budget.canRun(observations.length)) break
    const prep = RapierFuturesBackend.prepareWorld(c.world, actorIndex, '', assets)
    let sumRms = 0
    let ok = true
    for (const obs of observations) {
      if (budget) {
        if (!budget.canRun(1)) { ok = false; break }
        budget.record('obsFit', 1)
      }
      const row = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel: obs.launchVel }], Math.max(1, Math.ceil(obs.durationSec)))[0]
      sumRms += scoreTrajectoryAgainstObservation(row.path, obs).rmsM
    }
    if (!ok) continue
    const rmsM = round4(sumRms / observations.length)
    if (i === 0) baseRms = rmsM
    const band = Math.max(noiseFloor, baseRms * 1.45 + 0.014)
    if (i === 0 || rmsM <= band) {
      consistent.push({ ...c, rmsM })
    }
  }
  return consistent
}

// 4. Joint Multi-Observation Physics Fitter (Uniform + Localized Downstream Zone + Per-Surface Contact).
//    Handles BOTH single observations AND 2+ observations jointly:
//      - First fits uniform continuous physics against ALL observations.
//      - If 2+ observations exist and uniform fit has high residual on a later observation (e.g. Obs 2
//        entered a localized force region OR contacted an untouched surface!), automatically fits:
//          (a) A localized acceleration zone strictly inside the newly visited region (general, bounded,
//              derived solely from where Obs 2 extends past Obs 1!), AND
//          (b) Per-surface friction & bounce on any surface contacted ONLY by Obs 2!
//      - Retains whichever model explains ALL observations jointly with lowest RMS!
export function fitJointObservations({
  baseWorld,
  actorIndex,
  observations,
  assets = new Map(),
  budget = null,
}) {
  const localBudget = budget || new SimulationBudget({ maxSims: 90, maxWallMs: 1200 })
  const obsList = observations.map(o => (o.digest ? o : validateObservationRecording(o)))
  const noiseFloor = Math.max(0.016, ...obsList.map(o => (o.noiseM || 0.012) * 2.2))

  // Stage A: Quick uniform joint fit across ALL observations first!
  // Reserve headroom for structural obstacle discovery when single-obs budget is generous!
  const uniformCap = obsList.length >= 2
    ? Math.min(30, Math.max(12, Math.floor(localBudget.remainingSims() * 0.34)))
    : Math.min(44, Math.max(12, Math.floor(localBudget.remainingSims() * 0.62)))
  const uniformWall = obsList.length >= 2
    ? Math.max(0, localBudget.remainingMs() * 0.32)
    : Math.max(0, localBudget.remainingMs() * 0.65)
  const uniformSub = new SimulationBudget({ maxSims: uniformCap, maxWallMs: uniformWall, nowFn: localBudget.nowFn })
  const uniformJoint = discoverContinuousPhysics({
    world: baseWorld,
    actorIndex,
    observations: obsList,
    assets,
    budget: uniformSub,
    reserveSensitivitySims: obsList.length >= 2 ? 0 : 10,
  })
  localBudget.record('discovery', uniformSub.simsUsed)

  if (obsList.length < 2 || (uniformJoint.discovered && uniformJoint.bestFit.rmsM <= noiseFloor * 1.55)) {
    if (obsList.length < 2 && (!uniformJoint.discovered || (uniformJoint.bestFit.rmsM ?? 99) > Math.max(0.09, noiseFloor * 4))) {
      const struct = discoverUnmodeledStructure({ baseWorld, actorIndex, observations: obsList, assets, budget: localBudget })
      if (struct.discovered && struct.rmsM < (uniformJoint.bestFit.rmsM ?? 99) * 0.75) {
        return {
          modelKind: struct.kind,
          discovered: true,
          bestWorld: struct.bestWorld,
          bestParams: uniformJoint.bestFit.params,
          localFields: [],
          surfaceOverrides: [],
          discoveredStructure: struct.structure,
          jointRmsM: struct.rmsM,
          perObsRmsM: struct.perObsRmsM,
          summary: struct.summary,
          identifiability: uniformJoint.identifiability,
          ensembleVariants: [{
            id: `struct_${struct.kind}`,
            label: struct.summary,
            category: struct.kind,
            assumption: struct.structure?.caveat || 'Reconstructed from unexplained collision impulse.',
            world: struct.bestWorld,
          }],
          budgetSnapshot: localBudget.snapshot(),
        }
      }
    }
    return {
      modelKind: 'uniform_continuous',
      discovered: uniformJoint.discovered,
      bestWorld: uniformJoint.bestFit.world,
      bestParams: uniformJoint.bestFit.params,
      localFields: [],
      surfaceOverrides: [],
      discoveredStructure: null,
      jointRmsM: uniformJoint.bestFit.rmsM,
      perObsRmsM: obsList.map(() => uniformJoint.bestFit.rmsM),
      summary: uniformJoint.bestFit.summary,
      identifiability: uniformJoint.identifiability,
      ensembleVariants: uniformJoint.ensembleVariants,
      budgetSnapshot: localBudget.snapshot(),
    }
  }

  // Stage B (2+ observations disagree with uniform model): fit uniform baseline on Obs 1 to isolate what changed in Obs 2+
  const baseObs = obsList[0]
  const newObs = obsList[obsList.length - 1]
  const u1Sub = new SimulationBudget({
    maxSims: Math.min(24, Math.max(8, Math.floor(localBudget.remainingSims() * 0.30))),
    maxWallMs: Math.max(0, localBudget.remainingMs() * 0.30),
    nowFn: localBudget.nowFn,
  })
  const u1 = discoverContinuousPhysics({
    world: baseWorld,
    actorIndex,
    observations: [baseObs],
    assets,
    budget: u1Sub,
    reserveSensitivitySims: 0,
  })
  localBudget.record('discovery', u1Sub.simsUsed)
  const baseFittedWorld = u1.bestFit.world

  // Score any candidate world on all observations with anytime deadline safety margin
  const scoreWorldAll = w => {
    if (!localBudget.canRun(obsList.length, localBudget.safetyReserveMs(obsList.length))) return null
    const prep = RapierFuturesBackend.prepareWorld(w, actorIndex, '', assets)
    const perObs = []
    const paths = []
    const hits = []
    for (const obs of obsList) {
      localBudget.record('discovery', 1)
      const row = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel: obs.launchVel }], Math.max(1, Math.ceil(obs.durationSec)))[0]
      paths.push(row.path)
      hits.push(row.hits || [])
      perObs.push(scoreTrajectoryAgainstObservation(row.path, obs).rmsM)
    }
    const meanRms = round4(perObs.reduce((a, b) => a + b, 0) / perObs.length)
    return { world: w, meanRms, perObs, paths, hits }
  }

  let bestJoint = scoreWorldAll(baseFittedWorld)
  if (!bestJoint) {
    return {
      modelKind: 'uniform_continuous',
      discovered: uniformJoint.discovered,
      bestWorld: uniformJoint.bestFit.world,
      bestParams: uniformJoint.bestFit.params,
      localFields: [],
      surfaceOverrides: [],
      jointRmsM: uniformJoint.bestFit.rmsM,
      perObsRmsM: obsList.map(() => uniformJoint.bestFit.rmsM),
      summary: uniformJoint.bestFit.summary,
      identifiability: uniformJoint.identifiability,
      ensembleVariants: uniformJoint.ensembleVariants,
      budgetSnapshot: localBudget.snapshot(),
    }
  }

  let bestKind = 'uniform_continuous'
  let bestLocalFields = []
  let bestSurfaceOverrides = []
  let bestSummary = u1.bestFit.summary

  // Inspect where Obs 2 diverges from Obs 1's uniform baseline prediction!
  const obs1MaxX = Math.max(...baseObs.positions.filter(Boolean).map(p => p[0]))
  const obs1MinX = Math.min(...baseObs.positions.filter(Boolean).map(p => p[0]))
  const predPath2 = bestJoint.paths[obsList.length - 1]
  let divStartIdx = -1
  let divPts = []
  for (let i = 0; i < newObs.timestampsSec.length; i++) {
    const p = newObs.positions[i]
    if (!p) continue
    const pred = samplePath30Hz(predPath2, newObs.timestampsSec[i])
    const err = [p[0] - pred[0], p[1] - pred[1], p[2] - pred[2]]
    const d = Math.hypot(err[0], err[1], err[2])
    if (d > Math.max(0.02, noiseFloor * 1.1)) {
      if (divStartIdx < 0) divStartIdx = i
      divPts.push({ t: newObs.timestampsSec[i], p, pred, err })
    }
  }

  // B1. Try localized spatial acceleration zone in the newly visited downstream region!
  if (divPts.length >= 3 && localBudget.canRun(obsList.length * 2)) {
    const tFirstDiv = divPts[0].t
    // Use the smooth early divergence window (first 0.55 s) so post-bounce deflections don't skew the accel seed
    const smoothDiv = divPts.filter(d => d.t <= tFirstDiv + 0.55)
    const fitPts = smoothDiv.length >= 3 ? smoothDiv : divPts.slice(0, Math.min(12, divPts.length))
    const tEnter = Math.max(0.04, tFirstDiv - 0.06)
    const xStart = fitPts[0].p[0]
    const xEnd = Math.max(...divPts.map(d => d.p[0]))
    const zMin = Math.min(...divPts.map(d => d.p[2]))
    const zMax = Math.max(...divPts.map(d => d.p[2]))
    let zoneMinX = xStart - 0.15
    let zoneMaxX = xEnd + 2.2
    if (xStart > obs1MaxX - 0.15) zoneMinX = Math.max(zoneMinX, obs1MaxX + 0.08)
    else if (xStart < obs1MinX + 0.15) zoneMaxX = Math.min(zoneMaxX, obs1MinX - 0.08)
    const zoneCenterY = round3(fitPts[0].p[1])
    const zoneCenterZ = round3((zMin + zMax) / 2)
    const zoneSizeZ = round3(Math.max(8.0, zMax - zMin + 5.0))

    let nx = 0, ny = 0, nz = 0, den = 0
    for (const dp of fitPts) {
      const dt = Math.max(0.05, dp.t - tEnter)
      const h = 0.5 * dt * dt
      nx += h * dp.err[0]; ny += h * dp.err[1]; nz += h * dp.err[2]
      den += h * h
    }
    let aLoc = den > 1e-6
      ? [clamp(round3(nx / den), -12, 12), clamp(round3(ny / den), -12, 12), clamp(round3(nz / den), -12, 12)]
      : [0, 0, 0]

    const makeLocalWorld = (accel, minX = zoneMinX, maxX = zoneMaxX) => {
      const w = structuredClone(baseFittedWorld)
      w.systems ??= emptySystems()
      const c = [round3((minX + maxX) / 2), zoneCenterY, zoneCenterZ]
      const sz = [round3(Math.max(1.0, maxX - minX)), 16, zoneSizeZ]
      const field = { id: 'discovered-local-zone', type: 'acceleration', enabled: true, center: c, size: sz, acceleration: accel.map(round3) }
      w.systems.fields = (w.systems.fields || []).filter(f => f.id !== 'discovered-local-zone')
      w.systems.fields.push(field)
      return { world: w, field }
    }

    const seeded = makeLocalWorld(aLoc, zoneMinX, zoneMaxX)
    const scSeed = scoreWorldAll(seeded.world)
    if (scSeed && scSeed.meanRms < bestJoint.meanRms) {
      bestJoint = scSeed
      bestKind = 'localized_spatial_force'
      bestLocalFields = [seeded.field]
      bestSummary = `${u1.bestFit.summary} + local force [${aLoc.join(', ')}] m/s² in x∈[${round3(zoneMinX)},${round3(zoneMaxX)}]`
    }

    // Refine local acceleration components + entry/exit zone bounds within remaining budget!
    let curA = [...aLoc]
    let curMinX = zoneMinX
    let curMaxX = zoneMaxX
    for (const stepA of [2.0, 0.7, 0.22]) {
      if (bestJoint.meanRms <= noiseFloor * 0.6 || !localBudget.canRun(obsList.length * 2)) break
      for (const axis of [2, 0, 1]) {
        if (!localBudget.canRun(obsList.length * 2)) break
        for (const sgn of [1, -1]) {
          if (!localBudget.canRun(obsList.length)) break
          const tryA = [...curA]
          tryA[axis] = clamp(round3(tryA[axis] + sgn * stepA), -12, 12)
          const cand = makeLocalWorld(tryA, curMinX, curMaxX)
          const sc = scoreWorldAll(cand.world)
          if (sc && sc.meanRms < bestJoint.meanRms - 0.001) {
            bestJoint = sc
            curA = tryA
            bestKind = 'localized_spatial_force'
            bestLocalFields = [cand.field]
            bestSummary = `${u1.bestFit.summary} + local force [${curA.join(', ')}] m/s² in x∈[${round3(curMinX)},${round3(curMaxX)}]`
            break
          }
        }
      }
      if (bestJoint.meanRms > noiseFloor && localBudget.canRun(obsList.length * 2)) {
        const dxStep = stepA >= 1.5 ? 0.6 : 0.25
        for (const dx of [-dxStep, dxStep]) {
          if (!localBudget.canRun(obsList.length)) break
          const tryMinX = Math.max(obs1MaxX + 0.05, Math.min(curMaxX - 0.8, curMinX + dx))
          const cand = makeLocalWorld(curA, tryMinX, curMaxX)
          const sc = scoreWorldAll(cand.world)
          if (sc && sc.meanRms < bestJoint.meanRms - 0.002) {
            bestJoint = sc
            curMinX = tryMinX
            bestKind = 'localized_spatial_force'
            bestLocalFields = [cand.field]
            bestSummary = `${u1.bestFit.summary} + local force [${curA.join(', ')}] m/s² in x∈[${round3(curMinX)},${round3(curMaxX)}]`
            break
          }
        }
      }
    }
  }

  // B2. Try per-surface friction & bounce fitting on any surface contacted ONLY by Obs 2!
  const hits1 = new Set((bestJoint.hits[0] || []).map(h => h[0]))
  const newSurfaces = [...new Set((bestJoint.hits[obsList.length - 1] || []).map(h => h[0]))]
    .filter(idx => idx !== actorIndex && !hits1.has(idx) && baseFittedWorld.items[idx])

  for (const sIdx of newSurfaces.slice(0, 2)) {
    if (bestJoint.meanRms <= noiseFloor * 0.8 || !localBudget.canRun(obsList.length * 2)) break
    const baseItem = baseFittedWorld.items[sIdx]
    const fricGrid = [0.04, 0.15, 0.35, 0.65, 1.0, 1.45]
    const bounceGrid = [0.05, 0.25, 0.55, 0.85]
    let bestFric = baseItem.friction ?? 0.5
    let bestBounce = baseItem.bounce ?? 0.4
    for (const fr of fricGrid) {
      if (!localBudget.canRun(obsList.length)) break
      const w = structuredClone(baseFittedWorld)
      w.items[sIdx].friction = fr
      const sc = scoreWorldAll(w)
      if (sc && sc.meanRms < bestJoint.meanRms - 0.002) {
        bestJoint = sc
        bestFric = fr
        bestKind = 'per_surface_contact'
        bestLocalFields = []
        bestSurfaceOverrides = [{ index: sIdx, name: baseItem.name, friction: bestFric, bounce: bestBounce }]
        bestSummary = `Surface "${baseItem.name}" friction=${bestFric.toFixed(2)}, bounce=${bestBounce.toFixed(2)}`
      }
    }
    for (const bn of bounceGrid) {
      if (!localBudget.canRun(obsList.length)) break
      const w = structuredClone(baseFittedWorld)
      w.items[sIdx].friction = bestFric
      w.items[sIdx].bounce = bn
      const sc = scoreWorldAll(w)
      if (sc && sc.meanRms < bestJoint.meanRms - 0.002) {
        bestJoint = sc
        bestBounce = bn
        bestKind = 'per_surface_contact'
        bestLocalFields = []
        bestSurfaceOverrides = [{ index: sIdx, name: baseItem.name, friction: bestFric, bounce: bestBounce }]
        bestSummary = `Surface "${baseItem.name}" friction=${bestFric.toFixed(2)}, bounce=${bestBounce.toFixed(2)}`
      }
    }
  }

  // B3. If smooth localized force & per-surface friction/bounce still leave a large residual,
  //     check for an unmodeled solid obstacle / collision discontinuity (e.g. invisible baffle or shifted obstacle)!
  let bestStructure = null
  const hardLimit = Math.max(0.085, noiseFloor * 3.8)
  if (bestJoint.meanRms > hardLimit && localBudget.canRun(obsList.length * 4, localBudget.safetyReserveMs(obsList.length * 4))) {
    const struct = discoverUnmodeledStructure({
      baseWorld: baseFittedWorld,
      actorIndex,
      observations: obsList,
      assets,
      budget: localBudget,
    })
    if (struct.discovered && struct.rmsM < bestJoint.meanRms * 0.75) {
      bestJoint = { world: struct.bestWorld, meanRms: struct.rmsM, perObs: struct.perObsRmsM, paths: bestJoint.paths, hits: bestJoint.hits }
      bestKind = struct.kind
      bestLocalFields = []
      bestSurfaceOverrides = []
      bestStructure = struct.structure
      bestSummary = struct.summary
    }
  }

  const discovered = bestJoint.meanRms <= Math.max(hardLimit, bestStructure ? 0.095 : 0)
  return {
    modelKind: bestKind,
    discovered,
    bestWorld: bestJoint.world,
    bestParams: u1.bestFit.params,
    localFields: bestLocalFields,
    surfaceOverrides: bestSurfaceOverrides,
    discoveredStructure: bestStructure,
    jointRmsM: bestJoint.meanRms,
    perObsRmsM: bestJoint.perObs,
    summary: bestSummary,
    identifiability: u1.identifiability,
    ensembleVariants: [
      {
        id: `joint_${bestKind}`,
        label: `Joint fit (${bestSummary})`,
        category: bestKind,
        assumption: bestStructure?.caveat || `Fits all ${obsList.length} observations jointly (RMS ${(bestJoint.meanRms * 100).toFixed(1)} cm).`,
        params: u1.bestFit.params,
        localFields: bestLocalFields,
        world: bestJoint.world,
      },
    ],
    budgetSnapshot: localBudget.snapshot(),
  }
}

// 5. Complete Decision-Theoretic Active Observation Planner:
//    Given current world, goal, and observations (1 or more):
//      1. Jointly fits all observations (uniform + localized zone / per-surface contact when 2+ obs).
//      2. Plans a candidate trajectory on the fitted world and analyzes observation coverage/extrapolation.
//      3. Builds consistent spatial & contact extrapolation hypotheses (always including no missing mechanism).
//      4. First searches for a COMMON ROBUST ACTION across all consistent hypotheses:
//           - If found -> returns decision: 'act_now' (don't waste user's time!).
//      5. Otherwise ranks feasible 2nd probes (including direct retry + targeted extrapolation probes +
//         fixed probes) by expected decision-error reduction after measurement noise & probe cost!
export async function evaluateActiveObservationPlan({
  world,
  actorIndex,
  goalText,
  observations = [],
  seconds = 4,
  assets = new Map(),
  budget = null,
  seedVel = null,
}) {
  const localBudget = budget || new SimulationBudget({ maxSims: 220, maxWallMs: 3000 })
  const obsList = observations.map(o => (o.digest ? o : validateObservationRecording(o)))

  // 1. Fit current observations jointly with disciplined sub-budget (leaving full headroom for 2nd probe + replan!)
  let fitResult = null
  let fittedWorld = structuredClone(world)
  if (obsList.length) {
    const fitCap = obsList.length >= 2
      ? Math.min(115, Math.floor(localBudget.remainingSims() * 0.62))
      : Math.min(34, Math.max(8, Math.floor(localBudget.remainingSims() * 0.25)))
    const fitWall = obsList.length >= 2
      ? Math.max(0, localBudget.remainingMs() * 0.60)
      : Math.max(0, localBudget.remainingMs() * 0.30)
    const fitSub = new SimulationBudget({ maxSims: fitCap, maxWallMs: fitWall, nowFn: localBudget.nowFn })
    fitResult = fitJointObservations({
      baseWorld: world,
      actorIndex,
      observations: obsList,
      assets,
      budget: fitSub,
    })
    localBudget.record('discovery', fitSub.simsUsed)
    if (fitResult.discovered) fittedWorld = fitResult.bestWorld
  }

  // 2. Plan a baseline action on the fitted world (fast ballistic + residual search; stops early on first pass!)
  const baseSearch = await searchAcrossSurvivingWorlds({
    baseWorld: fittedWorld,
    survivingVariants: [{ id: 'fitted_base', label: 'Current fit', world: fittedWorld }],
    actorIndex,
    goalText,
    seconds,
    assets,
    budget: 34,
    simBudget: localBudget,
    seedCandidates: seedVel ? [{ vel: seedVel }] : [],
    yieldEvery: 0,
  })
  const baseActionVel = baseSearch.best?.vel || seedVel || [3.0, 2.5, 0]
  const basePrep = RapierFuturesBackend.prepareWorld(fittedWorld, actorIndex, goalText, assets)
  const basePlanRow = RapierFuturesBackend.replayCandidate(basePrep, [{ type: 'launch', tick: 0, vel: baseActionVel }], seconds)

  // 3. Analyze observation coverage & extrapolation along the planned route
  const coverage = analyzeObservationCoverage({
    world: fittedWorld,
    actorIndex,
    planRow: basePlanRow,
    observations: obsList,
    assets,
  })

  // 4. Build observation-consistent extrapolation hypotheses (spatial + untouched contact surfaces + baseline)
  const hypotheses = buildExtrapolationHypotheses({
    fittedWorld,
    actorIndex,
    coverage,
    observations: obsList,
    assets,
    budget: localBudget,
  })

  // Evaluate the baseline action across all consistent hypotheses to see if ANY alternative breaks it!
  const hypPrepared = hypotheses.map(h => ({
    ...h,
    prepared: RapierFuturesBackend.prepareWorld(h.world, actorIndex, goalText, assets),
  }))
  const basePerHyp = []
  for (const hp of hypPrepared) {
    if (!localBudget.canRun(1, localBudget.safetyReserveMs(1))) break
    localBudget.record('replan', 1)
    const row = RapierFuturesBackend.previewBatch(hp.prepared, [{ id: 1, vel: baseActionVel }], seconds)[0]
    basePerHyp.push({
      id: hp.id,
      label: hp.label,
      category: hp.category,
      pass: Boolean(row.score?.pass),
      loss: round4(row.score?.loss ?? 99),
    })
  }
  const allPassBaseline = basePerHyp.length === hypPrepared.length && basePerHyp.every(x => x.pass)

  // If the baseline action already passes ALL consistent hypotheses -> Act immediately!
  if (allPassBaseline) {
    return {
      decision: 'act_now',
      secondProbeNeeded: false,
      recommendedVel: baseActionVel,
      reason: `Action [${baseActionVel.join(', ')}] succeeds across all ${hypPrepared.length} observation-consistent models (no additional observation needed).`,
      fitResult,
      coverage,
      hypotheses: basePerHyp,
      commonRobustResult: { vel: baseActionVel, passCount: hypPrepared.length, totalCount: hypPrepared.length },
      recommendedProbe: null,
      directRetryComparison: null,
      budgetSnapshot: localBudget.snapshot(),
    }
  }

  // 5. Try to find a COMMON ROBUST ACTION across consistent hypotheses within a disciplined sub-budget!
  //    Never starve subsequent probe selection, Obs 2 joint fitting, or final replanning!
  const commonHyps = hypotheses.slice(0, 5)
  const commonSub = new SimulationBudget({
    maxSims: Math.min(24, Math.max(0, Math.floor(localBudget.remainingSims() * 0.16))),
    maxWallMs: Math.min(70, Math.max(0, localBudget.remainingMs() * 0.20)),
    nowFn: localBudget.nowFn,
  })
  const commonSearch = commonSub.maxSims >= commonHyps.length
    ? await searchAcrossSurvivingWorlds({
      baseWorld: fittedWorld,
      survivingVariants: commonHyps,
      actorIndex,
      goalText,
      seconds,
      assets,
      budget: 6,
      simBudget: commonSub,
      seedCandidates: [{ vel: baseActionVel }],
      yieldEvery: 0,
    })
    : { best: null, nativeSimsUsed: 0 }
  localBudget.record('replan', commonSub.simsUsed)
  if (commonSearch.best?.survivesAll) {
    // Verify against any remaining hypotheses beyond slice(0,5) before claiming universal!
    let passesRemaining = true
    for (const extraHp of hypPrepared.slice(5)) {
      if (!localBudget.canRun(1, localBudget.safetyReserveMs(1))) { passesRemaining = false; break }
      localBudget.record('replan', 1)
      const row = RapierFuturesBackend.previewBatch(extraHp.prepared, [{ id: 1, vel: commonSearch.best.vel }], seconds)[0]
      if (!row.score?.pass) { passesRemaining = false; break }
    }
    if (passesRemaining) {
      return {
        decision: 'act_now',
        secondProbeNeeded: false,
        recommendedVel: commonSearch.best.vel,
        reason: `Found a common robust action [${commonSearch.best.vel.join(', ')}] that succeeds across all ${hypotheses.length} consistent explanations — no second recording needed.`,
        fitResult,
        coverage,
        hypotheses: commonSearch.best.perVariant,
        commonRobustResult: commonSearch.best,
        recommendedProbe: null,
        directRetryComparison: null,
        budgetSnapshot: localBudget.snapshot(),
      }
    }
  }

  // 6. No common safe action found within budget -> Rank feasible second probes by expected decision-error reduction!
  //    Always include: direct retry of intended action, targeted extrapolation probes entering the unobserved
  //    region / touching untouched surfaces, plus a halfway probe.
  const noiseThresholdM = Math.max(0.035, ...(obsList.map(o => (o.noiseM || 0.012) * 3.0)))
  const probeSec = Math.min(2.2, seconds)
  const v = baseActionVel
  const probeCandidates = [
    { id: 'direct_retry', label: 'Direct retry of intended action', kind: 'retry', vel: clampToFeasibleLaunch(v) },
    { id: 'targeted_93', label: 'Targeted downstream probe (93% planned speed)', kind: 'targeted', vel: clampToFeasibleLaunch([v[0] * 0.93, v[1] * 0.93, v[2] * 0.93]) },
    { id: 'targeted_105', label: 'Extended-reach probe (105% speed, flatter arc)', kind: 'targeted', vel: clampToFeasibleLaunch([v[0] * 1.05, Math.max(0.15, v[1] * 0.85), v[2] * 1.05]) },
    { id: 'halfway_50', label: 'Fixed halfway probe (50% speed)', kind: 'fixed', vel: clampToFeasibleLaunch([v[0] * 0.5, Math.max(0, v[1] * 0.5), v[2] * 0.5]) },
  ]
  // If there is an untouched contact surface, also add a direct low-slide/contact probe aimed at that surface!
  if (coverage.unobservedContacts.length) {
    const uc = coverage.unobservedContacts.find(c => !/zone|goal|target/i.test(c.name)) || coverage.unobservedContacts[0]
    const surfObj = fittedWorld.items[uc.index]
    const actObj = fittedWorld.items[actorIndex]
    if (surfObj && actObj) {
      const dx = surfObj.pos[0] - actObj.pos[0]
      const dz = surfObj.pos[2] - actObj.pos[2]
      const dist = Math.max(0.5, Math.hypot(dx, dz))
      const spd = clamp(dist * 0.9, 2.5, 9.0)
      probeCandidates.push({
        id: 'surface_probe',
        label: `Surface contact probe across ${uc.name}`,
        kind: 'contact',
        vel: clampToFeasibleLaunch([(dx / dist) * spd, 0, (dz / dist) * spd]),
      })
    }
  }

  // Score each probe across a balanced set of conflicting hypotheses (always including BOTH spatial AND contact alternatives!)
  const spatialHyps = hypPrepared.filter(h => h.category === 'spatial_extrapolation').slice(0, 2)
  const contactHyps = hypPrepared.filter(h => h.category === 'contact_extrapolation').slice(0, 2)
  const conflictHyps = [hypPrepared[0], ...contactHyps, ...spatialHyps].slice(0, 4)
  const scoredProbes = []
  for (const pc of probeCandidates) {
    if (!localBudget.canRun(conflictHyps.length, localBudget.safetyReserveMs(conflictHyps.length))) break
    const paths = new Map()
    for (const hp of conflictHyps) {
      localBudget.record('probeSelect', 1)
      const row = RapierFuturesBackend.previewBatch(hp.prepared, [{ id: 1, vel: pc.vel }], probeSec)[0]
      paths.set(hp.id, row.path)
    }
    const basePath = paths.get(conflictHyps[0].id)
    let resolvedCount = 0
    let sumSep = 0
    let maxSep = 0
    for (let i = 1; i < conflictHyps.length; i++) {
      const d = deviation(basePath, paths.get(conflictHyps[i].id))
      sumSep += d
      if (d > maxSep) maxSep = d
      if (d >= noiseThresholdM) resolvedCount += 1
    }
    const denom = Math.max(1, conflictHyps.length - 1)
    const expectedReduction = round4(resolvedCount / denom)
    const meanSepM = round4(sumSep / denom)
    // Prefer non-risky targeted probes slightly over direct retry only when equal, or pick strictly higher decision reduction
    const utility = expectedReduction * 2.0 + Math.min(0.8, meanSepM) - (pc.kind === 'retry' ? 0.01 : 0)
    scoredProbes.push({
      ...pc,
      probeSec,
      expectedDecisionReduction: expectedReduction,
      meanSepM,
      maxSepM: round4(maxSep),
      utility: round4(utility),
      predictedPaths: Object.fromEntries([...paths.entries()].map(([k, p]) => [k, Array.from(p.slice(0, 63), round3)])),
    })
  }

  scoredProbes.sort((a, b) => b.utility - a.utility)
  const bestProbe = scoredProbes[0] || null
  const directRetry = scoredProbes.find(p => p.id === 'direct_retry') || null
  const canSeparate = Boolean(bestProbe && bestProbe.maxSepM >= noiseThresholdM)

  const basePassCount = basePerHyp.filter(x => x.pass).length
  const commonBeatsBase = Boolean(
    commonSearch.best &&
    commonSearch.best.passCount >= basePassCount &&
    commonSearch.best.perVariant?.[0]?.pass
  )
  const chosenVel = commonBeatsBase ? commonSearch.best.vel : baseActionVel

  return {
    decision: canSeparate ? 'ask_second_probe' : 'unresolvable_by_probe',
    secondProbeNeeded: canSeparate,
    recommendedVel: chosenVel,
    reason: canSeparate
      ? `No common solution found within budget (${commonSearch.best?.passCount ?? 0}/${hypotheses.length} models pass). ${coverage.plainExplanation} Probe "${bestProbe.label}" resolves ${Math.round(bestProbe.expectedDecisionReduction * 100)}% of conflicting alternatives (avg ${(bestProbe.meanSepM * 100).toFixed(1)} cm separation, threshold ${(noiseThresholdM * 100).toFixed(1)} cm).`
      : `Remaining alternatives disagree, and no tested feasible probe separates them above measurement noise (${(noiseThresholdM * 100).toFixed(1)} cm).`,
    fitResult,
    coverage,
    hypotheses: commonSearch.best?.perVariant || basePerHyp,
    commonRobustResult: commonSearch.best || null,
    recommendedProbe: bestProbe,
    directRetryComparison: directRetry,
    allScoredProbes: scoredProbes,
    budgetSnapshot: localBudget.snapshot(),
  }
}
