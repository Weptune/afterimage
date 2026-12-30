// Pillar 1: Impulse / Contact-Discontinuity & Unmodeled Obstacle Discovery.
//
// Smooth force-field estimators fail catastrophically when a recorded trajectory bounces off an
// unmodeled solid object (e.g. a hidden glass wall, invisible baffle, or shifted obstacle).
// This module detects unexplained velocity discontinuities (impulses where the simulator predicts
// free flight), reconstructs the surface contact point, outward normal, and restitution, and tests:
//   (a) Shifted existing static obstacle (if a nearby static object aligns with the impact), and
//   (b) A bounded Inferred Barrier oriented perpendicular to the recovered normal.
//
// All simulations draw strictly from the caller's shared SimulationBudget.

import { RapierFuturesBackend } from './futures-backend.js'
import { SimulationBudget } from './futures-budget.js'
import { scoreTrajectoryAgainstObservation, validateObservationRecording } from './futures-evidence.js'
import { EPISTEMIC_LABELS } from './futures-store.js'

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
const round3 = x => Number(x.toFixed(3))
const round4 = x => Number(x.toFixed(4))

function samplePath30Hz(path, timeSec) {
  const nPts = Math.floor(path.length / 3)
  if (!nPts) return [0, 0, 0]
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

// Compute half-extent of an oriented box item along unit direction nHat (matching Three.js XYZ Euler order).
function orientedBoxHalfAlong(item, nHat) {
  const [hx, hy, hz] = (item.size || [0.4, 0.4, 0.4]).map(s => Number(s || 0.4) * 0.5)
  const [rx, ry, rz] = (item.rot || [0, 0, 0]).map(d => (Number(d || 0) * Math.PI) / 180)
  const cx = Math.cos(rx), sx = Math.sin(rx)
  const cy = Math.cos(ry), sy = Math.sin(ry)
  const cz = Math.cos(rz), sz = Math.sin(rz)
  // Columns of R = Rx * Ry * Rz are the world-space local box axes (ex, ey, ez)
  const ex = [cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz]
  const ey = [-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz]
  const ez = [sy, -sx * cy, cx * cy]
  const d0 = Math.abs(ex[0] * nHat[0] + ex[1] * nHat[1] + ex[2] * nHat[2])
  const d1 = Math.abs(ey[0] * nHat[0] + ey[1] * nHat[1] + ey[2] * nHat[2])
  const d2 = Math.abs(ez[0] * nHat[0] + ez[1] * nHat[1] + ez[2] * nHat[2])
  return d0 * hx + d1 * hy + d2 * hz
}

// Convert a unit outward normal nHat into XYZ Euler angles (degrees) such that a box's local +X axis
// aligns with nHat. Matches Three.js / Rapier XYZ Euler convention.
export function normalToEulerDeg(nHat) {
  const [nx, ny, nz] = nHat
  const horiz = Math.hypot(nx, nz)
  if (horiz < 1e-4) {
    // Purely vertical normal (+Y or -Y)
    return [0, 0, ny >= 0 ? 90 : -90]
  }
  // Ry(yaw) * Rz(pitch) applied to [1,0,0] gives [cos(pitch)*cos(yaw), sin(pitch), -cos(pitch)*sin(yaw)]
  // Wait: Three.js default Euler is XYZ: Rx * Ry * Rz * [1,0,0] = [cy*cz, cx*sz + sx*sy*cz, sx*sz - cx*sy*cz]
  // With rx = 0: [cos(ry)*cos(rz), sin(rz), -sin(ry)*cos(rz)]!
  const rz = Math.asin(clamp(ny, -1, 1))
  const ry = Math.atan2(-nz, nx)
  return [0, round3(ry * 180 / Math.PI), round3(rz * 180 / Math.PI)]
}

// Check whether an observed ball center position is already touching any existing static collider in `world`.
// Prevents smooth wind drift along a known wall from being mistaken for an unmodeled obstacle!
function isTouchingExistingStaticBody(world, actorIndex, pos, actorR, margin = 0.12) {
  for (let i = 0; i < world.items.length; i++) {
    const o = world.items[i]
    if (!o || o.dynamic || i === actorIndex) continue
    const hx = orientedBoxHalfAlong(o, [1, 0, 0]) + actorR + margin
    const hy = orientedBoxHalfAlong(o, [0, 1, 0]) + actorR + margin
    const hz = orientedBoxHalfAlong(o, [0, 0, 1]) + actorR + margin
    if (
      Math.abs(pos[0] - o.pos[0]) <= hx &&
      Math.abs(pos[1] - o.pos[1]) <= hy &&
      Math.abs(pos[2] - o.pos[2]) <= hz
    ) {
      return true
    }
  }
  return false
}

// Detect sharp unexplained velocity discontinuities (impulses) between observed motion and simulator prediction.
export function detectUnmodeledImpulses(obs, simRow, world, actorIndex) {
  const rec = obs.digest ? obs : validateObservationRecording(obs)
  const actor = world.items[actorIndex]
  const actorR = actor ? Math.max(...(actor.size || [0.3, 0.3, 0.3])) * 0.5 : 0.15
  const gY = -(world.gravity ?? 9.81)

  const valid = []
  for (let i = 0; i < rec.timestampsSec.length; i++) {
    if (rec.positions[i]) valid.push({ i, t: rec.timestampsSec[i], p: rec.positions[i] })
  }
  if (valid.length < 5) return []

  const simPath = simRow?.path || new Float32Array(0)
  const simHits = simRow?.hits || []

  // Step 1: Compute per-frame residual velocity jumps relative to predicted simulator motion
  const jumps = []
  for (let k = 1; k < valid.length - 1; k++) {
    const dt1 = valid[k].t - valid[k - 1].t
    const dt2 = valid[k + 1].t - valid[k].t
    if (dt1 < 0.008 || dt2 < 0.008 || dt1 > 0.16 || dt2 > 0.16) continue
    const p0 = valid[k - 1].p, p1 = valid[k].p, p2 = valid[k + 1].p
    const vObs1 = [(p1[0] - p0[0]) / dt1, (p1[1] - p0[1]) / dt1, (p1[2] - p0[2]) / dt1]
    const vObs2 = [(p2[0] - p1[0]) / dt2, (p2[1] - p1[1]) / dt2, (p2[2] - p1[2]) / dt2]

    const s0 = samplePath30Hz(simPath, valid[k - 1].t)
    const s1 = samplePath30Hz(simPath, valid[k].t)
    const s2 = samplePath30Hz(simPath, valid[k + 1].t)
    const vSim1 = [(s1[0] - s0[0]) / dt1, (s1[1] - s0[1]) / dt1, (s1[2] - s0[2]) / dt1]
    const vSim2 = [(s2[0] - s1[0]) / dt2, (s2[1] - s1[1]) / dt2, (s2[2] - s1[2]) / dt2]

    const dvRes = [
      (vObs2[0] - vObs1[0]) - (vSim2[0] - vSim1[0]),
      (vObs2[1] - vObs1[1]) - (vSim2[1] - vSim1[1]),
      (vObs2[2] - vObs1[2]) - (vSim2[2] - vSim1[2]),
    ]
    const mag = Math.hypot(dvRes[0], dvRes[1], dvRes[2])
    jumps.push({ k, t: valid[k].t, p: p1, mag, dvRes })
  }
  if (!jumps.length) return []

  const sortedMags = jumps.map(j => j.mag).sort((a, b) => a - b)
  const medMag = sortedMags[Math.floor(sortedMags.length / 2)] || 0.05

  // Step 2: Find local impulse peaks that stand out sharply above smooth motion/noise
  const candidates = []
  for (let idx = 0; idx < jumps.length; idx++) {
    const j = jumps[idx]
    if (j.mag < Math.max(1.05, medMag * 4.5)) continue
    const prevMag = idx > 0 ? jumps[idx - 1].mag : 0
    const nextMag = idx + 1 < jumps.length ? jumps[idx + 1].mag : 0
    if (j.mag < prevMag || j.mag < nextMag) continue

    // Check if the simulator ALREADY predicted a contact at this exact time & location
    const simHadHitHere = simHits.some(h => Math.abs((h[1] || 0) - j.t) < 0.07)
    const simPosAtT = samplePath30Hz(simPath, j.t)
    const posErrAtT = Math.hypot(j.p[0] - simPosAtT[0], j.p[1] - simPosAtT[1], j.p[2] - simPosAtT[2])
    if (simHadHitHere && posErrAtT < 0.15) continue

    // Average 2 pre-impact and 2 post-impact velocity segments to denoise normal & restitution
    const k = j.k
    const preIdx = Math.max(0, k - 2)
    const postIdx = Math.min(valid.length - 1, k + 2)
    const dtPre = valid[k].t - valid[preIdx].t
    const dtPost = valid[postIdx].t - valid[k].t
    if (dtPre < 0.01 || dtPost < 0.01) continue

    const vIn = [
      (valid[k].p[0] - valid[preIdx].p[0]) / dtPre,
      (valid[k].p[1] - valid[preIdx].p[1]) / dtPre,
      (valid[k].p[2] - valid[preIdx].p[2]) / dtPre,
    ]
    const vOut = [
      (valid[postIdx].p[0] - valid[k].p[0]) / dtPost,
      (valid[postIdx].p[1] - valid[k].p[1]) / dtPost,
      (valid[postIdx].p[2] - valid[k].p[2]) / dtPost,
    ]
    const dtSpan = 0.5 * (dtPre + dtPost)
    const dvNet = [
      vOut[0] - vIn[0],
      vOut[1] - vIn[1] - gY * dtSpan,
      vOut[2] - vIn[2],
    ]
    const dvNorm = Math.hypot(dvNet[0], dvNet[1], dvNet[2])
    if (dvNorm < 1.1) continue

    const nHat = [dvNet[0] / dvNorm, dvNet[1] / dvNorm, dvNet[2] / dvNorm]
    const vnIn = vIn[0] * nHat[0] + vIn[1] * nHat[1] + vIn[2] * nHat[2]
    const vnOut = vOut[0] * nHat[0] + vOut[1] * nHat[1] + vOut[2] * nHat[2]
    if (vnIn >= -0.35) continue // Not an incoming collision against nHat

    // Ignore ordinary ground/floor bounces (upward normal near y = actorR, even when floor friction tilts nHat slightly)
    if (world.floor !== false && j.p[1] <= actorR + 0.28 && nHat[1] > 0.65 && vIn[1] < -0.3) continue
    // Ignore collisions that actually occur right on the surface of an already-modeled static object (e.g. wind-drifted hit on known wall)
    if (isTouchingExistingStaticBody(world, actorIndex, j.p, actorR)) continue

    const restitution = clamp(vnOut / Math.max(0.2, -vnIn), 0.1, 0.96)
    const contactPoint = [
      round3(j.p[0] - actorR * nHat[0]),
      round3(j.p[1] - actorR * nHat[1]),
      round3(j.p[2] - actorR * nHat[2]),
    ]
    candidates.push({
      timeSec: round4(j.t),
      actorPos: j.p.map(round3),
      contactPoint,
      normal: nHat.map(round4),
      impulseMag: round3(dvNorm),
      vIn: vIn.map(round3),
      vOut: vOut.map(round3),
      estimatedBounce: round3(restitution),
      peakToMedianRatio: round3(j.mag / Math.max(0.01, medMag)),
    })
  }

  // Sort chronologically (earliest unexplained collision is the causal root of all downstream divergence!)
  candidates.sort((a, b) => a.timeSec - b.timeSec)
  return candidates
}

// Build a candidate world with a reconstructed bounded solid barrier at the inferred impact plane.
export function buildWorldWithInferredBarrier(baseWorld, impact, {
  normalOffset = 0,
  bounce = null,
  friction = 0.4,
  thickness = 0.28,
  height = null,
  width = 1.4,
  id = 'inferred-obstacle-1',
  name = 'Inferred Barrier',
} = {}) {
  const w = structuredClone(baseWorld)
  const n = impact.normal
  const pSurf = [
    impact.contactPoint[0] + normalOffset * n[0],
    impact.contactPoint[1] + normalOffset * n[1],
    impact.contactPoint[2] + normalOffset * n[2],
  ]
  const barH = height ?? clamp(pSurf[1] + 0.95, 1.5, 2.35)
  const center = [
    round3(pSurf[0] - (thickness * 0.5) * n[0]),
    round3(Math.max(barH * 0.5, pSurf[1] - (thickness * 0.5) * n[1])),
    round3(pSurf[2] - (thickness * 0.5) * n[2]),
  ]
  // For predominantly vertical barriers (|ny| < 0.45), snap pitch to 0 so the barrier sits upright cleanly on the floor
  const uprightN = Math.abs(n[1]) < 0.45
    ? (() => { const h = Math.max(1e-4, Math.hypot(n[0], n[2])); return [n[0] / h, 0, n[2] / h] })()
    : n
  const rot = normalToEulerDeg(uprightN)
  const item = {
    id,
    name,
    kind: 'Box',
    pos: center,
    size: [round3(thickness), round3(barH), round3(width)],
    rot,
    vel: [0, 0, 0],
    spin: [0, 0, 0],
    color: '#e67e22',
    dynamic: false,
    mass: 1,
    friction: round3(friction),
    bounce: round3(bounce ?? impact.estimatedBounce ?? 0.65),
    drag: 0,
    inferred: true,
    epistemicLabel: EPISTEMIC_LABELS.INFERRED,
  }
  w.items = w.items.filter(o => o.id !== id)
  w.items.push(item)
  return { world: w, barrier: item }
}

// Discover an unmodeled solid obstacle OR shifted existing static obstacle from observations.
// Strictly honors the caller's SimulationBudget and returns discovered=true ONLY if the reconstructed
// structure reduces multi-observation RMS substantially and fits within the acceptance threshold.
export function discoverUnmodeledStructure({
  baseWorld,
  actorIndex,
  observations,
  assets = new Map(),
  budget = null,
}) {
  const localBudget = budget || new SimulationBudget({ maxSims: 48, maxWallMs: 800 })
  const obsList = observations.map(o => (o.digest ? o : validateObservationRecording(o)))
  if (!obsList.length) {
    return { discovered: false, kind: 'none', reason: 'No observations supplied.', budgetSnapshot: localBudget.snapshot() }
  }
  const noiseFloor = Math.max(0.018, ...obsList.map(o => (o.noiseM || 0.012) * 2.5))

  const scoreAll = w => {
    if (!localBudget.canRun(obsList.length, localBudget.safetyReserveMs(obsList.length))) return null
    const prep = RapierFuturesBackend.prepareWorld(w, actorIndex, '', assets)
    const perObs = []
    const rows = []
    for (const obs of obsList) {
      localBudget.record('discovery', 1)
      const row = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel: obs.launchVel }], Math.max(1, Math.ceil(obs.durationSec)))[0]
      rows.push(row)
      perObs.push(scoreTrajectoryAgainstObservation(row.path, obs).rmsM)
    }
    const meanRms = round4(perObs.reduce((a, b) => a + b, 0) / perObs.length)
    return { world: w, meanRms, perObs, rows }
  }

  const baseEval = scoreAll(baseWorld)
  if (!baseEval) {
    return { discovered: false, kind: 'none', reason: 'Insufficient budget for structural check.', budgetSnapshot: localBudget.snapshot() }
  }

  // Scan every observation for the strongest unmodeled impulse peak
  let primaryImpact = null
  let impactObsIndex = -1
  for (let i = 0; i < obsList.length; i++) {
    const imps = detectUnmodeledImpulses(obsList[i], baseEval.rows[i], baseWorld, actorIndex)
    if (imps.length) {
      if (!primaryImpact || imps[0].impulseMag > primaryImpact.impulseMag) {
        primaryImpact = imps[0]
        impactObsIndex = i
      }
    }
  }

  if (!primaryImpact) {
    return {
      discovered: false,
      kind: 'none',
      baseRmsM: baseEval.meanRms,
      reason: 'No unexplained collision impulse detected in observations.',
      budgetSnapshot: localBudget.snapshot(),
    }
  }

  let best = {
    kind: 'none',
    world: baseWorld,
    rmsM: baseEval.meanRms,
    perObsRmsM: baseEval.perObs,
    structure: null,
    summary: 'Nominal geometry',
  }

  // Candidate A: Check if shifting an existing nearby static obstacle explains the impact!
  const nRaw = primaryImpact.normal
  const nHorizLen = Math.hypot(nRaw[0], nRaw[2])
  const nShift = (Math.abs(nRaw[1]) < 0.55 && nHorizLen > 0.2)
    ? [nRaw[0] / nHorizLen, 0, nRaw[2] / nHorizLen]
    : nRaw
  const pC = primaryImpact.contactPoint
  for (let idx = 0; idx < baseWorld.items.length; idx++) {
    const item = baseWorld.items[idx]
    if (item.dynamic || idx === actorIndex || /target|goal|zone|bowl|floor|ground/i.test(item.name || '')) continue
    const dx = pC[0] - item.pos[0], dy = pC[1] - item.pos[1], dz = pC[2] - item.pos[2]
    const dist = Math.hypot(dx, dy, dz)
    if (dist > 1.8) continue
    // Project shift onto surface shift axis (horizontal for upright obstacles!) so it stays grounded
    const proj = dx * nShift[0] + dy * nShift[1] + dz * nShift[2]
    const halfAlongN = orientedBoxHalfAlong(item, nShift)
    let bestExtra = null
    for (const extra of [0, -0.06, 0.06, -0.12, 0.12, -0.20, 0.20, -0.30, 0.30]) {
      if (!localBudget.canRun(obsList.length, localBudget.safetyReserveMs(obsList.length))) break
      const w = structuredClone(baseWorld)
      const shift = proj - halfAlongN + extra
      w.items[idx].pos = [
        round3(item.pos[0] + shift * nShift[0]),
        round3(item.pos[1] + shift * nShift[1]),
        round3(item.pos[2] + shift * nShift[2]),
      ]
      const ev = scoreAll(w)
      if (ev && ev.meanRms < best.rmsM - 0.005) {
        bestExtra = extra
        best = {
          kind: 'shifted_obstacle',
          world: w,
          rmsM: ev.meanRms,
          perObsRmsM: ev.perObs,
          structure: {
            type: 'shifted_obstacle',
            itemId: item.id,
            itemName: item.name,
            oldPos: [...item.pos],
            newPos: [...w.items[idx].pos],
            impact: primaryImpact,
          },
          summary: `Shifted "${item.name}" by ${(Math.abs(shift) * 100).toFixed(0)} cm along impact normal (RMS ${(ev.meanRms * 100).toFixed(1)} cm)`,
        }
      }
    }
    if (bestExtra !== null) {
      for (const step of [0.05, 0.025, 0.012, 0.005]) {
        if (best.rmsM <= noiseFloor * 0.8 || !localBudget.canRun(obsList.length * 2, localBudget.safetyReserveMs(obsList.length * 2))) break
        for (const sgn of [-1, 1]) {
          const tryExtra = bestExtra + sgn * step
          const w = structuredClone(baseWorld)
          const shift = proj - halfAlongN + tryExtra
          w.items[idx].pos = [
            round3(item.pos[0] + shift * nShift[0]),
            round3(item.pos[1] + shift * nShift[1]),
            round3(item.pos[2] + shift * nShift[2]),
          ]
          const ev = scoreAll(w)
          if (ev && ev.meanRms < best.rmsM - 0.002) {
            bestExtra = tryExtra
            best = {
              kind: 'shifted_obstacle',
              world: w,
              rmsM: ev.meanRms,
              perObsRmsM: ev.perObs,
              structure: {
                type: 'shifted_obstacle',
                itemId: item.id,
                itemName: item.name,
                oldPos: [...item.pos],
                newPos: [...w.items[idx].pos],
                impact: primaryImpact,
              },
              summary: `Shifted "${item.name}" by ${(Math.abs(shift) * 100).toFixed(0)} cm along impact normal (RMS ${(ev.meanRms * 100).toFixed(1)} cm)`,
            }
            break
          }
        }
      }
    }
  }

  // Occam's razor: if shifting an existing obstacle already explains the observation cleanly, don't invent a duplicate barrier!
  if (best.kind === 'shifted_obstacle' && best.rmsM <= Math.max(0.05, noiseFloor * 2.4)) {
    const improvementRatio = baseEval.meanRms > 1e-4 ? (baseEval.meanRms - best.rmsM) / baseEval.meanRms : 0
    return {
      discovered: true,
      kind: 'shifted_obstacle',
      epistemicLabel: EPISTEMIC_LABELS.INFERRED,
      baseRmsM: baseEval.meanRms,
      rmsM: best.rmsM,
      perObsRmsM: best.perObsRmsM,
      improvementRatio: round4(improvementRatio),
      impact: primaryImpact,
      impactObsIndex,
      bestWorld: best.world,
      structure: best.structure,
      summary: best.summary,
      budgetSnapshot: localBudget.snapshot(),
    }
  }

  // Candidate B: Reconstruct a new bounded Inferred Barrier at the impact plane & jointly refine (offset, bounce)
  // Alternating coordinate refinement breaks offset/bounce coupling on multi-bounce trajectories!
  let bestOffset = 0
  let bestBounce = clamp(primaryImpact.estimatedBounce, 0.2, 0.92)
  const tryBarrier = (off, bnc) => {
    if (!localBudget.canRun(obsList.length, localBudget.safetyReserveMs(obsList.length))) return false
    const cand = buildWorldWithInferredBarrier(baseWorld, primaryImpact, { normalOffset: off, bounce: bnc })
    const ev = scoreAll(cand.world)
    if (ev && ev.meanRms < best.rmsM - 0.002) {
      bestOffset = round3(off)
      bestBounce = round3(bnc)
      best = {
        kind: 'unmodeled_obstacle',
        world: cand.world,
        rmsM: ev.meanRms,
        perObsRmsM: ev.perObs,
        structure: {
          type: 'unmodeled_obstacle',
          barrier: cand.barrier,
          impact: primaryImpact,
          normalOffset: bestOffset,
          caveat: 'Width and height beyond the observed contact patch are bounded estimates (not directly observed).',
        },
        summary: `Inferred Barrier at [${cand.barrier.pos.join(', ')}] (bounce ${bestBounce.toFixed(2)}, RMS ${(ev.meanRms * 100).toFixed(1)} cm)`,
      }
      return true
    }
    return false
  }

  // Coarse sweep on offset, then bounce, then alternating coordinate polish!
  for (const off of [0, -0.06, 0.06, -0.14, 0.14, -0.22]) {
    if (best.rmsM <= noiseFloor * 0.8) break
    tryBarrier(off, bestBounce)
  }
  for (const [dOff, dBnc] of [[0.06, 0.25], [0.025, 0.12], [0.01, 0.06]]) {
    if (best.rmsM <= noiseFloor * 0.7 || !localBudget.canRun(obsList.length * 2, localBudget.safetyReserveMs(obsList.length * 2))) break
    for (const bTry of [clamp(bestBounce + dBnc, 0.08, 0.96), clamp(bestBounce - dBnc, 0.08, 0.96)]) {
      if (Math.abs(bTry - bestBounce) > 0.01 && tryBarrier(bestOffset, bTry)) break
    }
    for (const oTry of [bestOffset - dOff, bestOffset + dOff]) {
      if (tryBarrier(oTry, bestBounce)) break
    }
  }

  const improvementRatio = baseEval.meanRms > 1e-4 ? (baseEval.meanRms - best.rmsM) / baseEval.meanRms : 0
  const acceptLimit = Math.max(0.095, noiseFloor * 4.5)
  const discovered = best.kind !== 'none' && best.rmsM <= acceptLimit && improvementRatio >= 0.45

  return {
    discovered,
    kind: discovered ? best.kind : 'none',
    epistemicLabel: EPISTEMIC_LABELS.INFERRED,
    baseRmsM: baseEval.meanRms,
    rmsM: best.rmsM,
    perObsRmsM: best.perObsRmsM,
    improvementRatio: round4(improvementRatio),
    impact: primaryImpact,
    impactObsIndex,
    bestWorld: discovered ? best.world : baseWorld,
    structure: discovered ? best.structure : null,
    summary: discovered ? best.summary : `Detected collision impulse at t=${primaryImpact.timeSec}s, but reconstructed barrier did not explain the clip cleanly (RMS ${(best.rmsM * 100).toFixed(1)} cm).`,
    budgetSnapshot: localBudget.snapshot(),
  }
}
