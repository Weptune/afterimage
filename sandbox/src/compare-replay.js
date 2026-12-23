// Synchronized side-by-side parallel timeline comparison between an original world and a modified world.
// Computes:
//   - Both full 60 Hz pose trajectories on one shared clock
//   - Measured baseline timestep error (240 / 480 Hz drift on the original world)
//   - Exact first moment paths diverge by more than max(1.5 cm, 1.5 * timestepError)
//   - Exact first contact that differs (missing, added, different body, or timing shift > 2 ticks)

import { createView } from './world.js'
import { Simulation } from './runtime.js'
import { freeze, simulate, checkSensitivity } from './branches.js'
import { compileScenario } from './scenario.js'

const round4 = x => Number(x.toFixed(4))

function poseAt(poses, frame, bodySlot, nDyn) {
  const off = (frame * nDyn + bodySlot) * 7
  return [poses[off], poses[off + 1], poses[off + 2]]
}

function normalizeHits(hits, items, actorIndex) {
  // Collapse repeated ticks of the same contact into first-contact events per body (`hits` stores 120 Hz ticks).
  const out = []
  const lastByBody = new Map()
  for (const [idx, tick] of hits || []) {
    if (idx === actorIndex) continue
    const o = items[idx]
    if (!o) continue
    const t = tick / 120
    const prevT = lastByBody.get(o.id)
    if (prevT !== undefined && t - prevT < 0.12) continue
    lastByBody.set(o.id, t)
    out.push({ id: o.id, name: o.name, time: round4(t) })
  }
  return out
}

export function findFirstContactDifference(origHits, modHits, timeTol = 2 / 60 + 1e-4) {
  const n = Math.max(origHits.length, modHits.length)
  for (let i = 0; i < n; i++) {
    const a = origHits[i], b = modHits[i]
    if (a && !b) {
      return {
        kind: 'missing_in_modified',
        time: a.time,
        origBody: a.name,
        modBody: null,
        origTime: a.time,
        modTime: null,
        detail: `Original hit ${a.name} at ${a.time.toFixed(3)} s; modified world never made that contact.`,
      }
    }
    if (!a && b) {
      return {
        kind: 'added_in_modified',
        time: b.time,
        origBody: null,
        modBody: b.name,
        origTime: null,
        modTime: b.time,
        detail: `Modified world hit ${b.name} at ${b.time.toFixed(3)} s (did not occur in original).`,
      }
    }
    if (a.id !== b.id) {
      const t = Math.min(a.time, b.time)
      return {
        kind: 'different_body',
        time: round4(t),
        origBody: a.name,
        modBody: b.name,
        origTime: a.time,
        modTime: b.time,
        detail: `Contact #${i + 1} changed: original hit ${a.name} (${a.time.toFixed(3)} s) vs modified hit ${b.name} (${b.time.toFixed(3)} s).`,
      }
    }
    if (Math.abs(a.time - b.time) > timeTol) {
      const t = Math.min(a.time, b.time)
      const dtMs = Math.round((b.time - a.time) * 1000)
      return {
        kind: 'timing_shift',
        time: round4(t),
        origBody: a.name,
        modBody: b.name,
        origTime: a.time,
        modTime: b.time,
        detail: `Contact with ${a.name} shifted by ${dtMs >= 0 ? '+' : ''}${dtMs} ms (${a.time.toFixed(3)} s → ${b.time.toFixed(3)} s).`,
      }
    }
  }
  return null
}

export function computeParallelReplay(baseWorld, modWorld, actorIndex, goalText, action, seconds, assets = new Map()) {
  const baseViews = new Map(baseWorld.items.map(o => [o.id, createView(o, assets)]))
  const baseSim = new Simulation(baseWorld, assets, baseViews)
  let origFrozen, origFull, sensitivity
  try {
    const comp = compileScenario(goalText, { engine: 'rapier', world: baseWorld, actor: actorIndex })
    origFrozen = freeze(baseSim, baseWorld, actorIndex)
    origFrozen.goal = comp.goal
    origFull = simulate(origFrozen, action, seconds, true, 1)
    sensitivity = checkSensitivity(origFrozen, origFull, seconds)
  } finally {
    baseSim.free()
  }

  // Measure baseline timestep error from 240/480 Hz drift
  const timestepErrorM = Math.max(0, ...sensitivity.map(t => Number(t.drift) || 0))
  const thresholdM = Math.max(0.015, timestepErrorM * 1.5)

  // Map actor in modified world by stable body ID
  const actorId = baseWorld.items[actorIndex]?.id
  const modActorIdx = Math.max(0, modWorld.items.findIndex(o => o.id === actorId))
  const modViews = new Map(modWorld.items.map(o => [o.id, createView(o, assets)]))
  const modSim = new Simulation(modWorld, assets, modViews)
  let modFrozen, modFull, modGoalError = null
  try {
    modFrozen = freeze(modSim, modWorld, modActorIdx)
    try {
      const modComp = compileScenario(goalText, { engine: 'rapier', world: modWorld, actor: modActorIdx })
      modFrozen.goal = modComp.goal
    } catch (err) {
      modGoalError = err.message
      modFrozen.goal = null
    }
    modFull = simulate(modFrozen, action, seconds, true, 1)
  } finally {
    modSim.free()
  }

  const origDynIds = origFrozen.dynamic.map(([idx]) => baseWorld.items[idx]?.id)
  const modDynIds = modFrozen.dynamic.map(([idx]) => modWorld.items[idx]?.id)
  const origDynMap = new Map(origDynIds.map((id, slot) => [id, slot]))
  const modDynMap = new Map(modDynIds.map((id, slot) => [id, slot]))
  const sharedDyn = origDynIds.filter(id => modDynMap.has(id))
  const nameById = new Map(baseWorld.items.map(o => [o.id, o.name]))

  const origFrames = Math.floor(origFull.poses.length / (7 * Math.max(1, origDynIds.length)))
  const modFrames = Math.floor(modFull.poses.length / (7 * Math.max(1, modDynIds.length)))
  const frames = Math.min(origFrames, modFrames)
  const actorOrigSlot = origDynMap.get(actorId) ?? 0
  const actorModSlot = modDynMap.get(actorId) ?? 0

  let firstDivergence = null
  let maxSeparationM = 0
  const separationSeries = new Float32Array(frames)

  for (let f = 0; f < frames; f++) {
    let frameMax = 0
    let frameBodyId = actorId
    let frameOrigPos = null
    let frameModPos = null
    const apA = poseAt(origFull.poses, f, actorOrigSlot, origDynIds.length)
    const apB = poseAt(modFull.poses, f, actorModSlot, modDynIds.length)
    const actorDist = Math.hypot(apA[0] - apB[0], apA[1] - apB[1], apA[2] - apB[2])

    for (const id of sharedDyn) {
      const pA = poseAt(origFull.poses, f, origDynMap.get(id), origDynIds.length)
      const pB = poseAt(modFull.poses, f, modDynMap.get(id), modDynIds.length)
      const d = Math.hypot(pA[0] - pB[0], pA[1] - pB[1], pA[2] - pB[2])
      if (d > frameMax) {
        frameMax = d
        frameBodyId = id
        frameOrigPos = pA
        frameModPos = pB
      }
    }
    separationSeries[f] = frameMax
    if (frameMax > maxSeparationM) maxSeparationM = frameMax
    if (!firstDivergence && frameMax > thresholdM) {
      firstDivergence = {
        frame: f,
        time: round4(f / 60),
        distM: round4(frameMax),
        actorDistM: round4(actorDist),
        bodyId: frameBodyId,
        bodyName: nameById.get(frameBodyId) || frameBodyId,
        thresholdM: round4(thresholdM),
        timestepErrorM: round4(timestepErrorM),
        origPos: frameOrigPos?.map(round4),
        modPos: frameModPos?.map(round4),
      }
    }
  }

  const origHits = normalizeHits(origFull.hits, baseWorld.items, actorIndex)
  const modHits = normalizeHits(modFull.hits, modWorld.items, modActorIdx)
  const firstContactDiff = findFirstContactDifference(origHits, modHits)

  return {
    frames,
    seconds,
    dt: 1 / 60,
    timestepErrorM: round4(timestepErrorM),
    thresholdM: round4(thresholdM),
    maxSeparationM: round4(maxSeparationM),
    firstDivergence,
    firstContactDiff,
    separationSeries: Array.from(separationSeries, round4),
    orig: {
      worldName: baseWorld.name,
      pass: Boolean(origFull.score?.pass),
      tests: origFull.score?.tests || [],
      hits: origHits,
      path: Array.from(origFull.path),
      poses: Array.from(origFull.poses),
      dynamicIds: origDynIds,
      items: baseWorld.items.map(o => ({ id: o.id, name: o.name, kind: o.kind, pos: o.pos, size: o.size, dynamic: o.dynamic, color: o.color })),
    },
    mod: {
      worldName: modWorld.name,
      pass: modGoalError ? null : Boolean(modFull.score?.pass),
      goalError: modGoalError,
      tests: modFull.score?.tests || [],
      hits: modHits,
      path: Array.from(modFull.path),
      poses: Array.from(modFull.poses),
      dynamicIds: modDynIds,
      items: modWorld.items.map(o => ({ id: o.id, name: o.name, kind: o.kind, pos: o.pos, size: o.size, dynamic: o.dynamic, color: o.color })),
    },
  }
}
