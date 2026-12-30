// Unified simulation backend contract for Afterimage Futures.
// Keeps a small, clean contract: prepareWorld, capabilities, previewBatch,
// replayCandidate, measureEvents, verifyResult, plus exact prefix-preserving
// mid-timeline branching (simulateBranch) and multi-world robustness evaluation.

import R from '@dimforge/rapier3d-compat'
import { createView } from './world.js'
import { Simulation } from './runtime.js'
import { freeze, simulate, checkSensitivity, sameOutcome, deviation } from './branches.js'
import { bindMotion } from './systems.js'
import { measurements } from './measure.js'
import { compileScenario } from './scenario.js'
import { collidersOf } from './physics.js'
import { findFirstContactDifference } from './compare-replay.js'
import { EPISTEMIC_LABELS } from './futures-store.js'

const round4 = x => Number(x.toFixed(4))

function createHeadlessSim(world, assets = new Map()) {
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  return new Simulation(world, assets, views)
}

function orientedHalfExtents(kind, localHalf, q) {
  if (kind === 'Ball') return [localHalf[0], localHalf[0], localHalf[0]]
  const { x, y, z, w } = q
  const xx = x * x, yy = y * y, zz = z * z
  const xy = x * y, xz = x * z, yz = y * z
  const wx = w * x, wy = w * y, wz = w * z
  const r00 = Math.abs(1 - 2 * (yy + zz)), r01 = Math.abs(2 * (xy - wz)), r02 = Math.abs(2 * (xz + wy))
  const r10 = Math.abs(2 * (xy + wz)), r11 = Math.abs(1 - 2 * (xx + zz)), r12 = Math.abs(2 * (yz - wx))
  const r20 = Math.abs(2 * (xz - wy)), r21 = Math.abs(2 * (yz + wx)), r22 = Math.abs(1 - 2 * (xx + yy))
  const [hx, hy, hz] = localHalf
  return [
    r00 * hx + r01 * hy + r02 * hz,
    r10 * hx + r11 * hy + r12 * hz,
    r20 * hx + r21 * hy + r22 * hz,
  ]
}

// Simulate an exact multi-action / mid-timeline branch on a frozen Rapier snapshot.
// Key invariant:
//   - Any action with tick === 0 sets initial launch velocity (identical to branches.simulate).
//   - Any live intervention with tick > 0 applies an exact velocity delta dv (m/s) at that
//     exact 120 Hz tick (supporting mid-contact and odd/off-60Hz-stride ticks!).
//   - Prefix ticks [0..forkTick] are stepped identically to the parent with zero reset or pose
//     re-initialization, guaranteeing bit-for-bit prefix preservation (0.0000 m drift before forkTick)
//     and exact 0.0000 m identity for a no-op child fork!
export function simulateBranchActions(frozen, actionSequence, seconds, { replay = true, substeps = 1 } = {}) {
  if (![1, 2, 4].includes(substeps)) throw Error('Unsupported replay rate')
  const seq = Array.isArray(actionSequence) ? actionSequence : []
  const launch = seq.find(a => a.type === 'launch' && (a.tick || 0) === 0) || seq[0]
  const baseVel = launch?.vel ? [...launch.vel] : [0, 0, 0]
  const liveEvents = seq
    .filter(a => (a.type === 'impulse' || a.type === 'set_vel') && (a.tick || 0) > 0)
    .map(a => {
      const hasBodyId = typeof a.bodyId === 'string' && a.bodyId.length > 0
      const hasBodyIdx = Number.isInteger(a.bodyIndex)
      const itemIds = frozen.itemIds || null
      const itemDynamic = frozen.itemDynamic || null
      let resolvedIndex = frozen.source

      if (hasBodyId) {
        if (!itemIds) throw Error('Frozen world missing authoritative itemIds table for bodyId resolution.')
        const idxById = itemIds.indexOf(a.bodyId)
        if (idxById < 0) throw Error(`Unknown impulse target bodyId "${a.bodyId}".`)
        if (hasBodyIdx && a.bodyIndex !== idxById) {
          throw Error(`Impulse target contradiction: bodyId "${a.bodyId}" resolves to index ${idxById}, not bodyIndex ${a.bodyIndex}.`)
        }
        resolvedIndex = idxById
      } else if (hasBodyIdx) {
        if (itemIds && (a.bodyIndex < 0 || a.bodyIndex >= itemIds.length)) {
          throw Error(`Impulse bodyIndex ${a.bodyIndex} out of bounds.`)
        }
        resolvedIndex = a.bodyIndex
      }

      if (itemDynamic && !itemDynamic[resolvedIndex]) {
        const nm = frozen.names?.[resolvedIndex] || `#${resolvedIndex}`
        throw Error(`Cannot apply live impulse to fixed body "${nm}".`)
      }

      return {
        type: a.type,
        tick: Math.round(a.tick),
        dv: (a.dv || [0, 0, 0]).map(Number),
        vel: a.vel ? a.vel.map(Number) : null,
        bodyIndex: resolvedIndex,
        bodyId: itemIds?.[resolvedIndex] ?? a.bodyId ?? null,
      }
    })
    .sort((a, b) => a.tick - b.tick)

  // Fast path: if there are no mid-run impulses, delegate directly to branches.simulate
  // so checksums, poses, hits, and goal scoring match the shipping engine bit-for-bit!
  if (!liveEvents.length) {
    return simulate(frozen, { id: 1, vel: baseVel }, seconds, replay, substeps)
  }

  const world = R.World.restoreSnapshot(frozen.bytes)
  const events = new R.EventQueue(true)
  try {
    if (substeps > 1) world.timestep = 1 / (120 * substeps)
    const moving = frozen.dynamic.map(([, h]) => world.getRigidBody(h))
    const allBodies = frozen.colliders.map(([h]) => world.getCollider(h).parent())
    const motion = frozen.rules && bindMotion(frozen.rules, allBodies)
    const source = world.getRigidBody(frozen.handle)
    const collider = source.collider(0)
    const index = new Map(frozen.colliders)
    const main = new Map(frozen.pieces)
    const listen = h => {
      for (const c of collidersOf(world.getCollider(h).parent())) {
        c.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
      }
    }
    listen(collider.handle)

    const relay = frozen.goal?.rules.find(r => r.kind === 'hit' && r.via != null)
    const via = relay && frozen.colliders[relay.via][0]
    const destination = relay && frozen.colliders[relay.target][0]
    if (relay) listen(via)
    let relayTick = null

    const chainRule = frozen.goal?.rules.find(r => r.kind === 'chain' && r.via != null)
    const chainViaHandle = chainRule ? frozen.colliders[chainRule.via][0] : null
    const chainTargetSet = chainRule ? new Set(chainRule.targets.map(t => frozen.colliders[t][0])) : null
    if (chainViaHandle != null) listen(chainViaHandle)
    const chainEvents = { actorToVia: null, viaToTarget: null, viaTargetIdx: null, directHit: null, directIdx: null }

    const seqIndices = new Set()
    for (const r of frozen.goal?.rules ?? []) {
      if (Array.isArray(r.causedBy)) for (const idx of r.causedBy) seqIndices.add(idx)
      if (r.kind === 'chain' && Array.isArray(r.sequence)) for (const idx of r.sequence) seqIndices.add(idx)
    }
    const seqHandles = new Set()
    for (const idx of seqIndices) {
      const h = frozen.colliders[idx]?.[0]
      if (h != null) { seqHandles.add(h); listen(h) }
    }
    const pairContacts = new Map()

    source.setLinvel({ x: baseVel[0], y: baseVel[1], z: baseVel[2] }, true)
    const start = source.translation()
    const actorKind = frozen.actorKind ?? 'Ball'
    const localHalf = frozen.actorHalf ?? [0.5, 0.5, 0.5]
    const apertures = (frozen.apertures ?? []).filter(a => a.valid !== false)
    const crossings = []
    let prevPos = { x: start.x, y: start.y, z: start.z }
    let prevH = orientedHalfExtents(actorKind, localHalf, source.rotation())
    const apState = apertures.map(ap => {
      const ax = ap.axis ?? 0
      const slabMin = ax === 1 ? (ap.yMin ?? (ap.plane - 0.14)) : ax === 2 ? (ap.zMin ?? (ap.plane - 0.14)) : (ap.xMin ?? (ap.plane - 0.14))
      const slabMax = ax === 1 ? (ap.yMax ?? (ap.plane + 0.14)) : ax === 2 ? (ap.zMax ?? (ap.plane + 0.14)) : (ap.xMax ?? (ap.plane + 0.14))
      const coord = p => ax === 1 ? p.y : ax === 2 ? p.z : p.x
      const side = (pCoord, hCoord) => (pCoord + hCoord <= slabMin + 1e-4) ? -1 : (pCoord - hCoord >= slabMax - 1e-4) ? 1 : 0
      return { ap, ax, slabMin, slabMax, coord, side, lastSide: side(coord(start), prevH[ax]), active: null }
    })

    const metrics = frozen.goal ? measurements(frozen, world) : null
    const path = new Float32Array((seconds * 30 + 1) * 3)
    const poses = replay ? new Float32Array((seconds * 60 + 1) * 7 * moving.length) : null
    const hits = [], seen = new Set()
    let height = 0, pi = 0, fi = 0

    // Map live events to exact substep indices so tick=T fires at the exact physical time T/120 s across 120/240/480 Hz.
    const eventsBySubstep = new Map()
    for (const ev of liveEvents) {
      const sIdx = ev.tick * substeps
      if (!eventsBySubstep.has(sIdx)) eventsBySubstep.set(sIdx, [])
      eventsBySubstep.get(sIdx).push(ev)
    }

    function record() {
      for (const b of moving) {
        const p = b.translation(), q = b.rotation()
        poses[fi++] = p.x; poses[fi++] = p.y; poses[fi++] = p.z
        poses[fi++] = q.x; poses[fi++] = q.y; poses[fi++] = q.z; poses[fi++] = q.w
      }
    }

    for (let step = 0; step <= seconds * 120 * substeps; step++) {
      const tick = step / substeps
      if (step) {
        // Apply any scheduled live interventions at the start of the step immediately following forkTick
        const due = eventsBySubstep.get(step - 1)
        if (due) {
          for (const ev of due) {
            const targetBody = allBodies[ev.bodyIndex]
            if (!targetBody || !targetBody.isDynamic()) {
              throw Error(`Resolved impulse target body at index ${ev.bodyIndex} is missing or fixed.`)
            }
            if (ev.type === 'set_vel' && ev.vel) {
              targetBody.setLinvel({ x: ev.vel[0], y: ev.vel[1], z: ev.vel[2] }, true)
            } else {
              const curV = targetBody.linvel()
              targetBody.setLinvel({
                x: curV.x + ev.dv[0],
                y: curV.y + ev.dv[1],
                z: curV.z + ev.dv[2],
              }, true)
            }
          }
        }
        motion?.(world.timestep, (step - 1) * world.timestep)
        world.step(events)
        events.drainCollisionEvents((a, b, began) => {
          if (!began) return
          a = main.get(a) ?? a
          b = main.get(b) ?? b
          if (seqHandles.size && seqHandles.has(a) && seqHandles.has(b)) {
            const ia = index.get(a), ib = index.get(b)
            if (ia !== undefined && ib !== undefined && ia !== ib) {
              const k = ia < ib ? ia + ':' + ib : ib + ':' + ia
              if (!pairContacts.has(k)) pairContacts.set(k, tick)
            }
          }
          if (chainRule) {
            if ((a === chainViaHandle && chainTargetSet.has(b)) || (b === chainViaHandle && chainTargetSet.has(a))) {
              if (chainEvents.viaToTarget === null) {
                chainEvents.viaToTarget = tick
                chainEvents.viaTargetIdx = index.get(a === chainViaHandle ? b : a)
              }
            }
          }
          if (a !== collider.handle && b !== collider.handle) {
            if (relay && ((a === via && b === destination) || (b === via && a === destination))) relayTick ??= tick
            return
          }
          const other = index.get(a === collider.handle ? b : a)
          if (other !== undefined && !seen.has(other)) {
            hits.push([other, tick])
            seen.add(other)
            if (chainRule) {
              if (other === chainRule.via && chainEvents.actorToVia === null) chainEvents.actorToVia = tick
              if (chainRule.targets.includes(other) && chainEvents.directHit === null) {
                chainEvents.directHit = tick
                chainEvents.directIdx = other
              }
            }
          }
        })
        if (apState.length) {
          const cur = source.translation()
          const curH = orientedHalfExtents(actorKind, localHalf, source.rotation())
          for (const st of apState) {
            const { ap, ax, coord } = st
            const pA0 = coord(prevPos), pA1 = coord(cur)
            const d0 = pA0 - ap.plane, d1 = pA1 - ap.plane
            if ((d0 < 0 && d1 >= 0) || (d0 > 0 && d1 <= 0)) {
              const span = pA1 - pA0
              const alpha = Math.abs(span) > 1e-9 ? Math.max(0, Math.min(1, (ap.plane - pA0) / span)) : 1
              const c = [prevPos.x + alpha * (cur.x - prevPos.x), prevPos.y + alpha * (cur.y - prevPos.y), prevPos.z + alpha * (cur.z - prevPos.z)]
              const mins = [ap.xMin, ap.yMin, ap.zMin], maxs = [ap.xMax, ap.yMax, ap.zMax]
              const inside = [0, 1, 2].every(k => k === ax || (c[k] - curH[k] >= mins[k] - 0.025 && c[k] + curH[k] <= maxs[k] + 0.025))
              crossings.push({
                id: ap.id, name: ap.name, axis: ax, dir: pA1 >= pA0 ? 1 : -1,
                enterTick: (step - 1) / substeps, exitTick: tick, planeTick: (step - 1 + alpha) / substeps, tick,
                inside, enteredInside: inside, complete: true, overTop: false,
              })
            }
          }
          prevPos = { x: cur.x, y: cur.y, z: cur.z }
          prevH = curH
        }
        metrics?.step?.(tick)
      }
      if (tick % 4 === 0) {
        const p = source.translation()
        metrics?.sample(p)
        path[pi++] = p.x; path[pi++] = p.y; path[pi++] = p.z
        height = Math.max(height, p.y - start.y)
      }
      if (poses && tick % 2 === 0) record()
    }

    const moved = []
    const end = new Float32Array(moving.length * 7)
    for (const [j, b] of moving.entries()) {
      const p = b.translation(), q = b.rotation(), i = frozen.dynamic[j][0]
      end.set([p.x, p.y, p.z, q.x, q.y, q.z, q.w], j * 7)
      const [a, h, c] = frozen.initial[i]
      if (i !== frozen.source && Math.hypot(p.x - a, p.y - h, p.z - c) >= 0.05) moved.push(i)
    }
    if (!end.every(Number.isFinite) || !path.every(Number.isFinite) || (poses && !poses.every(Number.isFinite))) {
      throw Error('Unstable simulation during branch replay.')
    }
    const last = source.translation(), distance = Math.hypot(last.x - start.x, last.z - start.z)
    let checksum = 2166136261
    for (const word of new Uint32Array(end.buffer)) checksum = Math.imul(checksum ^ word, 16777619)
    const row = {
      id: 1, vel: baseVel, actionSequence: seq, checksum, hits, moved, shifted: moved.length,
      height, distance, path, poses, end,
      ...(apertures.length ? { crossings } : {}),
      ...(chainRule ? { chain: chainEvents } : {}),
    }
    if (metrics) row.score = metrics.evaluate(row, last, relayTick, crossings, chainEvents, pairContacts)
    return row
  } finally {
    events.free()
    world.free()
  }
}

export function checkBranchSensitivity(frozen, actionSequence, baseRow, seconds) {
  const trials = []
  for (const substeps of [2, 4]) {
    const next = simulateBranchActions(frozen, actionSequence, seconds, { replay: false, substeps })
    const goalChanged = baseRow.score?.tests?.some((t, i) => t.pass !== next.score?.tests?.[i]?.pass) ?? false
    const contactsChanged = (baseRow.hits || []).map(h => h[0]).join('/') !== (next.hits || []).map(h => h[0]).join('/')
    const movedChanged = (baseRow.moved || []).join(',') !== (next.moved || []).join(',')
    let endpoint = 0
    if (baseRow.end && next.end) {
      for (let j = 0; j < baseRow.end.length; j += 7) {
        endpoint = Math.max(endpoint, Math.hypot(
          baseRow.end[j] - next.end[j],
          baseRow.end[j + 1] - next.end[j + 1],
          baseRow.end[j + 2] - next.end[j + 2]
        ))
      }
    }
    trials.push({
      hz: 120 * substeps,
      goalChanged,
      contactsChanged,
      movedChanged,
      endpoint: round4(endpoint),
      drift: round4(deviation(baseRow.path, next.path)),
    })
  }
  return trials
}

// Compare two full 60 Hz replay rows (poses + hits) on one shared clock.
export function compareBranchReplays(parentWorld, parentFrozen, parentRow, childWorld, childFrozen, childRow, { forkTick = 0, timestepErrorM = 0 } = {}) {
  const parentDynIds = parentFrozen.dynamic.map(([idx]) => parentWorld.items[idx]?.id)
  const childDynIds = childFrozen.dynamic.map(([idx]) => childWorld.items[idx]?.id)
  const pMap = new Map(parentDynIds.map((id, slot) => [id, slot]))
  const cMap = new Map(childDynIds.map((id, slot) => [id, slot]))
  const sharedDyn = parentDynIds.filter(id => cMap.has(id))
  const nameById = new Map(parentWorld.items.map(o => [o.id, o.name]))
  const actorId = parentWorld.items[parentFrozen.source]?.id ?? null
  const pFrames = Math.floor((parentRow.poses?.length || 0) / (7 * Math.max(1, parentDynIds.length)))
  const cFrames = Math.floor((childRow.poses?.length || 0) / (7 * Math.max(1, childDynIds.length)))
  const frames = Math.min(pFrames, cFrames)
  const thresholdM = Math.max(0.015, timestepErrorM * 1.5)

  let firstDivergence = null
  let firstConsequentialDivergence = null
  let maxSeparationM = 0
  let maxActorSeparationM = 0
  let maxPrefixSeparationM = 0
  const forkFrame = Math.floor(forkTick / 2)
  const sepSeries = new Float32Array(frames)

  for (let f = 0; f < frames; f++) {
    let fm = 0, fb = sharedDyn[0] || null
    let actorSep = 0
    for (const id of sharedDyn) {
      const oa = (f * parentDynIds.length + pMap.get(id)) * 7
      const ob = (f * childDynIds.length + cMap.get(id)) * 7
      const d = Math.hypot(
        parentRow.poses[oa] - childRow.poses[ob],
        parentRow.poses[oa + 1] - childRow.poses[ob + 1],
        parentRow.poses[oa + 2] - childRow.poses[ob + 2]
      )
      if (id === actorId) actorSep = d
      if (d > fm) { fm = d; fb = id }
    }
    sepSeries[f] = fm
    if (fm > maxSeparationM) maxSeparationM = fm
    if (actorSep > maxActorSeparationM) maxActorSeparationM = actorSep
    if (f <= forkFrame && fm > maxPrefixSeparationM) maxPrefixSeparationM = fm
    if (!firstDivergence && fm > thresholdM) {
      firstDivergence = {
        frame: f,
        time: round4(f / 60),
        distM: round4(fm),
        bodyId: fb,
        bodyName: nameById.get(fb) || fb,
        thresholdM: round4(thresholdM),
      }
    }
    // Consequential trajectory divergence ignores static t=0 pre-run placement offsets and focuses on
    // the moving actor's trajectory separating (or a post-launch body diverging at f > 0)!
    if (!firstConsequentialDivergence && f > 0 && actorSep > thresholdM) {
      firstConsequentialDivergence = {
        frame: f,
        time: round4(f / 60),
        distM: round4(actorSep),
        bodyId: actorId,
        bodyName: nameById.get(actorId) || 'Actor',
        thresholdM: round4(thresholdM),
      }
    }
  }

  const normHits = (hits, items, actorIdx) => {
    const out = [], seen = new Map()
    for (const [idx, tick] of hits || []) {
      if (idx === actorIdx || !items[idx]) continue
      const t = tick / 120
      const prev = seen.get(items[idx].id)
      if (prev !== undefined && t - prev < 0.12) continue
      seen.set(items[idx].id, t)
      out.push({ id: items[idx].id, name: items[idx].name, time: round4(t) })
    }
    return out
  }
  const pHits = normHits(parentRow.hits, parentWorld.items, parentFrozen.source)
  const cHits = normHits(childRow.hits, childWorld.items, childFrozen.source)
  const firstContactDiff = findFirstContactDifference(pHits, cHits)

  return {
    frames,
    forkTick,
    forkFrame,
    thresholdM: round4(thresholdM),
    maxSeparationM: round4(maxSeparationM),
    maxActorSeparationM: round4(maxActorSeparationM),
    maxPrefixSeparationM: round4(maxPrefixSeparationM),
    prefixExact: maxPrefixSeparationM < 1e-6,
    firstDivergence,
    firstConsequentialDivergence,
    firstContactDiff,
    parentPass: parentRow.score ? Boolean(parentRow.score.pass) : null,
    childPass: childRow.score ? Boolean(childRow.score.pass) : null,
    parentHits: pHits,
    childHits: cHits,
    sepSeries,
  }
}

// Unified Rapier backend implementing the small Futures backend contract.
export const RapierFuturesBackend = {
  id: 'rapier',

  capabilities() {
    return Object.freeze({
      engine: 'rapier',
      label: 'Rapier 3D rigid-body physics',
      timebaseHz: 120,
      displayHz: 60,
      canBranchMidRun: true,
      canEditGeometry: true,
      canEditProperties: true,
      supportsMultiRate: true,
      supportsReactivePolicy: false,
      supportsVideoEvidence: true,
    })
  },

  prepareWorld(world, actorIndex, goalText = '', assets = new Map()) {
    const sim = createHeadlessSim(world, assets)
    let frozen
    let compiled = null
    let goalError = null
    try {
      frozen = freeze(sim, world, actorIndex)
      frozen.itemIds = world.items.map(o => o.id)
      frozen.itemDynamic = world.items.map(o => Boolean(o.dynamic))
      if (goalText && goalText.trim()) {
        try {
          compiled = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
          frozen.goal = compiled.goal
        } catch (err) {
          goalError = err.message
        }
      }
      frozen.includeEnd = true
    } finally {
      sim.free()
    }
    return {
      engine: 'rapier',
      world,
      actorIndex,
      actorId: world.items[actorIndex]?.id ?? null,
      goalText,
      compiled,
      goalError,
      frozen,
    }
  },

  previewBatch(prepared, candidates, seconds = 4) {
    const rows = []
    for (const c of candidates) {
      const action = Array.isArray(c) ? { id: rows.length + 1, vel: c } : c
      rows.push(simulate(prepared.frozen, action, seconds, false, 1))
    }
    return rows
  },

  replayCandidate(prepared, actionOrSequence, seconds = 4, { substeps = 1 } = {}) {
    if (Array.isArray(actionOrSequence)) {
      return simulateBranchActions(prepared.frozen, actionOrSequence, seconds, { replay: true, substeps })
    }
    return simulate(prepared.frozen, actionOrSequence, seconds, true, substeps)
  },

  measureEvents(prepared, row) {
    const items = prepared.world.items
    const contacts = (row.hits || []).map(([idx, tick]) => ({
      index: idx,
      id: items[idx]?.id ?? null,
      name: items[idx]?.name ?? `#${idx + 1}`,
      tick,
      timeSec: round4(tick / 120),
    }))
    const movedBodies = (row.moved || []).map(idx => ({
      index: idx,
      id: items[idx]?.id ?? null,
      name: items[idx]?.name ?? `#${idx + 1}`,
    }))
    return {
      contacts,
      movedBodies,
      pass: row.score ? Boolean(row.score.pass) : null,
      passedTests: row.score?.passed ?? 0,
      totalTests: row.score?.tests?.length ?? 0,
      loss: row.score?.loss ?? null,
      tests: (row.score?.tests || []).map(t => ({ pass: t.pass, detail: t.detail })),
      distanceM: round4(row.distance || 0),
      heightM: round4(row.height || 0),
      checksum: row.checksum,
    }
  },

  verifyResult(prepared, actionOrSequence, referenceRow, seconds = 4) {
    const replayed = this.replayCandidate(prepared, actionOrSequence, seconds, { substeps: 1 })
    const replayMatches = Array.isArray(actionOrSequence)
      ? (replayed.checksum === referenceRow.checksum && replayed.path.length === referenceRow.path.length)
      : sameOutcome(referenceRow, replayed)
    const trials = Array.isArray(actionOrSequence)
      ? checkBranchSensitivity(prepared.frozen, actionOrSequence, replayed, seconds)
      : checkSensitivity(prepared.frozen, replayed, seconds)
    const rateSensitive = trials.some(t => t.goalChanged)
    const status = !replayMatches
      ? 'replay_failed'
      : rateSensitive
        ? 'rate_sensitive'
        : 'multi_rate_verified'
    return {
      replayMatches,
      status,
      epistemicLabel: replayMatches && !rateSensitive ? EPISTEMIC_LABELS.VERIFIED_IN_MODEL : EPISTEMIC_LABELS.SIMULATED,
      trials,
      replayed,
    }
  },
}

// Explicit capability descriptors for companion backends (MuJoCo native & Film 2D)
// so UI and session records always disclose engine-specific support honestly.
export const MuJoCoFuturesCapabilities = Object.freeze({
  engine: 'mujoco',
  label: 'Native MuJoCo articulated physics',
  timebaseHz: 500,
  displayHz: 60,
  canBranchMidRun: true,
  canEditGeometry: false,
  canEditProperties: true,
  supportsMultiRate: true,
  supportsReactivePolicy: true,
  supportsVideoEvidence: false,
})

export const Film2DFuturesCapabilities = Object.freeze({
  engine: 'film-2d',
  label: '2D Video-calibrated plank physics',
  timebaseHz: 60,
  displayHz: 60,
  canBranchMidRun: false,
  canEditGeometry: true,
  canEditProperties: true,
  supportsMultiRate: false,
  supportsReactivePolicy: false,
  supportsVideoEvidence: true,
})
