// Pillar 3: Multi-Body Causal Event Graph & Counterfactual Necessity Attribution.
//
// Instruments a full Rapier multi-body replay across ALL dynamic & static bodies (not just a single
// thrown actor) to extract:
//   1. Complete chronological pairwise contact events (t, tick, bodyA, bodyB, pos3D, impactSpeed)
//   2. Directed causal propagation DAG from actuated actor(s) through intermediate relays/obstacles to goal
//   3. Counterfactual Necessity Attribution (within a strict SimulationBudget) classifying each
//      intermediate body and system field as:
//        'necessary'  (removing/freezing it flips Pass -> Fail)
//        'blocker'    (removing it flips Fail -> Pass)
//        'modulating' (shifts trajectory/target >= 8 cm without flipping goal)
//        'incidental' (zero / negligible effect on outcome)

import R from '@dimforge/rapier3d-compat'
import { RapierFuturesBackend } from './futures-backend.js'
import { SimulationBudget } from './futures-budget.js'
import { bindMotion } from './systems.js'
import { collidersOf } from './physics.js'
import { extractGoalTargets } from './futures-planner.js'

const round3 = x => Number(x.toFixed(3))
const round4 = x => Number(x.toFixed(4))

export function extractMultiBodyCausalGraph(world, actorIndex, actionSequence, {
  goalText = '',
  seconds = 4,
  assets = new Map(),
  minChatterGapSec = 0.12,
} = {}) {
  const prepared = RapierFuturesBackend.prepareWorld(world, actorIndex, goalText, assets)
  const frozen = prepared.frozen
  const seq = Array.isArray(actionSequence) ? actionSequence : []
  const launch = seq.find(a => a.type === 'launch' && (a.tick || 0) === 0) || seq[0]
  const baseVel = launch?.vel ? [...launch.vel] : [0, 0, 0]
  const liveEvents = seq
    .filter(a => (a.type === 'impulse' || a.type === 'set_vel') && (a.tick || 0) > 0)
    .map(a => {
      const idx = a.bodyId ? frozen.itemIds.indexOf(a.bodyId) : (Number.isInteger(a.bodyIndex) ? a.bodyIndex : frozen.source)
      return {
        type: a.type,
        tick: Math.round(a.tick),
        dv: (a.dv || [0, 0, 0]).map(Number),
        vel: a.vel ? a.vel.map(Number) : null,
        bodyIndex: idx >= 0 ? idx : frozen.source,
      }
    })
    .sort((a, b) => a.tick - b.tick)

  const baseReplay = RapierFuturesBackend.replayCandidate(prepared, seq, seconds)
  const { targets: goalTargets, avoids: goalAvoids } = extractGoalTargets(world, prepared.compiled.goal)
  const goalTargetSet = new Set(goalTargets.map(t => t.index))
  const goalAvoidSet = new Set(goalAvoids)

  const rWorld = R.World.restoreSnapshot(frozen.bytes)
  const eventsQueue = new R.EventQueue(true)
  const rawEvents = []
  const initialPos = new Map()
  const maxDisp = new Map()
  const activatedAt = new Map()

  activatedAt.set(actorIndex, 0)
  for (const ev of liveEvents) {
    if (!activatedAt.has(ev.bodyIndex)) activatedAt.set(ev.bodyIndex, round4(ev.tick / 120))
  }

  try {
    const allBodies = frozen.colliders.map(([h]) => rWorld.getCollider(h).parent())
    const motion = frozen.rules && bindMotion(frozen.rules, allBodies)
    const colliderToItem = new Map()

    // Enable collision events on EVERY dynamic body so ALL multi-body relays are captured!
    for (let i = 0; i < frozen.colliders.length; i++) {
      const [colHandle, itemIdx] = frozen.colliders[i]
      const body = rWorld.getCollider(colHandle)?.parent()
      if (!body) continue
      const p0 = body.translation()
      initialPos.set(itemIdx, [p0.x, p0.y, p0.z])
      maxDisp.set(itemIdx, 0)
      for (const c of collidersOf(body)) {
        colliderToItem.set(c.handle, itemIdx)
        if (world.items[itemIdx]?.dynamic) {
          c.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
        }
      }
    }

    // Apply initial launch velocity
    const sourceBody = rWorld.getRigidBody(frozen.handle)
    sourceBody.setLinvel({ x: baseVel[0], y: baseVel[1], z: baseVel[2] }, true)
    sourceBody.wakeUp()

    const totalTicks = Math.round(seconds * 120)
    let evCursor = 0
    const lastPairTime = new Map()

    for (let tick = 1; tick <= totalTicks; tick++) {
      while (evCursor < liveEvents.length && liveEvents[evCursor].tick === tick) {
        const ev = liveEvents[evCursor++]
        const targetEntry = frozen.dynamic.find(([idx]) => idx === ev.bodyIndex)
        const targetBody = targetEntry ? rWorld.getRigidBody(targetEntry[1]) : null
        if (targetBody) {
          if (ev.type === 'set_vel' && ev.vel) {
            targetBody.setLinvel({ x: ev.vel[0], y: ev.vel[1], z: ev.vel[2] }, true)
          } else {
            const cur = targetBody.linvel()
            targetBody.setLinvel({ x: cur.x + ev.dv[0], y: cur.y + ev.dv[1], z: cur.z + ev.dv[2] }, true)
          }
          targetBody.wakeUp()
        }
      }

      if (motion) motion(1 / 120)
      rWorld.step(eventsQueue)
      const timeSec = tick / 120

      // Track peak displacement of every dynamic body
      if (tick % 4 === 0 || tick === totalTicks) {
        for (const [itemIdx, h] of frozen.dynamic) {
          const b = rWorld.getRigidBody(h)
          const p = b.translation()
          const p0 = initialPos.get(itemIdx)
          if (p0) {
            const d = Math.hypot(p.x - p0[0], p.y - p0[1], p.z - p0[2])
            if (d > (maxDisp.get(itemIdx) || 0)) maxDisp.set(itemIdx, d)
          }
        }
      }

      eventsQueue.drainCollisionEvents((h1, h2, started) => {
        if (!started) return
        const idxA = colliderToItem.get(h1)
        const idxB = colliderToItem.get(h2)
        if (idxA === undefined || idxB === undefined || idxA === idxB) return
        const itemA = world.items[idxA]
        const itemB = world.items[idxB]
        if (!itemA || !itemB) return
        if (!itemA.dynamic && !itemB.dynamic) return

        const bA = rWorld.getCollider(h1)?.parent()
        const bB = rWorld.getCollider(h2)?.parent()
        if (!bA || !bB) return
        const vA = bA.linvel()
        const vB = bB.linvel()
        const relSpeed = Math.hypot(vA.x - vB.x, vA.y - vB.y, vA.z - vB.z)
        // Skip resting micro-chatter (< 0.12 m/s) unless it touches a goal target
        const touchesGoal = goalTargetSet.has(idxA) || goalTargetSet.has(idxB)
        if (relSpeed < 0.12 && !touchesGoal) return

        const pairKey = idxA < idxB ? `${idxA}:${idxB}` : `${idxB}:${idxA}`
        const prevT = lastPairTime.get(pairKey) ?? -99
        if (timeSec - prevT < minChatterGapSec) return
        lastPairTime.set(pairKey, timeSec)

        const pA = bA.translation()
        const pB = bB.translation()
        // For dynamic-vs-static contacts, anchor 3D highlight near the dynamic body
        const pos3D = (itemA.dynamic && !itemB.dynamic)
          ? [round3(pA.x), round3(pA.y), round3(pA.z)]
          : (!itemA.dynamic && itemB.dynamic)
            ? [round3(pB.x), round3(pB.y), round3(pB.z)]
            : [round3((pA.x + pB.x) * 0.5), round3((pA.y + pB.y) * 0.5), round3((pA.z + pB.z) * 0.5)]

        rawEvents.push({
          tick,
          timeSec: round4(timeSec),
          indexA: idxA,
          indexB: idxB,
          nameA: itemA.name || `Item #${idxA + 1}`,
          nameB: itemB.name || `Item #${idxB + 1}`,
          dynamicA: Boolean(itemA.dynamic),
          dynamicB: Boolean(itemB.dynamic),
          pos3D,
          impactSpeed: round3(relSpeed),
        })
      })
    }
  } finally {
    eventsQueue.free()
    rWorld.free()
  }

  // Build directed causal propagation edges chronologically from causally activated bodies
  const causalEdges = []
  const edgeSeen = new Set()
  for (const ev of rawEvents) {
    const aAct = activatedAt.has(ev.indexA)
    const bAct = activatedAt.has(ev.indexB)
    if (!aAct && !bAct) continue

    let fromIdx = ev.indexA
    let toIdx = ev.indexB
    if (!aAct && bAct) {
      fromIdx = ev.indexB
      toIdx = ev.indexA
    } else if (aAct && bAct) {
      // Earlier-activated body is the causal parent
      if ((activatedAt.get(ev.indexB) ?? 99) < (activatedAt.get(ev.indexA) ?? 99)) {
        fromIdx = ev.indexB
        toIdx = ev.indexA
      }
    }

    const fromItem = world.items[fromIdx]
    const toItem = world.items[toIdx]
    if (!activatedAt.has(toIdx) && toItem?.dynamic) {
      activatedAt.set(toIdx, ev.timeSec)
    }

    const edgeKind = goalTargetSet.has(toIdx)
      ? 'goal_contact'
      : goalAvoidSet.has(toIdx)
        ? 'avoid_violation'
        : toItem?.dynamic
          ? 'dynamic_transfer'
          : 'obstacle_bounce'

    const sig = `${fromIdx}->${toIdx}`
    if (!edgeSeen.has(sig)) {
      edgeSeen.add(sig)
      causalEdges.push({
        id: `ce_${causalEdges.length + 1}`,
        tick: ev.tick,
        timeSec: ev.timeSec,
        fromIndex: fromIdx,
        toIndex: toIdx,
        fromName: fromItem?.name || `#${fromIdx + 1}`,
        toName: toItem?.name || `#${toIdx + 1}`,
        pos3D: ev.pos3D,
        impactSpeed: ev.impactSpeed,
        edgeKind,
      })
    }
  }

  const nodes = world.items.map((item, idx) => {
    const isAct = idx === actorIndex
    const isGoal = goalTargetSet.has(idx)
    const touched = causalEdges.some(e => e.fromIndex === idx || e.toIndex === idx)
    const dispM = round4(maxDisp.get(idx) || 0)
    const role = isAct
      ? 'actor'
      : isGoal
        ? 'goal_target'
        : (touched && item.dynamic)
          ? 'relay'
          : touched
            ? 'obstacle'
            : 'spectator'
    return {
      index: idx,
      id: item.id,
      name: item.name || `Item #${idx + 1}`,
      dynamic: Boolean(item.dynamic),
      role,
      activatedAtSec: activatedAt.has(idx) ? activatedAt.get(idx) : null,
      maxDisplacementM: dispM,
    }
  })

  // Build concise human-readable causal chain text
  const chainParts = [nodes[actorIndex]?.name || 'Actor']
  for (const e of causalEdges) {
    chainParts.push(`${e.timeSec.toFixed(2)}s ${e.toName}`)
  }
  const chainSummary = chainParts.length > 1 ? chainParts.join(' → ') : `${chainParts[0]} (no contacts)`

  return {
    actorIndex,
    goalText,
    seconds,
    baseOutcome: {
      pass: Boolean(baseReplay.score?.pass),
      loss: round4(baseReplay.score?.loss ?? 0),
    },
    nodes,
    events: rawEvents,
    causalEdges,
    chainSummary,
    relayCount: nodes.filter(n => n.role === 'relay').length,
  }
}

// Run controlled counterfactual ablations on causal-chain participants (+ spectator controls & active fields)
// to attribute which objects/forces are genuinely Necessary (load-bearing), Blockers, Modulating, or Incidental.
export function attributeCausalNecessity(world, actorIndex, actionSequence, {
  goalText = '',
  seconds = 4,
  assets = new Map(),
  graph = null,
  budget = null,
  maxAblations = 8,
} = {}) {
  const localBudget = budget || new SimulationBudget({ maxSims: maxAblations + 2, maxWallMs: 800 })
  const cg = graph || extractMultiBodyCausalGraph(world, actorIndex, actionSequence, { goalText, seconds, assets })
  const basePrep = RapierFuturesBackend.prepareWorld(world, actorIndex, goalText, assets)
  const baseRep = RapierFuturesBackend.replayCandidate(basePrep, actionSequence, seconds)
  const basePass = Boolean(baseRep.score?.pass)
  const baseLoss = baseRep.score?.loss ?? 0

  // Pick ablation candidates: all causal-chain relays & obstacles first, then up to 2 spectators as negative controls
  const chainBodies = cg.nodes.filter(n => n.role === 'relay' || n.role === 'obstacle')
  const spectators = cg.nodes.filter(n => n.role === 'spectator' && !/floor|ground/i.test(n.name)).slice(0, 2)
  const targets = [...chainBodies, ...spectators].slice(0, maxAblations)

  const attributions = []
  for (const node of targets) {
    if (!localBudget.canRun(1, localBudget.safetyReserveMs(1))) break
    localBudget.record('replan', 1)

    const ablated = structuredClone(world)
    const item = ablated.items[node.index]
    // Dynamic relay: freeze in place (dynamic=false) & move aside so it cannot transfer impulse; static obstacle: move out of scene
    const interventionLabel = node.dynamic ? `Remove/disable relay "${node.name}"` : `Remove obstacle "${node.name}"`
    item.pos = [item.pos[0], -120, item.pos[2]]
    item.dynamic = false
    item.vel = [0, 0, 0]

    const prep = RapierFuturesBackend.prepareWorld(ablated, actorIndex, goalText, assets)
    const rep = RapierFuturesBackend.replayCandidate(prep, actionSequence, seconds)
    const ablPass = Boolean(rep.score?.pass)
    const ablLoss = rep.score?.loss ?? 0

    // Measure max 3D path shift on actor
    let maxShiftM = 0
    const nPts = Math.min(Math.floor(baseRep.path.length / 3), Math.floor(rep.path.length / 3))
    for (let k = 0; k < nPts; k++) {
      const d = Math.hypot(
        baseRep.path[k * 3] - rep.path[k * 3],
        baseRep.path[k * 3 + 1] - rep.path[k * 3 + 1],
        baseRep.path[k * 3 + 2] - rep.path[k * 3 + 2]
      )
      if (d > maxShiftM) maxShiftM = d
    }

    const goalFlipped = ablPass !== basePass
    const necessity = (basePass && !ablPass)
      ? 'necessary'
      : (!basePass && ablPass)
        ? 'blocker'
        : (maxShiftM >= 0.08 || Math.abs(ablLoss - baseLoss) >= 0.15)
          ? 'modulating'
          : 'incidental'

    attributions.push({
      kind: 'body',
      index: node.index,
      id: node.id,
      name: node.name,
      role: node.role,
      intervention: interventionLabel,
      necessity,
      goalFlipped,
      basePass,
      ablatedPass: ablPass,
      lossDelta: round4(ablLoss - baseLoss),
      maxActorShiftM: round4(maxShiftM),
    })
  }

  // Also test enabled world acceleration fields if budget allows
  const fields = (world.systems?.fields || []).filter(f => f.enabled !== false)
  for (let fi = 0; fi < fields.length; fi++) {
    if (!localBudget.canRun(1, localBudget.safetyReserveMs(1))) break
    localBudget.record('replan', 1)
    const f = fields[fi]
    const ablated = structuredClone(world)
    const targetF = ablated.systems.fields.find(x => x.id === f.id)
    if (targetF) targetF.enabled = false
    const prep = RapierFuturesBackend.prepareWorld(ablated, actorIndex, goalText, assets)
    const rep = RapierFuturesBackend.replayCandidate(prep, actionSequence, seconds)
    const ablPass = Boolean(rep.score?.pass)
    const ablLoss = rep.score?.loss ?? 0
    let maxShiftM = 0
    const nPts = Math.min(Math.floor(baseRep.path.length / 3), Math.floor(rep.path.length / 3))
    for (let k = 0; k < nPts; k++) {
      const d = Math.hypot(
        baseRep.path[k * 3] - rep.path[k * 3],
        baseRep.path[k * 3 + 1] - rep.path[k * 3 + 1],
        baseRep.path[k * 3 + 2] - rep.path[k * 3 + 2]
      )
      if (d > maxShiftM) maxShiftM = d
    }
    const goalFlipped = ablPass !== basePass
    const necessity = (basePass && !ablPass)
      ? 'necessary'
      : (!basePass && ablPass)
        ? 'blocker'
        : (maxShiftM >= 0.08 || Math.abs(ablLoss - baseLoss) >= 0.15)
          ? 'modulating'
          : 'incidental'

    attributions.push({
      kind: 'field',
      id: f.id,
      name: `Field "${f.id}"`,
      role: 'field',
      intervention: `Disable field "${f.id}"`,
      necessity,
      goalFlipped,
      basePass,
      ablatedPass: ablPass,
      lossDelta: round4(ablLoss - baseLoss),
      maxActorShiftM: round4(maxShiftM),
    })
  }

  // Sort: necessary & blocker first, then modulating, then incidental
  const rank = { necessary: 0, blocker: 1, modulating: 2, incidental: 3 }
  attributions.sort((a, b) => (rank[a.necessity] ?? 9) - (rank[b.necessity] ?? 9) || b.maxActorShiftM - a.maxActorShiftM)

  return {
    graph: cg,
    attributions,
    necessaryItems: attributions.filter(a => a.necessity === 'necessary').map(a => a.name),
    blockerItems: attributions.filter(a => a.necessity === 'blocker').map(a => a.name),
    budgetSnapshot: localBudget.snapshot(),
  }
}
