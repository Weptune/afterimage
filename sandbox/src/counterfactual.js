// Counterfactual comparison engine for Afterimage Explorer:
//   1. Fixed-pool objective comparison: re-scores the exact same batch velocities
//      against alternative goals without replanning (explicitly distinguished from
//      a fresh adaptive search).
//   2. World intervention comparison: replays the exact verified launch(es) on
//      counterfactual world edits (mass, gravity, remove doorway, lock mechanism,
//      disable wind/patrol, add obstacle), verifies at 120/240/480 Hz, explains
//      why solutions break, and supports 1-click replanning in the modified world.
import { Simulation } from './runtime.js'
import { createView, make } from './world.js'
import { freeze, simulate, deviation } from './branches.js'
import { compileScenario } from './scenario.js'
import { removeBody } from './systems.js'
import { resolveLiveApertures, syncLiveApertures } from './apertures.js'
import { preflightGeometry, preflightRapier } from './preflight.js'

const round3 = x => Number(x.toFixed(3))

function createSim(world, assets = new Map()) {
  const views = new Map(world.items.map(o => [o.id, createView(o, assets)]))
  return new Simulation(world, assets, views)
}

export function defaultAlternativeObjectives(world, actorIndex, baseGoal = '') {
  const items = world.items
  const aps = resolveLiveApertures(world).filter(a => a.valid !== false)
  const target = items.find((o, i) => i !== actorIndex && /target|bumper|goal/i.test(o.name))
  const paddle = items.find((o, i) => i !== actorIndex && o.dynamic && /pendulum paddle/i.test(o.name))
  const hasDominoes = items.some((o, i) => i !== actorIndex && o.kind === 'Domino' && o.dynamic)
  const list = []
  if (baseGoal?.trim()) list.push(baseGoal.trim())
  if (target) {
    const tName = target.name.replaceAll('_', ' ')
    list.push(`Hit ${tName}`)
    if (aps.length === 1 && aps[0].kind === 'doorway') {
      list.push(`Hit ${tName} through the doorway`)
      list.push(`Hit ${tName} through the doorway without touching doorway walls`)
      list.push(`Hit ${tName} without going through the doorway`)
      list.push(`Hit ${tName} never entering the doorway`)
    } else if (aps.length >= 2 && aps[0].kind === 'doorway') {
      list.push(`Hit ${tName} through the doorways`)
      list.push(`Hit ${tName} without going through the doorways`)
    } else if (aps.length >= 1 && aps[0].kind === 'opening') {
      list.push(`Hit ${tName} through the maze`)
      list.push(`Hit ${tName} without going through the maze`)
    } else if (aps.length === 1 && aps[0].kind === 'tunnel') {
      list.push(`Hit ${tName} through the tunnel`)
      list.push(`Hit ${tName} without going through the tunnel`)
    }
  }
  if (hasDominoes) {
    list.push('Knock over all the dominoes')
    if (paddle) list.push(`Knock over all the dominoes via ${paddle.name}`)
  }
  // Deduplicate ignoring optional "the " and case while preserving order
  const seen = new Set()
  return list.filter(g => {
    const k = g.trim().toLowerCase().replace(/\bthe\s+/g, '')
    if (!k || seen.has(k)) return false
    seen.add(k)
    return true
  })
}

export function remapGoalText(goalText, origWorld, modWorld) {
  if (!goalText) return goalText
  const idToNewNum = new Map(modWorld.items.map((o, i) => [o.id, i + 1]))
  return goalText.replace(/#(\d+)\b/g, (match, digits) => {
    const oldItem = origWorld.items[Number(digits) - 1]
    if (!oldItem) return match
    const newNum = idToNewNum.get(oldItem.id)
    return newNum != null ? '#' + newNum : match
  })
}

export function worldFingerprint(world) {
  const text = JSON.stringify({
    name: world.name,
    gravity: world.gravity,
    floor: world.floor,
    items: world.items.map(o => [o.id, o.kind, o.name, o.pos, o.size, o.rot, o.dynamic, o.mass, o.friction, o.bounce, o.vel, o.spin]),
    systems: world.systems ?? null,
    apertures: resolveLiveApertures(world).map(a => [a.id, a.valid, a.plane, a.xMin, a.xMax, a.yMin, a.yMax, a.zMin, a.zMax]),
  })
  let h = 2166136261
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619)
  return 'wf-' + (h >>> 0).toString(16).padStart(8, '0')
}

// Re-score the EXACT same candidate velocities against alternative objectives without replanning!
export function compareObjectivesFixedPool(world, actorIndex, actions, objectives, seconds, assets = new Map(), { allowActorSwap = false } = {}) {
  const baseActor = world.items[actorIndex]
  if (!baseActor?.dynamic) throw Error('Select a dynamic launch object before comparing objectives.')
  const pool = actions.filter(a => a.id !== 0).map(a => ({ id: a.id, vel: [...a.vel] }))
  const sim = createSim(world, assets)
  try {
    const frozenByActor = new Map([[actorIndex, freeze(sim, world, actorIndex)]])
    const rowsByGoal = []
    for (const goalText of objectives) {
      let comp
      try {
        comp = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
      } catch (e) {
        rowsByGoal.push({
          goal: goalText, error: e.message,
          actorId: baseActor.id, actorName: baseActor.name, actorSwapped: false,
          passCount: null, passIds: [], rows: [],
        })
        continue
      }
      const targetActorIdx = comp.goal.actor
      const targetActor = world.items[targetActorIdx]
      const actorSwapped = targetActorIdx !== actorIndex
      if (actorSwapped && !allowActorSwap) {
        rowsByGoal.push({
          goal: goalText,
          error: `Changes launch object from “${baseActor.name}” to “${targetActor.name}”. Enable “Allow actor swap” to replay the same velocities on a different body.`,
          actorId: targetActor.id, actorName: targetActor.name, actorSwapped: true,
          passCount: null, passIds: [], rows: [],
        })
        continue
      }
      if (!frozenByActor.has(targetActorIdx)) {
        frozenByActor.set(targetActorIdx, freeze(sim, world, targetActorIdx))
      }
      const f = { ...frozenByActor.get(targetActorIdx), goal: comp.goal }
      const scored = pool.map(a => {
        const r = simulate(f, a, seconds, false, 1)
        return {
          id: a.id,
          vel: a.vel,
          pass: r.score.pass,
          tests: r.score.tests.map(t => ({ pass: t.pass, detail: t.detail })),
        }
      })
      const passRows = scored.filter(s => s.pass)
      const failRows = scored.filter(s => !s.pass)
      rowsByGoal.push({
        goal: goalText,
        error: null,
        actorId: targetActor.id,
        actorName: targetActor.name,
        actorSwapped,
        passCount: passRows.length,
        passIds: passRows.map(s => s.id),
        samplePass: passRows[0] ?? null,
        sampleFail: failRows[0] ?? null,
        rows: scored,
      })
    }
    const base = rowsByGoal[0]
    const baseValid = Boolean(base && !base.error)
    const basePassSet = new Set(baseValid ? base.passIds : [])
    const comparisons = rowsByGoal.map((entry, idx) => {
      if (entry.error) {
        return {
          goal: entry.goal,
          error: entry.error,
          actorId: entry.actorId,
          actorName: entry.actorName,
          actorSwapped: entry.actorSwapped,
          passCount: null,
          total: pool.length,
          passIds: [],
          droppedFromBase: null,
          gainedOverBase: null,
          samplePassDetail: null,
          sampleDropId: null,
          sampleDropDetail: null,
        }
      }
      const set = new Set(entry.passIds)
      const comparable = idx > 0 && baseValid
      const dropped = comparable ? [...basePassSet].filter(id => !set.has(id)) : []
      const gained = comparable ? [...set].filter(id => !basePassSet.has(id)) : []
      const dropSample = dropped.length ? entry.rows.find(r => r.id === dropped[0]) : null
      return {
        goal: entry.goal,
        error: null,
        actorId: entry.actorId,
        actorName: entry.actorName,
        actorSwapped: entry.actorSwapped,
        passCount: entry.passCount,
        total: pool.length,
        passIds: entry.passIds,
        droppedFromBase: comparable ? dropped.length : null,
        gainedOverBase: comparable ? gained.length : null,
        samplePassDetail: entry.samplePass?.tests.map(t => t.detail).join(' · ') ?? null,
        sampleDropId: dropSample?.id ?? null,
        sampleDropDetail: dropSample?.tests.map(t => t.detail).join(' · ') ?? null,
      }
    })
    return {
      mode: allowActorSwap ? 'fixed-pool-actor-swap' : 'fixed-pool',
      note: allowActorSwap
        ? `Same ${pool.length} velocities re-scored without replanning (120 Hz · actor swap enabled).`
        : `Same ${pool.length} velocities re-scored on ${baseActor.name} without replanning (120 Hz).`,
      worldFingerprint: worldFingerprint(world),
      worldName: world.name,
      actorId: baseActor.id,
      actorName: baseActor.name,
      allowActorSwap,
      poolSize: pool.length,
      seconds,
      items: world.items.map(o => ({ id: o.id, name: o.name, dynamic: o.dynamic, mass: o.mass })),
      comparisons,
      velocities: pool,
    }
  } finally {
    sim.free()
  }
}

// Build physically grounded counterfactual world interventions available for this scene.
// Every intervention's apply(w, assets) derives its summary from the ACTUAL applied world
// (disclosing caps and no-ops) and refuses illegal/overlapping placements.
export function buildInterventions(world, actorIndex) {
  const actor = world.items[actorIndex]
  const list = []
  if (actor) {
    const upTarget = round3(actor.mass * 2)
    const upAfter = round3(Math.min(100, upTarget))
    const upMult = round3(upAfter / actor.mass)
    list.push({
      id: 'mass-2x',
      label: upAfter === actor.mass ? `${actor.name} mass (at 100 kg cap)` : upAfter < upTarget ? `Increase ${actor.name} mass (${upMult}× cap)` : `Double ${actor.name} mass (2×)`,
      summary: upAfter === actor.mass ? `${actor.mass} kg → ${upAfter} kg (no-op: already at 100 kg max)` : upAfter < upTarget ? `${actor.mass} kg → ${upAfter} kg (capped at 100 kg max; ${upMult}×)` : `${actor.mass} kg → ${upAfter} kg (2×)`,
      apply(w) {
        const a = w.items.find(o => o.id === actor.id)
        if (!a) return { ok: false, reason: `Launch object “${actor.name}” not found.` }
        const before = a.mass
        const target = round3(before * 2)
        const after = round3(Math.min(100, target))
        a.mass = after
        const mult = round3(after / before)
        if (after === before) {
          return { ok: true, noOp: true, summary: `${before} kg → ${after} kg (no-op: already at 100 kg max)`, effective: { massBefore: before, massAfter: after, multiplier: 1, capped: true } }
        }
        const capped = after < target
        const summary = capped
          ? `${before} kg → ${after} kg (capped at 100 kg max; ${mult}×)`
          : `${before} kg → ${after} kg (2×)`
        return { ok: true, noOp: false, summary, effective: { massBefore: before, massAfter: after, multiplier: mult, capped } }
      },
    })
    list.push({
      id: 'mass-0.5x',
      label: `Reduce ${actor.name} mass (down to 0.5×)`,
      summary: `${actor.mass} kg → ${round3(Math.max(0.05, actor.mass * 0.5))} kg`,
      apply(w) {
        const a = w.items.find(o => o.id === actor.id)
        if (!a) return { ok: false, reason: `Launch object “${actor.name}” not found.` }
        const before = a.mass
        const target = round3(before * 0.5)
        const after = round3(Math.max(0.05, target))
        a.mass = after
        const mult = round3(after / before)
        if (after === before) {
          return { ok: true, noOp: true, summary: `${before} kg → ${after} kg (no-op: already at 0.05 kg min)`, effective: { massBefore: before, massAfter: after, multiplier: 1, capped: true } }
        }
        const capped = after > target
        const summary = capped
          ? `${before} kg → ${after} kg (capped at 0.05 kg min; ${mult}×)`
          : `${before} kg → ${after} kg (0.5×)`
        return { ok: true, noOp: false, summary, effective: { massBefore: before, massAfter: after, multiplier: mult, capped } }
      },
    })
  }
  const aps = resolveLiveApertures(world).filter(a => a.valid !== false)
  const doorAp = aps.find(a => a.kind === 'doorway')
  if (doorAp?.deps?.required?.length) {
    list.push({
      id: 'remove-doorway',
      label: `Remove ${doorAp.name} partition`,
      summary: `Deletes ${doorAp.deps.required.length} doorway pieces`,
      apply(w) {
        const removed = []
        for (const wid of doorAp.deps.required) {
          if (w.items.some(o => o.id === wid)) {
            removeBody(w, wid)
            removed.push(wid)
          }
        }
        syncLiveApertures(w)
        if (!removed.length) return { ok: true, noOp: true, summary: 'No-op: doorway pieces already absent', effective: { removedIds: [] } }
        return { ok: true, noOp: false, summary: `Deleted ${removed.length} doorway piece${removed.length === 1 ? '' : 's'}`, effective: { removedIds: removed } }
      },
    })
  }
  const paddle = world.items.find(o => o.dynamic && /pendulum paddle/i.test(o.name))
  if (paddle) {
    list.push({
      id: 'lock-pendulum',
      label: `Lock ${paddle.name}`,
      summary: 'Fixes pendulum paddle static and removes hinge',
      apply(w) {
        const p = w.items.find(o => o.id === paddle.id)
        if (!p) return { ok: false, reason: `${paddle.name} not found.` }
        const wasDynamic = p.dynamic
        p.dynamic = false
        const beforeJ = w.systems?.joints?.length ?? 0
        if (w.systems?.joints) w.systems.joints = w.systems.joints.filter(j => j.a !== paddle.id && j.b !== paddle.id)
        const removedJ = beforeJ - (w.systems?.joints?.length ?? 0)
        return {
          ok: true,
          noOp: !wasDynamic && removedJ === 0,
          summary: `Locked ${paddle.name} (static, removed ${removedJ} hinge${removedJ === 1 ? '' : 's'})`,
          effective: { bodyId: paddle.id, dynamic: false, removedJoints: removedJ },
        }
      },
    })
  }
  if (world.systems?.fields?.some(f => f.enabled)) {
    list.push({
      id: 'disable-fields',
      label: 'Disable wind / boost fields',
      summary: `Switches off ${world.systems.fields.filter(f => f.enabled).length} active field(s)`,
      apply(w) {
        const disabled = []
        for (const f of w.systems?.fields ?? []) {
          if (f.enabled) { f.enabled = false; disabled.push(f.id) }
        }
        return {
          ok: true,
          noOp: !disabled.length,
          summary: disabled.length ? `Disabled ${disabled.length} active field${disabled.length === 1 ? '' : 's'}` : 'No-op: no active fields',
          effective: { disabledFieldIds: disabled },
        }
      },
    })
  }
  if (world.systems?.agents?.length) {
    list.push({
      id: 'disable-agents',
      label: 'Disable moving obstacle controllers',
      summary: `Stops ${world.systems.agents.length} active controller(s)`,
      apply(w) {
        const count = w.systems?.agents?.length ?? 0
        if (w.systems) w.systems.agents = []
        return {
          ok: true,
          noOp: count === 0,
          summary: count ? `Stopped ${count} active controller${count === 1 ? '' : 's'}` : 'No-op: no active controllers',
          effective: { removedAgentCount: count },
        }
      },
    })
  }
  const target = world.items.find((o, i) => i !== actorIndex && /target|bumper|goal/i.test(o.name))
  if (actor && target) {
    list.push({
      id: 'add-obstacle',
      label: 'Add mid-path blocker pillar',
      summary: 'Places a collision-free static pillar between actor and target',
      apply(w, assets = new Map()) {
        const a = w.items.find(o => o.id === actor.id)
        const t = w.items.find(o => o.id === target.id)
        if (!a || !t) return { ok: false, reason: 'Actor or target missing.' }
        const mx = round3((a.pos[0] + t.pos[0]) * 0.5)
        const mz = round3((a.pos[2] + t.pos[2]) * 0.5)
        const candidates = [[0, 0], [-1.2, 0], [1.2, 0], [-2.0, 0], [2.0, 0]]
        for (const [dx, dz] of candidates) {
          const px = round3(mx + dx), pz = round3(mz + dz)
          const pillar = make('Cylinder', [px, 1.05, pz], {
            name: 'Counterfactual pillar',
            size: [0.9, 2.1, 0.9],
            color: '#c84b28',
            dynamic: false,
          })
          // Ensure pillar stays clear of every existing body (including static dividers and dynamic targets!)
          const probeWorld = structuredClone(w)
          probeWorld.items.push(pillar)
          // Treat pillar as dynamic temporarily in preflightGeometry so static-static overlap with walls/dividers is ALSO checked!
          const staticConflict = probeWorld.items.slice(0, -1).some(o => {
            const pDyn = { ...pillar, dynamic: true }
            const testW = { ...probeWorld, items: [o, pDyn] }
            return preflightGeometry(testW, { tol: 0.004 }).length > 0
          })
          if (staticConflict) continue
          if (preflightGeometry(probeWorld, { tol: 0.004 }).length > 0) continue
          if (preflightRapier(probeWorld, { tol: 0.005, assets }).length > 0) continue
          w.items.push(pillar)
          return {
            ok: true,
            noOp: false,
            summary: `Placed pillar (⌀ 0.9 m) at x=${px} m, z=${pz} m`,
            effective: { bodyId: pillar.id, pos: [...pillar.pos], size: [...pillar.size] },
          }
        }
        return {
          ok: false,
          reason: 'No collision-free placement found for mid-path pillar — intervention unavailable.',
        }
      },
    })
  }
  list.push({
    id: 'gravity-moon',
    label: 'Switch to Moon gravity (1.62 m/s²)',
    summary: `${world.gravity} → 1.62 m/s²`,
    apply(w) {
      const before = w.gravity
      if (Math.abs(before - 1.62) < 1e-4) {
        return { ok: true, noOp: true, summary: 'No-op: gravity is already 1.62 m/s²', effective: { gravityBefore: before, gravityAfter: 1.62 } }
      }
      w.gravity = 1.62
      return { ok: true, noOp: false, summary: `${before} → 1.62 m/s²`, effective: { gravityBefore: before, gravityAfter: 1.62 } }
    },
  })
  return list
}

// Remap a compiled goal onto a modified world by stable body IDs so replaying works
// even when bodies are deleted (e.g., removing doorway walls shifts array indices!).
function remapGoalByIds(origWorld, origGoal, modWorld, actorId) {
  const idToIdx = new Map(modWorld.items.map((o, i) => [o.id, i]))
  const origIdxToId = idx => origWorld.items[idx]?.id
  const remap = idx => (idx == null ? null : idToIdx.get(origIdxToId(idx)) ?? null)
  const modActor = idToIdx.get(actorId)
  if (modActor == null) return { error: 'Launch object was removed in modified world.' }
  const rules = []
  for (const r of origGoal.rules) {
    const copy = structuredClone(r)
    if (copy.target != null) {
      const nt = remap(copy.target)
      if (nt == null) return { error: `Referenced body "${origWorld.items[copy.target]?.name}" was removed.` }
      copy.target = nt
    }
    if (copy.via != null) {
      const nv = remap(copy.via)
      if (nv == null) return { error: `Relay body "${origWorld.items[copy.via]?.name}" was removed.` }
      copy.via = nv
    }
    if (copy.after != null) {
      const na = remap(copy.after)
      if (na == null) return { error: `Ordered target "${origWorld.items[copy.after]?.name}" was removed.` }
      copy.after = na
    }
    if (copy.boundTarget != null) {
      const nb = remap(copy.boundTarget)
      if (nb == null) return { error: `Bound target "${origWorld.items[copy.boundTarget]?.name}" was removed.` }
      copy.boundTarget = nb
    }
    if (Array.isArray(copy.targets)) {
      const mapped = copy.targets.map(remap).filter(i => i != null)
      if (!mapped.length && (copy.kind === 'hitAll' || copy.kind === 'topple' || copy.kind === 'move' || copy.kind === 'chain')) {
        return { error: 'All target bodies were removed in modified world.' }
      }
      copy.targets = mapped
    }
    if (Array.isArray(copy.boundTargets)) {
      copy.boundTargets = copy.boundTargets.map(remap).filter(i => i != null)
    }
    rules.push(copy)
  }
  return { goal: { actor: modActor, rules }, actorIndex: modActor }
}

export function classifyPairedRates(origRates, modRates) {
  const oAllPass = origRates.every(Boolean)
  const oAllFail = origRates.every(x => !x)
  const mAllPass = modRates.every(Boolean)
  const mAllFail = modRates.every(x => !x)
  if ((!oAllPass && !oAllFail) || (!mAllPass && !mAllFail)) return 'TIMESTEP_SENSITIVE'
  if (oAllPass && mAllPass) return 'SURVIVED'
  if (oAllPass && mAllFail) return 'BROKEN'
  if (oAllFail && mAllPass) return 'RESCUED'
  return 'STILL_UNSOLVED'
}

export function compareWorldInterventions(world, actorIndex, goalText, selectedAction, passingPool, interventions, seconds, assets = new Map()) {
  const actorObj = world.items[actorIndex]
  if (!actorObj?.dynamic) throw Error('Select a dynamic launch object before running counterfactual comparison.')
  const actorId = actorObj.id
  const origComp = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
  if (origComp.goal.actor !== actorIndex) {
    throw Error(`Goal targets launch object “${world.items[origComp.goal.actor]?.name}” instead of selected actor “${actorObj.name}”.`)
  }
  // Deterministic 120 Hz subset of up to 24 nominal passing launches (NEVER silently insert a miss!)
  const testedPool = passingPool
    .filter(a => a && a.id !== 0 && a.score?.pass !== false)
    .sort((a, b) => a.id - b.id)
    .slice(0, 24)
    .map(a => ({ id: a.id, vel: [...a.vel] }))
  const testedPoolIds = testedPool.map(a => a.id)
  const sel = selectedAction != null ? { id: selectedAction.id, vel: [...selectedAction.vel] } : testedPool[0]
  if (!sel) throw Error('Select or find at least one launch before running counterfactual comparison.')

  // Baseline evaluation at 120 / 240 / 480 Hz on original world
  const origSim = createSim(world, assets)
  let origFrozen, origRates, origRatePass
  try {
    origFrozen = freeze(origSim, world, actorIndex)
    origFrozen.goal = origComp.goal
    origRates = [1, 2, 4].map(sub => simulate(origFrozen, sel, seconds, false, sub))
    origRatePass = origRates.map(r => r.score.pass)
  } finally {
    origSim.free()
  }

  const fmtRates = arr => arr.map(ok => (ok ? '✓' : '×')).join('/')
  const results = []
  for (const iv of interventions) {
    const modWorld = structuredClone(world)
    const applied = iv.apply(modWorld, assets) || { ok: true, summary: iv.summary, noOp: false, effective: null }
    syncLiveApertures(modWorld)
    const effSummary = applied.summary ?? iv.summary
    if (applied.ok === false) {
      results.push({
        id: iv.id,
        label: iv.label,
        summary: effSummary,
        effective: null,
        noOp: false,
        status: 'UNAVAILABLE',
        originalRates: origRatePass,
        selectedPass120: null,
        selectedPassAllRates: false,
        rates: null,
        pathShiftCm: null,
        survivedCount: null,
        survivedIds: [],
        testedCount: testedPool.length,
        testedPoolIds,
        reason: applied.reason || 'Intervention unavailable on this layout.',
        compileWarning: null,
        modifiedWorld: null,
      })
      continue
    }
    // Preflight the edited world before simulating or replanning!
    const preIssues = preflightRapier(modWorld, { tol: 0.005, assets })
    if (preIssues.length) {
      const top = preIssues[0]
      results.push({
        id: iv.id,
        label: iv.label,
        summary: effSummary,
        effective: applied.effective ?? null,
        noOp: Boolean(applied.noOp),
        status: 'UNAVAILABLE',
        originalRates: origRatePass,
        selectedPass120: null,
        selectedPassAllRates: false,
        rates: null,
        pathShiftCm: null,
        survivedCount: null,
        survivedIds: [],
        testedCount: testedPool.length,
        testedPoolIds,
        reason: `Edited world failed physical preflight: ${top.a} conflicts with ${top.b} (${(top.depth * 100).toFixed(1)} cm, ${top.kind}).`,
        compileWarning: null,
        modifiedWorld: null,
      })
      continue
    }
    const remapped = remapGoalByIds(world, origComp.goal, modWorld, actorId)
    if (remapped.error) {
      results.push({
        id: iv.id,
        label: iv.label,
        summary: effSummary,
        effective: applied.effective ?? null,
        noOp: Boolean(applied.noOp),
        status: 'INVALIDATED',
        originalRates: origRatePass,
        selectedPass120: null,
        selectedPassAllRates: false,
        rates: null,
        pathShiftCm: null,
        survivedCount: null,
        survivedIds: [],
        testedCount: testedPool.length,
        testedPoolIds,
        reason: remapped.error,
        compileWarning: remapped.error,
        modifiedWorld: modWorld,
      })
      continue
    }
    // Check whether the original goal still resolves cleanly on the modified world (e.g. deleted doorway -> INVALIDATED, not physics failure!)
    let compileWarning = null
    try {
      const reGoalText = remapGoalText(goalText, world, modWorld)
      compileScenario(reGoalText, { engine: 'rapier', world: modWorld, actor: remapped.actorIndex })
    } catch (e) {
      compileWarning = e.message
    }
    if (compileWarning) {
      results.push({
        id: iv.id,
        label: iv.label,
        summary: effSummary,
        effective: applied.effective ?? null,
        noOp: Boolean(applied.noOp),
        status: 'INVALIDATED',
        originalRates: origRatePass,
        selectedPass120: null,
        selectedPassAllRates: false,
        rates: null,
        pathShiftCm: null,
        survivedCount: null,
        survivedIds: [],
        testedCount: testedPool.length,
        testedPoolIds,
        reason: `Objective invalidated (not a physics failure): ${compileWarning}`,
        compileWarning,
        modifiedWorld: modWorld,
      })
      continue
    }
    const modSim = createSim(modWorld, assets)
    try {
      const modFrozen = freeze(modSim, modWorld, remapped.actorIndex)
      modFrozen.goal = remapped.goal
      const modRates = [1, 2, 4].map(sub => simulate(modFrozen, sel, seconds, false, sub))
      const ratePass = modRates.map(r => r.score.pass)
      const pathShiftCm = round3(deviation(origRates[0].path, modRates[0].path) * 100)
      const survivedIds = []
      for (const cand of testedPool) {
        const r = simulate(modFrozen, cand, seconds, false, 1)
        if (r.score.pass) survivedIds.push(cand.id)
      }
      const status = classifyPairedRates(origRatePass, ratePass)
      const failedTests = modRates[0].score.tests.filter(t => !t.pass).map(t => t.detail)
      const passTests = modRates[0].score.tests.map(t => t.detail).join(' · ')
      const reason = status === 'SURVIVED'
        ? passTests
        : status === 'RESCUED'
          ? `Rescued (failed original → passed modified): ${passTests}`
          : status === 'STILL_UNSOLVED'
            ? `Failed both original and modified: ${failedTests.join(' · ') || 'Unmet'}`
            : status === 'TIMESTEP_SENSITIVE'
              ? `Rate mismatch (orig ${fmtRates(origRatePass)} → mod ${fmtRates(ratePass)}): ${failedTests.join(' · ') || passTests}`
              : (failedTests.join(' · ') || 'Failed at finer physics rate (240/480 Hz)')
      results.push({
        id: iv.id,
        label: iv.label,
        summary: effSummary,
        effective: applied.effective ?? null,
        noOp: Boolean(applied.noOp),
        status,
        originalRates: origRatePass,
        selectedPass120: ratePass[0],
        selectedPassAllRates: ratePass.every(Boolean),
        rates: ratePass,
        pathShiftCm,
        survivedCount: survivedIds.length,
        survivedIds,
        testedCount: testedPool.length,
        testedPoolIds,
        reason,
        compileWarning: null,
        modifiedWorld: modWorld,
      })
    } finally {
      modSim.free()
    }
  }
  return {
    mode: 'counterfactual-interventions',
    worldFingerprint: worldFingerprint(world),
    worldName: world.name,
    actorId,
    actorName: actorObj.name,
    goal: goalText,
    selectedId: sel.id,
    selectedVel: sel.vel,
    originalRates: origRatePass,
    selectedRatesHz: [120, 240, 480],
    poolRateHz: 120,
    testedPoolSize: testedPool.length,
    testedPoolIds,
    seconds,
    results,
  }
}
