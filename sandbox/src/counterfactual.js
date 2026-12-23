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
import { pairPenetration } from './preflight.js'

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
export function buildInterventions(world, actorIndex) {
  const actor = world.items[actorIndex]
  const list = []
  if (actor) {
    list.push({
      id: 'mass-2x',
      label: `Double ${actor.name} mass (2×)`,
      summary: `${actor.mass} kg → ${round3(actor.mass * 2)} kg`,
      apply(w) {
        const a = w.items.find(o => o.id === actor.id)
        if (a) a.mass = round3(Math.min(100, a.mass * 2))
      },
    })
    list.push({
      id: 'mass-0.5x',
      label: `Halve ${actor.name} mass (0.5×)`,
      summary: `${actor.mass} kg → ${round3(Math.max(0.05, actor.mass * 0.5))} kg`,
      apply(w) {
        const a = w.items.find(o => o.id === actor.id)
        if (a) a.mass = round3(Math.max(0.05, a.mass * 0.5))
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
        for (const wid of doorAp.deps.required) removeBody(w, wid)
        syncLiveApertures(w)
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
        if (p) p.dynamic = false
        if (w.systems?.joints) w.systems.joints = w.systems.joints.filter(j => j.a !== paddle.id && j.b !== paddle.id)
      },
    })
  }
  if (world.systems?.fields?.some(f => f.enabled)) {
    list.push({
      id: 'disable-fields',
      label: 'Disable wind / boost fields',
      summary: `Switches off ${world.systems.fields.filter(f => f.enabled).length} active field(s)`,
      apply(w) {
        for (const f of w.systems?.fields ?? []) f.enabled = false
      },
    })
  }
  if (world.systems?.agents?.length) {
    list.push({
      id: 'disable-agents',
      label: 'Disable moving obstacle controllers',
      summary: `Stops ${world.systems.agents.length} active controller(s)`,
      apply(w) {
        if (w.systems) w.systems.agents = []
      },
    })
  }
  const target = world.items.find((o, i) => i !== actorIndex && /target|bumper|goal/i.test(o.name))
  if (actor && target) {
    list.push({
      id: 'add-obstacle',
      label: 'Add mid-path blocker pillar',
      summary: 'Places a static pillar halfway between actor and target',
      apply(w) {
        const a = w.items.find(o => o.id === actor.id)
        const t = w.items.find(o => o.id === target.id)
        if (!a || !t) return
        const mx = round3((a.pos[0] + t.pos[0]) * 0.5)
        const mz = round3((a.pos[2] + t.pos[2]) * 0.5)
        const pillar = make('Cylinder', [mx, 1.05, mz], {
          name: 'Counterfactual pillar',
          size: [0.9, 2.1, 0.9],
          color: '#c84b28',
          dynamic: false,
        })
        // Nudge along X if right on top of an existing doorway or body
        for (const dx of [0, -1.2, 1.2, -2.0, 2.0]) {
          pillar.pos[0] = round3(mx + dx)
          const overlaps = w.items.some(o => pairPenetration(pillar, o) > 0.004)
          if (!overlaps) break
        }
        w.items.push(pillar)
      },
    })
  }
  list.push({
    id: 'gravity-moon',
    label: 'Switch to Moon gravity (1.62 m/s²)',
    summary: `${world.gravity} → 1.62 m/s²`,
    apply(w) { w.gravity = 1.62 },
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

export function compareWorldInterventions(world, actorIndex, goalText, selectedAction, passingPool, interventions, seconds, assets = new Map()) {
  const actorObj = world.items[actorIndex]
  if (!actorObj?.dynamic) throw Error('Select a dynamic launch object before running counterfactual comparison.')
  const actorId = actorObj.id
  const origComp = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
  if (origComp.goal.actor !== actorIndex) {
    throw Error(`Goal targets launch object “${world.items[origComp.goal.actor]?.name}” instead of selected actor “${actorObj.name}”.`)
  }
  const testedPool = passingPool.filter(a => a && a.id !== 0).slice(0, 24).map(a => ({ id: a.id, vel: [...a.vel] }))
  const sel = selectedAction != null ? { id: selectedAction.id, vel: [...selectedAction.vel] } : testedPool[0]
  if (!sel) throw Error('Select or find at least one launch before running counterfactual comparison.')

  // Baseline evaluation at 120 / 240 / 480 Hz on original world
  const origSim = createSim(world, assets)
  let origFrozen, origRates
  try {
    origFrozen = freeze(origSim, world, actorIndex)
    origFrozen.goal = origComp.goal
    origRates = [1, 2, 4].map(sub => simulate(origFrozen, sel, seconds, false, sub))
  } finally {
    origSim.free()
  }

  const results = []
  for (const iv of interventions) {
    const modWorld = structuredClone(world)
    iv.apply(modWorld)
    syncLiveApertures(modWorld)
    const remapped = remapGoalByIds(world, origComp.goal, modWorld, actorId)
    if (remapped.error) {
      results.push({
        id: iv.id,
        label: iv.label,
        summary: iv.summary,
        status: 'INVALIDATED',
        selectedPass120: false,
        selectedPassAllRates: false,
        rates: [false, false, false],
        pathShiftCm: null,
        survivedCount: 0,
        testedCount: testedPool.length,
        reason: remapped.error,
        modifiedWorld: modWorld,
      })
      continue
    }
    // Also check whether recompiling the goal directly would flag an invalidated opening
    let compileWarning = null
    try {
      compileScenario(goalText, { engine: 'rapier', world: modWorld, actor: remapped.actorIndex })
    } catch (e) {
      compileWarning = e.message
    }
    const modSim = createSim(modWorld, assets)
    try {
      const modFrozen = freeze(modSim, modWorld, remapped.actorIndex)
      modFrozen.goal = remapped.goal
      const modRates = [1, 2, 4].map(sub => simulate(modFrozen, sel, seconds, false, sub))
      const ratePass = modRates.map(r => r.score.pass)
      const pathShiftCm = round3(deviation(origRates[0].path, modRates[0].path) * 100)
      let survivedCount = 0
      for (const cand of testedPool) {
        const r = simulate(modFrozen, cand, seconds, false, 1)
        if (r.score.pass) survivedCount++
      }
      const failedTests = modRates[0].score.tests.filter(t => !t.pass).map(t => t.detail)
      const allPass = ratePass.every(Boolean)
      const anyPass = ratePass.some(Boolean)
      const status = compileWarning && !ratePass[0]
        ? 'INVALIDATED'
        : allPass
          ? 'SURVIVED'
          : anyPass
            ? 'TIMESTEP_SENSITIVE'
            : 'BROKEN'
      const reason = allPass
        ? modRates[0].score.tests.map(t => t.detail).join(' · ')
        : (failedTests.join(' · ') || compileWarning || 'Failed at finer physics rate (240/480 Hz)')
      results.push({
        id: iv.id,
        label: iv.label,
        summary: iv.summary,
        status,
        selectedPass120: ratePass[0],
        selectedPassAllRates: allPass,
        rates: ratePass,
        pathShiftCm,
        survivedCount,
        testedCount: testedPool.length,
        reason,
        compileWarning,
        modifiedWorld: modWorld,
      })
    } finally {
      modSim.free()
    }
  }
  return {
    mode: 'counterfactual-interventions',
    goal: goalText,
    selectedId: sel.id,
    selectedVel: sel.vel,
    originalRates: origRates.map(r => r.score.pass),
    testedPoolSize: testedPool.length,
    seconds,
    results,
  }
}
