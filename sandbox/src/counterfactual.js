// Counterfactual comparison engine for Afterimage Explorer:
//   1. Fixed-pool objective comparison: re-scores the exact same batch velocities
//      against alternative goals without replanning (explicitly distinguished from
//      a fresh adaptive search).
//   2. World intervention comparison: replays the exact verified launch(es) on
//      counterfactual world edits (mass, gravity, remove doorway, lock mechanism,
//      disable wind/patrol, add obstacle), verifies at 120/240/480 Hz, explains
//      why solutions break, and supports 1-click replanning in the modified world.
import { effectInterventions } from './effects.js'
import { Simulation } from './runtime.js'
import { createView, make } from './world.js'
import { freeze, simulate, deviation } from './branches.js'
import { compileScenario } from './scenario.js'
import { removeBody } from './systems.js'
import { resolveLiveApertures, syncLiveApertures } from './apertures.js'
import { preflightGeometry, preflightRapier } from './preflight.js'
import { describe } from './interchange.js'

const round3 = x => Number(x.toFixed(3))

export function createSim(world, assets = new Map()) {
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
    if (!oldItem) return `[missing: #${digits}]`
    const newNum = idToNewNum.get(oldItem.id)
    // Never return an old #N that now points at a different body!
    return newNum != null ? '#' + newNum : `[removed: ${oldItem.name}]`
  })
}

function fnv1a(text) {
  let h = 2166136261
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619)
  return (h >>> 0).toString(16).padStart(8, '0')
}

// Content- and item-order-based deterministic fingerprint (ignores random body UUIDs!)
export function worldFingerprint(world) {
  // Ids are random, so each becomes its list and position. Every setting counts, including ones added later.
  const alias = new Map(world.items.map((o, i) => [o.id, 'body' + i]))
  for (const [list, rows] of Object.entries(world.systems ?? {}).sort(([a], [b]) => a < b ? -1 : 1)) {
    if (Array.isArray(rows)) rows.forEach((o, i) => { if (o?.id && !alias.has(o.id)) alias.set(o.id, list + i) })
  }
  const plain = v => Array.isArray(v) ? v.map(plain)
    : v && typeof v === 'object' ? Object.fromEntries(Object.keys(v).sort().flatMap(k => v[k] === undefined ? [] : [[k, plain(v[k])]]))
    : typeof v === 'string' ? alias.get(v) ?? v : v
  const systems = world.systems ? plain(world.systems) : null
  const text = JSON.stringify({
    name: world.name,
    gravity: world.gravity,
    floor: world.floor,
    items: world.items.map(o => [o.kind, o.name, o.pos, o.size, o.rot, o.dynamic, o.mass, o.friction, o.bounce, o.vel, o.spin ?? null, o.color ?? null, o.asset ?? null, o.box ?? null, ...(o.pieces ? ['pieces'] : []), ...(o.cavity ? [o.cavity] : []), ...(o.drag === undefined ? [] : [{ drag: o.drag }])]),
    systems,
    apertures: resolveLiveApertures(world).map(a => [a.name, a.kind, a.valid, a.plane, a.xMin, a.xMax, a.yMin, a.yMax, a.zMin, a.zMax]),
  })
  return 'wf-' + fnv1a(text)
}

export function poolFingerprint(pool) {
  return 'pf-' + fnv1a(JSON.stringify(pool.map(a => [a.id, a.vel])))
}

function issueKey(issue) {
  const pair = [issue.a, issue.b].sort().join('|')
  return `${issue.kind}|${pair}`
}

export function diffPreflightIssues(baseIssues, modIssues, tolDelta = 0.002) {
  const baseMap = new Map()
  for (const iss of baseIssues) {
    const k = issueKey(iss)
    baseMap.set(k, Math.max(baseMap.get(k) ?? 0, iss.depth ?? 0))
  }
  const introduced = []
  const preExisting = []
  for (const iss of modIssues) {
    const k = issueKey(iss)
    if (!baseMap.has(k) || (iss.depth ?? 0) > baseMap.get(k) + tolDelta) introduced.push(iss)
    else preExisting.push(iss)
  }
  return { introduced, preExisting }
}

export function needsDedicatedPass(goal) {
  return Boolean(goal?.rules?.some(r => (r.kind === 'hit' && r.via != null) || r.kind === 'chain'))
}

// Prepare fixed-pool objective comparison: compiles objectives, enforces actor-swap guard,
// reuses cached rows, and groups uncached goals by actor for single-pass physics execution.
export function prepareObjectiveComparison(world, actorIndex, actions, objectives, seconds, assets = new Map(), { allowActorSwap = false, cache = null } = {}) {
  const baseActor = world.items[actorIndex]
  if (!baseActor?.dynamic) throw Error('Select a dynamic launch object before comparing objectives.')
  const pool = actions.filter(a => a.id !== 0).map(a => ({ id: a.id, vel: [...a.vel] }))
  const fp = worldFingerprint(world)
  const pfp = poolFingerprint(pool)
  const cacheKey = (g, swap) => `${fp}|${pfp}|${actorIndex}|${seconds}|${swap ? 1 : 0}|${g}`
  const entries = []
  const uncached = []
  for (let i = 0; i < objectives.length; i++) {
    const goalText = objectives[i]
    const key = cacheKey(goalText, allowActorSwap)
    if (cache?.has(key)) {
      entries.push(cache.get(key))
      continue
    }
    let comp
    try {
      comp = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
    } catch (e) {
      const errEntry = {
        goal: goalText, error: e.message, cacheKey: key,
        actorId: baseActor.id, actorName: baseActor.name, actorSwapped: false,
        passCount: null, passIds: [], rows: [],
      }
      entries.push(errEntry)
      continue
    }
    const targetActorIdx = comp.goal.actor
    const targetActor = world.items[targetActorIdx]
    const actorSwapped = targetActorIdx !== actorIndex
    if (actorSwapped && !allowActorSwap) {
      const errEntry = {
        goal: goalText, cacheKey: key,
        error: `Changes launch object from “${baseActor.name}” to “${targetActor.name}”. Enable “Allow actor swap” to replay the same velocities on a different body.`,
        actorId: targetActor.id, actorName: targetActor.name, actorSwapped: true,
        passCount: null, passIds: [], rows: [],
      }
      entries.push(errEntry)
      continue
    }
    const slot = {
      idx: i, goal: goalText, cacheKey: key, comp,
      actorIdx: targetActorIdx, actorId: targetActor.id, actorName: targetActor.name, actorSwapped,
      dedicated: needsDedicatedPass(comp.goal),
    }
    entries.push(null)
    uncached.push(slot)
  }
  // Freeze only the actors needed for uncached jobs
  const tasks = []
  if (uncached.length) {
    const sim = createSim(world, assets)
    try {
      const frozenByActor = new Map()
      const getFrozen = idx => {
        if (!frozenByActor.has(idx)) frozenByActor.set(idx, freeze(sim, world, idx))
        return frozenByActor.get(idx)
      }
      const grouped = new Map()
      for (const slot of uncached) {
        if (slot.dedicated) {
          tasks.push({ frozen: getFrozen(slot.actorIdx), slots: [slot], singleGoal: true })
        } else {
          if (!grouped.has(slot.actorIdx)) grouped.set(slot.actorIdx, [])
          grouped.get(slot.actorIdx).push(slot)
        }
      }
      for (const [idx, slots] of grouped.entries()) {
        tasks.push({ frozen: getFrozen(idx), slots, singleGoal: false })
      }
    } finally {
      sim.free()
    }
  }
  return {
    baseMeta: {
      mode: allowActorSwap ? 'fixed-pool-actor-swap' : 'fixed-pool',
      note: allowActorSwap
        ? `Same ${pool.length} velocities re-scored without replanning (120 Hz · actor swap enabled).`
        : `Same ${pool.length} velocities re-scored on ${baseActor.name} without replanning (120 Hz).`,
      worldFingerprint: fp,
      poolFingerprint: pfp,
      worldName: world.name,
      baselineWorld: describe(world),
      actorId: baseActor.id,
      actorIndex,
      actorName: baseActor.name,
      allowActorSwap,
      poolSize: pool.length,
      seconds,
      items: world.items.map(o => ({ id: o.id, name: o.name, dynamic: o.dynamic, mass: o.mass })),
      velocities: pool,
    },
    pool,
    entries,
    tasks,
  }
}

export function buildObjectiveEntry(slot, scored) {
  const passRows = scored.filter(s => s.pass)
  const failRows = scored.filter(s => !s.pass)
  return {
    goal: slot.goal,
    cacheKey: slot.cacheKey,
    error: null,
    actorId: slot.actorId,
    actorName: slot.actorName,
    actorSwapped: slot.actorSwapped,
    passCount: passRows.length,
    passIds: passRows.map(s => s.id),
    samplePass: passRows[0] ?? null,
    sampleFail: failRows[0] ?? null,
    rows: scored,
  }
}

export function finalizeObjectiveComparison(baseMeta, entries) {
  const base = entries[0]
  const baseValid = Boolean(base && !base.error)
  const basePassSet = new Set(baseValid ? base.passIds : [])
  const comparisons = entries.map((entry, idx) => {
    if (entry.error) {
      return {
        goal: entry.goal,
        error: entry.error,
        actorId: entry.actorId,
        actorName: entry.actorName,
        actorSwapped: entry.actorSwapped,
        passCount: null,
        total: baseMeta.poolSize,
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
      total: baseMeta.poolSize,
      passIds: entry.passIds,
      droppedFromBase: comparable ? dropped.length : null,
      gainedOverBase: comparable ? gained.length : null,
      samplePassDetail: entry.samplePass?.tests.map(t => t.detail).join(' · ') ?? null,
      sampleDropId: dropSample?.id ?? null,
      sampleDropDetail: dropSample?.tests.map(t => t.detail).join(' · ') ?? null,
    }
  })
  return { ...baseMeta, comparisons }
}

// Re-score the EXACT same candidate velocities against alternative objectives without replanning!
export function compareObjectivesFixedPool(world, actorIndex, actions, objectives, seconds, assets = new Map(), { allowActorSwap = false, cache = null } = {}) {
  const prep = prepareObjectiveComparison(world, actorIndex, actions, objectives, seconds, assets, { allowActorSwap, cache })
  const { baseMeta, pool, entries, tasks } = prep
  for (const task of tasks) {
    const goals = task.slots.map(s => s.comp.goal)
    const buckets = task.slots.map(() => [])
    for (const a of pool) {
      if (task.singleGoal) {
        const r = simulate({ ...task.frozen, goal: goals[0] }, a, seconds, false, 1)
        buckets[0].push({ id: a.id, vel: a.vel, pass: r.score.pass, tests: r.score.tests.map(t => ({ pass: t.pass, detail: t.detail })) })
      } else {
        const r = simulate({ ...task.frozen, goal: null }, a, seconds, false, 1, goals)
        for (let gi = 0; gi < goals.length; gi++) {
          const sc = r.multiScores[gi]
          buckets[gi].push({ id: a.id, vel: a.vel, pass: sc.pass, tests: sc.tests.map(t => ({ pass: t.pass, detail: t.detail })) })
        }
      }
    }
    for (let gi = 0; gi < task.slots.length; gi++) {
      const slot = task.slots[gi]
      const entry = buildObjectiveEntry(slot, buckets[gi])
      entries[slot.idx] = entry
      cache?.set(slot.cacheKey, entry)
    }
  }
  return finalizeObjectiveComparison(baseMeta, entries)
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
        const baseGeomIssues = preflightGeometry(w, { tol: 0.004 })
        const baseRapIssues = preflightRapier(w, { tol: 0.005, assets })
        for (const [dx, dz] of candidates) {
          const px = round3(mx + dx), pz = round3(mz + dz)
          const pillar = make('Cylinder', [px, 1.05, pz], {
            name: 'Counterfactual pillar',
            size: [0.9, 2.1, 0.9],
            color: '#c84b28',
            dynamic: false,
          })
          // Ensure pillar stays clear of every existing body (only blocking conflicts involving the new pillar!)
          const probeWorld = structuredClone(w)
          probeWorld.items.push(pillar)
          const staticConflict = probeWorld.items.slice(0, -1).some(o => {
            const pDyn = { ...pillar, dynamic: true }
            const testW = { ...probeWorld, items: [o, pDyn] }
            return preflightGeometry(testW, { tol: 0.004 }).length > 0
          })
          if (staticConflict) continue
          if (diffPreflightIssues(baseGeomIssues, preflightGeometry(probeWorld, { tol: 0.004 })).introduced.length > 0) continue
          if (diffPreflightIssues(baseRapIssues, preflightRapier(probeWorld, { tol: 0.005, assets })).introduced.length > 0) continue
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
  list.push(...effectInterventions(world))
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
    // Every field of a rule that holds a body index. Missing one leaves an index pointing at another body.
    for (const key of ['target', 'subject', 'support', 'surface', 'via', 'after', 'boundTarget']) {
      if (!Number.isInteger(copy[key])) continue
      const to = remap(copy[key])
      if (to == null) return { error: `Your goal needs "${origWorld.items[copy[key]]?.name}", which was removed.` }
      copy[key] = to
    }
    for (const key of ['targets', 'subjects', 'boundTargets', 'sequence', 'causedBy']) {
      if (!Array.isArray(copy[key])) continue
      const mapped = copy[key].map(remap).filter(i => i != null)
      const chain = key === 'sequence' || key === 'causedBy'
      // Here the list only says what else is nearby. The goal is about the subject.
      if ((copy.kind === 'floats' || copy.kind === 'sinks') && key === 'targets') { copy[key] = mapped; continue }
      if (copy[key].length && (!mapped.length && key !== 'boundTargets' || chain && mapped.length < copy[key].length)) {
        return { error: chain ? 'A step of the chain your goal needs was removed.' : 'Everything your goal needs was removed.' }
      }
      copy[key] = mapped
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

export function prepareSingleIntervention(world, actorIndex, goalText, origComp, iv, testedPoolIds, assets = new Map(), basePreflightIssues = null) {
  const actorId = world.items[actorIndex].id
  const baseIssues = basePreflightIssues ?? preflightRapier(world, { tol: 0.005, assets })
  const modWorld = structuredClone(world)
  const applied = iv.apply(modWorld, assets) || { ok: true, summary: iv.summary, noOp: false, effective: null }
  syncLiveApertures(modWorld)
  const effSummary = applied.summary ?? iv.summary
  const makeStatic = (status, reason, { compileWarning = null, modifiedWorld = null, effective = applied.effective ?? null, existingConflicts = [] } = {}) => ({
    done: true,
    result: {
      id: iv.id, label: iv.label, summary: effSummary, effective,
      noOp: Boolean(applied.noOp), status,
      selectedPass120: null, selectedPassAllRates: false, rates: null,
      pathShiftCm: null, survivedCount: null, survivedIds: [],
      testedCount: testedPoolIds.length, testedPoolIds,
      reason, compileWarning, existingConflicts, modifiedWorld,
    },
  })
  if (applied.ok === false) return makeStatic('UNAVAILABLE', applied.reason || 'Intervention unavailable on this layout.', { effective: null })
  const modIssues = preflightRapier(modWorld, { tol: 0.005, assets })
  const { introduced, preExisting } = diffPreflightIssues(baseIssues, modIssues)
  if (introduced.length) {
    const top = introduced[0]
    return makeStatic('UNAVAILABLE', `Edit introduced physical conflict: ${top.a} conflicts with ${top.b} (${(top.depth * 100).toFixed(1)} cm, ${top.kind}).`, { existingConflicts: preExisting })
  }
  const remapped = remapGoalByIds(world, origComp.goal, modWorld, actorId)
  if (remapped.error) return makeStatic('INVALIDATED', remapped.error, { compileWarning: remapped.error, modifiedWorld: modWorld, existingConflicts: preExisting })
  let compileWarning = null
  try {
    compileScenario(remapGoalText(goalText, world, modWorld), { engine: 'rapier', world: modWorld, actor: remapped.actorIndex })
  } catch (e) {
    compileWarning = e.message
  }
  if (compileWarning) {
    return makeStatic('INVALIDATED', `Objective invalidated (not a physics failure): ${compileWarning}`, { compileWarning, modifiedWorld: modWorld, existingConflicts: preExisting })
  }
  const modSim = createSim(modWorld, assets)
  let modFrozen
  try {
    modFrozen = freeze(modSim, modWorld, remapped.actorIndex)
    modFrozen.goal = remapped.goal
  } finally {
    modSim.free()
  }
  return {
    done: false,
    id: iv.id, label: iv.label, summary: effSummary,
    effective: applied.effective ?? null, noOp: Boolean(applied.noOp),
    existingConflicts: preExisting,
    modWorld, modFrozen, testedPoolIds,
  }
}

export function finalizeInterventionRun(spec, origRatePass, { ratePass, pathShiftCm, survivedIds, tests0, origTouchedMovable }) {
  const fmtRates = arr => arr.map(ok => (ok ? '✓' : '×')).join('/')
  const isMassNoEffect = /^mass-/.test(spec.id) && pathShiftCm != null && pathShiftCm < 0.05 && origTouchedMovable === false
  const status = classifyPairedRates(origRatePass, ratePass)
  const failedTests = tests0.filter(t => !t.pass).map(t => t.detail)
  const passTests = tests0.map(t => t.detail).join(' · ')
  const baseReason = isMassNoEffect
    ? `no effect: never touches a movable body (path shift ${pathShiftCm.toFixed(1)} cm) · ${passTests || failedTests.join(' · ')}`
    : status === 'SURVIVED'
      ? passTests
      : status === 'RESCUED'
        ? `Rescued (failed original → passed modified): ${passTests}`
        : status === 'STILL_UNSOLVED'
          ? `Failed both original and modified: ${failedTests.join(' · ') || 'Unmet'}`
          : status === 'TIMESTEP_SENSITIVE'
            ? `Rate mismatch (orig ${fmtRates(origRatePass)} → mod ${fmtRates(ratePass)}): ${failedTests.join(' · ') || passTests}`
            : (failedTests.join(' · ') || 'Failed at finer physics rate (240/480 Hz)')
  const preNote = spec.existingConflicts?.length
    ? ` [Note: ${spec.existingConflicts.length} pre-existing overlap${spec.existingConflicts.length === 1 ? '' : 's'} unchanged (${spec.existingConflicts[0].a}/${spec.existingConflicts[0].b})]`
    : ''
  return {
    id: spec.id,
    label: spec.label,
    summary: spec.summary,
    effective: spec.effective,
    noOp: spec.noOp,
    noEffect: isMassNoEffect,
    noEffectReason: isMassNoEffect ? 'no effect: never touches a movable body' : null,
    status,
    originalRates: origRatePass,
    selectedPass120: ratePass[0],
    selectedPassAllRates: ratePass.every(Boolean),
    rates: ratePass,
    pathShiftCm,
    survivedCount: survivedIds.length,
    survivedIds,
    testedCount: spec.testedPoolIds.length,
    testedPoolIds: spec.testedPoolIds,
    reason: baseReason + preNote,
    existingConflicts: spec.existingConflicts ?? [],
    compileWarning: null,
    modifiedWorld: spec.modWorld,
  }
}

export function compareWorldInterventions(world, actorIndex, goalText, selectedAction, passingPool, interventions, seconds, assets = new Map()) {
  const actorObj = world.items[actorIndex]
  if (!actorObj?.dynamic) throw Error('Select a dynamic launch object before running counterfactual comparison.')
  const actorId = actorObj.id
  const origComp = compileScenario(goalText, { engine: 'rapier', world, actor: actorIndex })
  if (origComp.goal.actor !== actorIndex) {
    throw Error(`Goal targets launch object “${world.items[origComp.goal.actor]?.name}” instead of selected actor “${actorObj.name}”.`)
  }
  const testedPool = passingPool
    .filter(a => a && a.id !== 0 && a.score?.pass !== false)
    .sort((a, b) => a.id - b.id)
    .slice(0, 24)
    .map(a => ({ id: a.id, vel: [...a.vel] }))
  const testedPoolIds = testedPool.map(a => a.id)
  const sel = selectedAction != null ? { id: selectedAction.id, vel: [...selectedAction.vel] } : testedPool[0]
  if (!sel) throw Error('Select or find at least one launch before running counterfactual comparison.')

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

  const origTouchedMovable = (origRates[0].hits || []).some(([idx]) => idx !== actorIndex && Boolean(world.items[idx]?.dynamic))
  const basePreflightIssues = preflightRapier(world, { tol: 0.005, assets })
  const results = []
  for (const iv of interventions) {
    const prep = prepareSingleIntervention(world, actorIndex, goalText, origComp, iv, testedPoolIds, assets, basePreflightIssues)
    if (prep.done) {
      results.push({ ...prep.result, originalRates: origRatePass })
      continue
    }
    const modRates = [1, 2, 4].map(sub => simulate(prep.modFrozen, sel, seconds, false, sub))
    const ratePass = modRates.map(r => r.score.pass)
    const pathShiftCm = round3(deviation(origRates[0].path, modRates[0].path) * 100)
    const survivedIds = []
    for (const cand of testedPool) {
      if (simulate(prep.modFrozen, cand, seconds, false, 1).score.pass) survivedIds.push(cand.id)
    }
    results.push(finalizeInterventionRun(prep, origRatePass, {
      ratePass, pathShiftCm, survivedIds, origTouchedMovable,
      tests0: modRates[0].score.tests.map(t => ({ pass: t.pass, detail: t.detail })),
    }))
  }
  return {
    mode: 'counterfactual-interventions',
    worldFingerprint: worldFingerprint(world),
    worldName: world.name,
    baselineWorld: describe(world),
    actorId,
    actorIndex,
    actorName: actorObj.name,
    existingConflicts: basePreflightIssues,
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
