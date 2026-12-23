// Machine-checkable requirement verifier & 4-metric evaluator for text-to-scene writers.
import { createView } from '../src/world.js'
import { Simulation } from '../src/runtime.js'
import { freeze, simulate, checkSensitivity } from '../src/branches.js'
import { planner, bestFirst, automaticLimits } from '../src/planner.js'
import { compileScenario } from '../src/scenario.js'
import { preflightRapier } from '../src/preflight.js'
import { compileScene, runSettleTest } from '../src/scene-ir.js'

const dist3 = (a, b) => Math.hypot((a[0] - b[0]), (a[1] - b[1]), (a[2] - b[2]))
const distXZ = (a, b) => Math.hypot((a[0] - b[0]), (a[2] - b[2]))

function itemMatches(o, spec) {
  if (spec.kind && o.kind !== spec.kind) return false
  if (spec.dynamic !== undefined && Boolean(o.dynamic) !== Boolean(spec.dynamic)) return false
  if (spec.nameRe && !new RegExp(spec.nameRe, 'i').test(o.name || '')) return false
  return true
}

export function checkRequirements(item, buildResult) {
  const checks = item.checks || {}
  const reasons = []

  // Case 1: Expected refusal for unsupported physics / actuated machinery
  if (checks.expectRefusal) {
    if (buildResult.refused) {
      const re = new RegExp(checks.expectRefusal.reasonRe, 'i')
      if (re.test(buildResult.reason || '')) {
        return { ok: true, correctlyRefused: true, reasons: [] }
      }
      return {
        ok: false,
        correctlyRefused: false,
        reasons: [`Refused, but reason "${buildResult.reason}" did not name unsupported feature (${checks.expectRefusal.category})`],
      }
    }
    return {
      ok: false,
      correctlyRefused: false,
      reasons: [`Should have refused unsupported feature (${checks.expectRefusal.category}), but built a world instead`],
    }
  }

  // Case 2: Expected buildable world
  if (buildResult.refused || !buildResult.ok || !buildResult.world) {
    return { ok: false, correctlyRefused: false, reasons: [buildResult.reason || 'Failed to build'] }
  }

  const world = buildResult.world
  const items = world.items || []
  const actor = items[buildResult.actor]
  const openings = world.context?.extensions?.apertures || world.extensions?.apertures || []
  const sys = world.systems || { joints: [], fields: [], agents: [] }

  if (checks.minBodies && items.length < checks.minBodies) {
    reasons.push(`Too few bodies (${items.length} < ${checks.minBodies})`)
  }

  for (const rk of checks.requiredKinds || []) {
    const found = items.filter(o => itemMatches(o, rk)).length
    if (found < (rk.min || 1)) {
      reasons.push(`Needed >=${rk.min || 1} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
    }
  }

  for (const rm of checks.requiredMatches || []) {
    const found = items.filter(o => itemMatches(o, rm)).length
    if (found < (rm.min || 1)) {
      reasons.push(`Needed >=${rm.min || 1} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
    }
  }

  for (const rs of checks.requiredSize || []) {
    const re = new RegExp(rs.nameRe, 'i')
    const cands = items.filter(o => re.test(o.name || ''))
    const okSize = cands.some(o => {
      const sz = o.size?.[rs.axis]
      return Number.isFinite(sz) && sz >= rs.min && sz <= rs.max
    })
    if (!okSize) {
      reasons.push(`No body matching /${rs.nameRe}/i had axis ${rs.axis} size in [${rs.min}, ${rs.max}] m`)
    }
  }

  for (const rd of checks.requiredDistance || []) {
    const fromObj = rd.from === 'actor' ? actor : items.find(o => new RegExp(rd.from, 'i').test(o.name || ''))
    const re = new RegExp(rd.toRe, 'i')
    const targets = items.filter(o => re.test(o.name || ''))
    const apTargets = openings.filter(a => re.test(a.name || '') || re.test(a.kind || ''))
    const pts = [
      ...targets.map(o => o.pos),
      ...apTargets.map(a => [(a.xMin + a.xMax) / 2, (a.yMin + a.yMax) / 2, (a.zMin + a.zMax) / 2]),
    ]
    const okDist = fromObj && pts.some(p => {
      const d = distXZ(fromObj.pos, p)
      return d >= rd.min && d <= rd.max
    })
    if (!okDist) {
      reasons.push(`Distance from ${rd.from} to /${rd.toRe}/i not in [${rd.min}, ${rd.max}] m`)
    }
  }

  if (checks.requiredGravity) {
    const [lo, hi] = checks.requiredGravity
    if (!(world.gravity >= lo && world.gravity <= hi)) {
      reasons.push(`Gravity ${world.gravity} m/s^2 outside [${lo}, ${hi}]`)
    }
  }

  for (const ro of checks.requiredOpenings || []) {
    const re = new RegExp(ro.kindRe, 'i')
    const found = openings.filter(a => re.test(a.kind || '') || re.test(a.name || '')).length
    if (found < (ro.min || 1)) {
      reasons.push(`Needed >=${ro.min || 1} opening matching /${ro.kindRe}/i, found ${found}`)
    }
  }

  if (checks.requiredSystems) {
    const rs = checks.requiredSystems
    if (rs.minJoints && (sys.joints?.length || 0) < rs.minJoints) {
      reasons.push(`Needed >=${rs.minJoints} joints, found ${sys.joints?.length || 0}`)
    }
    if (rs.minFields && (sys.fields?.length || 0) < rs.minFields) {
      reasons.push(`Needed >=${rs.minFields} force fields, found ${sys.fields?.length || 0}`)
    }
    if (rs.minMovers && (sys.agents?.length || 0) < rs.minMovers) {
      reasons.push(`Needed >=${rs.minMovers} moving controllers, found ${sys.agents?.length || 0}`)
    }
  }

  if (checks.requiredActor) {
    const ra = checks.requiredActor
    if (!actor) reasons.push('Missing launch actor')
    else {
      if (ra.kind && actor.kind !== ra.kind) reasons.push(`Actor kind is ${actor.kind}, expected ${ra.kind}`)
      if (ra.dynamic && !actor.dynamic) reasons.push('Actor is not dynamic')
      if (ra.nameRe && !new RegExp(ra.nameRe, 'i').test(actor.name || '')) reasons.push(`Actor "${actor.name}" does not match /${ra.nameRe}/i`)
      if (ra.minMass && (actor.mass || 0) < ra.minMass) reasons.push(`Actor mass ${actor.mass} < ${ra.minMass} kg`)
      if (ra.minY && (actor.pos?.[1] || 0) < ra.minY) reasons.push(`Actor Y ${actor.pos?.[1]} < ${ra.minY} m`)
    }
  }

  for (const rf of checks.requiredFrictionMax || []) {
    const re = new RegExp(rf.nameRe, 'i')
    const okF = items.some(o => re.test(o.name || '') && (o.friction ?? 0.5) <= rf.max)
    if (!okF) reasons.push(`No body matching /${rf.nameRe}/i has friction <= ${rf.max}`)
  }

  for (const rb of checks.requiredBounceMin || []) {
    const re = new RegExp(rb.nameRe, 'i')
    const okB = items.some(o => re.test(o.name || '') && (o.bounce ?? 0.2) >= rb.min)
    if (!okB) reasons.push(`No body matching /${rb.nameRe}/i has bounce >= ${rb.min}`)
  }

  for (const rel of checks.requiredRelations || []) {
    const findA = items.filter(o => new RegExp(rel.aRe, 'i').test(o.name || ''))
    const findB = rel.bRe === 'actor' ? (actor ? [actor] : []) : items.filter(o => new RegExp(rel.bRe, 'i').test(o.name || ''))
    if (rel.rel === 'above') {
      const okR = findA.some(a => findB.some(b => a.pos[1] > b.pos[1] + 0.05))
      if (!okR) reasons.push(`Relation failed: /${rel.aRe}/i not above /${rel.bRe}/i`)
    } else if (rel.rel === 'between_x') {
      const findC = items.filter(o => new RegExp(rel.cRe, 'i').test(o.name || ''))
      const okR = findA.some(a => findB.some(b => findC.some(c =>
        (a.pos[0] > Math.min(b.pos[0], c.pos[0]) + 0.1) && (a.pos[0] < Math.max(b.pos[0], c.pos[0]) - 0.1)
      )))
      if (!okR) reasons.push(`Relation failed: /${rel.aRe}/i not between /${rel.bRe}/i and /${rel.cRe}/i along X`)
    }
  }

  if (checks.goalMustCompile) {
    try {
      const comp = compileScenario(buildResult.goal, { engine: 'rapier', world, actor: buildResult.actor })
      if (checks.goalMustInclude) {
        const joined = [buildResult.goal, ...(comp.lines || [])].join(' ')
        if (!new RegExp(checks.goalMustInclude, 'i').test(joined)) {
          reasons.push(`Compiled goal "${joined}" missing /${checks.goalMustInclude}/i`)
        }
      }
    } catch (err) {
      reasons.push(`Goal failed to compile: ${err.message}`)
    }
  }

  return { ok: reasons.length === 0, correctlyRefused: false, reasons }
}

export async function evaluateWriter(writer, prompts, { solve = true, launchCount = 128 } = {}) {
  const assets = new Map()
  const rows = []
  let compiledOrRefused = 0
  let passedPreflightAndSettle = 0
  let metAllRequirements = 0
  let solved3Rate = 0
  let refusedCorrectly = 0
  let buildableTotal = 0
  let unsupportedTotal = 0

  for (const item of prompts) {
    const isUnsupported = Boolean(item.checks?.expectRefusal)
    if (isUnsupported) unsupportedTotal++
    else buildableTotal++

    let res
    try {
      res = await writer.generate(item.prompt, { seed: 1 })
    } catch (err) {
      res = { ok: false, refused: false, reason: err.message }
    }

    // If the writer returned an uncompiled afterimage-scene spec, compile it here
    let compiledWorld = res.world || null
    let actor = res.actor
    let goal = res.goal
    let seconds = res.seconds ?? 5
    let expectMotionIds = res.expectMotionIds
    let compileOk = false
    let preflightSettleOk = false
    let reqRes = { ok: false, correctlyRefused: false, reasons: [] }
    let solved = false
    let passCount = 0
    let failStage = null
    let detail = ''

    if (res.refused) {
      reqRes = checkRequirements(item, res)
      if (reqRes.correctlyRefused) {
        compileOk = true
        preflightSettleOk = true
        solved = true // correctly refused unsupported physics counts on every metric or separately reported
        refusedCorrectly++
      } else {
        failStage = isUnsupported ? 'wrong_refusal_reason' : 'refused_buildable'
        detail = res.reason || 'refused'
      }
    } else if (res.ok) {
      try {
        if (res.spec && !compiledWorld) {
          const c = compileScene(res.spec, { runSettle: false, runRapierPreflight: false })
          compiledWorld = c.world
          actor = c.actor
          goal = c.goal
          seconds = c.seconds
          expectMotionIds = c.expectMotionIds
        }
        if (!compiledWorld) throw Error('Writer returned ok=true without world or spec')
        compileOk = true
      } catch (err) {
        failStage = 'compile'
        detail = err.message
      }

      if (compileOk) {
        const rapierIssues = preflightRapier(compiledWorld, { tol: 0.008 })
        const settleIssues = runSettleTest(compiledWorld, { expectMotionIds })
        if (!rapierIssues.length && !settleIssues.length) {
          preflightSettleOk = true
        } else {
          failStage = rapierIssues.length ? 'preflight' : 'settle'
          detail = rapierIssues.length
            ? `Overlap ${rapierIssues[0].a}/${rapierIssues[0].b} (${(rapierIssues[0].depth * 100).toFixed(1)} cm)`
            : settleIssues[0].fix
        }

        reqRes = checkRequirements(item, { ok: true, refused: false, world: compiledWorld, actor, goal })
        if (!reqRes.ok && !failStage) {
          failStage = isUnsupported ? 'false_acceptance' : 'requirements'
          detail = reqRes.reasons.join('; ')
        }

        if (solve && !isUnsupported && preflightSettleOk && reqRes.ok) {
          const views = new Map(compiledWorld.items.map(o => [o.id, createView(o, assets)]))
          const sim = new Simulation(compiledWorld, assets, views)
          try {
            const f = freeze(sim, compiledWorld, actor)
            const comp = compileScenario(goal, { engine: 'rapier', world: compiledWorld, actor })
            f.goal = comp.goal
            const auto = automaticLimits(compiledWorld, comp.goal, seconds)
            const next = planner(compiledWorld, comp.goal, { count: launchCount, seconds, ...auto })
            const trials = []
            for (let round = 0; round < 3; round++) {
              for (const a of next(round, trials)) trials.push(simulate(f, a, seconds, false, 1))
            }
            const passing = trials.slice(1).filter(r => r.score.pass).sort(bestFirst)
            passCount = passing.length
            for (const cand of passing.slice(0, 8)) {
              const full = simulate(f, cand, seconds, true, 1)
              const sens = checkSensitivity(f, full, seconds)
              if (sens.every(t => !t.goalChanged)) {
                solved = true
                break
              }
            }
            if (!solved) {
              failStage = 'unsolved_3rate'
              detail = `${passCount}/${launchCount - 1} passed at 120 Hz; 0 verified at 120/240/480 Hz`
            }
          } catch (err) {
            failStage = 'solve_error'
            detail = err.message
          } finally {
            sim.free()
          }
        }
      }
    } else {
      failStage = 'writer_error'
      detail = res.reason || 'Could not parse'
    }

    if (compileOk) compiledOrRefused++
    if (preflightSettleOk) passedPreflightAndSettle++
    if (reqRes.ok) metAllRequirements++
    if (solved) solved3Rate++

    rows.push({
      id: item.id,
      in25: Boolean(item.in25),
      prompt: item.prompt,
      unsupported: isUnsupported,
      compileOk,
      preflightSettleOk,
      reqOk: reqRes.ok,
      solved3Rate: solved,
      correctlyRefused: reqRes.correctlyRefused,
      passCount,
      failStage,
      detail,
      assumptions: res.assumptions || [],
    })
  }

  return {
    writer: writer.name,
    total: prompts.length,
    buildableTotal,
    unsupportedTotal,
    refusedCorrectly,
    // 4 separate metrics (both total including correct refusals AND buildable-only breakdown)
    compiledOrRefused,
    passedPreflightAndSettle,
    metAllRequirements,
    solved3Rate,
    buildable: {
      compiled: rows.filter(r => !r.unsupported && r.compileOk).length,
      preflightAndSettle: rows.filter(r => !r.unsupported && r.preflightSettleOk).length,
      metAllRequirements: rows.filter(r => !r.unsupported && r.reqOk).length,
      solved3Rate: rows.filter(r => !r.unsupported && r.solved3Rate).length,
    },
    rows,
  }
}
