// Strict, honest benchmark evaluator for text-to-scene writers.
// Primary metric: `faithful` — every requested item present, no forbidden/excluded items,
// and the USER'S OWN typed goal sentence kept unchanged and compilable against the built world.
// Correct refusals on unsupported physics are reported strictly on their OWN separate line,
// never added into buildable compiled/settled/faithful/solved scores.
import { createView } from '../src/world.js'
import { Simulation } from '../src/runtime.js'
import { freeze, simulate, checkSensitivity } from '../src/branches.js'
import { planner, bestFirst, automaticLimits } from '../src/planner.js'
import { compileScenario } from '../src/scenario.js'
import { preflightRapier, worldAABB } from '../src/preflight.js'
import { distXZ, aabbGap, isRestingOn, evaluateRelation } from '../src/placements.js'
import { compileScene, runSettleTest } from '../src/scene-ir.js'
import { splitPromptSentences, goalsMatch } from '../src/coverage.js'

function itemMatches(o, spec, { includeId = false } = {}) {
  if (spec.kind && o.kind !== spec.kind) return false
  if (spec.dynamic !== undefined && Boolean(o.dynamic) !== Boolean(spec.dynamic)) return false
  if (spec.nameRe) {
    const re = new RegExp(spec.nameRe, 'i')
    if (!re.test(o.name || '') && !(includeId && re.test(o.id || ''))) return false
  }
  return true
}

function selectBodies(items, actor, sel) {
  if (!sel) return []
  if (sel === 'actor') return actor ? [actor] : []
  return items.filter(o => itemMatches(o, sel))
}

function checkPlacement(p, items, actor, openings, sys) {
  const aList = selectBodies(items, actor, p.a)
  const bList = p.b?.openingRe ? [] : selectBodies(items, actor, p.b)
  const cList = p.c?.openingRe ? [] : selectBodies(items, actor, p.c)
  const openingB = p.b?.openingRe
    ? openings.find(ap => new RegExp(p.b.openingRe, 'i').test(ap.kind || '') || new RegExp(p.b.openingRe, 'i').test(ap.name || ''))
    : null
  const openingC = p.c?.openingRe
    ? openings.find(ap => new RegExp(p.c.openingRe, 'i').test(ap.kind || '') || new RegExp(p.c.openingRe, 'i').test(ap.name || ''))
    : null
  const refBody = p.ref ? selectBodies(items, actor, p.ref)[0] : actor
  const res = evaluateRelation(p.relation, aList, bList, cList, {
    items, actor, openings, sys,
    mode: p.mode || (p.relation === 'on' || p.relation === 'on_slope' || p.relation === 'on_floor' ? 'all' : 'any'),
    maxGap: p.maxGap ?? 3.0,
    minLevels: p.minLevels ?? 2,
    refBody,
    openingB,
    openingC,
  })
  return res.ok ? null : `Placement "${p.relation}" failed: ${res.detail}`
}

export function checkFaithfulness(item, buildResult) {
  const checks = item.checks || {}
  const reasons = []

  // Case 1: Unsupported physics prompt (scored on its own separate refusal line)
  if (checks.expectRefusal) {
    if (buildResult.refused) {
      const re = new RegExp(checks.expectRefusal.reasonRe, 'i')
      if (re.test(buildResult.reason || '')) {
        return { faithful: false, correctlyRefused: true, goalChanged: false, reasons: [] }
      }
      return {
        faithful: false,
        correctlyRefused: false,
        goalChanged: false,
        reasons: [`Refused, but reason "${buildResult.reason}" did not name unsupported feature (${checks.expectRefusal.category})`],
      }
    }
    return {
      faithful: false,
      correctlyRefused: false,
      goalChanged: false,
      reasons: [`Should have refused unsupported feature (${checks.expectRefusal.category}), but built a world instead`],
    }
  }

  // Case 2: Buildable prompt
  if (buildResult.refused || !buildResult.ok || !buildResult.world) {
    return { faithful: false, correctlyRefused: false, goalChanged: false, reasons: [buildResult.reason || 'Failed to build'] }
  }

  const world = buildResult.world
  const items = world.items || []
  const actor = items[buildResult.actor]
  const openings = world.context?.extensions?.apertures || []
  const sys = world.systems || { joints: [], fields: [], agents: [] }

  // 1. Forbidden / explicitly excluded objects ("no goalkeeper", "on the floor" without high platform)
  // Check BOTH body name AND body id (so a group named "goalkeeper" whose child parts are named "Left post" still fails!)
  for (const fm of checks.forbiddenMatches || []) {
    const found = items.filter(o => itemMatches(o, fm, { includeId: true }))
    if (found.length) {
      reasons.push(`Included forbidden/excluded object matching /${fm.nameRe}/i (${found.map(o => `${o.name} [${o.id}]`).join(', ')})`)
    }
    if (fm.nameRe) {
      const re = new RegExp(fm.nameRe, 'i')
      const badAp = openings.filter(a => re.test(a.name || '') || re.test(a.id || ''))
      if (badAp.length) {
        reasons.push(`Included forbidden/excluded opening matching /${fm.nameRe}/i (${badAp.map(a => `${a.name} [${a.id}]`).join(', ')})`)
      }
    }
  }

  // 2. Required object kinds & counts (supports exact, min, and max!)
  for (const rk of checks.requiredKinds || []) {
    const found = items.filter(o => itemMatches(o, rk)).length
    if (rk.exact !== undefined) {
      if (found !== rk.exact) reasons.push(`Needed exact ${rk.exact} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
    } else {
      if (found < (rk.min || 1)) reasons.push(`Needed >=${rk.min || 1} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
      if (rk.max !== undefined && found > rk.max) reasons.push(`Needed <=${rk.max} ${rk.dynamic ? 'dynamic ' : ''}${rk.kind}, found ${found}`)
    }
  }
  for (const rm of checks.requiredMatches || []) {
    const found = items.filter(o => itemMatches(o, rm)).length
    if (rm.exact !== undefined) {
      if (found !== rm.exact) reasons.push(`Needed exact ${rm.exact} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
    } else {
      if (found < (rm.min || 1)) reasons.push(`Needed >=${rm.min || 1} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
      if (rm.max !== undefined && found > rm.max) reasons.push(`Needed <=${rm.max} body matching /${rm.nameRe}/i${rm.dynamic ? ' (dynamic)' : ''}, found ${found}`)
    }
  }

  // 2b. Undeclared extra dynamic objects check (fail unrequested extra dynamic bodies!)
  if (checks.maxDynamic !== undefined) {
    const dynCount = items.filter(o => o.dynamic).length
    if (dynCount > checks.maxDynamic) {
      reasons.push(`Scene has ${dynCount} dynamic bodies, exceeding expected ${checks.maxDynamic} (undeclared extra object)`)
    }
  }
  if (checks.allowedDynamicRe) {
    const allowRe = new RegExp(checks.allowedDynamicRe, 'i')
    const extras = items.filter(o => o.dynamic && !allowRe.test(o.name || '') && !allowRe.test(o.kind || ''))
    if (extras.length) {
      reasons.push(`Undeclared extra dynamic object(s): ${extras.map(o => o.name).join(', ')}`)
    }
  }

  // 2c. Explicit spatial placement checks (on, on_floor, at_top_of, at_bottom_of, in_front_of, behind, between, hanging_above, leaning_on, stacked, across, on_far_side, around_corner, next_to)
  for (const rp of checks.requiredPlacements || []) {
    const err = checkPlacement(rp, items, actor, openings, sys)
    if (err) reasons.push(err)
  }

  // 3. Explicit sizes, distances, gravity, openings, systems, actor
  for (const rs of checks.requiredSize || []) {
    const re = new RegExp(rs.nameRe, 'i')
    const okSize = items.filter(o => re.test(o.name || '')).some(o => {
      const sz = o.size?.[rs.axis]
      return Number.isFinite(sz) && sz >= rs.min && sz <= rs.max
    })
    if (!okSize) reasons.push(`No body matching /${rs.nameRe}/i had axis ${rs.axis} size in [${rs.min}, ${rs.max}] m`)
  }
  for (const rd of checks.requiredDistance || []) {
    const fromObj = rd.from === 'actor' ? actor : items.find(o => new RegExp(rd.from, 'i').test(o.name || ''))
    const re = new RegExp(rd.toRe, 'i')
    const pts = [
      ...items.filter(o => re.test(o.name || '')).map(o => o.pos),
      ...openings.filter(a => re.test(a.name || '') || re.test(a.kind || '')).map(a => [(a.xMin + a.xMax) / 2, (a.yMin + a.yMax) / 2, (a.zMin + a.zMax) / 2]),
    ]
    const okDist = fromObj && pts.some(p => { const d = distXZ(fromObj.pos, p); return d >= rd.min && d <= rd.max })
    if (!okDist) reasons.push(`Distance from ${rd.from} to /${rd.toRe}/i not in [${rd.min}, ${rd.max}] m`)
  }
  if (checks.requiredGravity) {
    const [lo, hi] = checks.requiredGravity
    if (!(world.gravity >= lo && world.gravity <= hi)) reasons.push(`Gravity ${world.gravity} outside [${lo}, ${hi}]`)
  }
  for (const ro of checks.requiredOpenings || []) {
    const re = new RegExp(ro.kindRe, 'i')
    const found = openings.filter(a => re.test(a.kind || '') || re.test(a.name || '')).length
    if (ro.exact !== undefined) {
      if (found !== ro.exact) reasons.push(`Needed exact ${ro.exact} opening matching /${ro.kindRe}/i, found ${found}`)
    } else if (found < (ro.min || 1)) {
      reasons.push(`Needed >=${ro.min || 1} opening matching /${ro.kindRe}/i, found ${found}`)
    }
  }
  if (checks.requiredSystems) {
    const rs = checks.requiredSystems
    if (rs.minJoints && (sys.joints?.length || 0) < rs.minJoints) reasons.push(`Needed >=${rs.minJoints} joints, found ${sys.joints?.length || 0}`)
    if (rs.minFields && (sys.fields?.length || 0) < rs.minFields) reasons.push(`Needed >=${rs.minFields} fields, found ${sys.fields?.length || 0}`)
    if (rs.minMovers && (sys.agents?.length || 0) < rs.minMovers) reasons.push(`Needed >=${rs.minMovers} movers, found ${sys.agents?.length || 0}`)
  }
  if (checks.requiredActor) {
    const ra = checks.requiredActor
    if (!actor) reasons.push('Missing launch actor')
    else {
      if (ra.kind && actor.kind !== ra.kind) reasons.push(`Actor kind ${actor.kind} != ${ra.kind}`)
      if (ra.dynamic && !actor.dynamic) reasons.push('Actor not dynamic')
      if (ra.minMass && (actor.mass || 0) < ra.minMass) reasons.push(`Actor mass ${actor.mass} < ${ra.minMass} kg`)
    }
  }

  // 4. CRITICAL FAITHFULNESS CHECK: test the USER'S typed goal sentence, NEVER a silently substituted goal!
  const { goalText: userGoal } = splitPromptSentences(item.prompt)
  let goalChanged = false
  if (userGoal) {
    if (!goalsMatch(userGoal, buildResult.goal)) {
      goalChanged = true
      reasons.push(`User goal "${userGoal}" was silently replaced by "${buildResult.goal || ''}"`)
    }
    try {
      compileScenario(userGoal, { engine: 'rapier', world, actor: buildResult.actor })
    } catch (err) {
      reasons.push(`User goal "${userGoal}" fails to compile on built world: ${err.message}`)
    }
  }

  return { faithful: reasons.length === 0, correctlyRefused: false, goalChanged, reasons }
}

export async function evaluateWriterHonest(writer, prompts, { solve = true, launchCount = 128 } = {}) {
  const assets = new Map()
  const rows = []

  const buildablePrompts = prompts.filter(p => !p.checks?.expectRefusal)
  const unsupportedPrompts = prompts.filter(p => Boolean(p.checks?.expectRefusal))

  let compiled = 0, settled = 0, faithful = 0, solved = 0
  let correctRefusals = 0, falseRefusals = 0, goalSubstitutions = 0

  for (const item of prompts) {
    const isUnsupported = Boolean(item.checks?.expectRefusal)
    const t0 = Date.now()
    let res
    try {
      res = await writer.generate(item.prompt, { seed: 1 })
    } catch (err) {
      res = { ok: false, refused: false, reason: err.message }
    }
    const elapsedMs = Date.now() - t0

    let compiledWorld = res.world || null
    let actor = res.actor
    let goal = res.goal
    let seconds = res.seconds ?? 5
    let expectMotionIds = res.expectMotionIds
    let compileOk = false, settleOk = false, faithfulOk = false, solvedOk = false, refOk = false
    let goalChanged = false, passCount = 0, failStage = null, detail = ''

    if (res.refused) {
      if (isUnsupported) {
        const fc = checkFaithfulness(item, res)
        refOk = fc.correctlyRefused
        if (refOk) correctRefusals++
        else { failStage = 'wrong_refusal_reason'; detail = fc.reasons.join('; ') }
      } else {
        falseRefusals++
        failStage = 'false_refusal'
        detail = res.reason || 'Falsely refused buildable prompt'
      }
    } else if (res.ok) {
      if (isUnsupported) {
        failStage = 'false_acceptance'
        detail = 'Built a world instead of refusing unsupported physics'
      } else {
        try {
          if (res.spec && !compiledWorld) {
            const c = compileScene(res.spec, { runSettle: false, runRapierPreflight: false })
            compiledWorld = c.world; actor = c.actor; goal = c.goal; seconds = c.seconds; expectMotionIds = c.expectMotionIds
          }
          if (!compiledWorld) throw Error('No compiled world')
          compileOk = true
        } catch (err) {
          failStage = 'compile'; detail = err.message
        }

        if (compileOk) {
          const rapIssues = preflightRapier(compiledWorld, { tol: 0.008 })
          const settleIssues = runSettleTest(compiledWorld, { expectMotionIds })
          if (!rapIssues.length && !settleIssues.length) settleOk = true
          else {
            failStage = rapIssues.length ? 'preflight' : 'settle'
            detail = rapIssues.length ? `Overlap ${rapIssues[0].a}/${rapIssues[0].b}` : settleIssues[0].fix
          }

          const fc = checkFaithfulness(item, { ok: true, refused: false, world: compiledWorld, actor, goal })
          faithfulOk = fc.faithful
          goalChanged = fc.goalChanged
          if (goalChanged) goalSubstitutions++
          if (!faithfulOk && !failStage) {
            failStage = goalChanged ? 'goal_substituted' : 'unfaithful'
            detail = fc.reasons.join('; ')
          }

          // Only score solved against the USER'S goal when faithful & settled!
          if (solve && settleOk && faithfulOk) {
            const { goalText: userGoal } = splitPromptSentences(item.prompt)
            const evalGoal = userGoal || goal
            const views = new Map(compiledWorld.items.map(o => [o.id, createView(o, assets)]))
            const sim = new Simulation(compiledWorld, assets, views)
            try {
              const f = freeze(sim, compiledWorld, actor)
              const comp = compileScenario(evalGoal, { engine: 'rapier', world: compiledWorld, actor })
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
                if (sens.every(t => !t.goalChanged)) { solvedOk = true; break }
              }
              if (!solvedOk) {
                failStage = 'unsolved_3rate'
                detail = `${passCount}/${launchCount - 1} passed 120 Hz; 0 verified at 120/240/480 Hz`
              }
            } catch (err) {
              failStage = 'solve_error'; detail = err.message
            } finally {
              sim.free()
            }
          }
        }
      }
    } else {
      failStage = isUnsupported ? 'missed_refusal' : 'declined'
      detail = res.reason || 'Could not build'
    }

    if (!isUnsupported) {
      if (compileOk) compiled++
      if (settleOk) settled++
      if (faithfulOk) faithful++
      if (solvedOk) solved++
    }

    rows.push({
      id: item.id, pairId: item.pairId || null, role: item.role || 'buildable', group: item.group || 'dev',
      prompt: item.prompt, unsupported: isUnsupported,
      compiled: compileOk, settled: settleOk, faithful: faithfulOk, solved: solvedOk,
      correctlyRefused: refOk, goalChanged, passCount, failStage, detail,
      builtGoal: goal || null, worldName: compiledWorld?.name || null,
      repairs: res.repairs ?? 0, elapsedMs,
    })
  }

  // Paired faithfulness: writer must get BOTH original AND altered right!
  const byPair = new Map()
  for (const r of rows) {
    if (!r.pairId) continue
    if (!byPair.has(r.pairId)) byPair.set(r.pairId, { orig: null, alt: null })
    if (r.role === 'original') byPair.get(r.pairId).orig = r
    else if (r.role === 'altered') byPair.get(r.pairId).alt = r
  }
  const pairs = [...byPair.values()].filter(p => p.orig && p.alt)
  const origFaithful = pairs.filter(p => p.orig.faithful).length
  const altFaithful = pairs.filter(p => p.alt.faithful).length
  const bothPairsFaithful = pairs.filter(p => p.orig.faithful && p.alt.faithful).length

  return {
    writer: writer.name,
    buildableTotal: buildablePrompts.length,
    unsupportedTotal: unsupportedPrompts.length,
    // Separate buildable metrics (refusals NOT mixed in!)
    compiled,
    settled,
    faithful,
    solved,
    // Separate refusal line
    correctRefusals,
    falseRefusals,
    goalSubstitutions,
    // Paired original vs altered faithfulness
    pairCount: pairs.length,
    originalFaithful: origFaithful,
    alteredFaithful: altFaithful,
    bothPairsFaithful,
    rows,
  }
}
