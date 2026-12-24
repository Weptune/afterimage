// Continuous flip-point search across physical parameters (gravity, mass, friction, bounce, wind, obstacle position).
// Strategy:
//   1. Check explicit mass no-effect condition ("no effect: never touches a movable body")
//   2. Coarse grid sweep across full parameter range to catch multiple / non-monotonic flips
//   3. Binary search each sign-change bracket to pinpoint boundary
//   4. Confirm both sides of every boundary at 120, 240, and 480 Hz; if rates disagree near the boundary,
//      expand slightly to report an honest rate-disagreement band [lo, hi].

import { createView } from './world.js'
import { Simulation } from './runtime.js'
import { freeze, simulate, deviation } from './branches.js'
import { compileScenario } from './scenario.js'
import { preflightRapier } from './preflight.js'
import { diffPreflightIssues } from './counterfactual.js'

const clone = x => structuredClone(x)
const round3 = x => Number(x.toFixed(3))

function primaryObstacleIndex(world, actorIndex) {
  const items = world.items
  // Prefer a named obstacle/wall/barrier/pillar/doorway wall/pendulum that isn't floor/deck/target/actor
  const isPreferred = o => /wall|obstacle|barrier|pillar|gate|doorway|blade|bumper|block|domino|pendulum/i.test(o.name || '')
  let idx = items.findIndex((o, i) => i !== actorIndex && isPreferred(o) && !/floor|ground|deck|lane|pitch|road|table bed|playfield/i.test(o.name || ''))
  if (idx >= 0) return idx
  idx = items.findIndex((o, i) => i !== actorIndex && !/target|floor|ground|deck|lane|pitch|road/i.test(o.name || ''))
  return idx
}

export function defaultFlipParams(world, actorIndex) {
  const actor = world.items[actorIndex]
  const baseG = world.gravity ?? 9.81
  const baseM = actor?.mass ?? 2.0
  const fields = world.systems?.fields || []
  const windIdx = fields.findIndex(f => Array.isArray(f.acceleration) || Array.isArray(f.force))
  const windVec = windIdx >= 0 ? (fields[windIdx].acceleration || fields[windIdx].force) : null
  const baseWind = windVec ? Math.hypot(windVec[0] || 0, windVec[1] || 0, windVec[2] || 0) : 0
  const obsIdx = primaryObstacleIndex(world, actorIndex)

  const params = [
    {
      id: 'gravity',
      label: 'Gravity',
      unit: 'm/s²',
      baseline: round3(baseG),
      min: 0.4,
      max: Math.max(24.0, round3(baseG * 2.5)),
      tol: 0.08,
    },
    {
      id: 'mass',
      label: `${actor?.name || 'Actor'} mass`,
      unit: 'kg',
      baseline: round3(baseM),
      min: 0.1,
      max: Math.max(20.0, round3(baseM * 8)),
      tol: 0.08,
    },
    {
      id: 'friction',
      // applyParamValue changes the objects. The built-in ground keeps its own friction.
      label: world.floor === false ? 'Friction scale (all surfaces)' : 'Friction scale (all objects, not the ground)',
      unit: '×',
      baseline: 1.0,
      min: 0.0,
      max: 3.0,
      tol: 0.025,
    },
    {
      id: 'bounce',
      label: 'Bounce scale (all surfaces)',
      unit: '×',
      baseline: 1.0,
      min: 0.0,
      max: 2.5,
      tol: 0.025,
    },
    {
      id: 'wind',
      label: windIdx >= 0 ? 'Wind strength' : 'Added crosswind (+Z)',
      unit: 'm/s²',
      baseline: round3(baseWind),
      min: 0.0,
      max: Math.max(12.0, round3(baseWind * 3.5)),
      tol: 0.1,
      windIdx,
    },
  ]
  if (obsIdx >= 0) {
    params.push({
      id: 'obstacle_pos',
      label: `${world.items[obsIdx].name} Z offset`,
      unit: 'm',
      baseline: 0,
      min: -2.5,
      max: 2.5,
      tol: 0.025,
      obsIdx,
    })
  }
  return params
}

export function applyParamValue(world, actorIndex, paramSpec, value) {
  const next = clone(world)
  const actor = next.items[actorIndex]
  if (paramSpec.id === 'gravity') {
    next.gravity = Number(value)
  } else if (paramSpec.id === 'mass') {
    if (actor) actor.mass = Math.max(0.05, Number(value))
  } else if (paramSpec.id === 'friction') {
    const scale = Math.max(0, Number(value))
    // Identity at baseline (1.0×): preserves every body's own exact friction!
    if (Math.abs(scale - 1.0) > 1e-9) {
      for (const o of next.items) {
        if (Number.isFinite(o.friction)) o.friction = Math.min(3.0, Math.max(0, o.friction * scale))
      }
    }
  } else if (paramSpec.id === 'bounce') {
    const scale = Math.max(0, Number(value))
    // Identity at baseline (1.0×): preserves every body's own exact restitution!
    if (Math.abs(scale - 1.0) > 1e-9) {
      for (const o of next.items) {
        if (Number.isFinite(o.bounce)) o.bounce = Math.min(1.0, Math.max(0, o.bounce * scale))
      }
    }
  } else if (paramSpec.id === 'wind') {
    const mag = Number(value)
    next.systems ??= { joints: [], fields: [], agents: [] }
    next.systems.fields ??= []
    if (paramSpec.windIdx >= 0 && next.systems.fields[paramSpec.windIdx]) {
      const fld = next.systems.fields[paramSpec.windIdx]
      const vec = fld.acceleration || fld.force || [0, 0, 1]
      const curMag = Math.hypot(vec[0] || 0, vec[1] || 0, vec[2] || 0)
      const dir = curMag > 1e-6 ? [vec[0] / curMag, vec[1] / curMag, vec[2] / curMag] : [0, 0, 1]
      const scaled = [dir[0] * mag, dir[1] * mag, dir[2] * mag]
      if (fld.acceleration) fld.acceleration = scaled
      else fld.force = scaled
    } else if (Math.abs(mag) > 1e-6) {
      next.systems.fields.push({
        id: 'cf_added_wind',
        type: 'acceleration',
        enabled: true,
        name: 'Counterfactual crosswind',
        center: [0, 2.5, 0],
        size: [40, 12, 40],
        acceleration: [0, 0, mag],
      })
    }
  } else if (paramSpec.id === 'obstacle_pos') {
    const o = next.items[paramSpec.obsIdx]
    if (o) {
      o.pos[2] = (world.items[paramSpec.obsIdx].pos[2] || 0) + Number(value)
    }
  }
  return next
}

// Evaluate one parameter value (returning frozen world pass at given substeps, or { unavailable: true } if new overlap)
function evalAt(world, actorIndex, goalText, action, seconds, paramSpec, value, assets, basePreflightIssues, substeps = [1]) {
  const mod = applyParamValue(world, actorIndex, paramSpec, value)
  if (paramSpec.id === 'obstacle_pos') {
    const modIssues = preflightRapier(mod, { tol: 0.006, assets })
    const { introduced } = diffPreflightIssues(basePreflightIssues, modIssues)
    if (introduced.length) return { value: round3(value), unavailable: true, reason: `Overlaps ${introduced[0].a}/${introduced[0].b}` }
  }
  let comp
  try {
    comp = compileScenario(goalText, { engine: 'rapier', world: mod, actor: actorIndex })
  } catch (err) {
    return { value: round3(value), unavailable: true, reason: err.message }
  }
  const views = new Map(mod.items.map(o => [o.id, createView(o, assets)]))
  const sim = new Simulation(mod, assets, views)
  try {
    const f = freeze(sim, mod, actorIndex)
    f.goal = comp.goal
    const runs = substeps.map(sub => simulate(f, action, seconds, false, sub))
    return {
      value: round3(value),
      unavailable: false,
      pass: runs[0].score.pass,
      rates: runs.map(r => r.score.pass),
      path: runs[0].path,
      hits: runs[0].hits,
      tests: runs[0].score.tests,
      world: mod,
    }
  } finally {
    sim.free()
  }
}

export function checkMassNoEffect(world, actorIndex, baseRun, mod2xRun) {
  const touchedDynamic = (baseRun.hits || []).some(([idx]) => idx !== actorIndex && Boolean(world.items[idx]?.dynamic))
  const pathShiftCm = mod2xRun?.path && baseRun?.path ? Number((deviation(baseRun.path, mod2xRun.path) * 100).toFixed(3)) : 0
  if (!touchedDynamic && pathShiftCm < 0.05) {
    return {
      noEffect: true,
      touchedMovable: false,
      pathShiftCm,
      reason: 'no effect: never touches a movable body',
    }
  }
  return { noEffect: false, touchedMovable: touchedDynamic, pathShiftCm, reason: null }
}

export function searchParameterFlips(world, actorIndex, goalText, action, seconds, paramSpec, assets = new Map(), {
  coarseSteps = 17,
  bisectSteps = 8,
  basePreflightIssues = null,
  baseRun = null,
} = {}) {
  const preIssues = basePreflightIssues ?? preflightRapier(world, { tol: 0.006, assets })
  const baseEval = baseRun ?? evalAt(world, actorIndex, goalText, action, seconds, paramSpec, paramSpec.baseline, assets, preIssues, [1, 2, 4])
  const basePass = baseEval.pass
  const baseRates = baseEval.rates || [basePass, basePass, basePass]

  // Special honest diagnostic for mass when actor never touches any movable body!
  if (paramSpec.id === 'mass') {
    const probeVal = Math.min(paramSpec.max, Math.max(paramSpec.min, paramSpec.baseline * 2))
    const probe2x = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, probeVal, assets, preIssues, [1])
    const massCheck = checkMassNoEffect(world, actorIndex, baseEval, probe2x)
    if (massCheck.noEffect) {
      return {
        param: paramSpec.id,
        label: paramSpec.label,
        unit: paramSpec.unit,
        baseline: paramSpec.baseline,
        baselinePass: basePass,
        baselineRates: baseRates,
        range: [paramSpec.min, paramSpec.max],
        status: 'NO_EFFECT',
        noEffectReason: massCheck.reason,
        pathShiftAt2xCm: massCheck.pathShiftCm,
        flips: [],
        smallestFlip: null,
        coarseSamples: [],
      }
    }
  }

  // 1. Coarse grid (always includes exact baseline!)
  const gridSet = new Set([paramSpec.baseline])
  for (let i = 0; i < coarseSteps; i++) {
    const v = paramSpec.min + (paramSpec.max - paramSpec.min) * (i / (coarseSteps - 1))
    gridSet.add(round3(v))
  }
  const grid = [...gridSet].sort((a, b) => a - b)
  const samples = grid.map(v => {
    if (Math.abs(v - paramSpec.baseline) < 1e-6) {
      return { value: paramSpec.baseline, unavailable: false, pass: basePass }
    }
    const r = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, v, assets, preIssues, [1])
    return { value: v, unavailable: r.unavailable, pass: r.pass }
  })

  // 2. Collect ALL valid adjacent flip brackets (catches non-monotonic / multiple flips!)
  const brackets = []
  for (let i = 0; i < samples.length - 1; i++) {
    const a = samples[i], b = samples[i + 1]
    if (a.unavailable || b.unavailable) continue
    if (a.pass !== b.pass) brackets.push({ lo: a.value, hi: b.value, passLo: a.pass, passHi: b.pass })
  }

  // 3. Binary search each bracket + confirm both sides at 120, 240, 480 Hz
  const flips = []
  const span = Math.max(1e-3, paramSpec.max - paramSpec.min)
  for (const br of brackets) {
    let lo = br.lo, hi = br.hi, passLo = br.passLo, passHi = br.passHi
    for (let it = 0; it < bisectSteps; it++) {
      if (hi - lo <= paramSpec.tol) break
      const mid = (lo + hi) / 2
      const r = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, mid, assets, preIssues, [1])
      if (r.unavailable) break
      if (r.pass === passLo) lo = mid
      else hi = mid
    }

    // Confirm both sides at 120 / 240 / 480 Hz
    let leftConfirm = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, lo, assets, preIssues, [1, 2, 4])
    let rightConfirm = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, hi, assets, preIssues, [1, 2, 4])
    const allAgree = (ev, target) => !ev.unavailable && Array.isArray(ev.rates) && ev.rates.every(ok => ok === target)
    let leftAgree = allAgree(leftConfirm, passLo)
    let rightAgree = allAgree(rightConfirm, passHi)
    let bandLo = lo, bandHi = hi
    let isBand = !(leftAgree && rightAgree)

    // If rates disagree near the boundary, step outward to bracket the honest disagreement band
    if (isBand) {
      const step = Math.max(paramSpec.tol * 1.5, (hi - lo) * 2, span * 0.015)
      for (let k = 1; k <= 5 && !leftAgree; k++) {
        const cand = Math.max(paramSpec.min, lo - k * step)
        const ev = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, cand, assets, preIssues, [1, 2, 4])
        if (!ev.unavailable) {
          bandLo = cand
          leftConfirm = ev
          leftAgree = allAgree(ev, passLo)
        }
      }
      for (let k = 1; k <= 5 && !rightAgree; k++) {
        const cand = Math.min(paramSpec.max, hi + k * step)
        const ev = evalAt(world, actorIndex, goalText, action, seconds, paramSpec, cand, assets, preIssues, [1, 2, 4])
        if (!ev.unavailable) {
          bandHi = cand
          rightConfirm = ev
          rightAgree = allAgree(ev, passHi)
        }
      }
    }

    const midVal = round3((bandLo + bandHi) / 2)
    // Pick the flipped side's confirmed value (closest value on the opposite-from-baseline side)
    const flipSideVal = passLo !== basePass ? round3(bandLo) : round3(bandHi)
    const delta = round3(flipSideVal - paramSpec.baseline)
    flips.push({
      lo: round3(bandLo),
      hi: round3(bandHi),
      midpoint: midVal,
      flipValue: flipSideVal,
      delta,
      absDelta: round3(Math.abs(delta)),
      direction: `${passLo ? 'PASS' : 'FAIL'} → ${passHi ? 'PASS' : 'FAIL'}`,
      passLo,
      passHi,
      leftRates: leftConfirm.rates || [passLo, passLo, passLo],
      rightRates: rightConfirm.rates || [passHi, passHi, passHi],
      confirmed3Rate: !isBand,
      rateDisagreementBand: isBand ? [round3(bandLo), round3(bandHi)] : null,
      confirmedBothOuter: leftAgree && rightAgree,
    })
  }

  flips.sort((a, b) => a.absDelta - b.absDelta)
  const smallestFlip = flips[0] || null

  return {
    param: paramSpec.id,
    label: paramSpec.label,
    unit: paramSpec.unit,
    baseline: paramSpec.baseline,
    baselinePass: basePass,
    baselineRates: baseRates,
    range: [paramSpec.min, paramSpec.max],
    status: flips.length ? (smallestFlip.confirmed3Rate ? 'FLIP_FOUND' : 'FLIP_BAND') : 'NO_FLIP_IN_RANGE',
    noEffectReason: null,
    flips,
    smallestFlip,
    coarseSamples: samples.map(s => ({ v: s.value, pass: s.unavailable ? null : s.pass })),
  }
}

export function searchAllParameterFlips(world, actorIndex, goalText, action, seconds, assets = new Map(), opts = {}) {
  const params = opts.params ?? defaultFlipParams(world, actorIndex)
  const preIssues = preflightRapier(world, { tol: 0.006, assets })
  const baseEval = evalAt(world, actorIndex, goalText, action, seconds, params[0], params[0].baseline, assets, preIssues, [1, 2, 4])
  const results = params.map(p =>
    searchParameterFlips(world, actorIndex, goalText, action, seconds, p, assets, {
      ...opts,
      basePreflightIssues: preIssues,
      baseRun: baseEval,
    }),
  )
  return {
    mode: 'flip-point-search',
    worldName: world.name,
    actorIndex,
    actorName: world.items[actorIndex]?.name || 'Actor',
    goal: goalText,
    actionId: action.id,
    actionVel: [...action.vel],
    baselinePass: baseEval.pass,
    baselineRates: baseEval.rates,
    seconds,
    results,
  }
}
