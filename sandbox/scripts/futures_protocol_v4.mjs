// Section 3: Frozen 20-Case Fresh Multi-Family Development Protocol & Counterbalanced Timing Study.
//
// Strictly uses brand-new development seeds 61001-61020 (zero reuse of the 24 old cases;
// never touches reserved evaluation panels <1000, 2001-2060, 2101-2160, 9001-9060).
//
// Six distinct scene families (base geometries grouped cleanly; independent ground-truth generators):
//   - uniform_field (4):          independent native Rapier acceleration fields
//   - localized_force (4):        beyond-the-wall localized downstream force band (Obs 1 identical to no-band!)
//   - contact_surface (4):        2-deck sliding puck / ramp where Surface 2 has hidden friction/bounce (Obs 1 misses Surface 2!)
//   - no_change_control (4):      clean nominal worlds (tests whether adaptive avoids wasted 2nd probes!)
//   - missing_mechanism (2):      hidden physics DELIBERATELY outside estimator's model (extra unseen obstacle / dual opposing bands)
//   - uncertain_partial_track (2): launch velocity uncertainty (0.25 m/s) + 20% occluded frames
//
// Compares 9 methods (including truth_aware_upper_ref as diagnostic reference only) under BOTH:
//   - Strict 280-simulation regime (shared SimulationBudget starting BEFORE setup, excluding withheld truth grading)
//   - Strict 450 ms wall-clock deadline regime (cold pass + 2 warm counterbalanced passes; late answers earn ZERO deadline credit!)

import { mkdirSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from '../src/physics.js'
import { buildPrompt } from '../src/world-prompt.js'
import { emptySystems } from '../src/systems.js'
import { automaticLimits, planner } from '../src/planner.js'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { SimulationBudget, clampToFeasibleLaunch } from '../src/futures-budget.js'
import {
  buildPlausibleWorlds,
  searchAcrossSurvivingWorlds,
  validateObservationRecording,
} from '../src/futures-evidence.js'
import {
  createObservationProvider,
  fitJointObservations,
  evaluateActiveObservationPlan,
} from '../src/futures-probe-engine.js'
import { discoverContinuousPhysics } from '../src/futures-discovery.js'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = process.env.AFTERIMAGE_V4_OUT || resolve(sandboxDir, '..', 'outputs_futures_v3')
mkdirSync(outDir, { recursive: true })

await initPhysics()

function makeWallWorld(seed, wallH, d1, d2, targetW = 0.75) {
  const b = buildPrompt(
    `A red ball, a ${wallH} m tall wall ${d1} m away and a blue target ${d2} m beyond the wall. Hit the target without touching the wall.`,
    seed
  )
  for (const o of b.world.items) {
    if (/target/i.test(o.name)) o.size = [Math.min(o.size[0], targetW), Math.min(o.size[1], targetW), Math.min(o.size[2], targetW)]
  }
  return { world: b.world, goalText: b.goal || 'Hit the target without touching the wall', actorIdx: b.world.items.findIndex(o => o.dynamic) }
}

function makeTwoDeckWorld(seed, deck2Friction, deck2Bounce = 0.05, stopX = 6.6) {
  const base = {
    name: `Deck-${seed}`, gravity: 9.81, floor: false, systems: emptySystems(),
    items: [
      { id: 'puck', name: 'Puck', kind: 'Box', pos: [0, 0.2, 0], size: [0.45, 0.3, 0.45], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#ff5a15', dynamic: true, mass: 1, friction: 0.35, bounce: 0.05, drag: 0.02 },
      { id: 'surf1', name: 'Near Track', kind: 'Box', pos: [1.5, 0, 0], size: [4.2, 0.1, 3.0], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#cfd6e2', dynamic: false, mass: 1, friction: 0.25, bounce: 0.05, drag: 0 },
      { id: 'surf2', name: 'Far Deck', kind: 'Box', pos: [6.6, 0, 0], size: [6.2, 0.1, 3.0], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#b9e3f5', dynamic: false, mass: 1, friction: 0.45, bounce: 0.05, drag: 0 },
      { id: 'zone', name: 'Stop Zone', kind: 'Box', pos: [stopX, 0.3, 0], size: [0.9, 0.4, 0.9], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#18a979', dynamic: false, mass: 1, friction: 0.4, bounce: 0.1, drag: 0 },
      { id: 'bumper', name: 'Hazard Bumper', kind: 'Box', pos: [9.4, 0.45, 0], size: [0.5, 0.8, 2.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#d93829', dynamic: false, mass: 1, friction: 0.5, bounce: 0.2, drag: 0 },
    ],
  }
  const truth = structuredClone(base)
  truth.items[2].friction = deck2Friction
  truth.items[2].bounce = deck2Bounce
  return { world: base, truth, goalText: 'Finish within 1.2 m of Stop Zone without touching Hazard Bumper', actorIdx: 0 }
}

// Independently construct global field directly on Rapier systems (NOT via estimator's applyContinuousPhysics helper!)
function addNativeField(world, id, center, size, acceleration) {
  const w = structuredClone(world)
  w.systems ??= emptySystems()
  w.systems.fields.push({ id, type: 'acceleration', enabled: true, center, size, acceleration })
  return w
}

// ---- Freeze 20-Case Fresh Development Manifest (Seeds 61001-61020) ----
const cases = []

// Group 1: Uniform field family (4 cases)
for (const [id, seed, wallH, d1, d2, accel] of [
  ['unif_61001', 61001, 1.4, 3.2, 3.6, [0.9, 0, -2.2]],
  ['unif_61002', 61002, 1.6, 3.5, 3.8, [-0.8, 2.8, 1.9]],
  ['unif_61003', 61003, 1.3, 3.0, 4.0, [1.3, -2.4, -1.6]],
  ['unif_61004', 61004, 1.7, 3.4, 3.5, [0, 3.5, 2.4]],
]) {
  const base = makeWallWorld(seed, wallH, d1, d2)
  const truth = addNativeField(base.world, 'indep-global', [0, 1, 0], [60, 60, 60], accel)
  cases.push({
    id, family: 'uniform_field', group: `geom_${seed}`, seed,
    world: base.world, truth, actorIdx: base.actorIdx, goalText: base.goalText, seconds: 4,
    obs1Vel: [3.2, 2.2, 0], obs1Dur: 1.4, launchUncertaintyMps: 0, dropFrac: 0,
    evalMechanismLabel: `native_uniform[${accel.join(',')}]`,
  })
}

// Group 2: Localized spatial force family ("Beyond the wall", 4 cases)
for (const [id, seed, wallH, d1, d2, baseAccel, locAccel] of [
  ['loc_61005', 61005, 1.4, 3.4, 4.0, [1.0, 0, -2.1], [0, 0, 5.8]],
  ['loc_61006', 61006, 1.5, 3.2, 3.8, [0, 0, 1.4], [0, 0, -5.6]],
  ['loc_61007', 61007, 1.3, 3.3, 4.1, [0.6, 0, 0], [-4.8, 0, 4.2]],
  ['loc_61008', 61008, 1.6, 3.5, 3.7, [-0.5, 1.5, -1.2], [0, 0, 5.4]],
]) {
  const base = makeWallWorld(seed, wallH, d1, d2)
  const ballX = base.world.items[0].pos[0]
  const targX = base.world.items.find(o => /target/i.test(o.name)).pos[0]
  const span = targX - ballX
  let truth = addNativeField(base.world, 'indep-base', [0, 1, 0], [60, 60, 60], baseAccel)
  truth = addNativeField(truth, 'indep-local-band', [ballX + 0.76 * span, 1.0, 0], [0.38 * Math.abs(span), 14, 14], locAccel)
  cases.push({
    id, family: 'localized_force', group: `geom_${seed}`, seed,
    world: base.world, truth, actorIdx: base.actorIdx, goalText: base.goalText, seconds: 4,
    obs1Vel: [2.8, 1.9, 0], obs1Dur: 1.3, launchUncertaintyMps: 0, dropFrac: 0,
    evalMechanismLabel: `localized_band[${locAccel.join(',')}]`,
  })
}

// Group 3: Contact surface friction/bounce family (4 cases; Obs 1 stays on Near Track!)
for (const [id, seed, fric, bnc, stopX] of [
  ['cont_61009', 61009, 0.04, 0.05, 6.8],
  ['cont_61010', 61010, 1.35, 0.05, 6.2],
  ['cont_61011', 61011, 0.06, 0.15, 7.0],
  ['cont_61012', 61012, 1.10, 0.05, 6.4],
]) {
  const deck = makeTwoDeckWorld(seed, fric, bnc, stopX)
  cases.push({
    id, family: 'contact_surface', group: `geom_${seed}`, seed,
    world: deck.world, truth: deck.truth, actorIdx: deck.actorIdx, goalText: deck.goalText, seconds: 4,
    obs1Vel: [2.3, 0, 0], obs1Dur: 1.4, launchUncertaintyMps: 0, dropFrac: 0,
    evalMechanismLabel: `deck2_friction_${fric}`,
  })
}

// Group 4: No-change controls (4 cases: ZERO hidden physics differences!)
for (const [id, seed, wallH, d1, d2, targetW] of [
  ['ctrl_61013', 61013, 1.2, 3.0, 3.2, 1.2],
  ['ctrl_61014', 61014, 1.5, 3.4, 3.6, 0.85],
  ['ctrl_61015', 61015, 1.1, 2.8, 3.0, 1.4],
  ['ctrl_61016', 61016, 1.6, 3.5, 3.8, 0.8],
]) {
  const base = makeWallWorld(seed, wallH, d1, d2, targetW)
  cases.push({
    id, family: 'no_change_control', group: `geom_${seed}`, seed,
    world: base.world, truth: structuredClone(base.world), actorIdx: base.actorIdx, goalText: base.goalText, seconds: 4,
    obs1Vel: [3.4, 2.6, 0], obs1Dur: 1.4, launchUncertaintyMps: 0, dropFrac: 0,
    evalMechanismLabel: 'nominal_no_change',
  })
}

// Group 5: Deliberately missing mechanism family (2 cases outside estimator's model!)
//   61017: Hidden invisible solid pillar directly blocking the main line beyond the wall
//   61018: Dual opposite alternating localized crosswind bands (+7 Z then -9 Z)
{
  const b1 = makeWallWorld(61017, 1.3, 3.2, 3.8, 0.75)
  const t1 = structuredClone(b1.world)
  const targ1 = t1.items.find(o => /target/i.test(o.name))
  t1.items.push({
    id: 'hidden-baffle', name: 'Hidden Baffle', kind: 'Box',
    pos: [targ1.pos[0] - 0.9, 1.6, 0], size: [0.35, 3.2, 1.4], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0],
    color: '#999999', dynamic: false, mass: 1, friction: 0.5, bounce: 0.8, drag: 0,
  })
  cases.push({
    id: 'miss_61017', family: 'missing_mechanism', group: 'geom_61017', seed: 61017,
    world: b1.world, truth: t1, actorIdx: b1.actorIdx, goalText: b1.goalText, seconds: 4,
    obs1Vel: [2.8, 1.9, 0], obs1Dur: 1.3, launchUncertaintyMps: 0, dropFrac: 0,
    evalMechanismLabel: 'unmodeled_hidden_baffle',
  })

  const b2 = makeWallWorld(61018, 1.4, 3.3, 4.0, 0.7)
  const ballX2 = b2.world.items[0].pos[0]
  const targX2 = b2.world.items.find(o => /target/i.test(o.name)).pos[0]
  const span2 = targX2 - ballX2
  let t2 = addNativeField(b2.world, 'band-1', [ballX2 + 0.55 * span2, 1, 0], [0.22 * span2, 14, 14], [0, 0, 7.5])
  t2 = addNativeField(t2, 'band-2', [ballX2 + 0.82 * span2, 1, 0], [0.24 * span2, 14, 14], [0, 0, -9.5])
  cases.push({
    id: 'miss_61018', family: 'missing_mechanism', group: 'geom_61018', seed: 61018,
    world: b2.world, truth: t2, actorIdx: b2.actorIdx, goalText: b2.goalText, seconds: 4,
    obs1Vel: [2.7, 1.8, 0], obs1Dur: 1.2, launchUncertaintyMps: 0, dropFrac: 0,
    evalMechanismLabel: 'unmodeled_dual_opposite_bands',
  })
}

// Group 6: Uncertain / partial tracks (2 cases: 0.25 m/s launch uncertainty + 20% occluded frames!)
for (const [id, seed, accel] of [
  ['unc_61019', 61019, [0.8, 0, -2.1]],
  ['unc_61020', 61020, [-0.6, 2.2, 1.8]],
]) {
  const base = makeWallWorld(seed, 1.4, 3.3, 3.7, 0.8)
  const truth = addNativeField(base.world, 'indep-unc', [0, 1, 0], [60, 60, 60], accel)
  cases.push({
    id, family: 'uncertain_partial_track', group: `geom_${seed}`, seed,
    world: base.world, truth, actorIdx: base.actorIdx, goalText: base.goalText, seconds: 4,
    obs1Vel: [3.2, 2.3, 0], obs1Dur: 1.4, launchUncertaintyMps: 0.25, dropFrac: 0.20,
    evalMechanismLabel: `uncertain_partial[${accel.join(',')}]`,
  })
}

// Apply deterministic partial occlusion mask to an observation if dropFrac > 0
function applyPartialOcclusion(obs, dropFrac, seed) {
  if (!(dropFrac > 0)) return obs
  let s = (seed >>> 0) || 1
  const rand = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296 }
  const pos = obs.positions.map((p, i) => (i > 1 && rand() < dropFrac ? null : p))
  return validateObservationRecording({ ...obs, positions: pos })
}

// Withheld ground-truth evaluation (ALWAYS executed STRICTLY OUTSIDE the decision clock!)
function gradeOnWithheldTruth(truthPrep, vel, seconds) {
  if (!vel) return { pass120: false, verifiedPass: false, sensitive120Only: false, rateAgreement: 'not_checked', loss: 99 }
  const seq = [{ type: 'launch', tick: 0, vel: [...vel] }]
  const rep = RapierFuturesBackend.replayCandidate(truthPrep, seq, seconds)
  const pass120 = Boolean(rep.score?.pass)
  let verifiedPass = false
  let rateAgreement = 'not_checked'
  if (pass120) {
    const ver = RapierFuturesBackend.verifyResult(truthPrep, seq, rep, seconds)
    rateAgreement = ver.status === 'multi_rate_verified' ? 'agreed' : 'sensitive'
    verifiedPass = Boolean(ver.replayMatches && ver.status === 'multi_rate_verified')
  }
  return { pass120, verifiedPass, sensitive120Only: pass120 && !verifiedPass, rateAgreement, loss: Number((rep.score?.loss ?? 99).toFixed(4)) }
}

function seededRandomFeasibleVel(seed, refVel) {
  let s = (seed >>> 0) || 1
  const rand = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296 }
  const vx = (refVel?.[0] || 4) * (0.65 + rand() * 0.7)
  const vy = Math.max(0, (refVel?.[1] || 2) * (0.4 + rand() * 1.1))
  const vz = (rand() - 0.5) * 4.0
  return clampToFeasibleLaunch([vx, vy, vz])
}

const ALL_METHODS = [
  'nominal',
  'robust_no_obs',
  'one_obs_best_fit',
  'one_obs_ensemble',
  'fixed_second_probe',
  'random_feasible_probe',
  'direct_retry',
  'adaptive_active_probe',
  'truth_aware_upper_ref',
]

// Execute ONE method on ONE case with STRICT shared SimulationBudget started BEFORE setup,
// observation acquisition excluded from planning clock and tracked separately, and truth grading AFTER!
async function runMethodOnCase(entry, method, { maxSims, maxWallMs }) {
  const provider = createObservationProvider(entry.truth, entry.actorIdx, {
    seed: entry.seed + 300,
    noiseStdM: 0.0035,
    launchUncertaintyMps: entry.launchUncertaintyMps,
  })
  let acqMs = 0
  let physicalTrials = 0
  const acquire = (vel, dur = 1.6, label = 'obs') => {
    const tA0 = performance.now()
    const raw = provider.observe(clampToFeasibleLaunch(vel), { durationSec: dur, sourceName: label })
    const obs = applyPartialOcclusion(raw, entry.dropFrac, entry.seed + physicalTrials * 19)
    acqMs += performance.now() - tA0
    physicalTrials += 1
    return obs
  }

  // Acquire Obs 1 BEFORE starting decision clock for methods that begin with 1 user recording!
  const needsObs1 = !['nominal', 'robust_no_obs', 'truth_aware_upper_ref'].includes(method)
  const obs1 = needsObs1 ? acquire(entry.obs1Vel, entry.obs1Dur, 'Obs 1') : null

  // ---- START STRICT DECISION CLOCK BEFORE ANY SETUP ----
  const budget = new SimulationBudget({ maxSims, maxWallMs })
  let chosenVel = null
  let abstained = false
  let decisionChangedByProbe2 = false
  let confidentClaim = false

  if (method === 'nominal') {
    const prep = RapierFuturesBackend.prepareWorld(entry.world, entry.actorIdx, entry.goalText)
    const lim = automaticLimits(entry.world, prep.compiled.goal, entry.seconds)
    const planFn = planner(entry.world, prep.compiled.goal, { count: 96, ...lim, seconds: entry.seconds })
    const rows = []
    for (let r = 0; r < 3 && budget.canRun(1); r++) {
      const acts = planFn(r, rows)
      if (!acts?.length) break
      for (const a of acts) {
        if (!budget.canRun(1)) break
        budget.record('init', 1)
        const row = RapierFuturesBackend.previewBatch(prep, [a], entry.seconds)[0]
        rows.push(row)
        if (row.id !== 0 && row.score?.pass) { chosenVel = clampToFeasibleLaunch(row.vel); confidentClaim = true; break }
      }
      if (chosenVel) break
    }
    if (!chosenVel && rows.length) {
      const best = rows.filter(r => r.id !== 0).sort((a, b) => (a.score?.loss ?? 99) - (b.score?.loss ?? 99))[0]
      if (best) chosenVel = clampToFeasibleLaunch(best.vel)
    }
  } else if (method === 'truth_aware_upper_ref') {
    // Diagnostic upper bound ONLY (not a deployable method)
    const res = await searchAcrossSurvivingWorlds({
      baseWorld: entry.truth, survivingVariants: [{ id: 'truth', label: 'Truth', world: entry.truth }],
      actorIndex: entry.actorIdx, goalText: entry.goalText, seconds: entry.seconds,
      budget: 140, simBudget: budget, yieldEvery: 0,
    })
    chosenVel = res.best?.vel || null
    confidentClaim = Boolean(res.best?.survivesAll)
  } else if (method === 'robust_no_obs') {
    const bank = buildPlausibleWorlds(entry.world, entry.actorIdx)
    const res = await searchAcrossSurvivingWorlds({
      baseWorld: entry.world, survivingVariants: bank, actorIndex: entry.actorIdx, goalText: entry.goalText,
      seconds: entry.seconds, budget: 96, simBudget: budget, yieldEvery: 0,
    })
    chosenVel = res.best?.vel || null
    confidentClaim = Boolean(res.best?.survivesAll)
  } else if (method === 'one_obs_best_fit' || method === 'one_obs_ensemble') {
    const disc = discoverContinuousPhysics({
      world: entry.world, actorIndex: entry.actorIdx, observations: [obs1], budget,
      reserveSensitivitySims: method === 'one_obs_ensemble' ? 10 : 0,
    })
    const variants = disc.discovered
      ? (method === 'one_obs_ensemble' ? disc.ensembleVariants : [disc.ensembleVariants[0]])
      : [{ id: 'nom', label: 'Nominal', world: entry.world }]
    const res = await searchAcrossSurvivingWorlds({
      baseWorld: entry.world, survivingVariants: variants, actorIndex: entry.actorIdx, goalText: entry.goalText,
      seconds: entry.seconds, budget: 96, simBudget: budget, yieldEvery: 0,
    })
    chosenVel = res.best?.vel || null
    confidentClaim = Boolean(disc.discovered && res.best?.survivesAll)
    abstained = !disc.discovered
  } else if (method === 'fixed_second_probe' || method === 'random_feasible_probe' || method === 'direct_retry') {
    // Step 1: Fit Obs 1 + get initial planned action
    const fit1Budget = new SimulationBudget({ maxSims: Math.min(36, Math.floor(budget.remainingSims() * 0.3)), maxWallMs: budget.remainingMs() * 0.35 })
    const fit1 = discoverContinuousPhysics({ world: entry.world, actorIndex: entry.actorIdx, observations: [obs1], budget: fit1Budget, reserveSensitivitySims: 0 })
    budget.record('discovery', fit1Budget.simsUsed)
    const w1 = fit1.discovered ? fit1.bestFit.world : entry.world
    const initPlan = await searchAcrossSurvivingWorlds({
      baseWorld: w1, survivingVariants: [{ id: 'f1', label: 'Fit 1', world: w1 }],
      actorIndex: entry.actorIdx, goalText: entry.goalText, seconds: entry.seconds,
      budget: 24, simBudget: budget, yieldEvery: 0,
    })
    const v1 = initPlan.best?.vel || [4.0, 2.5, 0]

    // Step 2: Pick 2nd probe according to baseline rule (pause planning clock during physical acquisition!)
    const p2Vel = method === 'direct_retry'
      ? v1
      : method === 'fixed_second_probe'
        ? clampToFeasibleLaunch([v1[0] * 0.5, Math.max(0, v1[1] * 0.5), v1[2] * 0.5])
        : seededRandomFeasibleVel(entry.seed + 999, v1)
    const tPause0 = performance.now()
    const obs2 = acquire(p2Vel, 1.8, `Obs 2 (${method})`)
    budget.startedAt += (performance.now() - tPause0) // Keep acquisition time separate from decision clock!

    // Step 3: Jointly fit Obs 1 + Obs 2 & replan!
    const fit2 = fitJointObservations({ baseWorld: entry.world, actorIndex: entry.actorIdx, observations: [obs1, obs2], budget })
    const w2 = fit2.discovered ? fit2.bestWorld : w1
    const finalPlan = await searchAcrossSurvivingWorlds({
      baseWorld: w2, survivingVariants: fit2.discovered ? fit2.ensembleVariants : [{ id: 'f1', label: 'Fit 1', world: w1 }],
      actorIndex: entry.actorIdx, goalText: entry.goalText, seconds: entry.seconds,
      budget: 80, simBudget: budget, seedCandidates: [{ vel: v1 }], yieldEvery: 0,
    })
    chosenVel = finalPlan.best?.vel || v1
    decisionChangedByProbe2 = Math.hypot(chosenVel[0] - v1[0], chosenVel[1] - v1[1], chosenVel[2] - v1[2]) > 0.15
    confidentClaim = Boolean(fit2.discovered && finalPlan.best?.survivesAll)
    abstained = !fit2.discovered
  } else if (method === 'adaptive_active_probe') {
    const plan1 = await evaluateActiveObservationPlan({
      world: entry.world, actorIndex: entry.actorIdx, goalText: entry.goalText,
      observations: [obs1], seconds: entry.seconds, budget,
    })
    const v1 = plan1.recommendedVel
    if (plan1.decision === 'ask_second_probe' && plan1.recommendedProbe?.vel && budget.canRun(12, budget.safetyReserveMs(12))) {
      const tPause0 = performance.now()
      const obs2 = acquire(plan1.recommendedProbe.vel, Math.min(2.0, plan1.recommendedProbe.probeSec || 1.8), 'Obs 2 (adaptive)')
      budget.startedAt += (performance.now() - tPause0)

      const fit2 = fitJointObservations({ baseWorld: entry.world, actorIndex: entry.actorIdx, observations: [obs1, obs2], budget })
      const w2 = fit2.discovered ? fit2.bestWorld : (plan1.fitResult?.bestWorld || entry.world)
      const finalPlan = await searchAcrossSurvivingWorlds({
        baseWorld: w2, survivingVariants: fit2.discovered ? fit2.ensembleVariants : [{ id: 'f1', label: 'Fit 1', world: w2 }],
        actorIndex: entry.actorIdx, goalText: entry.goalText, seconds: entry.seconds,
        budget: 72, simBudget: budget, seedCandidates: [{ vel: v1 }], yieldEvery: 0,
      })
      chosenVel = finalPlan.best?.vel || v1
      decisionChangedByProbe2 = Math.hypot(chosenVel[0] - v1[0], chosenVel[1] - v1[1], chosenVel[2] - v1[2]) > 0.15
      confidentClaim = Boolean(fit2.discovered && finalPlan.best?.survivesAll)
      abstained = !fit2.discovered
    } else {
      chosenVel = v1
      confidentClaim = plan1.decision === 'act_now'
      abstained = plan1.decision === 'unresolvable_by_probe'
    }
  }

  // ---- STOP STRICT DECISION CLOCK BEFORE WITHHELD TRUTH GRADING ----
  const snap = budget.snapshot()
  const timeToActionMs = snap.elapsedMs
  const readyWithinDeadline = snap.withinDeadline && chosenVel !== null

  const truthPrep = RapierFuturesBackend.prepareWorld(entry.truth, entry.actorIdx, entry.goalText)
  const truth = gradeOnWithheldTruth(truthPrep, chosenVel, entry.seconds)
  const wrongConfident = confidentClaim && !truth.verifiedPass

  return {
    caseId: entry.id,
    family: entry.family,
    group: entry.group,
    method,
    chosenVel,
    verifiedPass: truth.verifiedPass,
    pass120: truth.pass120,
    sensitive120Only: truth.sensitive120Only,
    deadlineVerifiedPass: readyWithinDeadline && truth.verifiedPass,
    readyWithinDeadline,
    timedOut: snap.timedOut,
    abstained,
    confidentClaim,
    wrongConfident,
    physicalTrials,
    decisionChangedByProbe2,
    nativeSimsUsed: snap.simsUsed,
    timeToActionMs,
    acqMs: Number(acqMs.toFixed(1)),
  }
}

const median = arr => {
  if (!arr.length) return 0
  const s = [...arr].sort((a, b) => a - b)
  const m = Math.floor(s.length / 2)
  return Number((s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2).toFixed(1))
}
const p95 = arr => {
  if (!arr.length) return 0
  const s = [...arr].sort((a, b) => a - b)
  return Number(s[Math.min(s.length - 1, Math.floor(s.length * 0.95))].toFixed(1))
}

function summarizeRows(rows) {
  const out = {}
  for (const m of ALL_METHODS) {
    const sub = rows.filter(r => r.method === m)
    const n = sub.length
    const byFamily = {}
    for (const fam of ['uniform_field', 'localized_force', 'contact_surface', 'no_change_control', 'missing_mechanism', 'uncertain_partial_track']) {
      const fSub = sub.filter(r => r.family === fam)
      byFamily[fam] = `${fSub.filter(r => r.verifiedPass).length}/${fSub.length}`
    }
    out[m] = {
      n,
      verified: sub.filter(r => r.verifiedPass).length,
      deadlineVerified: sub.filter(r => r.deadlineVerifiedPass).length,
      sensitive120Only: sub.filter(r => r.sensitive120Only).length,
      wrongConfident: sub.filter(r => r.wrongConfident).length,
      abstained: sub.filter(r => r.abstained).length,
      timedOut: sub.filter(r => r.timedOut).length,
      meanTrials: Number((sub.reduce((a, r) => a + r.physicalTrials, 0) / Math.max(1, n)).toFixed(2)),
      probe2ChangedCount: sub.filter(r => r.decisionChangedByProbe2).length,
      meanSims: Number((sub.reduce((a, r) => a + r.nativeSimsUsed, 0) / Math.max(1, n)).toFixed(1)),
      medianMs: median(sub.map(r => r.timeToActionMs)),
      p95Ms: p95(sub.map(r => r.timeToActionMs)),
      byFamily,
    }
  }
  return out
}

const fullReport = {
  generatedAt: new Date().toISOString(),
  manifest: cases.map(c => ({ id: c.id, family: c.family, group: c.group, seed: c.seed, evalMechanismLabel: c.evalMechanismLabel, launchUncertaintyMps: c.launchUncertaintyMps, dropFrac: c.dropFrac })),
  regimes: {},
}

// ---- Regime 1: Strict 280-Simulation Budget ----
console.log('================ REGIME 1: STRICT 280-SIMULATION CAP (20 FRESH CASES) ================')
const rows280 = []
for (let ci = 0; ci < cases.length; ci++) {
  const entry = cases[ci]
  // Counterbalance method order per case!
  const order = ALL_METHODS.map((_, idx) => ALL_METHODS[(idx + ci) % ALL_METHODS.length])
  const caseRes = {}
  for (const m of order) {
    const r = await runMethodOnCase(entry, m, { maxSims: 280, maxWallMs: Infinity })
    rows280.push(r)
    caseRes[m] = r
  }
  const t = m => caseRes[m].verifiedPass ? 'PASS' : caseRes[m].sensitive120Only ? 'SENS' : 'FAIL'
  console.log(`  [${entry.family.padEnd(23)}] ${entry.id} | nom=${t('nominal')} rob=${t('robust_no_obs')} 1b=${t('one_obs_best_fit')} 1e=${t('one_obs_ensemble')} fix2=${t('fixed_second_probe')} rnd2=${t('random_feasible_probe')} rtry=${t('direct_retry')} adpt=${t('adaptive_active_probe')}(tr=${caseRes.adaptive_active_probe.physicalTrials},${caseRes.adaptive_active_probe.nativeSimsUsed}s) | ref=${t('truth_aware_upper_ref')}`)
}
fullReport.regimes.budget_280 = { summary: summarizeRows(rows280), rows: rows280 }

console.log('\n--- Summary: Strict 280-Simulation Cap ---')
for (const [m, s] of Object.entries(fullReport.regimes.budget_280.summary)) {
  console.log(`  ${m.padEnd(23)} ver=${s.verified}/${s.n} (sens=${s.sensitive120Only}, wrongConf=${s.wrongConfident}) | trials=${s.meanTrials} | sims=${s.meanSims} | med=${s.medianMs}ms p95=${s.p95Ms}ms | fams=${JSON.stringify(s.byFamily)}`)
}

// ---- Regime 2: Strict 450 ms Wall-Clock Deadline (1 Cold Pass + 2 Warm Counterbalanced Passes!) ----
console.log('\n================ REGIME 2: STRICT 450 ms DEADLINE (COLD + 2 WARM COUNTERBALANCED PASSES) ================')
const passes450 = []
for (let passIdx = 0; passIdx < 3; passIdx++) {
  const label = passIdx === 0 ? 'cold' : `warm_${passIdx}`
  const passRows = []
  for (let ci = 0; ci < cases.length; ci++) {
    const entry = cases[ci]
    const order = ALL_METHODS.map((_, idx) => ALL_METHODS[(idx + ci + passIdx * 3) % ALL_METHODS.length])
    for (const m of order) {
      const r = await runMethodOnCase(entry, m, { maxSims: Infinity, maxWallMs: 450 })
      passRows.push({ ...r, timingPass: label })
    }
  }
  passes450.push({ pass: label, summary: summarizeRows(passRows), rows: passRows })
  console.log(`\n--- 450 ms Deadline Pass: ${label} ---`)
  for (const [m, s] of Object.entries(passes450.at(-1).summary)) {
    console.log(`  ${m.padEnd(23)} deadlineVer=${s.deadlineVerified}/${s.n} (eventualVer=${s.verified}/${s.n}, timedOut=${s.timedOut}) | trials=${s.meanTrials} | med=${s.medianMs}ms p95=${s.p95Ms}ms`)
  }
}

const warmAll = [...passes450[1].rows, ...passes450[2].rows]
fullReport.regimes.deadline_450_cold = passes450[0]
fullReport.regimes.deadline_450_warm_combined = { summary: summarizeRows(warmAll), passes: [passes450[1], passes450[2]] }

const outPath = resolve(outDir, 'protocol_v4_results.json')
writeFileSync(outPath, JSON.stringify(fullReport, null, 2))
console.log('\nSaved complete frozen 20-case protocol & counterbalanced timing results to:', outPath)
