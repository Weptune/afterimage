// Milestone 3: Controlled Multi-World Evidence & Robust Replanning Experiment.
//
// Evaluates 6 methods on:
//   - Panel A: Original 6 development layouts (matching REVIEW.md / compare.mjs)
//   - Panel B: Fresh independent 12-layout development batch (fresh dev seeds 53001-53012;
//              never touches reserved panels <1000, 2001-2060, 2101-2160, 9001-9060),
//              including ambiguous and out-of-family cases kept in the FULL denominator!
//
// Under BOTH strict fairness regimes:
//   1. Matched TOTAL native simulation budget (charging probe selection + obs scoring + replanning!)
//   2. Matched TOTAL elapsed wall-clock time (charging probe selection + obs scoring + replanning!)
//
// Methods:
//   - nominal:                standard nominal launch (no robustness, no observation)
//   - robust_no_obs:          multi-world robust search across full bank, zero observations
//   - single_best_fit:        proposed probe -> filter -> plan on single lowest-RMS hypothesis only
//   - halfway_plus_robust:    fixed halfway probe (no probe-selection cost!) -> filter -> multi-world robust search
//   - fast_probe_plus_robust: fixed fast-roll probe (no probe-selection cost!) -> filter -> multi-world robust search
//   - proposed_plus_robust:   pay probe-selection cost -> observe chosen probe -> filter -> multi-world robust search
//
// Every final chosen action is evaluated on the WITHHELD hidden truth world at 120 / 240 / 480 Hz!

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from '../src/physics.js'
import { importers } from '../src/importers.js'
import { thrower } from '../src/opened.js'
import { buildPrompt } from '../src/world-prompt.js'
import { emptySystems } from '../src/systems.js'
import { automaticLimits, planner } from '../src/planner.js'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { clusterFutures } from '../src/futures-cluster.js'
import {
  buildPlausibleWorlds,
  evaluateUncertaintyAndEvidence,
  generateSimulatedRecording,
  searchAcrossSurvivingWorlds,
} from '../src/futures-evidence.js'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = process.env.AFTERIMAGE_EXP_OUT || resolve(sandboxDir, '..', 'outputs_futures_v2')
mkdirSync(outDir, { recursive: true })

await initPhysics()

async function loadGlb(fname) {
  const f = new File([readFileSync(resolve(sandboxDir, 'examples', fname))], fname)
  return importers.open([f], { root: f, mode: 'world', unit: 'auto', split: 'things' })
}
function loadAfterimage(fname) {
  const data = JSON.parse(readFileSync(resolve(sandboxDir, 'examples', fname), 'utf8'))
  return { scene: data.scene, assets: new Map() }
}

function makeOutOfFamilyWorld(baseWorld, actorIdx) {
  const w = structuredClone(baseWorld)
  const p = w.items[actorIdx]?.pos || [0, 0.5, 0]
  w.systems ??= emptySystems()
  w.systems.fields.push({
    id: 'oof-unmodeled-lift',
    type: 'acceleration',
    enabled: true,
    center: [p[0], p[1], p[2]],
    size: [40, 40, 40],
    acceleration: [1.5, 6.2, -3.4],
  })
  return w
}

// ---- Build Panel A (Original 6 development layouts from REVIEW.md / compare.mjs) ----
const panelA = []
{
  const g1 = await loadGlb('Tabletop-room.glb')
  panelA.push({
    panel: 'original_6', id: 'orig_glb_primary', seed: 51101,
    world: g1.scene, assets: g1.assets, actorIdx: g1.scene.items.indexOf(thrower(g1.scene, g1.assets)),
    goalText: 'Get the ball into the bowl without touching the mug', seconds: 4, hiddenId: 'crosswind_pos_z', inFamily: true,
  })
  const g2 = await loadGlb('Tabletop-room-alt.glb')
  panelA.push({
    panel: 'original_6', id: 'orig_glb_alt', seed: 51102,
    world: g2.scene, assets: g2.assets, actorIdx: g2.scene.items.indexOf(thrower(g2.scene, g2.assets)),
    goalText: 'Get the marble into the dish without touching the cup', seconds: 4, hiddenId: 'low_bounce', inFamily: true,
  })
  const pSpecs = [
    { id: 'orig_wall_51001', seed: 51001, hiddenId: 'crosswind_pos_z', prompt: 'A red ball, a 1.5 m tall wall 3.5 m away and a blue target 3.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
    { id: 'orig_highwall_51002', seed: 51002, hiddenId: 'low_bounce', prompt: 'A red ball, a 2.2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
    { id: 'orig_shortwall_51004', seed: 51004, hiddenId: 'crosswind_pos_z', prompt: 'A red ball, a 1.1 m tall wall 3 m away and a green target 3 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  ]
  for (const ps of pSpecs) {
    const built = buildPrompt(ps.prompt, ps.seed)
    panelA.push({
      panel: 'original_6', id: ps.id, seed: ps.seed,
      world: built.world, assets: new Map(), actorIdx: built.world.items.findIndex(o => o.dynamic),
      goalText: built.goal || ps.goalText, seconds: 4, hiddenId: ps.hiddenId, inFamily: true,
    })
  }
  const b = loadAfterimage('bank.afterimage')
  const cueIdx = b.scene.items.findIndex(o => o.name === 'Cue')
  b.scene.items[cueIdx].vel = [0, 0, 0]
  panelA.push({
    panel: 'original_6', id: 'orig_mech_bank', seed: 51201,
    world: b.scene, assets: b.assets, actorIdx: cueIdx,
    goalText: 'Hit Goal without touching Barrier', seconds: 3, hiddenId: 'low_bounce', inFamily: true,
  })
}

// ---- Build Panel B (Fresh independent 12-layout development batch, seeds 53001-53012) ----
const panelB = []
const freshSpecs = [
  { id: 'fresh_53001_wind_pos', seed: 53001, hiddenId: 'crosswind_pos_z', inFamily: true, prompt: 'A red ball, a 1.3 m tall wall 3.2 m away and a small blue target 3.8 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53002_wind_neg', seed: 53002, hiddenId: 'crosswind_neg_z', inFamily: true, prompt: 'A red ball, a 1.6 m tall wall 3.6 m away and a small blue target 3.6 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53003_drag', seed: 53003, hiddenId: 'headwind_drag', inFamily: true, prompt: 'A red ball, a 1.4 m tall wall 3.4 m away and a small green target 4.2 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53004_low_bounce', seed: 53004, hiddenId: 'low_bounce', inFamily: true, prompt: 'A red ball, a ramp 2.4 m away and a small blue target 5.2 m beyond the ramp. Hit the target.', goalText: 'Hit the target' },
  { id: 'fresh_53005_high_bounce', seed: 53005, hiddenId: 'high_bounce', inFamily: true, prompt: 'A red ball, a ramp 2.2 m away and a small blue target 4.8 m beyond the ramp. Hit the target.', goalText: 'Hit the target' },
  { id: 'fresh_53006_low_fric', seed: 53006, hiddenId: 'low_friction', inFamily: true, prompt: 'A red ball, a ramp 2.6 m away and a small green target 5.5 m beyond the ramp. Hit the target.', goalText: 'Hit the target' },
  { id: 'fresh_53007_wind_pos_far', seed: 53007, hiddenId: 'crosswind_pos_z', inFamily: true, prompt: 'A red ball, a 1.9 m tall wall 4.0 m away and a small blue target 4.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53008_wind_neg_gap', seed: 53008, hiddenId: 'crosswind_neg_z', inFamily: true, prompt: 'A red ball, a 1.2 m tall wall 2.8 m away and a small blue target 4.8 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53009_drag_ramp', seed: 53009, hiddenId: 'headwind_drag', inFamily: true, prompt: 'A red ball, a ramp 2.5 m away and a small blue target 6.0 m beyond the ramp. Hit the target.', goalText: 'Hit the target' },
  { id: 'fresh_53010_high_fric_ambig', seed: 53010, hiddenId: 'high_friction', inFamily: true, prompt: 'A red ball, a 1.5 m tall wall 3.3 m away and a small blue target 3.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53011_low_bounce_wall', seed: 53011, hiddenId: 'low_bounce', inFamily: true, prompt: 'A red ball, a 1.7 m tall wall 3.5 m away and a small blue target 4.2 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'fresh_53012_out_of_family', seed: 53012, hiddenId: 'out_of_family_lift', inFamily: false, prompt: 'A red ball, a 1.4 m tall wall 3.2 m away and a small blue target 3.8 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
]

for (const fs of freshSpecs) {
  const built = buildPrompt(fs.prompt, fs.seed)
  // Tighten target width slightly on fresh cases (max 0.75 m) so lateral drift & bounce actually flip success!
  for (const o of built.world.items) {
    if (/target/i.test(o.name)) {
      o.size = [Math.min(o.size[0], 0.75), Math.min(o.size[1], 0.75), Math.min(o.size[2], 0.75)]
    }
  }
  panelB.push({
    panel: 'fresh_12', id: fs.id, seed: fs.seed,
    world: built.world, assets: new Map(), actorIdx: built.world.items.findIndex(o => o.dynamic),
    goalText: built.goal || fs.goalText, seconds: 4, hiddenId: fs.hiddenId, inFamily: fs.inFamily,
  })
}

const allCases = [...panelA, ...panelB]

// Helper: evaluate a final velocity against the withheld hidden ground truth at 120 / 240 / 480 Hz!
function scoreOnTruth(hiddenPrep, vel, seconds) {
  if (!vel) return { pass120: false, verifiedPass: false, rateAgreement: 'not_checked', loss: 99 }
  const seq = [{ type: 'launch', tick: 0, vel: [...vel] }]
  const rep = RapierFuturesBackend.replayCandidate(hiddenPrep, seq, seconds)
  const pass120 = Boolean(rep.score?.pass)
  let verifiedPass = false
  let rateAgreement = 'not_checked'
  if (pass120) {
    const ver = RapierFuturesBackend.verifyResult(hiddenPrep, seq, rep, seconds)
    rateAgreement = ver.status === 'multi_rate_verified' ? 'agreed' : 'sensitive'
    verifiedPass = Boolean(ver.replayMatches && ver.status === 'multi_rate_verified')
  }
  return {
    pass120,
    verifiedPass,
    rateAgreement,
    loss: Number((rep.score?.loss ?? 99).toFixed(4)),
  }
}

// Compute fixed halfway & fast-roll probe velocities directly from a reference launch (ZERO simulation cost!)
function fixedProbesFrom(vel) {
  const spd = Math.max(1.5, Math.hypot(vel[0], vel[2]))
  const ang = Math.atan2(vel[2], vel[0])
  return {
    halfway: [Number((vel[0] * 0.5).toFixed(3)), Number(Math.max(0, vel[1] * 0.5).toFixed(3)), Number((vel[2] * 0.5).toFixed(3))],
    fast: [Number((Math.cos(ang) * spd * 1.15).toFixed(3)), 0.1, Number((Math.sin(ang) * spd * 1.15).toFixed(3))],
  }
}

// Run one case under either 'matched_budget' or 'matched_time'
async function runCaseUnderRegime(entry, regime, { totalSimBudget = 280, maxWallMs = 450 } = {}) {
  const bank = buildPlausibleWorlds(entry.world, entry.actorIdx)
  const hiddenWorld = entry.inFamily
    ? bank.find(v => v.id === entry.hiddenId).world
    : makeOutOfFamilyWorld(entry.world, entry.actorIdx)
  const hiddenPrep = RapierFuturesBackend.prepareWorld(hiddenWorld, entry.actorIdx, entry.goalText, entry.assets)

  // Shared nominal seed search (small fixed initialization of 48 sims so every method starts from the same nominal picture)
  const tInit0 = performance.now()
  const nomPrep = RapierFuturesBackend.prepareWorld(entry.world, entry.actorIdx, entry.goalText, entry.assets)
  const lim = automaticLimits(entry.world, nomPrep.compiled.goal, entry.seconds)
  const initCount = 48
  const planFn = planner(entry.world, nomPrep.compiled.goal, { count: initCount, ...lim, seconds: entry.seconds })
  let initRows = []
  for (let r = 0; r < 3 && initRows.length < initCount; r++) {
    const acts = planFn(r, initRows)
    if (!acts?.length) break
    initRows.push(...RapierFuturesBackend.previewBatch(nomPrep, acts.slice(0, initCount - initRows.length), entry.seconds))
  }
  const initMs = performance.now() - tInit0
  const initSims = initRows.length
  const cl = clusterFutures(initRows, entry.world, nomPrep.compiled.goal, entry.actorIdx)
  const initPassing = cl.clusters.filter(c => c.passCount > 0).slice(0, 3).map((c, k) => ({
    id: c.best.id, label: `Route ${k + 1}`, vel: c.best.vel,
  }))
  const fallbackBest = [...initRows].filter(r => r.id !== 0).sort((a, b) => (a.score?.loss ?? 99) - (b.score?.loss ?? 99))[0]
  const seedCands = initPassing.length ? initPassing : [{ id: fallbackBest.id, label: 'Closest', vel: fallbackBest.vel }]
  const nominalVel = seedCands[0].vel
  const fixedProbes = fixedProbesFrom(nominalVel)

  const remSims = used => regime === 'matched_budget' ? Math.max(bank.length, totalSimBudget - used) : 999999
  const remMs = elapsed => regime === 'matched_time' ? Math.max(15, maxWallMs - elapsed) : Infinity

  const methods = {}

  // 1. nominal (standard nominal launch; spends remaining budget only on nominal planner if desired, or uses nominal winner)
  {
    const t0 = performance.now()
    let extraSims = 0
    let bestNomVel = nominalVel
    // Give nominal the same extra budget on the nominal world so it is not artificially starved!
    const extraBudget = regime === 'matched_budget' ? Math.max(0, totalSimBudget - initSims) : 128
    if (extraBudget > 0 && !initPassing.length) {
      const pExtra = planner(entry.world, nomPrep.compiled.goal, { count: extraBudget, ...lim, seconds: entry.seconds })
      let er = []
      for (let r = 0; r < 3 && er.length < extraBudget; r++) {
        if (regime === 'matched_time' && (initMs + (performance.now() - t0)) >= maxWallMs) break
        const acts = pExtra(r, er)
        if (!acts?.length) break
        er.push(...RapierFuturesBackend.previewBatch(nomPrep, acts.slice(0, extraBudget - er.length), entry.seconds))
      }
      extraSims = er.length
      const hit = er.find(r => r.id !== 0 && r.score?.pass)
      if (hit) bestNomVel = hit.vel
    }
    const elapsedMs = Number((initMs + (performance.now() - t0)).toFixed(1))
    const truth = scoreOnTruth(hiddenPrep, bestNomVel, entry.seconds)
    methods.nominal = {
      ...truth, vel: bestNomVel, nativeSimsUsed: initSims + extraSims, elapsedMs,
      survivingCount: bank.length, trueSurvived: entry.inFamily, outOfFamily: false,
    }
  }

  // 2. robust_no_obs (multi-world robust search across FULL unfiltered bank, zero observations!)
  {
    const t0 = performance.now()
    const res = await searchAcrossSurvivingWorlds({
      baseWorld: entry.world, survivingVariants: bank, actorIndex: entry.actorIdx, goalText: entry.goalText,
      seconds: entry.seconds, assets: entry.assets, budget: 120,
      maxNativeSims: remSims(initSims), maxWallMs: remMs(initMs),
      seedCandidates: seedCands, yieldEvery: 0,
    })
    const elapsedMs = Number((initMs + (performance.now() - t0)).toFixed(1))
    const vel = res.best?.vel || nominalVel
    const truth = scoreOnTruth(hiddenPrep, vel, entry.seconds)
    methods.robust_no_obs = {
      ...truth, vel, nativeSimsUsed: initSims + res.nativeSimsUsed, elapsedMs,
      survivingCount: bank.length, trueSurvived: entry.inFamily, outOfFamily: false,
      inBankPassCount: res.best?.passCount ?? 0,
    }
  }

  // Helper to run an observation-conditioned method with strict accounting
  async function runObsMethod(name, { useProposedProbe, fixedProbeKey = null, singleBestOnly = false }) {
    const t0 = performance.now()
    let probeSelectSims = 0
    let probeVel = fixedProbeKey ? fixedProbes[fixedProbeKey] : null

    if (useProposedProbe) {
      const preEv = evaluateUncertaintyAndEvidence({
        world: entry.world, actorIndex: entry.actorIdx, goalText: entry.goalText,
        candidateActions: seedCands.slice(0, 2), seconds: entry.seconds, assets: entry.assets, variants: bank,
      })
      probeSelectSims = preEv.nativeSimsUsed
      probeVel = preEv.proposedObservation?.vel || fixedProbes.fast
    }

    // Generate noisy observation from withheld hidden world (solver never sees hiddenId or hiddenWorld!)
    const obs = generateSimulatedRecording(hiddenWorld, entry.actorIdx, probeVel, 1.6, {
      fps: 30, noiseStdM: 0.0035, seed: entry.seed + 700, assets: entry.assets,
    })

    // Filter hypotheses using observation ONLY (pass empty candidateActions so we don't waste sims on old candidates!)
    const fitEv = evaluateUncertaintyAndEvidence({
      world: entry.world, actorIndex: entry.actorIdx, goalText: entry.goalText,
      candidateActions: [], seconds: entry.seconds, assets: entry.assets, observations: [obs], variants: bank,
    })
    const obsFitSims = fitEv.nativeSimsUsed
    const spentSims = initSims + probeSelectSims + obsFitSims
    const spentMs = initMs + (performance.now() - t0)

    const survivingSet = fitEv.outOfFamily
      ? bank
      : bank.filter(v => fitEv.hypotheses.some(h => h.id === v.id && h.survives))

    let searchVariants = survivingSet
    if (singleBestOnly && !fitEv.outOfFamily) {
      // Single-best-fit baseline: commit ONLY to the single lowest-RMS hypothesis!
      const bestHyp = [...fitEv.hypotheses].sort((a, b) => (a.rmsM ?? 99) - (b.rmsM ?? 99))[0]
      const bestVar = bank.find(v => v.id === bestHyp.id)
      searchVariants = bestVar ? [bestVar] : [bank[0]]
    }

    const replan = await searchAcrossSurvivingWorlds({
      baseWorld: entry.world, survivingVariants: searchVariants, actorIndex: entry.actorIdx, goalText: entry.goalText,
      seconds: entry.seconds, assets: entry.assets, budget: 120,
      maxNativeSims: remSims(spentSims), maxWallMs: remMs(spentMs),
      seedCandidates: seedCands, yieldEvery: 0,
    })
    const totalElapsed = Number((initMs + (performance.now() - t0)).toFixed(1))
    const vel = replan.best?.vel || nominalVel
    const truth = scoreOnTruth(hiddenPrep, vel, entry.seconds)
    const trueSurvived = entry.inFamily
      ? Boolean(fitEv.hypotheses.find(h => h.id === entry.hiddenId)?.survives)
      : false

    methods[name] = {
      ...truth,
      vel,
      probeVel,
      nativeSimsUsed: spentSims + replan.nativeSimsUsed,
      simsBreakdown: { init: initSims, probeSelect: probeSelectSims, obsFit: obsFitSims, replan: replan.nativeSimsUsed },
      elapsedMs: totalElapsed,
      survivingCount: fitEv.outOfFamily ? 0 : survivingSet.length,
      searchedVariantCount: searchVariants.length,
      trueSurvived,
      outOfFamily: fitEv.outOfFamily,
      inBankPassCount: replan.best?.passCount ?? 0,
    }
  }

  // 3. single_best_fit
  await runObsMethod('single_best_fit', { useProposedProbe: true, singleBestOnly: true })
  // 4. halfway_plus_robust
  await runObsMethod('halfway_plus_robust', { useProposedProbe: false, fixedProbeKey: 'halfway', singleBestOnly: false })
  // 5. fast_probe_plus_robust
  await runObsMethod('fast_probe_plus_robust', { useProposedProbe: false, fixedProbeKey: 'fast', singleBestOnly: false })
  // 6. proposed_plus_robust
  await runObsMethod('proposed_plus_robust', { useProposedProbe: true, singleBestOnly: false })

  return {
    panel: entry.panel,
    id: entry.id,
    seed: entry.seed,
    hiddenId: entry.hiddenId,
    inFamily: entry.inFamily,
    regime,
    methods,
  }
}

function summarize(rows) {
  const methodNames = ['nominal', 'robust_no_obs', 'single_best_fit', 'halfway_plus_robust', 'fast_probe_plus_robust', 'proposed_plus_robust']
  const out = {}
  for (const m of methodNames) {
    const total = rows.length
    const inFamRows = rows.filter(r => r.inFamily)
    const pass120 = rows.filter(r => r.methods[m].pass120).length
    const verified = rows.filter(r => r.methods[m].verifiedPass).length
    const inFamVerified = inFamRows.filter(r => r.methods[m].verifiedPass).length
    const rescuesVsRobust = rows.filter(r => r.methods[m].verifiedPass && !r.methods.robust_no_obs.verifiedPass).length
    const regressionsVsRobust = rows.filter(r => !r.methods[m].verifiedPass && r.methods.robust_no_obs.verifiedPass).length
    const rescuesVsNom = rows.filter(r => r.methods[m].verifiedPass && !r.methods.nominal.verifiedPass).length
    const regressionsVsNom = rows.filter(r => !r.methods[m].verifiedPass && r.methods.nominal.verifiedPass).length
    const meanSims = Number((rows.reduce((s, r) => s + r.methods[m].nativeSimsUsed, 0) / total).toFixed(1))
    const meanMs = Number((rows.reduce((s, r) => s + r.methods[m].elapsedMs, 0) / total).toFixed(1))
    const meanSurvivors = Number((inFamRows.reduce((s, r) => s + r.methods[m].survivingCount, 0) / Math.max(1, inFamRows.length)).toFixed(2))
    const oofDetected = rows.filter(r => !r.inFamily && r.methods[m].outOfFamily).length
    out[m] = {
      total,
      pass120,
      verified,
      inFamTotal: inFamRows.length,
      inFamVerified,
      rescuesVsRobust,
      regressionsVsRobust,
      rescuesVsNom,
      regressionsVsNom,
      meanSims,
      meanMs,
      meanSurvivors,
      oofDetected,
    }
  }
  return out
}

const report = {
  generatedAt: new Date().toISOString(),
  regimes: {
    matched_budget: { totalSimBudget: 280, rows: [] },
    matched_time: { maxWallMs: 450, rows: [] },
  },
  summaries: {},
}

for (const regime of ['matched_budget', 'matched_time']) {
  console.log(`\n================ REGIME: ${regime} ================`)
  const rows = []
  for (const entry of allCases) {
    const r = await runCaseUnderRegime(entry, regime, { totalSimBudget: 280, maxWallMs: 450 })
    rows.push(r)
    const fmt = m => `${r.methods[m].verifiedPass ? 'PASS' : r.methods[m].pass120 ? '120 ' : 'FAIL'}(${r.methods[m].nativeSimsUsed}s/${r.methods[m].elapsedMs}ms)`
    console.log(`  [${entry.panel}] ${entry.id.padEnd(27)} hidden=${entry.hiddenId.padEnd(18)} | nom=${fmt('nominal')} | rob0=${fmt('robust_no_obs')} | best1=${fmt('single_best_fit')} | half=${fmt('halfway_plus_robust')} | fast=${fmt('fast_probe_plus_robust')} | prop=${fmt('proposed_plus_robust')}`)
  }
  report.regimes[regime].rows = rows
  report.summaries[regime] = {
    all_18: summarize(rows),
    original_6: summarize(rows.filter(r => r.panel === 'original_6')),
    fresh_12: summarize(rows.filter(r => r.panel === 'fresh_12')),
  }
  console.log(`\n--- Summary (${regime}) ---`)
  for (const split of ['original_6', 'fresh_12', 'all_18']) {
    console.log(`  Split: ${split}`)
    for (const [m, s] of Object.entries(report.summaries[regime][split])) {
      console.log(`    ${m.padEnd(23)} verified=${s.verified}/${s.total} (120Hz=${s.pass120}/${s.total}, inFam=${s.inFamVerified}/${s.inFamTotal}) | vsRob:+${s.rescuesVsRobust}/-${s.regressionsVsRobust} | sims=${s.meanSims} | ms=${s.meanMs} | surv=${s.meanSurvivors}`)
    }
  }
}

const outPath = resolve(outDir, 'evidence_experiment_results.json')
writeFileSync(outPath, JSON.stringify(report, null, 2))
console.log('\nSaved full experiment results to:', outPath)
