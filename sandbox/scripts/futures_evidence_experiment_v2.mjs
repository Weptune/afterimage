// Controlled 24-Layout Benchmark: Discrete 9-Bank vs Continuous Physics Discovery Ensemble
// + Ballistic/Residual Multi-World Shooter + Fast Decision-Gain Probe Selection.
//
// Evaluates 7 methods on 24 development layouts:
//   - original_6:         exact 6 layouts from REVIEW.md / compare.mjs (incl. Tabletop-room.glb + crosswind)
//   - fresh_12:           fresh dev seeds 53001-53012 (incl. ambiguous friction & 1 OOF case)
//   - continuous_oof_6:   fresh dev seeds 55001-55006 (unfamiliar continuous 3D forces/tilts/drag/bounce outside the 9-bank,
//                         including Tabletop-room.glb under unmodeled 3D lift+wind!)
//
// Strictly uses development seeds only (never touches reserved panels <1000, 2001-2060, 2101-2160, 9001-9060).
// Every method is evaluated on the WITHHELD hidden truth world at 120 / 240 / 480 Hz under BOTH:
//   - Matched Total Native Simulation Budget (280 sims — charging init + probe select + obs fit + discovery + replan!)
//   - Matched Total Elapsed Wall-Clock Time (450 ms — charging init + probe select + obs fit + discovery + replan!)

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from '../src/physics.js'
import { importers } from '../src/importers.js'
import { thrower } from '../src/opened.js'
import { buildPrompt } from '../src/world-prompt.js'
import { automaticLimits, planner } from '../src/planner.js'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { clusterFutures } from '../src/futures-cluster.js'
import {
  buildPlausibleWorlds,
  evaluateUncertaintyAndEvidence,
  generateSimulatedRecording,
  searchAcrossSurvivingWorlds,
} from '../src/futures-evidence.js'
import {
  applyContinuousPhysics,
  discoverContinuousPhysics,
} from '../src/futures-discovery.js'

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

const g1 = await loadGlb('Tabletop-room.glb')
const g1ActorIdx = g1.scene.items.indexOf(thrower(g1.scene, g1.assets))
const g2 = await loadGlb('Tabletop-room-alt.glb')
const g2ActorIdx = g2.scene.items.indexOf(thrower(g2.scene, g2.assets))

// ---- Panel A: Original 6 ----
const panelA = [
  { panel: 'original_6', id: 'orig_glb_primary', seed: 51101, world: g1.scene, assets: g1.assets, actorIdx: g1ActorIdx, goalText: 'Get the ball into the bowl without touching the mug', seconds: 4, hiddenId: 'crosswind_pos_z', inFamily: true },
  { panel: 'original_6', id: 'orig_glb_alt', seed: 51102, world: g2.scene, assets: g2.assets, actorIdx: g2ActorIdx, goalText: 'Get the marble into the dish without touching the cup', seconds: 4, hiddenId: 'low_bounce', inFamily: true },
]
for (const ps of [
  { id: 'orig_wall_51001', seed: 51001, hiddenId: 'crosswind_pos_z', prompt: 'A red ball, a 1.5 m tall wall 3.5 m away and a blue target 3.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'orig_highwall_51002', seed: 51002, hiddenId: 'low_bounce', prompt: 'A red ball, a 2.2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'orig_shortwall_51004', seed: 51004, hiddenId: 'crosswind_pos_z', prompt: 'A red ball, a 1.1 m tall wall 3 m away and a green target 3 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
]) {
  const built = buildPrompt(ps.prompt, ps.seed)
  panelA.push({ panel: 'original_6', id: ps.id, seed: ps.seed, world: built.world, assets: new Map(), actorIdx: built.world.items.findIndex(o => o.dynamic), goalText: built.goal || ps.goalText, seconds: 4, hiddenId: ps.hiddenId, inFamily: true })
}
{
  const b = loadAfterimage('bank.afterimage')
  const cueIdx = b.scene.items.findIndex(o => o.name === 'Cue')
  b.scene.items[cueIdx].vel = [0, 0, 0]
  panelA.push({ panel: 'original_6', id: 'orig_mech_bank', seed: 51201, world: b.scene, assets: b.assets, actorIdx: cueIdx, goalText: 'Hit Goal without touching Barrier', seconds: 3, hiddenId: 'low_bounce', inFamily: true })
}

// ---- Panel B: Fresh 12 (53001-53012) ----
const panelB = []
for (const fs of [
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
  { id: 'fresh_53012_out_of_family', seed: 53012, hiddenId: 'out_of_family_lift', inFamily: false, continuousParams: { ax: 1.5, ay: 6.2, az: -3.4 }, prompt: 'A red ball, a 1.4 m tall wall 3.2 m away and a small blue target 3.8 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
]) {
  const built = buildPrompt(fs.prompt, fs.seed)
  for (const o of built.world.items) if (/target/i.test(o.name)) o.size = [Math.min(o.size[0], 0.75), Math.min(o.size[1], 0.75), Math.min(o.size[2], 0.75)]
  panelB.push({ panel: 'fresh_12', id: fs.id, seed: fs.seed, world: built.world, assets: new Map(), actorIdx: built.world.items.findIndex(o => o.dynamic), goalText: built.goal || fs.goalText, seconds: 4, hiddenId: fs.hiddenId, inFamily: fs.inFamily, continuousParams: fs.continuousParams || null })
}

// ---- Panel C: Continuous / Out-of-Family 6 (55001-55006, outside the 9-variant discrete bank!) ----
const panelC = []
for (const cs of [
  { id: 'cont_55001_tilt_diag', seed: 55001, continuousParams: { ax: 1.1, ay: 0, az: -2.3, dragAdd: 0.18 }, prompt: 'A red ball, a 1.4 m tall wall 3.4 m away and a small blue target 4.0 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'cont_55002_lunar_wind', seed: 55002, continuousParams: { ax: 0, ay: 4.5, az: 2.1 }, prompt: 'A red ball, a 1.8 m tall wall 3.6 m away and a small blue target 4.2 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'cont_55003_heavy_grav', seed: 55003, continuousParams: { ax: 1.8, ay: -3.2, az: 0.9 }, prompt: 'A red ball, a 1.2 m tall wall 3.0 m away and a small green target 3.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'cont_55004_strong_cross', seed: 55004, continuousParams: { ax: -0.6, ay: 0, az: -3.1 }, prompt: 'A red ball, a 1.5 m tall wall 3.5 m away and a small blue target 3.8 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall' },
  { id: 'cont_55005_mixed_bounce', seed: 55005, continuousParams: { ax: 0, ay: 0, az: 1.2, bounceScale: 0.45 }, prompt: 'A red ball, a ramp 2.4 m away and a small blue target 5.0 m beyond the ramp. Hit the target.', goalText: 'Hit the target' },
]) {
  const built = buildPrompt(cs.prompt, cs.seed)
  for (const o of built.world.items) if (/target/i.test(o.name)) o.size = [Math.min(o.size[0], 0.75), Math.min(o.size[1], 0.75), Math.min(o.size[2], 0.75)]
  panelC.push({ panel: 'continuous_oof_6', id: cs.id, seed: cs.seed, world: built.world, assets: new Map(), actorIdx: built.world.items.findIndex(o => o.dynamic), goalText: built.goal || cs.goalText, seconds: 4, hiddenId: cs.id, inFamily: false, continuousParams: cs.continuousParams })
}
panelC.push({
  panel: 'continuous_oof_6', id: 'cont_55006_glb_oof_lift', seed: 55006,
  world: g1.scene, assets: g1.assets, actorIdx: g1ActorIdx,
  goalText: 'Get the ball into the bowl without touching the mug', seconds: 4,
  hiddenId: 'cont_55006_glb_oof_lift', inFamily: false, continuousParams: { ax: 1.0, ay: 3.2, az: -2.1 },
})

const allCases = [...panelA, ...panelB, ...panelC]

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
  return { pass120, verifiedPass, rateAgreement, loss: Number((rep.score?.loss ?? 99).toFixed(4)) }
}

function fixedProbesFrom(vel) {
  const spd = Math.max(1.5, Math.hypot(vel[0], vel[2]))
  const ang = Math.atan2(vel[2], vel[0])
  return {
    halfway: [Number((vel[0] * 0.5).toFixed(3)), Number(Math.max(0, vel[1] * 0.5).toFixed(3)), Number((vel[2] * 0.5).toFixed(3))],
    fast: [Number((Math.cos(ang) * spd * 1.15).toFixed(3)), 0.1, Number((Math.sin(ang) * spd * 1.15).toFixed(3))],
  }
}

async function runCaseUnderRegime(entry, regime, { totalSimBudget = 280, maxWallMs = 450 } = {}) {
  const bank = buildPlausibleWorlds(entry.world, entry.actorIdx)
  const hiddenWorld = entry.inFamily
    ? bank.find(v => v.id === entry.hiddenId).world
    : applyContinuousPhysics(entry.world, entry.actorIdx, entry.continuousParams)
  const hiddenPrep = RapierFuturesBackend.prepareWorld(hiddenWorld, entry.actorIdx, entry.goalText, entry.assets)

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
  const initPassing = cl.clusters.filter(c => c.passCount > 0).slice(0, 3).map((c, k) => ({ id: c.best.id, label: `Route ${k + 1}`, vel: c.best.vel }))
  const fallbackBest = [...initRows].filter(r => r.id !== 0).sort((a, b) => (a.score?.loss ?? 99) - (b.score?.loss ?? 99))[0]
  const seedCands = initPassing.length ? initPassing : [{ id: fallbackBest.id, label: 'Closest', vel: fallbackBest.vel }]
  const nominalVel = seedCands[0].vel
  const fixedProbes = fixedProbesFrom(nominalVel)

  const remSims = used => regime === 'matched_budget' ? Math.max(4, totalSimBudget - used) : 999999
  const remMs = elapsed => regime === 'matched_time' ? Math.max(15, maxWallMs - elapsed) : Infinity

  const methods = {}

  // 1. nominal
  {
    const truth = scoreOnTruth(hiddenPrep, nominalVel, entry.seconds)
    methods.nominal = { ...truth, nativeSimsUsed: initSims, elapsedMs: Number(initMs.toFixed(1)) }
  }

  // 2. robust_no_obs
  {
    const t0 = performance.now()
    const res = await searchAcrossSurvivingWorlds({
      baseWorld: entry.world, survivingVariants: bank, actorIndex: entry.actorIdx, goalText: entry.goalText,
      seconds: entry.seconds, assets: entry.assets, budget: 120,
      maxNativeSims: remSims(initSims), maxWallMs: remMs(initMs), seedCandidates: seedCands, yieldEvery: 0,
    })
    const truth = scoreOnTruth(hiddenPrep, res.best?.vel || nominalVel, entry.seconds)
    methods.robust_no_obs = { ...truth, nativeSimsUsed: initSims + res.nativeSimsUsed, elapsedMs: Number((initMs + (performance.now() - t0)).toFixed(1)) }
  }

  async function runObsMethod(name, { useProposedProbe, fixedProbeKey = null, singleBestOnly = false, enableDiscovery = false }) {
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

    const obs = generateSimulatedRecording(hiddenWorld, entry.actorIdx, probeVel, 1.6, {
      fps: 30, noiseStdM: 0.0035, seed: entry.seed + 700, assets: entry.assets,
    })

    const fitEv = evaluateUncertaintyAndEvidence({
      world: entry.world, actorIndex: entry.actorIdx, goalText: entry.goalText,
      candidateActions: [], seconds: entry.seconds, assets: entry.assets, observations: [obs], variants: bank,
    })
    const obsFitSims = fitEv.nativeSimsUsed
    let discoverySims = 0
    let usedContinuousDiscovery = false
    let searchVariants = fitEv.outOfFamily
      ? bank
      : bank.filter(v => fitEv.hypotheses.some(h => h.id === v.id && h.survives))

    const bestDiscRms = Math.min(...fitEv.hypotheses.map(h => h.rmsM ?? 99))
    if (enableDiscovery && (fitEv.outOfFamily || bestDiscRms > 0.03)) {
      const budgetForDisc = Math.min(44, Math.max(12, Math.floor(remSims(initSims + probeSelectSims + obsFitSims) * 0.45)))
      const wallForDisc = regime === 'matched_time' ? Math.max(40, remMs(initMs + (performance.now() - t0)) * 0.5) : 500
      const disc = discoverContinuousPhysics({
        world: entry.world, actorIndex: entry.actorIdx, observations: [obs], assets: entry.assets,
        maxSims: budgetForDisc, maxWallMs: wallForDisc,
      })
      discoverySims = disc.nativeSimsUsed
      if (disc.discovered && disc.bestFit.rmsM < bestDiscRms) {
        usedContinuousDiscovery = true
        searchVariants = disc.ensembleVariants
      }
    } else if (singleBestOnly && !fitEv.outOfFamily) {
      const bestHyp = [...fitEv.hypotheses].sort((a, b) => (a.rmsM ?? 99) - (b.rmsM ?? 99))[0]
      const bestVar = bank.find(v => v.id === bestHyp.id)
      searchVariants = bestVar ? [bestVar] : [bank[0]]
    }

    const spentSims = initSims + probeSelectSims + obsFitSims + discoverySims
    const spentMs = initMs + (performance.now() - t0)
    const replan = await searchAcrossSurvivingWorlds({
      baseWorld: entry.world, survivingVariants: searchVariants, actorIndex: entry.actorIdx, goalText: entry.goalText,
      seconds: entry.seconds, assets: entry.assets, budget: 120,
      maxNativeSims: remSims(spentSims), maxWallMs: remMs(spentMs), seedCandidates: seedCands, yieldEvery: 0,
    })
    const truth = scoreOnTruth(hiddenPrep, replan.best?.vel || nominalVel, entry.seconds)
    methods[name] = {
      ...truth,
      nativeSimsUsed: spentSims + replan.nativeSimsUsed,
      elapsedMs: Number((initMs + (performance.now() - t0)).toFixed(1)),
      outOfFamily: fitEv.outOfFamily,
      usedContinuousDiscovery,
      searchedVariantCount: searchVariants.length,
    }
  }

  await runObsMethod('single_best_fit', { useProposedProbe: true, singleBestOnly: true })
  await runObsMethod('halfway_plus_robust', { useProposedProbe: false, fixedProbeKey: 'halfway' })
  await runObsMethod('fast_probe_plus_robust', { useProposedProbe: false, fixedProbeKey: 'fast' })
  await runObsMethod('proposed_plus_robust', { useProposedProbe: true })
  await runObsMethod('continuous_discovery_ensemble', { useProposedProbe: true, enableDiscovery: true })

  return { panel: entry.panel, id: entry.id, inFamily: entry.inFamily, regime, methods }
}

const methodNames = ['nominal', 'robust_no_obs', 'single_best_fit', 'halfway_plus_robust', 'fast_probe_plus_robust', 'proposed_plus_robust', 'continuous_discovery_ensemble']
function summarize(rows) {
  const out = {}
  for (const m of methodNames) {
    const total = rows.length
    const verified = rows.filter(r => r.methods[m].verifiedPass).length
    const pass120 = rows.filter(r => r.methods[m].pass120).length
    const rescuesVsRob = rows.filter(r => r.methods[m].verifiedPass && !r.methods.robust_no_obs.verifiedPass).length
    const regVsRob = rows.filter(r => !r.methods[m].verifiedPass && r.methods.robust_no_obs.verifiedPass).length
    const meanSims = Number((rows.reduce((s, r) => s + r.methods[m].nativeSimsUsed, 0) / total).toFixed(1))
    const meanMs = Number((rows.reduce((s, r) => s + r.methods[m].elapsedMs, 0) / total).toFixed(1))
    out[m] = { total, verified, pass120, rescuesVsRob, regVsRob, meanSims, meanMs }
  }
  return out
}

const report = { generatedAt: new Date().toISOString(), regimes: {}, summaries: {} }
for (const regime of ['matched_budget', 'matched_time']) {
  console.log(`\n================ 24-LAYOUT BENCHMARK: ${regime} ================`)
  const rows = []
  for (const entry of allCases) {
    const r = await runCaseUnderRegime(entry, regime, { totalSimBudget: 280, maxWallMs: 450 })
    rows.push(r)
    const tag = m => r.methods[m].verifiedPass ? 'PASS' : r.methods[m].pass120 ? '120 ' : 'FAIL'
    console.log(`  [${entry.panel.padEnd(16)}] ${entry.id.padEnd(27)} | nom=${tag('nominal')} rob=${tag('robust_no_obs')} half=${tag('halfway_plus_robust')} fast=${tag('fast_probe_plus_robust')} prop=${tag('proposed_plus_robust')} disc=${tag('continuous_discovery_ensemble')}(${r.methods.continuous_discovery_ensemble.nativeSimsUsed}s/${r.methods.continuous_discovery_ensemble.elapsedMs}ms)`)
  }
  report.regimes[regime] = rows
  report.summaries[regime] = {
    original_6: summarize(rows.filter(r => r.panel === 'original_6')),
    fresh_12: summarize(rows.filter(r => r.panel === 'fresh_12')),
    continuous_oof_6: summarize(rows.filter(r => r.panel === 'continuous_oof_6')),
    all_24: summarize(rows),
  }
  console.log(`\n--- Summary (${regime}) ---`)
  for (const split of ['original_6', 'fresh_12', 'continuous_oof_6', 'all_24']) {
    console.log(`  Split: ${split}`)
    for (const [m, s] of Object.entries(report.summaries[regime][split])) {
      console.log(`    ${m.padEnd(30)} verified=${s.verified}/${s.total} (120Hz=${s.pass120}/${s.total}) | vsRob:+${s.rescuesVsRob}/-${s.regVsRob} | sims=${s.meanSims} | ms=${s.meanMs}`)
    }
  }
}

const outPath = resolve(outDir, 'evidence_experiment_v2_24layouts.json')
writeFileSync(outPath, JSON.stringify(report, null, 2))
console.log('\nSaved 24-layout results to:', outPath)
