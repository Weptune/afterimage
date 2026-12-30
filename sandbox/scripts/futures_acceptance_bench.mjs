// Frozen 13-layout acceptance benchmark & ablation harness for Afterimage Futures (Milestone 7).
// Strictly uses development seeds 51001–51005 (never touches reserved panels <1000, 2001-2060, 2101-2160, 9001-9060).
//
// Evaluates:
//   1. Paired fixed-budget comparison: Guided planner vs Diverse conventional vs Diverse + Frozen learned
//   2. Rapier 120 / 240 / 480 Hz timestep stability across every solved layout
//   3. Evidence-conditioned ablation: No recording vs Single-world fit vs Multi-hypothesis + Proposed probe (vs Halfway probe)
//   4. Automated failure & edge-case controls: forbidden-object hit, unreachable goal, long object names

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'
import { initPhysics } from '../src/physics.js'
import { importers } from '../src/importers.js'
import { thrower, ballFor } from '../src/opened.js'
import { buildPrompt } from '../src/world-prompt.js'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { runPairedSearchComparison } from '../src/futures-learned.js'
import {
  buildPlausibleWorlds,
  evaluateUncertaintyAndEvidence,
  generateSimulatedRecording,
} from '../src/futures-evidence.js'
import { automaticLimits, planner } from '../src/planner.js'
import { clusterFutures } from '../src/futures-cluster.js'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = resolve(sandboxDir, '..', 'outputs_futures')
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

// Build frozen 13-layout acceptance manifest across 3 scene kinds
const manifest = []

// Kind A: Imported 3D GLB tabletop/room layouts (4 layouts)
{
  const g1 = await loadGlb('Tabletop-room.glb')
  const a1 = thrower(g1.scene, g1.assets)
  manifest.push({ id: 'glb_tabletop_primary', kind: 'imported_glb', seed: 51101, world: g1.scene, assets: g1.assets, actorIdx: g1.scene.items.indexOf(a1), goalText: 'Get the ball into the bowl without touching the mug', seconds: 4 })

  const g2 = await loadGlb('Tabletop-room-alt.glb')
  const a2 = thrower(g2.scene, g2.assets)
  manifest.push({ id: 'glb_tabletop_alt_renamed', kind: 'imported_glb', seed: 51102, world: g2.scene, assets: g2.assets, actorIdx: g2.scene.items.indexOf(a2), goalText: 'Get the marble into the dish without touching the cup', seconds: 4 })

  const g3 = await loadGlb('Tabletop-room-noball.glb')
  const spare = ballFor(g3.scene, g3.assets)
  g3.scene.items.push(spare)
  manifest.push({ id: 'glb_tabletop_auto_ball', kind: 'imported_glb', seed: 51103, world: g3.scene, assets: g3.assets, actorIdx: g3.scene.items.length - 1, goalText: 'Get the ball into the bowl without touching the mug', seconds: 4 })

  const g4World = structuredClone(g1.scene)
  const mug = g4World.items.find(o => /mug/i.test(o.name))
  if (mug) mug.pos[2] += 0.12
  const bowl = g4World.items.find(o => /bowl/i.test(o.name))
  if (bowl) bowl.mass *= 2
  manifest.push({ id: 'glb_tabletop_edited', kind: 'imported_glb', seed: 51104, world: g4World, assets: g1.assets, actorIdx: g4World.items.findIndex(o => /ball/i.test(o.name)), goalText: 'Get the ball into the bowl without touching the mug', seconds: 4 })
}

// Kind B: Fresh procedural prompt-built layouts (5 layouts, fresh dev seeds 51001..51005)
const promptSpecs = [
  { id: 'proc_wall_arc_51001', seed: 51001, prompt: 'A red ball, a 1.5 m tall wall 3.5 m away and a blue target 3.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_high_wall_51002', seed: 51002, prompt: 'A red ball, a 2.2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_ramp_target_51003', seed: 51003, prompt: 'A red ball, a ramp 2.5 m away and a blue target 5 m beyond the ramp. Hit the target.', goalText: 'Hit the target', seconds: 4 },
  { id: 'proc_short_wall_51004', seed: 51004, prompt: 'A red ball, a 1.1 m tall wall 3 m away and a green target 3 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_far_target_51005', seed: 51005, prompt: 'A red ball, a 1.8 m tall wall 4.5 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
]
for (const ps of promptSpecs) {
  const built = buildPrompt(ps.prompt, ps.seed)
  const actorIdx = built.world.items.findIndex(o => o.dynamic)
  manifest.push({ id: ps.id, kind: 'prompt_built', seed: ps.seed, world: built.world, assets: new Map(), actorIdx, goalText: built.goal || ps.goalText, seconds: ps.seconds })
}

// Kind C: Multi-body mechanisms, bank shots, relays & slides (4 layouts)
{
  const b = loadAfterimage('bank.afterimage')
  const cueIdx = b.scene.items.findIndex(o => o.name === 'Cue')
  b.scene.items[cueIdx].vel = [0, 0, 0]
  manifest.push({ id: 'mech_bank_shot', kind: 'mechanism_scene', seed: 51201, world: b.scene, assets: b.assets, actorIdx: cueIdx, goalText: 'Hit Goal without touching Barrier', seconds: 3 })

  const r = loadAfterimage('relay.afterimage')
  const rCue = r.scene.items.findIndex(o => o.name === 'Cue')
  r.scene.items[rCue].vel = [0, 0, 0]
  manifest.push({ id: 'mech_contact_relay', kind: 'mechanism_scene', seed: 51202, world: r.scene, assets: r.assets, actorIdx: rCue, goalText: 'Hit Goal via Relay', seconds: 3 })

  const p = loadAfterimage('pendulum-solved.afterimage')
  const pBall = Math.max(0, p.scene.items.findIndex(o => o.dynamic))
  manifest.push({ id: 'mech_pendulum_dominoes', kind: 'mechanism_scene', seed: 51203, world: p.scene, assets: p.assets, actorIdx: pBall, goalText: 'Knock over all the dominoes', seconds: 4 })

  const s = loadAfterimage('Slide.afterimage')
  const sBall = s.scene.items.findIndex(o => o.dynamic && o.kind === 'Ball')
  manifest.push({ id: 'mech_slide_obstacle', kind: 'mechanism_scene', seed: 51204, world: s.scene, assets: s.assets, actorIdx: sBall, goalText: 'Hit the end bumper without touching obstacle 1', seconds: 4 })
}

// Freeze manifest metadata (no privileged oracle labels)
writeFileSync(resolve(outDir, 'acceptance_manifest.json'), JSON.stringify({
  format: 'afterimage-futures-acceptance-manifest',
  version: 1,
  createdAt: new Date().toISOString(),
  count: manifest.length,
  sceneKinds: ['imported_glb', 'prompt_built', 'mechanism_scene'],
  layouts: manifest.map(({ id, kind, seed, goalText, seconds, world }) => ({
    id, kind, seed, goalText, seconds, itemCount: world.items.length,
  })),
}, null, 2))

console.log(`Running paired fixed-budget (64) search & 120/240/480 Hz verification across ${manifest.length} layouts...`)
const searchResults = []
for (const entry of manifest) {
  const cmp = runPairedSearchComparison(entry.world, entry.actorIdx, entry.goalText, {
    budget: 64,
    seconds: entry.seconds,
    assets: entry.assets,
  })
  // Also check 120/240/480 Hz multi-rate agreement on best passing launch if solved
  let multiRate = null
  const prep = RapierFuturesBackend.prepareWorld(entry.world, entry.actorIdx, entry.goalText, entry.assets)
  const limits = automaticLimits(entry.world, prep.compiled.goal, entry.seconds)
  const planFn = planner(entry.world, prep.compiled.goal, { count: 64, ...limits, seconds: entry.seconds })
  let rows = []
  for (let r = 0; r < 3 && rows.length < 64; r++) {
    const acts = planFn(r, rows)
    if (!acts?.length) break
    rows.push(...RapierFuturesBackend.previewBatch(prep, acts.slice(0, 64 - rows.length), entry.seconds))
  }
  const cl = clusterFutures(rows, entry.world, prep.compiled.goal, entry.actorIdx)
  const winner = cl.representatives.find(x => x.role === 'reliable_success')?.row
  if (winner) {
    const replay = RapierFuturesBackend.replayCandidate(prep, [{ type: 'launch', tick: 0, vel: winner.vel }], entry.seconds)
    const ver = RapierFuturesBackend.verifyResult(prep, [{ type: 'launch', tick: 0, vel: winner.vel }], replay, entry.seconds)
    multiRate = {
      status: ver.status,
      replayMatches: ver.replayMatches,
      maxDriftCm: Number((Math.max(...ver.trials.map(t => t.drift)) * 100).toFixed(2)),
      goalAgreedAll3Rates: ver.status === 'multi_rate_verified',
    }
  }
  const row = {
    id: entry.id,
    kind: entry.kind,
    capability: cmp.capability.modeLabel,
    guided: cmp.guided,
    diverseConventional: cmp.diverseConventional,
    diverseLearned: cmp.diverseLearned,
    multiRate,
  }
  searchResults.push(row)
  console.log(`  ${entry.id.padEnd(26)} | guided=${cmp.guided.passed} (${cmp.guided.distinctPassingRoutes}r) | conv=${cmp.diverseConventional.passed} (${cmp.diverseConventional.distinctPassingRoutes}r) | learned=${cmp.diverseLearned.passed} (${cmp.diverseLearned.distinctPassingRoutes}r, inf=${cmp.diverseLearned.inferenceCalls}, fb=${cmp.diverseLearned.fallbackUsed}) | 3rate=${multiRate ? (multiRate.goalAgreedAll3Rates ? 'OK' : 'SENS') : 'unsolved'}`)
}

console.log('\nRunning Evidence-Conditioned Ablation (No recording vs Single-world vs Multi-hypothesis + Proposed probe vs Halfway probe) on 6 layouts...')
const evidenceLayouts = [
  manifest[0], // glb_tabletop_primary
  manifest[1], // glb_tabletop_alt_renamed
  manifest[4], // proc_wall_arc_51001
  manifest[5], // proc_high_wall_51002
  manifest[7], // proc_short_wall_51004
  manifest[9], // mech_bank_shot
]
const evidenceResults = []
for (let i = 0; i < evidenceLayouts.length; i++) {
  const entry = evidenceLayouts[i]
  const prep = RapierFuturesBackend.prepareWorld(entry.world, entry.actorIdx, entry.goalText, entry.assets)
  const limits = automaticLimits(entry.world, prep.compiled.goal, entry.seconds)
  const planFn = planner(entry.world, prep.compiled.goal, { count: 96, ...limits, seconds: entry.seconds })
  let rows = []
  for (let r = 0; r < 3; r++) {
    const acts = planFn(r, rows)
    if (!acts?.length) break
    rows.push(...RapierFuturesBackend.previewBatch(prep, acts, entry.seconds))
  }
  const cl = clusterFutures(rows, entry.world, prep.compiled.goal, entry.actorIdx)
  const cands = cl.clusters.filter(c => c.passCount > 0).slice(0, 4).map((c, k) => ({
    id: c.best.id, label: `Route ${k + 1}`, vel: c.best.vel,
  }))
  if (!cands.length) continue

  // Hidden truth: alternate crosswind_pos_z and low_bounce across layouts (withheld from solver!)
  const hiddenId = i % 2 === 0 ? 'crosswind_pos_z' : 'low_bounce'
  const bank = buildPlausibleWorlds(entry.world, entry.actorIdx)
  const hiddenVar = bank.find(v => v.id === hiddenId)
  const hiddenPrep = RapierFuturesBackend.prepareWorld(hiddenVar.world, entry.actorIdx, entry.goalText, entry.assets)

  // Baseline 0: No recording -> nominal best launch evaluated in hidden truth
  const nominalVel = cands[0].vel
  const noRecPass = RapierFuturesBackend.previewBatch(hiddenPrep, [{ id: 1, vel: nominalVel }], entry.seconds)[0].score.pass

  // Pre-evidence multi-hypothesis evaluation & proposed probe vs halfway probe
  const preEv = evaluateUncertaintyAndEvidence({
    world: entry.world, actorIndex: entry.actorIdx, goalText: entry.goalText,
    candidateActions: cands, seconds: entry.seconds, assets: entry.assets,
  })
  const probeVel = preEv.proposedObservation?.vel || [2.8, 2.2, 0]
  const obs = generateSimulatedRecording(hiddenVar.world, entry.actorIdx, probeVel, 1.6, {
    fps: 30, noiseStdM: 0.003, seed: 52000 + i, assets: entry.assets,
  })
  const postEv = evaluateUncertaintyAndEvidence({
    world: entry.world, actorIndex: entry.actorIdx, goalText: entry.goalText,
    candidateActions: cands, seconds: entry.seconds, assets: entry.assets, observations: [obs],
  })
  const postRecPass = postEv.recommended
    ? RapierFuturesBackend.previewBatch(hiddenPrep, [{ id: 1, vel: postEv.recommended.vel }], entry.seconds)[0].score.pass
    : false
  const trueSurvived = postEv.hypotheses.find(h => h.id === hiddenId)?.survives ?? false

  const evRow = {
    id: entry.id,
    hiddenTruth: hiddenId,
    candidatesTested: cands.length,
    noRecPassInTruth: Boolean(noRecPass),
    preRecSurvivalText: preEv.recommended?.survivalText,
    proposedProbeSepCm: preEv.proposedObservation ? Number((preEv.proposedObservation.meanDecisionSepM * 100).toFixed(1)) : null,
    halfwayProbeSepCm: preEv.halfwayBaseline ? Number((preEv.halfwayBaseline.meanDecisionSepM * 100).toFixed(1)) : null,
    postSurvivingCount: postEv.survivingCount,
    totalVariants: postEv.totalVariantCount,
    trueHiddenSurvived: trueSurvived,
    postRecPassInTruth: Boolean(postRecPass),
  }
  evidenceResults.push(evRow)
  console.log(`  ${entry.id.padEnd(26)} | hidden=${hiddenId.padEnd(15)} | probeSep=${evRow.proposedProbeSepCm ?? '-'}cm vs halfway=${evRow.halfwayProbeSepCm ?? '-'}cm | survivors=${evRow.postSurvivingCount}/${evRow.totalVariants} (truthOk=${trueSurvived}) | pass: ${noRecPass} -> ${postRecPass}`)
}

console.log('\nRunning Automated Negative & Edge-Case Controls...')
const controls = {}
{
  // Control 1: Forbidden-object failure (aiming directly at Mug MUST fail!)
  const g1 = manifest[0]
  const prep = RapierFuturesBackend.prepareWorld(g1.world, g1.actorIdx, g1.goalText, g1.assets)
  const directMugRow = RapierFuturesBackend.previewBatch(prep, [{ id: 1, vel: [3.2, 0.2, 0] }], 3)[0]
  const mugIdx = g1.world.items.findIndex(o => /mug/i.test(o.name))
  const hitMug = directMugRow.hits.some(([idx]) => idx === mugIdx)
  assert.equal(hitMug, true, 'Control shot aimed at Mug must hit Mug')
  assert.equal(directMugRow.score.pass, false, 'Hitting forbidden Mug must FAIL the goal')
  controls.forbiddenObjectFailure = { ok: true, hitMug, pass: directMugRow.score.pass }

  // Control 2: Unreachable goal (target 60 m away in 2 s with small max speed) -> 0 passes honestly
  const impWorld = structuredClone(manifest[4].world)
  const tgt = impWorld.items.find(o => /target/i.test(o.name))
  tgt.pos[0] = 65
  const impPrep = RapierFuturesBackend.prepareWorld(impWorld, manifest[4].actorIdx, 'Hit the target', new Map())
  const impRows = RapierFuturesBackend.previewBatch(impPrep, Array.from({ length: 32 }, (_, k) => ({ id: k + 1, vel: [2 + k * 0.2, 1.5, 0] })), 2)
  const impCl = clusterFutures(impRows, impWorld, impPrep.compiled.goal, manifest[4].actorIdx)
  assert.equal(impCl.totalPassed, 0)
  assert.ok(impCl.unsolvedSummary.includes('0 of 32'))
  controls.unreachableGoal = { ok: true, passed: impCl.totalPassed, summary: impCl.unsolvedSummary }

  // Control 3: Long imported object name (120+ chars)
  const longWorld = structuredClone(manifest[0].world)
  longWorld.items[0].name = 'Extremely_Long_Imported_Dining_Room_Table_Surface_Mesh_Node_With_Many_Segments_0001_Geometry_Instance_v2_Final_Clean'
  const longPrep = RapierFuturesBackend.prepareWorld(longWorld, manifest[0].actorIdx, manifest[0].goalText, manifest[0].assets)
  assert.ok(longPrep.compiled?.goal)
  controls.longImportedName = { ok: true, nameLength: longWorld.items[0].name.length }
}
console.log('  Controls passed:', JSON.stringify(controls))

// Aggregate summary
const summary = {
  generatedAt: new Date().toISOString(),
  layoutCount: searchResults.length,
  guidedSolved: searchResults.filter(r => r.guided.passed > 0).length,
  convSolved: searchResults.filter(r => r.diverseConventional.passed > 0).length,
  learnedSolved: searchResults.filter(r => r.diverseLearned.passed > 0).length,
  guidedMeanRoutes: Number((searchResults.reduce((s, r) => s + r.guided.distinctPassingRoutes, 0) / searchResults.length).toFixed(2)),
  convMeanRoutes: Number((searchResults.reduce((s, r) => s + r.diverseConventional.distinctPassingRoutes, 0) / searchResults.length).toFixed(2)),
  learnedMeanRoutes: Number((searchResults.reduce((s, r) => s + r.diverseLearned.distinctPassingRoutes, 0) / searchResults.length).toFixed(2)),
  learnedEligibleCount: searchResults.filter(r => !r.diverseLearned.fallbackUsed).length,
  multiRateVerifiedCount: searchResults.filter(r => r.multiRate?.goalAgreedAll3Rates).length,
  multiRateTestedCount: searchResults.filter(r => r.multiRate !== null).length,
  evidenceTruthSurvived: `${evidenceResults.filter(r => r.trueHiddenSurvived).length}/${evidenceResults.length}`,
  evidenceProbeBeatOrTiedHalfway: `${evidenceResults.filter(r => r.proposedProbeSepCm !== null && r.proposedProbeSepCm >= r.halfwayProbeSepCm).length}/${evidenceResults.filter(r => r.proposedProbeSepCm !== null).length}`,
  searchResults,
  evidenceResults,
  controls,
}
writeFileSync(resolve(outDir, 'acceptance_results.json'), JSON.stringify(summary, null, 2))
console.log('\n=== ACCEPTANCE BENCHMARK SUMMARY ===')
console.log(`Layouts solved (budget=64): guided=${summary.guidedSolved}/${summary.layoutCount}, diverse_conv=${summary.convSolved}/${summary.layoutCount}, diverse_learned=${summary.learnedSolved}/${summary.layoutCount}`)
console.log(`Mean distinct passing routes: guided=${summary.guidedMeanRoutes}, diverse_conv=${summary.convMeanRoutes}, diverse_learned=${summary.learnedMeanRoutes}`)
console.log(`120/240/480 Hz agreement: ${summary.multiRateVerifiedCount}/${summary.multiRateTestedCount}`)
console.log(`Evidence truth survived: ${summary.evidenceTruthSurvived} · Proposed probe >= halfway: ${summary.evidenceProbeBeatOrTiedHalfway}`)
console.log('Saved outputs_futures/acceptance_manifest.json and outputs_futures/acceptance_results.json')
