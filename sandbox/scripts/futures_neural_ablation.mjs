// Milestone 4: Strictly Attributed Neural vs Analytical Coarse vs Coarse Mesh Proxy Ablation.
//
// Strictly separates ranker classes so non-neural analytical rollouts (net = null) are NEVER credited to a neural model:
//   - Group A: shot_mlp eligible worlds (actual frozen neural MLP in learned.js / shot-model.json; isNeural = true)
//              Tested under BOTH matched spacing schedules: [1.0, 0.35, 0] AND [0.8, 0.25, 0]!
//   - Group B: coarse_analytical eligible worlds (Forecaster with net = null; isNeural = false)
//   - Group C: coarse_mesh_proxy prototype on imported 3D GLB meshes (opt-in analytical proxy + mandatory native Rapier verification;
//              isNeural = false, isProxy = true) vs fallback_conventional + explicit negative unsupported-system gate check!
//
// Every method runs with identical shared proposal bank, identical spacing schedule, identical Rapier preview budget,
// individual 120 / 240 / 480 Hz winner verification, and separate setup/inference/fallback/native/verify timings.

import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from '../src/physics.js'
import { importers } from '../src/importers.js'
import { thrower, ballFor } from '../src/opened.js'
import { buildPrompt } from '../src/world-prompt.js'
import { emptySystems } from '../src/systems.js'
import {
  buildCoarseMeshProxy,
  runPairedSearchComparison,
} from '../src/futures-learned.js'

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

// ---- Build Manifest (original 13 layouts + 2 fresh dev prompt layouts, seeds 54001-54002) ----
const manifest = []
{
  const g1 = await loadGlb('Tabletop-room.glb')
  manifest.push({ id: 'glb_tabletop_primary', group: 'imported_glb', world: g1.scene, assets: g1.assets, actorIdx: g1.scene.items.indexOf(thrower(g1.scene, g1.assets)), goalText: 'Get the ball into the bowl without touching the mug', seconds: 4 })

  const g2 = await loadGlb('Tabletop-room-alt.glb')
  manifest.push({ id: 'glb_tabletop_alt_renamed', group: 'imported_glb', world: g2.scene, assets: g2.assets, actorIdx: g2.scene.items.indexOf(thrower(g2.scene, g2.assets)), goalText: 'Get the marble into the dish without touching the cup', seconds: 4 })

  const g3 = await loadGlb('Tabletop-room-noball.glb')
  const spare = ballFor(g3.scene, g3.assets)
  g3.scene.items.push(spare)
  manifest.push({ id: 'glb_tabletop_auto_ball', group: 'imported_glb', world: g3.scene, assets: g3.assets, actorIdx: g3.scene.items.length - 1, goalText: 'Get the ball into the bowl without touching the mug', seconds: 4 })

  const g4World = structuredClone(g1.scene)
  const mug = g4World.items.find(o => /mug/i.test(o.name))
  if (mug) mug.pos[2] += 0.12
  const bowl = g4World.items.find(o => /bowl/i.test(o.name))
  if (bowl) bowl.mass *= 2
  manifest.push({ id: 'glb_tabletop_edited', group: 'imported_glb', world: g4World, assets: g1.assets, actorIdx: g4World.items.findIndex(o => /ball/i.test(o.name)), goalText: 'Get the ball into the bowl without touching the mug', seconds: 4 })
}

const promptSpecs = [
  { id: 'proc_wall_arc_51001', seed: 51001, prompt: 'A red ball, a 1.5 m tall wall 3.5 m away and a blue target 3.5 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_high_wall_51002', seed: 51002, prompt: 'A red ball, a 2.2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_ramp_target_51003', seed: 51003, prompt: 'A red ball, a ramp 2.5 m away and a blue target 5 m beyond the ramp. Hit the target.', goalText: 'Hit the target', seconds: 4 },
  { id: 'proc_short_wall_51004', seed: 51004, prompt: 'A red ball, a 1.1 m tall wall 3 m away and a green target 3 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_far_target_51005', seed: 51005, prompt: 'A red ball, a 1.8 m tall wall 4.5 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_fresh_54001', seed: 54001, prompt: 'A red ball, a 2.0 m tall wall 3.8 m away and a blue target 4.2 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
  { id: 'proc_fresh_54002', seed: 54002, prompt: 'A red ball, a 1.6 m tall wall 3.0 m away and a green target 4.8 m beyond the wall. Hit the target without touching the wall.', goalText: 'Hit the target without touching the wall', seconds: 4 },
]
for (const ps of promptSpecs) {
  const built = buildPrompt(ps.prompt, ps.seed)
  manifest.push({ id: ps.id, group: 'prompt_built', world: built.world, assets: new Map(), actorIdx: built.world.items.findIndex(o => o.dynamic), goalText: built.goal || ps.goalText, seconds: ps.seconds })
}

{
  const b = loadAfterimage('bank.afterimage')
  const cueIdx = b.scene.items.findIndex(o => o.name === 'Cue')
  b.scene.items[cueIdx].vel = [0, 0, 0]
  manifest.push({ id: 'mech_bank_shot', group: 'mechanism', world: b.scene, assets: b.assets, actorIdx: cueIdx, goalText: 'Hit Goal without touching Barrier', seconds: 3 })

  const r = loadAfterimage('relay.afterimage')
  const rCue = r.scene.items.findIndex(o => o.name === 'Cue')
  r.scene.items[rCue].vel = [0, 0, 0]
  manifest.push({ id: 'mech_contact_relay', group: 'mechanism', world: r.scene, assets: r.assets, actorIdx: rCue, goalText: 'Hit Goal via Relay', seconds: 3 })

  const p = loadAfterimage('pendulum-solved.afterimage')
  manifest.push({ id: 'mech_pendulum_dominoes', group: 'mechanism', world: p.scene, assets: p.assets, actorIdx: Math.max(0, p.scene.items.findIndex(o => o.dynamic)), goalText: 'Knock over all the dominoes', seconds: 4 })

  const s = loadAfterimage('Slide.afterimage')
  manifest.push({ id: 'mech_slide_obstacle', group: 'mechanism', world: s.scene, assets: s.assets, actorIdx: s.scene.items.findIndex(o => o.dynamic && o.kind === 'Ball'), goalText: 'Hit the end bumper without touching obstacle 1', seconds: 4 })
}

const budget = 64
const results = {
  generatedAt: new Date().toISOString(),
  budget,
  spacingSchedules: [[1.0, 0.35, 0], [0.8, 0.25, 0]],
  runsBySchedule: {},
  meshProxyRuns: [],
  negativeGateCheck: null,
}

console.log('=== 1. Strictly Attributed Ablation across Both Matched Spacing Schedules ===')
for (const schedule of results.spacingSchedules) {
  const key = `gap_${schedule[0]}`
  const rows = []
  console.log(`\n--- Spacing schedule: [${schedule.join(', ')}] (budget=${budget}) ---`)
  for (const entry of manifest) {
    const cmp = runPairedSearchComparison(entry.world, entry.actorIdx, entry.goalText, {
      budget,
      seconds: entry.seconds,
      assets: entry.assets,
      spacingSchedule: schedule,
      allowMeshProxy: false,
      verifyWinner: true,
    })
    // Strict attribution assertion: coarse_analytical MUST have neuralForwardPasses === 0 & isNeural === false!
    if (cmp.diverseRanked.rankerKind === 'coarse_analytical') {
      assert.equal(cmp.diverseRanked.isNeural, false)
      assert.equal(cmp.diverseRanked.neuralForwardPasses, 0)
      assert.ok(cmp.diverseRanked.analyticalRollouts > 0)
    }
    if (cmp.diverseRanked.rankerKind === 'shot_mlp') {
      assert.equal(cmp.diverseRanked.isNeural, true)
      assert.ok(cmp.diverseRanked.neuralForwardPasses > 0)
      assert.equal(cmp.diverseRanked.analyticalRollouts, 0)
    }

    rows.push({
      id: entry.id,
      group: entry.group,
      rankerKind: cmp.diverseRanked.rankerKind,
      isNeural: cmp.diverseRanked.isNeural,
      guided: cmp.guided,
      conventional: cmp.diverseConventional,
      ranked: cmp.diverseRanked,
    })
    console.log(
      `  ${entry.id.padEnd(26)} kind=${cmp.diverseRanked.rankerKind.padEnd(21)} ` +
      `| guided=${cmp.guided.verifiedPass ? 'VER' : cmp.guided.passed > 0 ? '120' : 'NO '}(${cmp.guided.passed},${cmp.guided.totalWallMs}ms) ` +
      `| conv=${cmp.diverseConventional.verifiedPass ? 'VER' : cmp.diverseConventional.passed > 0 ? '120' : 'NO '}(${cmp.diverseConventional.passed},${cmp.diverseConventional.totalWallMs}ms) ` +
      `| rank=${cmp.diverseRanked.verifiedPass ? 'VER' : cmp.diverseRanked.passed > 0 ? '120' : 'NO '}(${cmp.diverseRanked.passed},mlp=${cmp.diverseRanked.neuralForwardPasses},ana=${cmp.diverseRanked.analyticalRollouts},${cmp.diverseRanked.totalWallMs}ms)`
    )
  }

  // Group summaries by exact rankerKind!
  const byKind = {}
  for (const kind of ['shot_mlp', 'coarse_analytical', 'fallback_conventional']) {
    const sub = rows.filter(r => r.rankerKind === kind)
    byKind[kind] = {
      count: sub.length,
      isNeural: kind === 'shot_mlp',
      guidedVerified: sub.filter(r => r.guided.verifiedPass).length,
      conventionalVerified: sub.filter(r => r.conventional.verifiedPass).length,
      rankedVerified: sub.filter(r => r.ranked.verifiedPass).length,
      rankedRescuesVsConv: sub.filter(r => r.ranked.verifiedPass && !r.conventional.verifiedPass).length,
      rankedRegressionsVsConv: sub.filter(r => !r.ranked.verifiedPass && r.conventional.verifiedPass).length,
      meanGuidedMs: Number((sub.reduce((s, r) => s + r.guided.totalWallMs, 0) / Math.max(1, sub.length)).toFixed(1)),
      meanConvMs: Number((sub.reduce((s, r) => s + r.conventional.totalWallMs, 0) / Math.max(1, sub.length)).toFixed(1)),
      meanRankedMs: Number((sub.reduce((s, r) => s + r.ranked.totalWallMs, 0) / Math.max(1, sub.length)).toFixed(1)),
      meanInferenceMs: Number((sub.reduce((s, r) => s + r.ranked.timings.inferenceMs, 0) / Math.max(1, sub.length)).toFixed(1)),
    }
  }
  results.runsBySchedule[key] = { schedule, rows, summaryByKind: byKind }
  console.log('  Summary by rankerKind:', JSON.stringify(byKind))
}

console.log('\n=== 2. Experimental Coarse Mesh Proxy Prototype on Imported GLB Worlds (Opt-In, Non-Neural, Native Rapier Verified) ===')
for (const entry of manifest.filter(e => e.group === 'imported_glb')) {
  const cmpProxy = runPairedSearchComparison(entry.world, entry.actorIdx, entry.goalText, {
    budget,
    seconds: entry.seconds,
    assets: entry.assets,
    spacingSchedule: [0.8, 0.25, 0],
    allowMeshProxy: true,
    verifyWinner: true,
  })
  assert.equal(cmpProxy.diverseRanked.rankerKind, 'coarse_mesh_proxy')
  assert.equal(cmpProxy.diverseRanked.isNeural, false)
  assert.equal(cmpProxy.diverseRanked.isProxy, true)
  assert.equal(cmpProxy.diverseRanked.neuralForwardPasses, 0)
  results.meshProxyRuns.push({
    id: entry.id,
    rankerKind: cmpProxy.diverseRanked.rankerKind,
    isNeural: cmpProxy.diverseRanked.isNeural,
    proxyCaveats: cmpProxy.diverseRanked.proxyCaveats,
    guided: cmpProxy.guided,
    conventional: cmpProxy.diverseConventional,
    meshProxy: cmpProxy.diverseRanked,
  })
  console.log(
    `  ${entry.id.padEnd(26)} | guided=${cmpProxy.guided.verifiedPass ? 'VER' : 'NO '}(${cmpProxy.guided.passed},${cmpProxy.guided.totalWallMs}ms) ` +
    `| conv=${cmpProxy.diverseConventional.verifiedPass ? 'VER' : 'NO '}(${cmpProxy.diverseConventional.passed},${cmpProxy.diverseConventional.totalWallMs}ms) ` +
    `| proxy=${cmpProxy.diverseRanked.verifiedPass ? 'VER' : 'NO '}(${cmpProxy.diverseRanked.passed},ana=${cmpProxy.diverseRanked.analyticalRollouts},inf=${cmpProxy.diverseRanked.timings.inferenceMs}ms,tot=${cmpProxy.diverseRanked.totalWallMs}ms) ` +
    `| caveats=${cmpProxy.diverseRanked.proxyCaveats.length}`
  )
}

// Explicit negative unsupported gate: GLB world with an unsupported water/magnet system MUST be rejected by buildCoarseMeshProxy!
{
  const unsupportedGlb = structuredClone(manifest[0].world)
  unsupportedGlb.systems ??= emptySystems()
  unsupportedGlb.systems.fields.push({ id: 'unsupported-water', type: 'water', enabled: true, center: [0, 0, 0], size: [2, 1, 2] })
  const gate = buildCoarseMeshProxy(unsupportedGlb, null)
  assert.equal(gate.supported, false, 'Coarse mesh proxy must reject worlds with unsupported systems (water/magnet/rope)!')
  results.negativeGateCheck = { supported: gate.supported, reason: gate.reason }
  console.log('  Negative unsupported-system gate:', gate.reason)
}

const outPath = resolve(outDir, 'neural_ablation_results.json')
writeFileSync(outPath, JSON.stringify(results, null, 2))
console.log('\nSaved controlled neural & proxy ablation results to:', outPath)
