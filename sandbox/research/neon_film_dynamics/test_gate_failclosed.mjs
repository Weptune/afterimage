// Permanent, fixture-based fail-closed regression suite for safe_second_fit.mjs v3.2.0
// and export_production/instrumented_learn_second.mjs.
//
// Verifies:
//   1. Positive unequal-length valid pair passes AND matches shipping `learnSecond` parity.
//   2. Corrupted second clip rejects and preserves Clip 1 untouched.
//   3. All 30 adversarial probes (including all 11 `more_gate.mjs` probes + all 6 `completion.mjs`
//      status/provenance/secondary-world mutations + Clip-2 FPS tampering + contradictory status).
//   4. Fault injection: forcing `explainBest` to return `null` at `share === 1` across BOTH
//      share loops produces `earlier_fit` diagnostic (good replay!) while REJECTING in strict mode
//      and returning Clip 1 (`got1`).
//   5. Legitimate unequal frame rate positive test (30fps Clip 2 on 60fps Clip 1) STILL passes,
//      while post-fit doubling of Clip-2 FPS (60 -> 120, even if source_fps is also mutated) rejects!
//   6. `canonicalizeFusedResult` preserves failures and never upgrades failed/unavailable status.
//   7. Uninstrumented shipping `learnSecond` call is honestly tagged `unavailable_status` and
//      rejected in strict mode (never stamped `solver_completed: true`).
import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { HEAD, learnFilmCourse } from '../../src/film-course.js'
import { canonicalizeFusedResult, DUAL_CLIP_GATE_POLICY, safeLearnSecond, verifyDualClipFusion } from './safe_second_fit.mjs'

const HERE = dirname(fileURLToPath(import.meta.url))
const FIXTURE_PATH = resolve(HERE, 'fixtures', 'gate_unequal_fixture.json')

function loadOrCreateFixture() {
  if (!existsSync(FIXTURE_PATH)) {
    mkdirSync(dirname(FIXTURE_PATH), { recursive: true })
    const ex = JSON.parse(readFileSync(resolve(HERE, '../../benchmark/course/example.json'), 'utf8'))
    writeFileSync(FIXTURE_PATH, JSON.stringify({
      description: 'Stable dual-clip verification fixture (unequal-length valid pair + adversarial tests)',
      fps: ex.fps,
      size: ex.size,
      planks: ex.planks,
      points: ex.points,
    }))
  }
  return JSON.parse(readFileSync(FIXTURE_PATH, 'utf8'))
}

function buildEmptyScene(fx, W = 640, H = 400) {
  const pts = fx.points.map(p => p && { x: p[0], y: p[1], r: p[2] })
  const floor = Math.max(...pts.filter(Boolean).map(p => p.y)) - 20
  const empty = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const on = fx.planks.some(([a, b]) => {
        const u = (x - a[0]) / (b[0] - a[0])
        const top = a[1] + u * (b[1] - a[1])
        return u >= 0 && u <= 1 && y >= top && y < top + 5
      })
      empty.set(on ? [120, 70, 40, 255] : y > floor ? [60, 50, 45, 255] : [205, 205, 200, 255], 4 * (y * W + x))
    }
  }
  return { pts, empty }
}

const fx = loadOrCreateFixture()
const { pts, empty } = buildEmptyScene(fx)
const seen = [pts.findIndex(Boolean), pts.findLastIndex(Boolean)]
const got1 = learnFilmCourse(pts, fx.fps, seen, { size: fx.size, slow: 1, scene: { empty, W: 640, H: 400 } })

// 1. Positive unequal-length valid pair must PASS
const firstN = got1.course.films[0].list.length
const cutFrame = got1.course.films[0].list[Math.floor(firstN * 0.65)].i
const shortPts = pts.slice(0, cutFrame)
const rUnequal = safeLearnSecond(got1, shortPts, fx.fps, { draws: 4 })
assert.equal(rUnequal.ok, true, 'Unequal-length valid pair must pass: ' + JSON.stringify(rUnequal.gate))
assert.equal(rUnequal.gate.accepted, true)
assert.equal(rUnequal.gate.solver_completed, true)
assert.equal(rUnequal.gate.optimizer_status, 'accepted_final_fit')
assert.equal(rUnequal.gate.solver_final_stage_status, 'accepted_final_fit')
assert.equal(rUnequal.gate.final_stage_succeeded, true)
assert.equal(rUnequal.gate.full_data_eval_ok, true)
assert.equal(rUnequal.gate.prefix_only_win, false)
assert.equal(rUnequal.gate.winning_share, 1)
assert.equal(rUnequal.gate.replay_passed, true)
assert(rUnequal.gate.clip1_n > rUnequal.gate.clip2_n, 'Must keep unequal track lengths')
assert(rUnequal.gate.clip1_rms_px <= DUAL_CLIP_GATE_POLICY.maxClip1AbsRmsPx)
assert(rUnequal.gate.clip2_rms_px <= DUAL_CLIP_GATE_POLICY.maxClip2RmsPx)
assert.equal(rUnequal.got.world, rUnequal.got.v.world, 'Returned world and v.world must be synchronized canonical objects')

// 2. Corrupted second clip must reject and preserve Clip 1 untouched
const { learnSecond: shippingLearnSecond } = await import('../../src/course-more.js')
const { explainBest: shippingExplainBest } = await import('../../src/fit.js')
const { learnSecondInstrumented } = await import('./export_production/instrumented_learn_second.mjs')

const badPts = pts.map((p, i) => p && i > Math.floor(pts.length * 0.55) ? { ...p, x: p.x + 45, y: p.y - 30 } : p)
const rCorrupt = safeLearnSecond(got1, badPts, fx.fps, { draws: 4 })
assert.equal(rCorrupt.ok, false, 'Corrupted Clip 2 must be rejected')
assert.equal(rCorrupt.got, got1, 'Rejected fusion must preserve original Clip 1 reference intact')

// 2b. Exact parity test: instrumented solver matches shipping `learnSecond` bit-for-bit on normal solve!
const rawShip = shippingLearnSecond(got1, shortPts, fx.fps, { draws: 4 })
const rawInst = learnSecondInstrumented(got1, shortPts, fx.fps, { draws: 4 })
assert.equal(rawInst.course.z.length, rawShip.course.z.length, 'Instrumented z length must match shipping')
for (let i = 0; i < rawShip.course.z.length; i++) {
  assert(Math.abs(rawInst.course.z[i] - rawShip.course.z[i]) < 1e-12, `Instrumented z[${i}] drifted from shipping`)
}
assert(Math.abs(rawInst.off - rawShip.off) < 1e-12, 'Instrumented off must match shipping')
console.log('  [PASS] exact parity between learnSecondInstrumented and shipping learnSecond (max |dz| < 1e-12)')

// 3. Direct verifier adversarial corruptions (ALL 30 must fail closed!)
const probes = {
  missing_obs_x: g => { delete g.course.films[1].list[18].x },
  nan_clip1: g => { g.course.films[0].list[18].x = Number.NaN },
  mismatched_time: g => { g.course.films[1].list[22].i += 500 },
  inconsistent_t_array_monotonic: g => { g.course.films[1].t[10] += 5.0 },
  out_of_order_time: g => { const tmp = g.course.films[1].list[10].i; g.course.films[1].list[10].i = g.course.films[1].list[12].i; g.course.films[1].list[12].i = tmp },
  stale_world_surfaces: g => { g.world.surfaces = []; g.v.world.surfaces = [] },
  stale_world_items: g => { g.world.items = []; g.v.world.items = [] },
  displaced_world: g => { g.world.items[0].pos[0] += 5 },
  bad_dim: g => { g.world.items[0].pos = [] },
  bad_clip1_fps: g => { g.course.films[0].fps *= 2 },
  bad_second_fps: g => { g.course.films[1].fps *= 2 },
  bad_second_fps_and_source_fps: g => { g.course.films[1].fps *= 2; g.clip2_source.source_fps *= 2; g.clip2_source.source_timebase_s /= 2 },
  missing_clip2_source: g => { delete g.clip2_source; delete g.course.films[1].source },
  clip2_fps_zero: g => { g.course.films[1].fps = 0 },
  bad_rate: g => { g.course.rate *= 2 },
  bad_px: g => { g.course.px *= 2 },
  stale_v_only: g => { g.v.world = structuredClone(g.world); g.v.world.items[0].pos[0] += 4 },
  no_secondary_world: g => { if (g.v) delete g.v.world },
  bad_second_index: g => { g.course.films[1].on = 100 },
  unknown_final_stage: g => { g.solver_completed = false },
  status_missing: g => { delete g.solver_completed; delete g.solver_final_stage_status; delete g.solver_status },
  status_failed: g => { g.solver_final_stage_status = 'failed' },
  status_earlier_fit: g => { g.solver_final_stage_status = 'earlier_fit'; g.solver_completed = false },
  status_unavailable: g => { g.solver_final_stage_status = 'unavailable_status'; g.solver_completed = false },
  status_non_boolean: g => { g.solver_completed = 'false' },
  status_contradictory_details: g => { g.solver_status.final_stage_succeeded = false },
  fail_explicit: g => { g.final_stage_ok = false },
  third_corrupted_track: g => { g.course.films.push({ list: [], t: [] }) },
  bad_base_fit_tampered_clip1: g => { g.course.films[0].list.forEach(p => { p.x += 1.8 }) },
  truncated_clip2: g => { g.course.films[1].list = g.course.films[1].list.slice(0, 10) },
  failed_final_stage_perturbed_z: g => { g.course.z[HEAD + 1] += 0.08 },
  nonfinite_z: g => { g.course.z[0] = Number.NaN },
  nonfinite_off: g => { g.off = Number.NaN },
}

for (const [name, mutate] of Object.entries(probes)) {
  const cand = structuredClone(rUnequal.got)
  mutate(cand)
  const out = verifyDualClipFusion(got1, cand)
  assert.equal(out.accepted, false, `Adversarial probe ${name} MUST be rejected, got: ${JSON.stringify(out)}`)
  assert.equal(out.replay_passed, false, `Adversarial probe ${name} must not report replay_passed=true`)
  if (name !== 'failed_final_stage_perturbed_z') {
    assert.equal(out.structural_ok, false, `Adversarial probe ${name} must be rejected structurally, got: ${JSON.stringify(out)}`)
  }
  console.log(`  [PASS] rejected ${name.padEnd(32)} -> status=${out.optimizer_status} reason=${out.reason}`)
}

// 4. Fault-injection regression (promoted from completion.mjs):
//    Force `explainBest` to return `null` on EVERY `share === 1` attempt across BOTH share loops!
//    Must retain the earlier prefix fit ONLY as a diagnostic, reject in strict mode, and return Clip 1.
let droppedShare1 = 0
const rInjectedNull = safeLearnSecond(got1, shortPts, fx.fps, {
  draws: 4,
  _explainBest: (z, misses, opts, ctx) => {
    if (ctx && ctx.share === 1 && !ctx.is_draw) {
      droppedShare1 += 1
      return null
    }
    return shippingExplainBest(z, misses, opts)
  },
})
assert(droppedShare1 >= 1, 'Fault injection must have intercepted at least one share=1 attempt')
assert.equal(rInjectedNull.ok, false, 'Strict mode MUST reject prefix-only earlier_fit when share=1 returns null')
assert.equal(rInjectedNull.got, got1, 'Strict rejection must return first-film prediction (got1)')
assert.equal(rInjectedNull.gate.accepted, false)
assert.equal(rInjectedNull.gate.solver_completed, false)
assert.equal(rInjectedNull.gate.optimizer_status, 'earlier_fit')
assert.equal(rInjectedNull.gate.prefix_only_win, true)
assert.equal(rInjectedNull.gate.reason, 'solver_prefix_only_earlier_fit')
assert(rInjectedNull.diagnostic_earlier_fit !== null, 'Earlier fit must be preserved as diagnostic')
assert(rInjectedNull.diagnostic_earlier_fit.winning_share < 1, 'Diagnostic winning_share must be < 1')
assert.equal(rInjectedNull.diagnostic_earlier_fit.replay_ok, true, 'Diagnostic confirms earlier fit replayed well')
console.log(
  `  [PASS] fault-injection share=1->null (dropped=${droppedShare1}): strict rejected as earlier_fit (share=${rInjectedNull.diagnostic_earlier_fit.winning_share}), diagnostic replay rms=${rInjectedNull.diagnostic_earlier_fit.clip2_rms_px}px`,
)

// 4b. Uninstrumented shipping solver call must be marked `unavailable_status` and rejected in strict mode!
const rUninst = safeLearnSecond(got1, shortPts, fx.fps, { draws: 4, useShippingUninstrumented: true })
assert.equal(rUninst.ok, false, 'Uninstrumented shipping call must not be stamped completed in strict mode')
assert.equal(rUninst.got, got1)
assert.equal(rUninst.gate.optimizer_status, 'unavailable_status')
assert.equal(rUninst.gate.solver_completed, false)
console.log(`  [PASS] uninstrumented shipping call honestly marked unavailable_status & rejected in strict mode`)

// 5. Legitimate unequal frame rate positive test (30 fps Clip 2 on 60 fps Clip 1 after valid time conversion!)
const halfRatePts2 = shortPts.filter((_, idx) => idx % 2 === 0)
const rUnequalFps = safeLearnSecond(got1, halfRatePts2, fx.fps / 2, { added: [], draws: 4 })
assert.equal(rUnequalFps.ok, true, `Legitimate 30fps Clip 2 on 60fps Clip 1 must pass: ${JSON.stringify(rUnequalFps.gate)}`)
assert.equal(rUnequalFps.gate.clip1_fps, fx.fps)
assert.equal(rUnequalFps.gate.clip2_fps, fx.fps / 2)
assert.equal(rUnequalFps.gate.optimizer_status, 'accepted_final_fit')
assert.equal(rUnequalFps.gate.structural_ok, true)
assert.equal(rUnequalFps.gate.statistical_ok, true)
console.log(`  [PASS] accepted legitimate unequal fps (clip1=${rUnequalFps.gate.clip1_fps}fps, clip2=${rUnequalFps.gate.clip2_fps}fps)`)

// 6. Structural-only vs statistical separation check
const tightStat = verifyDualClipFusion(got1, rUnequal.got, { maxClip2RmsPx: 0.001 })
assert.equal(tightStat.accepted, false)
assert.equal(tightStat.structural_ok, true)
assert.equal(tightStat.statistical_ok, false)
assert.equal(tightStat.rejection_category, 'statistical')
const structOnly = verifyDualClipFusion(got1, rUnequal.got, { maxClip2RmsPx: 0.001, structuralOnly: true })
assert.equal(structOnly.accepted, true)
assert.equal(structOnly.structural_ok, true)
assert.equal(structOnly.statistical_ok, false)

// 7. canonicalizeFusedResult restores valid world/v.world AND preserves failures (never upgrades failed -> accepted!)
const rawCopy = structuredClone(rUnequal.got)
rawCopy.v.world = { items: [] }
assert.equal(verifyDualClipFusion(got1, rawCopy).accepted, false, 'Stale v.world must be rejected')
const fixed = canonicalizeFusedResult(rawCopy)
assert.equal(verifyDualClipFusion(got1, fixed).accepted, true, 'Canonicalized object must pass')

const failedCopy = structuredClone(rUnequal.got)
failedCopy.solver_completed = false
failedCopy.solver_final_stage_status = 'earlier_fit'
const afterCanon = canonicalizeFusedResult(failedCopy, { solver_completed: true, solver_final_stage_status: 'accepted_final_fit' })
assert.equal(afterCanon.solver_completed, false, 'canonicalizeFusedResult must preserve failure')
assert.equal(afterCanon.solver_final_stage_status, 'earlier_fit', 'canonicalizeFusedResult must never overwrite earlier_fit')
assert.equal(verifyDualClipFusion(got1, afterCanon).accepted, false)
console.log('  [PASS] canonicalizeFusedResult preserves failure status & rejects upgrade attempts')

console.log(`[PASS] safe_second_fit v3.2.0 fail-closed suite: 2 positive pairs + exact shipping parity + ${Object.keys(probes).length} adversarial probes + share=1 fault injection + unavailable-status + canonical failure preservation all passed`)
