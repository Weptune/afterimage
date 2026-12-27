// Permanent, fixture-based fail-closed regression suite for safe_second_fit.mjs.
// Uses a stable local fixture independent of source text, verifies good unequal-length pair
// passes, AND challenges all 11 adversarial corruptions (including every probe in Codex's gate.mjs).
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
assert.equal(rUnequal.gate.replay_passed, true)
assert(rUnequal.gate.clip1_n > rUnequal.gate.clip2_n, 'Must keep unequal track lengths')
assert(rUnequal.gate.clip1_rms_px <= DUAL_CLIP_GATE_POLICY.maxClip1AbsRmsPx)
assert(rUnequal.gate.clip2_rms_px <= DUAL_CLIP_GATE_POLICY.maxClip2RmsPx)
assert.equal(rUnequal.got.world, rUnequal.got.v.world, 'Returned world and v.world must be synchronized canonical objects')

// 2. Corrupted second clip must reject and preserve Clip 1 untouched
const badPts = pts.map((p, i) => p && i > Math.floor(pts.length * 0.55) ? { ...p, x: p.x + 45, y: p.y - 30 } : p)
const rCorrupt = safeLearnSecond(got1, badPts, fx.fps, { draws: 4 })
assert.equal(rCorrupt.ok, false, 'Corrupted Clip 2 must be rejected')
assert.equal(rCorrupt.got, got1, 'Rejected fusion must preserve original Clip 1 reference intact')

// 3. Direct verifier adversarial corruptions (ALL 21 must fail closed!)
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
  clip2_fps_zero: g => { g.course.films[1].fps = 0 },
  bad_rate: g => { g.course.rate *= 2 },
  bad_px: g => { g.course.px *= 2 },
  stale_v_only: g => { g.v.world = structuredClone(g.world); g.v.world.items[0].pos[0] += 4 },
  bad_second_index: g => { g.course.films[1].on = 100 },
  unknown_final_stage: g => { g.solver_completed = false },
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
  assert.equal(out.structural_ok, false, `Adversarial probe ${name} must be rejected structurally`)
  console.log(`  [PASS] rejected ${name.padEnd(32)} -> reason=${out.reason}`)
}

// 4. Legitimate unequal frame rate positive test (30 fps Clip 2 on 60 fps Clip 1 after valid time conversion!)
const halfRatePts2 = shortPts.filter((_, idx) => idx % 2 === 0)
const rUnequalFps = safeLearnSecond(got1, halfRatePts2, fx.fps / 2, { added: [], draws: 4 })
assert.equal(rUnequalFps.ok, true, `Legitimate 30fps Clip 2 on 60fps Clip 1 must pass: ${JSON.stringify(rUnequalFps.gate)}`)
assert.equal(rUnequalFps.gate.clip1_fps, fx.fps)
assert.equal(rUnequalFps.gate.clip2_fps, fx.fps / 2)
assert.equal(rUnequalFps.gate.structural_ok, true)
assert.equal(rUnequalFps.gate.statistical_ok, true)
console.log(`  [PASS] accepted legitimate unequal fps (clip1=${rUnequalFps.gate.clip1_fps}fps, clip2=${rUnequalFps.gate.clip2_fps}fps)`)

// 5. Structural-only vs statistical separation check
const tightStat = verifyDualClipFusion(got1, rUnequal.got, { maxClip2RmsPx: 0.001 })
assert.equal(tightStat.accepted, false)
assert.equal(tightStat.structural_ok, true)
assert.equal(tightStat.statistical_ok, false)
assert.equal(tightStat.rejection_category, 'statistical')
const structOnly = verifyDualClipFusion(got1, rUnequal.got, { maxClip2RmsPx: 0.001, structuralOnly: true })
assert.equal(structOnly.accepted, true)
assert.equal(structOnly.structural_ok, true)
assert.equal(structOnly.statistical_ok, false)

// 6. Verify canonicalizeFusedResult restores valid world/v.world on raw learnSecond output
const rawCopy = structuredClone(rUnequal.got)
rawCopy.v.world = { items: [] }
assert.equal(verifyDualClipFusion(got1, rawCopy).accepted, false, 'Stale v.world must be rejected')
const fixed = canonicalizeFusedResult(rawCopy)
assert.equal(verifyDualClipFusion(got1, fixed).accepted, true, 'Canonicalized object must pass')

console.log(`[PASS] safe_second_fit fail-closed suite: 2 positive pairs (unequal length & unequal fps) + ${Object.keys(probes).length} adversarial probes + structural/statistical separation + canonical world check all passed`)
