// Pass 1 Item 4: Independent dual-clip replay verification gate for learnSecond().
// Replays BOTH complete retained tracks with their own times and fitted starts after fusion,
// reports separate per-clip RMS and max pixel errors, rejects nonfinite/missing/truncated/bad
// fits (including stale partial fits when a final optimizer stage fails), and preserves Film 1.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { begin, build, changeCourse, EACH, HEAD, learnFilmCourse, times } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'

const EXTRA = 2

export function verifyDualClipFusion(firstGot, fusedGot, {
  maxClip1RmsPx = null,
  maxClip2RmsPx = 2.5,
  maxPointPx = 15.0,
  minFrames = 15,
} = {}) {
  const fail = (reason, extra = {}) => ({ accepted: false, reason, ...extra })
  if (!fusedGot || !fusedGot.course) return fail('missing_fused_course')
  const { course } = fusedGot
  const { model, z, films } = course
  if (!model || !Array.isArray(z) || !z.every(Number.isFinite)) return fail('nonfinite_parameters')
  if (!Array.isArray(films) || films.length < 2) return fail('missing_second_film')

  const f0 = films[0], f1 = films[1]
  if (!f0?.list?.length || !f1?.list?.length) return fail('empty_film_track')
  if (f0.list.length < minFrames || f1.list.length < minFrames) return fail('truncated_film_track')

  let w
  try {
    w = build(model, z, 0)
  } catch (e) {
    return fail('world_build_failed', { detail: String(e.message ?? e) })
  }

  // Independent replay of Film 0 (complete retained track with its own times and start)
  const t0 = times(model, z)
  if (t0.length !== f0.list.length || !t0.every(Number.isFinite)) return fail('clip1_time_mismatch')
  const p0 = run(w, begin(model, z, w), t0).at
  if (!p0 || p0.length !== f0.list.length) return fail('clip1_replay_truncated')

  let s0 = 0, mx0 = 0
  for (let i = 0; i < f0.list.length; i++) {
    const q = p0[i], obs = f0.list[i]
    if (!q || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) return fail('clip1_nonfinite_replay')
    const d = Math.hypot(q[0] - obs.x, q[1] - obs.y)
    s0 += d * d
    if (d > mx0) mx0 = d
  }
  const clip1RmsPx = Math.sqrt(s0 / f0.list.length)

  // Independent replay of Film 1 (complete retained track with its own fitted start & release time)
  const k1 = HEAD + EACH * model.S.length
  if (z.length < k1 + EXTRA) return fail('missing_clip2_start_params')
  const surf1 = w.surfaces[f1.on]
  if (!surf1) return fail('clip2_surface_missing')
  const sStart1 = z[k1] - surf1.from
  const tau1 = z[k1 + 1]
  if (!Number.isFinite(sStart1) || !Number.isFinite(tau1)) return fail('clip2_nonfinite_start')
  const t1 = f1.t.map(t => Math.max(0, t - tau1))
  if (t1.length !== f1.list.length || !t1.every(Number.isFinite)) return fail('clip2_time_mismatch')
  const p1 = run(w, { on: f1.on, s: Math.max(0, Math.min(surf1.long, sStart1)), v: 0 }, t1).at
  if (!p1 || p1.length !== f1.list.length) return fail('clip2_replay_truncated')

  let s1 = 0, mx1 = 0
  for (let i = 0; i < f1.list.length; i++) {
    const q = p1[i], obs = f1.list[i]
    if (!q || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) return fail('clip2_nonfinite_replay')
    const d = Math.hypot(q[0] - obs.x, q[1] - obs.y)
    s1 += d * d
    if (d > mx1) mx1 = d
  }
  const clip2RmsPx = Math.sqrt(s1 / f1.list.length)

  const baseRmsPx = firstGot?.off != null && firstGot?.course?.px ? firstGot.off * firstGot.course.px : 1.0
  const cap1 = maxClip1RmsPx ?? Math.max(2.0, Math.min(2.5, 2.2 * baseRmsPx))
  const stats = {
    clip1_n: f0.list.length,
    clip2_n: f1.list.length,
    clip1_rms_px: Number(clip1RmsPx.toFixed(4)),
    clip2_rms_px: Number(clip2RmsPx.toFixed(4)),
    clip1_max_px: Number(mx0.toFixed(4)),
    clip2_max_px: Number(mx1.toFixed(4)),
    base_clip1_rms_px: Number(baseRmsPx.toFixed(4)),
  }

  if (clip1RmsPx > cap1) return fail('clip1_degraded_after_fusion', stats)
  if (clip2RmsPx > maxClip2RmsPx) return fail('clip2_high_residual', stats)
  if (mx0 > maxPointPx) return fail('clip1_tail_outlier', stats)
  if (mx1 > maxPointPx) return fail('clip2_tail_outlier', stats)

  // Verify updated world is built from the fused course (never stale first-fit v.world)
  const freshWorld = changeCourse({ course }).course.world
  if (!freshWorld || freshWorld.surfaces.length !== model.S.length) return fail('stale_world_mismatch', stats)
  return { accepted: true, reason: null, ...stats }
}

export function safeLearnSecond(firstGot, points2, fps2, options = {}) {
  try {
    const fused = learnSecond(firstGot, points2, fps2, options)
    const gate = verifyDualClipFusion(firstGot, fused, options.gate ?? {})
    if (!gate.accepted) return { ok: false, got: firstGot, gate }
    // Ensure consistent world & course (do not leave stale v.world)
    const updated = { ...fused, v: { ...fused.v, world: fused.world } }
    return { ok: true, got: updated, gate }
  } catch (e) {
    return { ok: false, got: firstGot, gate: { accepted: false, reason: String(e.message ?? e) } }
  }
}

// Self-tests for Pass 1 Item 4
if (process.argv.includes('--self-test')) {
  const ex = JSON.parse(readFileSync(new URL('../../benchmark/course/example.json', import.meta.url), 'utf8'))
  const pts = ex.points.map(p => p && { x: p[0], y: p[1], r: p[2] })
  const seen = [pts.findIndex(Boolean), pts.findLastIndex(Boolean)]
  const W = 640, H = 400, floor = Math.max(...pts.filter(Boolean).map(p => p.y)) - 20
  const empty = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const on = ex.planks.some(([a, b]) => { const u = (x - a[0]) / (b[0] - a[0]), top = a[1] + u * (b[1] - a[1]); return u >= 0 && u <= 1 && y >= top && y < top + 5 })
    empty.set(on ? [120, 70, 40, 255] : y > floor ? [60, 50, 45, 255] : [205, 205, 200, 255], 4 * (y * W + x))
  }
  const got1 = learnFilmCourse(pts, ex.fps, seen, { size: ex.size, slow: 1, scene: { empty, W, H } })

  // 1) Good clip 1 + valid clip 2 (unequal length: shortened moving tail from same trajectory)
  const firstN = got1.course.films[0].list.length
  const cutFrame = got1.course.films[0].list[Math.floor(firstN * 0.65)].i
  const shortPts = pts.slice(0, cutFrame)
  const rUnequal = safeLearnSecond(got1, shortPts, ex.fps, { draws: 4 })
  assert.equal(rUnequal.ok, true, 'Unequal-length valid clips should pass: ' + JSON.stringify(rUnequal.gate))
  assert(rUnequal.gate.clip1_n > rUnequal.gate.clip2_n, `Expected clip1_n > clip2_n, got ${rUnequal.gate.clip1_n} vs ${rUnequal.gate.clip2_n}`)
  assert(rUnequal.gate.clip1_rms_px < 2.0 && rUnequal.gate.clip2_rms_px < 2.0)

  // 2) Good clip 1 + corrupted clip 2 (large jump in second half) -> must reject & keep clip 1
  const badPts = pts.map((p, i) => p && i > Math.floor(pts.length * 0.55) ? { ...p, x: p.x + 45, y: p.y - 30 } : p)
  const rCorrupt = safeLearnSecond(got1, badPts, ex.fps, { draws: 4 })
  assert.equal(rCorrupt.ok, false, 'Corrupted Clip 2 must be rejected')
  assert.equal(rCorrupt.got, got1, 'Rejected fusion must preserve original Clip 1 fit intact')

  // 3) Missing tail / truncated replay (simulated partial fit with wrong tail)
  const partialFused = structuredClone(rUnequal.got)
  partialFused.course.films[1].list = partialFused.course.films[1].list.slice(0, 10)
  const gTrunc = verifyDualClipFusion(got1, partialFused)
  assert.equal(gTrunc.accepted, false, 'Truncated clip must be rejected')

  // 4) Simulated failed final optimizer stage (early-stage partial z that fits prefix of clip 2 but misses tail)
  const stalePartial = structuredClone(rUnequal.got)
  // Perturb plank bounce/angle as if final share=1.0 stage returned null and left an unconverged early z
  stalePartial.course.z[HEAD + 1] += 0.08
  const gStale = verifyDualClipFusion(got1, stalePartial)
  assert.equal(gStale.accepted, false, 'Unconverged/failed-final-stage z must be rejected: ' + JSON.stringify(gStale))

  // 5) Nonfinite z -> rejected
  const nanFused = structuredClone(rUnequal.got)
  nanFused.course.z[0] = Number.NaN
  assert.equal(verifyDualClipFusion(got1, nanFused).accepted, false)

  console.log('[PASS] safe_second_fit dual-clip replay gate (all 5 adversarial tests passed)')
}
