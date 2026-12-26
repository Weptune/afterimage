// Pass 7 (Priority 1): Fail-closed, browser-loadable independent dual-clip replay verifier
// for learnSecond(). ZERO node:* imports — safe for direct browser and Node ESM consumption.
//
// Design guarantees:
//   1. Single centralized DUAL_CLIP_GATE_POLICY shared with epistemic_selector.mjs & POLICY_SPEC.
//   2. Validates exact 2-clip structure, finite strictly-increasing timestamps, exact t vs list.i
//      consistency, finite (x, y) observations, and first-clip provenance matching firstGot.
//   3. Computes base_clip1_rms_px and fused clip1_rms_px on the EXACT SAME retained Clip-1 points,
//      units (px), and sqrt(sum(d^2)/N) denominator.
//   4. Every residual check is fail-closed via !(Number.isFinite(v) && v <= limit) so NaN/Infinity
//      can NEVER pass.
//   5. Distinguishes solver_completed from replay_passed and validates actual returned world /
//      v.world consistency (never relying solely on a fresh throwaway rebuild).
//   6. Preserves firstGot completely untouched on rejection.
import { begin, build, changeCourse, EACH, HEAD, times } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'

const EXTRA = 2

export const DUAL_CLIP_GATE_POLICY = Object.freeze({
  version: '3.0.0',
  maxClip2RmsPx: 2.5,
  maxClip1AbsRmsPx: 2.5,
  maxClip1RegressionRatio: 1.5,
  minClip1FloorPx: 0.6,
  maxPointPx: 15.0,
  minFrames: 15,
  requireExactlyTwoFilms: true,
  timestampTol: 1e-5,
  provenanceTolPx: 1e-5,
})

function validateTrackList(list, minFrames, label) {
  if (!Array.isArray(list) || list.length === 0) return `${label}_empty_track`
  if (list.length < minFrames) return `${label}_truncated_track`
  let prevI = -Infinity
  for (let k = 0; k < list.length; k++) {
    const obs = list[k]
    if (!obs || typeof obs !== 'object') return `${label}_missing_sample`
    if (!Number.isFinite(obs.x) || !Number.isFinite(obs.y)) return `${label}_nonfinite_coord`
    if (!Number.isFinite(obs.i)) return `${label}_nonfinite_time`
    if (k > 0 && !(obs.i > prevI)) return `${label}_out_of_order_time`
    prevI = obs.i
  }
  return null
}

function validateConsistentTimes(list, tArr, tol, label) {
  if (!Array.isArray(tArr) || tArr.length !== list.length) return `${label}_time_length_mismatch`
  const i0 = list[0].i
  for (let k = 0; k < list.length; k++) {
    const tk = tArr[k]
    if (!Number.isFinite(tk)) return `${label}_nonfinite_t_array`
    const expected = list[k].i - i0
    if (Math.abs(tk - expected) > tol) return `${label}_inconsistent_retained_timestamps`
  }
  return null
}

function replayRmsAndMax(points, obsList, label) {
  if (!Array.isArray(points) || points.length !== obsList.length) {
    return { error: `${label}_replay_truncated` }
  }
  let s2 = 0
  let mx = 0
  for (let k = 0; k < obsList.length; k++) {
    const q = points[k]
    const obs = obsList[k]
    if (!Array.isArray(q) || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) {
      return { error: `${label}_nonfinite_replay` }
    }
    const dx = q[0] - obs.x
    const dy = q[1] - obs.y
    const d = Math.hypot(dx, dy)
    if (!Number.isFinite(d)) return { error: `${label}_nonfinite_residual` }
    s2 += d * d
    if (d > mx) mx = d
  }
  const rms = Math.sqrt(s2 / obsList.length)
  if (!Number.isFinite(rms) || !Number.isFinite(mx)) {
    return { error: `${label}_nonfinite_rms` }
  }
  return { error: null, rms, max: mx }
}

function validateSceneWorldObject(worldObj, expectedSurfaces, label) {
  if (!worldObj || typeof worldObj !== 'object') return `${label}_missing`
  // Reject mutated/stale physics-style surfaces array (e.g. surfaces: [])
  if (worldObj.surfaces !== undefined) {
    if (!Array.isArray(worldObj.surfaces) || worldObj.surfaces.length !== expectedSurfaces) {
      return `${label}_stale_surfaces`
    }
  }
  if (!Array.isArray(worldObj.items) || worldObj.items.length !== 1 + expectedSurfaces) {
    return `${label}_stale_item_count`
  }
  for (const it of worldObj.items) {
    if (!it || !Array.isArray(it.pos) || !it.pos.every(Number.isFinite)) {
      return `${label}_nonfinite_item`
    }
  }
  return null
}

export function canonicalizeFusedResult(fusedGot) {
  if (!fusedGot?.course) return fusedGot
  const canonicalWorld = changeCourse({ course: fusedGot.course }).world
  return {
    ...fusedGot,
    world: canonicalWorld,
    v: fusedGot.v ? { ...fusedGot.v, world: canonicalWorld } : fusedGot.v,
  }
}

export function verifyDualClipFusion(firstGot, fusedGot, overrides = {}) {
  const cfg = { ...DUAL_CLIP_GATE_POLICY, ...overrides }
  const fail = (reason, extra = {}) => ({
    accepted: false,
    reason,
    solver_completed: Boolean(extra.solver_completed ?? false),
    replay_passed: false,
    policy_version: cfg.version,
    ...extra,
  })

  if (!firstGot?.course?.model || !Array.isArray(firstGot?.course?.z) || !firstGot?.course?.films?.[0]?.list) {
    return fail('missing_first_course')
  }
  if (!fusedGot || !fusedGot.course) return fail('missing_fused_course')

  const { course } = fusedGot
  const { model, z, films } = course
  if (!model || !Array.isArray(model.S) || model.S.length === 0) return fail('missing_model_surfaces')
  if (!Array.isArray(z) || !z.every(Number.isFinite)) return fail('nonfinite_parameters')

  // Strictly enforce exact 2-film contract (rejects missing clip 2 AND unexpected 3rd clip!)
  if (!Array.isArray(films) || films.length !== 2) {
    return fail(Array.isArray(films) && films.length > 2 ? 'extra_unsupported_clips' : 'missing_second_film')
  }

  const expectedZLen = HEAD + EACH * model.S.length + EXTRA
  if (z.length !== expectedZLen) {
    return fail('parameter_length_mismatch', { expected_z_len: expectedZLen, actual_z_len: z.length })
  }

  // Distinguish solver completion (learnSecond converged with finite off) from replay passing
  const solverCompleted = Number.isFinite(fusedGot.off) && fusedGot.off >= 0 && Number.isFinite(course.px) && course.px > 0
  if (!solverCompleted) {
    return fail('solver_incomplete_or_nonfinite_off', { solver_completed: false })
  }

  const f0 = films[0]
  const f1 = films[1]
  const baseList0 = firstGot.course.films[0].list

  // Validate both tracks strictly (no missing/NaN coords, strictly increasing finite timestamps)
  const errBase0 = validateTrackList(baseList0, cfg.minFrames, 'base_clip1')
  if (errBase0) return fail(errBase0, { solver_completed: solverCompleted })
  const err0 = validateTrackList(f0?.list, cfg.minFrames, 'clip1')
  if (err0) return fail(err0, { solver_completed: solverCompleted })
  const err1 = validateTrackList(f1?.list, cfg.minFrames, 'clip2')
  if (err1) return fail(err1, { solver_completed: solverCompleted })

  // Verify Clip-1 input provenance: retained Clip-1 track must match firstGot's Clip-1 track!
  if (f0.list.length !== baseList0.length) {
    return fail('clip1_provenance_length_mismatch', { solver_completed: solverCompleted })
  }
  for (let k = 0; k < baseList0.length; k++) {
    const a = baseList0[k], b = f0.list[k]
    if (
      Math.abs(a.i - b.i) > cfg.timestampTol ||
      Math.abs(a.x - b.x) > cfg.provenanceTolPx ||
      Math.abs(a.y - b.y) > cfg.provenanceTolPx
    ) {
      return fail('clip1_provenance_mismatch', { solver_completed: solverCompleted, mismatch_idx: k })
    }
  }

  // Verify retained timestamps (model.t & f1.t) match list[k].i - list[0].i identically
  const errT0 = validateConsistentTimes(f0.list, model.t, cfg.timestampTol, 'clip1')
  if (errT0) return fail(errT0, { solver_completed: solverCompleted })
  const errT1 = validateConsistentTimes(f1.list, f1.t, cfg.timestampTol, 'clip2')
  if (errT1) return fail(errT1, { solver_completed: solverCompleted })

  // Build fused physics world
  let w
  try {
    w = build(model, z, 0)
  } catch (e) {
    return fail('world_build_failed', { solver_completed: solverCompleted, detail: String(e.message ?? e) })
  }

  // Replay baseline Clip-1 fit on the EXACT SAME retained Clip-1 points & denominator!
  let baseRmsPx
  try {
    const baseModel = firstGot.course.model
    const baseZ = firstGot.course.z
    const wBase = build(baseModel, baseZ, 0)
    const tBase = times(baseModel, baseZ)
    if (!Array.isArray(tBase) || tBase.length !== baseList0.length || !tBase.every(Number.isFinite)) {
      return fail('base_clip1_time_mismatch', { solver_completed: solverCompleted })
    }
    const pBase = run(wBase, begin(baseModel, baseZ, wBase), tBase).at
    const rBase = replayRmsAndMax(pBase, baseList0, 'base_clip1')
    if (rBase.error) return fail(rBase.error, { solver_completed: solverCompleted })
    baseRmsPx = rBase.rms
  } catch (e) {
    return fail('base_clip1_replay_failed', { solver_completed: solverCompleted, detail: String(e.message ?? e) })
  }

  // Independent replay of fused Clip 1
  const t0 = times(model, z)
  if (!Array.isArray(t0) || t0.length !== f0.list.length || !t0.every(Number.isFinite)) {
    return fail('clip1_time_mismatch', { solver_completed: solverCompleted })
  }
  const p0 = run(w, begin(model, z, w), t0).at
  const r0 = replayRmsAndMax(p0, f0.list, 'clip1')
  if (r0.error) return fail(r0.error, { solver_completed: solverCompleted })

  // Independent replay of fused Clip 2
  const k1 = HEAD + EACH * model.S.length
  const surf1 = w.surfaces[f1.on]
  if (!surf1) return fail('clip2_surface_missing', { solver_completed: solverCompleted })
  const sStart1 = z[k1] - surf1.from
  const tau1 = z[k1 + 1]
  if (!Number.isFinite(sStart1) || !Number.isFinite(tau1)) {
    return fail('clip2_nonfinite_start', { solver_completed: solverCompleted })
  }
  const t1 = f1.t.map(t => Math.max(0, t - tau1))
  if (t1.length !== f1.list.length || !t1.every(Number.isFinite)) {
    return fail('clip2_time_mismatch', { solver_completed: solverCompleted })
  }
  const p1 = run(w, { on: f1.on, s: Math.max(0, Math.min(surf1.long, sStart1)), v: 0 }, t1).at
  const r1 = replayRmsAndMax(p1, f1.list, 'clip2')
  if (r1.error) return fail(r1.error, { solver_completed: solverCompleted })

  // Centralized, documented Clip-1 regression cap on identical points/units/denominator
  const cap1 = Math.min(
    cfg.maxClip1AbsRmsPx,
    Math.max(cfg.minClip1FloorPx, cfg.maxClip1RegressionRatio * baseRmsPx)
  )
  const stats = {
    solver_completed: solverCompleted,
    clip1_n: f0.list.length,
    clip2_n: f1.list.length,
    clip1_rms_px: Number(r0.rms.toFixed(4)),
    clip2_rms_px: Number(r1.rms.toFixed(4)),
    clip1_max_px: Number(r0.max.toFixed(4)),
    clip2_max_px: Number(r1.max.toFixed(4)),
    base_clip1_rms_px: Number(baseRmsPx.toFixed(4)),
    clip1_cap_px: Number(cap1.toFixed(4)),
  }

  // Strictly fail-closed comparisons: !(Number.isFinite(x) && x <= limit)
  if (!(Number.isFinite(r0.rms) && r0.rms <= cap1)) return fail('clip1_degraded_after_fusion', stats)
  if (!(Number.isFinite(r1.rms) && r1.rms <= cfg.maxClip2RmsPx)) return fail('clip2_high_residual', stats)
  if (!(Number.isFinite(r0.max) && r0.max <= cfg.maxPointPx)) return fail('clip1_tail_outlier', stats)
  if (!(Number.isFinite(r1.max) && r1.max <= cfg.maxPointPx)) return fail('clip2_tail_outlier', stats)

  // Validate ACTUAL returned world objects (never rely solely on a throwaway rebuild!)
  const wErr = validateSceneWorldObject(fusedGot.world, model.S.length, 'returned_world')
  if (wErr) return fail(wErr, stats)
  if (fusedGot.v?.world !== undefined) {
    const vwErr = validateSceneWorldObject(fusedGot.v.world, model.S.length, 'returned_v_world')
    if (vwErr) return fail(vwErr, stats)
  }

  return { accepted: true, reason: null, replay_passed: true, policy_version: cfg.version, ...stats }
}

export function safeLearnSecond(firstGot, points2, fps2, options = {}) {
  try {
    const rawFused = learnSecond(firstGot, points2, fps2, options)
    // Build fresh canonical world & v.world BEFORE verification so the verified object IS the returned object!
    const canonical = canonicalizeFusedResult(rawFused)
    const gate = verifyDualClipFusion(firstGot, canonical, options.gate ?? {})
    if (!gate.accepted) return { ok: false, got: firstGot, gate }
    return { ok: true, got: canonical, gate }
  } catch (e) {
    return {
      ok: false,
      got: firstGot,
      gate: {
        accepted: false,
        reason: String(e.message ?? e),
        solver_completed: false,
        replay_passed: false,
        policy_version: DUAL_CLIP_GATE_POLICY.version,
      },
    }
  }
}
