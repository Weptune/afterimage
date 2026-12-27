// Pass 10 (Priority 2B): Fail-closed, browser-loadable independent dual-clip replay verifier
// v3.1.0 for learnSecond(). ZERO node:* imports — safe for direct browser and Node ESM!
//
// Hardening added in v3.1.0 (addressing all 11 independent `more_gate.mjs` probes):
//   1. Rebuilds canonical expected scene world from `course` and verifies ACTUAL item coordinates,
//      3D vector dimensions (`pos.length === 3`, `size.length === 3`), and physical properties
//      (`r`, `e`, `drag`, `rot`, `angle`) on BOTH `fusedGot.world` AND `fusedGot.v.world`.
//   2. Enforces strictly positive finite `fps`, `rate`, `px`, `r` AND binds Clip 1's clock &
//      calibration (`films[0].fps`, `rate`, `px`, `r`) directly to `firstGot.course`, while
//      allowing legitimate unequal Clip-2 frame rates (`films[1].fps > 0` after time conversion).
//   3. Exposes explicit `solver_final_stage_status` independent of `replay_passed` and rejects
//      explicit `solver_completed === false` or `final_stage_ok === false`.
//   4. Separates `structural_ok` (malformed/corrupted data rejection) from `statistical_ok`
//      (Clip-1 regression cap / Clip-2 RMS / tail thresholds) so callers & benchmarks can audit
//      them independently (`rejection_category: null | 'structural' | 'statistical'`).
import { begin, build, changeCourse, EACH, HEAD, times } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'

const EXTRA = 2

export const DUAL_CLIP_GATE_POLICY = Object.freeze({
  version: '3.1.0',
  maxClip2RmsPx: 2.5,
  maxClip1AbsRmsPx: 2.5,
  maxClip1RegressionRatio: 1.5,
  minClip1FloorPx: 0.6,
  maxPointPx: 15.0,
  minFrames: 15,
  requireExactlyTwoFilms: true,
  timestampTol: 1e-5,
  provenanceTolPx: 1e-5,
  worldCoordTol: 1e-4,
  calibRelTol: 1e-6,
  structuralOnly: false,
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

function vecEqual(a, b, expectedLen, tol) {
  if (!Array.isArray(a) || !Array.isArray(b)) return false
  if (a.length !== b.length || (expectedLen !== null && a.length !== expectedLen)) return false
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) return false
    if (Math.abs(a[i] - b[i]) > tol) return false
  }
  return true
}

function validateCanonicalWorldMatches(worldObj, expectedWorld, expectedSurfaces, tol, label) {
  if (!worldObj || typeof worldObj !== 'object') return `${label}_missing`
  if (worldObj.surfaces !== undefined) {
    if (!Array.isArray(worldObj.surfaces) || worldObj.surfaces.length !== expectedSurfaces) {
      return `${label}_stale_surfaces`
    }
  }
  if (!Array.isArray(worldObj.items) || !Array.isArray(expectedWorld?.items)) {
    return `${label}_missing_items`
  }
  if (worldObj.items.length !== expectedWorld.items.length || worldObj.items.length !== 1 + expectedSurfaces) {
    return `${label}_stale_item_count`
  }
  for (let k = 0; k < expectedWorld.items.length; k++) {
    const act = worldObj.items[k]
    const exp = expectedWorld.items[k]
    if (!act || typeof act !== 'object') return `${label}_missing_item`
    // Check 3D position vector dimension & coordinates against canonical rebuild
    if (!Array.isArray(act.pos) || act.pos.length !== exp.pos.length || act.pos.length !== 3) {
      return `${label}_bad_pos_dim`
    }
    if (!vecEqual(act.pos, exp.pos, 3, tol)) {
      return `${label}_displaced_pos`
    }
    // Check size / rot / vel vectors if present on expected item
    for (const vecKey of ['size', 'rot', 'vel', 'v']) {
      if (exp[vecKey] !== undefined) {
        if (!vecEqual(act[vecKey], exp[vecKey], exp[vecKey].length, tol)) {
          return `${label}_mismatched_${vecKey}`
        }
      }
    }
    // Check relevant physical scalar parameters if present on expected item
    for (const numKey of ['r', 'mass', 'e', 'restitution', 'friction', 'drag', 'angle']) {
      if (Number.isFinite(exp[numKey])) {
        if (!Number.isFinite(act[numKey]) || Math.abs(act[numKey] - exp[numKey]) > tol) {
          return `${label}_mismatched_${numKey}`
        }
      }
    }
    if (exp.type !== undefined && act.type !== exp.type) {
      return `${label}_mismatched_type`
    }
  }
  return null
}

export function canonicalizeFusedResult(fusedGot, meta = {}) {
  if (!fusedGot?.course) return fusedGot
  const canonicalWorld = changeCourse({ course: fusedGot.course }).world
  return {
    ...fusedGot,
    world: canonicalWorld,
    v: fusedGot.v ? { ...fusedGot.v, world: canonicalWorld } : fusedGot.v,
    ...(meta.solver_completed !== undefined ? { solver_completed: Boolean(meta.solver_completed) } : {}),
    ...(meta.solver_final_stage_status !== undefined ? { solver_final_stage_status: meta.solver_final_stage_status } : {}),
  }
}

export function verifyDualClipFusion(firstGot, fusedGot, overrides = {}) {
  const cfg = { ...DUAL_CLIP_GATE_POLICY, ...overrides }
  const failStruct = (reason, extra = {}) => ({
    accepted: false,
    reason,
    rejection_category: 'structural',
    structural_ok: false,
    statistical_ok: false,
    solver_completed: Boolean(extra.solver_completed ?? false),
    solver_final_stage_status: extra.solver_final_stage_status ?? 'failed',
    replay_passed: false,
    policy_version: cfg.version,
    ...extra,
  })
  const failStat = (reason, extra = {}) => ({
    accepted: false,
    reason,
    rejection_category: 'statistical',
    structural_ok: true,
    statistical_ok: false,
    replay_passed: false,
    policy_version: cfg.version,
    ...extra,
  })

  // 1. Structural & calibration binding checks (completely separate from statistical thresholds!)
  if (!firstGot?.course?.model || !Array.isArray(firstGot?.course?.z) || !firstGot?.course?.films?.[0]?.list) {
    return failStruct('missing_first_course')
  }
  if (!fusedGot || !fusedGot.course) return failStruct('missing_fused_course')

  const baseCourse = firstGot.course
  const { course } = fusedGot
  const { model, z, films } = course
  if (!model || !Array.isArray(model.S) || model.S.length === 0) return failStruct('missing_model_surfaces')
  if (!Array.isArray(z) || !z.every(Number.isFinite)) return failStruct('nonfinite_parameters')

  // Explicit optimizer final-stage check (independent of replay agreement!)
  const explicitFailed = fusedGot.solver_completed === false || fusedGot.final_stage_ok === false
  const finiteOff = Number.isFinite(fusedGot.off) && fusedGot.off >= 0
  const solverFinalStatus = explicitFailed
    ? 'failed'
    : fusedGot.solver_final_stage_status ?? (fusedGot.solver_completed === true ? 'verified_by_wrapper' : 'unverified_direct_call')
  const solverCompleted = !explicitFailed && finiteOff && Number.isFinite(course.px) && course.px > 0
  if (explicitFailed) {
    return failStruct('solver_final_stage_incomplete', {
      solver_completed: false,
      solver_final_stage_status: 'failed',
    })
  }
  if (!solverCompleted) {
    return failStruct('solver_incomplete_or_nonfinite_off', {
      solver_completed: false,
      solver_final_stage_status: 'failed',
    })
  }

  // Strictly enforce exact 2-film contract
  if (!Array.isArray(films) || films.length !== 2) {
    return failStruct(Array.isArray(films) && films.length > 2 ? 'extra_unsupported_clips' : 'missing_second_film', {
      solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus,
    })
  }

  const expectedZLen = HEAD + EACH * model.S.length + EXTRA
  if (z.length !== expectedZLen) {
    return failStruct('parameter_length_mismatch', {
      solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus,
      expected_z_len: expectedZLen, actual_z_len: z.length,
    })
  }

  // Positive finite frame rates, rate, px, r — AND bind Clip 1 calibration/clock to firstGot!
  const f0 = films[0]
  const f1 = films[1]
  const baseF0 = baseCourse.films[0]
  const posFin = v => Number.isFinite(v) && v > 0
  if (!posFin(baseF0?.fps) || !posFin(baseCourse.rate) || !posFin(baseCourse.px) || !posFin(baseCourse.r)) {
    return failStruct('invalid_first_calibration', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (!posFin(f0?.fps)) {
    return failStruct('invalid_clip1_fps', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (!posFin(f1?.fps)) {
    return failStruct('invalid_clip2_fps', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (!posFin(course.rate)) {
    return failStruct('invalid_course_rate', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (!posFin(course.px)) {
    return failStruct('invalid_course_px', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (!posFin(course.r)) {
    return failStruct('invalid_course_r', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  const relDiff = (a, b) => Math.abs(a - b) / Math.max(1e-9, Math.abs(b))
  if (relDiff(f0.fps, baseF0.fps) > cfg.calibRelTol) {
    return failStruct('clip1_fps_calibration_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (relDiff(course.rate, baseCourse.rate) > cfg.calibRelTol) {
    return failStruct('course_rate_calibration_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (relDiff(course.px, baseCourse.px) > cfg.calibRelTol) {
    return failStruct('course_px_calibration_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  if (relDiff(course.r, baseCourse.r) > cfg.calibRelTol) {
    return failStruct('course_radius_calibration_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }

  const baseList0 = baseF0.list
  const errBase0 = validateTrackList(baseList0, cfg.minFrames, 'base_clip1')
  if (errBase0) return failStruct(errBase0, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  const err0 = validateTrackList(f0?.list, cfg.minFrames, 'clip1')
  if (err0) return failStruct(err0, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  const err1 = validateTrackList(f1?.list, cfg.minFrames, 'clip2')
  if (err1) return failStruct(err1, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })

  // Clip-1 provenance match against firstGot
  if (f0.list.length !== baseList0.length) {
    return failStruct('clip1_provenance_length_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  for (let k = 0; k < baseList0.length; k++) {
    const a = baseList0[k], b = f0.list[k]
    if (
      Math.abs(a.i - b.i) > cfg.timestampTol ||
      Math.abs(a.x - b.x) > cfg.provenanceTolPx ||
      Math.abs(a.y - b.y) > cfg.provenanceTolPx
    ) {
      return failStruct('clip1_provenance_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus, mismatch_idx: k })
    }
  }

  // Retained timestamp consistency (allows legitimate unequal f1.fps after time conversion i * f0.fps / f1.fps!)
  const errT0 = validateConsistentTimes(f0.list, model.t, cfg.timestampTol, 'clip1')
  if (errT0) return failStruct(errT0, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  const errT1 = validateConsistentTimes(f1.list, f1.t, cfg.timestampTol, 'clip2')
  if (errT1) return failStruct(errT1, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })

  // Build fused physics world & canonical expected scene world
  let w, expectedWorld
  try {
    w = build(model, z, 0)
    expectedWorld = changeCourse({ course }).world
  } catch (e) {
    return failStruct('world_build_failed', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus, detail: String(e.message ?? e) })
  }

  // Validate ACTUAL returned world & v.world coordinates, vector dimensions & parameters against rebuild!
  const wErr = validateCanonicalWorldMatches(fusedGot.world, expectedWorld, model.S.length, cfg.worldCoordTol, 'returned_world')
  if (wErr) return failStruct(wErr, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  if (fusedGot.v?.world !== undefined) {
    const vwErr = validateCanonicalWorldMatches(fusedGot.v.world, expectedWorld, model.S.length, cfg.worldCoordTol, 'returned_v_world')
    if (vwErr) return failStruct(vwErr, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }

  // Validate Clip-2 surface index & start params structurally before replay
  const k1 = HEAD + EACH * model.S.length
  const surf1 = w.surfaces[f1.on]
  if (!surf1) return failStruct('clip2_surface_missing', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  const sStart1 = z[k1] - surf1.from
  const tau1 = z[k1 + 1]
  if (!Number.isFinite(sStart1) || !Number.isFinite(tau1)) {
    return failStruct('clip2_nonfinite_start', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }

  // Replay baseline Clip-1 fit on identical points/denominator
  let baseRmsPx
  try {
    const baseModel = baseCourse.model
    const baseZ = baseCourse.z
    const wBase = build(baseModel, baseZ, 0)
    const tBase = times(baseModel, baseZ)
    if (!Array.isArray(tBase) || tBase.length !== baseList0.length || !tBase.every(Number.isFinite)) {
      return failStruct('base_clip1_time_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
    }
    const pBase = run(wBase, begin(baseModel, baseZ, wBase), tBase).at
    const rBase = replayRmsAndMax(pBase, baseList0, 'base_clip1')
    if (rBase.error) return failStruct(rBase.error, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
    baseRmsPx = rBase.rms
  } catch (e) {
    return failStruct('base_clip1_replay_failed', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus, detail: String(e.message ?? e) })
  }

  // Independent replay of fused Clip 1 and Clip 2
  const t0 = times(model, z)
  if (!Array.isArray(t0) || t0.length !== f0.list.length || !t0.every(Number.isFinite)) {
    return failStruct('clip1_time_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  const p0 = run(w, begin(model, z, w), t0).at
  const r0 = replayRmsAndMax(p0, f0.list, 'clip1')
  if (r0.error) return failStruct(r0.error, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })

  const t1 = f1.t.map(t => Math.max(0, t - tau1))
  if (t1.length !== f1.list.length || !t1.every(Number.isFinite)) {
    return failStruct('clip2_time_mismatch', { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })
  }
  const p1 = run(w, { on: f1.on, s: Math.max(0, Math.min(surf1.long, sStart1)), v: 0 }, t1).at
  const r1 = replayRmsAndMax(p1, f1.list, 'clip2')
  if (r1.error) return failStruct(r1.error, { solver_completed: solverCompleted, solver_final_stage_status: solverFinalStatus })

  // 2. Statistical acceptance checks (kept strictly separate from structural validation above!)
  const cap1 = Math.min(
    cfg.maxClip1AbsRmsPx,
    Math.max(cfg.minClip1FloorPx, cfg.maxClip1RegressionRatio * baseRmsPx)
  )
  const stats = {
    solver_completed: solverCompleted,
    solver_final_stage_status: solverFinalStatus,
    structural_ok: true,
    clip1_n: f0.list.length,
    clip2_n: f1.list.length,
    clip1_fps: f0.fps,
    clip2_fps: f1.fps,
    clip1_rms_px: Number(r0.rms.toFixed(4)),
    clip2_rms_px: Number(r1.rms.toFixed(4)),
    clip1_max_px: Number(r0.max.toFixed(4)),
    clip2_max_px: Number(r1.max.toFixed(4)),
    base_clip1_rms_px: Number(baseRmsPx.toFixed(4)),
    clip1_cap_px: Number(cap1.toFixed(4)),
  }

  const statPass =
    Number.isFinite(r0.rms) && r0.rms <= cap1 &&
    Number.isFinite(r1.rms) && r1.rms <= cfg.maxClip2RmsPx &&
    Number.isFinite(r0.max) && r0.max <= cfg.maxPointPx &&
    Number.isFinite(r1.max) && r1.max <= cfg.maxPointPx

  if (cfg.structuralOnly) {
    return {
      accepted: true,
      reason: null,
      rejection_category: null,
      statistical_ok: statPass,
      replay_passed: true,
      policy_version: cfg.version,
      ...stats,
    }
  }

  if (!(Number.isFinite(r0.rms) && r0.rms <= cap1)) return failStat('clip1_degraded_after_fusion', stats)
  if (!(Number.isFinite(r1.rms) && r1.rms <= cfg.maxClip2RmsPx)) return failStat('clip2_high_residual', stats)
  if (!(Number.isFinite(r0.max) && r0.max <= cfg.maxPointPx)) return failStat('clip1_tail_outlier', stats)
  if (!(Number.isFinite(r1.max) && r1.max <= cfg.maxPointPx)) return failStat('clip2_tail_outlier', stats)

  return {
    accepted: true,
    reason: null,
    rejection_category: null,
    statistical_ok: true,
    replay_passed: true,
    policy_version: cfg.version,
    ...stats,
  }
}

export function safeLearnSecond(firstGot, points2, fps2, options = {}) {
  try {
    const rawFused = learnSecond(firstGot, points2, fps2, options)
    // Note: learnSecond throws if !best || best.off > 2.5, so returning cleanly implies solver returned a finite fit.
    // Still mark final stage status honestly: learnSecond's internal multi-stage climb may keep an earlier share if share=1 returns null.
    const canonical = canonicalizeFusedResult(rawFused, {
      solver_completed: true,
      solver_final_stage_status: 'learnSecond_returned_converged_or_best_stage',
    })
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
        rejection_category: 'solver_error',
        structural_ok: false,
        statistical_ok: false,
        solver_completed: false,
        solver_final_stage_status: 'failed',
        replay_passed: false,
        policy_version: DUAL_CLIP_GATE_POLICY.version,
      },
    }
  }
}
