// Pass 11 (Workstream 1): Fail-closed, browser-loadable independent dual-clip replay verifier
// v3.2.0 for dual-clip fusion. ZERO node:* imports — safe for direct browser and Node ESM!
//
// Hardening added in v3.2.0 (addressing completion.mjs & Pass 10 audit findings):
//   1. Never stamps `solver_completed: true` in wrappers or harnesses! Uses the instrumented
//      research solver (`learnSecondInstrumented`) which carries true final-stage status from
//      the actual winning solve across both progressive-share loops.
//   2. Strictly distinguishes four explicit optimizer statuses:
//        - 'accepted_final_fit'  (required for strict fusion acceptance)
//        - 'earlier_fit'         (prefix-only win; retained as diagnostic ONLY, rejected in strict mode!)
//        - 'invalid_candidate'   (non-finite / failed full-data eval / malformed)
//        - 'unavailable_status'  (missing status or uninstrumented direct call; rejected in strict mode!)
//   3. Rejects missing, non-boolean, malformed, failed, or contradictory status fields in strict
//      mode, and preserves failures across `canonicalizeFusedResult`.
//   4. Requires secondary `v.world` whenever `firstGot.v?.world` or `fusedGot.v` exists
//      (closing `no_secondary_world` probe where `delete g.v.world` previously skipped validation).
//   5. Binds Clip 2 to its original raw tracked sample indices, native FPS, and timebase
//      independently of the converted `list`, verifying `list[k].i == raw_indices[k] * f0.fps / f1.fps`.
//      Keeps legitimate 60/30 fps fusion working while rejecting post-fit FPS tampering (60 -> 120)!
import { begin, build, changeCourse, EACH, HEAD, times } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnSecondInstrumented } from './export_production/instrumented_learn_second.mjs'

const EXTRA = 2

export const OPTIMIZER_STATUSES = Object.freeze([
  'accepted_final_fit',
  'earlier_fit',
  'invalid_candidate',
  'unavailable_status',
  'failed',
])

export const DUAL_CLIP_GATE_POLICY = Object.freeze({
  version: '3.2.0',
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
  allowEarlierFit: false,
  allowUnavailableStatus: false,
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

function validateClip2SourceProvenance(f0, f1, src, cfg) {
  if (!src || typeof src !== 'object') return 'clip2_source_missing'
  const posFin = v => Number.isFinite(v) && v > 0
  if (!posFin(src.source_fps) || !posFin(src.source_timebase_s)) return 'clip2_source_invalid_timebase'
  if (Math.abs(src.source_timebase_s - 1 / src.source_fps) > 1e-9) return 'clip2_source_timebase_fps_mismatch'
  const relDiff = (a, b) => Math.abs(a - b) / Math.max(1e-9, Math.abs(b))
  if (relDiff(f1.fps, src.source_fps) > cfg.calibRelTol) return 'clip2_source_fps_mismatch'
  if (!Number.isInteger(src.raw_frame_count) || src.raw_frame_count < f1.list.length) return 'clip2_source_invalid_frame_count'
  if (!Array.isArray(src.raw_indices) || src.raw_indices.length !== f1.list.length) return 'clip2_source_indices_length_mismatch'
  if (!Array.isArray(src.raw_xy) || src.raw_xy.length !== f1.list.length) return 'clip2_source_xy_length_mismatch'

  let prevIdx = -1
  for (let k = 0; k < f1.list.length; k++) {
    const rawIdx = src.raw_indices[k]
    const xy = src.raw_xy[k]
    if (!Number.isInteger(rawIdx) || rawIdx < 0 || rawIdx >= src.raw_frame_count) return 'clip2_source_invalid_raw_index'
    if (k > 0 && !(rawIdx > prevIdx)) return 'clip2_source_out_of_order_raw_index'
    prevIdx = rawIdx
    if (!Array.isArray(xy) || xy.length !== 2 || !Number.isFinite(xy[0]) || !Number.isFinite(xy[1])) return 'clip2_source_invalid_raw_xy'

    const obs = f1.list[k]
    const expectedConvertedI = rawIdx * f0.fps / f1.fps
    if (Math.abs(obs.i - expectedConvertedI) > cfg.timestampTol) return 'clip2_source_fps_conversion_mismatch'
    if (Math.abs(obs.x - xy[0]) > cfg.provenanceTolPx || Math.abs(obs.y - xy[1]) > cfg.provenanceTolPx) {
      return 'clip2_source_coord_mismatch'
    }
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
    if (!Array.isArray(act.pos) || act.pos.length !== exp.pos.length || act.pos.length !== 3) {
      return `${label}_bad_pos_dim`
    }
    if (!vecEqual(act.pos, exp.pos, 3, tol)) {
      return `${label}_displaced_pos`
    }
    for (const vecKey of ['size', 'rot', 'vel', 'v']) {
      if (exp[vecKey] !== undefined) {
        if (!vecEqual(act[vecKey], exp[vecKey], exp[vecKey].length, tol)) {
          return `${label}_mismatched_${vecKey}`
        }
      }
    }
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

// Preserves failures and existing solver status across canonicalization; NEVER upgrades a failed
// or missing status to `accepted_final_fit` / `solver_completed: true`.
export function canonicalizeFusedResult(fusedGot, meta = {}) {
  if (!fusedGot?.course) return fusedGot
  const canonicalWorld = changeCourse({ course: fusedGot.course }).world
  const out = {
    ...fusedGot,
    world: canonicalWorld,
    v: fusedGot.v ? { ...fusedGot.v, world: canonicalWorld } : fusedGot.v,
  }
  // Only allow meta to attach status if fusedGot did NOT already record a failure/non-accepted status,
  // and NEVER allow meta to overwrite a failure or invent `accepted_final_fit` without real solver_status.
  const existingBad =
    fusedGot.solver_completed === false ||
    fusedGot.final_stage_ok === false ||
    (fusedGot.solver_final_stage_status !== undefined && fusedGot.solver_final_stage_status !== 'accepted_final_fit')
  if (!existingBad) {
    if (meta.solver_completed === false) out.solver_completed = false
    if (meta.final_stage_ok === false) out.final_stage_ok = false
    if (typeof meta.solver_final_stage_status === 'string' && meta.solver_final_stage_status !== 'accepted_final_fit') {
      out.solver_final_stage_status = meta.solver_final_stage_status
    }
    if (meta.solver_status && typeof meta.solver_status === 'object' && !out.solver_status) {
      out.solver_status = meta.solver_status
    }
  }
  return out
}

function classifySolverStatus(fusedGot, cfg) {
  const sc = fusedGot.solver_completed
  const st = fusedGot.solver_final_stage_status
  const fsOk = fusedGot.final_stage_ok
  const ss = fusedGot.solver_status

  // 1. Missing status altogether
  if (sc === undefined && st === undefined && ss === undefined) {
    return {
      ok: Boolean(cfg.allowUnavailableStatus),
      reason: cfg.allowUnavailableStatus ? null : 'solver_status_missing_or_unavailable',
      optimizer_status: 'unavailable_status',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }

  // 2. Malformed non-boolean or non-string status fields
  if (typeof sc !== 'boolean') {
    return {
      ok: false,
      reason: 'solver_status_malformed_nonboolean',
      optimizer_status: 'invalid_candidate',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }
  if (typeof st !== 'string' || !OPTIMIZER_STATUSES.includes(st)) {
    return {
      ok: false,
      reason: 'solver_status_malformed_enum',
      optimizer_status: 'invalid_candidate',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }
  if (fsOk !== undefined && typeof fsOk !== 'boolean') {
    return {
      ok: false,
      reason: 'solver_status_malformed_final_stage_ok',
      optimizer_status: 'invalid_candidate',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }

  // 3. Explicit failures / earlier_fit / unavailable_status / invalid_candidate
  if (st === 'failed') {
    return {
      ok: false,
      reason: 'solver_final_stage_failed',
      optimizer_status: 'failed',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: Boolean(ss?.full_data_eval_ok ?? false),
      prefix_only_win: Boolean(ss?.prefix_only_win ?? false),
      winning_share: Number.isFinite(ss?.winning_share) ? ss.winning_share : null,
    }
  }
  if (st === 'invalid_candidate') {
    return {
      ok: false,
      reason: 'solver_invalid_candidate',
      optimizer_status: 'invalid_candidate',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: Boolean(ss?.full_data_eval_ok ?? false),
      prefix_only_win: Boolean(ss?.prefix_only_win ?? false),
      winning_share: Number.isFinite(ss?.winning_share) ? ss.winning_share : null,
    }
  }
  if (st === 'unavailable_status') {
    return {
      ok: Boolean(cfg.allowUnavailableStatus),
      reason: cfg.allowUnavailableStatus ? null : 'solver_status_unavailable',
      optimizer_status: 'unavailable_status',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }
  if (st === 'earlier_fit') {
    return {
      ok: Boolean(cfg.allowEarlierFit),
      reason: cfg.allowEarlierFit ? null : 'solver_prefix_only_earlier_fit',
      optimizer_status: 'earlier_fit',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: Boolean(ss?.full_data_eval_ok ?? false),
      prefix_only_win: true,
      winning_share: Number.isFinite(ss?.winning_share) ? ss.winning_share : null,
    }
  }

  // 4. Claimed 'accepted_final_fit': require full internal consistency across all status fields!
  if (sc !== true || fsOk === false) {
    return {
      ok: false,
      reason: 'solver_status_contradictory',
      optimizer_status: 'invalid_candidate',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }
  if (!ss || typeof ss !== 'object') {
    return {
      ok: false,
      reason: 'solver_status_missing_details',
      optimizer_status: 'unavailable_status',
      solver_completed: false,
      final_stage_succeeded: false,
      full_data_eval_ok: false,
      prefix_only_win: false,
      winning_share: null,
    }
  }
  if (
    ss.status !== 'accepted_final_fit' ||
    ss.solver_completed !== true ||
    ss.final_stage_ok !== true ||
    ss.final_stage_attempted !== true ||
    ss.final_stage_succeeded !== true ||
    ss.full_data_eval_ok !== true ||
    ss.prefix_only_win !== false ||
    ss.winning_share !== 1
  ) {
    return {
      ok: false,
      reason: 'solver_status_contradictory',
      optimizer_status: 'invalid_candidate',
      solver_completed: false,
      final_stage_succeeded: Boolean(ss.final_stage_succeeded),
      full_data_eval_ok: Boolean(ss.full_data_eval_ok),
      prefix_only_win: Boolean(ss.prefix_only_win),
      winning_share: Number.isFinite(ss.winning_share) ? ss.winning_share : null,
    }
  }
  return {
    ok: true,
    reason: null,
    optimizer_status: 'accepted_final_fit',
    solver_completed: true,
    final_stage_succeeded: true,
    full_data_eval_ok: true,
    prefix_only_win: false,
    winning_share: 1,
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
    solver_final_stage_status: extra.solver_final_stage_status ?? extra.optimizer_status ?? 'failed',
    optimizer_status: extra.optimizer_status ?? extra.solver_final_stage_status ?? 'failed',
    final_stage_succeeded: Boolean(extra.final_stage_succeeded ?? false),
    full_data_eval_ok: Boolean(extra.full_data_eval_ok ?? false),
    prefix_only_win: Boolean(extra.prefix_only_win ?? false),
    winning_share: extra.winning_share ?? null,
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

  // Explicit strict optimizer status validation (independent of replay agreement!)
  const sInfo = classifySolverStatus(fusedGot, cfg)
  const sMeta = {
    solver_completed: sInfo.solver_completed,
    solver_final_stage_status: sInfo.optimizer_status,
    optimizer_status: sInfo.optimizer_status,
    final_stage_succeeded: sInfo.final_stage_succeeded,
    full_data_eval_ok: sInfo.full_data_eval_ok,
    prefix_only_win: sInfo.prefix_only_win,
    winning_share: sInfo.winning_share,
  }
  if (!sInfo.ok) {
    return failStruct(sInfo.reason, sMeta)
  }
  if (!Number.isFinite(fusedGot.off) || fusedGot.off < 0) {
    return failStruct('solver_incomplete_or_nonfinite_off', {
      ...sMeta,
      solver_completed: false,
      solver_final_stage_status: 'invalid_candidate',
      optimizer_status: 'invalid_candidate',
    })
  }

  // Strictly enforce exact 2-film contract
  if (!Array.isArray(films) || films.length !== 2) {
    return failStruct(Array.isArray(films) && films.length > 2 ? 'extra_unsupported_clips' : 'missing_second_film', sMeta)
  }

  const expectedZLen = HEAD + EACH * model.S.length + EXTRA
  if (z.length !== expectedZLen) {
    return failStruct('parameter_length_mismatch', {
      ...sMeta,
      expected_z_len: expectedZLen,
      actual_z_len: z.length,
    })
  }

  // Positive finite frame rates, rate, px, r — AND bind Clip 1 calibration/clock to firstGot!
  const f0 = films[0]
  const f1 = films[1]
  const baseF0 = baseCourse.films[0]
  const posFin = v => Number.isFinite(v) && v > 0
  if (!posFin(baseF0?.fps) || !posFin(baseCourse.rate) || !posFin(baseCourse.px) || !posFin(baseCourse.r)) {
    return failStruct('invalid_first_calibration', sMeta)
  }
  if (!posFin(f0?.fps)) return failStruct('invalid_clip1_fps', sMeta)
  if (!posFin(f1?.fps)) return failStruct('invalid_clip2_fps', sMeta)
  if (!posFin(course.rate)) return failStruct('invalid_course_rate', sMeta)
  if (!posFin(course.px)) return failStruct('invalid_course_px', sMeta)
  if (!posFin(course.r)) return failStruct('invalid_course_r', sMeta)

  const relDiff = (a, b) => Math.abs(a - b) / Math.max(1e-9, Math.abs(b))
  if (relDiff(f0.fps, baseF0.fps) > cfg.calibRelTol) return failStruct('clip1_fps_calibration_mismatch', sMeta)
  if (relDiff(course.rate, baseCourse.rate) > cfg.calibRelTol) return failStruct('course_rate_calibration_mismatch', sMeta)
  if (relDiff(course.px, baseCourse.px) > cfg.calibRelTol) return failStruct('course_px_calibration_mismatch', sMeta)
  if (relDiff(course.r, baseCourse.r) > cfg.calibRelTol) return failStruct('course_radius_calibration_mismatch', sMeta)

  const baseList0 = baseF0.list
  const errBase0 = validateTrackList(baseList0, cfg.minFrames, 'base_clip1')
  if (errBase0) return failStruct(errBase0, sMeta)
  const err0 = validateTrackList(f0?.list, cfg.minFrames, 'clip1')
  if (err0) return failStruct(err0, sMeta)
  const err1 = validateTrackList(f1?.list, cfg.minFrames, 'clip2')
  if (err1) return failStruct(err1, sMeta)

  // Clip-1 provenance match against firstGot
  if (f0.list.length !== baseList0.length) return failStruct('clip1_provenance_length_mismatch', sMeta)
  for (let k = 0; k < baseList0.length; k++) {
    const a = baseList0[k]
    const b = f0.list[k]
    if (
      Math.abs(a.i - b.i) > cfg.timestampTol ||
      Math.abs(a.x - b.x) > cfg.provenanceTolPx ||
      Math.abs(a.y - b.y) > cfg.provenanceTolPx
    ) {
      return failStruct('clip1_provenance_mismatch', { ...sMeta, mismatch_idx: k })
    }
  }

  // Retained timestamp consistency
  const errT0 = validateConsistentTimes(f0.list, model.t, cfg.timestampTol, 'clip1')
  if (errT0) return failStruct(errT0, sMeta)
  const errT1 = validateConsistentTimes(f1.list, f1.t, cfg.timestampTol, 'clip2')
  if (errT1) return failStruct(errT1, sMeta)

  // Independent Clip-2 raw source provenance binding (checks raw_indices, timebase, native FPS & conversion!)
  const clip2Src = overrides.clip2Source ?? fusedGot.clip2_source ?? f1.source
  const errSrc = validateClip2SourceProvenance(f0, f1, clip2Src, cfg)
  if (errSrc) return failStruct(errSrc, sMeta)

  // Build fused physics world & canonical expected scene world
  let w
  let expectedWorld
  try {
    w = build(model, z, 0)
    expectedWorld = changeCourse({ course }).world
  } catch (e) {
    return failStruct('world_build_failed', { ...sMeta, detail: String(e.message ?? e) })
  }

  // Validate ACTUAL returned world & secondary v.world coordinates, vector dimensions & parameters!
  // If firstGot had `v.world` OR fusedGot has `v`, then `fusedGot.v.world` MUST be present and match.
  const wErr = validateCanonicalWorldMatches(fusedGot.world, expectedWorld, model.S.length, cfg.worldCoordTol, 'returned_world')
  if (wErr) return failStruct(wErr, sMeta)
  if (firstGot.v?.world !== undefined || fusedGot.v !== undefined) {
    const vwErr = validateCanonicalWorldMatches(fusedGot.v?.world, expectedWorld, model.S.length, cfg.worldCoordTol, 'returned_v_world')
    if (vwErr) return failStruct(vwErr, sMeta)
  }

  // Validate Clip-2 surface index & start params structurally before replay
  const k1 = HEAD + EACH * model.S.length
  const surf1 = w.surfaces[f1.on]
  if (!surf1) return failStruct('clip2_surface_missing', sMeta)
  const sStart1 = z[k1] - surf1.from
  const tau1 = z[k1 + 1]
  if (!Number.isFinite(sStart1) || !Number.isFinite(tau1)) {
    return failStruct('clip2_nonfinite_start', sMeta)
  }

  // Replay baseline Clip-1 fit on identical points/denominator
  let baseRmsPx
  try {
    const baseModel = baseCourse.model
    const baseZ = baseCourse.z
    const wBase = build(baseModel, baseZ, 0)
    const tBase = times(baseModel, baseZ)
    if (!Array.isArray(tBase) || tBase.length !== baseList0.length || !tBase.every(Number.isFinite)) {
      return failStruct('base_clip1_time_mismatch', sMeta)
    }
    const pBase = run(wBase, begin(baseModel, baseZ, wBase), tBase).at
    const rBase = replayRmsAndMax(pBase, baseList0, 'base_clip1')
    if (rBase.error) return failStruct(rBase.error, sMeta)
    baseRmsPx = rBase.rms
  } catch (e) {
    return failStruct('base_clip1_replay_failed', { ...sMeta, detail: String(e.message ?? e) })
  }

  // Independent replay of fused Clip 1 and Clip 2
  const t0 = times(model, z)
  if (!Array.isArray(t0) || t0.length !== f0.list.length || !t0.every(Number.isFinite)) {
    return failStruct('clip1_time_mismatch', sMeta)
  }
  const p0 = run(w, begin(model, z, w), t0).at
  const r0 = replayRmsAndMax(p0, f0.list, 'clip1')
  if (r0.error) return failStruct(r0.error, sMeta)

  const t1 = f1.t.map(t => Math.max(0, t - tau1))
  if (t1.length !== f1.list.length || !t1.every(Number.isFinite)) {
    return failStruct('clip2_time_mismatch', sMeta)
  }
  const p1 = run(w, { on: f1.on, s: Math.max(0, Math.min(surf1.long, sStart1)), v: 0 }, t1).at
  const r1 = replayRmsAndMax(p1, f1.list, 'clip2')
  if (r1.error) return failStruct(r1.error, sMeta)

  // 2. Statistical acceptance checks (kept strictly separate from structural validation above!)
  const cap1 = Math.min(
    cfg.maxClip1AbsRmsPx,
    Math.max(cfg.minClip1FloorPx, cfg.maxClip1RegressionRatio * baseRmsPx),
  )
  const stats = {
    ...sMeta,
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
    let rawFused
    if (options.useShippingUninstrumented) {
      // Shipping solver cannot report final-stage completion: mark unavailable honestly, NEVER stamp true!
      rawFused = learnSecond(firstGot, points2, fps2, options)
      rawFused = canonicalizeFusedResult(rawFused, {
        solver_completed: false,
        final_stage_ok: false,
        solver_final_stage_status: 'unavailable_status',
      })
    } else {
      rawFused = learnSecondInstrumented(firstGot, points2, fps2, options)
    }
    const canonical = canonicalizeFusedResult(rawFused)
    const gate = verifyDualClipFusion(firstGot, canonical, options.gate ?? {})

    // Keep earlier prefix-only fit as a diagnostic ONLY; return first-film prediction in strict mode!
    let diagnosticEarlierFit = null
    if (!gate.accepted && canonical.solver_final_stage_status === 'earlier_fit') {
      const diagGate = verifyDualClipFusion(firstGot, canonical, { ...(options.gate ?? {}), allowEarlierFit: true })
      diagnosticEarlierFit = {
        winning_share: canonical.solver_status?.winning_share ?? null,
        share1_attempts: canonical.solver_status?.share1_attempts ?? null,
        share1_nulls: canonical.solver_status?.share1_nulls ?? null,
        full_data_eval_ok: canonical.solver_status?.full_data_eval_ok ?? false,
        replay_ok: diagGate.replay_passed,
        statistical_ok: diagGate.statistical_ok,
        clip1_rms_px: diagGate.clip1_rms_px ?? null,
        clip2_rms_px: diagGate.clip2_rms_px ?? null,
        off_px: canonical.solver_status?.off_px ?? null,
      }
    }

    if (!gate.accepted) {
      return {
        ok: false,
        got: firstGot,
        gate: diagnosticEarlierFit ? { ...gate, diagnostic_earlier_fit: diagnosticEarlierFit } : gate,
        diagnostic_earlier_fit: diagnosticEarlierFit,
      }
    }
    return { ok: true, got: canonical, gate, diagnostic_earlier_fit: null }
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
        optimizer_status: 'failed',
        final_stage_succeeded: false,
        full_data_eval_ok: false,
        prefix_only_win: false,
        winning_share: null,
        replay_passed: false,
        policy_version: DUAL_CLIP_GATE_POLICY.version,
      },
      diagnostic_earlier_fit: null,
    }
  }
}
