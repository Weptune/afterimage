// Pass 7 (Priority 2): Single Canonical, Browser-Loadable Epistemic Uncertainty Selector & Advisor.
// ZERO node:* imports and ZERO process references — directly importable in browser apps and Node ESM!
//
// Canonical contract:
//   - Uses ONE exact spread calculation (`computeCanonicalCounterfactualSpread`) matching the
//     calibration pipeline (`guess: k` added-surface sampling + start-point projection onto each
//     alternative `course.ways[k]` surface + in-frame 90th-percentile Euclidean spread in meters).
//   - Shares the SINGLE frozen `DUAL_CLIP_GATE_POLICY` from `safe_second_fit.mjs`.
//   - Separates causal single-request release advice (`mode: 'causal_single'`, zero lookahead)
//     from explicitly disclosed batch-lookahead (`mode: 'batch_lookahead'`) and the main
//     fixed-halfway comparator (`mode: 'fixed50'`).
//   - Uses calibrated, honest uncertainty copy (never claims "all surfaces were observed").
import { changeCourse } from '../../../src/film-course.js'
import { tellsMost } from '../../../src/course-more.js'
import { run } from '../../../src/course-run.js'
import {
  canonicalizeFusedResult,
  DUAL_CLIP_GATE_POLICY,
  OPTIMIZER_STATUSES,
  safeLearnSecond,
  verifyDualClipFusion,
} from '../safe_second_fit.mjs'
import { learnSecondInstrumented } from './instrumented_learn_second.mjs'

export {
  canonicalizeFusedResult,
  DUAL_CLIP_GATE_POLICY,
  learnSecondInstrumented,
  OPTIMIZER_STATUSES,
  safeLearnSecond,
  verifyDualClipFusion,
}

export const EPISTEMIC_POLICY_SPEC = Object.freeze({
  version: '3.0.0',
  policy_id: 'two_part_epistemic_uncertainty_v3',
  spread_threshold_m: 0.045, // Strictly calibrated on `cal` (65000..65059); held fixed for drift audit
  horizon_s: 4.0,
  hz: 60,
  frame_margin_px: 4,
  spread_quantile: 0.9,
  spread_cap_m: 2.0,
  candidate_release_fracs_safe: [0.30, 0.45, 0.50, 0.58, 0.72],
  default_release_frac: 0.50,
  dual_clip_gate: DUAL_CLIP_GATE_POLICY,
})

const T_STEPS = Math.round(EPISTEMIC_POLICY_SPEC.horizon_s * EPISTEMIC_POLICY_SPEC.hz) + 1
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / EPISTEMIC_POLICY_SPEC.hz)

export function decideFromObservableMetrics(queryOk, nomHitUntouched, maxSpreadM, thresholdM = EPISTEMIC_POLICY_SPEC.spread_threshold_m) {
  if (!queryOk) return false
  return Boolean(nomHitUntouched) || (Number.isFinite(maxSpreadM) && maxSpreadM > thresholdM)
}

export function computeCanonicalCounterfactualSpread(got, changes, {
  W = 640,
  H = 400,
  thresholdM = EPISTEMIC_POLICY_SPEC.spread_threshold_m,
} = {}) {
  const { course } = got
  const now = changeCourse(got, changes)
  const w = now.course.world
  const b = now.course.begin
  const rate = course.rate
  const px = course.px
  const T_frames = T_GRID.map(t => t * rate)

  const ran = run(w, b, T_frames)
  const uv = ran.at.map(([x, y]) => [x + 0.5, y + 0.5])

  // Canonical untouched-surface hit check
  const nFit = course.model.S.length
  const untouchedSurfaces = [...new Set(
    ran.events
      .filter(e => e.kind === 'hit' && (e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0)))
      .map(e => e.on)
  )]
  const nomHitUntouched = untouchedSurfaces.length > 0

  // Canonical ensemble spread: varies added-surface properties via `guess: k` AND projects
  // initial release point `fromPt` onto each alternative fit's start surface!
  const fromPt = b.on !== undefined
    ? [w.surfaces[b.on].a[0] + w.surfaces[b.on].t[0] * b.s, w.surfaces[b.on].a[1] + w.surfaces[b.on].t[1] * b.s]
    : null
  const altPaths = []
  const ways = course.ways ?? []
  for (let k = 0; k < ways.length; k++) {
    try {
      const cAlt = changeCourse({ course: { ...course, z: ways[k] } }, { ...changes, guess: k }).course
      if (fromPt && cAlt.begin.on !== undefined) {
        const q = cAlt.world.surfaces[cAlt.begin.on]
        const sProj = (fromPt[0] - q.a[0]) * q.t[0] + (fromPt[1] - q.a[1]) * q.t[1]
        cAlt.begin = { ...cAlt.begin, s: Math.max(0, Math.min(q.long, sProj)) }
      }
      const pAlt = run(cAlt.world, cAlt.begin, T_frames).at
      if (pAlt.length === T_STEPS) altPaths.push(pAlt)
    } catch {}
  }

  const margin = EPISTEMIC_POLICY_SPEC.frame_margin_px
  const qShare = EPISTEMIC_POLICY_SPEC.spread_quantile
  const capM = EPISTEMIC_POLICY_SPEC.spread_cap_m
  const spreadSeriesM = new Array(T_STEPS).fill(0)
  let maxSpreadM = 0.0
  for (let i = 0; i < T_STEPS; i++) {
    const p = ran.at[i]
    const u = uv[i][0], v = uv[i][1]
    if (altPaths.length > 0) {
      const dists = new Array(altPaths.length)
      for (let m = 0; m < altPaths.length; m++) {
        const dx = (altPaths[m][i][0] - p[0]) / px
        const dy = -(altPaths[m][i][1] - p[1]) / px
        dists[m] = Math.hypot(dx, dy)
      }
      dists.sort((a, b) => a - b)
      const p90 = Math.min(capM, dists[Math.min(dists.length - 1, Math.floor(qShare * dists.length))])
      spreadSeriesM[i] = p90
      // In-frame mask matching calibration contact_feats[:, 9] < 0.5
      if (u >= margin && u <= W - margin && v <= H - margin && p90 > maxSpreadM) {
        maxSpreadM = p90
      }
    }
  }

  const askTwoPart = nomHitUntouched || maxSpreadM > thresholdM
  const triggerReason = nomHitUntouched && maxSpreadM > thresholdM
    ? 'both'
    : nomHitUntouched
      ? 'untouched_contact'
      : maxSpreadM > thresholdM
        ? 'high_forecast_spread'
        : 'within_tolerance'

  return {
    uv,
    events: ran.events,
    untouched_surfaces: untouchedSurfaces,
    nom_hit_untouched: nomHitUntouched,
    max_spread_m: maxSpreadM,
    spread_series_m: spreadSeriesM,
    n_alt: altPaths.length,
    ask_binary: nomHitUntouched,
    ask_two_part: askTwoPart,
    trigger_reason: triggerReason,
    world: w,
    begin: b,
  }
}

export function adviseEpistemicSecondClip(got, changes, {
  W = 640,
  H = 400,
  thresholdM = EPISTEMIC_POLICY_SPEC.spread_threshold_m,
  mode = 'fixed50', // 'fixed50' | 'causal_single' | 'batch_lookahead'
  batchAsks = null, // required only when mode === 'batch_lookahead'
} = {}) {
  const spread = computeCanonicalCounterfactualSpread(got, changes, { W, H, thresholdM })
  const mm = Math.round(spread.max_spread_m * 1000)
  if (!spread.ask_two_part) {
    return {
      ask_second_clip: false,
      trigger_reason: spread.trigger_reason,
      uncertain_surfaces: [],
      max_spread_m: spread.max_spread_m,
      recommended_frac: null,
      advisor_mode: mode,
      uses_future_lookahead: false,
      advice_text: `Plausible fits to the first clip stay within ~${mm} mm across this prediction; no extra clip requested.`,
      spread,
    }
  }

  const { course } = got
  const added = changes.added ?? []
  const baseCourse = changeCourse(got, { added }).course
  const baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0
  const ss = baseW.surfaces[startOn]
  const lowerAtB = ss.b[1] >= ss.a[1]
  const fracToS = frac => lowerAtB ? (1 - frac) * ss.long : frac * ss.long
  const fracs = EPISTEMIC_POLICY_SPEC.candidate_release_fracs_safe
  let bestFrac = EPISTEMIC_POLICY_SPEC.default_release_frac
  let usesLookahead = false

  if (mode === 'causal_single' || mode === 'batch_lookahead') {
    const startsS = fracs.map(f => Math.max(2, Math.min(ss.long - 2, fracToS(f))))
    let asksArg
    if (mode === 'batch_lookahead' && Array.isArray(batchAsks) && batchAsks.length > 0) {
      asksArg = batchAsks
      usesLookahead = true
    } else {
      asksArg = changes.at !== undefined
        ? [{ s: Math.max(0, Math.min(ss.long, changes.at)), changes: {} }]
        : [{ s: baseCourse.begin.s, changes: changes.moved ? { moved: changes.moved } : {} }]
    }
    try {
      const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: asksArg })
      let bestL = Infinity
      tm.list.forEach((it, idx) => {
        if (Number.isFinite(it.left) && it.left < bestL) {
          bestL = it.left
          bestFrac = fracs[idx]
        }
      })
    } catch {
      bestFrac = EPISTEMIC_POLICY_SPEC.default_release_frac
    }
  }

  const pct = Math.round(bestFrac * 100)
  let adviceText
  if (spread.untouched_surfaces.length > 0) {
    const names = spread.untouched_surfaces.map(k => baseW.surfaces[k]?.long > W ? 'the lower table/floor' : `plank ${k + 1}`)
    adviceText = `The prediction depends on how the ball bounces near ${names.join(' and ')}. Try a second release from ${pct}% up the first ramp.`
  } else {
    adviceText = `Plausible explanations of the first clip diverge by ~${mm} mm here. Try a second release from ${pct}% up the first ramp to narrow down the possibilities.`
  }

  return {
    ask_second_clip: true,
    trigger_reason: spread.trigger_reason,
    uncertain_surfaces: spread.untouched_surfaces,
    max_spread_m: spread.max_spread_m,
    recommended_frac: bestFrac,
    advisor_mode: mode,
    uses_future_lookahead: usesLookahead,
    advice_text: adviceText,
    spread,
  }
}
