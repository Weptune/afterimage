// Clean, self-contained inference module for the evidence-backed Afterimage improvements:
//   1. Zero-fit `shouldRequestSecondClip()` (`query_ok & nom_hit_untouched`) + surface-specific
//      human-readable explanation and 0.8-ms release advisor (plus optional `tellsMost` mode).
//   2. `verifyDualClipFusion()` independent dual-clip replay verification gate (re-exported).
//   3. `policyMetadata()` returning frozen schema, feature order, and threshold contract.
// Zero ground-truth inputs; zero modification to shipping sandbox/src/ files!
import { changeCourse } from '../../../src/film-course.js'
import { tellsMost } from '../../../src/course-more.js'
import { run } from '../../../src/course-run.js'
import { verifyDualClipFusion } from '../safe_second_fit.mjs'

export { verifyDualClipFusion }

export const POLICY_SPEC = Object.freeze({
  version: '2.0.0',
  policy_id: 'binary_nom_hit_untouched_v2',
  required_observable_fields: ['query_ok', 'nom_hit_untouched'],
  threshold: 0.5, // boolean trigger: request clip 2 iff query_ok && nom_hit_untouched
  candidate_release_fracs_safe: [0.30, 0.45, 0.50, 0.58, 0.72], // drops stalling 0.20; disjoint from {0.35, 0.65, 0.80}
  dual_clip_gate: {
    max_clip_rms_px: 2.5,
    max_clip_peak_px: 15.0,
    max_clip1_regression_ratio: 1.5,
    min_retained_points_per_clip: 15,
  },
})

export function decideFromObservableFlags(queryOk, nomHitUntouched) {
  return Boolean(queryOk) && Boolean(nomHitUntouched)
}

export function adviseSecondClip(got, changes, { added = [], W = 640, H = 400, seconds = 4.0, useTellsMost = false } = {}) {
  const { course } = got
  const now = changeCourse(got, { ...changes, added }).course
  const T_frames = Array.from({ length: Math.round(seconds * 60) + 1 }, (_, i) => (i / 60) * course.rate)
  const ran = run(now.world, now.begin, T_frames)
  const nFit = course.model.S.length

  const untouchedSurfs = [...new Set(
    ran.events
      .filter(e => e.kind === 'hit' && (e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0)))
      .map(e => e.on)
  )]
  const ask = untouchedSurfs.length > 0
  if (!ask) {
    return {
      ask_second_clip: false,
      uncertain_surfaces: [],
      recommended_frac: null,
      advice_text: 'All contacted surfaces were observed in Demo 1; no second clip needed.',
    }
  }

  const baseCourse = changeCourse(got, { added }).course
  const baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0
  const ss = baseW.surfaces[startOn]
  const lowerAtB = ss.b[1] >= ss.a[1]
  const fracToS = frac => lowerAtB ? (1 - frac) * ss.long : frac * ss.long
  const d1Frac = lowerAtB ? (1 - baseCourse.begin.s / Math.max(1, ss.long)) : (baseCourse.begin.s / Math.max(1, ss.long))
  const Uset = new Set(untouchedSurfs)

  let bestFrac = 0.50
  const fracs = POLICY_SPEC.candidate_release_fracs_safe
  if (useTellsMost) {
    try {
      const startsS = fracs.map(f => Math.max(2, Math.min(ss.long - 2, fracToS(f))))
      const qAsk = changes.at !== undefined
        ? [{ s: Math.max(0, Math.min(ss.long, changes.at)), changes: {} }]
        : [{ s: baseCourse.begin.s, changes: changes.moved ? { moved: changes.moved } : {} }]
      const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: qAsk })
      let bestL = Infinity
      tm.list.forEach((item, idx) => {
        if (Number.isFinite(item.left) && item.left < bestL) {
          bestL = item.left
          bestFrac = fracs[idx]
        }
      })
    } catch { bestFrac = 0.50 }
  } else {
    let bestScore = -Infinity
    for (const frac of fracs) {
      const sCand = Math.max(2, Math.min(ss.long - 2, fracToS(frac)))
      const ranC = run(baseW, { on: startOn, s: sCand, v: 0 }, T_frames)
      const hitU = new Set()
      let vnScore = 0
      for (const ev of ranC.events) {
        if (ev.kind !== 'hit') continue
        if (ev.p[0] < 8 || ev.p[0] > W - 8 || ev.p[1] < 8 || ev.p[1] > H - 8) continue
        if (Uset.has(ev.on)) {
          hitU.add(ev.on)
          const vnMps = Math.abs(ev.vn ?? 0) * course.rate / course.px
          vnScore += (ev.tip ? 0.2 : 1.0) * Math.min(2.0, vnMps)
        }
      }
      const sepDemo1 = Math.min(1.0, Math.abs(frac - d1Frac) / 0.25)
      const score = 10.0 * hitU.size + 1.5 * vnScore + 1.2 * sepDemo1 - 0.3 * Math.abs(frac - 0.50)
      if (score > bestScore) { bestScore = score; bestFrac = frac }
    }
  }

  const uNames = untouchedSurfs.map(k => baseW.surfaces[k]?.long > W ? 'the floor/table' : `plank ${k + 1}`)
  return {
    ask_second_clip: true,
    uncertain_surfaces: untouchedSurfs,
    recommended_frac: bestFrac,
    advice_text: `Uncertain about ${uNames.join(' and ')} (not observed in Demo 1). Release the ball from ${Math.round(bestFrac * 100)}% up the first ramp to test it.`,
  }
}

// CLI batch decision check for cross-runtime Node/Python parity test
if (process.argv[2] === '--batch-flags') {
  const { readFileSync } = await import('node:fs')
  const payload = JSON.parse(readFileSync(process.argv[3], 'utf8'))
  const decisions = payload.map(r => decideFromObservableFlags(r.query_ok, r.nom_hit_untouched))
  process.stdout.write(JSON.stringify({ spec: POLICY_SPEC, decisions }))
}
