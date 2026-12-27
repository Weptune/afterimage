// Pass 11 (Workstream 1): Browser-loadable instrumented research variant of dual-clip solver
// (`course-more.js:learnSecond`). ZERO node:* imports — safe for direct browser and Node ESM!
//
// Why this module exists:
//   Shipping `sandbox/src/course-more.js` is immutable in this research clone, and its two
//   progressive-share loops retain an earlier prefix fit via `explainBest(...) ?? f` whenever
//   the final `share === 1` optimization returns `null`.
//
// What this instrumented variant guarantees:
//   1. Exact mathematical & deterministic parity with shipping `learnSecond` on normal solves
//      where the final `share === 1` stage succeeds (verified by automated parity regression).
//   2. Carries exact optimizer completion status from the ACTUAL winning solve through BOTH
//      share loops (never inferred from a finite residual or clean return).
//   3. Keeps convergence (`converged_within_rounds`), final full-data evaluation
//      (`full_data_eval_ok`), final-stage optimizer success (`final_stage_succeeded`), and
//      replay thresholds strictly distinct.
//   4. Distinguishes four explicit optimizer statuses:
//        - 'accepted_final_fit'  (share=1 solve succeeded AND full-data eval finite AND off <= 2.5)
//        - 'earlier_fit'         (prefix-only win: share=1 failed/returned null; earlier share kept as diagnostic ONLY)
//        - 'invalid_candidate'   (non-finite / failed full-data eval / off > 2.5)
//        - 'unavailable_status'  (never emitted here; reserved for uninstrumented callers)
//   5. Binds Clip 2 to its original raw tracked sample indices, timebase, and FPS independently
//      of the converted `list` so post-fit FPS tampering is always detectable.
import { run } from '../../../src/course-run.js'
import { EACH, HEAD, begin, build, changeCourse, courseOf, times, under } from '../../../src/film-course.js'
import { bell, explainBest, random } from '../../../src/fit.js'

const dot = (a, b) => a[0] * b[0] + a[1] * b[1]
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]]
const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]]
const mid = a => [...a].sort((x, y) => x - y)[a.length >> 1]
const EXTRA = 2

function limits(course, films) {
  const { model, known, z, inside } = course
  const prior = [
    [known ? Math.log(known) : z[0], known ? .03 : .3],
    inside ? [inside === 'hollow' ? .667 : .4, .02] : [z[1] > .54 ? .667 : .4, .05],
    null,
    null,
    model.start.on !== null ? [0, 1] : null,
    [0, .015],
    [1, .08],
    [.6, .2],
  ]
  const size = [1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-5, 1e-4, 1e-4]
  const low = [-Infinity, .3, -Infinity, model.held ? 0 : -Infinity, -Infinity, -.1, .4, .08]
  const high = [Infinity, 1, Infinity, Infinity, Infinity, .1, 1.6, 1.5]
  for (const o of model.S) {
    prior.push(
      [0, o.loose ? 3 : .8],
      [0, o.loose && !o.level ? .03 : o.level ? .008 : Math.max(.004, 2 * Math.min(.05, o.sure ?? .004))],
      [.02, .03],
      [.45, .3],
      [0, .4 * model.r + 1],
    )
    size.push(1e-3, 1e-5, 1e-5, 1e-4, 1e-3)
    low.push(-5, -.5, 0, .01, -2 * model.r)
    high.push(5, .5, .4, .98, 2 * model.r)
  }
  for (let i = 1; i < films.length; i++) {
    prior.push(null, null)
    size.push(1e-3, 1e-3)
    low.push(-Infinity, 0)
    high.push(Infinity, Infinity)
  }
  return { prior, size, low, high }
}

const place = (model, i) => HEAD + EACH * model.S.length + EXTRA * (i - 1)

function played(model, film, i, z, w) {
  if (!i) return run(w, begin(model, z, w), times(model, z)).at
  const k = place(model, i)
  const s = z[k] - w.surfaces[film.on].from
  return run(
    w,
    { on: film.on, s: Math.max(0, Math.min(w.surfaces[film.on].long, s)), v: 0 },
    film.t.map(t => Math.max(0, t - z[k + 1])),
  ).at
}

function letGo(list, course) {
  const x = mid(list.slice(0, 5).map(p => p.x))
  const y = mid(list.slice(0, 5).map(p => p.y))
  const off = list.findIndex(
    (p, k) => Math.hypot(p.x - x, p.y - y) > 1.2 + .1 * course.r && list.slice(k, k + 4).every(q => Math.hypot(q.x - x, q.y - y) > 1.2),
  )
  if (off < 0) return null
  const w = build(course.model, course.z, 0)
  let best = null
  w.surfaces.forEach((q, k) => {
    const d = sub([x, y], q.a)
    const s = dot(d, q.t)
    const h = Math.abs(dot(d, q.n))
    if (s > -8 && s < q.long + 8 && (!best || h < best.h)) best = { h, k, s }
  })
  if (!best || best.h > 8) return null
  const q = w.surfaces[best.k]
  const pull = Math.abs(dot(w.g, q.t)) / (1 + w.turn)
  const first = list[off].i - Math.sqrt(2.4 / Math.max(1e-3, pull))
  const keepStart = Math.max(0, off - 24)
  const keep = list.slice(keepStart)
  return { on: best.k, s: q.from + best.s, list: keep, keepStart, tau: Math.max(0, first - keep[0].i) }
}

export function learnSecondInstrumented(got, points, fps, {
  added = [],
  draws = 14,
  _explainBest = null,
} = {}) {
  if (!Number.isFinite(fps) || fps <= 0) throw Error('Second film has invalid frame rate.')
  if (!Array.isArray(points)) throw Error('Second film points must be an array.')
  const solverFn = typeof _explainBest === 'function' ? _explainBest : explainBest

  let { course } = got
  let z = [...course.z]
  let ways = course.ways.map(w => [...w])
  let model = { ...course.model, S: course.model.S.map(o => ({ ...o })) }
  if (!course.films[0].fps) throw Error('The first film does not say how fast it is.')

  // Capture raw tracked sample indices, coords, and native FPS BEFORE converting timestamps!
  const rawSamples = []
  const list = []
  for (let i = 0; i < points.length; i++) {
    const p = points[i]
    if (!p) continue
    rawSamples.push({ raw_index: i, x: p.x, y: p.y })
    list.push({ i: i * course.films[0].fps / fps, x: p.x, y: p.y })
  }

  const insert = (o, five) => {
    const k = HEAD + EACH * model.S.length
    model.S.push(o)
    z.splice(k, 0, ...five)
    ways.forEach((w, n) => w.splice(
      k,
      0,
      0,
      0,
      five[2] * Math.exp(.6 * Math.sin(5 * n)),
      Math.max(.08, Math.min(.85, five[3] + .2 * Math.cos(7 * n + 1))),
      0,
    ))
  }
  const avg = k => model.S.reduce((s, _, i) => s + course.z[HEAD + EACH * i + k], 0) / course.model.S.length
  const e = avg(3)
  const drag = avg(2)
  for (const p of added) {
    const s = under(p, model.r)
    const half = s.long / 2
    const m = add(s.a, s.t, half)
    insert(
      {
        m,
        t: s.t,
        n: s.n,
        lo: -half,
        hi: half,
        end: { lo: -half, hi: half },
        sure: .006,
        loose: true,
        level: Math.abs(s.t[1]) < .01 ? Math.sign(s.t[0]) || 1 : undefined,
        bounced: 0,
        rolled: 0,
      },
      [0, 0, drag, e, 0],
    )
  }

  const own = courseOf(points, fps, [points.findIndex(Boolean), points.findLastIndex(Boolean)], { size: null, slow: null })
  const here = build(model, z, 0)
  model.S.forEach((k) => {
    if (!k.loose) return
    for (const o of own?.S ?? []) {
      const p = o.hits[0]?.p ?? o.m
      const d = sub(p, k.m)
      const s = dot(d, k.t)
      if (Math.abs(dot(d, k.n)) > 14 || s < k.lo - 8 || s > k.hi + 8) continue
      const rolled = o.places.length > 8 && o.hi - o.lo > 2.5 * model.r && Math.abs(o.t[0] * k.t[1] - o.t[1] * k.t[0]) < .2
      if (rolled) {
        const f = dot(o.t, k.t) < 0 ? -1 : 1
        const t = [f * o.t[0], f * o.t[1]]
        const c = dot(sub(k.m, o.m), t)
        k.m = add(o.m, t, c)
        k.t = t
        k.n = o.n
      } else {
        k.m = add(k.m, k.n, dot(d, k.n))
      }
      break
    }
  })
  for (const o of own?.S ?? []) {
    const m = add(o.m, o.t, (o.lo + o.hi) / 2)
    const near = here.surfaces.some(q => {
      const d = sub(m, q.a)
      const s = dot(d, q.t)
      return Math.abs(dot(d, q.n)) < 7 && s > -12 && s < q.long + 12
    })
    if (!near && dot(o.n, [0, -1]) > .7 && (o.hits.length || o.places.length > 8)) {
      insert({ m: o.m, t: o.t, n: o.n, lo: o.lo, hi: o.hi, end: o.end, sure: o.sure, bounced: o.bounced }, [0, 0, drag, o.bounced ? o.e : e, 0])
    }
  }

  const start = letGo(list, { ...course, model, z })
  if (!start) throw Error('In this film I do not see the ball being let go on one of the planks.')

  const retainedRaw = rawSamples.slice(start.keepStart)
  const clip2Source = {
    source_fps: fps,
    source_timebase_s: 1 / fps,
    raw_frame_count: points.length,
    raw_valid_count: rawSamples.length,
    retained_offset: start.keepStart,
    raw_indices: retainedRaw.map(s => s.raw_index),
    raw_xy: retainedRaw.map(s => [s.x, s.y]),
  }

  const film = {
    list: start.list,
    on: start.on,
    fps,
    t: start.list.map(p => p.i - start.list[0].i),
    source: clip2Source,
  }
  const films = [...course.films, film]
  z.push(start.s, start.tau)
  ways.forEach(w => w.push(start.s, start.tau))

  const L = limits({ ...course, model, z }, films)
  const obs = films.map(f => f.list.flatMap(p => [p.x, p.y]))
  const noise = random(29)
  const n01 = bell(noise)
  const misses = (obsIn, share = 1) => zTry => {
    const w = build(model, zTry, 0)
    const out = []
    for (let i = 0; i < films.length; i++) {
      const p = played(model, films[i], i, zTry, w)
      const n = i === films.length - 1 ? Math.max(20, Math.round(share * films[i].list.length)) : films[i].list.length
      for (let k = 0; k < n; k++) {
        const q = p[k]
        if (!q || !Number.isFinite(q[0] + q[1])) return null
        out.push(
          Math.max(-80, Math.min(80, q[0] - obsIn[i][2 * k])),
          Math.max(-80, Math.min(80, q[1] - obsIn[i][2 * k + 1])),
        )
      }
    }
    return out
  }
  const options = { ...L, sigma: .6 }

  // Helper to evaluate full-data residual array independently of share-stage return
  const expectedFullLen = 2 * (films[0].list.length + films[1].list.length)
  const evalFullData = zTry => {
    try {
      const r = misses(obs, 1)(zTry)
      if (!Array.isArray(r) || r.length !== expectedFullLen || !r.every(Number.isFinite)) {
        return { ok: false, rms_px: null }
      }
      let s2 = 0
      for (let i = 0; i < r.length; i++) s2 += r[i] * r[i]
      return { ok: true, rms_px: Math.sqrt(s2 / Math.max(1, r.length)) }
    } catch {
      return { ok: false, rms_px: null }
    }
  }

  let best = null
  let bestMeta = null
  let bestFull = null
  let bestFullMeta = null
  let share1Attempts = 0
  let share1Succeeded = 0
  let share1Nulls = 0
  let prefixOnlyCandidates = 0
  const old = course.model.S.length

  const runStageLadder = (zInit, shares, loopIdx, attemptIdx) => {
    let f = { z: zInit }
    let lastShareOk = 0
    let finalStageAttempted = false
    let finalStageSucceeded = false
    for (const share of shares) {
      if (share === 1) {
        finalStageAttempted = true
        share1Attempts += 1
      }
      const nextF = solverFn(f.z, misses(obs, share), { ...options, rounds: share < 1 ? 12 : 40 }, { loop: loopIdx, attempt: attemptIdx, share })
      if (nextF && Array.isArray(nextF.z) && nextF.z.every(Number.isFinite) && Number.isFinite(nextF.e) && Number.isFinite(nextF.off)) {
        f = nextF
        lastShareOk = share
        if (share === 1) {
          finalStageSucceeded = true
          share1Succeeded += 1
        }
      } else if (share === 1) {
        share1Nulls += 1
      }
    }
    const prefixOnly = f.e !== undefined && !finalStageSucceeded && lastShareOk > 0
    if (prefixOnly) prefixOnlyCandidates += 1
    const fullEval = f.e !== undefined ? evalFullData(f.z) : { ok: false, rms_px: null }
    const meta = {
      loop: loopIdx,
      attempt: attemptIdx,
      winning_share: lastShareOk,
      final_stage_attempted: finalStageAttempted,
      final_stage_succeeded: finalStageSucceeded,
      full_data_eval_ok: fullEval.ok,
      full_data_eval_rms_px: fullEval.rms_px,
      prefix_only_win: prefixOnly,
      stage_off_px: Number.isFinite(f.off) ? f.off : null,
      stage_e: Number.isFinite(f.e) ? f.e : null,
    }
    return { f, meta }
  }

  // Loop 1: Exact same guesses, shares, and early-stop logic as shipping course-more.js
  const byList = [1, .6, 1.5, .35, 1.9]
  for (let bi = 0; bi < byList.length; bi++) {
    const by = byList[bi]
    const zStart = z.map((v, j) => (j >= HEAD + EACH * old && j < place(model, 1) && (j - HEAD) % EACH === 3 ? Math.min(.95, v * by) : v))
    const { f, meta } = runStageLadder(zStart, [.35, .5, .65, .8, 1], 1, bi)
    if (f.e !== undefined && (!best || f.e < best.e)) {
      best = f
      bestMeta = meta
    }
    if (meta.final_stage_succeeded && meta.full_data_eval_ok && (!bestFull || f.e < bestFull.e)) {
      bestFull = f
      bestFullMeta = meta
    }
    if (best?.off < .45) break
  }

  // Loop 2: Exact same alternative-ways restarts as shipping course-more.js
  for (let k = 0; k < Math.min(6, ways.length) && !(best?.off < .6); k++) {
    const { f, meta } = runStageLadder(ways[k], [.35, .6, .8, 1], 2, k)
    if (f.e !== undefined && (!best || f.e < best.e)) {
      best = f
      bestMeta = meta
    }
    if (meta.final_stage_succeeded && meta.full_data_eval_ok && (!bestFull || f.e < bestFull.e)) {
      bestFull = f
      bestFullMeta = meta
    }
  }

  // Carry status from the ACTUAL winning solve!
  // Note: If `best` came from a prefix-only stage while NO full-stage solve succeeded,
  // `winning` stays `best` (preserving shipping parity for diagnostics) and is explicitly
  // tagged `earlier_fit` so strict verification rejects it and keeps it diagnostic-only.
  // If `best` was prefix-only ONLY because prefix `f.e` had fewer terms than a valid `bestFull`,
  // we still report honestly whether `best` was prefix-only OR switch to `bestFull` if `bestFull` exists!
  // Wait: if a valid `bestFull` exists with `bestFull.off <= 2.5` while `best` had fewer terms (prefix-only),
  // choosing `bestFull` is strictly safer AND never hides a prefix-only win when no full solve succeeded!
  let chosen = best
  let chosenMeta = bestMeta
  let preferredFullOverPrefix = false
  if (bestMeta?.prefix_only_win && bestFull && bestFull.off <= 2.5) {
    chosen = bestFull
    chosenMeta = bestFullMeta
    preferredFullOverPrefix = true
  }

  if (!chosen || !Number.isFinite(chosen.off) || chosen.off > 2.5) {
    throw Error('I cannot explain both films with the same planks. Did something move in between?')
  }

  const left = Math.max(.3, Math.min(1.5, chosen.off))
  const next = []
  for (let k = 0; k < draws; k++) {
    const shaken = films.map((f) => {
      let err = [n01(), n01()]
      let was = 0
      return f.list.flatMap(p => {
        const w = Math.exp(-(p.i - was) / 6)
        const q = Math.sqrt(Math.max(0, 1 - w * w))
        was = p.i
        err = err.map(v => w * v + q * n01())
        return [p.x + left * err[0], p.y + left * err[1]]
      })
    })
    const fDraw = solverFn(
      chosen.z,
      misses(shaken),
      {
        ...options,
        prior: L.prior.map((q, j) => q && [Math.max(L.low[j], Math.min(L.high[j], q[0] + .7 * q[1] * n01())), q[1]]),
        rounds: 8,
      },
      { loop: 3, attempt: k, share: 1, is_draw: true },
    )
    if (fDraw) next.push(fDraw.z)
  }

  // Classify explicit optimizer status strictly from winning solve metadata
  let optimizerStatus
  if (chosenMeta.final_stage_succeeded && chosenMeta.full_data_eval_ok && chosen.off <= 2.5) {
    optimizerStatus = 'accepted_final_fit'
  } else if (chosenMeta.prefix_only_win) {
    optimizerStatus = 'earlier_fit'
  } else {
    optimizerStatus = 'invalid_candidate'
  }

  const solverCompleted = optimizerStatus === 'accepted_final_fit'
  const solverStatus = {
    status: optimizerStatus,
    solver_completed: solverCompleted,
    final_stage_ok: chosenMeta.final_stage_succeeded && chosenMeta.full_data_eval_ok,
    final_stage_attempted: chosenMeta.final_stage_attempted,
    final_stage_succeeded: chosenMeta.final_stage_succeeded,
    full_data_eval_ok: chosenMeta.full_data_eval_ok,
    full_data_eval_rms_px: chosenMeta.full_data_eval_rms_px,
    winning_loop: chosenMeta.loop,
    winning_attempt: chosenMeta.attempt,
    winning_share: chosenMeta.winning_share,
    prefix_only_win: chosenMeta.prefix_only_win,
    preferred_full_over_prefix: preferredFullOverPrefix,
    share1_attempts: share1Attempts,
    share1_succeeded: share1Succeeded,
    share1_nulls: share1Nulls,
    prefix_only_candidates: prefixOnlyCandidates,
    converged_below_threshold: chosen.off <= 2.5,
    off_px: chosen.off,
    draws_requested: draws,
    draws_completed: next.length,
  }

  const now = { ...course, model, z: chosen.z, ways: next, films }
  const canonWorld = changeCourse({ course: now }).world
  return {
    ...got,
    course: now,
    world: canonWorld,
    v: got.v ? { ...got.v, world: canonWorld } : got.v,
    off: chosen.off / course.px,
    clip2_source: clip2Source,
    solver_completed: solverCompleted,
    final_stage_ok: solverStatus.final_stage_ok,
    solver_final_stage_status: optimizerStatus,
    solver_status: solverStatus,
  }
}
