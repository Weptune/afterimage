// Pass 3C: Strictly observable collision-level feature extractor, world-state exporter
// (for exact differentiable PyTorch physics parity), and Demo-1-only refit-with-added test.
// ZERO ground truth, ZERO Demo 2 usage inside Demo-1 extraction/refit!
import { readFileSync, writeFileSync } from 'node:fs'
import { EACH, HEAD, begin, build, changeCourse, lowest, plankAt, times, topOf, under } from '../../src/film-course.js'
import { run } from '../../src/course-run.js'
import { explainBest } from '../../src/fit.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'

await initPhysics()

const T_HZ = 60
const T_HORIZON = 4.0
const T_STEPS = Math.round(T_HORIZON * T_HZ) + 1 // 241
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const W = 640, H = 400
const dot = (a, b) => a[0] * b[0] + a[1] * b[1]
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]]
const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]]

function extractRawDemo1SurfaceEvidence(points, world, rate, usedLastFrame) {
  // Strictly observable raw Demo 1 local proximity, bounce, and roll evidence for EVERY surface
  // (including clicked `added` surfaces that learnFilm missed or truncated!).
  const pts = []
  for (let i = 0; i < points.length; i++) {
    if (points[i]) pts.push({ i, x: points[i].x, y: points[i].y })
  }
  const r = world.r
  const g = world.g
  const turn = world.turn ?? 0.4
  const out = []

  for (let k = 0; k < world.surfaces.length; k++) {
    const s = world.surfaces[k]
    const n = s.n, t = s.t, a = s.a, long = s.long
    const dArr = [], alongArr = [], idxArr = []
    let minAbsD = 1e9, minFrame = -1, nNear1r = 0, nNear2r = 0, nNear07r = 0
    for (let m = 0; m < pts.length; m++) {
      const p = pts[m]
      const rel = [p.x - a[0], p.y - a[1]]
      const along = dot(rel, t)
      const d = dot(rel, n) // ball center lies at d=0 when touching top of surface
      dArr.push(d)
      alongArr.push(along)
      idxArr.push(p.i)
      if (along >= -1.5 * r && along <= long + 1.5 * r) {
        const ad = Math.abs(d)
        if (ad < minAbsD) { minAbsD = ad; minFrame = p.i }
        if (ad < 0.7 * r) nNear07r++
        if (ad < 1.0 * r) nNear1r++
        if (ad < 2.0 * r) nNear2r++
      }
    }

    // Detect raw local bounce(s): local minimum in d(m) near surface with downward approach and upward rebound
    const gn = dot(g, n), gt = dot(g, t)
    const bounces = []
    for (let m = 3; m < pts.length - 3; m++) {
      if (alongArr[m] < -1.0 * r || alongArr[m] > long + 1.0 * r) continue
      if (Math.abs(dArr[m]) > 1.8 * r) continue
      if (!(dArr[m] <= dArr[m - 1] && dArr[m] <= dArr[m + 1])) continue
      // Check approach & rebound over 2..3 frames (skipping gaps)
      const iPre = m - 2, iPost = m + 2
      const dtPre = idxArr[m] - idxArr[iPre]
      const dtPost = idxArr[iPost] - idxArr[m]
      if (dtPre <= 0 || dtPre > 6 || dtPost <= 0 || dtPost > 6) continue
      // Gravity-corrected normal velocity immediately before and after m
      const vnIn = (dArr[m] - dArr[iPre]) / dtPre + 0.5 * gn * dtPre
      const vnOut = (dArr[iPost] - dArr[m]) / dtPost - 0.5 * gn * dtPost
      const vtIn = (alongArr[m] - alongArr[iPre]) / dtPre + 0.5 * gt * dtPre
      const vtOut = (alongArr[iPost] - alongArr[m]) / dtPost - 0.5 * gt * dtPost
      if (vnIn < -0.4 && vnOut > 0.15) {
        const eObs = Math.max(0.02, Math.min(1.05, -vnOut / vnIn))
        bounces.push({
          frame: idxArr[m],
          t_sec: idxArr[m] / rate,
          d_r: dArr[m] / r,
          s_frac: Math.max(-0.2, Math.min(1.2, alongArr[m] / Math.max(1, long))),
          vn_in: vnIn,
          vn_out: vnOut,
          vt_in: vtIn,
          vt_out: vtOut,
          e_obs: eObs,
          vt_ratio: Math.abs(vtIn) > 0.2 ? Math.max(-1.5, Math.min(2.0, vtOut / vtIn)) : 1.0,
          after_cut: idxArr[m] > usedLastFrame + 2,
        })
      }
    }

    // Detect raw rolling stretch(es) and estimate drag
    let bestRollLen = 0, curLen = 0, bestStart = -1, curStart = -1
    for (let m = 0; m < pts.length; m++) {
      const ok = Math.abs(dArr[m]) < 0.75 * r && alongArr[m] >= -0.5 * r && alongArr[m] <= long + 0.5 * r
      if (ok && (m === 0 || idxArr[m] - idxArr[m - 1] <= 3)) {
        if (curLen === 0) curStart = m
        curLen++
        if (curLen > bestRollLen) { bestRollLen = curLen; bestStart = curStart }
      } else {
        curLen = 0
      }
    }
    let rawDragObs = -1.0, rawRollPts = bestRollLen
    if (bestRollLen >= 7 && bestStart >= 0) {
      // Quadratic fit along(tau) = c0 + c1*tau + 0.5*a_t*tau^2
      const seg = []
      const tRef = idxArr[bestStart]
      for (let m = bestStart; m < bestStart + bestRollLen; m++) {
        seg.push([idxArr[m] - tRef, alongArr[m]])
      }
      // Simple normal equations for [1, tau, 0.5*tau^2]
      let S0 = 0, S1 = 0, S2 = 0, S3 = 0, S4 = 0, Y0 = 0, Y1 = 0, Y2 = 0
      for (const [tau, al] of seg) {
        const t2 = tau * tau
        S0 += 1; S1 += tau; S2 += t2; S3 += t2 * tau; S4 += t2 * t2
        Y0 += al; Y1 += tau * al; Y2 += t2 * al
      }
      // Solve 3x3 symmetric system
      const M = [
        [S0, S1, S2, Y0],
        [S1, S2, S3, Y1],
        [S2, S3, S4, Y2],
      ]
      for (let i = 0; i < 3; i++) {
        let piv = M[i][i]
        if (Math.abs(piv) < 1e-12) { piv = 0; break }
        for (let j = i; j < 4; j++) M[i][j] /= piv
        for (let r2 = 0; r2 < 3; r2++) {
          if (r2 === i) continue
          const f = M[r2][i]
          for (let j = i; j < 4; j++) M[r2][j] -= f * M[i][j]
        }
      }
      const vMid = M[1][3] + 2 * M[2][3] * (seg[seg.length - 1][0] / 2)
      const aObs = 2 * M[2][3]
      const pull = gt / (1 + turn)
      const press = Math.abs(gn) / (1 + turn)
      if (press > 1e-6 && Number.isFinite(aObs)) {
        const way = vMid >= 0 ? 1 : -1
        const dEst = (pull - aObs) * way / press
        if (Number.isFinite(dEst)) rawDragObs = Math.max(0.0, Math.min(0.4, dEst))
      }
    }

    // Pick strongest bounce (largest |vn_in|) as primary raw bounce
    bounces.sort((x, y) => Math.abs(y.vn_in) - Math.abs(x.vn_in))
    const b0 = bounces[0] ?? null
    out.push({
      k,
      min_abs_d_r: Math.min(20.0, minAbsD / r),
      min_frame: minFrame,
      after_cut: minFrame > usedLastFrame + 2,
      n_near_07r: nNear07r,
      n_near_1r: nNear1r,
      n_near_2r: nNear2r,
      n_raw_bounces: bounces.length,
      raw_bounce: b0,
      raw_roll_pts: rawRollPts,
      raw_drag_obs: rawDragObs,
    })
  }
  return out
}

function tryDemo1RefitWithAdded(got, points, added, rawEvidence) {
  // Pure Demo-1-only refit that includes clicked `added` surfaces + untruncated Demo 1 points!
  // Zero Demo 2, zero ground truth. Strictly gated on Demo 1 residuals!
  const { course } = got
  const origList = course.films[0].list
  const t0 = origList[0].i
  const rawList = []
  for (let i = t0; i < points.length; i++) {
    if (points[i]) rawList.push({ i, x: points[i].x, y: points[i].y })
  }
  const wasTruncated = rawList.length > origList.length + 5
  const nFit = course.model.S.length
  const anyAddedTouched = rawEvidence.slice(nFit).some(ev => ev.min_abs_d_r < 2.2)

  if (!wasTruncated && !anyAddedTouched) {
    return { attempted: false, accepted: false, reason: 'nothing_to_recover' }
  }

  // Build augmented model including `added` surfaces (same parameterization as learnSecond!)
  const model = {
    ...course.model,
    S: course.model.S.map(o => ({ ...o })),
    t: rawList.map(p => p.i - t0),
  }
  const z = [...course.z]
  const avg = idx => course.model.S.reduce((acc, _, i) => acc + course.z[HEAD + EACH * i + idx], 0) / course.model.S.length
  const eAvg = avg(3), dragAvg = avg(2)

  for (let aIdx = 0; aIdx < added.length; aIdx++) {
    const p = added[aIdx]
    const s = under(p, model.r)
    const half = s.long / 2
    const m = add(s.a, s.t, half)
    const ev = rawEvidence[nFit + aIdx]
    const eInit = ev?.raw_bounce ? Math.max(0.05, Math.min(0.92, ev.raw_bounce.e_obs)) : eAvg
    const dragInit = (ev && ev.raw_drag_obs >= 0) ? Math.max(0.001, Math.min(0.3, ev.raw_drag_obs)) : dragAvg
    model.S.push({
      m, t: s.t, n: s.n, lo: -half, hi: half,
      end: { lo: -half, hi: half },
      sure: 0.006, loose: true,
      level: Math.abs(s.t[1]) < 0.01 ? Math.sign(s.t[0]) || 1 : undefined,
      bounced: ev?.raw_bounce ? 1 : 0,
      rolled: ev?.raw_roll_pts ?? 0,
    })
    z.push(0, 0, dragInit, eInit, 0)
  }

  // Priors / bounds identical to learnSecond
  const { known, inside } = course
  const prior = [
    [known ? Math.log(known) : z[0], known ? 0.03 : 0.3],
    inside ? [inside === 'hollow' ? 0.667 : 0.4, 0.02] : [z[1] > 0.54 ? 0.667 : 0.4, 0.05],
    null, null,
    model.start.on !== null ? [0, 1] : null,
    [0, 0.015], [1, 0.08], [0.6, 0.2],
  ]
  const size = [1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-5, 1e-4, 1e-4]
  const low = [-Infinity, 0.3, -Infinity, model.held ? 0 : -Infinity, -Infinity, -0.1, 0.4, 0.08]
  const high = [Infinity, 1, Infinity, Infinity, Infinity, 0.1, 1.6, 1.5]
  for (const o of model.S) {
    prior.push([0, o.loose ? 3 : 0.8], [0, o.loose && !o.level ? 0.03 : o.level ? 0.008 : Math.max(0.004, 2 * Math.min(0.05, o.sure ?? 0.004))], [0.02, 0.03], [0.45, 0.3], [0, 0.4 * model.r + 1])
    size.push(1e-3, 1e-5, 1e-5, 1e-4, 1e-3)
    low.push(-5, -0.5, 0, 0.01, -2 * model.r)
    high.push(5, 0.5, 0.4, 0.98, 2 * model.r)
  }

  // Baseline RMS of original got+added on FULL rawList and on origList prefix
  const evalRms = (w, b, tArr, ptsList) => {
    const at = run(w, b, tArr).at
    let ss = 0, mx = 0
    for (let i = 0; i < ptsList.length; i++) {
      const q = at[i]
      if (!q || !Number.isFinite(q[0] + q[1])) return { rms: Infinity, max: Infinity }
      const d = Math.hypot(q[0] - ptsList[i].x, q[1] - ptsList[i].y)
      ss += d * d
      if (d > mx) mx = d
    }
    return { rms: Math.sqrt(ss / Math.max(1, ptsList.length)), max: mx }
  }
  const origW = changeCourse(got, { added }).course.world
  const origB = changeCourse(got, { added }).course.begin
  const origTimesFull = model.held ? model.t.map(t => Math.max(0, t - course.z[3])) : model.t
  const origFull = evalRms(origW, origB, origTimesFull, rawList)
  const origPref = evalRms(origW, origB, origTimesFull.slice(0, origList.length), origList)

  const obsFull = rawList.flatMap(p => [p.x, p.y])
  const misses = (nPts) => zTry => {
    const w = build(model, zTry, 0)
    const T = times(model, zTry).slice(0, nPts)
    const p = run(w, begin(model, zTry, w), T).at
    const out = new Array(2 * nPts)
    for (let i = 0; i < nPts; i++) {
      const q = p[i]
      if (!q || !Number.isFinite(q[0] + q[1])) return null
      out[2 * i] = Math.max(-80, Math.min(80, q[0] - obsFull[2 * i]))
      out[2 * i + 1] = Math.max(-80, Math.min(80, q[1] - obsFull[2 * i + 1]))
    }
    return out
  }
  const options = { prior, size, low, high, sigma: 0.6 }
  let best = null
  const shares = [0.5, 0.75, 1.0]
  for (const by of [1.0, 0.65, 1.45]) {
    let f = {
      z: z.map((v, j) => (j >= HEAD + EACH * nFit && (j - HEAD) % EACH === 3) ? Math.max(0.05, Math.min(0.95, v * by)) : v)
    }
    for (const sh of shares) {
      const nPts = Math.max(20, Math.round(sh * rawList.length))
      f = explainBest(f.z, misses(nPts), { ...options, rounds: sh < 1 ? 12 : 35 }) ?? f
    }
    if (f.e !== undefined && (!best || f.e < best.e)) best = f
    if (best?.off < 0.45) break
  }

  if (!best || !Number.isFinite(best.off)) {
    return { attempted: true, accepted: false, reason: 'opt_failed', orig_full_rms: origFull.rms, orig_pref_rms: origPref.rms }
  }

  const candW = build(model, best.z, 0)
  const candB = begin(model, best.z, candW)
  const candTimesFull = times(model, best.z)
  const candFull = evalRms(candW, candB, candTimesFull, rawList)
  const candPref = evalRms(candW, candB, candTimesFull.slice(0, origList.length), origList)

  // Strict Demo-1-only acceptance gate!
  const prefOk = candPref.rms <= Math.max(1.5, 1.35 * origPref.rms)
  const fullOk = candFull.rms <= 2.5 && candFull.rms < origFull.rms - 0.5
  const accepted = prefOk && fullOk

  const newCourse = { ...course, model, z: best.z, films: [{ ...course.films[0], list: rawList }] }
  return {
    attempted: true,
    accepted,
    reason: accepted ? 'ok' : (!prefOk ? 'prefix_worsened' : 'full_not_improved'),
    orig_full_rms: origFull.rms,
    orig_pref_rms: origPref.rms,
    cand_full_rms: candFull.rms,
    cand_pref_rms: candPref.rms,
    was_truncated: wasTruncated,
    any_added_touched: anyAddedTouched,
    got_refit: accepted ? { ...got, course: newCourse } : null,
  }
}

function serializeWorld(w) {
  return {
    g: w.g,
    r: w.r,
    turn: w.turn ?? 0.4,
    bite: w.bite ?? 1.0,
    grip: w.grip ?? 0.6,
    hop: w.hop ?? 0.7,
    loss: w.loss ?? 1.0,
    surfaces: w.surfaces.map(s => ({
      a: s.a, b: s.b, t: s.t, n: s.n, long: s.long,
      drag: s.drag, e: s.e, lo: s.lo ?? 0, hi: s.hi ?? 0,
      next: s.next ?? null, prev: s.prev ?? null,
      tip: s.tip ?? [false, false],
      grip: s.grip ?? null,
    })),
  }
}

function rolloutDetail(got, changes, added) {
  const { course } = got
  const now = changeCourse(got, changes)
  const w = now.course.world, b = now.course.begin, rate = course.rate
  const T_frames = T_GRID.map(t => t * rate)
  const ran = run(w, b, T_frames)
  const uv = ran.at.map(([x, y]) => [x + 0.5, y + 0.5])
  const nFit = course.model.S.length
  const hits = ran.events.filter(e => e.kind === 'hit').map(e => ({
    t_sec: e.t / rate,
    on: e.on,
    s: e.s,
    p: e.p,
    tip: Boolean(e.tip),
    untouched: e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0),
    vn: e.vn,
    vt: e.vt,
    up: e.up,
  }))
  const edges = ran.events.filter(e => e.kind === 'edge').map(e => ({
    t_sec: e.t / rate, on: e.on, v: e.v, p: e.p,
  }))
  return {
    uv,
    world: serializeWorld(w),
    begin: b,
    hits,
    edges,
    nom_hit_untouched: hits.some(h => h.untouched),
  }
}

function processCourse(obs, bgBytes) {
  const points = obs.points_demo1
  const seen = [points.findIndex(Boolean), points.findLastIndex(Boolean)]
  if (seen[0] < 0 || seen[1] - seen[0] < 15) return { fit_ok: false }
  let got
  try {
    got = learnFilm(points, obs.fps, seen, {
      size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false,
      scene: { empty: bgBytes, W, H },
    })
  } catch (e) {
    return { fit_ok: false, fail_reason: String(e.message ?? e) }
  }

  const { course } = got
  const w0 = changeCourse(got).course.world
  const tops = w0.surfaces.map(s => topOf(course, s))
  const at = p => p.map(v => v - 0.5)

  const same = obs.plank_ends_for_match.map(([a, b]) => {
    const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    const i = w0.surfaces.findIndex((s, k) => {
      if (s.long > W) return false
      const [p, q] = tops[k]
      const u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2
      const d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long
      return d < 9 && u > -0.2 && u < 1.2
    })
    return i < 0 ? null : i
  })
  const added = []
  obs.plank_clicks.forEach((clk, k) => {
    if (same[k] !== null) return
    const p = plankAt(bgBytes, W, H, course.r, at(clk))
    if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) }
  })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) {
    const p = plankAt(bgBytes, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course))
    if (p?.table) added.push(p)
  }

  const baseCourse = changeCourse(got, { added }).course
  const baseWorld = baseCourse.world
  const usedLastFrame = course.films[0].list.at(-1).i
  const rawLastFrame = points.findLastIndex(Boolean)
  const rawEv = extractRawDemo1SurfaceEvidence(points, baseWorld, course.rate, usedLastFrame)

  // Test pure Demo-1-only refit with added surfaces & untruncated Demo 1!
  const refitRes = tryDemo1RefitWithAdded(got, points, added, rawEv)
  let sameRefit = null
  if (refitRes.accepted) {
    const wr = changeCourse(refitRes.got_refit).course.world
    const topsr = wr.surfaces.map(s => topOf(refitRes.got_refit.course, s))
    sameRefit = obs.plank_ends_for_match.map(([a, b]) => {
      const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
      const i = wr.surfaces.findIndex((s, k) => {
        if (s.long > W) return false
        const [p, q] = topsr[k]
        const u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2
        const d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long
        return d < 9 && u > -0.2 && u < 1.2
      })
      return i < 0 ? null : i
    })
  }

  const startSurf = baseWorld.surfaces[course.model.start.on ?? 0]
  const queriesOut = []
  for (const q of obs.queries) {
    let changes1 = {}, lostPlank = false
    if (q.kind === 'start') {
      const sVal = (q.start_px[0] - 0.5 - startSurf.a[0]) * startSurf.t[0] + (q.start_px[1] - 0.5 - startSurf.a[1]) * startSurf.t[1]
      changes1 = { added, at: sVal }
    } else {
      const k = same[q.plank_idx]
      if (k === null) lostPlank = true
      else {
        const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
        const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2]
        const way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
        const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
        const go = p => {
          const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]
          return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5]
        }
        const to = { a: go(mine.a), b: go(mine.b) }
        changes1 = k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
      }
    }
    if (lostPlank) { queriesOut.push({ qid: q.qid, ok: false }); continue }

    const r1 = rolloutDetail(got, changes1, added)
    let rRefit = null
    if (refitRes.accepted) {
      let changesR = null
      const gr = refitRes.got_refit
      const wr = changeCourse(gr).course.world
      if (q.kind === 'start') {
        const ss = wr.surfaces[gr.course.model.start.on ?? 0]
        const sVal = (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1]
        changesR = { at: sVal }
      } else if (sameRefit && sameRefit[q.plank_idx] !== null) {
        const kr = sameRefit[q.plank_idx]
        const topsr = wr.surfaces.map(s => topOf(gr.course, s))
        const mine = { a: topsr[kr][0], b: topsr[kr][1] }
        const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2]
        const way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
        const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
        const go = p => {
          const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]
          return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5]
        }
        changesR = { moved: { [kr]: { a: go(mine.a), b: go(mine.b) } } }
      }
      if (changesR) {
        try { rRefit = rolloutDetail(gr, changesR, []) } catch { rRefit = null }
      }
    }

    queriesOut.push({
      qid: q.qid,
      kind: q.kind,
      ok: true,
      film1: r1,
      refit1: rRefit,
    })
  }

  return {
    fit_ok: true,
    px: course.px,
    rate: course.rate,
    r_px: course.r,
    fit_off_px: got.off * course.px,
    n_fit: course.model.S.length,
    n_added: added.length,
    used_last_frame: usedLastFrame,
    raw_last_frame: rawLastFrame,
    was_truncated: rawLastFrame > usedLastFrame + 5,
    same_planks: same,
    base_surfaces_meta: baseWorld.surfaces.map((s, k) => ({
      k,
      is_added: k >= course.model.S.length,
      is_table: s.long > W || (k < course.model.S.length && Boolean(course.model.S[k]?.level)),
      rolled: k < course.model.S.length ? (course.model.S[k]?.rolled ?? 0) : 0,
      bounced: k < course.model.S.length ? (course.model.S[k]?.bounced ?? 0) : 0,
      e: s.e,
      drag: s.drag,
      long: s.long,
    })),
    raw_surface_evidence: rawEv,
    refit1_meta: {
      attempted: refitRes.attempted,
      accepted: refitRes.accepted,
      reason: refitRes.reason,
      orig_full_rms: refitRes.orig_full_rms ?? null,
      cand_full_rms: refitRes.cand_full_rms ?? null,
      orig_pref_rms: refitRes.orig_pref_rms ?? null,
      cand_pref_rms: refitRes.cand_pref_rms ?? null,
      was_truncated: refitRes.was_truncated ?? false,
      any_added_touched: refitRes.any_added_touched ?? false,
    },
    queries: queriesOut,
  }
}

const [batchDir] = process.argv.slice(2)
if (batchDir) {
  const manifest = JSON.parse(readFileSync(`${batchDir}/obs_manifest.json`, 'utf8'))
  const results = []
  for (const item of manifest) {
    const obs = JSON.parse(readFileSync(`${batchDir}/${item.obs_file}`, 'utf8'))
    const bg = new Uint8ClampedArray(readFileSync(`${batchDir}/${item.bg_file}`))
    results.push({ id: item.id, ...processCourse(obs, bg) })
  }
  writeFileSync(`${batchDir}/collision_out.json`, JSON.stringify(results))
  console.log(`js_collision_extract processed ${results.length} courses`)
}
