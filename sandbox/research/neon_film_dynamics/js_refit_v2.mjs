// Pass 3C: Strictly observable Demo-1-Only Physics Refit v2.
// Fixes two concrete analytical bottlenecks discovered in Pass 3C Failure Anatomy:
//   1. Collinear fitted-twin inheritance (prevents blind-average duplicate planks/floors like 60032, 60056).
//   2. Contact-snapped untruncated Demo-1 refit including clicked `added` surfaces that raw Demo 1 touched,
//      strictly self-gated on Demo-1 residuals (ZERO Demo 2, ZERO ground truth!).
import { readFileSync, writeFileSync } from 'node:fs'
import { EACH, HEAD, begin, build, changeCourse, lowest, plankAt, times, topOf, under } from '../../src/film-course.js'
import { run } from '../../src/course-run.js'
import { explainBest } from '../../src/fit.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'

await initPhysics()

const T_HZ = 60, T_HORIZON = 4.0, T_STEPS = 241
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const W = 640, H = 400
const dot = (a, b) => a[0] * b[0] + a[1] * b[1]
const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]]
const med = arr => { const s = [...arr].sort((a, b) => a - b); return s[s.length >> 1] }

function rawSurfaceScan(points, world, rate) {
  const pts = []
  for (let i = 0; i < points.length; i++) if (points[i]) pts.push({ i, x: points[i].x, y: points[i].y })
  const r = world.r, g = world.g
  return world.surfaces.map((s) => {
    const dArr = [], alArr = [], idxArr = [], nearDs = []
    let minAbsD = 1e9
    for (const p of pts) {
      const rel = [p.x - s.a[0], p.y - s.a[1]]
      const al = dot(rel, s.t), d = dot(rel, s.n)
      dArr.push(d); alArr.push(al); idxArr.push(p.i)
      if (al >= -1.5 * r && al <= s.long + 1.5 * r) {
        if (Math.abs(d) < minAbsD) minAbsD = Math.abs(d)
        if (Math.abs(d) < 2.2 * r) nearDs.push(d)
      }
    }
    const gn = dot(g, s.n)
    let bestBounce = null
    for (let m = 3; m < pts.length - 3; m++) {
      if (alArr[m] < -r || alArr[m] > s.long + r || Math.abs(dArr[m]) > 2.0 * r) continue
      if (!(dArr[m] <= dArr[m - 1] && dArr[m] <= dArr[m + 1])) continue
      const dtPre = idxArr[m] - idxArr[m - 2], dtPost = idxArr[m + 2] - idxArr[m]
      if (dtPre <= 0 || dtPre > 6 || dtPost <= 0 || dtPost > 6) continue
      const vnIn = (dArr[m] - dArr[m - 2]) / dtPre + 0.5 * gn * dtPre
      const vnOut = (dArr[m + 2] - dArr[m]) / dtPost - 0.5 * gn * dtPost
      if (vnIn < -0.4 && vnOut > 0.15) {
        const eObs = Math.max(0.04, Math.min(0.95, -vnOut / vnIn))
        if (!bestBounce || Math.abs(vnIn) > Math.abs(bestBounce.vn_in)) {
          bestBounce = { vn_in: vnIn, e_obs: eObs, d_min: dArr[m] }
        }
      }
    }
    return {
      min_abs_d_r: minAbsD / r,
      snap_d: bestBounce ? bestBounce.d_min : (nearDs.length >= 2 ? med(nearDs) : 0.0),
      raw_e: bestBounce ? bestBounce.e_obs : null,
      n_near: nearDs.length,
    }
  })
}

function evalRms(w, b, tArr, ptsList) {
  const at = run(w, b, tArr).at
  let ss = 0
  for (let i = 0; i < ptsList.length; i++) {
    const q = at[i]
    if (!q || !Number.isFinite(q[0] + q[1])) return Infinity
    const dx = q[0] - ptsList[i].x, dy = q[1] - ptsList[i].y
    ss += dx * dx + dy * dy
  }
  return Math.sqrt(ss / Math.max(1, ptsList.length))
}

function processCourseV2(obs, bgBytes) {
  const points = obs.points_demo1
  const seen = [points.findIndex(Boolean), points.findLastIndex(Boolean)]
  if (seen[0] < 0 || seen[1] - seen[0] < 15) return { fit_ok: false }
  let got
  try {
    got = learnFilm(points, obs.fps, seen, {
      size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false,
      scene: { empty: bgBytes, W, H },
    })
  } catch { return { fit_ok: false } }

  const { course } = got
  const w0 = changeCourse(got).course.world
  const tops = w0.surfaces.map(s => topOf(course, s))
  const at = p => p.map(v => v - 0.5)
  const nFit = course.model.S.length

  // Standard matching (identical to baseline) + collinear fitted-twin detection!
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

  const baseWorld = changeCourse(got, { added }).course.world
  const origList = course.films[0].list
  const t0 = origList[0].i
  const rawList = []
  for (let i = t0; i < points.length; i++) if (points[i]) rawList.push({ i, x: points[i].x, y: points[i].y })
  const wasTrunc = rawList.length > origList.length + 5
  const scan = rawSurfaceScan(points, baseWorld, course.rate)

  // Detect collinear fitted twins for every `added` surface (e.g. 60032, 60056!)
  const twinOfAdded = added.map((_, ai) => {
    const sk = baseWorld.surfaces[nFit + ai]
    let best = null
    for (let j = 0; j < nFit; j++) {
      const sj = baseWorld.surfaces[j]
      const cross = Math.abs(sk.t[0] * sj.t[1] - sk.t[1] * sj.t[0])
      if (cross > 0.14) continue
      const refP = sk.long > W
        ? [0.5 * (sj.a[0] + sj.b[0]), 0.5 * (sj.a[1] + sj.b[1])]
        : [0.5 * (sk.a[0] + sk.b[0]), 0.5 * (sk.a[1] + sk.b[1])]
      const dn = sk.long > W
        ? Math.abs(dot([refP[0] - sk.a[0], refP[1] - sk.a[1]], sk.n))
        : Math.abs(dot([refP[0] - sj.a[0], refP[1] - sj.a[1]], sj.n))
      const al = sk.long > W ? 0 : dot([refP[0] - sj.a[0], refP[1] - sj.a[1]], sj.t)
      const okOverlap = sk.long > W || (al >= -20 && al <= sj.long + 20)
      if (okOverlap && dn < 2.2 * course.r && (!best || dn < best.dn)) {
        best = { j, dn, e: sj.e, drag: sj.drag }
      }
    }
    return best
  })

  // Check if we should run contact-snapped untruncated Demo-1 refit
  const anyNonTwinAddedTouched = added.some((_, ai) => !twinOfAdded[ai] && scan[nFit + ai].min_abs_d_r < 2.2)
  let gotRefit = null
  let sameRefit = null
  let refitAccepted = false
  let refitInfo = { attempted: false, accepted: false, twins_found: twinOfAdded.filter(Boolean).length }

  if (wasTrunc || anyNonTwinAddedTouched) {
    refitInfo.attempted = true
    const model = {
      ...course.model,
      S: course.model.S.map(o => ({ ...o })),
      t: rawList.map(p => p.i - t0),
    }
    const z = [...course.z]
    const avg = idx => course.model.S.reduce((acc, _, i) => acc + course.z[HEAD + EACH * i + idx], 0) / nFit
    const eAvg = avg(3), dragAvg = avg(2)

    for (let ai = 0; ai < added.length; ai++) {
      const p = added[ai]
      const s = under(p, model.r)
      const half = s.long / 2
      let m = add(s.a, s.t, half)
      const sc = scan[nFit + ai]
      const tw = twinOfAdded[ai]
      // Snap `added` surface height to raw Demo 1 contact if non-twin & touched!
      if (!tw && sc.min_abs_d_r < 2.2 && Math.abs(sc.snap_d) < 12) {
        m = add(m, s.n, sc.snap_d)
      }
      const eInit = tw ? tw.e : (sc.raw_e ?? eAvg)
      const dInit = tw ? tw.drag : dragAvg
      model.S.push({
        m, t: s.t, n: s.n, lo: -half, hi: half,
        end: { lo: -half, hi: half },
        sure: 0.006, loose: true,
        level: Math.abs(s.t[1]) < 0.01 ? Math.sign(s.t[0]) || 1 : undefined,
        bounced: sc.raw_e ? 1 : 0, rolled: 0,
      })
      z.push(0, 0, dInit, eInit, 0)
    }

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
      prior.push([0, o.loose ? 5 : 0.8], [0, o.loose && !o.level ? 0.03 : o.level ? 0.008 : Math.max(0.004, 2 * Math.min(0.05, o.sure ?? 0.004))], [0.02, 0.03], [0.45, 0.3], [0, 0.4 * model.r + 1])
      size.push(1e-3, 1e-5, 1e-5, 1e-4, 1e-3)
      low.push(o.loose ? -12 : -5, -0.5, 0, 0.01, -2 * model.r)
      high.push(o.loose ? 12 : 5, 0.5, 0.4, 0.98, 2 * model.r)
    }

    const origB = changeCourse(got, { added }).course.begin
    const origTimesFull = model.held ? model.t.map(t => Math.max(0, t - course.z[3])) : model.t
    const origFullRms = evalRms(baseWorld, origB, origTimesFull, rawList)
    const origPrefRms = evalRms(baseWorld, origB, origTimesFull.slice(0, origList.length), origList)

    const obsFull = rawList.flatMap(p => [p.x, p.y])
    const misses = nPts => zTry => {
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
    for (const by of [1.0, 0.55, 1.45, 0.35]) {
      let f = {
        z: z.map((v, j) => (j >= HEAD + EACH * nFit && (j - HEAD) % EACH === 3) ? Math.max(0.05, Math.min(0.95, v * by)) : v)
      }
      for (const sh of [0.5, 0.75, 1.0]) {
        const nPts = Math.max(20, Math.round(sh * rawList.length))
        f = explainBest(f.z, misses(nPts), { ...options, rounds: sh < 1 ? 12 : 35 }) ?? f
      }
      if (f.e !== undefined && (!best || f.e < best.e)) best = f
      if (best?.off < 0.45) break
    }
    if (best && Number.isFinite(best.off)) {
      const candW = build(model, best.z, 0)
      const candB = begin(model, best.z, candW)
      const candT = times(model, best.z)
      const candFullRms = evalRms(candW, candB, candT, rawList)
      const candPrefRms = evalRms(candW, candB, candT.slice(0, origList.length), origList)
      const prefOk = candPrefRms <= Math.max(1.2, 1.3 * origPrefRms)
      const fullOk = candFullRms <= 2.5 && (candFullRms < origFullRms - 0.25 || candFullRms < 0.75 * origFullRms)
      refitInfo = { ...refitInfo, origFullRms, candFullRms, origPrefRms, candPrefRms, accepted: prefOk && fullOk }
      if (prefOk && fullOk) {
        refitAccepted = true
        gotRefit = { ...got, course: { ...course, model, z: best.z, films: [{ ...course.films[0], list: rawList }] } }
        const wr = changeCourse(gotRefit).course.world
        const topsr = wr.surfaces.map(s => topOf(gotRefit.course, s))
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
    }
  }

  // Roll out all 6 queries with refit_v2 (plus twin inheritance fallback when refit not triggered/accepted)
  const startSurf = baseWorld.surfaces[course.model.start.on ?? 0]
  const queries = []
  for (const q of obs.queries) {
    let ch1 = {}, lostPlank = false
    if (q.kind === 'start') {
      const sv = (q.start_px[0] - 0.5 - startSurf.a[0]) * startSurf.t[0] + (q.start_px[1] - 0.5 - startSurf.a[1]) * startSurf.t[1]
      ch1 = { added, at: sv }
    } else {
      const k = same[q.plank_idx]
      if (k === null) lostPlank = true
      else {
        const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
        const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
        const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
        const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
        const to = { a: go(mine.a), b: go(mine.b) }
        ch1 = k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
      }
    }
    if (lostPlank) { queries.push({ qid: q.qid, ok: false }); continue }

    const T_frames = T_GRID.map(t => t * course.rate)
    const now1 = changeCourse(got, ch1).course
    const ran1 = run(now1.world, now1.begin, T_frames)
    const uv1 = ran1.at.map(([x, y]) => [x + 0.5, y + 0.5])
    const unt1 = ran1.events.some(e => e.kind === 'hit' && (e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0)))

    // Apply twin inheritance on now1 if refit not accepted
    let uvV2 = null, untV2 = unt1
    if (refitAccepted) {
      let chR = null
      const wr = changeCourse(gotRefit).course.world
      if (q.kind === 'start') {
        const ss = wr.surfaces[gotRefit.course.model.start.on ?? 0]
        const sv = (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1]
        chR = { at: sv }
      } else if (sameRefit && sameRefit[q.plank_idx] !== null) {
        const kr = sameRefit[q.plank_idx]
        const topsr = wr.surfaces.map(s => topOf(gotRefit.course, s))
        const mine = { a: topsr[kr][0], b: topsr[kr][1] }
        const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
        const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
        const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
        chR = { moved: { [kr]: { a: go(mine.a), b: go(mine.b) } } }
      }
      if (chR) {
        const nowR = changeCourse(gotRefit, chR).course
        const ranR = run(nowR.world, nowR.begin, T_frames)
        uvV2 = ranR.at.map(([x, y]) => [x + 0.5, y + 0.5])
        // After accepted Demo-1 refit, surfaces that raw Demo 1 touched are now fitted!
        untV2 = ranR.events.some(e => {
          if (e.kind !== 'hit') return false
          if (e.on < nFit) return course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0
          const ai = e.on - nFit
          return !twinOfAdded[ai] && scan[e.on].min_abs_d_r >= 2.2
        })
      }
    }
    if (!uvV2) {
      // Twin-inheritance fallback on base world
      const wTwin = { ...now1.world, surfaces: now1.world.surfaces.map((s, k) => {
        if (k >= nFit && twinOfAdded[k - nFit]) {
          return { ...s, e: twinOfAdded[k - nFit].e, drag: twinOfAdded[k - nFit].drag }
        }
        return s
      }) }
      uvV2 = run(wTwin, now1.begin, T_frames).at.map(([x, y]) => [x + 0.5, y + 0.5])
    }
    queries.push({ qid: q.qid, ok: true, uv1, uv_v2: uvV2, unt1, unt_v2: untV2 })
  }
  return { fit_ok: true, refit_info: refitInfo, queries }
}

const [batchDir] = process.argv.slice(2)
if (batchDir) {
  const manifest = JSON.parse(readFileSync(`${batchDir}/obs_manifest.json`, 'utf8'))
  const results = manifest.map(item => {
    const obs = JSON.parse(readFileSync(`${batchDir}/${item.obs_file}`, 'utf8'))
    const bg = new Uint8ClampedArray(readFileSync(`${batchDir}/${item.bg_file}`))
    return { id: item.id, ...processCourseV2(obs, bg) }
  })
  writeFileSync(`${batchDir}/refit_v2_out.json`, JSON.stringify(results))
  console.log(`js_refit_v2 processed ${results.length} courses`)
}
