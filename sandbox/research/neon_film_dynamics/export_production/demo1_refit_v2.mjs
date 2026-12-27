// Clean, self-contained library export of Demo-1 Physics Refit v2.
// Strictly Demo-1 observable: zero Demo 2, zero ground truth, zero edits to shipping sandbox/src/.
// Two physics-grounded steps:
//   1. Collinear fitted-twin inheritance (prevents blind-average duplicate planks/floors).
//   2. Contact-snapped untruncated Demo-1 refit for clicked `added` surfaces touched in raw
//      Demo 1 (or truncated Demo 1 clips), strictly self-gated on Demo-1 replay residuals.
import { EACH, HEAD, begin, build, changeCourse, times, under } from '../../../src/film-course.js'
import { run } from '../../../src/course-run.js'
import { explainBest } from '../../../src/fit.js'

const dot = (a, b) => a[0] * b[0] + a[1] * b[1]
const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]]
const med = arr => { const s = [...arr].sort((a, b) => a - b); return s[s.length >> 1] }

function scanRawDemo1(points, world) {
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

export function refineDemo1WithAdded(got, points, added, { W = 640 } = {}) {
  const { course } = got
  const nFit = course.model.S.length
  const baseCourse = changeCourse(got, { added }).course
  const baseWorld = baseCourse.world
  const origList = course.films[0].list
  const t0 = origList[0].i
  const rawList = []
  for (let i = t0; i < points.length; i++) if (points[i]) rawList.push({ i, x: points[i].x, y: points[i].y })
  const wasTrunc = rawList.length > origList.length + 5
  const scan = scanRawDemo1(points, baseWorld)

  const twinOfAdded = added.map((_, ai) => {
    const sk = baseWorld.surfaces[nFit + ai]
    let best = null
    for (let j = 0; j < nFit; j++) {
      const sj = baseWorld.surfaces[j]
      if (Math.abs(sk.t[0] * sj.t[1] - sk.t[1] * sj.t[0]) > 0.14) continue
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

  const anyNonTwinTouched = added.some((_, ai) => !twinOfAdded[ai] && scan[nFit + ai].min_abs_d_r < 2.2)
  if (!wasTrunc && !anyNonTwinTouched) {
    return { accepted: false, got, twinOfAdded, reason: 'nothing_to_recover' }
  }

  const model = { ...course.model, S: course.model.S.map(o => ({ ...o })), t: rawList.map(p => p.i - t0) }
  const z = [...course.z]
  const avg = idx => course.model.S.reduce((acc, _, i) => acc + course.z[HEAD + EACH * i + idx], 0) / nFit
  const eAvg = avg(3), dragAvg = avg(2)

  for (let ai = 0; ai < added.length; ai++) {
    const s = under(added[ai], model.r)
    const half = s.long / 2
    let m = add(s.a, s.t, half)
    const sc = scan[nFit + ai], tw = twinOfAdded[ai]
    if (!tw && sc.min_abs_d_r < 2.2 && Math.abs(sc.snap_d) < 12) m = add(m, s.n, sc.snap_d)
    model.S.push({
      m, t: s.t, n: s.n, lo: -half, hi: half, end: { lo: -half, hi: half },
      sure: 0.006, loose: true, level: Math.abs(s.t[1]) < 0.01 ? Math.sign(s.t[0]) || 1 : undefined,
      bounced: sc.raw_e ? 1 : 0, rolled: 0,
    })
    z.push(0, 0, tw ? tw.drag : dragAvg, tw ? tw.e : (sc.raw_e ?? eAvg), 0)
  }

  const { known, inside } = course
  const prior = [
    [known ? Math.log(known) : z[0], known ? 0.03 : 0.3],
    inside ? [inside === 'hollow' ? 0.667 : 0.4, 0.02] : [z[1] > 0.54 ? 0.667 : 0.4, 0.05],
    null, null, model.start.on !== null ? [0, 1] : null, [0, 0.015], [1, 0.08], [0.6, 0.2],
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

  const origB = baseCourse.begin
  const origT = model.held ? model.t.map(t => Math.max(0, t - course.z[3])) : model.t
  const origFullRms = evalRms(baseWorld, origB, origT, rawList)
  const origPrefRms = evalRms(baseWorld, origB, origT.slice(0, origList.length), origList)

  const obsFull = rawList.flatMap(p => [p.x, p.y])
  const misses = nPts => zTry => {
    const w = build(model, zTry, 0), T = times(model, zTry).slice(0, nPts), p = run(w, begin(model, zTry, w), T).at
    const out = new Array(2 * nPts)
    for (let i = 0; i < nPts; i++) {
      const q = p[i]; if (!q || !Number.isFinite(q[0] + q[1])) return null
      out[2 * i] = Math.max(-80, Math.min(80, q[0] - obsFull[2 * i]))
      out[2 * i + 1] = Math.max(-80, Math.min(80, q[1] - obsFull[2 * i + 1]))
    }
    return out
  }
  const options = { prior, size, low, high, sigma: 0.6 }
  let best = null
  for (const by of [1.0, 0.55, 1.45, 0.35]) {
    let f = { z: z.map((v, j) => (j >= HEAD + EACH * nFit && (j - HEAD) % EACH === 3) ? Math.max(0.05, Math.min(0.95, v * by)) : v) }
    for (const sh of [0.5, 0.75, 1.0]) f = explainBest(f.z, misses(Math.max(20, Math.round(sh * rawList.length))), { ...options, rounds: sh < 1 ? 12 : 35 }) ?? f
    if (f.e !== undefined && (!best || f.e < best.e)) best = f
    if (best?.off < 0.45) break
  }
  if (!best || !Number.isFinite(best.off)) return { accepted: false, got, twinOfAdded, reason: 'opt_failed' }

  const candW = build(model, best.z, 0), candB = begin(model, best.z, candW), candT = times(model, best.z)
  const candFullRms = evalRms(candW, candB, candT, rawList)
  const candPrefRms = evalRms(candW, candB, candT.slice(0, origList.length), origList)
  const prefOk = candPrefRms <= Math.max(1.2, 1.3 * origPrefRms)
  const fullOk = candFullRms <= 2.5 && (candFullRms < origFullRms - 0.25 || candFullRms < 0.75 * origFullRms)
  if (!(prefOk && fullOk)) {
    return { accepted: false, got, twinOfAdded, reason: !prefOk ? 'prefix_regressed' : 'full_not_improved', origFullRms, candFullRms }
  }
  return {
    accepted: true,
    got: { ...got, course: { ...course, model, z: best.z, films: [{ ...course.films[0], list: rawList }] } },
    twinOfAdded,
    origFullRms, candFullRms, origPrefRms, candPrefRms,
  }
}
