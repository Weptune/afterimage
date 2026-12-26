// Pass 3D: Active Second-Film Release Advisor (1-ms Contact-Targeted vs shipping tellsMost vs fixed 50%).
// Uses strictly observable Demo-1 fit + user clicks. Candidate Demo-2 release fractions are
// strictly disjoint from evaluation start queries {0.35, 0.65, 0.80}!
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond, tellsMost } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { verifyDualClipFusion } from './safe_second_fit.mjs'

await initPhysics()

const T_HZ = 60, T_HORIZON = 4.0, T_STEPS = 241
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const W = 640, H = 400
// Disjoint from eval starts {0.35, 0.65, 0.80}!
const CAND_FRACS = [0.20, 0.30, 0.45, 0.50, 0.58, 0.72]

function matchPlanks(got, plankEnds) {
  const { course } = got
  const w0 = changeCourse(got).course.world
  const tops = w0.surfaces.map(s => topOf(course, s))
  const at = p => p.map(v => v - 0.5)
  return plankEnds.map(([a, b]) => {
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
}

function makeQueryChange(got, same, added, q) {
  const { course } = got
  const w0 = changeCourse(got, { added }).course.world
  const tops = changeCourse(got).course.world.surfaces.map(s => topOf(course, s))
  if (q.kind === 'start') {
    const ss = w0.surfaces[course.model.start.on ?? 0]
    const sv = (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1]
    return { added, at: sv }
  }
  const k = same[q.plank_idx]
  if (k === null) return null
  const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const to = { a: go(mine.a), b: go(mine.b) }
  return k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
}

function rolloutUv(got, ch) {
  const now = changeCourse(got, ch).course
  const T_frames = T_GRID.map(t => t * got.course.rate)
  const ran = run(now.world, now.begin, T_frames)
  const nFit = got.course.model.S.length
  const untouchedSurfs = [...new Set(
    ran.events
      .filter(e => e.kind === 'hit' && (e.on >= nFit || (got.course.model.S[e.on]?.rolled === 0 && got.course.model.S[e.on]?.bounced === 0)))
      .map(e => e.on)
  )]
  return {
    uv: ran.at.map(([x, y]) => [x + 0.5, y + 0.5]),
    untouched_surfs: untouchedSurfs,
    nom_hit_untouched: untouchedSurfs.length > 0,
  }
}

function processCourseAdvisor(obs, bgBytes) {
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
  const at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match)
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

  // Step 1: Roll out all 6 counterfactual queries under Demo 1 to find flagged queries & uncertain surface set U_c
  const baseQueries = []
  const Uset = new Set()
  const chList = []
  for (const q of obs.queries) {
    const ch = makeQueryChange(got, same, added, q)
    chList.push(ch)
    if (!ch) { baseQueries.push({ qid: q.qid, ok: false }); continue }
    const r1 = rolloutUv(got, ch)
    for (const u of r1.untouched_surfs) Uset.add(u)
    baseQueries.push({ qid: q.qid, ok: true, uv1: r1.uv, nom_hit_untouched: r1.nom_hit_untouched, untouched_surfs: r1.untouched_surfs })
  }

  if (Uset.size === 0) {
    return { fit_ok: true, any_flagged: false, queries: baseQueries }
  }

  // Step 2: 1-ms Active Contact-Targeted Advisor over CAND_FRACS (strictly observable!)
  const tAdv = performance.now()
  const baseCourse = changeCourse(got, { added }).course
  const baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0
  const ss = baseW.surfaces[startOn]
  // Note: `up` in SETUP.run is measured UP from lower end of plank 0.
  // In course-run.js, lower end has larger y (downward image axis).
  const lowerAtB = ss.b[1] >= ss.a[1]
  const fracToS = frac => lowerAtB ? (1 - frac) * ss.long : frac * ss.long
  const d1Frac = lowerAtB ? (1 - baseCourse.begin.s / Math.max(1, ss.long)) : (baseCourse.begin.s / Math.max(1, ss.long))
  const T_frames = T_GRID.map(t => t * course.rate)

  let bestAdv = null
  const candDiag = []
  for (const frac of CAND_FRACS) {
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
    candDiag.push({ frac, hit_u_count: hitU.size, score: Number(score.toFixed(3)) })
    if (!bestAdv || score > bestAdv.score) bestAdv = { frac, score, hit_u_count: hitU.size }
  }
  const advMs = performance.now() - tAdv

  // Step 3: Shipping tellsMost() over the same disjoint candidate starts (measuring accuracy + speed!)
  const tTM = performance.now()
  let bestTMFrac = 0.50
  try {
    const startsS = CAND_FRACS.map(f => Math.max(2, Math.min(ss.long - 2, fracToS(f))))
    const tm = tellsMost(got, startsS, { added, seconds: 3.0 })
    let bestL = Infinity
    tm.list.forEach((item, idx) => {
      if (Number.isFinite(item.left) && item.left < bestL) {
        bestL = item.left
        bestTMFrac = CAND_FRACS[idx]
      }
    })
  } catch { bestTMFrac = 0.50 }
  const tmMs = performance.now() - tTM

  // Step 4: Evaluate fusion with Demo 2 from (a) fixed 0.50, (b) bestAdv.frac, (c) bestTMFrac!
  const evalDemo2Frac = frac => {
    const pts2 = obs.demo2_by_frac[String(frac)]
    if (!pts2) return { leg_ok: false, str_ok: false, uvs_leg: null, uvs_str: null }
    let gLeg = null, gStr = null, gate = null
    try {
      const cand = learnSecond(got, pts2, obs.fps, { added, draws: 10 })
      if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
      gate = verifyDualClipFusion(got, cand)
      if (gate.accepted) gStr = cand
    } catch {}
    const rollAll = g2 => {
      if (!g2) return null
      const s2 = matchPlanks(g2, obs.plank_ends_for_match)
      return obs.queries.map(q => {
        const ch2 = makeQueryChange(g2, s2, [], q)
        if (!ch2) return null
        try { return rolloutUv(g2, ch2).uv } catch { return null }
      })
    }
    return {
      frac,
      leg_ok: Boolean(gLeg),
      str_ok: Boolean(gStr),
      gate_reason: gate?.reason ?? null,
      uvs_leg: rollAll(gLeg),
      uvs_str: rollAll(gStr),
    }
  }

  const res50 = evalDemo2Frac(0.50)
  const resAdv = bestAdv.frac === 0.50 ? res50 : evalDemo2Frac(bestAdv.frac)
  const resTM = bestTMFrac === 0.50 ? res50 : (bestTMFrac === bestAdv.frac ? resAdv : evalDemo2Frac(bestTMFrac))

  // Human-readable prompt recommendation (matching product vision!)
  const uNames = [...Uset].map(k => baseW.surfaces[k]?.long > W ? 'the floor/table' : `plank ${k + 1}`)
  const adviceText = `Uncertain about ${uNames.join(' and ')} (not observed in Demo 1). Release the ball from ${Math.round(bestAdv.frac * 100)}% up the first ramp to test it.`

  return {
    fit_ok: true,
    any_flagged: true,
    u_count: Uset.size,
    advice_text: adviceText,
    adv_frac: bestAdv.frac,
    adv_hit_u: bestAdv.hit_u_count,
    adv_ms: advMs,
    tm_frac: bestTMFrac,
    tm_ms: tmMs,
    cand_diag: candDiag,
    queries: baseQueries,
    f2_50: res50,
    f2_adv: resAdv,
    f2_tm: resTM,
  }
}

const [batchDir] = process.argv.slice(2)
if (batchDir) {
  const manifest = JSON.parse(readFileSync(`${batchDir}/obs_manifest.json`, 'utf8'))
  const results = manifest.map(item => {
    const obs = JSON.parse(readFileSync(`${batchDir}/${item.obs_file}`, 'utf8'))
    const bg = new Uint8ClampedArray(readFileSync(`${batchDir}/${item.bg_file}`))
    return { id: item.id, ...processCourseAdvisor(obs, bg) }
  })
  writeFileSync(`${batchDir}/advisor_out.json`, JSON.stringify(results))
  console.log(`js_active_advisor processed ${results.length} courses`)
}
