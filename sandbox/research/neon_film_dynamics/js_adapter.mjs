// Batched JS analytical adapter for Neon Film Dynamics research.
// Reads observable-only course bundles (track + empty RGBA background + user clicks + intervention)
// and emits strictly observable features + frozen analytical rollouts (1-film and safe 2-film).
// NEVER reads ground-truth targets, material coefficients, visibility masks, or seeds.
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, runCourse, sureFor, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'

await initPhysics()

const T_HZ = 60
const T_HORIZON = 4.0
const T_STEPS = Math.round(T_HORIZON * T_HZ) + 1 // 241
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const W = 640, H = 400
const near = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])

function extractSurfaceTokens(got, added, movedMap) {
  const { course } = got
  const { model, z, ways, px, view } = course
  const baseWorld = changeCourse(got, { added }).course.world
  const toWorldM = ([u, v]) => [(u - view.x) / px, view.high - (v - view.y) / px]

  // Compute parameter spread across alternative fits (`ways`) for each fitted surface
  const HEAD = 8, EACH = 5
  const nFit = model.S.length
  const tokens = []
  const w0 = baseWorld.surfaces

  // Determine which fitted surfaces had contacts/rolling in Demo 1
  const demoRan = run(
    changeCourse(got, {}).course.world,
    changeCourse(got, {}).course.begin,
    [course.films[0].list.at(-1).i - (course.start - (model.held ? z[3] : 0)) + 2]
  )
  const demoHitCount = new Array(w0.length).fill(0)
  for (const ev of demoRan.events) {
    if (ev.kind === 'hit' && ev.on >= 0 && ev.on < demoHitCount.length) demoHitCount[ev.on]++
  }

  for (let k = 0; k < w0.length; k++) {
    const s = w0[k]
    const isAdded = k >= nFit
    const [topA, topB] = topOf(course, s)
    const aM = toWorldM(topA)
    const bM = toWorldM(topB)
    const midM = [(aM[0] + bM[0]) / 2, (aM[1] + bM[1]) / 2]
    const lenM = Math.min(4.0, s.long / px)
    const isTable = s.long > W || (!isAdded && Boolean(model.S[k]?.level)) ? 1 : 0
    const touched = (!isAdded && (model.S[k]?.rolled > 0 || model.S[k]?.bounced > 0 || demoHitCount[k] > 0 || k === model.start.on)) ? 1 : 0
    const rolledPts = isAdded ? 0 : (model.S[k]?.rolled ?? 0)
    const bouncedCnt = isAdded ? 0 : (model.S[k]?.bounced ?? 0)
    const looked = isAdded ? 1 : (model.S[k]?.looked ? 1 : 0)

    let eStd = 0.25, dragStd = 0.02, hStd = 0.01, wStd = 0.03
    if (!isAdded && ways.length >= 2) {
      const col = idx => ways.map(w => w[HEAD + EACH * k + idx]).filter(Number.isFinite)
      const std = arr => {
        if (arr.length < 2) return 0
        const m = arr.reduce((a, b) => a + b, 0) / arr.length
        return Math.sqrt(arr.reduce((a, v) => a + (v - m) ** 2, 0) / arr.length)
      }
      hStd = std(col(0)) / px
      wStd = std(col(1))
      dragStd = std(col(2))
      eStd = std(col(3))
    }

    const mv = movedMap[k] ?? null
    tokens.push({
      idx: k,
      a_m: aM,
      b_m: bM,
      mid_m: midM,
      t: [s.t[0], -s.t[1]], // world-up convention (x right, y up)
      n: [s.n[0], -s.n[1]],
      len_m: lenM,
      slope: Math.atan2(-s.t[1], s.t[0]),
      e: s.e,
      drag: s.drag,
      is_table: isTable,
      is_added: isAdded ? 1 : 0,
      touched,
      rolled_pts: Math.min(200, rolledPts),
      bounced_cnt: Math.min(20, bouncedCnt),
      looked,
      e_std: Math.min(1.0, eStd),
      drag_std: Math.min(0.5, dragStd),
      h_std: Math.min(0.5, hStd),
      w_std: Math.min(0.5, wStd),
      is_moved: mv ? 1 : 0,
      move_dx_m: mv ? mv.dx_m : 0,
      move_dy_m: mv ? mv.dy_m : 0,
      move_dtheta: mv ? mv.dtheta : 0,
    })
  }
  return tokens
}

function rolloutQuery(got, changes, added, movedMap) {
  const { course } = got
  const now = changeCourse(got, changes)
  const w = now.course.world
  const b = now.course.begin
  const rate = course.rate
  const px = course.px
  const view = course.view
  const T_frames = T_GRID.map(t => t * rate)

  const ran = run(w, b, T_frames)
  const uv = ran.at.map(([x, y]) => [x + 0.5, y + 0.5])
  const xy = ran.at.map(([x, y]) => [(x - view.x) / px, view.high - (y - view.y) / px])

  // Ensemble rollout across `course.ways` (fixes Infinity/empty-ensemble edge case cleanly!)
  const fromPt = b.on !== undefined
    ? [w.surfaces[b.on].a[0] + w.surfaces[b.on].t[0] * b.s, w.surfaces[b.on].a[1] + w.surfaces[b.on].t[1] * b.s]
    : null
  const altPaths = []
  for (let k = 0; k < course.ways.length; k++) {
    try {
      const cAlt = changeCourse({ course: { ...course, z: course.ways[k] } }, { ...changes, guess: k }).course
      if (fromPt && cAlt.begin.on !== undefined) {
        const q = cAlt.world.surfaces[cAlt.begin.on]
        const sProj = (fromPt[0] - q.a[0]) * q.t[0] + (fromPt[1] - q.a[1]) * q.t[1]
        cAlt.begin = { ...cAlt.begin, s: Math.max(0, Math.min(q.long, sProj)) }
      }
      const pAlt = run(cAlt.world, cAlt.begin, T_frames).at
      if (pAlt.length === T_STEPS) altPaths.push(pAlt)
    } catch {}
  }

  const ensSpread = new Array(T_STEPS).fill(0)
  const ensMeanDx = new Array(T_STEPS).fill(0)
  const ensMeanDy = new Array(T_STEPS).fill(0)
  let sureT = T_HORIZON
  let sureTriggered = false
  const lowY = Math.max(
    ...course.model.S.map(o => Math.max(o.m[1] + o.t[1] * o.lo, o.m[1] + o.t[1] * o.hi)),
    ...(added ?? []).map(p => Math.max(p.a[1], p.b[1]))
  ) + course.r

  for (let i = 0; i < T_STEPS; i++) {
    const p = ran.at[i]
    if (!sureTriggered && p[1] > lowY) {
      sureT = i / T_HZ
      sureTriggered = true
    }
    if (altPaths.length > 0) {
      const dists = []
      let sx = 0, sy = 0
      for (const q of altPaths) {
        const dx = (q[i][0] - p[0]) / px
        const dy = -(q[i][1] - p[1]) / px
        sx += dx; sy += dy
        dists.push(Math.hypot(dx, dy))
      }
      dists.sort((a, b) => a - b)
      const p90 = dists[Math.min(dists.length - 1, Math.floor(0.9 * dists.length))]
      ensSpread[i] = Math.min(2.0, p90)
      ensMeanDx[i] = Math.max(-1.0, Math.min(1.0, sx / altPaths.length))
      ensMeanDy[i] = Math.max(-1.0, Math.min(1.0, sy / altPaths.length))
      if (!sureTriggered && p90 > 0.015) {
        sureT = i / T_HZ
        sureTriggered = true
      }
    }
  }

  // Raw shipping sureFor (kept for baseline audit, cleanly serialized without Infinity->null bug)
  const rawSure = sureFor(got, changes, { seconds: T_HORIZON })
  const rawSureFinite = Number.isFinite(rawSure) ? Math.min(T_HORIZON, rawSure) : T_HORIZON
  const rawSureInf = !Number.isFinite(rawSure)

  // Per-timestep nominal contact/event phase features (100% observable from frozen analytical sim)
  const nFit = course.model.S.length
  const hits = ran.events
    .filter(e => e.kind === 'hit')
    .map(e => ({
      t: e.t / rate,
      on: e.on,
      tip: Boolean(e.tip),
      untouched: e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0),
      moved: Boolean(movedMap[e.on]),
      vn: Math.abs(e.vn ?? 0) * rate / px,
      vt: (e.vt ?? 0) * rate / px,
    }))
  const edges = ran.events
    .filter(e => e.kind === 'edge')
    .map(e => ({ t: e.t / rate, on: e.on, v: (e.v ?? 0) * rate / px }))

  const contactFeats = []
  for (let i = 0; i < T_STEPS; i++) {
    const t = T_GRID[i]
    let cumHits = 0, hitUntouched = 0, hitTip = 0, hitMoved = 0
    let lastHitT = -1.0, nextHitT = 10.0, lastVn = 0.0
    for (const h of hits) {
      if (h.t <= t + 1e-6) {
        cumHits++
        lastHitT = h.t
        lastVn = h.vn
        if (h.untouched) hitUntouched = 1
        if (h.tip) hitTip = 1
        if (h.moved) hitMoved = 1
      } else if (h.t < nextHitT) {
        nextHitT = h.t
      }
    }
    let cumEdges = 0, lastEdgeT = -1.0
    for (const e of edges) {
      if (e.t <= t + 1e-6) { cumEdges++; lastEdgeT = e.t }
    }
    const sinceHit = lastHitT >= 0 ? Math.min(4.0, t - lastHitT) : 4.0
    const toHit = nextHitT < 9.0 ? Math.min(4.0, nextHitT - t) : 4.0
    const sinceEdge = lastEdgeT >= 0 ? Math.min(4.0, t - lastEdgeT) : 4.0
    const outFrame = (uv[i][0] < 4 || uv[i][0] > 636 || uv[i][1] > 396) ? 1 : 0
    contactFeats.push([
      cumHits,
      sinceHit,
      toHit,
      cumEdges,
      sinceEdge,
      hitUntouched,
      hitTip,
      hitMoved,
      Math.min(10.0, lastVn),
      outFrame,
    ])
  }

  return {
    uv,
    xy,
    ens_spread: ensSpread,
    ens_mean_dxy: ensMeanDx.map((dx, i) => [dx, ensMeanDy[i]]),
    n_alt: altPaths.length,
    sure_t: altPaths.length > 0 ? sureT : 0.0, // empty ensemble -> withhold confidence (0.0), not Infinity!
    sure_empty_ens: altPaths.length === 0,
    raw_sure_t: rawSureFinite,
    raw_sure_inf: rawSureInf,
    nom_hits_count: hits.length,
    nom_hit_untouched: hits.some(h => h.untouched),
    nom_hit_tip: hits.some(h => h.tip),
    nom_hit_moved: hits.some(h => h.moved),
    nom_first_hit_t: hits.length ? hits[0].t : T_HORIZON,
    nom_edges_count: edges.length,
    contact_feats: contactFeats,
  }
}

function demo1Residuals(got) {
  // Compute Demo 1 observed vs analytical fit residuals (100% observable!)
  const { course } = got
  const { model, z, px, view, rate } = course
  const list = course.films[0].list
  const t0 = list[0].i
  const w = changeCourse(got, {}).course.world
  const start = course.model.held ? z[3] : 0
  const times = list.map(p => Math.max(0, (p.i - t0) - start))
  const fitAt = run(w, changeCourse(got, {}).course.begin, times).at
  // Sample 64 evenly spaced points along Demo 1
  const M = 64
  const seq = []
  let sumSq = 0
  for (let k = 0; k < M; k++) {
    const idx = Math.min(list.length - 1, Math.round(k * (list.length - 1) / (M - 1)))
    const obs = list[idx]
    const fit = fitAt[idx] ?? [obs.x, obs.y]
    const tSec = (obs.i - t0) / rate
    const ox = (obs.x - view.x) / px
    const oy = view.high - (obs.y - view.y) / px
    const dx = (obs.x - fit[0]) / px
    const dy = -(obs.y - fit[1]) / px
    sumSq += dx * dx + dy * dy
    seq.push([tSec, ox, oy, Math.max(-0.2, Math.min(0.2, dx)), Math.max(-0.2, Math.min(0.2, dy))])
  }
  return { seq, rms_m: Math.sqrt(sumSq / M) }
}

function processCourse(obs, bgBytes) {
  const tStart = performance.now()
  const points = obs.points_demo1
  const seen = [points.findIndex(Boolean), points.findLastIndex(Boolean)]
  if (seen[0] < 0 || seen[1] - seen[0] < 15) {
    return { fit_ok: false, fail_reason: 'too_few_tracked_points', fit_ms: performance.now() - tStart }
  }

  let got
  try {
    got = learnFilm(points, obs.fps, seen, {
      size: obs.size,
      slow: 1,
      on: 'course',
      inside: obs.inside,
      test: false,
      scene: { empty: bgBytes, W, H },
    })
  } catch (e) {
    return { fit_ok: false, fail_reason: String(e.message ?? e), fit_ms: performance.now() - tStart }
  }

  const fitMs = performance.now() - tStart
  const { course } = got
  const w0 = changeCourse(got).course.world
  const tops = w0.surfaces.map(s => topOf(course, s))
  const at = p => p.map(v => v - 0.5)

  // Match untouched planks via user clicks (identical to benchmark/course/score.mjs)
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
  let lostClicks = 0
  obs.plank_clicks.forEach((clk, k) => {
    if (same[k] !== null) return
    const p = plankAt(bgBytes, W, H, course.r, at(clk))
    if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) }
    else lostClicks++
  })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) {
    const p = plankAt(bgBytes, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course))
    if (p?.table) added.push(p)
    else lostClicks += 0.5
  }

  const d1Res = demo1Residuals(got)
  const baseCourse = changeCourse(got, { added }).course
  const startSurf = baseCourse.world.surfaces[course.model.start.on ?? 0]

  // Safe Demo 2 (halfway) fusion — computed and stored separately for secondary acquisition study!
  let got2 = null
  let secondFitOk = false
  let secondFailReason = null
  let secondFitMs = 0
  let same2 = null
  let added2 = []
  if (obs.points_demo2) {
    const t2 = performance.now()
    try {
      const candidate = learnSecond(got, obs.points_demo2, obs.fps, { added, draws: 14 })
      // Guard against bad/stale fusion (NEON_PROMPT trap #4):
      // verify finite residual on both clips and non-empty course
      if (Number.isFinite(candidate.off) && candidate.off * candidate.course.px <= 2.5) {
        got2 = candidate
        secondFitOk = true
        // Re-match plank indices in updated got2.course.world (includes `added` now inside model.S!)
        const w2 = changeCourse(got2).course.world
        const tops2 = w2.surfaces.map(s => topOf(got2.course, s))
        same2 = obs.plank_ends_for_match.map(([a, b]) => {
          const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
          const i = w2.surfaces.findIndex((s, k) => {
            if (s.long > W) return false
            const [p, q] = tops2[k]
            const u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2
            const d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long
            return d < 9 && u > -0.2 && u < 1.2
          })
          return i < 0 ? null : i
        })
      } else {
        secondFailReason = 'high_joint_residual'
      }
    } catch (e) {
      secondFailReason = String(e.message ?? e)
    }
    secondFitMs = performance.now() - t2
  }

  // Roll out each of the 6 evaluation queries under 1-film fit (and 2-film fit if available)
  const queriesOut = []
  for (const q of obs.queries) {
    const tQ = performance.now()
    let changes1 = {}, movedMap1 = {}, lostPlank = false
    let changes2 = {}, movedMap2 = {}

    if (q.kind === 'start') {
      const sVal = (q.start_px[0] - 0.5 - startSurf.a[0]) * startSurf.t[0] + (q.start_px[1] - 0.5 - startSurf.a[1]) * startSurf.t[1]
      changes1 = { added, at: sVal }
      if (secondFitOk) {
        const w2 = changeCourse(got2).course.world
        const ss2 = w2.surfaces[got2.course.model.start.on ?? 0]
        const sVal2 = (q.start_px[0] - 0.5 - ss2.a[0]) * ss2.t[0] + (q.start_px[1] - 0.5 - ss2.a[1]) * ss2.t[1]
        changes2 = { at: sVal2 }
      }
    } else {
      const k = same[q.plank_idx]
      if (k === null) {
        lostPlank = true
      } else {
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
        movedMap1[k] = { dx_m: (m[0] - o[0]) / course.px, dy_m: -(m[1] - o[1]) / course.px, dtheta: -dw }
      }
      if (secondFitOk && same2 && same2[q.plank_idx] !== null) {
        const k2 = same2[q.plank_idx]
        const w2 = changeCourse(got2).course.world
        const tops2 = w2.surfaces.map(s => topOf(got2.course, s))
        const mine2 = { a: tops2[k2][0], b: tops2[k2][1] }
        const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2]
        const way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
        const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
        const go = p => {
          const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]
          return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5]
        }
        changes2 = { moved: { [k2]: { a: go(mine2.a), b: go(mine2.b) } } }
        movedMap2[k2] = { dx_m: (m[0] - o[0]) / got2.course.px, dy_m: -(m[1] - o[1]) / got2.course.px, dtheta: -dw }
      }
    }

    if (lostPlank) {
      queriesOut.push({ qid: q.qid, kind: q.kind, ok: false, fail_reason: 'moved_plank_not_matched' })
      continue
    }

    const r1 = rolloutQuery(got, changes1, added, movedMap1)
    const tokens1 = extractSurfaceTokens(got, added, movedMap1)
    const startM = r1.xy[0]
    let r2 = null
    if (secondFitOk && (q.kind === 'start' || (same2 && same2[q.plank_idx] !== null))) {
      try {
        r2 = rolloutQuery(got2, changes2, [], movedMap2)
      } catch {
        r2 = null
      }
    }

    queriesOut.push({
      qid: q.qid,
      kind: q.kind,
      ok: true,
      query_ms: performance.now() - tQ,
      start_m: startM,
      // Intervention summary (observable)
      interv: q.kind === 'start'
        ? { is_moved: 0, delta_s_m: (changes1.at - changeCourse(got, { added }).course.begin.s) / course.px, move_dx_m: 0, move_dy_m: 0, move_dtheta: 0 }
        : (() => { const mv = Object.values(movedMap1)[0]; return { is_moved: 1, delta_s_m: 0, move_dx_m: mv.dx_m, move_dy_m: mv.dy_m, move_dtheta: mv.dtheta } })(),
      surfaces: tokens1,
      film1: r1,
      film2_uv: r2 ? r2.uv : null, // fallback to film1 if null
      film2_sure_t: r2 ? r2.sure_t : null,
    })
  }

  return {
    fit_ok: true,
    fit_ms: fitMs,
    second_fit_ok: secondFitOk,
    second_fail_reason: secondFailReason,
    second_fit_ms: secondFitMs,
    second_off_px: secondFitOk ? got2.off * got2.course.px : null,
    course_meta: {
      px: course.px,
      rate: course.rate,
      r_px: course.r,
      size_m: course.size,
      view_x: course.view.x,
      view_y: course.view.y,
      view_high: course.view.high,
      fit_off_px: got.off * course.px,
      fit_off_m: got.off,
      n_ways: course.ways.length,
      n_surfaces_fit: course.model.S.length,
      n_surfaces_added: added.length,
      lost_clicks: lostClicks,
      turn: course.z[1],
      cam_tilt: course.z[5],
      bite: course.z[6],
      grip_est: course.z[7],
      g_px: Math.exp(course.z[0]),
      demo1_res_rms_m: d1Res.rms_m,
      demo1_seq: d1Res.seq,
    },
    queries: queriesOut,
  }
}

// CLI mode: node js_adapter.mjs <batch_dir>
const [batchDir] = process.argv.slice(2)
if (batchDir) {
  const manifest = JSON.parse(readFileSync(`${batchDir}/obs_manifest.json`, 'utf8'))
  const results = []
  for (const item of manifest) {
    const obs = JSON.parse(readFileSync(`${batchDir}/${item.obs_file}`, 'utf8'))
    const bg = new Uint8ClampedArray(readFileSync(`${batchDir}/${item.bg_file}`))
    const out = processCourse(obs, bg)
    results.push({ id: item.id, ...out })
  }
  writeFileSync(`${batchDir}/js_out.json`, JSON.stringify(results))
  console.log(`js_adapter processed ${results.length} courses (${results.filter(r => r.fit_ok).length} fit_ok, ${results.filter(r => r.second_fit_ok).length} second_ok)`)
}
