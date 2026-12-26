"""Pass 5B: Fresh 20-Course End-to-End H.264 Rendered Video Validation of the ENTIRE Winning Stack
(seeds 60028..60047, 120 queries — 100% DISJOINT from 60000..60011 AND 60012..60027!).

Every clip is rendered as H.264 MP4 and tracked through real shipping `mcp/film.mjs` `readFilm()`.
Evaluates end-to-end on real tracked H.264 video:
  1. always_one_frozen (shipping baseline)
  2. demo1_refit_v2 (1-film Demo-1 recovery, zero Demo 2!)
  3. always_two_fixed50 (legacy & strict dual-clip replay gate)
  4. binary_rule + fixed50 (strict gate)
  5. binary_rule + Safe-Range Query-Aware tellsMost (strict & legacy gate)
  6. FULL WINNING STACK: Demo-1 Refit v2 + Binary Rule + Safe-Range QA tellsMost + Strict Gate!
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass3c_combined_eval import clustered_ci
from sim_courses import SETUP, course_id, make_view, render_h264_clip, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
SAFE_FRACS = [0.30, 0.45, 0.50, 0.58, 0.72]

# Stage 1 Node script: track Demo 1 H.264, fit learnFilm, run Demo-1 Refit v2, and decide
# which Demo 2 release fraction (if any) Safe-Range QA tellsMost wants!
JS_STAGE1 = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { tellsMost } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { refineDemo1WithAdded } from './export_production/demo1_refit_v2.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/stage1_manifest.json`, 'utf8'))
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const SAFE_FRACS = [0.30, 0.45, 0.50, 0.58, 0.72]

function matchPlanks(got, plankEnds) {
  const { course } = got, w0 = changeCourse(got).course.world, tops = w0.surfaces.map(s => topOf(course, s)), at = p => p.map(v => v - 0.5)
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
  const { course } = got, w0 = changeCourse(got, { added }).course.world, tops = changeCourse(got).course.world.surfaces.map(s => topOf(course, s))
  if (q.kind === 'start') {
    const ss = w0.surfaces[course.model.start.on ?? 0]
    return { added, at: (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1] }
  }
  const k = same[q.plank_idx]; if (k === null) return null
  const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const to = { a: go(mine.a), b: go(mine.b) }
  return k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
}
function rolloutUv(got, ch) {
  const now = changeCourse(got, ch).course, T_frames = T_GRID.map(t => t * got.course.rate), ran = run(now.world, now.begin, T_frames)
  const nFit = got.course.model.S.length
  const unt = ran.events.some(e => e.kind === 'hit' && (e.on >= nFit || (got.course.model.S[e.on]?.rolled === 0 && got.course.model.S[e.on]?.bounced === 0)))
  return { uv: ran.at.map(([x, y]) => [x + 0.5, y + 0.5]), unt }
}

const out = []
for (const it of items) {
  const f1 = await readFilm(`${dir}/${it.mp4_1}`)
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const pts1 = f1.points, bg = f1.empty, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    if (seen[0] < 0 || seen[1] - seen[0] < 15) throw Error('few_pts')
    got = learnFilm(pts1, f1.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } })
  } catch {}
  if (!got) { out.push({ id: it.id, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const ref2 = refineDemo1WithAdded(got, pts1, added, { W })
  const sameR = ref2.accepted ? matchPlanks(ref2.got, obs.plank_ends_for_match) : null

  const baseCourse = changeCourse(got, { added }).course, baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0, ss = baseW.surfaces[startOn], lowerAtB = ss.b[1] >= ss.a[1]
  const fracToS = frac => lowerAtB ? (1 - frac) * ss.long : frac * ss.long
  const startsS = SAFE_FRACS.map(f => Math.max(2, Math.min(ss.long - 2, fracToS(f))))

  const baseQ = [], flaggedAsks = []
  for (const q of obs.queries) {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) { baseQ.push({ ok: false }); continue }
    const r1 = rolloutUv(got, ch)
    let uvRef2 = r1.uv
    if (ref2.accepted) {
      const chR = makeQueryChange(ref2.got, sameR, [], q)
      if (chR) { try { uvRef2 = rolloutUv(ref2.got, chR).uv } catch {} }
    }
    baseQ.push({ ok: true, uv1: r1.uv, uv_ref2: uvRef2, unt: r1.unt })
    if (r1.unt) {
      if (q.kind === 'start') flaggedAsks.push({ s: Math.max(0, Math.min(ss.long, ch.at)), changes: {} })
      else flaggedAsks.push({ s: baseCourse.begin.s, changes: ch.moved ? { moved: ch.moved } : {} })
    }
  }
  let tmFrac = 0.50
  if (flaggedAsks.length) {
    let bestL = Infinity
    try {
      const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: flaggedAsks })
      tm.list.forEach((x, idx) => { if (Number.isFinite(x.left) && x.left < bestL) { bestL = x.left; tmFrac = SAFE_FRACS[idx] } })
    } catch {}
  }
  // Save pts1 + added so Stage 2 doesn't re-track Demo 1!
  writeFileSync(`${dir}/d1_cache_${it.id}.json`, JSON.stringify({ fps: f1.fps, pts1, added }))
  out.push({ id: it.id, fit_ok: true, ref2_accepted: ref2.accepted, any_flagged: flaggedAsks.length > 0, tm_frac: tmFrac, queries: baseQ })
}
writeFileSync(`${dir}/stage1_out.json`, JSON.stringify(out))
console.log(`Stage1 tracked ${out.length} H.264 courses (${out.filter(r=>r.fit_ok).length} fit_ok, ${out.filter(r=>r.ref2_accepted).length} ref2_acc)`)
"""

JS_STAGE2 = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { verifyDualClipFusion } from './safe_second_fit.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/stage2_manifest.json`, 'utf8'))
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)

function matchPlanks(got, plankEnds) {
  const { course } = got, w0 = changeCourse(got).course.world, tops = w0.surfaces.map(s => topOf(course, s)), at = p => p.map(v => v - 0.5)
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
  const { course } = got, w0 = changeCourse(got, { added }).course.world, tops = changeCourse(got).course.world.surfaces.map(s => topOf(course, s))
  if (q.kind === 'start') {
    const ss = w0.surfaces[course.model.start.on ?? 0]
    return { added, at: (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1] }
  }
  const k = same[q.plank_idx]; if (k === null) return null
  const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const to = { a: go(mine.a), b: go(mine.b) }
  return k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
}
function rolloutUv(got, ch) {
  const now = changeCourse(got, ch).course, T_frames = T_GRID.map(t => t * got.course.rate)
  return run(now.world, now.begin, T_frames).at.map(([x, y]) => [x + 0.5, y + 0.5])
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const f1 = await readFilm(`${dir}/${it.mp4_1}`)
  const pts1 = f1.points, bg = f1.empty, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  const got = learnFilm(pts1, f1.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } })
  const d1c = JSON.parse(readFileSync(`${dir}/d1_cache_${it.id}.json`, 'utf8'))
  const added = d1c.added

  const runClip2 = async (mp4Name) => {
    if (!mp4Name) return { leg_ok: false, str_ok: false, uvs_leg: null, uvs_str: null }
    const f2 = await readFilm(`${dir}/${mp4Name}`)
    let gLeg = null, gStr = null
    try {
      const cand = learnSecond(got, f2.points, f2.fps, { added, draws: 12 })
      if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
      if (verifyDualClipFusion(got, cand).accepted) gStr = cand
    } catch {}
    const rollAll = g2 => {
      if (!g2) return null
      const s2 = matchPlanks(g2, obs.plank_ends_for_match)
      return obs.queries.map(q => { const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null; try { return rolloutUv(g2, ch2) } catch { return null } })
    }
    return { leg_ok: Boolean(gLeg), str_ok: Boolean(gStr), uvs_leg: rollAll(gLeg), uvs_str: rollAll(gStr) }
  }

  const r50 = await runClip2(it.mp4_50)
  const rTM = it.mp4_tm === it.mp4_50 ? r50 : await runClip2(it.mp4_tm)
  out.push({ id: it.id, r50, r_tm: rTM })
}
writeFileSync(`${dir}/stage2_out.json`, JSON.stringify(out))
console.log(`Stage2 evaluated ${out.length} H.264 Demo-2 fusions`)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=60028)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    seeds = list(range(args.start, args.start + args.n))
    tmp_dir = tempfile.mkdtemp(prefix="neon_p5_h264_")
    js1 = os.path.join(HERE, "_tmp_p5_s1.mjs")
    js2 = os.path.join(HERE, "_tmp_p5_s2.mjs")
    t0 = time.perf_counter()
    try:
        open(js1, "w", encoding="utf-8").write(JS_STAGE1)
        open(js2, "w", encoding="utf-8").write(JS_STAGE2)

        courses = {}
        tgts = {}
        s1_man = []
        for idx, seed in enumerate(seeds):
            c = course_id(seed)
            see = make_view(c)
            P = c["planks"]
            L0 = math.dist(P[0]["a"], P[0]["b"])
            share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

            perturbed = idx >= (len(seeds) // 2)
            t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            mp4_1 = f"c{idx}_d1.mp4"
            render_h264_clip(os.path.join(tmp_dir, mp4_1), c, see, t1, clip_seed=seed * 10 + (101 if perturbed else 1))

            r_q = np.random.default_rng(seed + 777)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
            plank_ends = [ends(p) for p in P[:-1]]
            plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": qi, "kind": "start", "share": sf, "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"uv_true": uv_t, "vis_true": vis_t})
            for mi in range(3):
                k = int(r_q.integers(0, len(P) - 1))
                a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
                m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
                d_vec = (b_arr - a_arr) / 2.0
                w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
                d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang), d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
                if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]): d_rot[1] = -0.05 * abs(d_rot[0])
                new_P = [dict(p) for p in P]
                new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
                tq = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": 3 + mi, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
                q_tgt.append({"uv_true": uv_t, "vis_true": vis_t})

            obs_f = f"obs_{idx}.json"
            json.dump({"seed": seed, "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                       "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs},
                      open(os.path.join(tmp_dir, obs_f), "w"))
            courses[seed] = (c, see, L0, perturbed, mp4_1, obs_f)
            tgts[seed] = {"scale": scale, "queries": q_tgt}
            s1_man.append({"id": seed, "mp4_1": mp4_1, "obs_file": obs_f})

        json.dump(s1_man, open(os.path.join(tmp_dir, "stage1_manifest.json"), "w"))
        p1 = subprocess.run(["node", js1, tmp_dir], capture_output=True, text=True, check=False)
        if p1.returncode != 0: raise RuntimeError(p1.stderr)
        print(p1.stdout.strip(), flush=True)
        s1_rows = {r["id"]: r for r in json.load(open(os.path.join(tmp_dir, "stage1_out.json")))}

        # Render ONLY the needed Demo-2 H.264 clips (fixed 0.50 for all fit_ok courses + tm_frac when flagged & != 0.50!)
        s2_man = []
        for idx, seed in enumerate(seeds):
            r1 = s1_rows[seed]
            if not r1["fit_ok"]: continue
            c, see, L0, perturbed, mp4_1, obs_f = courses[seed]
            t50 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            mp4_50 = f"c{idx}_d2_50.mp4"
            render_h264_clip(os.path.join(tmp_dir, mp4_50), c, see, t50, clip_seed=seed * 10 + (202 if perturbed else 2))
            mp4_tm = mp4_50
            if r1["any_flagged"] and abs(r1["tm_frac"] - 0.50) > 1e-6:
                ttm = SETUP.run(c, float(r1["tm_frac"]) * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                mp4_tm = f"c{idx}_d2_tm.mp4"
                render_h264_clip(os.path.join(tmp_dir, mp4_tm), c, see, ttm, clip_seed=seed * 10 + (303 if perturbed else 3))
            s2_man.append({"id": seed, "mp4_1": mp4_1, "obs_file": obs_f, "mp4_50": mp4_50, "mp4_tm": mp4_tm})

        json.dump(s2_man, open(os.path.join(tmp_dir, "stage2_manifest.json"), "w"))
        p2 = subprocess.run(["node", js2, tmp_dir], capture_output=True, text=True, check=False)
        if p2.returncode != 0: raise RuntimeError(p2.stderr)
        print(p2.stdout.strip(), flush=True)
        s2_rows = {r["id"]: r for r in json.load(open(os.path.join(tmp_dir, "stage2_out.json")))}

        N = len(seeds) * 6
        cidx = np.arange(N) // 6
        vecs = {k: np.zeros(N, bool) for k in (
            "always_one", "demo1_refit_v2", "always_two_leg", "always_two_str",
            "bin_50_str", "bin_qa_tm_str", "bin_qa_tm_leg", "full_stack_str"
        )}
        flag = np.zeros(N, bool)
        for ci, s in enumerate(seeds):
            r1 = s1_rows[s]; r2 = s2_rows.get(s); t = tgts[s]; sc = float(t["scale"])
            if not r1["fit_ok"]: continue
            for qi in range(6):
                gi = ci * 6 + qi; jq = r1["queries"][qi]
                if not jq["ok"]: continue
                uv_t, vis = t["queries"][qi]["uv_true"], t["queries"][qi]["vis_true"]
                p_1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
                p_r2 = score_uv_path(np.array(jq["uv_ref2"], float), uv_t, vis, sc)["all_30mm"]
                f50_l = score_uv_path(np.array(r2["r50"]["uvs_leg"][qi], float), uv_t, vis, sc)["all_30mm"] if (r2 and r2["r50"]["uvs_leg"] and r2["r50"]["uvs_leg"][qi] is not None) else p_1
                f50_s = score_uv_path(np.array(r2["r50"]["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (r2 and r2["r50"]["uvs_str"] and r2["r50"]["uvs_str"][qi] is not None) else p_1
                ftm_l = score_uv_path(np.array(r2["r_tm"]["uvs_leg"][qi], float), uv_t, vis, sc)["all_30mm"] if (r2 and r2["r_tm"]["uvs_leg"] and r2["r_tm"]["uvs_leg"][qi] is not None) else p_1
                ftm_s = score_uv_path(np.array(r2["r_tm"]["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (r2 and r2["r_tm"]["uvs_str"] and r2["r_tm"]["uvs_str"][qi] is not None) else p_1
                ftm_s_fb = score_uv_path(np.array(r2["r_tm"]["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (r2 and r2["r_tm"]["uvs_str"] and r2["r_tm"]["uvs_str"][qi] is not None) else p_r2

                flag[gi] = bool(jq["unt"])
                vecs["always_one"][gi] = p_1
                vecs["demo1_refit_v2"][gi] = p_r2
                vecs["always_two_leg"][gi] = f50_l
                vecs["always_two_str"][gi] = f50_s
                vecs["bin_50_str"][gi] = f50_s if flag[gi] else p_1
                vecs["bin_qa_tm_str"][gi] = ftm_s if flag[gi] else p_1
                vecs["bin_qa_tm_leg"][gi] = ftm_l if flag[gi] else p_1
                vecs["full_stack_str"][gi] = ftm_s_fb if flag[gi] else p_r2

        out = {
            "seeds": seeds, "n_courses": len(seeds), "total_q": N,
            "fit_ok_courses": sum(1 for r in s1_rows.values() if r["fit_ok"]),
            "ref2_accepted_courses": sum(1 for r in s1_rows.values() if r.get("ref2_accepted")),
            "asked_q": int(flag.sum()), "saved_second_q_pct": round(100.0 * (1.0 - flag.mean()), 2),
            "online_courses_bought": len(set(cidx[flag])),
            "wall_s": round(time.perf_counter() - t0, 1),
            "results": {},
        }
        print(f"\n=== PASS 5B: FRESH 20-COURSE H.264 WINNING STACK ({args.start}..{args.start+args.n-1}, {N}q, fit_ok={out['fit_ok_courses']}/{len(seeds)}, ref2_acc={out['ref2_accepted_courses']}, asks={out['asked_q']}/{N} [{out['online_courses_bought']}c]) ===", flush=True)
        for k, v in vecs.items():
            d = {"correct": int(v.sum()), "all30": round(float(v.mean()), 4),
                 "rescued": int(((~vecs["always_one"]) & v).sum()), "broken": int((vecs["always_one"] & (~v)).sum()),
                 "vs_f1": clustered_ci(v, vecs["always_one"], cidx)}
            out["results"][k] = d
            print(f"  {k:18s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) | +{d['rescued']}/-{d['broken']} | vs_f1={d['vs_f1']['diff_pp']:+5.2f}pp {d['vs_f1']['ci95_pp']}", flush=True)
        json.dump(out, open(os.path.join(OUT_DIR, "pass5b_fresh_h264_20c_winning_stack.json"), "w"), indent=2)
    finally:
        for p in (js1, js2):
            if os.path.exists(p): os.remove(p)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
