"""Pass 6E: Real Tracked H.264 Video Validation (`mcp/film.mjs readFilm()`) of the
cal-Locked Two-Part Epistemic Uncertainty Selector (`nom_hit_untouched OR max_ens_spread > 0.045 m`)
on 16 rendered H.264 courses (`60012..60027`, 96 queries) — directly testing whether
`max_ens_spread > 45 mm` rescues real-tracker failure courses like `seed=60023` that
`binary_nom_hit_untouched` missed!
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass3c_combined_eval import clustered_ci
from sim_courses import SETUP, course_id, make_view, render_h264_clip, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
TAU_CAL_M = 0.045

JS_H264_TWO_PART = r"""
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
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const TAU_CAL_M = 0.045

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
function rolloutWithSpread(got, ch) {
  const { course } = got, px = course.px, T_frames = T_GRID.map(t => t * course.rate)
  const now = changeCourse(got, ch).course, ran = run(now.world, now.begin, T_frames)
  const nFit = course.model.S.length
  const unt = ran.events.some(e => e.kind === 'hit' && (e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0)))
  const altPaths = []
  for (const zAlt of (course.ways ?? [])) {
    try {
      const cAlt = changeCourse({ ...got, course: { ...course, z: zAlt } }, ch).course
      const pAlt = run(cAlt.world, cAlt.begin, T_frames).at
      if (pAlt.length === T_STEPS) altPaths.push(pAlt)
    } catch {}
  }
  let maxSpreadM = 0.0
  for (let i = 0; i < T_STEPS; i++) {
    const p = ran.at[i], u = p[0] + 0.5, v = p[1] + 0.5
    if (u < 4 || u > W - 4 || v > H - 4) continue
    if (altPaths.length > 0) {
      const dists = altPaths.map(q => Math.hypot((q[i][0] - p[0]) / px, (q[i][1] - p[1]) / px)).sort((a, b) => a - b)
      const p90 = Math.min(2.0, dists[Math.min(dists.length - 1, Math.floor(0.9 * dists.length))])
      if (p90 > maxSpreadM) maxSpreadM = p90
    }
  }
  return { uv: ran.at.map(([x, y]) => [x + 0.5, y + 0.5]), unt, maxSpreadM, twoPart: unt || maxSpreadM > TAU_CAL_M }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const f1 = await readFilm(`${dir}/${it.mp4_1}`)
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

  const q1 = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const r = rolloutWithSpread(got, ch)
    return { ok: true, uv1: r.uv, unt: r.unt, max_spread_m: r.maxSpreadM, two_part: r.twoPart }
  })

  const f2 = await readFilm(`${dir}/${it.mp4_2}`)
  let gLeg = null, gStr = null
  try {
    const cand = learnSecond(got, f2.points, f2.fps, { added, draws: 12 })
    if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
    if (verifyDualClipFusion(got, cand).accepted) gStr = cand
  } catch {}
  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, obs.plank_ends_for_match)
    return obs.queries.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try { const nw = changeCourse(g2, ch2).course; return run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
    })
  }
  out.push({ id: it.id, fit_ok: true, leg_ok: Boolean(gLeg), str_ok: Boolean(gStr), queries: q1, uvs_leg: roll2(gLeg), uvs_str: roll2(gStr) })
  console.log(`  H264 seed=${it.id} fit_ok=true str_ok=${Boolean(gStr)} bin_flags=${q1.filter(x=>x.unt).length} two_flags=${q1.filter(x=>x.two_part).length} max_es=${Math.max(...q1.map(x=>x.max_spread_m||0)).toFixed(3)}m`)
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=60012)
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()

    seeds = list(range(args.start, args.start + args.n))
    tmp_dir = tempfile.mkdtemp(prefix="neon_p6e_h264_")
    js_path = os.path.join(HERE, "_tmp_p6e_h264.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_H264_TWO_PART)
        man = []
        tgts = {}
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
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            mp4_1, mp4_2 = f"c{idx}_d1.mp4", f"c{idx}_d2.mp4"
            render_h264_clip(os.path.join(tmp_dir, mp4_1), c, see, t1, clip_seed=seed * 10 + (101 if perturbed else 1))
            render_h264_clip(os.path.join(tmp_dir, mp4_2), c, see, t2, clip_seed=seed * 10 + (202 if perturbed else 2))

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
            tgts[seed] = {"scale": scale, "queries": q_tgt}
            man.append({"id": seed, "mp4_1": mp4_1, "mp4_2": mp4_2, "obs_file": obs_f})

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = {r["id"]: r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        N = len(seeds) * 6
        cidx = np.arange(N) // 6
        f1 = np.zeros(N, bool); f2s = np.zeros(N, bool); f2l = np.zeros(N, bool)
        mb = np.zeros(N, bool); mt = np.zeros(N, bool)
        per_c = []
        for ci, s in enumerate(seeds):
            r = rows[s]; t = tgts[s]; sc = float(t["scale"])
            c_f1 = c_f2s = c_bf = c_tf = 0
            c_es = 0.0
            if r.get("fit_ok"):
                for qi in range(6):
                    gi = ci * 6 + qi; jq = r["queries"][qi]
                    if not jq.get("ok"): continue
                    uv_t, vis = t["queries"][qi]["uv_true"], t["queries"][qi]["vis_true"]
                    p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
                    ps = score_uv_path(np.array(r["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (r["uvs_str"] and r["uvs_str"][qi] is not None) else p1
                    pl = score_uv_path(np.array(r["uvs_leg"][qi], float), uv_t, vis, sc)["all_30mm"] if (r["uvs_leg"] and r["uvs_leg"][qi] is not None) else p1
                    f1[gi], f2s[gi], f2l[gi] = p1, ps, pl
                    mb[gi], mt[gi] = bool(jq["unt"]), bool(jq["two_part"])
                    c_f1 += int(p1); c_f2s += int(ps); c_bf += int(mb[gi]); c_tf += int(mt[gi])
                    c_es = max(c_es, float(jq["max_spread_m"]))
            per_c.append({"seed": s, "fit_ok": bool(r.get("fit_ok")), "str_ok": bool(r.get("str_ok")),
                          "f1_pass": c_f1, "f2s_pass": c_f2s, "bin_flags": c_bf, "two_flags": c_tf, "max_spread_m": round(c_es, 4)})

        out = {"seeds": seeds, "n_courses": len(seeds), "total_q": N, "tau_cal_m": TAU_CAL_M, "wall_s": round(time.perf_counter() - t0, 1), "results": {}, "per_course": per_c}
        print(f"\n=== Pass 6E: H.264 Video ({args.start}..{args.start+args.n-1}, {N}q) Two-Part Uncertainty Selector (tau=45mm) ===", flush=True)
        for nm, vec, asks in [
            ("always_one", f1, np.zeros(N, bool)),
            ("always_two_strict", f2s, np.ones(N, bool)),
            ("always_two_legacy", f2l, np.ones(N, bool)),
            ("binary_untouched_strict", np.where(mb, f2s, f1), mb),
            ("two_part_uncertainty_strict", np.where(mt, f2s, f1), mt),
        ]:
            d = {
                "correct": int(vec.sum()), "all30": round(float(vec.mean()), 4),
                "asked_q": int(asks.sum()), "saved_second_pct": round(100.0 * (1.0 - asks.mean()), 2),
                "rescued": int(((~f1) & vec).sum()), "broken": int((f1 & (~vec)).sum()),
                "vs_f1": clustered_ci(vec, f1, cidx), "vs_f2s": clustered_ci(vec, f2s, cidx),
            }
            out["results"][nm] = d
            print(f"  {nm:28s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) ask={d['asked_q']:3d} (save2={d['saved_second_pct']:5.1f}%) +{d['rescued']:2d}/-{d['broken']:2d} | vs_f2s={d['vs_f2s']['diff_pp']:+5.2f}pp", flush=True)
        json.dump(out, open(os.path.join(OUT_DIR, f"pass6e_h264_two_part_{args.start}_{args.n}c.json"), "w"), indent=2)
    finally:
        if os.path.exists(js_path): os.remove(js_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
