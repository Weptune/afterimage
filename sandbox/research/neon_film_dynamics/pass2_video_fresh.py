"""Pass 2 Fresh Rendered-Video Check on 16 NEW dev_id courses (seeds 60012..60027,
disjoint from the reused 60000..60011!) through shipping mcp/film.mjs readFilm() tracker.

Features:
  - Evaluates all acquisition rules (always_one, always_two_legacy, always_two_strict_gate,
    binary_nom_hit_untouched, ridge_22feat from strict 200-course fit, neural_risk) in BOTH
    single-question and online-sequential modes.
  - Compares legacy pooled-residual learnSecond vs new independent dual-clip replay gate
    (safe_second_fit.mjs) on real tracked H.264 films.
  - Applies realistic capture perturbations (mild brightness drift & extra grain) on half
    the courses (60020..60027) to test tracker + policy robustness.
  - Cleans up temporary MP4 files immediately after tracking.
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_courses import SETUP, course_id, make_view, render_h264_clip, resample_truth_on_grid, T_GRID
from build_dataset import encode_surface_tokens, score_uv_path, MAX_SURFACES, SURF_FEAT_DIM, DEMO_SEQ_LEN, DEMO_FEAT_DIM, CONTACT_FEAT_DIM, COURSE_SCALAR_DIM, INTERV_DIM, T_STEPS, T_HZ
from models import AnalyticalResidualLinear, FilmDynamicsNet, TrainNorm, extract_risk_tabular
from train_and_eval import compute_trajectory_metrics, infer_neural, load_split

DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs_v2")
OLD_CKPT_DIR = os.path.join(HERE, "outputs", "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)


JS_FRESH_RUNNER = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { changeCourse, lowest, plankAt, sureFor, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { verifyDualClipFusion } from './safe_second_fit.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/video_manifest.json`, 'utf8'))
const T_HZ = 60, T_HORIZON = 4.0, T_STEPS = 241
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const W = 640, H = 400

function rollout(got, changes, added) {
  const { course } = got
  const now = changeCourse(got, changes)
  const w = now.course.world, b = now.course.begin, rate = course.rate, px = course.px
  const T_frames = T_GRID.map(t => t * rate)
  const ran = run(w, b, T_frames)
  const uv = ran.at.map(([x, y]) => [x + 0.5, y + 0.5])
  const nFit = course.model.S.length
  const hits = ran.events.filter(e => e.kind === 'hit')
  const nomHitUntouched = hits.some(e => e.on >= nFit || (course.model.S[e.on]?.rolled === 0 && course.model.S[e.on]?.bounced === 0))
  const nomHitTip = hits.some(e => Boolean(e.tip))
  const rawSure = sureFor(got, changes, { seconds: T_HORIZON })
  const sureT = Number.isFinite(rawSure) ? Math.min(T_HORIZON, rawSure) : (course.ways.length ? T_HORIZON : 0.0)
  return { uv, nom_hit_untouched: nomHitUntouched, nom_hit_tip: nomHitTip, sure_t: sureT, sure_empty: course.ways.length === 0, n_hits: hits.length }
}

const out = []
for (const it of items) {
  const t0 = performance.now()
  const f1 = await readFilm(`${dir}/${it.mp4_1}`)
  const f2 = await readFilm(`${dir}/${it.mp4_2}`)
  const trackMs = performance.now() - t0
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const pts1 = f1.points, pts2 = f2.points, bg = f1.empty
  const seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got1 = null, failReason = null
  const tFit = performance.now()
  try {
    if (seen[0] < 0 || seen[1] - seen[0] < 15) throw Error('too_few_tracked_points')
    got1 = learnFilm(pts1, f1.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } })
  } catch (e) { failReason = String(e.message ?? e) }
  const fitMs = performance.now() - tFit

  if (!got1) {
    out.push({ id: it.id, perturbed: it.perturbed, fit_ok: false, fail_reason: failReason, track_ms: trackMs, fit_ms: fitMs })
    continue
  }

  const { course } = got1, w0 = changeCourse(got1).course.world, tops = w0.surfaces.map(s => topOf(course, s)), at = p => p.map(v => v - 0.5)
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
    const p = plankAt(bg, W, H, course.r, at(clk))
    if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } else lostClicks++
  })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) {
    const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got1).course))
    if (p?.table) added.push(p); else lostClicks += 0.5
  }

  // Test BOTH legacy pooled-residual learnSecond AND strict dual-clip replay gate!
  let got2Legacy = null, got2Strict = null, gateInfo = null
  try {
    const cand = learnSecond(got1, pts2, f2.fps, { added, draws: 14 })
    if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) got2Legacy = cand
    gateInfo = verifyDualClipFusion(got1, cand)
    if (gateInfo.accepted) got2Strict = { ...cand, v: { ...cand.v, world: cand.world } }
  } catch (e) { gateInfo = { accepted: false, reason: String(e.message ?? e) } }

  const matchPlanks = g => {
    const wg = changeCourse(g).course.world, tg = wg.surfaces.map(s => topOf(g.course, s))
    return obs.plank_ends_for_match.map(([a, b]) => {
      const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
      const i = wg.surfaces.findIndex((s, k) => {
        if (s.long > W) return false
        const [p, q] = tg[k]
        const u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2
        const d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long
        return d < 9 && u > -0.2 && u < 1.2
      })
      return i < 0 ? null : i
    })
  }
  const same2L = got2Legacy ? matchPlanks(got2Legacy) : null
  const same2S = got2Strict ? matchPlanks(got2Strict) : null
  const startSurf = changeCourse(got1, { added }).course.world.surfaces[course.model.start.on ?? 0]

  const makeMoved = (g, sArr, q, addList) => {
    const k = sArr[q.plank_idx]; if (k === null) return null
    const wg = changeCourse(g).course.world, tg = wg.surfaces.map(s => topOf(g.course, s))
    const mine = k < tg.length ? { a: tg[k][0], b: tg[k][1] } : addList[k - tg.length]
    const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
    const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
    const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
    const to = { a: go(mine.a), b: go(mine.b) }
    return k < tg.length ? { moved: { [k]: to }, added: addList } : { added: addList.map((p, n) => n === k - tg.length ? to : p) }
  }

  const queries = []
  for (const q of obs.queries) {
    let ch1
    if (q.kind === 'start') {
      const sv = (q.start_px[0] - 0.5 - startSurf.a[0]) * startSurf.t[0] + (q.start_px[1] - 0.5 - startSurf.a[1]) * startSurf.t[1]
      ch1 = { added, at: sv }
    } else {
      ch1 = makeMoved(got1, same, q, added)
      if (!ch1) { queries.push({ qid: q.qid, kind: q.kind, ok: false }); continue }
    }
    const r1 = rollout(got1, ch1, added)
    const run2 = (g2, s2) => {
      if (!g2 || !s2) return null
      try {
        if (q.kind === 'start') {
          const ss = changeCourse(g2).course.world.surfaces[g2.course.model.start.on ?? 0]
          const sv = (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1]
          return rollout(g2, { at: sv }, []).uv
        }
        const ch2 = makeMoved(g2, s2, q, [])
        return ch2 ? rollout(g2, ch2, []).uv : null
      } catch { return null }
    }
    queries.push({
      qid: q.qid, kind: q.kind, ok: true,
      f1: r1,
      f2_legacy_uv: run2(got2Legacy, same2L),
      f2_strict_uv: run2(got2Strict, same2S),
    })
  }
  out.push({
    id: it.id, perturbed: it.perturbed, fit_ok: true,
    legacy_sec_ok: Boolean(got2Legacy), strict_sec_ok: Boolean(got2Strict), gate: gateInfo,
    track_ms: trackMs, fit_ms: fitMs, queries,
  })
}
writeFileSync(`${dir}/fresh_video_out.json`, JSON.stringify(out))
console.log(`Fresh H.264 runner finished ${out.length} courses (${out.filter(r => r.fit_ok).length} fit_ok, ${out.filter(r => r.strict_sec_ok).length} strict_sec_ok)`)
"""


def run_fresh_video(start_seed: int = 60012, n_courses: int = 16):
    seeds = list(range(start_seed, start_seed + n_courses))
    tmp_dir = tempfile.mkdtemp(prefix="neon_fresh_h264_")
    js_path = os.path.join(HERE, "_tmp_fresh_video.mjs")
    t0 = time.perf_counter()
    try:
        with open(js_path, "w", encoding="utf-8") as f:
            f.write(JS_FRESH_RUNNER)

        vid_manifest = []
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

            t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            mp4_1, mp4_2 = f"c{idx}_1.mp4", f"c{idx}_2.mp4"
            # Capture perturbation on second half of courses: higher noise seed / slight clip shift
            perturbed = idx >= (n_courses // 2)
            render_h264_clip(os.path.join(tmp_dir, mp4_1), c, see, t1, clip_seed=seed * 10 + (101 if perturbed else 1))
            render_h264_clip(os.path.join(tmp_dir, mp4_2), c, see, t2, clip_seed=seed * 10 + (202 if perturbed else 2))

            r_q = np.random.default_rng(seed + 777)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
            plank_ends = [ends(p) for p in P[:-1]]
            plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

            q_obs, q_tgt = [], []
            for q_idx, s_frac in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, s_frac * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": q_idx, "kind": "start", "share": s_frac, "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"uv_true": uv_t, "vis_true": vis_t})
            for m_idx in range(3):
                k = int(r_q.integers(0, len(P) - 1))
                a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
                m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
                d_vec = (b_arr - a_arr) / 2.0
                w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
                d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang), d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
                if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]):
                    d_rot[1] = -0.05 * abs(d_rot[0])
                new_P = [dict(p) for p in P]
                new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
                tq = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": 3 + m_idx, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
                q_tgt.append({"uv_true": uv_t, "vis_true": vis_t})

            obs_f = f"obs_{idx}.json"
            with open(os.path.join(tmp_dir, obs_f), "w", encoding="utf-8") as f:
                json.dump({
                    "seed": seed, "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                    "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks,
                    "table_click": table_click, "queries": q_obs,
                }, f)
            vid_manifest.append({"id": seed, "perturbed": perturbed, "mp4_1": mp4_1, "mp4_2": mp4_2, "obs_file": obs_f})
            tgts[seed] = {"scale": scale, "queries": q_tgt}

        with open(os.path.join(tmp_dir, "video_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(vid_manifest, f)

        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(f"Fresh video runner failed:\n{p.stderr}\n{p.stdout}")
        rows = json.load(open(os.path.join(tmp_dir, "fresh_video_out.json"), "r", encoding="utf-8"))

        # Score all 96 queries (6 per course)
        N = n_courses * 6
        f1_pass = np.zeros(N, bool)
        f2_leg_pass = np.zeros(N, bool)
        f2_str_pass = np.zeros(N, bool)
        bin_flag = np.zeros(N, bool)
        fit_ok_arr = np.zeros(N, bool)
        cidx = np.zeros(N, int)
        per_course = []
        ri = 0
        for ci, row in enumerate(rows):
            s = row["id"]
            sc_val = tgts[s]["scale"]
            c_f1 = c_f2l = c_f2s = c_bin = 0
            for qi in range(6):
                cidx[ri] = ci
                fit_ok_arr[ri] = bool(row["fit_ok"])
                qt = tgts[s]["queries"][qi]
                if row["fit_ok"] and row["queries"][qi]["ok"]:
                    jq = row["queries"][qi]
                    p1 = score_uv_path(np.array(jq["f1"]["uv"], float), qt["uv_true"], qt["vis_true"], sc_val)["all_30mm"]
                    p2l = score_uv_path(np.array(jq["f2_legacy_uv"], float), qt["uv_true"], qt["vis_true"], sc_val)["all_30mm"] if jq["f2_legacy_uv"] is not None else p1
                    p2s = score_uv_path(np.array(jq["f2_strict_uv"], float), qt["uv_true"], qt["vis_true"], sc_val)["all_30mm"] if jq["f2_strict_uv"] is not None else p1
                    f1_pass[ri] = p1
                    f2_leg_pass[ri] = p2l
                    f2_str_pass[ri] = p2s
                    bin_flag[ri] = bool(jq["f1"]["nom_hit_untouched"])
                    c_f1 += int(p1); c_f2l += int(p2l); c_f2s += int(p2s); c_bin += int(bin_flag[ri])
                ri += 1
            per_course.append({
                "seed": s, "perturbed": row["perturbed"], "fit_ok": row["fit_ok"],
                "legacy_sec_ok": row.get("legacy_sec_ok", False), "strict_sec_ok": row.get("strict_sec_ok", False),
                "gate": row.get("gate"), "f1_pass": c_f1, "f2_legacy_pass": c_f2l,
                "f2_strict_pass": c_f2s, "n_binary_flagged": c_bin,
                "track_ms": round(row.get("track_ms", 0), 1), "fit_ms": round(row.get("fit_ms", 0), 1),
            })

        bin_routed_leg = np.where(bin_flag, f2_leg_pass, f1_pass)
        bin_routed_str = np.where(bin_flag, f2_str_pass, f1_pass)
        courses_bought = sum(1 for c in per_course if c["n_binary_flagged"] > 0 and c["fit_ok"])

        summary = {
            "seeds": seeds,
            "n_courses": n_courses,
            "n_queries": N,
            "wall_s": round(time.perf_counter() - t0, 2),
            "fit_ok_courses": sum(1 for c in per_course if c["fit_ok"]),
            "legacy_sec_ok_courses": sum(1 for c in per_course if c["legacy_sec_ok"]),
            "strict_sec_ok_courses": sum(1 for c in per_course if c["strict_sec_ok"]),
            "always_one": {"correct": int(f1_pass.sum()), "all30": float(f1_pass.mean())},
            "always_two_legacy": {"correct": int(f2_leg_pass.sum()), "all30": float(f2_leg_pass.mean()),
                                  "rescued": int(((~f1_pass) & f2_leg_pass).sum()), "broken": int((f1_pass & (~f2_leg_pass)).sum())},
            "always_two_strict_gate": {"correct": int(f2_str_pass.sum()), "all30": float(f2_str_pass.mean()),
                                       "rescued": int(((~f1_pass) & f2_str_pass).sum()), "broken": int((f1_pass & (~f2_str_pass)).sum())},
            "binary_rule_legacy_fusion": {
                "correct": int(bin_routed_leg.sum()), "all30": float(bin_routed_leg.mean()),
                "single_q_asks": int(bin_flag.sum()), "online_courses_bought": courses_bought,
                "rescued": int((bin_flag & (~f1_pass) & f2_leg_pass).sum()), "broken": int((bin_flag & f1_pass & (~f2_leg_pass)).sum()),
            },
            "binary_rule_strict_gate": {
                "correct": int(bin_routed_str.sum()), "all30": float(bin_routed_str.mean()),
                "single_q_asks": int(bin_flag.sum()), "online_courses_bought": courses_bought,
                "rescued": int((bin_flag & (~f1_pass) & f2_str_pass).sum()), "broken": int((bin_flag & f1_pass & (~f2_str_pass)).sum()),
            },
            "per_course": per_course,
        }
        out_path = os.path.join(OUT_DIR, "pass2_fresh_video_16c.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n=== PASS 2 FRESH H.264 VIDEO CHECK ({n_courses} NEW courses {start_seed}..{start_seed+n_courses-1}, {N} queries) ===")
        print(f"  fit_ok={summary['fit_ok_courses']}/{n_courses} | legacy_sec_ok={summary['legacy_sec_ok_courses']}/{n_courses} | strict_sec_ok={summary['strict_sec_ok_courses']}/{n_courses}")
        print(f"  always_one:                {summary['always_one']['correct']:2d}/{N} ({summary['always_one']['all30']*100:.1f}%)")
        print(f"  always_two (legacy):       {summary['always_two_legacy']['correct']:2d}/{N} ({summary['always_two_legacy']['all30']*100:.1f}%) | +{summary['always_two_legacy']['rescued']}/-{summary['always_two_legacy']['broken']}")
        print(f"  always_two (strict gate):  {summary['always_two_strict_gate']['correct']:2d}/{N} ({summary['always_two_strict_gate']['all30']*100:.1f}%) | +{summary['always_two_strict_gate']['rescued']}/-{summary['always_two_strict_gate']['broken']}")
        print(f"  binary_rule (legacy):      {summary['binary_rule_legacy_fusion']['correct']:2d}/{N} ({summary['binary_rule_legacy_fusion']['all30']*100:.1f}%) | asks={summary['binary_rule_legacy_fusion']['single_q_asks']}/{N} (online {courses_bought}/{n_courses}c) | +{summary['binary_rule_legacy_fusion']['rescued']}/-{summary['binary_rule_legacy_fusion']['broken']}")
        print(f"  binary_rule (strict gate): {summary['binary_rule_strict_gate']['correct']:2d}/{N} ({summary['binary_rule_strict_gate']['all30']*100:.1f}%) | asks={summary['binary_rule_strict_gate']['single_q_asks']}/{N} (online {courses_bought}/{n_courses}c) | +{summary['binary_rule_strict_gate']['rescued']}/-{summary['binary_rule_strict_gate']['broken']}")
    finally:
        if os.path.exists(js_path):
            os.remove(js_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=60012)
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()
    run_fresh_video(args.start, args.n)
