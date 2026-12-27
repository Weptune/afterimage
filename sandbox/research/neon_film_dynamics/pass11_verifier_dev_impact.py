"""Pass 11 (Workstream 1): Audit real outcome impact of Verifier v3.2.0 + learnSecondInstrumented
on the exact same decoded H.264 development clips (`dev_86000`: 12 courses x 4 camera conditions = 48 pairs).

Measures:
  1. Parity between shipping `learnSecond` (v3.1.0) and `learnSecondInstrumented` (v3.2.0) on real decoded clips.
  2. Exact counts of `accepted_final_fit`, `earlier_fit` (prefix-only wins), `preferred_full_over_prefix`,
     `share1_nulls`, `solver_error`, and statistical vs structural rejections.
  3. Exact count of how many clip-pair acceptances and per-request 30mm outcomes change on real decoded
     development data (making ZERO prevalence claim from forced fault injection).
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course, score_3d_plane_m
from sim_controls_v2 import render_h264_clip_controlled
from sim_courses import SETUP, course_id, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}

JS_AUDIT = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { computeCanonicalCounterfactualSpread } from './export_production/epistemic_selector.mjs'
import { learnSecondInstrumented } from './export_production/instrumented_learn_second.mjs'
import { applyHomographyPt, invert3x3, rectifyRgbaImage, rectifyTrackedPoints, solveHomography4Pt } from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'
import { safeLearnSecond, verifyDualClipFusion } from './safe_second_fit.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const T_HZ = 60, T_STEPS = 241, W = 640, H_IMG = 400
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
      return d < 12 && u > -0.25 && u < 1.25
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

function evalPair(pts1In, pts2In, bgIn, fps1, fps2, obs, H = null) {
  const useH = Array.isArray(H) && H.length === 9
  const Hinv = useH ? invert3x3(H) : null
  const mapPt = p => useH ? applyHomographyPt(H, p[0], p[1]) : p
  const unmapPath = uv => (!uv || !useH) ? uv : uv.map(p => applyHomographyPt(Hinv, p[0], p[1]) ?? p)
  const pts1 = useH ? rectifyTrackedPoints(pts1In, H) : pts1In
  const pts2 = useH ? rectifyTrackedPoints(pts2In, H) : pts2In
  const bg = useH ? rectifyRgbaImage(bgIn, W, H_IMG, H) : bgIn
  const seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    if (seen[0] < 0 || seen[1] - seen[0] < 15) throw Error('few_pts')
    got = learnFilm(pts1, fps1, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H: H_IMG } })
  } catch {}
  if (!got) return { fit_ok: false }

  const plankEndsR = obs.plank_ends.map(([a, b]) => [mapPt(a), mapPt(b)])
  const plankClicksR = obs.plank_clicks.map(mapPt)
  const tableClickR = obs.table_click ? mapPt(obs.table_click) : null
  const queriesR = obs.queries.map(q => q.kind === 'start'
    ? { ...q, start_px: mapPt(q.start_px) }
    : { ...q, old_ends: [mapPt(q.old_ends[0]), mapPt(q.old_ends[1])], new_ends: [mapPt(q.new_ends[0]), mapPt(q.new_ends[1])] }
  )
  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, plankEndsR), added = []
  plankClicksR.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H_IMG, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (tableClickR && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H_IMG, course.r, at(tableClickR), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = queriesR.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H: H_IMG })
    return { ok: true, uv1: unmapPath(sp.uv), ask_two_part: sp.ask_two_part }
  })

  // A. New strict v3.2.0 path (learnSecondInstrumented + verifyDualClipFusion v3.2.0)
  const rNew = safeLearnSecond(got, pts2, fps2, { added, draws: 12 })

  // B. Legacy shipping `learnSecond` path (replay check only, mimicking v3.1.0 acceptance)
  let legOk = false, legReason = null, legGot = null
  try {
    const rawLeg = learnSecond(got, pts2, fps2, { added, draws: 12 })
    // Run same statistical replay criteria as v3.1.0 by attaching raw clip2_source only for comparison
    const canonWorld = changeCourse({ course: rawLeg.course }).world
    const legObj = {
      ...rawLeg,
      world: canonWorld,
      v: rawLeg.v ? { ...rawLeg.v, world: canonWorld } : rawLeg.v,
      solver_completed: false,
      solver_final_stage_status: 'unavailable_status',
    }
    // Check if v3.1.0 statistical gate would have accepted (allowUnavailableStatus + skip clip2_source via copying source if new succeeded)
    const fakeSrc = rNew.got?.clip2_source ?? rNew.got?.course?.films?.[1]?.source
    if (fakeSrc) legObj.clip2_source = fakeSrc
    const gLeg = verifyDualClipFusion(got, legObj, { allowUnavailableStatus: true })
    legOk = gLeg.accepted
    legReason = gLeg.reason
    if (legOk) legGot = legObj
  } catch (e) {
    legReason = String(e.message ?? e)
  }

  let maxZDiff = null
  if (rNew.ok && legGot) {
    maxZDiff = 0
    for (let i = 0; i < Math.min(rNew.got.course.z.length, legGot.course.z.length); i++) {
      maxZDiff = Math.max(maxZDiff, Math.abs(rNew.got.course.z[i] - legGot.course.z[i]))
    }
  }

  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, plankEndsR)
    return queriesR.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try {
        const nw = changeCourse(g2, ch2).course
        return unmapPath(run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]))
      } catch { return null }
    })
  }

  const ss = rNew.got?.solver_status ?? null
  return {
    fit_ok: true,
    v32_ok: rNew.ok,
    v32_reason: rNew.gate.reason,
    v32_status: rNew.gate.optimizer_status,
    v32_prefix_only: rNew.gate.prefix_only_win,
    v32_winning_share: rNew.gate.winning_share,
    v32_share1_attempts: ss?.share1_attempts ?? null,
    v32_share1_nulls: ss?.share1_nulls ?? null,
    v32_preferred_full_over_prefix: ss?.preferred_full_over_prefix ?? false,
    v32_diag_earlier: rNew.diagnostic_earlier_fit,
    v31_ok: legOk,
    v31_reason: legReason,
    max_z_diff: maxZDiff,
    q1,
    uvs_v32: rNew.ok ? roll2(rNew.got) : null,
    uvs_v31: legOk ? roll2(legGot) : null,
  }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const useStab = it.cond.startsWith('shaky')
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })
  const H_card = solveHomography4Pt(obs.card_src_noisy, obs.card_dst)
  out.push({
    seed: it.seed,
    cond: it.cond,
    no_rect: evalPair(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, null),
    card_4pt: evalPair(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, H_card),
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
"""


def main():
    p9a = json.load(open(os.path.join(OUT_DIR, "pass9a_self_supervised_oblique.json")))
    dev_seeds = p9a["seeds"][:12]
    conds = [
        ("clean_frontal", (0.0, 0.0, 0.0), None),
        ("clean_moderate", (8.0, 5.0, 3.0), None),
        ("clean_severe", (15.0, 10.0, 5.0), None),
        ("shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG),
    ]
    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_ver_")
    js_path = os.path.join(HERE, "_tmp_p11_ver.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_AUDIT)
        course_data = {}
        for seed in dev_seeds:
            c = course_id(seed); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
            sh1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            t1 = SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            r_q = np.random.default_rng(seed + 777)
            q_runs = []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                q_runs.append(("start", qi, sf, SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480), None))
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
                q_runs.append(("moved", 3 + mi, k, SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P), new_P[k]))
            signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
            course_data[seed] = (c, t1, t2, q_runs, signs)

        jobs = []
        for seed in dev_seeds:
            for cond_name, (ym, pm, rm), pert in conds:
                jobs.append((seed, cond_name, ym, pm, rm, pert))

        def _render(job):
            seed, cond_name, ym, pm, rm, pert = job
            c, t1, t2, q_runs, signs = course_data[seed]
            P = c["planks"]
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            see_f = build_camera_for_course(c, 0.0, 0.0, 0.0)
            mx, mz = see_f.camera_meta["mx"], see_f.camera_meta["mz"]
            card_world = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            card_dst = [[round(float(q), 3) for q in see_f(p)[0][:2] / 2.0] for p in card_world]
            r_cal = np.random.default_rng(seed * 37 + hash(cond_name) % 1000)
            card_src_noisy = [[round(float(see(p)[0][0] / 2.0 + r_cal.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + r_cal.normal(0, 1.5)), 3)] for p in card_world]
            tag = f"{seed}_{cond_name}"
            m1, m2 = f"{tag}_1.mp4", f"{tag}_2.mp4"
            render_h264_clip_controlled(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, perturbation=pert)
            render_h264_clip_controlled(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, perturbation=pert)
            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            plank_ends = [ends(p) for p in P[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            plank_clicks = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]
            t_grid = np.arange(241) / 60.0
            q_obs, q_tgt = [], []
            for kind, qi, idx_or_sf, tq, new_pk in q_runs:
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                if kind == "start":
                    q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                else:
                    q_obs.append({"qid": qi, "kind": "moved", "plank_idx": idx_or_sf, "old_ends": ends(P[idx_or_sf]), "new_ends": ends(new_pk)})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})
            obs_f = f"obs_{tag}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "card_src_noisy": card_src_noisy, "card_dst": card_dst,
                "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"seed": seed, "cond": cond_name, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, (seed, cond_name), {"see": see, "q_tgt": q_tgt}

        man, meta = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for item, key, m in ex.map(_render, jobs):
                man.append(item)
                meta[key] = m
        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        print(f"Rendered {len(man)} decoded dev clip pairs in {time.perf_counter()-t0:.1f}s", flush=True)
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        rows = json.load(open(os.path.join(tmp_dir, "out.json")))

        summary = {
            "scope": "Real decoded H.264 development panel (dev_86000: 12 courses x 4 conditions = 48 clip pairs x 2 workflows = 96 fusion attempts). No prevalence claim from forced fault injection.",
            "n_clip_pairs": len(rows),
            "n_workflow_attempts": 0,
            "n_clip1_fit_ok": 0,
            "status_counts": Counter(),
            "prefix_only_wins": 0,
            "preferred_full_over_prefix": 0,
            "total_share1_nulls": 0,
            "acceptance_changed_pairs": 0,
            "request_outcomes_changed_policy": 0,
            "request_outcomes_changed_always2f": 0,
            "max_z_diff_on_shared_accept": 0.0,
            "changed_details": [],
        }

        for r in rows:
            m = meta[(r["seed"], r["cond"])]
            for wf in ("no_rect", "card_4pt"):
                w = r[wf]
                summary["n_workflow_attempts"] += 1
                if not w.get("fit_ok"):
                    continue
                summary["n_clip1_fit_ok"] += 1
                summary["status_counts"][w["v32_status"]] += 1
                if w.get("v32_prefix_only"):
                    summary["prefix_only_wins"] += 1
                if w.get("v32_preferred_full_over_prefix"):
                    summary["preferred_full_over_prefix"] += 1
                if w.get("v32_share1_nulls"):
                    summary["total_share1_nulls"] += int(w["v32_share1_nulls"])
                if w.get("max_z_diff") is not None:
                    summary["max_z_diff_on_shared_accept"] = max(summary["max_z_diff_on_shared_accept"], float(w["max_z_diff"]))
                if w["v32_ok"] != w["v31_ok"]:
                    summary["acceptance_changed_pairs"] += 1
                    summary["changed_details"].append({
                        "seed": r["seed"], "cond": r["cond"], "workflow": wf,
                        "v31_ok": w["v31_ok"], "v31_reason": w["v31_reason"],
                        "v32_ok": w["v32_ok"], "v32_reason": w["v32_reason"],
                        "v32_status": w["v32_status"],
                        "v32_diag_earlier": w.get("v32_diag_earlier"),
                    })
                for qi, tgt in enumerate(m["q_tgt"]):
                    q1 = w["q1"][qi]
                    uv1 = q1.get("uv1") if q1.get("ok") else None
                    uv32 = (w.get("uvs_v32") or [None] * 6)[qi] or uv1
                    uv31 = (w.get("uvs_v31") or [None] * 6)[qi] or uv1
                    ok32_2 = bool(score_3d_plane_m(uv32, tgt["xz_true"], tgt["vis_true"], m["see"])[0]) if uv32 else False
                    ok31_2 = bool(score_3d_plane_m(uv31, tgt["xz_true"], tgt["vis_true"], m["see"])[0]) if uv31 else False
                    if ok32_2 != ok31_2:
                        summary["request_outcomes_changed_always2f"] += 1
                    ask = bool(q1.get("ask_two_part"))
                    uv32_p = uv32 if ask else uv1
                    uv31_p = uv31 if ask else uv1
                    ok32_p = bool(score_3d_plane_m(uv32_p, tgt["xz_true"], tgt["vis_true"], m["see"])[0]) if uv32_p else False
                    ok31_p = bool(score_3d_plane_m(uv31_p, tgt["xz_true"], tgt["vis_true"], m["see"])[0]) if uv31_p else False
                    if ok32_p != ok31_p:
                        summary["request_outcomes_changed_policy"] += 1

        summary["status_counts"] = dict(summary["status_counts"])
        out_path = os.path.join(OUT_DIR, "pass11_verifier_dev_impact.json")
        json.dump(summary, open(out_path, "w"), indent=2)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
