"""Pass 8D: Oblique 3D Camera Homography Rectification Cure (`export_production/perspective_rectifier.mjs`).

Pass 8B-2 proved shipping 2D `learnFilm()` collapses under genuine 3D oblique viewpoints:
  Frontal (0/0/0 deg): 65.4% (1-film) / 73.3% (Two-Part 45mm)
  Moderate (+/-8 yaw, +/-5 pitch, +/-3 roll): 20.8% (pk_med 59.6 mm)
  Severe (+/-15 yaw, +/-10 pitch, +/-5 roll):    1.7% (pk_med 122.0 mm)

Here we evaluate TWO realistic, zero-oracle browser-loadable homography rectification methods
on the EXACT SAME 40 disjoint `severe` (+/-15 yaw, +/-10 pitch, +/-5 roll) and `moderate`
(+/-8 yaw, +/-5 pitch, +/-3 roll) oblique courses (`86000+`, 240 queries each) from Pass 8B-2:
  1. `imu_noisy_rectify`: Rectify using noisy phone IMU attitude (`+/-1.5 deg` Gaussian sensor error
     on yaw, pitch, roll) + `buildImuRectifyHomography()` (ZERO clicks needed!).
  2. `card_4pt_noisy_rectify`: Rectify using 4 user taps on a planar 40cm x 28cm wall reference
     rectangle (like a poster/A4 sheet) with realistic `+/-1.5 px` human tap noise + `solveHomography4Pt()`.

Predicted rectified trajectories are mapped straight back via `H^{-1}` into the oblique camera view
and scored in TRUE 3D WORLD METERS on the `y=0` plane via `see.unproject_y0` — identical metric to 8B-2!
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course, score_3d_plane_m
from sim_courses import SETUP, course_id, render_empty_bg, resample_truth_on_grid, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_RECTIFY = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import {
  canonicalizeFusedResult,
  computeCanonicalCounterfactualSpread,
  verifyDualClipFusion,
} from './export_production/epistemic_selector.mjs'
import {
  applyHomographyPt,
  buildImuRectifyHomography,
  invert3x3,
  rectifyRgbaImage,
  rectifyTrackedPoints,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'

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

function evalWithH(d, bgOrig, H) {
  const Hinv = invert3x3(H)
  if (!Hinv) return { fit_ok: false }
  const mapPt = p => applyHomographyPt(H, p[0], p[1])
  const unmapPath = uv => uv ? uv.map(p => applyHomographyPt(Hinv, p[0], p[1]) ?? p) : null

  const pts1 = rectifyTrackedPoints(d.pts1, H)
  const pts2 = rectifyTrackedPoints(d.pts2, H)
  const bg = rectifyRgbaImage(bgOrig, W, H_IMG, H)
  const seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    got = learnFilm(pts1, d.fps, seen, { size: d.size, slow: 1, on: 'course', inside: d.inside, test: false, scene: { empty: bg, W, H: H_IMG } })
  } catch {}
  if (!got) return { fit_ok: false }

  const plankEndsR = d.plank_ends.map(([a, b]) => [mapPt(a), mapPt(b)])
  const plankClicksR = d.plank_clicks.map(mapPt)
  const tableClickR = d.table_click ? mapPt(d.table_click) : null
  const queriesR = d.queries.map(q => q.kind === 'start'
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
    return { ok: true, uv1: unmapPath(sp.uv), ask_binary: sp.ask_binary, ask_two_part: sp.ask_two_part }
  })

  let gRep = null, gLeg = null
  try {
    const cand = learnSecond(got, pts2, d.fps, { added, draws: 12 })
    if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
    const canon = canonicalizeFusedResult(cand)
    if (verifyDualClipFusion(got, canon).accepted) gRep = canon
  } catch {}

  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, plankEndsR)
    return queriesR.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try {
        const nw = changeCourse(g2, ch2).course
        const uvR = run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5])
        return unmapPath(uvR)
      } catch { return null }
    })
  }
  return { fit_ok: true, rep_ok: Boolean(gRep), leg_ok: Boolean(gLeg), queries: q1, uvs_rep: roll2(gRep), uvs_leg: roll2(gLeg) }
}

const out = []
for (const it of items) {
  const d = JSON.parse(readFileSync(`${dir}/${it.file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg}`))
  const H_imu = buildImuRectifyHomography(d.imu_noisy.yaw, d.imu_noisy.pitch, d.imu_noisy.roll, d.focal_half, W, H_IMG)
  const H_card = solveHomography4Pt(d.card_src_noisy, d.card_dst)
  out.push({
    id: it.id, cond: it.cond,
    imu_noisy: evalWithH(d, bg, H_imu),
    card_4pt_noisy: evalWithH(d, bg, H_card),
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} rectified oblique cases`)
"""


def main():
    # Reuse the EXACT 40 seeds from Pass 8B-2 so numbers compare 1:1 against raw 20.8% / 1.7%!
    p8b = json.load(open(os.path.join(OUT_DIR, "pass8b_oblique_camera_stress.json")))
    seeds = p8b["seeds"]
    tmp_dir = tempfile.mkdtemp(prefix="neon_p8d_rect_")
    js_path = os.path.join(HERE, "_tmp_p8d_rect.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_RECTIFY)
        man = []; meta = {}
        cond_specs = {"moderate": (8.0, 5.0, 3.0), "severe": (15.0, 10.0, 5.0)}
        for idx, seed in enumerate(seeds):
            c = course_id(seed); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
            share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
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
                q_runs.append(("moved", 3 + mi, k, SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P), new_P[k]))

            r_ang = np.random.default_rng(seed + 8888)
            signs = r_ang.choice([-1.0, 1.0], size=3)
            see_front = build_camera_for_course(c, 0.0, 0.0, 0.0)
            mx, mz = see_front.camera_meta["mx"], see_front.camera_meta["mz"]
            # Planar reference rectangle (0.60m x 0.40m wall poster/frame centered near course)
            card_world = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            card_dst = [[round(float(q), 3) for q in see_front(p)[0][:2] / 2.0] for p in card_world]

            for cname, (ym, pm, rm) in cond_specs.items():
                yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
                see = build_camera_for_course(c, yaw, pitch, roll)
                bg = render_empty_bg(c, see, half_res=True)
                bg_f = f"bg_{idx}_{cname}.bin"
                open(os.path.join(tmp_dir, bg_f), "wb").write(bg.tobytes())

                pts1 = simulate_track(c, see, t1, track_seed=seed * 10 + 1)
                pts2 = simulate_track(c, see, t2, track_seed=seed * 10 + 2)
                dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
                ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
                plank_ends = [ends(p) for p in P[:-1]]
                r_clk = np.random.default_rng(seed + 999)
                mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
                table_click = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
                plank_clicks = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

                # Realistic sensor & human tap noise (ZERO exact oracle!)
                r_cal = np.random.default_rng(seed * 31 + (1 if cname == "moderate" else 2))
                imu_noisy = {
                    "yaw": float(yaw + r_cal.normal(0.0, 1.5)),
                    "pitch": float(pitch + r_cal.normal(0.0, 1.5)),
                    "roll": float(roll + r_cal.normal(0.0, 1.0)),
                }
                card_src_noisy = [
                    [round(float(see(p)[0][0] / 2.0 + r_cal.normal(0.0, 1.5)), 3),
                     round(float(see(p)[0][1] / 2.0 + r_cal.normal(0.0, 1.5)), 3)]
                    for p in card_world
                ]

                q_obs, q_tgt = [], []
                for kind, qid, param, tq, new_pk in q_runs:
                    uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                    t_grid = np.arange(241) / 60.0
                    xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                    if kind == "start":
                        q_obs.append({"qid": qid, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                    else:
                        q_obs.append({"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                    q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

                jf = f"c_{idx}_{cname}.json"
                json.dump({
                    "fps": c["fps"], "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                    "focal_half": see.camera_meta["focal"] / 2.0, "imu_noisy": imu_noisy,
                    "card_src_noisy": card_src_noisy, "card_dst": card_dst,
                    "pts1": pts1, "pts2": pts2, "plank_ends": plank_ends, "plank_clicks": plank_clicks,
                    "table_click": table_click, "queries": q_obs,
                }, open(os.path.join(tmp_dir, jf), "w"))
                man.append({"id": seed, "cond": cname, "file": jf, "bg": bg_f})
                meta[(seed, cname)] = {"see": see, "queries": q_tgt}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = {(r["id"], r["cond"]): r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        N = len(seeds) * 6; cidx = np.arange(N) // 6
        out = {"seeds": seeds, "n_courses": len(seeds), "total_q": N, "wall_s": round(time.perf_counter() - t0, 1), "conditions": {}}
        for cname in ("moderate", "severe"):
            cres = {"raw_unrectified_ref": p8b["conditions"][cname]["methods"], "rectifiers": {}}
            for rname in ("imu_noisy", "card_4pt_noisy"):
                f1 = np.zeros(N, bool); f2r = np.zeros(N, bool); f2l = np.zeros(N, bool); mt = np.zeros(N, bool)
                pk1 = []; fit_ok = rep_ok = 0
                for ci, s in enumerate(seeds):
                    rec = rows[(s, cname)][rname]; m = meta[(s, cname)]; see = m["see"]
                    if not rec.get("fit_ok"): continue
                    fit_ok += 1; rep_ok += int(rec.get("rep_ok", False))
                    for qi in range(6):
                        g = ci * 6 + qi; q = rec["queries"][qi]; tgt = m["queries"][qi]
                        if not q.get("ok"): continue
                        ok1, p1 = score_3d_plane_m(q["uv1"], tgt["xz_true"], tgt["vis_true"], see)
                        f1[g] = ok1; pk1.append(p1); mt[g] = bool(q["ask_two_part"])
                        f2r[g] = score_3d_plane_m(rec["uvs_rep"][qi], tgt["xz_true"], tgt["vis_true"], see)[0] if (rec["uvs_rep"] and rec["uvs_rep"][qi] is not None) else ok1
                        f2l[g] = score_3d_plane_m(rec["uvs_leg"][qi], tgt["xz_true"], tgt["vis_true"], see)[0] if (rec["uvs_leg"] and rec["uvs_leg"][qi] is not None) else ok1
                tp_r = np.where(mt, f2r, f1)
                tp_l = np.where(mt, f2l, f1)
                cres["rectifiers"][rname] = {
                    "fit_ok_courses": fit_ok, "rep2_ok": rep_ok,
                    "pk1_med_mm": round(float(np.median(pk1)), 1) if pk1 else None,
                    "always_one": {"correct": int(f1.sum()), "all30": round(float(f1.mean()), 4)},
                    "always_two_repaired": {"correct": int(f2r.sum()), "all30": round(float(f2r.mean()), 4)},
                    "two_part_repaired": {"correct": int(tp_r.sum()), "all30": round(float(tp_r.mean()), 4), "saved_q_pct": round(100.0 * (1.0 - float(mt.mean())), 2)},
                    "two_part_legacy": {"correct": int(tp_l.sum()), "all30": round(float(tp_l.mean()), 4)},
                }
            out["conditions"][cname] = cres
            raw1 = 100 * p8b["conditions"][cname]["methods"]["always_one"]["all30"]
            rawtp = 100 * p8b["conditions"][cname]["methods"]["two_part_repaired"]["all30"]
            print(f"\n=== OBLIQUE RECTIFICATION [{cname.upper()}] (Raw: 1f={raw1:.1f}%, tp={rawtp:.1f}%) ===")
            for rname, v in cres["rectifiers"].items():
                print(f"  {rname:16s}: fit={v['fit_ok_courses']:2d}/40 rep2={v['rep2_ok']:2d} pk1={v['pk1_med_mm']:5.1f}mm | 1f={100*v['always_one']['all30']:5.1f}% | a2r={100*v['always_two_repaired']['all30']:5.1f}% | tp_r={100*v['two_part_repaired']['all30']:5.1f}% | tp_l={100*v['two_part_legacy']['all30']:5.1f}%")

        out_p = os.path.join(OUT_DIR, "pass8d_oblique_rectification_cure.json")
        json.dump(out, open(out_p, "w"), indent=2)
        print(f"\nSaved -> {out_p} ({out['wall_s']}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
