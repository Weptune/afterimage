"""Pass 8B-2: True Calibrated Oblique 3D Camera Stress Test (40 disjoint courses, 240q/condition).

Uses our verified `make_calibrated_view()` from `sim_controls_v2.py` (where yaw, pitch, roll,
dist, fov, and look genuinely transform the 3D pinhole camera projection) to measure the TRUE
sensitivity of shipping `learnFilm()` + `Two-Part 45mm` + `Repaired Gate v3` across 3 paired
camera viewpoints on the EXACT SAME 40 disjoint courses (`86000+`):
  - frontal:  yaw=0 deg, pitch=0 deg, roll=0 deg
  - moderate: yaw ~ +/-8 deg, pitch ~ +/-5 deg, roll ~ +/-3 deg
  - severe:   yaw ~ +/-15 deg, pitch ~ +/-10 deg, roll ~ +/-5 deg

Note: Because oblique perspective distorts pixel scale across the frame (`px/m` varies with X/Z),
we score EVERY predicted pixel trajectory in TRUE 3D WORLD METERS on the plank plane `y=0` via
exact `see.unproject_y0(u, v)` vs ground-truth `(x_true, z_true)` — zero perspective scoring bug!
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from sim_controls_v2 import make_calibrated_view
from sim_courses import H_FULL, SETUP, W_FULL, course_id, layout_fingerprint, render_empty_bg, resample_truth_on_grid, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_OBLIQUE = r"""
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

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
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

const out = []
for (const it of items) {
  const d = JSON.parse(readFileSync(`${dir}/${it.file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg}`))
  const pts1 = d.pts1, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    got = learnFilm(pts1, d.fps, seen, { size: d.size, slow: 1, on: 'course', inside: d.inside, test: false, scene: { empty: bg, W, H } })
  } catch {}
  if (!got) {
    out.push({ id: it.id, cond: it.cond, fit_ok: false })
    continue
  }
  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, d.plank_ends), added = []
  d.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (d.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(d.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = d.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    return { ok: true, uv1: sp.uv, ask_binary: sp.ask_binary, ask_two_part: sp.ask_two_part, max_spread_m: sp.max_spread_m }
  })

  let gLeg = null, gRep = null
  try {
    const cand = learnSecond(got, d.pts2, d.fps, { added, draws: 12 })
    if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
    const canon = canonicalizeFusedResult(cand)
    if (verifyDualClipFusion(got, canon).accepted) gRep = canon
  } catch {}

  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, d.plank_ends)
    return d.queries.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try { const nw = changeCourse(g2, ch2).course; return run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
    })
  }
  out.push({ id: it.id, cond: it.cond, fit_ok: true, leg_ok: Boolean(gLeg), rep_ok: Boolean(gRep), queries: q1, uvs_leg: roll2(gLeg), uvs_rep: roll2(gRep) })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} oblique camera cases`)
"""


def build_camera_for_course(c: dict, yaw_deg: float, pitch_deg: float, roll_deg: float):
    P = c["planks"][:-1]
    xs = [q[0] for p in P for q in (p["a"], p["b"])]
    zs = [q[1] for p in P for q in (p["a"], p["b"])] + [c["floor"]]
    way = 1 if c["planks"][-2]["b"][0] > c["planks"][-2]["a"][0] else -1
    x0 = min(xs) - 0.05 - (0.25 if way < 0 else 0.0)
    x1 = max(xs) + 0.05 + (0.25 if way > 0 else 0.0)
    z0, z1 = min(zs) - 0.05, max(zs) + 0.10
    mx, mz = (x0 + x1) / 2.0, (z0 + z1) / 2.0
    focal = 1120.0
    far = max((x1 - x0) * focal / W_FULL, (z1 - z0) * focal / H_FULL) * 1.15
    c_cam = dict(c)
    c_cam["camera"] = {"look": (mx, mz), "dist": far, "focal": focal, "yaw": yaw_deg, "pitch": pitch_deg, "roll": roll_deg}
    return make_calibrated_view(c_cam)


def score_3d_plane_m(uv_pred, xz_true, vis_true, see) -> tuple[bool, float]:
    """Score predicted 640x400 pixel trajectory directly in 3D meters on y=0 plane via unproject_y0."""
    if uv_pred is None:
        return False, 999.0
    vis = np.asarray(vis_true, bool)
    if not np.any(vis):
        return False, 999.0
    peak_mm = 0.0
    for i in np.where(vis)[0]:
        u, v = float(uv_pred[i][0]), float(uv_pred[i][1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return False, 999.0
        x_p, z_p = see.unproject_y0(u, v)
        err_mm = math.hypot(x_p - float(xz_true[i, 0]), z_p - float(xz_true[i, 1])) * 1000.0
        if err_mm > peak_mm:
            peak_mm = err_mm
    return peak_mm <= 30.0, peak_mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=86000)
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    known_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in range(85000, 85030)}
    )
    seeds, cand = [], args.start
    while len(seeds) < args.n:
        fp = layout_fingerprint(course_id(cand))
        if fp not in known_fps:
            seeds.append(cand)
            known_fps.add(fp)
        cand += 1

    tmp_dir = tempfile.mkdtemp(prefix="neon_p8b_oblique_")
    js_path = os.path.join(HERE, "_tmp_p8b_oblique.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_OBLIQUE)
        man = []
        meta = {}
        cond_specs = {
            "frontal":  (0.0, 0.0, 0.0),
            "moderate": (8.0, 5.0, 3.0),
            "severe":   (15.0, 10.0, 5.0),
        }
        for idx, seed in enumerate(seeds):
            c = course_id(seed)
            P = c["planks"]
            L0 = math.dist(P[0]["a"], P[0]["b"])
            share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)

            r_q = np.random.default_rng(seed + 777)
            q_runs = []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                q_runs.append(("start", qi, sf, tq, None))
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
                q_runs.append(("moved", 3 + mi, k, tq, new_P[k]))

            r_ang = np.random.default_rng(seed + 8888)
            signs = r_ang.choice([-1.0, 1.0], size=3)

            for cname, (y_mag, p_mag, r_mag) in cond_specs.items():
                yaw = float(signs[0] * y_mag)
                pitch = float(signs[1] * p_mag)
                roll = float(signs[2] * r_mag)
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

                q_obs, q_tgt = [], []
                for kind, qid, param, tq, new_pk in q_runs:
                    uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                    # Ground-truth 3D (x, z) at exact 60Hz grid
                    t_grid = np.arange(241) / 60.0
                    xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                    if kind == "start":
                        q_obs.append({"qid": qid, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                    else:
                        q_obs.append({"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                    q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

                jf = f"case_{idx}_{cname}.json"
                json.dump({
                    "fps": c["fps"], "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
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

        N = len(seeds) * 6
        cidx = np.arange(N) // 6
        out = {"seeds": seeds, "n_courses": len(seeds), "total_q_per_cond": N, "wall_s": round(time.perf_counter() - t0, 1), "conditions": {}}
        for cname in ("frontal", "moderate", "severe"):
            f1 = np.zeros(N, bool); f2l = np.zeros(N, bool); f2r = np.zeros(N, bool)
            pk1 = []; pk2r = []
            mb = np.zeros(N, bool); mt = np.zeros(N, bool)
            fit_ok = leg_ok = rep_ok = 0
            for ci, s in enumerate(seeds):
                r = rows[(s, cname)]; m = meta[(s, cname)]; see = m["see"]
                if not r.get("fit_ok"):
                    continue
                fit_ok += 1; leg_ok += int(r.get("leg_ok", False)); rep_ok += int(r.get("rep_ok", False))
                for qi in range(6):
                    g = ci * 6 + qi; q = r["queries"][qi]; tgt = m["queries"][qi]
                    if not q.get("ok"): continue
                    ok1, p1 = score_3d_plane_m(q["uv1"], tgt["xz_true"], tgt["vis_true"], see)
                    f1[g] = ok1; pk1.append(p1)
                    mb[g] = bool(q["ask_binary"]); mt[g] = bool(q["ask_two_part"])
                    if r["uvs_leg"] and r["uvs_leg"][qi] is not None:
                        f2l[g], _ = score_3d_plane_m(r["uvs_leg"][qi], tgt["xz_true"], tgt["vis_true"], see)
                    else:
                        f2l[g] = ok1
                    if r["uvs_rep"] and r["uvs_rep"][qi] is not None:
                        ok2r, p2r = score_3d_plane_m(r["uvs_rep"][qi], tgt["xz_true"], tgt["vis_true"], see)
                        f2r[g] = ok2r; pk2r.append(p2r)
                    else:
                        f2r[g] = ok1; pk2r.append(p1)
            cond_res = {
                "fit_ok_courses": fit_ok, "leg_ok_courses": leg_ok, "rep_ok_courses": rep_ok,
                "f1_peak_med_mm": round(float(np.median(pk1)), 1) if pk1 else None,
                "f2r_peak_med_mm": round(float(np.median(pk2r)), 1) if pk2r else None,
                "methods": {},
            }
            for name, ok, mask in [
                ("always_one", f1, np.zeros(N, bool)),
                ("always_two_legacy", f2l, np.ones(N, bool)),
                ("always_two_repaired", f2r, np.ones(N, bool)),
                ("binary_repaired", np.where(mb, f2r, f1), mb),
                ("two_part_repaired", np.where(mt, f2r, f1), mt),
                ("two_part_legacy", np.where(mt, f2l, f1), mt),
            ]:
                cond_res["methods"][name] = {
                    "correct": int(ok.sum()), "all30": round(float(ok.mean()), 4),
                    "asked_q": int(mask.sum()), "saved_q_pct": round(100.0 * (1.0 - float(mask.mean())), 2),
                    "rescued": int((ok & ~f1).sum()), "broken": int((~ok & f1).sum()),
                    "vs_f1": course_bootstrap_ci(ok, f1, cidx),
                    "vs_a2_rep": course_bootstrap_ci(ok, f2r, cidx),
                }
            out["conditions"][cname] = cond_res
            print(f"\n=== OBLIQUE CAMERA [{cname.upper()}] fit_ok={fit_ok}/{len(seeds)} rep2={rep_ok} pk1_med={cond_res['f1_peak_med_mm']}mm ===")
            for k, v in cond_res["methods"].items():
                print(f"  {k:22s}: {v['correct']:3d}/{N} ({100*v['all30']:5.1f}%) | +{v['rescued']}/-{v['broken']} | saved={v['saved_q_pct']:5.1f}%")

        out_p = os.path.join(OUT_DIR, "pass8b_oblique_camera_stress.json")
        json.dump(out, open(out_p, "w"), indent=2)
        print(f"\nSaved -> {out_p} ({out['wall_s']}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
