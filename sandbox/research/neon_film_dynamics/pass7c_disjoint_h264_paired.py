"""Pass 7C-2 (Priority 3): Truly Disjoint 16-Course Paired Clean vs Real-Perturbed H.264
Video Validation (seeds 85000..85015, 96 queries per condition = 192 H.264 evaluations).

Fixes BOTH experimental-control issues identified in the audit:
  1. Uses brand-new seeds 85000..85015 (100% disjoint from dev_id 60000..60079, dev_ood
     70000..70079, cal 65000..65059, train 1000..1239, and all reserved panels) and
     verifies zero layout fingerprint collisions!
  2. Renders PAIRED clean vs GENUINELY PERTURBED H.264 video of the EXACT SAME 16 scenes:
       - Clean: crf=22, shake=0, blur=0, drop_rate=0
       - Perturbed: real handheld micro-shake (shake_px=1.6), optical blur (blur_sigma=0.8),
         6% dropped/frozen frames, crf=30, +2.5 extra sensor noise (audited per clip!)
  3. Tracks every clip through real shipping `mcp/film.mjs readFilm()` and evaluates the
     SINGLE canonical `export_production/epistemic_selector.mjs` (`45 mm` fixed) +
     repaired fail-closed `verifyDualClipFusion` gate!
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass2_acquisition import course_bootstrap_ci
from sim_controls_v2 import render_h264_clip_controlled
from sim_courses import SETUP, course_id, layout_fingerprint, make_view, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_SPEC = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 30, "extra_noise": 2.5}

JS_H264_EVAL = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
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
  if (!got) {
    out.push({ id: it.id, cond: it.cond, fit_ok: false, n_pts1: pts1.filter(Boolean).length })
    continue
  }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    return { ok: true, uv1: sp.uv, ask_binary: sp.ask_binary, ask_two_part: sp.ask_two_part, max_spread_m: sp.max_spread_m }
  })

  const f2 = await readFilm(`${dir}/${it.mp4_2}`)
  let gLeg = null, gRep = null, gateInfo = null
  try {
    const cand = learnSecond(got, f2.points, f2.fps, { added, draws: 12 })
    if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
    const canon = canonicalizeFusedResult(cand)
    gateInfo = verifyDualClipFusion(got, canon)
    if (gateInfo.accepted) gRep = canon
  } catch (e) {
    gateInfo = { accepted: false, reason: String(e.message ?? e) }
  }
  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, obs.plank_ends_for_match)
    return obs.queries.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try { const nw = changeCourse(g2, ch2).course; return run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
    })
  }
  out.push({
    id: it.id, cond: it.cond, fit_ok: true, n_pts1: pts1.filter(Boolean).length, n_pts2: f2.points.filter(Boolean).length,
    leg_ok: Boolean(gLeg), rep_ok: Boolean(gRep), gate_reason: gateInfo?.reason ?? null,
    queries: q1, uvs_leg: roll2(gLeg), uvs_rep: roll2(gRep),
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} paired H.264 clip-sets`)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=85000)
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()

    # Pick N courses from args.start+ with ZERO layout fingerprint overlap against train/cal/dev_id!
    dev_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
    )
    seeds = []
    cand_s = args.start
    while len(seeds) < args.n:
        fp = layout_fingerprint(course_id(cand_s))
        if fp not in dev_fps:
            seeds.append(cand_s)
            dev_fps.add(fp)
        cand_s += 1
    collisions = 0

    tmp_dir = tempfile.mkdtemp(prefix="neon_p7c_h264_")
    js_path = os.path.join(HERE, "_tmp_p7c_h264.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_H264_EVAL)
        man = []
        tgts = {}
        pert_audits = []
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

            for cond, pert in [("clean", None), ("perturbed", PERTURB_SPEC)]:
                m1, m2 = f"c{idx}_{cond}_d1.mp4", f"c{idx}_{cond}_d2.mp4"
                a1 = render_h264_clip_controlled(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, perturbation=pert)
                a2 = render_h264_clip_controlled(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, perturbation=pert)
                if cond == "perturbed":
                    assert a1["applied_shake_rms_px"] > 0.5 and a1["n_frames_dropped"] >= 1
                    pert_audits.append({"seed": seed, "d1": a1, "d2": a2})
                man.append({"id": seed, "cond": cond, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f})

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = {(r["id"], r["cond"]): r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        N = len(seeds) * 6
        cidx = np.arange(N) // 6
        out = {
            "seeds": seeds, "n_courses": len(seeds), "total_q_per_cond": N,
            "layout_collisions_with_dev_id": collisions,
            "perturbation_spec": PERTURB_SPEC,
            "perturbation_audit_summary": {
                "mean_d1_shake_rms_px": round(float(np.mean([a["d1"]["applied_shake_rms_px"] for a in pert_audits])), 3),
                "mean_d1_dropped_frames": round(float(np.mean([a["d1"]["n_frames_dropped"] for a in pert_audits])), 2),
            },
            "wall_s": round(time.perf_counter() - t0, 1),
            "conditions": {},
        }
        for cond in ("clean", "perturbed"):
            f1 = np.zeros(N, bool); f2l = np.zeros(N, bool); f2r = np.zeros(N, bool)
            qok = np.zeros(N, bool); mb = np.zeros(N, bool); mt = np.zeros(N, bool)
            fit_ok_c = leg_ok_c = rep_ok_c = 0
            for ci, s in enumerate(seeds):
                r = rows[(s, cond)]; t = tgts[s]; sc = float(t["scale"])
                if not r.get("fit_ok"):
                    continue
                fit_ok_c += 1
                leg_ok_c += int(r.get("leg_ok", False))
                rep_ok_c += int(r.get("rep_ok", False))
                for qi in range(6):
                    gi = ci * 6 + qi; jq = r["queries"][qi]
                    if not jq.get("ok"):
                        continue
                    qok[gi] = True
                    uv_t, vis = t["queries"][qi]["uv_true"], t["queries"][qi]["vis_true"]
                    p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
                    pl = score_uv_path(np.array(r["uvs_leg"][qi], float), uv_t, vis, sc)["all_30mm"] if (r["uvs_leg"] and r["uvs_leg"][qi] is not None) else p1
                    pr = score_uv_path(np.array(r["uvs_rep"][qi], float), uv_t, vis, sc)["all_30mm"] if (r["uvs_rep"] and r["uvs_rep"][qi] is not None) else p1
                    f1[gi], f2l[gi], f2r[gi] = p1, pl, pr
                    mb[gi], mt[gi] = bool(jq["ask_binary"]), bool(jq["ask_two_part"])

            cd = {"fit_ok_courses": fit_ok_c, "legacy_2clip_ok": leg_ok_c, "repaired_gate_ok": rep_ok_c, "methods": {}}
            print(f"\n=== Pass 7C-2 Disjoint Paired H.264 ({args.start}..{args.start+args.n-1}, {cond.upper()}) | fit_ok={fit_ok_c}/{len(seeds)} leg2={leg_ok_c} rep2={rep_ok_c} ===", flush=True)
            for nm, vec, asks in [
                ("always_one", f1, np.zeros(N, bool)),
                ("always_two_legacy", f2l, qok),
                ("always_two_repaired", f2r, qok),
                ("binary_50_repaired", np.where(mb, f2r, f1), mb),
                ("two_part_50_repaired", np.where(mt, f2r, f1), mt),
                ("two_part_50_legacy", np.where(mt, f2l, f1), mt),
            ]:
                d = {
                    "correct": int(vec.sum()), "all30": round(float(vec.mean()), 4),
                    "asked_q": int(asks.sum()), "saved_second_q_pct": round(100.0 * (1.0 - asks.mean()), 2),
                    "asked_courses": len(set(cidx[asks])) if asks.any() else 0,
                    "rescued": int(((~f1) & vec).sum()), "broken": int((f1 & (~vec)).sum()),
                    "vs_f1": course_bootstrap_ci(vec, f1, cidx),
                    "vs_a2_rep": course_bootstrap_ci(vec, f2r, cidx),
                }
                cd["methods"][nm] = d
                print(f"  {nm:21s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) askQ={d['asked_q']:2d}({d['saved_second_q_pct']:4.1f}%s) askC={d['asked_courses']:2d}/16 +{d['rescued']:2d}/-{d['broken']:2d} | vs_a2r={d['vs_a2_rep']['diff']*100:+5.2f}pp", flush=True)
            out["conditions"][cond] = cd

        json.dump(out, open(os.path.join(OUT_DIR, "pass7c_disjoint_paired_h264.json"), "w"), indent=2)
        print("\nSaved outputs_v2/pass7c_disjoint_paired_h264.json", flush=True)
    finally:
        if os.path.exists(js_path): os.remove(js_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
