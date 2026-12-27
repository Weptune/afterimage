"""Pass 8B-1: Halfway-Default + Blind-Halfway BOED Fallback Evaluation on:
  1. Generic 60-course unseen transfer replication (seeds 89000..89071, 360 unseen queries — exact
     same disjoint panel as Pass 7F, verifying zero degradation on generic scenes!)
  2. Targeted 24-course "Blind-Halfway" stress panel (fresh disjoint seeds 87000+, 144 unseen
     queries where Demo 1 AND fixed 50% both fail to touch a key plank while another release
     fraction in {0.25, 0.35, 0.70} hits it — testing whether BOED fallback rescues the exact
     blind-halfway failure mode!)
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass2_acquisition import course_bootstrap_ci
from pass7e_epistemic_transfer_benchmark import pad_track_fixed_duration
from sim_courses import SETUP, course_id, course_ood, layout_fingerprint, make_view, render_empty_bg, resample_truth_on_grid, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")
DIAG_FRACS = [0.28, 0.38, 0.50, 0.62, 0.74]
TEST_STARTS = [0.33, 0.68, 0.82]

JS_FALLBACK = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { performance } from 'node:perf_hooks'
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
  buildPlausibleEnsemble,
  chooseDiagnosticReleaseBOED,
  chooseDiagnosticReleaseHalfwayFallback,
} from './export_production/epistemic_ensemble_planner.mjs'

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
function rollFor(got, plankEnds, queries) {
  if (!got) return null
  const s2 = matchPlanks(got, plankEnds)
  return queries.map(q => {
    const ch = makeQueryChange(got, s2, [], q); if (!ch) return null
    try { const nw = changeCourse(got, ch).course; return run(nw.world, nw.begin, T_GRID.map(t => t * got.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
  })
}

const out = []
for (const it of items) {
  const d = JSON.parse(readFileSync(`${dir}/${it.file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg}`))
  const pts1 = d.pts1, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try { got = learnFilm(pts1, d.fps, seen, { size: d.size, slow: 1, on: 'course', inside: d.inside, test: false, scene: { empty: bg, W, H } }) } catch {}
  if (!got) { out.push({ seed: it.seed, panel: it.panel, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, d.plank_ends), added = []
  d.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (d.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(d.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = d.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q); if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    return { ok: true, uv1: sp.uv, ask_two_part: sp.ask_two_part }
  })

  const t0 = performance.now()
  const ens = buildPlausibleEnsemble(got, added)
  const boed = chooseDiagnosticReleaseBOED(got, ens, d.diag_fracs)
  const t1 = performance.now()
  const fb40 = chooseDiagnosticReleaseHalfwayFallback(got, ens, d.diag_fracs, { blindMaxDivMm: 40.0 })
  const fb60 = chooseDiagnosticReleaseHalfwayFallback(got, ens, d.diag_fracs, { blindMaxDivMm: 60.0 })
  const t2 = performance.now()

  const chosen = {
    halfway_50: 0.5,
    boed_only: boed.chosen_frac,
    fallback_40mm: fb40.chosen_frac,
    fallback_60mm: fb60.chosen_frac,
  }
  const uniqFracs = [...new Set(Object.values(chosen))]
  const uvsRep = {}, uvsLeg = {}
  for (const fr of uniqFracs) {
    const pts2 = d.demo2_by_frac[String(fr)]
    let gRep = null, gLeg = null
    try {
      const cand = learnSecond(got, pts2, d.fps, { added, draws: 12 })
      if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
      const canon = canonicalizeFusedResult(cand)
      if (verifyDualClipFusion(got, canon).accepted) gRep = canon
    } catch {}
    uvsRep[String(fr)] = rollFor(gRep, d.plank_ends, d.queries)
    uvsLeg[String(fr)] = rollFor(gLeg, d.plank_ends, d.queries)
  }

  out.push({
    seed: it.seed, panel: it.panel, fit_ok: true,
    chosen, fb40_mode: fb40.mode, fb60_mode: fb60.mode,
    halfway_max_div_mm: fb40.halfway_stats?.max_div_mm ?? null,
    boed_ms: +(t1 - t0).toFixed(2), fb_ms: +(t2 - t1).toFixed(2),
    queries: q1, uvsRep, uvsLeg,
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} fallback courses`)
"""


def course_touches_plank(traj_480: np.ndarray, p: dict, r: float) -> bool:
    """Check if ball trajectory comes within 1.4*r of plank segment p."""
    ax, az = p["a"]; bx, bz = p["b"]
    vx, vz = bx - ax, bz - az
    L2 = vx * vx + vz * vz + 1e-12
    px, pz = traj_480[:, 1], traj_480[:, 2]
    u = np.clip(((px - ax) * vx + (pz - az) * vz) / L2, 0.0, 1.0)
    dx = px - (ax + u * vx)
    dz = pz - (az + u * vz)
    return bool(np.min(np.hypot(dx, dz)) <= 1.45 * r)


def gen_course_bundle(seed: int, c: dict, share1: float):
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

    t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts1 = pad_track_fixed_duration(simulate_track(c, see, t1, track_seed=seed * 10 + 1), c["fps"])
    bg = render_empty_bg(c, see, half_res=True)

    demo2_by_frac = {}
    for fi, fr in enumerate(DIAG_FRACS):
        t2 = SETUP.run(c, fr * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        demo2_by_frac[str(fr)] = pad_track_fixed_duration(simulate_track(c, see, t2, track_seed=seed * 10 + 20 + fi), c["fps"])

    r_q = np.random.default_rng(seed + 777)
    mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
    table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
    plank_ends = [ends(p) for p in P[:-1]]
    plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

    q_obs, q_tgt = [], []
    for qi, sf in enumerate(TEST_STARTS):
        tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
        q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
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

    return {
        "fps": c["fps"], "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
        "pts1": pts1, "demo2_by_frac": demo2_by_frac, "diag_fracs": DIAG_FRACS,
        "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
    }, bg, {"scale": scale, "queries": q_tgt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-generic", type=int, default=40)
    ap.add_argument("--n-blind", type=int, default=24)
    args = ap.parse_args()

    known_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in range(88000, 88060)}
    )
    # Panel 1: Generic unseen disjoint courses from 89000+
    gen_items = []
    s = 89000
    while len(gen_items) < args.n_generic:
        c = course_id(s) if (s % 2 == 0) else course_ood(s)
        fp = layout_fingerprint(c)
        if fp not in known_fps:
            known_fps.add(fp)
            sh1 = float(np.random.default_rng(s + 555).uniform(0.82, 0.97))
            gen_items.append((s, c, sh1, "generic"))
        s += 1

    # Panel 2: Targeted "Blind-Halfway" disjoint courses from 87000+ where Demo 1 AND 50% BOTH miss a plank that 0.28 or 0.74 hits!
    blind_items = []
    s = 87000
    scanned = 0
    while len(blind_items) < args.n_blind and scanned < 350:
        c = course_id(s) if (s % 2 == 0) else course_ood(s)
        fp = layout_fingerprint(c)
        s += 1; scanned += 1
        if fp in known_fps or len(c["planks"]) < 3:
            continue
        P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"]); R = c["size"] / 2.0
        sh1 = float(np.random.default_rng(s + 555).uniform(0.84, 0.96))
        t1 = SETUP.run(c, sh1 * L0, seconds=3.5, dt=1 / 38400, every=1 / 240)
        t50 = SETUP.run(c, 0.50 * L0, seconds=3.5, dt=1 / 38400, every=1 / 240)
        t28 = SETUP.run(c, 0.28 * L0, seconds=3.5, dt=1 / 38400, every=1 / 240)
        t74 = SETUP.run(c, 0.74 * L0, seconds=3.5, dt=1 / 38400, every=1 / 240)
        # Check if any non-start plank is MISSED by BOTH Demo1 & 50%, yet HIT by 28% or 74%!
        is_blind = False
        for pk in P[1:-1]:
            if (not course_touches_plank(t1, pk, R)) and (not course_touches_plank(t50, pk, R)):
                if course_touches_plank(t28, pk, R) or course_touches_plank(t74, pk, R):
                    is_blind = True
                    break
        if is_blind:
            known_fps.add(fp)
            blind_items.append((s - 1, c, sh1, "blind_halfway"))
    print(f"Selected {len(gen_items)} generic + {len(blind_items)} blind-halfway courses (scanned {scanned})", flush=True)

    tmp_dir = tempfile.mkdtemp(prefix="neon_p8b_fb_")
    js_path = os.path.join(HERE, "_tmp_p8b_fb.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_FALLBACK)
        man = []; tgts = {}
        for idx, (seed, c, sh1, panel) in enumerate(gen_items + blind_items):
            payload, bg, tgt = gen_course_bundle(seed, c, sh1)
            jf = f"c_{idx}.json"; bf = f"bg_{idx}.bin"
            json.dump(payload, open(os.path.join(tmp_dir, jf), "w"))
            open(os.path.join(tmp_dir, bf), "wb").write(bg.tobytes())
            man.append({"seed": seed, "panel": panel, "file": jf, "bg": bf})
            tgts[(panel, seed)] = tgt

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = json.load(open(os.path.join(tmp_dir, "out.json")))

        out = {"wall_s": round(time.perf_counter() - t0, 1), "panels": {}}
        for panel in ("generic", "blind_halfway"):
            prows = [r for r in rows if r["panel"] == panel]
            N = len(prows) * 6; cidx = np.arange(N) // 6
            f1 = np.zeros(N, bool); mask_tp = np.zeros(N, bool)
            res = {"n_courses": len(prows), "fit_ok": sum(int(r["fit_ok"]) for r in prows),
                   "fb40_fallback_courses": sum(int(r.get("fb40_mode") == "boed_fallback_blind_halfway") for r in prows if r["fit_ok"]),
                   "fb60_fallback_courses": sum(int(r.get("fb60_mode") == "boed_fallback_blind_halfway") for r in prows if r["fit_ok"]),
                   "repaired_gate_v3": {}, "legacy_gate": {}}
            for gate_key, uv_key in [("repaired_gate_v3", "uvsRep"), ("legacy_gate", "uvsLeg")]:
                arrs = {m: np.zeros(N, bool) for m in ("halfway_50", "boed_only", "fallback_40mm", "fallback_60mm")}
                for ci, r in enumerate(prows):
                    if not r["fit_ok"]: continue
                    tgt = tgts[(panel, r["seed"])]; sc = tgt["scale"]
                    for qi in range(6):
                        g = ci * 6 + qi; q = r["queries"][qi]
                        if not q.get("ok"): continue
                        ok1 = bool(score_uv_path(np.asarray(q["uv1"]), tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)["all_30mm"])
                        f1[g] = ok1; mask_tp[g] = bool(q["ask_two_part"])
                        for m in arrs:
                            fr = str(r["chosen"][m])
                            uv2 = r[uv_key].get(fr)
                            if uv2 and uv2[qi] is not None:
                                arrs[m][g] = bool(score_uv_path(np.asarray(uv2[qi]), tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)["all_30mm"])
                            else:
                                arrs[m][g] = ok1
                res[gate_key]["one_film"] = {"correct": int(f1.sum()), "all30": round(float(f1.mean()), 4)}
                for m, a2 in arrs.items():
                    sel = np.where(mask_tp, a2, f1)
                    res[gate_key][f"sel_{m}"] = {
                        "correct": int(sel.sum()), "all30": round(float(sel.mean()), 4),
                        "rescued": int((sel & ~f1).sum()), "broken": int((~sel & f1).sum()),
                        "vs_f1": course_bootstrap_ci(sel, f1, cidx),
                        "vs_sel_50": course_bootstrap_ci(sel, np.where(mask_tp, arrs["halfway_50"], f1), cidx),
                    }
                    res[gate_key][f"a2_{m}"] = {
                        "correct": int(a2.sum()), "all30": round(float(a2.mean()), 4),
                        "rescued": int((a2 & ~f1).sum()), "broken": int((~a2 & f1).sum()),
                        "vs_a2_50": course_bootstrap_ci(a2, arrs["halfway_50"], cidx),
                    }
            out["panels"][panel] = res
            print(f"\n=== PANEL [{panel.upper()}] ({len(prows)}c, fb40_triggered={res['fb40_fallback_courses']}, fb60_triggered={res['fb60_fallback_courses']}) ===")
            for gk in ("repaired_gate_v3", "legacy_gate"):
                print(f"  [{gk}] one_film={res[gk]['one_film']['correct']}/{N} ({100*res[gk]['one_film']['all30']:.1f}%)")
                for m in ("sel_halfway_50", "sel_boed_only", "sel_fallback_40mm", "sel_fallback_60mm"):
                    v = res[gk][m]
                    print(f"    {m:20s}: {v['correct']:3d}/{N} ({100*v['all30']:5.1f}%) | +{v['rescued']}/-{v['broken']} | vs50={100*v['vs_sel_50']['diff']:+5.2f}pp")

        out_p = os.path.join(OUT_DIR, "pass8b_blind_halfway_fallback.json")
        json.dump(out, open(out_p, "w"), indent=2)
        print(f"\nSaved -> {out_p} ({out['wall_s']}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
