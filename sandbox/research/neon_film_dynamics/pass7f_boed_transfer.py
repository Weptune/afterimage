"""Pass 7F: Bayesian Optimal Experimental Design (BOED) over Multi-Hypothesis Epistemic
Ensemble vs Automatic Halfway (0.50) vs Generic tellsMost — 60 Strictly Layout-Disjoint
Multi-Plank Courses (360 COMPLETELY UNSEEN Test Interventions, Zero Lookahead, Equal Cost!).

Tests whether true BOED (`chooseDiagnosticReleaseBOED` minimizing Expected Posterior
Counterfactual Risk across generic unseen probes over safe range [0.30, 0.45, 0.50, 0.58, 0.72])
improves cross-intervention transfer to unseen starts {0.35, 0.65, 0.80} and unseen moved planks
under the REPAIRED fail-closed dual-clip verifier!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass2_acquisition import course_bootstrap_ci
from pass7e_epistemic_transfer_benchmark import pad_track_fixed_duration
from sim_courses import SETUP, course_id, course_ood, layout_fingerprint, make_view, render_empty_bg, resample_truth_on_grid, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")
SAFE_DIAG_FRACS = [0.30, 0.45, 0.50, 0.58, 0.72]  # Safe range (no stalling 0.24; disjoint from test!)
TEST_STARTS = (0.35, 0.65, 0.80)


def gen_boed_course(seed: int):
    c = course_id(seed) if (seed % 2 == 0) else course_ood(seed)
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(seed + 555).uniform(0.82, 0.97))
    scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

    t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts1 = pad_track_fixed_duration(simulate_track(c, see, t1, track_seed=seed * 10 + 1), c["fps"])
    bg = render_empty_bg(c, see, half_res=True)

    demo2_by_frac = {}
    for fi, fr in enumerate(SAFE_DIAG_FRACS):
        t2 = SETUP.run(c, fr * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        demo2_by_frac[str(fr)] = pad_track_fixed_duration(simulate_track(c, see, t2, track_seed=seed * 10 + 30 + fi), c["fps"])

    r_q = np.random.default_rng(seed + 777)
    mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
    table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
    plank_ends = [ends(p) for p in P[:-1]]
    plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

    q_obs, q_tgt = [], []
    for qi, sf in enumerate(TEST_STARTS):
        tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
        q_obs.append({"qid": qi, "kind": "start", "share": sf, "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
        q_tgt.append({"kind": "start", "uv_true": uv_t.tolist(), "vis_true": vis_t.tolist()})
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
        q_tgt.append({"kind": "moved", "uv_true": uv_t.tolist(), "vis_true": vis_t.tolist()})

    obs = {
        "seed": seed, "regime": c["regime"], "fps": c["fps"], "size": c["size"],
        "inside": "hollow" if c["inertia"] > 0.5 else "solid",
        "points_demo1": pts1, "demo2_by_frac": demo2_by_frac,
        "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click,
        "queries": q_obs,
    }
    tgt = {"seed": seed, "regime": c["regime"], "scale": scale, "queries": q_tgt}
    return obs, tgt, bg


JS_BOED_EVAL = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond, tellsMost } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { canonicalizeFusedResult, computeCanonicalCounterfactualSpread, verifyDualClipFusion } from './export_production/epistemic_selector.mjs'
import { buildPlausibleEnsemble, chooseDiagnosticReleaseBOED } from './export_production/epistemic_ensemble_planner.mjs'

await initPhysics()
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

const [batchDir] = process.argv.slice(2)
const man = JSON.parse(readFileSync(`${batchDir}/manifest.json`, 'utf8'))
const out = []

for (const item of man) {
  const obs = JSON.parse(readFileSync(`${batchDir}/${item.obs_file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${batchDir}/${item.bg_file}`))
  const pts = obs.points_demo1, seen = [pts.findIndex(Boolean), pts.findLastIndex(Boolean)]
  let got = null
  try {
    got = learnFilm(pts, obs.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } })
  } catch {}
  if (!got) { out.push({ id: item.id, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  // 1. CAUSAL EXPERIMENT DESIGN (ZERO test queries visible!)
  const tBoed0 = performance.now()
  const ens = buildPlausibleEnsemble(got, added)
  const boed = chooseDiagnosticReleaseBOED(got, ens, SAFE_FRACS)
  const boedMs = performance.now() - tBoed0
  const fracBoed = boed.chosen_frac

  const baseW = changeCourse(got, { added }).course.world
  const startOn = course.model.start.on ?? 0, ss = baseW.surfaces[startOn], lowerAtB = ss.b[1] >= ss.a[1]
  const startsS = SAFE_FRACS.map(f => Math.max(2, Math.min(ss.long - 2, lowerAtB ? (1 - f) * ss.long : f * ss.long)))
  const tTm0 = performance.now()
  let fracTM = 0.50
  try {
    const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: null })
    let bestL = Infinity
    tm.list.forEach((x, idx) => { if (Number.isFinite(x.left) && x.left < bestL) { bestL = x.left; fracTM = SAFE_FRACS[idx] } })
  } catch {}
  const tmMs = performance.now() - tTm0

  const q1 = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    return { ok: true, uv1: sp.uv, ask_binary: sp.ask_binary, ask_two_part: sp.ask_two_part, max_spread_m: sp.max_spread_m }
  })

  const cache = new Map()
  const evalFrac = frac => {
    if (cache.has(frac)) return cache.get(frac)
    const pts2 = obs.demo2_by_frac[String(frac)]
    let gRep = null, gLeg = null, gate = null
    try {
      const cand = learnSecond(got, pts2, obs.fps, { added, draws: 10 })
      if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
      const canon = canonicalizeFusedResult(cand)
      gate = verifyDualClipFusion(got, canon)
      if (gate.accepted) gRep = canon
    } catch (e) { gate = { accepted: false, reason: String(e.message ?? e) } }
    const rollAll = g2 => {
      if (!g2) return null
      const s2 = matchPlanks(g2, obs.plank_ends_for_match)
      return obs.queries.map(q => {
        const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
        try { const nw = changeCourse(g2, ch2).course; return run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
      })
    }
    const r = { frac, rep_ok: Boolean(gRep), leg_ok: Boolean(gLeg), gate_reason: gate?.reason ?? null, uvs_rep: rollAll(gRep), uvs_leg: rollAll(gLeg) }
    cache.set(frac, r)
    return r
  }

  out.push({
    id: item.id, fit_ok: true, boed_ms: Number(boedMs.toFixed(1)), tm_ms: Number(tmMs.toFixed(1)),
    frac_boed: fracBoed, frac_tm: fracTM,
    boed_prior_mm: boed.prior_risk_mm, boed_post_mm: boed.chosen_stats?.expected_post_risk_mm ?? null,
    queries: q1, f50: evalFrac(0.50), f_tm: evalFrac(fracTM), f_boed: evalFrac(fracBoed),
  })
}
writeFileSync(`${batchDir}/boed_out.json`, JSON.stringify(out))
"""


def main():
    t0 = time.perf_counter()
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_ood(s)) for s in range(70000, 70080)}
        | {layout_fingerprint(course_id(s)) for s in range(80000, 80105)}
    )
    seeds = []
    cand_s = 89000
    while len(seeds) < 60:
        cc = course_id(cand_s) if (cand_s % 2 == 0) else course_ood(cand_s)
        fp = layout_fingerprint(cc)
        if len(cc["planks"]) >= 3 and fp not in used_fps:
            seeds.append(cand_s)
            used_fps.add(fp)
        cand_s += 1

    with ProcessPoolExecutor(max_workers=4) as pool:
        sim_out = list(pool.map(gen_boed_course, seeds))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    js_path = os.path.join(HERE, "_tmp_p7f_boed.mjs")
    open(js_path, "w", encoding="utf-8").write(JS_BOED_EVAL)
    cs = max(1, math.ceil(len(seeds) / 8))
    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + cs]] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, "_tmp_p7f")
    os.makedirs(tmp_root, exist_ok=True)
    def run_ch(items):
        cdir = tempfile.mkdtemp(prefix="p7f_", dir=tmp_root)
        try:
            man = []
            for idx, (o, bg) in enumerate(items):
                of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
                json.dump(o, open(os.path.join(cdir, of), "w"))
                open(os.path.join(cdir, bf), "wb").write(bg.tobytes())
                man.append({"id": o["seed"], "obs_file": of, "bg_file": bf})
            json.dump(man, open(os.path.join(cdir, "manifest.json"), "w"))
            p = subprocess.run(["node", js_path, cdir], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(cdir, "boed_out.json")))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for ch in pool.map(run_ch, chunks) for r in ch]
    finally:
        if os.path.exists(js_path): os.remove(js_path)
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = len(seeds) * 6
    cidx = np.arange(N) // 6
    kind = np.zeros(N, int)
    m_two = np.zeros(N, bool)
    f1 = np.zeros(N, bool)
    p50_r = np.zeros(N, bool); ptm_r = np.zeros(N, bool); pbo_r = np.zeros(N, bool)
    p50_l = np.zeros(N, bool); ptm_l = np.zeros(N, bool); pbo_l = np.zeros(N, bool)
    boed_ms, tm_ms, boed_fracs, tm_fracs = [], [], [], []
    fit_ok_c = 0

    for ci, s in enumerate(seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        if js.get("fit_ok"):
            fit_ok_c += 1
            boed_ms.append(js["boed_ms"]); tm_ms.append(js["tm_ms"])
            boed_fracs.append(js["frac_boed"]); tm_fracs.append(js["frac_tm"])
        for qi in range(6):
            gi = ci * 6 + qi; kind[gi] = 0 if qi < 3 else 1
            if not js.get("fit_ok") or not js["queries"][qi].get("ok"): continue
            jq = js["queries"][qi]; qt = t["queries"][qi]
            uv_t = np.array(qt["uv_true"], float); vis = np.array(qt["vis_true"], bool)
            v1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            f1[gi] = v1; m_two[gi] = bool(jq["ask_two_part"])
            def sc2(src, key):
                uvs = js[src][key]
                return score_uv_path(np.array(uvs[qi], float), uv_t, vis, sc)["all_30mm"] if (uvs and uvs[qi] is not None) else v1
            p50_r[gi], ptm_r[gi], pbo_r[gi] = sc2("f50", "uvs_rep"), sc2("f_tm", "uvs_rep"), sc2("f_boed", "uvs_rep")
            p50_l[gi], ptm_l[gi], pbo_l[gi] = sc2("f50", "uvs_leg"), sc2("f_tm", "uvs_leg"), sc2("f_boed", "uvs_leg")

    res = {
        "seeds": f"{seeds[0]}..{seeds[-1]}", "n_courses": len(seeds), "fit_ok_courses": fit_ok_c, "total_q": N,
        "boed_med_ms": round(float(np.median(boed_ms)), 1), "tm_med_ms": round(float(np.median(tm_ms)), 1),
        "boed_frac_counts": {str(f): boed_fracs.count(f) for f in SAFE_DIAG_FRACS},
        "tm_frac_counts": {str(f): tm_fracs.count(f) for f in SAFE_DIAG_FRACS},
        "wall_s": round(time.perf_counter() - t0, 1),
        "repaired_gate_v3": {}, "legacy_gate": {},
    }
    print(f"\n=== Pass 7F: BOED Epistemic Planner vs Generic tellsMost vs Halfway (60 disjoint courses / 360 unseen queries, fit_ok={fit_ok_c}, {res['wall_s']}s) ===", flush=True)
    print(f"  Latency med: BOED={res['boed_med_ms']}ms vs tellsMost={res['tm_med_ms']}ms | BOED fracs={res['boed_frac_counts']} | TM fracs={res['tm_frac_counts']}", flush=True)
    for g_lbl, d_out, v50, vtm, vbo in [
        ("REPAIRED FAIL-CLOSED GATE v3", res["repaired_gate_v3"], p50_r, ptm_r, pbo_r),
        ("LEGACY POOLED-RESIDUAL", res["legacy_gate"], p50_l, ptm_l, pbo_l),
    ]:
        print(f"  --- {g_lbl} ---", flush=True)
        for mode_lbl, msk in [("always_two", np.ones(N, bool)), ("sel_two_part_45mm", m_two)]:
            b50 = np.where(msk, v50, f1); btm = np.where(msk, vtm, f1); bbo = np.where(msk, vbo, f1)
            for nm, vec in [(f"{mode_lbl}:one_film", f1), (f"{mode_lbl}:halfway_50", b50), (f"{mode_lbl}:generic_tellsMost", btm), (f"{mode_lbl}:BOED_epistemic", bbo)]:
                d = {
                    "correct": int(vec.sum()), "all30": round(float(vec.mean()), 4),
                    "starts_all30": round(float(vec[kind == 0].mean()), 4),
                    "moved_all30": round(float(vec[kind == 1].mean()), 4),
                    "rescued": int(((~f1) & vec).sum()), "broken": int((f1 & (~vec)).sum()),
                    "vs_f1": course_bootstrap_ci(vec, f1, cidx),
                    "vs_50": course_bootstrap_ci(vec, b50, cidx),
                }
                d_out[nm] = d
                print(f"    {nm:34s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) [st={d['starts_all30']*100:4.1f}% mv={d['moved_all30']*100:4.1f}%] +{d['rescued']:2d}/-{d['broken']:2d} | vs_50={d['vs_50']['diff']*100:+5.2f}pp [{d['vs_50']['ci95'][0]*100:+.2f},{d['vs_50']['ci95'][1]*100:+.2f}]", flush=True)

    json.dump(res, open(os.path.join(OUT_DIR, "pass7f_boed_transfer_60c.json"), "w"), indent=2)
    print("\nSaved outputs_v2/pass7f_boed_transfer_60c.json", flush=True)


if __name__ == "__main__":
    main()
