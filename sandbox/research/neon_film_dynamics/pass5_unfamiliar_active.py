"""Pass 5A: Evaluate the Full Winning Active Stack on Genuinely Unfamiliar Environments
(`dev_unfamiliar`, 40 courses / 240 queries: zigzag_4plank, steep_rebound, extreme_contrast).

Compares strictly observable pipelines (all candidate Demo-2 fractions {0.30, 0.45, 0.50,
0.58, 0.72} disjoint from eval starts {0.35, 0.65, 0.80}):
  1. always_one_frozen
  2. demo1_refit_v2 (1-film only)
  3. always_two_fixed50 (legacy & strict dual-clip gate)
  4. binary_rule + fixed50 (strict gate)
  5. binary_rule + Safe-Range Query-Aware tellsMost (strict & legacy gate)
  6. FULL STACK: Demo-1 Refit v2 + Binary Rule + Safe-Range Query-Aware tellsMost (strict gate)
Reports per-family breakdowns (zigzag_4plank, steep_rebound, extreme_contrast) and CIs!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass3c_combined_eval import clustered_ci
from sim_courses import SETUP, make_view, render_empty_bg, resample_truth_on_grid, simulate_track
from sim_unfamiliar import course_unfamiliar

OUT_DIR = os.path.join(HERE, "outputs_v2")
SAFE_FRACS = [0.30, 0.45, 0.50, 0.58, 0.72]


def gen_unfamiliar_with_cands(seed: int):
    c = course_unfamiliar(seed)
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.96))
    scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

    t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts1 = simulate_track(c, see, t1, track_seed=seed * 10 + 1)
    bg_rgba = render_empty_bg(c, see, half_res=True)

    demo2_by_frac = {}
    for fi, frac in enumerate(SAFE_FRACS):
        t2 = SETUP.run(c, frac * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        demo2_by_frac[str(frac)] = simulate_track(c, see, t2, track_seed=seed * 10 + 20 + fi)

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
        q_tgt.append({"uv_true": uv_t.tolist(), "vis_true": vis_t.tolist()})
    for mi in range(3):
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
        q_obs.append({"qid": 3 + mi, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
        q_tgt.append({"uv_true": uv_t.tolist(), "vis_true": vis_t.tolist()})

    obs = {
        "seed": seed, "family": c["family"], "fps": c["fps"], "size": c["size"],
        "inside": "hollow" if c["inertia"] > 0.5 else "solid",
        "points_demo1": pts1, "demo2_by_frac": demo2_by_frac,
        "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click,
        "queries": q_obs,
    }
    tgt = {"seed": seed, "family": c["family"], "scale": scale, "queries": q_tgt}
    return obs, tgt, bg_rgba


JS_UNFAM_RUNNER = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond, tellsMost } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { verifyDualClipFusion } from './safe_second_fit.mjs'
import { refineDemo1WithAdded } from './export_production/demo1_refit_v2.mjs'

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
    const sv = (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1]
    return { added, at: sv }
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

const [batchDir] = process.argv.slice(2)
const man = JSON.parse(readFileSync(`${batchDir}/obs_manifest.json`, 'utf8'))
const out = []
for (const item of man) {
  const obs = JSON.parse(readFileSync(`${batchDir}/${item.obs_file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${batchDir}/${item.bg_file}`))
  const pts = obs.points_demo1, seen = [pts.findIndex(Boolean), pts.findLastIndex(Boolean)]
  let got = null
  try { got = learnFilm(pts, obs.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } }) } catch {}
  if (!got) { out.push({ id: item.id, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  // Demo-1 Refit v2
  const ref2 = refineDemo1WithAdded(got, pts, added, { W })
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

  // Pick Safe-Range Query-Aware tellsMost frac (only if any flagged, else 0.50 for always_two)
  let bestF = 0.50
  if (flaggedAsks.length) {
    let bestL = Infinity
    try {
      const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: flaggedAsks })
      tm.list.forEach((it, idx) => { if (Number.isFinite(it.left) && it.left < bestL) { bestL = it.left; bestF = SAFE_FRACS[idx] } })
    } catch {}
  }

  const evalFrac = frac => {
    const pts2 = obs.demo2_by_frac[String(frac)]
    let gLeg = null, gStr = null
    try {
      const cand = learnSecond(got, pts2, obs.fps, { added, draws: 10 })
      if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
      if (verifyDualClipFusion(got, cand).accepted) gStr = cand
    } catch {}
    const rollAll = g2 => {
      if (!g2) return null
      const s2 = matchPlanks(g2, obs.plank_ends_for_match)
      return obs.queries.map(q => { const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null; try { return rolloutUv(g2, ch2).uv } catch { return null } })
    }
    return { frac, leg_ok: Boolean(gLeg), str_ok: Boolean(gStr), uvs_leg: rollAll(gLeg), uvs_str: rollAll(gStr) }
  }
  const f50 = evalFrac(0.50)
  const fQA = bestF === 0.50 ? f50 : evalFrac(bestF)
  out.push({ id: item.id, fit_ok: true, ref2_accepted: ref2.accepted, any_flagged: flaggedAsks.length > 0, queries: baseQ, f50, f_qa: fQA })
}
writeFileSync(`${batchDir}/unfam_active_out.json`, JSON.stringify(out))
"""


def main():
    t0 = time.perf_counter()
    seeds = list(range(75000, 75040))
    with ProcessPoolExecutor(max_workers=6) as pool:
        sim_out = list(pool.map(gen_unfamiliar_with_cands, seeds))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    js_path = os.path.join(HERE, "_tmp_unfam_active.mjs")
    open(js_path, "w", encoding="utf-8").write(JS_UNFAM_RUNNER)
    tmp_root = os.path.join(OUT_DIR, "_tmp_unfam_act")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        cs = 5
        chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + cs]] for i in range(0, len(seeds), cs)]
        def run_ch(items):
            cdir = tempfile.mkdtemp(prefix="ua_", dir=tmp_root)
            try:
                man = []
                for idx, (o, bg) in enumerate(items):
                    of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
                    json.dump(o, open(os.path.join(cdir, of), "w"))
                    open(os.path.join(cdir, bf), "wb").write(bg.tobytes())
                    man.append({"id": o["seed"], "obs_file": of, "bg_file": bf})
                json.dump(man, open(os.path.join(cdir, "obs_manifest.json"), "w"))
                p = subprocess.run(["node", js_path, cdir], capture_output=True, text=True, check=False)
                if p.returncode != 0: raise RuntimeError(p.stderr)
                return json.load(open(os.path.join(cdir, "unfam_active_out.json")))
            finally:
                shutil.rmtree(cdir, ignore_errors=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for ch in pool.map(run_ch, chunks) for r in ch]
    finally:
        if os.path.exists(js_path): os.remove(js_path)
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = len(seeds) * 6
    cidx = np.arange(N) // 6
    fams = []
    vecs = {k: np.zeros(N, bool) for k in (
        "f1", "refit_v2", "always2_50_leg", "always2_50_str",
        "bin_50_str", "bin_qa_tm_str", "bin_qa_tm_leg", "full_stack_str"
    )}
    flag = np.zeros(N, bool)
    for ci, s in enumerate(seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        for qi in range(6):
            gi = ci * 6 + qi
            fams.append(t["family"])
            if not js.get("fit_ok") or not js["queries"][qi].get("ok"):
                continue
            jq = js["queries"][qi]
            uv_t, vis = np.array(t["queries"][qi]["uv_true"], float), np.array(t["queries"][qi]["vis_true"], bool)
            p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            pr2 = score_uv_path(np.array(jq["uv_ref2"], float), uv_t, vis, sc)["all_30mm"]
            f50_l = score_uv_path(np.array(js["f50"]["uvs_leg"][qi], float), uv_t, vis, sc)["all_30mm"] if (js["f50"]["uvs_leg"] and js["f50"]["uvs_leg"][qi] is not None) else p1
            f50_s = score_uv_path(np.array(js["f50"]["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (js["f50"]["uvs_str"] and js["f50"]["uvs_str"][qi] is not None) else p1
            fqa_l = score_uv_path(np.array(js["f_qa"]["uvs_leg"][qi], float), uv_t, vis, sc)["all_30mm"] if (js["f_qa"]["uvs_leg"] and js["f_qa"]["uvs_leg"][qi] is not None) else p1
            fqa_s = score_uv_path(np.array(js["f_qa"]["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (js["f_qa"]["uvs_str"] and js["f_qa"]["uvs_str"][qi] is not None) else p1
            fqa_s_fb = score_uv_path(np.array(js["f_qa"]["uvs_str"][qi], float), uv_t, vis, sc)["all_30mm"] if (js["f_qa"]["uvs_str"] and js["f_qa"]["uvs_str"][qi] is not None) else pr2

            flag[gi] = bool(jq["unt"])
            vecs["f1"][gi] = p1
            vecs["refit_v2"][gi] = pr2
            vecs["always2_50_leg"][gi] = f50_l
            vecs["always2_50_str"][gi] = f50_s
            vecs["bin_50_str"][gi] = f50_s if flag[gi] else p1
            vecs["bin_qa_tm_str"][gi] = fqa_s if flag[gi] else p1
            vecs["bin_qa_tm_leg"][gi] = fqa_l if flag[gi] else p1
            vecs["full_stack_str"][gi] = fqa_s_fb if flag[gi] else pr2

    fams = np.array(fams)
    out = {
        "split": "dev_unfamiliar", "n_courses": len(seeds), "total_q": N,
        "asked_q": int(flag.sum()), "saved_second_q_pct": round(100.0 * (1.0 - flag.mean()), 2),
        "online_courses_bought": len(set(cidx[flag])),
        "wall_s": round(time.perf_counter() - t0, 1),
        "overall": {}, "by_family": {},
    }
    print(f"\n=== PASS 5A: UNFAMILIAR GEOMETRY HOLDOUT ACTIVE STACK (asked={int(flag.sum())}/{N}, courses={out['online_courses_bought']}/40) ===", flush=True)
    for k, v in vecs.items():
        d = {"correct": int(v.sum()), "all30": round(float(v.mean()), 4),
             "rescued": int(((~vecs["f1"]) & v).sum()), "broken": int((vecs["f1"] & (~v)).sum()),
             "vs_f1": clustered_ci(v, vecs["f1"], cidx)}
        out["overall"][k] = d
        print(f"  {k:18s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) | +{d['rescued']}/-{d['broken']} | vs_f1={d['vs_f1']['diff_pp']:+5.2f}pp {d['vs_f1']['ci95_pp']}", flush=True)

    for fam in ("zigzag_4plank", "steep_rebound", "extreme_contrast"):
        m = fams == fam
        out["by_family"][fam] = {k: {"correct": int(v[m].sum()), "n": int(m.sum()), "all30": round(float(v[m].mean()), 4)} for k, v in vecs.items()}
        print(f"  [{fam:16s} n={int(m.sum())}] f1={vecs['f1'][m].mean()*100:5.1f}% | ref2={vecs['refit_v2'][m].mean()*100:5.1f}% | "
              f"2f50_s={vecs['always2_50_str'][m].mean()*100:5.1f}% | bin50={vecs['bin_50_str'][m].mean()*100:5.1f}% | "
              f"full_stack={vecs['full_stack_str'][m].mean()*100:5.1f}%", flush=True)

    json.dump(out, open(os.path.join(OUT_DIR, "pass5a_unfamiliar_active.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
