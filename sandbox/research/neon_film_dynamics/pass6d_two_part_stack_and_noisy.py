"""Pass 6D: End-to-End Evaluation of the cal-Locked Two-Part Epistemic Uncertainty Selector
   `ask = nom_hit_untouched OR (max_ens_spread_m > 0.045)` (tau_cal = 45 mm locked on `cal`!)
combined with:
  Part A: Noisy Human UI Ablation on `dev_id` (480q: ±3 px start, ±4 px / ±1.5 deg move, ±4 px match)
  Part B: Safe-Range Query-Aware `tellsMost` + `safe_second_fit.mjs` Strict Dual-Clip Gate
          on `dev_id` (480q) and `dev_ood` (480q), comparing:
            - always_one
            - binary_untouched + fixed50 (strict gate)
            - binary_untouched + Safe-Range QA tellsMost (strict gate)
            - two_part_uncertainty (tau=45mm) + fixed50 (strict gate)
            - two_part_uncertainty (tau=45mm) + Safe-Range QA tellsMost (strict & legacy gate)
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, run_js_chunk, score_uv_path
from pass2_noisy_inputs import perturb_obs_user_inputs
from pass3c_combined_eval import clustered_ci
from pass3d_active_advisor import gen_course_with_cand_demo2
from sim_courses import generate_one_course

OUT_DIR = os.path.join(HERE, "outputs_v2")
TAU_CAL_M = 0.045  # Strictly locked on `cal` (65000..65059) in Pass 6C!

JS_TWO_PART_STACK = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond, tellsMost } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { verifyDualClipFusion } from './safe_second_fit.mjs'

await initPhysics()
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const SAFE_FRACS = [0.30, 0.45, 0.50, 0.58, 0.72]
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

  const baseCourse = changeCourse(got, { added }).course, baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0, ss = baseW.surfaces[startOn], lowerAtB = ss.b[1] >= ss.a[1]
  const fracToS = frac => lowerAtB ? (1 - frac) * ss.long : frac * ss.long
  const startsS = SAFE_FRACS.map(f => Math.max(2, Math.min(ss.long - 2, fracToS(f))))

  const baseQ = [], asksBin = [], asksTwo = []
  for (const q of obs.queries) {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) { baseQ.push({ ok: false }); continue }
    const r1 = rolloutWithSpread(got, ch)
    baseQ.push({ ok: true, uv1: r1.uv, unt: r1.unt, max_spread_m: r1.maxSpreadM, two_part: r1.twoPart })
    const askObj = q.kind === 'start'
      ? { s: Math.max(0, Math.min(ss.long, ch.at)), changes: {} }
      : { s: baseCourse.begin.s, changes: ch.moved ? { moved: ch.moved } : {} }
    if (r1.unt) asksBin.push(askObj)
    if (r1.twoPart) asksTwo.push(askObj)
  }
  if (!asksTwo.length) { out.push({ id: item.id, fit_ok: true, any_two: false, queries: baseQ }); continue }

  const pickTM = asksArg => {
    if (!asksArg.length) return 0.50
    let bestF = 0.50, bestL = Infinity
    try {
      const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: asksArg })
      tm.list.forEach((it, idx) => { if (Number.isFinite(it.left) && it.left < bestL) { bestL = it.left; bestF = SAFE_FRACS[idx] } })
    } catch {}
    return bestF
  }
  const fBin = pickTM(asksBin)
  const fTwo = pickTM(asksTwo)

  const cache = new Map()
  const evalFrac = frac => {
    if (cache.has(frac)) return cache.get(frac)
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
      return obs.queries.map(q => {
        const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
        try {
          const nw = changeCourse(g2, ch2).course
          return run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5])
        } catch { return null }
      })
    }
    const r = { frac, uvs_leg: rollAll(gLeg), uvs_str: rollAll(gStr) }
    cache.set(frac, r)
    return r
  }
  out.push({
    id: item.id, fit_ok: true, any_two: true, queries: baseQ,
    f50: evalFrac(0.50), f_bin: evalFrac(fBin), f_two: evalFrac(fTwo),
  })
}
writeFileSync(`${batchDir}/two_part_stack_out.json`, JSON.stringify(out))
"""


def run_noisy_ui_part():
    t0 = time.perf_counter()
    start_seed, n_courses, regime = SPLIT_SPECS["dev_id"]
    seeds = list(range(start_seed, start_seed + n_courses))
    with ProcessPoolExecutor(max_workers=6) as pool:
        sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
    noisy_pairs = [(perturb_obs_user_inputs(obs, obs["seed"] + 424242), bg) for obs, tgt, bg in sim_out]
    tgt_by = {obs["seed"]: tgt for obs, tgt, bg in sim_out}

    cs = max(1, math.ceil(len(seeds) / 8))
    chunks = [noisy_pairs[i:i + cs] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, "_tmp_p6d_noisy")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            js_rows = [r for ch in pool.map(lambda c: run_js_chunk(c, tmp_root), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in js_rows}

    N = n_courses * 6
    cidx = np.arange(N) // 6
    f1 = np.zeros(N, bool); f2 = np.zeros(N, bool)
    m_bin = np.zeros(N, bool); m_two = np.zeros(N, bool)
    ri = 0
    for s in seeds:
        js = js_by[s]; tgt = tgt_by[s]; sc = float(tgt["scale"])
        for qi in range(6):
            if js.get("fit_ok") and js["queries"][qi].get("ok"):
                jq = js["queries"][qi]; qt = tgt["queries"][qi]
                uv_t = np.array(qt["uv_true"], float); vis = np.array(qt["vis_true"], bool)
                p1 = score_uv_path(np.array(jq["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                p2 = score_uv_path(np.array(jq["film2_uv"], float), uv_t, vis, sc)["all_30mm"] if jq.get("film2_uv") is not None else p1
                f1[ri] = p1; f2[ri] = p2
                unt = bool(jq["film1"]["nom_hit_untouched"])
                cf = np.array(jq["film1"]["contact_feats"], float)
                es = np.array(jq["film1"]["ens_spread"], float)
                max_es = float(np.where(cf[:, 9] < 0.5, es, 0.0).max())
                m_bin[ri] = unt
                m_two[ri] = unt or (max_es > TAU_CAL_M)
            ri += 1

    res = {"wall_s": round(time.perf_counter() - t0, 1), "methods": {}}
    print("\n=== Pass 6D-A: Noisy Human UI Ablation on dev_id (480q, tau_cal=45mm) ===", flush=True)
    for nm, mask in [("always_one", np.zeros(N, bool)), ("always_two", np.ones(N, bool)), ("binary_untouched", m_bin), ("two_part_uncertainty", m_two)]:
        p = np.where(mask, f2, f1)
        d = {
            "correct": int(p.sum()), "all30": round(float(p.mean()), 4),
            "asked": int(mask.sum()), "saved_second_pct": round(100.0 * (1.0 - mask.mean()), 2),
            "rescued": int((mask & (~f1) & f2).sum()), "broken": int((mask & f1 & (~f2)).sum()),
            "vs_f1": clustered_ci(p, f1, cidx), "vs_f2": clustered_ci(p, f2, cidx),
        }
        res["methods"][nm] = d
        print(f"  {nm:21s}: {d['correct']:3d}/480 ({d['all30']*100:5.1f}%) ask={d['asked']:3d} (save2={d['saved_second_pct']:5.1f}%) +{d['rescued']:2d}/-{d['broken']:2d} | vs_f2={d['vs_f2']['diff_pp']:+5.2f}pp", flush=True)
    return res


def run_stack_split(sp: str, js_path: str):
    start_seed, n_courses, regime = SPLIT_SPECS[sp]
    inp = np.load(os.path.join(HERE, "data", sp, "inputs.npz"))
    tgt_np = np.load(os.path.join(HERE, "data", sp, "targets.npz"))
    in_f = inp["contact_feats"][:, :, 9] < 0.5
    max_es = np.where(in_f, inp["ens_spread"], 0.0).max(axis=1)
    two_mask = inp["query_ok"].astype(bool) & (inp["nom_hit_untouched"].astype(bool) | (max_es > TAU_CAL_M))
    flagged_courses = sorted(set(int(inp["course_idx"][i]) for i in range(len(two_mask)) if two_mask[i]))
    flagged_seeds = [start_seed + ci for ci in flagged_courses]

    with ProcessPoolExecutor(max_workers=2) as pool:
        sim_out = list(pool.map(gen_course_with_cand_demo2, [(s, regime) for s in flagged_seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    cs = max(1, math.ceil(len(flagged_seeds) / 4))
    chunks = [[(obs_by[s], bg_by[s]) for s in flagged_seeds[i:i + cs]] for i in range(0, len(flagged_seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_p6d_st_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    def run_ch(items):
        cdir = tempfile.mkdtemp(prefix="p6d_", dir=tmp_root)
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
            return json.load(open(os.path.join(cdir, "two_part_stack_out.json")))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = [r for ch in pool.map(run_ch, chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = n_courses * 6
    cidx = np.arange(N) // 6
    base_f1 = tgt_np["film1_all30"].astype(bool).copy()
    vecs = {k: base_f1.copy() for k in ("f1", "bin_50_str", "bin_qatm_str", "two_50_str", "two_qatm_str", "two_qatm_leg")}
    asks_bin = np.zeros(N, bool); asks_two = np.zeros(N, bool)
    for ci, s in zip(flagged_courses, flagged_seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        if not js.get("fit_ok") or not js.get("any_two"): continue
        for qi in range(6):
            gi = ci * 6 + qi; jq = js["queries"][qi]
            if not jq.get("ok"): continue
            uv_t = np.array(t["queries"][qi]["uv_true"], float); vis = np.array(t["queries"][qi]["vis_true"], bool)
            p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            vecs["f1"][gi] = p1
            is_b = bool(jq["unt"]); is_t = bool(jq["two_part"])
            asks_bin[gi] = is_b; asks_two[gi] = is_t
            def sc_from(src, uk):
                uvs = js[src][uk]
                return score_uv_path(np.array(uvs[qi], float), uv_t, vis, sc)["all_30mm"] if (uvs and uvs[qi] is not None) else p1
            vecs["bin_50_str"][gi] = sc_from("f50", "uvs_str") if is_b else p1
            vecs["bin_qatm_str"][gi] = sc_from("f_bin", "uvs_str") if is_b else p1
            vecs["two_50_str"][gi] = sc_from("f50", "uvs_str") if is_t else p1
            vecs["two_qatm_str"][gi] = sc_from("f_two", "uvs_str") if is_t else p1
            vecs["two_qatm_leg"][gi] = sc_from("f_two", "uvs_leg") if is_t else p1

    out = {"split": sp, "asks_bin": int(asks_bin.sum()), "asks_two": int(asks_two.sum()), "results": {}}
    print(f"\n=== Pass 6D-B: Two-Part Uncertainty + Safe-Range QA tellsMost + Strict Gate | {sp} (asks: bin={int(asks_bin.sum())}, two={int(asks_two.sum())}) ===", flush=True)
    for k, v in vecs.items():
        d = {
            "correct": int(v.sum()), "all30": round(float(v.mean()), 4),
            "rescued": int(((~vecs["f1"]) & v).sum()), "broken": int((vecs["f1"] & (~v)).sum()),
            "vs_f1": clustered_ci(v, vecs["f1"], cidx),
            "vs_bin_qatm": clustered_ci(v, vecs["bin_qatm_str"], cidx),
        }
        out["results"][k] = d
        print(f"  {k:14s}: {d['correct']:3d}/480 ({d['all30']*100:5.1f}%) +{d['rescued']:2d}/-{d['broken']:2d} | vs_f1={d['vs_f1']['diff_pp']:+5.2f}pp {d['vs_f1']['ci95_pp']} | vs_bin_qatm={d['vs_bin_qatm']['diff_pp']:+5.2f}pp", flush=True)
    return out


def main():
    res = {"tau_cal_m": TAU_CAL_M}
    res["noisy_ui_dev_id"] = run_noisy_ui_part()
    js_path = os.path.join(HERE, "_tmp_p6d_stack.mjs")
    open(js_path, "w", encoding="utf-8").write(JS_TWO_PART_STACK)
    try:
        res["dev_id_stack"] = run_stack_split("dev_id", js_path)
        res["dev_ood_stack"] = run_stack_split("dev_ood", js_path)
    finally:
        if os.path.exists(js_path): os.remove(js_path)
    json.dump(res, open(os.path.join(OUT_DIR, "pass6d_two_part_stack_and_noisy.json"), "w"), indent=2)
    print("\nSaved outputs_v2/pass6d_two_part_stack_and_noisy.json", flush=True)


if __name__ == "__main__":
    main()
