"""Pass 3D Iteration #2: Safe-Range & Query-Aware `tellsMost` Active Advisor on dev_id & dev_ood.

Hypothesis from Pass 3D v1:
  `tellsMost` over {0.20, 0.30, 0.45, 0.50, 0.58, 0.72} beat fixed-50% by +2.08 pp (strict) /
  +3.4 pp (legacy) on `dev_ood` (67.9% / 69.4%), yet dipped -1.88 pp on `dev_id` because it
  frequently selected the ultra-low 0.20 release fraction (low kinetic energy / short track)
  and used generic default `asks` instead of the actual flagged counterfactual queries.

Here we test two clean, zero-leakage refinements (still 100% disjoint from eval starts
{0.35, 0.65, 0.80}):
  1. `tm_safe_generic`: tellsMost over {0.30, 0.45, 0.50, 0.58, 0.72} (dropping stalling 0.20)
  2. `tm_safe_query_aware`: tellsMost over {0.30, 0.45, 0.50, 0.58, 0.72} passing the ACTUAL
     flagged counterfactual query changes as `asks`!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from pass3d_active_advisor import gen_course_with_cand_demo2

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_SAFE_TM = r"""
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
const SAFE_FRACS = [0.30, 0.45, 0.50, 0.58, 0.72] // drops stalling 0.20; disjoint from {0.35, 0.65, 0.80}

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

  const baseCourse = changeCourse(got, { added }).course, baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0, ss = baseW.surfaces[startOn], lowerAtB = ss.b[1] >= ss.a[1]
  const fracToS = frac => lowerAtB ? (1 - frac) * ss.long : frac * ss.long
  const startsS = SAFE_FRACS.map(f => Math.max(2, Math.min(ss.long - 2, fracToS(f))))

  const baseQ = [], flaggedAsks = []
  for (const q of obs.queries) {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) { baseQ.push({ ok: false }); continue }
    const r1 = rolloutUv(got, ch)
    baseQ.push({ ok: true, uv1: r1.uv, unt: r1.unt })
    if (r1.unt) {
      if (q.kind === 'start') flaggedAsks.push({ s: Math.max(0, Math.min(ss.long, ch.at)), changes: {} })
      else flaggedAsks.push({ s: baseCourse.begin.s, changes: ch.moved ? { moved: ch.moved } : {} })
    }
  }
  if (!flaggedAsks.length) { out.push({ id: item.id, fit_ok: true, any_flagged: false, queries: baseQ }); continue }

  const pickTM = asksArg => {
    let bestF = 0.50, bestL = Infinity
    try {
      const tm = tellsMost(got, startsS, { added, seconds: 3.0, asks: asksArg })
      tm.list.forEach((it, idx) => { if (Number.isFinite(it.left) && it.left < bestL) { bestL = it.left; bestF = SAFE_FRACS[idx] } })
    } catch {}
    return bestF
  }
  const fGen = pickTM(null)
  const fQA = pickTM(flaggedAsks)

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
      return obs.queries.map(q => { const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null; try { return rolloutUv(g2, ch2).uv } catch { return null } })
    }
    const r = { frac, uvs_leg: rollAll(gLeg), uvs_str: rollAll(gStr) }
    cache.set(frac, r)
    return r
  }
  out.push({
    id: item.id, fit_ok: true, any_flagged: true, queries: baseQ,
    f50: evalFrac(0.50), f_gen: evalFrac(fGen), f_qa: evalFrac(fQA),
  })
}
writeFileSync(`${batchDir}/safe_tm_out.json`, JSON.stringify(out))
"""


def run_split(sp: str, js_path: str):
    start_seed, n_courses, regime = SPLIT_SPECS[sp]
    inp = np.load(os.path.join(HERE, "data", sp, "inputs.npz"))
    tgt_np = np.load(os.path.join(HERE, "data", sp, "targets.npz"))
    flagged_courses = sorted(set(int(inp["course_idx"][i]) for i in range(len(inp["query_ok"])) if inp["query_ok"][i] and inp["nom_hit_untouched"][i]))
    flagged_seeds = [start_seed + ci for ci in flagged_courses]

    with ProcessPoolExecutor(max_workers=2) as pool:
        sim_out = list(pool.map(gen_course_with_cand_demo2, [(s, regime) for s in flagged_seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    cs = max(1, math.ceil(len(flagged_seeds) / 4))
    chunks = [[(obs_by[s], bg_by[s]) for s in flagged_seeds[i:i + cs]] for i in range(0, len(flagged_seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_stm_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    def run_ch(items):
        cdir = tempfile.mkdtemp(prefix="stm_", dir=tmp_root)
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
            return json.load(open(os.path.join(cdir, "safe_tm_out.json")))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = [r for ch in pool.map(run_ch, chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = n_courses * 6
    base_f1 = tgt_np["film1_all30"].astype(bool).copy()
    vecs = {k: base_f1.copy() for k in ("f1", "fixed50_str", "tm_safe_gen_str", "tm_safe_qa_str", "tm_safe_qa_leg")}
    for ci, s in zip(flagged_courses, flagged_seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        if not js.get("fit_ok") or not js.get("any_flagged"): continue
        for qi in range(6):
            gi = ci * 6 + qi; jq = js["queries"][qi]
            if not jq.get("ok"): continue
            uv_t, vis = np.array(t["queries"][qi]["uv_true"], float), np.array(t["queries"][qi]["vis_true"], bool)
            p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            vecs["f1"][gi] = p1
            if not jq["unt"]:
                for k in ("fixed50_str", "tm_safe_gen_str", "tm_safe_qa_str", "tm_safe_qa_leg"): vecs[k][gi] = p1
                continue
            for k, src, uk in [("fixed50_str", "f50", "uvs_str"), ("tm_safe_gen_str", "f_gen", "uvs_str"),
                               ("tm_safe_qa_str", "f_qa", "uvs_str"), ("tm_safe_qa_leg", "f_qa", "uvs_leg")]:
                uvs = js[src][uk]
                vecs[k][gi] = score_uv_path(np.array(uvs[qi], float), uv_t, vis, sc)["all_30mm"] if (uvs and uvs[qi] is not None) else p1

    cidx = np.arange(N) // 6
    rng = np.random.default_rng(2026)
    def ci_vs(a, b):
        dc = np.array([(a[cidx == c].sum() - b[cidx == c].sum()) / N for c in range(n_courses)])
        bs = [float(dc[rng.integers(0, n_courses, size=n_courses)].sum()) for _ in range(4000)]
        return {"diff_pp": round(float((a.mean() - b.mean()) * 100.0), 2),
                "ci95_pp": [round(float(np.percentile(bs, 2.5) * 100.0), 2), round(float(np.percentile(bs, 97.5) * 100.0), 2)]}

    return {
        "split": sp,
        "results": {k: {"correct": int(v.sum()), "all30": round(float(v.mean()), 4),
                        "rescued": int(((~vecs["f1"]) & v).sum()), "broken": int((vecs["f1"] & (~v)).sum())}
                    for k, v in vecs.items()},
        "tm_safe_gen_vs_50": ci_vs(vecs["tm_safe_gen_str"], vecs["fixed50_str"]),
        "tm_safe_qa_vs_50": ci_vs(vecs["tm_safe_qa_str"], vecs["fixed50_str"]),
    }


def main():
    js_path = os.path.join(HERE, "_tmp_safe_tm.mjs")
    open(js_path, "w", encoding="utf-8").write(JS_SAFE_TM)
    try:
        out = {}
        for sp in ("dev_id", "dev_ood"):
            r = run_split(sp, js_path)
            out[sp] = r
            print(f"\n=== PASS 3D-v2 SAFE-RANGE QUERY-AWARE tellsMost: {sp} ===", flush=True)
            for k, v in r["results"].items():
                print(f"  {k:18s}: {v['correct']:3d}/480 ({v['all30']*100:5.1f}%) | +{v['rescued']}/-{v['broken']}", flush=True)
            print(f"  gen vs 50: {r['tm_safe_gen_vs_50']} | qa vs 50: {r['tm_safe_qa_vs_50']}", flush=True)
        json.dump(out, open(os.path.join(OUT_DIR, "pass3d_safe_tellsmost.json"), "w"), indent=2)
    finally:
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    main()
