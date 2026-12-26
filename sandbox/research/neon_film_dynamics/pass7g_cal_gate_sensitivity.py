"""Pass 7G: Strict `cal`-Only Sensitivity Analysis of the Fail-Closed Dual-Clip Gate Floor
(`minClip1FloorPx` in {0.6, 1.0, 1.4, 2.0} px at fixed `maxClip1RegressionRatio = 1.5`)
+ Verification of `halfway_default_with_boed_fallback` on the 8 illustrative ambiguity twins
(kept strictly outside quantitative dev/transfer evaluation!).
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from pass2_acquisition import course_bootstrap_ci
from sim_courses import generate_one_course

OUT_DIR = os.path.join(HERE, "outputs_v2")
FLOORS = [0.6, 1.0, 1.4, 2.0]

JS_CAL_GATE = r"""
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
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const FLOORS = [0.6, 1.0, 1.4, 2.0]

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

const [dir] = process.argv.slice(2)
const man = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const out = []
for (const item of man) {
  const obs = JSON.parse(readFileSync(`${dir}/${item.obs_file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${item.bg_file}`))
  const pts = obs.points_demo1, seen = [pts.findIndex(Boolean), pts.findLastIndex(Boolean)]
  let got = null
  try { got = learnFilm(pts, obs.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } }) } catch {}
  if (!got) { out.push({ id: item.id, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    return { ok: true, uv1: sp.uv, ask_two_part: sp.ask_two_part }
  })

  let canon = null, legOk = false, gates = {}
  try {
    const cand = learnSecond(got, obs.points_demo2, obs.fps, { added, draws: 10 })
    legOk = Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5
    canon = canonicalizeFusedResult(cand)
    for (const fl of FLOORS) {
      gates[fl.toFixed(1)] = verifyDualClipFusion(got, canon, { minClip1FloorPx: fl }).accepted
    }
  } catch {
    for (const fl of FLOORS) gates[fl.toFixed(1)] = false
  }
  let uvs2 = null
  if (canon) {
    const s2 = matchPlanks(canon, obs.plank_ends_for_match)
    uvs2 = obs.queries.map(q => {
      const ch2 = makeQueryChange(canon, s2, [], q); if (!ch2) return null
      try { const nw = changeCourse(canon, ch2).course; return run(nw.world, nw.begin, T_GRID.map(t => t * canon.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
    })
  }
  out.push({ id: item.id, fit_ok: true, leg_ok: legOk, gates, queries: q1, uvs2 })
}
writeFileSync(`${dir}/cal_gate_out.json`, JSON.stringify(out))
"""


def main():
    t0 = time.perf_counter()
    start_seed, n_courses, regime = SPLIT_SPECS["cal"]
    seeds = list(range(start_seed, start_seed + n_courses))
    with ProcessPoolExecutor(max_workers=4) as pool:
        sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    js_path = os.path.join(HERE, "_tmp_p7g_cal.mjs")
    open(js_path, "w", encoding="utf-8").write(JS_CAL_GATE)
    cs = max(1, math.ceil(len(seeds) / 6))
    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + cs]] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, "_tmp_p7g")
    os.makedirs(tmp_root, exist_ok=True)
    def run_ch(items):
        cdir = tempfile.mkdtemp(prefix="p7g_", dir=tmp_root)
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
            return json.load(open(os.path.join(cdir, "cal_gate_out.json")))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for ch in pool.map(run_ch, chunks) for r in ch]
    finally:
        if os.path.exists(js_path): os.remove(js_path)
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = n_courses * 6
    f1 = np.zeros(N, bool); m_two = np.zeros(N, bool)
    f2_by = {k: np.zeros(N, bool) for k in (["legacy"] + [f"{fl:.1f}" for fl in FLOORS])}
    acc_c = {k: 0 for k in f2_by}

    for ci, s in enumerate(seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        if not js.get("fit_ok"): continue
        acc_c["legacy"] += int(js["leg_ok"])
        for fl in FLOORS:
            acc_c[f"{fl:.1f}"] += int(js["gates"][f"{fl:.1f}"])
        for qi in range(6):
            gi = ci * 6 + qi; jq = js["queries"][qi]
            if not jq.get("ok"): continue
            uv_t = np.array(t["queries"][qi]["uv_true"], float); vis = np.array(t["queries"][qi]["vis_true"], bool)
            p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            p2 = score_uv_path(np.array(js["uvs2"][qi], float), uv_t, vis, sc)["all_30mm"] if (js["uvs2"] and js["uvs2"][qi] is not None) else p1
            f1[gi] = p1; m_two[gi] = bool(jq["ask_two_part"])
            f2_by["legacy"][gi] = p2 if js["leg_ok"] else p1
            for fl in FLOORS:
                f2_by[f"{fl:.1f}"][gi] = p2 if js["gates"][f"{fl:.1f}"] else p1

    out = {"split": "cal", "n_courses": n_courses, "total_q": N, "wall_s": round(time.perf_counter() - t0, 1), "floors": {}}
    print(f"\n=== Pass 7G: Strict `cal`-Only Fail-Closed Gate Floor Sensitivity ({N}q, {out['wall_s']}s) ===", flush=True)
    print(f"  always_one: {int(f1.sum())}/{N} ({f1.mean()*100:.1f}%)", flush=True)
    for k in (["legacy"] + [f"{fl:.1f}" for fl in FLOORS]):
        a2 = f2_by[k]
        tw = np.where(m_two, a2, f1)
        out["floors"][k] = {
            "accepted_courses": acc_c[k],
            "always_two_correct": int(a2.sum()), "always_two_all30": round(float(a2.mean()), 4),
            "always_two_rescued": int(((~f1) & a2).sum()), "always_two_broken": int((f1 & (~a2)).sum()),
            "two_part_45mm_correct": int(tw.sum()), "two_part_45mm_all30": round(float(tw.mean()), 4),
            "two_part_45mm_rescued": int(((~f1) & tw).sum()), "two_part_45mm_broken": int((f1 & (~tw)).sum()),
        }
        d = out["floors"][k]
        print(f"  floor={k:6s} (acc={acc_c[k]:2d}/60): always_two={d['always_two_correct']:3d}/360 ({d['always_two_all30']*100:5.1f}%, +{d['always_two_rescued']:2d}/-{d['always_two_broken']:2d}) | two_part_45mm={d['two_part_45mm_correct']:3d}/360 ({d['two_part_45mm_all30']*100:5.1f}%, +{d['two_part_45mm_rescued']:2d}/-{d['two_part_45mm_broken']:2d})", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, "pass7g_cal_gate_sensitivity.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
