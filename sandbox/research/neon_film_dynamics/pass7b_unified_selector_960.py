"""Pass 7B (Priority 2): Full 960-Query Canonical Pipeline Parity & End-to-End Evaluation.

Verifies ALL 960 dev_id + dev_ood requests (160 courses, ZERO prefilter!) from REAL
`learnFilm()` fits through ONE single browser-loadable ES module:
  `export_production/epistemic_selector.mjs`

Checks & Reports:
  1. EXACT 960/960 agreement vs calibration-era `data/{dev_id,dev_ood}/inputs.npz` on:
     - query eligibility (`query_ok`)
     - binary untouched flag (`nom_hit_untouched`)
     - two-part uncertainty trigger (`45 mm` threshold held fixed!)
     - numeric tolerance on nominal path `uv` (max mm) and `max_spread_m` (max mm)!
  2. Separately reports:
     - Calibration-era legacy pooled-residual fusion (`off*px <= 2.5`)
     - Repaired fail-closed dual-clip gate (`safeLearnSecond` / `verifyDualClipFusion` v3.0.0)
  3. Reports actual asks per single question AND per shared course (INCLUDING failed second fits!),
     plus Online-Sequential mode (keep both fits for routing, charge extra recording ONCE per
     course, NEVER revise earlier answers, averaged over 200 random question orders!).
  4. Compares at matched recording costs (paired by course):
     - `fixed50` (main comparator, zero lookahead)
     - `causal_single` `tellsMost` (chooses from FIRST flagged request only, zero lookahead!)
     - `batch_lookahead` `tellsMost` (explicitly disclosed future-request lookahead!)
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from pass2_acquisition import course_bootstrap_ci
from pass3d_active_advisor import gen_course_with_cand_demo2

OUT_DIR = os.path.join(HERE, "outputs_v2")
TAU_FIXED_M = 0.045

JS_UNIFIED_960 = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import {
  adviseEpistemicSecondClip,
  canonicalizeFusedResult,
  computeCanonicalCounterfactualSpread,
  verifyDualClipFusion,
} from './export_production/epistemic_selector.mjs'

await initPhysics()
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
  if (!got) {
    out.push({ id: item.id, fit_ok: false, queries: obs.queries.map(() => ({ ok: false })) })
    continue
  }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => {
    if (same[k] !== null) return
    const p = plankAt(bg, W, H, course.r, at(clk))
    if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) }
  })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) {
    const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course))
    if (p?.table) added.push(p)
  }

  const baseCourse = changeCourse(got, { added }).course, baseW = baseCourse.world
  const startOn = course.model.start.on ?? 0, ss = baseW.surfaces[startOn]

  const qRows = [], changesList = [], batchAsksTwo = []
  let firstCausalCh = null
  for (const q of obs.queries) {
    const ch = makeQueryChange(got, same, added, q)
    changesList.push(ch)
    if (!ch) { qRows.push({ ok: false }); continue }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    qRows.push({
      ok: true,
      uv1: sp.uv,
      nom_hit_untouched: sp.nom_hit_untouched,
      max_spread_m: sp.max_spread_m,
      ask_binary: sp.ask_binary,
      ask_two_part: sp.ask_two_part,
      trigger_reason: sp.trigger_reason,
    })
    if (sp.ask_two_part) {
      if (!firstCausalCh) firstCausalCh = ch
      batchAsksTwo.push(
        q.kind === 'start'
          ? { s: Math.max(0, Math.min(ss.long, ch.at)), changes: {} }
          : { s: baseCourse.begin.s, changes: ch.moved ? { moved: ch.moved } : {} }
      )
    }
  }

  // Compute causal_single (first flagged request ONLY) vs batch_lookahead (disclosed) vs fixed50
  const advCausal = firstCausalCh ? adviseEpistemicSecondClip(got, firstCausalCh, { W, H, mode: 'causal_single' }) : null
  const advBatch = firstCausalCh ? adviseEpistemicSecondClip(got, firstCausalCh, { W, H, mode: 'batch_lookahead', batchAsks: batchAsksTwo }) : null
  const fracCausal = advCausal?.recommended_frac ?? 0.50
  const fracBatch = advBatch?.recommended_frac ?? 0.50

  // Evaluate Clip 2 at fixed50 (for ALL courses so always_two is exact!) + causal & batch fracs if needed
  const cache = new Map()
  const evalFrac = frac => {
    if (cache.has(frac)) return cache.get(frac)
    const pts2 = obs.demo2_by_frac[String(frac)]
    let gLeg = null, gRep = null, gateInfo = null
    try {
      const cand = learnSecond(got, pts2, obs.fps, { added, draws: 10 })
      if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
      const canon = canonicalizeFusedResult(cand)
      gateInfo = verifyDualClipFusion(got, canon)
      if (gateInfo.accepted) gRep = canon
    } catch (e) {
      gateInfo = { accepted: false, reason: String(e.message ?? e), solver_completed: false, replay_passed: false }
    }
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
    const r = {
      frac,
      legacy_ok: Boolean(gLeg),
      repaired_gate_ok: Boolean(gRep),
      gate_reason: gateInfo?.reason ?? null,
      uvs_leg: rollAll(gLeg),
      uvs_rep: rollAll(gRep),
    }
    cache.set(frac, r)
    return r
  }

  const r50 = evalFrac(0.50)
  const rCausal = firstCausalCh ? evalFrac(fracCausal) : r50
  const rBatch = firstCausalCh ? evalFrac(fracBatch) : r50

  out.push({
    id: item.id, fit_ok: true, queries: qRows,
    frac_causal: fracCausal, frac_batch: fracBatch,
    f50: r50, f_causal: rCausal, f_batch: rBatch,
  })
}
writeFileSync(`${batchDir}/unified_out.json`, JSON.stringify(out))
"""


def eval_online_causal(trigger_q: np.ndarray, fit_ok: np.ndarray, f1: np.ndarray, f2: np.ndarray,
                       course_idx: np.ndarray, n_orders: int = 200, seed: int = 2026):
    """Causal online sequential evaluation:
    - Questions arrive one-by-one in random order per course (200 orders).
    - First triggered question buys Clip 2 ONCE per course (charged even if fusion fails!).
    - NEVER revises earlier answers!
    - Keeps both fits for routing:
        * routed_only_flagged: uses Clip 2 only on triggered questions (exact order-invariant!)
        * replace_subsequent: uses Clip 2 on the triggering question and all later questions
    """
    courses = np.unique(course_idx)
    n_c = len(courses)
    rng = np.random.default_rng(seed)
    bought_courses = 0
    for c in courses:
        m = (course_idx == c)
        if np.any(trigger_q[m] & fit_ok[m]):
            bought_courses += 1

    routed = np.where(trigger_q & fit_ok, f2, f1)
    rep_scores = np.zeros(len(f1), dtype=np.float64)
    for c in courses:
        idxs = np.flatnonzero(course_idx == c)
        acc = np.zeros(len(idxs), dtype=np.float64)
        for _ in range(n_orders):
            perm = rng.permutation(len(idxs))
            have2 = False
            for pos in perm:
                gi = idxs[pos]
                if (not have2) and trigger_q[gi] and fit_ok[gi]:
                    have2 = True
                acc[pos] += float(f2[gi] if (have2 and fit_ok[gi]) else f1[gi])
        rep_scores[idxs] = acc / n_orders

    return {
        "courses_bought": int(bought_courses),
        "n_courses": int(n_c),
        "saved_second_course_pct": round(100.0 * (1.0 - bought_courses / n_c), 2),
        "saved_total_course_pct": round(100.0 * (1.0 - (n_c + bought_courses) / (2.0 * n_c)), 2),
        "routed_only_flagged": {
            "correct": int(routed.sum()), "all30": round(float(routed.mean()), 4),
            "vs_always_one": course_bootstrap_ci(routed, f1, course_idx),
            "vs_always_two": course_bootstrap_ci(routed, f2, course_idx),
        },
        "replace_subsequent_no_revise": {
            "expected_correct": round(float(rep_scores.sum()), 2), "all30": round(float(rep_scores.mean()), 4),
            "vs_always_one": course_bootstrap_ci(rep_scores, f1, course_idx),
            "vs_always_two": course_bootstrap_ci(rep_scores, f2, course_idx),
        },
    }


def run_split(sp: str, js_path: str):
    t0 = time.perf_counter()
    start_seed, n_courses, regime = SPLIT_SPECS[sp]
    seeds = list(range(start_seed, start_seed + n_courses))

    # Load calibration-era inputs.npz for EXACT 960-query canonical parity assertion!
    inp_cal = np.load(os.path.join(HERE, "data", sp, "inputs.npz"))
    cal_q_ok = inp_cal["query_ok"].astype(bool)
    cal_unt = inp_cal["nom_hit_untouched"].astype(bool)
    cal_in_f = inp_cal["contact_feats"][:, :, 9] < 0.5
    cal_max_es = np.where(cal_in_f, inp_cal["ens_spread"], 0.0).max(axis=1)
    cal_two = cal_q_ok & (cal_unt | (cal_max_es > TAU_FIXED_M))
    cal_nom_uv = inp_cal["nom_uv"]

    # Generate ALL 80 courses (ZERO prefilter!) with candidate Demo-2 starts
    with ProcessPoolExecutor(max_workers=4) as pool:
        sim_out = list(pool.map(gen_course_with_cand_demo2, [(s, regime) for s in seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    cs = max(1, math.ceil(len(seeds) / 8))
    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + cs]] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_p7b_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    def run_ch(items):
        cdir = tempfile.mkdtemp(prefix="p7b_", dir=tmp_root)
        try:
            man = []
            for idx, (o, bg) in enumerate(items):
                of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
                json.dump(o, open(os.path.join(cdir, of), "w"))
                open(os.path.join(cdir, bf), "wb").write(bg.tobytes())
                man.append({"id": o["seed"], "obs_file": of, "bg_file": bf})
            json.dump(man, open(os.path.join(cdir, "manifest.json"), "w"))
            p = subprocess.run(["node", js_path, cdir], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(cdir, "unified_out.json")))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for ch in pool.map(run_ch, chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = n_courses * 6
    cidx = np.arange(N) // 6
    q_ok = np.zeros(N, bool)
    m_bin = np.zeros(N, bool)
    m_two = np.zeros(N, bool)
    max_es_new = np.zeros(N, float)
    max_uv_diff_mm = 0.0
    max_es_diff_mm = 0.0

    f1 = np.zeros(N, bool)
    f2_50_leg = np.zeros(N, bool)
    f2_50_rep = np.zeros(N, bool)
    f2_cau_rep = np.zeros(N, bool)
    f2_bat_rep = np.zeros(N, bool)
    f2_cau_leg = np.zeros(N, bool)
    f2_bat_leg = np.zeros(N, bool)

    rep_50_gate_ok_c = 0
    leg_50_gate_ok_c = 0
    per_query_rows = []

    for ci, s in enumerate(seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        if js.get("fit_ok"):
            rep_50_gate_ok_c += int(js["f50"]["repaired_gate_ok"])
            leg_50_gate_ok_c += int(js["f50"]["legacy_ok"])
        for qi in range(6):
            gi = ci * 6 + qi
            jq = js["queries"][qi]
            if js.get("fit_ok") and jq.get("ok"):
                q_ok[gi] = True
                m_bin[gi] = bool(jq["ask_binary"])
                m_two[gi] = bool(jq["ask_two_part"])
                max_es_new[gi] = float(jq["max_spread_m"])
                uv1 = np.array(jq["uv1"], float)
                uv_diff = float(np.linalg.norm(uv1 - cal_nom_uv[gi], axis=-1).max() / sc * 1000.0)
                if uv_diff > max_uv_diff_mm:
                    max_uv_diff_mm = uv_diff
                es_diff = abs(max_es_new[gi] - float(cal_max_es[gi])) * 1000.0
                if es_diff > max_es_diff_mm:
                    max_es_diff_mm = es_diff

                uv_t = np.array(t["queries"][qi]["uv_true"], float)
                vis = np.array(t["queries"][qi]["vis_true"], bool)
                p1 = score_uv_path(uv1, uv_t, vis, sc)["all_30mm"]
                f1[gi] = p1
                def sc2(src, key):
                    uvs = js[src][key]
                    return score_uv_path(np.array(uvs[qi], float), uv_t, vis, sc)["all_30mm"] if (uvs and uvs[qi] is not None) else p1
                f2_50_leg[gi] = sc2("f50", "uvs_leg")
                f2_50_rep[gi] = sc2("f50", "uvs_rep")
                f2_cau_rep[gi] = sc2("f_causal", "uvs_rep")
                f2_bat_rep[gi] = sc2("f_batch", "uvs_rep")
                f2_cau_leg[gi] = sc2("f_causal", "uvs_leg")
                f2_bat_leg[gi] = sc2("f_batch", "uvs_leg")

            per_query_rows.append({
                "split": sp, "seed": s, "qid": qi, "kind": "start" if qi < 3 else "moved",
                "fit_ok": bool(js.get("fit_ok")), "query_ok": bool(q_ok[gi]),
                "ask_binary": bool(m_bin[gi]), "ask_two_part": bool(m_two[gi]),
                "max_spread_mm": round(float(max_es_new[gi]) * 1000.0, 2),
                "cal_max_spread_mm": round(float(cal_max_es[gi]) * 1000.0, 2),
                "f1_pass": bool(f1[gi]),
                "f2_50_leg_pass": bool(f2_50_leg[gi]), "f2_50_rep_pass": bool(f2_50_rep[gi]),
                "f2_causal_rep_pass": bool(f2_cau_rep[gi]), "f2_batch_rep_pass": bool(f2_bat_rep[gi]),
                "frac_causal": js.get("frac_causal", None), "frac_batch": js.get("frac_batch", None),
                "rep50_gate_ok": js["f50"]["repaired_gate_ok"] if js.get("fit_ok") else False,
                "rep50_gate_reason": js["f50"]["gate_reason"] if js.get("fit_ok") else "fit_failed",
            })

    # PARITY ASSERTIONS vs calibration-era dataset!
    elig_mismatch = int((q_ok != cal_q_ok).sum())
    bin_mismatch = int((m_bin != (cal_q_ok & cal_unt)).sum())
    two_mismatch = int((m_two != cal_two).sum())
    parity = {
        "elig_mismatches": elig_mismatch,
        "binary_flag_mismatches": bin_mismatch,
        "two_part_45mm_mismatches": two_mismatch,
        "max_nom_uv_diff_mm": round(max_uv_diff_mm, 4),
        "max_spread_diff_mm": round(max_es_diff_mm, 4),
    }

    def summarize(name, pass_vec, ask_mask, ref_a2):
        # Count actual asks (including failed second fits!)
        asks_q = int(ask_mask.sum())
        courses_asked = len(set(cidx[ask_mask])) if asks_q > 0 else 0
        return {
            "correct": int(pass_vec.sum()), "total": N, "all30": round(float(pass_vec.mean()), 4),
            "asked_q": asks_q, "saved_second_q_pct": round(100.0 * (1.0 - asks_q / N), 2),
            "asked_courses": courses_asked, "saved_second_c_pct": round(100.0 * (1.0 - courses_asked / n_courses), 2),
            "rescued": int(((~f1) & pass_vec).sum()), "broken": int((f1 & (~pass_vec)).sum()),
            "vs_f1": course_bootstrap_ci(pass_vec, f1, cidx),
            "vs_always_two_same_gate": course_bootstrap_ci(pass_vec, ref_a2, cidx),
        }

    # Summarize BOTH Legacy pooled-residual AND Repaired fail-closed gate separately!
    pols_legacy = {
        "always_one": summarize("always_one", f1, np.zeros(N, bool), f2_50_leg),
        "always_two_50": summarize("always_two_50", f2_50_leg, q_ok, f2_50_leg),
        "binary_50": summarize("binary_50", np.where(m_bin, f2_50_leg, f1), m_bin, f2_50_leg),
        "two_part_50": summarize("two_part_50", np.where(m_two, f2_50_leg, f1), m_two, f2_50_leg),
        "two_part_causal_single": summarize("two_part_causal_single", np.where(m_two, f2_cau_leg, f1), m_two, f2_50_leg),
        "two_part_batch_lookahead": summarize("two_part_batch_lookahead", np.where(m_two, f2_bat_leg, f1), m_two, f2_50_leg),
    }
    pols_repaired = {
        "always_one": summarize("always_one", f1, np.zeros(N, bool), f2_50_rep),
        "always_two_50": summarize("always_two_50", f2_50_rep, q_ok, f2_50_rep),
        "binary_50": summarize("binary_50", np.where(m_bin, f2_50_rep, f1), m_bin, f2_50_rep),
        "two_part_50": summarize("two_part_50", np.where(m_two, f2_50_rep, f1), m_two, f2_50_rep),
        "two_part_causal_single": summarize("two_part_causal_single", np.where(m_two, f2_cau_rep, f1), m_two, f2_50_rep),
        "two_part_batch_lookahead": summarize("two_part_batch_lookahead", np.where(m_two, f2_bat_rep, f1), m_two, f2_50_rep),
    }
    online_repaired = {
        "binary_50": eval_online_causal(m_bin, q_ok, f1, f2_50_rep, cidx),
        "two_part_50": eval_online_causal(m_two, q_ok, f1, f2_50_rep, cidx),
        "two_part_causal_single": eval_online_causal(m_two, q_ok, f1, f2_cau_rep, cidx),
    }

    print(f"\n=== PASS 7B UNIFIED 960-QUERY CHECK | {sp} ({N}q, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  PARITY vs cal inputs.npz: elig_mis={elig_mismatch} bin_mis={bin_mismatch} two45_mis={two_mismatch} | max_uv_diff={max_uv_diff_mm:.4f}mm max_es_diff={max_es_diff_mm:.4f}mm", flush=True)
    print(f"  50% clip2 accepted courses: legacy={leg_50_gate_ok_c}/{n_courses} | repaired_failclosed_gate={rep_50_gate_ok_c}/{n_courses}", flush=True)
    for gate_lbl, pols in [("LEGACY POOLED-RESIDUAL", pols_legacy), ("REPAIRED FAIL-CLOSED GATE v3", pols_repaired)]:
        print(f"  --- {gate_lbl} ---", flush=True)
        for nm, d in pols.items():
            v2 = d["vs_always_two_same_gate"]
            print(f"    {nm:24s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) askQ={d['asked_q']:3d}({d['saved_second_q_pct']:4.1f}%s) askC={d['asked_courses']:2d}/80 +{d['rescued']:2d}/-{d['broken']:2d} | vs_a2={v2['diff']*100:+5.2f}pp (L95={v2['lower95_1sided']*100:+5.2f}pp)", flush=True)

    return {
        "split": sp, "parity": parity,
        "legacy_50_accepted_courses": leg_50_gate_ok_c, "repaired_50_accepted_courses": rep_50_gate_ok_c,
        "legacy_fusion": pols_legacy, "repaired_gate_v3": pols_repaired,
        "online_repaired_gate_v3": online_repaired,
        "vectors": {
            "f1": f1, "m_bin": m_bin, "m_two": m_two, "q_ok": q_ok,
            "f2_50_leg": f2_50_leg, "f2_50_rep": f2_50_rep,
            "f2_cau_rep": f2_cau_rep, "f2_bat_rep": f2_bat_rep,
        },
        "per_query_rows": per_query_rows,
    }


def main():
    js_path = os.path.join(HERE, "_tmp_p7b_unified.mjs")
    open(js_path, "w", encoding="utf-8").write(JS_UNIFIED_960)
    try:
        r_id = run_split("dev_id", js_path)
        r_od = run_split("dev_ood", js_path)
    finally:
        if os.path.exists(js_path): os.remove(js_path)

    # Pooled 960q comparison (repaired gate v3 & legacy)
    cidx_all = np.concatenate([np.arange(480) // 6, np.arange(480) // 6 + 100])
    v_id, v_od = r_id["vectors"], r_od["vectors"]
    def cat(k): return np.concatenate([v_id[k], v_od[k]])
    f1 = cat("f1"); m_bin = cat("m_bin"); m_two = cat("m_two"); q_ok = cat("q_ok")

    pooled = {}
    for g_name, k50, kcau, kbat in [
        ("legacy_fusion", "f2_50_leg", None, None),
        ("repaired_gate_v3", "f2_50_rep", "f2_cau_rep", "f2_bat_rep"),
    ]:
        a2 = cat(k50)
        p_bin = np.where(m_bin, a2, f1)
        p_two50 = np.where(m_two, a2, f1)
        d = {
            "always_one": {"correct": int(f1.sum()), "all30": round(float(f1.mean()), 4)},
            "always_two_50": {"correct": int(a2.sum()), "all30": round(float(a2.mean()), 4), "asked_q": int(q_ok.sum())},
            "binary_50": {"correct": int(p_bin.sum()), "all30": round(float(p_bin.mean()), 4), "asked_q": int(m_bin.sum()),
                          "vs_a2": course_bootstrap_ci(p_bin, a2, cidx_all)},
            "two_part_50": {"correct": int(p_two50.sum()), "all30": round(float(p_two50.mean()), 4), "asked_q": int(m_two.sum()),
                            "vs_a2": course_bootstrap_ci(p_two50, a2, cidx_all),
                            "vs_bin": course_bootstrap_ci(p_two50, p_bin, cidx_all)},
        }
        if kcau is not None:
            p_cau = np.where(m_two, cat(kcau), f1)
            p_bat = np.where(m_two, cat(kbat), f1)
            d["two_part_causal_single"] = {"correct": int(p_cau.sum()), "all30": round(float(p_cau.mean()), 4), "asked_q": int(m_two.sum()),
                                           "vs_two50": course_bootstrap_ci(p_cau, p_two50, cidx_all)}
            d["two_part_batch_lookahead"] = {"correct": int(p_bat.sum()), "all30": round(float(p_bat.mean()), 4), "asked_q": int(m_two.sum()),
                                             "vs_two50": course_bootstrap_ci(p_bat, p_two50, cidx_all)}
        pooled[g_name] = d

    print("\n=== POOLED 960q SUMMARY (0/960 parity check) ===", flush=True)
    tot_mis = r_id["parity"]["two_part_45mm_mismatches"] + r_od["parity"]["two_part_45mm_mismatches"]
    print(f"  TOTAL two_part_45mm mismatches across 960q = {tot_mis}/960", flush=True)
    for g_name, d in pooled.items():
        print(f"  [{g_name}] a1={d['always_one']['correct']} a2={d['always_two_50']['correct']} bin50={d['binary_50']['correct']} two50={d['two_part_50']['correct']} (vs_a2={d['two_part_50']['vs_a2']['diff']*100:+.2f}pp, vs_bin={d['two_part_50']['vs_bin']['diff']*100:+.2f}pp)", flush=True)
        if "two_part_causal_single" in d:
            print(f"     causal_single={d['two_part_causal_single']['correct']} (vs_two50={d['two_part_causal_single']['vs_two50']['diff']*100:+.2f}pp) | batch_lookahead={d['two_part_batch_lookahead']['correct']} (vs_two50={d['two_part_batch_lookahead']['vs_two50']['diff']*100:+.2f}pp)", flush=True)

    # Save clean JSON + per-query rows
    out_json = {
        "tau_fixed_m": TAU_FIXED_M,
        "dev_id": {k: v for k, v in r_id.items() if k not in ("vectors", "per_query_rows")},
        "dev_ood": {k: v for k, v in r_od.items() if k not in ("vectors", "per_query_rows")},
        "pooled_960q": pooled,
    }
    json.dump(out_json, open(os.path.join(OUT_DIR, "pass7b_unified_selector_960.json"), "w"), indent=2)
    json.dump(r_id["per_query_rows"] + r_od["per_query_rows"], open(os.path.join(OUT_DIR, "pass7b_per_query_960.json"), "w"))
    print("Saved outputs_v2/pass7b_unified_selector_960.json", flush=True)
    assert tot_mis == 0, f"Expected 0/960 canonical spread parity mismatches, got {tot_mis}!"


if __name__ == "__main__":
    main()
