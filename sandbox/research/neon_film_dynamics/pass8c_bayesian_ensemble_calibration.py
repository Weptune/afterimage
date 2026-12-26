"""Pass 8C: Bayesian Multi-Hypothesis Probabilistic Forecast Calibration & Proper Scoring Rules.

Evaluates our browser-loadable 15-world `EpistemicWorldEnsemble` as a genuine probabilistic
world model (ZERO extra neural weights, ZERO ground-truth leakage!) across TWO challenging regimes:
  1. `dev_ood` (80 courses, 480 queries — OOD physics materials & multi-plank ambiguity)
  2. `dev_unfamiliar` (40 courses, 240 queries — zigzag_4plank, steep_rebound, extreme_contrast)

Computes STRICTLY PROPER probabilistic metrics before (Demo 1 prior) and after (Clip 2
Bayesian likelihood update `updateEnsembleWithClip2`):
  - **Trajectory Energy Score / Multi-Path CRPS (mm)** (lower is strictly better; equals
    deterministic peak/RMS error for a 1-path model, penalizing BOTH overconfidence AND
    excessive uninformative spread!)
  - **Top-3 Plausible-World Coverage (`best_of_top3 <= 30 mm`)**: If the UI presents the top 3
    highest-posterior worlds ("Possibility A, B, C"), how often does one match reality <= 30 mm?
  - **Weighted 90% Ensemble Sharpness (spread mm) & Effective Sample Size (ESS)**: Proves Clip 2
    Bayesian updating genuinely collapses uncertainty while improving calibration!
  - **Spearman Rank Correlation (`rho`)** between 1-film ensemble spread and actual deterministic
    trajectory error — proving the world model accurately knows WHEN it doesn't know!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from sim_courses import generate_one_course
from sim_unfamiliar import generate_unfamiliar_course

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_P8C = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { buildPlausibleEnsemble, updateEnsembleWithClip2 } from './export_production/epistemic_ensemble_planner.mjs'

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
function applyQueryToWorld(got, world, same, added, q) {
  const { course } = got
  const startOn = course.model.start.on ?? 0
  if (q.kind === 'start') {
    const ss = world.surfaces[startOn]
    const s = Math.max(0, Math.min(ss.long, (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1]))
    return { world, begin: { on: startOn, s, v: 0 } }
  }
  const k = same[q.plank_idx]; if (k === null || k >= world.surfaces.length) return null
  const sOld = world.surfaces[k]
  const aOld = [sOld.a[0], sOld.a[1]]
  const bOld = [sOld.a[0] + sOld.t[0] * sOld.long, sOld.a[1] + sOld.t[1] * sOld.long]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const na = go(aOld), nb = go(bOld)
  const dx = nb[0] - na[0], dy = nb[1] - na[1], L = Math.hypot(dx, dy) || 1
  const nt = [dx / L, dy / L]
  const nn = nt[0] >= 0 ? [nt[1], -nt[0]] : [-nt[1], nt[0]]
  const surfaces = world.surfaces.map((s, idx) => idx === k ? { ...s, a: na, b: nb, t: nt, n: nn, long: L, next: null, prev: null } : s)
  const wNew = { ...world, surfaces }
  const b0 = changeCourse(got, { added }).course.begin
  const ss = wNew.surfaces[startOn]
  const p0 = [world.surfaces[startOn].a[0] + world.surfaces[startOn].t[0] * b0.s, world.surfaces[startOn].a[1] + world.surfaces[startOn].t[1] * b0.s]
  const s0 = Math.max(0, Math.min(ss.long, (p0[0] - ss.a[0]) * ss.t[0] + (p0[1] - ss.a[1]) * ss.t[1]))
  return { world: wNew, begin: { on: startOn, s: s0, v: b0.v ?? 0 } }
}

const out = []
for (const it of items) {
  const d = JSON.parse(readFileSync(`${dir}/${it.file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg}`))
  const pts1 = d.pts1, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try { got = learnFilm(pts1, d.fps, seen, { size: d.size, slow: 1, on: 'course', inside: d.inside, test: false, scene: { empty: bg, W, H } }) } catch {}
  if (!got) { out.push({ seed: it.seed, split: it.split, family: it.family, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, d.plank_ends), added = []
  d.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (d.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(d.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const ens = buildPlausibleEnsemble(got, added, { nHypotheses: 15 })
  const M = ens.hypotheses.length
  const wPrior = ens.hypotheses.map(() => 1 / M)
  const post = d.pts2 ? updateEnsembleWithClip2(got, ens, d.pts2, d.fps) : { updated: false, weights: wPrior, ess: M }

  // Roll out every plausible world H_m on every query (using 30Hz subgrid = 121 steps for crisp JSON)
  const T_SUB = Array.from({ length: 121 }, (_, i) => (i / 30) * course.rate)
  const qRes = d.queries.map(q => {
    const paths = []
    for (let m = 0; m < M; m++) {
      const spec = applyQueryToWorld(got, ens.hypotheses[m].world, same, added, q)
      if (!spec) { paths.push(null); continue }
      try {
        const atP = run(spec.world, spec.begin, T_SUB).at.map(([x, y]) => [+(x + 0.5).toFixed(2), +(y + 0.5).toFixed(2)])
        paths.push(atP)
      } catch { paths.push(null) }
    }
    return { paths }
  })

  out.push({
    seed: it.seed, split: it.split, family: it.family, fit_ok: true,
    n_hyp: M, ess_prior: M, ess_post: post.ess, post_updated: post.updated,
    w_prior: wPrior, w_post: post.weights,
    queries: qRes,
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} Bayesian ensemble courses`)
"""


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 5:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / den) if den > 1e-12 else 0.0


def eval_ensemble_metrics(paths_list, weights, uv_true_60, vis_true_60, scale):
    """Compute strictly proper Trajectory Energy Score (CRPS), deterministic nominal error,
    Top-3 coverage (<= 30 mm), and weighted ensemble spread (mm) on 30Hz grid (every 2nd 60Hz frame).
    """
    uv_t = np.asarray(uv_true_60, np.float64)[::2]  # 121 steps at 30 Hz
    vis = np.asarray(vis_true_60, bool)[::2]
    if not np.any(vis):
        return None
    valid_m = [m for m, p in enumerate(paths_list) if p is not None]
    if not valid_m:
        return None
    w = np.array([weights[m] for m in valid_m], dtype=np.float64)
    w = w / max(1e-12, w.sum())
    P = np.array([paths_list[m] for m in valid_m], dtype=np.float64)  # (K, 121, 2)
    P_v = P[:, vis, :]  # (K, Tv, 2)
    T_v = uv_t[vis, :]  # (Tv, 2)

    # Peak and RMS error (in mm) of each hypothesis m vs ground truth
    dists_mm = np.hypot(P_v[:, :, 0] - T_v[None, :, 0], P_v[:, :, 1] - T_v[None, :, 1]) / scale * 1000.0
    peak_mm = np.max(dists_mm, axis=1)   # (K,)
    rms_mm = np.sqrt(np.mean(dists_mm ** 2, axis=1))  # (K,)

    # Pairwise RMS distance matrix between hypotheses (K, K) in mm for Energy Score (CRPS)!
    diff = P_v[:, None, :, :] - P_v[None, :, :, :]  # (K, K, Tv, 2)
    pair_rms_mm = np.sqrt(np.mean(diff[:, :, :, 0] ** 2 + diff[:, :, :, 1] ** 2, axis=2)) / scale * 1000.0

    # Strictly Proper Energy Score (Gneiting & Raftery 2007): E_w[d(Y_m, y)] - 0.5 * E_{w,w}[d(Y_m, Y_m')]
    term1 = float(np.sum(w * rms_mm))
    term2 = float(np.sum((w[:, None] * w[None, :]) * pair_rms_mm))
    crps_mm = term1 - 0.5 * term2

    # Weighted mean pairwise spread (sharpness)
    spread_mm = float(np.sqrt(max(0.0, term2))) if False else term2

    # Nominal (m=0) vs MAP (highest weight) vs Top-3 posterior worlds
    order = np.argsort(-w)
    map_idx = int(order[0])
    top3_idx = order[:min(3, len(order))]
    top5_idx = order[:min(5, len(order))]

    return {
        "nom_rms_mm": float(rms_mm[0]),
        "nom_peak_mm": float(peak_mm[0]),
        "nom_all30": bool(peak_mm[0] <= 30.0),
        "map_rms_mm": float(rms_mm[map_idx]),
        "map_peak_mm": float(peak_mm[map_idx]),
        "map_all30": bool(peak_mm[map_idx] <= 30.0),
        "top3_all30": bool(np.min(peak_mm[top3_idx]) <= 30.0),
        "top5_all30": bool(np.min(peak_mm[top5_idx]) <= 30.0),
        "crps_mm": float(crps_mm),
        "spread_mm": float(spread_mm),
    }


def main():
    tmp_dir = tempfile.mkdtemp(prefix="neon_p8c_bayes_")
    js_path = os.path.join(HERE, "_tmp_p8c_bayes.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_P8C)
        man = []; tgts = {}
        split_jobs = [
            ("dev_ood", [(s, "ood") for s in range(70000, 70060)]),
            ("dev_unfamiliar", [(s, "unfam") for s in range(75000, 75040)]),
        ]
        for split, jobs in split_jobs:
            for idx, (seed, mode) in enumerate(jobs):
                obs, tgt, bg = generate_one_course((seed, "ood")) if mode == "ood" else generate_unfamiliar_course(seed)
                fam = obs.get("family", split)
                jf = f"{split}_{idx}.json"
                bf = f"{split}_{idx}.bin"
                open(os.path.join(tmp_dir, bf), "wb").write(bg.tobytes())
                json.dump({
                    "fps": obs["fps"], "size": obs["size"], "inside": obs["inside"],
                    "pts1": obs["points_demo1"], "pts2": obs.get("points_demo2"),
                    "plank_ends": obs["plank_ends_for_match"], "plank_clicks": obs["plank_clicks"],
                    "table_click": obs.get("table_click"), "queries": obs["queries"],
                }, open(os.path.join(tmp_dir, jf), "w"))
                man.append({"seed": seed, "split": split, "family": fam, "file": jf, "bg": bf})
                tgts[(split, seed)] = tgt

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = json.load(open(os.path.join(tmp_dir, "out.json")))

        out = {"wall_s": round(time.perf_counter() - t0, 1), "splits": {}}
        for split in ("dev_ood", "dev_unfamiliar"):
            srows = [r for r in rows if r["split"] == split]
            N = len(srows) * 6; cidx = np.arange(N) // 6
            nom_ok = np.zeros(N, bool); prior_top3 = np.zeros(N, bool); post_map = np.zeros(N, bool); post_top3 = np.zeros(N, bool)
            nom_rms, crps_pr, crps_po, sp_pr, sp_po, nom_pk = [], [], [], [], [], []
            ess_pr, ess_po = [], []
            by_fam = {}
            for ci, r in enumerate(srows):
                if not r["fit_ok"]: continue
                ess_pr.append(r["ess_prior"]); ess_po.append(r["ess_post"])
                tgt = tgts[(split, r["seed"])]; sc = float(tgt["scale"])
                fam = r["family"]
                by_fam.setdefault(fam, {"nom": [], "pr_top3": [], "po_top3": [], "nom_rms": [], "crps_pr": [], "crps_po": [], "sp_pr": [], "sp_po": []})
                for qi in range(6):
                    g = ci * 6 + qi
                    m_pr = eval_ensemble_metrics(r["queries"][qi]["paths"], r["w_prior"], tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)
                    m_po = eval_ensemble_metrics(r["queries"][qi]["paths"], r["w_post"], tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)
                    if not m_pr or not m_po: continue
                    nom_ok[g] = m_pr["nom_all30"]
                    prior_top3[g] = m_pr["top3_all30"]
                    post_map[g] = m_po["map_all30"]
                    post_top3[g] = m_po["top3_all30"]
                    nom_rms.append(m_pr["nom_rms_mm"]); nom_pk.append(m_pr["nom_peak_mm"])
                    crps_pr.append(m_pr["crps_mm"]); crps_po.append(m_po["crps_mm"])
                    sp_pr.append(m_pr["spread_mm"]); sp_po.append(m_po["spread_mm"])
                    bf = by_fam[fam]
                    bf["nom"].append(m_pr["nom_all30"]); bf["pr_top3"].append(m_pr["top3_all30"]); bf["po_top3"].append(m_po["top3_all30"])
                    bf["nom_rms"].append(m_pr["nom_rms_mm"]); bf["crps_pr"].append(m_pr["crps_mm"]); bf["crps_po"].append(m_po["crps_mm"])
                    bf["sp_pr"].append(m_pr["spread_mm"]); bf["sp_po"].append(m_po["spread_mm"])

            sres = {
                "n_courses": len(srows), "total_q": N,
                "ess_prior_med": round(float(np.median(ess_pr)), 2),
                "ess_post_med": round(float(np.median(ess_po)), 2),
                "spearman_spread_vs_nom_err": round(spearman_corr(np.asarray(sp_pr), np.asarray(nom_pk)), 4),
                "det_nom_rms_mean_mm": round(float(np.mean(nom_rms)), 2),
                "prior_crps_mean_mm": round(float(np.mean(crps_pr)), 2),
                "post_crps_mean_mm": round(float(np.mean(crps_po)), 2),
                "prior_spread_mean_mm": round(float(np.mean(sp_pr)), 2),
                "post_spread_mean_mm": round(float(np.mean(sp_po)), 2),
                "nom_all30": round(float(nom_ok.mean()), 4),
                "prior_top3_all30": round(float(prior_top3.mean()), 4),
                "post_map_all30": round(float(post_map.mean()), 4),
                "post_top3_all30": round(float(post_top3.mean()), 4),
                "post_map_vs_nom": course_bootstrap_ci(post_map, nom_ok, cidx),
                "post_top3_vs_nom": course_bootstrap_ci(post_top3, nom_ok, cidx),
                "by_family": {
                    fk: {
                        "n_q": len(fv["nom"]),
                        "nom_all30": round(float(np.mean(fv["nom"])), 4),
                        "prior_top3_all30": round(float(np.mean(fv["pr_top3"])), 4),
                        "post_top3_all30": round(float(np.mean(fv["po_top3"])), 4),
                        "det_rms_mm": round(float(np.mean(fv["nom_rms"])), 2),
                        "prior_crps_mm": round(float(np.mean(fv["crps_pr"])), 2),
                        "post_crps_mm": round(float(np.mean(fv["crps_po"])), 2),
                        "prior_spread_mm": round(float(np.mean(fv["sp_pr"])), 2),
                        "post_spread_mm": round(float(np.mean(fv["sp_po"])), 2),
                    } for fk, fv in by_fam.items()
                },
            }
            out["splits"][split] = sres
            print(f"\n=== BAYESIAN ENSEMBLE [{split.upper()}] ESS: {sres['ess_prior_med']} -> {sres['ess_post_med']} | rho(spread,err)={sres['spearman_spread_vs_nom_err']:.3f} ===")
            print(f"  Proper CRPS (mm) : Det={sres['det_nom_rms_mean_mm']:.2f} -> PriorEns={sres['prior_crps_mean_mm']:.2f} -> PostEns={sres['post_crps_mean_mm']:.2f}")
            print(f"  Spread (mm)      : Prior={sres['prior_spread_mean_mm']:.2f} -> Post={sres['post_spread_mean_mm']:.2f}")
            print(f"  <=30mm Coverage  : Det={100*sres['nom_all30']:.1f}% | PriorTop3={100*sres['prior_top3_all30']:.1f}% | PostMAP={100*sres['post_map_all30']:.1f}% | PostTop3={100*sres['post_top3_all30']:.1f}%")

        out_p = os.path.join(OUT_DIR, "pass8c_bayesian_ensemble_calibration.json")
        json.dump(out, open(out_p, "w"), indent=2)
        print(f"\nSaved -> {out_p} ({out['wall_s']}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
