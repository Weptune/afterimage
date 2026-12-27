"""Pass 17A & 17C (100% Pure-JS Browser Stack on Clean AND Shaky+Compressed Non-Newtonian H.264 Video!):
Runs 80 real rendered & decoded 1280x800 60 fps H.264 MP4s (N=160 counterfactual queries across ALL 5
physics families: L0_constant, L1_softening, L5_hardening, L2_threshold_spin, L4_air_drag):
  - Pass 17A (Clean Unwarped Frontal, 40 MP4s, N=80):
      Tests our upgraded pure-JS browser-loadable `nonnewtonian_m1_fitter.mjs` v1.2.0 (`dL0Px` +
      `grip` + `cDrag` + `alphaVn/betaSlip`, ~100 ms V8!) vs `Shipping_learnFilm_Strict_2Film` and
      v1.1.0 (`allowPlank0Edge: false, allowGrip: false`).
  - Pass 17C (Shaky + Blurry + 6% Frame Drops + CRF-32 Compressed Frontal, 40 MP4s, N=80):
      End-to-end stress test of our FULL 100% browser-loadable pure-JS stack:
        `video_fft_stabilizer.mjs` v1.1.0 -> `video_track_stabilizer.mjs` -> `contact_geometry_snapper.mjs`
        -> `nonnewtonian_m1_fitter.mjs` v1.2.0
      head-to-head against Raw (unstabilized) `Shipping_learnFilm` and FFT-stabilized `Shipping_learnFilm`!

ZERO Python fitting, ZERO neural training, ZERO GT tracks, ZERO GT geometry!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import PERTURB_STRONG, render_h264_with_visible_card
from pass11_per_scene_headroom import (
    make_moved_planks,
    make_si_planks,
    select_fresh_dev_seeds,
    simulate_independent_si,
)
from pass11_tap_sensitivity import score_trajectory_detailed
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_P17_EVAL = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { plankAt } from '../../src/film-course.js'
import { initPhysics } from '../../src/physics.js'
import { snapWorldContactGeometry } from './export_production/contact_geometry_snapper.mjs'
import { evaluateDecodedWorkflow } from './export_production/decoded_video_evaluator.mjs'
import {
  buildVisualWorldFromPlanks,
  extractTrimmedTrackSubframe,
  fitNonNewtonianM1AndDrag,
  predictCounterfactualM1AndDrag,
} from './export_production/nonnewtonian_m1_fitter.mjs'
import { deriveCanonicalCardDestination } from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile, outFile] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))
const W = 640, H_IMG = 400

function runBrowserJsPipeline(pts1, pts2, emptyBg, obs, scaleCard, fitOpts) {
  const rPx = (obs.size / 2) * (scaleCard ?? 450)
  const at = p => [p[0] - 0.5, p[1] - 0.5]
  const planksRaw = obs.plank_clicks.map(clk => plankAt(emptyBg, W, H_IMG, rPx, at(clk)))
  const lowY = planksRaw.filter(Boolean).length ? Math.max(...planksRaw.filter(Boolean).flatMap(p => [p.a[1], p.b[1]])) : 220
  const tableRaw = plankAt(emptyBg, W, H_IMG, rPx, at(obs.table_click), lowY)

  const tr1 = extractTrimmedTrackSubframe(pts1)
  const tr2 = extractTrimmedTrackSubframe(pts2)
  const wInit = scaleCard ? buildVisualWorldFromPlanks(planksRaw, tableRaw, obs.table_click, obs.size, obs.inertia, scaleCard) : null
  if (!wInit || !tr1 || !tr2) return { fit: null, uvs: obs.queries.map(() => null) }

  const snapRes = snapWorldContactGeometry(wInit, [tr1.uv, tr2.uv])
  const fit = fitNonNewtonianM1AndDrag(snapRes.world, scaleCard, [
    { uv: tr1.uv, vis: tr1.vis },
    { uv: tr2.uv, vis: tr2.vis },
  ], fitOpts)
  const uvs = obs.queries.map(q => {
    const qJs = q.kind === 'start'
      ? { kind: 'start', startPx: q.start_px }
      : { kind: 'moved', plankIdx: q.plank_idx, oldEnds: q.old_ends, newEnds: q.new_ends }
    return predictCounterfactualM1AndDrag(snapRes.world, scaleCard, fit, qJs, tr1.uv[0])
  })
  return { fit, uvs }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const derived = deriveCanonicalCardDestination(obs.card_taps, 0.60, 0.40)
  const scaleCard = derived ? derived.px_per_m : null

  if (it.cond === 'clean_frontal') {
    const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
    const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
    const evShip = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, { H: null })
    const rV11 = runBrowserJsPipeline(loc1.points, loc2.points, loc1.empty, obs, scaleCard, {
      allowDrag: true, allowVelocitySlope: true, allowPlank0Edge: false, allowGrip: false, maxEvals: 140,
    })
    const rV12 = runBrowserJsPipeline(loc1.points, loc2.points, loc1.empty, obs, scaleCard, {
      allowDrag: true, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, maxEvals: 190,
    })
    out.push({
      key: it.key, cond: it.cond, group: it.group, law: it.law, seed: it.seed,
      ship_uv: evShip.queries.map(q => q.uv_policy),
      js_v11_uv: rV11.uvs, js_v11_ms: rV11.fit?.fitMs ?? null,
      js_v12_uv: rV12.uvs, js_v12_ms: rV12.fit?.fitMs ?? null,
      js_v12_params: rV12.fit?.params ?? null,
    })
  } else {
    // Shaky + Blurry + Dropped + CRF-32: compare Raw (no FFT) vs FFT v1.1 + Shipping vs FFT v1.1 + BrowserJS v1.2!
    const raw1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: false, extractOptical: false, cleanTrack: false })
    const raw2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: false, extractOptical: false, cleanTrack: false })
    const evRaw = evaluateDecodedWorkflow(raw1.points, raw2.points, raw1.empty, raw1.fps, raw2.fps, obs, { H: null })

    const st1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: true, extractOptical: false, cleanTrack: true })
    const st2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: true, extractOptical: false, cleanTrack: true, sharedAligner: st1.aligner })
    const evFftShip = evaluateDecodedWorkflow(st1.points, st2.points, st1.empty, st1.fps, st2.fps, obs, { H: null })
    const rFftJs = runBrowserJsPipeline(st1.points, st2.points, st1.empty, obs, scaleCard, {
      allowDrag: true, allowVelocitySlope: true, allowPlank0Edge: true, allowGrip: true, maxEvals: 190,
    })
    out.push({
      key: it.key, cond: it.cond, group: it.group, law: it.law, seed: it.seed,
      raw_ship_uv: evRaw.queries.map(q => q.uv_policy),
      fft_ship_uv: evFftShip.queries.map(q => q.uv_policy),
      fft_js_v12_uv: rFftJs.uvs,
      fft_js_v12_ms: rFftJs.fit?.fitMs ?? null,
      fft_stab_ms: st1.timing_ms?.fft_stabilize_ms ?? null,
    })
  }
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def main():
    t_all = time.perf_counter()
    used_fps = {layout_fingerprint(course_id(s)) for s in list(range(1000,1240))+list(range(60000,60080))+list(range(65000,65060))+list(range(86000,86025))+list(range(86500,86520))}
    core_seeds = select_fresh_dev_seeds(87000, 10, used_fps)[:4]
    l2_seeds = select_fresh_dev_seeds(87100, 6, used_fps)[:4]
    l4_seeds = select_fresh_dev_seeds(87150, 6, used_fps)[:4]
    specs = (
        [("core_matched", law, s, 0.0) for s in core_seeds for law in ("L0_constant", "L1_softening", "L5_hardening")]
        + [("unseen_nonlinear_law", "L2_threshold_spin", s, 0.0) for s in l2_seeds]
        + [("freeflight_air_drag", "L4_air_drag", s, 0.35) for s in l4_seeds]
    )

    tmp_dir = tempfile.mkdtemp(prefix="neon_p17_js_")
    js_path = os.path.join(HERE, "_tmp_p17_eval.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_P17_EVAL)
        t480 = np.linspace(0.0, 4.0, 1921)
        t_grid = np.arange(241) / 60.0

        jobs = []
        for idx, sp in enumerate(specs):
            jobs.append((idx, "clean_frontal", None, sp))
            jobs.append((idx, "shaky_compressed", PERTURB_STRONG, sp))

        def _render(item):
            j_idx, (idx, cond, pert, (grp, law, seed, air_k)) = item
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law] * len(planks)

            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

            m1, m2 = f"{cond}_{idx}_1.mp4", f"{cond}_{idx}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, to480(d1), clip_seed=seed * 10 + idx + 1, wall_card_world=None, perturbation=pert)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, to480(d2), clip_seed=seed * 10 + idx + 2, wall_card_world=None, perturbation=pert)

            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_w = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            r_tap = np.random.default_rng(seed * 37 + idx + 11)
            card_taps = [[round(float(see(p)[0][k] / 2.0 + r_tap.normal(0.0, 0.75)), 3) for k in range(2)] for p in card_w]

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in planks[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (planks[0]["a"][0] + planks[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(e_, 0)] for e_ in pe]

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.30, 0.68)):
                tq = simulate_independent_si(planks, ball_r, turn, sf * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": 2 + mi, "kind": "moved", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv])})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            key = f"{cond}|{grp}|{law}|{seed}"
            obs_f = f"obs_{j_idx}.json"
            json.dump({
                "size": c["size"], "inertia": turn, "inside": "hollow" if turn > 0.5 else "solid",
                "card_taps": card_taps, "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"key": key, "cond": cond, "group": grp, "law": law, "seed": seed, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, key, {"see": see, "q_tgt": q_tgt}

        man, eval_meta = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, key, em in ex.map(_render, enumerate(jobs)):
                man.append(it); eval_meta[key] = em

        shards = [man[i::4] for i in range(4)]
        def _run_node(wi):
            mf, of = f"m_{wi}.json", f"o_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            res_all = [r for wo in ex.map(_run_node, range(4)) for r in wo]

        clean_rows, shaky_rows = [], []
        v11_ms, v12_ms, sh_v12_ms = [], [], []
        for r in res_all:
            em = eval_meta[r["key"]]
            if r["cond"] == "clean_frontal":
                if r["js_v11_ms"] is not None: v11_ms.append(r["js_v11_ms"])
                if r["js_v12_ms"] is not None: v12_ms.append(r["js_v12_ms"])
                for qi in range(4):
                    tgt = em["q_tgt"][qi]
                    row = {"law": r["law"], "seed": r["seed"], "qid": qi}
                    for mn, uv_p in [("Shipping_learnFilm", r["ship_uv"][qi]), ("BrowserJS_v11", r["js_v11_uv"][qi]), ("BrowserJS_v12", r["js_v12_uv"][qi])]:
                        sd = score_trajectory_detailed(uv_p, tgt["xz_true"], tgt["vis_true"], em["see"])
                        row[mn] = {"pass30": bool(sd["pass30"]), "peak_mm": sd["peak_mm"]}
                    clean_rows.append(row)
            else:
                if r["fft_js_v12_ms"] is not None: sh_v12_ms.append(r["fft_js_v12_ms"])
                for qi in range(4):
                    tgt = em["q_tgt"][qi]
                    row = {"law": r["law"], "seed": r["seed"], "qid": qi}
                    for mn, uv_p in [("Raw_Shipping", r["raw_ship_uv"][qi]), ("FFT_v11_Shipping", r["fft_ship_uv"][qi]), ("FFT_v11_BrowserJS_v12", r["fft_js_v12_uv"][qi])]:
                        sd = score_trajectory_detailed(uv_p, tgt["xz_true"], tgt["vis_true"], em["see"])
                        row[mn] = {"pass30": bool(sd["pass30"]), "peak_mm": sd["peak_mm"]}
                    shaky_rows.append(row)

        def agg_set(sub, methods, pair_a, pair_b):
            units = sorted({(r["seed"], r["law"]) for r in sub})
            umap = {u: i for i, u in enumerate(units)}
            cidx = np.array([umap[(r["seed"], r["law"])] for r in sub])
            ms = {}
            for mn in methods:
                pks = [r[mn]["peak_mm"] for r in sub if r[mn]["peak_mm"] is not None]
                ms[mn] = {
                    "pass30": round(float(np.mean([r[mn]["pass30"] for r in sub])), 4),
                    "n_pass": int(sum(r[mn]["pass30"] for r in sub)),
                    "median_peak_mm": round(float(np.median(pks)), 1) if pks else None,
                }
            ya = np.array([r[pair_a]["pass30"] for r in sub], float)
            yb = np.array([r[pair_b]["pass30"] for r in sub], float)
            b = course_bootstrap_ci(ya, yb, cidx, n_boot=4000, seed=42)
            return {
                "n_queries": len(sub), "n_courses": len(units), "methods": ms,
                f"gain_{pair_a}_vs_{pair_b}_pp": round(100.0 * b["diff"], 2),
                "ci95_pp": [round(100.0 * b["ci95"][0], 2), round(100.0 * b["ci95"][1], 2)],
            }

        laws = ("L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag")
        c_m = ("Shipping_learnFilm", "BrowserJS_v11", "BrowserJS_v12")
        s_m = ("Raw_Shipping", "FFT_v11_Shipping", "FFT_v11_BrowserJS_v12")

        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "training_performed": False,
            "latency_ms": {
                "BrowserJS_v11_median_ms": round(float(np.median(v11_ms)), 1) if v11_ms else None,
                "BrowserJS_v12_clean_median_ms": round(float(np.median(v12_ms)), 1) if v12_ms else None,
                "BrowserJS_v12_shaky_median_ms": round(float(np.median(sh_v12_ms)), 1) if sh_v12_ms else None,
            },
            "pass17A_clean_frontal": {
                "all_5_laws": agg_set(clean_rows, c_m, "BrowserJS_v12", "Shipping_learnFilm"),
                "non_newtonian_4": agg_set([r for r in clean_rows if r["law"] != "L0_constant"], c_m, "BrowserJS_v12", "Shipping_learnFilm"),
                "v12_vs_v11_all_5": agg_set(clean_rows, c_m, "BrowserJS_v12", "BrowserJS_v11"),
                "by_law": {lw: agg_set([r for r in clean_rows if r["law"] == lw], c_m, "BrowserJS_v12", "Shipping_learnFilm") for lw in laws},
            },
            "pass17C_shaky_compressed_frontal": {
                "all_5_laws_vs_raw": agg_set(shaky_rows, s_m, "FFT_v11_BrowserJS_v12", "Raw_Shipping"),
                "all_5_laws_vs_fft_ship": agg_set(shaky_rows, s_m, "FFT_v11_BrowserJS_v12", "FFT_v11_Shipping"),
                "non_newtonian_4_vs_fft_ship": agg_set([r for r in shaky_rows if r["law"] != "L0_constant"], s_m, "FFT_v11_BrowserJS_v12", "FFT_v11_Shipping"),
                "by_law": {lw: agg_set([r for r in shaky_rows if r["law"] == lw], s_m, "FFT_v11_BrowserJS_v12", "FFT_v11_Shipping") for lw in laws},
            },
        }
        out_path = os.path.join(OUT_DIR, "pass17_browser_js_v12_and_shaky_h264.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    main()
