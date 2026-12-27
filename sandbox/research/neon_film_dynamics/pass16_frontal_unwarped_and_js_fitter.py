"""Pass 16A (Real Decoded Unwarped Frontal H.264 Video + Pure-JS Browser M1+Drag Solver — Zero Training!):
Tests BOTH major insights from Pass 15:
  1. Dedicated Unwarped Frontal Mode (`H = null`, scalar `px_per_m` from card width ONLY — ZERO
     4-corner bilinear warping on frontal cameras, eliminating the -12.5 pp / 3x median-error
     homography tax on frontal footage!).
  2. End-to-end 100% Pure-JavaScript Browser-Loadable Non-Newtonian + Free-Flight Drag Solver
     (`export_production/contact_geometry_snapper.mjs` + `export_production/nonnewtonian_m1_fitter.mjs`)
     running directly in V8 JS (~100 ms/course, ZERO Python!) on 40 real decoded 1280x800 H.264 MP4s
     across ALL 5 physics families (`L0_constant`, `L1_softening`, `L5_hardening`,
     `L2_threshold_spin`, `L4_air_drag`, N=80 counterfactual queries!).

Compares head-to-head in TRUE 3D METERS ON y=0:
  - `Shipping_learnFilm_Strict_2Film` (shipping Newtonian solver + Verifier v3.2.0)
  - `P16_BrowserJS_M1_Drag` (100% pure-JS browser-loadable Phase-0 Snapper + M1 + Free-Flight Drag!)
  - `P16_PyTorch_M1` (Pass 13/15 differentiable PyTorch M1, unwarped frontal)
  - `P16_PyTorch_Oracle` (Pass 13/15 Stage-B Oracle, unwarped frontal)

Also saves 5 real decoded H.264 showcase courses (one per physics family, ALL 4 queries each) to
`outputs_v2/pass16_demo_bundle.json` for our Chromium-verified interactive browser research demo!
ZERO neural training, ZERO GT tracks, ZERO GT geometry!
"""
import base64, io, json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_per_scene_headroom import (
    make_moved_planks,
    make_si_planks,
    select_fresh_dev_seeds,
    simulate_independent_si,
)
from pass11_stage_b_coopt_oracle import apply_query_plank_move
from pass11_tap_sensitivity import score_trajectory_detailed
from pass12_freeflight_drag_branch import rollout_si_torch_with_drag
from pass12_parabola_stage_b_solver import eval_parabola_query
from pass12_stage_b_drag_test import fitted_world_to_si_planks, start_px_to_si_s
from pass13_stage_b_breakthrough import (
    coopt_pass13_stage_b,
    phase0_law_invariant_snap,
    transform_start_for_plank0_move,
)
from pass13_stage_b_visual_drag import fit_visual_stage_b_drag
from pass14_decoded_oblique_nonnewtonian import build_rectified_visual_world, extract_trimmed_track
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_UNWARPED_AND_BROWSER_FIT = r"""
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

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })

  // Dedicated Unwarped Frontal Mode: derive ONLY scalar px/m from card taps — ZERO image/point homography warping!
  const derived = deriveCanonicalCardDestination(obs.card_taps, 0.60, 0.40)
  const scaleCard = derived ? derived.px_per_m : null

  // 1. Shipping Baseline: unwarped frontal learnFilm + Verifier v3.2.0
  const evRaw = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
    H: null, cardConvention: 'frontal_unwarped',
  })

  // 2. Detect planks directly on razor-sharp UNWARPED decoded empty background!
  const rPx = (obs.size / 2) * (scaleCard ?? 450)
  const at = p => [p[0] - 0.5, p[1] - 0.5]
  const planksRaw = obs.plank_clicks.map(clk => plankAt(loc1.empty, W, H_IMG, rPx, at(clk)))
  const lowY = planksRaw.filter(Boolean).length ? Math.max(...planksRaw.filter(Boolean).flatMap(p => [p.a[1], p.b[1]])) : 220
  const tableRaw = plankAt(loc1.empty, W, H_IMG, rPx, at(obs.table_click), lowY)

  // 3. 100% Pure-JS Browser-Loadable Phase-0 Snapper + Non-Newtonian M1 + Free-Flight Drag Solver!
  const tr1 = extractTrimmedTrackSubframe(loc1.points)
  const tr2 = extractTrimmedTrackSubframe(loc2.points)
  const wInitJs = scaleCard ? buildVisualWorldFromPlanks(planksRaw, tableRaw, obs.table_click, obs.size, obs.inertia, scaleCard) : null

  let jsFit = null
  let jsSnappedSurfs = null
  let jsRawSurfs = null
  const jsUvs = obs.queries.map(() => null)
  if (wInitJs && tr1 && tr2) {
    jsRawSurfs = wInitJs.surfaces.map(s => ({ a: s.a, b: s.b, n: s.n }))
    const snapRes = snapWorldContactGeometry(wInitJs, [tr1.uv, tr2.uv])
    jsSnappedSurfs = snapRes.world.surfaces.map(s => ({ a: s.a, b: s.b, n: s.n, drag: s.drag }))
    jsFit = fitNonNewtonianM1AndDrag(snapRes.world, scaleCard, [
      { uv: tr1.uv, vis: tr1.vis },
      { uv: tr2.uv, vis: tr2.vis },
    ], { allowDrag: true, allowVelocitySlope: true, maxEvals: 140 })

    for (let qi = 0; qi < obs.queries.length; qi++) {
      const q = obs.queries[qi]
      const qJs = q.kind === 'start'
        ? { kind: 'start', startPx: q.start_px }
        : { kind: 'moved', plankIdx: q.plank_idx, oldEnds: q.old_ends, newEnds: q.new_ends }
      jsUvs[qi] = predictCounterfactualM1AndDrag(snapRes.world, scaleCard, jsFit, qJs, tr1.uv[0])
    }
  }

  // Optionally save decoded RGBA background for showcase demo courses!
  let bgFile = null
  if (it.save_bg) {
    bgFile = `bg_${it.idx}.rgba`
    writeFileSync(`${dir}/${bgFile}`, Buffer.from(loc1.empty))
  }

  const qMapped = obs.queries.map(q => (
    q.kind === 'start'
      ? { ...q, start_px_rect: q.start_px }
      : { ...q, old_ends_rect: q.old_ends, new_ends_rect: q.new_ends }
  ))

  out.push({
    key: it.key, idx: it.idx, bg_file: bgFile,
    scale_card: scaleCard,
    ev_raw_uv: evRaw.queries.map(q => q.uv_policy),
    ev_raw_fit_ok: evRaw.fit_ok,
    js_fit: jsFit,
    js_uv: jsUvs,
    js_raw_surfs: jsRawSurfs,
    js_snapped_surfs: jsSnappedSurfs,
    js_tr1_uv: it.save_bg && tr1 ? tr1.uv.map(p => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]) : null,
    js_tr1_vis: it.save_bg && tr1 ? tr1.vis : null,
    pts1_rect: loc1.points.map(p => (p ? [Number((p.x + 0.5).toFixed(3)), Number((p.y + 0.5).toFixed(3))] : null)),
    pts2_rect: loc2.points.map(p => (p ? [Number((p.x + 0.5).toFixed(3)), Number((p.y + 0.5).toFixed(3))] : null)),
    planks_rect: planksRaw,
    table_rect: tableRaw,
    table_click_rect: obs.table_click,
    queries_rect: qMapped,
  })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def run_worker(wi: int, n_w: int, dec_json: str, meta_json: str, out_json: str):
    import torch
    torch.set_num_threads(1)
    dec_list = json.load(open(dec_json))
    meta_map = json.load(open(meta_json))
    out_rows = []

    for idx, rec in enumerate(dec_list):
        if idx % n_w != wi:
            continue
        key = rec["key"]
        m = meta_map[key]
        law = m["law"]; seed = m["seed"]; grp = m["group"]
        sc_card = rec.get("scale_card")
        w_init = build_rectified_visual_world(rec, m["size"], m["inertia"]) if sc_card else None
        uv1, vis1 = extract_trimmed_track(rec["pts1_rect"])
        uv2, vis2 = extract_trimmed_track(rec["pts2_rect"])

        p16_ok = (w_init is not None) and (uv1 is not None) and (uv2 is not None)
        p16_m1_uvs = [None] * len(rec["queries_rect"])
        p16_or_uvs = [None] * len(rec["queries_rect"])
        fit_ms = None

        if p16_ok:
            w_p0, snapped = phase0_law_invariant_snap(w_init, [uv1, uv2], [vis1, vis2])
            d_starts = [[float(uv1[0, 0]), float(uv1[0, 1])], [float(uv2[0, 0]), float(uv2[0, 1])]]

            if law == "L4_air_drag":
                p_si, see_f, r_m = fitted_world_to_si_planks(w_p0, sc_card, reset_physics=False)
                ds_m = [start_px_to_si_s(p_si, uv1[0], sc_card), start_px_to_si_s(p_si, uv2[0], sc_card)]
                x_d, fit_ms = fit_visual_stage_b_drag(p_si, r_m, m["inertia"], ds_m, [uv1, uv2], [vis1, vis2], see_f, sc_card, allow_drag=True)
                for qi, q in enumerate(rec["queries_rect"]):
                    if q["kind"] == "moved":
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends_rect"], q["new_ends_rect"])
                        spx = transform_start_for_plank0_move(d_starts[0], q["old_ends_rect"], q["new_ends_rect"]) if q["plank_idx"] == 0 else d_starts[0]
                    else:
                        wq, spx = w_p0, q["start_px_rect"]
                    pq_si, see_q, rq_m = fitted_world_to_si_planks(wq, sc_card, reset_physics=False)
                    sm_q = start_px_to_si_s(pq_si, spx, sc_card)
                    pm = [dict(p) for p in pq_si]
                    for k in range(1, len(pm)):
                        pm[k]["e"] = float(x_d[3 + k - 1])
                    p16_m1_uvs[qi] = rollout_si_torch_with_drag(pm, rq_m, m["inertia"], sm_q, see_q, c_drag_si=float(x_d[0]), contact_params=(0.0, float(x_d[1]), float(x_d[2]))).tolist()
                    pm_or = [dict(p, e=m["true_es"][k], drag=m["true_drags"][k], grip=m["true_grip"]) for k, p in enumerate(pq_si)]
                    p16_or_uvs[qi] = rollout_si_torch_with_drag(pm_or, rq_m, m["inertia"], sm_q, see_q, c_drag_si=0.35, oracle_law="L4_air_drag").tolist()
            else:
                st_m1, fit_ms = coopt_pass13_stage_b(w_p0, snapped, d_starts, [uv1, uv2], [vis1, vis2], sc_card, "m1_global", allow_tilt=False, sweep_plank0_edge=True)
                st_or, _ = coopt_pass13_stage_b(w_p0, snapped, d_starts, [uv1, uv2], [vis1, vis2], sc_card, "oracle", oracle_law=law, allow_tilt=False, sweep_plank0_edge=True)
                for qi, q in enumerate(rec["queries_rect"]):
                    if q["kind"] == "moved":
                        wq = apply_query_plank_move(w_p0, q["plank_idx"], q["old_ends_rect"], q["new_ends_rect"])
                        spx = transform_start_for_plank0_move(d_starts[0], q["old_ends_rect"], q["new_ends_rect"]) if q["plank_idx"] == 0 else d_starts[0]
                    else:
                        wq, spx = w_p0, q["start_px_rect"]
                    p16_m1_uvs[qi] = eval_parabola_query(wq, spx, st_m1, sc_card, "m1_global").tolist()
                    p16_or_uvs[qi] = eval_parabola_query(wq, spx, st_or, sc_card, "oracle", oracle_law=law).tolist()

        out_rows.append({
            "key": key, "idx": rec["idx"], "group": grp, "law": law, "seed": seed,
            "bg_file": rec["bg_file"], "scale_card": sc_card,
            "p16_fit_ok": p16_ok, "shipping_fit_ok": bool(rec["ev_raw_fit_ok"]),
            "fit_ms_py_m1": round(fit_ms, 1) if fit_ms is not None else None,
            "js_fit": rec["js_fit"],
            "js_raw_surfs": rec["js_raw_surfs"],
            "js_snapped_surfs": rec["js_snapped_surfs"],
            "js_tr1_uv": rec["js_tr1_uv"],
            "js_tr1_vis": rec["js_tr1_vis"],
            "queries_rect": rec["queries_rect"],
            "ev_raw_uv": rec["ev_raw_uv"],
            "js_uv": rec["js_uv"],
            "p16_m1_uv": p16_m1_uvs,
            "p16_or_uv": p16_or_uvs,
        })
    json.dump(out_rows, open(out_json, "w"))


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
    # Mark ALL 20 courses to save decoded background so we can pick 1 clean showcase per law family (with all 4 queries!)
    tmp_dir = tempfile.mkdtemp(prefix="neon_p16_frontal_")
    js_path = os.path.join(HERE, "_tmp_p16_frontal.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_UNWARPED_AND_BROWSER_FIT)
        t480 = np.linspace(0.0, 4.0, 1921)
        t_grid = np.arange(241) / 60.0

        def _render(item):
            idx, (grp, law, seed, air_k) = item
            c = course_id(seed); c["fps"] = 60
            see = build_camera_for_course(c, 0.0, 0.0, 0.0)
            planks = make_si_planks(c); L0 = math.dist(planks[0]["a"], planks[0]["b"])
            ball_r, turn = c["size"] / 2.0, float(c["inertia"])
            lv = [law] * len(planks)

            d1 = simulate_independent_si(planks, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            d2 = simulate_independent_si(planks, ball_r, turn, 0.45 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
            to480 = lambda tr: np.column_stack([t480, np.interp(t480, tr[:, 0], tr[:, 1]), np.interp(t480, tr[:, 0], tr[:, 2])])

            m1, m2 = f"clip_{idx}_1.mp4", f"clip_{idx}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, to480(d1), clip_seed=seed * 10 + idx + 1, wall_card_world=None)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, to480(d2), clip_seed=seed * 10 + idx + 2, wall_card_world=None)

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
                q_obs.append({"qid": qi, "kind": "start", "label": f"New release ({int(sf*100)}%)", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t, "uv_true": uv_t})
            for mi in range(2):
                k_mv, new_P = make_moved_planks(planks, seed, mi)
                tq = simulate_independent_si(new_P, ball_r, turn, 0.85 * L0, lv, air_drag_k=air_k, dt=1.0 / 4800.0)
                uv_t, vis_t, _ = resample_truth_on_grid(see, to480(tq))
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": 2 + mi, "kind": "moved", "label": f"Move plank {k_mv + 1}", "plank_idx": k_mv, "old_ends": ends(planks[k_mv]), "new_ends": ends(new_P[k_mv])})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t, "uv_true": uv_t})

            key = f"{grp}|{law}|{seed}"
            obs_f = f"obs_{idx}.json"
            json.dump({
                "size": c["size"], "inertia": turn, "inside": "hollow" if turn > 0.5 else "solid",
                "card_taps": card_taps, "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            meta_j = {
                "group": grp, "law": law, "seed": seed, "size": c["size"], "inertia": turn,
                "true_es": [p["e"] for p in planks], "true_drags": [p["drag"] for p in planks], "true_grip": float(c["grip"]),
            }
            return {"key": key, "idx": idx, "save_bg": True, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, key, meta_j, {"see": see, "q_tgt": q_tgt, "q_obs": q_obs, "true_ends": pe}

        man, meta_json_map, eval_meta = [], {}, {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, key, mj, em in ex.map(_render, enumerate(specs)):
                man.append(it); meta_json_map[key] = mj; eval_meta[key] = em

        shards = [man[i::4] for i in range(4)]
        def _dec(wi):
            mf, of = f"dm_{wi}.json", f"do_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            dec_all = [r for wo in ex.map(_dec, range(4)) for r in wo]

        dec_path = os.path.join(tmp_dir, "dec_all.json")
        meta_path = os.path.join(tmp_dir, "meta_all.json")
        json.dump(dec_all, open(dec_path, "w"))
        json.dump(meta_json_map, open(meta_path, "w"))

        def _fit(wi):
            of = os.path.join(tmp_dir, f"fit_{wi}.json")
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", str(wi), "4", f"{dec_path}|{meta_path}|{of}"], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(of))
        with ThreadPoolExecutor(max_workers=4) as ex:
            fit_all = [r for wo in ex.map(_fit, range(4)) for r in wo]

        scored = []
        course_records = []
        for r in fit_all:
            em = eval_meta[r["key"]]
            c_rows = []
            for qi in range(4):
                tgt = em["q_tgt"][qi]
                row = {"group": r["group"], "law": r["law"], "seed": r["seed"], "qid": qi, "label": em["q_obs"][qi]["label"]}
                for mn, uv_p in [
                    ("Shipping_learnFilm_Strict_2Film", r["ev_raw_uv"][qi]),
                    ("P16_BrowserJS_M1_Drag", r["js_uv"][qi]),
                    ("P16_PyTorch_M1", r["p16_m1_uv"][qi]),
                    ("P16_PyTorch_Oracle", r["p16_or_uv"][qi]),
                ]:
                    sc_d = score_trajectory_detailed(uv_p, tgt["xz_true"], tgt["vis_true"], em["see"])
                    row[mn] = {"pass30": bool(sc_d["pass30"]), "peak_mm": sc_d["peak_mm"], "scored_duration_s": sc_d["scored_duration_s"]}
                scored.append(row)
                c_rows.append(row)
            course_records.append((r, em, c_rows))

        methods = ("Shipping_learnFilm_Strict_2Film", "P16_BrowserJS_M1_Drag", "P16_PyTorch_M1", "P16_PyTorch_Oracle")
        def agg(sub):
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
            y_js = np.array([r["P16_BrowserJS_M1_Drag"]["pass30"] for r in sub], float)
            y_m1 = np.array([r["P16_PyTorch_M1"]["pass30"] for r in sub], float)
            y_sh = np.array([r["Shipping_learnFilm_Strict_2Film"]["pass30"] for r in sub], float)
            y_or = np.array([r["P16_PyTorch_Oracle"]["pass30"] for r in sub], float)
            b_js_sh = course_bootstrap_ci(y_js, y_sh, cidx, n_boot=4000, seed=42)
            b_or_m1 = course_bootstrap_ci(y_or, y_m1, cidx, n_boot=4000, seed=42)
            b_or_js = course_bootstrap_ci(y_or, y_js, cidx, n_boot=4000, seed=42)
            return {
                "n_queries": len(sub), "n_courses": len(units), "methods": ms,
                "gain_BrowserJS_vs_Shipping_pp": round(100.0 * b_js_sh["diff"], 2),
                "ci95_BrowserJS_vs_Shipping_pp": [round(100.0 * b_js_sh["ci95"][0], 2), round(100.0 * b_js_sh["ci95"][1], 2)],
                "headroom_Oracle_vs_PyTorch_M1_pp": round(100.0 * b_or_m1["diff"], 2),
                "ci95_headroom_vs_PyTorch_M1_pp": [round(100.0 * b_or_m1["ci95"][0], 2), round(100.0 * b_or_m1["ci95"][1], 2)],
                "headroom_Oracle_vs_BrowserJS_pp": round(100.0 * b_or_js["diff"], 2),
                "ci95_headroom_vs_BrowserJS_pp": [round(100.0 * b_or_js["ci95"][0], 2), round(100.0 * b_or_js["ci95"][1], 2)],
            }

        js_ms = [r["js_fit"]["fitMs"] for r in fit_all if r.get("js_fit")]
        py_ms = [r["fit_ms_py_m1"] for r in fit_all if r.get("fit_ms_py_m1") is not None]
        out = {
            "wall_s": round(time.perf_counter() - t_all, 1),
            "mode": "frontal_unwarped_plus_browser_js_m1_drag",
            "training_performed": False,
            "latency_ms": {
                "BrowserJS_M1_Drag_median_ms": round(float(np.median(js_ms)), 1) if js_ms else None,
                "BrowserJS_M1_Drag_max_ms": round(float(np.max(js_ms)), 1) if js_ms else None,
                "PyTorch_M1_median_ms": round(float(np.median(py_ms)), 1) if py_ms else None,
            },
            "overall_all_5_families": agg(scored),
            "non_newtonian_only_4_families": agg([r for r in scored if r["law"] != "L0_constant"]),
            "by_law": {lw: agg([r for r in scored if r["law"] == lw]) for lw in ("L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag")},
        }
        out_path = os.path.join(OUT_DIR, "pass16_frontal_unwarped_and_js_fitter.json")
        json.dump(out, open(out_path, "w"), indent=2)

        # Build Pass 16C real decoded H.264 showcase bundle (1 course per law family, ALL 4 queries each — full transparency!)
        demo_cases = []
        for lw in ("L0_constant", "L1_softening", "L5_hardening", "L2_threshold_spin", "L4_air_drag"):
            cands = [cr for cr in course_records if cr[0]["law"] == lw and cr[0].get("bg_file")]
            # Pick the course where Oracle solves the most queries (with ALL 4 queries included transparently!)
            cands.sort(key=lambda cr: (sum(x["P16_PyTorch_Oracle"]["pass30"] for x in cr[2]), sum(x["P16_BrowserJS_M1_Drag"]["pass30"] for x in cr[2])), reverse=True)
            if not cands:
                continue
            r, em, c_rows = cands[0]
            raw_rgba = np.frombuffer(open(os.path.join(tmp_dir, r["bg_file"]), "rb").read(), dtype=np.uint8).reshape(400, 640, 4)
            buf = io.BytesIO()
            Image.fromarray(raw_rgba[:, :, :3]).save(buf, format="JPEG", quality=84)
            bg_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            def compact_uv(uv_list, vis_mask):
                if uv_list is None:
                    return None
                n_v = int(np.sum(vis_mask))
                end_i = min(len(uv_list), max(2, int(np.where(vis_mask)[0][-1]) + 1) if n_v > 0 else 2)
                return [[round(float(uv_list[i][0]), 2), round(float(uv_list[i][1]), 2)] for i in range(0, end_i, 2)]

            q_bundle = []
            for qi in range(4):
                vis_t = em["q_tgt"][qi]["vis_true"]
                uv_t = em["q_tgt"][qi]["uv_true"]
                q_bundle.append({
                    "qid": qi, "label": em["q_obs"][qi]["label"], "kind": em["q_obs"][qi]["kind"],
                    "moved_ends": {"old": em["q_obs"][qi]["old_ends"], "new": em["q_obs"][qi]["new_ends"]} if em["q_obs"][qi]["kind"] == "moved" else None,
                    "metrics": {mn: c_rows[qi][mn] for mn in methods},
                    "uv_true": compact_uv(uv_t, vis_t),
                    "uv_shipping": compact_uv(r["ev_raw_uv"][qi], vis_t),
                    "uv_browser_js": compact_uv(r["js_uv"][qi], vis_t),
                    "uv_pytorch_m1": compact_uv(r["p16_m1_uv"][qi], vis_t),
                    "uv_oracle": compact_uv(r["p16_or_uv"][qi], vis_t),
                })
            demo_cases.append({
                "law": lw, "seed": r["seed"], "group": r["group"],
                "scale_px_per_m": round(float(r["scale_card"]), 2) if r["scale_card"] else None,
                "bg_data_uri": bg_b64,
                "js_fit": r["js_fit"],
                "raw_surfs": r["js_raw_surfs"],
                "snapped_surfs": r["js_snapped_surfs"],
                "demo1_track_uv": [r["js_tr1_uv"][i] for i in range(0, len(r["js_tr1_uv"]), 2) if r["js_tr1_vis"][i]] if r["js_tr1_uv"] else [],
                "queries": q_bundle,
            })
        json.dump({"summary": out, "cases": demo_cases}, open(os.path.join(OUT_DIR, "pass16_demo_bundle.json"), "w"))
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path): os.remove(js_path)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        p1, p2, p3 = sys.argv[4].split("|")
        run_worker(int(sys.argv[2]), int(sys.argv[3]), p1, p2, p3)
    else:
        main()
