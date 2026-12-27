"""Pass 11 Follow-Up B (Card Precondition Ablation):
Separates TWO distinct physical preconditions uncovered by `pass11_card_preconditions.py`:
  1. Visual plank clutter: Leaving a high-contrast dark card frame painted over the ramps during
     recording vs removing the calibration card before the drop (using the EXACT same metadata-free
     `deriveCanonicalCardDestination` from known 60x40 cm dims!).
  2. Non-parallel card tilt vs parallel-plane offset: Parallel 5-10 cm wall parallax preserves the
     vanishing line (benign scale factor absorbed by `learnFilm()`), whereas tilting the card
     out-of-plane by 10 deg relative to the plank plane distorts the vanishing line!

Evaluated on all 8 disjoint replication layouts (`rep_86500`, clean_severe ±15/10/5 deg +
clean_frontal negative control) with 3 noisy tap trials each, emitting every row (zero omissions).
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_tap_sensitivity import build_course_bundle, score_trajectory_detailed, select_disjoint_seeds
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_ABL = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { initPhysics } from '../../src/physics.js'
import { evaluateDecodedWorkflow } from './export_production/decoded_video_evaluator.mjs'
import { deriveCanonicalCardDestination, solveHomography4Pt } from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile, outFile] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))
const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: false, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })
  const wfRes = {}
  for (const wf of obs.workflows) {
    wfRes[wf.name] = wf.tap_trials.map((corners, ti) => {
      let H = null, dst = null, conv = 'none'
      if (corners) {
        const d = deriveCanonicalCardDestination(corners, 0.60, 0.40)
        if (d) { H = solveHomography4Pt(corners, d.dstCorners); dst = d.dstCorners; conv = d.convention }
      }
      return {
        trial_idx: ti,
        eval: evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
          H, tapCoords: corners, cardDst: dst, cardConvention: conv,
        }),
      }
    })
  }
  out.push({ seed: it.seed, cond: it.cond, card_in_video: it.card_in_video, workflows: wfRes })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def main():
    p9a = json.load(open(os.path.join(OUT_DIR, "pass9a_self_supervised_oblique.json")))
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in p9a["seeds"]}
    )
    rep_seeds = select_disjoint_seeds(86500, 8, used_fps)
    bundles = {s: build_course_bundle(s) for s in rep_seeds}

    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_cabl_")
    js_path = os.path.join(HERE, "_tmp_p11_cabl.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_ABL)
        jobs = []
        for s in rep_seeds:
            jobs.append((s, "clean_frontal", (0.0, 0.0, 0.0), False))   # Card removed before drop
            jobs.append((s, "clean_severe", (15.0, 10.0, 5.0), False))  # Card removed before drop
            jobs.append((s, "clean_severe", (15.0, 10.0, 5.0), True))   # Card painted over ramps during drop

        def sample_taps(see, card_w, base_seed, n=3):
            res = []
            for ti in range(n):
                rr = np.random.default_rng(base_seed + ti * 97)
                res.append([[round(float(see(p)[0][0] / 2.0 + rr.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + rr.normal(0, 1.5)), 3)] for p in card_w])
            return res

        def _render(j):
            seed, cname, (ym, pm, rm), paint_card = j
            c, P, t1, t2, q_runs, signs = bundles[seed]
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            # Planar centered 60x40 cm card
            card_planar = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            # Non-parallel card tilted 10 deg in yaw around its center (breaks vanishing line!)
            th = math.radians(10.0)
            card_tilted10 = [
                (mx - 0.30 * math.cos(th), mz - 0.20, -0.30 * math.sin(th)),
                (mx + 0.30 * math.cos(th), mz - 0.20, +0.30 * math.sin(th)),
                (mx + 0.30 * math.cos(th), mz + 0.20, +0.30 * math.sin(th)),
                (mx - 0.30 * math.cos(th), mz + 0.20, -0.30 * math.sin(th)),
            ]
            # Non-parallel card tilted 20 deg in yaw
            th2 = math.radians(20.0)
            card_tilted20 = [
                (mx - 0.30 * math.cos(th2), mz - 0.20, -0.30 * math.sin(th2)),
                (mx + 0.30 * math.cos(th2), mz - 0.20, +0.30 * math.sin(th2)),
                (mx + 0.30 * math.cos(th2), mz + 0.20, +0.30 * math.sin(th2)),
                (mx - 0.30 * math.cos(th2), mz + 0.20, -0.30 * math.sin(th2)),
            ]
            tag = f"{seed}_{cname}_{'painted' if paint_card else 'removed'}"
            m1, m2 = f"{tag}_1.mp4", f"{tag}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, wall_card_world=card_planar if paint_card else None)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, wall_card_world=card_planar if paint_card else None)

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            pe = [ends(p) for p in P[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            tc = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            pc = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(e_, 0)] for e_ in pe]
            t_grid = np.arange(241) / 60.0
            q_obs, q_tgt = [], []
            for kind, qid, param, tq, new_pk in q_runs:
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                if kind == "start":
                    q_obs.append({"qid": qid, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                else:
                    q_obs.append({"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            wfs = [
                {"name": "no_rect", "tap_trials": [None]},
                {"name": "card_planar_mf", "tap_trials": sample_taps(see, card_planar, seed * 31 + 3, 3)},
            ]
            if cname == "clean_severe" and not paint_card:
                wfs.append({"name": "card_out_of_plane_tilt_10deg", "tap_trials": sample_taps(see, card_tilted10, seed * 31 + 11, 3)})
                wfs.append({"name": "card_out_of_plane_tilt_20deg", "tap_trials": sample_taps(see, card_tilted20, seed * 31 + 12, 3)})
            obs_f = f"obs_{tag}.json"
            json.dump({"size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid", "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs, "workflows": wfs}, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"seed": seed, "cond": cname, "card_in_video": paint_card, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, (seed, cname, paint_card), {"see": see, "q_tgt": q_tgt}

        man, meta = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for item, key, m in ex.map(_render, jobs):
                man.append(item); meta[key] = m
        shards = [man[i::4] for i in range(4)]
        def _run(wi):
            mf, of = f"m_{wi}.json", f"o_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            raw = [r for wo in ex.map(_run, range(4)) for r in wo]

        agg = {}
        for r in raw:
            key = (r["seed"], r["cond"], r["card_in_video"])
            m = meta[key]
            grp = f"{r['cond']}__{'card_painted_over_ramps' if r['card_in_video'] else 'card_removed_before_drop'}"
            for wn, trials in r["workflows"].items():
                rec = agg.setdefault(grp, {}).setdefault(wn, {"pass_1f": 0, "pass_pol": 0, "fit_ok_trials": 0, "n_trials": 0, "n_q": 0})
                for tr in trials:
                    ev = tr["eval"]
                    rec["n_trials"] += 1
                    if ev["fit_ok"]: rec["fit_ok_trials"] += 1
                    for qi, q in enumerate(ev["queries"]):
                        tgt = m["q_tgt"][qi]
                        s1 = score_trajectory_detailed(q["uv_1f"], tgt["xz_true"], tgt["vis_true"], m["see"])
                        sp = score_trajectory_detailed(q["uv_policy"], tgt["xz_true"], tgt["vis_true"], m["see"])
                        rec["n_q"] += 1
                        rec["pass_1f"] += int(s1["pass30"])
                        rec["pass_pol"] += int(sp["pass30"])

        out = {"wall_s": round(time.perf_counter() - t0, 1), "panel": "rep_86500 (8 disjoint layouts)", "results": {}}
        for grp, wd in agg.items():
            out["results"][grp] = {
                wn: {
                    "n_q": v["n_q"],
                    "fit_ok_rate": round(v["fit_ok_trials"] / max(1, v["n_trials"]), 3),
                    "pass30_1f": round(v["pass_1f"] / max(1, v["n_q"]), 4),
                    "pass30_policy": round(v["pass_pol"] / max(1, v["n_q"]), 4),
                }
                for wn, v in wd.items()
            }
        out_path = os.path.join(OUT_DIR, "pass11_card_interference_ablation.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
