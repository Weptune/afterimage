"""Pass 12 (Breakthrough #3 — Closed-Loop Product UX Evaluation):
Quantifies the real end-to-end 100%-coverage accuracy gain of our general `±1.5 px` tap-sensitivity
check (`evaluateTapSensitivity`) when wired into a closed-loop user workflow on ALL 8 disjoint
replication layouts (`rep_86500`, pre-drop removable metadata-free 60x40 cm card, clean severe +
shaky compressed moderate, 3 initial noisy tap trials per layout = 288 requests)!

Compares four realistic workflows at matched 100% coverage (plus selective abstention reference):
  1. `single_tap_proceed`         : User taps 4 corners once (±1.5 px) -> proceed blindly (0% retap cost).
  2. `selective_2x_retap_average` : Run `evaluateTapSensitivity` (zero GT!). ONLY when flagged, ask user
                                    for one quick second tap round (±1.5 px) and average both tap sets!
  3. `selective_zoom_loupe_retap` : ONLY when flagged, offer a 2.5x zoomed corner loupe (±0.6 px tap)!
  4. `always_zoom_loupe`          : Force 2.5x loupe on 100% of sessions (upper-bound friction reference).
  5. `selective_abstain_only`     : Refuse flagged queries (accepted-subset accuracy & coverage).
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_tap_sensitivity import build_course_bundle, score_trajectory_detailed, select_disjoint_seeds
from sim_courses import course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}

JS_UX = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { initPhysics } from '../../src/physics.js'
import { evaluateDecodedWorkflow, evaluateTapSensitivity } from './export_production/decoded_video_evaluator.mjs'
import { deriveCanonicalCardDestination, solveHomography4Pt } from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile, outFile] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))

function evalCorners(loc1, loc2, obs, corners) {
  const d = deriveCanonicalCardDestination(corners, 0.60, 0.40)
  const H = d ? solveHomography4Pt(corners, d.dstCorners) : null
  return evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
    H, tapCoords: corners, cardDst: d?.dstCorners ?? null, cardConvention: d?.convention ?? 'failed',
  })
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const useStab = it.cond.startsWith('shaky')
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })

  const trials = []
  for (const tr of obs.trials) {
    const evBase = evalCorners(loc1, loc2, obs, tr.tap1)
    const sens = evaluateTapSensitivity(loc1.points, loc1.empty, loc1.fps, obs, tr.tap1, {
      widthM: 0.60, heightM: 0.40, sigmaPx: 1.5, nDraws: 4, spreadPxThreshold: 22.0,
    })
    const avgCorners = tr.tap1.map((p, i) => [0.5 * (p[0] + tr.tap2[i][0]), 0.5 * (p[1] + tr.tap2[i][1])])
    const evAvg = evalCorners(loc1, loc2, obs, avgCorners)
    const evLoupe = evalCorners(loc1, loc2, obs, tr.loupe)
    trials.push({ trial_idx: tr.idx, sens, evBase, evAvg, evLoupe })
  }
  out.push({ seed: it.seed, cond: it.cond, trials })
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

    tmp_dir = tempfile.mkdtemp(prefix="neon_p12_ux_")
    js_path = os.path.join(HERE, "_tmp_p12_ux.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_UX)
        jobs = []
        for s in rep_seeds:
            jobs.append((s, "clean_severe", (15.0, 10.0, 5.0), None))
            jobs.append((s, "shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG))

        def _render(j):
            seed, cname, (ym, pm, rm), pert = j
            c, P, t1, t2, q_runs, signs = bundles[seed]
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_w = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]

            # Pre-drop removable card (zero ramp clutter!)
            tag = f"{seed}_{cname}"
            m1, m2 = f"{tag}_1.mp4", f"{tag}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, wall_card_world=None, perturbation=pert)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, wall_card_world=None, perturbation=pert)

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

            trials = []
            for ti in range(3):
                r1 = np.random.default_rng(seed * 101 + len(cname) * 13 + ti)
                r2 = np.random.default_rng(seed * 211 + len(cname) * 17 + ti)
                r3 = np.random.default_rng(seed * 307 + len(cname) * 19 + ti)
                sample = lambda rr, sig: [[round(float(see(p)[0][k] / 2.0 + rr.normal(0, sig)), 3) for k in range(2)] for p in card_w]
                trials.append({"idx": ti, "tap1": sample(r1, 1.5), "tap2": sample(r2, 1.5), "loupe": sample(r3, 0.6)})

            obs_f = f"obs_{tag}.json"
            json.dump({"size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid", "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs, "trials": trials}, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"seed": seed, "cond": cname, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, (seed, cname), {"see": see, "q_tgt": q_tgt}

        man, meta = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, key, m in ex.map(_render, jobs):
                man.append(it); meta[key] = m
        shards = [man[i::4] for i in range(4)]
        def _run(wi):
            mf, of = f"m_{wi}.json", f"o_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0: raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            raw = [r for wo in ex.map(_run, range(4)) for r in wo]

        rows = []
        for r in raw:
            m = meta[(r["seed"], r["cond"])]
            for tr in r["trials"]:
                for qi in range(6):
                    tgt = m["q_tgt"][qi]
                    p_base = score_trajectory_detailed(tr["evBase"]["queries"][qi]["uv_policy"], tgt["xz_true"], tgt["vis_true"], m["see"])["pass30"]
                    p_avg = score_trajectory_detailed(tr["evAvg"]["queries"][qi]["uv_policy"], tgt["xz_true"], tgt["vis_true"], m["see"])["pass30"]
                    p_loupe = score_trajectory_detailed(tr["evLoupe"]["queries"][qi]["uv_policy"], tgt["xz_true"], tgt["vis_true"], m["see"])["pass30"]
                    flag = bool(tr["sens"]["per_query"][qi]["recommend_retap"]) if tr["sens"] else True
                    rows.append({
                        "seed": r["seed"], "cond": r["cond"], "trial": tr["trial_idx"], "qid": qi,
                        "flagged": flag,
                        "single_tap": p_base,
                        "sel_2x_avg": p_avg if flag else p_base,
                        "sel_loupe": p_loupe if flag else p_base,
                        "always_loupe": p_loupe,
                    })

        def summarize(sub):
            n = len(sub)
            cidx = np.array([r["seed"] for r in sub])
            y_base = np.array([r["single_tap"] for r in sub], float)
            y_avg = np.array([r["sel_2x_avg"] for r in sub], float)
            y_slp = np.array([r["sel_loupe"] for r in sub], float)
            y_alp = np.array([r["always_loupe"] for r in sub], float)
            fl = np.array([r["flagged"] for r in sub], bool)
            b_avg = course_bootstrap_ci(y_avg, y_base, cidx, n_boot=4000, seed=42)
            b_slp = course_bootstrap_ci(y_slp, y_base, cidx, n_boot=4000, seed=42)
            return {
                "n_requests": n,
                "retap_prompt_rate": round(float(fl.mean()), 4),
                "single_tap_proceed": round(float(y_base.mean()), 4),
                "selective_2x_retap_average": round(float(y_avg.mean()), 4),
                "gain_2x_avg_pp": round(100.0 * b_avg["diff"], 2),
                "ci95_2x_avg_pp": [round(100.0 * b_avg["ci95"][0], 2), round(100.0 * b_avg["ci95"][1], 2)],
                "selective_zoom_loupe_retap": round(float(y_slp.mean()), 4),
                "gain_sel_loupe_pp": round(100.0 * b_slp["diff"], 2),
                "ci95_sel_loupe_pp": [round(100.0 * b_slp["ci95"][0], 2), round(100.0 * b_slp["ci95"][1], 2)],
                "always_zoom_loupe": round(float(y_alp.mean()), 4),
                "abstain_only_accepted_acc": round(float(y_base[~fl].mean()), 4) if (~fl).any() else None,
                "abstain_only_coverage": round(float((~fl).mean()), 4),
            }

        out = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "panel": "rep_86500 (8 disjoint layouts, pre-drop removable metadata-free 60x40cm card)",
            "combined": summarize(rows),
            "by_condition": {
                cn: summarize([r for r in rows if r["cond"] == cn])
                for cn in ("clean_severe", "shaky_compressed_moderate")
            },
        }
        out_path = os.path.join(OUT_DIR, "pass12_closed_loop_retap_ux.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
