"""Pass 14C (Product Latency Optimization — Zero Training!):
Benchmarks `evaluateTapSensitivity` with `nDraws = 2` (2 balanced opposing keystone draws) vs
`nDraws = 4` (current default) vs `nDraws = 6` across ALL 8 disjoint replication layouts (`rep_86500`,
clean severe + shaky compressed moderate, pre-drop removable metadata-free 60x40 cm card, N=96 requests).

Measures exact Node wall-clock ms latency per tap-sensitivity check alongside:
  - Abstention accepted-subset accuracy & coverage
  - Closed-loop 100%-coverage `selective_2x_retap_average` accuracy & prompt rate!
Tests whether `nDraws = 2` cuts browser UX tap-check latency ~2x with near-identical accuracy!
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
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}

JS_NDRAWS = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { performance } from 'node:perf_hooks'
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

  const evBase = evalCorners(loc1, loc2, obs, obs.tap1)
  const avgCorners = obs.tap1.map((p, i) => [0.5 * (p[0] + obs.tap2[i][0]), 0.5 * (p[1] + obs.tap2[i][1])])
  const evAvg = evalCorners(loc1, loc2, obs, avgCorners)

  const byN = {}
  for (const nd of [2, 4, 6]) {
    const t0 = performance.now()
    const sens = evaluateTapSensitivity(loc1.points, loc1.empty, loc1.fps, obs, obs.tap1, {
      widthM: 0.60, heightM: 0.40, sigmaPx: 1.5, nDraws: nd, spreadPxThreshold: 22.0,
    })
    byN[String(nd)] = {
      ms: Number((performance.now() - t0).toFixed(1)),
      flags: sens ? sens.per_query.map(q => Boolean(q.recommend_retap)) : obs.queries.map(() => true),
    }
  }
  out.push({ seed: it.seed, cond: it.cond, evBase_uv: evBase.queries.map(q => q.uv_policy), evAvg_uv: evAvg.queries.map(q => q.uv_policy), byN })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def main():
    t0 = time.perf_counter()
    p9a = json.load(open(os.path.join(OUT_DIR, "pass9a_self_supervised_oblique.json")))
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in p9a["seeds"]}
    )
    rep_seeds = select_disjoint_seeds(86500, 8, used_fps)
    bundles = {s: build_course_bundle(s) for s in rep_seeds}

    tmp_dir = tempfile.mkdtemp(prefix="neon_p14_nd_")
    js_path = os.path.join(HERE, "_tmp_p14_nd.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_NDRAWS)
        jobs = [(s, "clean_severe", (15.0, 10.0, 5.0), None) for s in rep_seeds] + [(s, "shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG) for s in rep_seeds]

        def _render(j):
            seed, cname, (ym, pm, rm), pert = j
            c, P, t1, t2, q_runs, signs = bundles[seed]
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_w = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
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
                q_obs.append({"qid": qid, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]} if kind == "start" else {"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            r1 = np.random.default_rng(seed * 101 + len(cname) * 13)
            r2 = np.random.default_rng(seed * 211 + len(cname) * 17)
            sample = lambda rr: [[round(float(see(p)[0][k] / 2.0 + rr.normal(0, 1.5)), 3) for k in range(2)] for p in card_w]
            obs_f = f"obs_{tag}.json"
            json.dump({"size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid", "plank_ends": pe, "plank_clicks": pc, "table_click": tc, "queries": q_obs, "tap1": sample(r1), "tap2": sample(r2)}, open(os.path.join(tmp_dir, obs_f), "w"))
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

        summary = {}
        base_acc = []
        for nd in ("2", "4", "6"):
            ms_list, acc_ab, cov_ab, acc_2x, pr_list = [], [], [], [], []
            for r in raw:
                m = meta[(r["seed"], r["cond"])]
                ms_list.append(r["byN"][nd]["ms"])
                for qi in range(6):
                    tgt = m["q_tgt"][qi]
                    pb = score_trajectory_detailed(r["evBase_uv"][qi], tgt["xz_true"], tgt["vis_true"], m["see"])["pass30"]
                    pa = score_trajectory_detailed(r["evAvg_uv"][qi], tgt["xz_true"], tgt["vis_true"], m["see"])["pass30"]
                    fl = r["byN"][nd]["flags"][qi]
                    if nd == "2": base_acc.append(pb)
                    pr_list.append(fl)
                    acc_2x.append(pa if fl else pb)
                    if not fl: acc_ab.append(pb)
                    cov_ab.append(not fl)
            summary[f"nDraws_{nd}"] = {
                "median_latency_ms": round(float(np.median(ms_list)), 1),
                "mean_latency_ms": round(float(np.mean(ms_list)), 1),
                "retap_prompt_rate": round(float(np.mean(pr_list)), 4),
                "selective_2x_retap_avg_pass30": round(float(np.mean(acc_2x)), 4),
                "abstain_accepted_acc": round(float(np.mean(acc_ab)), 4) if acc_ab else None,
                "abstain_coverage": round(float(np.mean(cov_ab)), 4),
            }
        out = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "n_requests": len(base_acc),
            "single_tap_baseline_pass30": round(float(np.mean(base_acc)), 4),
            "by_nDraws": summary,
        }
        out_path = os.path.join(OUT_DIR, "pass14_tap_sensitivity_fast_ablation.json")
        json.dump(out, open(out_path, "w"), indent=2)
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
