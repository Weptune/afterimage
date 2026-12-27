"""Pass 11 (Workstream 2): Reproduce Codex's `taps.py` on 86006 shaky+tilt, trace stage-by-stage
divergence across ordinary retaps, AND evaluate a general (non-seed-specific) tap-sensitivity
refusal/retap policy across layouts at matched coverage.

Two clean parts:
  Part A (`86006` Shaky+Tilt Stage-by-Stage Trace):
    Decodes `86006` shaky+tilt once, holds tracks/background/clicks fixed, and runs exact corners (0),
    demo taps (1), benchmark taps, and 8 alternative noisy draws (2..9) through ONE shared evaluator
    (`export_production/decoded_video_evaluator.mjs`). Traces tracking -> projective transform ->
    Clip-1 fit -> contact sequence -> forecast selection & 3D peak error + scored visible duration.

  Part B (General Tap-Sensitivity Retap Policy across Dev & Replication Layouts):
    Runs `evaluateTapSensitivity` (±1.5 px deterministic retap jitter, ZERO ground truth, ZERO
    seed-specific rules) across `dev_86000` (6 layouts) and `rep_86500` (8 disjoint layouts) on
    severe tilt & shaky+tilt clips (3 noisy tap realizations each). Compares:
      - Always proceed (100% coverage)
      - Tap-sensitivity selective proceed (refuse/retap when plausible ±1.5 px jitter causes large
        trajectory spread, fit instability, or policy flip)
      - Random refusal baseline at EXACT matched coverage
    Reports accepted accuracy, refused accuracy (misses among refusals vs false-alarm good cases),
    and separate dev vs replication tables.
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course, score_3d_plane_m
from sim_controls_v2 import render_h264_clip_controlled
from sim_courses import SETUP, course_id, layout_fingerprint, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}


def score_trajectory_detailed(uv, xz_true, vis_true, see):
    """Score peak 3D error in mm while visible, plus scored duration, visible fraction, and fixed horizons."""
    n_vis = int(vis_true.sum())
    scored_dur_s = round(max(0, n_vis - 1) / 60.0, 3) if n_vis > 0 else 0.0
    vis_frac = round(n_vis / len(vis_true), 4)
    horizons = {}
    if uv is None or n_vis == 0:
        for hs in (0.5, 1.0, 1.5, 2.0):
            horizons[f"{hs:.1f}s"] = None
        return {
            "pass30": False,
            "peak_mm": None,
            "scored_frames": n_vis,
            "scored_duration_s": scored_dur_s,
            "visible_fraction": vis_frac,
            "peak_time_s": None,
            "first_exceed_30mm_s": None,
            "horizons_mm": horizons,
        }
    n = min(len(uv), len(xz_true), len(vis_true))
    errs = np.full(n, np.nan, dtype=np.float64)
    for k in range(n):
        if not vis_true[k]:
            continue
        p = uv[k]
        if p is None or not (math.isfinite(p[0]) and math.isfinite(p[1])):
            errs[k] = 999.0
        else:
            xp, zp = see.unproject_y0(p[0], p[1])
            errs[k] = math.hypot(xp - xz_true[k, 0], zp - xz_true[k, 1]) * 1000.0
    valid_idx = np.where(np.isfinite(errs))[0]
    if len(valid_idx) == 0:
        return {
            "pass30": False, "peak_mm": None, "scored_frames": n_vis,
            "scored_duration_s": scored_dur_s, "visible_fraction": vis_frac,
            "peak_time_s": None, "first_exceed_30mm_s": None,
            "horizons_mm": {f"{hs:.1f}s": None for hs in (0.5, 1.0, 1.5, 2.0)},
        }
    pk_idx = int(valid_idx[int(np.argmax(errs[valid_idx]))])
    pk_mm = float(errs[pk_idx])
    exc = valid_idx[errs[valid_idx] > 30.0]
    first_exc_s = round(int(exc[0]) / 60.0, 3) if len(exc) > 0 else None
    for hs in (0.5, 1.0, 1.5, 2.0):
        fi = int(round(hs * 60))
        if fi < n and vis_true[fi] and np.isfinite(errs[fi]):
            horizons[f"{hs:.1f}s"] = round(float(errs[fi]), 1)
        else:
            horizons[f"{hs:.1f}s"] = None
    return {
        "pass30": bool(pk_mm <= 30.0),
        "peak_mm": round(pk_mm, 1),
        "scored_frames": n_vis,
        "scored_duration_s": scored_dur_s,
        "visible_fraction": vis_frac,
        "peak_time_s": round(pk_idx / 60.0, 3),
        "first_exceed_30mm_s": first_exc_s,
        "horizons_mm": horizons,
    }


JS_TAPS = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { initPhysics } from '../../src/physics.js'
import { evaluateDecodedWorkflow, evaluateTapSensitivity } from './export_production/decoded_video_evaluator.mjs'
import {
  applyHomographyPt,
  deriveCanonicalCardDestination,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile = 'manifest.json', outFile = 'out.json'] = process.argv.slice(2)
const cfg = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))

// Part A: 86006 stage-by-stage trace across exact, demo, benchmark, and 8 noisy retaps (only in worker 0!)
let partAOut = null
if (cfg.partA) {
const pA = cfg.partA
const obsA = JSON.parse(readFileSync(`${dir}/${pA.obs_file}`, 'utf8'))
const loc1A = await readFilmLocalPipeline(`${dir}/${pA.mp4_1}`, { stabilizeFft: true, extractOptical: false, cleanTrack: true })
const loc2A = await readFilmLocalPipeline(`${dir}/${pA.mp4_2}`, { stabilizeFft: true, extractOptical: false, cleanTrack: true, sharedAligner: loc1A.aligner })

partAOut = {
  seed: pA.seed,
  tracking: {
    clip1_valid_pts: loc1A.points.filter(Boolean).length,
    clip2_valid_pts: loc2A.points.filter(Boolean).length,
    clip1_fps: loc1A.fps,
    clip2_fps: loc2A.fps,
    stab_d1: loc1A.stabilization,
  },
  variants: {},
}

for (const [vid, corners] of Object.entries(obsA.variants)) {
  const H_fixed = solveHomography4Pt(corners, obsA.card_dst)
  const ev = evaluateDecodedWorkflow(loc1A.points, loc2A.points, loc1A.empty, loc1A.fps, loc2A.fps, obsA, {
    H: H_fixed,
    tapCoords: corners,
    cardDst: obsA.card_dst,
    cardConvention: 'legacy_see_f_dst_for_taps_repro',
    includeTrace: true,
  })
  const p0a = applyHomographyPt(H_fixed, obsA.plank_ends[0][0][0], obsA.plank_ends[0][0][1])
  const p0b = applyHomographyPt(H_fixed, obsA.plank_ends[0][1][0], obsA.plank_ends[0][1][1])
  const p1a = obsA.plank_ends[1] ? applyHomographyPt(H_fixed, obsA.plank_ends[1][0][0], obsA.plank_ends[1][0][1]) : null
  const p1b = obsA.plank_ends[1] ? applyHomographyPt(H_fixed, obsA.plank_ends[1][1][0], obsA.plank_ends[1][1][1]) : null
  const angDeg = (a, b) => (a && b ? Number((Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI).toFixed(3)) : null)
  const tapSens = evaluateTapSensitivity(loc1A.points, loc1A.empty, loc1A.fps, obsA, corners, {
    cardDstFixed: obsA.card_dst,
    sigmaPx: 1.5,
    nDraws: 4,
    spreadPxThreshold: 22.0,
  })
  partAOut.variants[vid] = {
    corners,
    projective_stage: {
      plank0_rect_deg: angDeg(p0a, p0b),
      plank1_rect_deg: angDeg(p1a, p1b),
      q65_start_rect: applyHomographyPt(H_fixed, obsA.queries[1].start_px[0], obsA.queries[1].start_px[1]).map(v => Number(v.toFixed(2))),
    },
    eval: ev,
    tap_sensitivity: tapSens,
  }
}
}

// Part B: Multi-layout general tap-sensitivity evaluation (using metadata-free card destination!)
const partBOut = []
for (const item of cfg.partB) {
  const obs = JSON.parse(readFileSync(`${dir}/${item.obs_file}`, 'utf8'))
  const useStab = item.cond.startsWith('shaky')
  const loc1 = await readFilmLocalPipeline(`${dir}/${item.mp4_1}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${item.mp4_2}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })
  const trials = []
  for (let ti = 0; ti < obs.tap_trials.length; ti++) {
    const corners = obs.tap_trials[ti]
    const derived = deriveCanonicalCardDestination(corners, 0.60, 0.40)
    const H = derived ? solveHomography4Pt(corners, derived.dstCorners) : null
    const ev = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
      H,
      tapCoords: corners,
      cardDst: derived?.dstCorners ?? null,
      cardConvention: derived?.convention ?? 'failed',
      includeTrace: false,
    })
    const sens = evaluateTapSensitivity(loc1.points, loc1.empty, loc1.fps, obs, corners, {
      widthM: 0.60,
      heightM: 0.40,
      sigmaPx: 1.5,
      nDraws: 4,
      spreadPxThreshold: 22.0,
    })
    trials.push({ trial_idx: ti, corners, eval: ev, tap_sensitivity: sens })
  }
  partBOut.push({ panel: item.panel, seed: item.seed, cond: item.cond, trials })
}

writeFileSync(`${dir}/${outFile}`, JSON.stringify({ partA: partAOut, partB: partBOut }))
"""


def select_disjoint_seeds(start: int, n: int, exclude_fps: set):
    seeds, s = [], start
    while len(seeds) < n:
        fp = layout_fingerprint(course_id(s))
        if fp not in exclude_fps:
            seeds.append(s)
            exclude_fps.add(fp)
        s += 1
    return seeds


def build_course_bundle(seed: int):
    c = course_id(seed); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
    sh1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
    t1 = SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    r_q = np.random.default_rng(seed + 777)
    q_runs = []
    for qi, sf in enumerate((0.35, 0.65, 0.80)):
        q_runs.append(("start", qi, sf, SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480), None))
    for mi in range(3):
        k = int(r_q.integers(0, len(P) - 1))
        a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
        m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
        d_vec = (b_arr - a_arr) / 2.0
        w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
        d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang), d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
        if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]): d_rot[1] = -0.05 * abs(d_rot[0])
        new_P = [dict(p) for p in P]
        new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
        q_runs.append(("moved", 3 + mi, k, SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P), new_P[k]))
    signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
    return c, P, t1, t2, q_runs, signs


def main():
    p9a = json.load(open(os.path.join(OUT_DIR, "pass9a_self_supervised_oblique.json")))
    dev_seeds = p9a["seeds"][:6]  # includes 86001..86006!
    if 86006 not in dev_seeds:
        dev_seeds.append(86006)
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in p9a["seeds"]}
    )
    rep_seeds = select_disjoint_seeds(86500, 8, used_fps)

    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_taps_")
    js_path = os.path.join(HERE, "_tmp_p11_taps.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_TAPS)
        bundles = {s: build_course_bundle(s) for s in sorted(set(dev_seeds + rep_seeds + [86006]))}

        def render_item(panel, seed, cname, angs, pert, is_part_a=False):
            c, P, t1, t2, q_runs, signs = bundles[seed]
            ym, pm, rm = angs
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            see_f = build_camera_for_course(c, 0.0, 0.0, 0.0)
            mx, mz = see_f.camera_meta["mx"], see_f.camera_meta["mz"]
            card_world = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            card_dst = [[round(float(q), 3) for q in see_f(p)[0][:2] / 2.0] for p in card_world]
            tag = f"{'A_' if is_part_a else ''}{panel}_{seed}_{cname}"
            m1, m2 = f"{tag}_1.mp4", f"{tag}_2.mp4"
            render_h264_clip_controlled(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, perturbation=pert)
            render_h264_clip_controlled(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, perturbation=pert)

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            plank_ends = [ends(p) for p in P[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            plank_clicks = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]
            t_grid = np.arange(241) / 60.0
            q_obs, q_tgt = [], []
            for kind, qid, param, tq, new_pk in q_runs:
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                if kind == "start":
                    q_obs.append({"qid": qid, "kind": "start", "desc": f"Release at {int(param*100)}% of Ramp 1", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                else:
                    q_obs.append({"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            obs_payload = {
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "card_dst": card_dst, "plank_ends": plank_ends,
                "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
            }
            if is_part_a:
                # Exact Codex taps.py RNGs: benchmark uses `seed*37 + len("shaky_compressed_moderate")` (after 3 imu draws!),
                # 0 = exact corners, 1 = demo taps (seed*37 + 1), 2..9 = alternative draws
                r_bm = np.random.default_rng(seed * 37 + len(cname))
                _ = r_bm.normal(0, 1.5); _ = r_bm.normal(0, 1.5); _ = r_bm.normal(0, 1.0)
                bm_corners = [[round(float(see(p)[0][0] / 2.0 + r_bm.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + r_bm.normal(0, 1.5)), 3)] for p in card_world]
                variants = {"benchmark": bm_corners}
                for j in range(10):
                    rr = np.random.default_rng(seed * 37 + j)
                    variants[str(j)] = [[round(float(see(p)[0][k] / 2.0 + (rr.normal(0, 1.5) if j else 0.0)), 3) for k in range(2)] for p in card_world]
                obs_payload["variants"] = variants
            else:
                tap_trials = []
                for ti in range(3):
                    rr = np.random.default_rng(seed * 101 + len(cname) * 13 + ti)
                    tap_trials.append([[round(float(see(p)[0][k] / 2.0 + rr.normal(0, 1.5)), 3) for k in range(2)] for p in card_world])
                obs_payload["tap_trials"] = tap_trials

            obs_f = f"obs_{tag}.json"
            json.dump(obs_payload, open(os.path.join(tmp_dir, obs_f), "w"))
            return {"panel": panel, "seed": seed, "cond": cname, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f}, {"see": see, "q_tgt": q_tgt}

        # Render Part A (86006 shaky) + Part B (dev_86000 & rep_86500 severe & shaky)
        jobs = [("dev_86000", 86006, "shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG, True)]
        for panel, slist in [("dev_86000", dev_seeds), ("rep_86500", rep_seeds)]:
            for s in slist:
                jobs.append((panel, s, "clean_severe", (15.0, 10.0, 5.0), None, False))
                jobs.append((panel, s, "shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG, False))

        partA_item = None
        partB_items = []
        meta = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(render_item, *j) for j in jobs]
            for j, fut in zip(jobs, futs):
                it, m = fut.result()
                if j[5]:
                    partA_item = it
                    meta[("partA", j[1])] = m
                else:
                    partB_items.append(it)
                    meta[(j[0], j[1], j[2])] = m

        print(f"Rendered {len(jobs)} clip pairs in {time.perf_counter()-t0:.1f}s", flush=True)
        n_workers = 4
        shards = [partB_items[i::n_workers] for i in range(n_workers)]
        def _run_node(wi):
            mf = f"manifest_{wi}.json"
            of = f"out_{wi}.json"
            json.dump({"partA": partA_item if wi == 0 else None, "partB": shards[wi]}, open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            w_outs = list(ex.map(_run_node, range(n_workers)))
        raw = {"partA": w_outs[0]["partA"], "partB": [x for wo in w_outs for x in wo["partB"]]}

        # Analyze Part A: 86006 stage-by-stage trace
        mA = meta[("partA", 86006)]
        traceA = []
        for vid in ["0", "1", "benchmark"] + [str(j) for j in range(2, 10)]:
            v = raw["partA"]["variants"][vid]
            ev = v["eval"]
            q65 = ev["queries"][1]
            sc65 = score_trajectory_detailed(q65["uv_policy"], mA["q_tgt"][1]["xz_true"], mA["q_tgt"][1]["vis_true"], mA["see"])
            starts_peaks = [
                score_trajectory_detailed(ev["queries"][qi]["uv_policy"], mA["q_tgt"][qi]["xz_true"], mA["q_tgt"][qi]["vis_true"], mA["see"])["peak_mm"]
                for qi in range(3)
            ]
            all6_pass = sum(
                score_trajectory_detailed(ev["queries"][qi]["uv_policy"], mA["q_tgt"][qi]["xz_true"], mA["q_tgt"][qi]["vis_true"], mA["see"])["pass30"]
                for qi in range(6)
            )
            ts65 = v["tap_sensitivity"]["per_query"][1] if v["tap_sensitivity"] else None
            traceA.append({
                "variant": vid,
                "label": {"0": "exact_corners", "1": "demo_taps", "benchmark": "benchmark_taps"}.get(vid, f"alt_noisy_{vid}"),
                "plank0_rect_deg": v["projective_stage"]["plank0_rect_deg"],
                "plank1_rect_deg": v["projective_stage"]["plank1_rect_deg"],
                "fit1_ok": ev["fit_ok"],
                "fit1_off_px": ev["off_px"],
                "course_px": ev["trace"]["course_px"] if ev.get("trace") else None,
                "n_fit_surfaces": ev["trace"]["n_fit_surfaces"] if ev.get("trace") else None,
                "same_planks": ev["trace"]["same_planks"] if ev.get("trace") else None,
                "clip2_gate_accepted": ev["gate_statistical"]["accepted"],
                "clip2_gate_reason": ev["gate_statistical"]["reason"],
                "q65_events_1f": q65.get("events_1f"),
                "q65_policy_ask": q65["policy_ask"],
                "q65_branch": q65["actual_forecast_branch"],
                "q65_peak_mm": sc65["peak_mm"],
                "q65_pass30": sc65["pass30"],
                "q65_scored_duration_s": sc65["scored_duration_s"],
                "q65_first_exceed_30mm_s": sc65["first_exceed_30mm_s"],
                "starts_peaks_mm": starts_peaks,
                "all6_pass_count": all6_pass,
                "q65_retap_dev_px": ts65["max_retap_dev_px"] if ts65 else None,
                "q65_retap_policy_flips": ts65["policy_flips"] if ts65 else None,
                "q65_recommend_retap": ts65["recommend_retap"] if ts65 else None,
            })

        # Analyze Part B: General tap-sensitivity policy vs Always Proceed vs Random Matched-Coverage
        partB_summary = {}
        for panel in ("dev_86000", "rep_86500"):
            rows_p = []
            for item in raw["partB"]:
                if item["panel"] != panel:
                    continue
                m = meta[(item["panel"], item["seed"], item["cond"])]
                for tr in item["trials"]:
                    ev = tr["eval"]
                    ts = tr["tap_sensitivity"]
                    for qi in range(6):
                        q = ev["queries"][qi]
                        sc = score_trajectory_detailed(q["uv_policy"], m["q_tgt"][qi]["xz_true"], m["q_tgt"][qi]["vis_true"], m["see"])
                        tsq = ts["per_query"][qi] if ts else {"recommend_retap": True, "max_retap_dev_px": 999.0, "policy_flips": 0, "tap_fit_rate": 0.0}
                        rows_p.append({
                            "seed": item["seed"], "cond": item["cond"], "trial": tr["trial_idx"], "qid": qi,
                            "fit_ok": ev["fit_ok"],
                            "pass30": sc["pass30"],
                            "peak_mm": sc["peak_mm"],
                            "scored_duration_s": sc["scored_duration_s"],
                            "recommend_retap": bool(tsq["recommend_retap"]),
                            "max_retap_dev_px": float(tsq["max_retap_dev_px"]),
                            "policy_flips": int(tsq["policy_flips"]),
                            "tap_fit_rate": float(tsq["tap_fit_rate"]),
                        })

            n_tot = len(rows_p)
            pass_arr = np.array([r["pass30"] for r in rows_p], dtype=bool)
            # Evaluate default threshold (22px + flip + unstable) AND sweep spread thresholds for coverage curve
            sweep = []
            for thr in (12.0, 18.0, 22.0, 30.0, 45.0):
                refuse = np.array([
                    (not r["fit_ok"]) or (r["tap_fit_rate"] < 1.0) or (r["max_retap_dev_px"] > thr) or (r["policy_flips"] > 0)
                    for r in rows_p
                ], dtype=bool)
                acc_mask = ~refuse
                cov = float(acc_mask.mean())
                acc_pass = float(pass_arr[acc_mask].mean()) if acc_mask.any() else None
                ref_miss_rate = float((~pass_arr[refuse]).mean()) if refuse.any() else None
                ref_good_rate = float(pass_arr[refuse].mean()) if refuse.any() else None
                sweep.append({
                    "spread_px_threshold": thr,
                    "n_total": n_tot,
                    "n_accepted": int(acc_mask.sum()),
                    "n_refused": int(refuse.sum()),
                    "coverage": round(cov, 4),
                    "always_proceed_acc": round(float(pass_arr.mean()), 4),
                    "accepted_subset_acc": round(acc_pass, 4) if acc_pass is not None else None,
                    "gain_over_always_proceed_pp": round(100.0 * (acc_pass - float(pass_arr.mean())), 2) if acc_pass is not None else None,
                    "misses_among_refusals": int((~pass_arr & refuse).sum()),
                    "misses_among_refusals_rate": round(ref_miss_rate, 4) if ref_miss_rate is not None else None,
                    "good_among_refusals": int((pass_arr & refuse).sum()),
                    "good_among_refusals_rate": round(ref_good_rate, 4) if ref_good_rate is not None else None,
                    "random_matched_coverage_expected_acc": round(float(pass_arr.mean()), 4),
                })

            # Per-condition breakdown at default threshold (22 px)
            by_cond = {}
            for cname in sorted({r["cond"] for r in rows_p}):
                sub = [r for r in rows_p if r["cond"] == cname]
                pa = np.array([r["pass30"] for r in sub], dtype=bool)
                rf = np.array([r["recommend_retap"] for r in sub], dtype=bool)
                ac = ~rf
                by_cond[cname] = {
                    "n_total": len(sub),
                    "always_proceed_acc": round(float(pa.mean()), 4),
                    "coverage": round(float(ac.mean()), 4),
                    "accepted_acc": round(float(pa[ac].mean()), 4) if ac.any() else None,
                    "misses_among_refusals": int((~pa & rf).sum()),
                    "n_refused": int(rf.sum()),
                    "misses_among_refusals_rate": round(float((~pa[rf]).mean()), 4) if rf.any() else None,
                }
            partB_summary[panel] = {
                "n_layouts": len({r["seed"] for r in rows_p}),
                "n_total_requests": n_tot,
                "always_proceed_acc": round(float(pass_arr.mean()), 4),
                "by_condition_default_22px": by_cond,
                "threshold_sweep": sweep,
            }

        out_obj = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "metric_name": "within 30 mm while visible, up to 4 s",
            "partA_86006_shaky_trace": {
                "tracking": raw["partA"]["tracking"],
                "variants": traceA,
            },
            "partB_general_tap_sensitivity_policy": partB_summary,
        }
        out_path = os.path.join(OUT_DIR, "pass11_tap_sensitivity.json")
        json.dump(out_obj, open(out_path, "w"), indent=2)

        print("\n=== PART A: 86006 Shaky+Tilt Stage-by-Stage Trace (65% release) ===")
        for r in traceA:
            print(f"  {r['variant']:10s} ({r['label']:14s}): p0={r['plank0_rect_deg']}deg fit1_off={r['fit1_off_px']}px c2={r['clip2_gate_accepted']} | q65={r['q65_peak_mm']}mm ({'PASS' if r['q65_pass30'] else 'FAIL'}, vis={r['q65_scored_duration_s']}s) ask={r['q65_policy_ask']} retap_dev={r['q65_retap_dev_px']}px retap={r['q65_recommend_retap']} | all6={r['all6_pass_count']}/6 | hits={r['q65_events_1f']}")
        print("\n=== PART B: General Tap-Sensitivity Retap Policy (Dev vs Disjoint Rep) ===")
        for panel, ps in partB_summary.items():
            print(f"  [{panel}] N={ps['n_total_requests']} always_proceed={100*ps['always_proceed_acc']:.1f}%")
            for sw in ps["threshold_sweep"]:
                print(f"    thr={sw['spread_px_threshold']:4.1f}px: cov={100*sw['coverage']:5.1f}% acc={100*(sw['accepted_subset_acc'] or 0):5.1f}% (gain={sw['gain_over_always_proceed_pp']:+5.2f}pp) | refused={sw['n_refused']} (misses={sw['misses_among_refusals']} [{100*(sw['misses_among_refusals_rate'] or 0):.1f}%], good={sw['good_among_refusals']})")
        print(f"Saved -> {out_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
