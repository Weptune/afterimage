"""Pass 11 (Workstream 2): Unified Decoded-Video Before/After Research Demo
(`outputs_v2/Afterimage-video-rescue-demo.html`).

Rebuilt to share the EXACT SAME evaluator (`export_production/decoded_video_evaluator.mjs`),
strict Verifier v3.2.0 (`safeLearnSecond` + `learnSecondInstrumented`), and metadata-free
card rectification (`deriveCanonicalCardDestination`) as the benchmark!

Fixes every Pass 10 demo defect:
  1. Uses ONE shared evaluator (`evaluateDecodedWorkflow`) — NEVER silently bypasses statistical
     rejection and NEVER displays a 1-film prediction under a `+ Clip 2` label without explicit
     `1-FILM FALLBACK` notice and exact gate/solver reason!
  2. Displays ALL THREE start releases (35%, 65%, 80%) per course — explicitly tagging any
     default-selected start chosen by peak improvement.
  3. Retains BOTH Seed 86006 tap sets (`Demo taps` AND `Benchmark taps`, plus `Exact corners`)
     and runs the general `evaluateTapSensitivity` retap-uncertainty check!
  4. Uses literal frozen legacy angle estimator (`estimateObliqueAnglesLegacyFrozen`) vs new
     observability-gated optical rim radius estimator (`estimateObliqueAnglesFromOpticalRadius`).
  5. Reports honest metric name ("within 30 mm while visible, up to 4 s") + exact scored visible
     duration (s) + full end-to-end timing!
  6. Clearly marked as a standalone research demo (distinct from shipping upload workflow, NOT
     real smartphone footage).
"""
import base64, io, json, math, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_card_preconditions import render_h264_with_visible_card
from pass11_tap_sensitivity import score_trajectory_detailed
from sim_courses import SETUP, course_id, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}

JS_DEMO_UNIFIED = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { initPhysics } from '../../src/physics.js'
import { evaluateDecodedWorkflow, evaluateTapSensitivity } from './export_production/decoded_video_evaluator.mjs'
import {
  buildImuRectifyHomography,
  deriveCanonicalCardDestination,
  estimateObliqueAnglesFromOpticalRadius,
  estimateObliqueAnglesLegacyFrozen,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const W = 640, H_IMG = 400

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const pre1 = await readFilm(`${dir}/${it.mp4_1}`)
  const pre2 = await readFilm(`${dir}/${it.mp4_2}`)
  const legacyEst = estimateObliqueAnglesLegacyFrozen(pre1.points, obs.focal_half, W, H_IMG)

  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: it.shaky, extractOptical: true, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: it.shaky, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })
  const optEst = estimateObliqueAnglesFromOpticalRadius(loc1.points, loc1.optical, obs.focal_half, W, H_IMG)
  const H_opt = optEst.status === 'rectify_supported'
    ? buildImuRectifyHomography(optEst.yawDeg, optEst.pitchDeg, 0, obs.focal_half, W, H_IMG)
    : null

  const bgFile = `bg_dec_${it.seed}.bin`
  writeFileSync(`${dir}/${bgFile}`, Buffer.from(loc1.empty))

  const beforeRaw = evaluateDecodedWorkflow(pre1.points, pre2.points, pre1.empty, pre1.fps, pre2.fps, obs, { H: null })
  const afterOpt = H_opt
    ? evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, { H: H_opt, cardConvention: 'optical_auto' })
    : evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, { H: null, cardConvention: 'optical_abstained_fallback' })

  const tapSetsOut = {}
  for (const [tname, tspec] of Object.entries(obs.tap_sets)) {
    const corners = tspec.corners
    const derived = deriveCanonicalCardDestination(corners, 0.60, 0.40)
    const dst = tspec.use_metadata_free ? derived?.dstCorners : obs.card_dst_legacy
    const H_card = dst ? solveHomography4Pt(corners, dst) : null
    const ev = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
      H: H_card,
      tapCoords: corners,
      cardDst: dst,
      cardConvention: tspec.use_metadata_free ? (derived?.convention ?? 'failed') : 'legacy_see_f_dst',
    })
    const sens = evaluateTapSensitivity(loc1.points, loc1.empty, loc1.fps, obs, corners, {
      cardDstFixed: tspec.use_metadata_free ? null : obs.card_dst_legacy,
      widthM: 0.60,
      heightM: 0.40,
      sigmaPx: 1.5,
      nDraws: 4,
      spreadPxThreshold: 22.0,
    })
    tapSetsOut[tname] = { label: tspec.label, corners, eval: ev, tap_sensitivity: sens }
  }

  out.push({
    seed: it.seed, label: it.label, shaky: it.shaky, bg_file: bgFile,
    true_yaw: obs.true_yaw, true_pitch: obs.true_pitch,
    legacy_est: legacyEst, opt_est: optEst,
    timing_d1_ms: loc1.timing_ms, timing_d2_ms: loc2.timing_ms,
    stab: loc1.stabilization,
    before_raw: beforeRaw,
    after_optical: afterOpt,
    tap_sets: tapSetsOut,
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
"""


def rgba_to_b64_png(rgba_bytes: bytes, W: int = 640, H: int = 400) -> str:
    arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape(H, W, 4)
    img = Image.fromarray(arr[:, :, :3], mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    cases_spec = [
        (86002, "Severe Tilt (±15°/±10°) — Visible 60×40 cm Card Rescue (Metadata-Free)", (15.0, 10.0, 5.0), None),
        (86003, "Severe Tilt (±15°/±10°) — Honest Optical Abstention + Visible Card", (15.0, 10.0, 5.0), None),
        (86006, "Shaky Compressed Tilt (±8°/±5°, 1.6px Shake, 6% Drop, CRF 32) — Tap Sensitivity & Explicit Fallback", (8.0, 5.0, 3.0), PERTURB_STRONG),
    ]
    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_demo_")
    js_path = os.path.join(HERE, "_tmp_p11_demo.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_DEMO_UNIFIED)
        man = []
        meta = {}
        for seed, label, (ym, pm, rm), pert in cases_spec:
            c = course_id(seed); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
            sh1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            t1 = SETUP.run(c, sh1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            signs = np.random.default_rng(seed + 8888).choice([-1.0, 1.0], size=3)
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_camera_for_course(c, yaw, pitch, roll)
            see_f = build_camera_for_course(c, 0.0, 0.0, 0.0)
            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]
            card_world = [(mx - 0.30, mz - 0.20, 0.0), (mx + 0.30, mz - 0.20, 0.0), (mx + 0.30, mz + 0.20, 0.0), (mx - 0.30, mz + 0.20, 0.0)]
            card_dst_legacy = [[round(float(q), 3) for q in see_f(p)[0][:2] / 2.0] for p in card_world]

            r_demo = np.random.default_rng(seed * 37 + 1)
            demo_corners = [[round(float(see(p)[0][0] / 2.0 + r_demo.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + r_demo.normal(0, 1.5)), 3)] for p in card_world]
            exact_corners = [[round(float(see(p)[0][0] / 2.0), 3), round(float(see(p)[0][1] / 2.0), 3)] for p in card_world]

            tap_sets = {
                "demo_metadata_free": {"label": "Demo Taps (metadata-free dst)", "corners": demo_corners, "use_metadata_free": True},
            }
            if seed == 86006:
                r_bm = np.random.default_rng(seed * 37 + len("shaky_compressed_moderate"))
                _ = r_bm.normal(0, 1.5); _ = r_bm.normal(0, 1.5); _ = r_bm.normal(0, 1.0)
                bm_corners = [[round(float(see(p)[0][0] / 2.0 + r_bm.normal(0, 1.5)), 3), round(float(see(p)[0][1] / 2.0 + r_bm.normal(0, 1.5)), 3)] for p in card_world]
                avg_corners = [[round(0.5 * (demo_corners[i][0] + bm_corners[i][0]), 3), round(0.5 * (demo_corners[i][1] + bm_corners[i][1]), 3)] for i in range(4)]
                tap_sets["benchmark_metadata_free"] = {"label": "Benchmark Taps (metadata-free dst)", "corners": bm_corners, "use_metadata_free": True}
                tap_sets["retap_averaged_metadata_free"] = {"label": "2× Retap Averaged (Demo+Bench Avg)", "corners": avg_corners, "use_metadata_free": True}
                tap_sets["exact_metadata_free"] = {"label": "Exact Card Corners (0 px noise)", "corners": exact_corners, "use_metadata_free": True}
                tap_sets["demo_legacy_dst"] = {"label": "Demo Taps (Pass-10 legacy dst)", "corners": demo_corners, "use_metadata_free": False}
                tap_sets["benchmark_legacy_dst"] = {"label": "Benchmark Taps (Pass-10 legacy dst)", "corners": bm_corners, "use_metadata_free": False}

            m1, m2 = f"d_{seed}_1.mp4", f"d_{seed}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, wall_card_world=card_world, perturbation=pert)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, wall_card_world=card_world, perturbation=pert)

            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            plank_ends = [ends(p) for p in P[:-1]]
            r_clk = np.random.default_rng(seed + 999)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_clk.normal(0, 2.0)), 1) for v in dot(mid0, c["floor"])]
            plank_clicks = [[round(float(v + r_clk.normal(0, 2.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                t_grid = np.arange(241) / 60.0
                xz_t = np.column_stack([np.interp(t_grid, tq[:, 0], tq[:, 1]), np.interp(t_grid, tq[:, 0], tq[:, 2])])
                q_obs.append({"qid": qi, "kind": "start", "desc": f"Release at {int(sf*100)}% of Ramp 1", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"uv_true": uv_t, "xz_true": xz_t, "vis_true": vis_t})

            obs_f = f"obs_{seed}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "focal_half": see.camera_meta["focal"] / 2.0, "true_yaw": yaw, "true_pitch": pitch,
                "card_dst_legacy": card_dst_legacy, "tap_sets": tap_sets,
                "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            man.append({"seed": seed, "label": label, "shaky": pert is not None, "mp4_1": m1, "mp4_2": m2, "obs_file": obs_f})
            meta[seed] = {"see": see, "q_obs": q_obs, "q_tgt": q_tgt}

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        rows = json.load(open(os.path.join(tmp_dir, "out.json")))

        def pack_eval(ev, m, tap_sens=None):
            out_q = []
            for qi in range(3):
                q = ev["queries"][qi]
                tgt = m["q_tgt"][qi]
                sc1 = score_trajectory_detailed(q["uv_1f"], tgt["xz_true"], tgt["vis_true"], m["see"])
                sc2 = score_trajectory_detailed(q["uv_2f_stat"], tgt["xz_true"], tgt["vis_true"], m["see"])
                scp = score_trajectory_detailed(q["uv_policy"], tgt["xz_true"], tgt["vis_true"], m["see"])
                tsq = tap_sens["per_query"][qi] if tap_sens else None
                out_q.append({
                    "qid": qi, "desc": m["q_obs"][qi]["desc"],
                    "query_ok": q["query_ok"], "policy_ask": q["policy_ask"],
                    "actual_forecast_branch": q["actual_forecast_branch"],
                    "fallback_reason": q["fallback_reason"],
                    "scored_duration_s": scp["scored_duration_s"],
                    "visible_fraction": scp["visible_fraction"],
                    "uv_1f": [[round(float(a), 1), round(float(b), 1)] for a, b in q["uv_1f"][::2]] if q["uv_1f"] else None,
                    "uv_2f_stat": [[round(float(a), 1), round(float(b), 1)] for a, b in q["uv_2f_stat"][::2]] if q["uv_2f_stat"] else None,
                    "uv_policy": [[round(float(a), 1), round(float(b), 1)] for a, b in q["uv_policy"][::2]] if q["uv_policy"] else None,
                    "pk_1f_mm": sc1["peak_mm"], "pass30_1f": sc1["pass30"],
                    "pk_2f_stat_mm": sc2["peak_mm"], "pass30_2f_stat": sc2["pass30"],
                    "pk_policy_mm": scp["peak_mm"], "pass30_policy": scp["pass30"],
                    "tap_sensitivity": tsq,
                })
            return {
                "fit_ok": ev["fit_ok"], "fit_failure_reason": ev["fit_failure_reason"],
                "card_convention": ev["card_convention"],
                "gate_structural": ev["gate_structural"],
                "gate_statistical": ev["gate_statistical"],
                "timing_ms": ev["timing_ms"],
                "queries": out_q,
            }

        demo_cases = []
        for r in rows:
            seed = r["seed"]; m = meta[seed]
            bg_b64 = rgba_to_b64_png(open(os.path.join(tmp_dir, r["bg_file"]), "rb").read())
            before_p = pack_eval(r["before_raw"], m)
            opt_p = pack_eval(r["after_optical"], m)
            tsets_p = {
                tk: {"label": tv["label"], "corners": tv["corners"], "eval": pack_eval(tv["eval"], m, tv["tap_sensitivity"])}
                for tk, tv in r["tap_sets"].items()
            }
            # Identify peak-gain start explicitly (while still displaying ALL 3 starts!)
            def_ts = tsets_p["demo_metadata_free"]["eval"]
            gains = []
            for qi in range(3):
                pb = before_p["queries"][qi]["pk_policy_mm"]
                pa = def_ts["queries"][qi]["pk_policy_mm"]
                gains.append((pb if pb is not None else 250.0) - (pa if pa is not None else 250.0))
            peak_gain_qi = int(np.argmax(gains))

            demo_cases.append({
                "seed": seed, "label": r["label"], "shaky": r["shaky"],
                "true_angles": [r["true_yaw"], r["true_pitch"]],
                "bg_png": bg_b64,
                "peak_gain_qi": peak_gain_qi,
                "uv_true_all": [
                    [[round(float(a), 1), round(float(b), 1)] for a, b in m["q_tgt"][qi]["uv_true"][::2]]
                    for qi in range(3)
                ],
                "legacy_est": r["legacy_est"], "opt_est": r["opt_est"],
                "timing_d1_ms": r["timing_d1_ms"], "timing_d2_ms": r["timing_d2_ms"],
                "stab": r["stab"],
                "before_raw": before_p,
                "after_optical": opt_p,
                "tap_sets": tsets_p,
            })

        html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Afterimage · Unified Decoded-Video Research Demo (Pass 11)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 20px; }}
  .banner {{ background: #1e293b; border-left: 4px solid #f59e0b; padding: 10px 14px; border-radius: 6px; font-size: 13px; margin-bottom: 14px; line-height: 1.45; }}
  h1 {{ margin: 0 0 8px; font-size: 21px; color: #f8fafc; }}
  .row-ctrl {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; align-items: center; }}
  .lbl {{ font-size: 12px; color: #94a3b8; font-weight: 700; min-width: 72px; }}
  button {{ background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; }}
  button.active {{ background: #2563eb; color: #fff; border-color: #3b82f6; }}
  .grid {{ display: grid; grid-template-columns: 656px 1fr; gap: 16px; align-items: start; }}
  .stage {{ background: #020617; border: 1px solid #334155; border-radius: 8px; padding: 8px; }}
  canvas {{ display: block; width: 640px; height: 400px; border-radius: 4px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; font-size: 12.5px; line-height: 1.45; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 99px; font-size: 11px; font-weight: 700; margin-bottom: 6px; margin-right: 4px; }}
  .pass {{ background: #14532d; color: #86efac; }}
  .fail {{ background: #7f1d1d; color: #fca5a5; }}
  .warn {{ background: #78350f; color: #fde68a; }}
  .info {{ background: #1e3a8a; color: #bfdbfe; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 11.5px; }}
  td, th {{ border-bottom: 1px solid #334155; padding: 4px 6px; text-align: left; vertical-align: top; }}
  .scrub {{ display: flex; align-items: center; gap: 10px; margin-top: 8px; font-size: 12px; }}
  input[type=range] {{ flex: 1; }}
  .retap {{ background: #451a03; border: 1px solid #d97706; color: #fde68a; padding: 8px 10px; border-radius: 6px; margin-top: 8px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Afterimage · Unified Decoded-Video Research Demo (Pass 11 · Shared Strict Evaluator)</h1>
  <div class="banner">
    <strong>Honest Research Scope:</strong> Standalone research demo (distinct from shipping upload workflow). Driven by synthetic H.264 videos with a visible 60×40 cm wall reference rectangle, evaluated through the <strong>exact same</strong> browser-loadable strict evaluator (<code>decoded_video_evaluator.mjs</code> + Verifier v3.2.0) as the benchmark. <strong>Not real smartphone footage.</strong> Metric: <em>within 30 mm while visible, up to 4 s</em> (actual scored visible duration shown per start). Statistical Clip-2 rejections are NEVER bypassed silently.
  </div>
  <div class="row-ctrl"><span class="lbl">Scene:</span><div id="caseTabs" style="display:flex;gap:8px;flex-wrap:wrap;"></div></div>
  <div class="row-ctrl"><span class="lbl">Workflow:</span><div id="modeTabs" style="display:flex;gap:8px;flex-wrap:wrap;">
    <button data-mode="before_raw" class="active">1. Before: Pre-Fix Raw</button>
    <button data-mode="after_optical">2. After: Optical Radius Gate</button>
    <button data-mode="after_4pt_1f">3. After: 4-Pt Card (1 Clip)</button>
    <button data-mode="after_4pt_policy">4. After: 4-Pt Card + Strict Policy</button>
  </div></div>
  <div class="row-ctrl"><span class="lbl">Release:</span><div id="startTabs" style="display:flex;gap:8px;flex-wrap:wrap;"></div></div>
  <div class="row-ctrl" id="tapRow"><span class="lbl">Tap Set:</span><div id="tapTabs" style="display:flex;gap:8px;flex-wrap:wrap;"></div></div>
  <div class="grid">
    <div class="stage">
      <canvas id="cv" width="640" height="400"></canvas>
      <div class="scrub">
        <button id="playBtn">Pause</button>
        <input id="slider" type="range" min="0" max="120" value="120"/>
        <span id="timeLbl">4.00 s</span>
      </div>
      <div id="allStartsSummary" style="margin-top:10px;padding:6px 8px;background:#0f172a;border-radius:6px;font-size:11.5px;"></div>
    </div>
    <div class="card" id="info"></div>
  </div>
</div>
<script>
const CASES = {json.dumps(demo_cases)};
let curCase = 0, curMode = 'before_raw', curStart = 0, curTapKey = 'demo_metadata_free', curStep = 120, playing = true;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const bgImgs = CASES.map(c => {{ const img = new Image(); img.src = c.bg_png; return img; }});

function buildCaseTabs() {{
  const el = document.getElementById('caseTabs'); el.innerHTML = '';
  CASES.forEach((c, idx) => {{
    const b = document.createElement('button');
    b.textContent = `Seed ${{c.seed}} · ${{c.shaky ? 'Shaky+Tilt' : 'Severe Tilt'}}`;
    if (idx === curCase) b.classList.add('active');
    b.onclick = () => {{ curCase = idx; curStart = CASES[idx].peak_gain_qi; curTapKey = Object.keys(CASES[idx].tap_sets)[0]; refreshControls(); render(); }};
    el.appendChild(b);
  }});
}}
function refreshControls() {{
  const c = CASES[curCase];
  document.querySelectorAll('#caseTabs button').forEach((x,i) => x.classList.toggle('active', i===curCase));
  document.querySelectorAll('#modeTabs button').forEach(x => x.classList.toggle('active', x.dataset.mode===curMode));
  const stEl = document.getElementById('startTabs'); stEl.innerHTML = '';
  [0, 1, 2].forEach(qi => {{
    const b = document.createElement('button');
    const lbl = c.before_raw.queries[qi].desc;
    b.textContent = qi === c.peak_gain_qi ? `${{lbl}} (Peak-Gain Highlight)` : lbl;
    if (qi === curStart) b.classList.add('active');
    b.onclick = () => {{ curStart = qi; refreshControls(); render(); }};
    stEl.appendChild(b);
  }});
  const tapEl = document.getElementById('tapTabs'); tapEl.innerHTML = '';
  const tkeys = Object.keys(c.tap_sets);
  document.getElementById('tapRow').style.display = curMode.includes('4pt') ? 'flex' : 'none';
  tkeys.forEach(tk => {{
    const b = document.createElement('button');
    b.textContent = c.tap_sets[tk].label;
    if (tk === curTapKey) b.classList.add('active');
    b.onclick = () => {{ curTapKey = tk; refreshControls(); render(); }};
    tapEl.appendChild(b);
  }});
}}
document.querySelectorAll('#modeTabs button').forEach(b => {{
  b.onclick = () => {{ curMode = b.dataset.mode; refreshControls(); render(); }};
}});
const slider = document.getElementById('slider'), timeLbl = document.getElementById('timeLbl');
slider.oninput = () => {{ curStep = Number(slider.value); playing = false; document.getElementById('playBtn').textContent = 'Play'; render(); }};
document.getElementById('playBtn').onclick = () => {{ playing = !playing; document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play'; }};

function drawPath(pts, col, width, dash, maxK) {{
  if (!pts || !pts.length) return;
  ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  const lim = Math.min(pts.length - 1, maxK);
  for (let i = 0; i <= lim; i++) {{
    const [x, y] = pts[i];
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  if (pts[lim]) {{ ctx.fillStyle = col; ctx.beginPath(); ctx.arc(pts[lim][0], pts[lim][1], 5, 0, Math.PI*2); ctx.fill(); }}
  ctx.restore();
}}

function activeEval(c) {{
  if (curMode === 'before_raw') return {{ ev: c.before_raw, corners: null, use1fOnly: true }};
  if (curMode === 'after_optical') return {{ ev: c.after_optical, corners: null, use1fOnly: false }};
  const ts = c.tap_sets[curTapKey];
  return {{ ev: ts.eval, corners: ts.corners, use1fOnly: curMode === 'after_4pt_1f' }};
}}

function render() {{
  const c = CASES[curCase];
  const {{ ev, corners, use1fOnly }} = activeEval(c);
  const q = ev.queries[curStart];
  const uvShown = use1fOnly ? q.uv_1f : q.uv_policy;
  const pkShown = use1fOnly ? q.pk_1f_mm : q.pk_policy_mm;
  const passShown = use1fOnly ? q.pass30_1f : q.pass30_policy;

  ctx.clearRect(0, 0, 640, 400);
  const img = bgImgs[curCase];
  if (img.complete) ctx.drawImage(img, 0, 0, 640, 400);
  if (corners) {{
    ctx.save(); ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.5; ctx.setLineDash([4,3]);
    ctx.beginPath();
    corners.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.closePath(); ctx.stroke(); ctx.restore();
  }}
  drawPath(c.uv_true_all[curStart], '#22c55e', 3, [], curStep);
  if (uvShown) drawPath(uvShown, passShown ? '#38bdf8' : '#ef4444', 2.5, [6, 4], curStep);
  timeLbl.textContent = (curStep / 30).toFixed(2) + ' s';

  // All-3-starts comparison table below canvas (never hides the other 2 starts!)
  let stRows = `<table><tr><th>Start Release</th><th>Scored Window</th><th>Before Raw</th><th>Active Mode Peak</th><th>Branch Used</th></tr>`;
  [0, 1, 2].forEach(qi => {{
    const qb = c.before_raw.queries[qi], qa = ev.queries[qi];
    const pkA = use1fOnly ? qa.pk_1f_mm : qa.pk_policy_mm;
    const brA = use1fOnly ? (qa.uv_1f ? 'clip1_only' : 'none_fit_failed') : qa.actual_forecast_branch;
    const hl = qi === curStart ? ' style="background:#1e293b;font-weight:700;"' : '';
    stRows += `<tr${{hl}}><td>${{qa.desc}}${{qi===c.peak_gain_qi?' ★':''}}</td><td>${{qa.scored_duration_s}} s</td><td>${{qb.pk_1f_mm !== null ? qb.pk_1f_mm+' mm' : 'FAIL'}}</td><td>${{pkA !== null ? pkA+' mm' : 'FAIL'}}</td><td><code>${{brA}}</code></td></tr>`;
  }});
  stRows += `</table>`;
  document.getElementById('allStartsSummary').innerHTML = stRows;

  // Explicit status badges (NEVER hide 1-film fallback under Clip 2!)
  let badges = '';
  if (curMode === 'after_optical' && c.opt_est.status === 'abstain_unsupported') {{
    badges += `<span class="badge warn">OPTICAL ABSTAINED (${{c.opt_est.reason}})</span>`;
  }}
  if (passShown) badges += `<span class="badge pass">PASS <= 30 mm while visible (${{pkShown}} mm / ${{q.scored_duration_s}} s)</span>`;
  else if (pkShown !== null) badges += `<span class="badge fail">FAIL (${{pkShown}} mm / ${{q.scored_duration_s}} s)</span>`;
  else badges += `<span class="badge fail">FIT FAILED (${{ev.fit_failure_reason || q.fallback_reason}})</span>`;

  if (!use1fOnly && q.actual_forecast_branch === 'clip1_fallback_after_clip2_rejected') {{
    badges += `<span class="badge warn">1-FILM FALLBACK (Clip 2 rejected: ${{q.fallback_reason}})</span>`;
  }} else if (!use1fOnly && q.actual_forecast_branch === 'clip2_strict_accepted') {{
    badges += `<span class="badge info">CLIP 2 STRICTLY ACCEPTED (${{ev.gate_statistical.optimizer_status}})</span>`;
  }} else if (!use1fOnly && q.actual_forecast_branch === 'clip1_not_requested') {{
    badges += `<span class="badge info">1-FILM ONLY (Policy did not request Clip 2)</span>`;
  }}

  const retapBox = (q.tap_sensitivity && q.tap_sensitivity.recommend_retap && curMode.includes('4pt'))
    ? `<div class="retap"><strong>Tap-Sensitivity Warning:</strong> ${{q.tap_sensitivity.retap_message}}</div>`
    : '';
  const totMs = (c.timing_d1_ms.total + c.timing_d2_ms.total + ev.timing_ms.eval_total).toFixed(0);
  document.getElementById('info').innerHTML = `
    <div>${{badges}}</div>
    <div style="margin-top:4px;"><strong>${{c.label}}</strong></div>
    <div style="color:#94a3b8;margin-bottom:6px;">Start: ${{q.desc}} · True camera: yaw=${{c.true_angles[0]}}°, pitch=${{c.true_angles[1]}}°</div>
    <div><span style="color:#22c55e;">&#9644;</span> Ground truth &nbsp; <span style="color:#38bdf8;">&#8212;&#8212;</span> Forecast (blue=pass, red=fail)</div>
    ${{retapBox}}
    <table>
      <tr><th>Field</th><th>Measured Value</th></tr>
      <tr><td>Legacy Angle (Frozen)</td><td>${{c.legacy_est.status}}, est=(${{c.legacy_est.yawDeg}}°, ${{c.legacy_est.pitchDeg}}°), conf=${{c.legacy_est.confidence}}, uniqR=${{c.legacy_est.uniqueRadii}}</td></tr>
      <tr><td>New Optical Gate</td><td>${{c.opt_est.status}} (${{c.opt_est.reason || 'ok'}}), est=(${{c.opt_est.yawDeg ?? 'abstain'}}°, ${{c.opt_est.pitchDeg ?? 'abstain'}}°), uniqR=${{c.opt_est.uniqueRadii}}</td></tr>
      <tr><td>Card Convention</td><td><code>${{ev.card_convention}}</code></td></tr>
      <tr><td>Policy Ask / Branch</td><td>ask=${{q.policy_ask}} · branch=<code>${{use1fOnly ? 'clip1_only' : q.actual_forecast_branch}}</code></td></tr>
      <tr><td>Clip-2 Verifier v3.2.0</td><td>stat=${{ev.gate_statistical.accepted}} (${{ev.gate_statistical.reason || 'accepted'}}), opt=<code>${{ev.gate_statistical.optimizer_status}}</code></td></tr>
      <tr><td>Scored Window</td><td>${{q.scored_duration_s}} s (${{Math.round(q.visible_fraction*100)}}% of 4 s grid)</td></tr>
      <tr><td>1-Film vs Strict 2-Film</td><td>1f=${{q.pk_1f_mm ?? 'N/A'}} mm · 2f_stat=${{q.pk_2f_stat_mm ?? 'rejected/N/A'}} mm · policy=${{q.pk_policy_mm ?? 'N/A'}} mm</td></tr>
      <tr><td>Full E2E Timing</td><td>${{totMs}} ms (dec1=${{c.timing_d1_ms.total}}ms, dec2=${{c.timing_d2_ms.total}}ms, eval=${{ev.timing_ms.eval_total}}ms)</td></tr>
    </table>
  `;
}}

buildCaseTabs();
curStart = CASES[0].peak_gain_qi;
refreshControls();
bgImgs.forEach(img => img.onload = render);
setInterval(() => {{ if (playing) {{ curStep = (curStep + 2) % 121; slider.value = curStep; render(); }} }}, 60);
render();
</script>
</body>
</html>"""
        out_html = os.path.join(OUT_DIR, "Afterimage-video-rescue-demo.html")
        open(out_html, "w", encoding="utf-8").write(html)
        print(f"Wrote unified Pass 11 demo -> {out_html} ({len(demo_cases)} cases)")
        for dc in demo_cases:
            ev = dc["tap_sets"]["demo_metadata_free"]["eval"]
            pks = [q["pk_policy_mm"] for q in ev["queries"]]
            brs = [q["actual_forecast_branch"] for q in ev["queries"]]
            print(f"  Seed {dc['seed']}: legacy={dc['legacy_est']['status']}({dc['legacy_est']['yawDeg']}deg) opt={dc['opt_est']['status']} | card_policy_pks={pks} | branches={brs}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
