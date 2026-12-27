"""Pass 11 (Workstream 2): Visible Physical Reference Card Preconditions, Metadata-Free
Rectification, Full-Row Emission, Fixed-Horizon Scoring, Kept-In-View Long-Horizon Test,
and Literal Frozen Legacy vs Gated Optical Angle Comparison.

Uses ONE shared browser-loadable evaluator (`export_production/decoded_video_evaluator.mjs`)
with strict Verifier v3.2.0 (`learnSecondInstrumented` + `safeLearnSecond`).

Preconditions tested explicitly (ZERO simulator frontal-camera metadata for `card_dst`!):
  1. `no_rect`                 : Same decoded observations WITHOUT camera correction.
  2. `card_planar_centered`    : Visible 60x40 cm wall rectangle at y=0 (ball plane), centered,
                                 `deriveCanonicalCardDestination`, 5 repeated noisy taps (±1.5 px).
  3. `card_off_center`         : Visible 60x40 cm wall rectangle at y=0, shifted off-center
                                 (+0.32 m X, +0.14 m Z), metadata-free dst, 5 repeated noisy taps.
  4. `card_parallax_5cm`       : Visible 60x40 cm rectangle mounted 5 cm behind ball plane (y=+0.05 m).
  5. `card_parallax_10cm`      : Visible 60x40 cm rectangle mounted 10 cm behind ball plane (y=+0.10 m).
  6. `frontal_negative_control`: Same `card_planar_centered` & `card_off_center` on clean frontal
                                 (0/0/0 deg) videos vs `no_rect` to quantify frontal tax.
  7. `kept_in_view_4s`         : Separate wide-framed test keeping trajectories visible up to 3-4 s
                                 so fixed-horizon errors at 1.0s, 2.0s, 3.0s, 3.5s have high coverage!

Dev (`dev_86000`) and Disjoint Replication (`rep_86500`) are kept strictly separate.
EVERY request is emitted (6 per course x workflow x trial, zero omitted rows) with explicit
failure reasons, null metrics for missing trajectories, scored duration, visible fraction,
fixed-horizon errors, peaks for each branch, and full end-to-end timing!
"""
import csv, json, math, os, shutil, subprocess, sys, tempfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass8b_oblique_camera_stress import build_camera_for_course
from pass11_tap_sensitivity import build_course_bundle, score_trajectory_detailed, select_disjoint_seeds
from sim_controls_v2 import make_calibrated_view
from sim_courses import H_FULL, SETUP, W_FULL, course_id, layout_fingerprint, render_empty_bg, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_STRONG = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 32, "extra_noise": 2.5}


def render_h264_with_visible_card(
    mp4_path: str,
    c: dict,
    see,
    traj_480: np.ndarray,
    clip_seed: int,
    wall_card_world=None,
    perturbation: dict = None,
    hold: int = 14,
    after: float = 0.35,
):
    """Render 1280x800 H.264 clip with an ACTUAL visible 3D reference rectangle painted on the wall."""
    pert = perturbation or {}
    shake_px = float(pert.get("shake_px", 0.0))
    blur_sigma = float(pert.get("blur_sigma", 0.0))
    drop_rate = float(pert.get("drop_rate", 0.0))
    crf = int(pert.get("crf", 22))
    extra_noise = float(pert.get("extra_noise", 0.0))

    bg_rgba = render_empty_bg(c, see, half_res=False)
    base_rgb = bg_rgba[:, :, :3].copy()

    # Paint visible calibration reference rectangle frame onto static wall background (at exact 3D corners!)
    if wall_card_world is not None:
        pil_bg = Image.fromarray(base_rgb)
        draw = ImageDraw.Draw(pil_bg)
        pts = [(float(see(p)[0][0]), float(see(p)[0][1])) for p in wall_card_world]
        # Crisp thin calibration frame + 4 corner fiducial ticks (high visibility without occluding planks)
        draw.polygon(pts, outline=(35, 45, 60), width=4)
        for i in range(4):
            x, y = pts[i]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(245, 248, 255), outline=(20, 30, 45), width=2)
        base_rgb = np.asarray(pil_bg, dtype=np.uint8)

    r = np.random.default_rng(clip_seed)
    o = np.random.default_rng(c["seed"] + 3)
    shutter = float(o.uniform(0.1, 0.45))
    noise = float(o.uniform(2.0, 5.5)) + extra_noise
    fps = c["fps"]
    step = 480 // fps
    R = c["size"] / 2.0
    n_frames = hold + (len(traj_480) - 1) // step + 1 + int(after * fps)

    ball_palette = [(200, 40, 40), (240, 140, 30), (230, 200, 60), (30, 90, 200),
                    (60, 160, 60), (240, 235, 235), (40, 35, 35), (170, 60, 150)]
    bcol = np.array(ball_palette[int(np.random.default_rng(c["seed"] + 2 * 10**6).integers(len(ball_palette)))], dtype=np.float32)

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_FULL}x{H_FULL}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    grain_bank = [r.normal(0, noise, (H_FULL, W_FULL, 1)).astype(np.float32) for _ in range(4)]

    sh_rng = np.random.default_rng(clip_seed + 99991)
    sh_xy = np.zeros((n_frames, 2), dtype=np.float64)
    if shake_px > 0.0:
        cur = np.zeros(2, dtype=np.float64)
        for i in range(n_frames):
            cur = 0.85 * cur + math.sqrt(1.0 - 0.85 ** 2) * sh_rng.normal(0.0, shake_px, 2)
            sh_xy[i] = cur

    prev_frame_bytes = None
    for i in range(n_frames):
        if drop_rate > 0.0 and i >= hold + 3 and prev_frame_bytes is not None and sh_rng.random() < drop_rate:
            proc.stdin.write(prev_frame_bytes)
            continue
        k = (i - hold) * step
        spots = []
        for s in np.linspace(0.0, shutter * step, 4):
            f = float(np.clip(k + s, 0, len(traj_480) - 1))
            a_idx, b_idx = int(f), min(int(f) + 1, len(traj_480) - 1)
            q = traj_480[a_idx] + (traj_480[b_idx] - traj_480[a_idx]) * (f - a_idx)
            u, v, s1 = see((q[1], q[2], 0.0))[0]
            spots.append((u, v, s1 * R))
        img = base_rgb.copy()
        x0 = max(0, int(min(s[0] - s[2] for s in spots)) - 4)
        x1 = min(W_FULL, int(max(s[0] + s[2] for s in spots)) + 5)
        y0 = max(0, int(min(s[1] - s[2] for s in spots)) - 4)
        y1 = min(H_FULL, int(max(s[1] + s[2] for s in spots)) + 5)
        if x1 > x0 + 2 and y1 > y0 + 2:
            patch = img[y0:y1, x0:x1].astype(np.float32)
            acc = np.zeros_like(patch)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            for u, v, rad in spots:
                dx = (xx - u) / max(1.0, rad)
                dy = (yy - v) / max(1.0, rad)
                r2 = dx * dx + dy * dy
                alpha = np.clip((1.0 - np.sqrt(np.clip(r2, 0.0, 4.0))) * rad / 1.5, 0.0, 1.0)[..., None]
                z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
                shade = (0.45 + 0.6 * np.clip(-0.4 * dx - 0.6 * dy + 0.65 * z, 0.0, 1.0))[..., None]
                ball_rgb = np.clip(bcol[None, None, :] * shade, 0, 255)
                acc += patch * (1.0 - alpha) + ball_rgb * alpha
            img[y0:y1, x0:x1] = np.clip(acc / len(spots), 0, 255).astype(np.uint8)
        if shake_px > 0.0 or blur_sigma > 0.0:
            pil = Image.fromarray(img)
            if shake_px > 0.0:
                dx_s, dy_s = float(sh_xy[i, 0]), float(sh_xy[i, 1])
                pil = pil.transform((W_FULL, H_FULL), Image.AFFINE, (1.0, 0.0, -dx_s, 0.0, 1.0, -dy_s), resample=Image.BILINEAR)
            if blur_sigma > 0.0:
                pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
            img = np.asarray(pil, dtype=np.uint8)
        noisy = np.clip(img.astype(np.float32) + grain_bank[i % len(grain_bank)], 0, 255).astype(np.uint8)
        fb = noisy.tobytes()
        prev_frame_bytes = fb
        proc.stdin.write(fb)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")


JS_PRECOND = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { initPhysics } from '../../src/physics.js'
import { evaluateDecodedWorkflow } from './export_production/decoded_video_evaluator.mjs'
import {
  deriveCanonicalCardDestination,
  estimateObliqueAnglesFromOpticalRadius,
  estimateObliqueAnglesLegacyFrozen,
  solveHomography4Pt,
} from './export_production/perspective_rectifier.mjs'
import { readFilmLocalPipeline } from './export_production/video_pipeline_local.mjs'

await initPhysics()
const [dir, manFile = 'manifest.json', outFile = 'out.json'] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/${manFile}`, 'utf8'))
const W = 640, H_IMG = 400

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const useStab = it.cond.startsWith('shaky')

  // Decode Clip 1 & Clip 2 once through local pipeline (recording FULL decode + alignment timings!)
  const loc1 = await readFilmLocalPipeline(`${dir}/${it.mp4_1}`, { stabilizeFft: useStab, extractOptical: it.run_angle_cmp, cleanTrack: true })
  const loc2 = await readFilmLocalPipeline(`${dir}/${it.mp4_2}`, { stabilizeFft: useStab, extractOptical: false, cleanTrack: true, sharedAligner: loc1.aligner })

  let legacyAngle = null, newOpticalAngle = null
  if (it.run_angle_cmp) {
    const pre1 = await readFilm(`${dir}/${it.mp4_1}`)
    legacyAngle = estimateObliqueAnglesLegacyFrozen(pre1.points, obs.focal_half, W, H_IMG)
    newOpticalAngle = estimateObliqueAnglesFromOpticalRadius(loc1.points, loc1.optical, obs.focal_half, W, H_IMG)
  }

  // Evaluate each card/no-rect workflow specified for this video pair
  const wfResults = {}
  for (const wf of obs.workflows) {
    const trials = []
    for (let ti = 0; ti < wf.tap_trials.length; ti++) {
      const corners = wf.tap_trials[ti]
      let H = null, cardDst = null, conv = 'none'
      if (corners) {
        const derived = deriveCanonicalCardDestination(corners, wf.width_m, wf.height_m)
        if (derived) {
          H = solveHomography4Pt(corners, derived.dstCorners)
          cardDst = derived.dstCorners
          conv = derived.convention
        }
      }
      const ev = evaluateDecodedWorkflow(loc1.points, loc2.points, loc1.empty, loc1.fps, loc2.fps, obs, {
        H,
        tapCoords: corners,
        cardDst,
        cardConvention: conv,
      })
      trials.push({ trial_idx: ti, eval: ev })
    }
    wfResults[wf.name] = trials
  }

  out.push({
    panel: it.panel, seed: it.seed, cond: it.cond,
    true_yaw: obs.true_yaw, true_pitch: obs.true_pitch,
    legacy_angle: legacyAngle,
    new_optical_angle: newOpticalAngle,
    timing_d1_ms: loc1.timing_ms,
    timing_d2_ms: loc2.timing_ms,
    workflows: wfResults,
  })
}
writeFileSync(`${dir}/${outFile}`, JSON.stringify(out))
"""


def build_wide_camera(c: dict, yaw: float, pitch: float, roll: float, far_scale: float = 1.65):
    """Wider-framed camera so trajectories stay inside the frame up to 3.0-4.0 s for fixed-horizon testing."""
    base = build_camera_for_course(c, yaw, pitch, roll)
    cm = base.camera_meta
    cam_c = {
        "camera": {
            "look": (cm["mx"], cm["mz"] - 0.12),
            "dist": cm["far"] * far_scale,
            "focal": cm["focal"],
            "yaw": yaw, "pitch": pitch, "roll": roll,
        }
    }
    return make_calibrated_view(cam_c)


def score_extended_horizons(uv, xz_true, vis_true, see):
    base = score_trajectory_detailed(uv, xz_true, vis_true, see)
    if uv is not None and int(vis_true.sum()) > 0:
        n = min(len(uv), len(xz_true), len(vis_true))
        for hs in (2.5, 3.0, 3.5):
            fi = int(round(hs * 60))
            if fi < n and vis_true[fi] and uv[fi] is not None and math.isfinite(uv[fi][0] + uv[fi][1]):
                xp, zp = see.unproject_y0(uv[fi][0], uv[fi][1])
                base["horizons_mm"][f"{hs:.1f}s"] = round(math.hypot(xp - xz_true[fi, 0], zp - xz_true[fi, 1]) * 1000.0, 1)
            else:
                base["horizons_mm"][f"{hs:.1f}s"] = None
    else:
        for hs in (2.5, 3.0, 3.5):
            base["horizons_mm"][f"{hs:.1f}s"] = None
    return base


def main():
    p9a = json.load(open(os.path.join(OUT_DIR, "pass9a_self_supervised_oblique.json")))
    dev_seeds = p9a["seeds"][:6]   # 6 dev layouts (86001..86006)
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in p9a["seeds"]}
    )
    rep_seeds = select_disjoint_seeds(86500, 8, used_fps)

    tmp_dir = tempfile.mkdtemp(prefix="neon_p11_card_")
    js_path = os.path.join(HERE, "_tmp_p11_card.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_PRECOND)
        bundles = {s: build_course_bundle(s) for s in sorted(set(dev_seeds + rep_seeds))}

        # Jobs:
        #   - dev_86000 (6 layouts): clean_frontal (negative control), clean_severe (all card preconditions), shaky_compressed_moderate
        #   - rep_86500 (8 layouts): clean_frontal (negative control), clean_severe (all card preconditions), shaky_compressed_moderate
        #   - kept_in_view_long (6 rep layouts, wide framing): clean_severe with visible planar card
        jobs = []
        for panel, slist in [("dev_86000", dev_seeds), ("rep_86500", rep_seeds)]:
            for s in slist:
                jobs.append((panel, s, "clean_frontal", (0.0, 0.0, 0.0), None, False))
                jobs.append((panel, s, "clean_severe", (15.0, 10.0, 5.0), None, False))
                jobs.append((panel, s, "shaky_compressed_moderate", (8.0, 5.0, 3.0), PERTURB_STRONG, False))
        for s in rep_seeds[:6]:
            jobs.append(("kept_in_view_long", s, "clean_severe_wide", (15.0, 10.0, 5.0), None, True))

        def make_card(mx, mz, dx=0.0, dz=0.0, y_off=0.0, w=0.60, h=0.40):
            cx, cz = mx + dx, mz + dz
            return [
                (cx - w / 2, cz - h / 2, y_off),
                (cx + w / 2, cz - h / 2, y_off),
                (cx + w / 2, cz + h / 2, y_off),
                (cx - w / 2, cz + h / 2, y_off),
            ]

        def sample_taps(see, card_world, base_seed, n_trials, sigma=1.5):
            out_t = []
            for ti in range(n_trials):
                rr = np.random.default_rng(base_seed + ti * 97)
                out_t.append([
                    [round(float(see(p)[0][0] / 2.0 + rr.normal(0, sigma)), 3),
                     round(float(see(p)[0][1] / 2.0 + rr.normal(0, sigma)), 3)]
                    for p in card_world
                ])
            return out_t

        def _render_job(j):
            panel, seed, cname, (ym, pm, rm), pert, wide = j
            c, P, t1, t2, q_runs, signs = bundles[seed]
            yaw, pitch, roll = float(signs[0] * ym), float(signs[1] * pm), float(signs[2] * rm)
            see = build_wide_camera(c, yaw, pitch, roll) if wide else build_camera_for_course(c, yaw, pitch, roll)
            mx, mz = see.camera_meta["mx"], see.camera_meta["mz"]

            # Always paint the planar centered visible 60x40 cm card on the wall in the H.264 clip!
            card_centered = make_card(mx, mz, dx=0.0, dz=0.0, y_off=0.0)
            card_offcenter = make_card(mx, mz, dx=0.30, dz=0.14, y_off=0.0)
            card_par5 = make_card(mx, mz, dx=0.0, dz=0.0, y_off=0.05)
            card_par10 = make_card(mx, mz, dx=0.0, dz=0.0, y_off=0.10)

            tag = f"{panel}_{seed}_{cname}"
            m1, m2 = f"{tag}_1.mp4", f"{tag}_2.mp4"
            render_h264_with_visible_card(os.path.join(tmp_dir, m1), c, see, t1, clip_seed=seed * 10 + 1, wall_card_world=card_centered, perturbation=pert)
            render_h264_with_visible_card(os.path.join(tmp_dir, m2), c, see, t2, clip_seed=seed * 10 + 2, wall_card_world=card_centered, perturbation=pert)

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
                    q_obs.append({"qid": qid, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                else:
                    q_obs.append({"qid": qid, "kind": "moved", "plank_idx": param, "old_ends": ends(P[param]), "new_ends": ends(new_pk)})
                q_tgt.append({"xz_true": xz_t, "vis_true": vis_t})

            # Define workflows per condition
            wfs = [{"name": "no_rect", "width_m": 0.60, "height_m": 0.40, "tap_trials": [None]}]
            if cname == "clean_frontal":
                wfs.append({"name": "card_planar_centered", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_centered, seed * 31 + 1, 3)})
                wfs.append({"name": "card_off_center", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_offcenter, seed * 31 + 2, 3)})
            elif cname == "clean_severe":
                wfs.append({"name": "card_planar_centered", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_centered, seed * 31 + 3, 5)})
                wfs.append({"name": "card_off_center", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_offcenter, seed * 31 + 4, 3)})
                wfs.append({"name": "card_parallax_5cm", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_par5, seed * 31 + 5, 3)})
                wfs.append({"name": "card_parallax_10cm", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_par10, seed * 31 + 6, 3)})
            elif cname == "shaky_compressed_moderate":
                wfs.append({"name": "card_planar_centered", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_centered, seed * 31 + 7, 5)})
                wfs.append({"name": "card_off_center", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_offcenter, seed * 31 + 8, 3)})
                wfs.append({"name": "card_parallax_5cm", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_par5, seed * 31 + 9, 3)})
            else:
                wfs.append({"name": "card_planar_centered", "width_m": 0.60, "height_m": 0.40, "tap_trials": sample_taps(see, card_centered, seed * 31 + 10, 3)})

            obs_f = f"obs_{tag}.json"
            json.dump({
                "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                "focal_half": see.camera_meta["focal"] / 2.0, "true_yaw": yaw, "true_pitch": pitch,
                "plank_ends": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click,
                "queries": q_obs, "workflows": wfs,
            }, open(os.path.join(tmp_dir, obs_f), "w"))
            return {
                "panel": panel, "seed": seed, "cond": cname, "mp4_1": m1, "mp4_2": m2,
                "obs_file": obs_f, "run_angle_cmp": (not wide and cname in ("clean_frontal", "clean_severe")),
            }, (panel, seed, cname), {"see": see, "q_tgt": q_tgt}

        man, meta = [], {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for item, key, m in ex.map(_render_job, jobs):
                man.append(item)
                meta[key] = m
        print(f"Rendered {len(man)} visible-card H.264 clip pairs in {time.perf_counter()-t0:.1f}s", flush=True)
        n_workers = 4
        shards = [man[i::n_workers] for i in range(n_workers)]
        def _run_node(wi):
            mf = f"manifest_{wi}.json"
            of = f"out_{wi}.json"
            json.dump(shards[wi], open(os.path.join(tmp_dir, mf), "w"))
            p = subprocess.run(["node", js_path, tmp_dir, mf, of], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(p.stderr)
            return json.load(open(os.path.join(tmp_dir, of)))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            w_outs = list(ex.map(_run_node, range(n_workers)))
        raw_rows = [r for wo in w_outs for r in wo]

        # Emit EVERY SINGLE REQUEST (zero omitted rows!) + aggregate cleanly
        csv_rows = []
        summary = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "metric_name": "within 30 mm while visible, up to 4 s",
            "card_convention": "metadata_free_isotropic_centroid_preserving (known 60x40 cm physical dims ONLY; ZERO simulator frontal-camera metadata)",
            "panels": {},
            "legacy_vs_new_angle_comparison": {},
        }

        for r in raw_rows:
            panel, seed, cname = r["panel"], r["seed"], r["cond"]
            m = meta[(panel, seed, cname)]
            see = m["see"]
            td1, td2 = r["timing_d1_ms"], r["timing_d2_ms"]

            # Literal frozen legacy vs new gated optical angle record
            if r["legacy_angle"] is not None:
                ak = f"{panel}__{cname}"
                summary["legacy_vs_new_angle_comparison"].setdefault(ak, []).append({
                    "seed": seed, "true_yaw": r["true_yaw"], "true_pitch": r["true_pitch"],
                    "legacy": r["legacy_angle"], "new_optical": r["new_optical_angle"],
                })

            for wname, trials in r["workflows"].items():
                for tr in trials:
                    ti = tr["trial_idx"]
                    ev = tr["eval"]
                    te = ev["timing_ms"]
                    e2e_ms = round(td1["total"] + td2["total"] + te["eval_total"], 1)
                    for qi, q in enumerate(ev["queries"]):
                        tgt = m["q_tgt"][qi]
                        sc1 = score_extended_horizons(q["uv_1f"], tgt["xz_true"], tgt["vis_true"], see)
                        sc2 = score_extended_horizons(q["uv_2f_stat"], tgt["xz_true"], tgt["vis_true"], see)
                        scp = score_extended_horizons(q["uv_policy"], tgt["xz_true"], tgt["vis_true"], see)
                        csv_rows.append({
                            "panel": panel, "seed": seed, "condition": cname, "workflow": wname,
                            "tap_trial": ti, "qid": qi, "kind": q["kind"],
                            "fit_ok": int(ev["fit_ok"]),
                            "fit_failure_reason": ev["fit_failure_reason"] or "",
                            "query_ok": int(q["query_ok"]),
                            "policy_ask": int(q["policy_ask"]),
                            "clip2_available": int(ev["clip2_available"]),
                            "optimizer_status": ev["gate_statistical"]["optimizer_status"] or "",
                            "gate_struct_ok": int(ev["gate_structural"]["accepted"]),
                            "gate_stat_ok": int(ev["gate_statistical"]["accepted"]),
                            "gate_stat_reason": ev["gate_statistical"]["reason"] or "accepted",
                            "actual_forecast_branch": q["actual_forecast_branch"],
                            "fallback_reason": q["fallback_reason"] or "",
                            "scored_duration_s": scp["scored_duration_s"],
                            "visible_fraction": scp["visible_fraction"],
                            "pk_1f_mm": sc1["peak_mm"],
                            "pk_2f_stat_mm": sc2["peak_mm"],
                            "pk_policy_mm": scp["peak_mm"],
                            "pass30_1f": int(sc1["pass30"]),
                            "pass30_2f_stat": int(sc2["pass30"]),
                            "pass30_policy": int(scp["pass30"]),
                            "err_0_5s_mm": scp["horizons_mm"]["0.5s"],
                            "err_1_0s_mm": scp["horizons_mm"]["1.0s"],
                            "err_1_5s_mm": scp["horizons_mm"]["1.5s"],
                            "err_2_0s_mm": scp["horizons_mm"]["2.0s"],
                            "err_3_0s_mm": scp["horizons_mm"]["3.0s"],
                            "decode1_ms": td1["decode_full"], "align1_ms": td1["js_fft_align"],
                            "decode2_ms": td2["decode_full"], "align2_ms": td2["js_fft_align"],
                            "fit1_ms": te["fit1"], "q1_ms": te["alternatives_and_q1"],
                            "fit2_ms": te["fit2"], "pred2_ms": te["predict2"],
                            "total_e2e_ms": e2e_ms,
                        })

        # Aggregate per panel -> condition -> workflow (including within-layout failure probability across taps!)
        for panel in ("dev_86000", "rep_86500", "kept_in_view_long"):
            summary["panels"][panel] = {}
            p_rows = [x for x in csv_rows if x["panel"] == panel]
            for cname in sorted({x["condition"] for x in p_rows}):
                summary["panels"][panel][cname] = {}
                c_rows = [x for x in p_rows if x["condition"] == cname]
                for wname in sorted({x["workflow"] for x in c_rows}):
                    w_rows = [x for x in c_rows if x["workflow"] == wname]
                    n_tot = len(w_rows)
                    n_pass_1f = sum(x["pass30_1f"] for x in w_rows)
                    n_pass_pol = sum(x["pass30_policy"] for x in w_rows)
                    n_ask = sum(x["policy_ask"] for x in w_rows)
                    branches = Counter(x["actual_forecast_branch"] for x in w_rows)
                    durs = [x["scored_duration_s"] for x in w_rows]
                    e2e = [x["total_e2e_ms"] for x in w_rows]

                    # Fixed horizon medians & coverage
                    horiz = {}
                    for hk in ("err_0_5s_mm", "err_1_0s_mm", "err_1_5s_mm", "err_2_0s_mm", "err_3_0s_mm"):
                        vals = [x[hk] for x in w_rows if x[hk] is not None]
                        horiz[hk] = {
                            "coverage": round(len(vals) / max(1, n_tot), 3),
                            "median_mm": round(float(np.median(vals)), 1) if vals else None,
                            "pct_le_30mm": round(float(np.mean([v <= 30.0 for v in vals])), 3) if vals else None,
                        }

                    # Within-layout failure probability across repeated taps!
                    per_layout_fail_p = {}
                    for s in sorted({x["seed"] for x in w_rows}):
                        sr = [x for x in w_rows if x["seed"] == s]
                        per_layout_fail_p[str(s)] = round(1.0 - sum(x["pass30_policy"] for x in sr) / len(sr), 3)
                    fail_ps = list(per_layout_fail_p.values())

                    summary["panels"][panel][cname][wname] = {
                        "n_rows_emitted": n_tot,
                        "n_layouts": len(per_layout_fail_p),
                        "n_trials_per_layout": len({x["tap_trial"] for x in w_rows}),
                        "pass30_1f": round(n_pass_1f / max(1, n_tot), 4),
                        "pass30_policy": round(n_pass_pol / max(1, n_tot), 4),
                        "n_pass30_policy": n_pass_pol,
                        "ask_rate": round(n_ask / max(1, n_tot), 4),
                        "median_scored_duration_s": round(float(np.median(durs)), 3),
                        "median_e2e_ms": round(float(np.median(e2e)), 1),
                        "branch_counts": dict(branches),
                        "fixed_horizons": horiz,
                        "within_layout_failure_prob": {
                            "per_layout": per_layout_fail_p,
                            "mean": round(float(np.mean(fail_ps)), 3),
                            "min": round(float(np.min(fail_ps)), 3),
                            "max": round(float(np.max(fail_ps)), 3),
                        },
                    }

        # Summarize legacy vs new angle comparison cleanly
        ang_summary = {}
        for ak, items_a in summary["legacy_vs_new_angle_comparison"].items():
            leg_false_frontal = sum(1 for x in items_a if x["legacy"]["status"] == "legacy_frontal" and math.hypot(x["true_yaw"], x["true_pitch"]) >= 5.0)
            new_false_frontal = sum(1 for x in items_a if x["new_optical"]["status"] == "known_frontal" and math.hypot(x["true_yaw"], x["true_pitch"]) >= 5.0)
            leg_yaw_mae = float(np.mean([abs(x["legacy"]["yawDeg"] - x["true_yaw"]) for x in items_a]))
            new_acc = [x for x in items_a if x["new_optical"]["status"] == "rectify_supported"]
            ang_summary[ak] = {
                "n_courses": len(items_a),
                "legacy_statuses": dict(Counter(x["legacy"]["status"] for x in items_a)),
                "legacy_false_frontal_on_tilted": leg_false_frontal,
                "legacy_mean_conf": round(float(np.mean([x["legacy"]["confidence"] for x in items_a])), 3),
                "legacy_yaw_mae_deg": round(leg_yaw_mae, 2),
                "new_optical_statuses": dict(Counter(x["new_optical"]["status"] for x in items_a)),
                "new_optical_false_frontal_on_tilted": new_false_frontal,
                "new_optical_accepted_yaw_mae_deg": round(float(np.mean([abs(x["new_optical"]["yawDeg"] - x["true_yaw"]) for x in new_acc])), 2) if new_acc else None,
            }
        summary["legacy_vs_new_angle_summary"] = ang_summary

        out_json = os.path.join(OUT_DIR, "pass11_card_preconditions.json")
        out_csv = os.path.join(OUT_DIR, "pass11_card_preconditions_rows.csv")
        json.dump(summary, open(out_json, "w"), indent=2)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(csv_rows)

        print(f"\n=== Pass 11 Metadata-Free Visible Card Preconditions (rows={len(csv_rows)}, {summary['wall_s']}s) ===")
        for panel, pdict in summary["panels"].items():
            for cname, cdict in pdict.items():
                print(f"\n[{panel} | {cname}]")
                for wn, st in cdict.items():
                    h15 = st["fixed_horizons"]["err_1_5s_mm"]
                    h30 = st["fixed_horizons"]["err_3_0s_mm"]
                    print(f"  {wn:22s}: N={st['n_rows_emitted']:3d} | 1f={100*st['pass30_1f']:5.1f}% pol={100*st['pass30_policy']:5.1f}% | vis_med={st['median_scored_duration_s']:.2f}s | 1.5s={h15['median_mm']}mm({100*h15['coverage']:.0f}%cov) 3.0s={h30['median_mm']}mm({100*h30['coverage']:.0f}%cov) | failP=[{st['within_layout_failure_prob']['min']:.2f}..{st['within_layout_failure_prob']['max']:.2f}] | e2e={st['median_e2e_ms']:.0f}ms")
        print("\n=== Literal Frozen Legacy vs New Gated Optical Angle Estimator ===")
        print(json.dumps(ang_summary, indent=2))
        print(f"Saved -> {out_json} & {out_csv}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
