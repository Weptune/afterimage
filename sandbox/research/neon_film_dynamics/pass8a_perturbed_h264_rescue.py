"""Pass 8A: Real Handheld H.264 Stabilization & Track-Cleaning Rescue Benchmark.

Pass 7C-2 uncovered a severe real-world video bottleneck: genuine handheld micro-shake
(`shake_px=1.6`, mean RMS `2.19 px`) + optical blur (`0.8`) + `6%` dropped/frozen frames +
CRF 30 caused shipping `readFilm()`/`learnFilm()` to fail on 50% (6/12) of disjoint H.264
courses (`59.7% -> 19.4%` overall accuracy).

Here we cleanly ablate 4 zero-ground-truth pipelines across TWO disjoint H.264 test sets:
  - Set 1 (Paired Clean vs Perturbed, exact 12 courses `85000..85018` from Pass 7C):
    verifies ZERO regression on Clean H.264 while measuring rescue on Perturbed H.264!
  - Set 2 (Held-out Fresh Perturbed H.264, 12 brand-new layout-disjoint courses `85100+`):
    confirms out-of-sample generalization of the stabilization & track-cleaning rescue!

4 Ablated Pipelines (all zero ground truth, zero changes to shipping `sandbox/src/`):
  1. `raw_shipping`         : readFilm() -> learnFilm()
  2. `track_clean_only`     : readFilm() -> cleanTrackedPoints() [<1 ms, browser ESM] -> learnFilm()
  3. `video_stab_2d_only`   : 2D FFT subpixel frame alignment -> readFilm() -> learnFilm()
  4. `full_stab_plus_clean` : 2D FFT frame alignment -> readFilm() -> cleanTrackedPoints() -> learnFilm()
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass2_acquisition import course_bootstrap_ci
from sim_controls_v2 import render_h264_clip_controlled
from sim_courses import H_FULL, SETUP, W_FULL, course_id, layout_fingerprint, make_view, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
PERTURB_SPEC = {"shake_px": 1.6, "blur_sigma": 0.8, "drop_rate": 0.06, "crf": 30, "extra_noise": 2.5}


def stabilize_mp4_2d(in_mp4: str, out_mp4: str, fps: int = 60, max_shift_full: float = 16.0) -> dict:
    """Zero-ground-truth 2D translational video stabilizer using windowed 2D FFT phase correlation
    with subpixel parabolic peak refinement against Frame 0 (plus duplicate-frame audit).
    """
    # Decode raw RGB24 frames via ffmpeg
    p_dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", in_mp4, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    )
    frame_bytes = W_FULL * H_FULL * 3
    n_frames = len(p_dec.stdout) // frame_bytes
    frames = np.frombuffer(p_dec.stdout[:n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, H_FULL, W_FULL, 3)

    # Downsample 2x (640x400) grayscale + Hanning window for crisp, fast phase correlation
    gray = (0.299 * frames[:, ::2, ::2, 0] + 0.587 * frames[:, ::2, ::2, 1] + 0.114 * frames[:, ::2, ::2, 2]).astype(np.float32)
    h2, w2 = gray.shape[1], gray.shape[2]
    win = np.outer(np.hanning(h2), np.hanning(w2)).astype(np.float32)

    # Use median of first 5 frames as clean static reference (reduces single-frame grain noise)
    ref_img = np.median(gray[:min(5, n_frames)], axis=0).astype(np.float32)
    ref_img = (ref_img - ref_img.mean()) * win
    F_ref = np.fft.rfft2(ref_img)

    shifts = np.zeros((n_frames, 2), dtype=np.float64)
    max_s2 = int(math.ceil(max_shift_full / 2.0))
    for i in range(n_frames):
        cur = (gray[i] - gray[i].mean()) * win
        F_cur = np.fft.rfft2(cur)
        R = F_cur * np.conj(F_ref)
        R /= (np.abs(R) + 1e-6)
        corr = np.fft.irfft2(R, s=(h2, w2))
        corr_s = np.fft.fftshift(corr)
        cy, cx = h2 // 2, w2 // 2
        patch = corr_s[cy - max_s2:cy + max_s2 + 1, cx - max_s2:cx + max_s2 + 1]
        py, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
        dy_i = py - max_s2
        dx_i = px - max_s2
        # Subpixel parabolic refinement around peak
        def sub(v_m, v_0, v_p):
            den = v_m - 2.0 * v_0 + v_p
            return float(np.clip(0.5 * (v_m - v_p) / den, -0.5, 0.5)) if abs(den) > 1e-9 else 0.0
        sy = sub(patch[py - 1, px], patch[py, px], patch[py + 1, px]) if 0 < py < patch.shape[0] - 1 else 0.0
        sx = sub(patch[py, px - 1], patch[py, px], patch[py, px + 1]) if 0 < px < patch.shape[1] - 1 else 0.0
        # Full-res shift of cur relative to ref
        shifts[i, 0] = 2.0 * (dx_i + sx)
        shifts[i, 1] = 2.0 * (dy_i + sy)

    # Zero-mean shift anchor so clean videos with tiny sub-0.15px jitter aren't needlessly shifted
    rms_est = float(np.sqrt(np.mean(np.sum(shifts ** 2, axis=1))))
    if rms_est < 0.25:
        shutil.copyfile(in_mp4, out_mp4)
        return {"stabilized": False, "est_shake_rms_px": round(rms_est, 3)}

    # Warp every frame back by (-dx, -dy) and re-encode losslessly/cleanly for readFilm()
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_FULL}x{H_FULL}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n_frames):
        dx, dy = float(shifts[i, 0]), float(shifts[i, 1])
        pil = Image.fromarray(frames[i])
        pil = pil.transform((W_FULL, H_FULL), Image.AFFINE, (1.0, 0.0, dx, 0.0, 1.0, dy), resample=Image.BILINEAR)
        proc.stdin.write(np.asarray(pil, dtype=np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg stabilize encode failed ({rc})")
    return {"stabilized": True, "est_shake_rms_px": round(rms_est, 3)}


JS_P8A_EVAL = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import {
  canonicalizeFusedResult,
  computeCanonicalCounterfactualSpread,
  verifyDualClipFusion,
} from './export_production/epistemic_selector.mjs'
import { cleanTrackedPoints } from './export_production/video_track_stabilizer.mjs'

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

function evalPair(f1, f2, obs, doClean) {
  let pts1 = f1.points, pts2 = f2.points, cStats1 = null, cStats2 = null
  if (doClean) {
    const r1 = cleanTrackedPoints(pts1); pts1 = r1.points; cStats1 = r1.stats
    const r2 = cleanTrackedPoints(pts2); pts2 = r2.points; cStats2 = r2.stats
  }
  const bg = f1.empty, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try {
    if (seen[0] < 0 || seen[1] - seen[0] < 15) throw Error('few_pts')
    got = learnFilm(pts1, f1.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } })
  } catch {}
  if (!got) return { fit_ok: false, clean1: cStats1, clean2: cStats2 }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const q1 = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q); if (!ch) return { ok: false }
    const sp = computeCanonicalCounterfactualSpread(got, ch, { W, H })
    return { ok: true, uv1: sp.uv, ask_binary: sp.ask_binary, ask_two_part: sp.ask_two_part }
  })

  let gLeg = null, gRep = null
  try {
    const cand = learnSecond(got, pts2, f2.fps, { added, draws: 12 })
    if (Number.isFinite(cand.off) && cand.off * cand.course.px <= 2.5) gLeg = cand
    const canon = canonicalizeFusedResult(cand)
    if (verifyDualClipFusion(got, canon).accepted) gRep = canon
  } catch {}

  const roll2 = g2 => {
    if (!g2) return null
    const s2 = matchPlanks(g2, obs.plank_ends_for_match)
    return obs.queries.map(q => {
      const ch2 = makeQueryChange(g2, s2, [], q); if (!ch2) return null
      try { const nw = changeCourse(g2, ch2).course; return run(nw.world, nw.begin, T_GRID.map(t => t * g2.course.rate)).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch { return null }
    })
  }
  return {
    fit_ok: true, off_px: +(got.off * got.course.px).toFixed(3),
    leg_ok: Boolean(gLeg), rep_ok: Boolean(gRep),
    clean1: cStats1, clean2: cStats2,
    queries: q1, uvs_leg: roll2(gLeg), uvs_rep: roll2(gRep),
  }
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const f1Raw = await readFilm(`${dir}/${it.mp4_1_raw}`)
  const f2Raw = await readFilm(`${dir}/${it.mp4_2_raw}`)
  const f1Stab = await readFilm(`${dir}/${it.mp4_1_stab}`)
  const f2Stab = await readFilm(`${dir}/${it.mp4_2_stab}`)
  out.push({
    id: it.id, group: it.group,
    raw_shipping:         evalPair(f1Raw, f2Raw, obs, false),
    track_clean_only:     evalPair(f1Raw, f2Raw, obs, true),
    video_stab_2d_only:   evalPair(f1Stab, f2Stab, obs, false),
    full_stab_plus_clean: evalPair(f1Stab, f2Stab, obs, true),
  })
}
writeFileSync(`${dir}/out.json`, JSON.stringify(out))
console.log(`Evaluated ${out.length} stabilized H.264 clip-sets`)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-heldout", type=int, default=12)
    args = ap.parse_args()

    # Exact 12 seeds from Pass 7C (for direct apples-to-apples Clean & Perturbed comparison!)
    seeds_p7c = [85000, 85002, 85003, 85004, 85006, 85009, 85010, 85011, 85013, 85015, 85017, 85018]
    known_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_id(s)) for s in seeds_p7c}
    )
    # 12 brand-new layout-disjoint held-out seeds from 85100+
    seeds_ho, cand = [], 85100
    while len(seeds_ho) < args.n_heldout:
        fp = layout_fingerprint(course_id(cand))
        if fp not in known_fps:
            seeds_ho.append(cand)
            known_fps.add(fp)
        cand += 1

    tmp_dir = tempfile.mkdtemp(prefix="neon_p8a_stab_")
    js_path = os.path.join(HERE, "_tmp_p8a_stab.mjs")
    t0 = time.perf_counter()
    try:
        open(js_path, "w", encoding="utf-8").write(JS_P8A_EVAL)
        man = []
        tgts = {}

        groups = [
            ("p7c_clean", seeds_p7c, None),
            ("p7c_perturbed", seeds_p7c, PERTURB_SPEC),
            ("heldout_perturbed", seeds_ho, PERTURB_SPEC),
        ]
        all_seeds = sorted(set(seeds_p7c + seeds_ho))
        course_cache = {}
        for idx, seed in enumerate(all_seeds):
            c = course_id(seed); see = make_view(c); P = c["planks"]; L0 = math.dist(P[0]["a"], P[0]["b"])
            share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]
            t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)

            r_q = np.random.default_rng(seed + 777)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
            plank_ends = [ends(p) for p in P[:-1]]
            plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]
            q_obs, q_tgt = [], []
            for qi, sf in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": qi, "kind": "start", "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"uv_true": uv_t, "vis_true": vis_t})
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
                tq = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": 3 + mi, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
                q_tgt.append({"uv_true": uv_t, "vis_true": vis_t})

            obs_f = f"obs_{seed}.json"
            json.dump({"seed": seed, "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
                       "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs},
                      open(os.path.join(tmp_dir, obs_f), "w"))
            course_cache[seed] = (c, see, t1, t2, obs_f)
            tgts[seed] = {"scale": scale, "queries": q_tgt}

        def _render_and_stab(job):
            gname, seed, pert = job
            c, see, t1, t2, obs_f = course_cache[seed]
            m1_r = f"{gname}_{seed}_d1_raw.mp4"; m2_r = f"{gname}_{seed}_d2_raw.mp4"
            m1_s = f"{gname}_{seed}_d1_stab.mp4"; m2_s = f"{gname}_{seed}_d2_stab.mp4"
            render_h264_clip_controlled(os.path.join(tmp_dir, m1_r), c, see, t1, clip_seed=seed * 10 + 1, perturbation=pert)
            render_h264_clip_controlled(os.path.join(tmp_dir, m2_r), c, see, t2, clip_seed=seed * 10 + 2, perturbation=pert)
            sa1 = stabilize_mp4_2d(os.path.join(tmp_dir, m1_r), os.path.join(tmp_dir, m1_s), fps=c["fps"])
            sa2 = stabilize_mp4_2d(os.path.join(tmp_dir, m2_r), os.path.join(tmp_dir, m2_s), fps=c["fps"])
            return gname, seed, sa1, sa2, {
                "id": seed, "group": gname, "obs_file": obs_f,
                "mp4_1_raw": m1_r, "mp4_2_raw": m2_r,
                "mp4_1_stab": m1_s, "mp4_2_stab": m2_s,
            }

        stab_audits = {gname: [] for gname, _, _ in groups}
        all_jobs = [(gname, seed, pert) for gname, gseeds, pert in groups for seed in gseeds]
        with ThreadPoolExecutor(max_workers=4) as ex:
            for gname, seed, sa1, sa2, mrec in ex.map(_render_and_stab, all_jobs):
                stab_audits[gname].append({"seed": seed, "d1": sa1, "d2": sa2})
                man.append(mrec)
        print(f"Rendered + stabilized all {len(all_jobs)} course-pairs (4 workers) in {time.perf_counter()-t0:.1f}s", flush=True)

        json.dump(man, open(os.path.join(tmp_dir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, tmp_dir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        print(p.stdout.strip(), flush=True)
        rows = {(r["group"], r["id"]): r for r in json.load(open(os.path.join(tmp_dir, "out.json")))}

        out = {"seeds_p7c": seeds_p7c, "seeds_heldout": seeds_ho, "wall_s": round(time.perf_counter() - t0, 1), "groups": {}}
        pipes = ["raw_shipping", "track_clean_only", "video_stab_2d_only", "full_stab_plus_clean"]
        for gname, gseeds, _ in groups:
            N = len(gseeds) * 6; cidx = np.arange(N) // 6
            gres = {"n_courses": len(gseeds), "total_q": N, "pipelines": {}}
            f1_raw_ref = None
            a2_raw_ref = None
            for pname in pipes:
                f1 = np.zeros(N, bool); f2l = np.zeros(N, bool); f2r = np.zeros(N, bool)
                mb = np.zeros(N, bool); mt = np.zeros(N, bool)
                fit_ok = leg_ok = rep_ok = 0
                offs = []
                frozen_tot = 0
                for ci, s in enumerate(gseeds):
                    rec = rows[(gname, s)][pname]; tgt = tgts[s]; sc = tgt["scale"]
                    if rec.get("clean1"): frozen_tot += int(rec["clean1"].get("frozen_removed", 0))
                    if not rec.get("fit_ok"): continue
                    fit_ok += 1; leg_ok += int(rec.get("leg_ok", False)); rep_ok += int(rec.get("rep_ok", False))
                    offs.append(rec["off_px"])
                    for qi in range(6):
                        g = ci * 6 + qi; q = rec["queries"][qi]
                        if not q.get("ok"): continue
                        ok1 = bool(score_uv_path(np.asarray(q["uv1"]), tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)["all_30mm"])
                        f1[g] = ok1; mb[g] = bool(q["ask_binary"]); mt[g] = bool(q["ask_two_part"])
                        f2l[g] = bool(score_uv_path(np.asarray(rec["uvs_leg"][qi]), tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)["all_30mm"]) if (rec["uvs_leg"] and rec["uvs_leg"][qi] is not None) else ok1
                        f2r[g] = bool(score_uv_path(np.asarray(rec["uvs_rep"][qi]), tgt["queries"][qi]["uv_true"], tgt["queries"][qi]["vis_true"], sc)["all_30mm"]) if (rec["uvs_rep"] and rec["uvs_rep"][qi] is not None) else ok1
                if pname == "raw_shipping":
                    f1_raw_ref = f1.copy(); a2_raw_ref = f2r.copy()
                tp_rep = np.where(mt, f2r, f1)
                tp_leg = np.where(mt, f2l, f1)
                bin_rep = np.where(mb, f2r, f1)
                gres["pipelines"][pname] = {
                    "fit_ok_courses": fit_ok, "leg2_ok": leg_ok, "rep2_ok": rep_ok,
                    "med_off_px": round(float(np.median(offs)), 3) if offs else None,
                    "d1_frozen_removed_total": frozen_tot,
                    "always_one": {"correct": int(f1.sum()), "all30": round(float(f1.mean()), 4), "vs_raw_f1": course_bootstrap_ci(f1, f1_raw_ref, cidx)},
                    "always_two_repaired": {"correct": int(f2r.sum()), "all30": round(float(f2r.mean()), 4), "vs_raw_a2r": course_bootstrap_ci(f2r, a2_raw_ref, cidx)},
                    "always_two_legacy": {"correct": int(f2l.sum()), "all30": round(float(f2l.mean()), 4)},
                    "binary_50_repaired": {"correct": int(bin_rep.sum()), "all30": round(float(bin_rep.mean()), 4)},
                    "two_part_50_repaired": {"correct": int(tp_rep.sum()), "all30": round(float(tp_rep.mean()), 4), "saved_q_pct": round(100.0 * (1.0 - float(mt.mean())), 2)},
                    "two_part_50_legacy": {"correct": int(tp_leg.sum()), "all30": round(float(tp_leg.mean()), 4)},
                }
            out["groups"][gname] = gres
            print(f"\n=== GROUP [{gname.upper()}] ({len(gseeds)}c, {N}q) ===")
            for pname in pipes:
                v = gres["pipelines"][pname]
                print(f"  {pname:22s}: fit={v['fit_ok_courses']:2d}/{len(gseeds)} rep2={v['rep2_ok']:2d} off={str(v['med_off_px']):>5s}px | 1f={100*v['always_one']['all30']:5.1f}% | a2r={100*v['always_two_repaired']['all30']:5.1f}% | tp_r={100*v['two_part_50_repaired']['all30']:5.1f}% | tp_l={100*v['two_part_50_legacy']['all30']:5.1f}%")

        out_p = os.path.join(OUT_DIR, "pass8a_perturbed_h264_rescue.json")
        json.dump(out, open(out_p, "w"), indent=2)
        print(f"\nSaved -> {out_p} ({out['wall_s']}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
