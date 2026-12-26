"""Pass 6B: Differentiable Demo-1 Test-Time Optimization (Diff-TTO) via Exact PyTorch Autograd
+ Unconditional Collinear Twin Inheritance, Strictly Self-Gated on Observable Demo-1 Residuals!

Zero Demo 2, zero ground truth, zero edits to shipping sandbox/src/.
Directly compares on `cal`, `dev_id`, `dev_ood`, and `dev_unfamiliar`:
  1. frozen_film1       : shipping learnFilm() baseline
  2. twin_inherit_only  : 0-ms unconditional collinear fitted-twin (e, drag) inheritance
  3. js_refit_v2        : Pass 3C JS finite-difference demo1_refit_v2.mjs (+17/-1 across 1,200q)
  4. diff_tto_huber     : PyTorch exact-gradient multi-start Huber-loss TTO through torch_course_sim.py
  5. hybrid_demo1_v3    : twin_inherit + best of (js_refit_v2, diff_tto_huber) selected STRICTLY by
                          lowest observable Demo-1 trimmed-RMS (zero peeking, zero Demo 2!)
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from pass3c_combined_eval import clustered_ci
from sim_courses import generate_one_course
from sim_unfamiliar import generate_unfamiliar_course
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")
EXTRA = {"dev_unfamiliar": (75000, 40, "unfamiliar")}

JS_EXTRACT = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, times, topOf } from '../../src/film-course.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import { refineDemo1WithAdded } from './export_production/demo1_refit_v2.mjs'

await initPhysics()
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)
const dot = (a, b) => a[0] * b[0] + a[1] * b[1]
const med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] }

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
    return { added, at: (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1], moved_k: -1 }
  }
  const k = same[q.plank_idx]; if (k === null) return null
  const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const to = { a: go(mine.a), b: go(mine.b) }
  return k < tops.length ? { moved: { [k]: to }, added, moved_k: k } : { added: added.map((p, n) => n === k - tops.length ? to : p), moved_k: k }
}
function scanRaw(points, world) {
  const pts = []
  for (let i = 0; i < points.length; i++) if (points[i]) pts.push({ i, x: points[i].x, y: points[i].y })
  const r = world.r, g = world.g
  return world.surfaces.map(s => {
    const dArr = [], alArr = [], idxArr = [], nearDs = []
    let minAbsD = 1e9
    for (const p of pts) {
      const rel = [p.x - s.a[0], p.y - s.a[1]], al = dot(rel, s.t), d = dot(rel, s.n)
      dArr.push(d); alArr.push(al); idxArr.push(p.i)
      if (al >= -1.5 * r && al <= s.long + 1.5 * r) {
        if (Math.abs(d) < minAbsD) minAbsD = Math.abs(d)
        if (Math.abs(d) < 2.2 * r) nearDs.push(d)
      }
    }
    const gn = dot(g, s.n)
    let bestB = null
    for (let m = 3; m < pts.length - 3; m++) {
      if (alArr[m] < -r || alArr[m] > s.long + r || Math.abs(dArr[m]) > 2.0 * r) continue
      if (!(dArr[m] <= dArr[m - 1] && dArr[m] <= dArr[m + 1])) continue
      const dtPre = idxArr[m] - idxArr[m - 2], dtPost = idxArr[m + 2] - idxArr[m]
      if (dtPre <= 0 || dtPre > 6 || dtPost <= 0 || dtPost > 6) continue
      const vnIn = (dArr[m] - dArr[m - 2]) / dtPre + 0.5 * gn * dtPre
      const vnOut = (dArr[m + 2] - dArr[m]) / dtPost - 0.5 * gn * dtPost
      if (vnIn < -0.4 && vnOut > 0.15) {
        const eObs = Math.max(0.04, Math.min(0.95, -vnOut / vnIn))
        if (!bestB || Math.abs(vnIn) > Math.abs(bestB.vn_in)) bestB = { vn_in: vnIn, e_obs: eObs, d_min: dArr[m], frame: idxArr[m] }
      }
    }
    return { min_abs_d_r: minAbsD / r, n_near: nearDs.length, snap_d: bestB ? bestB.d_min : (nearDs.length >= 2 ? med(nearDs) : 0.0), raw_e: bestB ? bestB.e_obs : null }
  })
}

const out = []
for (const it of items) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const bg = new Uint8Array(readFileSync(`${dir}/${it.bg_file}`))
  const pts1 = obs.points_demo1, seen = [pts1.findIndex(Boolean), pts1.findLastIndex(Boolean)]
  let got = null
  try { got = learnFilm(pts1, obs.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } }) } catch {}
  if (!got) { out.push({ id: it.id, fit_ok: false }); continue }

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  const baseC = changeCourse(got, { added }).course, baseW = baseC.world
  const nFit = course.model.S.length
  const origList = course.films[0].list, t0 = origList[0].i
  const rawList = []
  for (let i = t0; i < pts1.length; i++) if (pts1[i]) rawList.push({ i, x: pts1[i].x, y: pts1[i].y })
  const d1T = course.model.held ? rawList.map(p => Math.max(0, (p.i - t0) - course.z[3])) : rawList.map(p => p.i - t0)
  const scan = scanRaw(pts1, baseW)

  const ref2 = refineDemo1WithAdded(got, pts1, added, { W })
  const sameR = ref2.accepted ? matchPlanks(ref2.got, obs.plank_ends_for_match) : null
  const T_frames = T_GRID.map(t => t * course.rate)

  const queries = obs.queries.map(q => {
    const ch = makeQueryChange(got, same, added, q)
    if (!ch) return { ok: false }
    const now = changeCourse(got, ch).course
    const uv1 = run(now.world, now.begin, T_frames).at.map(([x, y]) => [x + 0.5, y + 0.5])
    let uvRef2 = uv1
    if (ref2.accepted) {
      const chR = makeQueryChange(ref2.got, sameR, [], q)
      if (chR) { try { const nr = changeCourse(ref2.got, chR).course; uvRef2 = run(nr.world, nr.begin, T_frames).at.map(([x, y]) => [x + 0.5, y + 0.5]) } catch {} }
    }
    return { ok: true, kind: q.kind, moved_k: ch.moved_k, world: now.world, begin: now.begin, uv1, uv_ref2: uvRef2 }
  })

  out.push({
    id: it.id, fit_ok: true, rate: course.rate, r_px: course.r, n_fit: nFit, n_added: added.length,
    was_truncated: rawList.length > origList.length + 5,
    n_prefix: origList.length,
    base_world: baseW,
    demo1_begin: baseC.begin,
    demo1_t: d1T,
    demo1_obs: rawList.map(p => [p.x + 0.5, p.y + 0.5]),
    scan,
    twin_of_added: ref2.twinOfAdded,
    ref2_accepted: ref2.accepted,
    ref2_full_rms: ref2.candFullRms ?? null,
    queries,
  })
}
writeFileSync(`${dir}/tto_extract.json`, JSON.stringify(out))
"""


def trimmed_rms(pred_xy: np.ndarray, obs_xy: np.ndarray, trim_frac: float = 0.05) -> float:
    d2 = np.sum((pred_xy - obs_xy) ** 2, axis=-1)
    if len(d2) > 20 and trim_frac > 0:
        k = max(1, int(len(d2) * (1.0 - trim_frac)))
        d2 = np.sort(d2)[:k]
    return float(np.sqrt(np.mean(d2)))


def run_diff_tto_on_course(js: dict, max_steps_s1: int = 28, max_steps_s2: int = 24):
    """Strictly observable Demo-1 Differentiable TTO via exact PyTorch autograd + Huber loss.
    Returns (accepted, surf_deltas_dict_np, diagnostics_dict).
    """
    n_fit = int(js["n_fit"])
    base_w = js["base_world"]
    K = len(base_w["surfaces"])
    scan = js["scan"]
    twins = js["twin_of_added"]
    was_trunc = bool(js["was_truncated"])

    # Step 1: Unconditional collinear twin inheritance (zero optimization!)
    base_de = np.zeros(K, dtype=np.float64)
    base_dld = np.zeros(K, dtype=np.float64)
    base_dh = np.zeros(K, dtype=np.float64)
    has_twin = False
    for ai, tw in enumerate(twins):
        k = n_fit + ai
        if tw is not None:
            has_twin = True
            base_de[k] = float(tw["e"]) - float(base_w["surfaces"][k]["e"])
            d0 = max(1e-3, float(base_w["surfaces"][k]["drag"]) + 1e-3)
            dt = max(1e-3, float(tw["drag"]) + 1e-3)
            base_dld[k] = math.log(dt / d0)

    # Identify genuinely touched non-twin added surfaces (raw bounce OR >=3 near frames!)
    touched_added = []
    for ai in range(K - n_fit):
        k = n_fit + ai
        if twins[ai] is not None:
            continue
        sc = scan[k]
        if sc["raw_e"] is not None or (sc["min_abs_d_r"] < 1.8 and sc["n_near"] >= 3):
            touched_added.append(k)

    obs_xy = np.array(js["demo1_obs"], dtype=np.float64)
    t_d1 = js["demo1_t"]
    n_pref = int(js["n_prefix"])
    obs_t = torch.tensor(obs_xy, dtype=torch.float64)

    # Baseline Demo-1 error (with twin inheritance applied)
    with torch.no_grad():
        w_base_t = build_perturbed_world(base_w, {
            "d_e": torch.tensor(base_de, dtype=torch.float64),
            "d_log_drag": torch.tensor(base_dld, dtype=torch.float64),
        })
        uv0, _ = run_course_torch(w_base_t, js["demo1_begin"], t_d1)
        uv0_np = uv0.numpy()
    orig_full_rms = trimmed_rms(uv0_np, obs_xy, 0.05)
    orig_pref_rms = trimmed_rms(uv0_np[:n_pref], obs_xy[:n_pref], 0.05)

    need_tto = was_trunc or (len(touched_added) > 0 and orig_full_rms > 1.0)
    if not need_tto:
        return False, {"d_e": base_de, "d_log_drag": base_dld, "d_h": base_dh, "d_w": np.zeros(K)}, {
            "attempted": False, "accepted": False, "has_twin": has_twin,
            "orig_full_rms": orig_full_rms, "cand_full_rms": orig_full_rms, "reason": "clean_no_tto_needed"
        }

    # Build multi-start candidates for touched added surfaces!
    active_mask = np.zeros(K, dtype=np.float64)
    for k in touched_added:
        active_mask[k] = 1.0
    # Also allow the last fitted surface to adjust gently if truncated (since cut happened right after it)
    if was_trunc and n_fit > 0:
        active_mask[n_fit - 1] = 1.0
    if active_mask.sum() == 0:
        # Truncated without obvious touched added -> allow all surfaces gently
        active_mask[:] = 1.0

    mask_t = torch.tensor(active_mask, dtype=torch.float64)
    best_cand = None

    e_scales = [1.0, 0.65, 1.40]
    for e_sc in e_scales:
        init_de = base_de.copy()
        init_dh = np.zeros(K, dtype=np.float64)
        for k in touched_added:
            sc = scan[k]
            if abs(sc["snap_d"]) < 10.0:
                init_dh[k] = float(sc["snap_d"])
            e_base = float(base_w["surfaces"][k]["e"])
            e_tgt = float(sc["raw_e"]) if sc["raw_e"] is not None else e_base
            e_tgt = max(0.06, min(0.92, e_tgt * e_sc))
            init_de[k] = e_tgt - e_base

        d_e = torch.tensor(init_de, dtype=torch.float64, requires_grad=True)
        d_ld = torch.tensor(base_dld, dtype=torch.float64, requires_grad=True)
        d_h = torch.tensor(init_dh, dtype=torch.float64, requires_grad=True)
        d_w = torch.zeros(K, dtype=torch.float64, requires_grad=True)

        # Stage 1: optimize ONLY active_mask surfaces (exact 0.00 prefix drift on untouched earlier surfaces!)
        opt1 = torch.optim.Adam([
            {"params": [d_e], "lr": 0.045},
            {"params": [d_h], "lr": 0.35},
            {"params": [d_w], "lr": 0.004},
            {"params": [d_ld], "lr": 0.08},
        ])
        for _ in range(max_steps_s1):
            opt1.zero_grad()
            w_t = build_perturbed_world(base_w, {
                "d_e": d_e * mask_t + torch.tensor(base_de, dtype=torch.float64) * (1.0 - mask_t),
                "d_log_drag": d_ld * mask_t + torch.tensor(base_dld, dtype=torch.float64) * (1.0 - mask_t),
                "d_h": d_h * mask_t,
                "d_w": d_w * mask_t,
            })
            try:
                uv_p, _ = run_course_torch(w_t, js["demo1_begin"], t_d1)
            except Exception:
                break
            err = uv_p - obs_t
            # Huber loss (beta=2.0 px) resists tracker outlier frames!
            loss_full = F.smooth_l1_loss(err, torch.zeros_like(err), beta=2.0)
            loss_pref = F.smooth_l1_loss(err[:n_pref], torch.zeros_like(err[:n_pref]), beta=1.5)
            reg = 0.004 * (d_h ** 2).mean() + 0.5 * (d_w ** 2).mean() + 0.02 * (d_ld ** 2).mean()
            loss = loss_full + 0.5 * loss_pref + reg
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([d_e, d_ld, d_h, d_w], 5.0)
            opt1.step()

        # Freeze stage-1 result as starting point for Stage 2 gentle joint polish
        with torch.no_grad():
            s1_de = (d_e * mask_t + torch.tensor(base_de, dtype=torch.float64) * (1.0 - mask_t)).clone()
            s1_ld = (d_ld * mask_t + torch.tensor(base_dld, dtype=torch.float64) * (1.0 - mask_t)).clone()
            s1_h = (d_h * mask_t).clone()
            s1_w = (d_w * mask_t).clone()

        p_de = s1_de.clone().requires_grad_(True)
        p_ld = s1_ld.clone().requires_grad_(True)
        p_h = s1_h.clone().requires_grad_(True)
        p_w = s1_w.clone().requires_grad_(True)
        opt2 = torch.optim.Adam([
            {"params": [p_de], "lr": 0.015},
            {"params": [p_h], "lr": 0.12},
            {"params": [p_w], "lr": 0.0015},
            {"params": [p_ld], "lr": 0.03},
        ])
        for _ in range(max_steps_s2):
            opt2.zero_grad()
            w_t = build_perturbed_world(base_w, {"d_e": p_de, "d_log_drag": p_ld, "d_h": p_h, "d_w": p_w})
            try:
                uv_p, _ = run_course_torch(w_t, js["demo1_begin"], t_d1)
            except Exception:
                break
            err = uv_p - obs_t
            loss_full = F.smooth_l1_loss(err, torch.zeros_like(err), beta=2.0)
            loss_pref = F.smooth_l1_loss(err[:n_pref], torch.zeros_like(err[:n_pref]), beta=1.5)
            # Strong anchor on originally fitted surfaces so prefix stays pristine!
            fit_m = torch.zeros(K, dtype=torch.float64); fit_m[:n_fit] = 1.0
            reg = (
                0.08 * (fit_m * (p_h ** 2)).mean()
                + 8.0 * (fit_m * (p_w ** 2)).mean()
                + 0.25 * (fit_m * (p_de ** 2)).mean()
                + 0.005 * (p_h ** 2).mean()
            )
            loss = loss_full + 0.8 * loss_pref + reg
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_de, p_ld, p_h, p_w], 3.0)
            opt2.step()

        # Evaluate Stage 1 and Stage 2 strictly on observable Demo-1 residuals
        for tag, cand in [("s1", (s1_de, s1_ld, s1_h, s1_w)), ("s2", (p_de.detach(), p_ld.detach(), p_h.detach(), p_w.detach()))]:
            with torch.no_grad():
                w_c = build_perturbed_world(base_w, {"d_e": cand[0], "d_log_drag": cand[1], "d_h": cand[2], "d_w": cand[3]})
                try:
                    uv_c, _ = run_course_torch(w_c, js["demo1_begin"], t_d1)
                    uv_c_np = uv_c.numpy()
                    if not np.isfinite(uv_c_np).all():
                        continue
                except Exception:
                    continue
            f_rms = trimmed_rms(uv_c_np, obs_xy, 0.05)
            p_rms = trimmed_rms(uv_c_np[:n_pref], obs_xy[:n_pref], 0.05)
            if best_cand is None or f_rms < best_cand["full_rms"]:
                best_cand = {
                    "full_rms": f_rms, "pref_rms": p_rms, "tag": f"{tag}_e{e_sc}",
                    "deltas": {
                        "d_e": cand[0].numpy(), "d_log_drag": cand[1].numpy(),
                        "d_h": cand[2].numpy(), "d_w": cand[3].numpy(),
                    },
                }
        if best_cand is not None and best_cand["full_rms"] < 0.55 and best_cand["pref_rms"] <= max(1.0, 1.25 * orig_pref_rms):
            break

    if best_cand is None:
        return False, {"d_e": base_de, "d_log_drag": base_dld, "d_h": base_dh, "d_w": np.zeros(K)}, {
            "attempted": True, "accepted": False, "has_twin": has_twin,
            "orig_full_rms": orig_full_rms, "cand_full_rms": orig_full_rms, "reason": "opt_failed"
        }

    pref_ok = best_cand["pref_rms"] <= max(1.2, 1.35 * orig_pref_rms)
    full_ok = best_cand["full_rms"] <= 2.8 and (
        best_cand["full_rms"] < orig_full_rms - 0.25 or best_cand["full_rms"] < 0.75 * orig_full_rms
    )
    accepted = bool(pref_ok and full_ok)
    deltas = best_cand["deltas"] if accepted else {"d_e": base_de, "d_log_drag": base_dld, "d_h": base_dh, "d_w": np.zeros(K)}
    return accepted, deltas, {
        "attempted": True, "accepted": accepted, "has_twin": has_twin,
        "orig_full_rms": round(orig_full_rms, 3), "cand_full_rms": round(best_cand["full_rms"], 3),
        "orig_pref_rms": round(orig_pref_rms, 3), "cand_pref_rms": round(best_cand["pref_rms"], 3),
        "tag": best_cand["tag"],
    }


@torch.no_grad()
def rollout_query_with_deltas(js: dict, jq: dict, deltas: dict):
    """Apply Demo-1 refined surface deltas to query world (for moved plank, apply material deltas only!)."""
    mk = int(jq["moved_k"])
    K = len(jq["world"]["surfaces"])
    de = torch.tensor(deltas["d_e"][:K], dtype=torch.float64)
    dld = torch.tensor(deltas["d_log_drag"][:K], dtype=torch.float64)
    dh = torch.tensor(deltas["d_h"][:K], dtype=torch.float64)
    dw = torch.tensor(deltas["d_w"][:K], dtype=torch.float64)
    if 0 <= mk < K:
        dh[mk] = 0.0
        dw[mk] = 0.0
    w_t = build_perturbed_world(jq["world"], {"d_e": de, "d_log_drag": dld, "d_h": dh, "d_w": dw})
    t_frames = [t * float(js["rate"]) for t in T_GRID_SEC]
    uv, _ = run_course_torch(w_t, jq["begin"], t_frames)
    return uv.numpy()


def run_js_chunk(chunk_items, tmp_root, js_path):
    cdir = tempfile.mkdtemp(prefix="neon_tto_", dir=tmp_root)
    try:
        man = []
        for idx, (obs, bg) in enumerate(chunk_items):
            of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
            json.dump(obs, open(os.path.join(cdir, of), "w"))
            open(os.path.join(cdir, bf), "wb").write(bg.tobytes())
            man.append({"id": obs["seed"], "obs_file": of, "bg_file": bf})
        json.dump(man, open(os.path.join(cdir, "manifest.json"), "w"))
        p = subprocess.run(["node", js_path, cdir], capture_output=True, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        return json.load(open(os.path.join(cdir, "tto_extract.json")))
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def eval_split(sp: str, js_path: str):
    t0 = time.perf_counter()
    start_seed, n_courses, regime = SPLIT_SPECS[sp] if sp in SPLIT_SPECS else EXTRA[sp]
    seeds = list(range(start_seed, start_seed + n_courses))
    with ProcessPoolExecutor(max_workers=6) as pool:
        sim_out = list(pool.map(generate_unfamiliar_course, seeds)) if regime == "unfamiliar" else list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + max(1, math.ceil(len(seeds) / 8))]] for i in range(0, len(seeds), max(1, math.ceil(len(seeds) / 8)))]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_tto_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            js_rows = [r for ch in pool.map(lambda c: run_js_chunk(c, tmp_root, js_path), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in js_rows}

    N = n_courses * 6
    cidx = np.arange(N) // 6
    vecs = {k: np.zeros(N, bool) for k in ("frozen_f1", "twin_only", "js_refit_v2", "diff_tto", "hybrid_v3")}
    tto_att = tto_acc = js_acc = twin_cnt = hyb_tto_wins = 0

    for ci, s in enumerate(seeds):
        js = js_by[s]; t = tgt_by[s]; sc = float(t["scale"])
        if not js.get("fit_ok"):
            continue
        acc_tto, deltas_tto, diag = run_diff_tto_on_course(js)
        tto_att += int(diag["attempted"])
        tto_acc += int(acc_tto)
        js_acc += int(js["ref2_accepted"])
        twin_cnt += int(diag["has_twin"])

        # Pure twin-only deltas
        K = len(js["base_world"]["surfaces"])
        tw_de = np.zeros(K); tw_dld = np.zeros(K)
        for ai, tw in enumerate(js["twin_of_added"]):
            if tw is not None:
                k = int(js["n_fit"]) + ai
                tw_de[k] = float(tw["e"]) - float(js["base_world"]["surfaces"][k]["e"])
                d0 = max(1e-3, float(js["base_world"]["surfaces"][k]["drag"]) + 1e-3)
                dt = max(1e-3, float(tw["drag"]) + 1e-3)
                tw_dld[k] = math.log(dt / d0)
        deltas_tw = {"d_e": tw_de, "d_log_drag": tw_dld, "d_h": np.zeros(K), "d_w": np.zeros(K)}

        # Hybrid selection strictly by observable Demo-1 RMS!
        use_js = bool(js["ref2_accepted"])
        use_tto = bool(acc_tto)
        pick_hyb = "twin"
        if use_js and use_tto:
            js_r = js["ref2_full_rms"] if js["ref2_full_rms"] is not None else 999.0
            if diag["cand_full_rms"] < js_r:
                pick_hyb = "tto"; hyb_tto_wins += 1
            else:
                pick_hyb = "js"
        elif use_tto:
            pick_hyb = "tto"; hyb_tto_wins += 1
        elif use_js:
            pick_hyb = "js"

        for qi in range(6):
            gi = ci * 6 + qi
            jq = js["queries"][qi]
            if not jq.get("ok"):
                continue
            uv_t = np.array(t["queries"][qi]["uv_true"], float)
            vis = np.array(t["queries"][qi]["vis_true"], bool)
            p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            p_js = score_uv_path(np.array(jq["uv_ref2"], float), uv_t, vis, sc)["all_30mm"]
            p_tw = score_uv_path(rollout_query_with_deltas(js, jq, deltas_tw), uv_t, vis, sc)["all_30mm"] if diag["has_twin"] else p1
            p_tto = score_uv_path(rollout_query_with_deltas(js, jq, deltas_tto), uv_t, vis, sc)["all_30mm"] if (acc_tto or diag["has_twin"]) else p1
            p_hyb = p_tto if pick_hyb == "tto" else (p_js if pick_hyb == "js" else p_tw)

            vecs["frozen_f1"][gi] = p1
            vecs["twin_only"][gi] = p_tw
            vecs["js_refit_v2"][gi] = p_js
            vecs["diff_tto"][gi] = p_tto
            vecs["hybrid_v3"][gi] = p_hyb

    res = {
        "split": sp, "n_courses": n_courses, "total_q": N,
        "twins_courses": twin_cnt, "js_refit_v2_acc": js_acc,
        "diff_tto_att": tto_att, "diff_tto_acc": tto_acc, "hyb_picked_tto": hyb_tto_wins,
        "wall_s": round(time.perf_counter() - t0, 1),
        "methods": {},
    }
    print(f"\n=== Pass 6B Diff-TTO | {sp} ({N}q, twins={twin_cnt}, js_acc={js_acc}, tto_att={tto_att}, tto_acc={tto_acc}, hyb_tto={hyb_tto_wins}, {res['wall_s']}s) ===", flush=True)
    for k, v in vecs.items():
        ci = clustered_ci(v, vecs["frozen_f1"], cidx)
        d = {
            "correct": int(v.sum()), "all30": round(float(v.mean()), 4),
            "rescued": int(((~vecs["frozen_f1"]) & v).sum()),
            "broken": int((vecs["frozen_f1"] & (~v)).sum()),
            "vs_f1": ci,
        }
        res["methods"][k] = d
        print(f"  {k:14s}: {d['correct']:3d}/{N} ({d['all30']*100:5.1f}%) | +{d['rescued']:2d}/-{d['broken']:2d} | vs_f1={ci['diff_pp']:+5.2f}pp {ci['ci95_pp']}", flush=True)
    return res


def main():
    js_path = os.path.join(HERE, "_tmp_p6b_extract.mjs")
    try:
        open(js_path, "w", encoding="utf-8").write(JS_EXTRACT)
        out = {}
        for sp in ("cal", "dev_id", "dev_ood", "dev_unfamiliar"):
            out[sp] = eval_split(sp, js_path)
        json.dump(out, open(os.path.join(OUT_DIR, "pass6b_diff_tto.json"), "w"), indent=2)
        print("\nSaved outputs_v2/pass6b_diff_tto.json", flush=True)
    finally:
        if os.path.exists(js_path):
            os.remove(js_path)


if __name__ == "__main__":
    main()
