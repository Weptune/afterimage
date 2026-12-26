"""Build leakage-free dataset splits (strictly separated inputs.npz and targets.npz)
using exact MuJoCo dt=1/38400 simulations and frozen JS analytical adapter.

Usage:
  python build_dataset.py --split smoke --out data/smoke
  python build_dataset.py --split all --out data
"""
import argparse, hashlib, json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_courses import T_GRID, T_HZ, T_STEPS, generate_one_course

MAX_SURFACES = 8
SURF_FEAT_DIM = 24
DEMO_SEQ_LEN = 64
DEMO_FEAT_DIM = 5
CONTACT_FEAT_DIM = 10
COURSE_SCALAR_DIM = 15
INTERV_DIM = 5

SPLIT_SPECS = {
    # Disjoint from all existing studies (<1000, 2001-2060, 2101-2160, 9001-9060)
    "smoke": (50000, 16, "id"),
    "train": (50000, 240, "id"),
    "dev_id": (60000, 80, "id"),
    "cal": (65000, 60, "id"),
    "dev_ood": (70000, 80, "ood"),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def run_js_chunk(chunk_items, tmp_root):
    """Run js_adapter.mjs on a chunk of courses in an isolated temp folder."""
    cdir = tempfile.mkdtemp(prefix="neon_js_", dir=tmp_root)
    try:
        manifest = []
        for idx, (obs, bg) in enumerate(chunk_items):
            obs_f = f"obs_{idx}.json"
            bg_f = f"bg_{idx}.raw"
            with open(os.path.join(cdir, obs_f), "w", encoding="utf-8") as f:
                json.dump(obs, f)
            with open(os.path.join(cdir, bg_f), "wb") as f:
                f.write(bg.tobytes())
            manifest.append({"id": obs["seed"], "obs_file": obs_f, "bg_file": bg_f})
        with open(os.path.join(cdir, "obs_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        adapter = os.path.join(HERE, "js_adapter.mjs")
        res = subprocess.run(
            ["node", adapter, cdir],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"js_adapter failed: {res.stderr}\n{res.stdout}")
        with open(os.path.join(cdir, "js_out.json"), "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def encode_surface_tokens(tokens: list, start_m: list):
    """Encode variable-size set of surface tokens relative to query ball start (in meters)."""
    arr = np.zeros((MAX_SURFACES, SURF_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((MAX_SURFACES,), dtype=bool)
    sx, sy = float(start_m[0]), float(start_m[1])
    for i, tk in enumerate(tokens[:MAX_SURFACES]):
        mask[i] = True
        ax, ay = tk["a_m"][0] - sx, tk["a_m"][1] - sy
        bx, by = tk["b_m"][0] - sx, tk["b_m"][1] - sy
        mx, my = tk["mid_m"][0] - sx, tk["mid_m"][1] - sy
        arr[i] = [
            ax, ay, bx, by, mx, my,
            tk["t"][0], tk["t"][1], tk["n"][0], tk["n"][1],
            tk["len_m"], tk["slope"],
            tk["e"], math.log(max(1e-4, tk["drag"])),
            float(tk["is_table"]), float(tk["is_added"]),
            float(tk["touched"]), math.log1p(tk["rolled_pts"]),
            float(tk["bounced_cnt"]), float(tk["looked"]),
            tk["e_std"], tk["h_std"],
            float(tk["is_moved"]),
            math.hypot(tk["move_dx_m"], tk["move_dy_m"]) + abs(tk["move_dtheta"]),
        ]
    return arr, mask


def score_uv_path(uv_pred: np.ndarray, uv_true: np.ndarray, vis: np.ndarray, scale: float):
    """Exact metric parity with benchmark/course/score.mjs on visible portion of T_GRID."""
    err_m = np.hypot(uv_pred[:, 0] - uv_true[:, 0], uv_pred[:, 1] - uv_true[:, 1]) / scale
    vis_idx = np.flatnonzero(vis)
    if len(vis_idx) == 0:
        return dict(all_30mm=False, peak_m=np.nan, mean_m=np.nan, first_fail_t=0.0, vis_dur=0.0, err_m=err_m)
    ve = err_m[vis_idx]
    peak = float(ve.max())
    mean = float(ve.mean())
    bad = np.flatnonzero(ve > 0.03)
    first_fail = float(T_GRID[vis_idx[bad[0]]]) if len(bad) > 0 else float(T_GRID[vis_idx[-1]])
    return dict(
        all_30mm=bool(peak <= 0.03),
        peak_m=peak,
        mean_m=mean,
        first_fail_t=first_fail,
        vis_dur=float(T_GRID[vis_idx[-1]]),
        err_m=err_m,
    )


def build_split(split_name: str, start_seed: int, n_courses: int, regime: str, out_dir: str,
                sim_workers: int = 6, js_workers: int = 4):
    os.makedirs(out_dir, exist_ok=True)
    seeds = list(range(start_seed, start_seed + n_courses))
    t0 = time.perf_counter()

    # Stage 1: Exact MuJoCo simulation in parallel
    with ProcessPoolExecutor(max_workers=sim_workers) as pool:
        sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
    t_sim = time.perf_counter() - t0

    obs_by_seed = {}
    tgt_by_seed = {}
    bg_by_seed = {}
    layout_fps = {}
    for obs, tgt, bg in sim_out:
        s = obs["seed"]
        obs_by_seed[s] = obs
        tgt_by_seed[s] = tgt
        bg_by_seed[s] = bg
        layout_fps[s] = obs["layout_fp"]

    # Stage 2: Batched JS analytical fitting & rollout in parallel chunks
    t1 = time.perf_counter()
    chunk_size = max(1, math.ceil(len(seeds) / max(1, js_workers * 2)))
    chunks = [[(obs_by_seed[s], bg_by_seed[s]) for s in seeds[i:i + chunk_size]]
              for i in range(0, len(seeds), chunk_size)]
    tmp_root = os.path.join(out_dir, "_tmp_js")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=js_workers) as pool:
            js_chunks = list(pool.map(lambda ch: run_js_chunk(ch, tmp_root), chunks))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by_seed = {row["id"]: row for ch in js_chunks for row in ch}
    t_js = time.perf_counter() - t1

    # Stage 3: Pack strictly separated INPUTS and TARGETS arrays (N = n_courses * 6 queries)
    N = n_courses * 6
    # --- Observable INPUTS (ZERO hidden labels!) ---
    in_course_idx = np.zeros((N,), dtype=np.int32)       # local index 0..n_courses-1 (grouping only, never fed to net)
    in_query_kind = np.zeros((N,), dtype=np.int32)       # 0=start, 1=moved
    in_fit_ok = np.zeros((N,), dtype=bool)
    in_query_ok = np.zeros((N,), dtype=bool)
    in_course_scalars = np.zeros((N, COURSE_SCALAR_DIM), dtype=np.float32)
    in_interv = np.zeros((N, INTERV_DIM), dtype=np.float32)
    in_demo1_seq = np.zeros((N, DEMO_SEQ_LEN, DEMO_FEAT_DIM), dtype=np.float32)
    in_surf_feats = np.zeros((N, MAX_SURFACES, SURF_FEAT_DIM), dtype=np.float32)
    in_surf_mask = np.zeros((N, MAX_SURFACES), dtype=bool)
    in_nom_xy = np.zeros((N, T_STEPS, 2), dtype=np.float32)       # meters relative to query start
    in_nom_uv = np.zeros((N, T_STEPS, 2), dtype=np.float32)       # 640x400 px
    in_nom_vxy = np.zeros((N, T_STEPS, 2), dtype=np.float32)      # m/s
    in_ens_spread = np.zeros((N, T_STEPS), dtype=np.float32)      # meters p90 across `ways`
    in_ens_mean_dxy = np.zeros((N, T_STEPS, 2), dtype=np.float32) # meters mean(alt - nom)
    in_contact_feats = np.zeros((N, T_STEPS, CONTACT_FEAT_DIM), dtype=np.float32)
    in_px_est = np.zeros((N,), dtype=np.float32)
    in_view = np.zeros((N, 3), dtype=np.float32)                  # view_x, view_y, view_high
    in_start_m = np.zeros((N, 2), dtype=np.float32)
    in_sure_t = np.zeros((N,), dtype=np.float32)
    in_sure_empty = np.zeros((N,), dtype=bool)
    in_raw_sure_t = np.zeros((N,), dtype=np.float32)
    in_raw_sure_inf = np.zeros((N,), dtype=bool)
    in_nom_hit_untouched = np.zeros((N,), dtype=bool)
    in_nom_hit_tip = np.zeros((N,), dtype=bool)
    in_nom_first_hit_t = np.zeros((N,), dtype=np.float32)
    in_fit_ms = np.zeros((N,), dtype=np.float32)
    in_query_ms = np.zeros((N,), dtype=np.float32)

    # --- Hidden TARGETS (stored separately; never passed to inference!) ---
    tg_uv_true = np.zeros((N, T_STEPS, 2), dtype=np.float32)
    tg_vis = np.zeros((N, T_STEPS), dtype=bool)
    tg_scale = np.zeros((N,), dtype=np.float32)
    tg_res_xy_m = np.zeros((N, T_STEPS, 2), dtype=np.float32)     # (true - nom) in meters (via fitted px -> camera aligned!)
    tg_film1_all30 = np.zeros((N,), dtype=bool)
    tg_film1_peak_m = np.full((N,), np.nan, dtype=np.float32)
    tg_film1_mean_m = np.full((N,), np.nan, dtype=np.float32)
    tg_film1_first_fail_t = np.zeros((N,), dtype=np.float32)
    tg_film2_ok = np.zeros((N,), dtype=bool)
    tg_film2_uv = np.zeros((N, T_STEPS, 2), dtype=np.float32)
    tg_film2_all30 = np.zeros((N,), dtype=bool)
    tg_film2_peak_m = np.full((N,), np.nan, dtype=np.float32)
    tg_film2_mean_m = np.full((N,), np.nan, dtype=np.float32)
    tg_film2_fit_ms = np.zeros((N,), dtype=np.float32)

    meta_courses = []
    row_i = 0
    for c_idx, s in enumerate(seeds):
        obs = obs_by_seed[s]
        tgt = tgt_by_seed[s]
        js = js_by_seed[s]
        fit_ok = bool(js["fit_ok"])
        second_ok = bool(js.get("second_fit_ok", False))
        cm = js.get("course_meta", {})
        meta_courses.append({
            "course_idx": c_idx,
            "seed": s,
            "regime": obs["regime"],
            "layout_fp": obs["layout_fp"],
            "n_planks": obs["n_planks_geom"],
            "fps": obs["fps"],
            "fit_ok": fit_ok,
            "fail_reason": js.get("fail_reason"),
            "second_fit_ok": second_ok,
            "second_fail_reason": js.get("second_fail_reason"),
            "fit_ms": round(float(js.get("fit_ms", 0.0)), 2),
            "second_fit_ms": round(float(js.get("second_fit_ms", 0.0)), 2),
            "fit_off_px": round(float(cm.get("fit_off_px", -1.0)), 3) if fit_ok else None,
            "scale_ratio": round(float(cm["px"] / tgt["scale"]), 4) if fit_ok else None,
        })

        for q_i in range(6):
            qt = tgt["queries"][q_i]
            in_course_idx[row_i] = c_idx
            in_query_kind[row_i] = 0 if qt["kind"] == "start" else 1
            in_fit_ok[row_i] = fit_ok
            tg_uv_true[row_i] = np.array(qt["uv_true"], dtype=np.float32)
            tg_vis[row_i] = np.array(qt["vis_true"], dtype=bool)
            tg_scale[row_i] = float(tgt["scale"])
            in_fit_ms[row_i] = float(js.get("fit_ms", 0.0))
            tg_film2_fit_ms[row_i] = float(js.get("second_fit_ms", 0.0))

            if fit_ok:
                jq = js["queries"][q_i]
                if jq["ok"]:
                    in_query_ok[row_i] = True
                    in_query_ms[row_i] = float(jq.get("query_ms", 0.0))
                    px = float(cm["px"])
                    in_px_est[row_i] = px
                    in_view[row_i] = [cm["view_x"], cm["view_y"], cm["view_high"]]
                    in_start_m[row_i] = jq["start_m"]

                    f1 = jq["film1"]
                    nom_uv = np.array(f1["uv"], dtype=np.float32)
                    nom_xy_abs = np.array(f1["xy"], dtype=np.float32)
                    nom_xy = nom_xy_abs - nom_xy_abs[0:1]  # relative to query start (m)
                    vxy = np.zeros_like(nom_xy)
                    vxy[1:] = (nom_xy[1:] - nom_xy[:-1]) * T_HZ
                    vxy[0] = vxy[1]

                    in_nom_uv[row_i] = nom_uv
                    in_nom_xy[row_i] = nom_xy
                    in_nom_vxy[row_i] = np.clip(vxy, -20.0, 20.0)
                    in_ens_spread[row_i] = np.array(f1["ens_spread"], dtype=np.float32)
                    in_ens_mean_dxy[row_i] = np.array(f1["ens_mean_dxy"], dtype=np.float32)
                    in_contact_feats[row_i] = np.array(f1["contact_feats"], dtype=np.float32)
                    in_sure_t[row_i] = float(f1["sure_t"])
                    in_sure_empty[row_i] = bool(f1["sure_empty_ens"])
                    in_raw_sure_t[row_i] = float(f1["raw_sure_t"])
                    in_raw_sure_inf[row_i] = bool(f1["raw_sure_inf"])
                    in_nom_hit_untouched[row_i] = bool(f1["nom_hit_untouched"])
                    in_nom_hit_tip[row_i] = bool(f1["nom_hit_tip"])
                    in_nom_first_hit_t[row_i] = float(f1["nom_first_hit_t"])

                    # Course scalars (strictly observable!)
                    in_course_scalars[row_i] = [
                        obs["size"],
                        1.0 if obs["inside"] == "hollow" else 0.0,
                        obs["fps"] / 120.0,
                        cm["fit_off_px"],
                        cm["fit_off_m"],
                        cm["demo1_res_rms_m"],
                        float(cm["n_ways"]) / 14.0,
                        float(cm["n_surfaces_fit"]),
                        float(cm["n_surfaces_added"]),
                        float(cm["lost_clicks"]),
                        cm["turn"],
                        cm["cam_tilt"],
                        cm["bite"],
                        cm["grip_est"],
                        cm["px"] / 500.0,
                    ]
                    iv = jq["interv"]
                    in_interv[row_i] = [
                        float(iv["is_moved"]),
                        float(iv["delta_s_m"]),
                        float(iv["move_dx_m"]),
                        float(iv["move_dy_m"]),
                        float(iv["move_dtheta"]),
                    ]
                    in_demo1_seq[row_i] = np.array(cm["demo1_seq"], dtype=np.float32)
                    sf, sm = encode_surface_tokens(jq["surfaces"], jq["start_m"])
                    in_surf_feats[row_i] = sf
                    in_surf_mask[row_i] = sm

                    # Score Film 1 analytical prediction against MuJoCo truth
                    sc1 = score_uv_path(nom_uv, tg_uv_true[row_i], tg_vis[row_i], float(tgt["scale"]))
                    tg_film1_all30[row_i] = sc1["all_30mm"]
                    tg_film1_peak_m[row_i] = sc1["peak_m"]
                    tg_film1_mean_m[row_i] = sc1["mean_m"]
                    tg_film1_first_fail_t[row_i] = sc1["first_fail_t"]

                    # Training residual target in fitted meters:
                    # converting predicted dxy_m back to pixels uses fitted px:
                    # u_hat = u_nom + dx_m * px, v_hat = v_nom - dy_m * px
                    tg_res_xy_m[row_i, :, 0] = (tg_uv_true[row_i, :, 0] - nom_uv[:, 0]) / px
                    tg_res_xy_m[row_i, :, 1] = -(tg_uv_true[row_i, :, 1] - nom_uv[:, 1]) / px

                    # Film 2 (halfway) safe fallback
                    if jq["film2_uv"] is not None:
                        uv2 = np.array(jq["film2_uv"], dtype=np.float32)
                        sc2 = score_uv_path(uv2, tg_uv_true[row_i], tg_vis[row_i], float(tgt["scale"]))
                        tg_film2_ok[row_i] = True
                        tg_film2_uv[row_i] = uv2
                        tg_film2_all30[row_i] = sc2["all_30mm"]
                        tg_film2_peak_m[row_i] = sc2["peak_m"]
                        tg_film2_mean_m[row_i] = sc2["mean_m"]
                    else:
                        # Safe fallback preserves Film 1 forecast when second-film fusion fails!
                        tg_film2_ok[row_i] = False
                        tg_film2_uv[row_i] = nom_uv
                        tg_film2_all30[row_i] = sc1["all_30mm"]
                        tg_film2_peak_m[row_i] = sc1["peak_m"]
                        tg_film2_mean_m[row_i] = sc1["mean_m"]
            row_i += 1

    inputs_path = os.path.join(out_dir, "inputs.npz")
    targets_path = os.path.join(out_dir, "targets.npz")
    meta_path = os.path.join(out_dir, "meta.json")

    np.savez_compressed(
        inputs_path,
        course_idx=in_course_idx,
        query_kind=in_query_kind,
        fit_ok=in_fit_ok,
        query_ok=in_query_ok,
        course_scalars=in_course_scalars,
        interv=in_interv,
        demo1_seq=in_demo1_seq,
        surf_feats=in_surf_feats,
        surf_mask=in_surf_mask,
        nom_xy=in_nom_xy,
        nom_uv=in_nom_uv,
        nom_vxy=in_nom_vxy,
        ens_spread=in_ens_spread,
        ens_mean_dxy=in_ens_mean_dxy,
        contact_feats=in_contact_feats,
        px_est=in_px_est,
        view=in_view,
        start_m=in_start_m,
        sure_t=in_sure_t,
        sure_empty=in_sure_empty,
        raw_sure_t=in_raw_sure_t,
        raw_sure_inf=in_raw_sure_inf,
        nom_hit_untouched=in_nom_hit_untouched,
        nom_hit_tip=in_nom_hit_tip,
        nom_first_hit_t=in_nom_first_hit_t,
        fit_ms=in_fit_ms,
        query_ms=in_query_ms,
    )
    np.savez_compressed(
        targets_path,
        uv_true=tg_uv_true,
        vis=tg_vis,
        scale=tg_scale,
        res_xy_m=tg_res_xy_m,
        film1_all30=tg_film1_all30,
        film1_peak_m=tg_film1_peak_m,
        film1_mean_m=tg_film1_mean_m,
        film1_first_fail_t=tg_film1_first_fail_t,
        film2_ok=tg_film2_ok,
        film2_uv=tg_film2_uv,
        film2_all30=tg_film2_all30,
        film2_peak_m=tg_film2_peak_m,
        film2_mean_m=tg_film2_mean_m,
        film2_fit_ms=tg_film2_fit_ms,
    )

    # Compute summary diagnostics
    n_fit_ok = sum(1 for c in meta_courses if c["fit_ok"])
    n_sec_ok = sum(1 for c in meta_courses if c["second_fit_ok"])
    ok_q = in_query_ok
    f1_all = float(tg_film1_all30.mean())
    f2_all = float(tg_film2_all30.mean())
    f1_start = float(tg_film1_all30[in_query_kind == 0].mean())
    f1_moved = float(tg_film1_all30[in_query_kind == 1].mean())
    f2_start = float(tg_film2_all30[in_query_kind == 0].mean())
    f2_moved = float(tg_film2_all30[in_query_kind == 1].mean())
    cond_f1 = float(tg_film1_all30[ok_q].mean()) if ok_q.any() else 0.0
    untouched_q = ok_q & in_nom_hit_untouched
    touched_q = ok_q & (~in_nom_hit_untouched)

    # Pre-contact vs post-contact error analysis on answered queries
    pre_errs, post_errs = [], []
    for i in np.flatnonzero(ok_q):
        err = np.hypot(in_nom_uv[i, :, 0] - tg_uv_true[i, :, 0], in_nom_uv[i, :, 1] - tg_uv_true[i, :, 1]) / tg_scale[i]
        vis = tg_vis[i]
        t_hit = in_nom_first_hit_t[i]
        pre = vis & (T_GRID < t_hit)
        post = vis & (T_GRID >= t_hit)
        if pre.any():
            pre_errs.append(float(err[pre].max()))
        if post.any():
            post_errs.append(float(err[post].max()))

    summary = {
        "split": split_name,
        "regime": regime,
        "start_seed": start_seed,
        "n_courses": n_courses,
        "n_queries": N,
        "sim_wall_s": round(t_sim, 2),
        "js_wall_s": round(t_js, 2),
        "fit_ok_courses": n_fit_ok,
        "second_fit_ok_courses": n_sec_ok,
        "answered_queries": int(ok_q.sum()),
        "film1_all_30mm": round(f1_all, 4),
        "film1_start_30mm": round(f1_start, 4),
        "film1_moved_30mm": round(f1_moved, 4),
        "film1_cond_30mm": round(cond_f1, 4),
        "film2_all_30mm": round(f2_all, 4),
        "film2_start_30mm": round(f2_start, 4),
        "film2_moved_30mm": round(f2_moved, 4),
        "film1_touched_30mm": round(float(tg_film1_all30[touched_q].mean()), 4) if touched_q.any() else None,
        "film1_untouched_30mm": round(float(tg_film1_all30[untouched_q].mean()), 4) if untouched_q.any() else None,
        "n_untouched_q": int(untouched_q.sum()),
        "med_pre_contact_peak_mm": round(float(np.median(pre_errs) * 1000), 2) if pre_errs else None,
        "med_post_contact_peak_mm": round(float(np.median(post_errs) * 1000), 2) if post_errs else None,
        "p90_post_contact_peak_mm": round(float(np.percentile(post_errs, 90) * 1000), 2) if post_errs else None,
        "inputs_sha256": sha256_file(inputs_path),
        "targets_sha256": sha256_file(targets_path),
        "inputs_mb": round(os.path.getsize(inputs_path) / 1e6, 2),
        "targets_mb": round(os.path.getsize(targets_path) / 1e6, 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "courses": meta_courses}, f, indent=2)

    print(
        f"[{split_name}] {n_courses} courses ({N} queries) | sim={t_sim:.1f}s js={t_js:.1f}s | "
        f"fit_ok={n_fit_ok}/{n_courses} sec_ok={n_sec_ok}/{n_courses} | "
        f"Film1 all30={f1_all*100:.1f}% (start={f1_start*100:.1f}% moved={f1_moved*100:.1f}%) | "
        f"Film2 all30={f2_all*100:.1f}% (+{(f2_all-f1_all)*100:.1f}pp) | "
        f"touched={summary['film1_touched_30mm']} untouched={summary['film1_untouched_30mm']} (n={summary['n_untouched_q']}) | "
        f"pre_peak_med={summary['med_pre_contact_peak_mm']}mm post_peak_med={summary['med_post_contact_peak_mm']}mm"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["smoke", "train", "dev_id", "cal", "dev_ood", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="Override course count for quick tests")
    ap.add_argument("--sim-workers", type=int, default=6)
    ap.add_argument("--js-workers", type=int, default=4)
    args = ap.parse_args()

    if args.split == "all":
        all_sum = {}
        for sp in ("train", "dev_id", "cal", "dev_ood"):
            s0, n_def, reg = SPLIT_SPECS[sp]
            all_sum[sp] = build_split(sp, s0, args.n or n_def, reg, os.path.join(args.out, sp), args.sim_workers, args.js_workers)
        with open(os.path.join(args.out, "dataset_summary.json"), "w", encoding="utf-8") as f:
            json.dump(all_sum, f, indent=2)
    else:
        s0, n_def, reg = SPLIT_SPECS[args.split]
        build_split(args.split, s0, args.n or n_def, reg, args.out, args.sim_workers, args.js_workers)
