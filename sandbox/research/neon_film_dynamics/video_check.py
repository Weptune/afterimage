"""Paired real H.264 video + shipping readFilm() tracker check on 12 dev_id courses (60000..60011).

Renders actual H.264 MP4 clips via ffmpeg, decodes and tracks them through shipping
sandbox/mcp/film.mjs (readFilm + track.js), runs frozen js_adapter.mjs, and evaluates
all trained checkpoints + baselines on real-tracker outputs (zero video cache kept after run).
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_courses import SETUP, course_id, make_view, render_h264_clip, resample_truth_on_grid, T_GRID
from build_dataset import encode_surface_tokens, score_uv_path, MAX_SURFACES, SURF_FEAT_DIM, DEMO_SEQ_LEN, DEMO_FEAT_DIM, CONTACT_FEAT_DIM, COURSE_SCALAR_DIM, INTERV_DIM, T_STEPS, T_HZ
from models import AnalyticalResidualLinear, FilmDynamicsNet, TrainNorm, fit_platt_1d
from train_and_eval import compute_risk_metrics, compute_trajectory_metrics, infer_neural, load_split


JS_TRACK_RUNNER = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { readFilm } from '../../mcp/film.mjs'
const [dir] = process.argv.slice(2)
const items = JSON.parse(readFileSync(`${dir}/video_manifest.json`, 'utf8'))
for (const it of items) {
  const f1 = await readFilm(`${dir}/${it.mp4_1}`)
  const f2 = await readFilm(`${dir}/${it.mp4_2}`)
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  obs.points_demo1 = f1.points
  obs.points_demo2 = f2.points
  obs.fps = f1.fps
  writeFileSync(`${dir}/${it.obs_file}`, JSON.stringify(obs))
  writeFileSync(`${dir}/${it.bg_file}`, Buffer.from(f1.empty))
}
console.log(`readFilm tracked ${items.length} H.264 course pairs`)
"""


def run_video_check(data_root: str, out_dir: str, n_courses: int = 12):
    seeds = list(range(60000, 60000 + n_courses))
    tmp_dir = tempfile.mkdtemp(prefix="neon_h264_")
    js_track_path = os.path.join(HERE, "_tmp_video_track.mjs")
    t0 = time.perf_counter()
    try:
        with open(js_track_path, "w", encoding="utf-8") as f:
            f.write(JS_TRACK_RUNNER)

        vid_manifest = []
        obs_manifest = []
        tgts = {}
        for idx, seed in enumerate(seeds):
            c = course_id(seed)
            see = make_view(c)
            P = c["planks"]
            L0 = math.dist(P[0]["a"], P[0]["b"])
            share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
            scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
            dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
            ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

            t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            t2 = SETUP.run(c, 0.50 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
            mp4_1 = f"c{idx}_1.mp4"
            mp4_2 = f"c{idx}_2.mp4"
            render_h264_clip(os.path.join(tmp_dir, mp4_1), c, see, t1, clip_seed=seed * 10 + 1)
            render_h264_clip(os.path.join(tmp_dir, mp4_2), c, see, t2, clip_seed=seed * 10 + 2)

            r_q = np.random.default_rng(seed + 777)
            mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
            table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
            plank_ends = [ends(p) for p in P[:-1]]
            plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

            q_obs, q_tgt = [], []
            for q_idx, s_frac in enumerate((0.35, 0.65, 0.80)):
                tq = SETUP.run(c, s_frac * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
                uv_t, vis_t, t_end = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": q_idx, "kind": "start", "share": s_frac, "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
                q_tgt.append({"qid": q_idx, "kind": "start", "uv_true": uv_t, "vis_true": vis_t})
            for m_idx in range(3):
                k = int(r_q.integers(0, len(P) - 1))
                a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
                m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
                d_vec = (b_arr - a_arr) / 2.0
                w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
                d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang), d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
                if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]):
                    d_rot[1] = -0.05 * abs(d_rot[0])
                new_P = [dict(p) for p in P]
                new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
                tq = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
                uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
                q_obs.append({"qid": 3 + m_idx, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
                q_tgt.append({"qid": 3 + m_idx, "kind": "moved", "uv_true": uv_t, "vis_true": vis_t})

            obs_f = f"obs_{idx}.json"
            bg_f = f"bg_{idx}.raw"
            obs_pkg = {
                "seed": seed, "regime": "video_h264", "fps": c["fps"], "size": c["size"],
                "inside": "hollow" if c["inertia"] > 0.5 else "solid", "n_planks_geom": len(P) - 1,
                "points_demo1": [], "points_demo2": [], "plank_ends_for_match": plank_ends,
                "plank_clicks": plank_clicks, "table_click": table_click, "queries": q_obs,
            }
            with open(os.path.join(tmp_dir, obs_f), "w", encoding="utf-8") as f:
                json.dump(obs_pkg, f)
            vid_manifest.append({"id": seed, "mp4_1": mp4_1, "mp4_2": mp4_2, "obs_file": obs_f, "bg_file": bg_f})
            obs_manifest.append({"id": seed, "obs_file": obs_f, "bg_file": bg_f})
            tgts[seed] = {"scale": scale, "queries": q_tgt}

        with open(os.path.join(tmp_dir, "video_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(vid_manifest, f)
        with open(os.path.join(tmp_dir, "obs_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(obs_manifest, f)

        # Decode H.264 and track via shipping mcp/film.mjs readFilm()
        t_trk = time.perf_counter()
        p1 = subprocess.run(["node", js_track_path, tmp_dir], capture_output=True, text=True)
        if p1.returncode != 0:
            raise RuntimeError(f"readFilm runner failed: {p1.stderr}\n{p1.stdout}")
        track_s = time.perf_counter() - t_trk

        # Run frozen js_adapter.mjs on the real-tracker outputs
        t_js = time.perf_counter()
        p2 = subprocess.run(["node", os.path.join(HERE, "js_adapter.mjs"), tmp_dir], capture_output=True, text=True)
        if p2.returncode != 0:
            raise RuntimeError(f"js_adapter failed: {p2.stderr}\n{p2.stdout}")
        js_s = time.perf_counter() - t_js
        js_rows = {r["id"]: r for r in json.load(open(os.path.join(tmp_dir, "js_out.json"), "r", encoding="utf-8"))}

        # Pack into inputs/targets matching train_and_eval schema
        N = n_courses * 6
        inp = {
            "course_idx": np.zeros(N, np.int32),
            "query_kind": np.zeros(N, np.int32),
            "fit_ok": np.zeros(N, bool),
            "query_ok": np.zeros(N, bool),
            "course_scalars": np.zeros((N, COURSE_SCALAR_DIM), np.float32),
            "interv": np.zeros((N, INTERV_DIM), np.float32),
            "demo1_seq": np.zeros((N, DEMO_SEQ_LEN, DEMO_FEAT_DIM), np.float32),
            "surf_feats": np.zeros((N, MAX_SURFACES, SURF_FEAT_DIM), np.float32),
            "surf_mask": np.zeros((N, MAX_SURFACES), bool),
            "nom_xy": np.zeros((N, T_STEPS, 2), np.float32),
            "nom_uv": np.zeros((N, T_STEPS, 2), np.float32),
            "nom_vxy": np.zeros((N, T_STEPS, 2), np.float32),
            "ens_spread": np.zeros((N, T_STEPS), np.float32),
            "ens_mean_dxy": np.zeros((N, T_STEPS, 2), np.float32),
            "contact_feats": np.zeros((N, T_STEPS, CONTACT_FEAT_DIM), np.float32),
            "px_est": np.zeros(N, np.float32),
            "sure_t": np.zeros(N, np.float32),
            "sure_empty": np.zeros(N, bool),
            "nom_hit_untouched": np.zeros(N, bool),
            "nom_hit_tip": np.zeros(N, bool),
            "nom_first_hit_t": np.zeros(N, np.float32),
        }
        tgt = {
            "uv_true": np.zeros((N, T_STEPS, 2), np.float32),
            "vis": np.zeros((N, T_STEPS), bool),
            "scale": np.zeros(N, np.float32),
            "film1_all30": np.zeros(N, bool),
            "film2_all30": np.zeros(N, bool),
        }

        row_i = 0
        n_fit_ok = 0
        n_sec_ok = 0
        for c_idx, seed in enumerate(seeds):
            obs = json.load(open(os.path.join(tmp_dir, f"obs_{c_idx}.json"), "r", encoding="utf-8"))
            js = js_rows[seed]
            fit_ok = bool(js["fit_ok"])
            n_fit_ok += int(fit_ok)
            n_sec_ok += int(bool(js.get("second_fit_ok", False)))
            cm = js.get("course_meta", {})
            for q_i in range(6):
                qt = tgts[seed]["queries"][q_i]
                inp["course_idx"][row_i] = c_idx
                inp["query_kind"][row_i] = 0 if qt["kind"] == "start" else 1
                inp["fit_ok"][row_i] = fit_ok
                tgt["uv_true"][row_i] = qt["uv_true"]
                tgt["vis"][row_i] = qt["vis_true"]
                tgt["scale"][row_i] = tgts[seed]["scale"]
                if fit_ok and js["queries"][q_i]["ok"]:
                    jq = js["queries"][q_i]
                    inp["query_ok"][row_i] = True
                    f1 = jq["film1"]
                    nom_uv = np.array(f1["uv"], np.float32)
                    nom_xy = np.array(f1["xy"], np.float32)
                    nom_xy = nom_xy - nom_xy[0:1]
                    vxy = np.zeros_like(nom_xy); vxy[1:] = (nom_xy[1:] - nom_xy[:-1]) * T_HZ; vxy[0] = vxy[1]
                    inp["nom_uv"][row_i] = nom_uv
                    inp["nom_xy"][row_i] = nom_xy
                    inp["nom_vxy"][row_i] = np.clip(vxy, -20, 20)
                    inp["ens_spread"][row_i] = np.array(f1["ens_spread"], np.float32)
                    inp["ens_mean_dxy"][row_i] = np.array(f1["ens_mean_dxy"], np.float32)
                    inp["contact_feats"][row_i] = np.array(f1["contact_feats"], np.float32)
                    inp["px_est"][row_i] = cm["px"]
                    inp["sure_t"][row_i] = f1["sure_t"]
                    inp["sure_empty"][row_i] = f1["sure_empty_ens"]
                    inp["nom_hit_untouched"][row_i] = f1["nom_hit_untouched"]
                    inp["nom_hit_tip"][row_i] = f1["nom_hit_tip"]
                    inp["nom_first_hit_t"][row_i] = f1["nom_first_hit_t"]
                    inp["course_scalars"][row_i] = [
                        obs["size"], 1.0 if obs["inside"] == "hollow" else 0.0, obs["fps"] / 120.0,
                        cm["fit_off_px"], cm["fit_off_m"], cm["demo1_res_rms_m"], float(cm["n_ways"]) / 14.0,
                        float(cm["n_surfaces_fit"]), float(cm["n_surfaces_added"]), float(cm["lost_clicks"]),
                        cm["turn"], cm["cam_tilt"], cm["bite"], cm["grip_est"], cm["px"] / 500.0,
                    ]
                    iv = jq["interv"]
                    inp["interv"][row_i] = [iv["is_moved"], iv["delta_s_m"], iv["move_dx_m"], iv["move_dy_m"], iv["move_dtheta"]]
                    inp["demo1_seq"][row_i] = np.array(cm["demo1_seq"], np.float32)
                    sf, sm = encode_surface_tokens(jq["surfaces"], jq["start_m"])
                    inp["surf_feats"][row_i] = sf; inp["surf_mask"][row_i] = sm
                    sc1 = score_uv_path(nom_uv, qt["uv_true"], qt["vis_true"], tgts[seed]["scale"])
                    tgt["film1_all30"][row_i] = sc1["all_30mm"]
                    if jq["film2_uv"] is not None:
                        sc2 = score_uv_path(np.array(jq["film2_uv"], np.float32), qt["uv_true"], qt["vis_true"], tgts[seed]["scale"])
                        tgt["film2_all30"][row_i] = sc2["all_30mm"]
                    else:
                        tgt["film2_all30"][row_i] = sc1["all_30mm"]
                row_i += 1

        # Load trained checkpoints & refit linear baseline from train/cal
        inp_tr, tgt_tr, _ = load_split(os.path.join(data_root, "train"))
        inp_cal, tgt_cal, _ = load_split(os.path.join(data_root, "cal"))
        lin = AnalyticalResidualLinear(alpha=150.0).fit(inp_tr, tgt_tr, inp_cal, tgt_cal)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        s_an, _ = compute_trajectory_metrics(inp["nom_uv"], inp, tgt)
        p_lin = lin.predict(inp)
        s_lin, _ = compute_trajectory_metrics(p_lin["uv_pred"], inp, tgt)

        ckpt_dir = os.path.join(out_dir, "checkpoints")
        mode_summary = {}
        for mode in ("direct", "physics_residual"):
            uvs = []
            for sd in (11, 22, 33):
                c = torch.load(os.path.join(ckpt_dir, f"{mode}_s{sd}.pt"), map_location="cpu", weights_only=False)
                net = FilmDynamicsNet(mode).to(device).eval()
                net.load_state_dict(c["state_dict"])
                norm = TrainNorm.from_state_dict(c["norm"])
                uvs.append(infer_neural(net, inp, norm, device)["uv_pred"])
            sm, _ = compute_trajectory_metrics(np.mean(uvs, axis=0), inp, tgt)
            mode_summary[mode] = sm

        out = {
            "n_courses": n_courses,
            "seeds": seeds,
            "fit_ok_courses": n_fit_ok,
            "second_fit_ok_courses": n_sec_ok,
            "film2_all30_rate": float(tgt["film2_all30"].mean()),
            "total_wall_s": round(time.perf_counter() - t0, 2),
            "readfilm_track_s": round(track_s, 2),
            "js_fit_s": round(js_s, 2),
            "analytical_frozen": s_an,
            "analytical_residual_linear": s_lin,
            "direct_ensemble": mode_summary["direct"],
            "physics_residual_ensemble": mode_summary["physics_residual"],
        }
        out_path = os.path.join(out_dir, "video_h264_check.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[H.264 real-tracker check] {n_courses} courses | fit_ok={n_fit_ok}/{n_courses} sec_ok={n_sec_ok}/{n_courses}")
        print(f"  analytical_frozen:   all30={s_an['all30_rate']*100:.1f}% pk_med={s_an['peak_med_mm']:.1f}mm")
        print(f"  linear_residual:     all30={s_lin['all30_rate']*100:.1f}% pk_med={s_lin['peak_med_mm']:.1f}mm")
        print(f"  direct_ensemble:     all30={mode_summary['direct']['all30_rate']*100:.1f}% pk_med={mode_summary['direct']['peak_med_mm']:.1f}mm")
        print(f"  physics_res_ens:     all30={mode_summary['physics_residual']['all30_rate']*100:.1f}% pk_med={mode_summary['physics_residual']['peak_med_mm']:.1f}mm")
        print(f"  always_two_halfway:  all30={out['film2_all30_rate']*100:.1f}%")
    finally:
        if os.path.exists(js_track_path):
            os.remove(js_track_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    run_video_check(args.data, args.out, args.n)
