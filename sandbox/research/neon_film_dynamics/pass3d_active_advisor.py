"""Pass 3D: Active Second-Film Release Advisor Experiment on dev_id & dev_ood.

Compares 3 strictly observable strategies for WHERE to drop the ball in Clip 2 (only on
courses flagged by binary_nom_hit_untouched, using candidate fractions {0.20, 0.30, 0.45,
0.50, 0.58, 0.72} strictly disjoint from evaluation start queries {0.35, 0.65, 0.80}!):
  1. fixed_50pct: always drop from 50% halfway up ramp 1
  2. contact_targeted_advisor (1 ms): pick release fraction that hits the counterfactual's
     unobserved surface(s) cleanly inside the camera frame
  3. shipping_tellsMost: Fisher information matrix selector from course-more.js

Evaluates BOTH legacy learnSecond and strict safe_second_fit.mjs dual-clip replay gate!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from sim_courses import SETUP, course_id, course_ood, make_view, render_empty_bg, resample_truth_on_grid, simulate_track

OUT_DIR = os.path.join(HERE, "outputs_v2")
CAND_FRACS = [0.20, 0.30, 0.45, 0.50, 0.58, 0.72]


def gen_course_with_cand_demo2(args):
    seed, regime = args
    c = course_id(seed) if regime == "id" else course_ood(seed)
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
    scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0
    dot = lambda x, z: [round(float(q), 3) for q in see((x, z, 0.0))[0][:2] / 2.0]
    ends = lambda p: [dot(*p["a"]), dot(*p["b"])]

    t1 = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
    pts1 = simulate_track(c, see, t1, track_seed=seed * 10 + 1)
    bg_rgba = render_empty_bg(c, see, half_res=True)

    # Pre-simulate all 6 disjoint candidate Demo-2 release fractions
    demo2_by_frac = {}
    for fi, frac in enumerate(CAND_FRACS):
        t2 = SETUP.run(c, frac * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        demo2_by_frac[str(frac)] = simulate_track(c, see, t2, track_seed=seed * 10 + 20 + fi)

    r_q = np.random.default_rng(seed + 777)
    mid0 = (P[0]["a"][0] + P[0]["b"][0]) / 2.0
    table_click = [round(float(v + r_q.normal(0, 3.0)), 1) for v in dot(mid0, c["floor"])]
    plank_ends = [ends(p) for p in P[:-1]]
    plank_clicks = [[round(float(v + r_q.normal(0, 3.0)), 1) for v in np.mean(pe, 0)] for pe in plank_ends]

    q_obs, q_tgt = [], []
    for qi, sf in enumerate((0.35, 0.65, 0.80)):
        tq = SETUP.run(c, sf * L0, seconds=4.2, dt=1 / 38400, every=1 / 480)
        uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
        q_obs.append({"qid": qi, "kind": "start", "share": sf, "start_px": [round(float(uv_t[0, 0]), 3), round(float(uv_t[0, 1]), 3)]})
        q_tgt.append({"uv_true": uv_t.tolist(), "vis_true": vis_t.tolist()})
    for mi in range(3):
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
        q_obs.append({"qid": 3 + mi, "kind": "moved", "plank_idx": k, "old_ends": ends(P[k]), "new_ends": ends(new_P[k])})
        q_tgt.append({"uv_true": uv_t.tolist(), "vis_true": vis_t.tolist()})

    obs = {
        "seed": seed, "fps": c["fps"], "size": c["size"], "inside": "hollow" if c["inertia"] > 0.5 else "solid",
        "points_demo1": pts1, "demo2_by_frac": demo2_by_frac,
        "plank_ends_for_match": plank_ends, "plank_clicks": plank_clicks, "table_click": table_click,
        "queries": q_obs,
    }
    tgt = {"seed": seed, "scale": scale, "queries": q_tgt}
    return obs, tgt, bg_rgba


def run_chunk(items, tmp_root):
    cdir = tempfile.mkdtemp(prefix="neon_adv_", dir=tmp_root)
    try:
        man = []
        for idx, (o, bg) in enumerate(items):
            of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
            with open(os.path.join(cdir, of), "w", encoding="utf-8") as f: json.dump(o, f)
            with open(os.path.join(cdir, bf), "wb") as f: f.write(bg.tobytes())
            man.append({"id": o["seed"], "obs_file": of, "bg_file": bf})
        with open(os.path.join(cdir, "obs_manifest.json"), "w", encoding="utf-8") as f: json.dump(man, f)
        res = subprocess.run(["node", os.path.join(HERE, "js_active_advisor.mjs"), cdir], capture_output=True, text=True, check=False)
        if res.returncode != 0: raise RuntimeError(res.stderr)
        return json.load(open(os.path.join(cdir, "advisor_out.json"), "r", encoding="utf-8"))
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def run_split(sp: str):
    start_seed, n_courses, regime = SPLIT_SPECS[sp]
    # Only simulate courses that actually have >=1 flagged query in inputs.npz (saves 60% time, identical full-split score!)
    inp = np.load(os.path.join(HERE, "data", sp, "inputs.npz"))
    tgt_np = np.load(os.path.join(HERE, "data", sp, "targets.npz"))
    flagged_courses = sorted(set(int(inp["course_idx"][i]) for i in range(len(inp["query_ok"])) if inp["query_ok"][i] and inp["nom_hit_untouched"][i]))
    flagged_seeds = [start_seed + ci for ci in flagged_courses]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        sim_out = list(pool.map(gen_course_with_cand_demo2, [(s, regime) for s in flagged_seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    cs = max(1, math.ceil(len(flagged_seeds) / 8))
    chunks = [[(obs_by[s], bg_by[s]) for s in flagged_seeds[i:i + cs]] for i in range(0, len(flagged_seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_adv_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for ch in pool.map(lambda ch: run_chunk(ch, tmp_root), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    # Build full 480-query pass vectors (unflagged queries keep f1_all30!)
    N = n_courses * 6
    base_f1 = tgt_np["film1_all30"].astype(bool).copy()
    vecs = {k: base_f1.copy() for k in ("f1", "fixed50_leg", "fixed50_str", "adv_leg", "adv_str", "tm_leg", "tm_str")}
    adv_ms_list, tm_ms_list, sample_advices = [], [], []
    diff_adv_from_50 = 0

    for ci, s in zip(flagged_courses, flagged_seeds):
        js = js_by[s]
        t = tgt_by[s]
        sc = float(t["scale"])
        if not js.get("fit_ok") or not js.get("any_flagged"):
            continue
        adv_ms_list.append(js["adv_ms"])
        tm_ms_list.append(js["tm_ms"])
        if js["adv_frac"] != 0.50:
            diff_adv_from_50 += 1
        if len(sample_advices) < 5:
            sample_advices.append({"seed": s, "advice": js["advice_text"], "adv_frac": js["adv_frac"], "tm_frac": js["tm_frac"]})

        for qi in range(6):
            gi = ci * 6 + qi
            jq = js["queries"][qi]
            if not jq.get("ok"):
                continue
            uv_t = np.array(t["queries"][qi]["uv_true"], float)
            vis = np.array(t["queries"][qi]["vis_true"], bool)
            p1 = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
            vecs["f1"][gi] = p1
            if not jq["nom_hit_untouched"]:
                for k in ("fixed50_leg", "fixed50_str", "adv_leg", "adv_str", "tm_leg", "tm_str"):
                    vecs[k][gi] = p1
                continue
            for key, src_key, uv_key in [
                ("fixed50_leg", "f2_50", "uvs_leg"), ("fixed50_str", "f2_50", "uvs_str"),
                ("adv_leg", "f2_adv", "uvs_leg"), ("adv_str", "f2_adv", "uvs_str"),
                ("tm_leg", "f2_tm", "uvs_leg"), ("tm_str", "f2_tm", "uvs_str"),
            ]:
                uvs = js[src_key][uv_key]
                if uvs is not None and uvs[qi] is not None:
                    vecs[key][gi] = score_uv_path(np.array(uvs[qi], float), uv_t, vis, sc)["all_30mm"]
                else:
                    vecs[key][gi] = p1

    # Course-clustered bootstrap CI: adv_str vs fixed50_str
    cidx = np.arange(N) // 6
    rng = np.random.default_rng(2026)
    def boot_ci(a, b):
        dc = np.array([(a[cidx == c].sum() - b[cidx == c].sum()) / N for c in range(n_courses)])
        bs = [float(dc[rng.integers(0, n_courses, size=n_courses)].sum()) for _ in range(4000)]
        return {"diff_pp": round(float((a.mean() - b.mean()) * 100.0), 2),
                "ci95_pp": [round(float(np.percentile(bs, 2.5) * 100.0), 2), round(float(np.percentile(bs, 97.5) * 100.0), 2)]}

    out = {
        "split": sp, "n_courses": n_courses, "flagged_courses": len(flagged_courses),
        "adv_chose_non50_courses": diff_adv_from_50,
        "adv_med_ms": round(float(np.median(adv_ms_list)), 2) if adv_ms_list else 0.0,
        "tm_med_ms": round(float(np.median(tm_ms_list)), 1) if tm_ms_list else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
        "results": {k: {"correct": int(v.sum()), "all30": round(float(v.mean()), 4),
                        "rescued": int(((~vecs["f1"]) & v).sum()), "broken": int((vecs["f1"] & (~v)).sum())}
                    for k, v in vecs.items()},
        "adv_str_vs_fixed50_str": boot_ci(vecs["adv_str"], vecs["fixed50_str"]),
        "adv_leg_vs_fixed50_leg": boot_ci(vecs["adv_leg"], vecs["fixed50_leg"]),
        "tm_str_vs_fixed50_str": boot_ci(vecs["tm_str"], vecs["fixed50_str"]),
        "sample_advices": sample_advices,
    }
    return out


def main():
    out = {}
    for sp in ("dev_id", "dev_ood"):
        r = run_split(sp)
        out[sp] = r
        print(f"\n=== PASS 3D ACTIVE SECOND-FILM ADVISOR: {sp} (flagged={r['flagged_courses']}/80c, non50={r['adv_chose_non50_courses']}, adv={r['adv_med_ms']:.1f}ms vs tellsMost={r['tm_med_ms']:.0f}ms) ===", flush=True)
        for k, v in r["results"].items():
            print(f"  {k:14s}: {v['correct']:3d}/480 ({v['all30']*100:5.1f}%) | +{v['rescued']}/-{v['broken']}", flush=True)
        print(f"  adv_str vs fixed50_str: {r['adv_str_vs_fixed50_str']} | tm_str vs fixed50_str: {r['tm_str_vs_fixed50_str']}", flush=True)
    with open(os.path.join(OUT_DIR, "pass3d_active_advisor.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
