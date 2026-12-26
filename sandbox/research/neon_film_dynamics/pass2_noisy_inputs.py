"""Pass 2 Noisy-User-Input Ablation (on dev_id, 80 courses / 480 queries).

Measures realistic user-input sensitivity when:
  - start click position has N(0, 3.0 px) noise (instead of exact projected ball center),
  - moved-plank target endpoints have N(0, 4.0 px) drag/placement noise,
  - plank-matching reference points use the noisy user click (not exact true plank midpoint!).
Compares clean vs noisy inputs for always_one, always_two, and binary_nom_hit_untouched.
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, run_js_chunk, score_uv_path
from sim_courses import generate_one_course

OUT_DIR = os.path.join(HERE, "outputs_v2")


def perturb_obs_user_inputs(obs: dict, noise_seed: int, start_sigma_px: float = 3.0, move_sigma_px: float = 4.0, match_sigma_px: float = 4.0) -> dict:
    rng = np.random.default_rng(noise_seed)
    noisy = json.loads(json.dumps(obs))
    # Perturb plank_ends_for_match so matching relies on noisy user click/drag instead of exact projected endpoints
    new_match = []
    for a, b in noisy["plank_ends_for_match"]:
        da = rng.normal(0.0, match_sigma_px, 2)
        db = rng.normal(0.0, match_sigma_px, 2)
        new_match.append([[round(a[0] + float(da[0]), 2), round(a[1] + float(da[1]), 2)],
                          [round(b[0] + float(db[0]), 2), round(b[1] + float(db[1]), 2)]])
    noisy["plank_ends_for_match"] = new_match

    for q in noisy["queries"]:
        if q["kind"] == "start":
            ds = rng.normal(0.0, start_sigma_px, 2)
            q["start_px"] = [round(q["start_px"][0] + float(ds[0]), 2), round(q["start_px"][1] + float(ds[1]), 2)]
        else:
            # Perturb new_ends (user dragging plank to noisy pixel target)
            dm = rng.normal(0.0, move_sigma_px, 2)
            dang = float(rng.normal(0.0, math.radians(1.5)))
            a, b = np.array(q["new_ends"][0], float), np.array(q["new_ends"][1], float)
            mid = 0.5 * (a + b) + dm
            d = 0.5 * (b - a)
            ca, sa = math.cos(dang), math.sin(dang)
            dr = np.array([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca])
            q["new_ends"] = [[round(float(mid[0] - dr[0]), 2), round(float(mid[1] - dr[1]), 2)],
                             [round(float(mid[0] + dr[0]), 2), round(float(mid[1] + dr[1]), 2)]]
    return noisy


def main():
    t0 = time.perf_counter()
    start_seed, n_courses, regime = SPLIT_SPECS["dev_id"]
    seeds = list(range(start_seed, start_seed + n_courses))
    with ProcessPoolExecutor(max_workers=6) as pool:
        sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))

    noisy_pairs = [(perturb_obs_user_inputs(obs, obs["seed"] + 424242), bg) for obs, tgt, bg in sim_out]
    tgt_by = {obs["seed"]: tgt for obs, tgt, bg in sim_out}

    chunk_size = max(1, math.ceil(len(seeds) / 8))
    chunks = [noisy_pairs[i:i + chunk_size] for i in range(0, len(seeds), chunk_size)]
    tmp_root = os.path.join(OUT_DIR, "_tmp_noisy_js")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            js_chunks = list(pool.map(lambda ch: run_js_chunk(ch, tmp_root), chunks))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {row["id"]: row for ch in js_chunks for row in ch}

    # Score against TRUE counterfactuals (note: start/move noise shifts user intent slightly relative to clean truth)
    N = n_courses * 6
    f1_ok = np.zeros(N, bool)
    f2_ok = np.zeros(N, bool)
    q_ok = np.zeros(N, bool)
    flag = np.zeros(N, bool)
    kind_arr = np.zeros(N, int)
    ri = 0
    for s in seeds:
        js = js_by[s]
        tgt = tgt_by[s]
        sc = float(tgt["scale"])
        for qi in range(6):
            qt = tgt["queries"][qi]
            kind_arr[ri] = 0 if qt["kind"] == "start" else 1
            if js.get("fit_ok") and js["queries"][qi].get("ok"):
                q_ok[ri] = True
                jq = js["queries"][qi]
                uv_t = np.array(qt["uv_true"], float)
                vis = np.array(qt["vis_true"], bool)
                p1 = score_uv_path(np.array(jq["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                p2 = score_uv_path(np.array(jq["film2_uv"], float), uv_t, vis, sc)["all_30mm"] if jq.get("film2_uv") is not None else p1
                f1_ok[ri] = p1
                f2_ok[ri] = p2
                flag[ri] = bool(jq["film1"]["nom_hit_untouched"])
            ri += 1

    bin_ok = np.where(flag, f2_ok, f1_ok)
    res = {
        "split": "dev_id",
        "noise_spec": {"start_sigma_px": 3.0, "move_sigma_px": 4.0, "move_rot_sigma_deg": 1.5, "match_sigma_px": 4.0},
        "answered": int(q_ok.sum()),
        "total": N,
        "always_one": {"correct": int(f1_ok.sum()), "all30": round(float(f1_ok.mean()), 4),
                       "start_all30": round(float(f1_ok[kind_arr == 0].mean()), 4),
                       "moved_all30": round(float(f1_ok[kind_arr == 1].mean()), 4)},
        "always_two": {"correct": int(f2_ok.sum()), "all30": round(float(f2_ok.mean()), 4),
                       "rescued": int(((~f1_ok) & f2_ok).sum()), "broken": int((f1_ok & (~f2_ok)).sum())},
        "binary_nom_hit_untouched": {
            "correct": int(bin_ok.sum()), "all30": round(float(bin_ok.mean()), 4),
            "asked": int(flag.sum()), "saved_second_pct": round(100.0 * (1.0 - flag.mean()), 2),
            "rescued": int((flag & (~f1_ok) & f2_ok).sum()), "broken": int((flag & f1_ok & (~f2_ok)).sum()),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_path = os.path.join(OUT_DIR, "pass2_noisy_inputs.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
