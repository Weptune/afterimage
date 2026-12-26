"""Pass 7C-1 (Priority 3): Disentangled Noisy-Edit Evaluation on `dev_id` (80 courses, 480 queries).

Separates two distinct evaluation questions that Pass 2 / Pass 6D mixed together:
  1. User-Input Estimation Noise (preserved comparator):
     Noisy user click/drag (±3 px start, ±4 px / ±1.5 deg move, ±4 px match) scored against
     the ORIGINAL clean intended MuJoCo trajectory (measures end-to-end UX sensitivity to
     imprecise clicks!).
  2. Deliberate Changed Action (NEW — exact re-simulated MuJoCo truth!):
     Back-projects the EXACT noisy clicked start / rotated plank endpoints onto the 3D y=0
     plane via `unproject_legacy_view_y0`, re-simulates MuJoCo dt=1/38400 for that ACTUAL
     edited action, and scores `always_one`, `always_two`, `binary_untouched`, and
     `two_part_uncertainty (45 mm)` against that TRUE physical outcome!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, run_js_chunk, score_uv_path
from pass2_acquisition import course_bootstrap_ci
from pass2_noisy_inputs import perturb_obs_user_inputs
from sim_controls_v2 import unproject_legacy_view_y0
from sim_courses import SETUP, course_id, generate_one_course, make_view, resample_truth_on_grid

OUT_DIR = os.path.join(HERE, "outputs_v2")
TAU_CAL_M = 0.045


def gen_disentangled_course(seed: int):
    obs_clean, tgt_clean, bg = generate_one_course((seed, "id"))
    obs_noisy = perturb_obs_user_inputs(obs_clean, seed + 424242)

    # Re-simulate exact MuJoCo dt=1/38400 truth for the ACTUAL noisy clicked start & moved plank!
    c = course_id(seed)
    see = make_view(c)
    P = c["planks"]
    L0 = math.dist(P[0]["a"], P[0]["b"])
    share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
    p0a = np.array(P[0]["a"], float)
    p0b = np.array(P[0]["b"], float)
    t0 = (p0b - p0a) / L0
    # Note: SETUP.run(c, s_from_bottom) places the ball at distance s_from_bottom from lower end b toward a!
    # Wait: verify convention against clean q0 share=0.35!
    lower_is_b = p0b[1] <= p0a[1]

    tgt_actual_action = []
    for q in obs_noisy["queries"]:
        if q["kind"] == "start":
            u_s, v_s = q["start_px"]
            x_s, z_s = unproject_legacy_view_y0(c, u_s, v_s)
            # Project onto plank 0 top line (ball center sits at radius R along normal above plank!)
            R = c["size"] / 2.0
            n0 = np.array([-t0[1], t0[0]])
            if n0[1] < 0:
                n0 = -n0
            rel = np.array([x_s, z_s]) - (p0a + R * n0)
            s_from_a = float(np.dot(rel, t0))
            s_from_lower = (L0 - s_from_a) if lower_is_b else s_from_a
            s_from_lower = max(0.02 * L0, min(0.98 * L0, s_from_lower))
            tq = SETUP.run(c, s_from_lower, seconds=4.2, dt=1 / 38400, every=1 / 480)
            uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
            tgt_actual_action.append({"uv_true": uv_t.tolist(), "vis_true": vis_t.tolist(), "kind": "start"})
        else:
            k = int(q["plank_idx"])
            xa, za = unproject_legacy_view_y0(c, q["new_ends"][0][0], q["new_ends"][0][1])
            xb, zb = unproject_legacy_view_y0(c, q["new_ends"][1][0], q["new_ends"][1][1])
            new_P = [dict(p) for p in P]
            new_P[k]["a"] = (xa, za)
            new_P[k]["b"] = (xb, zb)
            tq = SETUP.run(c, share1 * L0, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=new_P)
            uv_t, vis_t, _ = resample_truth_on_grid(see, tq)
            tgt_actual_action.append({"uv_true": uv_t.tolist(), "vis_true": vis_t.tolist(), "kind": "moved"})

    return obs_noisy, tgt_clean, tgt_actual_action, bg


def main():
    t0 = time.perf_counter()
    start_seed, n_courses, _ = SPLIT_SPECS["dev_id"]
    seeds = list(range(start_seed, start_seed + n_courses))
    with ProcessPoolExecutor(max_workers=6) as pool:
        out_sim = list(pool.map(gen_disentangled_course, seeds))

    noisy_pairs = [(o, bg) for o, tc, ta, bg in out_sim]
    tc_by = {o["seed"]: tc for o, tc, ta, bg in out_sim}
    ta_by = {o["seed"]: ta for o, tc, ta, bg in out_sim}

    cs = max(1, math.ceil(len(seeds) / 8))
    chunks = [noisy_pairs[i:i + cs] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, "_tmp_p7c_disent")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            js_rows = [r for ch in pool.map(lambda c: run_js_chunk(c, tmp_root), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in js_rows}

    N = n_courses * 6
    cidx = np.arange(N) // 6
    kind_arr = np.zeros(N, int)
    m_bin = np.zeros(N, bool); m_two = np.zeros(N, bool); q_ok = np.zeros(N, bool)

    res = {"split": "dev_id", "n_courses": n_courses, "total_q": N, "tau_cal_m": TAU_CAL_M, "wall_s": 0.0, "regimes": {}}
    for reg_name, use_actual in [("vs_original_clean_intent", False), ("vs_actual_edited_action_mujoco", True)]:
        f1 = np.zeros(N, bool); f2 = np.zeros(N, bool)
        ri = 0
        for s in seeds:
            js = js_by[s]; tc = tc_by[s]; ta = ta_by[s]; sc = float(tc["scale"])
            for qi in range(6):
                qt = ta[qi] if use_actual else tc["queries"][qi]
                kind_arr[ri] = 0 if qt["kind"] == "start" else 1
                if js.get("fit_ok") and js["queries"][qi].get("ok"):
                    q_ok[ri] = True
                    jq = js["queries"][qi]
                    uv_t = np.array(qt["uv_true"], float); vis = np.array(qt["vis_true"], bool)
                    p1 = score_uv_path(np.array(jq["film1"]["uv"], float), uv_t, vis, sc)["all_30mm"]
                    p2 = score_uv_path(np.array(jq["film2_uv"], float), uv_t, vis, sc)["all_30mm"] if jq.get("film2_uv") is not None else p1
                    f1[ri], f2[ri] = p1, p2
                    unt = bool(jq["film1"]["nom_hit_untouched"])
                    cf = np.array(jq["film1"]["contact_feats"], float)
                    es = np.array(jq["film1"]["ens_spread"], float)
                    max_es = float(np.where(cf[:, 9] < 0.5, es, 0.0).max())
                    m_bin[ri] = unt
                    m_two[ri] = unt or (max_es > TAU_CAL_M)
                ri += 1

        reg_d = {}
        print(f"\n=== Pass 7C-1 Disentangled Noisy-Edit | {reg_name} (480q, answered={int(q_ok.sum())}) ===", flush=True)
        for nm, mask in [("always_one", np.zeros(N, bool)), ("always_two", q_ok), ("binary_untouched", m_bin), ("two_part_uncertainty", m_two)]:
            p = np.where(mask, f2, f1)
            d = {
                "correct": int(p.sum()), "all30": round(float(p.mean()), 4),
                "start_all30": round(float(p[kind_arr == 0].mean()), 4),
                "moved_all30": round(float(p[kind_arr == 1].mean()), 4),
                "asked_q": int(mask.sum()), "rescued": int((mask & (~f1) & f2).sum()), "broken": int((mask & f1 & (~f2)).sum()),
                "vs_f2": course_bootstrap_ci(p, f2, cidx),
            }
            reg_d[nm] = d
            print(f"  {nm:21s}: {d['correct']:3d}/480 ({d['all30']*100:5.1f}%) [start={d['start_all30']*100:5.1f}%, moved={d['moved_all30']*100:5.1f}%] ask={d['asked_q']:3d} +{d['rescued']:2d}/-{d['broken']:2d} vs_f2={d['vs_f2']['diff']*100:+5.2f}pp", flush=True)
        res["regimes"][reg_name] = reg_d

    res["wall_s"] = round(time.perf_counter() - t0, 1)
    json.dump(res, open(os.path.join(OUT_DIR, "pass7c_noisy_edit_disentangled.json"), "w"), indent=2)
    print("\nSaved outputs_v2/pass7c_noisy_edit_disentangled.json", flush=True)


if __name__ == "__main__":
    main()
