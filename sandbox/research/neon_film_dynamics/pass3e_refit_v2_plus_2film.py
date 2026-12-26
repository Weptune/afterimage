"""Pass 3E: Full Pipeline Synergy Evaluation — Combining Demo-1 Physics Refit v2 with
Binary Selective 2-Film Acquisition on dev_id (480q) and dev_ood (480q).

Tests BOTH:
  - Option A (Conservative): Keep original binary_nom_hit_untouched trigger, using Demo-1
    Refit v2 on unflagged queries (and whenever Clip 2 is unavailable/rejected).
  - Option B (Fewer-Clips): Drop Clip-2 requests for surfaces already recovered cleanly
    by Demo-1 Refit v2 (recomputed unt_v2).
Reports exact course-clustered 95% CIs and one-sided 95% lower bounds vs always_one,
always_two, and binary_rule_on_frozen!
"""
import json, math, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from pass3c_combined_eval import clustered_ci
from sim_courses import generate_one_course

OUT_DIR = os.path.join(HERE, "outputs_v2")


def run_chunk(items, tmp_root):
    cdir = tempfile.mkdtemp(prefix="neon_syn_", dir=tmp_root)
    try:
        man = []
        for idx, (o, bg) in enumerate(items):
            of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
            with open(os.path.join(cdir, of), "w", encoding="utf-8") as f: json.dump(o, f)
            with open(os.path.join(cdir, bf), "wb") as f: f.write(bg.tobytes())
            man.append({"id": o["seed"], "obs_file": of, "bg_file": bf})
        with open(os.path.join(cdir, "obs_manifest.json"), "w", encoding="utf-8") as f: json.dump(man, f)
        res = subprocess.run(["node", os.path.join(HERE, "js_refit_v2.mjs"), cdir], capture_output=True, text=True, check=False)
        if res.returncode != 0: raise RuntimeError(res.stderr)
        return json.load(open(os.path.join(cdir, "refit_v2_out.json"), "r", encoding="utf-8"))
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def run_split(sp: str):
    start_seed, n_courses, regime = SPLIT_SPECS[sp]
    seeds = list(range(start_seed, start_seed + n_courses))
    inp = np.load(os.path.join(HERE, "data", sp, "inputs.npz"))
    tgt_np = np.load(os.path.join(HERE, "data", sp, "targets.npz"))

    with ProcessPoolExecutor(max_workers=4) as pool:
        sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    cs = max(1, math.ceil(len(seeds) / 8))
    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + cs]] for i in range(0, len(seeds), cs)]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_syn_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for ch in pool.map(lambda c: run_chunk(c, tmp_root), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in rows}

    N = n_courses * 6
    cidx = np.arange(N) // 6
    f1 = tgt_np["film1_all30"].astype(bool)
    f2_raw = tgt_np["film2_all30"].astype(bool)
    f2_ok = tgt_np["film2_ok"].astype(bool)
    f2 = np.where(f2_ok, f2_raw, f1)
    flag1 = (inp["query_ok"] & inp["nom_hit_untouched"]).astype(bool)

    v2 = f1.copy()
    flag_v2 = flag1.copy()
    for ci, s in enumerate(seeds):
        js = js_by[s]
        t = tgt_by[s]
        sc = float(t["scale"])
        if not js.get("fit_ok"):
            continue
        for qi in range(6):
            gi = ci * 6 + qi
            jq = js["queries"][qi]
            if not jq.get("ok"):
                continue
            uv_t = np.array(t["queries"][qi]["uv_true"], float)
            vis = np.array(t["queries"][qi]["vis_true"], bool)
            v2[gi] = score_uv_path(np.array(jq["uv_v2"], float), uv_t, vis, sc)["all_30mm"]
            flag_v2[gi] = bool(jq["unt_v2"])

    f2_with_v2_fb = np.where(f2_ok, f2_raw, v2)
    bin_base = np.where(flag1, f2, f1)
    opt_a = np.where(flag1, f2_with_v2_fb, v2)
    opt_b = np.where(flag_v2, f2_with_v2_fb, v2)

    def pack(vec, asks=None):
        d = {
            "correct": int(vec.sum()), "all30": round(float(vec.mean()), 4),
            "vs_f1": clustered_ci(vec, f1, cidx),
            "vs_always_two": clustered_ci(vec, f2, cidx),
            "vs_bin_base": clustered_ci(vec, bin_base, cidx),
        }
        if asks is not None:
            d["single_q_asks"] = int(asks.sum())
            d["saved_second_q_pct"] = round(100.0 * (1.0 - asks.mean()), 2)
            c_bought = len(set(cidx[asks]))
            d["online_courses_bought"] = c_bought
            d["saved_second_c_pct"] = round(100.0 * (1.0 - c_bought / n_courses), 2)
        return d

    return {
        "split": sp,
        "always_one_frozen": pack(f1, np.zeros(N, bool)),
        "demo1_refit_v2_only": pack(v2, np.zeros(N, bool)),
        "always_two": pack(f2, np.ones(N, bool)),
        "binary_on_frozen": pack(bin_base, flag1),
        "refit_v2_plus_binary_optA_same_budget": pack(opt_a, flag1),
        "refit_v2_plus_binary_optB_fewer_clips": pack(opt_b, flag_v2),
    }


def main():
    out = {}
    for sp in ("dev_id", "dev_ood"):
        r = run_split(sp)
        out[sp] = r
        print(f"\n=== PASS 3E FULL SYNERGY: {sp} ===", flush=True)
        for k, v in r.items():
            if k == "split": continue
            print(
                f"  {k:38s}: {v['correct']:3d}/480 ({v['all30']*100:5.1f}%) | "
                f"asks={v['single_q_asks']:3d} (c={v['online_courses_bought']:2d}/80, save={v['saved_second_q_pct']:5.1f}%) | "
                f"vs_2f={v['vs_always_two']['diff_pp']:+5.2f}pp (1s-lo {v['vs_always_two']['lower95_1sided_pp']:+5.2f}pp)",
                flush=True,
            )
    with open(os.path.join(OUT_DIR, "pass3e_refit_v2_synergy.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
