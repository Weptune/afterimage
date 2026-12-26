"""Evaluate Pass 3C Demo-1-Only Physics Refit v2 (twin inheritance + contact-snapped
untruncated Demo-1 refit) across dev_id, dev_ood, and dev_unfamiliar.
ZERO Demo 2, ZERO ground truth in JS!
"""
import json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from sim_courses import generate_one_course
from sim_unfamiliar import generate_unfamiliar_course

OUT_DIR = os.path.join(HERE, "outputs_v2")
EXTRA = {"dev_unfamiliar": (75000, 40, "unfamiliar")}


def run_chunk(chunk_items, tmp_root):
    cdir = tempfile.mkdtemp(prefix="neon_rv2_", dir=tmp_root)
    try:
        manifest = []
        for idx, (obs, bg) in enumerate(chunk_items):
            obs_f, bg_f = f"obs_{idx}.json", f"bg_{idx}.raw"
            with open(os.path.join(cdir, obs_f), "w", encoding="utf-8") as f:
                json.dump(obs, f)
            with open(os.path.join(cdir, bg_f), "wb") as f:
                f.write(bg.tobytes())
            manifest.append({"id": obs["seed"], "obs_file": obs_f, "bg_file": bg_f})
        with open(os.path.join(cdir, "obs_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        res = subprocess.run(["node", os.path.join(HERE, "js_refit_v2.mjs"), cdir], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(res.stderr)
        return json.load(open(os.path.join(cdir, "refit_v2_out.json"), "r", encoding="utf-8"))
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def eval_split(sp: str):
    start_seed, n_courses, regime = SPLIT_SPECS[sp] if sp in SPLIT_SPECS else EXTRA[sp]
    seeds = list(range(start_seed, start_seed + n_courses))
    with ProcessPoolExecutor(max_workers=6) as pool:
        if regime == "unfamiliar":
            sim_out = list(pool.map(generate_unfamiliar_course, seeds))
        else:
            sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
    obs_by = {o["seed"]: o for o, t, b in sim_out}
    tgt_by = {o["seed"]: t for o, t, b in sim_out}
    bg_by = {o["seed"]: b for o, t, b in sim_out}

    chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + max(1, math.ceil(len(seeds) / 8))]] for i in range(0, len(seeds), max(1, math.ceil(len(seeds) / 8)))]
    tmp_root = os.path.join(OUT_DIR, f"_tmp_rv2_{sp}")
    os.makedirs(tmp_root, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            js_rows = [r for ch in pool.map(lambda c: run_chunk(c, tmp_root), chunks) for r in ch]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    js_by = {r["id"]: r for r in js_rows}

    N = n_courses * 6
    p1 = np.zeros(N, bool)
    p2 = np.zeros(N, bool)
    cidx = np.zeros(N, int)
    attempted = accepted = twins = 0
    ri = 0
    for ci, s in enumerate(seeds):
        js = js_by[s]
        t = tgt_by[s]
        sc = float(t["scale"])
        if js.get("fit_ok"):
            inf = js["refit_info"]
            attempted += int(inf.get("attempted", False))
            accepted += int(inf.get("accepted", False))
            twins += int(inf.get("twins_found", 0))
        for qi in range(6):
            cidx[ri] = ci
            if js.get("fit_ok") and js["queries"][qi].get("ok"):
                jq = js["queries"][qi]
                qt = t["queries"][qi]
                uv_t = np.array(qt["uv_true"], float)
                vis = np.array(qt["vis_true"], bool)
                p1[ri] = score_uv_path(np.array(jq["uv1"], float), uv_t, vis, sc)["all_30mm"]
                p2[ri] = score_uv_path(np.array(jq["uv_v2"], float), uv_t, vis, sc)["all_30mm"]
            ri += 1

    # Course-clustered bootstrap CI vs f1
    rng = np.random.default_rng(1234)
    diffs = []
    d_course = np.array([(p2[cidx == c].sum() - p1[cidx == c].sum()) / N for c in range(n_courses)])
    for _ in range(4000):
        idx = rng.integers(0, n_courses, size=n_courses)
        diffs.append(float(d_course[idx].sum()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "split": sp, "n_courses": n_courses, "total_q": N,
        "attempted": attempted, "accepted": accepted, "twins_found": twins,
        "f1_correct": int(p1.sum()), "f1_all30": round(float(p1.mean()), 4),
        "v2_correct": int(p2.sum()), "v2_all30": round(float(p2.mean()), 4),
        "rescued": int(((~p1) & p2).sum()), "broken": int((p1 & (~p2)).sum()),
        "diff_pp": round(float((p2.mean() - p1.mean()) * 100.0), 2),
        "ci95_pp": [round(float(lo * 100.0), 2), round(float(hi * 100.0), 2)],
    }


def main():
    out = {}
    for sp in ("dev_id", "dev_ood", "dev_unfamiliar"):
        r = eval_split(sp)
        out[sp] = r
        print(
            f"  [Demo1 Refit v2 | {sp:14s}] att={r['attempted']} acc={r['accepted']} twins={r['twins_found']} | "
            f"f1={r['f1_correct']}/{r['total_q']} ({r['f1_all30']*100:.1f}%) -> "
            f"v2={r['v2_correct']}/{r['total_q']} ({r['v2_all30']*100:.1f}%) | "
            f"+{r['rescued']}/-{r['broken']} ({r['diff_pp']:+.2f}pp, 95% CI {r['ci95_pp']})",
            flush=True,
        )
    with open(os.path.join(OUT_DIR, "pass3c_refit_v2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
