"""Pass 3C Step 1: Deep Failure Anatomy, Observable Demo-1 Recovery of Clicked/Truncated
Surfaces, and World-State Cache Builder for Differentiable Physics + Collision Learning.

Zero leakage: js_collision_extract.mjs receives ONLY observable Demo 1 track, empty bg,
and user clicks. Ground truth (tgt) is used ONLY in Python for post-hoc diagnostics/scoring
and privileged training-only supervision.
"""
import argparse, csv, json, math, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import SPLIT_SPECS, score_uv_path
from sim_courses import generate_one_course
from sim_unfamiliar import generate_unfamiliar_course

EXTRA_SPLITS = {
    "dev_unfamiliar": (75000, 40, "unfamiliar"),
}

OUT_DIR = os.path.join(HERE, "outputs_v2")
CACHE_DIR = os.path.join(OUT_DIR, "collision_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

REVIEW_DIR = os.environ.get("AFTERIMAGE_REVIEW_26DEC", os.path.join(HERE, "data", "review-26dec"))


def run_extract_chunk(chunk_items, tmp_root):
    cdir = tempfile.mkdtemp(prefix="neon_col_", dir=tmp_root)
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
        script = os.path.join(HERE, "js_collision_extract.mjs")
        res = subprocess.run(["node", script, cdir], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"js_collision_extract failed:\n{res.stderr}\n{res.stdout}")
        with open(os.path.join(cdir, "collision_out.json"), "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


def load_contact_csv(split_name: str):
    path = os.path.join(REVIEW_DIR, f"{split_name}_contacts.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(int(row["seed"]), int(row["q"]))] = {
                "novel": int(row["novel"]),
                "d1_bits": int(row["demo1_bits"]),
                "q_bits": int(row["query_bits"]),
            }
    return out


def process_split(split_name: str, sim_workers: int = 6, js_workers: int = 4, use_cache: bool = True):
    start_seed, n_courses, regime = SPLIT_SPECS[split_name] if split_name in SPLIT_SPECS else EXTRA_SPLITS[split_name]
    seeds = list(range(start_seed, start_seed + n_courses))
    obs_cache_path = os.path.join(CACHE_DIR, f"{split_name}_obs.json")
    tgt_cache_path = os.path.join(CACHE_DIR, f"{split_name}_tgt.json")

    if use_cache and os.path.exists(obs_cache_path) and os.path.exists(tgt_cache_path):
        t_sim, t_js = 0.0, 0.0
        obs_cache = json.load(open(obs_cache_path, "r", encoding="utf-8"))
        tgt_cache = json.load(open(tgt_cache_path, "r", encoding="utf-8"))
        js_by = {row["seed"]: row["js"] for row in obs_cache}
        tgt_by = {row["seed"]: row for row in tgt_cache}
    else:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=sim_workers) as pool:
            if regime == "unfamiliar":
                sim_out = list(pool.map(generate_unfamiliar_course, seeds))
            else:
                sim_out = list(pool.map(generate_one_course, [(s, regime) for s in seeds]))
        t_sim = time.perf_counter() - t0

        obs_by = {obs["seed"]: obs for obs, tgt, bg in sim_out}
        tgt_by = {obs["seed"]: tgt for obs, tgt, bg in sim_out}
        bg_by = {obs["seed"]: bg for obs, tgt, bg in sim_out}

        t1 = time.perf_counter()
        chunk_size = max(1, math.ceil(len(seeds) / max(1, js_workers * 2)))
        chunks = [[(obs_by[s], bg_by[s]) for s in seeds[i:i + chunk_size]] for i in range(0, len(seeds), chunk_size)]
        tmp_root = os.path.join(CACHE_DIR, f"_tmp_{split_name}")
        os.makedirs(tmp_root, exist_ok=True)
        try:
            with ThreadPoolExecutor(max_workers=js_workers) as pool:
                js_chunks = list(pool.map(lambda ch: run_extract_chunk(ch, tmp_root), chunks))
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        js_by = {row["id"]: row for ch in js_chunks for row in ch}
        t_js = time.perf_counter() - t1

        obs_cache = []
        tgt_cache = []
        for s in seeds:
            obs_cache.append({
                "seed": s,
                "fps": obs_by[s]["fps"],
                "size": obs_by[s]["size"],
                "inside": obs_by[s]["inside"],
                "js": js_by[s],
            })
            tgt_cache.append(tgt_by[s])

        with open(obs_cache_path, "w", encoding="utf-8") as f:
            json.dump(obs_cache, f)
        with open(tgt_cache_path, "w", encoding="utf-8") as f:
            json.dump(tgt_cache, f)

    # Analyze failure anatomy & Demo-1 refit-with-added
    contacts = load_contact_csv(split_name)
    stats = {
        "split": split_name,
        "n_courses": n_courses,
        "sim_s": round(t_sim, 2),
        "js_s": round(t_js, 2),
        "fit_ok_courses": 0,
        "truncated_courses": 0,
        "courses_with_added": 0,
        "courses_added_touched_in_raw_d1": 0,
        "courses_added_raw_bounce": 0,
        "refit1_attempted": 0,
        "refit1_accepted": 0,
        "f1_pass": 0,
        "refit1_pass": 0,
        "total_queries": n_courses * 6,
        "refit1_rescued": 0,
        "refit1_broken": 0,
        "prev_contact_total": 0,
        "prev_contact_f1_fail": 0,
        "prev_contact_refit1_fail": 0,
        "prev_contact_rescued_by_refit1": 0,
        "prev_contact_broken_by_refit1": 0,
        "fail_breakdown": {
            "total_f1_fail_answered": 0,
            "hits_added_with_raw_d1_contact": 0,
            "hits_added_without_raw_d1_contact": 0,
            "all_fitted_large_e_err_gt_012": 0,
            "all_fitted_scale_err_gt_4pct": 0,
            "all_fitted_tip_hit": 0,
            "all_fitted_other": 0,
        },
        "param_errors_on_matched_planks": {
            "pass_e_mae": [],
            "fail_e_mae": [],
            "pass_drag_mae": [],
            "fail_drag_mae": [],
            "pass_scale_rel_err": [],
            "fail_scale_rel_err": [],
        },
    }

    for s in seeds:
        js = js_by[s]
        tgt = tgt_by[s]
        if not js.get("fit_ok"):
            continue
        stats["fit_ok_courses"] += 1
        if js["was_truncated"]:
            stats["truncated_courses"] += 1
        if js["n_added"] > 0:
            stats["courses_with_added"] += 1
            added_ev = js["raw_surface_evidence"][js["n_fit"]:]
            if any(ev["min_abs_d_r"] < 2.0 for ev in added_ev):
                stats["courses_added_touched_in_raw_d1"] += 1
            if any(ev["raw_bounce"] is not None for ev in added_ev):
                stats["courses_added_raw_bounce"] += 1
        if js["refit1_meta"]["attempted"]:
            stats["refit1_attempted"] += 1
        if js["refit1_meta"]["accepted"]:
            stats["refit1_accepted"] += 1

        # Match fitted/added surfaces to true planks for parameter error diagnosis (diagnostics only!)
        true_planks = tgt["true_planks"]  # planks + floor at [-1]
        same = js["same_planks"]
        scale_rel = abs(js["px"] / tgt["scale"] - 1.0)
        e_errs_by_surf = {}
        d_errs_by_surf = {}
        for p_idx, surf_k in enumerate(same):
            if surf_k is not None and p_idx < len(true_planks) - 1:
                sm = js["base_surfaces_meta"][surf_k]
                e_errs_by_surf[surf_k] = abs(sm["e"] - float(true_planks[p_idx]["e"]))
                d_errs_by_surf[surf_k] = abs(sm["drag"] - float(true_planks[p_idx]["drag"]))
        # Match floor/table surface
        for sm in js["base_surfaces_meta"]:
            if sm["is_table"]:
                e_errs_by_surf[sm["k"]] = abs(sm["e"] - float(true_planks[-1]["e"]))
                d_errs_by_surf[sm["k"]] = abs(sm["drag"] - float(true_planks[-1]["drag"]))

        for q_i in range(6):
            jq = js["queries"][q_i]
            if not jq.get("ok"):
                continue
            qt = tgt["queries"][q_i]
            uv_true = np.array(qt["uv_true"], dtype=np.float32)
            vis = np.array(qt["vis_true"], dtype=bool)
            sc = float(tgt["scale"])

            sc1 = score_uv_path(np.array(jq["film1"]["uv"], dtype=np.float32), uv_true, vis, sc)
            p1 = sc1["all_30mm"]
            if jq.get("refit1") is not None:
                scr = score_uv_path(np.array(jq["refit1"]["uv"], dtype=np.float32), uv_true, vis, sc)
                pr = scr["all_30mm"]
            else:
                pr = p1

            stats["f1_pass"] += int(p1)
            stats["refit1_pass"] += int(pr)
            if (not p1) and pr:
                stats["refit1_rescued"] += 1
            if p1 and (not pr):
                stats["refit1_broken"] += 1

            cinfo = contacts.get((s, q_i))
            if cinfo is not None and cinfo["novel"] == 0:
                stats["prev_contact_total"] += 1
                if not p1:
                    stats["prev_contact_f1_fail"] += 1
                if not pr:
                    stats["prev_contact_refit1_fail"] += 1
                if (not p1) and pr:
                    stats["prev_contact_rescued_by_refit1"] += 1
                if p1 and (not pr):
                    stats["prev_contact_broken_by_refit1"] += 1

            # Parameter errors on surfaces actually hit in nominal rollout
            hit_surfs = sorted(set(h["on"] for h in jq["film1"]["hits"]))
            hit_e = [e_errs_by_surf[k] for k in hit_surfs if k in e_errs_by_surf]
            hit_d = [d_errs_by_surf[k] for k in hit_surfs if k in d_errs_by_surf]
            pe = stats["param_errors_on_matched_planks"]
            if p1:
                if hit_e: pe["pass_e_mae"].append(max(hit_e))
                if hit_d: pe["pass_drag_mae"].append(max(hit_d))
                pe["pass_scale_rel_err"].append(scale_rel)
            else:
                if hit_e: pe["fail_e_mae"].append(max(hit_e))
                if hit_d: pe["fail_drag_mae"].append(max(hit_d))
                pe["fail_scale_rel_err"].append(scale_rel)

                # Categorize failure cause
                fb = stats["fail_breakdown"]
                fb["total_f1_fail_answered"] += 1
                hit_added = [k for k in hit_surfs if k >= js["n_fit"]]
                if hit_added:
                    if any(js["raw_surface_evidence"][k]["min_abs_d_r"] < 2.2 for k in hit_added):
                        fb["hits_added_with_raw_d1_contact"] += 1
                    else:
                        fb["hits_added_without_raw_d1_contact"] += 1
                else:
                    if hit_e and max(hit_e) > 0.12:
                        fb["all_fitted_large_e_err_gt_012"] += 1
                    elif scale_rel > 0.04:
                        fb["all_fitted_scale_err_gt_4pct"] += 1
                    elif any(h["tip"] for h in jq["film1"]["hits"]):
                        fb["all_fitted_tip_hit"] += 1
                    else:
                        fb["all_fitted_other"] += 1

    # Summarize medians
    pe = stats["param_errors_on_matched_planks"]
    stats["param_errors_summary"] = {
        k: (round(float(np.median(v)), 4) if v else None) for k, v in pe.items()
    }
    del stats["param_errors_on_matched_planks"]

    stats["f1_all30"] = round(stats["f1_pass"] / stats["total_queries"], 4)
    stats["refit1_all30"] = round(stats["refit1_pass"] / stats["total_queries"], 4)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev_id,dev_ood")
    args = ap.parse_args()
    out = {}
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        print(f"=== Extracting collision anatomy & cache for {sp} ===", flush=True)
        st = process_split(sp)
        out[sp] = st
        print(
            f"  {sp}: fit_ok={st['fit_ok_courses']}/{st['n_courses']} | trunc={st['truncated_courses']} "
            f"| added={st['courses_with_added']} (raw_d1_touch={st['courses_added_touched_in_raw_d1']}, raw_bounce={st['courses_added_raw_bounce']})\n"
            f"  refit1: attempted={st['refit1_attempted']} accepted={st['refit1_accepted']} | "
            f"f1={st['f1_pass']}/{st['total_queries']} ({st['f1_all30']*100:.1f}%) -> "
            f"refit1={st['refit1_pass']}/{st['total_queries']} ({st['refit1_all30']*100:.1f}%) "
            f"[+{st['refit1_rescued']}/-{st['refit1_broken']}]\n"
            f"  prev_contact_fails: {st['prev_contact_f1_fail']} -> {st['prev_contact_refit1_fail']} "
            f"(+{st['prev_contact_rescued_by_refit1']}/-{st['prev_contact_broken_by_refit1']})\n"
            f"  fail_breakdown={st['fail_breakdown']}\n"
            f"  param_err_med={st['param_errors_summary']}",
            flush=True,
        )
    out_path = os.path.join(OUT_DIR, "pass3c_collision_anatomy.json")
    prev = json.load(open(out_path, "r", encoding="utf-8")) if os.path.exists(out_path) else {}
    prev.update(out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
