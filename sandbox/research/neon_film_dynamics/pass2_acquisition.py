"""Pass 2: Comprehensive second-clip decision comparison across all three usage modes:
  1. single_question: 480 independent 1-question sessions (fixed cal threshold + top-k tie-averaged)
  2. batch_six: all 6 questions known before requesting Clip 2 (1 decision/course)
  3. online_sequential: questions arrive one by one (no lookahead; buy Clip 2 at first trigger,
     charge at most once/course; compare routed-only-flagged vs replace-all-subsequent over 200 orders)

Compares:
  - always_one
  - always_two (with fallback)
  - binary_nom_hit_untouched (zero-fit rule: query_ok & nom_hit_untouched)
  - ridge_22feat (strictly fitted on 200-course fit_tr, calibrated on cal)
  - neural_risk (3-seed physics_residual risk calibrated on cal)
  - heuristic_surefor_mean / heuristic_surefor_max
  - random_exact_budget (among usable first fits, matched to binary rule budget)

Reports wins vs regressions, paired course-bootstrap 95% CIs, one-sided 95% lower confidence
limits vs -2.0 pp, savings against 2nd clips AND total recordings, and exports per-course CSV
plus standalone ridge_policy.json.
"""
import csv, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import (
    AnalyticalResidualLinear,
    FilmDynamicsNet,
    TrainNorm,
    extract_risk_tabular,
    fit_platt_1d,
    T_HZ,
)
from train_and_eval import compute_trajectory_metrics, infer_neural, load_split

DATA_DIR = os.path.join(HERE, "data")
OLD_CKPT_DIR = os.path.join(HERE, "outputs", "checkpoints")
OUT_DIR = os.path.join(HERE, "outputs_v2")
os.makedirs(OUT_DIR, exist_ok=True)

FEAT_NAMES = [
    "fit_off_px", "fit_off_m", "demo1_res_rms_m", "n_ways/14", "n_surf_fit", "n_surf_added",
    "lost_clicks", "sure_t", "sure_empty", "sure_frac", "max_ens_spread", "mean_ens_spread",
    "nom_hit_untouched", "nom_hit_tip", "nom_first_hit_t", "max_cum_hits", "max_cum_edges",
    "max_vn", "is_moved", "interv_mag", "e_std_max", "n_untouched_surf",
]


def course_bootstrap_ci(a: np.ndarray, b: np.ndarray, course_idx: np.ndarray, n_boot: int = 10000, seed: int = 2026):
    """Paired difference (a - b) with two-sided 95% CI and one-sided 95% lower bound (5th pct)."""
    courses = np.unique(course_idx)
    c_diffs = np.array([(a[course_idx == c].astype(float) - b[course_idx == c].astype(float)).mean() for c in courses])
    diff_mean = float(c_diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(courses), size=(n_boot, len(courses)))
    boot = c_diffs[idx].mean(axis=1)
    lo2, hi2 = np.percentile(boot, [2.5, 97.5])
    lo1 = float(np.percentile(boot, 5.0))
    return {"diff": diff_mean, "ci95": [float(lo2), float(hi2)], "lower95_1sided": lo1}


def heuristic_score(inp: dict) -> np.ndarray:
    in_f = inp["contact_feats"][:, :, 9] < 0.5
    nom_dur = np.maximum(0.05, in_f.sum(axis=1) / float(T_HZ))
    sure_gap = np.maximum(0.0, nom_dur - inp["sure_t"]) / nom_dur
    max_es = np.where(in_f, inp["ens_spread"], 0.0).max(axis=1)
    return (sure_gap + 2.0 * max_es + 0.5 * inp["sure_empty"].astype(np.float32) + 0.5 * inp["nom_hit_untouched"].astype(np.float32)).astype(np.float32)


def eval_single_mode(sel_mask: np.ndarray, f1: np.ndarray, f2: np.ndarray, course_idx: np.ndarray,
                     base_bin_arr: np.ndarray = None):
    pass_arr = np.where(sel_mask, f2, f1)
    n_req = len(f1)
    n_ask = int(sel_mask.sum())
    rescued = int((sel_mask & (~f1) & f2).sum())
    broken = int((sel_mask & f1 & (~f2)).sum())
    out = {
        "correct": int(pass_arr.sum()),
        "total": int(n_req),
        "all30": float(pass_arr.mean()),
        "clip2_asked": n_ask,
        "saved_second_pct": round((1.0 - n_ask / n_req) * 100.0, 2),
        "saved_total_pct": round((1.0 - (n_req + n_ask) / (2.0 * n_req)) * 100.0, 2),
        "rescued": rescued,
        "broken": broken,
        "vs_always_one": course_bootstrap_ci(pass_arr, f1, course_idx),
        "vs_always_two": course_bootstrap_ci(pass_arr, f2, course_idx),
    }
    if base_bin_arr is not None:
        out["vs_binary_rule"] = course_bootstrap_ci(pass_arr, base_bin_arr, course_idx)
    return out, pass_arr


def topk_tie_averaged(score: np.ndarray, eligible: np.ndarray, budget_k: int, f1: np.ndarray, f2: np.ndarray):
    """Exact top-k expectation with ties resolved uniformly at random (no tie-order bias)."""
    el_idx = np.flatnonzero(eligible)
    if budget_k <= 0 or len(el_idx) == 0:
        return float(f1.mean())
    sc = score[el_idx]
    order = np.argsort(-sc)
    sorted_idx = el_idx[order]
    sorted_sc = sc[order]
    k = min(budget_k, len(el_idx))
    thr = sorted_sc[k - 1]
    strictly_above = sorted_idx[sorted_sc > thr]
    tied = sorted_idx[sorted_sc == thr]
    rem = k - len(strictly_above)
    p_sel = np.zeros(len(f1), dtype=np.float64)
    p_sel[strictly_above] = 1.0
    if len(tied) > 0 and rem > 0:
        p_sel[tied] = rem / float(len(tied))
    exp_pass = (1.0 - p_sel) * f1.astype(float) + p_sel * f2.astype(float)
    return float(exp_pass.mean())


def eval_online_mode(trigger_q: np.ndarray, fit_ok: np.ndarray, f1: np.ndarray, f2: np.ndarray,
                     course_idx: np.ndarray, n_orders: int = 200, seed: int = 42):
    """Online sequential questions (no lookahead; buy Clip 2 once at first trigger, charge <=1/course).
    Compare:
      - routed_only_flagged: once Clip 2 is bought, use it ONLY for triggered questions (order-independent!)
      - replace_all_subsequent: once Clip 2 is bought, use it for ALL subsequent questions (averaged over orders)
    Never revises past answers.
    """
    courses = np.unique(course_idx)
    n_c = len(courses)
    # Routed-only-flagged is invariant to order: every triggered question gets f2, others get f1,
    # and Clip 2 is bought for course c iff ANY query in c triggers!
    bought_courses = set()
    for c in courses:
        m = course_idx == c
        if (trigger_q[m] & fit_ok[m]).any():
            bought_courses.add(int(c))
    routed_arr = np.where(trigger_q & fit_ok, f2, f1)
    n_bought = len(bought_courses)

    # Replace-all-subsequent: average over 200 random orderings of the 6 queries per course
    rng = np.random.default_rng(seed)
    rep_expected = np.zeros(len(f1), dtype=np.float64)
    for c in courses:
        rows = np.flatnonzero(course_idx == c)
        if not fit_ok[rows].any():
            rep_expected[rows] = f1[rows].astype(float)
            continue
        acc_c = np.zeros(len(rows), dtype=np.float64)
        for _ in range(n_orders):
            perm = rng.permutation(len(rows))
            have_clip2 = False
            for pos in perm:
                gi = rows[pos]
                if not have_clip2 and trigger_q[gi]:
                    have_clip2 = True
                acc_c[pos] += float(f2[gi] if have_clip2 else f1[gi])
        rep_expected[rows] = acc_c / float(n_orders)

    return {
        "courses_bought": n_bought,
        "total_courses": n_c,
        "films_per_course": round(1.0 + n_bought / n_c, 4),
        "saved_second_pct": round((1.0 - n_bought / n_c) * 100.0, 2),
        "saved_total_pct": round((1.0 - (n_c + n_bought) / (2.0 * n_c)) * 100.0, 2),
        "routed_only_flagged": {
            "correct": int(routed_arr.sum()),
            "all30": float(routed_arr.mean()),
            "rescued": int((trigger_q & fit_ok & (~f1) & f2).sum()),
            "broken": int((trigger_q & fit_ok & f1 & (~f2)).sum()),
            "vs_always_one": course_bootstrap_ci(routed_arr, f1, course_idx),
            "vs_always_two": course_bootstrap_ci(routed_arr, f2, course_idx),
        },
        "replace_all_subsequent": {
            "expected_correct": round(float(rep_expected.sum()), 2),
            "all30": float(rep_expected.mean()),
            "vs_always_one": course_bootstrap_ci(rep_expected, f1, course_idx),
            "vs_always_two": course_bootstrap_ci(rep_expected, f2, course_idx),
        },
    }


def main():
    inp_tr, tgt_tr, _ = load_split(os.path.join(DATA_DIR, "train"))
    inp_cal, tgt_cal, _ = load_split(os.path.join(DATA_DIR, "cal"))
    inp_id, tgt_id, meta_id = load_split(os.path.join(DATA_DIR, "dev_id"))
    inp_ood, tgt_ood, meta_ood = load_split(os.path.join(DATA_DIR, "dev_ood"))

    # Exact 200-course fit split matching train_and_eval.py (strictly excluding 40 internal-val courses!)
    all_tr_courses = np.unique(inp_tr["course_idx"])
    shuffled_c = np.random.default_rng(2026).permutation(all_tr_courses)
    val_courses = set(shuffled_c[:max(16, len(all_tr_courses) // 6)].tolist())
    fit_mask = inp_tr["query_ok"] & (~np.isin(inp_tr["course_idx"], list(val_courses)))
    inp_tr_200 = {k: v for k, v in inp_tr.items()}
    inp_tr_200["query_ok"] = fit_mask

    # Fit 22-feature ridge strictly on 200-course fit split, calibrate on cal
    lin = AnalyticalResidualLinear(alpha=150.0).fit(inp_tr_200, tgt_tr, inp_cal, tgt_cal)
    norm = TrainNorm.fit(inp_tr_200)

    # Load saved 3-seed physics_residual checkpoints (read-only)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pr_nets, pr_cal_fns = [], []
    for sd in (11, 22, 33):
        ck = torch.load(os.path.join(OLD_CKPT_DIR, f"physics_residual_s{sd}.pt"), map_location="cpu", weights_only=False)
        net = FilmDynamicsNet("physics_residual").to(device).eval()
        net.load_state_dict(ck["state_dict"])
        pr_nets.append(net)
        oc = infer_neural(net, inp_cal, norm, device)
        _, mc = compute_trajectory_metrics(oc["uv_pred"], inp_cal, tgt_cal)
        pr_cal_fns.append(fit_platt_1d(oc["risk_logits"][inp_cal["query_ok"]], (~mc["all30"][inp_cal["query_ok"]]).astype(np.float32)))

    def get_scores(inp):
        p_lin = lin.predict(inp)
        n_rk = np.mean([fn(infer_neural(net, inp, norm, device)["risk_logits"]) for net, fn in zip(pr_nets, pr_cal_fns)], axis=0)
        return {
            "binary": (inp["query_ok"] & inp["nom_hit_untouched"]).astype(np.float32),
            "ridge_value": p_lin["exp_gain"],
            "neural_risk": n_rk,
            "heuristic": heuristic_score(inp),
        }

    sc_cal = get_scores(inp_cal)
    ok_cal = inp_cal["query_ok"]
    # Fixed calibration thresholds at 75th percentile of valid cal queries (single-question mode)
    # and 75th percentile of valid cal courses (batch-6 mode)
    q_thrs = {k: float(np.quantile(sc_cal[k][ok_cal], 0.75)) for k in ("ridge_value", "neural_risk", "heuristic")}

    def course_agg_map(score_q, inp, fn):
        out = {}
        for c in np.unique(inp["course_idx"]):
            m = inp["course_idx"] == c
            if not inp["fit_ok"][m].any():
                out[int(c)] = -1e9
            else:
                v = score_q[m & inp["query_ok"]]
                out[int(c)] = float(v.max() if fn == "max" else v.mean()) if len(v) else -1e9
        return out

    c_thrs = {}
    for name, key, agg in [
        ("ridge_value", "ridge_value", "mean"),
        ("neural_risk", "neural_risk", "mean"),
        ("heuristic_mean", "heuristic", "mean"),
        ("heuristic_max", "heuristic", "max"),
    ]:
        am = course_agg_map(sc_cal[key], inp_cal, agg)
        vals = np.array([v for v in am.values() if v > -1e8])
        c_thrs[name] = float(np.quantile(vals, 0.75))

    # Export clean standalone ridge policy artifact (weights, norm, feature order, thresholds)
    ridge_artifact = {
        "fit_courses": int(len(all_tr_courses) - len(val_courses)),
        "feature_order": FEAT_NAMES,
        "norm_mean": lin.risk_clf.mu.tolist(),
        "norm_std": lin.risk_clf.sd.tolist(),
        "value_weights": lin.value_reg[:-1].tolist(),
        "value_bias": float(lin.value_reg[-1]),
        "cal_single_threshold_75pct": q_thrs["ridge_value"],
        "cal_batch6_threshold_75pct": c_thrs["ridge_value"],
    }
    with open(os.path.join(OUT_DIR, "ridge_policy.json"), "w", encoding="utf-8") as f:
        json.dump(ridge_artifact, f, indent=2)

    all_out = {"cal_thresholds": {"single_q": q_thrs, "batch6_c": c_thrs}, "splits": {}}
    per_course_rows = []

    for sp_name, (inp, tgt, meta) in [("dev_id", (inp_id, tgt_id, meta_id)), ("dev_ood", (inp_ood, tgt_ood, meta_ood))]:
        sc = get_scores(inp)
        ok = inp["query_ok"]
        f1 = tgt["film1_all30"]
        f2 = tgt["film2_all30"]
        cidx = inp["course_idx"]
        courses = np.unique(cidx)
        n_c = len(courses)

        # ---- MODE 1: Single independent question (480 hypothetical 1-question sessions) ----
        bin_mask = ok & inp["nom_hit_untouched"]
        m_one, _ = eval_single_mode(np.zeros_like(ok), f1, f2, cidx)
        m_two, _ = eval_single_mode(np.ones_like(ok), f1, f2, cidx)
        m_bin, arr_bin = eval_single_mode(bin_mask, f1, f2, cidx)
        k_bin = int(bin_mask.sum())

        single = {
            "always_one": m_one,
            "always_two": m_two,
            "binary_nom_hit_untouched": m_bin,
        }
        for pname, key in [("ridge_22feat", "ridge_value"), ("neural_risk", "neural_risk"), ("heuristic_surefor", "heuristic")]:
            sel = ok & (sc[key] >= q_thrs[key])
            res_p, _ = eval_single_mode(sel, f1, f2, cidx, base_bin_arr=arr_bin)
            res_p["topk_at_binary_budget_all30"] = topk_tie_averaged(sc[key], ok, k_bin, f1, f2)
            single[pname] = res_p

        # Random exact-budget among usable first fits (`query_ok`)
        rng = np.random.default_rng(1001)
        el_q = np.flatnonzero(ok)
        rand_accs = []
        for _ in range(200):
            pick = rng.choice(el_q, size=min(k_bin, len(el_q)), replace=False)
            rm = np.zeros_like(ok); rm[pick] = True
            rand_accs.append(float(np.where(rm, f2, f1).mean()))
        single["random_exact_budget"] = {
            "all30": float(np.mean(rand_accs)), "std": float(np.std(rand_accs)),
            "clip2_asked": k_bin, "saved_second_pct": m_bin["saved_second_pct"],
        }

        # ---- MODE 2: Batch of 6 known questions (1 decision per course) ----
        batch6 = {}
        # Binary course rule: buy Clip 2 for course iff ANY of the 6 queries triggers nom_hit_untouched
        bin_c_set = {int(c) for c in courses if (bin_mask[cidx == c]).any()}
        def eval_batch6_set(sel_set, bin_arr_c=None):
            m_sel = np.isin(cidx, list(sel_set))
            arr = np.where(m_sel, f2, f1)
            n_b = len(sel_set)
            d = {
                "correct": int(arr.sum()), "total": len(f1), "all30": float(arr.mean()),
                "courses_bought": n_b, "films_per_course": round(1.0 + n_b / n_c, 4),
                "saved_second_pct": round((1.0 - n_b / n_c) * 100.0, 2),
                "saved_total_pct": round((1.0 - (n_c + n_b) / (2.0 * n_c)) * 100.0, 2),
                "rescued": int((m_sel & (~f1) & f2).sum()), "broken": int((m_sel & f1 & (~f2)).sum()),
                "vs_always_one": course_bootstrap_ci(arr, f1, cidx),
                "vs_always_two": course_bootstrap_ci(arr, f2, cidx),
            }
            if bin_arr_c is not None:
                d["vs_binary_rule"] = course_bootstrap_ci(arr, bin_arr_c, cidx)
            return d, arr

        b_bin, arr_b_bin = eval_batch6_set(bin_c_set)
        batch6["binary_any_flagged"] = b_bin
        for pname, key, agg in [
            ("ridge_22feat", "ridge_value", "mean"),
            ("neural_risk", "neural_risk", "mean"),
            ("heuristic_mean", "heuristic", "mean"),
            ("heuristic_max", "heuristic", "max"),
        ]:
            am = course_agg_map(sc[key], inp, agg)
            picked = {c for c, v in am.items() if v >= c_thrs[pname if pname != "ridge_22feat" else "ridge_value"] and v > -1e8}
            batch6[pname], _ = eval_batch6_set(picked, bin_arr_c=arr_b_bin)

        # Random course exact budget matched to ridge_22feat courses_bought among fit_ok courses
        k_c = batch6["ridge_22feat"]["courses_bought"]
        fit_c = [int(c) for c in courses if inp["fit_ok"][cidx == c].any()]
        rc_accs = []
        for _ in range(200):
            pick = set(rng.choice(fit_c, size=min(k_c, len(fit_c)), replace=False).tolist())
            rc_accs.append(float(np.where(np.isin(cidx, list(pick)), f2, f1).mean()))
        batch6["random_exact_budget_at_ridge"] = {"all30": float(np.mean(rc_accs)), "std": float(np.std(rc_accs)), "courses_bought": k_c}

        # ---- MODE 3: Online sequential questions ----
        online = {
            "binary_nom_hit_untouched": eval_online_mode(bin_mask, inp["fit_ok"], f1, f2, cidx),
            "ridge_22feat": eval_online_mode(ok & (sc["ridge_value"] >= q_thrs["ridge_value"]), inp["fit_ok"], f1, f2, cidx),
            "neural_risk": eval_online_mode(ok & (sc["neural_risk"] >= q_thrs["neural_risk"]), inp["fit_ok"], f1, f2, cidx),
            "heuristic_surefor": eval_online_mode(ok & (sc["heuristic"] >= q_thrs["heuristic"]), inp["fit_ok"], f1, f2, cidx),
        }

        all_out["splits"][sp_name] = {"single_question": single, "batch_six": batch6, "online_sequential": online}

        # Per-course records CSV
        for c in courses:
            m = cidx == c
            cm = meta["courses"][int(c)]
            per_course_rows.append({
                "split": sp_name, "seed": cm["seed"], "n_planks": cm["n_planks"],
                "fit_ok": int(cm["fit_ok"]), "second_fit_ok": int(cm["second_fit_ok"]),
                "f1_pass": int(f1[m].sum()), "f2_pass": int(f2[m].sum()),
                "n_binary_flagged": int(bin_mask[m].sum()),
                "ridge_mean": round(float(sc["ridge_value"][m & ok].mean()), 4) if (m & ok).any() else "",
                "neural_risk_mean": round(float(sc["neural_risk"][m & ok].mean()), 4) if (m & ok).any() else "",
                "binary_routed_pass": int(np.where(bin_mask[m], f2[m], f1[m]).sum()),
                "ridge_routed_pass": int(np.where(ok[m] & (sc["ridge_value"][m] >= q_thrs["ridge_value"]), f2[m], f1[m]).sum()),
            })

        print(f"\n================ PASS 2 ACQUISITION: {sp_name} ================")
        print(f"  [Mode 1: Single Question (480 sessions)]")
        for k, v in single.items():
            if "vs_always_two" in v:
                c2 = [round(x * 100, 2) for x in v["vs_always_two"]["ci95"]]
                lo1 = round(v["vs_always_two"]["lower95_1sided"] * 100, 2)
                print(f"    {k:26s}: {v['correct']:3d}/480 ({v['all30']*100:5.1f}%) | ask={v['clip2_asked']:3d} (save2={v['saved_second_pct']:5.1f}% tot={v['saved_total_pct']:4.1f}%) "
                      f"| +{v['rescued']:2d}/-{v['broken']:2d} | vs2f={v['vs_always_two']['diff']*100:+.2f}pp {c2} 1s-lo={lo1:+.2f}pp")
            else:
                print(f"    {k:26s}: {v['all30']*100:5.1f}% | ask={v['clip2_asked']}")
        print(f"  [Mode 2: Batch-6 Known (80 courses)]")
        for k, v in batch6.items():
            if "vs_always_two" in v:
                lo1 = round(v["vs_always_two"]["lower95_1sided"] * 100, 2)
                print(f"    {k:26s}: {v['correct']:3d}/480 ({v['all30']*100:5.1f}%) | buy={v['courses_bought']:2d}/80 ({v['films_per_course']:.2f}f, save2={v['saved_second_pct']:5.1f}%) "
                      f"| +{v['rescued']:2d}/-{v['broken']:2d} | vs2f={v['vs_always_two']['diff']*100:+.2f}pp 1s-lo={lo1:+.2f}pp")
        print(f"  [Mode 3: Online Sequential (80 courses, 200 orders)]")
        for k, v in online.items():
            r_ro = v["routed_only_flagged"]; r_re = v["replace_all_subsequent"]
            print(f"    {k:26s}: buy={v['courses_bought']:2d}/80 ({v['films_per_course']:.2f}f) | routed={r_ro['correct']:3d}/480 ({r_ro['all30']*100:5.1f}%, 1s-lo vs2f={r_ro['vs_always_two']['lower95_1sided']*100:+.2f}pp) "
                  f"| replace_all={r_re['all30']*100:5.1f}% (1s-lo vs2f={r_re['vs_always_two']['lower95_1sided']*100:+.2f}pp)")

    with open(os.path.join(OUT_DIR, "pass2_acquisition.json"), "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    with open(os.path.join(OUT_DIR, "pass2_per_course.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_course_rows[0].keys()))
        w.writeheader()
        w.writerows(per_course_rows)
    print(f"\nSaved {OUT_DIR}/pass2_acquisition.json, pass2_per_course.csv, ridge_policy.json")


if __name__ == "__main__":
    main()
