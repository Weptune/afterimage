"""Pass 6C: Two-Part Physical Epistemic Uncertainty Selector
   `ask = nom_hit_untouched OR (max_ens_spread_m > tau_cal)`
strictly calibrated on `cal` (65000..65059, ZERO peeking at dev_id/dev_ood/H.264!).

Motivation:
  Codex's zero-fit `binary_nom_hit_untouched` rule captures structural missingness
  (surfaces never contacted in Demo 1) but misses parametric/bifurcation uncertainty
  on ALREADY-contacted surfaces (where Demo 1's posterior ensemble `course.ways`
  diverges across plausible fits).
  Adding a single physically-grounded condition — max visible posterior spread across
  `course.ways` exceeding a `cal`-locked threshold `tau_cal` — captures BOTH epistemic
  failure modes with ZERO learned ML weights and ZERO ground-truth leakage!

Evaluates across:
  - `cal` (strict threshold selection, maximizing accuracy with fewest asks tiebreak)
  - `dev_id` (480q) and `dev_ood` (480q) across ALL THREE usage modes:
      1. single_question
      2. batch_six
      3. online_sequential (routed_only_flagged & replace_all_subsequent, 200 orders)
  - Paired course-clustered 95% CIs + one-sided 95% lower bounds vs:
      * always_one
      * always_two
      * Codex binary_nom_hit_untouched
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pass2_acquisition import course_bootstrap_ci, eval_online_mode, eval_single_mode
from train_and_eval import load_split

DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs_v2")


def max_visible_spread_m(inp: dict) -> np.ndarray:
    """Strictly observable max posterior ensemble spread (meters, using Demo-1 px_est) while in-frame."""
    in_f = inp["contact_feats"][:, :, 9] < 0.5
    return np.where(in_f, inp["ens_spread"], 0.0).max(axis=1).astype(np.float64)


def eval_batch_mode(trigger_q: np.ndarray, fit_ok: np.ndarray, f1: np.ndarray, f2: np.ndarray,
                    course_idx: np.ndarray, bin_batch_arr: np.ndarray = None):
    """Batch-6 mode: 1 course-level decision (if any of the 6 questions triggers, buy Clip 2 for the course)."""
    courses = np.unique(course_idx)
    n_c = len(courses)
    bought = np.zeros(len(f1), bool)
    n_bought = 0
    for c in courses:
        m = (course_idx == c)
        if np.any(trigger_q[m] & fit_ok[m]):
            bought[m] = True
            n_bought += 1
    # Route only flagged vs replace all 6 when bought
    routed = np.where(trigger_q & fit_ok, f2, f1)
    replaced = np.where(bought & fit_ok, f2, f1)
    out = {
        "courses_bought": int(n_bought),
        "n_courses": int(n_c),
        "saved_second_pct": round((1.0 - n_bought / n_c) * 100.0, 2),
        "saved_total_pct": round((1.0 - (n_c + n_bought) / (2.0 * n_c)) * 100.0, 2),
        "routed_only_flagged": {
            "correct": int(routed.sum()), "all30": round(float(routed.mean()), 4),
            "vs_always_one": course_bootstrap_ci(routed, f1, course_idx),
            "vs_always_two": course_bootstrap_ci(routed, f2, course_idx),
        },
        "replace_all_six": {
            "correct": int(replaced.sum()), "all30": round(float(replaced.mean()), 4),
            "vs_always_one": course_bootstrap_ci(replaced, f1, course_idx),
            "vs_always_two": course_bootstrap_ci(replaced, f2, course_idx),
        },
    }
    if bin_batch_arr is not None:
        out["routed_only_flagged"]["vs_binary_rule"] = course_bootstrap_ci(routed, bin_batch_arr, course_idx)
    return out, routed


def main():
    inp_cal, tgt_cal, _ = load_split(os.path.join(DATA_DIR, "cal"))
    inp_id, tgt_id, _ = load_split(os.path.join(DATA_DIR, "dev_id"))
    inp_od, tgt_od, _ = load_split(os.path.join(DATA_DIR, "dev_ood"))

    # 1. STRICT CALIBRATION ON `cal` (65000..65059) ONLY!
    f1_c = tgt_cal["film1_all30"].astype(bool)
    f2_c = np.where(tgt_cal["film2_ok"].astype(bool), tgt_cal["film2_all30"].astype(bool), f1_c)
    ok_c = inp_cal["query_ok"].astype(bool)
    unt_c = inp_cal["nom_hit_untouched"].astype(bool)
    es_c = max_visible_spread_m(inp_cal)

    grid = [0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.060, 0.075, 0.100, 0.150, 99.0]
    cal_sweep = []
    best_tau = None
    best_key = None
    for tau in grid:
        sel = ok_c & (unt_c | (es_c > tau))
        p = np.where(sel, f2_c, f1_c)
        acc = float(p.mean())
        asks = int(sel.sum())
        resc = int((sel & (~f1_c) & f2_c).sum())
        brk = int((sel & f1_c & (~f2_c)).sum())
        cal_sweep.append({"tau_m": tau, "correct": int(p.sum()), "all30": round(acc, 4), "asks": asks, "rescued": resc, "broken": brk})
        # Maximize accuracy, break ties by FEWEST asks (highest savings!)
        key = (int(p.sum()), -asks)
        if best_key is None or key > best_key:
            best_key = key
            best_tau = tau

    print(f"=== Pass 6C: Strict `cal` Threshold Selection (360q, 60 courses) ===")
    for row in cal_sweep:
        mark = " <-- SELECTED ON CAL" if row["tau_m"] == best_tau else ""
        print(f"  tau={row['tau_m']:5.3f}m: {row['correct']:3d}/360 ({row['all30']*100:5.1f}%) ask={row['asks']:3d} (+{row['rescued']}/-{row['broken']}){mark}")

    # 2. LOCKED EVALUATION ON `dev_id` AND `dev_ood`!
    out = {"selected_tau_m": best_tau, "cal_sweep": cal_sweep, "splits": {}}
    for sp, inp, tgt in [("dev_id", inp_id, tgt_id), ("dev_ood", inp_od, tgt_od)]:
        f1 = tgt["film1_all30"].astype(bool)
        f2 = np.where(tgt["film2_ok"].astype(bool), tgt["film2_all30"].astype(bool), f1)
        ok = inp["query_ok"].astype(bool)
        unt = inp["nom_hit_untouched"].astype(bool)
        es = max_visible_spread_m(inp)
        cidx = inp["course_idx"]

        bin_sel = ok & unt
        two_sel = ok & (unt | (es > best_tau))

        s_a1, _ = eval_single_mode(np.zeros_like(ok), f1, f2, cidx)
        s_a2, _ = eval_single_mode(ok, f1, f2, cidx)
        s_bin, bin_arr = eval_single_mode(bin_sel, f1, f2, cidx)
        s_two, two_arr = eval_single_mode(two_sel, f1, f2, cidx, base_bin_arr=bin_arr)

        b_bin, bin_b_arr = eval_batch_mode(bin_sel, ok, f1, f2, cidx)
        b_two, _ = eval_batch_mode(two_sel, ok, f1, f2, cidx, bin_batch_arr=bin_b_arr)

        o_bin = eval_online_mode(bin_sel, ok, f1, f2, cidx)
        o_two = eval_online_mode(two_sel, ok, f1, f2, cidx)

        out["splits"][sp] = {
            "single_question": {"always_one": s_a1, "always_two": s_a2, "binary_untouched": s_bin, "two_part_uncertainty": s_two},
            "batch_six": {"binary_untouched": b_bin, "two_part_uncertainty": b_two},
            "online_sequential": {"binary_untouched": o_bin, "two_part_uncertainty": o_two},
        }

        print(f"\n=== LOCKED HELD-OUT EVALUATION: {sp} (480q, tau={best_tau:.3f}m) ===")
        for nm, d in [("always_one", s_a1), ("always_two", s_a2), ("binary_untouched", s_bin), ("two_part_uncertainty", s_two)]:
            v2 = d["vs_always_two"]
            vb = d.get("vs_binary_rule")
            bstr = f" | vs_bin={vb['diff']*100:+5.2f}pp [{vb['ci95'][0]*100:+.2f},{vb['ci95'][1]*100:+.2f}]" if vb else ""
            print(
                f"  [Single-Q] {nm:21s}: {d['correct']:3d}/480 ({d['all30']*100:5.1f}%) ask={d['clip2_asked']:3d} "
                f"(save2={d['saved_second_pct']:5.1f}%) +{d['rescued']:2d}/-{d['broken']:2d} | "
                f"vs_f2={v2['diff']*100:+5.2f}pp (L95={v2['lower95_1sided']*100:+5.2f}pp){bstr}"
            )
        print(
            f"  [Batch-6 ] binary_untouched     : routed={b_bin['routed_only_flagged']['all30']*100:5.1f}% "
            f"bought={b_bin['courses_bought']}/80 (save2={b_bin['saved_second_pct']:.1f}%)"
        )
        print(
            f"  [Batch-6 ] two_part_uncertainty : routed={b_two['routed_only_flagged']['all30']*100:5.1f}% "
            f"bought={b_two['courses_bought']}/80 (save2={b_two['saved_second_pct']:.1f}%) "
            f"replace_all={b_two['replace_all_six']['all30']*100:5.1f}% "
            f"(vs_f2={b_two['routed_only_flagged']['vs_always_two']['diff']*100:+5.2f}pp, L95={b_two['routed_only_flagged']['vs_always_two']['lower95_1sided']*100:+5.2f}pp)"
        )

    # Pooled 960q summary (dev_id + dev_ood)
    f1_all = np.concatenate([tgt_id["film1_all30"].astype(bool), tgt_od["film1_all30"].astype(bool)])
    f2_id = np.where(tgt_id["film2_ok"].astype(bool), tgt_id["film2_all30"].astype(bool), tgt_id["film1_all30"].astype(bool))
    f2_od = np.where(tgt_od["film2_ok"].astype(bool), tgt_od["film2_all30"].astype(bool), tgt_od["film1_all30"].astype(bool))
    f2_all = np.concatenate([f2_id, f2_od])
    ok_all = np.concatenate([inp_id["query_ok"].astype(bool), inp_od["query_ok"].astype(bool)])
    unt_all = np.concatenate([inp_id["nom_hit_untouched"].astype(bool), inp_od["nom_hit_untouched"].astype(bool)])
    es_all = np.concatenate([max_visible_spread_m(inp_id), max_visible_spread_m(inp_od)])
    cidx_all = np.concatenate([inp_id["course_idx"], inp_od["course_idx"] + 1000])

    s_bin_all, bin_all = eval_single_mode(ok_all & unt_all, f1_all, f2_all, cidx_all)
    s_two_all, _ = eval_single_mode(ok_all & (unt_all | (es_all > best_tau)), f1_all, f2_all, cidx_all, base_bin_arr=bin_all)
    out["pooled_960q"] = {"binary_untouched": s_bin_all, "two_part_uncertainty": s_two_all}
    vb = s_two_all["vs_binary_rule"]
    v2 = s_two_all["vs_always_two"]
    print(f"\n=== POOLED 960q (dev_id + dev_ood, 160 courses) ===")
    print(f"  always_one          : {int(f1_all.sum()):3d}/960 ({f1_all.mean()*100:5.1f}%)")
    print(f"  always_two          : {int(f2_all.sum()):3d}/960 ({f2_all.mean()*100:5.1f}%)")
    print(f"  binary_untouched    : {s_bin_all['correct']:3d}/960 ({s_bin_all['all30']*100:5.1f}%) ask={s_bin_all['clip2_asked']} (save2={s_bin_all['saved_second_pct']:.1f}%) +{s_bin_all['rescued']}/-{s_bin_all['broken']}")
    print(
        f"  two_part_uncertainty: {s_two_all['correct']:3d}/960 ({s_two_all['all30']*100:5.1f}%) ask={s_two_all['clip2_asked']} (save2={s_two_all['saved_second_pct']:.1f}%) "
        f"+{s_two_all['rescued']}/-{s_two_all['broken']} | vs_f2={v2['diff']*100:+5.2f}pp (L95={v2['lower95_1sided']*100:+5.2f}pp) | "
        f"vs_bin={vb['diff']*100:+5.2f}pp [{vb['ci95'][0]*100:+.2f},{vb['ci95'][1]*100:+.2f}] (L95={vb['lower95_1sided']*100:+5.2f}pp)"
    )

    with open(os.path.join(OUT_DIR, "pass6c_two_part_uncertainty_selector.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved outputs_v2/pass6c_two_part_uncertainty_selector.json")


if __name__ == "__main__":
    main()
