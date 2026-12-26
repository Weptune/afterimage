"""Pass 3C Diagnostic: Exact Physical Headroom Decomposition on dev_id & dev_ood.

Measures (post-hoc diagnostic ONLY — never used at inference!) how much accuracy lives in:
  0. analytical_frozen (shipping baseline)
  1. + observable fitted-twin inheritance (zero-oracle!)
  2. + oracle true (e, drag) ONLY on surfaces visibly observed in Demo 1 (obs_flag == 1)
  3. + oracle true (e, drag) on ALL surfaces (including truly unseen surfaces)
  4. + oracle true (e, drag, g_scale, turn, grip) on ALL surfaces
  5. Remaining gap to 100% = geometry/tip/perspective/3D-contact-law mismatch!

Also measures systematic bias of analytical e_fit vs e_true and drag_fit vs drag_true!
"""
import json, math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from collision_physics_model import build_privileged_surface_targets, extract_observable_features, load_cache
from torch_course_sim import T_GRID_SEC, build_perturbed_world, run_course_torch

OUT_DIR = os.path.join(HERE, "outputs_v2")


def analyze_split(split_name: str):
    obs_list, tgt_list = load_cache(split_name)
    N = len(obs_list) * 6
    modes = ["f1", "twin_only", "oracle_obs_ed", "oracle_all_ed", "oracle_all_ed_g_turn"]
    passes = {m: np.zeros(N, bool) for m in modes}

    e_diffs_fit = []
    e_diffs_add_obs = []
    d_diffs_fit = []
    g_ratios = []

    # Fit 2-param solref-to-Newtonian calibration e_eff = a * p['e'] + b on clean bounced surfaces
    pe_x, pe_y = [], []
    for o, t in zip(obs_list, tgt_list):
        js = o["js"]
        if not js.get("fit_ok") or js["fit_off_px"] > 0.6:
            continue
        q0 = next((q for q in js["queries"] if q.get("ok")), None)
        if q0 is None:
            continue
        e_t, _, _ = build_privileged_surface_targets(js, t)
        for k in range(js["n_fit"]):
            if js["base_surfaces_meta"][k]["bounced"] >= 1 and np.isfinite(e_t[k]):
                pe_x.append(float(e_t[k]))
                pe_y.append(float(q0["film1"]["world"]["surfaces"][k]["e"]))
    if len(pe_x) >= 10:
        A_c = np.vstack([pe_x, np.ones(len(pe_x))]).T
        sol_c, *_ = np.linalg.lstsq(A_c, np.array(pe_y), rcond=None)
        cal_a, cal_b = float(sol_c[0]), float(sol_c[1])
    else:
        cal_a, cal_b = 1.0, 0.075

    ri = 0
    for o, t in zip(obs_list, tgt_list):
        js = o["js"]
        sc = float(t["scale"])
        if js.get("fit_ok"):
            e_true, d_true, sc_rat = build_privileged_surface_targets(js, t)
            g_ratios.append(sc_rat)
            q0 = next((q for q in js["queries"] if q.get("ok")), None)
            if q0 is not None:
                S0, obs0, G0, tw0 = extract_observable_features(js, q0["film1"]["world"])
                for k, s in enumerate(q0["film1"]["world"]["surfaces"]):
                    if np.isfinite(e_true[k]):
                        e_eff_k = max(0.03, min(0.95, cal_a * float(e_true[k]) + cal_b))
                        if k < js["n_fit"] and js["base_surfaces_meta"][k]["bounced"] > 0:
                            e_diffs_fit.append(float(s["e"]) - e_eff_k)
                        elif k >= js["n_fit"] and obs0[k] > 0.5:
                            e_diffs_add_obs.append(float(s["e"]) - e_eff_k)
                    if np.isfinite(d_true[k]) and k < js["n_fit"] and js["base_surfaces_meta"][k]["rolled"] > 5:
                        d_diffs_fit.append(float(s["drag"]) - float(d_true[k]))

        for qi in range(6):
            if js.get("fit_ok") and js["queries"][qi].get("ok"):
                jq = js["queries"][qi]
                qt = t["queries"][qi]
                uv_true = np.array(qt["uv_true"], float)
                vis = np.array(qt["vis_true"], bool)
                w0 = jq["film1"]["world"]
                b0 = jq["film1"]["begin"]
                t_frames = [tt * float(js["rate"]) for tt in T_GRID_SEC]
                K = len(w0["surfaces"])
                S, obs_f, G, tw = extract_observable_features(js, w0)
                e_true, d_true, sc_rat = build_privileged_surface_targets(js, t)

                passes["f1"][ri] = score_uv_path(np.array(jq["film1"]["uv"], float), uv_true, vis, sc)["all_30mm"]

                # Mode 1: twin_only (100% observable!)
                de_tw = torch.zeros(K, dtype=torch.float64)
                dld_tw = torch.zeros(K, dtype=torch.float64)
                for k in range(K):
                    if tw["has_twin"][k] > 0.5:
                        de_tw[k] = tw["twin_e"][k] - float(w0["surfaces"][k]["e"])
                        dld_tw[k] = math.log(tw["twin_drag"][k] + 1e-3) - math.log(float(w0["surfaces"][k]["drag"]) + 1e-3)
                with torch.no_grad():
                    uv1, _ = run_course_torch(build_perturbed_world(w0, {"d_e": de_tw, "d_log_drag": dld_tw}), b0, t_frames)
                passes["twin_only"][ri] = score_uv_path(uv1.numpy(), uv_true, vis, sc)["all_30mm"]

                # Mode 2: calibrated oracle e_eff ONLY on obs_f == 1 (preserving coupled fitted drag!)
                de_o = torch.zeros(K, dtype=torch.float64)
                for k in range(K):
                    if obs_f[k] > 0.5 and np.isfinite(e_true[k]):
                        de_o[k] = max(0.03, min(0.95, cal_a * float(e_true[k]) + cal_b)) - float(w0["surfaces"][k]["e"])
                with torch.no_grad():
                    uv2, _ = run_course_torch(build_perturbed_world(w0, {"d_e": de_o}), b0, t_frames)
                passes["oracle_obs_ed"][ri] = score_uv_path(uv2.numpy(), uv_true, vis, sc)["all_30mm"]

                # Mode 3: calibrated oracle e_eff on ALL surfaces (preserving coupled fitted drag!)
                de_a = torch.zeros(K, dtype=torch.float64)
                for k in range(K):
                    if np.isfinite(e_true[k]):
                        de_a[k] = max(0.03, min(0.95, cal_a * float(e_true[k]) + cal_b)) - float(w0["surfaces"][k]["e"])
                with torch.no_grad():
                    uv3, _ = run_course_torch(build_perturbed_world(w0, {"d_e": de_a}), b0, t_frames)
                passes["oracle_all_ed"][ri] = score_uv_path(uv3.numpy(), uv_true, vis, sc)["all_30mm"]

                # Mode 4: calibrated oracle e_eff + true g_scale + true turn + true grip (preserving coupled fitted drag!)
                gd4 = {
                    "d_log_g": torch.tensor(math.log(max(0.8, min(1.2, sc_rat))), dtype=torch.float64),
                    "d_turn": torch.tensor(float(t["true_inertia"]) - float(w0.get("turn", 0.4)), dtype=torch.float64),
                    "d_grip": torch.tensor(float(t["true_grip"]) - float(w0.get("grip", 0.6)), dtype=torch.float64),
                }
                with torch.no_grad():
                    uv4, _ = run_course_torch(build_perturbed_world(w0, {"d_e": de_a}, gd4), b0, t_frames)
                passes["oracle_all_ed_g_turn"][ri] = score_uv_path(uv4.numpy(), uv_true, vis, sc)["all_30mm"]
            ri += 1

    res = {
        "split": split_name,
        "solref_to_newtonian_cal": {"a": round(cal_a, 4), "b": round(cal_b, 4)},
        "rates": {m: {"correct": int(passes[m].sum()), "all30": round(float(passes[m].mean()), 4)} for m in modes},
        "twin_vs_f1": {"rescued": int(((~passes["f1"]) & passes["twin_only"]).sum()), "broken": int((passes["f1"] & (~passes["twin_only"])).sum())},
        "bias_stats": {
            "bounced_fit_e_err_mean": round(float(np.mean(e_diffs_fit)), 4) if e_diffs_fit else None,
            "bounced_fit_e_err_mae": round(float(np.mean(np.abs(e_diffs_fit))), 4) if e_diffs_fit else None,
            "added_obs_e_err_mae": round(float(np.mean(np.abs(e_diffs_add_obs))), 4) if e_diffs_add_obs else None,
            "rolled_fit_drag_err_mean": round(float(np.mean(d_diffs_fit)), 4) if d_diffs_fit else None,
            "rolled_fit_drag_err_mae": round(float(np.mean(np.abs(d_diffs_fit))), 4) if d_diffs_fit else None,
            "scale_ratio_med": round(float(np.median(g_ratios)), 4) if g_ratios else None,
            "scale_ratio_iqr": round(float(np.percentile(g_ratios, 75) - np.percentile(g_ratios, 25)), 4) if g_ratios else None,
        },
    }
    return res


def main():
    out = {}
    for sp in ("dev_id", "dev_ood", "dev_unfamiliar"):
        r = analyze_split(sp)
        out[sp] = r
        rt = r["rates"]
        n_q = len(load_cache(sp)[0]) * 6
        print(f"=== CALIBRATED HEADROOM DECOMPOSITION: {sp} (cal={r['solref_to_newtonian_cal']}) ===", flush=True)
        for m, v in rt.items():
            print(f"  {m:22s}: {v['correct']:3d}/{n_q} ({v['all30']*100:5.1f}%)", flush=True)
        print(f"  twin_only vs f1: +{r['twin_vs_f1']['rescued']}/-{r['twin_vs_f1']['broken']}", flush=True)
        print(f"  bias_stats: {r['bias_stats']}", flush=True)
    with open(os.path.join(OUT_DIR, "pass3c_headroom_decomposition.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
