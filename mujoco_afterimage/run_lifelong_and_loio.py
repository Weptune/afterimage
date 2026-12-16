"""Fresh Disjoint 90-Episode Lifelong Silent-Swap Evaluation (4-State Multinomial BOCPD)
and Leave-One-Inspector-Out CV (LOIO-CV) for Laplace Epistemic Pessimism.

Preserves all earlier locked splits (92k, 95k, 97k, 99k, 99200, 99400) untouched.
Uses fresh disjoint opposite-hemisphere seeds:
  - Lifelong silent-swap stream: 99600..99689 (90 episodes = 3 x 30, silent swaps at t=30 and t=60)
  - Hard 50/50 handoff check with LOIO-selected beta: 99700..99739 (40 fresh opposite-hemisphere scenes)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from afterimage_sdk import LifelongSwapMonitor
def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


from mujoco_afterimage.env_meta_mj import (
    MetaMuJoCoBench,
    MetaObstacle,
    crop_connector_roi,
    sample_meta_scene,
)
from mujoco_afterimage.factor_ttt import (
    SE3FactorSurrogate,
    train_factor_surrogate_seed,
)
from mujoco_afterimage.afterimage_ttt import select_d_optimal_probes
from mujoco_afterimage.inspector_zoo import (
    INSPECTOR_ZOO,
    ZOO_BY_NAME,
    query_inspector,
    train_or_load_zoo,
)
from mujoco_afterimage.opportunity_audit import (
    C_LOCK,
    PI_JAM,
    score_candidate_from_reps,
)
from mujoco_afterimage.laplace_and_lifelong import (
    eval_actions_on_inspector,
    fit_laplace_binary_heads,
    optimize_laplace_cont_mpc_batch,
)
from mujoco_afterimage.meta_afterimage import (
    C_PROBE,
    TRAIN_INSPECTORS,
    build_calibration_probe_pool,
    collect_meta_rollouts,
    paired_bootstrap_ci,
)

RUN_DIR = Path("runs/meta-afterimage")
EV_DIR = Path("docs/evidence/meta-afterimage")
SEEDS = (1729, 1730, 1731)


def run_loio_beta_cv(
    bench: MetaMuJoCoBench,
    zoo: dict,
    surr_models: list[SE3FactorSurrogate],
    train_data: dict,
    probe_pool: dict,
    phi_tr_list: list[np.ndarray],
    phi_pp_list: list[np.ndarray],
    device: torch.device,
) -> dict:
    """Strict Leave-One-Inspector-Out CV across the 7 TRAINING inspectors (zero test peeking!).
    For each held-out training inspector `i`, fits the prior ONLY on the other 6 training inspectors,
    adapts with K=16 D-optimal probes, and evaluates beta in {0.0, 0.35, 0.70} on 20 val_meta scenes.
    """
    print("\n[LOIO-CV on 7 Train Inspectors] Selecting Laplace epistemic pessimism beta without test peeking...", flush=True)
    val_scenes = [sample_meta_scene(38200 + i, split="val_meta") for i in range(20)]
    dopt_16 = select_d_optimal_probes(phi_pp_list[0], 16, reg=0.5)
    sm0 = surr_models[0]
    phi_tr = phi_tr_list[0]
    phi_pp = phi_pp_list[0]
    betas = (0.0, 0.35, 0.70)
    rng = np.random.default_rng(382001)

    # Pre-fit LOIO heads (prior trained on the 6 other train inspectors -> genuinely unseen inspector!)
    loio_heads = {}
    all_tr_reps = train_data["reps"]  # (7, N, 2)
    for hold_i, sp in enumerate(TRAIN_INSPECTORS):
        other_idx = [j for j in range(len(TRAIN_INSPECTORS)) if j != hold_i]
        other_reps = all_tr_reps[other_idx]
        loio_heads[sp.name] = fit_laplace_binary_heads(
            phi_tr, other_reps, phi_pp[dopt_16], probe_pool["reps"][hold_i][dopt_16],
            l2_prior=0.6, prior_cache={}, cache_key=f"loio_{hold_i}",
        )

    beta_scores = {}
    for beta in betas:
        cs, ds = [], []
        for sp in TRAIN_INSPECTORS:
            acts = optimize_laplace_cont_mpc_batch(sm0, [loio_heads[sp.name]], [1.0], val_scenes, device, beta=beta)
            c, d, _, _ = eval_actions_on_inspector(bench, zoo, sp.name, val_scenes, acts, device, rng)
            cs.append(float(c.mean()))
            ds.append(float(d.mean()))
        beta_scores[str(beta)] = {"mean_cost": round(float(np.mean(cs)), 4), "defect_pct": round(float(np.mean(ds)), 2)}
        print(f"  LOIO beta={beta:.2f}: mean_cost=${np.mean(cs):.4f} | defect={np.mean(ds):.2f}%", flush=True)

    best_beta = min(betas, key=lambda b: beta_scores[str(b)]["mean_cost"])
    return {"beta_grid": beta_scores, "selected_beta": best_beta}


def run_hard_handoff_pessimism_check(
    bench: MetaMuJoCoBench,
    zoo: dict,
    surr_models: list[SE3FactorSurrogate],
    train_data: dict,
    probe_pool: dict,
    phi_tr_list: list[np.ndarray],
    phi_pp_list: list[np.ndarray],
    device: torch.device,
    loio_beta: float,
) -> dict:
    """Evaluate Laplace pessimism on 40 fresh opposite-hemisphere scenes (99700..99739) for BOTH 50/50 pairs."""
    print(f"\n[Fresh 50/50 Handoff Pessimism Check] 40 scenes (99700..99739), loio_beta={loio_beta:.2f}...", flush=True)
    scenes = [sample_meta_scene(99700 + i, split="test_ood") for i in range(40)]
    zoo_names = [sp.name for sp in INSPECTOR_ZOO]
    dopt_16 = [select_d_optimal_probes(phi_pp_list[bi], 16, reg=0.5) for bi in range(len(surr_models))]
    prior_cache = {}
    heads = []
    for bi in range(len(surr_models)):
        hmap = {}
        for name in ("indep_shufflenet_front", "rgb_profile_shufflenet", "indep_mobilenet_front", "mono_profile_mobilenet"):
            zi = zoo_names.index(name)
            idx = dopt_16[bi]
            hmap[name] = fit_laplace_binary_heads(
                phi_tr_list[bi], train_data["reps"], phi_pp_list[bi][idx], probe_pool["reps"][zi][idx],
                l2_prior=0.6, prior_cache=prior_cache, cache_key=f"h50_{bi}",
            )
        heads.append(hmap)

    rng = np.random.default_rng(997001)
    pairs = {
        "shufflenet_front_vs_profile": ("indep_shufflenet_front", "rgb_profile_shufflenet"),
        "mobilenet_front_vs_mono": ("indep_mobilenet_front", "mono_profile_mobilenet"),
    }
    out = {}
    test_betas = sorted(set([0.0, loio_beta, 0.50]))
    for pname, (ia, ib) in pairs.items():
        out[pname] = {}
        for b in test_betas:
            cs, ds, angs = [], [], []
            for bi, sm in enumerate(surr_models):
                acts = optimize_laplace_cont_mpc_batch(sm, [heads[bi][ia], heads[bi][ib]], [0.5, 0.5], scenes, device, beta=b)
                ca, da, _, a_l = eval_actions_on_inspector(bench, zoo, ia, scenes, acts, device, rng)
                cb, db, _, _ = eval_actions_on_inspector(bench, zoo, ib, scenes, acts, device, rng)
                cs.append(0.5 * (ca + cb)); ds.append(0.5 * (da + db))
                angs.extend([a for a in a_l if a >= 0])
            c_arr = np.mean(cs, axis=0)
            out[pname][f"beta_{b:.2f}"] = {
                "mean_cost": round(float(c_arr.mean()), 4),
                "defect_pct": round(float(np.mean(ds)), 2),
                "clamp_pct": round(100.0 * (1.0 - len(angs) / (len(surr_models) * len(scenes))), 1),
                "median_angle_deg": round(float(np.median(angs)), 1) if angs else None,
            }
            print(f"  [{pname}] beta={b:.2f}: cost=${c_arr.mean():.3f} | def={np.mean(ds):.2f}% | clamp={out[pname][f'beta_{b:.2f}']['clamp_pct']}% | med_ang={out[pname][f'beta_{b:.2f}']['median_angle_deg']}", flush=True)
    return out


def run_lifelong_multinomial_stream(
    bench: MetaMuJoCoBench,
    zoo: dict,
    surr_models: list[SE3FactorSurrogate],
    train_data: dict,
    probe_pool: dict,
    phi_tr_list: list[np.ndarray],
    phi_pp_list: list[np.ndarray],
    device: torch.device,
    beta: float,
) -> dict:
    """Fresh Disjoint 90-Episode Lifelong Shift (seeds 99600..99689, 3 x 30 episodes):
      t =  0..29: `indep_shufflenet_front`  (Front RGB, shadow-tolerant)
      t = 30..59: `lowdr_shadow_mobilenet`  (LDR shadow-blind -> UNANNOUNCED SWAP #1 at t=30!)
      t = 60..89: `rgb_profile_shufflenet`  (Side-profile silhouette -> UNANNOUNCED SWAP #2 at t=60!)
    Uses `afterimage_sdk.LifelongSwapMonitor` (exact 4-state multinomial BOCPD on unlabeled 3-class reports!).
    Charges full `$3.20` (`K=8` D-Optimal probes) directly into net total cost for every initial/mid-shift reprobe!
    """
    print("\n[Lifelong 90-Episode Silent-Swap Stream (99600..99689)] 4-State Multinomial Zero-Label BOCPD...", flush=True)
    T = 90
    seg_len = 30
    scenes = [sample_meta_scene(99600 + t, split="test_ood") for t in range(T)]
    schedule = (
        ["indep_shufflenet_front"] * seg_len
        + ["lowdr_shadow_mobilenet"] * seg_len
        + ["rgb_profile_shufflenet"] * seg_len
    )
    # Fixed realized ground-truth fault sequence shared across ALL strategies for exact paired comparison!
    fault_rng = np.random.default_rng(9960099)
    realized_faults = (fault_rng.random(T) < PI_JAM).astype(np.int64)

    zoo_names = [sp.name for sp in INSPECTOR_ZOO]
    K_reprobe = 8
    dopt_idx_per_seed = [select_d_optimal_probes(phi_pp_list[bi], K_reprobe, reg=0.5) for bi in range(len(surr_models))]
    prior_cache = {}

    def _fit_k8(bi: int, insp_name: str) -> dict:
        zi = zoo_names.index(insp_name)
        idx = dopt_idx_per_seed[bi]
        return fit_laplace_binary_heads(
            phi_tr_list[bi], train_data["reps"], phi_pp_list[bi][idx], probe_pool["reps"][zi][idx],
            l2_prior=0.6, prior_cache=prior_cache, cache_key=f"ll90_{bi}",
        )

    strats = ("lifelong_multinomial_bocpd", "static_initial_only", "universal_k0", "oracle_known_swaps")
    per_strat_ep_totals = {}
    summary = {}
    seed0_traces = {s: [] for s in strats}

    for strat in strats:
        n_s = len(surr_models) if strat != "universal_k0" else 1
        ep_costs_mat = np.zeros((n_s, T), dtype=np.float64)
        ep_net_mat = np.zeros((n_s, T), dtype=np.float64)
        ep_defs_mat = np.zeros((n_s, T), dtype=np.float64)
        probe_totals, trigger_counts = [], []
        det_lag_1, det_lag_2, false_alarms_seg0 = [], [], []

        for bi in range(n_s):
            rng = np.random.default_rng(99600 + bi * 53)
            sm = surr_models[bi]
            if strat == "universal_k0":
                cur_head = fit_laplace_binary_heads(
                    phi_tr_list[0], train_data["reps"], np.zeros((0, 12), dtype=np.float32),
                    np.zeros((0, 2), dtype=np.int64), l2_prior=0.6, prior_cache=prior_cache, cache_key="ll90_0",
                )
                probe_spent = 0.0
            else:
                cur_head = _fit_k8(bi, schedule[0])
                probe_spent = K_reprobe * C_PROBE

            mon = LifelongSwapMonitor(hazard_per_branch=0.01, trigger_threshold=0.80, cooldown_steps=6)
            n_reprobes = 0
            caught_1, caught_2 = None, None
            fa_seg0 = 0

            for t, (sc, true_insp) in enumerate(zip(scenes, schedule)):
                step_probe_cost = (K_reprobe * C_PROBE) if (t == 0 and strat != "universal_k0") else 0.0
                if strat == "oracle_known_swaps" and t in (seg_len, 2 * seg_len):
                    cur_head = _fit_k8(bi, true_insp)
                    probe_spent += K_reprobe * C_PROBE
                    step_probe_cost += K_reprobe * C_PROBE
                    n_reprobes += 1

                act = optimize_laplace_cont_mpc_batch(sm, [cur_head], [1.0], [sc], device, beta=beta)[0]
                if act["use_clamp"]:
                    ce, de = C_LOCK, 0.0
                    y_obs = -1
                else:
                    obs_l = [
                        MetaObstacle(
                            float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]),
                            sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band,
                        )
                        for k in range(len(sc.obstacles))
                    ]
                    imgs = []
                    for st in (0, 1):
                        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_l, sc.light_pos, status=st, cast_shadows=True)
                        imgs.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
                    _, reps = query_inspector(zoo[true_insp], ZOO_BY_NAME[true_insp], np.stack(imgs), device)
                    ce, de_raw, _ = score_candidate_from_reps(act, int(reps[0]), int(reps[1]))
                    de = de_raw * 100.0
                    y_obs = int(reps[int(realized_faults[t])])

                reprobed_now = False
                p_shift = mon.prob_shifted()
                mode = mon.dominant_mode()
                if strat == "lifelong_multinomial_bocpd" and y_obs != -1:
                    p_shift, trig = mon.update(y_obs, expected_p_seated=act["pred_p_seated_marg"], expected_p_unread=0.03)
                    mode = mon.dominant_mode()
                    if trig:
                        cur_head = _fit_k8(bi, true_insp)
                        probe_spent += K_reprobe * C_PROBE
                        step_probe_cost += K_reprobe * C_PROBE
                        n_reprobes += 1
                        reprobed_now = True
                        if t < seg_len:
                            fa_seg0 += 1
                        elif seg_len <= t < 2 * seg_len and caught_1 is None:
                            caught_1 = t - seg_len + 1
                        elif t >= 2 * seg_len and caught_2 is None:
                            caught_2 = t - 2 * seg_len + 1
                        mon.reset()

                ep_costs_mat[bi, t] = ce
                ep_net_mat[bi, t] = ce + step_probe_cost
                ep_defs_mat[bi, t] = de

                if bi == 0:
                    eye = sc.cam.eye_pos()
                    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
                    ang_d = -1.0 if act["use_clamp"] else round(abs(math.degrees(wrap_angle(act["frag_yaw"] - cam_dir))), 1)
                    seed0_traces[strat].append({
                        "t": t, "true_insp": true_insp, "cost": round(ce, 3), "net_cost": round(ce + step_probe_cost, 3),
                        "y_obs": y_obs, "p_shift": round(p_shift, 3), "mode": mode,
                        "reprobed": reprobed_now, "angle_deg": ang_d, "clamp": int(act["use_clamp"]),
                    })

            probe_totals.append(probe_spent)
            trigger_counts.append(n_reprobes)
            if strat == "lifelong_multinomial_bocpd":
                det_lag_1.append(caught_1 if caught_1 is not None else seg_len)
                det_lag_2.append(caught_2 if caught_2 is not None else seg_len)
                false_alarms_seg0.append(fa_seg0)

        ep_net_mean_over_seeds = ep_net_mat.mean(axis=0)
        per_strat_ep_totals[strat] = ep_net_mean_over_seeds
        mean_op = float(ep_costs_mat.mean())
        mean_pr_per_ep = float(np.mean(probe_totals)) / T
        summary[strat] = {
            "mean_operational_cost": round(mean_op, 4),
            "probe_cost_per_ep": round(mean_pr_per_ep, 4),
            "net_total_cost_incl_probes": round(mean_op + mean_pr_per_ep, 4),
            "mean_defect_pct": round(float(ep_defs_mat.mean()), 2),
            "seg0_cost": round(float(ep_costs_mat[:, :seg_len].mean()), 4),
            "seg1_cost": round(float(ep_costs_mat[:, seg_len:2 * seg_len].mean()), 4),
            "seg2_cost": round(float(ep_costs_mat[:, 2 * seg_len:].mean()), 4),
            "mean_midshift_reprobes": round(float(np.mean(trigger_counts)), 2),
            "mean_seg0_false_alarms": round(float(np.mean(false_alarms_seg0)), 2) if false_alarms_seg0 else 0.0,
            "mean_detect_lag_swap1": round(float(np.mean(det_lag_1)), 2) if det_lag_1 else None,
            "mean_detect_lag_swap2": round(float(np.mean(det_lag_2)), 2) if det_lag_2 else None,
        }
        print(
            f"  [{strat:26s}] net=${summary[strat]['net_total_cost_incl_probes']:.3f} "
            f"(op=${mean_op:.3f} + pr=${mean_pr_per_ep:.3f}) | def={summary[strat]['mean_defect_pct']:.2f}% | "
            f"segs=[${summary[strat]['seg0_cost']:.2f}, ${summary[strat]['seg1_cost']:.2f}, ${summary[strat]['seg2_cost']:.2f}] | "
            f"reprobes={summary[strat]['mean_midshift_reprobes']} | lag=({summary[strat]['mean_detect_lag_swap1']}, {summary[strat]['mean_detect_lag_swap2']})",
            flush=True,
        )

    ours_net = per_strat_ep_totals["lifelong_multinomial_bocpd"]
    summary["paired_ci95_net_cost_vs_lifelong"] = {
        "static_minus_lifelong": paired_bootstrap_ci(per_strat_ep_totals["static_initial_only"], ours_net),
        "universal_minus_lifelong": paired_bootstrap_ci(per_strat_ep_totals["universal_k0"], ours_net),
        "oracle_minus_lifelong": paired_bootstrap_ci(per_strat_ep_totals["oracle_known_swaps"], ours_net),
    }
    print(f"  Paired 95% CI (static - lifelong net):    {summary['paired_ci95_net_cost_vs_lifelong']['static_minus_lifelong']}", flush=True)
    print(f"  Paired 95% CI (universal - lifelong net): {summary['paired_ci95_net_cost_vs_lifelong']['universal_minus_lifelong']}", flush=True)
    summary["_seed0_traces"] = seed0_traces
    return summary


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Fresh 90-Ep Multinomial-BOCPD Lifelong Shift & LOIO-CV Laplace Suite on {device} ===", flush=True)

    zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)
    train_data = collect_meta_rollouts(bench, zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    probe_pool = build_calibration_probe_pool(bench, zoo, device, RUN_DIR / "calibration_probe_pool_32.npz")
    surr_models = [train_factor_surrogate_seed(train_data, sd, device, epochs=160) for sd in SEEDS]

    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    tr_t = {k: torch.from_numpy(train_data[k]).to(device) for k in keys}
    pp_t = {k: torch.from_numpy(probe_pool[k]).to(device) for k in keys}
    with torch.no_grad():
        phi_tr_list = [sm.basis(*(tr_t[k] for k in keys)).cpu().numpy() for sm in surr_models]
        phi_pp_list = [sm.basis(*(pp_t[k] for k in keys)).cpu().numpy() for sm in surr_models]

    # Lock manifest BEFORE touching fresh held-out seeds 99600..99739!
    manifest = {
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": {
            "run_lifelong_and_loio.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "afterimage_sdk/__init__.py": hashlib.sha256(Path("afterimage_sdk/__init__.py").read_bytes()).hexdigest(),
        },
        "fresh_disjoint_splits": {
            "lifelong_90ep": "99600..99689 (opposite-hemisphere, 3x30 silent swaps at t=30, 60)",
            "handoff_pessimism_40": "99700..99739 (opposite-hemisphere)",
        },
    }
    EV_DIR.mkdir(parents=True, exist_ok=True)
    (EV_DIR / "manifest_lifelong_v2_lock.json").write_text(json.dumps(manifest, indent=2))

    loio_res = run_loio_beta_cv(bench, zoo, surr_models, train_data, probe_pool, phi_tr_list, phi_pp_list, device)
    loio_beta = float(loio_res["selected_beta"])

    handoff_check = run_hard_handoff_pessimism_check(
        bench, zoo, surr_models, train_data, probe_pool, phi_tr_list, phi_pp_list, device, loio_beta=loio_beta,
    )
    lifelong_res = run_lifelong_multinomial_stream(
        bench, zoo, surr_models, train_data, probe_pool, phi_tr_list, phi_pp_list, device, beta=loio_beta,
    )

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "loio_beta_cv": loio_res,
        "fresh_handoff_pessimism_check": handoff_check,
        "lifelong_90ep_multinomial_bocpd": lifelong_res,
    }
    (EV_DIR / "heldout_lifelong_multinomial.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE in {out['elapsed_sec']}s] Saved {EV_DIR / 'heldout_lifelong_multinomial.json'}", flush=True)


if __name__ == "__main__":
    main()
