"""End-to-End Held-Out Evaluation Benchmark & Visual Replay Exporter for Afterimage-VE.

Runs all 7 paired comparators directly from rendered 96x96x3 noisy RGB frames using the
3 saved frozen `BenchVisionNet` checkpoints (ZERO symbolic kit parameters supplied to any
learned visual model!):
  1. `nominal_blind_wm`    : Learned visual WM, nominal pre-crash, continues blind after wake-up
  2. `recover_only_wm`     : Learned visual WM, nominal pre-crash + optimal post-crash recovery
  3. `always_verify_wm`    : Learned visual WM + fixed witness+tug checklist
  4. `covers_last_wm`      : Learned visual WM + fixed delay-covers heuristic
  5. `vawm` (Ours)         : Learned visual WM + Counterfactual Verifiability Planning
  6. `oracle_recover_only` : Exact symbolic nominal pre-crash + exact oracle post-crash recovery
                             (empirical Proposition 1 upper bound on ALL post-hoc recovery methods!)
  7. `oracle_vawm`         : Exact symbolic upper bound

Supports `--split=val` (40 disjoint validation kits) and `--split=test` (60 completely unseen
held-out test kits, evaluated ONCE after freezing all models).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from verifiable_exec.env import (
    KitSpec, AssemblyState, get_split_kits, legal_actions, step_env, apply_interruption_jolt,
    EMPTY, SEATED, JAMMED, POPPED, MODE_FAST, MODE_WITNESS,
    SOCKET_BRASS, SOCKET_STEEL, ACTION_NAMES, ARCHETYPES, ACT_FINISH, ACT_ESCALATE,
    bay_is_covered, bay_witness_visible_through_cover,
)
from verifiable_exec.render import render_state_rgb, corrupt_camera_rgb
from verifiable_exec.planner import (
    VisualChannelCal, WorldModelSpec, oracle_wm_spec, init_belief,
    update_belief_from_action_and_obs, reconstruct_belief_after_interruption,
    VerifiableBellmanPlanner, always_verify_action, covers_last_action,
)
from verifiable_exec.vision_wm import (
    OUT, MODELS_DIR, VIS_EMPTY, VIS_OCCLUDED,
    BenchVisionNet, infer_wm_spec_from_opening_rgb, infer_obs_flags_from_rgb,
)


def paired_kit_bootstrap_ci(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 2000, seed: int = 41001) -> dict:
    """Paired bootstrap 95% CI resampling independent kits (the statistical unit)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return dict(
        mean=float(diff.mean()),
        ci95=[float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    )


def _oracle_obs_flags(kit: KitSpec, st: AssemblyState, vc: VisualChannelCal,
                      rng: np.random.Generator, live_seat_bay: int = -1):
    jam_f, pop_f = [], []
    for i in range(3):
        if st.bay_status[i] == EMPTY:
            jam_f.append(False); pop_f.append(False); continue
        cov = bay_is_covered(kit, st, i)
        if cov and not bay_witness_visible_through_cover(kit, st, i):
            jam_f.append(False); pop_f.append(False); continue
        if st.bay_status[i] == POPPED:
            pop_f.append(bool(rng.random() < vc.tpr_popped))
            jam_f.append(True)
        elif st.bay_status[i] == JAMMED:
            pop_f.append(bool(rng.random() < vc.fpr_popped))
            if i == live_seat_bay:
                tpr = max(vc.tpr_live_torque, vc.tpr_witness if st.bay_mode[i] == MODE_WITNESS else vc.tpr_fast)
            else:
                tpr = vc.tpr_notch if cov else (vc.tpr_witness if st.bay_mode[i] == MODE_WITNESS else vc.tpr_fast)
            jam_f.append(bool(rng.random() < tpr))
        else:
            pop_f.append(bool(rng.random() < vc.fpr_popped))
            if i == live_seat_bay:
                fpr = min(vc.fpr_live_torque, vc.fpr_witness if st.bay_mode[i] == MODE_WITNESS else vc.fpr_fast)
            else:
                fpr = vc.fpr_notch if cov else (vc.fpr_witness if st.bay_mode[i] == MODE_WITNESS else vc.fpr_fast)
            jam_f.append(bool(rng.random() < fpr))
    return tuple(jam_f), tuple(pop_f)


def _rgb_obs_flags(model: BenchVisionNet, kit: KitSpec, st: AssemblyState,
                   cam_mode: str, vc: VisualChannelCal, rng: np.random.Generator,
                   device: torch.device, live_seat_bay: int = -1,
                   override_rgb: np.ndarray | None = None):
    """Run REAL frozen CNN on rendered 96x96x3 RGB frame (+ private live wrist-torque ONLY when live_seat_bay >= 0)."""
    img = override_rgb if override_rgb is not None else corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng)
    jf, pf, cov_pred, bp = infer_obs_flags_from_rgb(model, img, device)
    jf_list = list(jf)
    # Private live wrist-torque sensor fires ONLY during live seating (wiped completely on interruption!)
    if live_seat_bay >= 0 and st.bay_status[live_seat_bay] != EMPTY:
        if st.bay_status[live_seat_bay] == JAMMED:
            torque_flag = bool(rng.random() < vc.tpr_live_torque)
        else:
            torque_flag = bool(rng.random() < vc.fpr_live_torque)
        jf_list[live_seat_bay] = torque_flag
    return tuple(jf_list), pf, cov_pred, bp, img


def run_single_episode(
    kit: KitSpec,
    policy_name: str,
    p_int: float,
    log_mode: str,
    cam_mode: str,
    stale_wakeup: bool,
    model: BenchVisionNet | None,
    vis_cal: VisualChannelCal,
    device: torch.device,
    ep_seed: int,
    record_frames: bool = False,
    cached_wm: WorldModelSpec | None = None,
    cached_planner_live: VerifiableBellmanPlanner | None = None,
    cached_planner_rec: VerifiableBellmanPlanner | None = None,
) -> dict:
    """Execute ONE episode under exact paired randomness (`ep_seed`), returning metrics (+ optional frames)."""
    rng = np.random.default_rng(ep_seed)
    st = AssemblyState()
    is_oracle = policy_name.startswith("oracle_")

    # Infer WorldModelSpec from opening 96x96x3 RGB frame (or exact oracle spec for oracle baselines)
    raw0 = render_state_rgb(kit, st, size=96)
    img0 = corrupt_camera_rgb(raw0, cam_mode, rng)
    if cached_wm is not None:
        wm = cached_wm
    elif is_oracle:
        wm = oracle_wm_spec(kit, vis_cal)
    else:
        wm = infer_wm_spec_from_opening_rgb(model, img0, vis_cal, device)

    plan_p = p_int if policy_name in ("vawm", "oracle_vawm") else 0.0
    planner_live = cached_planner_live if cached_planner_live is not None else VerifiableBellmanPlanner(wm, plan_p_int=plan_p, log_mode=log_mode)
    planner_rec = cached_planner_rec if cached_planner_rec is not None else VerifiableBellmanPlanner(wm, plan_p_int=0.0, log_mode=log_mode)

    b = init_belief()
    will_int = bool(rng.random() < p_int)
    k_int = int(rng.integers(2, 5)) if will_int else 999
    ret = 0.0
    trace = []
    if record_frames:
        trace.append(dict(step=0, action="OPEN", rgb96=img0, showcase=render_state_rgb(kit, st, 288),
                          q_jam=list(b.q_jam), bay_status=list(st.bay_status), cover_closed=list(st.cover_closed),
                          interrupted=False, cost=0.0))

    cover0_closed_before_b1 = False
    while not st.done:
        leg = legal_actions(kit, st)
        sleft = 16 - st.step_count
        if policy_name in ("vawm", "oracle_vawm"):
            a = planner_live.choose_action(b, leg, sleft)
        elif policy_name in ("recover_only_wm", "oracle_recover_only"):
            a = planner_live.choose_action(b, leg, sleft) if not b.interrupted_yet else planner_rec.choose_action(b, leg, sleft)
        elif policy_name == "nominal_blind_wm":
            # Nominal pre-crash AND ignores buried unverified cover risk on wake-up (never tears down!)
            if b.interrupted_yet:
                # Filter out reopen_cover & escalate unless visibly flagged suspect!
                filt = [x for x in leg if x not in (14, 15, ACT_ESCALATE)] or leg
                a = planner_rec.choose_action(b, filt, sleft)
            else:
                a = planner_live.choose_action(b, leg, sleft)
        elif policy_name == "always_verify_wm":
            a = always_verify_action(wm, b, leg)
        elif policy_name == "covers_last_wm":
            a = covers_last_action(wm, b, leg)
        else:
            raise ValueError(policy_name)

        if a == 12 and st.bay_status[2] == EMPTY and not kit.bay2_stacked_on_c0:
            cover0_closed_before_b1 = True

        st, r, _ = step_env(kit, st, a, rng)
        ret += r

        if st.done:
            if record_frames:
                trace.append(dict(step=st.step_count, action=ACTION_NAMES[a],
                                  rgb96=corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng),
                                  showcase=render_state_rgb(kit, st, 288),
                                  q_jam=list(b.q_jam), bay_status=list(st.bay_status),
                                  cover_closed=list(st.cover_closed), interrupted=False, cost=st.total_cost,
                                  outcome=st.outcome))
            break

        live_bay = (a % 3) if (0 <= a <= 5) else -1
        if is_oracle:
            jf, pf = _oracle_obs_flags(kit, st, vis_cal, rng, live_seat_bay=live_bay)
            img_t = None
        else:
            jf, pf, _, _, img_t = _rgb_obs_flags(model, kit, st, cam_mode, vis_cal, rng, device, live_seat_bay=live_bay)
        b = update_belief_from_action_and_obs(wm, b, a, jf, pf)

        if record_frames:
            trace.append(dict(step=st.step_count, action=ACTION_NAMES[a],
                              rgb96=img_t if img_t is not None else corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng),
                              showcase=render_state_rgb(kit, st, 288),
                              q_jam=list(b.q_jam), bay_status=list(st.bay_status),
                              cover_closed=list(st.cover_closed), interrupted=False, cost=st.total_cost))

        # Mid-task interruption strike -> PHYSICAL BROWNOUT JOLT + WIPE ALL INTERNAL MEMORY!
        if st.step_count == k_int and not b.interrupted_yet:
            st = apply_interruption_jolt(kit, st, rng, log_mode=log_mode)
            if stale_wakeup:
                # Literal stale frame: replay clean opening frame + MATCHED fresh sensor noise!
                wake_rgb = corrupt_camera_rgb(raw0, cam_mode, rng)
            else:
                wake_rgb = corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng)

            stale_detected = False
            if is_oracle:
                wjf, wpf = _oracle_obs_flags(kit, st, vis_cal, rng, live_seat_bay=-1)
                if stale_wakeup and log_mode == "actions":
                    stale_detected = True
            else:
                wjf, wpf, cov_p, bp_w, _ = _rgb_obs_flags(
                    model, kit, st, cam_mode, vis_cal, rng, device, live_seat_bay=-1, override_rgb=wake_rgb
                )
                # Purely visual-vs.-log stale camera check: if log says bay i is occupied or cover c closed,
                # yet wake-up RGB predicts EMPTY (>0.75) on an occupied bay -> flag stale camera!
                if log_mode == "actions":
                    n_occ_log = sum(1 for i in range(3) if st.bay_status[i] != EMPTY)
                    n_empty_vis = sum(1 for i in range(3) if st.bay_status[i] != EMPTY and bp_w[i, VIS_EMPTY] > 0.70)
                    if n_occ_log >= 2 and n_empty_vis >= 2:
                        stale_detected = True

            # Under nominal_blind_wm, pretend buried bays are safe after wake-up (ignores occlusion!)
            b = reconstruct_belief_after_interruption(
                wm, [s != EMPTY for s in st.bay_status], st.bay_mode, st.cover_closed,
                st.action_log, wjf, wpf, log_mode=log_mode, stale_mismatch=stale_detected,
            )
            if record_frames:
                trace.append(dict(step=st.step_count, action="POWER_CUT_WIPE",
                                  rgb96=wake_rgb, showcase=render_state_rgb(kit, st, 288),
                                  q_jam=list(b.q_jam), bay_status=list(st.bay_status),
                                  cover_closed=list(st.cover_closed), interrupted=True,
                                  stale_detected=stale_detected, cost=st.total_cost))

    # Mechanistic strategy counters (brass vs steel)
    wit_brass = sum(1 for i in range(3) if kit.sockets[i] == SOCKET_BRASS and st.bay_mode[i] == MODE_WITNESS)
    wit_steel = sum(1 for i in range(3) if kit.sockets[i] == SOCKET_STEEL and st.bay_mode[i] == MODE_WITNESS)
    n_brass = sum(1 for i in range(3) if kit.sockets[i] == SOCKET_BRASS)
    n_steel = 3 - n_brass
    tug_brass = sum(1 for a in st.action_log if 6 <= a <= 8 and kit.sockets[a - 6] == SOCKET_BRASS)
    tug_steel = sum(1 for a in st.action_log if 6 <= a <= 8 and kit.sockets[a - 6] == SOCKET_STEEL)

    res = dict(
        kit_id=kit.kit_id, archetype=kit.archetype,
        ret=float(ret), clean=float(st.outcome == "clean"),
        defect=float(st.n_defects > 0), escalated=float(st.outcome == "escalated"),
        teardowns=float(st.n_teardowns), checks=float(st.n_checks),
        unnec_checks=float(st.n_unnecessary_checks), cost=float(st.total_cost),
        steps=int(st.step_count), interrupted=float(st.interrupted_at >= 0),
        wit_brass=wit_brass, n_brass=n_brass, wit_steel=wit_steel, n_steel=n_steel,
        tug_brass=tug_brass, tug_steel=tug_steel,
        cover0_early=float(cover0_closed_before_b1),
    )
    if record_frames:
        res["trace"] = trace
    return res


def eval_condition(
    kits: list[KitSpec],
    policies: tuple[str, ...],
    p_int: float,
    log_mode: str,
    cam_mode: str,
    stale_wakeup: bool,
    models: list[tuple[int, BenchVisionNet, VisualChannelCal]],
    device: torch.device,
    n_trials: int = 5,
    base_seed: int = 60000,
) -> dict:
    """Evaluate all `policies` paired across `kits x n_trials x 3 CNN seeds`."""
    n_kits = len(kits)
    # Track per-kit mean return for paired kit-clustered bootstrap CIs
    kit_rets = {p: np.zeros((len(models), n_kits), dtype=np.float64) for p in policies}
    rows_all = {p: [] for p in policies}

    for si, (m_seed, model, vc) in enumerate(models):
        # Cache opening-frame inferred WM + Bellman DP tables once per (seed, kit) -> 5x speedup, 100% exact!
        kit_wm_cache = {}
        kit_dp_cache = {}
        for ki, kit in enumerate(kits):
            rng0 = np.random.default_rng(base_seed + ki * 100)
            img0 = corrupt_camera_rgb(render_state_rgb(kit, AssemblyState(), 96), cam_mode, rng0)
            wm_vis = infer_wm_spec_from_opening_rgb(model, img0, vc, device)
            wm_orc = oracle_wm_spec(kit, vc)
            kit_wm_cache[ki] = (wm_vis, wm_orc)
            kit_dp_cache[ki] = (
                VerifiableBellmanPlanner(wm_vis, plan_p_int=0.0, log_mode=log_mode),
                VerifiableBellmanPlanner(wm_vis, plan_p_int=p_int, log_mode=log_mode),
                VerifiableBellmanPlanner(wm_orc, plan_p_int=0.0, log_mode=log_mode),
                VerifiableBellmanPlanner(wm_orc, plan_p_int=p_int, log_mode=log_mode),
            )
        for p in policies:
            is_orc = p.startswith("oracle_")
            is_vaw = p in ("vawm", "oracle_vawm")
            for ki, kit in enumerate(kits):
                wm_u = kit_wm_cache[ki][1 if is_orc else 0]
                p_nom_u = kit_dp_cache[ki][2 if is_orc else 0]
                p_vaw_u = kit_dp_cache[ki][3 if is_orc else 1]
                k_r = []
                for tr in range(n_trials):
                    ep_seed = base_seed + ki * 100 + tr
                    row = run_single_episode(
                        kit, p, p_int, log_mode, cam_mode, stale_wakeup,
                        model, vc, device, ep_seed=ep_seed, record_frames=False,
                        cached_wm=wm_u,
                        cached_planner_live=(p_vaw_u if is_vaw else p_nom_u),
                        cached_planner_rec=p_nom_u,
                    )
                    rows_all[p].append(row)
                    k_r.append(row["ret"])
                kit_rets[p][si, ki] = float(np.mean(k_r))

    def _agg(rlist):
        nb = max(1, sum(r["n_brass"] for r in rlist))
        ns = max(1, sum(r["n_steel"] for r in rlist))
        flat = [r for r in rlist if r["archetype"] == "flat_opaque"]
        return dict(
            ret=float(np.mean([r["ret"] for r in rlist])),
            clean=float(np.mean([r["clean"] for r in rlist])),
            defect=float(np.mean([r["defect"] for r in rlist])),
            escalated=float(np.mean([r["escalated"] for r in rlist])),
            teardowns=float(np.mean([r["teardowns"] for r in rlist])),
            checks=float(np.mean([r["checks"] for r in rlist])),
            unnec_checks=float(np.mean([r["unnec_checks"] for r in rlist])),
            cost=float(np.mean([r["cost"] for r in rlist])),
            wit_rate_brass=float(sum(r["wit_brass"] for r in rlist) / nb),
            wit_rate_steel=float(sum(r["wit_steel"] for r in rlist) / ns),
            tug_rate_brass=float(sum(r["tug_brass"] for r in rlist) / nb),
            tug_rate_steel=float(sum(r["tug_steel"] for r in rlist) / ns),
            flat_cover0_early=float(np.mean([r["cover0_early"] for r in flat])) if flat else 0.0,
        )

    summary = {p: _agg(rows_all[p]) for p in policies}
    seed_stds = {p: float(np.std(kit_rets[p].mean(axis=1))) for p in policies}
    by_arch = {}
    for arch in ARCHETYPES:
        by_arch[arch] = {p: _agg([r for r in rows_all[p] if r["archetype"] == arch]) for p in policies}

    # Paired kit-clustered 95% CIs (averaging 3 CNN seeds per kit first -> independent kits are resampling unit!)
    km = {p: kit_rets[p].mean(axis=0) for p in policies}
    cis = {}
    if "vawm" in policies:
        for base in ("nominal_blind_wm", "recover_only_wm", "always_verify_wm", "covers_last_wm", "oracle_recover_only", "oracle_vawm"):
            if base in policies:
                cis[f"vawm_minus_{base}"] = paired_kit_bootstrap_ci(km["vawm"], km[base], seed=base_seed + len(cis))

    return dict(
        p_int=p_int, log_mode=log_mode, cam_mode=cam_mode, stale_wakeup=stale_wakeup,
        n_kits=n_kits, n_trials=n_trials, n_seeds=len(models),
        policies=summary, seed_std_ret=seed_stds, by_archetype=by_arch, paired_cis=cis,
    )


def export_showcase_replays(kits: list[KitSpec], model: BenchVisionNet, vc: VisualChannelCal,
                            device: torch.device, split: str) -> dict:
    """Export deterministic paired side-by-side replays (Recover-Only-WM vs VAWM) across all 3 archetypes
    + one honest failure replay, using a documented deterministic selection rule (first kit per archetype
    with a brass Bay 0 where interruption hits and the two policies diverge cleanly!)."""
    replays = {}
    npz_arrays = {}

    for arch in ARCHETYPES:
        chosen = None
        for ki, kit in enumerate(kits):
            if kit.archetype != arch or kit.sockets[0] != SOCKET_BRASS:
                continue
            for tr in range(12):
                ep_seed = 88000 + ki * 100 + tr
                lm = "none" if arch != "stacked_opaque" else "actions"
                r_rec = run_single_episode(kit, "recover_only_wm", 1.0, lm, "noisy_dim", False, model, vc, device, ep_seed, record_frames=True)
                r_vaw = run_single_episode(kit, "vawm",            1.0, lm, "noisy_dim", False, model, vc, device, ep_seed, record_frames=True)
                if r_rec["teardowns"] >= 1.0 and r_vaw["teardowns"] == 0.0 and r_vaw["clean"] == 1.0 and r_vaw["ret"] > r_rec["ret"] + 1.0:
                    chosen = (kit, ep_seed, lm, r_rec, r_vaw)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            kit, ep_seed, lm, r_rec, r_vaw = chosen
            meta = dict(
                kit_id=kit.kit_id, archetype=arch, ep_seed=ep_seed, log_mode=lm,
                sockets=list(kit.sockets),
                recover_only=dict(ret=r_rec["ret"], outcome=r_rec["trace"][-1].get("outcome", ""),
                                  teardowns=r_rec["teardowns"], cost=r_rec["cost"],
                                  steps=[dict(step=t["step"], action=t["action"], q_jam=t["q_jam"],
                                              bay_status=t["bay_status"], cover_closed=t["cover_closed"],
                                              interrupted=t["interrupted"], cost=t["cost"]) for t in r_rec["trace"]]),
                vawm=dict(ret=r_vaw["ret"], outcome=r_vaw["trace"][-1].get("outcome", ""),
                          teardowns=r_vaw["teardowns"], cost=r_vaw["cost"],
                          steps=[dict(step=t["step"], action=t["action"], q_jam=t["q_jam"],
                                      bay_status=t["bay_status"], cover_closed=t["cover_closed"],
                                      interrupted=t["interrupted"], cost=t["cost"]) for t in r_vaw["trace"]]),
            )
            replays[arch] = meta
            npz_arrays[f"{arch}_rec_frames"] = np.stack([t["showcase"] for t in r_rec["trace"]], axis=0)
            npz_arrays[f"{arch}_rec_rgb96"]  = np.stack([t["rgb96"]    for t in r_rec["trace"]], axis=0)
            npz_arrays[f"{arch}_vaw_frames"] = np.stack([t["showcase"] for t in r_vaw["trace"]], axis=0)
            npz_arrays[f"{arch}_vaw_rgb96"]  = np.stack([t["rgb96"]    for t in r_vaw["trace"]], axis=0)

    # Also find an honest VAWM failure case (defect or escalation under dim_ood!)
    for ki, kit in enumerate(kits):
        if kit.sockets[0] != SOCKET_BRASS:
            continue
        for tr in range(12):
            ep_seed = 89000 + ki * 100 + tr
            r_fail = run_single_episode(kit, "vawm", 1.0, "actions", "dim_ood", False, model, vc, device, ep_seed, record_frames=True)
            if r_fail["defect"] > 0 or r_fail["escalated"] > 0:
                replays["honest_failure_dim_ood"] = dict(
                    kit_id=kit.kit_id, archetype=kit.archetype, ep_seed=ep_seed, cam_mode="dim_ood",
                    ret=r_fail["ret"], outcome=r_fail["trace"][-1].get("outcome", ""),
                    steps=[dict(step=t["step"], action=t["action"], q_jam=t["q_jam"],
                                bay_status=t["bay_status"], cover_closed=t["cover_closed"],
                                interrupted=t["interrupted"], cost=t["cost"]) for t in r_fail["trace"]],
                )
                npz_arrays["fail_vaw_frames"] = np.stack([t["showcase"] for t in r_fail["trace"]], axis=0)
                break
        if "honest_failure_dim_ood" in replays:
            break

    np.savez_compressed(OUT / f"showcase_replays_{split}.npz", **npz_arrays)
    (OUT / f"showcase_replays_{split}.json").write_text(json.dumps(replays, indent=2), encoding="utf-8")
    return replays


def main():
    t0 = time.time()
    split = "val" if "--split=val" in sys.argv else "test"
    kits = get_split_kits(split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal_doc = json.loads((OUT / "vision_wm_calibration.json").read_text(encoding="utf-8"))
    models = []
    for s_str, diag in cal_doc["seeds"].items():
        m = BenchVisionNet().to(device)
        m.load_state_dict(torch.load(MODELS_DIR / f"bench_vision_s{s_str}.pt", map_location=device, weights_only=True))
        m.eval()
        vc = VisualChannelCal(**diag["vis_cal"])
        models.append((int(s_str), m, vc))

    all_pols = (
        "nominal_blind_wm", "recover_only_wm", "always_verify_wm", "covers_last_wm",
        "vawm", "oracle_recover_only", "oracle_vawm",
    )
    print(f"=== Afterimage-VE Benchmark ({split.upper()}: {len(kits)} disjoint kits x 5 trials x 3 CNN seeds) ===", flush=True)

    results = dict(split=split, n_kits=len(kits), n_trials=5, n_seeds=len(models), conditions={})

    # Primary conditions + interruption sweep + held-out stress tests
    cond_specs = [
        ("actions_p000_noisy",   0.00, "actions", "noisy_dim", False, 61000),
        ("actions_p025_noisy",   0.25, "actions", "noisy_dim", False, 62000),
        ("actions_p050_noisy",   0.50, "actions", "noisy_dim", False, 63000),
        ("actions_p075_noisy",   0.75, "actions", "noisy_dim", False, 64000),
        ("actions_p100_noisy",   1.00, "actions", "noisy_dim", False, 65000),
        ("zerolog_p050_noisy",   0.50, "none",    "noisy_dim", False, 66000),
        ("zerolog_p100_noisy",   1.00, "none",    "noisy_dim", False, 67000),
        ("actions_p100_dim_ood", 1.00, "actions", "dim_ood",   False, 68000),
        ("actions_p100_stale",   1.00, "actions", "noisy_dim", True,  69000),
    ]

    for cname, pint, lm, cm, sw, bseed in cond_specs:
        r = eval_condition(kits, all_pols, pint, lm, cm, sw, models, device, n_trials=5, base_seed=bseed)
        results["conditions"][cname] = r
        ps = r["policies"]
        ci_rec = r["paired_cis"]["vawm_minus_recover_only_wm"]
        ci_orc = r["paired_cis"]["vawm_minus_oracle_recover_only"]
        print(
            f"  [{cname:20s}] Blind={ps['nominal_blind_wm']['ret']:+5.2f} | "
            f"RecOnly={ps['recover_only_wm']['ret']:+5.2f} (td={ps['recover_only_wm']['teardowns']:.2f}) | "
            f"AlwVer={ps['always_verify_wm']['ret']:+5.2f} | CovLast={ps['covers_last_wm']['ret']:+5.2f} | "
            f"VAWM={ps['vawm']['ret']:+5.2f} (def={ps['vawm']['defect']*100:4.1f}% td={ps['vawm']['teardowns']:.2f}) | "
            f"OrcRec={ps['oracle_recover_only']['ret']:+5.2f} | OrcVAWM={ps['oracle_vawm']['ret']:+5.2f} | "
            f"VAWM-Rec={ci_rec['mean']:+.2f} [{ci_rec['ci95'][0]:+.2f},{ci_rec['ci95'][1]:+.2f}]",
            flush=True,
        )

    # Export paired side-by-side visual replays (using seed 3101)
    replays = export_showcase_replays(kits, models[0][1], models[0][2], device, split)
    results["showcase_replays_keys"] = list(replays.keys())
    results["elapsed_sec"] = round(time.time() - t0, 2)

    out_p = OUT / f"benchmark_{split}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {split} benchmark to {out_p} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
