"""Train & evaluate Post-Reset Identifiability World Models (`PRI-WM`) vs. matched hard baselines.

Strict Train (160) / Val (48) / Test (72) separation:
  - Run `--split=val` first to train 3 seeds strictly on the 160 training kits and validate on the 48 val kits.
  - Freeze code & checkpoints, then run `--split=test --eval-only` ONCE on the 72 completely unseen test kits.
"""
from __future__ import annotations

import json
import sys
import time
import numpy as np
import torch

from verifiable_exec.pri_env import (
    PRIKitSpec, PRIState, Economics,
    ECON_DEFAULT, ECON_LOW_STAKES, ECON_HIGH_STAKES, ECON_CHEAP_LOCK, ECON_EXPENSIVE_REOPEN,
    COVER_HIDES, COVER_REVEALS, COVER_NEUTRAL, COVER_TYPES,
    SOCKET_BRASS, SOCKET_STEEL, P_JAM_BY_SOCKET,
    EMPTY, SEATED, JAMMED,
    N_PRI_ACTIONS, ACT_CLOSE_C0, ACT_REOPEN_C0, ACT_FINISH, ACT_ESCALATE,
    get_pri_split_kits, pri_legal_actions, pri_step, pri_apply_interruption_jolt,
    render_pri_rgb, corrupt_pri_rgb,
)
from verifiable_exec.pri_models import (
    PRI_OUT, PRI_MODELS,
    REP_SEATED, REP_JAMMED, REP_UNREAD,
    B_EMPTY, B_LOCKED, B_VERIFIED, B_RISKY, B_SUSPECT,
    sha256_short,
    PRIObserverCNN, train_pri_observer, observer_check_reports,
    PRICheckModel, train_pri_check_model,
    PRIPlanner, _bayes_pjam_from_report,
    MatchedNeuralBaseline, train_matched_neural_baseline, pack_obs_vis,
    encode_runtime_cond, _lmask_pri, _log_cnt_pri,
)
from verifiable_exec.eval_benchmark import paired_kit_bootstrap_ci


# =====================================================================
# 1. EXACT ORACLE CHANNELS (FOR UPPER-BOUND COMPARATOR ONLY!)
# =====================================================================
def _oracle_channels_for_kit(kit: PRIKitSpec) -> tuple[np.ndarray, np.ndarray]:
    """Exact theoretical 2x3 check-report channels for the exact symbolic upper bound `Oracle-PRI`."""
    M_open = np.zeros((3, 2, 3), dtype=np.float32)
    M_cls = np.zeros((3, 2, 3), dtype=np.float32)
    # Clear readable bays: ~98% accurate, 1% wrong, 1% unread
    clear = np.array([[0.98, 0.01, 0.01], [0.01, 0.98, 0.01]], dtype=np.float32)
    blind = np.array([[0.01, 0.01, 0.98], [0.01, 0.01, 0.98]], dtype=np.float32)
    M_open[1] = clear; M_open[2] = clear
    M_cls[1] = clear; M_cls[2] = clear
    if kit.cover_type == COVER_HIDES:
        M_open[0] = clear; M_cls[0] = blind
    elif kit.cover_type == COVER_REVEALS:
        M_open[0] = blind; M_cls[0] = clear
    else:
        M_open[0] = clear; M_cls[0] = clear
    return M_open, M_cls


# =====================================================================
# 2. EPISODE RUNNERS FOR ALL 7 PAIRED COMPARATORS (IDENTICAL FAULT DRAWS!)
# =====================================================================
@torch.no_grad()
def run_pri_planner_episode(
    kit: PRIKitSpec, obs_model: PRIObserverCNN, check_model: PRICheckModel, flat_M: np.ndarray,
    mode: str,  # "pri_wm" | "pri_no_check" | "recover_only" | "verify_and_log" | "oracle_pri"
    econ: Economics, p_int: float, cam_access: str, post_close_jolt: bool, log_mode: str,
    tau_read: float, device: torch.device, ep_seed: int,
) -> dict:
    # Separate RNG streams so physical fault draws are strictly paired across camera/policy variations!
    rng_phys = np.random.default_rng(ep_seed)
    rng_cam = np.random.default_rng(ep_seed + 55555)
    will_int = bool(rng_phys.random() < p_int)
    m_int = int(rng_phys.integers(2, 4)) if will_int else 999

    st = PRIState()
    raw0 = render_pri_rgb(kit, st, 96)
    im0 = corrupt_pri_rgb(raw0, rng_cam, True)
    _, _, risk0, _ = observer_check_reports(obs_model, im0[None], device, tau_read)

    if mode == "oracle_pri":
        p_jam = tuple(P_JAM_BY_SOCKET[kit.sockets[i]] for i in range(3))
        M_open, M_cls = _oracle_channels_for_kit(kit)
    else:
        p_jam = tuple(float(np.clip(risk0[0, i], 0.02, 0.50)) for i in range(3))
        if mode == "pri_no_check":
            M_open, M_cls = flat_M.copy(), flat_M.copy()
        else:
            M_open, M_cls = check_model.predict_channels(im0, device)

    plan_p = 0.0 if mode in ("recover_only", "verify_and_log") else p_int
    planner = PRIPlanner(p_jam, M_open, M_cls, econ, plan_p, cam_access, post_close_jolt, log_mode)

    b_state = [B_EMPTY, B_EMPTY, B_EMPTY]
    p_post = [p_jam[0], p_jam[1], p_jam[2]]
    interrupted = False
    reopened_once = False
    c0_early = False
    ret = 0.0
    pre_close_verified_b0 = False

    while not st.done:
        leg = pri_legal_actions(st)
        if not interrupted:
            if mode == "verify_and_log":
                # Practical Boeing-style baseline: seat 0 -> fix if torque jams -> log verified -> close Cover 0 immediately -> seat 1 -> seat 2 -> finish!
                if st.bay_status[0] == EMPTY:
                    a = 0
                elif b_state[0] == B_SUSPECT and 6 in leg:
                    a = 6
                elif not st.cover_closed and ACT_CLOSE_C0 in leg:
                    pre_close_verified_b0 = True
                    a = ACT_CLOSE_C0
                elif st.bay_status[1] == EMPTY:
                    a = 1
                elif b_state[1] == B_SUSPECT and 7 in leg:
                    a = 7
                elif st.bay_status[2] == EMPTY:
                    a = 2
                elif b_state[2] == B_SUSPECT and 8 in leg:
                    a = 8
                else:
                    a = ACT_FINISH if ACT_FINISH in leg else ACT_ESCALATE
            else:
                a = planner.choose_pre_action(tuple(b_state), st.cover_closed, st.arm_station, st.step_count)
            if a == ACT_CLOSE_C0 and (st.bay_status[1] == EMPTY or st.bay_status[2] == EMPTY):
                c0_early = True
        else:
            a = planner.choose_post_action(
                p_post, [s != EMPTY for s in st.bay_status], st.bay_locked,
                st.cover_closed, st.arm_station, leg, reopened_once,
            )
            if a == ACT_REOPEN_C0:
                reopened_once = True

        occ_before = sum(1 for x in st.bay_status if x != EMPTY)
        st, r, info = pri_step(kit, st, a, econ, rng_phys)
        occ_after = sum(1 for x in st.bay_status if x != EMPTY)
        ret += r
        if st.done:
            break

        # Update belief after live or post-wake action
        if not interrupted:
            if 0 <= a <= 2:
                b_state[a] = B_SUSPECT if info["live_torque_jam"] else B_VERIFIED
            elif 3 <= a <= 5:
                b_state[a - 3] = B_LOCKED
            elif 6 <= a <= 8:
                b_state[a - 6] = B_VERIFIED
        else:
            if 0 <= a <= 2:
                p_post[a] = 0.94 if info["live_torque_jam"] else 0.02
            elif 3 <= a <= 5:
                p_post[a - 3] = 0.01
            elif 6 <= a <= 8:
                p_post[a - 6] = 0.02 * p_post[a - 6]
            elif a in (ACT_CLOSE_C0, ACT_REOPEN_C0) and cam_access == "on":
                # Re-read Bay 0 visually when cover state changes (e.g. closing `cover_reveals` exposes indicator,
                # or reopening `cover_hides` exposes Bay 0!)
                im_t = corrupt_pri_rgb(render_pri_rgb(kit, st, 96), rng_cam, True)
                reps_t, _, _, _ = observer_check_reports(obs_model, im_t[None], device, tau_read)
                M_use = planner.M_closed[0] if st.cover_closed else planner.M_open[0]
                if not st.bay_locked[0]:
                    p_post[0] = _bayes_pjam_from_report(p_post[0], M_use, int(reps_t[0, 0]))

        # Mid-task interruption & memory wipe (triggers on occupied-bay milestone m_int in {2, 3}, zero stalling exploit!)
        if not interrupted and occ_after > occ_before and occ_after == m_int:
            st = pri_apply_interruption_jolt(kit, st, rng_phys, log_mode=log_mode, post_close_jolt=post_close_jolt)
            interrupted = True
            # Reconstruct post-reset posteriors strictly from physical lock state + wake-up camera (if on) + command log (if available)
            if cam_access == "on":
                im_w = corrupt_pri_rgb(render_pri_rgb(kit, st, 96), rng_cam, True)
                reps_w, _, _, _ = observer_check_reports(obs_model, im_w[None], device, tau_read)
                reps_bay = [int(reps_w[0, i]) for i in range(3)]
            else:
                reps_bay = [REP_UNREAD, REP_UNREAD, REP_UNREAD]

            for i in range(3):
                if st.bay_status[i] == EMPTY:
                    p_post[i] = p_jam[i]
                elif st.bay_locked[i]:
                    # Mechanical detent clip physically survived memory/log/camera loss!
                    p_post[i] = 0.01
                elif mode == "verify_and_log" and i == 0 and pre_close_verified_b0 and log_mode == "actions":
                    # Boeing-style verify-and-log trusts its pre-close log!
                    # Valid when post_close_jolt=False; silently stale when post_close_jolt=True!
                    p_post[i] = 0.02
                elif (not post_close_jolt) and log_mode == "actions" and ((i == 0 and st.cover_closed) or ((6 + i) in st.action_log)):
                    # Valid non-jolted command log confirms bay was closed after verification or already reseated
                    p_post[i] = 0.02
                else:
                    M_use = planner.M_closed[i] if (i == 0 and st.cover_closed) else planner.M_open[i]
                    p_post[i] = _bayes_pjam_from_report(p_jam[i], M_use, reps_bay[i])

    return dict(
        cover_type=kit.cover_type, unfamiliar_indicator=kit.unfamiliar_indicator,
        bay0_brass=(kit.sockets[0] == SOCKET_BRASS),
        ret=float(ret), clean=float(st.outcome == "clean"), defect=float(st.n_defects > 0),
        reopens=float(st.n_reopens), reseats=float(st.n_reseats), locks=float(st.n_locks),
        steps=float(st.step_count), travel=float(st.total_travel),
        escalated=float(st.outcome == "escalated"), c0_early=float(c0_early),
    )


@torch.no_grad()
def run_neural_baseline_episode(
    kit: PRIKitSpec, obs_model: PRIObserverCNN, n_model: MatchedNeuralBaseline,
    econ: Economics, p_int: float, cam_access: str, post_close_jolt: bool, log_mode: str,
    device: torch.device, ep_seed: int,
) -> dict:
    rng_phys = np.random.default_rng(ep_seed)
    rng_cam = np.random.default_rng(ep_seed + 55555)
    will_int = bool(rng_phys.random() < p_int)
    m_int = int(rng_phys.integers(2, 4)) if will_int else 999
    has_log = (log_mode == "actions")
    cond_np = encode_runtime_cond(econ, p_int, cam_access, log_mode)
    ct = torch.from_numpy(cond_np).unsqueeze(0).to(device) if n_model.use_cond else None

    st = PRIState()
    v0 = pack_obs_vis(obs_model, corrupt_pri_rgb(render_pri_rgb(kit, st, 96), rng_cam, True)[None], device, True)[0]
    v0_t = torch.from_numpy(v0).unsqueeze(0).to(device)
    z = n_model.encode_open(v0_t, ct)
    pcnt = np.zeros(N_PRI_ACTIONS, np.float32)
    interrupted = False
    c0_early = False
    ret = 0.0

    while not st.done:
        lmask = _lmask_pri(st)
        lk_np = np.array(st.bay_locked, np.float32)
        a = n_model.choose_action(z, lk_np, pcnt, st.step_count, lmask, interrupted, cond_np)
        if not interrupted and a == ACT_CLOSE_C0 and (st.bay_status[1] == EMPTY or st.bay_status[2] == EMPTY):
            c0_early = True
        occ_before = sum(1 for x in st.bay_status if x != EMPTY)
        st, r, info = pri_step(kit, st, a, econ, rng_phys)
        occ_after = sum(1 for x in st.bay_status if x != EMPTY)
        ret += r
        if st.done:
            break

        if not interrupted and occ_after > occ_before and occ_after == m_int:
            st = pri_apply_interruption_jolt(kit, st, rng_phys, log_mode=log_mode, post_close_jolt=post_close_jolt)
            interrupted = True
            vw = pack_obs_vis(obs_model, corrupt_pri_rgb(render_pri_rgb(kit, st, 96), rng_cam, True)[None], device, cam_on=(cam_access == "on"))[0]
            lcw = _log_cnt_pri(st.action_log, has_log)
            z = n_model.encode_wake(
                v0_t, torch.from_numpy(vw).unsqueeze(0).to(device),
                torch.from_numpy(np.array(st.bay_locked, np.float32)).unsqueeze(0).to(device),
                torch.from_numpy(lcw).unsqueeze(0).to(device),
                torch.from_numpy(_lmask_pri(st)).unsqueeze(0).to(device),
                torch.tensor([float(has_log)], device=device),
                torch.tensor([st.step_count / 16.0], device=device), ct,
            )
            pcnt = lcw.copy()
        else:
            pcnt[a] = min(1.0, pcnt[a] + 1.0 / 3.0)
            use_cam_now = (not interrupted) or (cam_access == "on")
            vn = pack_obs_vis(obs_model, corrupt_pri_rgb(render_pri_rgb(kit, st, 96), rng_cam, True)[None], device, cam_on=use_cam_now)[0]
            a_t = torch.tensor([a], device=device)
            vn_t = torch.from_numpy(vn).unsqueeze(0).to(device)
            lk_t = torch.from_numpy(np.array(st.bay_locked, np.float32)).unsqueeze(0).to(device)
            pc_t = torch.from_numpy(pcnt).unsqueeze(0).to(device)
            tq_t = torch.tensor([float(info["live_torque_jam"])], device=device)
            is_t = torch.tensor([float(0 <= a <= 2)], device=device)
            sf_t = torch.tensor([st.step_count / 16.0], device=device)
            z = n_model.step_post(z, a_t, vn_t, lk_t, pc_t, tq_t, is_t, sf_t) if interrupted else n_model.step_live(z, a_t, vn_t, lk_t, pc_t, tq_t, is_t, sf_t)

    return dict(
        cover_type=kit.cover_type, unfamiliar_indicator=kit.unfamiliar_indicator,
        bay0_brass=(kit.sockets[0] == SOCKET_BRASS),
        ret=float(ret), clean=float(st.outcome == "clean"), defect=float(st.n_defects > 0),
        reopens=float(st.n_reopens), reseats=float(st.n_reseats), locks=float(st.n_locks),
        steps=float(st.step_count), travel=float(st.total_travel),
        escalated=float(st.outcome == "escalated"), c0_early=float(c0_early),
    )


# =====================================================================
# 3. AUDIT LEARNED CHECK-REPORT PREDICTIONS VS ACTUAL FROZEN OBSERVER
# =====================================================================
@torch.no_grad()
def audit_check_predictions(eval_kits: list[PRIKitSpec], obs_models, check_models, tau_read: float, device: torch.device) -> dict:
    """Measure exact learned `PRICheckModel` probabilities vs. empirical frozen-observer reports
    across cover_hides, cover_reveals (familiar & unfamiliar separately!), and cover_neutral."""
    rng = np.random.default_rng(66000)
    groups = ("cover_hides", "cover_reveals_fam", "cover_reveals_unfam", "cover_neutral")
    res = {}
    for gname in groups:
        sub = [k for k in eval_kits if (
            (gname == "cover_hides" and k.cover_type == COVER_HIDES)
            or (gname == "cover_reveals_fam" and k.cover_type == COVER_REVEALS and not k.unfamiliar_indicator)
            or (gname == "cover_reveals_unfam" and k.cover_type == COVER_REVEALS and k.unfamiliar_indicator)
            or (gname == "cover_neutral" and k.cover_type == COVER_NEUTRAL)
        )]
        if not sub:
            continue
        g_out = {}
        for c_flag, cname in ((False, "open"), (True, "closed")):
            pred_s, pred_j, emp_s, emp_j = [], [], [], []
            for obs_m, chk_m in zip(obs_models, check_models):
                for kit in sub:
                    im0 = corrupt_pri_rgb(render_pri_rgb(kit, PRIState(), 96), rng, True)
                    mo, mc = chk_m.predict_channels(im0, device)
                    M = mc[0] if c_flag else mo[0]  # Bay 0 (2, 3)
                    pred_s.append(M[0]); pred_j.append(M[1])
                    # Empirical frozen observer reports on 4 matched seated/jammed renders
                    s_ok = PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=c_flag)
                    s_jm = PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=c_flag)
                    r_ok, _, _, _ = observer_check_reports(obs_m, np.stack([corrupt_pri_rgb(render_pri_rgb(kit, s_ok, 96), rng, True) for _ in range(4)]), device, tau_read)
                    r_jm, _, _, _ = observer_check_reports(obs_m, np.stack([corrupt_pri_rgb(render_pri_rgb(kit, s_jm, 96), rng, True) for _ in range(4)]), device, tau_read)
                    emp_s.append([float(np.mean(r_ok[:, 0] == r)) for r in range(3)])
                    emp_j.append([float(np.mean(r_jm[:, 0] == r)) for r in range(3)])
            ps_m, pj_m = np.mean(pred_s, axis=0), np.mean(pred_j, axis=0)
            es_m, ej_m = np.mean(emp_s, axis=0), np.mean(emp_j, axis=0)
            g_out[cname] = dict(
                pred_given_seated=[round(float(x), 3) for x in ps_m],
                pred_given_jammed=[round(float(x), 3) for x in pj_m],
                emp_given_seated=[round(float(x), 3) for x in es_m],
                emp_given_jammed=[round(float(x), 3) for x in ej_m],
                l1_err=round(float(0.5 * (np.abs(ps_m - es_m).sum() + np.abs(pj_m - ej_m).sum())), 3),
            )
        res[gname] = dict(n_kits=len(sub), **g_out)
    return res


def main():
    t0 = time.time()
    split = "val" if "--split=val" in sys.argv else "test"
    eval_only = "--eval-only" in sys.argv
    seed1_only = "--seed1-only" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    PRI_OUT.mkdir(parents=True, exist_ok=True)
    PRI_MODELS.mkdir(parents=True, exist_ok=True)

    train_kits = get_pri_split_kits("train")
    eval_kits = get_pri_split_kits(split)
    tau_read = 0.78
    n_seeds = 1 if seed1_only else 3

    print(f"=== PRI-WM Training & Evaluation ({split.upper()}, {len(eval_kits)} kits, seeds={n_seeds}, device={device}) ===", flush=True)

    obs_models, check_models, flat_Ms, nf_models, nc_models = [], [], [], [], []
    hashes = {}
    param_counts = {}

    for si in range(n_seeds):
        s_obs, s_chk, s_nf, s_nc = 5101 + si, 5201 + si, 5301 + si, 5401 + si
        p_obs = PRI_MODELS / f"pri_observer_s{s_obs}.pt"
        p_chk = PRI_MODELS / f"pri_check_s{s_chk}.pt"
        p_flt = PRI_MODELS / f"pri_flat_s{s_chk}.npy"
        p_nf = PRI_MODELS / f"neural_fixed_s{s_nf}.pt"
        p_nc = PRI_MODELS / f"neural_cond_s{s_nc}.pt"

        # 1. Frozen visual observer
        if eval_only and p_obs.exists():
            om = PRIObserverCNN().to(device)
            om.load_state_dict(torch.load(p_obs, map_location=device, weights_only=True))
            om.eval()
            dt_o = 0.0
        else:
            ts = time.time()
            om = train_pri_observer(train_kits, s_obs, device)
            torch.save(om.state_dict(), p_obs)
            dt_o = time.time() - ts

        # 2. Learned cost-free post-reset check-report predictor
        if eval_only and p_chk.exists() and p_flt.exists():
            cm = PRICheckModel().to(device)
            cm.load_state_dict(torch.load(p_chk, map_location=device, weights_only=True))
            cm.eval()
            fm = np.load(p_flt)
            dt_c = 0.0
        else:
            ts = time.time()
            cm, fm = train_pri_check_model(train_kits, om, s_chk, device, tau_read)
            torch.save(cm.state_dict(), p_chk)
            np.save(p_flt, fm)
            dt_c = time.time() - ts

        # 3. Fixed-training Neural-VAWM baseline
        if eval_only and p_nf.exists():
            nf = MatchedNeuralBaseline(use_cond=False).to(device)
            nf.load_state_dict(torch.load(p_nf, map_location=device, weights_only=True))
            nf.eval()
            dt_nf = 0.0
        else:
            ts = time.time()
            nf = train_matched_neural_baseline(train_kits, om, use_cond=False, seed=s_nf, device=device)
            torch.save(nf.state_dict(), p_nf)
            dt_nf = time.time() - ts

        # 4. Cost- & Camera-Conditioned Neural-VAWM baseline
        if eval_only and p_nc.exists():
            nc = MatchedNeuralBaseline(use_cond=True).to(device)
            nc.load_state_dict(torch.load(p_nc, map_location=device, weights_only=True))
            nc.eval()
            dt_nc = 0.0
        else:
            ts = time.time()
            nc = train_matched_neural_baseline(train_kits, om, use_cond=True, seed=s_nc, device=device)
            torch.save(nc.state_dict(), p_nc)
            dt_nc = time.time() - ts

        obs_models.append(om); check_models.append(cm); flat_Ms.append(fm)
        nf_models.append(nf); nc_models.append(nc)
        for p in (p_obs, p_chk, p_flt, p_nf, p_nc):
            hashes[p.name] = sha256_short(p)
        param_counts = dict(
            observer=sum(p.numel() for p in om.parameters()),
            pri_check=sum(p.numel() for p in cm.parameters()),
            neural_fixed=sum(p.numel() for p in nf.parameters()),
            neural_cond=sum(p.numel() for p in nc.parameters()),
        )
        print(f"  Seed {si+1}/{n_seeds} ready (obs {dt_o:.1f}s, check {dt_c:.1f}s, n_fix {dt_nf:.1f}s, n_cond {dt_nc:.1f}s)", flush=True)

    # Audit learned post-reset check-report predictions vs actual frozen observer!
    chk_audit = audit_check_predictions(eval_kits, obs_models, check_models, tau_read, device)
    print("\n--- Learned Post-Reset Check-Report Audit (Bay 0: [P(S), P(J), P(U)]) ---", flush=True)
    for gname, gd in chk_audit.items():
        print(f"  {gname:20s} (n={gd['n_kits']:2d}) | "
              f"OPEN  pred S={gd['open']['pred_given_seated']} J={gd['open']['pred_given_jammed']} (emp S={gd['open']['emp_given_seated']} J={gd['open']['emp_given_jammed']}) | "
              f"CLOSED pred S={gd['closed']['pred_given_seated']} J={gd['closed']['pred_given_jammed']} (emp S={gd['closed']['emp_given_seated']} J={gd['closed']['emp_given_jammed']})",
              flush=True)

    # Evaluate across ALL 8 decisive runtime regimes (ZERO retraining!)
    conds = [
        ("default_cam_on",       ECON_DEFAULT,          1.0, "on",  True,  "actions", 91000),
        ("cam_off_zerolog",      ECON_DEFAULT,          1.0, "off", True,  "none",    91000),  # SAME fault seeds as default_cam_on!
        ("low_stakes_ood",       ECON_LOW_STAKES,       1.0, "on",  True,  "actions", 93000),
        ("high_stakes_ood",      ECON_HIGH_STAKES,      1.0, "on",  True,  "actions", 94000),
        ("cheap_lock_ood",       ECON_CHEAP_LOCK,       1.0, "on",  True,  "actions", 95000),
        ("expensive_reopen_ood", ECON_EXPENSIVE_REOPEN, 1.0, "on",  True,  "actions", 96000),
        ("record_valid_no_jolt", ECON_DEFAULT,          1.0, "on",  False, "actions", 97000),
        ("no_interruption",      ECON_DEFAULT,          0.0, "on",  True,  "actions", 98000),
    ]
    n_trials = 5
    pols = ("pri_wm", "pri_no_check", "neural_fixed", "neural_cond", "verify_and_log", "recover_only", "oracle_pri")
    out_conds = {}

    print("\n--- Paired Runtime Evaluation Across All 8 Regimes (ZERO Retraining!) ---", flush=True)
    for cname, econ, pint, cam, pcj, lm, bseed in conds:
        kit_rets = {p: np.zeros((n_seeds, len(eval_kits))) for p in pols}
        rows_all = {p: [] for p in pols}

        for si in range(n_seeds):
            om, cm, fm, nf, nc = obs_models[si], check_models[si], flat_Ms[si], nf_models[si], nc_models[si]
            for ki, kit in enumerate(eval_kits):
                k_acc = {p: [] for p in pols}
                for tr in range(n_trials):
                    es = bseed + ki * 100 + tr
                    res_map = {
                        "pri_wm":         run_pri_planner_episode(kit, om, cm, fm, "pri_wm",         econ, pint, cam, pcj, lm, tau_read, device, es),
                        "pri_no_check":   run_pri_planner_episode(kit, om, cm, fm, "pri_no_check",   econ, pint, cam, pcj, lm, tau_read, device, es),
                        "verify_and_log": run_pri_planner_episode(kit, om, cm, fm, "verify_and_log", econ, pint, cam, pcj, lm, tau_read, device, es),
                        "recover_only":   run_pri_planner_episode(kit, om, cm, fm, "recover_only",   econ, pint, cam, pcj, lm, tau_read, device, es),
                        "oracle_pri":     run_pri_planner_episode(kit, om, cm, fm, "oracle_pri",     econ, pint, cam, pcj, lm, tau_read, device, es),
                        "neural_fixed":   run_neural_baseline_episode(kit, om, nf, econ, pint, cam, pcj, lm, device, es),
                        "neural_cond":    run_neural_baseline_episode(kit, om, nc, econ, pint, cam, pcj, lm, device, es),
                    }
                    for pk, rv in res_map.items():
                        rows_all[pk].append(rv)
                        k_acc[pk].append(rv["ret"])
                for pk in pols:
                    kit_rets[pk][si, ki] = float(np.mean(k_acc[pk]))

        def _agg(rl):
            if not rl:
                return {}
            return dict(
                n=len(rl),
                ret=float(np.mean([r["ret"] for r in rl])),
                clean=float(np.mean([r["clean"] for r in rl])),
                defect=float(np.mean([r["defect"] for r in rl])),
                reopens=float(np.mean([r["reopens"] for r in rl])),
                reseats=float(np.mean([r["reseats"] for r in rl])),
                locks=float(np.mean([r["locks"] for r in rl])),
                steps=float(np.mean([r["steps"] for r in rl])),
                travel=float(np.mean([r["travel"] for r in rl])),
                escalated=float(np.mean([r["escalated"] for r in rl])),
                c0_early=float(np.mean([r["c0_early"] for r in rl])),
            )

        aggs = {p: _agg(rows_all[p]) for p in pols}
        # Causal 3-way reversal breakdown on matched brass Bay-0 kits + separate low-risk steel + unfamiliar indicator!
        causal_sub = {}
        for sub_name, pred_fn in (
            ("brass_hides",         lambda r: r["bay0_brass"] and r["cover_type"] == COVER_HIDES),
            ("brass_reveals_fam",   lambda r: r["bay0_brass"] and r["cover_type"] == COVER_REVEALS and not r["unfamiliar_indicator"]),
            ("brass_reveals_unfam", lambda r: r["bay0_brass"] and r["cover_type"] == COVER_REVEALS and r["unfamiliar_indicator"]),
            ("brass_neutral",       lambda r: r["bay0_brass"] and r["cover_type"] == COVER_NEUTRAL),
            ("steel_all",           lambda r: not r["bay0_brass"]),
        ):
            causal_sub[sub_name] = {p: _agg([r for r in rows_all[p] if pred_fn(r)]) for p in pols}

        km = {p: kit_rets[p].mean(axis=0) for p in pols}
        cis = {
            f"pri_wm_minus_{op}": paired_kit_bootstrap_ci(km["pri_wm"], km[op], seed=bseed + idx + 1)
            for idx, op in enumerate(("pri_no_check", "neural_fixed", "neural_cond", "verify_and_log", "recover_only", "oracle_pri"))
        }
        out_conds[cname] = dict(
            econ=econ.__dict__, p_int=pint, cam_access=cam, post_close_jolt=pcj, log_mode=lm,
            policies=aggs, causal_subgroups=causal_sub, paired_cis=cis,
            per_seed={p: [round(float(kit_rets[p][si].mean()), 4) for si in range(n_seeds)] for p in pols},
        )
        print(
            f"  [{cname:20s}] PRI-WM={aggs['pri_wm']['ret']:+6.2f} (def={aggs['pri_wm']['defect']*100:4.1f}%, td={aggs['pri_wm']['reopens']:.2f}, lck={aggs['pri_wm']['locks']:.2f}, esc={aggs['pri_wm']['escalated']*100:4.1f}%) | "
            f"NoChk={aggs['pri_no_check']['ret']:+6.2f} | NFix={aggs['neural_fixed']['ret']:+6.2f} | NCond={aggs['neural_cond']['ret']:+6.2f} | "
            f"V&L={aggs['verify_and_log']['ret']:+6.2f} | Rec={aggs['recover_only']['ret']:+6.2f} | Orc={aggs['oracle_pri']['ret']:+6.2f}",
            flush=True,
        )
        if cname in ("default_cam_on", "cam_off_zerolog", "low_stakes_ood", "high_stakes_ood"):
            cs = causal_sub
            print(
                f"      PRI-WM c0_early (brass): hides={cs['brass_hides']['pri_wm']['c0_early']*100:5.1f}% | "
                f"rev_fam={cs['brass_reveals_fam']['pri_wm']['c0_early']*100:5.1f}% | "
                f"rev_unfam={cs['brass_reveals_unfam']['pri_wm']['c0_early']*100:5.1f}% | "
                f"neutral={cs['brass_neutral']['pri_wm']['c0_early']*100:5.1f}% | "
                f"steel={cs['steel_all']['pri_wm']['c0_early']*100:5.1f}%",
                flush=True,
            )

    if seed1_only:
        print(f"\n[seed1-only] Finished {split} check in {round(time.time() - t0, 2)}s")
        return

    doc = dict(
        split=split, n_kits=len(eval_kits), n_trials=n_trials, n_seeds=n_seeds,
        tau_read=tau_read, param_counts=param_counts, ckpt_hashes=hashes,
        check_audit=chk_audit, conditions=out_conds, elapsed_sec=round(time.time() - t0, 2),
    )
    out_p = PRI_OUT / f"pri_wm_{split}.json"
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved PRI-WM {split} results to {out_p} in {doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
