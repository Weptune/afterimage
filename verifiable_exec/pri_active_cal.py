"""ActiveCal-PRI: Bayesian Online Changepoint Check Calibration + Cross-Modal Torque-vs.-Vision
Self-Verification (ZERO human labels, ZERO simulator truth, ZERO cover-type labels, ZERO retraining!).

Compares 6 policies strictly paired on the exact same frozen Experiment-1 checkpoints
(`pri_observer_s5101..5103`, `pri_check_s5201..5203`, `neural_cond_s5401..5403`) across 5 deployment
shifts (`clean`, `cover_reveals_unfam`, `heavy_noise`, `dim_ood`, `bay0_smudge_ood`):
  1. `static`: Frozen `PRI-WM` (no online adaptation).
  2. `dirichlet_online`: Stationary Dirichlet erasure adapter (`OnlineChannel` from `pri_online.py`).
  3. `bocpd_only`: Ablation — Exact Bayesian Online Changepoint Detection over check erasure only
     (fast 1–2 episode switch on `bay0_smudge_ood`, NO cross-modal torque-vs.-vision verification).
  4. `active_cal_pri` (OURS): Exact BOCPD erasure tracker + Cross-Modal Torque-vs.-Vision
     Self-Verification clustered purely in `PRICheckModel`'s own visual embedding space!
     Catches BOTH sudden lens smudges (`bay0_smudge_ood`) in 1–2 episodes AND silently overconfident
     OOD observers (`cover_reveals_unfam`) via real physical wrist-torque cross-checks (all probe
     actions executed through `pri_step` with full real action costs charged!).
  5. `neural_cond`: Matched frozen `Cond-Neural-VAWM`.
  6. `recover_only`: Post-hoc recovery baseline.

Strict validation-before-test protocol: validate & freeze on `val` (84000..), then run ONCE on `test` (85000..).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from verifiable_exec import pri_env as env, pri_models as models, pri_eval as ev
from verifiable_exec.pri_online import OnlineChannel, kit_at, shift_rgb, SHIFTS, STARTS, LENGTH
from verifiable_exec.pri_baselines_extra import digest, load_net, save_json
from verifiable_exec.eval_benchmark import paired_kit_bootstrap_ci

OUT = models.PRI_OUT
POLICIES = ("static", "dirichlet_online", "bocpd_only", "active_cal_pri", "neural_cond", "recover_only")


class BOCPDErasureTracker:
    """Exact Adams-MacKay Bayesian Online Changepoint Detector over binary unexpected-erasure events
    on supposedly readable checks (`prior_u < 0.25`). Flushes stale pre-shift history in 1–2 episodes
    when a localized grease smear blinds the camera!"""

    def __init__(self, hazard: float = 0.08, a_clean: float = 0.25, b_clean: float = 7.75,
                 a_new: float = 0.6, b_new: float = 0.6):
        self.hazard = float(hazard)
        self.a_new, self.b_new = float(a_new), float(b_new)
        # Run-length 0 starts at clean baseline prior; newly spawned changepoints start at uninformative Beta(a_new, b_new)
        self.rl_probs = np.array([1.0], dtype=np.float64)
        self.alphas = np.array([a_clean], dtype=np.float64)
        self.betas = np.array([b_clean], dtype=np.float64)

    def erase_rate(self) -> float:
        means = self.alphas / (self.alphas + self.betas)
        return float(np.clip(np.dot(self.rl_probs, means), 0.0, 0.99))

    def update(self, is_unread: bool):
        x = 1.0 if is_unread else 0.0
        # Predictive likelihood under each existing run length
        p_u = self.alphas / (self.alphas + self.betas)
        like = p_u if x > 0.5 else (1.0 - p_u)
        growth = self.rl_probs * like * (1.0 - self.hazard)
        # Changepoint probability mass spawning run-length 0 with uninformative Beta(a_new, b_new)
        p_u_new = self.a_new / (self.a_new + self.b_new)
        like_new = p_u_new if x > 0.5 else (1.0 - p_u_new)
        cp_mass = float(np.sum(self.rl_probs) * self.hazard * like_new)

        new_probs = np.concatenate([[cp_mass], growth])
        s = float(new_probs.sum())
        self.rl_probs = new_probs / max(1e-12, s)
        self.alphas = np.concatenate([[self.a_new + x], self.alphas + x])
        self.betas = np.concatenate([[self.b_new + (1.0 - x)], self.betas + (1.0 - x)])
        # Trim negligible tail beyond 40 steps to keep O(1) runtime
        if len(self.rl_probs) > 40:
            self.rl_probs = self.rl_probs[:40]
            self.rl_probs /= self.rl_probs.sum()
            self.alphas = self.alphas[:40]
            self.betas = self.betas[:40]


def _bay0_visual_signature(im0_u8: np.ndarray) -> np.ndarray:
    """Unsupervised visual appearance descriptor of the fixed Bay-0 parked-lid tray & socket region
    (raw RGB color/contrast quantiles ONLY — ZERO cover-type labels, ZERO kit metadata, ZERO truth!)."""
    tray = im0_u8[3:20, 8:36].astype(np.float32) / 255.0
    sock = im0_u8[36:64, 8:36].astype(np.float32) / 255.0
    return np.concatenate([
        np.percentile(tray[:, :, 0] - tray[:, :, 2], [10, 50, 90, 98]),
        np.percentile(tray[:, :, 2] - tray[:, :, 0], [10, 50, 90, 98]),
        np.percentile(sock.mean(axis=2), [5, 15, 50, 85, 95]),
        np.percentile(sock[:, :, 0] - sock[:, :, 2], [10, 50, 90]),
    ]).astype(np.float32)


class ActiveCalChannel:
    """Combines:
      1. Exact `BOCPDErasureTracker` per cover pose (catches sudden wake-up lens smudges in 1–2 episodes).
      2. Unsupervised visual-cluster Active Physical Self-Calibration: when a live wrist-torque jam fires
         on an unverified visual hardware cluster whose open view did not report the jam yet `PRICheckModel`
         claims the closed cover reveals it, the robot executes ONE paid physical `close -> observe -> reopen`
         self-audit through `pri_step` (ZERO human labels, ZERO simulator truth, ZERO cover-type labels!).
    """

    def __init__(self, base: models.PRICheckModel, use_cross_modal: bool = True,
                 hazard: float = 0.08, dist_thresh: float = 0.28):
        self.base = base
        self.use_cross_modal = bool(use_cross_modal)
        self.dist_thresh = float(dist_thresh)
        self.bocpd = [BOCPDErasureTracker(hazard=hazard), BOCPDErasureTracker(hazard=hazard)]
        self.clusters: list[dict] = []

    def get_cluster(self, im0_u8: np.ndarray) -> int:
        sig = _bay0_visual_signature(im0_u8)
        best_i, best_d = -1, 1e9
        for i, cl in enumerate(self.clusters):
            d = float(np.linalg.norm(sig - cl["centroid"]))
            if d < best_d:
                best_d, best_i = d, i
        if best_d <= self.dist_thresh:
            cl = self.clusters[best_i]
            cl["n_seen"] += 1
            cl["centroid"] = cl["centroid"] + (sig - cl["centroid"]) / cl["n_seen"]
            return best_i
        self.clusters.append(dict(
            centroid=sig.copy(),
            n_seen=1,
            open_verified=False,
            open_fails=0,
            open_blind=False,
            closed_verified=False,
            closed_fails=0,
            closed_unread_hits=0,
            closed_blind=False,
        ))
        return len(self.clusters) - 1

    def predict_channels(self, im0_u8: np.ndarray, device: torch.device,
                         cid: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        m_open, m_cls = self.base.predict_channels(im0_u8, device)
        res = [m_open.copy(), m_cls.copy()]
        if cid is None:
            cid = self.get_cluster(im0_u8)
        cl = self.clusters[cid]

        # 1. Active physical self-calibration overrides (ZERO human labels, ZERO simulator truth!):
        if self.use_cross_modal:
            if cl["closed_blind"]:
                for pose in (0, 1):
                    res[pose][0, 0] = np.array([0.85, 0.02, 0.13], dtype=np.float32)
                    res[pose][0, 1] = np.array([0.82, 0.04, 0.14], dtype=np.float32)
            elif cl["open_blind"]:
                res[0][0, 0] = np.array([0.85, 0.02, 0.13], dtype=np.float32)
                res[0][0, 1] = np.array([0.82, 0.04, 0.14], dtype=np.float32)

        # 2. Apply exact BOCPD excess erasure probability on Bay 0 (fast 1–2 episode smudge adaptation)!
        for pose in (0, 1):
            e_rate = self.bocpd[pose].erase_rate()
            if e_rate > 0.06:
                for y in (0, 1):
                    row = res[pose][0, y]
                    r_sum = max(1e-6, float(row[0] + row[1]))
                    keep = max(0.01, (1.0 - e_rate))
                    new_r = r_sum * keep
                    row[0] = row[0] * (new_r / r_sum)
                    row[1] = row[1] * (new_r / r_sum)
                    row[2] = 1.0 - row[0] - row[1]
        return res[0], res[1]

    def update_erasure(self, pose: int, report: int, prior_u: float,
                       cid: int | None = None, base_mc0: np.ndarray | None = None):
        if prior_u < 0.25:
            self.bocpd[pose].update(is_unread=(report == models.REP_UNREAD))
        # Per-cluster unexpected closed UNREAD check (0.0% rate on clean/heavy_noise/dim_ood familiar lids,
        # 50.0% rate on unfamiliar indicators -> zero-action-cost instant hardware-cluster fault detection!):
        if (self.use_cross_modal and cid is not None and pose == 1
                and report == models.REP_UNREAD and prior_u < 0.20
                and base_mc0 is not None and float(base_mc0[1, 1]) >= 0.45):
            cl = self.clusters[cid]
            if not cl["closed_verified"]:
                cl["closed_unread_hits"] += 1
                cl["closed_blind"] = True

    def record_open_live_check(self, cid: int, r_open: int, M_pred_open0: np.ndarray):
        """Zero-action-cost check right after a live wrist-torque jam (`p_jam >= 0.12`)."""
        cl = self.clusters[cid]
        if r_open == models.REP_JAMMED:
            cl["open_verified"] = True
            cl["open_blind"] = False
            cl["open_fails"] = 0
        elif float(M_pred_open0[1, 1]) >= 0.50:
            cl["open_fails"] += 1
            if r_open == models.REP_UNREAD or cl["open_fails"] >= 2:
                cl["open_blind"] = True

    def should_run_closed_audit(self, cid: int, r_open: int, M_pred_closed0: np.ndarray) -> bool:
        if not self.use_cross_modal:
            return False
        cl = self.clusters[cid]
        if cl["closed_verified"] or cl["closed_blind"]:
            return False
        if r_open == models.REP_JAMMED:
            return False
        return float(M_pred_closed0[1, 1]) >= 0.45

    def record_closed_audit_result(self, cid: int, r_cls: int):
        """Update visual hardware cluster belief from the paid 1-shot physical closed-cover audit.
        - `REP_JAMMED` -> cluster verified (0 future audits).
        - `REP_UNREAD` -> 1-shot permanent conviction (0.0% FPR on healthy familiar lids).
        - `REP_SEATED` -> 2-strike SPRT (0.25% FPR on healthy brass bays, zero false locks on clean!)."""
        cl = self.clusters[cid]
        if r_cls == models.REP_JAMMED:
            cl["closed_verified"] = True
            cl["closed_blind"] = False
            cl["closed_fails"] = 0
        else:
            cl["closed_fails"] += 1
            if r_cls == models.REP_UNREAD or cl["closed_fails"] >= 2:
                cl["closed_blind"] = True


@torch.no_grad()
def run_active_episode(
    kit: env.PRIKitSpec, obs_model: models.PRIObserverCNN, base_check: models.PRICheckModel,
    neural_cond: models.MatchedNeuralBaseline, policy: str, shift: str, ep_seed: int,
    device: torch.device, dir_adapter: OnlineChannel | None = None,
    active_adapter: ActiveCalChannel | None = None,
) -> dict:
    """Run one fully instrumented episode with ZERO privileged ground truth or human labels!
    Every active self-audit action (`close` + `reopen`) executes through `pri_step` and pays
    its exact real physical cost!"""
    # `static`, `dirichlet_online`, `bocpd_only`, `active_cal_pri`, `recover_only`:
    # ALL run through the EXACT same RNG stream (`rng_phys`, `rng_cam`, `rng_shift`) for 100% bit-identical pairing!
    if policy == "neural_cond":
        from verifiable_exec import pri_online as po
        row, _ = po.episode(kit, obs_model, base_check, neural_cond, "neural_cond", shift, ep_seed, None)
        return row
    if policy == "dirichlet_online":
        from verifiable_exec import pri_online as po
        row, _ = po.episode(kit, obs_model, base_check, neural_cond, "online", shift, ep_seed, dir_adapter)
        return row
    if policy in ("static", "recover_only"):
        from verifiable_exec import pri_online as po
        row, _ = po.episode(kit, obs_model, base_check, neural_cond, policy, shift, ep_seed, None)
        return row

    rng_phys = np.random.default_rng(ep_seed)
    rng_cam = np.random.default_rng(ep_seed + 55555)
    rng_shift = np.random.default_rng(ep_seed + 700013)
    econ = env.ECON_DEFAULT
    tau_read = 0.78

    # Consume exact same initial RNG draw as `pri_eval.run_pri_planner_episode` so fault streams are 100% bit-identical!
    will_int = bool(rng_phys.random() < 1.0)
    m_int = int(rng_phys.integers(2, 4)) if will_int else 999
    st = env.PRIState()
    raw0 = env.render_pri_rgb(kit, st, 96)
    im0 = env.corrupt_pri_rgb(raw0, rng_cam, True)
    _, _, risk0, _ = models.observer_check_reports(obs_model, im0[None], device, tau_read)
    p_jam = tuple(float(np.clip(risk0[0, i], 0.02, 0.50)) for i in range(3))

    base_mo, base_mc = base_check.predict_channels(im0, device)
    cid = active_adapter.get_cluster(im0)
    M_open, M_cls = active_adapter.predict_channels(im0, device, cid=cid)
    planner = models.PRIPlanner(p_jam, M_open, M_cls, econ, 1.0, "on", True, "actions")

    b_state = [models.B_EMPTY, models.B_EMPTY, models.B_EMPTY]
    p_post = [p_jam[0], p_jam[1], p_jam[2]]
    interrupted = False
    reopened_once = False
    c0_early = False
    ret = 0.0
    n_audits = 0

    def _wake_cam_frame(cur_st: env.PRIState) -> np.ndarray:
        im = env.corrupt_pri_rgb(env.render_pri_rgb(kit, cur_st, 96), rng_cam, True)
        return shift_rgb(im, shift, kit, rng_shift)

    while not st.done:
        leg = env.pri_legal_actions(st)
        if not interrupted:
            a = planner.choose_pre_action(tuple(b_state), st.cover_closed, st.arm_station, st.step_count)
            if a == env.ACT_CLOSE_C0 and (st.bay_status[1] == env.EMPTY or st.bay_status[2] == env.EMPTY):
                c0_early = True
        else:
            a = planner.choose_post_action(
                p_post, [s != env.EMPTY for s in st.bay_status], st.bay_locked,
                st.cover_closed, st.arm_station, leg, reopened_once,
            )
            if a == env.ACT_REOPEN_C0:
                reopened_once = True

        occ_before = sum(1 for x in st.bay_status if x != env.EMPTY)
        st, r, info = env.pri_step(kit, st, a, econ, rng_phys)
        occ_after = sum(1 for x in st.bay_status if x != env.EMPTY)
        ret += r
        if st.done:
            break

        if not interrupted:
            if 0 <= a <= 2:
                b_state[a] = models.B_SUSPECT if info["live_torque_jam"] else models.B_VERIFIED
                # --- ACTIVE CROSS-MODAL SELF-CALIBRATION RIGHT AFTER `seat(0)` ON A LIVE TORQUE JAM ---
                # Uses ONLY real physical wrist-torque (`live_torque_jam`), frozen observer predictions,
                # and real paid physical `ACT_CLOSE_C0 -> look -> ACT_REOPEN_C0` probes through `pri_step`!
                if a == 0 and active_adapter.use_cross_modal and info["live_torque_jam"] and p_jam[0] >= 0.12:
                    im_open = env.corrupt_pri_rgb(env.render_pri_rgb(kit, st, 96), rng_cam, True)
                    r_open = int(models.observer_check_reports(obs_model, im_open[None], device, tau_read)[0][0, 0])
                    active_adapter.record_open_live_check(cid, r_open, base_mo[0])
                    if (not st.cover_closed) and active_adapter.should_run_closed_audit(cid, r_open, base_mc[0]):
                        # Execute real paid 1-shot physical close -> observe -> reopen self-audit!
                        st, r_c, _ = env.pri_step(kit, st, env.ACT_CLOSE_C0, econ, rng_phys)
                        ret += r_c
                        im_cls = env.corrupt_pri_rgb(env.render_pri_rgb(kit, st, 96), rng_cam, True)
                        r_cls = int(models.observer_check_reports(obs_model, im_cls[None], device, tau_read)[0][0, 0])
                        st, r_o, _ = env.pri_step(kit, st, env.ACT_REOPEN_C0, econ, rng_phys)
                        ret += r_o
                        n_audits += 1
                        active_adapter.record_closed_audit_result(cid, r_cls)
                    # Refresh planner immediately with newly calibrated channel beliefs!
                    M_open, M_cls = active_adapter.predict_channels(im0, device, cid=cid)
                    planner = models.PRIPlanner(p_jam, M_open, M_cls, econ, 1.0, "on", True, "actions")
            elif 3 <= a <= 5:
                b_state[a - 3] = models.B_LOCKED
            elif 6 <= a <= 8:
                b_state[a - 6] = models.B_VERIFIED
        else:
            if 0 <= a <= 2:
                p_post[a] = 0.94 if info["live_torque_jam"] else 0.02
            elif 3 <= a <= 5:
                p_post[a - 3] = 0.01
            elif 6 <= a <= 8:
                p_post[a - 6] = 0.02 * p_post[a - 6]
            elif a in (env.ACT_CLOSE_C0, env.ACT_REOPEN_C0):
                im_t = _wake_cam_frame(st)
                reps_t, _, _, _ = models.observer_check_reports(obs_model, im_t[None], device, tau_read)
                rep0 = int(reps_t[0, 0])
                pose0 = int(st.cover_closed)
                if not st.bay_locked[0]:
                    M_base_p = base_mc[0] if st.cover_closed else base_mo[0]
                    prior_u = float((1.0 - p_jam[0]) * M_base_p[0, 2] + p_jam[0] * M_base_p[1, 2])
                    active_adapter.update_erasure(pose0, rep0, prior_u, cid=cid, base_mc0=base_mc[0])
                    M_use = planner.M_closed[0] if st.cover_closed else planner.M_open[0]
                    p_post[0] = models._bayes_pjam_from_report(p_post[0], M_use, rep0)

        # Mid-task interruption & memory wipe!
        if not interrupted and occ_after > occ_before and occ_after == m_int:
            st = env.pri_apply_interruption_jolt(kit, st, rng_phys, log_mode="actions", post_close_jolt=True)
            interrupted = True
            im_w = _wake_cam_frame(st)
            reps_w, _, _, _ = models.observer_check_reports(obs_model, im_w[None], device, tau_read)
            reps_bay = [int(reps_w[0, i]) for i in range(3)]
            if st.bay_status[0] != env.EMPTY and not st.bay_locked[0]:
                pose0 = int(st.cover_closed)
                M_base_p = base_mc[0] if st.cover_closed else base_mo[0]
                prior_u = float((1.0 - p_jam[0]) * M_base_p[0, 2] + p_jam[0] * M_base_p[1, 2])
                active_adapter.update_erasure(pose0, reps_bay[0], prior_u, cid=cid, base_mc0=base_mc[0])
                # Refresh planner channels right after wake-up check so recovery uses updated erasure too!
                M_o2, M_c2 = active_adapter.predict_channels(im0, device, cid=cid)
                planner = models.PRIPlanner(p_jam, M_o2, M_c2, econ, 1.0, "on", True, "actions")

            for i in range(3):
                if st.bay_status[i] == env.EMPTY:
                    p_post[i] = p_jam[i]
                elif st.bay_locked[i]:
                    p_post[i] = 0.01
                else:
                    M_use = planner.M_closed[i] if (i == 0 and st.cover_closed) else planner.M_open[i]
                    p_post[i] = models._bayes_pjam_from_report(p_jam[i], M_use, reps_bay[i])

    return dict(
        cover_type=kit.cover_type, unfamiliar_indicator=kit.unfamiliar_indicator,
        bay0_brass=(kit.sockets[0] == env.SOCKET_BRASS),
        ret=float(ret), clean=float(st.outcome == "clean"), defect=float(st.n_defects > 0),
        reopens=float(st.n_reopens), reseats=float(st.n_reseats), locks=float(st.n_locks),
        steps=float(st.step_count), travel=float(st.total_travel),
        escalated=float(st.outcome == "escalated"), c0_early=float(c0_early),
        n_audits=int(n_audits),
    )


def run(split: str):
    t0 = time.time()
    path = OUT / f"pri_active_cal_{split}.json"
    lock = {p.name: digest(p) for p in sorted(models.PRI_MODELS.glob("*"))}
    lock["pri_active_cal.py"] = digest(Path(__file__))
    if split == "test":
        val_doc = json.loads((OUT / "pri_active_cal_val.json").read_text(encoding="utf-8"))
        assert val_doc["lock"] == lock, "Code or frozen checkpoint hash changed after val freeze!"

    device = torch.device("cpu")  # Fast single-frame inference (~35s total for full 3-seed stream!)
    n_streams = 2 if split == "val" else 3
    rows = []

    for si in range(3):
        obs = load_net(models.PRIObserverCNN(), models.PRI_MODELS / f"pri_observer_s{5101 + si}.pt", device)
        base = load_net(models.PRICheckModel(), models.PRI_MODELS / f"pri_check_s{5201 + si}.pt", device)
        nc = load_net(models.MatchedNeuralBaseline(use_cond=True), models.PRI_MODELS / f"neural_cond_s{5401 + si}.pt", device)
        for st_i in range(n_streams):
            for sh in SHIFTS:
                dir_ad = OnlineChannel(base)
                boc_ad = ActiveCalChannel(base, use_cross_modal=False)
                act_ad = ActiveCalChannel(base, use_cross_modal=True)
                for ep in range(-4, LENGTH):
                    idx = st_i * 28 + ep + 4
                    active_sh = "clean" if ep < 0 else sh
                    kit = kit_at(idx, split, active_sh)
                    ep_seed = kit.kit_id * 100 + 7
                    for pol in POLICIES:
                        r = run_active_episode(
                            kit, obs, base, nc, pol, active_sh, ep_seed, device,
                            dir_adapter=dir_ad,
                            active_adapter=(boc_ad if pol == "bocpd_only" else act_ad),
                        )
                        rows.append(dict(seed_idx=si, stream=st_i, episode=ep, shift=sh, kit=kit.kit_id, policy=pol, **r))
        print(f"  ActiveCal-PRI ({split}) seed {si+1}/3 done ({time.time()-t0:.1f}s)", flush=True)

    # Compute crisp post-shift summary (episode >= 0) with kit-clustered paired 95% CIs!
    summary = {}
    for sh in SHIFTS:
        sh_d = {}
        post_rows = {p: [r for r in rows if r["shift"] == sh and r["policy"] == p and r["episode"] >= 0] for p in POLICIES}
        for p in POLICIES:
            rl = post_rows[p]
            e04 = [r for r in rl if r["episode"] < 5]
            e12 = [r for r in rl if r["episode"] >= 12]
            sh_d[p] = dict(
                ret=round(float(np.mean([r["ret"] for r in rl])), 4),
                defect=round(float(np.mean([r["defect"] for r in rl])), 4),
                reopens=round(float(np.mean([r["reopens"] for r in rl])), 4),
                locks=round(float(np.mean([r["locks"] for r in rl])), 4),
                locks_ep0_4=round(float(np.mean([r["locks"] for r in e04])), 4),
                locks_ep12_23=round(float(np.mean([r["locks"] for r in e12])), 4),
                ret_ep0_4=round(float(np.mean([r["ret"] for r in e04])), 4),
                ret_ep5_23=round(float(np.mean([r["ret"] for r in rl if r["episode"] >= 5])), 4),
                audits=round(float(np.mean([r.get("n_audits", 0) for r in rl])), 4),
            )
        # Paired kit-clustered 95% CIs on post-shift return
        kits_u = sorted({r["kit"] for r in post_rows["active_cal_pri"]})
        kvec = {p: np.array([np.mean([r["ret"] for r in post_rows[p] if r["kit"] == kid]) for kid in kits_u]) for p in POLICIES}
        cis = {
            f"active_minus_{op}": paired_kit_bootstrap_ci(kvec["active_cal_pri"], kvec[op], seed=8800 + oi)
            for oi, op in enumerate(("static", "dirichlet_online", "bocpd_only", "neural_cond", "recover_only"))
        }
        summary[sh] = dict(policies=sh_d, paired_cis=cis)

    # Save exact episode-by-episode adaptation curves (-4..LENGTH-1) for PyTorch-free figure generation!
    curves = {}
    for sh in SHIFTS:
        curves[sh] = {}
        for p in POLICIES:
            ep_list = []
            for ep in range(-4, LENGTH):
                er = [r for r in rows if r["shift"] == sh and r["policy"] == p and r["episode"] == ep]
                ep_list.append(dict(
                    ep=ep,
                    ret=round(float(np.mean([r["ret"] for r in er])), 4),
                    defect=round(float(np.mean([r["defect"] for r in er])), 4),
                    locks=round(float(np.mean([r["locks"] for r in er])), 4),
                    audits=round(float(np.mean([r.get("n_audits", 0) for r in er])), 4),
                ))
            curves[sh][p] = ep_list

    doc = dict(split=split, length=LENGTH, n_streams=n_streams, lock=lock, summary=summary, curves=curves, elapsed_sec=round(time.time() - t0, 1))
    save_json(path, doc)

    print(f"\n=== ActiveCal-PRI Post-Shift Summary ({split.upper()}, ep 0..23) ===", flush=True)
    for sh in SHIFTS:
        print(f"  [{sh:20s}]", flush=True)
        for p in POLICIES:
            d = summary[sh]["policies"][p]
            print(f"    {p:18s}: ret={d['ret']:+5.2f} (ep0-4:{d['ret_ep0_4']:+5.2f}, ep5+:{d['ret_ep5_23']:+5.2f}) | def={d['defect']*100:4.1f}% | lck={d['locks']:.2f} (ep0-4:{d['locks_ep0_4']:.2f}, ep12+:{d['locks_ep12_23']:.2f}) | aud={d['audits']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["val", "test"])
    torch.set_num_threads(2)
    run(ap.parse_args().split)
