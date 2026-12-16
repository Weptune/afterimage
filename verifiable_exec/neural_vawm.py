"""End-to-End Continuous Neural Latent World Model & Counterfactual Imagination (Neural-VAWM)
plus Test-Time Photometric Self-Calibration (`VAWM-SelfCal`).

Removes ALL hand-crafted symbolic planning above the frozen RGB encoder:
  - ZERO WorldModelSpec
  - ZERO VisualChannelCal
  - ZERO bayes_update_jam
  - ZERO 6-state quantized DAG / hand-written Bellman DP
  - ZERO oracle imitation

Two-Stage Backward-Inductive Continuous Neural Architecture (`NeuralVAWM`):
  - Purely visual 161-dim frame representation `v_t` straight from frozen `BenchVisionNet`
    (preceded by zero-label test-time photometric self-calibration `self_cal_photometric_norm`).
  - Stage 1 (Post-Interruption Recovery Module — trained FIRST to convergence):
      * Memory-wipe wake encoder `z_wake = WakeEnc(v_0, v_wake, log_counts, has_log, step_frac)`
        receiving ZERO live GRU memory `z_{t-1}` across the power cut!
      * Post-wipe recurrent tracker `PostGRU` over `(v_t, prev_a, phase_cnt, torque, is_seat, step_frac)`.
      * Double-Q recovery critics `Q_post(z_post, phase_cnt, a)` trained via 2-round self-play with
        Polyak-averaged targets strictly on the 160 training kits.
  - Stage 2 (Live World Model & Counterfactual Wake-Up Imagination — with Stage 1 FROZEN!):
      * Live recurrent tracker `LiveGRU` over `(v_t, prev_a, phase_cnt, torque, is_seat, step_frac)`.
      * Forward live dynamics `T_live(z, a) -> z'_live` and counterfactual wake-up imagination
        `T_wake(z, a, has_log) -> z'_wake` predicting the exact frozen `WakeEnc` latent!
      * Dedicated nominal critic `Q_nom(z, phase_cnt, a)` (`p_int = 0`) and counterfactual
        verifiability-aware critic `Q_vawm(z, phase_cnt, emb(p_int, has_log), a)` trained via
        Multi-Step Counterfactual Neural Bellman Backups backed by frozen Stage-1 `V_post(T_wake)`!
  - At test time, BOTH `Neural-Nominal` and `Neural-VAWM` share the EXACT same frozen Stage-1
    recovery module (`WakeEnc + PostGRU + Q_post`); they differ ONLY before interruption
    (`Q_nom` vs. `Q_vawm`), giving a 100% controlled ablation of counterfactual wake-up planning.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from verifiable_exec.env import (
    KitSpec, AssemblyState, get_split_kits, legal_actions, step_env, apply_interruption_jolt,
    N_ACTIONS, EMPTY, JAMMED, ACT_FINISH, ACT_ESCALATE,
)
from verifiable_exec.render import render_state_rgb, corrupt_camera_rgb
from verifiable_exec.planner import (
    VisualChannelCal, init_belief,
    update_belief_from_action_and_obs, reconstruct_belief_after_interruption,
    VerifiableBellmanPlanner, covers_last_action,
)
from verifiable_exec.vision_wm import (
    OUT, MODELS_DIR,
    BenchVisionNet, self_cal_photometric_norm,
    infer_wm_spec_from_opening_rgb, infer_obs_flags_from_rgb,
)
from verifiable_exec.eval_benchmark import paired_kit_bootstrap_ci

D_VIS = 128 + 15 + 2 + 3 + 6 + 6 + 1  # 161-dim purely visual CNN representation


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def legal_mask_np(kit: KitSpec, st: AssemblyState) -> np.ndarray:
    m = np.zeros(N_ACTIONS, dtype=np.float32)
    for a in legal_actions(kit, st):
        m[a] = 1.0
    return m


def log_counts_np(action_log: list[int], has_log: bool) -> np.ndarray:
    c = np.zeros(N_ACTIONS, dtype=np.float32)
    if has_log:
        for a in action_log:
            if 0 <= a < N_ACTIONS:
                c[a] += 1.0
    return np.clip(c / 3.0, 0.0, 1.0)


def step_hazard(next_step_count: int, p_int: float) -> float:
    """Exact conditional hazard of a power cut immediately after landing at `next_step_count`
    (cut slots uniform on {2, 3, 4} given interruption occurs with total probability `p_int`)."""
    if p_int <= 1e-9 or next_step_count < 2 or next_step_count > 4:
        return 0.0
    p_slot = p_int / 3.0
    if next_step_count == 2:
        return float(p_slot)
    if next_step_count == 3:
        return float(p_slot / max(1e-6, 1.0 - p_slot))
    return float(p_slot / max(1e-6, 1.0 - 2.0 * p_slot))


def _pack_vis_from_out(out: dict) -> torch.Tensor:
    feat = out["feat"]                                     # (B, 128)
    bp = F.softmax(out["bay_vis"], dim=-1).reshape(-1, 15) # (B, 15)
    cp = torch.sigmoid(out["cover"]).reshape(-1, 2)        # (B, 2)
    rp = torch.sigmoid(out["risk"]).reshape(-1, 3)         # (B, 3)
    op = torch.sigmoid(out["occ"]).reshape(-1, 6)          # (B, 6)
    np_ = torch.sigmoid(out["notch"]).reshape(-1, 6)       # (B, 6)
    sp = torch.sigmoid(out["stacked"]).reshape(-1, 1)      # (B, 1)
    return torch.cat([feat, bp, cp, rp, op, np_, sp], dim=-1)


@torch.no_grad()
def extract_vis_batch(
    vis_model: BenchVisionNet, rgb_batch: np.ndarray, device: torch.device,
    use_self_cal: bool = True, tta: bool = False,
) -> np.ndarray:
    B = rgb_batch.shape[0]
    if use_self_cal:
        normed = np.stack([self_cal_photometric_norm(rgb_batch[i]) for i in range(B)], axis=0)
    else:
        normed = rgb_batch

    if use_self_cal and tta:
        shifts = [normed] + [
            np.roll(np.roll(normed, dy, axis=1), dx, axis=2)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ]
        arr = np.concatenate(shifts, axis=0)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(device) / 255.0
        v = _pack_vis_from_out(vis_model(x)).reshape(5, B, D_VIS).mean(dim=0)
        return v.cpu().numpy().astype(np.float32)

    x = torch.from_numpy(normed).permute(0, 3, 1, 2).float().to(device) / 255.0
    v = _pack_vis_from_out(vis_model(x))
    return v.cpu().numpy().astype(np.float32)


@torch.no_grad()
def extract_vis_single(
    vis_model: BenchVisionNet, rgb_u8: np.ndarray, device: torch.device,
    use_self_cal: bool = True, tta: bool = True,
) -> np.ndarray:
    return extract_vis_batch(vis_model, rgb_u8[None], device, use_self_cal=use_self_cal, tta=tta)[0]


def _polyak_update(target: nn.Module, online: nn.Module, tau: float = 0.05):
    with torch.no_grad():
        for tp, op in zip(target.parameters(), online.parameters()):
            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)


def _double_q_max(q1: torch.Tensor, q2: torch.Tensor, lmask: torch.Tensor) -> torch.Tensor:
    q_mean = 0.5 * (q1 + q2)
    a_star = q_mean.masked_fill(lmask < 0.5, -1e9).argmax(dim=-1, keepdim=True)
    v1 = q1.gather(1, a_star).squeeze(1)
    v2 = q2.gather(1, a_star).squeeze(1)
    return torch.minimum(v1, v2)


# =====================================================================
# 1. TWO-STAGE CONTINUOUS NEURAL LATENT WORLD MODEL (`NeuralVAWM`)
# =====================================================================
class PostRecoveryNet(nn.Module):
    """Stage 1: Memory-wipe wake-up encoder + post-interruption recurrent tracker + Double-Q recovery critics.
    Receives ZERO live GRU state across the power cut!"""
    def __init__(self, d_vis: int = D_VIS, d_z: int = 128):
        super().__init__()
        self.d_vis = d_vis
        self.d_z = d_z
        # WakeEnc: v_0 (161) + v_wake (161) + log_counts (18) + has_log (1) + step_frac (1)
        self.wake_enc = nn.Sequential(
            nn.Linear(d_vis * 2 + N_ACTIONS + 2, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, d_z), nn.LayerNorm(d_z), nn.SiLU(),
        )
        # Post-step input: v_next (161) + prev_a (18) + post_cnt (18) + torque (1) + is_seat (1) + step_frac (1)
        self.step_in = nn.Sequential(
            nn.Linear(d_vis + N_ACTIONS * 2 + 3, d_z), nn.LayerNorm(d_z), nn.SiLU(),
        )
        self.gru = nn.GRUCell(d_z, d_z)
        # Skip-connect post_cnt (18) + step_frac (1) directly into Q_post so repeated tug/reseat loops die instantly!
        d_q = d_z + N_ACTIONS + 1
        self.q1 = nn.Sequential(nn.Linear(d_q, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_ACTIONS))
        self.q2 = nn.Sequential(nn.Linear(d_q, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_ACTIONS))
        self.legal_head = nn.Sequential(nn.Linear(d_z, 96), nn.SiLU(), nn.Linear(96, N_ACTIONS))

    def encode_wake(self, v0: torch.Tensor, vw: torch.Tensor, log_cnt: torch.Tensor,
                    has_log: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
        xin = torch.cat([v0, vw, log_cnt, has_log.unsqueeze(-1), sf.unsqueeze(-1)], dim=-1)
        return self.wake_enc(xin)

    def step_latent(self, z: torch.Tensor, a_idx: torch.Tensor, vn: torch.Tensor,
                    post_cnt: torch.Tensor, tq: torch.Tensor, is_s: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
        ah = F.one_hot(a_idx.long(), num_classes=N_ACTIONS).float()
        xin = torch.cat([vn, ah, post_cnt, tq.unsqueeze(-1), is_s.unsqueeze(-1), sf.unsqueeze(-1)], dim=-1)
        return self.gru(self.step_in(xin), z)

    def q_both(self, z: torch.Tensor, post_cnt: torch.Tensor, sf: torch.Tensor):
        inp = torch.cat([z, post_cnt, sf.unsqueeze(-1)], dim=-1)
        return self.q1(inp), self.q2(inp)


class NeuralVAWM(nn.Module):
    """Full End-to-End Continuous Neural World Model with Counterfactual Wake-Up Imagination."""
    def __init__(self, d_vis: int = D_VIS, d_z: int = 128):
        super().__init__()
        self.d_vis = d_vis
        self.d_z = d_z
        self.post = PostRecoveryNet(d_vis, d_z)

        # Stage 2: Live encoder & GRU
        self.init_proj = nn.Sequential(
            nn.Linear(d_vis, d_z), nn.LayerNorm(d_z), nn.SiLU(),
            nn.Linear(d_z, d_z), nn.LayerNorm(d_z), nn.SiLU(),
        )
        self.live_step_in = nn.Sequential(
            nn.Linear(d_vis + N_ACTIONS * 2 + 3, d_z), nn.LayerNorm(d_z), nn.SiLU(),
        )
        self.live_gru = nn.GRUCell(d_z, d_z)

        # Forward live dynamics T_live(z, a) and counterfactual wake-up imagination T_wake(z, a, has_log) -> z_wake
        self.t_live = nn.Sequential(nn.Linear(d_z + N_ACTIONS, 160), nn.SiLU(), nn.Linear(160, d_z))
        self.t_wake = nn.Sequential(
            nn.Linear(d_z + N_ACTIONS + 1, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, d_z), nn.LayerNorm(d_z), nn.SiLU(),
            nn.Linear(d_z, d_z),
        )
        self.r_head = nn.Sequential(nn.Linear(d_z, 96), nn.SiLU(), nn.Linear(96, N_ACTIONS))

        # Dedicated nominal live Double-Q (`p_int = 0.0` -> Neural-Nominal)
        d_q = d_z + N_ACTIONS + 1
        self.q_nom_1 = nn.Sequential(nn.Linear(d_q, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_ACTIONS))
        self.q_nom_2 = nn.Sequential(nn.Linear(d_q, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_ACTIONS))

        # Dedicated verifiability-aware live Double-Q (`p_int > 0` -> Neural-VAWM) with 32-dim (p_int, has_log) embedding!
        self.cond_emb = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.q_vawm_1 = nn.Sequential(nn.Linear(d_q + 32, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_ACTIONS))
        self.q_vawm_2 = nn.Sequential(nn.Linear(d_q + 32, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, N_ACTIONS))

    def encode_open(self, v0: torch.Tensor) -> torch.Tensor:
        return self.init_proj(v0)

    def step_live(self, z: torch.Tensor, a_idx: torch.Tensor, vn: torch.Tensor,
                  live_cnt: torch.Tensor, tq: torch.Tensor, is_s: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
        ah = F.one_hot(a_idx.long(), num_classes=N_ACTIONS).float()
        xin = torch.cat([vn, ah, live_cnt, tq.unsqueeze(-1), is_s.unsqueeze(-1), sf.unsqueeze(-1)], dim=-1)
        return self.live_gru(self.live_step_in(xin), z)

    def imagine_next(self, z: torch.Tensor, a_idx: torch.Tensor, has_log: torch.Tensor):
        ah = F.one_hot(a_idx.long(), num_classes=N_ACTIONS).float()
        z_ln = z + self.t_live(torch.cat([z, ah], dim=-1))
        z_wn = self.t_wake(torch.cat([z, ah, has_log.unsqueeze(-1)], dim=-1))
        return z_ln, z_wn

    def q_nom_both(self, z: torch.Tensor, live_cnt: torch.Tensor, sf: torch.Tensor):
        inp = torch.cat([z, live_cnt, sf.unsqueeze(-1)], dim=-1)
        return self.q_nom_1(inp), self.q_nom_2(inp)

    def q_vawm_both(self, z: torch.Tensor, live_cnt: torch.Tensor, sf: torch.Tensor,
                    p_int: torch.Tensor, has_log: torch.Tensor):
        ce = self.cond_emb(torch.stack([p_int, has_log], dim=-1))
        inp = torch.cat([z, live_cnt, sf.unsqueeze(-1), ce], dim=-1)
        return self.q_vawm_1(inp), self.q_vawm_2(inp)

    @torch.no_grad()
    def choose_action(
        self, z: torch.Tensor, phase_cnt: np.ndarray, step_count: int, legal_mask: np.ndarray,
        interrupted: bool, has_log: bool, p_plan: float,
    ) -> int:
        """Purely neural action selection (ZERO symbolic WorldModelSpec or DAG!)."""
        dev = z.device
        lm_t = torch.from_numpy(legal_mask).to(dev)
        pc_t = torch.from_numpy(phase_cnt).unsqueeze(0).to(dev)
        sf_t = torch.tensor([step_count / 16.0], device=dev, dtype=torch.float32)
        if interrupted:
            q1, q2 = self.post.q_both(z, pc_t, sf_t)
        elif p_plan <= 1e-6:
            q1, q2 = self.q_nom_both(z, pc_t, sf_t)
        else:
            pt = torch.tensor([float(p_plan)], device=dev, dtype=torch.float32)
            hl = torch.tensor([float(has_log)], device=dev, dtype=torch.float32)
            q1, q2 = self.q_vawm_both(z, pc_t, sf_t, pt, hl)
        q = (0.5 * (q1 + q2)).squeeze(0).masked_fill(lm_t < 0.5, -1e9)
        return int(torch.argmax(q).item())


# =====================================================================
# 2. STAGE 1: TRAIN POST-INTERRUPTION RECOVERY (`PostRecoveryNet`) FIRST!
# =====================================================================
def _explore_pre_action(leg: list[int], rng: np.random.Generator, style: int) -> int:
    """Diverse non-oracle pre-cut exploration covering early-cover, covers-last, witness, reverse, and random orders."""
    if rng.random() < 0.20:
        return int(leg[int(rng.integers(len(leg)))])
    if ACT_FINISH in leg:
        return ACT_FINISH
    if style == 0:
        # Fast greedy (often closes Cover 0 early!)
        for a in (0, 12, 1, 2, 13):
            if a in leg:
                return a
    elif style == 1:
        # Covers-last
        seats = [a for a in leg if 0 <= a <= 2]
        if seats:
            return int(seats[int(rng.integers(len(seats)))])
    elif style == 2:
        # Witness heavy
        wits = [a for a in leg if 3 <= a <= 5]
        if wits:
            return int(wits[int(rng.integers(len(wits)))])
    elif style == 3:
        # Reverse order (Bay 2 / Bay 1 first, deferring Cover 0!)
        for a in (2, 1, 13, 0, 12):
            if a in leg:
                return a
    elif style == 4:
        # Pre-check tugs & reseats mixed with seating
        cands = [a for a in leg if a in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)]
        if cands:
            return int(cands[int(rng.integers(len(cands)))])
    non_esc = [a for a in leg if a != ACT_ESCALATE]
    return int(non_esc[int(rng.integers(len(non_esc)))]) if non_esc else ACT_ESCALATE


def _explore_post_action(leg: list[int], rng: np.random.Generator, style: int, post_cnt: np.ndarray) -> int:
    """Diverse non-oracle post-interruption recovery exploration (includes reopen, tug, reseat, finish, escalate)."""
    if rng.random() < 0.22:
        return int(leg[int(rng.integers(len(leg)))])
    if ACT_FINISH in leg and rng.random() < (0.55 if style == 0 else 0.35):
        return ACT_FINISH
    reops = [a for a in leg if a in (14, 15)]
    if style in (1, 2) and reops and rng.random() < 0.65:
        return int(reops[int(rng.integers(len(reops)))])
    reseats = [a for a in leg if 9 <= a <= 11]
    if reseats and rng.random() < 0.45:
        return int(reseats[int(rng.integers(len(reseats)))])
    tugs = [a for a in leg if 6 <= a <= 8 and (post_cnt[a] < 0.2 or rng.random() < 0.12)]
    if tugs and rng.random() < 0.60:
        return int(tugs[int(rng.integers(len(tugs)))])
    non_esc = [a for a in leg if a != ACT_ESCALATE]
    return int(non_esc[int(rng.integers(len(non_esc)))]) if non_esc else ACT_ESCALATE


@torch.no_grad()
def collect_post_episodes_batched(
    train_kits: list[KitSpec], vis_model: BenchVisionNet, post_net: PostRecoveryNet | None,
    n_episodes: int, rng: np.random.Generator, device: torch.device,
    eps: float = 0.22, batch_env: int = 64,
) -> list[dict]:
    """Collect post-interruption recovery episodes strictly on the 160 training kits!"""
    episodes = []
    n_done = 0
    while n_done < n_episodes:
        B = min(batch_env, n_episodes - n_done)
        kits = [train_kits[int(rng.integers(len(train_kits)))] for _ in range(B)]
        has_logs = [bool(rng.random() < 0.50) for _ in range(B)]
        log_modes = ["actions" if hl else "none" for hl in has_logs]
        pre_styles = [(n_done + i) % 5 for i in range(B)]
        post_styles = [((n_done + i) // 5) % 4 for i in range(B)]
        k_ints = [int(rng.integers(2, 5)) for _ in range(B)]

        # Run diverse pre-cut trajectories (pure simulator CPU — ultra fast, NO renders needed during pre-cut!)
        sts = []
        rgb0_list, rgbw_list = [], []
        for i in range(B):
            st = AssemblyState()
            rgb0_list.append(corrupt_camera_rgb(render_state_rgb(kits[i], st, 96), "noisy_dim", rng))
            while not st.done and st.step_count < k_ints[i]:
                leg = legal_actions(kits[i], st)
                a = _explore_pre_action(leg, rng, pre_styles[i])
                st, _, _ = step_env(kits[i], st, a, rng)
            if st.done:
                # Re-run 2 quick non-terminal steps if random exploration terminated early
                st = AssemblyState()
                for _ in range(2):
                    leg = [a for a in legal_actions(kits[i], st) if a not in (ACT_FINISH, ACT_ESCALATE)]
                    if not leg:
                        break
                    st, _, _ = step_env(kits[i], st, int(leg[int(rng.integers(len(leg)))]), rng)
            st = apply_interruption_jolt(kits[i], st, rng, log_mode=log_modes[i])
            sts.append(st)
            rgbw_list.append(corrupt_camera_rgb(render_state_rgb(kits[i], st, 96), "noisy_dim", rng))

        v0_all = extract_vis_batch(vis_model, np.stack(rgb0_list, axis=0), device, use_self_cal=True, tta=False)
        vw_all = extract_vis_batch(vis_model, np.stack(rgbw_list, axis=0), device, use_self_cal=True, tta=False)
        log_cnts = [log_counts_np(sts[i].action_log, has_logs[i]) for i in range(B)]
        post_cnts = [lc.copy() for lc in log_cnts]
        sf0_all = np.array([sts[i].step_count / 16.0 for i in range(B)], dtype=np.float32)

        if post_net is not None:
            z = post_net.encode_wake(
                torch.from_numpy(v0_all).to(device),
                torch.from_numpy(vw_all).to(device),
                torch.from_numpy(np.stack(log_cnts)).to(device),
                torch.tensor([float(hl) for hl in has_logs], device=device),
                torch.from_numpy(sf0_all).to(device),
            )
        else:
            z = None

        ep_steps = [[] for _ in range(B)]
        active = list(range(B))
        while active:
            if post_net is not None:
                z_a = z[active]
                pc_a = torch.from_numpy(np.stack([post_cnts[i] for i in active])).to(device)
                sf_a = torch.tensor([sts[i].step_count / 16.0 for i in active], device=device, dtype=torch.float32)
                q1, q2 = post_net.q_both(z_a, pc_a, sf_a)
                qm = (0.5 * (q1 + q2)).cpu().numpy()

            acts, lmasks = {}, {}
            for loc_i, i in enumerate(active):
                leg = legal_actions(kits[i], sts[i])
                lm = legal_mask_np(kits[i], sts[i])
                lmasks[i] = lm
                if post_net is not None and rng.random() > eps:
                    qv = np.where(lm > 0.5, qm[loc_i], -1e9)
                    acts[i] = int(np.argmax(qv))
                else:
                    acts[i] = _explore_post_action(leg, rng, post_styles[i], post_cnts[i])

            next_rgbs = []
            ns_map, r_map, tq_map, is_map = {}, {}, {}, {}
            for i in active:
                a = acts[i]
                ns, r, _ = step_env(kits[i], sts[i], a, rng)
                ns_map[i] = ns
                r_map[i] = float(r)
                is_s = float(0 <= a <= 5)
                is_map[i] = is_s
                tq = float(rng.random() < (0.95 if ns.bay_status[a % 3] == JAMMED else 0.02)) if (0 <= a <= 5) else 0.0
                tq_map[i] = tq
                next_rgbs.append(corrupt_camera_rgb(render_state_rgb(kits[i], ns, 96), "noisy_dim", rng))

            vn_batch = extract_vis_batch(vis_model, np.stack(next_rgbs, axis=0), device, use_self_cal=True, tta=False)
            next_active = []
            for loc_i, i in enumerate(active):
                a = acts[i]
                ns = ns_map[i]
                pc_before = post_cnts[i].copy()
                pc_after = pc_before.copy()
                pc_after[a] = min(1.0, pc_after[a] + 1.0 / 3.0)
                ep_steps[i].append(dict(
                    a=a, r=r_map[i], done=bool(ns.done),
                    sf_before=sts[i].step_count / 16.0, sf_after=ns.step_count / 16.0,
                    pc_before=pc_before, pc_after=pc_after,
                    v_next=vn_batch[loc_i], torque=tq_map[i], is_seat=is_map[i],
                    lmask=lmasks[i],
                    next_lmask=legal_mask_np(kits[i], ns) if not ns.done else np.zeros(N_ACTIONS, np.float32),
                ))
                if not ns.done:
                    sts[i] = ns
                    post_cnts[i] = pc_after
                    next_active.append(i)

            if post_net is not None and next_active:
                ni_t = torch.tensor(next_active, device=device, dtype=torch.long)
                loc_map = {i: loc for loc, i in enumerate(active)}
                z_upd = post_net.step_latent(
                    z[ni_t],
                    torch.tensor([acts[i] for i in next_active], device=device, dtype=torch.long),
                    torch.from_numpy(np.stack([vn_batch[loc_map[i]] for i in next_active])).to(device),
                    torch.from_numpy(np.stack([post_cnts[i] for i in next_active])).to(device),
                    torch.tensor([tq_map[i] for i in next_active], device=device, dtype=torch.float32),
                    torch.tensor([is_map[i] for i in next_active], device=device, dtype=torch.float32),
                    torch.tensor([sts[i].step_count / 16.0 for i in next_active], device=device, dtype=torch.float32),
                )
                z = z.clone()
                z[ni_t] = z_upd

            active = next_active

        for i in range(B):
            episodes.append(dict(
                v0=v0_all[i], vw=vw_all[i], lcnt=log_cnts[i],
                has_log=has_logs[i], sf0=float(sf0_all[i]), steps=ep_steps[i],
            ))
        n_done += B
    return episodes


def _collate_post_pool(ep_pool: list[dict], device: torch.device) -> dict:
    N = len(ep_pool)
    T = max(len(e["steps"]) for e in ep_pool)
    v0 = np.stack([e["v0"] for e in ep_pool]).astype(np.float32)
    vw = np.stack([e["vw"] for e in ep_pool]).astype(np.float32)
    lc = np.stack([e["lcnt"] for e in ep_pool]).astype(np.float32)
    hl = np.array([float(e["has_log"]) for e in ep_pool], dtype=np.float32)
    sf0 = np.array([e["sf0"] for e in ep_pool], dtype=np.float32)

    valid = np.zeros((N, T), dtype=np.bool_)
    a = np.zeros((N, T), dtype=np.int64)
    r = np.zeros((N, T), dtype=np.float32)
    dn = np.zeros((N, T), dtype=np.float32)
    sfb = np.zeros((N, T), dtype=np.float32)
    sfa = np.zeros((N, T), dtype=np.float32)
    pcb = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    pca = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    vn = np.zeros((N, T, D_VIS), dtype=np.float32)
    tq = np.zeros((N, T), dtype=np.float32)
    is_s = np.zeros((N, T), dtype=np.float32)
    lmc = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    lmn = np.zeros((N, T, N_ACTIONS), dtype=np.float32)

    for i, ep in enumerate(ep_pool):
        for t, s in enumerate(ep["steps"]):
            valid[i, t] = True
            a[i, t] = s["a"]
            r[i, t] = s["r"]
            dn[i, t] = float(s["done"])
            sfb[i, t] = s["sf_before"]
            sfa[i, t] = s["sf_after"]
            pcb[i, t] = s["pc_before"]
            pca[i, t] = s["pc_after"]
            vn[i, t] = s["v_next"]
            tq[i, t] = s["torque"]
            is_s[i, t] = s["is_seat"]
            lmc[i, t] = s["lmask"]
            lmn[i, t] = s["next_lmask"]

    return dict(
        N=N, T=T,
        v0=torch.from_numpy(v0).to(device), vw=torch.from_numpy(vw).to(device),
        lc=torch.from_numpy(lc).to(device), hl=torch.from_numpy(hl).to(device),
        sf0=torch.from_numpy(sf0).to(device), valid=torch.from_numpy(valid).to(device),
        a=torch.from_numpy(a).to(device), r=torch.from_numpy(r).to(device),
        dn=torch.from_numpy(dn).to(device), sfb=torch.from_numpy(sfb).to(device),
        sfa=torch.from_numpy(sfa).to(device), pcb=torch.from_numpy(pcb).to(device),
        pca=torch.from_numpy(pca).to(device), vn=torch.from_numpy(vn).to(device),
        tq=torch.from_numpy(tq).to(device), is_s=torch.from_numpy(is_s).to(device),
        lmc=torch.from_numpy(lmc).to(device), lmn=torch.from_numpy(lmn).to(device),
    )


def _unroll_post(net: PostRecoveryNet, buf: dict, bi: torch.Tensor):
    v0_b, vw_b, lc_b, hl_b, sf0_b = buf["v0"][bi], buf["vw"][bi], buf["lc"][bi], buf["hl"][bi], buf["sf0"][bi]
    a_b, vn_b, pca_b = buf["a"][bi], buf["vn"][bi], buf["pca"][bi]
    tq_b, is_b, sfa_b, val_m = buf["tq"][bi], buf["is_s"][bi], buf["sfa"][bi], buf["valid"][bi]
    B, T = a_b.shape
    ah_b = F.one_hot(a_b, num_classes=N_ACTIONS).float()
    step_raw = torch.cat([vn_b, ah_b, pca_b, tq_b.unsqueeze(-1), is_b.unsqueeze(-1), sfa_b.unsqueeze(-1)], dim=-1)
    x_all = net.step_in(step_raw)

    z = net.encode_wake(v0_b, vw_b, lc_b, hl_b, sf0_b)
    z_cur_l, z_nxt_l = [], []
    for t in range(T):
        z_cur_l.append(z)
        zn = net.gru(x_all[:, t], z)
        z_nxt_l.append(zn)
        z = torch.where(val_m[:, t:t + 1], zn, z)
    return torch.stack(z_cur_l, dim=1), torch.stack(z_nxt_l, dim=1)


def train_stage1_post(
    post_net: PostRecoveryNet, train_kits: list[KitSpec], vis_model: BenchVisionNet,
    rng: np.random.Generator, device: torch.device,
):
    """Train Stage-1 post-interruption recovery (`WakeEnc + PostGRU + Q_post`) to convergence first!"""
    target = PostRecoveryNet(post_net.d_vis, post_net.d_z).to(device)
    target.load_state_dict(post_net.state_dict())
    target.eval()

    ep_pool = collect_post_episodes_batched(train_kits, vis_model, None, n_episodes=2000, rng=rng, device=device)

    for rnd, (n_epochs, lr) in enumerate(((40, 2.5e-3), (45, 1.2e-3))):
        if rnd == 1:
            post_net.eval()
            ep_pool.extend(collect_post_episodes_batched(train_kits, vis_model, post_net, n_episodes=1800, rng=rng, device=device, eps=0.22))

        buf = _collate_post_pool(ep_pool, device)
        N_tot = buf["N"]
        batch_eps = 96
        opt = torch.optim.AdamW(post_net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.15)
        post_net.train()

        for _ in range(n_epochs):
            perm = torch.randperm(N_tot, device=device)
            for s0 in range(0, N_tot - batch_eps + 1, batch_eps):
                bi = perm[s0:s0 + batch_eps]
                val_m = buf["valid"][bi]
                a_v = buf["a"][bi][val_m]
                r_v = buf["r"][bi][val_m]
                dn_v = buf["dn"][bi][val_m]
                sfb_v = buf["sfb"][bi][val_m]
                sfa_v = buf["sfa"][bi][val_m]
                pcb_v = buf["pcb"][bi][val_m]
                pca_v = buf["pca"][bi][val_m]
                lmc_v = buf["lmc"][bi][val_m]
                lmn_v = buf["lmn"][bi][val_m]

                Zc, _ = _unroll_post(post_net, buf, bi)
                with torch.no_grad():
                    _, Zt_n = _unroll_post(target, buf, bi)
                    q1n, q2n = target.q_both(Zt_n[val_m], pca_v, sfa_v)
                    vn_val = _double_q_max(q1n, q2n, lmn_v)
                    vn_val = torch.where(dn_v > 0.5, torch.zeros_like(vn_val), vn_val)
                    y = r_v + (1.0 - dn_v) * vn_val

                zc_v = Zc[val_m]
                q1, q2 = post_net.q_both(zc_v, pcb_v, sfb_v)
                p1 = q1.gather(1, a_v[:, None]).squeeze(1)
                p2 = q2.gather(1, a_v[:, None]).squeeze(1)
                loss_q = F.smooth_l1_loss(p1, y) + F.smooth_l1_loss(p2, y)
                loss_l = F.binary_cross_entropy_with_logits(post_net.legal_head(zc_v), lmc_v)
                loss = loss_q + 0.3 * loss_l

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(post_net.parameters(), 2.0)
                opt.step()
                _polyak_update(target, post_net, tau=0.05)
            sched.step()
    post_net.eval()


# =====================================================================
# 3. STAGE 2: TRAIN LIVE WORLD MODEL + COUNTERFACTUAL `T_wake` & `Q_vawm` (STAGE 1 FROZEN!)
# =====================================================================
@torch.no_grad()
def collect_live_episodes_batched(
    train_kits: list[KitSpec], vis_model: BenchVisionNet, model: NeuralVAWM | None,
    n_episodes: int, rng: np.random.Generator, device: torch.device,
    eps: float = 0.25, batch_env: int = 64,
) -> list[dict]:
    """Collect uninterrupted live rollouts + counterfactual wake-up snapshots on steps {1..4}
    strictly on the 160 training kits!"""
    episodes = []
    n_done = 0
    while n_done < n_episodes:
        B = min(batch_env, n_episodes - n_done)
        kits = [train_kits[int(rng.integers(len(train_kits)))] for _ in range(B)]
        has_logs = [bool(rng.random() < 0.50) for _ in range(B)]
        log_modes = ["actions" if hl else "none" for hl in has_logs]
        styles = [(n_done + i) % 5 for i in range(B)]
        p_plans = [float(rng.choice([0.0, 0.5, 1.0])) for _ in range(B)]

        sts = [AssemblyState() for _ in range(B)]
        live_cnts = [np.zeros(N_ACTIONS, dtype=np.float32) for _ in range(B)]
        ep_steps = [[] for _ in range(B)]

        rgb0 = np.stack([corrupt_camera_rgb(render_state_rgb(kits[i], sts[i], 96), "noisy_dim", rng) for i in range(B)], axis=0)
        v0_all = extract_vis_batch(vis_model, rgb0, device, use_self_cal=True, tta=False)
        z = model.encode_open(torch.from_numpy(v0_all).to(device)) if model is not None else None

        active = list(range(B))
        while active:
            if model is not None:
                z_a = z[active]
                pc_a = torch.from_numpy(np.stack([live_cnts[i] for i in active])).to(device)
                sf_a = torch.tensor([sts[i].step_count / 16.0 for i in active], device=device, dtype=torch.float32)
                pt_a = torch.tensor([p_plans[i] for i in active], device=device, dtype=torch.float32)
                hl_a = torch.tensor([float(has_logs[i]) for i in active], device=device, dtype=torch.float32)
                qn1, qn2 = model.q_nom_both(z_a, pc_a, sf_a)
                qv1, qv2 = model.q_vawm_both(z_a, pc_a, sf_a, pt_a, hl_a)
                qn_m = (0.5 * (qn1 + qn2)).cpu().numpy()
                qv_m = (0.5 * (qv1 + qv2)).cpu().numpy()

            acts, lmasks = {}, {}
            for loc_i, i in enumerate(active):
                leg = legal_actions(kits[i], sts[i])
                lm = legal_mask_np(kits[i], sts[i])
                lmasks[i] = lm
                if model is not None and rng.random() > eps:
                    qv = qn_m[loc_i] if p_plans[i] <= 1e-6 else qv_m[loc_i]
                    qv = np.where(lm > 0.5, qv, -1e9)
                    acts[i] = int(np.argmax(qv))
                else:
                    acts[i] = _explore_pre_action(leg, rng, styles[i])

            next_rgbs, wake_rgbs, wake_ids = [], [], []
            ns_map, r_map, tq_map, is_map, stj_map = {}, {}, {}, {}, {}
            for i in active:
                a = acts[i]
                ns, r, _ = step_env(kits[i], sts[i], a, rng)
                ns_map[i] = ns
                r_map[i] = float(r)
                is_s = float(0 <= a <= 5)
                is_map[i] = is_s
                tq = float(rng.random() < (0.95 if ns.bay_status[a % 3] == JAMMED else 0.02)) if (0 <= a <= 5) else 0.0
                tq_map[i] = tq
                next_rgbs.append(corrupt_camera_rgb(render_state_rgb(kits[i], ns, 96), "noisy_dim", rng))
                # Record counterfactual wake-up snapshot on EVERY non-terminal step landing at {2, 3, 4}!!
                if not ns.done and 2 <= ns.step_count <= 4:
                    st_j = apply_interruption_jolt(kits[i], ns, rng, log_mode=log_modes[i])
                    stj_map[i] = st_j
                    wake_rgbs.append(corrupt_camera_rgb(render_state_rgb(kits[i], st_j, 96), "noisy_dim", rng))
                    wake_ids.append(i)

            vn_batch = extract_vis_batch(vis_model, np.stack(next_rgbs, axis=0), device, use_self_cal=True, tta=False)
            vw_map = {}
            if wake_rgbs:
                vw_batch = extract_vis_batch(vis_model, np.stack(wake_rgbs, axis=0), device, use_self_cal=True, tta=False)
                vw_map = {i: vw_batch[loc] for loc, i in enumerate(wake_ids)}

            next_active = []
            for loc_i, i in enumerate(active):
                a = acts[i]
                ns = ns_map[i]
                pc_b = live_cnts[i].copy()
                pc_a = pc_b.copy()
                pc_a[a] = min(1.0, pc_a[a] + 1.0 / 3.0)
                st_j = stj_map.get(i, None)
                vw = vw_map.get(i, None)
                lc_w = log_counts_np(st_j.action_log, has_logs[i]) if st_j is not None else None
                lm_w = legal_mask_np(kits[i], st_j) if st_j is not None else None

                ep_steps[i].append(dict(
                    a=a, r=r_map[i], done=bool(ns.done), next_sc=int(ns.step_count),
                    sf_before=sts[i].step_count / 16.0, sf_after=ns.step_count / 16.0,
                    pc_before=pc_b, pc_after=pc_a,
                    v_next=vn_batch[loc_i], torque=tq_map[i], is_seat=is_map[i],
                    lmask=lmasks[i],
                    next_lmask=legal_mask_np(kits[i], ns) if not ns.done else np.zeros(N_ACTIONS, np.float32),
                    v_wake=vw, lcnt_wake=lc_w, wake_lmask=lm_w,
                ))
                if not ns.done:
                    sts[i] = ns
                    live_cnts[i] = pc_a
                    next_active.append(i)

            if model is not None and next_active:
                ni_t = torch.tensor(next_active, device=device, dtype=torch.long)
                loc_map = {i: loc for loc, i in enumerate(active)}
                z_upd = model.step_live(
                    z[ni_t],
                    torch.tensor([acts[i] for i in next_active], device=device, dtype=torch.long),
                    torch.from_numpy(np.stack([vn_batch[loc_map[i]] for i in next_active])).to(device),
                    torch.from_numpy(np.stack([live_cnts[i] for i in next_active])).to(device),
                    torch.tensor([tq_map[i] for i in next_active], device=device, dtype=torch.float32),
                    torch.tensor([is_map[i] for i in next_active], device=device, dtype=torch.float32),
                    torch.tensor([sts[i].step_count / 16.0 for i in next_active], device=device, dtype=torch.float32),
                )
                z = z.clone()
                z[ni_t] = z_upd

            active = next_active

        for i in range(B):
            episodes.append(dict(v0=v0_all[i], has_log=has_logs[i], steps=ep_steps[i]))
        n_done += B
    return episodes


def _collate_live_pool(ep_pool: list[dict], post_net: PostRecoveryNet, device: torch.device) -> dict:
    """Collate live episodes AND precompute exact frozen Stage-1 `z_wake_star` & `V_post_star` targets ONCE!"""
    N = len(ep_pool)
    T = max(len(e["steps"]) for e in ep_pool)
    v0 = np.stack([e["v0"] for e in ep_pool]).astype(np.float32)
    hl = np.array([float(e["has_log"]) for e in ep_pool], dtype=np.float32)

    valid = np.zeros((N, T), dtype=np.bool_)
    a = np.zeros((N, T), dtype=np.int64)
    r = np.zeros((N, T), dtype=np.float32)
    dn = np.zeros((N, T), dtype=np.float32)
    sfb = np.zeros((N, T), dtype=np.float32)
    sfa = np.zeros((N, T), dtype=np.float32)
    h05 = np.zeros((N, T), dtype=np.float32)
    h10 = np.zeros((N, T), dtype=np.float32)
    pcb = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    pca = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    vn = np.zeros((N, T, D_VIS), dtype=np.float32)
    tq = np.zeros((N, T), dtype=np.float32)
    is_s = np.zeros((N, T), dtype=np.float32)
    lmn = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    has_w = np.zeros((N, T), dtype=np.bool_)
    vw = np.zeros((N, T, D_VIS), dtype=np.float32)
    lcw = np.zeros((N, T, N_ACTIONS), dtype=np.float32)
    lmw = np.zeros((N, T, N_ACTIONS), dtype=np.float32)

    for i, ep in enumerate(ep_pool):
        for t, s in enumerate(ep["steps"]):
            valid[i, t] = True
            a[i, t] = s["a"]
            r[i, t] = s["r"]
            dn[i, t] = float(s["done"])
            nsc = s["next_sc"]
            sfb[i, t] = s["sf_before"]
            sfa[i, t] = s["sf_after"]
            h05[i, t] = step_hazard(nsc, 0.5)
            h10[i, t] = step_hazard(nsc, 1.0)
            pcb[i, t] = s["pc_before"]
            pca[i, t] = s["pc_after"]
            vn[i, t] = s["v_next"]
            tq[i, t] = s["torque"]
            is_s[i, t] = s["is_seat"]
            lmn[i, t] = s["next_lmask"]
            if s["v_wake"] is not None:
                has_w[i, t] = True
                vw[i, t] = s["v_wake"]
                lcw[i, t] = s["lcnt_wake"]
                lmw[i, t] = s["wake_lmask"]

    buf = dict(
        N=N, T=T,
        v0=torch.from_numpy(v0).to(device), hl=torch.from_numpy(hl).to(device),
        valid=torch.from_numpy(valid).to(device), a=torch.from_numpy(a).to(device),
        r=torch.from_numpy(r).to(device), dn=torch.from_numpy(dn).to(device),
        sfb=torch.from_numpy(sfb).to(device), sfa=torch.from_numpy(sfa).to(device),
        h05=torch.from_numpy(h05).to(device), h10=torch.from_numpy(h10).to(device),
        pcb=torch.from_numpy(pcb).to(device), pca=torch.from_numpy(pca).to(device),
        vn=torch.from_numpy(vn).to(device), tq=torch.from_numpy(tq).to(device),
        is_s=torch.from_numpy(is_s).to(device), lmn=torch.from_numpy(lmn).to(device),
        has_w=torch.from_numpy(has_w).to(device),
    )

    # Precompute stationary frozen Stage-1 `z_wake_star` and `v_wake_star` ONCE on GPU!!
    zw_star = torch.zeros((N, T, post_net.d_z), device=device, dtype=torch.float32)
    vw_star = torch.zeros((N, T), device=device, dtype=torch.float32)
    with torch.no_grad():
        hw_t = buf["has_w"]
        if hw_t.any():
            idx_n, idx_t = torch.where(hw_t)
            vw_t = torch.from_numpy(vw[idx_n.cpu().numpy(), idx_t.cpu().numpy()]).to(device)
            lc_t = torch.from_numpy(lcw[idx_n.cpu().numpy(), idx_t.cpu().numpy()]).to(device)
            lm_t = torch.from_numpy(lmw[idx_n.cpu().numpy(), idx_t.cpu().numpy()]).to(device)
            v0_s = buf["v0"][idx_n]
            hl_s = buf["hl"][idx_n]
            sf_s = buf["sfa"][idx_n, idx_t]
            zw_s = post_net.encode_wake(v0_s, vw_t, lc_t, hl_s, sf_s)
            q1, q2 = post_net.q_both(zw_s, lc_t, sf_s)
            # Use mean Q for stationary wake-up target (avoids unnecessary min-Q depression relative to Q_nom!)
            q_m = 0.5 * (q1 + q2)
            v_s = q_m.masked_fill(lm_t < 0.5, -1e9).max(dim=-1).values
            zw_star[idx_n, idx_t] = zw_s
            vw_star[idx_n, idx_t] = v_s

    buf["zw_star"] = zw_star
    buf["vw_star"] = vw_star
    return buf


def _unroll_live(model: NeuralVAWM, buf: dict, bi: torch.Tensor):
    v0_b = buf["v0"][bi]
    a_b, vn_b, pca_b = buf["a"][bi], buf["vn"][bi], buf["pca"][bi]
    tq_b, is_b, sfa_b, val_m = buf["tq"][bi], buf["is_s"][bi], buf["sfa"][bi], buf["valid"][bi]
    B, T = a_b.shape
    ah_b = F.one_hot(a_b, num_classes=N_ACTIONS).float()
    step_raw = torch.cat([vn_b, ah_b, pca_b, tq_b.unsqueeze(-1), is_b.unsqueeze(-1), sfa_b.unsqueeze(-1)], dim=-1)
    x_all = model.live_step_in(step_raw)

    z = model.encode_open(v0_b)
    z_cur_l, z_nxt_l = [], []
    for t in range(T):
        z_cur_l.append(z)
        zn = model.live_gru(x_all[:, t], z)
        z_nxt_l.append(zn)
        z = torch.where(val_m[:, t:t + 1], zn, z)
    return torch.stack(z_cur_l, dim=1), torch.stack(z_nxt_l, dim=1)


def train_neural_vawm_seed(
    train_kits: list[KitSpec], vis_model: BenchVisionNet,
    seed: int, device: torch.device,
) -> NeuralVAWM:
    """Two-Stage Backward-Inductive Continuous Neural World Model training
    strictly on the 160 training kits (ZERO oracle labels, ZERO validation/test contact!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = NeuralVAWM().to(device)

    # STAGE 1: Train & freeze post-interruption recovery (`WakeEnc + PostGRU + Q_post`)
    train_stage1_post(model.post, train_kits, vis_model, rng, device)
    for p in model.post.parameters():
        p.requires_grad_(False)
    model.post.eval()

    # STAGE 2: Train live world model (`LiveGRU, T_live, T_wake, Q_nom, Q_vawm`) against frozen Stage-1 `V_post*`!
    target = NeuralVAWM().to(device)
    target.load_state_dict(model.state_dict())
    target.eval()
    stage2_params = [p for p in model.parameters() if p.requires_grad]

    ep_pool = collect_live_episodes_batched(train_kits, vis_model, None, n_episodes=2000, rng=rng, device=device)

    for rnd, (n_epochs, lr) in enumerate(((40, 2.5e-3), (45, 1.2e-3))):
        if rnd == 1:
            model.eval()
            ep_pool.extend(collect_live_episodes_batched(train_kits, vis_model, model, n_episodes=1800, rng=rng, device=device, eps=0.22))

        buf = _collate_live_pool(ep_pool, model.post, device)
        N_tot = buf["N"]
        batch_eps = 96
        opt = torch.optim.AdamW(stage2_params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.15)
        model.train()
        model.post.eval()

        for _ in range(n_epochs):
            perm = torch.randperm(N_tot, device=device)
            for s0 in range(0, N_tot - batch_eps + 1, batch_eps):
                bi = perm[s0:s0 + batch_eps]
                val_m = buf["valid"][bi]
                a_v = buf["a"][bi][val_m]
                r_v = buf["r"][bi][val_m]
                dn_v = buf["dn"][bi][val_m]
                sfb_v = buf["sfb"][bi][val_m]
                sfa_v = buf["sfa"][bi][val_m]
                pcb_v = buf["pcb"][bi][val_m]
                pca_v = buf["pca"][bi][val_m]
                lmn_v = buf["lmn"][bi][val_m]
                hl_v = buf["hl"][bi].unsqueeze(1).expand_as(buf["r"][bi])[val_m]
                hw_v = buf["has_w"][bi][val_m]
                zw_v = buf["zw_star"][bi][val_m]
                vw_v = buf["vw_star"][bi][val_m]
                h05_v = buf["h05"][bi][val_m]
                h10_v = buf["h10"][bi][val_m]

                Zc, Zn = _unroll_live(model, buf, bi)
                zc_v, zn_v = Zc[val_m], Zn[val_m]

                r_pred = model.r_head(zc_v).gather(1, a_v[:, None]).squeeze(1)
                loss_r = F.smooth_l1_loss(r_pred, r_v)
                z_im_l, z_im_w = model.imagine_next(zc_v, a_v, hl_v)
                m_nt = dn_v < 0.5
                loss_tl = F.mse_loss(z_im_l[m_nt], zn_v[m_nt].detach()) if m_nt.any() else torch.tensor(0.0, device=device)
                loss_tw = F.mse_loss(z_im_w[hw_v], zw_v[hw_v]) if hw_v.any() else torch.tensor(0.0, device=device)

                with torch.no_grad():
                    _, Zt_n = _unroll_live(target, buf, bi)
                    ztn_v = Zt_n[val_m]
                    # 1) Nominal target (h = 0)
                    qn1_t, qn2_t = target.q_nom_both(ztn_v, pca_v, sfa_v)
                    vn_nom = _double_q_max(qn1_t, qn2_t, lmn_v)
                    vn_nom = torch.where(dn_v > 0.5, torch.zeros_like(vn_nom), vn_nom)
                    y_nom = r_v + (1.0 - dn_v) * vn_nom

                    # 2) Counterfactual VAWM targets across p_int in {0.5, 1.0} using frozen Stage-1 `vw_v`!
                    ztn_2 = torch.cat([ztn_v, ztn_v], dim=0)
                    pca_2 = torch.cat([pca_v, pca_v], dim=0)
                    sfa_2 = torch.cat([sfa_v, sfa_v], dim=0)
                    lmn_2 = torch.cat([lmn_v, lmn_v], dim=0)
                    hl_2 = torch.cat([hl_v, hl_v], dim=0)
                    pt_2 = torch.cat([torch.full_like(r_v, 0.5), torch.ones_like(r_v)], dim=0)
                    h_2 = torch.cat([h05_v, h10_v], dim=0)
                    r_2 = torch.cat([r_v, r_v], dim=0)
                    dn_2 = torch.cat([dn_v, dn_v], dim=0)
                    vw_2 = torch.cat([vw_v, vw_v], dim=0)

                    qv1_t, qv2_t = target.q_vawm_both(ztn_2, pca_2, sfa_2, pt_2, hl_2)
                    vn_vawm = _double_q_max(qv1_t, qv2_t, lmn_2)
                    vn_vawm = torch.where(dn_2 > 0.5, torch.zeros_like(vn_vawm), vn_vawm)
                    y_vawm = r_2 + (1.0 - dn_2) * ((1.0 - h_2) * vn_vawm + h_2 * vw_2)

                qn1, qn2 = model.q_nom_both(zc_v, pcb_v, sfb_v)
                loss_qnom = (
                    F.smooth_l1_loss(qn1.gather(1, a_v[:, None]).squeeze(1), y_nom)
                    + F.smooth_l1_loss(qn2.gather(1, a_v[:, None]).squeeze(1), y_nom)
                )

                zc_2 = torch.cat([zc_v, zc_v], dim=0)
                pcb_2 = torch.cat([pcb_v, pcb_v], dim=0)
                sfb_2 = torch.cat([sfb_v, sfb_v], dim=0)
                a_2 = torch.cat([a_v, a_v], dim=0)
                qv1, qv2 = model.q_vawm_both(zc_2, pcb_2, sfb_2, pt_2, hl_2)
                loss_qvawm = (
                    F.smooth_l1_loss(qv1.gather(1, a_2[:, None]).squeeze(1), y_vawm)
                    + F.smooth_l1_loss(qv2.gather(1, a_2[:, None]).squeeze(1), y_vawm)
                )

                total_loss = 0.3 * loss_r + 0.8 * loss_tl + 1.5 * loss_tw + 1.5 * loss_qnom + 2.0 * loss_qvawm
                opt.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(stage2_params, 2.0)
                opt.step()
                _polyak_update(target, model, tau=0.05)
            sched.step()

    model.eval()
    return model


# =====================================================================
# 4. HEAD-TO-HEAD EVALUATION: Neural-Nominal, Neural-VAWM, VAWM-SelfCal, Covers-Last, Recover-Only
# =====================================================================
@torch.no_grad()
def run_neural_episode(
    kit: KitSpec, vis_model: BenchVisionNet, n_wm: NeuralVAWM,
    p_int: float, p_plan: float, log_mode: str, cam_mode: str,
    use_self_cal: bool, device: torch.device, ep_seed: int,
) -> dict:
    rng = np.random.default_rng(ep_seed)
    st = AssemblyState()
    has_log = (log_mode == "actions")
    will_int = bool(rng.random() < p_int)
    k_int = int(rng.integers(2, 5)) if will_int else 999

    v0 = extract_vis_single(vis_model, corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng), device, use_self_cal=use_self_cal, tta=use_self_cal)
    v0_t = torch.from_numpy(v0).unsqueeze(0).to(device)
    z = n_wm.encode_open(v0_t)
    phase_cnt = np.zeros(N_ACTIONS, dtype=np.float32)
    interrupted = False
    ret = 0.0
    c0_early = False

    while not st.done:
        lmask = legal_mask_np(kit, st)
        a = n_wm.choose_action(z, phase_cnt, st.step_count, lmask, interrupted, has_log, p_plan)
        if a == 12 and st.bay_status[2] == EMPTY and not kit.bay2_stacked_on_c0:
            c0_early = True
        st, r, _ = step_env(kit, st, a, rng)
        ret += r
        if st.done:
            break

        if not interrupted and st.step_count == k_int:
            st = apply_interruption_jolt(kit, st, rng, log_mode=log_mode)
            vw = extract_vis_single(vis_model, corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng), device, use_self_cal=use_self_cal, tta=use_self_cal)
            lc_w = log_counts_np(st.action_log, has_log)
            z = n_wm.post.encode_wake(
                v0_t,
                torch.from_numpy(vw).unsqueeze(0).to(device),
                torch.from_numpy(lc_w).unsqueeze(0).to(device),
                torch.tensor([float(has_log)], device=device),
                torch.tensor([st.step_count / 16.0], device=device),
            )
            phase_cnt = lc_w.copy()
            interrupted = True
        else:
            phase_cnt[a] = min(1.0, phase_cnt[a] + 1.0 / 3.0)
            vn = extract_vis_single(vis_model, corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng), device, use_self_cal=use_self_cal, tta=use_self_cal)
            is_seat = float(0 <= a <= 5)
            torque = float(rng.random() < (0.95 if st.bay_status[a % 3] == JAMMED else 0.02)) if (0 <= a <= 5) else 0.0
            a_t = torch.tensor([a], device=device)
            vn_t = torch.from_numpy(vn).unsqueeze(0).to(device)
            pc_t = torch.from_numpy(phase_cnt).unsqueeze(0).to(device)
            tq_t = torch.tensor([torque], device=device)
            is_t = torch.tensor([is_seat], device=device)
            sf_t = torch.tensor([st.step_count / 16.0], device=device)
            if interrupted:
                z = n_wm.post.step_latent(z, a_t, vn_t, pc_t, tq_t, is_t, sf_t)
            else:
                z = n_wm.step_live(z, a_t, vn_t, pc_t, tq_t, is_t, sf_t)

    return dict(
        archetype=kit.archetype, ret=float(ret), clean=float(st.outcome == "clean"),
        defect=float(st.n_defects > 0), teardowns=float(st.n_teardowns),
        flat_c0_early=float(c0_early),
    )


@torch.no_grad()
def run_hybrid_selfcal_episode(
    kit: KitSpec, vis_model: BenchVisionNet, vc: VisualChannelCal,
    policy_name: str, p_int: float, log_mode: str, cam_mode: str,
    use_self_cal: bool, device: torch.device, ep_seed: int,
    cached_wm=None, cached_pl=None, cached_pr=None,
) -> dict:
    rng = np.random.default_rng(ep_seed)
    st = AssemblyState()
    raw0 = render_state_rgb(kit, st, 96)
    img0 = corrupt_camera_rgb(raw0, cam_mode, rng)
    wm = cached_wm if cached_wm is not None else infer_wm_spec_from_opening_rgb(vis_model, img0, vc, device, use_self_cal=use_self_cal)
    plan_p = p_int if policy_name.startswith("vawm") else 0.0
    pl = cached_pl if cached_pl is not None else VerifiableBellmanPlanner(wm, plan_p_int=plan_p, log_mode=log_mode)
    pr = cached_pr if cached_pr is not None else VerifiableBellmanPlanner(wm, plan_p_int=0.0, log_mode=log_mode)

    b = init_belief()
    will_int = bool(rng.random() < p_int)
    k_int = int(rng.integers(2, 5)) if will_int else 999
    ret = 0.0
    c0_early = False

    while not st.done:
        leg = legal_actions(kit, st)
        if policy_name == "covers_last":
            a = covers_last_action(wm, b, leg)
        elif policy_name == "recover_only":
            a = pl.choose_action(b, leg, 16 - st.step_count) if not b.interrupted_yet else pr.choose_action(b, leg, 16 - st.step_count)
        else:
            a = pl.choose_action(b, leg, 16 - st.step_count)
        if a == 12 and st.bay_status[2] == EMPTY and not kit.bay2_stacked_on_c0:
            c0_early = True
        st, r, _ = step_env(kit, st, a, rng)
        ret += r
        if st.done:
            break

        img_t = corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng)
        jf, pf, _, _ = infer_obs_flags_from_rgb(vis_model, img_t, device, use_self_cal=use_self_cal)
        jfl = list(jf)
        if 0 <= a <= 5:
            i = a % 3
            jfl[i] = bool(rng.random() < (vc.tpr_live_torque if st.bay_status[i] == JAMMED else vc.fpr_live_torque))
        b = update_belief_from_action_and_obs(wm, b, a, tuple(jfl), pf)

        if st.step_count == k_int and not b.interrupted_yet:
            st = apply_interruption_jolt(kit, st, rng, log_mode=log_mode)
            w_img = corrupt_camera_rgb(render_state_rgb(kit, st, 96), cam_mode, rng)
            wjf, wpf, _, _ = infer_obs_flags_from_rgb(vis_model, w_img, device, use_self_cal=use_self_cal)
            b = reconstruct_belief_after_interruption(
                wm, [s != EMPTY for s in st.bay_status], st.bay_mode, st.cover_closed,
                st.action_log, wjf, wpf, log_mode=log_mode,
            )

    return dict(
        archetype=kit.archetype, ret=float(ret), clean=float(st.outcome == "clean"),
        defect=float(st.n_defects > 0), teardowns=float(st.n_teardowns),
        flat_c0_early=float(c0_early),
    )


def main():
    t0 = time.time()
    split = "val" if "--split=val" in sys.argv else "test"
    eval_only = "--eval-only" in sys.argv
    resume = "--resume" in sys.argv
    neural_only = "--neural-only" in sys.argv
    seed1_only = "--seed1-only" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_kits = get_split_kits("train")
    eval_kits = get_split_kits(split)
    cal_doc = json.loads((OUT / "vision_wm_calibration.json").read_text(encoding="utf-8"))

    vis_models = []
    for s_str, diag in cal_doc["seeds"].items():
        m = BenchVisionNet().to(device)
        m.load_state_dict(torch.load(MODELS_DIR / f"bench_vision_s{s_str}.pt", map_location=device, weights_only=True))
        m.eval()
        vis_models.append((int(s_str), m, VisualChannelCal(**diag["vis_cal"])))
    if seed1_only:
        vis_models = vis_models[:1]

    print(f"=== Neural-VAWM & Test-Time Self-Calibration ({split.upper()}, {len(eval_kits)} disjoint kits, seeds={len(vis_models)}, device={device}) ===", flush=True)

    n_models = []
    n_hashes = {}
    n_params = 0
    for si, (vs, vm, vc) in enumerate(vis_models):
        ns = 4101 + si
        ckpt_p = MODELS_DIR / f"neural_vawm_s{ns}.pt"
        if (eval_only or resume) and ckpt_p.exists():
            nm = NeuralVAWM().to(device)
            try:
                nm.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
                nm.eval()
                tag = "Loaded "
                dt = 0.0
            except RuntimeError:
                ts = time.time()
                nm = train_neural_vawm_seed(train_kits, vm, seed=ns, device=device)
                torch.save(nm.state_dict(), ckpt_p)
                tag = "Trained"
                dt = time.time() - ts
        else:
            ts = time.time()
            nm = train_neural_vawm_seed(train_kits, vm, seed=ns, device=device)
            torch.save(nm.state_dict(), ckpt_p)
            tag = "Trained"
            dt = time.time() - ts
        n_params = sum(p.numel() for p in nm.parameters())
        n_hashes[ckpt_p.name] = sha256_short(ckpt_p)
        n_models.append((ns, nm))
        print(f"  {tag} neural_vawm_s{ns} ({n_params:,} params, paired w/ vision s{vs}) in {dt:.1f}s", flush=True)

    conds = [
        ("actions_p000_noisy",     0.00, "actions", "noisy_dim",       71000),
        ("actions_p050_noisy",     0.50, "actions", "noisy_dim",       72000),
        ("actions_p100_noisy",     1.00, "actions", "noisy_dim",       73000),
        ("zerolog_p100_noisy",     1.00, "none",    "noisy_dim",       74000),
        ("actions_p100_dim_ood",   1.00, "actions", "dim_ood",         75000),
        ("actions_p100_bright",    1.00, "actions", "bright_blur_ood", 76000),
        ("actions_p100_stain_neg", 1.00, "actions", "local_stain_ood", 77000),
    ]
    n_trials = 5
    pols = ("neural_nominal", "neural_vawm") if neural_only else (
        "vawm_uncal", "vawm_selfcal", "covers_last_selfcal", "recover_only_selfcal", "neural_nominal", "neural_vawm"
    )
    out_conds = {}

    for cname, pint, lm, cm, bseed in conds:
        kit_rets = {p: np.zeros((len(vis_models), len(eval_kits))) for p in pols}
        rows_all = {p: [] for p in pols}

        for si, ((vs, vm, vc), (ns, nm)) in enumerate(zip(vis_models, n_models)):
            for ki, kit in enumerate(eval_kits):
                if not neural_only:
                    rng0 = np.random.default_rng(bseed + ki * 100)
                    img0 = corrupt_camera_rgb(render_state_rgb(kit, AssemblyState(), 96), cm, rng0)
                    wm_uc = infer_wm_spec_from_opening_rgb(vm, img0, vc, device, use_self_cal=False)
                    wm_sc = infer_wm_spec_from_opening_rgb(vm, img0, vc, device, use_self_cal=True)
                    pl_uc = VerifiableBellmanPlanner(wm_uc, plan_p_int=pint, log_mode=lm)
                    pr_uc = VerifiableBellmanPlanner(wm_uc, plan_p_int=0.0,  log_mode=lm)
                    pl_sc = VerifiableBellmanPlanner(wm_sc, plan_p_int=pint, log_mode=lm)
                    pr_sc = VerifiableBellmanPlanner(wm_sc, plan_p_int=0.0,  log_mode=lm)

                k_acc = {p: [] for p in pols}
                for tr in range(n_trials):
                    es = bseed + ki * 100 + tr
                    if not neural_only:
                        r_uc = run_hybrid_selfcal_episode(kit, vm, vc, "vawm",         pint, lm, cm, False, device, es, wm_uc, pl_uc, pr_uc)
                        r_sc = run_hybrid_selfcal_episode(kit, vm, vc, "vawm",         pint, lm, cm, True,  device, es, wm_sc, pl_sc, pr_sc)
                        r_cl = run_hybrid_selfcal_episode(kit, vm, vc, "covers_last",  pint, lm, cm, True,  device, es, wm_sc, pr_sc, pr_sc)
                        r_ro = run_hybrid_selfcal_episode(kit, vm, vc, "recover_only", pint, lm, cm, True,  device, es, wm_sc, pr_sc, pr_sc)
                    p_nv = 0.0 if pint <= 1e-6 else 0.5
                    r_nn = run_neural_episode(kit, vm, nm, pint, 0.0,  lm, cm, True, device, es)
                    r_nv = run_neural_episode(kit, vm, nm, pint, p_nv, lm, cm, True, device, es)
                    pairs = (("neural_nominal", r_nn), ("neural_vawm", r_nv)) if neural_only else (
                        ("vawm_uncal", r_uc), ("vawm_selfcal", r_sc), ("covers_last_selfcal", r_cl),
                        ("recover_only_selfcal", r_ro), ("neural_nominal", r_nn), ("neural_vawm", r_nv)
                    )
                    for pk, rv in pairs:
                        rows_all[pk].append(rv)
                        k_acc[pk].append(rv["ret"])
                for pk in pols:
                    kit_rets[pk][si, ki] = float(np.mean(k_acc[pk]))

        def _agg(rl):
            flat = [r for r in rl if r["archetype"] == "flat_opaque"]
            return dict(
                ret=float(np.mean([r["ret"] for r in rl])),
                clean=float(np.mean([r["clean"] for r in rl])),
                defect=float(np.mean([r["defect"] for r in rl])),
                teardowns=float(np.mean([r["teardowns"] for r in rl])),
                flat_c0_early=float(np.mean([r["flat_c0_early"] for r in flat])) if flat else 0.0,
            )

        aggs = {p: _agg(rows_all[p]) for p in pols}
        km = {p: kit_rets[p].mean(axis=0) for p in pols}
        if neural_only:
            cis = dict(neural_vawm_minus_neural_nom=paired_kit_bootstrap_ci(km["neural_vawm"], km["neural_nominal"], seed=bseed + 4))
            print(
                f"  [{cname:22s}] Neural-Nom={aggs['neural_nominal']['ret']:+5.2f} (td={aggs['neural_nominal']['teardowns']:.2f}, def={aggs['neural_nominal']['defect']*100:4.1f}%, c0e={aggs['neural_nominal']['flat_c0_early']*100:4.1f}%) -> "
                f"Neural-VAWM={aggs['neural_vawm']['ret']:+5.2f} (td={aggs['neural_vawm']['teardowns']:.2f}, def={aggs['neural_vawm']['defect']*100:4.1f}%, c0e={aggs['neural_vawm']['flat_c0_early']*100:4.1f}%) | "
                f"NV-NN={cis['neural_vawm_minus_neural_nom']['mean']:+.2f} [{cis['neural_vawm_minus_neural_nom']['ci95'][0]:+.2f},{cis['neural_vawm_minus_neural_nom']['ci95'][1]:+.2f}]",
                flush=True,
            )
        else:
            cis = dict(
                selfcal_minus_uncal=paired_kit_bootstrap_ci(km["vawm_selfcal"], km["vawm_uncal"], seed=bseed + 1),
                selfcal_minus_covers_last=paired_kit_bootstrap_ci(km["vawm_selfcal"], km["covers_last_selfcal"], seed=bseed + 2),
                selfcal_minus_recover_only=paired_kit_bootstrap_ci(km["vawm_selfcal"], km["recover_only_selfcal"], seed=bseed + 3),
                neural_vawm_minus_neural_nom=paired_kit_bootstrap_ci(km["neural_vawm"], km["neural_nominal"], seed=bseed + 4),
                neural_vawm_minus_recover_only=paired_kit_bootstrap_ci(km["neural_vawm"], km["recover_only_selfcal"], seed=bseed + 5),
                neural_vawm_minus_vawm_selfcal=paired_kit_bootstrap_ci(km["neural_vawm"], km["vawm_selfcal"], seed=bseed + 6),
            )
            print(
                f"  [{cname:22s}] VAWM-Uncal={aggs['vawm_uncal']['ret']:+5.2f} -> "
                f"VAWM-SelfCal={aggs['vawm_selfcal']['ret']:+5.2f} (CovLast={aggs['covers_last_selfcal']['ret']:+5.2f}, "
                f"RecOnly={aggs['recover_only_selfcal']['ret']:+5.2f}) | "
                f"Neural-Nom={aggs['neural_nominal']['ret']:+5.2f} -> "
                f"Neural-VAWM={aggs['neural_vawm']['ret']:+5.2f} (td={aggs['neural_vawm']['teardowns']:.2f}, def={aggs['neural_vawm']['defect']*100:4.1f}%) | "
                f"SC-Unc={cis['selfcal_minus_uncal']['mean']:+.2f}, NV-NN={cis['neural_vawm_minus_neural_nom']['mean']:+.2f}",
                flush=True,
            )
        out_conds[cname] = dict(p_int=pint, log_mode=lm, cam_mode=cm, policies=aggs, paired_cis=cis)

    if neural_only or seed1_only:
        print(f"\n[val check] Finished {split} check in {round(time.time() - t0, 2)}s (left upgrades_{split}.json intact)")
        return

    doc = dict(
        split=split, n_kits=len(eval_kits), n_trials=n_trials, n_seeds=len(vis_models),
        neural_params=n_params, neural_ckpt_hashes=n_hashes,
        conditions=out_conds, elapsed_sec=round(time.time() - t0, 2),
    )
    out_p = OUT / f"upgrades_{split}.json"
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved {split} upgrades results to {out_p} in {doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
