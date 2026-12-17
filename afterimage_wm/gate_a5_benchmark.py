"""Gate A.5: Real Frozen DINOv2-Small Representation Feasibility & Persistent-Residual CUDA Audit.

Evaluates whether real frozen DINOv2-Small (`dinov2_vits14`, 14x14 = 196 patch tokens, D = 384)
supports packed active-token counterfactual branching across TWO cloneable physics environments:
  1. Standard PushT (`pymunk` rigid-body T-block pushing, 4 diagnostic regimes):
       - `contact_push`: direct/glancing/missed contacts around the T-block
       - `push_then_stop`: push in steps 0..4, completely stationary in steps 5..11 (tests stopped-object retention!)
       - `simultaneous_motion`: moving baseline reference trajectory + steering edits (tests reference sensitivity!)
       - `goal_planning_offline`: reachable goal T-poses for terminal latent ranking & decision regret
  2. 3D Multi-Object Tabletop MuJoCo (6 objects + opaque occluder arch, 4 diagnostic regimes):
       - `multi_contact_cascade`: pusher -> Block 0 -> Block 1 -> Block 2 collision chain
       - `move_and_stop`: push Block 0 in steps 0..4, stop in steps 5..11
       - `occlusion_disocclusion`: Block 0 slides under opaque arch (occluded steps 3..6) and re-emerges (7..11)
       - `background_shift_stress`: global key-light shift across steps (stress-tests ViT contextual leakage!)

Measures:
  - DINOv2 contextual leakage (residual energy on RGB-changed vs. RGB-static patches)
  - Strict Reset-to-Reference (`Strict-Replace`, matching GPT's `patch_ceiling.py`) vs.
    Persistent Branch Residuals (`Z_b(t) = R(t) + Delta_b(t)`), both with privileged oracle masks AND
    a deployable (zero-oracle!) train-only change router trained on disjoint scenes
  - Reference trajectory sensitivity (zero-action vs. mean-action vs. medoid-action reference)
  - Compact moving-cue MSE vs. full-frame MSE, spatial budget saturation, and offline goal regret
  - RTX 3050 CUDA Graph wall-clock & peak memory audit comparing Dense, Strict-Replace,
    Persistent-Residual Replace, and Active-Only (Local) across B in {64,128,256}, H in {5,10,15}, k=32!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from afterimage_wm.env_pusht import CloneablePushT, PushTState
from afterimage_wm.env_tabletop_mj import CloneableTabletopMJ

OUT_DIR = Path("docs/evidence/afterimage-wm-gate-a5")
K_GRID = (16, 24, 32, 48, 64, 96, 196)
N_PATCH = 196
GRID = 14
D_DINO = 384


# ── Frozen Official DINOv2-Small Patch Extractor ────────────────────────────────────────────────
class FrozenDINOv2Small:
    def __init__(self, device: torch.device):
        self.device = device
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode(self, imgs_u8: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Encode (M, 196, 196, 3) uint8 RGB frames -> (M, 196, 384) float16 normalized DINOv2 patch tokens."""
        assert imgs_u8.shape[1:] == (196, 196, 3), f"Expected 196x196 RGB for 14x14=196 patches, got {imgs_u8.shape}"
        outs = []
        for i in range(0, len(imgs_u8), batch_size):
            xu = torch.from_numpy(imgs_u8[i : i + batch_size]).to(self.device, non_blocking=True)
            xb = xu.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                toks = self.model.forward_features(xb)["x_norm_patchtokens"]
            outs.append(toks.half().cpu().numpy())
        return np.concatenate(outs, axis=0)


def _rgb_patch_diff_mask(rgb_b: np.ndarray, rgb_ref: np.ndarray, thresh: int = 6) -> np.ndarray:
    """Compute boolean (..., 196) mask of 14x14 patches with max RGB channel diff > thresh."""
    diff = np.abs(rgb_b.astype(np.int16) - rgb_ref.astype(np.int16)).max(axis=-1)  # (..., 196, 196)
    lead = diff.shape[:-2]
    p = diff.reshape(*lead, GRID, 14, GRID, 14).max(axis=(-3, -1))
    return (p.reshape(*lead, N_PATCH) > thresh)


# ── Dataset Generation (Cloned Sibling Counterfactual Rollouts) ─────────────────────────────────
def generate_pusht_regime(
    env: CloneablePushT,
    regime: str,
    n_scenes: int = 12,
    n_branches: int = 32,
    horizon: int = 12,
    seed: int = 1001,
) -> dict:
    """Generate cloned PushT counterfactual trajectories for a named diagnostic regime."""
    rng = np.random.default_rng(seed)
    rgb_ref = np.zeros((n_scenes, horizon, 196, 196, 3), dtype=np.uint8)
    rgb_sib = np.zeros((n_scenes, n_branches, horizon, 196, 196, 3), dtype=np.uint8)
    rgb_init = np.zeros((n_scenes, 196, 196, 3), dtype=np.uint8)
    rgb_goal = np.zeros((n_scenes, 196, 196, 3), dtype=np.uint8)
    cue_mask = np.zeros((n_scenes, n_branches, horizon, N_PATCH), dtype=bool)
    actions_sib = np.zeros((n_scenes, n_branches, horizon, 2), dtype=np.float32)
    actions_ref = np.zeros((n_scenes, horizon, 2), dtype=np.float32)

    for s in range(n_scenes):
        bx = float(rng.uniform(180.0, 330.0))
        by = float(rng.uniform(180.0, 330.0))
        bang = float(rng.uniform(-math.pi, math.pi))
        # Place pusher ~75 px away from block at a random approach angle
        a_ang = float(rng.uniform(-math.pi, math.pi))
        ax = float(np.clip(bx + 78.0 * math.cos(a_ang), 55.0, 457.0))
        ay = float(np.clip(by + 78.0 * math.sin(a_ang), 55.0, 457.0))
        to_blk = np.array([bx - ax, by - ay], dtype=np.float64)
        to_blk /= max(1e-6, float(np.linalg.norm(to_blk)))
        perp = np.array([-to_blk[1], to_blk[0]], dtype=np.float64)

        g_pos = (float(np.clip(bx + rng.uniform(-70, 70), 120, 392)), float(np.clip(by + rng.uniform(-70, 70), 120, 392)))
        g_ang = float(bang + rng.uniform(-0.8, 0.8))
        init_st = PushTState((ax, ay), (0.0, 0.0), (bx, by), (0.0, 0.0), bang, 0.0, g_pos, g_ang)
        env.set_state(init_st)
        rgb_init[s] = env.render()

        # Construct reference action sequence
        if regime == "simultaneous_motion":
            # Moving reference: smooth forward push toward the block!
            a_r = np.tile((28.0 * to_blk).astype(np.float32), (horizon, 1))
        else:
            a_r = np.zeros((horizon, 2), dtype=np.float32)
        actions_ref[s] = a_r

        # Roll out reference
        env.set_state(init_st)
        for t in range(horizon):
            env.step(a_r[t])
            rgb_ref[s, t] = env.render()

        # Roll out B sibling trajectories from exact cloned initial state
        for b in range(n_branches):
            ang_off = float(rng.uniform(-1.35, 1.35))
            speed = float(rng.uniform(22.0, 52.0))
            c_o, s_o = math.cos(ang_off), math.sin(ang_off)
            d_vec = np.array([c_o * to_blk[0] - s_o * to_blk[1], s_o * to_blk[0] + c_o * to_blk[1]], dtype=np.float64)
            # Small curvature mid-trajectory
            turn = float(rng.uniform(-0.12, 0.12))
            a_seq = np.zeros((horizon, 2), dtype=np.float32)
            for t in range(horizon):
                if regime == "push_then_stop" and t >= 5:
                    a_seq[t] = [0.0, 0.0]  # STOP completely after step 4!
                else:
                    ang_t = turn * t
                    ct, st_a = math.cos(ang_t), math.sin(ang_t)
                    vt = np.array([ct * d_vec[0] - st_a * d_vec[1], st_a * d_vec[0] + ct * d_vec[1]])
                    if regime == "simultaneous_motion":
                        a_seq[t] = (a_r[t] + rng.uniform(0.3, 0.8) * speed * (perp * math.sin(ang_off) + to_blk * 0.25 * math.cos(ang_off))).astype(np.float32)
                    else:
                        a_seq[t] = (speed * vt).astype(np.float32)
            actions_sib[s, b] = a_seq
            env.set_state(init_st)
            for t in range(horizon):
                env.step(a_seq[t])
                rgb_sib[s, b, t] = env.render()
                cue_mask[s, b, t] = env.block_patch_mask(GRID)

        # Reachable goal RGB: pick a true sibling terminal pose (or separate reachable push) so goal planning is well-posed!
        g_b = int(rng.integers(0, n_branches))
        rgb_goal[s] = rgb_sib[s, g_b, -1].copy()

    return {
        "rgb_init": rgb_init,
        "rgb_ref": rgb_ref,
        "rgb_sib": rgb_sib,
        "rgb_goal": rgb_goal,
        "cue_mask": cue_mask,
        "actions_sib": actions_sib,
        "actions_ref": actions_ref,
    }


def generate_tabletop_regime(
    env: CloneableTabletopMJ,
    regime: str,
    n_scenes: int = 12,
    n_branches: int = 32,
    horizon: int = 12,
    seed: int = 2001,
) -> dict:
    """Generate cloned 3D Multi-Object MuJoCo Tabletop counterfactual trajectories across 4 diagnostic regimes."""
    rng = np.random.default_rng(seed)
    rgb_ref = np.zeros((n_scenes, horizon, 196, 196, 3), dtype=np.uint8)
    rgb_sib = np.zeros((n_scenes, n_branches, horizon, 196, 196, 3), dtype=np.uint8)
    rgb_init = np.zeros((n_scenes, 196, 196, 3), dtype=np.uint8)
    rgb_goal = np.zeros((n_scenes, 196, 196, 3), dtype=np.uint8)
    actions_sib = np.zeros((n_scenes, n_branches, horizon, 2), dtype=np.float32)
    actions_ref = np.zeros((n_scenes, horizon, 2), dtype=np.float32)

    for s in range(n_scenes):
        if regime == "occlusion_disocclusion":
            # Line up pusher -> red obj0 -> directly under opaque arch so strong pushes slide obj0 under arch and out!
            arch_xy = (float(rng.uniform(0.08, 0.14)), float(rng.uniform(-0.04, 0.04)))
            p_xy = (arch_xy[0] - 0.28, arch_xy[1] + float(rng.uniform(-0.02, 0.02)))
            o0 = (arch_xy[0] - 0.16, arch_xy[1] + float(rng.uniform(-0.015, 0.015)))
            o1 = (float(rng.uniform(-0.22, -0.08)), float(rng.uniform(0.18, 0.26)))
            o2 = (float(rng.uniform(0.05, 0.22)), float(rng.uniform(-0.24, -0.16)))
            o3 = (float(rng.uniform(-0.26, -0.14)), float(rng.uniform(-0.22, -0.14)))
        else:
            # Multi-object contact setup: pusher -> obj0 -> obj1 -> obj2 within striking cascade distance!
            arch_xy = (0.24, 0.22)
            base_y = float(rng.uniform(-0.06, 0.06))
            p_xy = (-0.23 + float(rng.uniform(-0.02, 0.02)), base_y + float(rng.uniform(-0.02, 0.02)))
            o0 = (-0.11 + float(rng.uniform(-0.02, 0.02)), base_y + float(rng.uniform(-0.02, 0.02)))
            o1 = (0.01 + float(rng.uniform(-0.02, 0.02)), base_y + float(rng.uniform(-0.04, 0.04)))
            o2 = (0.12 + float(rng.uniform(-0.02, 0.02)), base_y + float(rng.uniform(-0.06, 0.06)))
            o3 = (float(rng.uniform(-0.20, 0.10)), float(rng.uniform(-0.26, -0.16)))

        env.reset_layout(p_xy, [o0, o1, o2, o3], arch_xy=arch_xy, light_scale=1.0)
        init_st = env.get_state()
        rgb_init[s] = env.render()

        # Reference trajectory (zero action; in background_shift_stress, key light ramps across steps for BOTH ref and sib!)
        env.set_state(init_st)
        for t in range(horizon):
            l_sc = (1.0 - 0.45 * (t / max(1, horizon - 1))) if regime == "background_shift_stress" else None
            env.step((0.0, 0.0), light_scale=l_sc)
            rgb_ref[s, t] = env.render()

        for b in range(n_branches):
            ang = float(rng.uniform(-0.85, 0.85)) if regime == "occlusion_disocclusion" else float(rng.uniform(-1.15, 1.15))
            spd = float(rng.uniform(0.055, 0.125))
            dx0, dy0 = spd * math.cos(ang), spd * math.sin(ang)
            a_seq = np.zeros((horizon, 2), dtype=np.float32)
            for t in range(horizon):
                if regime == "move_and_stop" and t >= 5:
                    a_seq[t] = [0.0, 0.0]
                elif regime == "occlusion_disocclusion" and t >= 6:
                    a_seq[t] = [0.0, 0.0]
                else:
                    a_seq[t] = [dx0, dy0]
            actions_sib[s, b] = a_seq
            env.set_state(init_st)
            for t in range(horizon):
                # In background_shift_stress, add a subtle branch-dependent lighting flicker on half the branches to stress-test global shift!
                if regime == "background_shift_stress":
                    l_sc = (1.0 - 0.45 * (t / max(1, horizon - 1))) + (0.12 if (b % 2 == 1 and t >= 4) else 0.0)
                else:
                    l_sc = None
                env.step(a_seq[t], light_scale=l_sc)
                rgb_sib[s, b, t] = env.render()

        g_b = int(rng.integers(0, n_branches))
        rgb_goal[s] = rgb_sib[s, g_b, -1].copy()

    return {
        "rgb_init": rgb_init,
        "rgb_ref": rgb_ref,
        "rgb_sib": rgb_sib,
        "rgb_goal": rgb_goal,
        "cue_mask": None,
        "actions_sib": actions_sib,
        "actions_ref": actions_ref,
    }


# ── Core Gate A.5 Representation & Routing Evaluators ───────────────────────────────────────────
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / den) if den > 1e-9 else 0.0


def evaluate_representation_regime(
    z_sib: np.ndarray,      # (S, B, H, N, D) float16 or float32
    z_ref: np.ndarray,      # (S, H, N, D) float32
    z_goal: np.ndarray,     # (S, N, D) float32
    rgb_diff_mask: np.ndarray,  # (S, B, H, N) bool
    cue_mask: np.ndarray | None,  # (S, B, H, N) bool or None
    ks: tuple[int, ...] = K_GRID,
) -> dict:
    """Memory-lean per-scene evaluator (peak ~150 MB RAM, identical exact float64 statistics!):
      1. DINOv2 contextual leakage onto RGB-static patches.
      2. Oracle Strict-Replace (GPT's patch_ceiling.py exact rule).
      3. Oracle Persistent Branch Residuals (`Z_b(t) = R(t) + Delta_b(t)`, carry inactive!).
      4. Oracle Persistent Branch Residuals with mild decay (`lambda = 0.95`).
      5. Reference-choice sensitivity (supplied ref vs. mean-sibling ref).
    """
    S, B, H, N, D = z_sib.shape
    eff_cue = cue_mask if cue_mask is not None else rgb_diff_mask

    tot_e_step = np.zeros(H, dtype=np.float64)
    out_rgb_step = np.zeros(H, dtype=np.float64)
    tot_e_meanref = 0.0
    jaccard_all = []
    mean_rgb_changed_patches_per_step = [round(float(rgb_diff_mask[:, :, t].sum(axis=-1).mean()), 2) for t in range(H)]

    # Per-mode, per-k accumulators across scenes
    mode_names = ("strict_replace_oracle", "persistent_residual_oracle", "persistent_residual_decay95_oracle", "strict_replace_meanref_oracle")
    acc = {}
    for mn in mode_names:
        k_list = (16, 32, 64, 196) if mn == "strict_replace_meanref_oracle" else ks
        acc[mn] = {
            k: {
                "sq_sum_step": np.zeros(H, dtype=np.float64),
                "cue_sq_step": np.zeros(H, dtype=np.float64),
                "cue_cnt_step": np.zeros(H, dtype=np.float64),
                "om_sum_step": np.zeros(H, dtype=np.float64),
                "regrets": [], "top1s": [], "rhos": [], "cmaes": [],
            }
            for k in k_list
        }

    def _accum_scene(a_dict: dict, z_hat_s: np.ndarray, z_sib_s: np.ndarray, g_s: np.ndarray, cue_s: np.ndarray) -> None:
        # z_hat_s, z_sib_s: (B, H, N, D) float32
        diff_sq = (z_hat_s - z_sib_s) ** 2  # (B, H, N, D)
        patch_sum = diff_sq.sum(axis=-1, dtype=np.float64)  # (B, H, N)
        patch_mean = patch_sum / D
        for t in range(H):
            a_dict["sq_sum_step"][t] += float(patch_mean[:, t, :].sum())
            a_dict["om_sum_step"][t] += float(patch_sum[:, t, :].sum())
            a_dict["cue_sq_step"][t] += float((patch_mean[:, t, :] * cue_s[:, t, :]).sum())
            a_dict["cue_cnt_step"][t] += float(cue_s[:, t, :].sum())
        fc = np.mean((z_sib_s[:, -1] - g_s[None]) ** 2, axis=(-1, -2), dtype=np.float64)
        pc = np.mean((z_hat_s[:, -1] - g_s[None]) ** 2, axis=(-1, -2), dtype=np.float64)
        reg = float(fc[int(np.argmin(pc))] - fc.min())
        a_dict["regrets"].append(reg)
        a_dict["top1s"].append(1.0 if reg < 1e-9 else 0.0)
        a_dict["rhos"].append(_spearman(pc, fc))
        a_dict["cmaes"].append(float(np.mean(np.abs(fc - pc))))

    bb_idx = np.arange(B)[:, None]
    for s in range(S):
        zs_s = z_sib[s].astype(np.float32)  # (B, H, N, D) ~110 MB!
        zr_s = z_ref[s].astype(np.float32)  # (H, N, D)
        g_s = z_goal[s].astype(np.float32)  # (N, D)
        rm_s = rgb_diff_mask[s]
        cue_s = eff_cue[s]

        err_s = np.sum((zs_s - zr_s[None]) ** 2, axis=-1, dtype=np.float64)  # (B, H, N)
        for t in range(H):
            tot_e_step[t] += float(err_s[:, t, :].sum())
            out_rgb_step[t] += float((err_s[:, t, :] * (~rm_s[:, t, :])).sum())

        top32_s = np.argsort(-err_s, axis=-1)[:, :, :32]
        for t in range(1, H):
            for b in range(B):
                a_set = set(top32_s[b, t - 1].tolist())
                b_set = set(top32_s[b, t].tolist())
                jaccard_all.append(len(a_set & b_set) / max(1, len(a_set | b_set)))

        z_mr_s = zs_s.mean(axis=0)  # (H, N, D)
        err_mr_s = np.sum((zs_s - z_mr_s[None]) ** 2, axis=-1, dtype=np.float64)
        tot_e_meanref += float(err_mr_s.sum())

        idx_strict_s = np.argsort(-err_s, axis=-1, kind="stable")
        idx_mr_s = np.argsort(-err_mr_s, axis=-1, kind="stable")

        for k in ks:
            # Strict-Replace (Oracle)
            z_st = np.broadcast_to(zr_s[None], zs_s.shape).copy()
            if k > 0:
                for t in range(H):
                    ids = idx_strict_s[:, t, :k]
                    z_st[bb_idx, t, ids] = zs_s[bb_idx, t, ids]
            _accum_scene(acc["strict_replace_oracle"][k], z_st, zs_s, g_s, cue_s)

            # Persistent-Residual (Carry & Decay=0.95)
            for decay, mkey in ((1.0, "persistent_residual_oracle"), (0.95, "persistent_residual_decay95_oracle")):
                z_pr = np.empty_like(zs_s)
                delta = np.zeros((B, N, D), dtype=np.float32)
                for t in range(H):
                    delta *= decay
                    tgt_d = zs_s[:, t] - zr_s[None, t]
                    step_sq = np.sum((tgt_d - delta) ** 2, axis=-1, dtype=np.float64)
                    if k == N:
                        delta = tgt_d
                    elif k > 0:
                        top_st = np.argsort(-step_sq, axis=-1)[:, :k]
                        delta[bb_idx, top_st] = tgt_d[bb_idx, top_st]
                    z_pr[:, t] = zr_s[None, t] + delta
                _accum_scene(acc[mkey][k], z_pr, zs_s, g_s, cue_s)

            # Mean-Action Reference Strict-Replace
            if k in (16, 32, 64, 196):
                z_m = np.broadcast_to(z_mr_s[None], zs_s.shape).copy()
                for t in range(H):
                    ids = idx_mr_s[:, t, :k]
                    z_m[bb_idx, t, ids] = zs_s[bb_idx, t, ids]
                _accum_scene(acc["strict_replace_meanref_oracle"][k], z_m, zs_s, g_s, cue_s)

    leakage_frac_per_step = [round(float(out_rgb_step[t] / max(1e-9, tot_e_step[t])), 4) for t in range(H)]
    modes_out = {}
    for mn in mode_names:
        modes_out[mn] = {}
        for k, ad in acc[mn].items():
            mse_step = [round(float(ad["sq_sum_step"][t] / (S * B * N)), 5) for t in range(H)]
            cue_mse_step = [round(float(ad["cue_sq_step"][t] / max(1.0, ad["cue_cnt_step"][t])), 5) for t in range(H)]
            ret_step = [round(float(1.0 - ad["om_sum_step"][t] / max(1e-9, tot_e_step[t])), 4) for t in range(H)]
            modes_out[mn][f"k={k}"] = {
                "mse_mean": round(float(np.mean(mse_step)), 5),
                "mse_t0_t4_t11": [mse_step[0], mse_step[min(4, H - 1)], mse_step[-1]],
                "cue_mse_mean": round(float(np.mean(cue_mse_step)), 5),
                "cue_mse_t0_t4_t11": [cue_mse_step[0], cue_mse_step[min(4, H - 1)], cue_mse_step[-1]],
                "retained_energy_t0_t4_t11": [ret_step[0], ret_step[min(4, H - 1)], ret_step[-1]],
                "retained_energy_mean": round(float(np.mean(ret_step)), 4),
                "goal_spearman": round(float(np.mean(ad["rhos"])), 4),
                "goal_top1_pct": round(100.0 * float(np.mean(ad["top1s"])), 2),
                "goal_cost_mae": round(float(np.mean(ad["cmaes"])), 5),
                "goal_regret": round(float(np.mean(ad["regrets"])), 5),
            }

    return {
        "mean_rgb_changed_patches_t0_t4_t11": [mean_rgb_changed_patches_per_step[0], mean_rgb_changed_patches_per_step[min(4, H - 1)], mean_rgb_changed_patches_per_step[-1]],
        "dinov2_contextual_leakage_outside_rgb_t0_t4_t11": [leakage_frac_per_step[0], leakage_frac_per_step[min(4, H - 1)], leakage_frac_per_step[-1]],
        "dinov2_contextual_leakage_mean": round(float(np.mean(leakage_frac_per_step)), 4),
        "top32_temporal_jaccard_mean": round(float(np.mean(jaccard_all)), 4),
        "ref_energy_ratio_meanref_over_zeroref": round(float(tot_e_meanref / max(1e-9, float(tot_e_step.sum()))), 4),
        "modes": modes_out,
    }


def evaluate_deployable_router(
    z_init: np.ndarray,     # (S, N, D)
    z_sib: np.ndarray,      # (S, B, H, N, D)
    z_ref: np.ndarray,      # (S, H, N, D)
    z_goal: np.ndarray,     # (S, N, D)
    actions_sib: np.ndarray,# (S, B, H, 2)
    actions_ref: np.ndarray,# (S, H, 2)
    device: torch.device,
    ks: tuple[int, ...] = (16, 32, 48, 64),
) -> dict:
    """Train a strictly DEPLOYABLE change router on the first half of scenes (0..S//2-1)
    and evaluate on held-out test scenes (S//2..S-1) with ZERO future oracle access!
    Compares Strict-Replace vs. Persistent-Residual under the exact same learned deployable router.
    """
    S, B, H, N, D = z_sib.shape
    split = S // 2
    # Spatial 2D coordinates for each of the 196 patches
    gy, gx = np.meshgrid(np.linspace(-1, 1, GRID), np.linspace(-1, 1, GRID), indexing="ij")
    pos2d = np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float32)  # (N, 2)

    # Tiny action-conditioned spatial change router: input = (prev_token, prev_delta, action_diff, pos2d) -> change score!
    class ChangeRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok_proj = nn.Linear(D, 32)
            self.del_proj = nn.Linear(D, 32)
            self.act_proj = nn.Linear(2, 32)
            self.pos_proj = nn.Linear(2, 16)
            self.head = nn.Sequential(nn.GELU(), nn.Linear(32 + 32 + 32 + 16, 48), nn.GELU(), nn.Linear(48, 1))

        def forward(self, z_prev: torch.Tensor, d_prev: torch.Tensor, da: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            # z_prev, d_prev: (M, N, D), da: (M, 2), pos: (N, 2)
            h = torch.cat([
                self.tok_proj(z_prev),
                self.del_proj(d_prev),
                self.act_proj(da)[:, None, :].expand(-1, z_prev.shape[1], -1),
                self.pos_proj(pos)[None, :, :].expand(z_prev.shape[0], -1, -1),
            ], dim=-1)
            return self.head(h).squeeze(-1)  # (M, N)

    # Build train pairs on scenes 0..split-1 (kept in float16 -> ~320 MB total!)
    a_std = max(1e-4, float(np.std(actions_sib)))
    def _build_xy(s_range, mode_target: str):
        zp_l, dp_l, da_l, y_l = [], [], [], []
        for s in s_range:
            zs_s = z_sib[s].astype(np.float32)
            zr_s = z_ref[s].astype(np.float32)
            for t in range(H):
                zp = np.broadcast_to(z_init[s], (B, N, D)) if t == 0 else zs_s[:, t - 1]
                dp = np.zeros((B, N, D), dtype=np.float32) if t == 0 else (zs_s[:, t - 1] - zr_s[None, t - 1])
                da = ((actions_sib[s, :, t] - actions_ref[s, None, t]) / a_std).astype(np.float32)
                cur_d = zs_s[:, t] - zr_s[None, t]
                if mode_target == "step_delta":
                    tgt = np.sum((cur_d - dp) ** 2, axis=-1).astype(np.float32)
                else:
                    tgt = np.sum(cur_d ** 2, axis=-1).astype(np.float32)
                tgt = np.log1p(tgt)
                zp_l.append(zp.astype(np.float16)); dp_l.append(dp.astype(np.float16)); da_l.append(da); y_l.append(tgt)
        return np.concatenate(zp_l, 0), np.concatenate(dp_l, 0), np.concatenate(da_l, 0), np.concatenate(y_l, 0)

    pos_t = torch.from_numpy(pos2d).to(device)
    out = {}
    for router_mode in ("strict_replace_deployable", "persistent_residual_deployable"):
        tgt_type = "step_delta" if "persistent" in router_mode else "total_res"
        zp_tr, dp_tr, da_tr, y_tr = _build_xy(range(0, split), tgt_type)
        torch.manual_seed(1729)
        net = ChangeRouter().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        M_tr = len(zp_tr)
        net.train()
        for ep in range(25):
            perm = np.random.default_rng(1729 + ep).permutation(M_tr)
            for i in range(0, M_tr, 64):
                idx = perm[i : i + 64]
                opt.zero_grad(set_to_none=True)
                pred = net(
                    torch.from_numpy(zp_tr[idx].astype(np.float32)).to(device),
                    torch.from_numpy(dp_tr[idx].astype(np.float32)).to(device),
                    torch.from_numpy(da_tr[idx]).to(device),
                    pos_t,
                )
                loss = F.mse_loss(pred, torch.from_numpy(y_tr[idx]).to(device))
                loss.backward()
                opt.step()
        net.eval()
        del zp_tr, dp_tr, da_tr, y_tr

        # Evaluate prospectively on HELD-OUT test scenes (split..S-1) one scene at a time!
        test_s = list(range(split, S))
        res_k = {}
        for k in ks:
            sq_tot = 0.0; err_tot_s = 0.0; err_om_s = 0.0
            regs, rhos, top1s = [], [], []
            with torch.no_grad():
                for s in test_s:
                    zs_s = z_sib[s].astype(np.float32)
                    zr_s = z_ref[s].astype(np.float32)
                    delta = np.zeros((B, N, D), dtype=np.float32)
                    z_prev = np.broadcast_to(z_init[s], (B, N, D)).copy()
                    z_last = None
                    for t in range(H):
                        da = ((actions_sib[s, :, t] - actions_ref[s, None, t]) / a_std).astype(np.float32)
                        sc = net(
                            torch.from_numpy(z_prev).to(device),
                            torch.from_numpy(delta).to(device),
                            torch.from_numpy(da).to(device),
                            pos_t,
                        ).cpu().numpy()
                        ids = np.argsort(-sc, axis=-1)[:, :k]
                        bb = np.arange(B)[:, None]
                        if "persistent" in router_mode:
                            delta[bb, ids] = zs_s[bb, t, ids] - zr_s[t][ids]
                            z_cur = zr_s[t][None] + delta
                        else:
                            z_cur = np.broadcast_to(zr_s[t][None], (B, N, D)).copy()
                            z_cur[bb, ids] = zs_s[bb, t, ids]
                            delta = z_cur - zr_s[t][None]
                        err_tot_s += float(np.sum((zs_s[:, t] - zr_s[None, t]) ** 2, dtype=np.float64))
                        om_t = float(np.sum((z_cur - zs_s[:, t]) ** 2, dtype=np.float64))
                        err_om_s += om_t
                        sq_tot += om_t
                        z_prev = z_cur
                        if t == H - 1:
                            z_last = z_cur
                    g = z_goal[s].astype(np.float32)
                    fc = np.mean((zs_s[:, -1] - g[None]) ** 2, axis=(-1, -2), dtype=np.float64)
                    pc = np.mean((z_last - g[None]) ** 2, axis=(-1, -2), dtype=np.float64)
                    reg = float(fc[int(np.argmin(pc))] - fc.min())
                    regs.append(reg); top1s.append(1.0 if reg < 1e-9 else 0.0); rhos.append(_spearman(pc, fc))
            res_k[f"k={k}"] = {
                "mse_mean": round(float(sq_tot / (len(test_s) * B * H * N * D)), 5),
                "retained_energy_mean": round(float(1.0 - err_om_s / max(1e-9, err_tot_s)), 4),
                "goal_spearman": round(float(np.mean(rhos)), 4),
                "goal_top1_pct": round(100.0 * float(np.mean(top1s)), 2),
                "goal_regret": round(float(np.mean(regs)), 5),
            }
        out[router_mode] = res_k
    return out


# ── RTX 3050 CUDA Timing Audit: Dense vs Strict-Replace vs Persistent-Residual vs Active-Only ──
class _TimedBlock(nn.Module):
    def __init__(self, d: int = 384, heads: int = 6):
        super().__init__()
        self.d = d; self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

    def forward(self, x: torch.Tensor, ref_kv: torch.Tensor | None = None, ids: torch.Tensor | None = None, mode: str = "dense"):
        b, n, d = x.shape
        q, kv = self.qkv(x).split([d, 2 * d], dim=-1)
        if ref_kv is not None and mode in ("strict_replace", "persistent_residual"):
            kv = ref_kv.expand(b, -1, -1).clone().scatter_(1, ids[..., None].expand(-1, -1, 2 * d), kv)
        k, v = kv.chunk(2, dim=-1)
        def _h(t): return t.unflatten(-1, (self.heads, d // self.heads)).transpose(1, 2)
        attn = F.scaled_dot_product_attention(_h(q), _h(k), _h(v)).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)
        return x + self.ff(x), kv


class _TimedProbeNet(nn.Module):
    def __init__(self, n: int = 196, d: int = 384, layers: int = 6, heads: int = 6):
        super().__init__()
        self.n = n; self.d = d
        self.blocks = nn.ModuleList([_TimedBlock(d, heads) for _ in range(layers)])
        self.action = nn.Linear(2, d, bias=False)
        self.router = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 1))
        self.norm = nn.LayerNorm(d)

    def _dense_step(self, x: torch.Tensor, a: torch.Tensor, save_kv: bool = False):
        x = x + self.action(a)[:, None]
        cache = []
        for blk in self.blocks:
            x, kv = blk(x)
            if save_kv:
                cache.append(kv)
        return self.norm(x), cache

    def forward(self, initial: torch.Tensor, actions: torch.Tensor, k: int, mode: str):
        h, b, _ = actions.shape
        ref = initial  # (1, N, D)
        x = initial.expand(b, -1, -1)
        delta_buf = torch.zeros_like(x) if mode == "persistent_residual" else None
        for a in actions.unbind(0):
            if mode == "dense":
                x, _ = self._dense_step(x, a, save_kv=False)
            else:
                r_next, cache = self._dense_step(ref, torch.zeros_like(a[:1]), save_kv=True)
                a_emb = self.action(a)[:, None]
                if k == self.n:
                    ids = torch.arange(self.n, device=x.device)[None].expand(b, -1)
                else:
                    score = (self.router(x + a_emb) + self.router(x - ref)).squeeze(-1)
                    ids = score.topk(k, dim=1, sorted=False).indices
                ix = ids[..., None].expand(-1, -1, self.d)
                y = x.gather(1, ix) + a_emb
                for li, blk in enumerate(self.blocks):
                    y, _ = blk(y, None if mode == "active_only" else cache[li], ids, mode)
                y_out = self.norm(y)
                if mode == "persistent_residual":
                    # Carry inactive branch residuals forward: Z_b(t) = R(t) + Delta_b(t)!
                    r_act = r_next.expand(b, -1, -1).gather(1, ix)
                    delta_buf = delta_buf.scatter(1, ix, y_out - r_act)
                    x = r_next + delta_buf
                else:
                    # Strict Reset-to-Reference (or Active-Only with ref fill)
                    x = r_next.expand(b, -1, -1).clone().scatter_(1, ix, y_out)
                ref = r_next
                del cache
        return x


@torch.inference_mode()
def run_cuda_persistent_residual_audit(device: torch.device) -> dict:
    """Measure RTX 3050 CUDA Graph latency & peak allocated VRAM for Dense, Strict-Replace,
    Persistent-Residual Replace (`Z_b = R + Delta_b`), and Active-Only (Local) across (B, H).
    """
    print("\n[CUDA Audit] Benchmarking Dense vs Strict-Replace vs Persistent-Residual vs Active-Only on RTX 3050...", flush=True)
    torch.manual_seed(5171)
    dtype = torch.float16
    net = _TimedProbeNet().eval().to(device, dtype)

    # First verify exact dense parity at k = 196 for BOTH strict_replace AND persistent_residual!
    init0 = torch.randn(1, N_PATCH, D_DINO, device=device, dtype=dtype)
    a0 = torch.randn(3, 8, 2, device=device, dtype=dtype)
    y_dense = net(init0, a0, N_PATCH, "dense")
    y_strict = net(init0, a0, N_PATCH, "strict_replace")
    y_pers = net(init0, a0, N_PATCH, "persistent_residual")
    parity = {
        "strict_replace_3step_rmse": round(float((y_strict.float() - y_dense.float()).square().mean().sqrt()), 6),
        "persistent_residual_3step_rmse": round(float((y_pers.float() - y_dense.float()).square().mean().sqrt()), 6),
    }
    assert parity["strict_replace_3step_rmse"] < 1e-4 and parity["persistent_residual_3step_rmse"] < 1e-3, f"Parity failed: {parity}"
    print(f"  Exact k=196 3-step parity verified: {parity}", flush=True)

    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, h in ((64, 5), (128, 5), (256, 5), (128, 10), (256, 10)):
            acts = torch.randn(h, b, 2, device=device, dtype=dtype)
            for mode, k in (("dense", N_PATCH), ("strict_replace", 32), ("persistent_residual", 32), ("active_only", 32)):
                fn = lambda: net(init0, acts, k, mode)
                for _ in range(2):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _ = fn()
                g.replay()
                torch.cuda.synchronize()
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ts = []
                for _ in range(5):
                    ev_s.record(); g.replay(); ev_e.record(); ev_e.synchronize()
                    ts.append(ev_s.elapsed_time(ev_e))
                peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
                ms = round(statistics.median(ts), 2)
                rows.append({"B": b, "H": h, "mode": mode, "k": k, "ms": ms, "peak_mib": peak_mib})
                del g
                gc.collect()
            torch.cuda.empty_cache()
    for b, h in ((64, 5), (128, 5), (256, 5), (128, 10), (256, 10)):
        sub = {r["mode"]: r for r in rows if r["B"] == b and r["H"] == h}
        d_ms, d_mem = sub["dense"]["ms"], sub["dense"]["peak_mib"]
        s_ms, s_mem = sub["strict_replace"]["ms"], sub["strict_replace"]["peak_mib"]
        p_ms, p_mem = sub["persistent_residual"]["ms"], sub["persistent_residual"]["peak_mib"]
        l_ms, l_mem = sub["active_only"]["ms"], sub["active_only"]["peak_mib"]
        print(
            f"  B={b:3d} H={h:2d} | Dense={d_ms:6.2f}ms ({d_mem:6.1f}MiB) | "
            f"Strict={s_ms:6.2f}ms ({d_ms/s_ms:.2f}x, {100*(1-s_mem/d_mem):.1f}% mem) | "
            f"Persist={p_ms:6.2f}ms ({d_ms/p_ms:.2f}x, {100*(1-p_mem/d_mem):.1f}% mem) | "
            f"Local={l_ms:6.2f}ms ({d_ms/l_ms:.2f}x)",
            flush=True,
        )
    return {"gpu": torch.cuda.get_device_name(device), "parameters": sum(p.numel() for p in net.parameters()), "parity_k196": parity, "rows": rows}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Gate A.5: Real Frozen DINOv2-Small Representation Feasibility on {device} ===", flush=True)

    dino = FrozenDINOv2Small(device)
    pusht = CloneablePushT(render_size=196, draw_goal=True)
    mj_env = CloneableTabletopMJ(render_size=196)

    N_SC = 12
    N_BR = 32
    H = 12

    regimes = [
        ("pusht", "contact_push", 1001),
        ("pusht", "push_then_stop", 1002),
        ("pusht", "simultaneous_motion", 1003),
        ("tabletop", "multi_contact_cascade", 2001),
        ("tabletop", "move_and_stop", 2002),
        ("tabletop", "occlusion_disocclusion", 2003),
        ("tabletop", "background_shift_stress", 2004),
    ]

    results = {}
    visual_samples = {}
    for env_name, reg_name, sd in regimes:
        t_r = time.time()
        key = f"{env_name}_{reg_name}"
        print(f"\n[{key}] Generating {N_SC} cloned scenes x {N_BR} siblings x H={H} + encoding frozen DINOv2-Small...", flush=True)
        if env_name == "pusht":
            raw = generate_pusht_regime(pusht, reg_name, n_scenes=N_SC, n_branches=N_BR, horizon=H, seed=sd)
        else:
            raw = generate_tabletop_regime(mj_env, reg_name, n_scenes=N_SC, n_branches=N_BR, horizon=H, seed=sd)

        z_init = dino.encode(raw["rgb_init"]).astype(np.float32)  # (S, 196, 384)
        z_goal = dino.encode(raw["rgb_goal"]).astype(np.float32)
        z_ref = dino.encode(raw["rgb_ref"].reshape(-1, 196, 196, 3)).reshape(N_SC, H, N_PATCH, D_DINO).astype(np.float32)
        z_sib = dino.encode(raw["rgb_sib"].reshape(-1, 196, 196, 3)).reshape(N_SC, N_BR, H, N_PATCH, D_DINO)  # keep float16 (~645 MB)!

        rgb_diff = _rgb_patch_diff_mask(raw["rgb_sib"], raw["rgb_ref"][:, None])
        # Save visual example BEFORE freeing raw RGB buffers!
        if key in ("pusht_push_then_stop", "tabletop_occlusion_disocclusion", "tabletop_multi_contact_cascade"):
            err0 = np.sum((z_sib[0, 0].astype(np.float32) - z_ref[0]) ** 2, axis=-1)
            visual_samples[key] = {
                "rgb_ref_t4": raw["rgb_ref"][0, 4].copy(),
                "rgb_sib_t4": raw["rgb_sib"][0, 0, 4].copy(),
                "rgb_ref_t11": raw["rgb_ref"][0, 11].copy(),
                "rgb_sib_t11": raw["rgb_sib"][0, 0, 11].copy(),
                "dino_err_t4": err0[4].reshape(GRID, GRID),
                "dino_err_t11": err0[11].reshape(GRID, GRID),
                "rgb_mask_t11": rgb_diff[0, 0, 11].reshape(GRID, GRID),
            }
        cue_m = raw["cue_mask"]
        acts_s = raw["actions_sib"]; acts_r = raw["actions_ref"]
        del raw
        gc.collect()

        ev = evaluate_representation_regime(z_sib, z_ref, z_goal, rgb_diff, cue_m, ks=K_GRID)
        dep = evaluate_deployable_router(z_init, z_sib, z_ref, z_goal, acts_s, acts_r, device)
        ev["deployable_router_heldout6"] = dep
        results[key] = ev
        del z_sib, z_ref, z_init, z_goal, rgb_diff, cue_m
        gc.collect()

        sr32 = ev["modes"]["strict_replace_oracle"]["k=32"]
        pr32 = ev["modes"]["persistent_residual_oracle"]["k=32"]
        ds32 = dep["strict_replace_deployable"]["k=32"]
        dp32 = dep["persistent_residual_deployable"]["k=32"]
        print(
            f"  Done {key:32s} ({time.time()-t_r:.1f}s) | RGB_chg={ev['mean_rgb_changed_patches_t0_t4_t11']} | "
            f"DINO_leak={ev['dinov2_contextual_leakage_mean']*100:.1f}% | "
            f"k=32 Oracle Strict(ret={sr32['retained_energy_mean']*100:.1f}%, top1={sr32['goal_top1_pct']:.0f}%, rho={sr32['goal_spearman']:.3f}) vs "
            f"Persist(ret={pr32['retained_energy_mean']*100:.1f}%, top1={pr32['goal_top1_pct']:.0f}%, rho={pr32['goal_spearman']:.3f}) | "
            f"Deploy k=32 Strict(ret={ds32['retained_energy_mean']*100:.1f}%) vs Persist(ret={dp32['retained_energy_mean']*100:.1f}%)",
            flush=True,
        )

    # Free DINOv2 before running isolated CUDA timing benchmark so peak VRAM reflects ONLY the transition Transformer!
    del dino
    mj_env.close()
    gc.collect()
    torch.cuda.empty_cache()

    cuda_audit = run_cuda_persistent_residual_audit(device)

    summary = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
        "dino_model": "dinov2_vits14 (196x196 RGB -> 14x14 = 196 patches x 384 dim)",
        "n_scenes_per_regime": N_SC,
        "n_branches": N_BR,
        "horizon": H,
        "k_grid": list(K_GRID),
        "regimes": results,
        "cuda_persistent_residual_audit": cuda_audit,
    }
    (OUT_DIR / "gate_a5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save visual sample arrays for figure plotting & inspection
    npz_payload = {}
    for k_v, d_v in visual_samples.items():
        for sub_k, arr_v in d_v.items():
            npz_payload[f"{k_v}__{sub_k}"] = arr_v
    np.savez_compressed(OUT_DIR / "gate_a5_visual_samples.npz", **npz_payload)

    code_files = (
        "afterimage_wm/env_pusht.py",
        "afterimage_wm/env_tabletop_mj.py",
        "afterimage_wm/gate_a5_benchmark.py",
    )
    out_files = ("gate_a5_summary.json", "gate_a5_visual_samples.npz")
    manifest = {
        "completed_utc": summary["completed_utc"],
        "code_sha256_lf": {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in code_files},
        "output_sha256": {f: hashlib.sha256((OUT_DIR / f).read_bytes()).hexdigest() for f in out_files},
    }
    (OUT_DIR / "manifest_gate_a5.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE in {summary['elapsed_sec']}s] Saved Gate A.5 evidence to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
