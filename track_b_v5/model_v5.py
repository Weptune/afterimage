"""Track B v5 Trainable ~5.47M EvidenceRevisionWorldModel & Strict Forecast Contract.

Repairs all pre-training findings from track-b-v4-review/REVIEW.md while leaving v1-v4 immutable:
  1. Explicit within-trajectory normalized sample time [0..1] in history channel 16 (zero added
     parameters; retains exact order invariance across independent clips via set pooling).
  2. Strict zero-correction forecast contract: when delta == 0, preserves EVERY nominal trajectory,
     contact list, obstacle_hit, forbidden_hit, clearance, score, and ranking order bit-for-bit.
  3. Conservative shifted-trajectory hazard contract:
     - Tabletop uses exact Euclidean distPointToBoxXZ - actorR matching track_b/rapier_worker.mjs.
     - Arm NEVER lets a 25 Hz tip check overwrite native whole-arm obstacle_hit to False; marks
       shifted courses as 'uncertain_post_correction' and preserves native collision risk honestly.
  4. Explicit invalid_prob fallback policy that charges every resulting check transparently.
  5. Explicit training targets & losses for delta_p, sigma_m (Gaussian NLL), and invalid_prob (BCE).
  6. Training remains PAUSED (is_trained == False, optimizer_steps == 0) until owner approval.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from track_b_v4.model_v4 import (
    CAND_TOKEN_DIM,
    FORBIDDEN_INPUT_KEYS,
    HIST_STEP_DIM,
    HORIZON,
    PUBLIC_GEOM_DIM,
    CachedNominalTrunk,
    CheapDenseLateBaseline,
    DenseRevisionHead,
    SharedHistoryEncoder,
    assert_public_only_dict,
    extract_candidate_tokens,
    extract_public_geometry,
    resample_path,
)

# Residual bounds (checked against training-only rollouts; never tuned on dev/eval)
MAX_RESIDUAL_M = {"tabletop": 2.5, "arm": 0.45}
UNC_FLOOR_M = {"tabletop": 0.06, "arm": 0.018}
INVALID_SHIFT_THRESH_M = {"tabletop": 0.25, "arm": 0.04}


def extract_history_tokens_v5(
    nominal_world: dict[str, Any],
    observations: list[dict[str, Any]],
    obs_nominal_rows: list[dict[str, Any]],
    *,
    max_obs: int = 4,
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode observed history [max_obs, horizon, 33] + [max_obs] bool mask.

    Channel 16 carries normalized within-trajectory sample time linspace(0, 1, horizon)
    (replacing the redundant constant 1.0, since obs_mask already encodes clip validity).
    This breaks within-clip temporal permutation invariance with ZERO extra parameters while
    preserving exact order invariance across independent clips.
    """
    assert_public_only_dict(nominal_world, "extract_history_tokens_v5")
    g_pub = extract_public_geometry(nominal_world)
    hist = np.zeros((max_obs, horizon, HIST_STEP_DIM), dtype=np.float32)
    mask = np.zeros((max_obs,), dtype=np.bool_)
    norm_time = np.linspace(0.0, 1.0, horizon, dtype=np.float32)

    for m_idx, (obs, nom_row) in enumerate(zip(observations[:max_obs], obs_nominal_rows[:max_obs])):
        assert_public_only_dict(obs, f"observation[{m_idx}]")
        mask[m_idx] = True
        u = np.zeros(4, dtype=np.float32)
        act = obs["action"]
        u[: min(4, len(act))] = [float(x) for x in act[:4]]
        p_obs = resample_path(obs["actor_path"], horizon)
        p_nom = resample_path(nom_row["actor_path"], horizon)
        res = p_obs - p_nom
        dres = np.zeros_like(res)
        dres[1:] = res[1:] - res[:-1]

        hist[m_idx, :, 0:4] = u[None, :]
        hist[m_idx, :, 4:7] = p_nom
        hist[m_idx, :, 7:10] = p_obs
        hist[m_idx, :, 10:13] = res
        hist[m_idx, :, 13:16] = dres
        hist[m_idx, :, 16] = norm_time  # explicit within-trajectory normalized sample time!
        hist[m_idx, :, 17: 17 + PUBLIC_GEOM_DIM] = g_pub[None, :]
    return hist, mask


# Explicit observation control helpers (strictly separating no_fourth vs empty_history!)
def build_no_fourth_control(demos: list[dict[str, Any]], demos_nom: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Isolate value of the 4th observation: supply demos 1-3 only."""
    return list(demos[:3]), list(demos_nom[:3])


def build_empty_history_control() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate empty-history control: zero observations."""
    return [], []


def build_shuffled_clips_control(
    obs: list[dict[str, Any]], obs_nom: list[dict[str, Any]], perm: list[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Clip-order invariance check: permute independent clips together."""
    return [obs[i] for i in perm], [obs_nom[i] for i in perm]


def build_swapped_fourth_control(
    demos: list[dict[str, Any]],
    demos_nom: list[dict[str, Any]],
    other_twin_att4: dict[str, Any],
    att4_nom: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evidence-use test: replace 4th observation with matched opposite twin's 4th observation."""
    return list(demos[:3]) + [other_twin_att4], list(demos_nom[:3]) + [att4_nom]


class EvidenceRevisionWorldModelV5(nn.Module):
    """~5.47M Evidence-Conditioned Revision World Model (v5 — temporal-aware history encoder)."""

    def __init__(self, d_model: int = 512, d_ctx: int = 256, d_hist: int = 192, n_trunk_blocks: int = 3) -> None:
        super().__init__()
        self.is_trained = False
        self.optimizer_steps_run = 0
        self.history_encoder = SharedHistoryEncoder(HIST_STEP_DIM, d_hist, d_ctx)
        self.nominal_trunk = CachedNominalTrunk(CAND_TOKEN_DIM, d_model, n_trunk_blocks)
        self.revision_head = DenseRevisionHead(d_model, d_ctx, HORIZON)

    def parameter_breakdown(self) -> dict[str, int]:
        h_p = sum(p.numel() for p in self.history_encoder.parameters())
        t_p = sum(p.numel() for p in self.nominal_trunk.parameters())
        r_p = sum(p.numel() for p in self.revision_head.parameters())
        return {
            "history_encoder": int(h_p),
            "cached_nominal_trunk": int(t_p),
            "dense_revision_head": int(r_p),
            "total": int(h_p + t_p + r_p),
        }

    def encode_nominal_cache(self, cand_tokens: torch.Tensor) -> torch.Tensor:
        return self.nominal_trunk(cand_tokens)

    def encode_evidence(self, hist_tokens: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        return self.history_encoder(hist_tokens, obs_mask)

    def revise_from_cache(
        self,
        h_cache: torch.Tensor,
        e_ctx: torch.Tensor,
        nominal_paths: torch.Tensor,
        *,
        domain: str,
    ) -> dict[str, torch.Tensor]:
        out = self.revision_head(
            h_cache, e_ctx,
            max_residual_m=MAX_RESIDUAL_M[domain],
            unc_floor_m=UNC_FLOOR_M[domain],
        )
        out["revised_paths"] = nominal_paths + out["delta_p"]
        return out

    def forward_full_recompute(
        self,
        cand_tokens: torch.Tensor,
        hist_tokens: torch.Tensor,
        obs_mask: torch.Tensor,
        nominal_paths: torch.Tensor,
        *,
        domain: str,
    ) -> dict[str, torch.Tensor]:
        h = self.encode_nominal_cache(cand_tokens)
        e = self.encode_evidence(hist_tokens, obs_mask)
        return self.revise_from_cache(h, e, nominal_paths, domain=domain)


class CheapDenseLateBaselineV5(CheapDenseLateBaseline):
    """~0.36M dense late-conditioned comparator with explicit training-step tracking."""

    def __init__(self, d_model: int = 192, d_ctx: int = 96) -> None:
        super().__init__(d_model=d_model, d_ctx=d_ctx)
        self.optimizer_steps_run = 0


# ---------------------------------------------------------------------------
# Strict Forecast Contract: Exact Zero-Delta Preservation & Consistent Clearances
# ---------------------------------------------------------------------------

def _dist_point_to_box_xz_vec(pts_xz: np.ndarray, cx: float, cz: float, hx: float, hz: float) -> np.ndarray:
    """Vectorized exact match to distPointToBoxXZ in track_b/rapier_worker.mjs."""
    dx = np.maximum(0.0, np.abs(pts_xz[..., 0] - cx) - hx)
    dz = np.maximum(0.0, np.abs(pts_xz[..., 1] - cz) - hz)
    return np.hypot(dx, dz)


def apply_revision_and_eval_v5(
    domain: str,
    nominal_world: dict[str, Any],
    base_rows: list[dict[str, Any]],
    delta_24: np.ndarray,
    sigma_m: np.ndarray,
    invalid_prob: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[float], list[float], float]:
    """Apply [N, 24, 3] predicted deltas to nominal rows with exact zero-correction parity
    and honest, conservative contact/hazard handling on shifted paths.

    Invariants:
      - When an action has zero delta (max_abs == 0.0), ALL nominal fields (actor_path, end_pos,
        contacts, contact_order, obstacle_hit, forbidden_hit, min_*_clearance_m) are preserved
        IDENTICALLY — zero collisions can ever be erased or invented!
      - When an action is shifted (max_abs > 0.0):
        * Tabletop computes clearances using exact Euclidean distPointToBoxXZ - actorR matching
          rapier_worker.mjs, marks contacts 'uncertain_post_correction' when shift > 0.05 m.
        * Arm NEVER clears a native whole-arm obstacle_hit using a 25 Hz tip distance check!
          It computes estimated_tip_obstacle_clearance_m separately, preserves native obstacle_hit
          conservatively (orig_hit OR estimated_tip_hit), and flags 'uncertain_post_correction'
          when shift > 0.015 m.
    """
    assert_public_only_dict(nominal_world, "apply_revision_and_eval_v5")
    n_rows = len(base_rows)
    uncs = [float(s) for s in np.asarray(sigma_m, dtype=np.float64).reshape(-1)]
    inv_probs = (
        [float(p) for p in np.asarray(invalid_prob, dtype=np.float64).reshape(-1)]
        if invalid_prob is not None
        else [0.0] * n_rows
    )
    delta_arr = np.asarray(delta_24, dtype=np.float64)
    max_global_diff = float(np.max(np.abs(delta_arr))) if delta_arr.size > 0 else 0.0
    src_t = np.linspace(0.0, 1.0, HORIZON, dtype=np.float64)

    # Pre-extract public tabletop geometry (exact rapier_worker.mjs actorR = max(sx, sz) * 0.5)
    if domain == "tabletop":
        actor_size = nominal_world["items"][0].get("size", [0.36, 0.30, 0.36])
        actor_r = max(float(actor_size[0]), float(actor_size[2])) * 0.5
        fz_tt = nominal_world.get("forbidden_zone")
        obs_tt = [
            it for it in nominal_world.get("items", [])[1:]
            if not it.get("dynamic", False) and "floor" not in str(it.get("name", "")).lower()
        ]
    else:
        fz_arm = nominal_world.get("forbidden_zone")
        obs_arm = nominal_world.get("obstacle")

    out_rows: list[dict[str, Any]] = []
    for i, br in enumerate(base_rows):
        d_i = delta_arr[i]
        row_max_delta = float(np.max(np.abs(d_i))) if d_i.size > 0 else 0.0

        if row_max_delta == 0.0:
            # EXACT ZERO-CORRECTION CONTRACT: preserve every native trajectory & collision field!
            row = copy.deepcopy(br)
            row["contact_prediction_status"] = br.get("contact_prediction_status", "nominal_unchanged")
            row["contacts_uncertain"] = False
            row["hazard_estimate_epistemic"] = "native_nominal_unmodified"
            row["max_correction_shift_m"] = 0.0
            row["predicted_invalidation_prob"] = round(inv_probs[i], 4)
            out_rows.append(row)
            continue

        orig_p = np.asarray(br["actor_path"], dtype=np.float64)
        L = len(orig_p)
        dst_t = np.linspace(0.0, 1.0, L, dtype=np.float64) if L > 1 else np.array([0.0])
        d_interp = np.empty((L, 3), dtype=np.float64)
        for j in range(3):
            d_interp[:, j] = np.interp(dst_t, src_t, d_i[:, j])
        new_p = orig_p + d_interp
        max_shift = float(np.max(np.linalg.norm(d_interp, axis=1))) if L > 0 else 0.0

        row = copy.deepcopy(br)
        row["actor_path"] = np.round(new_p, 4).tolist()
        row["end_pos"] = row["actor_path"][-1]
        row["max_correction_shift_m"] = round(max_shift, 6)
        row["predicted_invalidation_prob"] = round(inv_probs[i], 4)
        row["hazard_estimate_epistemic"] = "estimated_from_revised_path_not_verified"

        if domain == "tabletop":
            pts_xz = new_p[:, [0, 2]]
            if fz_tt is not None and L > 0:
                df = _dist_point_to_box_xz_vec(
                    pts_xz, float(fz_tt["cx"]), float(fz_tt["cz"]), float(fz_tt["hx"]), float(fz_tt["hz"])
                ) - actor_r
                min_fc = float(np.min(df))
                row["min_forbidden_clearance_m"] = round(min_fc, 4)
                row["forbidden_hit"] = bool(min_fc <= 0.0)
            if obs_tt and L > 0:
                min_oc = 99.0
                for ob in obs_tt:
                    d_o = _dist_point_to_box_xz_vec(
                        pts_xz, float(ob["pos"][0]), float(ob["pos"][2]),
                        float(ob["size"][0]) * 0.5, float(ob["size"][2]) * 0.5,
                    ) - actor_r
                    min_oc = min(min_oc, float(np.min(d_o)))
                row["min_obstacle_clearance_m"] = round(min_oc, 4)
            if max_shift > 0.05:
                row["contact_prediction_status"] = "uncertain_post_correction"
                row["contacts_uncertain"] = True
                row["contacts"] = []
                row["contact_order"] = ["UNCERTAIN_POST_CORRECTION"]
            else:
                row["contact_prediction_status"] = "small_shift_nominal_contacts_unverified"
                row["contacts_uncertain"] = False
        else:
            # ARM CONTRACT: NEVER let a 25 Hz tip check clear a native whole-arm obstacle_hit!
            native_obs_hit = bool(br.get("obstacle_hit", False))
            row["native_nominal_obstacle_hit"] = native_obs_hit
            est_tip_hit = False
            if obs_arm is not None and L > 0:
                ox, oy, oz, obs_r = float(obs_arm[0]), float(obs_arm[1]), float(obs_arm[2]), float(obs_arm[3])
                # 3D tip clearance (matching obstacle cylinder vertical span around oz)
                d_xy = np.hypot(new_p[:, 0] - ox, new_p[:, 1] - oy) - obs_r - 0.022
                in_z = np.abs(new_p[:, 2] - oz) <= 0.14
                d_tip = np.where(in_z, d_xy, np.hypot(np.maximum(0.0, d_xy), np.maximum(0.0, np.abs(new_p[:, 2] - oz) - 0.14)))
                min_tip_oc = float(np.min(d_tip))
                row["estimated_tip_obstacle_clearance_m"] = round(min_tip_oc, 4)
                est_tip_hit = bool(min_tip_oc <= 0.0)
                # Conservative clearance: never claim safer than native unless natively re-simulated!
                row["min_obstacle_clearance_m"] = round(min(float(br.get("min_obstacle_clearance_m", 99.0)), min_tip_oc), 4)
            # Conservative union: a 25 Hz tip estimate CANNOT erase a native whole-arm collision!
            row["obstacle_hit"] = bool(native_obs_hit or est_tip_hit)
            if fz_arm is not None and L > 0:
                fx, fy, fz, fr = float(fz_arm[0]), float(fz_arm[1]), float(fz_arm[2]), float(fz_arm[3])
                d_f = np.sqrt((new_p[:, 0] - fx) ** 2 + (new_p[:, 1] - fy) ** 2 + (new_p[:, 2] - fz) ** 2) - fr
                min_fc = float(np.min(d_f))
                row["min_forbidden_clearance_m"] = round(min_fc, 4)
                row["forbidden_hit"] = bool(min_fc <= 0.0)
            if max_shift > 0.015:
                row["contact_prediction_status"] = "uncertain_post_correction"
                row["contacts_uncertain"] = True
                row["contacts"] = []
                row["contact_order"] = ["UNCERTAIN_POST_CORRECTION"]
            else:
                row["contact_prediction_status"] = "small_shift_nominal_contacts_unverified"
                row["contacts_uncertain"] = False

        out_rows.append(row)
    return out_rows, uncs, inv_probs, max_global_diff


# ---------------------------------------------------------------------------
# Explicit Invalidation-Gated Fallback Policy (Transparently Charges Every Check!)
# ---------------------------------------------------------------------------

def rank_with_invalidation_policy(
    domain: str,
    rows: list[dict[str, Any]],
    action_ids: list[str],
    goal: dict[str, Any],
    uncertainties: list[float],
    invalid_probs: list[float],
    *,
    invalid_penalty_weight: float = 0.0,
    fallback_threshold: float = 0.65,
    max_fallback_checks: int = 0,
    fallback_sim_fn=None,
) -> dict[str, Any]:
    """Rank candidates using calibrated pass probability and optional invalidation-gated fallback.

    - When invalid_penalty_weight == 0.0 and max_fallback_checks == 0 (untrained zero-delta parity),
      preserves exact rank_with_calibration ordering!
    - When max_fallback_checks > 0 and fallback_sim_fn is provided, any top-ranked candidate with
      invalid_prob >= fallback_threshold or contacts_uncertain is re-checked with fallback_sim_fn
      (estimated physics model, NEVER ground-truth oracle!) and every fallback check is counted
      in fallback_checks_charged and fallback_ms!
    """
    import time
    from track_b_v2.rivals import rank_with_calibration

    base_rank = rank_with_calibration(domain, rows, action_ids, goal, uncertainties)
    row_by_id = dict(zip(action_ids, rows))
    inv_by_id = dict(zip(action_ids, invalid_probs))
    unc_by_id = dict(zip(action_ids, uncertainties))

    fallback_checks = 0
    fallback_ms = 0.0
    checked_ids: list[str] = []

    if max_fallback_checks > 0 and fallback_sim_fn is not None:
        t0 = time.perf_counter()
        updated_rows = list(rows)
        id_to_idx = {aid: idx for idx, aid in enumerate(action_ids)}
        for aid in base_rank["top8_ids"]:
            if fallback_checks >= max_fallback_checks:
                break
            r = row_by_id[aid]
            if inv_by_id[aid] >= fallback_threshold or bool(r.get("contacts_uncertain", False)):
                idx = id_to_idx[aid]
                updated_rows[idx] = fallback_sim_fn(aid, idx)
                fallback_checks += 1
                checked_ids.append(aid)
        fallback_ms = (time.perf_counter() - t0) * 1000.0
        if fallback_checks > 0:
            base_rank = rank_with_calibration(domain, updated_rows, action_ids, goal, uncertainties)

    # Optional risk-adjusted tie-break / penalty (disabled when weight == 0.0)
    if invalid_penalty_weight > 0.0:
        scored = []
        for item in base_rank["ranked"]:
            aid = item["action_id"]
            adj_loss = float(item["loss"]) + float(invalid_penalty_weight) * float(inv_by_id[aid])
            scored.append((not item["pred_pass"], adj_loss, aid, item))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        base_rank["ranked"] = [x[3] for x in scored]
        base_rank["top8_ids"] = [x[2] for x in scored[:8]]
        base_rank["first_choice_id"] = base_rank["top8_ids"][0]

    base_rank["fallback_checks_charged"] = fallback_checks
    base_rank["fallback_checked_ids"] = checked_ids
    base_rank["fallback_ms"] = round(fallback_ms, 3)
    return base_rank


# ---------------------------------------------------------------------------
# Training Targets, Losses, & Training-Only Residual Bound Audit
# ---------------------------------------------------------------------------

def compute_v5_training_targets(
    domain: str,
    nominal_rows: list[dict[str, Any]],
    true_rows: list[dict[str, Any]],
    horizon: int = HORIZON,
) -> dict[str, np.ndarray]:
    """Build supervised targets (delta_p, end_shift, invalid_target) from training-only rollouts."""
    n = len(nominal_rows)
    delta_target = np.zeros((n, horizon, 3), dtype=np.float32)
    invalid_target = np.zeros((n, 1), dtype=np.float32)
    max_shift_arr = np.zeros((n,), dtype=np.float32)
    shift_thresh = INVALID_SHIFT_THRESH_M[domain]

    for i, (nr, tr) in enumerate(zip(nominal_rows, true_rows)):
        p_nom = resample_path(nr["actor_path"], horizon)
        p_tru = resample_path(tr["actor_path"], horizon)
        dp = p_tru - p_nom
        delta_target[i] = dp
        max_shift = float(np.max(np.linalg.norm(dp, axis=1)))
        max_shift_arr[i] = max_shift
        hazard_flip = (
            bool(nr.get("forbidden_hit", False)) != bool(tr.get("forbidden_hit", False))
            or bool(nr.get("obstacle_hit", False)) != bool(tr.get("obstacle_hit", False))
        )
        contact_flip = nr.get("contact_order", []) != tr.get("contact_order", [])
        invalid_target[i, 0] = 1.0 if (max_shift > shift_thresh or hazard_flip or contact_flip) else 0.0

    return {
        "delta_target": delta_target,
        "invalid_target": invalid_target,
        "max_shift_m": max_shift_arr,
    }


def compute_v5_losses(
    pred: dict[str, torch.Tensor],
    delta_target: torch.Tensor,
    invalid_target: torch.Tensor,
    *,
    domain: str,
) -> dict[str, torch.Tensor]:
    """Compute bounded trajectory residual Huber loss + calibrated uncertainty NLL + invalidation BCE."""
    beta = 0.08 if domain == "tabletop" else 0.02
    delta_loss = F.smooth_l1_loss(pred["delta_p"], delta_target, beta=beta)
    # Endpoint error residual -> heteroscedastic Gaussian NLL on sigma_m
    end_err_sq = ((pred["delta_p"][:, -1, :] - delta_target[:, -1, :]) ** 2).sum(dim=-1, keepdim=True)
    sigma = pred["sigma_m"].clamp(min=UNC_FLOOR_M[domain] * 0.5)
    unc_nll = (0.5 * end_err_sq / (sigma ** 2) + torch.log(sigma)).mean()
    # Invalidation BCE (clamped for numerical stability)
    inv_p = pred["invalid_prob"].clamp(1e-5, 1.0 - 1e-5)
    inv_bce = F.binary_cross_entropy(inv_p, invalid_target)
    total = delta_loss + 0.15 * unc_nll + 0.20 * inv_bce
    return {
        "total_loss": total,
        "delta_loss": delta_loss,
        "unc_nll": unc_nll,
        "inv_bce": inv_bce,
    }


def audit_residual_bounds_training_only(delta_targets: np.ndarray, domain: str) -> dict[str, Any]:
    """Check whether MAX_RESIDUAL_M clips training-only targets (never run on dev/eval!)."""
    bound = MAX_RESIDUAL_M[domain]
    abs_max = float(np.max(np.abs(delta_targets))) if delta_targets.size > 0 else 0.0
    p99 = float(np.percentile(np.abs(delta_targets), 99.0)) if delta_targets.size > 0 else 0.0
    clipped_frac = float(np.mean(np.abs(delta_targets) > 0.95 * bound)) if delta_targets.size > 0 else 0.0
    return {
        "domain": domain,
        "max_residual_bound_m": bound,
        "train_max_abs_target_m": round(abs_max, 4),
        "train_p99_abs_target_m": round(p99, 4),
        "train_near_bound_frac": round(clipped_frac, 6),
        "safe_headroom": abs_max < 0.95 * bound,
    }
