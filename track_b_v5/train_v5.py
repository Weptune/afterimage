"""Track B v5 Executable Training Entry Point (Bounded RTX 3050 Pilot + Dry-Run Verification).

Pre-declared pilot training protocol:
  - Training seeds:   70001..70640 (strictly disjoint from val/v1-v5/reserved/confirmation!)
  - Validation seeds: 70641..70800 (strictly disjoint; in-family setups & TRAINING_ALLOWED_MECHANISMS ONLY!)
  - Both models trained under IDENTICAL budget accounting:
      * EvidenceRevisionWorldModelV5 (~5.47M params)
      * CheapDenseLateBaselineV5     (~0.36M params)
  - Optimizer: AdamW(lr=3e-4, weight_decay=1e-4), CosineAnnealingLR, grad clip 1.0, accum=4, seed=42.
  - Validation selection: lowest validation total_loss on 70641..70800 (NEVER peeks at v4 or v5!).
  - Failure handling: NaN/Inf loss aborts immediately, restores last finite checkpoint, logs failure.
  - Safety gate: refuses ANY optimizer step unless --approve-training is explicitly passed!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from track_b.manifest import RESERVED_RANGES
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch
from track_b_v2.generator import _make_arm_candidates, _make_tabletop_candidates
from track_b_v3.predictors import simulate_arm_batch_isolated_capped
from track_b_v3.run_v3 import GraderV3
from track_b_v3.v3_arm_sim import simulate_arm_v3_truth
from track_b_v3.v3_generator import build_frozen_v3_manifest
from track_b_v4.model_v4 import HORIZON, extract_candidate_tokens
from track_b_v5.freeze_v5 import (
    ARM_GEOMETRIES_V5,
    HELD_OUT_UNSEEN_MECHANISMS,
    TRAINING_ALLOWED_MECHANISMS,
)
from track_b_v5.harness_v5 import StrictComparisonSessionV5, make_selection_ticket
from track_b_v5.model_v5 import (
    CheapDenseLateBaselineV5,
    EvidenceRevisionWorldModelV5,
    apply_revision_and_eval_v5,
    audit_residual_bounds_training_only,
    compute_v5_losses,
    compute_v5_training_targets,
    extract_history_tokens_v5,
    rank_with_invalidation_policy,
)
from track_b_v5.scorer_v5 import build_versioned_run_record, verify_frozen_manifest_v5

TRAIN_SEED_RANGE = (70001, 70640)
VAL_SEED_RANGE = (70641, 70800)


def assert_training_only_seed(seed: int, split: str) -> None:
    lo, hi = TRAIN_SEED_RANGE if split == "train" else VAL_SEED_RANGE
    if not (lo <= seed <= hi):
        raise ValueError(f"Seed {seed} outside allowed {split} range [{lo}, {hi}]!")
    for rlo, rhi in RESERVED_RANGES:
        if rlo <= seed <= rhi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{rlo}, {rhi}]!")
    if seed >= 71000:
        raise ValueError(f"Seed {seed} overlaps historical/eval/confirmation ranges >=71000!")


def generate_training_fixture_world(seed: int, split: str, domain: str) -> dict[str, Any]:
    """Generate one strictly in-family training/validation world (NEVER uses unseen setups or heldout mechanisms!)."""
    assert_training_only_seed(seed, split)
    rng = np.random.default_rng(seed)
    allowed = TRAINING_ALLOWED_MECHANISMS[domain]
    # Balance ordinary (30%) vs informative in-family mechanisms (70%) cleanly
    if float(rng.uniform()) < 0.30:
        hkind = "ordinary"
    else:
        non_ord = [m for m in allowed if m != "ordinary"]
        hkind = non_ord[int(rng.integers(0, len(non_ord)))]
    assert hkind not in HELD_OUT_UNSEEN_MECHANISMS[domain]

    if domain == "tabletop":
        shape = "Box" if int(rng.integers(0, 2)) == 0 else "Cylinder"
        corridor = "open" if int(rng.integers(0, 2)) == 0 else "banked"
        floor_fric = round(float(rng.uniform(0.19, 0.24)), 3)
        mass = round(float(rng.uniform(0.85, 1.15)), 3)
        obs_x = round(float(rng.uniform(1.95, 2.25)), 3)
        obs_z = round(float(rng.uniform(-0.18, 0.18)), 3)
        items = [
            {"name": "ActorObj", "kind": shape, "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36],
             "dynamic": True, "mass": mass, "friction": floor_fric, "bounce": 0.38, "drag": 0.04},
            {"name": "CenterPillar", "kind": "Box", "pos": [obs_x, 0.35, obs_z], "size": [0.40, 0.70, 0.62],
             "dynamic": False, "friction": 0.25, "bounce": 0.55},
            {"name": "BankWall", "kind": "Box", "pos": [2.7, 0.40, -2.25], "size": [5.2, 0.80, 0.25],
             "dynamic": False, "friction": 0.22, "bounce": 0.70},
        ]
        if corridor == "banked":
            items.append({"name": "UpperWall", "kind": "Box", "pos": [2.8, 0.40, 2.65], "size": [5.2, 0.80, 0.25], "dynamic": False, "friction": 0.22, "bounce": 0.70})
        nom = {
            "revision": f"tr_{seed}", "domain": "tabletop", "gravity": 9.81, "floor_friction": floor_fric,
            "floor_bounce": 0.15, "friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "mass_scale": 1.0,
            "global_accel": [0.0, 0.0, 0.0], "seconds": 2.4, "actor_index": 0, "items": items,
            "forbidden_zone": {"cx": round(obs_x + float(rng.uniform(0.85, 1.20)), 3), "cz": round(float(rng.uniform(-1.75, -1.35)), 3), "hx": 0.34, "hz": 0.34},
        }
        tw = copy.deepcopy(nom)
        if hkind == "rough_patch":
            tw["hidden_mechanism"] = {"kind": "localized_rough_strip", "box": [1.05, 3.35, 0.45, 2.45], "extra_decel": round(float(rng.uniform(2.2, 3.8)), 2)}
        elif hkind == "crosswind_pos":
            tw["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, round(float(rng.uniform(2.0, 3.1)), 2)]}
        elif hkind == "crosswind_neg":
            tw["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, -round(float(rng.uniform(2.0, 3.1)), 2)]}
        demos = [
            [round(float(rng.uniform(3.3, 4.1)), 3), 0.0, round(float(rng.uniform(-1.65, -1.25)), 3)],
            [round(float(rng.uniform(4.1, 4.9)), 3), 0.0, round(float(rng.uniform(-2.05, -1.65)), 3)],
            [round(float(rng.uniform(2.8, 3.4)), 3), 0.0, round(float(rng.uniform(-1.35, -0.98)), 3)],
        ]
        att4 = [round(float(rng.uniform(4.80, 5.65)), 3), 0.0, round(float(rng.uniform(1.60, 2.08)), 3)]
        acts64, _ = _make_tabletop_candidates(seed, nom)
        # Stratified 32-action subsample across the full 64-command bank
        acts = [acts64[i] for i in range(0, 64, 2)]
        return {"seed": seed, "split": split, "domain": "tabletop", "hidden_kind": hkind, "nominal_world": nom, "true_world": tw, "demo_actions": demos, "shared_attempt_action": att4, "actions": acts, "noise_seed": seed * 97 + 1, "noise_std_m": 0.004}
    else:
        # STRICTLY in-family arm geometries ONLY (indices 0..3; NEVER 4..7!)
        g_idx = int(rng.integers(0, 4))
        gname, l1, l2, m1, m2 = ARM_GEOMETRIES_V5[g_idx]
        obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
        obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
        nom = {
            "revision": f"tr_{seed}", "domain": "arm", "l1": l1, "l2": l2, "m1": m1, "m2": m2,
            "seconds": 0.38, "q_init": [0.0, -0.30, -0.35], "kp": [34.0, 38.0, 28.0], "kd": [3.0, 3.4, 2.4],
            "torque_scale": [1.0, 1.0, 1.0], "delay_s": 0.0,
            "obstacle": [round(l1 * 1.15, 3), obs_y, 0.52, 0.046],
            "forbidden_zone": [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070],
        }
        g_tau = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))
        t_safe = round(float(g_tau * rng.uniform(1.32, 1.50)), 2)
        tw = copy.deepcopy(nom)
        if hkind == "common_motor_limit":
            tw["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": t_safe, "slip_keep": round(float(rng.uniform(0.03, 0.08)), 2)}
        elif hkind == "per_joint_asymmetric_limits":
            tw["hidden_mechanism"] = {
                "kind": "per_joint_asymmetric_limits",
                "joint_tau_caps": [round(float(rng.uniform(3.2, 4.2)), 2), 22.0, round(float(max(3.2, g_tau * 0.68)), 2)],
                "slip_keep": 0.05,
            }
        demos = [
            [round(float(rng.uniform(0.10, 0.16)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
            [round(float(rng.uniform(-0.16, -0.10)), 3), round(float(rng.uniform(-0.32, -0.26)), 3), round(float(rng.uniform(-0.37, -0.31)), 3), 0.45],
            [round(float(rng.uniform(-0.08, 0.08)), 3), round(float(rng.uniform(-0.31, -0.28)), 3), round(float(rng.uniform(-0.36, -0.33)), 3), 0.40],
        ]
        att4 = [
            round(float(rng.uniform(-0.12, 0.12)), 3),
            round(float(rng.uniform(-1.02, -0.92)), 3),
            round(float(rng.uniform(-0.72, -0.58)), 3),
            1.90,
        ]
        acts64, _ = _make_arm_candidates(seed)
        acts = [acts64[i] for i in range(0, 64, 2)]
        return {"seed": seed, "split": split, "domain": "arm", "setup_family": gname, "hidden_kind": hkind, "nominal_world": nom, "true_world": tw, "demo_actions": demos, "shared_attempt_action": att4, "actions": acts, "noise_seed": seed * 97 + 1, "noise_std_m": 0.002}


def build_supervised_episode(world: dict[str, Any], rapier: RapierTabletopBridge | None) -> dict[str, Any]:
    """Build one supervised (cand_tokens, pnom, hist_tokens, obs_mask, delta_target, invalid_target) episode."""
    dom = world["domain"]
    nom = world["nominal_world"]
    tw = world["true_world"]
    acts = world["actions"]
    g = GraderV3(world, rapier if dom == "tabletop" else None)
    demos = [g.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(world["demo_actions"])]
    att4 = g.observe(world["shared_attempt_action"], "shared_attempt", 99)
    obs4 = demos + [att4]

    if dom == "tabletop":
        assert rapier is not None
        nom_rows, _ = _sim_batch("tabletop", nom, acts, rapier)
        obs_nom, _ = _sim_batch("tabletop", nom, [o["action"] for o in obs4], rapier)
        true_rows = [rapier.simulate_one(tw, a, rate_hz=120) for a in acts]
    else:
        nom_rows = simulate_arm_batch_isolated_capped(nom, acts, torque_limit_nm=24.0)
        obs_nom = simulate_arm_batch_isolated_capped(nom, [o["action"] for o in obs4], torque_limit_nm=24.0)
        true_rows = [simulate_arm_v3_truth(tw, a, rate_hz=250) for a in acts]

    cand_tok, pnom = extract_candidate_tokens(nom, acts, nom_rows)
    hist_tok, obs_mask = extract_history_tokens_v5(nom, obs4, obs_nom)
    tgts = compute_v5_training_targets(dom, nom_rows, true_rows)
    return {
        "domain": dom,
        "seed": int(world["seed"]),
        "split": world["split"],
        "hidden_kind": world["hidden_kind"],
        "cand_tokens": cand_tok,
        "nom_paths": pnom,
        "hist_tokens": hist_tok,
        "obs_mask": obs_mask,
        "delta_target": tgts["delta_target"],
        "invalid_target": tgts["invalid_target"],
    }


def save_checkpoint(model: torch.nn.Module, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "is_trained": bool(getattr(model, "is_trained", False)),
        "optimizer_steps_run": int(getattr(model, "optimizer_steps_run", 0)),
        "meta": meta,
    }, path)


def load_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> dict[str, Any]:
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    model.is_trained = bool(blob["is_trained"])
    model.optimizer_steps_run = int(blob["optimizer_steps_run"])
    return blob["meta"]


def build_or_load_dataset(cache_path: Path, n_train: int, n_val: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate (or reload from .pt cache) strictly disjoint training & validation episodes."""
    if cache_path.is_file():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(blob["train"]) == n_train and len(blob["val"]) == n_val:
            print(f"Loaded cached train/val dataset from {cache_path} ({n_train} train, {n_val} val)", flush=True)
            return blob["train"], blob["val"]

    t0 = time.perf_counter()
    train_seeds = list(range(TRAIN_SEED_RANGE[0], TRAIN_SEED_RANGE[0] + n_train))
    val_seeds = list(range(VAL_SEED_RANGE[0], VAL_SEED_RANGE[0] + n_val))
    assert max(train_seeds) <= TRAIN_SEED_RANGE[1] and max(val_seeds) <= VAL_SEED_RANGE[1]
    assert set(train_seeds).isdisjoint(set(val_seeds))

    train_eps: list[dict[str, Any]] = []
    val_eps: list[dict[str, Any]] = []
    print(f"Generating offline training-only dataset: {n_train} train + {n_val} val worlds...", flush=True)
    with RapierTabletopBridge() as rp:
        for idx, s in enumerate(train_seeds):
            dom = "tabletop" if idx % 2 == 0 else "arm"
            train_eps.append(build_supervised_episode(generate_training_fixture_world(s, "train", dom), rp))
            if (idx + 1) % 80 == 0 or (idx + 1) == n_train:
                print(f"  train generated: {idx + 1}/{n_train} ({time.perf_counter() - t0:.1f}s)", flush=True)
        for idx, s in enumerate(val_seeds):
            dom = "tabletop" if idx % 2 == 0 else "arm"
            val_eps.append(build_supervised_episode(generate_training_fixture_world(s, "val", dom), rp))
            if (idx + 1) % 80 == 0 or (idx + 1) == n_val:
                print(f"  val generated:   {idx + 1}/{n_val} ({time.perf_counter() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train_eps, "val": val_eps, "elapsed_s": round(time.perf_counter() - t0, 2)}, cache_path)
    print(f"Saved dataset cache -> {cache_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return train_eps, val_eps


def _eval_val_loss(model: torch.nn.Module, val_eps: list[dict[str, Any]], device: torch.device) -> dict[str, float]:
    model.eval()
    totals, deltas, uncs, invs = [], [], [], []
    with torch.inference_mode():
        for ep in val_eps:
            cand_t = torch.from_numpy(ep["cand_tokens"]).to(device)
            pnom_t = torch.from_numpy(ep["nom_paths"]).to(device)
            hist_t = torch.from_numpy(ep["hist_tokens"]).to(device)
            mask_t = torch.from_numpy(ep["obs_mask"]).to(device)
            dtgt = torch.from_numpy(ep["delta_target"]).to(device)
            itgt = torch.from_numpy(ep["invalid_target"]).to(device)
            out = model.revise_from_cache(
                model.encode_nominal_cache(cand_t),
                model.encode_evidence(hist_t, mask_t),
                pnom_t,
                domain=ep["domain"],
            )
            ls = compute_v5_losses(out, dtgt, itgt, domain=ep["domain"])
            totals.append(float(ls["total_loss"].cpu()))
            deltas.append(float(ls["delta_loss"].cpu()))
            uncs.append(float(ls["unc_nll"].cpu()))
            invs.append(float(ls["inv_bce"].cpu()))
    return {
        "val_total_loss": round(float(np.mean(totals)), 5),
        "val_delta_loss": round(float(np.mean(deltas)), 5),
        "val_unc_nll": round(float(np.mean(uncs)), 5),
        "val_inv_bce": round(float(np.mean(invs)), 5),
    }


def train_single_model(
    model_name: str,
    model: torch.nn.Module,
    train_eps: list[dict[str, Any]],
    val_eps: list[dict[str, Any]],
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    lr: float,
    out_dir: Path,
    accum_steps: int = 4,
) -> dict[str, Any]:
    """Train one model on train_eps with checkpoint selection strictly on val_eps (70641..70800)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_opt_steps = max(1, (len(train_eps) * epochs) // accum_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.05)

    best_val = float("inf")
    best_epoch = 0
    ckpt_path = out_dir / f"{model_name}_best.pt"
    history: list[dict[str, Any]] = []
    opt_steps = 0
    aborted_reason = None

    # Pre-move static tensors? Keep CPU->GPU per episode since 800 episodes are small & fast (~1 ms/ep)
    for ep_idx in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_eps))
        optimizer.zero_grad(set_to_none=True)
        ep_losses = []

        for step_i, idx in enumerate(order, 1):
            ep = train_eps[int(idx)]
            cand_t = torch.from_numpy(ep["cand_tokens"]).to(device)
            pnom_t = torch.from_numpy(ep["nom_paths"]).to(device)
            hist_t = torch.from_numpy(ep["hist_tokens"]).to(device)
            mask_t = torch.from_numpy(ep["obs_mask"]).to(device)
            dtgt = torch.from_numpy(ep["delta_target"]).to(device)
            itgt = torch.from_numpy(ep["invalid_target"]).to(device)

            # Data augmentation: 15% of ordinary episodes randomly drop 4th obs (demos 1-3 only)
            # so model preserves zero-delta under no_fourth as well as ordinary 4-obs!
            if ep["hidden_kind"] == "ordinary" and float(rng.uniform()) < 0.15:
                mask_t = mask_t.clone()
                mask_t[3] = False

            # Random clip-order permutation during training reinforces order invariance on CheapDenseLateBaseline too!
            if float(rng.uniform()) < 0.50:
                perm = torch.tensor(rng.permutation(4), dtype=torch.long, device=device)
                hist_t = hist_t[perm]
                mask_t = mask_t[perm]

            h = model.encode_nominal_cache(cand_t)
            e = model.encode_evidence(hist_t, mask_t)
            out = model.revise_from_cache(h, e, pnom_t, domain=ep["domain"])
            ls = compute_v5_losses(out, dtgt, itgt, domain=ep["domain"])
            loss = ls["total_loss"]

            if not torch.isfinite(loss):
                aborted_reason = f"Non-finite loss at epoch {ep_idx} step {step_i}: {loss}"
                break

            (loss / float(accum_steps)).backward()
            ep_losses.append(float(loss.detach().cpu()))

            if step_i % accum_steps == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

        if aborted_reason is not None:
            print(f"[{model_name}] ABORTING: {aborted_reason}", flush=True)
            if ckpt_path.is_file():
                load_checkpoint(model, ckpt_path, device)
            break

        val_m = _eval_val_loss(model, val_eps, device)
        tr_loss = round(float(np.mean(ep_losses)), 5)
        rec = {"epoch": ep_idx, "train_total_loss": tr_loss, **val_m, "opt_steps": opt_steps}
        history.append(rec)

        if val_m["val_total_loss"] < best_val:
            best_val = val_m["val_total_loss"]
            best_epoch = ep_idx
            model.is_trained = True
            model.optimizer_steps_run = opt_steps
            save_checkpoint(model, ckpt_path, {
                "model_name": model_name, "seed": seed, "epoch": ep_idx,
                "best_val_total_loss": best_val, "optimizer_steps_run": opt_steps,
            })

        if ep_idx == 1 or ep_idx % 5 == 0 or ep_idx == epochs:
            print(
                f"  [{model_name:11s}] ep {ep_idx:2d}/{epochs} | tr={tr_loss:.4f} | val={val_m['val_total_loss']:.4f} "
                f"(delta={val_m['val_delta_loss']:.4f}, inv={val_m['val_inv_bce']:.4f}) | best={best_val:.4f}@ep{best_epoch} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    return {
        "model_name": model_name,
        "params": int(sum(p.numel() for p in model.parameters())),
        "seed": seed,
        "epochs_completed": len(history),
        "optimizer_steps_run": opt_steps,
        "best_epoch": best_epoch,
        "best_val_total_loss": round(best_val, 5),
        "checkpoint_path": str(ckpt_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": peak_vram,
        "aborted_reason": aborted_reason,
        "history": history,
    }


def run_approved_pilot_training(
    *,
    out_dir: Path,
    seed: int,
    epochs: int,
    n_train: int,
    n_val: int,
    lr: float,
) -> dict[str, Any]:
    """Run the single owner-approved bounded pilot training for BOTH 5.47M and 0.36M models."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== TRACK B v5 OWNER-APPROVED PILOT TRAINING | device={device} | train={n_train} val={n_val} ep={epochs} ===", flush=True)

    # Verify frozen v5 manifest intact BEFORE training (NEVER touches v5 during training!)
    v5_manifest_path = Path("outputs_track_b_v5/v5_frozen_manifest.json")
    v5_manifest = verify_frozen_manifest_v5(v5_manifest_path)

    # 1. Build or load strictly training-only dataset (70001..70800)
    train_eps, val_eps = build_or_load_dataset(out_dir / f"dataset_tr{n_train}_val{n_val}.pt", n_train, n_val)

    # 2. Training-only residual-bound clipping audit (zero dev/eval peeking!)
    bound_audits = {}
    for dom in ("tabletop", "arm"):
        arr = np.concatenate([ep["delta_target"] for ep in train_eps if ep["domain"] == dom], axis=0)
        bound_audits[dom] = audit_residual_bounds_training_only(arr, dom)
    print("Training-only residual bound audits:", bound_audits, flush=True)

    # 3. Train BOTH models under identical budget, seed, schedule, and validation selection!
    torch.manual_seed(seed)
    res_5m = train_single_model(
        "model_5m", EvidenceRevisionWorldModelV5(), train_eps, val_eps,
        device=device, seed=seed, epochs=epochs, lr=lr, out_dir=out_dir,
    )
    torch.manual_seed(seed)
    res_cheap = train_single_model(
        "cheap_dense", CheapDenseLateBaselineV5(), train_eps, val_eps,
        device=device, seed=seed, epochs=epochs, lr=lr, out_dir=out_dir,
    )

    run_record = build_versioned_run_record(
        manifest_path=v5_manifest_path,
        extra_code_files=["track_b_v5/train_v5.py", "track_b_v5/fast_tabletop.py", "track_b_v5/profile_v5.py"],
        run_kind="owner_approved_pilot_training_v5",
    )
    summary = {
        "schema_version": "track_b_v5_pilot_train_v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "train_worlds": n_train,
        "val_worlds": n_val,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "v5_freeze_sha256": v5_manifest["freeze_provenance"]["canonical_freeze_sha256"],
        "training_only_residual_bound_audits": bound_audits,
        "model_5m": res_5m,
        "cheap_dense": res_cheap,
        "run_record": run_record,
    }
    (out_dir / "pilot_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== PILOT TRAINING COMPLETE in {summary['elapsed_s']}s | 5M best_val={res_5m['best_val_total_loss']} | cheap best_val={res_cheap['best_val_total_loss']} ===", flush=True)
    return summary


def run_dry_run_verification(out_dir: Path) -> dict[str, Any]:
    """Full end-to-end training & scoring dry-run with STRICTLY ZERO OPTIMIZER STEPS."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    v5_manifest_path = Path("outputs_track_b_v5/v5_frozen_manifest.json")
    v5_manifest = verify_frozen_manifest_v5(v5_manifest_path)

    train_seeds = [70001, 70002, 70003, 70004]
    val_seeds = [70641, 70642]
    assert set(train_seeds).isdisjoint(set(val_seeds))
    assert max(train_seeds) <= TRAIN_SEED_RANGE[1] and min(val_seeds) >= VAL_SEED_RANGE[0]

    train_eps, val_eps = [], []
    with RapierTabletopBridge() as rp:
        for idx, s in enumerate(train_seeds):
            dom = "tabletop" if idx % 2 == 0 else "arm"
            train_eps.append(build_supervised_episode(generate_training_fixture_world(s, "train", dom), rp))
        for idx, s in enumerate(val_seeds):
            dom = "tabletop" if idx % 2 == 0 else "arm"
            val_eps.append(build_supervised_episode(generate_training_fixture_world(s, "val", dom), rp))

        bound_audits = {}
        for dom in ("tabletop", "arm"):
            arr = np.concatenate([ep["delta_target"] for ep in train_eps if ep["domain"] == dom], axis=0)
            bound_audits[dom] = audit_residual_bounds_training_only(arr, dom)

        torch.manual_seed(42)
        models = {
            "model_5m": EvidenceRevisionWorldModelV5().to(device),
            "cheap_dense": CheapDenseLateBaselineV5().to(device),
        }
        dry_stats: dict[str, Any] = {}
        for name, mod in models.items():
            w_before = {k: v.detach().clone() for k, v in mod.state_dict().items()}
            mod.train()
            step_times_ms = []
            loss_records = []
            for ep in train_eps:
                t_s0 = time.perf_counter()
                mod.zero_grad(set_to_none=True)
                cand_t = torch.from_numpy(ep["cand_tokens"]).to(device)
                pnom_t = torch.from_numpy(ep["nom_paths"]).to(device)
                hist_t = torch.from_numpy(ep["hist_tokens"]).to(device)
                mask_t = torch.from_numpy(ep["obs_mask"]).to(device)
                dtgt = torch.from_numpy(ep["delta_target"]).to(device)
                itgt = torch.from_numpy(ep["invalid_target"]).to(device)
                out = mod.revise_from_cache(mod.encode_nominal_cache(cand_t), mod.encode_evidence(hist_t, mask_t), pnom_t, domain=ep["domain"])
                losses = compute_v5_losses(out, dtgt, itgt, domain=ep["domain"])
                assert torch.isfinite(losses["total_loss"])
                losses["total_loss"].backward()
                mod.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
                loss_records.append({k: round(float(v.detach().cpu()), 5) for k, v in losses.items()})

            assert mod.optimizer_steps_run == 0 and mod.is_trained is False
            for k, v in mod.state_dict().items():
                assert torch.equal(v, w_before[k])

            ckpt_path = out_dir / f"{name}_untrained_dryrun.pt"
            save_checkpoint(mod, ckpt_path, {"name": name, "dry_run": True})
            reloaded = EvidenceRevisionWorldModelV5().to(device) if name == "model_5m" else CheapDenseLateBaselineV5().to(device)
            meta = load_checkpoint(reloaded, ckpt_path, device)
            assert meta["dry_run"] is True and reloaded.optimizer_steps_run == 0 and reloaded.is_trained is False
            for k, v in reloaded.state_dict().items():
                assert torch.equal(v, w_before[k])

            dry_stats[name] = {
                "params": int(sum(p.numel() for p in mod.parameters())),
                "optimizer_steps_run": 0, "is_trained": False,
                "weights_bit_identical_after_dryrun": True, "checkpoint_roundtrip_exact": True,
                "median_episode_fwd_bwd_ms": round(float(np.median(step_times_ms)), 2),
                "sample_losses": loss_records,
            }

        v3_manifest = build_frozen_v3_manifest()
        v3_sample = [v3_manifest["pairs"][0]["twins"][0], [p for p in v3_manifest["pairs"] if p["domain"] == "arm"][0]["twins"][0]]
        v3_dryrun_scores = []
        m5 = models["model_5m"].eval()
        with torch.inference_mode():
            for w in v3_sample:
                dom = w["domain"]
                g = GraderV3(w, rp if dom == "tabletop" else None)
                sess = StrictComparisonSessionV5(w, g)
                p1 = sess.phase1_public_setup()
                nom, acts64, ids64 = p1["nominal_world"], p1["actions_64"], p1["action_ids_64"]
                nom_rows = _sim_batch(dom, nom, acts64, rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(nom, acts64, torque_limit_nm=24.0)
                demos_nom = _sim_batch(dom, nom, [o["action"] for o in p1["demos"]], rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(nom, [o["action"] for o in p1["demos"]], torque_limit_nm=24.0)
                sess.phase2_commit_pre_t4_forecast(nom_rows)
                att4 = sess.phase3_reveal_attempt4()
                att4_nom = _sim_batch(dom, nom, [att4["action"]], rp)[0] if dom == "tabletop" else simulate_arm_batch_isolated_capped(nom, [att4["action"]], torque_limit_nm=24.0)
                ct, pn = extract_candidate_tokens(nom, acts64, nom_rows)
                ht, hm = extract_history_tokens_v5(nom, p1["demos"] + [att4], demos_nom + att4_nom)
                out = m5.revise_from_cache(m5.encode_nominal_cache(torch.from_numpy(ct).to(device)), m5.encode_evidence(torch.from_numpy(ht).to(device), torch.from_numpy(hm).to(device)), torch.from_numpy(pn).to(device), domain=dom)
                rev_rows, rev_uncs, rev_invs, _ = apply_revision_and_eval_v5(dom, nom, nom_rows, out["delta_p"].cpu().numpy(), out["sigma_m"].cpu().numpy(), out["invalid_prob"].cpu().numpy())
                p4 = sess.phase4_commit_post_t4_revision(rev_rows, uncertainties=rev_uncs, invalid_probs=rev_invs)
                rk = rank_with_invalidation_policy(dom, rev_rows, ids64, p4["goal_new"], rev_uncs, rev_invs)
                amap = dict(zip(ids64, acts64))
                t8 = [make_selection_ticket(session_id=p1["session_id"], world_revision=p1["world_revision"], goal=p4["goal_new"], action_id=aid, action=amap[aid]) for aid in rk["top8_ids"]]
                grade = sess.phase5_submit_and_grade("orig64", t8[0], t8, budget_k=1)
                v3_dryrun_scores.append({"v3_world_id": w["world_id"], "domain": dom, "first_choice_id": rk["first_choice_id"], "checks_run": len(grade["per_attempt"])})

    sim_gen_est_min = round(640 * 0.25 / 60.0 + 160 * 0.25 / 60.0, 1)
    m5_train_est_min = round(640 * 25 * (dry_stats["model_5m"]["median_episode_fwd_bwd_ms"] / 1000.0) / 60.0, 1)
    cd_train_est_min = round(640 * 25 * (dry_stats["cheap_dense"]["median_episode_fwd_bwd_ms"] / 1000.0) / 60.0, 1)
    total_est_min = round(sim_gen_est_min + m5_train_est_min + cd_train_est_min + 12.0, 1)

    report = {
        "schema_version": "track_b_v5_dryrun_v1", "status": "DRY_RUN_PASSED_ZERO_OPTIMIZER_STEPS",
        "device": str(device), "elapsed_s": round(time.perf_counter() - t0, 2),
        "v5_manifest_verified_unscored": True, "training_only_residual_bound_audits": bound_audits,
        "models_dry_run": dry_stats, "v3_scorer_dry_run": v3_dryrun_scores,
        "pilot_budget_estimate_minutes": {"total_estimated_minutes": total_est_min, "fits_2hour_laptop_budget": total_est_min < 120.0},
    }
    (out_dir / "v5_dryrun_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Dry-run PASSED in {report['elapsed_s']}s | optimizer_steps=0 | est_total_pilot={total_est_min} min (fits <120m: {total_est_min < 120.0})")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B v5 Training Entry Point.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--approve-training", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--train-worlds", type=int, default=640)
    ap.add_argument("--val-worlds", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out-dir", default="outputs_track_b_v5/pilot_run")
    args = ap.parse_args()

    if args.dry_run or not args.approve_training:
        run_dry_run_verification(Path(args.out_dir))
        return

    run_approved_pilot_training(
        out_dir=Path(args.out_dir),
        seed=args.seed,
        epochs=args.epochs,
        n_train=args.train_worlds,
        n_val=args.val_worlds,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
