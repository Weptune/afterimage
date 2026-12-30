"""Track B v6 Controlled 2x2 Architecture x Scaling Study (Fair LR Search, Multi-Seed, Domain-Norm Ablation).

Runs on RTX 3050 using ONLY observable v6 training (70001..70640) and validation (70641..70800) worlds:
  1. Generates/loads cached 640 train + 160 val worlds with 100% verified per-mechanism observability.
  2. Fair per-architecture LR search on validation (lr in {1.5e-4, 3e-4, 6e-4}, 8 epochs on seed 42).
  3. Direct domain-normalization ablation (domain_norm=False vs True on dense_5m & transformer_5m).
  4. Full 2x2 crossed study: {dense, transformer} x {small (~0.47M), 5m (~5.3M)} x 2 seeds (42, 137),
     tracking per-mechanism endpoint RMSE AND live clean-4 evidence sensitivity throughout training!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from track_b.rapier_client import RapierTabletopBridge
from track_b_v5.train_v5 import build_supervised_episode, load_checkpoint, save_checkpoint
from track_b_v6.generator_v6 import (
    V6_TRAIN_SEEDS,
    V6_VAL_SEEDS,
    audit_observability_v6,
    build_v6_eval_manifest,
    generate_v6_train_or_val_world,
)
from track_b_v6.models_v6 import CrossedRevisionModelV6, compute_v6_losses


def build_or_load_v6_dataset(cache_path: Path, n_train: int = 640, n_val: int = 160) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if cache_path.is_file():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(blob["train"]) == n_train and len(blob["val"]) == n_val:
            print(f"Loaded cached v6 dataset from {cache_path} ({n_train} train, {n_val} val)", flush=True)
            return blob["train"], blob["val"]

    t0 = time.perf_counter()
    train_eps, val_eps = [], []
    print(f"Generating observable v6 train/val dataset ({n_train} train, {n_val} val)...", flush=True)
    with RapierTabletopBridge() as rp:
        for i in range(n_train):
            s = V6_TRAIN_SEEDS[0] + i
            dom = "tabletop" if i % 2 == 0 else "arm"
            train_eps.append(build_supervised_episode(generate_v6_train_or_val_world(s, "train", dom), rp))
            if (i + 1) % 80 == 0 or (i + 1) == n_train:
                print(f"  v6 train: {i + 1}/{n_train} ({time.perf_counter() - t0:.1f}s)", flush=True)
        for i in range(n_val):
            s = V6_VAL_SEEDS[0] + i
            dom = "tabletop" if i % 2 == 0 else "arm"
            val_eps.append(build_supervised_episode(generate_v6_train_or_val_world(s, "val", dom), rp))
            if (i + 1) % 80 == 0 or (i + 1) == n_val:
                print(f"  v6 val:   {i + 1}/{n_val} ({time.perf_counter() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train_eps, "val": val_eps, "elapsed_s": round(time.perf_counter() - t0, 2)}, cache_path)
    print(f"Saved v6 dataset cache -> {cache_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return train_eps, val_eps


def evaluate_val_detailed(model: CrossedRevisionModelV6, val_eps: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Compute validation loss + per-mechanism endpoint RMSE (mm) + clean-4 evidence sensitivity (mm)."""
    model.eval()
    by_mech: dict[str, dict[str, list[float]]] = {}
    all_losses: list[float] = []
    arm_losses: list[float] = []
    tt_losses: list[float] = []

    with torch.inference_mode():
        for ep in val_eps:
            dom = ep["domain"]
            hk = f"{dom}:{ep['hidden_kind']}"
            st = by_mech.setdefault(hk, {"nom_end_mm": [], "pred_end_mm": [], "clean4_end_mm": [], "ev_shift_mm": []})

            cand = torch.from_numpy(ep["cand_tokens"]).to(device)
            pnom = torch.from_numpy(ep["nom_paths"]).to(device)
            hist = torch.from_numpy(ep["hist_tokens"]).to(device)
            mask = torch.from_numpy(ep["obs_mask"]).to(device)
            dtgt = torch.from_numpy(ep["delta_target"]).to(device)
            itgt = torch.from_numpy(ep["invalid_target"]).to(device)

            h = model.encode_nominal_cache(cand)
            out = model.revise_from_cache(h, model.encode_evidence(hist, mask, domain=dom), pnom, domain=dom)
            ls = compute_v6_losses(out, dtgt, itgt, domain=dom, domain_norm=model.domain_norm)
            lv = float(ls["total_loss"].cpu())
            all_losses.append(lv)
            (arm_losses if dom == "arm" else tt_losses).append(lv)

            # Clean-4 evidence sensitivity intervention (preserves command, time, & mask!)
            clean = hist.clone()
            clean[3, :, 7:10] = clean[3, :, 4:7]
            clean[3, :, 10:16] = 0.0
            out_c = model.revise_from_cache(h, model.encode_evidence(clean, mask, domain=dom), pnom, domain=dom)

            def _end_rms_mm(t: torch.Tensor) -> float:
                return float(t[:, -1, :].square().sum(-1).mean().sqrt().cpu()) * 1000.0

            st["nom_end_mm"].append(_end_rms_mm(dtgt))
            st["pred_end_mm"].append(_end_rms_mm(out["delta_p"] - dtgt))
            st["clean4_end_mm"].append(_end_rms_mm(out_c["delta_p"] - dtgt))
            st["ev_shift_mm"].append(_end_rms_mm(out["delta_p"] - out_c["delta_p"]))

    mech_summary = {}
    for k, v in sorted(by_mech.items()):
        mech_summary[k] = {
            "n": len(v["nom_end_mm"]),
            "nom_end_mm": round(float(np.mean(v["nom_end_mm"])), 2),
            "pred_end_mm": round(float(np.mean(v["pred_end_mm"])), 2),
            "clean4_end_mm": round(float(np.mean(v["clean4_end_mm"])), 2),
            "evidence_shift_mm": round(float(np.mean(v["ev_shift_mm"])), 2),
        }
    arm_changed_keys = [k for k in mech_summary if k.startswith("arm:") and not k.endswith(":ordinary")]
    tt_changed_keys = [k for k in mech_summary if k.startswith("tabletop:") and not k.endswith(":ordinary")]
    arm_changed_mm = round(float(np.mean([mech_summary[k]["pred_end_mm"] for k in arm_changed_keys])), 2) if arm_changed_keys else 0.0
    tt_changed_mm = round(float(np.mean([mech_summary[k]["pred_end_mm"] for k in tt_changed_keys])), 2) if tt_changed_keys else 0.0
    # Normalized combined metric (lower is better; puts arm and tabletop on equal footing for fair model selection!)
    norm_rmse_score = round(arm_changed_mm / 450.0 + tt_changed_mm / 2500.0, 5)
    return {
        "val_total_loss": round(float(np.mean(all_losses)), 5),
        "val_arm_loss": round(float(np.mean(arm_losses)), 5),
        "val_tt_loss": round(float(np.mean(tt_losses)), 5),
        "arm_changed_end_mm": arm_changed_mm,
        "tt_changed_end_mm": tt_changed_mm,
        "norm_combined_end_score": norm_rmse_score,
        "per_mechanism": mech_summary,
    }


def train_v6_run(
    *,
    encoder_kind: str,
    size_tier: str,
    domain_norm: bool,
    train_eps: list[dict[str, Any]],
    val_eps: list[dict[str, Any]],
    device: torch.device,
    lr: float,
    epochs: int,
    seed: int,
    ckpt_path: Path | None = None,
    accum_steps: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = CrossedRevisionModelV6(encoder_kind=encoder_kind, size_tier=size_tier, domain_norm=domain_norm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, (len(train_eps) * epochs) // accum_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    best_score = float("inf")
    best_ep = 0
    best_val_detail: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    opt_steps = 0

    for ep_i in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_eps))
        opt.zero_grad(set_to_none=True)
        for s_i, idx in enumerate(order, 1):
            ep = train_eps[int(idx)]
            dom = ep["domain"]
            cand = torch.from_numpy(ep["cand_tokens"]).to(device)
            pnom = torch.from_numpy(ep["nom_paths"]).to(device)
            hist = torch.from_numpy(ep["hist_tokens"]).to(device)
            mask = torch.from_numpy(ep["obs_mask"]).to(device)
            dtgt = torch.from_numpy(ep["delta_target"]).to(device)
            itgt = torch.from_numpy(ep["invalid_target"]).to(device)

            if ep["hidden_kind"] == "ordinary" and float(rng.uniform()) < 0.15:
                mask = mask.clone()
                mask[3] = False
            if float(rng.uniform()) < 0.50:
                perm = torch.tensor(rng.permutation(4), dtype=torch.long, device=device)
                hist, mask = hist[perm], mask[perm]

            out = model.revise_from_cache(model.encode_nominal_cache(cand), model.encode_evidence(hist, mask, domain=dom), pnom, domain=dom)
            loss = compute_v6_losses(out, dtgt, itgt, domain=dom, domain_norm=domain_norm)["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {model.arch_name} lr={lr} seed={seed} ep={ep_i}")
            (loss / float(accum_steps)).backward()
            if s_i % accum_steps == 0 or s_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1

        if ep_i == 1 or ep_i % 5 == 0 or ep_i == epochs:
            vd = evaluate_val_detailed(model, val_eps, device)
            score = vd["norm_combined_end_score"]
            trace.append({"epoch": ep_i, "val_loss": vd["val_total_loss"], "arm_mm": vd["arm_changed_end_mm"], "tt_mm": vd["tt_changed_end_mm"], "score": score})
            if score < best_score:
                best_score = score
                best_ep = ep_i
                best_val_detail = vd
                if ckpt_path is not None:
                    model.is_trained = True
                    model.optimizer_steps_run = opt_steps
                    save_checkpoint(model, ckpt_path, {
                        "encoder_kind": encoder_kind, "size_tier": size_tier, "domain_norm": domain_norm,
                        "lr": lr, "seed": seed, "best_epoch": ep_i, "best_val_score": score,
                        "arm_changed_end_mm": vd["arm_changed_end_mm"], "tt_changed_end_mm": vd["tt_changed_end_mm"],
                    })

    return {
        "arch_name": model.arch_name,
        "params": model.parameter_breakdown()["total"],
        "lr": lr,
        "seed": seed,
        "domain_norm": domain_norm,
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_val_score": best_score,
        "best_val_detail": best_val_detail,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "trace": trace,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v6/crossed_study")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== TRACK B v6 CONTROLLED 2x2 ARCHITECTURE x SCALING STUDY | device={device} ===", flush=True)

    # 1. Verify observability audit & freeze v6 eval manifest (WITHOUT scoring eval during training!)
    obs_audit = audit_observability_v6(40)
    print("Observability audit (40/domain):", json.dumps(obs_audit), flush=True)
    v6_manifest_path = Path("outputs_track_b_v6/v6_frozen_manifest.json")
    if not v6_manifest_path.exists():
        m6 = build_v6_eval_manifest()
        v6_manifest_path.write_text(json.dumps({k: v for k, v in m6.items() if k != "units"}, indent=2), encoding="utf-8")
        print(f"Frozen v6 eval manifest -> {v6_manifest_path} (sha={m6['canonical_freeze_sha256'][:12]})", flush=True)

    # 2. Generate/load 640 train + 160 val observable dataset
    train_eps, val_eps = build_or_load_v6_dataset(out_dir / "dataset_v6_tr640_val160.pt", 640, 160)

    # 3. Fair per-architecture LR search (8 epochs on seed 42, val selection ONLY!)
    configs = [("dense", "small"), ("dense", "5m"), ("transformer", "small"), ("transformer", "5m")]
    lr_grid = [1.5e-4, 3e-4, 6e-4]
    lr_results: dict[str, Any] = {}
    best_lr: dict[tuple[str, str], float] = {}
    print("\n--- PHASE A: Fair Per-Architecture LR Search (8 ep, seed=42) ---", flush=True)
    for ek, sz in configs:
        key = f"{ek}_{sz}"
        lr_results[key] = []
        best_sc = float("inf")
        chosen = 3e-4
        for lr in lr_grid:
            r = train_v6_run(
                encoder_kind=ek, size_tier=sz, domain_norm=True,
                train_eps=train_eps, val_eps=val_eps, device=device,
                lr=lr, epochs=8, seed=42, ckpt_path=None,
            )
            lr_results[key].append({"lr": lr, "score": r["best_val_score"], "arm_mm": r["best_val_detail"]["arm_changed_end_mm"], "tt_mm": r["best_val_detail"]["tt_changed_end_mm"], "s": r["elapsed_s"]})
            if r["best_val_score"] < best_sc:
                best_sc = r["best_val_score"]
                chosen = lr
        best_lr[(ek, sz)] = chosen
        print(f"  {key:18s} -> best_lr={chosen} | sweep={lr_results[key]}", flush=True)

    # 4. Direct domain-normalization ablation on BOTH 5M architectures (seed 42, 20 epochs, no norm vs norm)
    print("\n--- PHASE B: Domain-Normalization Ablation (domain_norm=False on 5M models, seed=42) ---", flush=True)
    norm_ablation: dict[str, Any] = {}
    for ek in ("dense", "transformer"):
        r_nn = train_v6_run(
            encoder_kind=ek, size_tier="5m", domain_norm=False,
            train_eps=train_eps, val_eps=val_eps, device=device,
            lr=best_lr[(ek, "5m")], epochs=20, seed=42,
            ckpt_path=out_dir / f"{ek}_5m_nonorm_s42.pt",
        )
        norm_ablation[f"{ek}_5m_nonorm"] = r_nn
        print(f"  {ek}_5m_nonorm | arm={r_nn['best_val_detail']['arm_changed_end_mm']}mm tt={r_nn['best_val_detail']['tt_changed_end_mm']}mm | {r_nn['elapsed_s']}s", flush=True)

    # 5. Full 2x2 crossed multi-seed training (seeds 42 & 137, 25 epochs each!)
    print("\n--- PHASE C: Full 2x2 Crossed Multi-Seed Study (25 ep x 2 seeds) ---", flush=True)
    crossed_runs: dict[str, list[dict[str, Any]]] = {}
    for ek, sz in configs:
        key = f"{ek}_{sz}"
        crossed_runs[key] = []
        for seed in (42, 137):
            ckpt = out_dir / f"{key}_seed{seed}.pt"
            r = train_v6_run(
                encoder_kind=ek, size_tier=sz, domain_norm=True,
                train_eps=train_eps, val_eps=val_eps, device=device,
                lr=best_lr[(ek, sz)], epochs=25, seed=seed, ckpt_path=ckpt,
            )
            crossed_runs[key].append(r)
            d = r["best_val_detail"]
            pm = d["per_mechanism"]
            print(
                f"  {key:18s} s={seed:3d} (lr={best_lr[(ek,sz)]}) | arm={d['arm_changed_end_mm']:5.1f}mm "
                f"[comm={pm.get('arm:common_motor_limit',{}).get('pred_end_mm')}mm, asym={pm.get('arm:per_joint_asymmetric_limits',{}).get('pred_end_mm')}mm] "
                f"| tt={d['tt_changed_end_mm']:5.1f}mm | ord_arm={pm.get('arm:ordinary',{}).get('pred_end_mm')}mm | {r['elapsed_s']}s",
                flush=True,
            )

    summary = {
        "schema_version": "track_b_v6_crossed_study_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "observability_audit": obs_audit,
        "lr_search": lr_results,
        "chosen_lrs": {f"{k[0]}_{k[1]}": v for k, v in best_lr.items()},
        "domain_norm_ablation": norm_ablation,
        "crossed_2x2_runs": crossed_runs,
    }
    (out_dir / "crossed_study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== V6 CROSSED STUDY COMPLETE in {summary['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
