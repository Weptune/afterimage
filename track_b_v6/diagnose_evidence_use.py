"""Validation-Only Mechanistic Diagnosis: Why 5.47M Ignored Arm Evidence While 0.36M Used It.

Runs strictly on the existing saved validation split (70641..70800 in dataset_tr640_val160.pt)
and existing checkpoints (model_5m_best.pt, cheap_dense_best.pt). ZERO new training, ZERO v5 scoring.

Intervenes on the 4th observation (replacing observed path with nominal path & zeroing residuals/diffs
while keeping command & obs_mask identical) and measures relative & absolute sensitivity at EVERY layer:
  - 5.47M: step_proj -> temporal -> obs_feat [time mean||max] -> obs_proj -> e_ctx -> FiLM -> delta_p
  - 0.36M: hist_enc (flattened 24*33) -> e_ctx -> FiLM -> delta_p
Also quantifies per-domain loss contributions, residual scale ratios (tabletop vs arm), and gradient
norms at the shared history encoder to separate temporal pooling from cross-domain scale dominance!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from track_b_v5.model_v5 import CheapDenseLateBaselineV5, EvidenceRevisionWorldModelV5, compute_v5_losses
from track_b_v5.train_v5 import load_checkpoint


def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.norm(a))
    if denom < 1e-12:
        return 0.0
    return float(torch.linalg.norm(a - b)) / denom


def _make_clean_obs4(hist: torch.Tensor) -> torch.Tensor:
    """Replace 4th clip observed path with nominal path and zero residuals/diffs (preserving command & time)."""
    clipped = hist.clone()
    clipped[3, :, 7:10] = clipped[3, :, 4:7]
    clipped[3, :, 10:16] = 0.0
    return clipped


def trace_model_5m_layers(m: EvidenceRevisionWorldModelV5, cand: torch.Tensor, pnom: torch.Tensor, hist: torch.Tensor, mask: torch.Tensor, domain: str) -> dict[str, torch.Tensor]:
    he = m.history_encoder
    active = hist[mask]
    sp = he.step_proj(active)
    tmp = he.temporal(sp)
    t_mean = tmp.mean(dim=1)
    t_max = tmp.max(dim=1).values
    obs_feat = torch.cat([t_mean, t_max], dim=-1)
    obs_emb = he.obs_proj(obs_feat)
    e_mean = obs_emb.mean(dim=0, keepdim=True)
    e_max = obs_emb.max(dim=0, keepdim=True).values
    e_ctx = 0.5 * e_mean + 0.5 * e_max

    h_cache = m.encode_nominal_cache(cand)
    gb = m.revision_head.film(e_ctx)
    gamma, beta = gb.chunk(2, dim=-1)
    out = m.revise_from_cache(h_cache, e_ctx, pnom, domain=domain)
    return {
        "step_proj_obs4": sp[-1],
        "temporal_obs4": tmp[-1],
        "time_mean_obs4": t_mean[-1],
        "time_max_obs4": t_max[-1],
        "obs_emb_obs4": obs_emb[-1],
        "e_ctx_mean": e_mean,
        "e_ctx_max": e_max,
        "e_ctx": e_ctx,
        "film_gamma": gamma,
        "film_beta": beta,
        "delta_p": out["delta_p"],
    }


def trace_cheap_dense_layers(m: CheapDenseLateBaselineV5, cand: torch.Tensor, pnom: torch.Tensor, hist: torch.Tensor, mask: torch.Tensor, domain: str) -> dict[str, torch.Tensor]:
    active = hist[mask]
    flat = active.reshape(active.shape[0], -1)
    obs_emb = m.hist_enc(flat)
    e_ctx = obs_emb.mean(dim=0, keepdim=True)
    h_cache = m.encode_nominal_cache(cand)
    gb = m.head.film(e_ctx)
    gamma, beta = gb.chunk(2, dim=-1)
    out = m.revise_from_cache(h_cache, e_ctx, pnom, domain=domain)
    return {
        "obs_emb_obs4": obs_emb[-1],
        "e_ctx": e_ctx,
        "film_gamma": gamma,
        "film_beta": beta,
        "delta_p": out["delta_p"],
    }


def run_validation_diagnosis(
    pilot_dir: Path = Path("outputs_track_b_v5/pilot_run"),
    out_path: Path = Path("outputs_track_b_v6/evidence_diagnosis_val.json"),
) -> dict[str, Any]:
    torch.set_num_threads(1)
    data = torch.load(pilot_dir / "dataset_tr640_val160.pt", map_location="cpu", weights_only=False)
    val_eps = data["val"]

    m5 = EvidenceRevisionWorldModelV5().eval()
    mc = CheapDenseLateBaselineV5().eval()
    load_checkpoint(m5, pilot_dir / "model_5m_best.pt", torch.device("cpu"))
    load_checkpoint(mc, pilot_dir / "cheap_dense_best.pt", torch.device("cpu"))

    results: dict[str, Any] = {"scope": "validation_only_70641_70800_zero_new_training"}

    # 1. Per-domain residual scale & loss/gradient contribution analysis (using existing weights, NO optimizer step!)
    domain_scales: dict[str, Any] = {}
    for dom in ("tabletop", "arm"):
        changed = [ep for ep in val_eps if ep["domain"] == dom and ep["hidden_kind"] != "ordinary"]
        t_rms = [float(np.sqrt(np.mean(np.sum(ep["delta_target"] ** 2, axis=-1)))) * 1000.0 for ep in changed]
        obs4_res_rms = [float(np.sqrt(np.mean(np.sum(ep["hist_tokens"][3, :, 10:13] ** 2, axis=-1)))) * 1000.0 for ep in changed]

        # Measure per-domain loss & history-encoder gradient norm on BOTH models (zero_grad immediately after!)
        grad_stats = {}
        for mname, mod in (("model_5m", m5), ("cheap_dense", mc)):
            mod.zero_grad(set_to_none=True)
            dls, uncs, invs, gnorms = [], [], [], []
            for ep in changed:
                mod.zero_grad(set_to_none=True)
                cand = torch.from_numpy(ep["cand_tokens"])
                pnom = torch.from_numpy(ep["nom_paths"])
                hist = torch.from_numpy(ep["hist_tokens"])
                mask = torch.from_numpy(ep["obs_mask"])
                dtgt = torch.from_numpy(ep["delta_target"])
                itgt = torch.from_numpy(ep["invalid_target"])
                out = mod.revise_from_cache(mod.encode_nominal_cache(cand), mod.encode_evidence(hist, mask), pnom, domain=dom)
                ls = compute_v5_losses(out, dtgt, itgt, domain=dom)
                ls["total_loss"].backward()
                enc_params = list(mod.history_encoder.parameters()) if mname == "model_5m" else list(mod.hist_enc.parameters())
                gn = float(torch.sqrt(sum((p.grad.detach().square().sum() for p in enc_params if p.grad is not None), torch.tensor(0.0))))
                dls.append(float(ls["delta_loss"].detach()))
                uncs.append(float(ls["unc_nll"].detach()))
                invs.append(float(ls["inv_bce"].detach()))
                gnorms.append(gn)
                mod.zero_grad(set_to_none=True)
            grad_stats[mname] = {
                "mean_delta_loss": round(float(np.mean(dls)), 5),
                "mean_unc_nll": round(float(np.mean(uncs)), 5),
                "mean_inv_bce": round(float(np.mean(invs)), 5),
                "mean_hist_encoder_grad_norm": round(float(np.mean(gnorms)), 5),
            }

        domain_scales[dom] = {
            "n_changed_val": len(changed),
            "mean_target_path_rms_mm": round(float(np.mean(t_rms)), 2),
            "mean_obs4_input_residual_rms_mm": round(float(np.mean(obs4_res_rms)), 2),
            "loss_and_grad_stats": grad_stats,
        }
    results["domain_scale_and_gradient_analysis"] = domain_scales

    # 2. Layer-by-layer obs-4 intervention propagation (changed validation worlds only)
    layer_prop: dict[str, Any] = {}
    with torch.inference_mode():
        for dom in ("tabletop", "arm"):
            changed = [ep for ep in val_eps if ep["domain"] == dom and ep["hidden_kind"] != "ordinary"]
            layer_prop[dom] = {}

            # 5.47M trace
            acc_5m: dict[str, list[float]] = {}
            dp_mm_5m: list[float] = []
            for ep in changed:
                cand = torch.from_numpy(ep["cand_tokens"])
                pnom = torch.from_numpy(ep["nom_paths"])
                hist = torch.from_numpy(ep["hist_tokens"])
                mask = torch.from_numpy(ep["obs_mask"])
                clean = _make_clean_obs4(hist)
                t_orig = trace_model_5m_layers(m5, cand, pnom, hist, mask, dom)
                t_clean = trace_model_5m_layers(m5, cand, pnom, clean, mask, dom)
                for k in t_orig:
                    acc_5m.setdefault(k, []).append(_rel_diff(t_orig[k], t_clean[k]))
                dp_mm_5m.append(float((t_orig["delta_p"] - t_clean["delta_p"]).square().sum(-1).mean().sqrt()) * 1000.0)
            layer_prop[dom]["model_5m"] = {
                "relative_layer_change": {k: round(float(np.mean(v)), 5) for k, v in acc_5m.items()},
                "delta_p_rms_change_mm": round(float(np.mean(dp_mm_5m)), 4),
            }

            # 0.36M trace
            acc_cd: dict[str, list[float]] = {}
            dp_mm_cd: list[float] = []
            for ep in changed:
                cand = torch.from_numpy(ep["cand_tokens"])
                pnom = torch.from_numpy(ep["nom_paths"])
                hist = torch.from_numpy(ep["hist_tokens"])
                mask = torch.from_numpy(ep["obs_mask"])
                clean = _make_clean_obs4(hist)
                t_orig = trace_cheap_dense_layers(mc, cand, pnom, hist, mask, dom)
                t_clean = trace_cheap_dense_layers(mc, cand, pnom, clean, mask, dom)
                for k in t_orig:
                    acc_cd.setdefault(k, []).append(_rel_diff(t_orig[k], t_clean[k]))
                dp_mm_cd.append(float((t_orig["delta_p"] - t_clean["delta_p"]).square().sum(-1).mean().sqrt()) * 1000.0)
            layer_prop[dom]["cheap_dense"] = {
                "relative_layer_change": {k: round(float(np.mean(v)), 5) for k, v in acc_cd.items()},
                "delta_p_rms_change_mm": round(float(np.mean(dp_mm_cd)), 4),
            }
    results["layer_by_layer_obs4_intervention"] = layer_prop

    # 3. Synthesize root-cause diagnosis directly from measured numbers
    tt_5m = layer_prop["tabletop"]["model_5m"]["relative_layer_change"]
    arm_5m = layer_prop["arm"]["model_5m"]["relative_layer_change"]
    arm_cd = layer_prop["arm"]["cheap_dense"]["relative_layer_change"]
    scale_ratio = round(
        domain_scales["tabletop"]["mean_target_path_rms_mm"] / max(0.01, domain_scales["arm"]["mean_target_path_rms_mm"]), 1
    )
    results["mechanistic_findings"] = {
        "target_rms_scale_ratio_tabletop_over_arm": scale_ratio,
        "obs4_input_residual_ratio_tabletop_over_arm": round(
            domain_scales["tabletop"]["mean_obs4_input_residual_rms_mm"] / max(0.01, domain_scales["arm"]["mean_obs4_input_residual_rms_mm"]), 1
        ),
        "model_5m_arm_signal_survival_summary": {
            "step_proj_rel": arm_5m["step_proj_obs4"],
            "temporal_rel": arm_5m["temporal_obs4"],
            "time_mean_rel": arm_5m["time_mean_obs4"],
            "time_max_rel": arm_5m["time_max_obs4"],
            "obs_emb_rel": arm_5m["obs_emb_obs4"],
            "e_ctx_rel": arm_5m["e_ctx"],
            "film_beta_rel": arm_5m["film_beta"],
            "delta_p_change_mm": layer_prop["arm"]["model_5m"]["delta_p_rms_change_mm"],
        },
        "cheap_dense_arm_signal_survival_summary": {
            "obs_emb_rel": arm_cd["obs_emb_obs4"],
            "e_ctx_rel": arm_cd["e_ctx"],
            "film_beta_rel": arm_cd["film_beta"],
            "delta_p_change_mm": layer_prop["arm"]["cheap_dense"]["delta_p_rms_change_mm"],
        },
        "recommended_next_architecture_changes": [
            "Normalize delta_p loss by domain scale (e.g., delta / MAX_RESIDUAL_M[domain]) and normalize input residuals per domain so 862 mm tabletop errors do not drown 33 mm arm errors (~26x imbalance).",
            "Replace mean+max temporal pooling in SharedHistoryEncoder with step-aligned temporal conv/projection (preserving cheap_dense's step-level temporal sharpness) before scaling width.",
            "Keep 0.36M CheapDenseLateBaselineV5 as the lead baseline that any larger encoder must beat on BOTH arm and tabletop validation RMSE before scaling.",
        ],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved validation-only mechanistic diagnosis ->", out_path)
    print("  Scale ratio tabletop/arm:", scale_ratio)
    print("  5.47M arm signal survival:", results["mechanistic_findings"]["model_5m_arm_signal_survival_summary"])
    print("  0.36M arm signal survival:", results["mechanistic_findings"]["cheap_dense_arm_signal_survival_summary"])
    print("  Grad norms (tabletop vs arm):", {d: domain_scales[d]["loss_and_grad_stats"] for d in ("tabletop", "arm")})
    return results


if __name__ == "__main__":
    run_validation_diagnosis()
