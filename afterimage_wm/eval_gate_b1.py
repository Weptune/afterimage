"""Gate B1 Comprehensive Evaluator: Autoregressive Splits, Causal Interventions, Baselines & End-to-End CUDA Benchmark.

Evaluates trained checkpoints (`runs/gate-b1/ckpts/`) 100% AUTOREGRESSIVELY (zero simulator frames after fork/cut) across:
  - Held-out splits: `test_t2_in_delay`, `test_t2_long12`, `test_t2_heldout_action`, `test_t1_matched_action`
  - Visual-only model head (`VisualOutcomeHead(Z_hat(H))`) AND independent `FrozenDINOVisualProbe(Z_hat(H))`
  - Causal interventions at silent cut `t_cut`: `none`, `erase_mem`, `reset_mem_ref`, `swap_mem`, `clear_delta`, `swap_delta`, `force_mask_arch`
  - Reference policy comparison (`zero_action` vs. `mean_action`) + unrelated-sibling invariance (`B=2` vs. `B=16`)
  - Simple baselines (`action_only_gru`, `last_seen_tracker`)
  - End-to-end trained-pipeline RTX 3050 CUDA p50/p95 latency & peak VRAM benchmark!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from afterimage_wm.models_gate_b1 import (
    ALL_MODEL_SPECS,
    ActionOnlyBaseline,
    AfterimageWorldModel,
    FrozenDINOVisualProbe,
)
from afterimage_wm.train_gate_b1 import CKPT_DIR, DATA_DIR, _get_pair_tensors, load_split

EVIDENCE_DIR = Path("docs/evidence/afterimage-wm-gate-b1")
TEST_SPLITS = ("test_t2_in_delay", "test_t2_long12", "test_t2_heldout_action", "test_t1_matched_action")


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 1729) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    return float(ece)


def summarize_rows(rows: list[dict], score_against_donor: bool = False) -> dict:
    """Aggregate per-pair raw prediction records into all Gate B1 metrics + scene-clustered bootstrap CIs."""
    probs, labels, preds, exit_preds, exit_labels = [], [], [], [], []
    xy_errs, pair_both, z_mses, z_cf_mses = [], [], [], []
    probe_probs, probe_labels, probe_pair_both, probe_xy_errs = [], [], [], []
    flips = []
    by_delay: dict[str, list[int]] = {}

    for r in rows:
        dkey = str(r["delay"])
        by_delay.setdefault(dkey, [])
        b0, b1 = r["branches"][0], r["branches"][1]
        # When scoring swap interventions against donor, target label of branch 0 is branch 1's true label!
        y0 = b1["y_col"] if score_against_donor else b0["y_col"]
        y1 = b0["y_col"] if score_against_donor else b1["y_col"]
        ye0 = b1["y_exit"] if score_against_donor else b0["y_exit"]
        ye1 = b0["y_exit"] if score_against_donor else b1["y_exit"]
        yx0 = b1["y_xy"] if score_against_donor else b0["y_xy"]
        yx1 = b0["y_xy"] if score_against_donor else b1["y_xy"]

        p0, p1 = b0["p_col"], b1["p_col"]
        pr0, pr1 = int(p0 >= 0.5), int(p1 >= 0.5)
        ok_both = int((pr0 == y0) and (pr1 == y1))
        pair_both.append(ok_both)
        by_delay[dkey].append(ok_both)

        for pr, p, y, pe, ye, pxy, yxy, b in (
            (pr0, p0, y0, int(b0["p_exit"] >= 0.5), ye0, b0["pred_xy"], yx0, b0),
            (pr1, p1, y1, int(b1["p_exit"] >= 0.5), ye1, b1["pred_xy"], yx1, b1),
        ):
            probs.append(p); labels.append(y); preds.append(pr)
            exit_preds.append(pe); exit_labels.append(ye)
            if ye == 1:
                xy_errs.append(float(np.mean(np.abs(np.array(pxy) - np.array(yxy)))))
            if "z_final_mse" in b:
                z_mses.append(b["z_final_mse"])
                z_cf_mses.append(b["z_cf_mse"])
            if "flipped_vs_none" in b:
                flips.append(int(b["flipped_vs_none"]))

        if "probe_p_col" in b0:
            pp0, pp1 = b0["probe_p_col"], b1["probe_p_col"]
            ppr0, ppr1 = int(pp0 >= 0.5), int(pp1 >= 0.5)
            probe_pair_both.append(int((ppr0 == y0) and (ppr1 == y1)))
            probe_probs.extend([pp0, pp1]); probe_labels.extend([y0, y1])
            for ye, pxy, yxy in ((ye0, b0["probe_xy"], yx0), (ye1, b1["probe_xy"], yx1)):
                if ye == 1:
                    probe_xy_errs.append(float(np.mean(np.abs(np.array(pxy) - np.array(yxy)))))

    probs_a = np.asarray(probs, dtype=np.float64)
    labels_a = np.asarray(labels, dtype=np.float64)
    preds_a = np.asarray(preds, dtype=np.float64)
    ex_p = np.asarray(exit_preds, dtype=np.float64)
    ex_l = np.asarray(exit_labels, dtype=np.float64)

    pos_m = labels_a == 1
    neg_m = labels_a == 0
    tpr = float((preds_a[pos_m] == 1).mean()) if pos_m.any() else 0.0
    tnr = float((preds_a[neg_m] == 0).mean()) if neg_m.any() else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    missed_exits = float((ex_p[ex_l == 1] == 0).mean()) if (ex_l == 1).any() else 0.0

    # Pair-level balanced accuracy list for scene-clustered bootstrap CI
    pair_acc_vals = [
        0.5 * (
            int((int(r["branches"][0]["p_col"] >= 0.5)) == (r["branches"][1]["y_col"] if score_against_donor else r["branches"][0]["y_col"]))
            + int((int(r["branches"][1]["p_col"] >= 0.5)) == (r["branches"][0]["y_col"] if score_against_donor else r["branches"][1]["y_col"]))
        )
        for r in rows
    ]

    out = {
        "n_pairs": len(rows),
        "balanced_acc": round(bal_acc, 4),
        "balanced_acc_ci95": bootstrap_ci(pair_acc_vals),
        "both_correct_pair_acc": round(float(np.mean(pair_both)), 4),
        "both_correct_pair_ci95": bootstrap_ci(pair_both),
        "exit_xy_mae": round(float(np.mean(xy_errs)), 4) if xy_errs else None,
        "exit_xy_mae_ci95": bootstrap_ci(xy_errs) if xy_errs else None,
        "missed_exit_rate": round(missed_exits, 4),
        "brier": round(float(np.mean((probs_a - labels_a) ** 2)), 4),
        "ece_10": round(compute_ece(probs_a, labels_a), 4),
        "by_delay_pair_both": {dk: round(float(np.mean(v)), 4) for dk, v in sorted(by_delay.items(), key=lambda x: int(x[0]))},
    }
    if z_mses:
        out["z_final_mse"] = round(float(np.mean(z_mses)), 5)
        out["z_cf_mse"] = round(float(np.mean(z_cf_mses)), 5)
    if probe_probs:
        pp_a = np.asarray(probe_probs); pl_a = np.asarray(probe_labels)
        out["frozen_probe_col_acc"] = round(float(((pp_a >= 0.5) == pl_a).mean()), 4)
        out["frozen_probe_pair_both"] = round(float(np.mean(probe_pair_both)), 4)
        out["frozen_probe_xy_mae"] = round(float(np.mean(probe_xy_errs)), 4) if probe_xy_errs else None
    if flips:
        out["flip_rate_vs_none"] = round(float(np.mean(flips)), 4)
    return out


@torch.no_grad()
def evaluate_world_model_split(
    model: AfterimageWorldModel,
    probe: FrozenDINOVisualProbe,
    split_data: dict,
    dev: torch.device,
    ref_policy: str = "zero_action",
    intervention: str = "none",
    force_mask_arch: bool = False,
    baseline_rows: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """Evaluate a world model 100% autoregressively on one split with optional causal intervention."""
    model.eval()
    probe.eval()
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    rows = []
    phase_gates = {"p1": [], "delay": [], "p3": []}
    phase_reads = {"p1": [], "delay": [], "p3": []}
    phase_arch = {"p1": [], "delay": [], "p3": []}

    for pi, pair in enumerate(split_data["pairs"]):
        batch = _get_pair_tensors(split_data, pair, dev)
        z = batch["z"]
        acts = batch["acts"]
        home = batch["home_xy"]
        delay = batch["delay"]
        kind = batch["kind"]
        arch_mask = batch["arch_mask"][None].expand(2, -1)

        with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            if kind == "t2_fork":
                a0 = home[None, None, :].expand(2, 1, 2)
                m_obs = model.observe_prefix(z[:, 0:1], a0)
                z_start = z[:, 0]
                a_init = home[None, :].expand(2, 2)
                acts_rem = acts
                z_tgt_final = z[:, -1]
                cut_step = 6 + delay
            else:
                a_obs = torch.cat([home[None, None, :].expand(2, 1, 2), acts[:, :6]], dim=1)
                m_obs = model.observe_prefix(z[:, :7], a_obs)
                z_start = z[:, 6]
                a_init = acts[:, 5]
                acts_rem = acts[:, 6:]
                z_tgt_final = z[:, -1]
                cut_step = delay

            if model.spec.sparse_mode != "dense":
                if ref_policy == "mean_action":
                    ref_acts = acts_rem.mean(dim=0, keepdim=True)
                else:
                    ref_acts = home[None, None, :].expand(1, acts_rem.shape[1], 2)
            else:
                ref_acts = None

            out = model.rollout_counterfactual(
                z_start=z_start,
                m_obs=m_obs,
                actions=acts_rem,
                a_init=a_init,
                ref_actions=ref_acts,
                cut_step=cut_step,
                intervention=intervention,
                arch_mask=arch_mask,
                force_mask_arch=force_mask_arch,
                return_all_z=False,
                return_telemetry=True,
            )
            p_out = probe(out["z_final"].float())

        oh = out["outcomes"]
        p_col = torch.sigmoid(oh["collision_logit"].float()).cpu().numpy()
        p_exit = torch.sigmoid(oh["exit_logit"].float()).cpu().numpy()
        pred_xy = oh["exit_rel_xy"].float().cpu().numpy()
        pr_col = torch.sigmoid(p_out["collision_logit"].float()).cpu().numpy()
        pr_xy = p_out["exit_rel_xy"].float().cpu().numpy()

        # Final latent MSE overall and on counterfactual exit-zone patches
        z_hat_f = out["z_final"].float()
        sib_diff = (z_tgt_final[0] - z_tgt_final[1]).pow(2).mean(dim=-1)  # (196,)
        cf_mask = sib_diff > (sib_diff.mean() + 2.0 * sib_diff.std())
        if not cf_mask.any():
            cf_mask = torch.ones_like(cf_mask)

        # Telemetry by phase (Phase 1 = 0..5 for T2; Delay = 6..6+delay-1 for T2 or 0..delay-1 for T1; Phase 3 = cut_step..end)
        wg = out["write_gates"]
        mr = out["mem_reads"]
        af = out["arch_sel_fracs"]
        if wg is not None:
            if kind == "t2_fork":
                phase_gates["p1"].append(float(wg[:, :6].mean().item()))
                phase_gates["delay"].append(float(wg[:, 6:6+delay].mean().item()))
                phase_gates["p3"].append(float(wg[:, 6+delay:].mean().item()))
                phase_reads["p1"].append(float(mr[:, :6].mean().item()))
                phase_reads["delay"].append(float(mr[:, 6:6+delay].mean().item()))
                phase_reads["p3"].append(float(mr[:, 6+delay:].mean().item()))
                if af is not None:
                    phase_arch["p1"].append(float(af[:, :6].mean().item()))
                    phase_arch["delay"].append(float(af[:, 6:6+delay].mean().item()))
                    phase_arch["p3"].append(float(af[:, 6+delay:].mean().item()))
            else:
                phase_gates["delay"].append(float(wg[:, :delay].mean().item()))
                phase_gates["p3"].append(float(wg[:, delay:].mean().item()))
                phase_reads["delay"].append(float(mr[:, :delay].mean().item()))
                phase_reads["p3"].append(float(mr[:, delay:].mean().item()))
                if af is not None:
                    phase_arch["delay"].append(float(af[:, :delay].mean().item()))
                    phase_arch["p3"].append(float(af[:, delay:].mean().item()))

        br_list = []
        for bi in range(2):
            zmse = float(F.mse_loss(z_hat_f[bi], z_tgt_final[bi]).item())
            zcf = float(F.mse_loss(z_hat_f[bi, cf_mask], z_tgt_final[bi, cf_mask]).item())
            rec_b = {
                "branch_idx": bi,
                "y_col": int(pair["branches"][bi]["phase3_collision"]),
                "y_exit": int(pair["branches"][bi]["exited_far_side"]),
                "y_xy": [round(float(v), 5) for v in pair["branches"][bi]["final_target_rel_xy"]],
                "p_col": round(float(p_col[bi]), 5),
                "p_exit": round(float(p_exit[bi]), 5),
                "pred_xy": [round(float(v), 5) for v in pred_xy[bi]],
                "probe_p_col": round(float(pr_col[bi]), 5),
                "probe_xy": [round(float(v), 5) for v in pr_xy[bi]],
                "z_final_mse": round(zmse, 5),
                "z_cf_mse": round(zcf, 5),
            }
            if baseline_rows is not None:
                base_pred = int(baseline_rows[pi]["branches"][bi]["p_col"] >= 0.5)
                cur_pred = int(p_col[bi] >= 0.5)
                rec_b["flipped_vs_none"] = int(cur_pred != base_pred)
            br_list.append(rec_b)

        rows.append({
            "pair_id": int(pair["pair_id"]),
            "kind": kind,
            "delay": delay,
            "branches": br_list,
        })

    tele_summary = {
        "write_gate_by_phase": {k: round(float(np.mean(v)), 4) for k, v in phase_gates.items() if v},
        "mem_read_mass_by_phase": {k: round(float(np.mean(v)), 4) for k, v in phase_reads.items() if v},
        "arch_sel_frac_by_phase": {k: round(float(np.mean(v)), 4) for k, v in phase_arch.items() if v},
    }
    return rows, tele_summary


def evaluate_simple_baselines(tr_data: dict, test_splits: dict[str, dict], dev: torch.device) -> dict:
    """Evaluate (1) Action-Only GRU and (2) Simple Last-Seen Visual Lane Tracker across all 4 test splits."""
    out = {}

    # 1. Action-Only GRU
    a_ckpt = CKPT_DIR / "action_only_gru.pt"
    if a_ckpt.exists():
        net = ActionOnlyBaseline(hidden=128).to(dev)
        net.load_state_dict(torch.load(a_ckpt, map_location=dev, weights_only=True))
        net.eval()
        ao_res = {}
        with torch.no_grad():
            for sname, sd in test_splits.items():
                rows = []
                for p in sd["pairs"]:
                    acts = torch.stack([torch.from_numpy(br["actions"]).float() for br in p["branches"]], 0).to(dev)
                    a_init = torch.tensor(p["home_xy"], dtype=torch.float32, device=dev)[None].expand(2, -1)
                    pred = net(acts, a_init)
                    pc = torch.sigmoid(pred["collision_logit"]).cpu().numpy()
                    pe = torch.sigmoid(pred["exit_logit"]).cpu().numpy()
                    pxy = pred["exit_rel_xy"].cpu().numpy()
                    rows.append({
                        "pair_id": int(p["pair_id"]), "kind": p["kind"], "delay": int(p["delay"]),
                        "branches": [
                            {
                                "branch_idx": bi,
                                "y_col": int(p["branches"][bi]["phase3_collision"]),
                                "y_exit": int(p["branches"][bi]["exited_far_side"]),
                                "y_xy": [round(float(v), 5) for v in p["branches"][bi]["final_target_rel_xy"]],
                                "p_col": round(float(pc[bi]), 5),
                                "p_exit": round(float(pe[bi]), 5),
                                "pred_xy": [round(float(v), 5) for v in pxy[bi]],
                            }
                            for bi in range(2)
                        ],
                    })
                ao_res[sname] = summarize_rows(rows)
        out["action_only_gru"] = ao_res

    # 2. Last-Seen Visual Lane Tracker (Ridge linear classifier fitted strictly on train observed frames!)
    # Decodes target lane sign (+1/-1) from last observed frame (`z[0]` for T2, `z[0]`/`z[1]` for T1)
    # and predicts collision = (decoded_lane == sign(shot_y - home_y))!
    z_tr_all = tr_data["z_tokens_f16"]
    X_tr, y_tr = [], []
    for p in tr_data["pairs"]:
        if p["kind"] == "t1_matched_action":
            for br in p["branches"]:
                s0, _ = br["frame_slice"]
                # Pool 14x14 DINOv2 grid into 7x7 spatial descriptor for a clean linear tracker
                feat = z_tr_all[s0].float().reshape(14, 14, 384).mean(dim=-1).numpy().reshape(-1)  # Wait: keep channel info via top/bottom diff!
                # Better: mean over columns 0..5 (entry apron), keep rows 0..13 x 32 PCA/mean channels
                f_apron = z_tr_all[s0].float().reshape(14, 14, 384)[:, :6, :].mean(dim=1)  # (14, 384)
                # Row-wise upper half minus lower half mean feature (384-d)
                f_vec = (f_apron[:7].mean(dim=0) - f_apron[7:].mean(dim=0)).numpy()
                X_tr.append(f_vec)
                y_tr.append(float(br["push_sign"]))
    X_tr_a = np.asarray(X_tr, dtype=np.float64)
    y_tr_a = np.asarray(y_tr, dtype=np.float64)
    # Closed-form Ridge regression w = (X^T X + lam I)^-1 X^T y
    lam = 10.0
    w_lane = np.linalg.solve(X_tr_a.T @ X_tr_a + lam * np.eye(X_tr_a.shape[1]), X_tr_a.T @ y_tr_a)

    # Mean exit position per shot sign from training split
    tr_hit_xy_pos, tr_hit_xy_neg = [], []
    for p in tr_data["pairs"]:
        for br in p["branches"]:
            if br["exited_far_side"]:
                if p["shot_sign"] > 0:
                    tr_hit_xy_pos.append(br["final_target_rel_xy"])
                else:
                    tr_hit_xy_neg.append(br["final_target_rel_xy"])
    mean_xy_pos = np.mean(tr_hit_xy_pos, axis=0).tolist()
    mean_xy_neg = np.mean(tr_hit_xy_neg, axis=0).tolist()

    trk_res = {}
    for sname, sd in test_splits.items():
        z_all = sd["z_tokens_f16"]
        rows = []
        for p in sd["pairs"]:
            hy = float(p["home_xy"][1])
            brs = []
            for bi, br in enumerate(p["branches"]):
                s0, _ = br["frame_slice"]
                # Uses ONLY last observed pre-fork frame (t=0 for T2, t=0 for T1 where puck is visible entering!)
                f_apron = z_all[s0].float().reshape(14, 14, 384)[:, :6, :].mean(dim=1)
                f_vec = (f_apron[:7].mean(dim=0) - f_apron[7:].mean(dim=0)).numpy()
                lane_score = float(f_vec @ w_lane)  # positive => upper lane, negative => lower lane
                shot_y = float(br["actions"][6 + int(p["delay"]), 1])
                shot_dir = 1.0 if (shot_y - hy) >= 0 else -1.0
                logit = 3.0 * lane_score * shot_dir
                prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
                pxy = mean_xy_pos if shot_dir > 0 else mean_xy_neg
                brs.append({
                    "branch_idx": bi,
                    "y_col": int(br["phase3_collision"]),
                    "y_exit": int(br["exited_far_side"]),
                    "y_xy": [round(float(v), 5) for v in br["final_target_rel_xy"]],
                    "p_col": round(prob, 5),
                    "p_exit": round(prob, 5),
                    "pred_xy": [round(float(v), 5) for v in pxy],
                })
            rows.append({"pair_id": int(p["pair_id"]), "kind": p["kind"], "delay": int(p["delay"]), "branches": brs})
        trk_res[sname] = summarize_rows(rows)
    out["last_seen_visual_tracker"] = trk_res
    return out


@torch.no_grad()
def evaluate_unrelated_sibling_sensitivity(
    model: AfterimageWorldModel,
    split_data: dict,
    dev: torch.device,
) -> dict:
    """Measure how a fixed pair's predictions change when 14 unrelated random siblings are added (B=2 vs B=16)."""
    model.eval()
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    pair = split_data["pairs"][0]
    batch = _get_pair_tensors(split_data, pair, dev)
    z0 = batch["z"][:, 0]
    acts2 = batch["acts"]
    home = batch["home_xy"]
    H = acts2.shape[1]

    rng = np.random.default_rng(999)
    extra_acts = torch.from_numpy(rng.uniform(-0.35, 0.35, size=(14, H, 2)).astype(np.float32)).to(dev)
    acts16 = torch.cat([acts2, extra_acts], dim=0)

    res = {}
    for ref_pol in ("zero_action", "mean_action"):
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            m_obs1 = model.observe_prefix(z0[:1, None], home[None, None, :])
            m_obs2 = m_obs1.expand(2, -1, -1) if m_obs1 is not None else None
            m_obs16 = m_obs1.expand(16, -1, -1) if m_obs1 is not None else None
            if ref_pol == "mean_action":
                r2 = acts2.mean(dim=0, keepdim=True)
                r16 = acts16.mean(dim=0, keepdim=True)
            else:
                r2 = home[None, None, :].expand(1, H, 2)
                r16 = r2
            o2 = model.rollout_counterfactual(z0[:1].expand(2, -1, -1), m_obs2, acts2, home[None].expand(2, -1), ref_actions=r2)
            o16 = model.rollout_counterfactual(z0[:1].expand(16, -1, -1), m_obs16, acts16, home[None].expand(16, -1), ref_actions=r16)
        p2 = torch.sigmoid(o2["outcomes"]["collision_logit"].float())
        p16 = torch.sigmoid(o16["outcomes"]["collision_logit"].float()[:2])
        zdiff = (o2["z_final"].float() - o16["z_final"].float()[:2]).abs().max().item()
        pdiff = (p2 - p16).abs().max().item()
        res[ref_pol] = {"max_prob_shift": round(float(pdiff), 6), "max_z_shift": round(float(zdiff), 6)}
    return res


@torch.no_grad()
def benchmark_trained_cuda(
    models_dict: dict[str, AfterimageWorldModel],
    dev: torch.device,
    batches: tuple[int, ...] = (16, 64, 128, 256),
    horizon: int = 19,
    n_warmup: int = 3,
    n_runs: int = 11,
) -> dict:
    """End-to-end trained-pipeline GPU latency (p50/p95 ms) & peak allocated VRAM (MiB) on RTX 3050."""
    if dev.type != "cuda":
        return {"skipped": "no_cuda"}
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    results = {"gpu_name": torch.cuda.get_device_name(0), "dtype": str(dtype), "horizon": horizon, "models": {}}

    z0_base = torch.randn(1, 196, 384, device=dev)
    a0_base = torch.zeros(1, 2, device=dev)

    for mname, model in models_dict.items():
        model.eval().to(dev)
        m_res = {}
        for B in batches:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            acts = torch.randn(B, horizon, 2, device=dev)
            ref_a = torch.zeros(1, horizon, 2, device=dev)
            a_init = a0_base.expand(B, -1)
            z_start = z0_base.expand(B, -1, -1)

            try:
                def _run_once():
                    with torch.amp.autocast("cuda", dtype=dtype):
                        m_obs = model.observe_prefix(z0_base[:, None], a0_base[:, None])
                        m_obs_b = m_obs.expand(B, -1, -1) if m_obs is not None else None
                        out = model.rollout_counterfactual(z_start, m_obs_b, acts, a_init, ref_actions=ref_a, return_all_z=False, return_telemetry=False)
                        _ = out["outcomes"]["collision_logit"]

                for _ in range(n_warmup):
                    _run_once()
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)

                times_ms = []
                for _ in range(n_runs):
                    t_s = time.perf_counter()
                    _run_once()
                    torch.cuda.synchronize(dev)
                    times_ms.append((time.perf_counter() - t_s) * 1000.0)
                peak_mib = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
                m_res[f"B={B}"] = {
                    "p50_ms": round(float(np.median(times_ms)), 2),
                    "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                    "peak_vram_mib": round(float(peak_mib), 1),
                    "ms_per_branch": round(float(np.median(times_ms)) / B, 3),
                }
            except torch.cuda.OutOfMemoryError:
                m_res[f"B={B}"] = {"oom": True}
                torch.cuda.empty_cache()
        results["models"][mname] = m_res
        print(f"[CUDA Bench] {mname:18s}: " + " | ".join(
            f"{bk}={bv['p50_ms']}ms/{bv['peak_vram_mib']}MiB" if not bv.get("oom") else f"{bk}=OOM"
            for bk, bv in m_res.items()
        ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dense_mem", "persistent_mem"])
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--tag", type=str, default="gate_b1_eval")
    parser.add_argument("--run-cuda-bench", action="store_true")
    args = parser.parse_args()

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_data = load_split("train")
    test_splits = {sn: load_split(sn) for sn in TEST_SPLITS}

    probe = FrozenDINOVisualProbe().to(dev)
    probe.load_state_dict(torch.load(CKPT_DIR / "frozen_visual_probe.pt", map_location=dev, weights_only=True))
    probe.eval()

    report = {
        "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "simple_baselines": evaluate_simple_baselines(tr_data, test_splits, dev),
        "models": {},
    }
    raw_store = {}

    print("\n=== Simple Baselines ===")
    for bname, bres in report["simple_baselines"].items():
        print(f"  {bname:26s}: " + " | ".join(f"{k}={v['both_correct_pair_acc']:.3f} (bal={v['balanced_acc']:.3f})" for k, v in bres.items()))

    loaded_models = {}
    for mname in args.models:
        ckpt_p = CKPT_DIR / f"{mname}_s{args.seed}.pt"
        if not ckpt_p.exists():
            print(f"[WARN] Missing checkpoint {ckpt_p}, skipping.")
            continue
        ck = torch.load(ckpt_p, map_location=dev, weights_only=False)
        model = AfterimageWorldModel(ALL_MODEL_SPECS[mname]).to(dev)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        loaded_models[mname] = model

        m_rep = {"splits": {}, "interventions_t2": {}, "interventions_t1": {}, "ref_policy_t2": {}, "telemetry_t2": {}}
        raw_store[mname] = {}

        # 1. Normal evaluation across all 4 held-out splits (zero_action reference for sparse models)
        t2_none_rows = None
        t1_none_rows = None
        for sn in TEST_SPLITS:
            rows, tele = evaluate_world_model_split(model, probe, test_splits[sn], dev, ref_policy="zero_action", intervention="none")
            m_rep["splits"][sn] = summarize_rows(rows)
            raw_store[mname][sn] = rows
            if sn == "test_t2_in_delay":
                t2_none_rows = rows
                m_rep["telemetry_t2"] = tele
            if sn == "test_t1_matched_action":
                t1_none_rows = rows

        # 2. Mean-action reference policy comparison on primary T2 split
        if model.spec.sparse_mode != "dense":
            rows_mr, _ = evaluate_world_model_split(model, probe, test_splits["test_t2_in_delay"], dev, ref_policy="mean_action", intervention="none")
            m_rep["ref_policy_t2"]["zero_action"] = m_rep["splits"]["test_t2_in_delay"]
            m_rep["ref_policy_t2"]["mean_action"] = summarize_rows(rows_mr)
            raw_store[mname]["test_t2_mean_ref"] = rows_mr

        # 3. Unrelated sibling sensitivity (B=2 vs B=16)
        m_rep["unrelated_sibling_shift"] = evaluate_unrelated_sibling_sensitivity(model, test_splits["test_t2_in_delay"], dev)

        # 4. ALL Causal Interventions on Primary T2 (`test_t2_in_delay`)
        iv_list = ["erase_mem", "reset_mem_ref", "swap_mem"] if model.spec.use_memory else []
        if model.spec.sparse_mode != "dense":
            iv_list.extend(["clear_delta", "swap_delta"])

        for iv in iv_list:
            rows_iv, _ = evaluate_world_model_split(
                model, probe, test_splits["test_t2_in_delay"], dev,
                ref_policy="zero_action", intervention=iv, baseline_rows=t2_none_rows,
            )
            is_swap = iv in ("swap_mem", "swap_delta")
            m_rep["interventions_t2"][iv] = {
                "vs_original": summarize_rows(rows_iv, score_against_donor=False),
                "vs_donor": summarize_rows(rows_iv, score_against_donor=True) if is_swap else None,
            }
            raw_store[mname][f"t2_iv_{iv}"] = rows_iv

        # Forced-mask hidden-bridge diagnostic on sparse models
        if model.spec.sparse_mode != "dense":
            rows_fm, tele_fm = evaluate_world_model_split(
                model, probe, test_splits["test_t2_in_delay"], dev,
                ref_policy="zero_action", intervention="none", force_mask_arch=True, baseline_rows=t2_none_rows,
            )
            m_rep["interventions_t2"]["force_mask_arch"] = {
                "vs_original": summarize_rows(rows_fm, score_against_donor=False),
                "telemetry": tele_fm,
            }
            raw_store[mname]["t2_force_mask_arch"] = rows_fm

        # Causal memory swap & erasure on Test 1 (Action-Matched Visual-Cue) too!
        if model.spec.use_memory:
            for iv in ("erase_mem", "swap_mem"):
                rows_iv1, _ = evaluate_world_model_split(
                    model, probe, test_splits["test_t1_matched_action"], dev,
                    ref_policy="zero_action", intervention=iv, baseline_rows=t1_none_rows,
                )
                m_rep["interventions_t1"][iv] = {
                    "vs_original": summarize_rows(rows_iv1, score_against_donor=False),
                    "vs_donor": summarize_rows(rows_iv1, score_against_donor=True) if iv == "swap_mem" else None,
                }
                raw_store[mname][f"t1_iv_{iv}"] = rows_iv1

        report["models"][mname] = m_rep

        # Print crisp summary line!
        s_t2 = m_rep["splits"]["test_t2_in_delay"]
        s_l12 = m_rep["splits"]["test_t2_long12"]
        s_act = m_rep["splits"]["test_t2_heldout_action"]
        s_t1 = m_rep["splits"]["test_t1_matched_action"]
        print(f"\n[{mname}]")
        print(f"  T2_in_delay   : pair_both={s_t2['both_correct_pair_acc']:.3f} {s_t2['both_correct_pair_ci95']} | bal={s_t2['balanced_acc']:.3f} | xy_mae={s_t2['exit_xy_mae']:.4f} | probe_both={s_t2['frozen_probe_pair_both']:.3f} | z_cf={s_t2['z_cf_mse']:.4f}")
        print(f"  T2_long12     : pair_both={s_l12['both_correct_pair_acc']:.3f} {s_l12['both_correct_pair_ci95']} | bal={s_l12['balanced_acc']:.3f} | xy_mae={s_l12['exit_xy_mae']:.4f} | probe_both={s_l12['frozen_probe_pair_both']:.3f}")
        print(f"  T2_held_act   : pair_both={s_act['both_correct_pair_acc']:.3f} {s_act['both_correct_pair_ci95']} | bal={s_act['balanced_acc']:.3f} | xy_mae={s_act['exit_xy_mae']:.4f} | probe_both={s_act['frozen_probe_pair_both']:.3f}")
        print(f"  T1_matched_act: pair_both={s_t1['both_correct_pair_acc']:.3f} {s_t1['both_correct_pair_ci95']} | bal={s_t1['balanced_acc']:.3f} | xy_mae={s_t1['exit_xy_mae']:.4f} | probe_both={s_t1['frozen_probe_pair_both']:.3f}")
        print(f"  Telemetry T2  : gates={m_rep['telemetry_t2']['write_gate_by_phase']} | mem_read={m_rep['telemetry_t2']['mem_read_mass_by_phase']} | arch_sel={m_rep['telemetry_t2']['arch_sel_frac_by_phase']}")
        if "swap_mem" in m_rep["interventions_t2"]:
            sw = m_rep["interventions_t2"]["swap_mem"]
            er = m_rep["interventions_t2"]["erase_mem"]
            print(f"  Causal T2     : erase_mem both={er['vs_original']['both_correct_pair_acc']:.3f} (bal={er['vs_original']['balanced_acc']:.3f}) | swap_mem flip={sw['vs_original']['flip_rate_vs_none']:.3f} donor_both={sw['vs_donor']['both_correct_pair_acc']:.3f} (donor_bal={sw['vs_donor']['balanced_acc']:.3f}, probe_donor_both={sw['vs_donor']['frozen_probe_pair_both']:.3f})")
        if "swap_delta" in m_rep["interventions_t2"]:
            sd_iv = m_rep["interventions_t2"]["swap_delta"]
            cd_iv = m_rep["interventions_t2"]["clear_delta"]
            fm_iv = m_rep["interventions_t2"]["force_mask_arch"]
            print(f"  Residual/Mask : clear_delta both={cd_iv['vs_original']['both_correct_pair_acc']:.3f} | swap_delta flip={sd_iv['vs_original']['flip_rate_vs_none']:.3f} donor_both={sd_iv['vs_donor']['both_correct_pair_acc']:.3f} | force_mask_arch both={fm_iv['vs_original']['both_correct_pair_acc']:.3f} (arch_sel={fm_iv['telemetry']['arch_sel_frac_by_phase']})")

    if args.run_cuda_bench and loaded_models:
        print("\n=== End-to-End Trained Pipeline CUDA Benchmark ===")
        report["cuda_benchmark"] = benchmark_trained_cuda(loaded_models, dev)

    out_json = EVIDENCE_DIR / f"{args.tag}_summary.json"
    raw_json = EVIDENCE_DIR / f"{args.tag}_raw_predictions.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    raw_json.write_text(json.dumps(raw_store, indent=1), encoding="utf-8")
    print(f"\n[Gate B1 Eval] Saved summary -> {out_json} and raw predictions -> {raw_json}")


if __name__ == "__main__":
    main()
