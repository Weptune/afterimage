"""Gate B1 Training Pipeline: Learnability Check & 6-Model Matched Counterfactual World Model Suite.

Trains on cached frozen-DINOv2-Small splits (`runs/gate-b1/data/train.pt`, `val.pt`) with
100% matched data, supervision, heads, losses, optimizer, and epoch budget across all models:
  - `dense_mem`, `dense_nomem`, `persistent_mem`, `strict_mem`, `persistent_nomem`, `active_only_mem`
  - Plus `frozen_visual_probe` (fitted STRICTLY on training ground-truth terminal DINOv2 frames `Z_true(H)`)
  - Plus `action_only_gru` baseline (zero visual input)

All models train end-to-end 100% autoregressively through the full episode (Push -> Silent Delay -> Shot -> Reveal)
with visual-only outcome heads (`VisualOutcomeHead(Z_hat(H))`, zero side-channel skip from `M_branch`).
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
import torch.nn as nn
import torch.nn.functional as F

from afterimage_wm.models_gate_b1 import (
    ALL_MODEL_SPECS,
    ActionOnlyBaseline,
    AfterimageWorldModel,
    FrozenDINOVisualProbe,
)

DATA_DIR = Path("runs/gate-b1/data")
CKPT_DIR = Path("runs/gate-b1/ckpts")


def load_split(name: str) -> dict:
    return torch.load(DATA_DIR / f"{name}.pt", map_location="cpu", weights_only=False)


def _get_pair_tensors(split_data: dict, pair: dict, dev: torch.device) -> dict:
    z_all = split_data["z_tokens_f16"]
    zs, acts, y_col, y_exit, y_xy = [], [], [], [], []
    for br in pair["branches"]:
        s0, s1 = br["frame_slice"]
        zs.append(z_all[s0:s1].float())
        acts.append(torch.from_numpy(br["actions"]).float())
        y_col.append(float(br["phase3_collision"]))
        y_exit.append(float(br["exited_far_side"]))
        y_xy.append(br["final_target_rel_xy"])
    return {
        "kind": pair["kind"],
        "delay": int(pair["delay"]),
        "pair_id": int(pair["pair_id"]),
        "home_xy": torch.tensor(pair["home_xy"], dtype=torch.float32, device=dev),
        "arch_mask": torch.from_numpy(pair["arch_patch_mask"]).to(dev),  # (196,)
        "z": torch.stack(zs, dim=0).to(dev),           # (2, H+1, 196, 384)
        "acts": torch.stack(acts, dim=0).to(dev),      # (2, H, 2)
        "y_col": torch.tensor(y_col, dtype=torch.float32, device=dev),
        "y_exit": torch.tensor(y_exit, dtype=torch.float32, device=dev),
        "y_xy": torch.tensor(y_xy, dtype=torch.float32, device=dev),
    }


def train_frozen_visual_probe(tr_data: dict, va_data: dict, dev: torch.device, seed: int = 1729) -> dict:
    """Fit an independent visual-only readout STRICTLY on training ground-truth DINOv2 frames Z_true(H)."""
    torch.manual_seed(seed)
    probe = FrozenDINOVisualProbe().to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-3)

    def _collect(sd: dict):
        xs, yc, ye, yx = [], [], [], []
        z_all = sd["z_tokens_f16"]
        for p in sd["pairs"]:
            for br in p["branches"]:
                s0, s1 = br["frame_slice"]
                xs.append(z_all[s1 - 1].float())
                yc.append(float(br["phase3_collision"]))
                ye.append(float(br["exited_far_side"]))
                yx.append(br["final_target_rel_xy"])
        return (
            torch.stack(xs, 0),
            torch.tensor(yc, dtype=torch.float32),
            torch.tensor(ye, dtype=torch.float32),
            torch.tensor(yx, dtype=torch.float32),
        )

    x_tr, yc_tr, ye_tr, yx_tr = _collect(tr_data)
    x_va, yc_va, ye_va, yx_va = _collect(va_data)
    rng = np.random.default_rng(seed)

    probe.train()
    for ep in range(35):
        perm = rng.permutation(len(x_tr))
        for i in range(0, len(x_tr), 32):
            idx = perm[i : i + 32]
            opt.zero_grad(set_to_none=True)
            out = probe(x_tr[idx].to(dev))
            yc = yc_tr[idx].to(dev); ye = ye_tr[idx].to(dev); yx = yx_tr[idx].to(dev)
            loss = F.binary_cross_entropy_with_logits(out["collision_logit"], yc)
            loss = loss + F.binary_cross_entropy_with_logits(out["exit_logit"], ye)
            mask = ye > 0.5
            if mask.any():
                loss = loss + 5.0 * F.smooth_l1_loss(out["exit_rel_xy"][mask], yx[mask], beta=0.05)
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        vo = probe(x_va.to(dev))
        col_acc = float(((vo["collision_logit"] > 0).float().cpu() == yc_va).float().mean().item())
        mask = ye_va > 0.5
        xy_mae = float((vo["exit_rel_xy"].cpu()[mask] - yx_va[mask]).abs().mean().item())

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(probe.state_dict(), CKPT_DIR / "frozen_visual_probe.pt")
    info = {"val_gt_collision_acc": round(col_acc, 4), "val_gt_exit_xy_mae": round(xy_mae, 4)}
    print(f"[Probe] Ground-truth DINOv2 visual probe: {info}")
    return info


def train_action_only_baseline(tr_data: dict, va_data: dict, dev: torch.device, seed: int = 1729) -> dict:
    """Train Action-Only GRU baseline (zero visual input!) on exact same training pairs."""
    torch.manual_seed(seed)
    net = ActionOnlyBaseline(hidden=128).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    pairs = tr_data["pairs"]

    net.train()
    for ep in range(35):
        perm = rng.permutation(len(pairs))
        for pi in perm:
            p = pairs[int(pi)]
            acts = torch.stack([torch.from_numpy(br["actions"]).float() for br in p["branches"]], 0).to(dev)
            a_init = torch.tensor(p["home_xy"], dtype=torch.float32, device=dev)[None].expand(2, -1)
            yc = torch.tensor([float(br["phase3_collision"]) for br in p["branches"]], device=dev)
            ye = torch.tensor([float(br["exited_far_side"]) for br in p["branches"]], device=dev)
            yx = torch.tensor([br["final_target_rel_xy"] for br in p["branches"]], dtype=torch.float32, device=dev)
            opt.zero_grad(set_to_none=True)
            out = net(acts, a_init)
            loss = F.binary_cross_entropy_with_logits(out["collision_logit"], yc)
            loss = loss + F.binary_cross_entropy_with_logits(out["exit_logit"], ye)
            mask = ye > 0.5
            if mask.any():
                loss = loss + 5.0 * F.smooth_l1_loss(out["exit_rel_xy"][mask], yx[mask], beta=0.05)
            loss.backward()
            opt.step()

    net.eval()
    va_t2_ok, va_t2_n, va_t1_ok, va_t1_n = 0, 0, 0, 0
    with torch.no_grad():
        for p in va_data["pairs"]:
            acts = torch.stack([torch.from_numpy(br["actions"]).float() for br in p["branches"]], 0).to(dev)
            a_init = torch.tensor(p["home_xy"], dtype=torch.float32, device=dev)[None].expand(2, -1)
            yc = torch.tensor([float(br["phase3_collision"]) for br in p["branches"]], device=dev)
            pred = (net(acts, a_init)["collision_logit"] > 0).float()
            ok = int((pred == yc).sum().item())
            if p["kind"] == "t2_fork":
                va_t2_ok += ok; va_t2_n += 2
            else:
                va_t1_ok += ok; va_t1_n += 2

    torch.save(net.state_dict(), CKPT_DIR / "action_only_gru.pt")
    info = {
        "val_t2_acc": round(va_t2_ok / max(1, va_t2_n), 4),
        "val_t1_matched_action_acc": round(va_t1_ok / max(1, va_t1_n), 4),
    }
    print(f"[ActionOnly] Baseline: {info}")
    return info


def _collate_pair_group(split_data: dict, pairs_list: list[dict], dev: torch.device) -> dict:
    """Collate `P` pairs sharing the same `(kind, delay)` into a single GPU batch of `B = 2*P` episodes."""
    z_all = split_data["z_tokens_f16"]
    zs, acts, y_col, y_exit, y_xy, homes, masks = [], [], [], [], [], [], []
    for pair in pairs_list:
        h_xy = pair["home_xy"]
        am = pair["arch_patch_mask"]
        for br in pair["branches"]:
            s0, s1 = br["frame_slice"]
            zs.append(z_all[s0:s1].float())
            acts.append(torch.from_numpy(br["actions"]).float())
            y_col.append(float(br["phase3_collision"]))
            y_exit.append(float(br["exited_far_side"]))
            y_xy.append(br["final_target_rel_xy"])
            homes.append(h_xy)
            masks.append(am)
    return {
        "n_groups": len(pairs_list),
        "kind": pairs_list[0]["kind"],
        "delay": int(pairs_list[0]["delay"]),
        "homes": torch.tensor(homes, dtype=torch.float32, device=dev),        # (2P, 2)
        "arch_mask": torch.from_numpy(np.asarray(masks)).to(dev),             # (2P, 196)
        "z": torch.stack(zs, dim=0).to(dev),                                  # (2P, H+1, 196, 384)
        "acts": torch.stack(acts, dim=0).to(dev),                             # (2P, H, 2)
        "y_col": torch.tensor(y_col, dtype=torch.float32, device=dev),
        "y_exit": torch.tensor(y_exit, dtype=torch.float32, device=dev),
        "y_xy": torch.tensor(y_xy, dtype=torch.float32, device=dev),
    }


def compute_group_step(
    model: AfterimageWorldModel,
    batch: dict,
    use_mean_ref: bool,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, dict]:
    """Run `P` paired episodes (`B = 2*P`) 100% autoregressively using fused SDPA and compute matched losses."""
    P = batch["n_groups"]
    z = batch["z"]              # (2P, H+1, 196, 384)
    acts = batch["acts"]        # (2P, H, 2)
    homes = batch["homes"]      # (2P, 2)
    delay = batch["delay"]
    kind = batch["kind"]
    arch_mask = batch["arch_mask"]

    with torch.amp.autocast("cuda", dtype=dtype, enabled=(z.device.type == "cuda")):
        if kind == "t2_fork":
            m_obs = model.observe_prefix(z[:, 0:1], homes[:, None, :])
            z_start = z[:, 0]
            a_init = homes
            acts_rem = acts
            z_tgt = z[:, 1:]
            cut_step = 6 + delay
        else:
            a_obs = torch.cat([homes[:, None, :], acts[:, :6]], dim=1)
            m_obs = model.observe_prefix(z[:, :7], a_obs)
            z_start = z[:, 6]
            a_init = acts[:, 5]
            acts_rem = acts[:, 6:]
            z_tgt = z[:, 7:]
            cut_step = delay

        if model.spec.sparse_mode != "dense":
            if use_mean_ref:
                ref_acts = acts_rem.view(P, 2, -1, 2).mean(dim=1)  # (P, H_rem, 2)
            else:
                ref_acts = homes[0::2, None, :].expand(P, acts_rem.shape[1], 2)
        else:
            ref_acts = None

        out = model.rollout_counterfactual(
            z_start=z_start,
            m_obs=m_obs,
            actions=acts_rem,
            a_init=a_init,
            ref_actions=ref_acts,
            n_groups=P,
            cut_step=cut_step,
            intervention="none",
            arch_mask=arch_mask,
            return_all_z=True,
            return_telemetry=False,
            return_write_gates=True,
        )

        z_hat = out["z_seq"]  # (2P, H_rem, 196, 384)
        # Motion-weighted autoregressive latent MSE (highlights moving target puck & pusher above static background)
        z_prev_tgt = torch.cat([z_start[:, None], z_tgt[:, :-1]], dim=1)
        mot = (z_tgt - z_prev_tgt).pow(2).mean(dim=-1)  # (2P, H_rem, 196)
        w_mot = 1.0 + 3.0 * (mot / (mot.mean(dim=-1, keepdim=True) + 1e-4)).clamp(max=5.0)
        l_z_all = ((z_hat - z_tgt).pow(2).mean(dim=-1) * w_mot).mean()

        # Counterfactual exit-patch weight at final 3 reveal frames (per pair!)
        zt_p = z_tgt[:, -3:].view(P, 2, 3, 196, 384)
        sib_diff = (zt_p[:, 0] - zt_p[:, 1]).pow(2).mean(dim=-1)  # (P, 3, 196)
        w_cf = 1.0 + 5.0 * (sib_diff / (sib_diff.mean(dim=-1, keepdim=True) + 1e-4)).clamp(max=8.0)
        err_rev = (z_hat[:, -3:] - z_tgt[:, -3:]).pow(2).mean(dim=-1).view(P, 2, 3, 196)
        l_z_rev = (err_rev * w_cf[:, None]).mean()

        oh = out["outcomes"]
        l_col = F.binary_cross_entropy_with_logits(oh["collision_logit"], batch["y_col"])
        l_exit = F.binary_cross_entropy_with_logits(oh["exit_logit"], batch["y_exit"])
        mask_ex = batch["y_exit"] > 0.5
        l_xy = F.smooth_l1_loss(oh["exit_rel_xy"][mask_ex], batch["y_xy"][mask_ex], beta=0.04) if mask_ex.any() else z_hat.new_tensor(0.0)

        # Silent-delay visual fidelity term: during the silent delay, true simulator frames are bit-exact identical
        # across siblings, so faithful visual imagination should not smuggle hidden state as visible drift in Z_hat!
        if kind == "t2_fork":
            l_z_delay = F.mse_loss(z_hat[:, 5 : 6 + delay], z_tgt[:, 5 : 6 + delay])
        else:
            l_z_delay = F.mse_loss(z_hat[:, :delay], z_tgt[:, :delay])

        loss = 1.0 * l_z_all + 2.0 * l_z_delay + 2.5 * l_z_rev + 3.0 * l_col + 1.5 * l_exit + 6.0 * l_xy

        if out["router_scores"] is not None:
            with torch.no_grad():
                g_idx = torch.arange(0, 2 * P, 2, device=z.device)
                z_r = z_start[g_idx].clone()
                m_r = m_obs[g_idx].clone() if (model.spec.use_memory and m_obs is not None) else None
                a_rp = a_init[g_idx].clone()
                z_r_list = []
                for t in range(acts_rem.shape[1]):
                    a_rt = ref_acts[:, t]
                    z_r, m_r, _, _ = model._dense_step(z_r, a_rt, a_rp, m_r, save_kv=False, return_telemetry=False)
                    a_rp = a_rt
                    z_r_list.append(z_r)
                z_r_seq = torch.stack(z_r_list, dim=1).repeat_interleave(2, dim=0)  # (2P, H_rem, 196, 384)
                tgt_res = torch.log1p((z_tgt - z_r_seq).pow(2).sum(dim=-1))
            loss = loss + 0.4 * F.mse_loss(out["router_scores"], tgt_res)

    preds = (oh["collision_logit"].detach() > 0).float().view(P, 2)
    yc = batch["y_col"].view(P, 2)
    pair_both = int((preds == yc).all(dim=1).sum().item())
    col_ok = int((preds == yc).sum().item())
    xy_err = float((oh["exit_rel_xy"].detach()[mask_ex] - batch["y_xy"][mask_ex]).abs().mean().item()) if mask_ex.any() else 0.0
    metrics = {
        "loss": float(loss.detach().item()) * P,
        "z_mse": float(l_z_all.detach().item()) * P,
        "col_ok": col_ok,
        "pair_both": pair_both,
        "xy_mae": xy_err * P,
        "n_pairs": P,
    }
    return loss, metrics


def _make_grouped_batches(pairs: list[dict], batch_pairs: int, rng: np.random.Generator) -> list[list[dict]]:
    buckets: dict[tuple[str, int], list[dict]] = {}
    for p in pairs:
        buckets.setdefault((p["kind"], int(p["delay"])), []).append(p)
    batches = []
    for blist in buckets.values():
        perm = rng.permutation(len(blist))
        for i in range(0, len(blist), batch_pairs):
            batches.append([blist[int(j)] for j in perm[i : i + batch_pairs]])
    order = rng.permutation(len(batches))
    return [batches[int(i)] for i in order]


def train_one_model(
    model_name: str,
    tr_data: dict,
    va_data: dict,
    dev: torch.device,
    epochs: int = 24,
    seed: int = 1729,
    batch_pairs: int = 6,
) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = ALL_MODEL_SPECS[model_name]
    model = AfterimageWorldModel(spec).to(dev)
    # Warm-start visual outcome head identically across ALL models from train-only frozen DINOv2 probe!
    probe_ckpt = CKPT_DIR / "frozen_visual_probe.pt"
    if probe_ckpt.exists():
        p_sd = torch.load(probe_ckpt, map_location=dev, weights_only=True)
        head_sd = {k.replace("head.", ""): v for k, v in p_sd.items() if k.startswith("head.")}
        model.outcome_head.load_state_dict(head_sd)

    n_params = sum(p.numel() for p in model.parameters())
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    head_params = list(model.outcome_head.parameters())
    head_ids = {id(p) for p in head_params}
    main_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": 5e-4, "weight_decay": 1e-2},
        {"params": head_params, "lr": 5e-5, "weight_decay": 1e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    tr_pairs = tr_data["pairs"]
    tr_refs = tr_data.get("refs", [])
    va_pairs = va_data["pairs"]
    va_batches = _make_grouped_batches(va_pairs, batch_pairs=4, rng=np.random.default_rng(0))
    rng = np.random.default_rng(seed)

    # Stage 0: Fast 4-epoch 1-step teacher-forced visual dynamics warmup (identical for all 6 models!)
    # Keeps DINOv2 transitions strictly on-manifold before full 21-step autoregressive unroll!
    model.train()
    z_all_tr = tr_data["z_tokens_f16"]
    warmup_opt = torch.optim.AdamW(main_params, lr=8e-4, weight_decay=1e-2)
    step_triples = []
    for p in tr_pairs:
        h_xy = p["home_xy"]
        for br in p["branches"]:
            s0, s1 = br["frame_slice"]
            acts_b = br["actions"]
            for t in range(len(acts_b)):
                a_prev = h_xy if t == 0 else acts_b[t - 1].tolist()
                step_triples.append((s0 + t, s0 + t + 1, acts_b[t].tolist(), a_prev))
    for wep in range(4):
        wperm = rng.permutation(len(step_triples))
        w_loss_s, w_cnt = 0.0, 0
        for i in range(0, len(wperm), 64):
            idx = wperm[i : i + 64]
            z_in = torch.stack([z_all_tr[step_triples[int(j)][0]].float() for j in idx], 0).to(dev)
            z_out = torch.stack([z_all_tr[step_triples[int(j)][1]].float() for j in idx], 0).to(dev)
            a_t = torch.tensor([step_triples[int(j)][2] for j in idx], dtype=torch.float32, device=dev)
            a_p = torch.tensor([step_triples[int(j)][3] for j in idx], dtype=torch.float32, device=dev)
            warmup_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                m0 = model.init_obs_memory(len(idx), dev)
                z_pred, _, _, _ = model._dense_step(z_in, a_t, a_p, m0, save_kv=False, return_telemetry=False)
                mot = (z_out - z_in).pow(2).mean(dim=-1)
                wm = 1.0 + 3.0 * (mot / (mot.mean(dim=-1, keepdim=True) + 1e-4)).clamp(max=5.0)
                wl = ((z_pred - z_out).pow(2).mean(dim=-1) * wm).mean()
            wl.backward()
            torch.nn.utils.clip_grad_norm_(main_params, 1.0)
            warmup_opt.step()
            w_loss_s += float(wl.detach().item()); w_cnt += 1
        print(f"  [warmup {wep+1}/4] 1-step visual MSE={w_loss_s/max(1,w_cnt):.4f} ({time.time()-t0:.1f}s)", flush=True)
    del warmup_opt, step_triples

    best_score = -1.0
    best_state = None
    history = []

    print(f"\n=== Training {model_name} ({n_params/1e6:.2f}M params, mode={spec.sparse_mode}, mem={spec.use_memory}, k={spec.k_active}, epochs={epochs}, dtype={dtype}) ===", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        ep_batches = _make_grouped_batches(tr_pairs, batch_pairs=batch_pairs, rng=rng)
        ep_loss, ep_both, ep_np = 0.0, 0, 0

        for idx_i, plist in enumerate(ep_batches):
            opt.zero_grad(set_to_none=True)
            batch = _collate_pair_group(tr_data, plist, dev)
            use_mean_ref = bool((idx_i + ep) % 2 == 1)
            loss, m = compute_group_step(model, batch, use_mean_ref=use_mean_ref, dtype=dtype)
            loss.backward()
            ep_loss += m["loss"]; ep_both += m["pair_both"]; ep_np += m["n_pairs"]

            if spec.sparse_mode != "dense" and len(tr_refs) > 0 and (idx_i % 2 == 0):
                r_ep = tr_refs[int(rng.integers(0, len(tr_refs)))]
                s0, s1 = r_ep["frame_slice"]
                zr = tr_data["z_tokens_f16"][s0:s1].float().to(dev)[None]
                ar = torch.from_numpy(r_ep["actions"]).float().to(dev)[None]
                hr = torch.tensor(r_ep["home_xy"], dtype=torch.float32, device=dev)[None]
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                    m_r = model.observe_prefix(zr[:, 0:1], hr[:, None, :])
                    zc = zr[:, 0]; ap = hr; z_preds = []
                    for t in range(ar.shape[1]):
                        zc, m_r, _, _ = model._dense_step(zc, ar[:, t], ap, m_r, save_kv=False, return_telemetry=False)
                        ap = ar[:, t]; z_preds.append(zc)
                    l_ref = 0.5 * F.mse_loss(torch.stack(z_preds, dim=1), zr[:, 1:])
                l_ref.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()

        if ep % 2 == 0 or ep == epochs or ep == 1:
            model.eval()
            va_t2_both, va_t2_n, va_t1_both, va_t1_n, va_xy_s, va_zmse_s, va_np = 0, 0, 0, 0, 0.0, 0.0, 0
            with torch.no_grad():
                for plist in va_batches:
                    batch = _collate_pair_group(va_data, plist, dev)
                    _, m = compute_group_step(model, batch, use_mean_ref=False, dtype=dtype)
                    va_xy_s += m["xy_mae"]; va_zmse_s += m["z_mse"]; va_np += m["n_pairs"]
                    if batch["kind"] == "t2_fork":
                        va_t2_both += m["pair_both"]; va_t2_n += m["n_pairs"]
                    else:
                        va_t1_both += m["pair_both"]; va_t1_n += m["n_pairs"]
            t2_pair_acc = va_t2_both / max(1, va_t2_n)
            t1_pair_acc = va_t1_both / max(1, va_t1_n)
            zmse_avg = va_zmse_s / max(1, va_np)
            val_score = 0.65 * t2_pair_acc + 0.35 * t1_pair_acc - 0.1 * zmse_avg
            if val_score > best_score:
                best_score = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            rec = {
                "ep": ep,
                "tr_loss": round(ep_loss / max(1, ep_np), 4),
                "tr_pair_both": round(ep_both / max(1, ep_np), 4),
                "va_t2_pair_both": round(t2_pair_acc, 4),
                "va_t1_pair_both": round(t1_pair_acc, 4),
                "va_xy_mae": round(va_xy_s / max(1, va_np), 4),
                "va_z_mse": round(zmse_avg, 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  ep {ep:02d}/{epochs} | tr_loss={rec['tr_loss']:.4f} tr_both={rec['tr_pair_both']:.3f} | "
                f"va_T2_both={rec['va_t2_pair_both']:.3f} va_T1_both={rec['va_t1_pair_both']:.3f} "
                f"va_xy={rec['va_xy_mae']:.4f} va_zmse={rec['va_z_mse']:.4f} ({rec['elapsed_s']}s)",
                flush=True,
            )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{model_name}_s{seed}.pt"
    torch.save({"model_name": model_name, "seed": seed, "state_dict": best_state, "history": history}, ckpt_path)
    out_summary = {
        "model_name": model_name,
        "seed": seed,
        "n_params": n_params,
        "epochs": epochs,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val_score": round(best_score, 4),
        "last_val": history[-1],
        "ckpt_path": str(ckpt_path),
    }
    del model, best_state
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dense_mem", "persistent_mem"])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--skip-aux", action="store_true")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_data = load_split("train")
    va_data = load_split("val")

    log_path = CKPT_DIR / "train_log.json"
    if log_path.exists():
        train_log = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        train_log = {"models": {}}

    if not args.skip_aux:
        if "frozen_visual_probe" not in train_log:
            train_log["frozen_visual_probe"] = train_frozen_visual_probe(tr_data, va_data, dev, seed=args.seed)
        if "action_only_gru" not in train_log:
            train_log["action_only_gru"] = train_action_only_baseline(tr_data, va_data, dev, seed=args.seed)
        log_path.write_text(json.dumps(train_log, indent=2), encoding="utf-8")

    for mname in args.models:
        res = train_one_model(mname, tr_data, va_data, dev, epochs=args.epochs, seed=args.seed)
        train_log["models"][f"{mname}_s{args.seed}"] = res
        log_path.write_text(json.dumps(train_log, indent=2), encoding="utf-8")

    print("\n[Gate B1 Train] Finished requested models.")


if __name__ == "__main__":
    main()
