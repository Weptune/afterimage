"""Pass 3A: Exact paired checkpoint selection replay on original seeds 11, 22, 33.

Preserves identical training split (200 fit / 40 internal val), architecture, data,
learning schedule, and gradients per seed as f27b7ba, while recording at every epoch:
  - legacy_val_loss: v_traj + 0.03 * BCE(risk_logit, y_solver_fail)  [buggy f27b7ba rule]
  - fixed_traj_val_loss: v_traj                                      [fixed trajectory-only rule]
  - final55: epoch 55 final state

Saves all three selected checkpoints per seed in outputs_v2/checkpoints/ and evaluates
each on train (200 fit), dev_id (80), and dev_ood (80), reporting all30, peak errors,
t=0 anchor misses separately, and Platt-calibrated risk metrics (calibrated on `cal`).
"""
import hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import (
    FilmDynamicsNet,
    TrainNorm,
    count_parameters,
    fit_platt_1d,
    pack_torch_batch,
    pred_xy_to_uv,
)
from train_and_eval import (
    clustered_paired_ci,
    compute_risk_metrics,
    compute_trajectory_metrics,
    infer_neural,
    load_split,
)

DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs_v2")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 16), b""):
            h.update(ch)
    return h.hexdigest()


def t0_anchor_misses(uv_pred: np.ndarray, inp: dict, tgt: dict) -> dict:
    ok = inp["query_ok"]
    err0 = np.hypot(uv_pred[ok, 0, 0] - tgt["uv_true"][ok, 0, 0], uv_pred[ok, 0, 1] - tgt["uv_true"][ok, 0, 1]) / tgt["scale"][ok] * 1000.0
    return {"max_mm": round(float(err0.max()), 3), "med_mm": round(float(np.median(err0)), 3), "gt_30mm": int((err0 > 30.0).sum())}


def train_paired_seed(mode: str, seed: int, inp_tr: dict, tgt_tr: dict, norm: TrainNorm,
                      train_idx: np.ndarray, val_idx: np.ndarray, device: torch.device,
                      epochs: int = 55, batch_size: int = 48, lr: float = 1.5e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    net = FilmDynamicsNet(mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def get_targets(idx):
        vis = torch.tensor(tgt_tr["vis"][idx], dtype=torch.float32, device=device)
        res_y = torch.tensor(tgt_tr["res_xy_m"][idx], dtype=torch.float32, device=device)
        abs_y = torch.tensor(inp_tr["nom_xy"][idx] + tgt_tr["res_xy_m"][idx], dtype=torch.float32, device=device)
        cf = torch.tensor(inp_tr["contact_feats"][idx], dtype=torch.float32, device=device)
        near_contact = ((cf[:, :, 1] < 0.25) | (cf[:, :, 2] < 0.25)).float()
        post_contact = (cf[:, :, 0] > 0.5).float()
        w_t = vis * (1.0 + 1.5 * near_contact + 0.5 * post_contact)
        y_f1_fail = torch.tensor((~tgt_tr["film1_all30"][idx]).astype(np.float32), device=device)
        y_gain = torch.tensor(
            (tgt_tr["film2_all30"][idx].astype(np.float32) - tgt_tr["film1_all30"][idx].astype(np.float32)),
            device=device,
        )
        f1_err_m = torch.hypot(res_y[:, :, 0], res_y[:, :, 1])
        y_step_fail = (f1_err_m > 0.03).float()
        return vis, (res_y if mode == "physics_residual" else abs_y), w_t, y_f1_fail, y_step_fail, y_gain

    best_leg = {"loss": float("inf"), "epoch": 0, "state": None}
    best_fix = {"loss": float("inf"), "epoch": 0, "state": None}
    history = []
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 999)

    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(train_idx)
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            batch = pack_torch_batch(inp_tr, norm, b_idx, device)
            vis, y_pos, w_t, y_f1_fail, y_step_fail, y_gain = get_targets(b_idx)

            opt.zero_grad()
            out = net(batch)
            pred_xy = out["pred_xy"]
            y_pos_fit = torch.clamp(y_pos, -0.30, 0.30) if mode == "physics_residual" else y_pos

            elem = F.smooth_l1_loss(pred_xy, y_pos_fit, reduction="none", beta=0.015).mean(dim=-1)
            loss_traj = (elem * w_t).sum() / w_t.sum().clamp(min=1.0)
            step_dist = torch.sqrt(((pred_xy - y_pos_fit) ** 2).sum(dim=-1) + 1e-8) * vis
            topk_vals, _ = torch.topk(step_dist, k=16, dim=-1)
            loss_peak = F.smooth_l1_loss(topk_vals, torch.zeros_like(topk_vals), beta=0.015)
            d2 = pred_xy[:, 2:] - 2.0 * pred_xy[:, 1:-1] + pred_xy[:, :-2]
            loss_smooth = (d2 ** 2).mean()

            with torch.no_grad():
                own_dist = torch.sqrt(((pred_xy.detach() - y_pos) ** 2).sum(dim=-1) + 1e-8)
                own_peak = (own_dist * vis).max(dim=-1).values
                y_own_fail = (own_peak > 0.03).float()
                y_own_step = (own_dist > 0.03).float()
            y_rk_target = y_own_fail if ep > 10 else y_f1_fail
            y_st_target = y_own_step if ep > 10 else y_step_fail
            loss_risk = F.binary_cross_entropy_with_logits(out["risk_logit"], y_rk_target)
            step_bce = F.binary_cross_entropy_with_logits(out["step_risk_logit"], y_st_target, reduction="none")
            loss_step_risk = (step_bce * vis).sum() / vis.sum().clamp(min=1.0)
            loss_val = F.smooth_l1_loss(out["value_pred"], y_gain, beta=0.25)

            loss = loss_traj + 0.35 * loss_peak + 0.05 * loss_smooth + 0.04 * loss_risk + 0.02 * loss_step_risk + 0.03 * loss_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        # Internal validation: record BOTH legacy mixed-label loss AND fixed trajectory-only loss
        net.eval()
        with torch.no_grad():
            vb = pack_torch_batch(inp_tr, norm, val_idx, device)
            v_vis, v_ypos, v_wt, v_f1f, _, _ = get_targets(val_idx)
            vo = net(vb)
            v_ypos_fit = torch.clamp(v_ypos, -0.30, 0.30) if mode == "physics_residual" else v_ypos
            v_elem = F.smooth_l1_loss(vo["pred_xy"], v_ypos_fit, reduction="none", beta=0.015).mean(dim=-1)
            v_traj = float(((v_elem * v_wt).sum() / v_wt.sum().clamp(min=1.0)).item())
            v_rk_leg = float(F.binary_cross_entropy_with_logits(vo["risk_logit"], v_f1f).item())
            v_leg = v_traj + 0.03 * v_rk_leg

            # Also track val own-fail rate & all30 (internal val only!)
            v_uv = pred_xy_to_uv(vo["pred_xy"].cpu().numpy(), inp_tr, val_idx, mode)
            v_err = np.hypot(v_uv[:, :, 0] - tgt_tr["uv_true"][val_idx, :, 0], v_uv[:, :, 1] - tgt_tr["uv_true"][val_idx, :, 1]) / tgt_tr["scale"][val_idx][:, None]
            v_peaks = np.array([v_err[k, tgt_tr["vis"][val_idx[k]]].max() for k in range(len(val_idx))])
            v_all30 = float((v_peaks <= 0.03).mean())
            v_pk_med_mm = float(np.median(v_peaks) * 1000.0)

            history.append({
                "ep": ep, "v_traj": round(v_traj, 6), "v_leg": round(v_leg, 6),
                "v_rk_leg": round(v_rk_leg, 4), "v_all30": round(v_all30, 4), "v_pk_med_mm": round(v_pk_med_mm, 2),
            })
            if v_leg < best_leg["loss"]:
                best_leg = {"loss": v_leg, "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
            if v_traj < best_fix["loss"]:
                best_fix = {"loss": v_traj, "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}

    final_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    train_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
    return {
        "legacy": best_leg,
        "fixed_traj": best_fix,
        "final55": {"loss": history[-1]["v_traj"], "epoch": epochs, "state": final_state},
    }, {"history": history, "train_s": round(train_s, 2), "peak_vram_mb": round(peak_vram_mb, 1)}


def main():
    inp_tr, tgt_tr, _ = load_split(os.path.join(DATA_DIR, "train"))
    inp_cal, tgt_cal, _ = load_split(os.path.join(DATA_DIR, "cal"))
    inp_id, tgt_id, _ = load_split(os.path.join(DATA_DIR, "dev_id"))
    inp_ood, tgt_ood, _ = load_split(os.path.join(DATA_DIR, "dev_ood"))

    all_tr_courses = np.unique(inp_tr["course_idx"])
    shuffled_c = np.random.default_rng(2026).permutation(all_tr_courses)
    val_courses = set(shuffled_c[:max(16, len(all_tr_courses) // 6)].tolist())
    fit_tr_idx = np.flatnonzero(inp_tr["query_ok"] & (~np.isin(inp_tr["course_idx"], list(val_courses))))
    val_tr_idx = np.flatnonzero(inp_tr["query_ok"] & (np.isin(inp_tr["course_idx"], list(val_courses))))

    fit_tr_inp = {k: v[fit_tr_idx].copy() for k, v in inp_tr.items()}
    fit_tr_tgt = {k: v[fit_tr_idx].copy() for k, v in tgt_tr.items()}

    fit_mask_inp = {k: v for k, v in inp_tr.items()}
    fit_mask_inp["query_ok"] = np.zeros_like(inp_tr["query_ok"])
    fit_mask_inp["query_ok"][fit_tr_idx] = True
    norm = TrainNorm.fit(fit_mask_inp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [11, 22, 33]
    rules = ["legacy", "fixed_traj", "final55"]

    report = {"device": str(device), "seeds": seeds, "modes": {}}

    for mode in ("direct", "physics_residual"):
        report["modes"][mode] = {"per_seed": {}, "ensembles": {}}
        states_by_rule = {r: [] for r in rules}
        for sd in seeds:
            states, meta_run = train_paired_seed(mode, sd, inp_tr, tgt_tr, norm, fit_tr_idx, val_tr_idx, device, epochs=55)
            sd_out = {"train_s": meta_run["train_s"], "peak_vram_mb": meta_run["peak_vram_mb"], "rules": {}}
            for r in rules:
                ckpt_p = os.path.join(CKPT_DIR, f"{mode}_s{sd}_{r}.pt")
                torch.save({
                    "mode": mode, "seed": sd, "rule": r, "epoch": states[r]["epoch"],
                    "state_dict": states[r]["state"], "norm": norm.state_dict(),
                }, ckpt_p)
                net = FilmDynamicsNet(mode).to(device).eval()
                net.load_state_dict(states[r]["state"])
                states_by_rule[r].append(net)

                # Calibrate risk head on `cal` against own failures
                oc = infer_neural(net, inp_cal, norm, device)
                _, mc = compute_trajectory_metrics(oc["uv_pred"], inp_cal, tgt_cal)
                fail_cal = (~mc["all30"][inp_cal["query_ok"]]).astype(np.float32)
                cal_fn = fit_platt_1d(oc["risk_logits"][inp_cal["query_ok"]], fail_cal) if 0 < fail_cal.sum() < len(fail_cal) else (lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20))))

                evals = {}
                for sp, (ie, te) in [("train_fit", (fit_tr_inp, fit_tr_tgt)), ("dev_id", (inp_id, tgt_id)), ("dev_ood", (inp_ood, tgt_ood))]:
                    oe = infer_neural(net, ie, norm, device)
                    sm, dm = compute_trajectory_metrics(oe["uv_pred"], ie, te)
                    rk = compute_risk_metrics(cal_fn(oe["risk_logits"]), ~dm["all30"], ie["query_ok"])
                    evals[sp] = {
                        "all30": round(sm["all30_rate"], 4),
                        "correct": int(dm["all30"].sum()),
                        "total": int(len(dm["all30"])),
                        "peak_med_mm": round(sm["peak_med_mm"], 2),
                        "peak_p90_mm": round(sm["peak_p90_mm"], 2),
                        "t0_anchor": t0_anchor_misses(oe["uv_pred"], ie, te),
                        "auroc": round(rk["auroc"], 3) if np.isfinite(rk["auroc"]) else None,
                        "ece": round(rk["ece"], 3) if np.isfinite(rk["ece"]) else None,
                    }
                sd_out["rules"][r] = {"epoch": states[r]["epoch"], "val_loss": round(states[r]["loss"], 6), "sha256": sha256_file(ckpt_p)[:16], "evals": evals}
                print(
                    f"  [{mode:16s} s={sd} {r:10s} ep={states[r]['epoch']:2d}] "
                    f"train={evals['train_fit']['all30']*100:5.1f}% (pk {evals['train_fit']['peak_med_mm']:5.1f}mm) | "
                    f"dev_id={evals['dev_id']['all30']*100:5.1f}% (pk {evals['dev_id']['peak_med_mm']:5.1f}mm) | "
                    f"dev_ood={evals['dev_ood']['all30']*100:5.1f}% (pk {evals['dev_ood']['peak_med_mm']:5.1f}mm)",
                    flush=True,
                )
            sd_out["history_tail"] = meta_run["history"][::5] + [meta_run["history"][-1]]
            report["modes"][mode]["per_seed"][str(sd)] = sd_out

        # 3-seed ensemble per selection rule
        for r in rules:
            ens_evals = {}
            for sp, (ie, te) in [("train_fit", (fit_tr_inp, fit_tr_tgt)), ("dev_id", (inp_id, tgt_id)), ("dev_ood", (inp_ood, tgt_ood))]:
                uvs = [infer_neural(net, ie, norm, device)["uv_pred"] for net in states_by_rule[r]]
                uv_ens = np.mean(uvs, axis=0)
                sm, dm = compute_trajectory_metrics(uv_ens, ie, te)
                ci_an = clustered_paired_ci(dm["all30"], te["film1_all30"], ie["course_idx"])
                ens_evals[sp] = {
                    "all30": round(sm["all30_rate"], 4), "correct": int(dm["all30"].sum()),
                    "peak_med_mm": round(sm["peak_med_mm"], 2), "peak_p90_mm": round(sm["peak_p90_mm"], 2),
                    "vs_analytical": ci_an,
                }
            report["modes"][mode]["ensembles"][r] = ens_evals
            print(
                f"  >>> ENSEMBLE [{mode:16s} {r:10s}] "
                f"train={ens_evals['train_fit']['all30']*100:5.1f}% | "
                f"dev_id={ens_evals['dev_id']['all30']*100:5.1f}% ({ens_evals['dev_id']['vs_analytical']['diff']*100:+.2f}pp) | "
                f"dev_ood={ens_evals['dev_ood']['all30']*100:5.1f}% ({ens_evals['dev_ood']['vs_analytical']['diff']*100:+.2f}pp)",
                flush=True,
            )

    out_p = os.path.join(OUT_DIR, "pass3a_paired_replay.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
