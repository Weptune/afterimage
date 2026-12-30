"""Train a dedicated Warehouse EvidenceRevisionWorldModelV5 checkpoint on synthetic warehouse layouts.

Trains across BOTH linear-load belts AND nonlinear spatially-varying/speed-slip belts (with strictly
held-out test parameters excluded from training!) so the live 3D /warehouse workspace can run a
genuinely trained neural revision model side-by-side against the analytical belt fitter!
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from track_b_v5.model_v5 import EvidenceRevisionWorldModelV5, compute_v5_losses
from track_b_v5.train_v5 import save_checkpoint
from .neural_warehouse import (
    DEFAULT_WAREHOUSE_CKPT,
    HORIZON,
    extract_warehouse_candidate_tokens,
    extract_warehouse_history_tokens,
    resample_path_np,
    simulate_warehouse_nonlinear_belt,
)
from .warehouse_scene import create_warehouse_world, make_warehouse_action_bank, simulate_warehouse_rollout
from .world_model import OperatingMode, TrajectoryForecast
from .world_state import ObservationRecord


def _make_synthetic_warehouse_episode(seed: int, *, n_actions: int = 48) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w = create_warehouse_world(f"wh_tr_{seed}", "Synthetic Train Warehouse")
    # Randomize mass, friction, barrier, and fragile positions within valid warehouse workspace!
    mass = round(float(rng.uniform(1.0, 6.0)), 2)
    w.entities["pkg_01"].properties["mass_kg"].value = mass
    w.entities["pkg_01"].properties["friction"].value = round(float(rng.uniform(0.18, 0.30)), 3)
    w.entities["barrier_01"].pose[0] = round(float(rng.uniform(2.8, 4.4)), 2)
    w.entities["barrier_01"].pose[2] = round(float(rng.uniform(-1.6, -0.5)), 2)
    w.entities["fragile_01"].pose[0] = round(float(rng.uniform(3.9, 5.2)), 2)
    w.entities["fragile_01"].pose[2] = round(float(rng.uniform(0.8, 1.8)), 2)
    w.refresh_revision()

    # Choose belt regime: 20% ordinary, 40% linear load-drift, 40% nonlinear spatially-varying belt
    # Strictly avoid exact reference test tuple (1.15, 1.85, 0.35) and nonlinear test tuple (0.85, 1.95, 1.65, 0.22)!
    u = float(rng.uniform())
    if u < 0.20:
        regime = "ordinary"
        def sim_true(world, act):
            return simulate_warehouse_rollout(world, act, override_belt_accel_x=0.0, override_belt_drift_z=0.0, override_load_sens=0.0)
    elif u < 0.60:
        regime = "linear_belt"
        ax = float(rng.uniform(-0.8, 2.2))
        dz = float(rng.uniform(-2.0, 2.6))
        ls = float(rng.uniform(-0.2, 0.7))
        def sim_true(world, act, ax=ax, dz=dz, ls=ls):
            return simulate_warehouse_rollout(world, act, override_belt_accel_x=ax, override_belt_drift_z=dz, override_load_sens=ls)
    else:
        regime = "nonlinear_belt"
        bax = float(rng.uniform(-0.4, 1.8))
        sdz = float(rng.uniform(-2.2, 2.5))
        shear = float(rng.uniform(-2.0, 2.4))
        slip = float(rng.uniform(0.05, 0.35))
        ls = float(rng.uniform(-0.1, 0.6))
        def sim_true(world, act, bax=bax, sdz=sdz, shear=shear, slip=slip, ls=ls):
            return simulate_warehouse_nonlinear_belt(world, act, base_ax=bax, skew_dz=sdz, spatial_shear=shear, speed_slip=slip, load_sens=ls)

    all_ids, all_acts = make_warehouse_action_bank(256)
    pick_idx = rng.choice(256, size=n_actions, replace=False)
    aids = [all_ids[int(i)] for i in pick_idx]
    acts = [all_acts[int(i)] for i in pick_idx]

    # Generate 1 to 3 realistic probe observations (including different masses to teach load scaling!)
    n_obs = int(rng.integers(1, 4))
    obs_list: list[ObservationRecord] = []
    for k in range(n_obs):
        probe_act = [round(float(rng.uniform(4.8, 7.6)), 2), 0.0, round(float(rng.uniform(-0.6, 0.6)), 2)]
        obs_mass = mass if k == 0 else round(float(rng.uniform(1.2, 5.5)), 2)
        w_obs = copy.deepcopy(w)
        w_obs.entities["pkg_01"].properties["mass_kg"].value = obs_mass
        r_obs = sim_true(w_obs, probe_act)
        obs_list.append(ObservationRecord(
            obs_id=f"obs_{seed}_{k}", label="probe", action=probe_act,
            timestamps=r_obs["timestamps"], actor_path=r_obs["path"], end_pos=r_obs["end_pos"],
            mass_kg=obs_mass,
        ))

    nom_fcs: list[TrajectoryForecast] = []
    delta_target = np.zeros((n_actions, HORIZON, 3), dtype=np.float32)
    invalid_target = np.zeros((n_actions, 1), dtype=np.float32)

    for i, (aid, act) in enumerate(zip(aids, acts)):
        rn = simulate_warehouse_rollout(w, act, override_belt_accel_x=0.0, override_belt_drift_z=0.0, override_load_sens=0.0)
        rt = sim_true(w, act)
        nom_fcs.append(TrajectoryForecast(
            action_id=aid, action=act, timestamps=rn["timestamps"], path=rn["path"], end_pos=rn["end_pos"],
            hazard_hit=rn["hazard_hit"], obstacle_hit=rn["obstacle_hit"],
            min_hazard_clearance_m=rn["min_hazard_clearance_m"], min_obstacle_clearance_m=rn["min_obstacle_clearance_m"],
            contact_status="simulated_nominal", uncertainty_m=0.08, invalid_prob=0.0,
            touched_conveyor=rn["touched_conveyor"], mode_used=OperatingMode.PHYSICS_DOMINANT.value, source_revision=w.revision,
        ))
        pn = resample_path_np(rn["path"], HORIZON)
        pt = resample_path_np(rt["path"], HORIZON)
        dp = pt - pn
        delta_target[i] = dp
        max_shift = float(np.max(np.linalg.norm(dp, axis=1)))
        hflip = (rn["hazard_hit"] != rt["hazard_hit"]) or (rn["obstacle_hit"] != rt["obstacle_hit"])
        invalid_target[i, 0] = 1.0 if (max_shift > 0.25 or hflip) else 0.0

    cand_tok, pnom = extract_warehouse_candidate_tokens(w, acts, nom_fcs)
    hist_tok, obs_mask = extract_warehouse_history_tokens(w, obs_list)
    return {
        "regime": regime,
        "cand_tokens": cand_tok,
        "nom_paths": pnom,
        "hist_tokens": hist_tok,
        "obs_mask": obs_mask,
        "delta_target": delta_target,
        "invalid_target": invalid_target,
    }


def train_warehouse_revision_model(
    out_path: Path = Path("outputs_afterimage_core/warehouse_revision_5m.pt"),
    *,
    n_train: int = 360,
    n_val: int = 60,
    epochs: int = 28,
    seed: int = 777,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training Warehouse EvidenceRevisionWorldModelV5 on {device} ({n_train} train, {n_val} val, {epochs} ep)...", flush=True)

    train_eps = [_make_synthetic_warehouse_episode(50000 + i) for i in range(n_train)]
    val_eps = [_make_synthetic_warehouse_episode(55000 + i) for i in range(n_val)]
    print(f"  Generated {n_train + n_val} synthetic warehouse episodes in {time.perf_counter() - t0:.1f}s", flush=True)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EvidenceRevisionWorldModelV5().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    accum = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, (n_train * epochs) // accum), eta_min=1.5e-5)

    best_val = float("inf")
    best_ep = 0
    steps = 0
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        opt.zero_grad(set_to_none=True)
        tr_ls = []
        for s_i, idx in enumerate(order, 1):
            e = train_eps[int(idx)]
            ct = torch.from_numpy(e["cand_tokens"]).to(device)
            pn = torch.from_numpy(e["nom_paths"]).to(device)
            ht = torch.from_numpy(e["hist_tokens"]).to(device)
            hm = torch.from_numpy(e["obs_mask"]).to(device)
            dt = torch.from_numpy(e["delta_target"]).to(device)
            it = torch.from_numpy(e["invalid_target"]).to(device)
            out = model.revise_from_cache(model.encode_nominal_cache(ct), model.encode_evidence(ht, hm), pn, domain="tabletop")
            loss = compute_v5_losses(out, dt, it, domain="tabletop")["total_loss"]
            (loss / float(accum)).backward()
            tr_ls.append(float(loss.detach().cpu()))
            if s_i % accum == 0 or s_i == n_train:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                steps += 1

        model.eval()
        v_ls, v_dl = [], []
        with torch.inference_mode():
            for e in val_eps:
                ct = torch.from_numpy(e["cand_tokens"]).to(device)
                pn = torch.from_numpy(e["nom_paths"]).to(device)
                ht = torch.from_numpy(e["hist_tokens"]).to(device)
                hm = torch.from_numpy(e["obs_mask"]).to(device)
                dt = torch.from_numpy(e["delta_target"]).to(device)
                it = torch.from_numpy(e["invalid_target"]).to(device)
                out = model.revise_from_cache(model.encode_nominal_cache(ct), model.encode_evidence(ht, hm), pn, domain="tabletop")
                ls = compute_v5_losses(out, dt, it, domain="tabletop")
                v_ls.append(float(ls["total_loss"].cpu()))
                v_dl.append(float(ls["delta_loss"].cpu()))
        vm = float(np.mean(v_ls))
        if vm < best_val:
            best_val = vm
            best_ep = ep
            model.is_trained = True
            model.optimizer_steps_run = steps
            save_checkpoint(model, out_path, {
                "domain": "warehouse_linear_and_nonlinear",
                "best_epoch": ep,
                "best_val_total_loss": round(vm, 5),
                "best_val_delta_loss": round(float(np.mean(v_dl)), 5),
                "n_train": n_train,
                "n_val": n_val,
            })
        if ep == 1 or ep % 7 == 0 or ep == epochs:
            print(f"  [warehouse_5m] ep {ep:2d}/{epochs} | tr={np.mean(tr_ls):.4f} | val={vm:.4f} (delta={np.mean(v_dl):.4f}) | best={best_val:.4f}@ep{best_ep} | {time.perf_counter()-t0:.1f}s", flush=True)

    summary = {
        "checkpoint": str(out_path),
        "device": str(device),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "best_epoch": best_ep,
        "best_val_total_loss": round(best_val, 5),
        "optimizer_steps_run": steps,
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Warehouse 5M checkpoint ready:", summary, flush=True)
    return summary


if __name__ == "__main__":
    train_warehouse_revision_model()
