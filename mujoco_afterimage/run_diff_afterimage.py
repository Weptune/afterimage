"""End-to-End Training, Validation Lock, and Held-Out Evaluation for Continuous Diff-Afterimage (MuJoCo + ResNet-18).

Strict experimental hygiene:
- Training & validation use ONLY `azimuth in [0°, 180°)`, `elevation in [20°, 38°]`, `M in {1, 2}` obstacles.
- Ground-truth training labels for `Diff-Afterimage` and `WorldFrame-Field` are ONLY the empirical
  reports `{SEATED, JAMMED, UNREADABLE}` emitted by the frozen ImageNet-1K ResNet-18 on raw 224x224
  MuJoCo renders. ZERO raytracing labels and ZERO task costs enter the learned identifiability field!
- Checkpoints and code are SHA-256 hashed and locked after validation (`val_in`) before evaluating ONCE on:
    1. `test_in_hemi`  (100 scenes, seeds 70000..70099, azimuth [0°, 180°), M in {1, 2})
    2. `test_ood_hemi` (100 scenes, seeds 80000..80099, azimuth [180°, 360°), elev [16°, 45°], M in {1, 2, 3})
       across 4 zero-shot economic regimes: `standard`, `low_stakes`, `high_stakes`, `blackout`!
    3. `smudge_shift`  (60-episode sequential stream on unseen opposite hemisphere, mid-shift grease smudge at t=15)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from mujoco_afterimage.env_mj import (
    MAX_OBSTACLES,
    ObstacleSpec,
    SceneSpec,
    MuJoCoBench,
    sample_scene,
)
from mujoco_afterimage.train_inspector import (
    TAU_READABLE,
    build_resnet18_inspector,
    predict_inspector_batch,
)
from mujoco_afterimage.diff_afterimage import (
    ContinuousIdentifiabilityField,
    DirectPolicySE3,
    Economics,
    REGIMES,
    bayes_decision_from_channel,
    make_oracle_action,
    motion_cost_np,
    optimize_continuous_mpc,
    optimize_continuous_mpc_batch,
    project_feasible_np,
    wrap_angle_np,
)

SEEDS = [8101, 8102, 8103]
RUN_DIR = Path("runs/mujoco-diff-afterimage")
EV_DIR = Path("docs/evidence/mujoco-diff-afterimage")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict:
    """Paired scene-clustered bootstrap 95% CI for mean(a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
        "n_scenes": int(n),
    }


def sample_perturbed_config(sc: SceneSpec, rng: np.random.Generator) -> tuple[float, list[ObstacleSpec]]:
    """Sample diverse continuous placements inside the workspace so the neural field learns sharp
    3D spatial occlusion & yaw boundaries purely from frozen ResNet-18 observations."""
    eye = sc.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
    dxy = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y], dtype=np.float64)
    dxy /= max(1e-6, float(np.linalg.norm(dxy)))
    perp = np.array([-dxy[1], dxy[0]], dtype=np.float64)

    # Diverse continuous yaw distribution (facing, grazing edges ±50..115 deg, and away)
    u = rng.random()
    if u < 0.40:
        yaw = wrap_angle_np(cam_dir + float(rng.uniform(-0.55, 0.55)))
    elif u < 0.72:
        sign = 1.0 if rng.random() < 0.5 else -1.0
        yaw = wrap_angle_np(cam_dir + sign * float(rng.uniform(0.55, 1.85)))
    else:
        yaw = wrap_angle_np(float(rng.uniform(-math.pi, math.pi)))

    M = len(sc.obstacles)
    dims = np.array([[ob.hx, ob.hy, ob.hz] for ob in sc.obstacles], dtype=np.float64)
    xy = np.array([[ob.x, ob.y] for ob in sc.obstacles], dtype=np.float64)

    mode = rng.random()
    if mode < 0.45:
        # Place obstacle 0 continuously across the 3D sightline corridor (direct hit + grazing edges!)
        along = float(rng.uniform(0.14, 0.31))
        lat = float(rng.uniform(-0.22, 0.22))
        xy[0, 0] = sc.frag_x + along * dxy[0] + lat * perp[0]
        xy[0, 1] = sc.frag_y + along * dxy[1] + lat * perp[1]
        for k in range(1, M):
            xy[k] += rng.normal(0.0, 0.08, size=2)
    elif mode < 0.78:
        # Continuous perturbation around nominal placement
        xy += rng.normal(0.0, 0.10, size=(M, 2))
    # else: keep exact nominal placement

    xy = project_feasible_np((sc.frag_x, sc.frag_y), xy, dims)
    obs_list = [ObstacleSpec(float(xy[k, 0]), float(xy[k, 1]), float(dims[k, 0]), float(dims[k, 1]), float(dims[k, 2])) for k in range(M)]
    return yaw, obs_list


def collect_rollout_dataset(
    bench: MuJoCoBench,
    inspector: nn.Module,
    device: torch.device,
    split: str,
    seed_start: int,
    n_configs: int,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"[Data] Loading cached rollouts from {cache_path}")
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    rng = np.random.default_rng(seed_start * 31 + 7)
    frag_xy = np.zeros((n_configs, 2), dtype=np.float32)
    frag_yaw = np.zeros((n_configs,), dtype=np.float32)
    obs_xy = np.zeros((n_configs, MAX_OBSTACLES, 2), dtype=np.float32)
    obs_dims = np.zeros((n_configs, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask = np.zeros((n_configs, MAX_OBSTACLES), dtype=np.float32)
    cam_eye = np.zeros((n_configs, 3), dtype=np.float32)
    reps = np.zeros((n_configs, 2), dtype=np.int64)  # empirical ResNet-18 report for s=0, s=1

    batch_imgs = []
    batch_idx = []

    def _flush():
        if not batch_imgs:
            return
        _, r = predict_inspector_batch(inspector, np.stack(batch_imgs, axis=0), device, tau=TAU_READABLE)
        for k_i, (ci, st) in enumerate(batch_idx):
            reps[ci, st] = int(r[k_i])
        batch_imgs.clear()
        batch_idx.clear()

    for i in range(n_configs):
        sc = sample_scene(seed_start + i, split=split)
        yaw, obs_list = sample_perturbed_config(sc, rng)
        M = len(obs_list)
        frag_xy[i] = [sc.frag_x, sc.frag_y]
        frag_yaw[i] = yaw
        cam_eye[i] = sc.cam.eye_pos()
        for k, ob in enumerate(obs_list):
            obs_xy[i, k] = [ob.x, ob.y]
            obs_dims[i, k] = [ob.hx, ob.hy, ob.hz]
            obs_mask[i, k] = 1.0
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, status=st, locked=False)
            batch_imgs.append(bench.render(rng=rng))
            batch_idx.append((i, st))
        if len(batch_imgs) >= 256:
            _flush()
    _flush()

    data = {
        "frag_xy": frag_xy,
        "frag_yaw": frag_yaw,
        "obs_xy": obs_xy,
        "obs_dims": obs_dims,
        "obs_mask": obs_mask,
        "cam_eye": cam_eye,
        "reps": reps,
    }
    np.savez_compressed(cache_path, **data)
    print(f"[Data] Collected {n_configs} configs ({2*n_configs} MuJoCo+ResNet-18 renders) for {split} in {time.time()-t0:.1f}s")
    return data


def train_field_model(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    use_se3: bool,
    seed: int,
    device: torch.device,
    epochs: int = 150,
) -> tuple[ContinuousIdentifiabilityField, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ContinuousIdentifiabilityField(use_se3=use_se3, hidden=64).to(device)
    ds = TensorDataset(
        torch.from_numpy(train_data["frag_xy"]),
        torch.from_numpy(train_data["frag_yaw"]),
        torch.from_numpy(train_data["obs_xy"]),
        torch.from_numpy(train_data["obs_dims"]),
        torch.from_numpy(train_data["obs_mask"]),
        torch.from_numpy(train_data["cam_eye"]),
        torch.from_numpy(train_data["reps"]),
    )
    dl = DataLoader(ds, batch_size=128, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    val_tensors = tuple(torch.from_numpy(val_data[k]).to(device) for k in ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "cam_eye", "reps"))
    best_val_nll = 1e9
    best_sd = None

    for ep in range(1, epochs + 1):
        model.train()
        for fxy, fyaw, oxy, odim, omask, ceye, reps in dl:
            fxy, fyaw, oxy, odim, omask, ceye, reps = (
                fxy.to(device), fyaw.to(device), oxy.to(device),
                odim.to(device), omask.to(device), ceye.to(device), reps.to(device),
            )
            opt.zero_grad(set_to_none=True)
            logits = model.forward_logits(fxy, fyaw, oxy, odim, omask, ceye)  # (B, 2, 3)
            loss = 0.5 * (
                F.cross_entropy(logits[:, 0, :], reps[:, 0]) +
                F.cross_entropy(logits[:, 1, :], reps[:, 1])
            )
            loss.backward()
            opt.step()
        sched.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vfxy, vfyaw, voxy, vodim, vomask, vceye, vreps = val_tensors
                vlogits = model.forward_logits(vfxy, vfyaw, voxy, vodim, vomask, vceye)
                vnll = float(0.5 * (
                    F.cross_entropy(vlogits[:, 0, :], vreps[:, 0]) +
                    F.cross_entropy(vlogits[:, 1, :], vreps[:, 1])
                ).item())
                if vnll < best_val_nll:
                    best_val_nll = vnll
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    return model, {"val_nll": round(best_val_nll, 4), "n_params": sum(p.numel() for p in model.parameters())}


def collect_direct_policy_targets(bench: MuJoCoBench, n_scenes: int = 700, seed_start: int = 20000, cache_path: Path | None = None) -> dict[str, np.ndarray]:
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    rng = np.random.default_rng(9901)
    frag_xy = np.zeros((n_scenes, 2), dtype=np.float32)
    frag_yaw = np.zeros((n_scenes,), dtype=np.float32)
    obs_xy = np.zeros((n_scenes, MAX_OBSTACLES, 2), dtype=np.float32)
    obs_dims = np.zeros((n_scenes, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask = np.zeros((n_scenes, MAX_OBSTACLES), dtype=np.float32)
    cam_eye = np.zeros((n_scenes, 3), dtype=np.float32)
    econ_vec = np.zeros((n_scenes, 4), dtype=np.float32)
    tgt_yaw = np.zeros((n_scenes,), dtype=np.float32)
    tgt_obs_xy = np.zeros((n_scenes, MAX_OBSTACLES, 2), dtype=np.float32)
    tgt_clamp = np.zeros((n_scenes,), dtype=np.float32)

    for i in range(n_scenes):
        sc = sample_scene(seed_start + i, split="train")
        # In-range economic training distribution (strictly does NOT cover low_stakes=$3, high_stakes=$60, or blackout!)
        cd = float(rng.uniform(10.0, 26.0))
        cl = float(rng.uniform(2.0, 3.2))
        cm = float(rng.uniform(3.5, 5.5))
        ec = Economics(c_defect=cd, c_lock=cl, c_move=cm, cam_ok=True)
        act = make_oracle_action(bench, sc, ec)
        M = len(sc.obstacles)
        frag_xy[i] = [sc.frag_x, sc.frag_y]
        frag_yaw[i] = sc.frag_yaw
        cam_eye[i] = sc.cam.eye_pos()
        econ_vec[i] = [cd / 30.0, cl / 4.0, cm / 6.0, 1.0]
        for k, ob in enumerate(sc.obstacles):
            obs_xy[i, k] = [ob.x, ob.y]
            obs_dims[i, k] = [ob.hx, ob.hy, ob.hz]
            obs_mask[i, k] = 1.0
            tgt_obs_xy[i, k] = act["obs_xy"][k]
        tgt_yaw[i] = act["frag_yaw"]
        tgt_clamp[i] = 1.0 if act["use_clamp"] else 0.0

    data = {
        "frag_xy": frag_xy, "frag_yaw": frag_yaw, "obs_xy": obs_xy, "obs_dims": obs_dims,
        "obs_mask": obs_mask, "cam_eye": cam_eye, "econ_vec": econ_vec,
        "tgt_yaw": tgt_yaw, "tgt_obs_xy": tgt_obs_xy, "tgt_clamp": tgt_clamp,
    }
    if cache_path is not None:
        np.savez_compressed(cache_path, **data)
    print(f"[DirectPolicy] Built {n_scenes} oracle continuous targets in {time.time()-t0:.1f}s")
    return data


def train_direct_policy(data: dict[str, np.ndarray], seed: int, device: torch.device, epochs: int = 120) -> DirectPolicySE3:
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = DirectPolicySE3(hidden=64).to(device)
    ds = TensorDataset(*(torch.from_numpy(data[k]) for k in (
        "frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "cam_eye", "econ_vec",
        "tgt_yaw", "tgt_obs_xy", "tgt_clamp",
    )))
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        net.train()
        for fxy, fyaw, oxy, odim, omask, ceye, evec, tyaw, toxy, tclamp in dl:
            fxy, fyaw, oxy, odim, omask, ceye, evec, tyaw, toxy, tclamp = (
                x.to(device) for x in (fxy, fyaw, oxy, odim, omask, ceye, evec, tyaw, toxy, tclamp)
            )
            opt.zero_grad(set_to_none=True)
            pyaw, poxy, pclogit = net(fxy, fyaw, oxy, odim, omask, ceye, evec)
            # Loss on continuous XY placement + continuous yaw (1 - cos diff) + clamp BCE
            xy_err = (((poxy - toxy) ** 2).sum(dim=-1) * omask).sum() / omask.sum().clamp(min=1.0)
            yaw_err = (1.0 - torch.cos(pyaw - tyaw)).mean()
            clamp_err = F.binary_cross_entropy_with_logits(pclogit, tclamp)
            loss = 12.0 * xy_err + 1.0 * yaw_err + 0.5 * clamp_err
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


def plan_action_for_method(
    method: str,
    scene: SceneSpec,
    econ: Economics,
    device: torch.device,
    bench: MuJoCoBench,
    se3_model: ContinuousIdentifiabilityField | None = None,
    wf_model: ContinuousIdentifiabilityField | None = None,
    dp_model: DirectPolicySE3 | None = None,
    channel_override: np.ndarray | None = None,
) -> dict:
    M = len(scene.obstacles)
    nom_xy = np.array([[ob.x, ob.y] for ob in scene.obstacles], dtype=np.float32)
    dims = np.array([[ob.hx, ob.hy, ob.hz] for ob in scene.obstacles], dtype=np.float32)
    eye = scene.cam.eye_pos()

    if method == "nominal":
        return {"use_clamp": False, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy(), "pred_channel": None}

    if method == "orient_only":
        cam_dir = math.atan2(eye[1] - scene.frag_y, eye[0] - scene.frag_x)
        return {"use_clamp": False, "frag_yaw": float(cam_dir), "obs_xy": nom_xy.copy(), "pred_channel": None}

    if method == "diff_afterimage":
        assert se3_model is not None
        return optimize_continuous_mpc(se3_model, scene, econ, device, channel_override=channel_override)

    if method == "world_frame":
        assert wf_model is not None
        return optimize_continuous_mpc(wf_model, scene, econ, device, channel_override=channel_override)

    if method == "direct_policy":
        assert dp_model is not None
        oxy_pad = np.zeros((1, MAX_OBSTACLES, 2), dtype=np.float32)
        odim_pad = np.zeros((1, MAX_OBSTACLES, 3), dtype=np.float32)
        omask_pad = np.zeros((1, MAX_OBSTACLES), dtype=np.float32)
        oxy_pad[0, :M] = nom_xy
        odim_pad[0, :M] = dims
        omask_pad[0, :M] = 1.0
        evec = np.array([[econ.c_defect / 30.0, econ.c_lock / 4.0, econ.c_move / 6.0, 1.0 if econ.cam_ok else 0.0]], dtype=np.float32)
        with torch.no_grad():
            pyaw, poxy, pclogit = dp_model(
                torch.tensor([[scene.frag_x, scene.frag_y]], dtype=torch.float32, device=device),
                torch.tensor([scene.frag_yaw], dtype=torch.float32, device=device),
                torch.tensor(oxy_pad, dtype=torch.float32, device=device),
                torch.tensor(odim_pad, dtype=torch.float32, device=device),
                torch.tensor(omask_pad, dtype=torch.float32, device=device),
                torch.tensor([eye], dtype=torch.float32, device=device),
                torch.tensor(evec, dtype=torch.float32, device=device),
            )
        use_clamp = bool(float(pclogit.item()) > 0.0)
        if use_clamp:
            return {"use_clamp": True, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy(), "pred_channel": None}
        proj = project_feasible_np((scene.frag_x, scene.frag_y), poxy[0, :M].cpu().numpy(), dims).astype(np.float32)
        return {"use_clamp": False, "frag_yaw": float(pyaw.item()), "obs_xy": proj, "pred_channel": None}

    if method == "ray_oracle":
        act = make_oracle_action(bench, scene, econ)
        act["pred_channel"] = None
        return act

    raise ValueError(f"Unknown method: {method}")


def evaluate_scene_real_mujoco(
    bench: MuJoCoBench,
    inspector: nn.Module,
    device: torch.device,
    scene: SceneSpec,
    action: dict,
    econ: Economics,
    smudge: bool = False,
) -> dict:
    """Execute continuous placement in real MuJoCo 3.17, render raw 224x224 RGB frames for both
    SEATED (s=0) and JAMMED (s=1), run frozen pretrained ResNet-18, and compute exact expected
    cost, defect rate, false rework rate, visibility, and lateral movement."""
    M = len(scene.obstacles)
    nom_xy = np.array([[ob.x, ob.y] for ob in scene.obstacles], dtype=np.float64)
    new_xy = np.asarray(action["obs_xy"], dtype=np.float64)
    dims = np.array([[ob.hx, ob.hy, ob.hz] for ob in scene.obstacles], dtype=np.float64)
    new_yaw = float(action["frag_yaw"])
    use_clamp = bool(action["use_clamp"])

    # Measure blocking vs non-blocking obstacle movement (in meters!)
    eye = scene.cam.eye_pos()
    dxy = np.array([eye[0] - scene.frag_x, eye[1] - scene.frag_y], dtype=np.float64)
    dxy /= max(1e-6, float(np.linalg.norm(dxy)))
    perp = np.array([-dxy[1], dxy[0]], dtype=np.float64)
    disps = np.linalg.norm(new_xy - nom_xy, axis=-1)
    blocking_mask = []
    for k in range(M):
        rel = nom_xy[k] - np.array([scene.frag_x, scene.frag_y])
        along = float(np.dot(rel, dxy))
        lat = abs(float(np.dot(rel, perp)))
        blocking_mask.append((0.05 < along < 0.42) and (lat < (dims[k, 0] + 0.08)))
    block_disp = float(np.mean([disps[k] for k in range(M) if blocking_mask[k]])) if any(blocking_mask) else float("nan")
    nonblock_disp = float(np.mean([disps[k] for k in range(M) if not blocking_mask[k]])) if any(not b for b in blocking_mask) else float("nan")

    if use_clamp:
        return {
            "total_cost": float(econ.c_lock),
            "defect_rate": 0.0,
            "rework_rate": 0.0,
            "clamp_used": 1.0,
            "motion_cost": 0.0,
            "mean_disp_cm": 0.0,
            "block_disp_cm": 0.0 if any(blocking_mask) else float("nan"),
            "nonblock_disp_cm": 0.0 if any(not b for b in blocking_mask) else float("nan"),
            "mj_ray_vis": float("nan"),
            "rep_s0": -1,
            "rep_s1": -1,
        }

    mcost = motion_cost_np(scene.frag_yaw, new_yaw, nom_xy, new_xy, econ)
    if not econ.cam_ok:
        # Camera offline: optimal blind action (ship vs rework)
        ship_cost = econ.pi_jam * econ.c_defect
        rew_cost = (1.0 - econ.pi_jam) * econ.c_rework
        if ship_cost <= rew_cost:
            return {
                "total_cost": float(mcost + ship_cost),
                "defect_rate": float(econ.pi_jam),
                "rework_rate": 0.0,
                "clamp_used": 0.0,
                "motion_cost": float(mcost),
                "mean_disp_cm": float(disps.mean() * 100.0),
                "block_disp_cm": float(block_disp * 100.0) if not math.isnan(block_disp) else float("nan"),
                "nonblock_disp_cm": float(nonblock_disp * 100.0) if not math.isnan(nonblock_disp) else float("nan"),
                "mj_ray_vis": 0.0,
                "rep_s0": 2,
                "rep_s1": 2,
            }
        else:
            return {
                "total_cost": float(mcost + rew_cost),
                "defect_rate": 0.0,
                "rework_rate": float(1.0 - econ.pi_jam),
                "clamp_used": 0.0,
                "motion_cost": float(mcost),
                "mean_disp_cm": float(disps.mean() * 100.0),
                "block_disp_cm": float(block_disp * 100.0) if not math.isnan(block_disp) else float("nan"),
                "nonblock_disp_cm": float(nonblock_disp * 100.0) if not math.isnan(nonblock_disp) else float("nan"),
                "mj_ray_vis": 0.0,
                "rep_s0": 2,
                "rep_s1": 2,
            }

    # Render BOTH s=0 and s=1 in real MuJoCo 3.17 and run frozen pretrained ResNet-18!
    obs_list = [ObstacleSpec(float(new_xy[k, 0]), float(new_xy[k, 1]), float(dims[k, 0]), float(dims[k, 1]), float(dims[k, 2])) for k in range(M)]
    rng = np.random.default_rng(scene.scene_id * 97 + (11 if smudge else 3))
    imgs = []
    vis_vals = []
    for st in (0, 1):
        bench.set_scene(scene.cam, (scene.frag_x, scene.frag_y), new_yaw, obs_list, status=st, locked=False)
        vis_vals.append(bench.exact_mj_ray_visibility(scene.cam, (scene.frag_x, scene.frag_y), new_yaw, status=st))
        imgs.append(bench.render(smudge=smudge, rng=rng))
    _, reps = predict_inspector_batch(inspector, np.stack(imgs, axis=0), device, tau=TAU_READABLE)
    r0, r1 = int(reps[0]), int(reps[1])

    # Determine post-reset decision for s=0 (report r0) and s=1 (report r1)
    M_pred = action.get("pred_channel", None)
    costs_s, def_s, rew_s = [], [], []
    for st, rep in ((0, r0), (1, r1)):
        if M_pred is not None:
            insp, do_rew = bayes_decision_from_channel(M_pred, rep, econ)
        else:
            # Standard inspection baseline: inspect if clean-check value beats blind; rework on JAMMED or UNREADABLE
            blind_min = min(econ.pi_jam * econ.c_defect, (1.0 - econ.pi_jam) * econ.c_rework)
            if econ.c_check < blind_min:
                insp = True
                do_rew = (rep != 0)
            else:
                insp = False
                do_rew = ((1.0 - econ.pi_jam) * econ.c_rework < econ.pi_jam * econ.c_defect)
        c = (econ.c_check if insp else 0.0)
        df = 0.0
        rw = 0.0
        if do_rew:
            if st == 0:
                c += econ.c_rework
                rw = 1.0
        else:
            if st == 1:
                c += econ.c_defect
                df = 1.0
        costs_s.append(c)
        def_s.append(df)
        rew_s.append(rw)

    pi = econ.pi_jam
    exp_post = (1.0 - pi) * costs_s[0] + pi * costs_s[1]
    exp_def = pi * def_s[1]
    exp_rew = (1.0 - pi) * rew_s[0]

    return {
        "total_cost": float(mcost + exp_post),
        "defect_rate": float(exp_def),
        "rework_rate": float(exp_rew),
        "clamp_used": 0.0,
        "motion_cost": float(mcost),
        "mean_disp_cm": float(disps.mean() * 100.0),
        "block_disp_cm": float(block_disp * 100.0) if not math.isnan(block_disp) else float("nan"),
        "nonblock_disp_cm": float(nonblock_disp * 100.0) if not math.isnan(nonblock_disp) else float("nan"),
        "mj_ray_vis": float(0.5 * (vis_vals[0] + vis_vals[1])),
        "rep_s0": r0,
        "rep_s1": r1,
    }


def evaluate_scenes_batch_real_mujoco(
    bench: MuJoCoBench,
    inspector: nn.Module,
    device: torch.device,
    scenes: list[SceneSpec],
    actions: list[dict],
    econ: Economics,
    smudge: bool = False,
) -> list[dict]:
    """Batched MuJoCo rendering + single-pass ResNet-18 GPU evaluation (100% mathematically identical to per-scene!)."""
    render_imgs = []
    render_map = []  # (scene_idx, status)
    vis_pair = {}
    meta = []

    for idx, (scene, action) in enumerate(zip(scenes, actions)):
        M = len(scene.obstacles)
        nom_xy = np.array([[ob.x, ob.y] for ob in scene.obstacles], dtype=np.float64)
        new_xy = np.asarray(action["obs_xy"], dtype=np.float64)
        dims = np.array([[ob.hx, ob.hy, ob.hz] for ob in scene.obstacles], dtype=np.float64)
        new_yaw = float(action["frag_yaw"])
        use_clamp = bool(action["use_clamp"])

        eye = scene.cam.eye_pos()
        dxy = np.array([eye[0] - scene.frag_x, eye[1] - scene.frag_y], dtype=np.float64)
        dxy /= max(1e-6, float(np.linalg.norm(dxy)))
        perp = np.array([-dxy[1], dxy[0]], dtype=np.float64)
        disps = np.linalg.norm(new_xy - nom_xy, axis=-1)
        blocking_mask = []
        for k in range(M):
            rel = nom_xy[k] - np.array([scene.frag_x, scene.frag_y])
            along = float(np.dot(rel, dxy))
            lat = abs(float(np.dot(rel, perp)))
            blocking_mask.append((0.05 < along < 0.42) and (lat < (dims[k, 0] + 0.08)))
        block_disp = float(np.mean([disps[k] for k in range(M) if blocking_mask[k]])) if any(blocking_mask) else float("nan")
        nonblock_disp = float(np.mean([disps[k] for k in range(M) if not blocking_mask[k]])) if any(not b for b in blocking_mask) else float("nan")

        meta.append((nom_xy, new_xy, dims, new_yaw, use_clamp, disps, blocking_mask, block_disp, nonblock_disp))
        if (not use_clamp) and econ.cam_ok:
            obs_list = [ObstacleSpec(float(new_xy[k, 0]), float(new_xy[k, 1]), float(dims[k, 0]), float(dims[k, 1]), float(dims[k, 2])) for k in range(M)]
            rng = np.random.default_rng(scene.scene_id * 97 + (11 if smudge else 3))
            v_list = []
            for st in (0, 1):
                bench.set_scene(scene.cam, (scene.frag_x, scene.frag_y), new_yaw, obs_list, status=st, locked=False)
                v_list.append(bench.exact_mj_ray_visibility(scene.cam, (scene.frag_x, scene.frag_y), new_yaw, status=st))
                render_imgs.append(bench.render(smudge=smudge, rng=rng))
                render_map.append((idx, st))
            vis_pair[idx] = 0.5 * (v_list[0] + v_list[1])

    reps_dict = {}
    if render_imgs:
        _, reps_all = predict_inspector_batch(inspector, np.stack(render_imgs, axis=0), device, tau=TAU_READABLE, batch_size=128)
        for k_i, (sidx, st) in enumerate(render_map):
            reps_dict[(sidx, st)] = int(reps_all[k_i])

    out_list = []
    for idx, (scene, action) in enumerate(zip(scenes, actions)):
        nom_xy, new_xy, dims, new_yaw, use_clamp, disps, blocking_mask, block_disp, nonblock_disp = meta[idx]
        if use_clamp:
            out_list.append({
                "total_cost": float(econ.c_lock), "defect_rate": 0.0, "rework_rate": 0.0,
                "clamp_used": 1.0, "motion_cost": 0.0, "mean_disp_cm": 0.0,
                "block_disp_cm": 0.0 if any(blocking_mask) else float("nan"),
                "nonblock_disp_cm": 0.0 if any(not b for b in blocking_mask) else float("nan"),
                "mj_ray_vis": float("nan"), "rep_s0": -1, "rep_s1": -1,
            })
            continue
        mcost = motion_cost_np(scene.frag_yaw, new_yaw, nom_xy, new_xy, econ)
        if not econ.cam_ok:
            ship_cost = econ.pi_jam * econ.c_defect
            rew_cost = (1.0 - econ.pi_jam) * econ.c_rework
            if ship_cost <= rew_cost:
                out_list.append({
                    "total_cost": float(mcost + ship_cost), "defect_rate": float(econ.pi_jam), "rework_rate": 0.0,
                    "clamp_used": 0.0, "motion_cost": float(mcost), "mean_disp_cm": float(disps.mean() * 100.0),
                    "block_disp_cm": float(block_disp * 100.0) if not math.isnan(block_disp) else float("nan"),
                    "nonblock_disp_cm": float(nonblock_disp * 100.0) if not math.isnan(nonblock_disp) else float("nan"),
                    "mj_ray_vis": 0.0, "rep_s0": 2, "rep_s1": 2,
                })
            else:
                out_list.append({
                    "total_cost": float(mcost + rew_cost), "defect_rate": 0.0, "rework_rate": float(1.0 - econ.pi_jam),
                    "clamp_used": 0.0, "motion_cost": float(mcost), "mean_disp_cm": float(disps.mean() * 100.0),
                    "block_disp_cm": float(block_disp * 100.0) if not math.isnan(block_disp) else float("nan"),
                    "nonblock_disp_cm": float(nonblock_disp * 100.0) if not math.isnan(nonblock_disp) else float("nan"),
                    "mj_ray_vis": 0.0, "rep_s0": 2, "rep_s1": 2,
                })
            continue

        r0, r1 = reps_dict[(idx, 0)], reps_dict[(idx, 1)]
        M_pred = action.get("pred_channel", None)
        costs_s, def_s, rew_s = [], [], []
        for st, rep in ((0, r0), (1, r1)):
            if M_pred is not None:
                insp, do_rew = bayes_decision_from_channel(M_pred, rep, econ)
            else:
                blind_min = min(econ.pi_jam * econ.c_defect, (1.0 - econ.pi_jam) * econ.c_rework)
                if econ.c_check < blind_min:
                    insp = True
                    do_rew = (rep != 0)
                else:
                    insp = False
                    do_rew = ((1.0 - econ.pi_jam) * econ.c_rework < econ.pi_jam * econ.c_defect)
            c = (econ.c_check if insp else 0.0)
            df, rw = 0.0, 0.0
            if do_rew:
                if st == 0:
                    c += econ.c_rework
                    rw = 1.0
            else:
                if st == 1:
                    c += econ.c_defect
                    df = 1.0
            costs_s.append(c)
            def_s.append(df)
            rew_s.append(rw)

        pi = econ.pi_jam
        out_list.append({
            "total_cost": float(mcost + (1.0 - pi) * costs_s[0] + pi * costs_s[1]),
            "defect_rate": float(pi * def_s[1]),
            "rework_rate": float((1.0 - pi) * rew_s[0]),
            "clamp_used": 0.0,
            "motion_cost": float(mcost),
            "mean_disp_cm": float(disps.mean() * 100.0),
            "block_disp_cm": float(block_disp * 100.0) if not math.isnan(block_disp) else float("nan"),
            "nonblock_disp_cm": float(nonblock_disp * 100.0) if not math.isnan(nonblock_disp) else float("nan"),
            "mj_ray_vis": float(vis_pair[idx]),
            "rep_s0": r0,
            "rep_s1": r1,
        })
    return out_list


def eval_split_regime(
    bench: MuJoCoBench,
    inspector: nn.Module,
    device: torch.device,
    scenes: list[SceneSpec],
    econ: Economics,
    se3_models: list[ContinuousIdentifiabilityField],
    wf_models: list[ContinuousIdentifiabilityField],
    dp_models: list[DirectPolicySE3],
    methods: tuple[str, ...] = ("nominal", "orient_only", "world_frame", "direct_policy", "diff_afterimage", "ray_oracle"),
) -> tuple[dict, dict[str, list[dict]]]:
    """Evaluate all methods on identical paired scenes using vectorized GPU planning & batched ResNet-18."""
    per_method_rows: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}

    for method in methods:
        n_seeds = len(SEEDS) if method in ("diff_afterimage", "world_frame", "direct_policy") else 1
        per_seed_evs = []
        t_plan_total = 0.0

        for si in range(n_seeds):
            t_p = time.perf_counter()
            if method == "diff_afterimage":
                acts = optimize_continuous_mpc_batch(se3_models[si], scenes, econ, device)
            elif method == "world_frame":
                acts = optimize_continuous_mpc_batch(wf_models[si], scenes, econ, device)
            else:
                acts = [
                    plan_action_for_method(
                        method, sc, econ, device, bench,
                        dp_model=dp_models[si] if method == "direct_policy" else None,
                    )
                    for sc in scenes
                ]
            t_plan_total += (time.perf_counter() - t_p) * 1000.0
            evs = evaluate_scenes_batch_real_mujoco(bench, inspector, device, scenes, acts, econ, smudge=False)
            per_seed_evs.append(evs)

        mean_lat_ms = t_plan_total / max(1, n_seeds * len(scenes))
        scene_rows = []
        for idx, sc in enumerate(scenes):
            seed_res = [per_seed_evs[si][idx] for si in range(n_seeds)]
            agg = {
                "scene_id": sc.scene_id,
                "n_obs": len(sc.obstacles),
                "total_cost": float(np.mean([r["total_cost"] for r in seed_res])),
                "defect_rate": float(np.mean([r["defect_rate"] for r in seed_res])),
                "rework_rate": float(np.mean([r["rework_rate"] for r in seed_res])),
                "clamp_used": float(np.mean([r["clamp_used"] for r in seed_res])),
                "motion_cost": float(np.mean([r["motion_cost"] for r in seed_res])),
                "mean_disp_cm": float(np.mean([r["mean_disp_cm"] for r in seed_res])),
                "block_disp_cm": float(np.nanmean([r["block_disp_cm"] for r in seed_res])) if any(not math.isnan(r["block_disp_cm"]) for r in seed_res) else float("nan"),
                "nonblock_disp_cm": float(np.nanmean([r["nonblock_disp_cm"] for r in seed_res])) if any(not math.isnan(r["nonblock_disp_cm"]) for r in seed_res) else float("nan"),
                "mj_ray_vis": float(np.nanmean([r["mj_ray_vis"] for r in seed_res])) if any(not math.isnan(r["mj_ray_vis"]) for r in seed_res) else float("nan"),
                "per_seed_cost": [round(float(r["total_cost"]), 4) for r in seed_res],
            }
            scene_rows.append(agg)

        per_method_rows[method] = scene_rows
        costs = np.array([r["total_cost"] for r in scene_rows])
        defs = np.array([r["defect_rate"] for r in scene_rows])
        rews = np.array([r["rework_rate"] for r in scene_rows])
        clamps = np.array([r["clamp_used"] for r in scene_rows])
        vis_arr = np.array([r["mj_ray_vis"] for r in scene_rows])
        bdisp = np.array([r["block_disp_cm"] for r in scene_rows])
        nbdisp = np.array([r["nonblock_disp_cm"] for r in scene_rows])

        m3_mask = np.array([r["n_obs"] == 3 for r in scene_rows])
        per_seed_means = []
        if n_seeds > 1:
            for si in range(n_seeds):
                per_seed_means.append(round(float(np.mean([r["per_seed_cost"][si] for r in scene_rows])), 4))

        summary[method] = {
            "mean_cost": round(float(costs.mean()), 4),
            "defect_pct": round(float(defs.mean() * 100.0), 2),
            "rework_pct": round(float(rews.mean() * 100.0), 2),
            "clamp_pct": round(float(clamps.mean() * 100.0), 1),
            "mean_vis": round(float(np.nanmean(vis_arr)), 3) if np.any(~np.isnan(vis_arr)) else None,
            "block_disp_cm": round(float(np.nanmean(bdisp)), 2) if np.any(~np.isnan(bdisp)) else None,
            "nonblock_disp_cm": round(float(np.nanmean(nbdisp)), 2) if np.any(~np.isnan(nbdisp)) else None,
            "mean_latency_ms": round(float(mean_lat_ms), 2),
            "per_seed_mean_cost": per_seed_means,
            "m3_clutter_cost": round(float(costs[m3_mask].mean()), 4) if m3_mask.sum() > 0 else None,
            "m3_clutter_n": int(m3_mask.sum()),
        }

    # Add exact paired scene-clustered 95% CIs vs Diff-Afterimage
    if "diff_afterimage" in per_method_rows:
        da_c = np.array([r["total_cost"] for r in per_method_rows["diff_afterimage"]])
        cis = {}
        for m in methods:
            if m == "diff_afterimage":
                continue
            mc = np.array([r["total_cost"] for r in per_method_rows[m]])
            cis[f"{m}_minus_diff_afterimage"] = paired_bootstrap_ci(mc, da_c)
        summary["_paired_cost_savings_ci95"] = cis

    return summary, per_method_rows


def run_online_smudge_stream(
    bench: MuJoCoBench,
    inspector: nn.Module,
    device: torch.device,
    se3_models: list[ContinuousIdentifiabilityField],
    dp_models: list[DirectPolicySE3],
    n_episodes: int = 60,
    shift_at: int = 15,
) -> dict:
    """Zero-label ActiveCal (BOCPD) online adaptation under a real mid-shift MuJoCo lens grease smudge!
    Monitors ONLY the unlabeled marginal ResNet-18 report stream y_t in {0,1,2} against predicted
    nominal marginal P_pred(y) = (1-pi)*M_hat[0,y] + pi*M_hat[1,y] vs degraded smudge channel.
    """
    econ = REGIMES["standard"]
    scenes = [sample_scene(85000 + t, split="test_ood_hemi") for t in range(n_episodes)]
    M_degraded = np.array([[0.15, 0.05, 0.80], [0.15, 0.05, 0.80]], dtype=np.float64)
    p_deg_marg = np.array([0.15, 0.05, 0.80], dtype=np.float64)  # unlabeled marginal under degraded lens!

    results = {}
    for method in ("diff_afterimage_activecal", "diff_afterimage_static", "direct_policy", "nominal"):
        n_seeds = len(SEEDS) if method != "nominal" else 1
        pre_costs, post_costs, pre_locks, post_locks, post_defs, det_lags = [], [], [], [], [], []
        trace_sample = []

        for si in range(n_seeds):
            rng_ep = np.random.default_rng(9100 + si * 37)
            # Zero-label BOCPD log-odds of lens degradation (hazard h = 0.02)
            log_odds = -5.0  # prior P(degraded) ~ 0.007
            detected_at = None

            for t, sc in enumerate(scenes):
                is_smudge = (t >= shift_at)
                p_deg = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds))))
                ch_override = None
                if method == "diff_afterimage_activecal" and p_deg >= 0.65:
                    ch_override = M_degraded

                if method in ("diff_afterimage_activecal", "diff_afterimage_static"):
                    act = plan_action_for_method("diff_afterimage", sc, econ, device, bench, se3_model=se3_models[si], channel_override=ch_override)
                elif method == "direct_policy":
                    act = plan_action_for_method("direct_policy", sc, econ, device, bench, dp_model=dp_models[si])
                else:
                    act = plan_action_for_method("nominal", sc, econ, device, bench)

                ev = evaluate_scene_real_mujoco(bench, inspector, device, sc, act, econ, smudge=is_smudge)

                # Zero-label online BOCPD update using ONLY the realized unlabeled ResNet-18 report y_t!
                if method == "diff_afterimage_activecal" and (not act["use_clamp"]):
                    st_draw = 1 if rng_ep.random() < econ.pi_jam else 0
                    y_obs = ev["rep_s1"] if st_draw == 1 else ev["rep_s0"]
                    M_nom = act["pred_channel"]
                    p_nom_marg = (1.0 - econ.pi_jam) * M_nom[0] + econ.pi_jam * M_nom[1]
                    p_nom_marg = np.clip(p_nom_marg, 0.015, 0.985)
                    p_nom_marg /= p_nom_marg.sum()
                    # HMM transition (hazard 0.025) + Bayesian likelihood ratio on UNLABELED report y_obs!
                    p_prior_deg = 1.0 - (1.0 - p_deg) * (1.0 - 0.025)
                    p_prior_deg = max(1e-4, min(0.999, p_prior_deg))
                    llr = math.log(p_deg_marg[y_obs] / p_nom_marg[y_obs])
                    log_odds = math.log(p_prior_deg / (1.0 - p_prior_deg)) + llr
                    p_deg_new = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds))))
                    if is_smudge and detected_at is None and p_deg_new >= 0.65:
                        detected_at = t - shift_at + 1

                if t < shift_at:
                    pre_costs.append(ev["total_cost"])
                    pre_locks.append(ev["clamp_used"])
                else:
                    post_costs.append(ev["total_cost"])
                    post_locks.append(ev["clamp_used"])
                    post_defs.append(ev["defect_rate"])

                if si == 0 and method == "diff_afterimage_activecal":
                    trace_sample.append({
                        "t": t, "is_smudge": is_smudge,
                        "p_deg": round(p_deg, 3), "clamp": int(act["use_clamp"]),
                        "cost": round(ev["total_cost"], 3),
                    })

            if method == "diff_afterimage_activecal":
                det_lags.append(detected_at if detected_at is not None else (n_episodes - shift_at))

        results[method] = {
            "clean_prefix_cost": round(float(np.mean(pre_costs)), 4),
            "clean_prefix_false_lock_pct": round(float(np.mean(pre_locks) * 100.0), 2),
            "post_smudge_cost": round(float(np.mean(post_costs)), 4),
            "post_smudge_clamp_pct": round(float(np.mean(post_locks) * 100.0), 1),
            "post_smudge_defect_pct": round(float(np.mean(post_defs) * 100.0), 2),
            "mean_detect_episodes": round(float(np.mean(det_lags)), 2) if det_lags else None,
        }
        if trace_sample:
            results["_activecal_seed0_trace"] = trace_sample
    return results


def main():
    t_all = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    EV_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Diff-Afterimage (MuJoCo 3.17 + ImageNet-1K ResNet-18) on {device} ===")

    insp_path = RUN_DIR / "frozen_resnet18_inspector.pt"
    ckpt = torch.load(insp_path, map_location=device, weights_only=True)
    inspector = build_resnet18_inspector(pretrained=False).to(device)
    inspector.load_state_dict(ckpt["state_dict"])
    inspector.eval()
    for p in inspector.parameters():
        p.requires_grad_(False)

    bench = MuJoCoBench(width=224, height=224)

    # 1. Collect / load train & val_in rollouts STRICTLY on azimuth in [0, 180), M in {1, 2}
    train_data = collect_rollout_dataset(bench, inspector, device, "train", seed_start=15000, n_configs=2400, cache_path=RUN_DIR / "train_rollouts.npz")
    val_data = collect_rollout_dataset(bench, inspector, device, "val_in", seed_start=32000, n_configs=320, cache_path=RUN_DIR / "val_rollouts.npz")
    dp_data = collect_direct_policy_targets(bench, n_scenes=750, seed_start=20000, cache_path=RUN_DIR / "dp_targets.npz")

    # 2. Train or load 3 seeds each for Diff-Afterimage (SE3), WorldFrame-Field (ablation), Direct-Policy (SE3)
    se3_models, wf_models, dp_models = [], [], []
    train_log = {"se3": [], "world_frame": [], "direct_policy": []}
    val_tensors = tuple(torch.from_numpy(val_data[k]).to(device) for k in ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "cam_eye", "reps"))

    def _eval_val_nll(m: ContinuousIdentifiabilityField) -> float:
        m.eval()
        with torch.no_grad():
            vfxy, vfyaw, voxy, vodim, vomask, vceye, vreps = val_tensors
            vl = m.forward_logits(vfxy, vfyaw, voxy, vodim, vomask, vceye)
            return round(float(0.5 * (F.cross_entropy(vl[:, 0, :], vreps[:, 0]) + F.cross_entropy(vl[:, 1, :], vreps[:, 1])).item()), 4)

    for sd in SEEDS:
        p_se3 = RUN_DIR / f"se3_field_s{sd}.pt"
        if p_se3.exists():
            m_se3 = ContinuousIdentifiabilityField(use_se3=True, hidden=64).to(device)
            m_se3.load_state_dict(torch.load(p_se3, map_location=device, weights_only=True))
            info_se3 = {"val_nll": _eval_val_nll(m_se3), "n_params": sum(p.numel() for p in m_se3.parameters())}
        else:
            m_se3, info_se3 = train_field_model(train_data, val_data, use_se3=True, seed=sd, device=device, epochs=150)
            torch.save(m_se3.state_dict(), p_se3)
        se3_models.append(m_se3)
        train_log["se3"].append({"seed": sd, **info_se3})

        p_wf = RUN_DIR / f"worldframe_field_s{sd}.pt"
        if p_wf.exists():
            m_wf = ContinuousIdentifiabilityField(use_se3=False, hidden=64).to(device)
            m_wf.load_state_dict(torch.load(p_wf, map_location=device, weights_only=True))
            info_wf = {"val_nll": _eval_val_nll(m_wf), "n_params": sum(p.numel() for p in m_wf.parameters())}
        else:
            m_wf, info_wf = train_field_model(train_data, val_data, use_se3=False, seed=sd, device=device, epochs=150)
            torch.save(m_wf.state_dict(), p_wf)
        wf_models.append(m_wf)
        train_log["world_frame"].append({"seed": sd, **info_wf})

        p_dp = RUN_DIR / f"direct_policy_s{sd}.pt"
        if p_dp.exists():
            m_dp = DirectPolicySE3(hidden=64).to(device)
            m_dp.load_state_dict(torch.load(p_dp, map_location=device, weights_only=True))
            m_dp.eval()
        else:
            m_dp = train_direct_policy(dp_data, seed=sd, device=device, epochs=120)
            torch.save(m_dp.state_dict(), p_dp)
        dp_models.append(m_dp)
        train_log["direct_policy"].append({"seed": sd, "n_params": sum(p.numel() for p in m_dp.parameters())})
        print(f"  Seed {sd}: SE3 val_nll={info_se3['val_nll']:.4f} | WorldFrame val_nll={info_wf['val_nll']:.4f}", flush=True)

    # 3. Validation gate on val_in (60 scenes, seeds 35000..35059, [0°, 180°))
    print("\n[Validation] Running validation check on 60 val_in scenes ([0°, 180°), M in {1,2})...")
    val_scenes = [sample_scene(35000 + i, split="val_in") for i in range(60)]
    val_summary, _ = eval_split_regime(bench, inspector, device, val_scenes, REGIMES["standard"], se3_models, wf_models, dp_models)
    print("[Validation] standard mean_cost:", {k: v["mean_cost"] for k, v in val_summary.items() if not k.startswith("_")})

    # Write pre-test SHA-256 Lock Manifest BEFORE touching held-out test splits!
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulator": "MuJoCo 3.17.0 (224x224 OpenGL PBR)",
        "frozen_vision_backbone": "torchvision.models.resnet18(IMAGENET1K_V1)",
        "seeds": SEEDS,
        "code_sha256": {
            p: sha256_file(Path(p))
            for p in (
                "mujoco_afterimage/env_mj.py",
                "mujoco_afterimage/train_inspector.py",
                "mujoco_afterimage/diff_afterimage.py",
                "mujoco_afterimage/run_diff_afterimage.py",
            )
        },
        "checkpoint_sha256": {
            "frozen_resnet18_inspector.pt": sha256_file(insp_path),
            **{f"se3_field_s{sd}.pt": sha256_file(RUN_DIR / f"se3_field_s{sd}.pt") for sd in SEEDS},
            **{f"worldframe_field_s{sd}.pt": sha256_file(RUN_DIR / f"worldframe_field_s{sd}.pt") for sd in SEEDS},
            **{f"direct_policy_s{sd}.pt": sha256_file(RUN_DIR / f"direct_policy_s{sd}.pt") for sd in SEEDS},
        },
        "disjoint_splits": {
            "train_rollouts": "seeds 15000..17399, az [0,180), el [20,38], M in {1,2}",
            "val_in": "seeds 35000..35059, az [0,180), el [20,38], M in {1,2}",
            "test_in_hemi": "seeds 70000..70099 (n=100), az [0,180), el [20,38], M in {1,2}",
            "test_ood_hemi": "seeds 80000..80099 (n=100), az [180,360), el [16,45], M in {1,2,3}",
            "smudge_stream": "seeds 85000..85059 (n=60), az [180,360), el [16,45], M in {1,2,3}, smudge t>=15",
        },
        "validation_summary": val_summary,
        "training_log": train_log,
    }
    (EV_DIR / "manifest_lock.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Lock] SHA-256 lock written to {EV_DIR / 'manifest_lock.json'}")

    # 4. Run LOCKED Held-Out Evaluation ONCE!
    print("\n[Test 1/3] Evaluating test_in_hemi (100 scenes, [0°, 180°), standard)...")
    test_in_scenes = [sample_scene(70000 + i, split="test_in") for i in range(100)]
    res_in_std, rows_in_std = eval_split_regime(bench, inspector, device, test_in_scenes, REGIMES["standard"], se3_models, wf_models, dp_models)

    print("\n[Test 2/3] Evaluating test_ood_hemi (100 UNSEEN OPPOSITE HEMISPHERE scenes [180°, 360°) + M=3 clutter) across 4 zero-shot economic regimes...")
    test_ood_scenes = [sample_scene(80000 + i, split="test_ood_hemi") for i in range(100)]
    res_ood = {}
    rows_ood_all = {}
    for rname in ("standard", "low_stakes", "high_stakes", "blackout"):
        print(f"  -> Regime: {rname}")
        summ, rws = eval_split_regime(bench, inspector, device, test_ood_scenes, REGIMES[rname], se3_models, wf_models, dp_models)
        res_ood[rname] = summ
        rows_ood_all[rname] = rws

    print("\n[Test 3/3] Evaluating zero-label ActiveCal (BOCPD) on 60-episode mid-shift MuJoCo lens smudge stream (unseen opposite hemisphere)...")
    res_smudge = run_online_smudge_stream(bench, inspector, device, se3_models, dp_models, n_episodes=60, shift_at=15)

    bench.close()

    full_results = {
        "elapsed_sec": round(time.time() - t_all, 1),
        "test_in_hemi_standard": res_in_std,
        "test_ood_hemi": res_ood,
        "smudge_shift_ood": res_smudge,
    }
    (EV_DIR / "heldout_results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    # Save exact paired per-scene rows for CPU-only PyTorch-free independent verification!
    rows_payload = {
        "test_in_hemi_standard": rows_in_std,
        "test_ood_hemi_standard": rows_ood_all["standard"],
        "test_ood_hemi_low_stakes": rows_ood_all["low_stakes"],
        "test_ood_hemi_high_stakes": rows_ood_all["high_stakes"],
        "test_ood_hemi_blackout": rows_ood_all["blackout"],
    }
    (EV_DIR / "heldout_rows.json").write_text(json.dumps(rows_payload), encoding="utf-8")

    print("\n================ HELD-OUT SUMMARY ================")
    print("test_in_hemi (standard):", {k: (v["mean_cost"], v["defect_pct"]) for k, v in res_in_std.items() if not k.startswith("_")})
    for rname in ("standard", "low_stakes", "high_stakes", "blackout"):
        print(f"test_ood_hemi ({rname:11s}):", {k: (v["mean_cost"], v["defect_pct"], v["clamp_pct"]) for k, v in res_ood[rname].items() if not k.startswith("_")})
    print("smudge_shift_ood:", {k: v for k, v in res_smudge.items() if not k.startswith("_")})
    print(f"Total elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
