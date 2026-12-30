"""Neural Revision Backend for Afterimage Warehouse (Mounts EvidenceRevisionWorldModelV5 into afterimage_core).

Hardened per track-b-v5-review/NEXT_FOR_NEON.md:
  - Resamples recorded paths using ACTUAL supplied timestamps (handles irregular timestamps!).
  - Evaluates each observation's nominal reference at its recorded layout + mass (obs_layout, mass_kg).
  - Uses continuous swept segment-to-box clearance between sampled points & labels risks approximate.
  - Verifies checkpoint identity (SHA-256 + warehouse feature-contract check; refuses Track B 0.36M ckpt!).
  - Degrades cleanly on machines without PyTorch or without a local checkpoint (missing_torch / missing_weights).
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .world_model import OperatingMode, TrajectoryForecast
from .world_state import ObservationRecord, WorldRepresentation
from .warehouse_scene import _dist_xz_box, simulate_warehouse_rollout

HORIZON = 24
WAREHOUSE_DURATION_S = 2.0
DEFAULT_WAREHOUSE_CKPT = Path(__file__).resolve().parent.parent / "artifacts" / "revision" / "warehouse_revision_5m.pt"


def capture_warehouse_obs_layout(world: WorldRepresentation) -> dict[str, Any]:
    """Snapshot the observation-time layout & physics assumptions for accurate later comparison."""
    pkg = world.entities["pkg_01"]
    conv = world.entities["conv_01"]
    bar = world.entities["barrier_01"]
    frag = world.entities["fragile_01"]
    return {
        "pkg_pose": [float(x) for x in pkg.pose],
        "mass_kg": float(pkg.properties["mass_kg"].value),
        "friction": float(pkg.properties["friction"].value),
        "gravity": float(world.global_properties["gravity"].value),
        "conv_pose": [float(x) for x in conv.pose],
        "conv_size": [float(x) for x in conv.size],
        "conv_zone_x": [float(x) for x in conv.machinery_params["zone_x"]],
        "conv_zone_z": [float(x) for x in conv.machinery_params["zone_z"]],
        "barrier_pose": [float(x) for x in bar.pose],
        "fragile_pose": [float(x) for x in frag.pose],
    }


def apply_warehouse_obs_layout(world: WorldRepresentation, obs: ObservationRecord) -> WorldRepresentation:
    """Return a clean copy of world restored to the observation-time layout & mass."""
    w = copy.deepcopy(world)
    lay = obs.obs_layout
    if isinstance(lay, dict):
        w.entities["pkg_01"].pose = [float(x) for x in lay.get("pkg_pose", w.entities["pkg_01"].pose)]
        w.entities["pkg_01"].properties["mass_kg"].value = float(lay.get("mass_kg", obs.mass_kg or w.entities["pkg_01"].properties["mass_kg"].value))
        w.entities["pkg_01"].properties["friction"].value = float(lay.get("friction", w.entities["pkg_01"].properties["friction"].value))
        w.global_properties["gravity"].value = float(lay.get("gravity", w.global_properties["gravity"].value))
        w.entities["conv_01"].pose = [float(x) for x in lay.get("conv_pose", w.entities["conv_01"].pose)]
        w.entities["conv_01"].size = [float(x) for x in lay.get("conv_size", w.entities["conv_01"].size)]
        if "conv_zone_x" in lay and "conv_zone_z" in lay:
            w.entities["conv_01"].machinery_params["zone_x"] = [float(x) for x in lay["conv_zone_x"]]
            w.entities["conv_01"].machinery_params["zone_z"] = [float(x) for x in lay["conv_zone_z"]]
        w.entities["barrier_01"].pose = [float(x) for x in lay.get("barrier_pose", w.entities["barrier_01"].pose)]
        w.entities["fragile_01"].pose = [float(x) for x in lay.get("fragile_pose", w.entities["fragile_01"].pose)]
    elif obs.mass_kg is not None:
        w.entities["pkg_01"].properties["mass_kg"].value = float(obs.mass_kg)
    return w


def resample_path_by_timestamps(
    path: list[list[float]],
    timestamps: list[float] | None,
    horizon: int = HORIZON,
    duration_s: float = WAREHOUSE_DURATION_S,
) -> np.ndarray:
    """Interpolate a [L, 3] path onto a fixed physical time grid [0..duration_s] using actual timestamps."""
    arr = np.asarray(path, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros((horizon, 3), dtype=np.float32)
    if len(arr) == 1:
        return np.repeat(arr, horizon, axis=0)
    if timestamps is not None and len(timestamps) == len(arr):
        src_t = np.asarray(timestamps, dtype=np.float32)
        if np.all(np.diff(src_t) > 0):
            dst_t = np.linspace(float(src_t[0]), float(src_t[-1]), horizon, dtype=np.float32)
        else:
            src_t = np.linspace(0.0, float(duration_s), len(arr), dtype=np.float32)
            dst_t = np.linspace(0.0, float(duration_s), horizon, dtype=np.float32)
    else:
        src_t = np.linspace(0.0, float(duration_s), len(arr), dtype=np.float32)
        dst_t = np.linspace(0.0, float(duration_s), horizon, dtype=np.float32)
    out = np.empty((horizon, 3), dtype=np.float32)
    for j in range(3):
        out[:, j] = np.interp(dst_t, src_t, arr[:, j])
    return out


# Keep legacy alias for train_warehouse_model compatibility
def resample_path_np(path: list[list[float]], horizon: int = HORIZON) -> np.ndarray:
    return resample_path_by_timestamps(path, None, horizon=horizon)


def extract_warehouse_public_geometry(world: WorldRepresentation) -> np.ndarray:
    """Extract 16-D public warehouse geometry vector (strictly NO hidden belt params, NO bay goal!)."""
    pkg = world.entities["pkg_01"]
    conv = world.entities["conv_01"]
    bar = world.entities["barrier_01"]
    frag = world.entities["fragile_01"]
    g = np.zeros(16, dtype=np.float32)
    g[0] = float(pkg.properties["mass_kg"].value) / 10.0
    g[1] = float(pkg.properties["friction"].value)
    g[2] = float(world.global_properties["gravity"].value) / 10.0
    g[3] = float(pkg.pose[0]) / 10.0
    g[4] = float(pkg.pose[2]) / 5.0
    g[5] = float(conv.pose[0]) / 10.0
    g[6] = float(conv.pose[2]) / 5.0
    g[7] = float(conv.size[0]) / 5.0
    g[8] = float(conv.size[2]) / 5.0
    g[9] = float(bar.pose[0]) / 10.0
    g[10] = float(bar.pose[2]) / 5.0
    g[11] = float(frag.pose[0]) / 10.0
    g[12] = float(frag.pose[2]) / 5.0
    return g


def extract_warehouse_candidate_tokens(
    world: WorldRepresentation,
    actions: list[list[float]],
    nominal_forecasts: list[TrajectoryForecast],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode N nominal warehouse trajectories into [N, 168] tokens and [N, 24, 3] paths."""
    g_pub = extract_warehouse_public_geometry(world)
    n = len(actions)
    mass = float(world.entities["pkg_01"].properties["mass_kg"].value)
    tokens = np.zeros((n, 168), dtype=np.float32)
    nom_paths = np.zeros((n, HORIZON, 3), dtype=np.float32)

    for i, (act, fc) in enumerate(zip(actions, nominal_forecasts)):
        u = np.array([float(act[0]), float(act[1]), float(act[2]), mass / 10.0], dtype=np.float32)
        p = resample_path_by_timestamps(fc.path, fc.timestamps, HORIZON)
        nom_paths[i] = p
        v = np.zeros_like(p)
        v[1:] = p[1:] - p[:-1]
        ctx4 = np.array([
            min(5.0, float(fc.min_obstacle_clearance_m)) / 5.0,
            min(5.0, float(fc.min_hazard_clearance_m)) / 5.0,
            1.0 if fc.touched_conveyor else 0.0,
            min(12.0, math.hypot(float(act[0]), float(act[2]))) / 12.0,
        ], dtype=np.float32)
        off = 0
        tokens[i, off: off + 4] = u; off += 4
        tokens[i, off: off + HORIZON * 3] = p.reshape(-1); off += HORIZON * 3
        tokens[i, off: off + HORIZON * 3] = v.reshape(-1); off += HORIZON * 3
        tokens[i, off: off + 4] = ctx4; off += 4
        tokens[i, off: off + 16] = g_pub
    return tokens, nom_paths


def extract_warehouse_history_tokens(
    world: WorldRepresentation,
    observations: list[ObservationRecord],
    *,
    max_obs: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode up to 4 recorded warehouse clips using actual observation timestamps and observation-time layouts."""
    hist = np.zeros((max_obs, HORIZON, 33), dtype=np.float32)
    mask = np.zeros((max_obs,), dtype=np.bool_)
    norm_time = np.linspace(0.0, 1.0, HORIZON, dtype=np.float32)

    recent = observations[-max_obs:]
    for m_idx, obs in enumerate(recent):
        mask[m_idx] = True
        w_at_obs = apply_warehouse_obs_layout(world, obs)
        obs_mass = float(w_at_obs.entities["pkg_01"].properties["mass_kg"].value)
        g_obs = extract_warehouse_public_geometry(w_at_obs)
        nom_sim = simulate_warehouse_rollout(
            w_at_obs, obs.action,
            override_belt_accel_x=0.0, override_belt_drift_z=0.0, override_load_sens=0.0,
        )

        # Align BOTH observed path and nominal path onto the SAME physical time grid!
        p_obs = resample_path_by_timestamps(obs.actor_path, obs.timestamps, HORIZON)
        p_nom = resample_path_by_timestamps(nom_sim["path"], nom_sim["timestamps"], HORIZON)
        res = p_obs - p_nom
        dres = np.zeros_like(res)
        dres[1:] = res[1:] - res[:-1]
        u = np.array([float(obs.action[0]), float(obs.action[1]), float(obs.action[2]), obs_mass / 10.0], dtype=np.float32)

        hist[m_idx, :, 0:4] = u[None, :]
        hist[m_idx, :, 4:7] = p_nom
        hist[m_idx, :, 7:10] = p_obs
        hist[m_idx, :, 10:13] = res
        hist[m_idx, :, 13:16] = dres
        hist[m_idx, :, 16] = norm_time
        hist[m_idx, :, 17:33] = g_obs[None, :]
    return hist, mask


def simulate_warehouse_nonlinear_belt(
    world: WorldRepresentation,
    action: list[float],
    *,
    base_ax: float = 0.85,
    skew_dz: float = 1.95,
    spatial_shear: float = 1.65,
    speed_slip: float = 0.22,
    load_sens: float = 0.35,
    dt: float = 0.02,
    seconds: float = 2.0,
) -> dict[str, Any]:
    """Non-scalar spatially-varying & speed-dependent conveyor belt reference."""
    pkg = world.entities["pkg_01"]
    conv = world.entities["conv_01"]
    barrier = world.entities["barrier_01"]
    fragile = world.entities["fragile_01"]

    mass = float(pkg.properties["mass_kg"].value)
    mu = float(pkg.properties["friction"].value)
    g = float(world.global_properties["gravity"].value)
    pkg_r = max(pkg.size[0], pkg.size[2]) * 0.5
    zx0, zx1 = conv.machinery_params["zone_x"]
    zz0, zz1 = conv.machinery_params["zone_z"]
    cx = 0.5 * (zx0 + zx1)
    cz = 0.5 * (zz0 + zz1)
    half_len = max(0.5, 0.5 * (zx1 - zx0))
    half_wid = max(0.25, 0.5 * (zz1 - zz0))

    scale_m = math.sqrt(2.0 / max(0.5, mass))
    x, y, z = float(pkg.pose[0]), float(pkg.pose[1]), float(pkg.pose[2])
    vx, vz = float(action[0]) * scale_m, float(action[2]) * scale_m

    steps = int(round(seconds / dt))
    stride = max(1, int(round(0.1 / dt)))
    ts = [0.0]
    path = [[round(x, 4), round(y, 4), round(z, 4)]]
    haz_hit = False
    obs_hit = False
    min_haz = 99.0
    min_obs = 99.0
    touched_conveyor = False

    bx, bz = float(barrier.pose[0]), float(barrier.pose[2])
    bhx, bhz = barrier.size[0] * 0.5, barrier.size[2] * 0.5
    fx, fz = float(fragile.pose[0]), float(fragile.pose[2])
    fhx, fhz = fragile.size[0] * 0.5, fragile.size[2] * 0.5

    for k in range(1, steps + 1):
        in_conv = (zx0 <= x <= zx1) and (zz0 <= z <= zz1)
        if in_conv:
            touched_conveyor = True
            u_x = (x - cx) / half_len
            u_z = (z - cz) / half_wid
            load_factor = 1.0 + load_sens * (mass - 2.0) / 2.0
            ax_local = (base_ax * (1.0 - speed_slip * max(0.0, vx - 3.5)) - 0.55 * u_x) * load_factor
            dz_local = (skew_dz * (0.65 + 0.70 * u_x) + spatial_shear * u_z) * load_factor
            vx += ax_local * dt
            vz += dz_local * dt

        spd = math.hypot(vx, vz)
        if spd > 1e-4:
            decel = mu * g * dt
            nxt = max(0.0, spd - decel)
            vx *= nxt / spd
            vz *= nxt / spd

        x += vx * dt
        z += vz * dt

        d_obs = _dist_xz_box(x, z, bx, bz, bhx, bhz) - pkg_r
        if d_obs < min_obs:
            min_obs = d_obs
        if d_obs <= 0.0:
            obs_hit = True
            vx *= -0.25
            vz *= -0.25

        d_haz = _dist_xz_box(x, z, fx, fz, fhx, fhz) - pkg_r
        if d_haz < min_haz:
            min_haz = d_haz
        if d_haz <= 0.0:
            haz_hit = True

        if k % stride == 0 or k == steps:
            ts.append(round(k * dt, 4))
            path.append([round(x, 4), round(y, 4), round(z, 4)])

    return {
        "timestamps": ts, "path": path, "end_pos": path[-1],
        "hazard_hit": haz_hit, "obstacle_hit": obs_hit,
        "min_hazard_clearance_m": round(min_haz, 4), "min_obstacle_clearance_m": round(min_obs, 4),
        "touched_conveyor": touched_conveyor,
    }


def _reeval_warehouse_hazards_swept(
    world: WorldRepresentation, path_np: np.ndarray, *, substeps: int = 8
) -> tuple[bool, bool, float, float]:
    """Continuous swept-segment clearance between sampled points (avoids tunneling through narrow obstacles)."""
    pkg = world.entities["pkg_01"]
    bar = world.entities["barrier_01"]
    frag = world.entities["fragile_01"]
    pkg_r = max(pkg.size[0], pkg.size[2]) * 0.5
    bx, bz = float(bar.pose[0]), float(bar.pose[2])
    bhx, bhz = bar.size[0] * 0.5, bar.size[2] * 0.5
    fx, fz = float(frag.pose[0]), float(frag.pose[2])
    fhx, fhz = frag.size[0] * 0.5, frag.size[2] * 0.5

    if len(path_np) >= 2 and substeps > 1:
        alphas = np.linspace(0.0, 1.0, substeps, endpoint=False, dtype=np.float64)[None, :, None]
        p0 = path_np[:-1, None, :]
        p1 = path_np[1:, None, :]
        swept = (p0 + alphas * (p1 - p0)).reshape(-1, 3)
        pts = np.vstack([swept, path_np[-1:]])
    else:
        pts = path_np

    dx_o = np.maximum(0.0, np.abs(pts[:, 0] - bx) - bhx)
    dz_o = np.maximum(0.0, np.abs(pts[:, 2] - bz) - bhz)
    min_obs = float(np.min(np.hypot(dx_o, dz_o) - pkg_r))

    dx_h = np.maximum(0.0, np.abs(pts[:, 0] - fx) - fhx)
    dz_h = np.maximum(0.0, np.abs(pts[:, 2] - fz) - fhz)
    min_haz = float(np.min(np.hypot(dx_h, dz_h) - pkg_r))
    return bool(min_haz <= 0.0), bool(min_obs <= 0.0), round(min_haz, 4), round(min_obs, 4)


_CACHED_MODEL: dict[str, Any] = {}


def inspect_warehouse_checkpoint(checkpoint_path: Path | None = None) -> dict[str, Any]:
    """Identify local warehouse checkpoint (SHA-256 + status) without substituting benchmark weights."""
    ckpt = checkpoint_path or DEFAULT_WAREHOUSE_CKPT
    if not ckpt.is_file():
        return {"exists": False, "path": str(ckpt), "checkpoint_sha256": "NONE", "status": "missing_weights"}
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    return {"exists": True, "path": str(ckpt), "checkpoint_sha256": h[:16], "status": "present"}


def _load_warehouse_neural_model(checkpoint_path: Path | None = None):
    """Lazy-load EvidenceRevisionWorldModelV5 in-process (reused across persistent worker calls!)."""
    ckpt = checkpoint_path or DEFAULT_WAREHOUSE_CKPT
    info = inspect_warehouse_checkpoint(ckpt)
    key = f"{ckpt.resolve()}:{info['checkpoint_sha256']}"
    if key in _CACHED_MODEL:
        return _CACHED_MODEL[key]

    try:
        import torch
        from track_b_v5.model_v5 import EvidenceRevisionWorldModelV5
    except Exception:
        return (None, None, "missing_torch", "NONE", {})

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = EvidenceRevisionWorldModelV5().to(dev).eval()
    status = "missing_weights"
    ckpt_hash = "NONE"
    meta: dict[str, Any] = {}

    if info["exists"]:
        blob = torch.load(ckpt, map_location=dev, weights_only=True)
        meta = blob.get("meta", {})
        # Refuse substituting non-warehouse benchmark checkpoints (e.g. Track B 0.36M or arm/tabletop ckpt!)
        if meta.get("domain") != "warehouse_linear_and_nonlinear":
            raise ValueError(f"Checkpoint {ckpt.name} is not a warehouse-contract checkpoint (domain={meta.get('domain')})!")
        model.load_state_dict(blob["state_dict"])
        model.is_trained = bool(blob.get("is_trained", True))
        model.optimizer_steps_run = int(blob.get("optimizer_steps_run", 0))
        ckpt_hash = info["checkpoint_sha256"]
        status = "trained_checkpoint" if model.is_trained else "untrained_zero_delta"

    entry = (model, dev, status, ckpt_hash, meta)
    _CACHED_MODEL[key] = entry
    return entry


class NeuralWarehouseRevisionBackend:
    """Revises 256 nominal warehouse forecasts using EvidenceRevisionWorldModelV5 conditioned on raw observations."""

    mode = OperatingMode.HYBRID_REVISION

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        self.checkpoint_path = checkpoint_path
        self.last_timing_ms: float = 0.0
        self.last_neural_status: str = "uninitialized"
        self.last_checkpoint_sha256: str = "NONE"
        self.last_device: str = "cpu"
        self.last_within_family_note: str = "Within-family synthetic test case (trained on linear & nonlinear belt families)."

    def forecast_batch(
        self,
        world: WorldRepresentation,
        action_ids: list[str],
        actions: list[list[float]],
        *,
        cached_nominal: list[TrajectoryForecast] | None = None,
    ) -> list[TrajectoryForecast]:
        t0 = time.perf_counter()
        # Always compute clean zero-belt nominal rollouts (strictly independent of any analytical belt fit!)
        nom_fcs: list[TrajectoryForecast] = []
        for aid, act in zip(action_ids, actions):
            r = simulate_warehouse_rollout(world, act, override_belt_accel_x=0.0, override_belt_drift_z=0.0, override_load_sens=0.0)
            nom_fcs.append(TrajectoryForecast(
                action_id=aid, action=list(act), timestamps=r["timestamps"], path=r["path"], end_pos=r["end_pos"],
                hazard_hit=r["hazard_hit"], obstacle_hit=r["obstacle_hit"],
                min_hazard_clearance_m=r["min_hazard_clearance_m"], min_obstacle_clearance_m=r["min_obstacle_clearance_m"],
                contact_status="simulated_nominal", uncertainty_m=0.08, invalid_prob=0.0,
                touched_conveyor=r["touched_conveyor"], mode_used=self.mode.value, source_revision=world.revision,
            ))

        model, dev, status, ckpt_hash, _ = _load_warehouse_neural_model(self.checkpoint_path)
        self.last_checkpoint_sha256 = ckpt_hash
        self.last_device = dev.type if dev is not None else "cpu"

        if not world.observations:
            self.last_neural_status = f"no_evidence:{status}"
            self.last_timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return nom_fcs

        if model is None or status in ("missing_torch", "missing_weights"):
            self.last_neural_status = status
            self.last_timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            for fc in nom_fcs:
                fc.contact_status = f"neural_{status}_nominal_fallback"
                fc.epistemic_label = f"neural_{status}"
            return nom_fcs

        import torch
        self.last_neural_status = status
        cand_np, pnom_np = extract_warehouse_candidate_tokens(world, actions, nom_fcs)
        hist_np, mask_np = extract_warehouse_history_tokens(world, world.observations)

        with torch.inference_mode():
            cand_t = torch.from_numpy(cand_np).to(dev)
            pnom_t = torch.from_numpy(pnom_np).to(dev)
            hist_t = torch.from_numpy(hist_np).to(dev)
            mask_t = torch.from_numpy(mask_np).to(dev)
            out = model.revise_from_cache(
                model.encode_nominal_cache(cand_t),
                model.encode_evidence(hist_t, mask_t),
                pnom_t,
                domain="tabletop",
            )
            delta_np = out["delta_p"].detach().cpu().numpy()
            sigma_np = out["sigma_m"].detach().cpu().numpy().reshape(-1)
            inv_np = out["invalid_prob"].detach().cpu().numpy().reshape(-1)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

        src_t = np.linspace(0.0, WAREHOUSE_DURATION_S, HORIZON, dtype=np.float64)
        out_fcs: list[TrajectoryForecast] = []
        for i, fc in enumerate(nom_fcs):
            d_i = delta_np[i]
            if float(np.max(np.abs(d_i))) == 0.0:
                fc_copy = copy.deepcopy(fc)
                fc_copy.uncertainty_m = round(float(sigma_np[i]), 4)
                fc_copy.invalid_prob = round(float(inv_np[i]), 4)
                fc_copy.contact_status = "neural_zero_delta_nominal"
                fc_copy.epistemic_label = f"neural_{status}"
                out_fcs.append(fc_copy)
                continue

            orig_p = np.asarray(fc.path, dtype=np.float64)
            dst_t = np.asarray(fc.timestamps, dtype=np.float64)
            d_interp = np.column_stack([np.interp(dst_t, src_t, d_i[:, j]) for j in range(3)])
            d_interp[:, 1] = 0.0
            new_p = orig_p + d_interp
            haz, obs_h, mh, mo = _reeval_warehouse_hazards_swept(world, new_p)
            pts_list = np.round(new_p, 4).tolist()
            out_fcs.append(TrajectoryForecast(
                action_id=fc.action_id, action=fc.action, timestamps=fc.timestamps,
                path=pts_list, end_pos=pts_list[-1],
                hazard_hit=haz, obstacle_hit=obs_h,
                min_hazard_clearance_m=mh, min_obstacle_clearance_m=mo,
                contact_status="neural_revised_approximate_swept_clearance",
                uncertainty_m=round(float(sigma_np[i]), 4),
                invalid_prob=round(float(inv_np[i]), 4),
                touched_conveyor=fc.touched_conveyor,
                mode_used=OperatingMode.HYBRID_REVISION.value,
                source_revision=world.revision,
                epistemic_label=f"neural_{status}_approximate_clearance",
            ))

        self.last_timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return out_fcs
