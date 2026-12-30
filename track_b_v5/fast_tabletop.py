"""Track B v5 Vectorized Tabletop Spatial-Overlap Predictor (Fair Analytical Baseline).

Ports the exact array equations from track-b-v4-review/compare.py while leaving the
simple reference implementation in track_b_v2/rivals.py completely untouched.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from track_b_v3.predictors import _reevaluate_tabletop_hazards_and_contacts


def batched_tabletop_spatial_overlap_correction(
    base_rows: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Exact vectorized NumPy equivalent of track_b_v2.rivals._tabletop_spatial_overlap_correction."""
    if not base_rows:
        return [], []
    # Check uniform path length for fast 3D tensorization; fallback gracefully if variable lengths occur
    lens = {len(r["actor_path"]) for r in base_rows}
    if len(lens) != 1:
        from track_b_v2.rivals import _tabletop_spatial_overlap_correction
        return _tabletop_spatial_overlap_correction(base_rows, observations, obs_base_rows)

    p = np.asarray([r["actor_path"] for r in base_rows], dtype=np.float64)
    x = p[:, :, [0, 2]]
    vel = np.diff(x, axis=1, prepend=x[:, :1])
    speed = np.linalg.norm(vel, axis=-1)
    unit = vel / np.maximum(speed, 1e-12)[..., None]

    s = np.zeros_like(vel)
    denom = np.full(speed.shape, 0.18, dtype=np.float64)
    over = np.zeros(len(base_rows), dtype=np.float64)
    max_end_err = 0.0

    for obs, br in zip(observations, obs_base_rows):
        b = np.asarray(br["actor_path"], dtype=np.float64)
        op = np.asarray(obs["actor_path"], dtype=np.float64)
        n = min(len(b), len(op))
        if n < 3:
            continue
        b = b[:n]
        res = op[:n] - b
        e = float(np.linalg.norm(res[-1]))
        if e > max_end_err:
            max_end_err = e

        bxz = b[:, [0, 2]]
        bv = np.diff(bxz, axis=0, prepend=bxz[:1])
        move = np.linalg.norm(bv, axis=1) > 0.01
        if not np.any(move):
            continue
        d = np.diff(res[:, [0, 2]], axis=0, prepend=res[:1, [0, 2]])[move]
        bu = bv[move] / np.linalg.norm(bv[move], axis=1, keepdims=True)
        along = (bu * d).sum(axis=1)
        perp = d - along[:, None] * bu
        xy = bxz[move]

        sq = (x[:, :, 0, None] - xy[:, 0]) ** 2 + (x[:, :, 1, None] - xy[:, 1]) ** 2
        j = sq.argmin(axis=-1)
        w = np.exp(-0.5 * np.take_along_axis(sq, j[..., None], axis=-1)[..., 0] / (0.55 ** 2))
        w[(w < 0.02) | (speed < 1e-4)] = 0.0
        denom += w
        s += w[..., None] * (along[j][..., None] * unit + perp[j])
        if e > 0.045:
            over = np.maximum(over, w.max(axis=1))

    if max_end_err <= 0.045:
        return copy.deepcopy(base_rows), [0.06] * len(base_rows)

    p[:, :, [0, 2]] += np.cumsum(s / denom[..., None], axis=1)
    uncs = [round(float(0.07 + max_end_err * (0.25 + 0.55 * (1.0 - w)) if w > 0.15 else 0.08), 4) for w in over]
    out_rows = []
    for src, pts in zip(base_rows, np.round(p, 4).tolist()):
        r = copy.deepcopy(src)
        r["actor_path"] = pts
        r["end_pos"] = pts[-1]
        out_rows.append(r)
    return out_rows, uncs


def apply_tabletop_spatial_correction_v5_fast(
    nominal_world: dict[str, Any],
    base_rows: list[dict[str, Any]],
    candidate_actions: list[list[float]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fast vectorized tabletop spatial correction with identical hazard re-evaluation to v3."""
    if "hidden_mechanism" in nominal_world:
        raise ValueError("Planner predictor MUST NOT receive hidden_mechanism!")
    t0 = time.perf_counter()
    max_obs_end_err = 0.0
    for obs, br in zip(observations, obs_base_rows):
        e = float(np.linalg.norm(np.asarray(obs["end_pos"]) - np.asarray(br["end_pos"])))
        max_obs_end_err = max(max_obs_end_err, e)
    effect_detected = max_obs_end_err > 0.045

    raw_corr, uncs = batched_tabletop_spatial_overlap_correction(base_rows, observations, obs_base_rows)
    checked_rows = [
        _reevaluate_tabletop_hazards_and_contacts(nominal_world, br, cr)
        for br, cr in zip(base_rows, raw_corr)
    ]
    changed_indices = [i for i, r in enumerate(checked_rows) if r["max_correction_shift_m"] > 0.05]
    return {
        "rows": checked_rows,
        "uncertainties": uncs,
        "effect_detected": effect_detected,
        "max_obs_end_err_m": round(max_obs_end_err, 4),
        "changed_indices": changed_indices,
        "reused_count": len(base_rows) - len(changed_indices),
        "resimulated_count": 0,
        "update_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
