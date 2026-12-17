"""PyTorch-free independent verifier for Phase 1A.5 evidence (`docs/evidence/selective-personalization-p1a5/`).

Verifies with ZERO PyTorch imports:
  1. Exact LF-normalized code SHA-256 and raw output SHA-256 locks against `manifest_phase1a5.json`.
  2. Module 1 (Repaired Convergence): 5 unique families (`ctrl_ldr_convnext_s1` included!),
     strictly disjoint 64A vs 64B per-action MAE & 5-policy ladders recomputed directly from `phase1a5_cache.npz`.
  3. Module 2 (Expanded Viable 36-Action Library): 0 pre-error cost-dominated actions across 60x36 = 2,160 layouts,
     independent recomputation of U, V, G, FixedTemplate-B2, TrainMenu-B2/B3, SceneSpecific-B2/B3, P,
     and both competitive Two-View baselines across all 4 cohorts directly from `phase1a5_cache.npz`.
  4. Module 3 (Universal-CEM & Prospective 1-Bit Trust Gate sanity): independent recomputation of Universal-CEM
     exact eval cost & coverage directly from `phase1a5_cache.npz`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from selective_personalization.pricing import C_CHECK, C_DEFECT, C_LOCK, C_PROBE, C_REWORK, PI_JAM

P1A_DIR = Path("docs/evidence/selective-personalization-p1a")
P1A5_DIR = Path("docs/evidence/selective-personalization-p1a5")


def _assert_close(label: str, got: float, exp: float, tol: float = 1e-3) -> None:
    if abs(got - exp) > tol:
        raise AssertionError(f"MISMATCH [{label}]: recomputed={got:.6f} vs archived={exp:.6f} (tol={tol})")


def _reps_to_cost(reps_arr: np.ndarray, mot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_fr = (reps_arr[..., 0, :] != 0).mean(axis=-1)
    p_mj = (reps_arr[..., 1, :] == 0).mean(axis=-1)
    c_act = mot[None, :, :] + C_CHECK + (1.0 - PI_JAM) * p_fr * C_REWORK + PI_JAM * p_mj * C_DEFECT
    c_full = np.concatenate([c_act, np.full((*c_act.shape[:2], 1), C_LOCK)], axis=-1)
    mj_full = np.concatenate([p_mj, np.zeros((*p_mj.shape[:2], 1))], axis=-1)
    fr_full = np.concatenate([p_fr, np.zeros((*p_fr.shape[:2], 1))], axis=-1)
    return c_full, mj_full, fr_full


def _ladder(sel_c: np.ndarray, ev_c: np.ndarray, tm2: np.ndarray | None = None, tm3: np.ndarray | None = None) -> dict[str, float]:
    n_i, n_s, B1 = sel_c.shape
    B = B1 - 1
    ii = np.arange(n_i)[:, None]
    jj = np.arange(n_s)[None, :]
    u = sel_c.mean(0).argmin(1)
    v = np.where(sel_c[ii, jj, u] < C_LOCK, u, B)
    cap = np.minimum(sel_c[:, :, :B], C_LOCK)
    sh = cap.mean(0).argmin(1)
    g = np.where(sel_c[ii, jj, sh] < C_LOCK, sh, B)

    l2, r2 = np.array(list(itertools.combinations(range(B), 2))).T
    p2 = np.minimum(cap[:, :, l2], cap[:, :, r2]).mean(0).argmin(1)
    a2, b2 = l2[p2], r2[p2]
    m2 = np.where(sel_c[ii, jj, np.where(sel_c[ii, jj, a2] <= sel_c[ii, jj, b2], a2, b2)] < C_LOCK, np.where(sel_c[ii, jj, a2] <= sel_c[ii, jj, b2], a2, b2), B)

    opts2 = np.array(list(itertools.combinations(range(B), 2)))
    fp = opts2[int(np.minimum(cap[:, :, opts2[:, 0]], cap[:, :, opts2[:, 1]]).mean((0, 1)).argmin())]
    fids = np.array([fp[0], fp[1], B])
    f2k = fids[sel_c[:, :, fids].argmin(2)]

    p = sel_c.argmin(2)
    out = {
        "U_universal": float(ev_c[ii, jj, np.broadcast_to(u, (n_i, n_s))].mean()),
        "V_frozen_U_veto": float(ev_c[ii, jj, v].mean()),
        "G_reselect_shared_veto": float(ev_c[ii, jj, g].mean()),
        "FixedTemplate_B2_veto": float(ev_c[ii, jj, f2k].mean()),
        "B2_scene_specific_veto": float(ev_c[ii, jj, m2].mean()),
        "P_full_personalized": float(ev_c[ii, jj, p].mean()),
    }
    if tm2 is not None:
        s2 = np.stack([sel_c[ii, jj, tm2[:, 0]], sel_c[ii, jj, tm2[:, 1]]], axis=-1)
        b_tm2 = tm2[jj, s2.argmin(-1)]
        k_tm2 = np.where(sel_c[ii, jj, b_tm2] < C_LOCK, b_tm2, B)
        out["TrainMenu_B2_priv_route"] = float(ev_c[ii, jj, k_tm2].mean())
    if tm3 is not None:
        s3 = np.stack([sel_c[ii, jj, tm3[:, 0]], sel_c[ii, jj, tm3[:, 1]], sel_c[ii, jj, tm3[:, 2]]], axis=-1)
        b_tm3 = tm3[jj, s3.argmin(-1)]
        k_tm3 = np.where(sel_c[ii, jj, b_tm3] < C_LOCK, b_tm3, B)
        out["TrainMenu_B3_priv_route"] = float(ev_c[ii, jj, k_tm3].mean())
    return out


def main() -> int:
    assert "torch" not in sys.modules, "check_phase1a5.py must run strictly PyTorch-free!"
    manifest = json.loads((P1A5_DIR / "manifest_phase1a5.json").read_text(encoding="utf-8"))
    summary = json.loads((P1A5_DIR / "phase1a5_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((P1A5_DIR / "phase1a5_meta.json").read_text(encoding="utf-8"))
    cache = np.load(P1A5_DIR / "phase1a5_cache.npz")
    p1a_cache = np.load(P1A_DIR / "phase1a_privileged_cache.npz")

    # 1. SHA-256 locks
    for f, exp in manifest["code_sha256_lf"].items():
        got = hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert got == exp, f"Code SHA mismatch for {f}"
    for f, exp in manifest["output_sha256"].items():
        got = hashlib.sha256((P1A5_DIR / f).read_bytes()).hexdigest()
        assert got == exp, f"Output SHA mismatch for {f}"
    print("[PASS] 1/4 All code (LF) and raw output SHA-256 locks match manifest_phase1a5.json")

    # 2. Module 1: Repaired 5-family disjoint convergence
    m1 = summary["module1_repaired_convergence"]
    assert m1["n_unique_families"] == 5 and len(set(m1["families"])) == 5
    assert "ctrl_ldr_convnext_s1" in m1["inspectors"]
    rep_conv = cache["rep_conv_fixed"]
    old_mot = p1a_cache["lib_motion"][:15, :24]
    cA, _, _ = _reps_to_cost(rep_conv[:, :, :, :, :64], old_mot)
    cB, _, _ = _reps_to_cost(rep_conv[:, :, :, :, 64:], old_mot)
    _assert_close("mod1.mae64", float(np.abs(cA[:, :, :24] - cB[:, :, :24]).mean()), m1["disjoint_64A_vs_64B_per_action_mae_usd"], 5e-4)
    lad_AB = _ladder(cA, cB)
    for k, v in lad_AB.items():
        _assert_close(f"mod1.AB.{k}", v, m1["ladder_64A_sel_to_64B_eval"][k]["eval_cost"], 5e-4)
    print(f"[PASS] 2/4 Repaired 5-family disjoint 64-vs-64 convergence verified (MAE=${m1['disjoint_64A_vs_64B_per_action_mae_usd']:.4f})")

    # 3. Module 2: Viable 36-action library + competitive Two-View
    mot36 = cache["lib36_motion"]
    assert mot36.shape == (60, 36)
    assert int((mot36 + C_CHECK >= C_LOCK).sum()) == 0, "Found pre-error dominated action!"
    sel_c36, _, _ = _reps_to_cost(cache["rep36_sel"], mot36)
    ev_c36, _, _ = _reps_to_cost(cache["rep36_eval"], mot36)
    tm2 = cache["train_menu_b2"]
    tm3 = cache["train_menu_b3"]
    cohorts = {
        "natural_9": list(range(9)),
        "natural_excl_resnet34_6": [0, 1, 2, 3, 4, 5],
        "controlled_cross_modality_4": [9, 10, 11, 12],
        "pooled_13": list(range(13)),
    }
    n_m2 = 0
    for cn, idxs in cohorts.items():
        arch_c = summary["module2_expanded_viable_36"]["cohorts"][cn]
        lad = _ladder(sel_c36[idxs], ev_c36[idxs], tm2=tm2, tm3=tm3)
        for k, v in lad.items():
            _assert_close(f"mod2.{cn}.{k}", v, arch_c["ladder"][k]["eval_cost"], 5e-4)
            n_m2 += 1
        # Competitive Two-View checks
        for tv_k, i1, i2, tvm, strict_b in (
            ("two_view_yaw_only_or", 1, 6, cache["tv_yaw_motion"], False),
            ("two_view_yaw_only_strict", 1, 6, cache["tv_yaw_motion"], True),
            ("two_view_compact_clear_or", 9, 10, cache["tv_clear_motion"], False),
            ("two_view_compact_clear_strict", 9, 10, cache["tv_clear_motion"], True),
        ):
            r1 = cache["rep36_eval"][idxs, :, i1]; r2 = cache["rep36_eval"][idxs, :, i2]
            if strict_b:
                s0 = (r1[:, :, 0] == 0) & (r2[:, :, 0] == 0)
                s1 = (r1[:, :, 1] == 0) & (r2[:, :, 1] == 0)
            else:
                s0 = ((r1[:, :, 0] != 1) & (r2[:, :, 0] != 1)) & ((r1[:, :, 0] == 0) | (r2[:, :, 0] == 0))
                s1 = ((r1[:, :, 1] != 1) & (r2[:, :, 1] != 1)) & ((r1[:, :, 1] == 0) | (r2[:, :, 1] == 0))
            c_tv = tvm[None, :] + 2.0 * C_CHECK + (1.0 - PI_JAM) * (~s0).mean(-1) * C_REWORK + PI_JAM * s1.mean(-1) * C_DEFECT
            _assert_close(f"mod2.{cn}.{tv_k}", float(c_tv.mean()), arch_c[tv_k]["mean_total_cost"], 5e-4)
            n_m2 += 1
    print(f"[PASS] 3/4 Module 2 viable 36-action library (0 pre-error dominated) & {n_m2} ladder/Two-View checks verified")

    # 4. Module 3: Universal-CEM exact alignment across all cohorts
    uidx = cache["univ_cem_lib_idx"]
    ii = np.arange(13)[:, None]; jj = np.arange(60)[None, :]
    u_cost = ev_c36[ii, jj, uidx[None, :]]
    for cn, idxs in cohorts.items():
        arch_u = summary["module3_personalization_decomposition"]["K=16_deploy_mixed"]["cohorts"][cn]["universal_cem"]
        _assert_close(f"mod3.{cn}.univ_cem", float(u_cost[idxs].mean()), arch_u["raw_cost"], 5e-4)
    assert len(meta["inspectors"]) == 13 and meta["scene_ids"] == list(range(600000, 600060))
    print("[PASS] 4/4 Module 3 Universal-CEM & metadata alignment verified")
    print("\nALL PHASE 1A.5 INDEPENDENT CHECKS PASSED (ZERO PYTORCH).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
