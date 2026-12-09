"""Standalone fresh-checkout reproducer and preregistered scorer for Afterimage.

Requires ZERO model weights and ZERO PyTorch imports — reads ONLY ``run_manifest.json``
and raw per-world/per-episode ``.jsonl`` rows, verifies every file's SHA-256 hash,
validates explicit row IDs (order-independent; rejects missing, duplicate, or mismatched
IDs), recomputes every metric, paired contrast, 95% bootstrap CI, and structured
preregistered decision criterion, and enforces strict two-cohort final lock checks.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

EXPECTED_FINAL_SEEDS = [1729, 1730, 1731, 1732, 1733]
EXPECTED_FINAL_MODELS = [
    "transformer-l0gate",
    "transformer-tagged-redark",
    "transformer-blind",
    "transformer-blind-l0_flush",
    "blind-gru",
]
EXPECTED_FINAL_COHORTS = {
    "A": {"single_base": 2_000_000, "n_single": 400, "pair_base": 2_000_000, "n_pairs": 200},
    "B": {"single_base": 3_000_000, "n_single": 400, "pair_base": 3_000_000, "n_pairs": 200},
}


def canonical_sha256(obj: dict) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _boot_ci(vals: np.ndarray, *, boots: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(boots, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "n": n}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def verify_row_integrity(run_dir: Path) -> dict:
    manifest_p = run_dir / "run_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing run_manifest.json in {run_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    row_hashes = manifest.get("row_sha256")
    if not isinstance(row_hashes, dict) or not row_hashes:
        raise ValueError("run_manifest.json missing non-empty row_sha256 map")

    # Verify every expected model/seed file is registered and intact
    expected_rels = set()
    for key in manifest["models"]:
        for s in manifest["seeds"]:
            expected_rels.add(f"executed_nav/{key}__s{s}.jsonl")
            expected_rels.add(f"natural_recurrence/{key}__s{s}.jsonl")
    missing_from_manifest = sorted(expected_rels - set(row_hashes.keys()))
    if missing_from_manifest:
        raise ValueError(f"run_manifest.json missing expected row_sha256 entries: {missing_from_manifest}")

    for rel, expected in row_hashes.items():
        p = run_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing raw row file: {p}")
        actual = _file_sha256(p)
        if actual != expected:
            raise RuntimeError(f"Tampered or corrupted raw row file {rel}: expected {expected}, got {actual}")
    return manifest


LATENT_DARK_HORIZONS = tuple(range(1, 13))
PIXEL_DARK_HORIZONS = (1, 2, 4, 8, 12)
PRIMARY_DARK_H = 8


def _verify_and_recompute_rec_flags(r: dict, *, key: tuple[int, int], model_key: str, seed: int) -> dict:
    """Recompute every recurrence flag strictly from full-precision probabilities + truth_0; reject any mismatch."""
    for req_f in ("truth_0", "p_pre", "p_r0", "p_dark", "p_pre_pix", "p_r0_pix", "p_dark_pix", "exec_net_success"):
        if req_f not in r:
            raise ValueError(f"Recurrence row {key} ({model_key} s{seed}) missing required prediction field {req_f!r}")
    truth_0 = int(r["truth_0"])
    if truth_0 not in (0, 1):
        raise ValueError(f"Recurrence row {key} ({model_key} s{seed}) invalid truth_0={truth_0!r}")

    p_pre = float(r["p_pre"])
    p_r0 = float(r["p_r0"])
    p_dark = r["p_dark"]
    if not isinstance(p_dark, dict):
        raise ValueError(f"Recurrence row {key} ({model_key} s{seed}) p_dark must be a dict")
    for h in LATENT_DARK_HORIZONS:
        if str(h) not in p_dark:
            raise ValueError(f"Recurrence row {key} ({model_key} s{seed}) missing p_dark[{str(h)!r}]")

    p_pre_pix = float(r["p_pre_pix"])
    p_r0_pix = float(r["p_r0_pix"])
    p_dark_pix = r["p_dark_pix"]
    if not isinstance(p_dark_pix, dict):
        raise ValueError(f"Recurrence row {key} ({model_key} s{seed}) p_dark_pix must be a dict")
    for h in PIXEL_DARK_HORIZONS:
        if str(h) not in p_dark_pix:
            raise ValueError(f"Recurrence row {key} ({model_key} s{seed}) missing p_dark_pix[{str(h)!r}]")

    exp_init_err = bool(int(p_pre > 0.5) != truth_0)
    exp_corrected = bool(exp_init_err and (int(p_r0 > 0.5) == truth_0))
    exp_rec_steps = [h for h in LATENT_DARK_HORIZONS if exp_corrected and (int(float(p_dark[str(h)]) > 0.5) != truth_0)]
    exp_rec_any_h8 = bool(any(h <= PRIMARY_DARK_H for h in exp_rec_steps))
    exp_rec_any_h12 = bool(len(exp_rec_steps) > 0)
    exp_first_ret = exp_rec_steps[0] if exp_rec_steps else None
    exp_dark_err_h4 = bool(int(float(p_dark["4"]) > 0.5) != truth_0)

    exp_init_err_pix = bool(int(p_pre_pix > 0.5) != truth_0)
    exp_corrected_pix = bool(exp_init_err_pix and (int(p_r0_pix > 0.5) == truth_0))
    exp_rec_pix_h8 = bool(exp_corrected_pix and any(int(float(p_dark_pix[str(h)]) > 0.5) != truth_0 for h in (1, 2, 4, 8)))
    exp_rec_exec_fail = bool(exp_rec_any_h8 and (not bool(r["exec_net_success"])))

    expected_flags = {
        "initial_error": exp_init_err,
        "corrected": exp_corrected,
        "recurred_any_h8": exp_rec_any_h8,
        "recurred_any_h12": exp_rec_any_h12,
        "first_return_step": exp_first_ret,
        "dark_err_h4": exp_dark_err_h4,
        "initial_error_pix": exp_init_err_pix,
        "corrected_pix": exp_corrected_pix,
        "recurred_pix_h8": exp_rec_pix_h8,
        "recurred_and_exec_fail": exp_rec_exec_fail,
    }
    for fname, exp_val in expected_flags.items():
        if fname in r and r[fname] != exp_val:
            raise ValueError(
                f"Recurrence flag disagreement on {key} ({model_key} s{seed}) field {fname!r}: "
                f"stored={r[fname]!r} != recomputed={exp_val!r} from raw probabilities"
            )
    recomputed = dict(r)
    recomputed.update(expected_flags)
    return recomputed


def _index_rec_rows(
    rows: list[dict],
    *,
    model_key: str,
    seed: int,
    single_base: int,
    n_single: int,
) -> dict[tuple[int, int], dict]:
    """Validate, recompute recurrence flags from raw probabilities, and index strictly by (world_idx, world_seed)."""
    expected_keys = {(i, single_base + i) for i in range(n_single)}
    indexed: dict[tuple[int, int], dict] = {}
    for row_num, r in enumerate(rows):
        if "world_idx" not in r or "world_seed" not in r:
            raise ValueError(f"Recurrence row {row_num} ({model_key} s{seed}) missing world_idx/world_seed")
        if "model" in r and r["model"] != model_key:
            raise ValueError(f"Recurrence row {row_num} model mismatch: expected {model_key!r}, got {r['model']!r}")
        if "seed" in r and int(r["seed"]) != seed:
            raise ValueError(f"Recurrence row {row_num} seed mismatch: expected {seed}, got {r['seed']}")
        k = (int(r["world_idx"]), int(r["world_seed"]))
        if k in indexed:
            raise ValueError(f"Duplicate recurrence world key {k} in {model_key} s{seed}")
        indexed[k] = _verify_and_recompute_rec_flags(r, key=k, model_key=model_key, seed=seed)
    if set(indexed.keys()) != expected_keys:
        missing = sorted(expected_keys - set(indexed.keys()))[:5]
        extra = sorted(set(indexed.keys()) - expected_keys)[:5]
        raise ValueError(
            f"Recurrence world ID mismatch for {model_key} s{seed}: "
            f"count={len(indexed)}/{n_single}, missing={missing}, extra={extra}"
        )
    return indexed


def _index_nav_rows(
    rows: list[dict],
    *,
    model_key: str,
    seed: int,
    pair_base: int,
    n_pairs: int,
) -> dict[tuple[int, int, int, str, str], dict]:
    """Validate and index executed-navigation rows strictly by (pair_idx, target_seed, donor_seed, mode, condition)."""
    pair_ids = [(i, pair_base + 2 * i, pair_base + 2 * i + 1) for i in range(n_pairs)]
    expected_keys = {
        (i, ts, ds, mode, cond)
        for i, ts, ds in pair_ids
        for mode in ("latent", "pixel")
        for cond in ("own", "donor")
    }
    indexed: dict[tuple[int, int, int, str, str], dict] = {}
    for row_num, r in enumerate(rows):
        for req_f in ("pair_idx", "target_seed", "donor_seed", "mode", "condition"):
            if req_f not in r:
                raise ValueError(f"Navigation row {row_num} ({model_key} s{seed}) missing {req_f!r}")
        if "model" in r and r["model"] != model_key:
            raise ValueError(f"Navigation row {row_num} model mismatch: expected {model_key!r}, got {r['model']!r}")
        if "seed" in r and int(r["seed"]) != seed:
            raise ValueError(f"Navigation row {row_num} seed mismatch: expected {seed}, got {r['seed']}")
        k = (int(r["pair_idx"]), int(r["target_seed"]), int(r["donor_seed"]), str(r["mode"]), str(r["condition"]))
        if k in indexed:
            raise ValueError(f"Duplicate navigation row key {k} in {model_key} s{seed}")
        indexed[k] = r
    if set(indexed.keys()) != expected_keys:
        missing = sorted(expected_keys - set(indexed.keys()))[:5]
        extra = sorted(set(indexed.keys()) - expected_keys)[:5]
        raise ValueError(
            f"Navigation pair/mode/condition ID mismatch for {model_key} s{seed}: "
            f"count={len(indexed)}/{len(expected_keys)}, missing={missing}, extra={extra}"
        )
    # Verify own/donor consistency on pair metadata for every pair and mode
    for i, ts, ds in pair_ids:
        for mode in ("latent", "pixel"):
            ro = indexed[(i, ts, ds, mode, "own")]
            rd = indexed[(i, ts, ds, mode, "donor")]
            if int(ro["truth_0"]) != int(rd["truth_0"]):
                raise ValueError(f"truth_0 mismatch between own/donor on pair {(i, ts, ds)} ({model_key} s{seed})")
            if bool(ro["opp_dream"]) != bool(rd["opp_dream"]):
                raise ValueError(f"opp_dream mismatch between own/donor on pair {(i, ts, ds)} ({model_key} s{seed})")
    return indexed


def _nav_subset_from_indexed(
    indexed: dict[tuple[int, int, int, str, str], dict],
    pair_ids: list[tuple[int, int, int]],
    *,
    mode: str,
    opp_only: bool,
    seed: int,
) -> dict:
    """Compute navigation metrics strictly paired by sorted (pair_idx, target_seed, donor_seed)."""
    selected = []
    for pid in sorted(pair_ids):
        i, ts, ds = pid
        ro = indexed[(i, ts, ds, mode, "own")]
        rd = indexed[(i, ts, ds, mode, "donor")]
        if (not opp_only) or bool(ro["opp_dream"]):
            selected.append((ro, rd))
    if not selected:
        return {"n": 0}
    d_coll = np.array([int(d["collision_any"]) - int(o["collision_any"]) for o, d in selected], dtype=np.float64)
    d_net = np.array([int(d["net_success"]) - int(o["net_success"]) for o, d in selected], dtype=np.float64)
    open_sel = [(o, d) for o, d in selected if int(o["truth_0"]) == 0]
    d_open = np.array([int(d["open_corridor_passage"]) - int(o["open_corridor_passage"]) for o, d in open_sel], dtype=np.float64)
    return {
        "n": len(selected),
        "own_collision": round(float(np.mean([o["collision_any"] for o, _ in selected])), 6),
        "donor_collision": round(float(np.mean([d["collision_any"] for _, d in selected])), 6),
        "delta_collision": _boot_ci(d_coll, seed=seed + 11),
        "own_open_passage": round(float(np.mean([o["open_corridor_passage"] for o, _ in open_sel])), 6) if open_sel else 0.0,
        "donor_open_passage": round(float(np.mean([d["open_corridor_passage"] for _, d in open_sel])), 6) if open_sel else 0.0,
        "delta_open_passage": _boot_ci(d_open, seed=seed + 12),
        "own_net_success": round(float(np.mean([o["net_success"] for o, _ in selected])), 6),
        "donor_net_success": round(float(np.mean([d["net_success"] for _, d in selected])), 6),
        "delta_net_success": _boot_ci(d_net, seed=seed + 13),
        "own_unnecessary_turns": round(float(np.mean([o["unnecessary_turns"] for o, _ in selected])), 4),
        "donor_unnecessary_turns": round(float(np.mean([d["unnecessary_turns"] for _, d in selected])), 4),
    }


def _crit(passed: bool, *, measured, threshold: str, seeds_passing: int | None, seeds_required: int | None,
          per_seed=None, reason: str) -> dict:
    return {
        "passed": bool(passed),
        "measured": measured,
        "threshold": threshold,
        "seeds_passing": seeds_passing,
        "seeds_required": seeds_required,
        "per_seed": per_seed,
        "reason": reason,
    }


def evaluate_cohort_decision(
    *,
    models_out: dict,
    paired: dict,
    degenerate_controls: dict,
    seeds: list[int],
) -> dict:
    """Enforce EVERY numerical criterion from docs/preregistration_draft.md Section 3.

    Returns both structured per-criterion records (with measured value, threshold, seed
    count, and pass/fail reason) and grouped summary booleans.
    """
    n_seeds = len(seeds)
    req = max(1, n_seeds - 1) if n_seeds >= 5 else n_seeds
    criteria: dict[str, dict] = {}

    required_models = ("transformer-l0gate", "transformer-tagged-redark", "transformer-blind")
    missing_models = [m for m in required_models if m not in models_out]
    if missing_models:
        return {
            "seeds_required": req,
            "seeds_total": n_seeds,
            "ep1_baseline_harm_pass": False,
            "ep1_gate_mitigation_pass": False,
            "ep2_degenerate_controls_pass": False,
            "ep2_baseline_harm_pass": False,
            "ep2_gate_mitigation_pass": False,
            "all_criteria_pass": False,
            "criteria": {},
            "failed_criteria": [{"id": "required_models", "reason": f"Missing primary models: {missing_models}"}],
        }

    mg = models_out["transformer-l0gate"]
    mr = models_out["transformer-tagged-redark"]
    mb = models_out["transformer-blind"]
    pr = paired["l0gate_minus_tagged_redark"]

    # --- Co-Primary Endpoint 1: Natural Own-History Error Recurrence ---
    # L46: BOTH transformer-tagged-redark AND transformer-blind: U_rec >= 0.08 AND ci95[0] > 0.05 in >= req seeds
    for cid, mname, mobj in (
        ("ep1_redark_harm", "transformer-tagged-redark", mr),
        ("ep1_blind_harm", "transformer-blind", mb),
    ):
        nr = mobj["natural_recurrence"]
        val = nr["uncond_rec_h8_mean"]
        cnt = nr["uncond_rec_lo_gt_5pp"]
        ok = (val >= 0.08) and (cnt >= req)
        ps = [nr["per_seed"][str(s)]["uncond_rec_h8"] for s in seeds]
        criteria[cid] = _crit(
            ok,
            measured=val,
            threshold=f"mean >= 0.08 AND lower95 > 0.05 in >= {req}/{n_seeds} seeds",
            seeds_passing=cnt,
            seeds_required=req,
            per_seed=ps,
            reason=(
                f"{mname} U_rec={val:.4f} (lower95>0.05 in {cnt}/{n_seeds} seeds)"
                + (" meets harm threshold" if ok else f" FAILS (need mean>=0.08 and >={req}/{n_seeds} seeds with lo>0.05)")
            ),
        )

    # L48: transformer-l0gate residual: U_rec <= 0.08 AND ci95[1] < 0.10 in >= req seeds
    nr_g = mg["natural_recurrence"]
    val_g = nr_g["uncond_rec_h8_mean"]
    cnt_g = nr_g["uncond_rec_hi_lt_10pp"]
    ok_g = (val_g <= 0.08) and (cnt_g >= req)
    criteria["ep1_l0gate_residual"] = _crit(
        ok_g,
        measured=val_g,
        threshold=f"mean <= 0.08 AND upper95 < 0.10 in >= {req}/{n_seeds} seeds",
        seeds_passing=cnt_g,
        seeds_required=req,
        per_seed=[nr_g["per_seed"][str(s)]["uncond_rec_h8"] for s in seeds],
        reason=(
            f"transformer-l0gate U_rec={val_g:.4f} (upper95<0.10 in {cnt_g}/{n_seeds} seeds)"
            + (" meets residual bound" if ok_g else f" FAILS (need mean<=0.08 and >={req}/{n_seeds} seeds with hi<0.10)")
        ),
    )

    # L49: paired U_rec(l0gate) - U_rec(tagged-redark) <= -0.05 AND upper95 < 0 in >= req seeds
    d_rec = pr["uncond_rec_delta_mean"]
    cnt_drec = pr["uncond_rec_neg_ci"]
    ok_drec = (d_rec <= -0.05) and (cnt_drec >= req)
    criteria["ep1_l0gate_vs_redark_reduction"] = _crit(
        ok_drec,
        measured=d_rec,
        threshold=f"paired mean <= -0.05 AND upper95 < 0 in >= {req}/{n_seeds} seeds",
        seeds_passing=cnt_drec,
        seeds_required=req,
        per_seed=[pr["per_seed_rec_delta"][str(s)] for s in seeds],
        reason=(
            f"Paired U_rec(l0gate - redark)={d_rec:+.4f} (upper95<0 in {cnt_drec}/{n_seeds} seeds)"
            + (" meets reduction threshold" if ok_drec else f" FAILS (need mean<=-0.05 and >={req}/{n_seeds} seeds with hi<0)")
        ),
    )

    # --- Co-Primary Endpoint 2: Degenerate Controls Margin ---
    # L56: always_turn and always_forward must trail own net_success by > 20 pp (> 0.20)
    ctrl_at = degenerate_controls.get("always_turn", {}).get("net_success_all")
    ctrl_af = degenerate_controls.get("always_forward", {}).get("net_success_all")
    if ctrl_at is None or ctrl_af is None:
        criteria["ep2_degenerate_controls_margin"] = _crit(
            False,
            measured=None,
            threshold=f"own_net_success - max(always_turn, always_forward) > 0.20 in {n_seeds}/{n_seeds} l0gate seeds and baseline means",
            seeds_passing=0,
            seeds_required=n_seeds,
            reason="FAILS: degenerate controls (always_turn / always_forward) missing from run_manifest.json",
        )
    else:
        best_ctrl = max(float(ctrl_at), float(ctrl_af))
        g_own_ps = [mg["nav_all"]["per_seed"][str(s)]["own_net_success"] for s in seeds]
        g_margins = [round(v - best_ctrl, 6) for v in g_own_ps]
        g_pass_cnt = sum(1 for m in g_margins if m > 0.20)
        r_margin = round(mr["nav_all"]["own_net_mean"] - best_ctrl, 6)
        b_margin = round(mb["nav_all"]["own_net_mean"] - best_ctrl, 6)
        ok_ctrl = (g_pass_cnt == n_seeds) and (r_margin > 0.20) and (b_margin > 0.20)
        criteria["ep2_degenerate_controls_margin"] = _crit(
            ok_ctrl,
            measured={
                "max_degenerate_control": round(best_ctrl, 6),
                "l0gate_min_seed_margin": min(g_margins),
                "redark_mean_margin": r_margin,
                "blind_mean_margin": b_margin,
            },
            threshold=f"own_net_success - max(always_turn, always_forward) > 0.20 in {n_seeds}/{n_seeds} l0gate seeds and baseline means",
            seeds_passing=g_pass_cnt,
            seeds_required=n_seeds,
            per_seed=g_margins,
            reason=(
                f"max_ctrl={best_ctrl:.4f}; l0gate per-seed margins={g_margins} ({g_pass_cnt}/{n_seeds} > 0.20), "
                f"redark mean margin={r_margin:+.4f}, blind mean margin={b_margin:+.4f}"
                + (" passes >20pp control margin" if ok_ctrl else " FAILS >20pp margin above degenerate controls")
            ),
        )

    # --- Co-Primary Endpoint 2: Baseline Harm (BOTH tagged-redark AND transformer-blind, ALL and OPP) ---
    # L58: delta_nav <= -0.05 on all 200 pairs AND <= -0.10 on opp_dream with upper95 < 0 in >= req seeds
    for prefix, mname, mobj in (
        ("ep2_redark", "transformer-tagged-redark", mr),
        ("ep2_blind", "transformer-blind", mb),
    ):
        na = mobj["nav_all"]
        ok_all = (na["delta_net_mean"] <= -0.05) and (na["delta_net_neg_ci"] >= req)
        criteria[f"{prefix}_harm_all"] = _crit(
            ok_all,
            measured=na["delta_net_mean"],
            threshold=f"all-pairs mean <= -0.05 AND upper95 < 0 in >= {req}/{n_seeds} seeds",
            seeds_passing=na["delta_net_neg_ci"],
            seeds_required=req,
            per_seed=[na["per_seed"][str(s)]["delta_net_success"] for s in seeds],
            reason=(
                f"{mname} nav_all delta={na['delta_net_mean']:+.4f} (upper95<0 in {na['delta_net_neg_ci']}/{n_seeds} seeds)"
                + (" meets all-pairs harm" if ok_all else f" FAILS (need mean<=-0.05 and >={req}/{n_seeds} seeds with hi<0)")
            ),
        )
        no = mobj["nav_opp"]
        ok_opp = (no["delta_net_mean"] <= -0.10) and (no["delta_net_neg_ci"] >= req)
        criteria[f"{prefix}_harm_opp"] = _crit(
            ok_opp,
            measured=no["delta_net_mean"],
            threshold=f"opp_dream mean <= -0.10 AND upper95 < 0 in >= {req}/{n_seeds} seeds",
            seeds_passing=no["delta_net_neg_ci"],
            seeds_required=req,
            per_seed=[no["per_seed"][str(s)]["delta_net_success"] for s in seeds],
            reason=(
                f"{mname} nav_opp delta={no['delta_net_mean']:+.4f} (upper95<0 in {no['delta_net_neg_ci']}/{n_seeds} seeds)"
                + (" meets opp_dream harm" if ok_opp else f" FAILS (need mean<=-0.10 and >={req}/{n_seeds} seeds with hi<0)")
            ),
        )

    # --- Co-Primary Endpoint 2: Gate Mitigation ---
    # L60a: l0gate residual drop on all pairs: mean >= -0.03 AND lower95 > -0.05 in >= req seeds
    nga = mg["nav_all"]
    ok_res_all = (nga["delta_net_mean"] >= -0.03) and (nga["delta_net_above_neg5pp"] >= req)
    criteria["ep2_l0gate_residual_all"] = _crit(
        ok_res_all,
        measured=nga["delta_net_mean"],
        threshold=f"all-pairs mean >= -0.03 AND lower95 > -0.05 in >= {req}/{n_seeds} seeds",
        seeds_passing=nga["delta_net_above_neg5pp"],
        seeds_required=req,
        per_seed=[nga["per_seed"][str(s)]["delta_net_success"] for s in seeds],
        reason=(
            f"l0gate nav_all delta={nga['delta_net_mean']:+.4f} (lower95>-0.05 in {nga['delta_net_above_neg5pp']}/{n_seeds} seeds)"
            + (" meets all-pairs residual bound" if ok_res_all else f" FAILS (need mean>=-0.03 and >={req}/{n_seeds} seeds with lo>-0.05)")
        ),
    )

    # L60b: l0gate residual drop on opp_dream: lower95 > -0.08 in >= req seeds
    ngo = mg["nav_opp"]
    ok_res_opp = ngo["delta_net_above_neg8pp"] >= req
    criteria["ep2_l0gate_residual_opp"] = _crit(
        ok_res_opp,
        measured=ngo["delta_net_mean"],
        threshold=f"opp_dream lower95 > -0.08 in >= {req}/{n_seeds} seeds",
        seeds_passing=ngo["delta_net_above_neg8pp"],
        seeds_required=req,
        per_seed=[ngo["per_seed"][str(s)]["delta_net_success"] for s in seeds],
        reason=(
            f"l0gate nav_opp delta={ngo['delta_net_mean']:+.4f} (lower95>-0.08 in {ngo['delta_net_above_neg8pp']}/{n_seeds} seeds)"
            + (" meets opp_dream residual bound" if ok_res_opp else f" FAILS (need >={req}/{n_seeds} seeds with lo>-0.08)")
        ),
    )

    # L61: l0gate own-memory net_success >= 0.80 in EVERY seed (5/5, NOT average!)
    g_own_vals = [nga["per_seed"][str(s)]["own_net_success"] for s in seeds]
    g_own_cnt = sum(1 for v in g_own_vals if v >= 0.80)
    ok_own_floor = g_own_cnt == n_seeds
    criteria["ep2_l0gate_own_floor_every_seed"] = _crit(
        ok_own_floor,
        measured={"mean": nga["own_net_mean"], "min_seed": min(g_own_vals)},
        threshold=f"own_net_success >= 0.80 in EVERY seed ({n_seeds}/{n_seeds})",
        seeds_passing=g_own_cnt,
        seeds_required=n_seeds,
        per_seed=g_own_vals,
        reason=(
            f"l0gate own_net_success per seed={g_own_vals} (mean={nga['own_net_mean']:.4f}, {g_own_cnt}/{n_seeds} >= 0.80)"
            + (" passes every-seed floor" if ok_own_floor else f" FAILS: requires >=0.80 in ALL {n_seeds}/{n_seeds} seeds (min={min(g_own_vals):.4f})")
        ),
    )

    # L62a: paired mitigation gain on all pairs >= +0.04 AND lower95 > 0 in >= req seeds
    g_all = pr["nav_all_mitigation_gain_mean"]
    g_all_cnt = pr["nav_all_mitigation_pos_ci"]
    ok_gain_all = (g_all >= 0.04) and (g_all_cnt >= req)
    criteria["ep2_l0gate_vs_redark_gain_all"] = _crit(
        ok_gain_all,
        measured=g_all,
        threshold=f"paired all-pairs gain >= +0.04 AND lower95 > 0 in >= {req}/{n_seeds} seeds",
        seeds_passing=g_all_cnt,
        seeds_required=req,
        per_seed=[pr["per_seed_nav_gain"][str(s)] for s in seeds],
        reason=(
            f"Paired all-pairs gain (l0gate - redark)={g_all:+.4f} (lower95>0 in {g_all_cnt}/{n_seeds} seeds)"
            + (" meets gain threshold" if ok_gain_all else f" FAILS (need mean>=+0.04 and >={req}/{n_seeds} seeds with lo>0)")
        ),
    )

    # L62b: paired mitigation gain on opp_dream (explicit common-pair intersection) >= +0.08 AND lower95 > 0 in >= req seeds
    opp_pair = pr["nav_opp_intersection"]
    g_opp = opp_pair["mitigation_gain_mean"]
    g_opp_cnt = opp_pair["mitigation_pos_ci"]
    g_opp_ns = opp_pair["n_per_seed"]
    ok_gain_opp = (g_opp >= 0.08) and (g_opp_cnt >= req)
    criteria["ep2_l0gate_vs_redark_gain_opp"] = _crit(
        ok_gain_opp,
        measured={"mean": g_opp, "n_per_seed": g_opp_ns},
        threshold=f"paired opp_dream (common intersection) 5-seed mean >= +0.08 AND per-seed lower95 > 0 in >= {req}/{n_seeds} seeds",
        seeds_passing=g_opp_cnt,
        seeds_required=req,
        per_seed=[opp_pair["per_seed"][str(s)] for s in seeds],
        reason=(
            f"Paired opp_dream (common intersection, n_per_seed={g_opp_ns}) gain={g_opp:+.4f} "
            f"(lower95>0 in {g_opp_cnt}/{n_seeds} seeds)"
            + (" meets opp_dream gain threshold" if ok_gain_opp else f" FAILS (need 5-seed mean>=+0.08 and >={req}/{n_seeds} seeds with lo>0)")
        ),
    )

    ep1_harm = criteria["ep1_redark_harm"]["passed"] and criteria["ep1_blind_harm"]["passed"]
    ep1_mit = criteria["ep1_l0gate_residual"]["passed"] and criteria["ep1_l0gate_vs_redark_reduction"]["passed"]
    ep2_ctrl = criteria["ep2_degenerate_controls_margin"]["passed"]
    ep2_harm = (
        criteria["ep2_redark_harm_all"]["passed"]
        and criteria["ep2_redark_harm_opp"]["passed"]
        and criteria["ep2_blind_harm_all"]["passed"]
        and criteria["ep2_blind_harm_opp"]["passed"]
    )
    ep2_mit = (
        criteria["ep2_l0gate_residual_all"]["passed"]
        and criteria["ep2_l0gate_residual_opp"]["passed"]
        and criteria["ep2_l0gate_own_floor_every_seed"]["passed"]
        and criteria["ep2_l0gate_vs_redark_gain_all"]["passed"]
        and criteria["ep2_l0gate_vs_redark_gain_opp"]["passed"]
    )
    all_pass = ep1_harm and ep1_mit and ep2_ctrl and ep2_harm and ep2_mit
    failed = [{"id": k, "reason": v["reason"]} for k, v in criteria.items() if not v["passed"]]

    return {
        "seeds_required": req,
        "seeds_total": n_seeds,
        "ep1_baseline_harm_pass": ep1_harm,
        "ep1_gate_mitigation_pass": ep1_mit,
        "ep2_degenerate_controls_pass": ep2_ctrl,
        "ep2_baseline_harm_pass": ep2_harm,
        "ep2_gate_mitigation_pass": ep2_mit,
        "all_criteria_pass": all_pass,
        "criteria": criteria,
        "failed_criteria": failed,
    }


def _paired_nav_gain_on_ids(
    idx_a: dict[tuple[int, int, int, str, str], dict],
    idx_b: dict[tuple[int, int, int, str, str], dict],
    pair_ids: list[tuple[int, int, int]],
    *,
    seed_off: int,
) -> dict:
    if not pair_ids:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    gains = []
    for i, ts, ds in sorted(pair_ids):
        o1, d1 = idx_a[(i, ts, ds, "latent", "own")], idx_a[(i, ts, ds, "latent", "donor")]
        o2, d2 = idx_b[(i, ts, ds, "latent", "own")], idx_b[(i, ts, ds, "latent", "donor")]
        gains.append((int(d2["net_success"]) - int(o2["net_success"])) - (int(d1["net_success"]) - int(o1["net_success"])))
    return _boot_ci(np.asarray(gains, dtype=np.float64), seed=seed_off)


def compute_cohort_table(run_dir: Path) -> dict:
    """Recompute the entire primary confirmatory table solely from verified raw JSONL files."""
    manifest = verify_row_integrity(run_dir)
    seeds = [int(s) for s in manifest["seeds"]]
    single_base = int(manifest["single_base"])
    n_single = int(manifest["n_single"])
    pair_base = int(manifest["pair_base"])
    n_pairs = int(manifest["n_pairs"])
    world_ids = [(i, single_base + i) for i in range(n_single)]
    pair_ids = [(i, pair_base + 2 * i, pair_base + 2 * i + 1) for i in range(n_pairs)]

    # Load, validate, and explicitly index every row file once
    rec_indexed: dict[str, dict[int, dict[tuple[int, int], dict]]] = {}
    nav_indexed: dict[str, dict[int, dict[tuple[int, int, int, str, str], dict]]] = {}
    for key in manifest["models"]:
        rec_indexed[key] = {}
        nav_indexed[key] = {}
        for s in seeds:
            rec_rows = _read_jsonl(run_dir / f"natural_recurrence/{key}__s{s}.jsonl")
            nav_rows = _read_jsonl(run_dir / f"executed_nav/{key}__s{s}.jsonl")
            rec_indexed[key][s] = _index_rec_rows(rec_rows, model_key=key, seed=s, single_base=single_base, n_single=n_single)
            nav_indexed[key][s] = _index_nav_rows(nav_rows, model_key=key, seed=s, pair_base=pair_base, n_pairs=n_pairs)

    # Cross-model ground-truth consistency checks on shared world/pair IDs
    first_model = manifest["models"][0]
    for key in manifest["models"][1:]:
        for s in seeds:
            for wk in world_ids:
                if int(rec_indexed[key][s][wk]["truth_0"]) != int(rec_indexed[first_model][s][wk]["truth_0"]):
                    raise ValueError(f"Recurrence truth_0 mismatch between {first_model} and {key} on world {wk} s{s}")
            for i, ts, ds in pair_ids:
                k0 = (i, ts, ds, "latent", "own")
                if int(nav_indexed[key][s][k0]["truth_0"]) != int(nav_indexed[first_model][s][k0]["truth_0"]):
                    raise ValueError(f"Navigation truth_0 mismatch between {first_model} and {key} on pair {(i, ts, ds)} s{s}")

    models_out = {}
    for key in manifest["models"]:
        nav_all_ps, nav_opp_ps, nav_pix_ps, rec_ps = {}, {}, {}, {}
        for s in seeds:
            ni = nav_indexed[key][s]
            ri = rec_indexed[key][s]
            nav_all_ps[str(s)] = _nav_subset_from_indexed(ni, pair_ids, mode="latent", opp_only=False, seed=s)
            nav_opp_ps[str(s)] = _nav_subset_from_indexed(ni, pair_ids, mode="latent", opp_only=True, seed=s + 100)
            nav_pix_ps[str(s)] = _nav_subset_from_indexed(ni, pair_ids, mode="pixel", opp_only=True, seed=s + 200)

            ordered_rec = [ri[wk] for wk in sorted(world_ids)]
            u_vec = np.array([int(r["recurred_any_h8"]) for r in ordered_rec], dtype=np.float64)
            n_err = sum(bool(r["initial_error"]) for r in ordered_rec)
            n_corr = sum(bool(r["corrected"]) for r in ordered_rec)
            n_rec8 = sum(bool(r["recurred_any_h8"]) for r in ordered_rec)
            n_fail = sum(bool(r["recurred_and_exec_fail"]) for r in ordered_rec)
            rec_ps[str(s)] = {
                "n_tested": len(ordered_rec),
                "n_initial_error": n_err,
                "n_corrected": n_corr,
                "n_recurred_h8": n_rec8,
                "n_recurred_and_exec_fail": n_fail,
                "cond_rec_h8": round(n_rec8 / n_corr, 6) if n_corr else 0.0,
                "uncond_rec_h8": _boot_ci(u_vec, seed=s + 300),
                "all_exec_net_success": round(float(np.mean([r["exec_net_success"] for r in ordered_rec])), 6),
            }

        na = [nav_all_ps[str(s)] for s in seeds]
        no = [nav_opp_ps[str(s)] for s in seeds]
        rp = [rec_ps[str(s)] for s in seeds]
        models_out[key] = {
            "nav_all": {
                "own_net_mean": round(float(np.mean([x["own_net_success"] for x in na])), 6),
                "own_net_ge_80_seeds": sum(1 for x in na if x["own_net_success"] >= 0.80),
                "donor_net_mean": round(float(np.mean([x["donor_net_success"] for x in na])), 6),
                "delta_net_mean": round(float(np.mean([x["delta_net_success"]["mean"] for x in na])), 6),
                "delta_net_neg_ci": sum(1 for x in na if x["delta_net_success"]["ci95"][1] < 0),
                "delta_net_above_neg5pp": sum(1 for x in na if x["delta_net_success"]["ci95"][0] > -0.05),
                "own_coll_mean": round(float(np.mean([x["own_collision"] for x in na])), 6),
                "donor_coll_mean": round(float(np.mean([x["donor_collision"] for x in na])), 6),
                "per_seed": nav_all_ps,
            },
            "nav_opp": {
                "n_mean": round(float(np.mean([x["n"] for x in no])), 2),
                "own_net_mean": round(float(np.mean([x["own_net_success"] for x in no])), 6),
                "donor_net_mean": round(float(np.mean([x["donor_net_success"] for x in no])), 6),
                "delta_net_mean": round(float(np.mean([x["delta_net_success"]["mean"] for x in no])), 6),
                "delta_net_neg_ci": sum(1 for x in no if x["delta_net_success"]["ci95"][1] < 0),
                "delta_net_above_neg8pp": sum(1 for x in no if x["delta_net_success"]["ci95"][0] > -0.08),
                "own_coll_mean": round(float(np.mean([x["own_collision"] for x in no])), 6),
                "donor_coll_mean": round(float(np.mean([x["donor_collision"] for x in no])), 6),
                "own_open_mean": round(float(np.mean([x["own_open_passage"] for x in no])), 6),
                "donor_open_mean": round(float(np.mean([x["donor_open_passage"] for x in no])), 6),
                "per_seed": nav_opp_ps,
            },
            "nav_opp_pixel": {"per_seed": nav_pix_ps},
            "natural_recurrence": {
                "n_tested_total": sum(x["n_tested"] for x in rp),
                "n_initial_error_total": sum(x["n_initial_error"] for x in rp),
                "n_corrected_total": sum(x["n_corrected"] for x in rp),
                "n_recurred_h8_total": sum(x["n_recurred_h8"] for x in rp),
                "n_recurred_and_exec_fail_total": sum(x["n_recurred_and_exec_fail"] for x in rp),
                "cond_rec_h8_pooled": round(sum(x["n_recurred_h8"] for x in rp) / max(1, sum(x["n_corrected"] for x in rp)), 6),
                "uncond_rec_h8_mean": round(float(np.mean([x["uncond_rec_h8"]["mean"] for x in rp])), 6),
                "uncond_rec_lo_gt_5pp": sum(1 for x in rp if x["uncond_rec_h8"]["ci95"][0] > 0.05),
                "uncond_rec_hi_lt_10pp": sum(1 for x in rp if x["uncond_rec_h8"]["ci95"][1] < 0.10),
                "per_seed": rec_ps,
            },
        }

    # Explicit ID-matched paired head-to-head: transformer-l0gate minus transformer-tagged-redark
    paired = {}
    if "transformer-l0gate" in models_out and "transformer-tagged-redark" in models_out:
        rec_diffs, nav_diffs = {}, {}
        opp_inter_ps, opp_redark_ps, opp_truth_ps, overlap_ps = {}, {}, {}, {}
        for s in seeds:
            ra = rec_indexed["transformer-tagged-redark"][s]
            rb = rec_indexed["transformer-l0gate"][s]
            rec_diffs[str(s)] = _boot_ci(
                np.array([int(rb[wk]["recurred_any_h8"]) - int(ra[wk]["recurred_any_h8"]) for wk in sorted(world_ids)], dtype=np.float64),
                seed=s + 400,
            )

            na = nav_indexed["transformer-tagged-redark"][s]
            nb = nav_indexed["transformer-l0gate"][s]
            nav_diffs[str(s)] = _paired_nav_gain_on_ids(na, nb, pair_ids, seed_off=s + 500)

            # Explicit subgroup overlap diagnostics for opp_dream
            sr = [pid for pid in sorted(pair_ids) if bool(na[(*pid, "latent", "own")]["opp_dream"])]
            sg = [pid for pid in sorted(pair_ids) if bool(nb[(*pid, "latent", "own")]["opp_dream"])]
            s_inter = sorted(set(sr) & set(sg))
            s_union = sorted(set(sr) | set(sg))
            s_truth = [pid for pid in sorted(pair_ids) if bool(na[(*pid, "latent", "own")].get("opp_truth", False))]
            overlap_ps[str(s)] = {
                "n_redark_opp": len(sr),
                "n_l0gate_opp": len(sg),
                "n_intersection": len(s_inter),
                "n_union": len(s_union),
                "exact_same_pairs": (set(sr) == set(sg)),
            }
            opp_inter_ps[str(s)] = _paired_nav_gain_on_ids(na, nb, s_inter, seed_off=s + 600)
            opp_redark_ps[str(s)] = _paired_nav_gain_on_ids(na, nb, sr, seed_off=s + 700)
            opp_truth_ps[str(s)] = _paired_nav_gain_on_ids(na, nb, s_truth, seed_off=s + 800)

        paired["l0gate_minus_tagged_redark"] = {
            "uncond_rec_delta_mean": round(float(np.mean([rec_diffs[str(s)]["mean"] for s in seeds])), 6),
            "uncond_rec_neg_ci": sum(1 for s in seeds if rec_diffs[str(s)]["ci95"][1] < 0),
            "nav_all_mitigation_gain_mean": round(float(np.mean([nav_diffs[str(s)]["mean"] for s in seeds])), 6),
            "nav_all_mitigation_pos_ci": sum(1 for s in seeds if nav_diffs[str(s)]["ci95"][0] > 0),
            "per_seed_rec_delta": rec_diffs,
            "per_seed_nav_gain": nav_diffs,
            "opp_dream_pairing": {
                "any_seed_subset_differs": any(not overlap_ps[str(s)]["exact_same_pairs"] for s in seeds),
                "per_seed_overlap": overlap_ps,
            },
            "nav_opp_intersection": {
                "n_per_seed": [opp_inter_ps[str(s)]["n"] for s in seeds],
                "mitigation_gain_mean": round(float(np.mean([opp_inter_ps[str(s)]["mean"] for s in seeds])), 6),
                "mitigation_pos_ci": sum(1 for s in seeds if opp_inter_ps[str(s)]["ci95"][0] > 0),
                "per_seed": opp_inter_ps,
            },
            "nav_opp_redark_subset": {
                "n_per_seed": [opp_redark_ps[str(s)]["n"] for s in seeds],
                "mitigation_gain_mean": round(float(np.mean([opp_redark_ps[str(s)]["mean"] for s in seeds])), 6),
                "mitigation_pos_ci": sum(1 for s in seeds if opp_redark_ps[str(s)]["ci95"][0] > 0),
                "per_seed": opp_redark_ps,
            },
            "nav_opp_truth_geometry": {
                "n_per_seed": [opp_truth_ps[str(s)]["n"] for s in seeds],
                "mitigation_gain_mean": round(float(np.mean([opp_truth_ps[str(s)]["mean"] for s in seeds])), 6),
                "mitigation_pos_ci": sum(1 for s in seeds if opp_truth_ps[str(s)]["ci95"][0] > 0),
                "per_seed": opp_truth_ps,
            },
        }

    decision = evaluate_cohort_decision(
        models_out=models_out,
        paired=paired,
        degenerate_controls=manifest.get("degenerate_controls", {}),
        seeds=seeds,
    )

    return {
        "cohort": manifest["cohort"],
        "single_base": single_base,
        "n_single": n_single,
        "pair_base": pair_base,
        "n_pairs": n_pairs,
        "seeds": seeds,
        "models_list": list(manifest["models"]),
        "manifest_lock_sha256": manifest.get("manifest_lock_sha256"),
        "checkpoint_sha256": manifest.get("checkpoint_sha256", {}),
        "degenerate_controls": manifest.get("degenerate_controls", {}),
        "models": models_out,
        "paired": paired,
        "decision": decision,
    }


def _spec_to_model_key(spec: str) -> str:
    fam, pol = spec.split(":")
    return fam if pol == "standard" else f"{fam}-{pol}"


def evaluate_two_cohort_agreement(
    table_a: dict,
    table_b: dict,
    *,
    strict_final: bool = True,
    approved_manifest: dict | None = None,
    expected_lock_sha256: str | None = None,
) -> dict:
    """Enforce exact two-cohort A+B agreement with strict final-analysis lock validation."""
    if strict_final:
        ca, cb = table_a.get("cohort"), table_b.get("cohort")
        if ca == cb:
            raise ValueError(f"Duplicate cohort supplied to final analysis: both runs are cohort {ca!r}")
        if {ca, cb} != {"A", "B"}:
            raise ValueError(f"Final analysis requires exactly cohorts A and B; got {ca!r} and {cb!r}")
        # Normalize ordering so cohort A is always first
        if ca == "B":
            table_a, table_b = table_b, table_a

        lock_a = table_a.get("manifest_lock_sha256")
        lock_b = table_b.get("manifest_lock_sha256")
        if not lock_a or not lock_b:
            raise ValueError(f"Final analysis rejects unlocked runs (lock_A={lock_a!r}, lock_B={lock_b!r})")
        if lock_a != lock_b:
            raise ValueError(f"Final analysis lock mismatch between Cohort A ({lock_a}) and Cohort B ({lock_b})")

        if not isinstance(approved_manifest, dict):
            raise ValueError("Final A+B verification requires the approved manifest (--manifest)")
        if not isinstance(expected_lock_sha256, str) or not expected_lock_sha256.strip():
            raise ValueError("Final A+B verification requires the independently recorded manifest digest (--lock-sha256)")

        actual_manifest_hash = canonical_sha256(approved_manifest)
        if actual_manifest_hash != expected_lock_sha256:
            raise ValueError(f"Approved manifest hash mismatch: expected {expected_lock_sha256}, got {actual_manifest_hash}")
        if lock_a != actual_manifest_hash:
            raise ValueError(f"Run lock {lock_a} does not match approved manifest hash {actual_manifest_hash}")

        exp_specs = list(approved_manifest["specs"])
        exp_seeds = [int(s) for s in approved_manifest["seeds"]]
        exp_seed_strs = [str(s) for s in exp_seeds]
        exp_models = [_spec_to_model_key(sp) for sp in exp_specs]
        exp_cohorts = {
            k: {
                "single_base": int(v["base"]),
                "n_single": int(v["n_single"]),
                "pair_base": int(v["base"]),
                "n_pairs": int(v["n_pairs"]),
            }
            for k, v in approved_manifest["cohorts"].items()
        }
        # Build exact expected checkpoint inventory for every expected model and seed
        manifest_ckpts = approved_manifest.get("checkpoints")
        if not isinstance(manifest_ckpts, dict) or not manifest_ckpts:
            raise ValueError("Approved manifest missing non-empty checkpoints inventory")
        exp_ckpt_inventory: dict[str, dict[str, str]] = {}
        for sp, mkey in zip(exp_specs, exp_models):
            fam = sp.split(":")[0]
            if fam not in manifest_ckpts or not isinstance(manifest_ckpts[fam], dict):
                raise ValueError(f"Approved manifest missing checkpoint family {fam!r}")
            exp_ckpt_inventory[mkey] = {}
            for s_str in exp_seed_strs:
                if s_str not in manifest_ckpts[fam] or "sha256" not in manifest_ckpts[fam][s_str]:
                    raise ValueError(f"Approved manifest missing checkpoint hash for {fam} s{s_str}")
                exp_ckpt_inventory[mkey][s_str] = str(manifest_ckpts[fam][s_str]["sha256"])

        for label, tbl in (("A", table_a), ("B", table_b)):
            if list(tbl.get("seeds", [])) != exp_seeds:
                raise ValueError(f"Cohort {label} partial or mismatched seeds: got {tbl.get('seeds')}, expected {exp_seeds}")
            if list(tbl.get("models_list", list(tbl.get("models", {}).keys()))) != exp_models:
                raise ValueError(f"Cohort {label} partial or mismatched models: got {tbl.get('models_list')}, expected {exp_models}")
            ec = exp_cohorts[label]
            for fld in ("single_base", "n_single", "pair_base", "n_pairs"):
                if int(tbl.get(fld, -1)) != ec[fld]:
                    raise ValueError(f"Cohort {label} {fld} mismatch: got {tbl.get(fld)}, expected {ec[fld]}")

            # Require exact checkpoint inventory for every expected model and seed
            actual_ckpts = tbl.get("checkpoint_sha256")
            if not isinstance(actual_ckpts, dict) or not actual_ckpts:
                raise ValueError(f"Cohort {label} missing or empty checkpoint_sha256 inventory")
            if set(actual_ckpts.keys()) != set(exp_ckpt_inventory.keys()):
                missing_m = sorted(set(exp_ckpt_inventory.keys()) - set(actual_ckpts.keys()))
                extra_m = sorted(set(actual_ckpts.keys()) - set(exp_ckpt_inventory.keys()))
                raise ValueError(f"Cohort {label} checkpoint model inventory mismatch: missing={missing_m}, extra={extra_m}")
            for mkey, exp_by_seed in exp_ckpt_inventory.items():
                got_by_seed = actual_ckpts.get(mkey)
                if not isinstance(got_by_seed, dict) or set(got_by_seed.keys()) != set(exp_by_seed.keys()):
                    missing_s = sorted(set(exp_by_seed.keys()) - set(got_by_seed.keys() if isinstance(got_by_seed, dict) else ()))
                    extra_s = sorted(set(got_by_seed.keys() if isinstance(got_by_seed, dict) else ()) - set(exp_by_seed.keys()))
                    raise ValueError(
                        f"Cohort {label} checkpoint seed inventory mismatch for {mkey!r}: missing={missing_s}, extra={extra_s}"
                    )
                for s_str, exp_h in exp_by_seed.items():
                    if got_by_seed[s_str] != exp_h:
                        raise ValueError(
                            f"Cohort {label} checkpoint hash mismatch for {mkey} s{s_str}: "
                            f"got {got_by_seed[s_str]!r}, expected {exp_h!r}"
                        )

    da, db = table_a.get("decision", {}), table_b.get("decision", {})
    group_keys = (
        "ep1_baseline_harm_pass",
        "ep1_gate_mitigation_pass",
        "ep2_degenerate_controls_pass",
        "ep2_baseline_harm_pass",
        "ep2_gate_mitigation_pass",
    )
    agreed = {k: bool(da.get(k) and db.get(k)) for k in group_keys}
    crit_a = da.get("criteria", {})
    crit_b = db.get("criteria", {})
    per_criterion_agreed = {
        k: {
            "cohort_A_passed": bool(crit_a.get(k, {}).get("passed", False)),
            "cohort_B_passed": bool(crit_b.get(k, {}).get("passed", False)),
            "both_passed": bool(crit_a.get(k, {}).get("passed", False) and crit_b.get(k, {}).get("passed", False)),
        }
        for k in sorted(set(crit_a.keys()) | set(crit_b.keys()))
    }
    return {
        "manifest_lock_sha256": table_a.get("manifest_lock_sha256"),
        "cohort_A": da,
        "cohort_B": db,
        "both_cohorts_agreed": agreed,
        "per_criterion_agreed": per_criterion_agreed,
        "overall_status": "CONFIRMED" if all(agreed.values()) else "UNREPLICATED_OR_INCONCLUSIVE",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-dir-b", type=Path, default=None, help="Cohort B run directory for strict two-cohort final agreement.")
    ap.add_argument("--manifest", type=Path, default=None, help="Approved confirmatory manifest JSON for final lock verification.")
    ap.add_argument("--lock-sha256", type=str, default=None, help="Expected canonical SHA-256 of the approved manifest.")
    ap.add_argument("--verify-against", type=Path, default=None, help="Assert exact JSON match against saved primary_table.json.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    table_a = compute_cohort_table(args.run_dir)
    if args.verify_against is not None:
        saved = json.loads(args.verify_against.read_text(encoding="utf-8"))
        if table_a != saved:
            raise AssertionError(f"Reproduced table differs from {args.verify_against}!")
        print(f"EXACT MATCH verified from raw JSONL rows (zero weights/PyTorch) against {args.verify_against}")

    out_payload = table_a
    if args.run_dir_b is not None:
        if args.manifest is None or not args.lock_sha256:
            ap.error("Final A+B verification (--run-dir-b) requires both --manifest and --lock-sha256")
        table_b = compute_cohort_table(args.run_dir_b)
        approved = json.loads(args.manifest.read_text(encoding="utf-8"))
        out_payload = {
            "cohort_A": table_a,
            "cohort_B": table_b,
            "agreement": evaluate_two_cohort_agreement(
                table_a,
                table_b,
                strict_final=True,
                approved_manifest=approved,
                expected_lock_sha256=args.lock_sha256,
            ),
        }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote reproduced table to {args.out}")
    else:
        print(json.dumps(out_payload["decision"] if "decision" in out_payload else out_payload["agreement"], indent=2))


if __name__ == "__main__":
    main()
