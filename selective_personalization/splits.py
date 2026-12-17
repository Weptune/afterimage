"""Programmatic audit of every historical scene seed range in Afterimage + collision-proof allocator.

Uses the actual `sample_meta_scene` rejection logic (including the `dist <= 0.80` filter for defocus
inspectors!) rather than a guessed fixed offset, so historical bounds accurately reflect rejection sampling.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


def _fresh_det_seed(tag: str, base: int = 300000) -> int:
    h = int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)
    return int((base + h) % (2**31 - 1))


def compute_fresh_cohort_train_ranges(n_scenes: int = 340) -> list[dict]:
    """Trace exact start IDs and distance-filter rejection-sampled minimum end IDs for all 17 fresh inspectors."""
    from mujoco_afterimage.env_meta_mj import sample_meta_scene

    specs = []
    for fam in ("nat_efficientnet_b0", "nat_convnext_tiny", "nat_resnet34"):
        for s in (1, 2, 3):
            specs.append((f"{fam}_s{s}", "rgb"))
    for s in (1, 2):
        specs.extend([
            (f"ctrl_profile_effnet_s{s}", "grayscale"),
            (f"ctrl_ldr_convnext_s{s}", "ldr_clip"),
            (f"oob_glare_resnet34_s{s}", "specular_glare"),
            (f"oob_defocus_effnet_s{s}", "dof_defocus"),
        ])

    out = []
    for nm, mode in specs:
        s0 = _fresh_det_seed(nm, base=300000)
        start = 300000 + (s0 % 50000)
        sid = start
        if mode == "dof_defocus":
            passed = 0
            while passed < n_scenes:
                sc = sample_meta_scene(sid, split="train_insp")
                eye = sc.cam.eye_pos()
                if float(np.linalg.norm(eye - np.array([sc.frag_x, sc.frag_y, 0.04]))) <= 0.80:
                    passed += 1
                sid += 1
            min_end = sid - 1
            # Extra safety buffer for ray-visibility rejections (~25% extra on top of distance-filter span)
            safe_end = min_end + int(0.35 * (min_end - start)) + 500
        else:
            min_end = start + n_scenes - 1
            safe_end = start + 1500
        out.append({
            "name": nm,
            "sensor_mode": mode,
            "start": int(start),
            "min_end_after_dist_filter": int(min_end),
            "conservative_reserved_end": int(safe_end),
        })
    return sorted(out, key=lambda x: x["start"])


@dataclass(frozen=True)
class SeedRange:
    label: str
    lo: int
    hi: int  # inclusive
    source: str


HISTORICAL_RESERVED_RANGES: tuple[SeedRange, ...] = (
    SeedRange("orig_zoo_train_12", 10000, 23999, "mujoco_afterimage/inspector_zoo.py"),
    SeedRange("meta_train_rollouts", 12000, 13999, "mujoco_afterimage/meta_afterimage.py"),
    SeedRange("meta_val_38k", 38000, 38999, "mujoco_afterimage/laplace_and_lifelong.py & run_lifelong_and_loio.py"),
    SeedRange("probe_pool_32", 42000, 42999, "mujoco_afterimage/meta_afterimage.py"),
    SeedRange("dev_opportunity_causal_audit", 60000, 69999, "mujoco_afterimage/opportunity_audit.py"),
    SeedRange("diff_afterimage_test_80k", 80000, 89999, "mujoco_afterimage/run_diff_afterimage.py"),
    SeedRange("meta_locked_92k", 92000, 92999, "mujoco_afterimage/meta_afterimage.py"),
    SeedRange("ttt_locked_95k", 95000, 95999, "mujoco_afterimage/afterimage_ttt.py"),
    SeedRange("factorttt_locked_97k", 97000, 97999, "mujoco_afterimage/factor_ttt.py"),
    SeedRange("laplace_handoff_lifelong_99k", 99000, 99999, "mujoco_afterimage/laplace_and_lifelong.py & run_lifelong_and_loio.py"),
    SeedRange("fresh_cohort_17_eval_and_handoff", 105000, 105999, "mujoco_afterimage/fresh_cohort_eval.py"),
    SeedRange("diff_matched_search_185k", 185000, 185999, "docs/evidence/mujoco-diff-afterimage/MATCHED_SEARCH.md"),
    SeedRange("fresh_cohort_17_train_block", 300862, 370000, "mujoco_afterimage/fresh_cohort_eval.py (exact rejection-sampled block incl. defocus)"),
)

PROPOSED_NEW_RANGES: tuple[SeedRange, ...] = (
    SeedRange("sp_phase1a_dev_eval_120", 600000, 600119, "Phase 1A development evaluation (120 disjoint opp-hemi scenes)"),
    SeedRange("sp_phase1a_probe_pool_64", 610000, 610063, "Phase 1A fresh calibration probe pool (64 configs)"),
    SeedRange("sp_phase1b_tuning_100", 620000, 620099, "Phase 1B future portfolio/policy tuning (100 scenes)"),
    SeedRange("sp_sealed_test_insp_train", 650000, 699999, "Future sealed test inspector training (post-freeze only)"),
    SeedRange("sp_sealed_test_eval_500", 700000, 700499, "Future sealed test evaluation (up to 500 scenes)"),
)


def audit_all_seed_ranges() -> dict:
    fresh_ranges = compute_fresh_cohort_train_ranges()
    earliest_fresh = fresh_ranges[0]
    latest_fresh = max(fresh_ranges, key=lambda x: x["conservative_reserved_end"])
    assert latest_fresh["conservative_reserved_end"] <= 370000, "Historical fresh train block upper bound exceeded!"

    collisions = []
    for nr in PROPOSED_NEW_RANGES:
        for hr in HISTORICAL_RESERVED_RANGES:
            if not (nr.hi < hr.lo or nr.lo > hr.hi):
                collisions.append((nr.label, hr.label))
    for i, a in enumerate(PROPOSED_NEW_RANGES):
        for b in PROPOSED_NEW_RANGES[i + 1 :]:
            if not (a.hi < b.lo or a.lo > b.hi):
                collisions.append((a.label, b.label))

    return {
        "earliest_fresh_train_inspector": earliest_fresh,
        "latest_fresh_train_inspector": latest_fresh,
        "all_17_fresh_train_ranges": fresh_ranges,
        "proposed_new_ranges": [r.__dict__ for r in PROPOSED_NEW_RANGES],
        "proposed_collisions": collisions,
        "zero_collisions": len(collisions) == 0,
    }
