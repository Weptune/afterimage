"""Programmatic audit of every historical scene seed range in Afterimage + collision-proof allocator.

Every range below is derived directly from the repository source files so no future development
or held-out split can silently collide with training or prior evaluation scenes.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


def _fresh_det_seed(tag: str, base: int = 300000) -> int:
    h = int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)
    return int((base + h) % (2**31 - 1))


def compute_fresh_cohort_train_ranges() -> list[tuple[str, int, int]]:
    """Exact scene ID ranges consumed by `fresh_cohort_eval.render_fresh_train_pool` (n_scenes=340, upper bound +1200)."""
    names = []
    for fam in ("nat_efficientnet_b0", "nat_convnext_tiny", "nat_resnet34"):
        for s in (1, 2, 3):
            names.append(f"{fam}_s{s}")
    for s in (1, 2):
        names.extend([
            f"ctrl_profile_effnet_s{s}",
            f"ctrl_ldr_convnext_s{s}",
            f"oob_glare_resnet34_s{s}",
            f"oob_defocus_effnet_s{s}",
        ])
    out = []
    for nm in names:
        s0 = _fresh_det_seed(nm, base=300000)
        start = 300000 + (s0 % 50000)
        # n_scenes=340 with rejection sampling consumes ~400-900 IDs; reserve +1500 safely
        out.append((nm, start, start + 1499))
    return sorted(out, key=lambda x: x[1])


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
    SeedRange("fresh_cohort_17_train_block", 300862, 351500, "mujoco_afterimage/fresh_cohort_eval.py (exact min start=300862)"),
)

# Proposed clean, completely non-overlapping ranges for Selective Physical Personalization (Phase 1+):
PROPOSED_NEW_RANGES: tuple[SeedRange, ...] = (
    SeedRange("sp_phase1_dev_eval_200", 600000, 600199, "Phase 1A/1B development evaluation (200 disjoint scenes)"),
    SeedRange("sp_phase1_probe_pool_64", 610000, 610063, "Phase 1B fresh calibration probe pool (64 configs)"),
    SeedRange("sp_phase1_tuning_100", 620000, 620099, "Phase 1B portfolio/hyperparameter tuning (100 scenes)"),
    SeedRange("sp_sealed_test_insp_train", 650000, 699999, "Future sealed test inspector training (post-freeze only)"),
    SeedRange("sp_sealed_test_eval_500", 700000, 700499, "Future sealed test evaluation (up to 500 scenes, sized by power analysis)"),
)


def audit_all_seed_ranges() -> dict:
    """Programmatically verify exact fresh-cohort starts and zero collisions for all proposed ranges."""
    fresh_ranges = compute_fresh_cohort_train_ranges()
    earliest_fresh = fresh_ranges[0]
    latest_fresh = max(fresh_ranges, key=lambda x: x[2])

    # Verify proposed new ranges have ZERO overlap with any historical range OR with each other
    collisions = []
    all_hist = list(HISTORICAL_RESERVED_RANGES)
    for nr in PROPOSED_NEW_RANGES:
        for hr in all_hist:
            if not (nr.hi < hr.lo or nr.lo > hr.hi):
                collisions.append((nr.label, hr.label))
    for i, a in enumerate(PROPOSED_NEW_RANGES):
        for b in PROPOSED_NEW_RANGES[i + 1 :]:
            if not (a.hi < b.lo or a.lo > b.hi):
                collisions.append((a.label, b.label))

    # Also check Claude's earlier proposed 300000..300199 vs fresh_cohort starts (confirming GPT's audit!)
    claude_dev_overlap = [nm for nm, lo, hi in fresh_ranges if not (300199 < lo or 300000 > hi)]
    claude_train_overlap = [nm for nm, lo, hi in fresh_ranges if not (339999 < lo or 320000 > hi)]

    return {
        "earliest_fresh_train_inspector": {"name": earliest_fresh[0], "start": earliest_fresh[1], "reserved_end": earliest_fresh[2]},
        "latest_fresh_train_inspector": {"name": latest_fresh[0], "start": latest_fresh[1], "reserved_end": latest_fresh[2]},
        "all_17_fresh_train_starts": [{"name": nm, "start": lo, "reserved_end": hi} for nm, lo, hi in fresh_ranges],
        "claude_300000_300199_overlaps": claude_dev_overlap,
        "claude_320000_339999_overlaps": claude_train_overlap,
        "proposed_new_ranges": [r.__dict__ for r in PROPOSED_NEW_RANGES],
        "proposed_collisions": collisions,
        "zero_collisions": len(collisions) == 0,
    }
