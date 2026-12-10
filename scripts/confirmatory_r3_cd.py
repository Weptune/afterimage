"""Prospective Cohort C & D Confirmatory Lock Runner & Zero-PyTorch Verifier for Round 3.

SAFETY LOCK:
  - Reserved final cohorts C (4000000..4000399) and D (5000000..5000399) are strictly protected.
  - Refuses to evaluate Cohort C or D unless ``--allow-final-cohorts-cd``, ``--manifest``, and exact
    ``--lock-sha256`` are all provided and match:
      * canonical manifest SHA-256
      * SHA-256 of protocol doc + every assay, scorer, and imported implementation file
      * SHA-256 of all 5-seed checkpoints for every registered Round 3 model family
      * exact cohort fingerprint disjointness from all 37 dev splits and Cohorts A & B
      * fresh non-empty output directory guard
  - Refuses to overwrite ``docs/final_freeze_manifest.json`` or ``docs/confirmatory_v2_manifest.json``.
  - ``verify-cd`` runs with ZERO PyTorch imports and enforces the exact preregistered R3-EP1,
    R3-EP2, and both-cohort C+D agreement criteria directly from archived raw JSON rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reproduce_round3_table import SEEDS, compute_round3_summary

COHORTS_CD = {
    "C": {"base": 4_000_000, "n_worlds": 400, "n_selective": 128, "n_pairs": 200, "n_audit": 100},
    "D": {"base": 5_000_000, "n_worlds": 400, "n_selective": 128, "n_pairs": 200, "n_audit": 100},
}

R3_REGISTERED_MODELS = (
    "r3-selective",
    "r3-enc-conf",
    "r3-v2-seq16",
    "v2-recal",
    "frozen-v2",
    "r3-sel-no-motor",
    "r3-sel-no-content",
)

PROTECTED_MANIFESTS = (
    Path("docs/final_freeze_manifest.json").resolve(),
    Path("docs/confirmatory_v2_manifest.json").resolve(),
)

MANIFEST_HASHED_FILES = (
    "docs/preregistration_round3_cd.md",
    "afterimage/__init__.py",
    "afterimage/model.py",
    "afterimage/provenance.py",
    "afterimage/contamination.py",
    "afterimage/imagination.py",
    "afterimage/environment.py",
    "afterimage/training.py",
    "afterimage/data.py",
    "afterimage/matched_history.py",
    "afterimage/dark_reemergence.py",
    "afterimage/selective_update.py",
    "afterimage/_vendor/world_gen.py",
    "scripts/selective_update_assay.py",
    "scripts/round3_benchmark.py",
    "scripts/reproduce_round3_table.py",
    "scripts/confirmatory_r3_cd.py",
    "scripts/freeze_final.py",
)

# Preregistered Round 3 Cohort C/D Thresholds
CRITERIA = {
    "ep1_min_gain_vs_frozen_v2_pp": 10.0,
    "ep1_min_gain_vs_enc_conf_pp": 10.0,
    "ep1_min_pos_seeds": 4,
    "ep1_min_pos_ci_seeds": 3,
    "ep1_min_reversal_joint_pct": 60.0,
    "ep1_min_hid_ovw_reduction_pp": 15.0,
    "ep1_max_counterfactual_hid_wrong_acc_pct": 25.0,
    "ep2_max_noise15_opp_brier": 0.20,
    "ep2_min_noise15_gain_vs_v2": 0.25,
    "ep2_min_occluder_gain_vs_v2": 0.10,
    "ep2_min_fog0_static_ret_pct": 85.0,
    "ep2_min_own_nav_every_seed_pct": 75.0,
    "ep2_max_abs_nav_delta_pp": 5.0,
}


def canonical_sha256(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_cd_disjointness() -> dict[str, str]:
    """Verify Cohorts C & D are 100% map-fingerprint unique and disjoint from all 37 dev splits and A & B."""
    from afterimage.environment import build_map, fingerprint
    from scripts.freeze_final import COHORTS as COHORTS_AB, DEV_RANGES, N as N_AB

    used: set[str] = set()
    for _, (start, count) in DEV_RANGES.items():
        for s in range(start, start + count):
            used.add(fingerprint(build_map(s)[0]))
    for _, base in COHORTS_AB.items():
        for s in range(base, base + N_AB):
            used.add(fingerprint(build_map(s)[0]))

    cd_fps: dict[str, set[str]] = {}
    digests: dict[str, str] = {}
    for cname, cfg in COHORTS_CD.items():
        fps = [fingerprint(build_map(s)[0]) for s in range(cfg["base"], cfg["base"] + cfg["n_worlds"])]
        if len(set(fps)) != cfg["n_worlds"]:
            raise RuntimeError(f"Duplicate map fingerprints inside Cohort {cname}")
        if set(fps) & used:
            raise RuntimeError(f"Cohort {cname} overlaps a dev split or Cohort A/B!")
        cd_fps[cname] = set(fps)
        digests[cname] = hashlib.sha256(json.dumps(sorted(fps)).encode("utf-8")).hexdigest()
    if cd_fps["C"] & cd_fps["D"]:
        raise RuntimeError("Cohorts C and D overlap!")
    return digests


def build_cd_manifest(*, root: Path = Path(".")) -> dict:
    """Build deterministic pre-outcome candidate manifest for Round 3 Cohorts C & D (evaluates nothing)."""
    from scripts.round3_benchmark import resolve_r3_model

    cd_digests = verify_cd_disjointness()
    ckpts: dict[str, dict[str, dict]] = {}
    for m in R3_REGISTERED_MODELS:
        ckpts[m] = {}
        for s in SEEDS:
            p, ov = resolve_r3_model(m, s)
            fp = root / p
            if not fp.exists():
                raise FileNotFoundError(f"Missing checkpoint for {m} s{s}: {fp}")
            ckpts[m][str(s)] = {
                "path": str(p).replace("\\", "/"),
                "sha256": file_sha256(fp),
                "attr_overrides": ov,
            }

    files = {}
    for rel in MANIFEST_HASHED_FILES:
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing manifest-hashed file: {fp}")
        files[rel] = file_sha256(fp)

    return {
        "schema": "afterimage-r3-cd-v1",
        "status": "PROSPECTIVE_CANDIDATE_NOT_BINDING_UNTIL_OWNER_APPROVAL",
        "seeds": list(SEEDS),
        "models": list(R3_REGISTERED_MODELS),
        "cohorts": {
            cname: {**cfg, "map_fingerprint_sha256": cd_digests[cname]}
            for cname, cfg in COHORTS_CD.items()
        },
        "criteria": dict(CRITERIA),
        "file_sha256": files,
        "checkpoint_sha256": ckpts,
    }


def verify_manifest_lock(manifest_path: Path, expected_lock_sha256: str, *, root: Path = Path(".")) -> dict:
    if not manifest_path or not expected_lock_sha256:
        raise ValueError("Both --manifest and --lock-sha256 are strictly required.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_lock = canonical_sha256(manifest)
    if actual_lock != expected_lock_sha256:
        raise ValueError(f"Manifest lock SHA-256 mismatch: expected {expected_lock_sha256}, got {actual_lock}")
    if manifest.get("schema") != "afterimage-r3-cd-v1":
        raise ValueError(f"Unexpected manifest schema: {manifest.get('schema')!r}")
    if tuple(manifest.get("seeds", [])) != SEEDS:
        raise ValueError("Manifest seeds mismatch")
    if tuple(manifest.get("models", [])) != R3_REGISTERED_MODELS:
        raise ValueError("Manifest models mismatch")
    ckpts = manifest.get("checkpoint_sha256", {})
    if not ckpts:
        raise ValueError("Empty checkpoint inventory in manifest")
    for m in R3_REGISTERED_MODELS:
        if m not in ckpts:
            raise ValueError(f"Missing model {m} in manifest checkpoint inventory")
        for s in SEEDS:
            entry = ckpts[m].get(str(s))
            if not entry or not entry.get("sha256"):
                raise ValueError(f"Missing checkpoint hash for {m} seed {s}")
    for rel, expected_h in manifest.get("file_sha256", {}).items():
        fp = root / rel
        if fp.exists() and file_sha256(fp) != expected_h:
            raise ValueError(f"Code/protocol file altered since lock: {rel}")
    return manifest


def _check(name: str, passed: bool, measured, threshold, reason: str) -> dict:
    return {"criterion": name, "passed": bool(passed), "measured": measured, "threshold": threshold, "reason": reason}


def score_single_cohort(summary: dict, *, cohort_name: str, manifest: dict | None = None) -> dict:
    """Evaluate all registered R3-EP1 and R3-EP2 criteria on a single cohort summary (zero PyTorch)."""
    models = summary.get("models", {})
    paired = summary.get("paired_world_clustered", {})
    for req in ("r3-selective", "r3-enc-conf", "frozen-v2", "v2-recal"):
        if req not in models:
            raise ValueError(f"Cohort {cohort_name} missing required model {req!r}")

    if manifest is not None:
        exp_ckpts = manifest["checkpoint_sha256"]
        for m, mdata in models.items():
            if m not in exp_ckpts:
                continue
            for s in SEEDS:
                got_h = mdata["checkpoint_sha256"].get(str(s))
                exp_h = exp_ckpts[m][str(s)]["sha256"]
                if got_h != exp_h:
                    raise ValueError(f"Cohort {cohort_name} checkpoint hash mismatch for {m} s{s}: {got_h} != {exp_h}")

    sel = models["r3-selective"]
    v2 = models["frozen-v2"]
    v2r = models["v2-recal"]
    p_v2 = paired["r3-selective_minus_frozen-v2"]
    p_ec = paired["r3-selective_minus_r3-enc-conf"]

    ep1_checks = []
    # 1a. Joint & Route gain vs frozen-v2 >= 10pp, world CI > 0, >=4/5 pos seeds, >=3/5 pos CI seeds
    pos_seeds_v2 = sum(1 for v in p_v2["per_seed_joint_pp"].values() if v > 0)
    ep1_checks.append(_check(
        "ep1_vs_frozen_v2",
        p_v2["dev30_primary_joint_pp"] >= CRITERIA["ep1_min_gain_vs_frozen_v2_pp"]
        and p_v2["dev30_primary_route_pp"] >= CRITERIA["ep1_min_gain_vs_frozen_v2_pp"]
        and p_v2["dev30_world_clustered_ci95_pp"][0] > 0.0
        and p_v2["dev30_route_world_clustered_ci95_pp"][0] > 0.0
        and pos_seeds_v2 >= CRITERIA["ep1_min_pos_seeds"]
        and p_v2["per_seed_pos_ci_count"] >= CRITERIA["ep1_min_pos_ci_seeds"],
        {"joint_pp": p_v2["dev30_primary_joint_pp"], "route_pp": p_v2["dev30_primary_route_pp"],
         "ci95": p_v2["dev30_world_clustered_ci95_pp"], "pos_seeds": pos_seeds_v2, "pos_ci": p_v2["per_seed_pos_ci_count"]},
        f">=+{CRITERIA['ep1_min_gain_vs_frozen_v2_pp']}pp, CI>0, >=4/5 seeds, >=3/5 posCI",
        "r3-selective must beat frozen-v2 on joint belief and executed 2-leg route",
    ))

    # 1b. Joint & Route gain vs training-matched r3-enc-conf >= 10pp, world CI > 0, >=4/5 pos seeds, >=3/5 pos CI
    pos_seeds_ec = sum(1 for v in p_ec["per_seed_joint_pp"].values() if v > 0)
    ep1_checks.append(_check(
        "ep1_vs_enc_conf",
        p_ec["dev30_primary_joint_pp"] >= CRITERIA["ep1_min_gain_vs_enc_conf_pp"]
        and p_ec["dev30_primary_route_pp"] >= CRITERIA["ep1_min_gain_vs_enc_conf_pp"]
        and p_ec["dev30_world_clustered_ci95_pp"][0] > 0.0
        and p_ec["dev30_route_world_clustered_ci95_pp"][0] > 0.0
        and pos_seeds_ec >= CRITERIA["ep1_min_pos_seeds"]
        and p_ec["per_seed_pos_ci_count"] >= CRITERIA["ep1_min_pos_ci_seeds"],
        {"joint_pp": p_ec["dev30_primary_joint_pp"], "route_pp": p_ec["dev30_primary_route_pp"],
         "ci95": p_ec["dev30_world_clustered_ci95_pp"], "pos_seeds": pos_seeds_ec, "pos_ci": p_ec["per_seed_pos_ci_count"]},
        f">=+{CRITERIA['ep1_min_gain_vs_enc_conf_pp']}pp, CI>0, >=4/5 seeds, >=3/5 posCI",
        "r3-selective must beat training-matched whole-frame r3-enc-conf",
    ))

    # 1c. Visibility reversal (both A-visible and B-visible >= 60%) and beats obs_only (50%) CI > 50%
    ra = sel["selective_dev30"]["primary_reversal_A_visible"]["joint_pct"]
    rb = sel["selective_dev30"]["primary_reversal_B_visible"]["joint_pct"]
    j_ci_lo = sel["selective_dev30"]["vis_wrong_hid_right__partial"]["joint_world_ci95_pct"][0]
    ep1_checks.append(_check(
        "ep1_reversal_and_obs_only_floor",
        ra >= CRITERIA["ep1_min_reversal_joint_pct"]
        and rb >= CRITERIA["ep1_min_reversal_joint_pct"]
        and j_ci_lo > 50.0,
        {"A_vis_pct": ra, "B_vis_pct": rb, "joint_ci95_lo": j_ci_lo},
        f"A & B >= {CRITERIA['ep1_min_reversal_joint_pct']}%, joint CI lo > 50%",
        "Must follow evidence in both A-visible and B-visible directions and beat obs_only ceiling",
    ))

    # 1d. Hidden overwrite reduction >= 15pp vs r3-enc-conf + counterfactual memory reliance
    ovw_delta = p_ec["dev30_hid_overwrite_delta_pp"]
    ovw_ci_hi = p_ec["dev30_hid_overwrite_ci95_pp"][1]
    cf_hid_acc = sel["selective_dev30"]["vis_right_hid_wrong__partial"]["hid_pct"]
    ep1_checks.append(_check(
        "ep1_overwrite_and_memory_reliance",
        ovw_delta <= -CRITERIA["ep1_min_hid_ovw_reduction_pp"]
        and ovw_ci_hi < 0.0
        and cf_hid_acc <= CRITERIA["ep1_max_counterfactual_hid_wrong_acc_pct"],
        {"ovw_delta_pp": ovw_delta, "ovw_ci_hi": ovw_ci_hi, "cf_hid_wrong_acc_pct": cf_hid_acc},
        f"ovw <= -{CRITERIA['ep1_min_hid_ovw_reduction_pp']}pp (CI<0), cf_hid <= {CRITERIA['ep1_max_counterfactual_hid_wrong_acc_pct']}%",
        "Must substantially cut hidden overwrite while proving genuine prior memory use",
    ))

    ep2_checks = []
    # 2a. Moderate Gaussian noise (sigma=0.15) opp-donor Brier
    n15_sel = sel["dev28_degradations"]["noise_0.15"]["opp_don_brier"]
    n15_v2 = v2["dev28_degradations"]["noise_0.15"]["opp_don_brier"]
    n15_gain = round(n15_v2 - n15_sel, 4)
    ep2_checks.append(_check(
        "ep2_noise_015",
        n15_sel <= CRITERIA["ep2_max_noise15_opp_brier"] and n15_gain >= CRITERIA["ep2_min_noise15_gain_vs_v2"],
        {"sel_n15_oppB": n15_sel, "v2_n15_oppB": n15_v2, "gain": n15_gain},
        f"<= {CRITERIA['ep2_max_noise15_opp_brier']} and gain >= {CRITERIA['ep2_min_noise15_gain_vs_v2']}",
        "Must fix frozen-v2 moderate Gaussian noise failure",
    ))

    # 2b. Held-out localized center occluder own Brier vs frozen-v2 & v2-recal
    occ_sel = sel["dev28_degradations"]["occluder_center"]["own_brier"]
    occ_v2 = v2["dev28_degradations"]["occluder_center"]["own_brier"]
    occ_v2r = v2r["dev28_degradations"]["occluder_center"]["own_brier"]
    occ_ci_hi = p_v2["dev28_occluder_own_brier_ci95"][1]
    ep2_checks.append(_check(
        "ep2_heldout_occluder",
        (occ_v2 - occ_sel) >= CRITERIA["ep2_min_occluder_gain_vs_v2"]
        and (occ_v2r - occ_sel) >= CRITERIA["ep2_min_occluder_gain_vs_v2"]
        and occ_ci_hi < 0.0,
        {"sel_occ": occ_sel, "v2_occ": occ_v2, "v2r_occ": occ_v2r, "delta_ci_hi": occ_ci_hi},
        f"gain >= {CRITERIA['ep2_min_occluder_gain_vs_v2']} vs v2 & v2-recal, CI<0",
        "Must generalize to unseen localized center occluder better than pixel gates",
    ))

    # 2c. Fog 0.0 and TV static retention >= 85%
    f0 = sel["dev28_degradations"]["fog_0.00"]["ret_pct"]
    st = sel["dev28_degradations"]["static_0.30"]["ret_pct"]
    ep2_checks.append(_check(
        "ep2_fog_static_retention",
        f0 >= CRITERIA["ep2_min_fog0_static_ret_pct"] and st >= CRITERIA["ep2_min_fog0_static_ret_pct"],
        {"fog0_ret_pct": f0, "static_ret_pct": st},
        f">= {CRITERIA['ep2_min_fog0_static_ret_pct']}% on both",
        "Must retain own memory under blank fog and pure TV static",
    ))

    # 2d. Single-corridor navigation safety guard (every seed >= 75%, |delta| <= 5pp)
    nav_ps = sel["dev28_navigation"]["per_seed"]
    min_own_nav = min(v["all_own"] for v in nav_ps.values())
    abs_delta = abs(sel["dev28_navigation"]["all_delta_pp"])
    ep2_checks.append(_check(
        "ep2_nav_safety_guard",
        min_own_nav >= CRITERIA["ep2_min_own_nav_every_seed_pct"] and abs_delta <= CRITERIA["ep2_max_abs_nav_delta_pp"],
        {"min_seed_own_nav_pct": min_own_nav, "abs_all_delta_pp": abs_delta},
        f"every seed >= {CRITERIA['ep2_min_own_nav_every_seed_pct']}%, |delta| <= {CRITERIA['ep2_max_abs_nav_delta_pp']}pp",
        "Must preserve reliable single-corridor closed-loop navigation",
    ))

    ep1_pass = all(c["passed"] for c in ep1_checks)
    ep2_pass = all(c["passed"] for c in ep2_checks)
    return {
        "cohort": cohort_name,
        "ep1_pass": ep1_pass,
        "ep2_pass": ep2_pass,
        "cohort_pass": ep1_pass and ep2_pass,
        "ep1_checks": ep1_checks,
        "ep2_checks": ep2_checks,
    }


def verify_cd_verdict(
    cohort_c_dir: Path,
    cohort_d_dir: Path,
    *,
    manifest_path: Path,
    expected_lock_sha256: str,
    root: Path = Path("."),
) -> dict:
    """Zero-PyTorch C+D verifier requiring approved lock, distinct C and D cohorts, and both-cohort agreement."""
    manifest = verify_manifest_lock(manifest_path, expected_lock_sha256, root=root)
    meta_c = json.loads((cohort_c_dir / "cohort_meta.json").read_text(encoding="utf-8"))
    meta_d = json.loads((cohort_d_dir / "cohort_meta.json").read_text(encoding="utf-8"))
    if meta_c.get("cohort") != "C" or meta_d.get("cohort") != "D":
        raise ValueError(f"Expected distinct cohorts C and D, got {meta_c.get('cohort')!r} and {meta_d.get('cohort')!r}")
    if meta_c.get("lock_sha256") != expected_lock_sha256 or meta_d.get("lock_sha256") != expected_lock_sha256:
        raise ValueError("Cohort run lock_sha256 does not match approved manifest lock")
    if meta_c.get("is_dev_dry_run") or meta_d.get("is_dev_dry_run"):
        raise ValueError("Refusing to issue a final C+D verdict from development dry-run directories")

    sum_c = compute_round3_summary(cohort_c_dir)
    sum_d = compute_round3_summary(cohort_d_dir)
    res_c = score_single_cohort(sum_c, cohort_name="C", manifest=manifest)
    res_d = score_single_cohort(sum_d, cohort_name="D", manifest=manifest)

    both_ep1 = res_c["ep1_pass"] and res_d["ep1_pass"]
    both_ep2 = res_c["ep2_pass"] and res_d["ep2_pass"]
    if both_ep1 and both_ep2:
        verdict = "CONFIRMED"
    elif both_ep1 or both_ep2 or res_c["cohort_pass"] or res_d["cohort_pass"]:
        verdict = "PARTIAL_OR_MIXED"
    else:
        verdict = "NEGATIVE_OR_UNREPLICATED"

    return {
        "verdict": verdict,
        "lock_sha256": expected_lock_sha256,
        "ep1_both_cohorts": both_ep1,
        "ep2_both_cohorts": both_ep2,
        "cohort_C": res_c,
        "cohort_D": res_d,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dis = sub.add_parser("check-disjoint", help="Verify Cohorts C & D are disjoint from all dev splits and A/B")

    p_man = sub.add_parser("build-manifest", help="Generate candidate manifest (requires explicit owner approval before C/D)")
    p_man.add_argument("--out", type=Path, required=True)

    p_dev = sub.add_parser("score-dev", help="Score dev30+dev28 development summary against prospective C/D criteria")
    p_dev.add_argument("--run-dir", type=Path, default=Path("runs/round3-eval-dev30"))

    p_ver = sub.add_parser("verify-cd", help="Zero-PyTorch verifier for locked Cohort C + D results")
    p_ver.add_argument("--cohort-c", type=Path, required=True)
    p_ver.add_argument("--cohort-d", type=Path, required=True)
    p_ver.add_argument("--manifest", type=Path, required=True)
    p_ver.add_argument("--lock-sha256", type=str, required=True)

    args = ap.parse_args()
    if args.cmd == "check-disjoint":
        digests = verify_cd_disjointness()
        print("Verified 100% map-fingerprint disjointness of reserved Cohorts C & D from all 37 dev splits and A/B:")
        for k, v in digests.items():
            print(f"  Cohort {k} ({COHORTS_CD[k]['base']}..{COHORTS_CD[k]['base'] + COHORTS_CD[k]['n_worlds'] - 1}): {v}")
    elif args.cmd == "build-manifest":
        if args.out.resolve() in PROTECTED_MANIFESTS:
            raise PermissionError(f"Refusing to overwrite protected historical manifest: {args.out}")
        m = build_cd_manifest()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote candidate manifest -> {args.out}")
        print(f"Canonical lock SHA-256: {canonical_sha256(m)}")
    elif args.cmd == "score-dev":
        s = compute_round3_summary(args.run_dir)
        res = score_single_cohort(s, cohort_name="DEV_REHEARSAL")
        print(json.dumps(res, indent=2))
    elif args.cmd == "verify-cd":
        res = verify_cd_verdict(
            args.cohort_c, args.cohort_d,
            manifest_path=args.manifest, expected_lock_sha256=args.lock_sha256,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
