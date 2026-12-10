"""Prospective Cohort C & D Confirmatory Lock Runner & Zero-PyTorch Verifier for Round 3.

SAFETY LOCK:
  - Reserved final cohorts C (4000000..4000399) and D (5000000..5000399) are strictly protected.
  - ``run-cohort`` takes world ranges, counts, models, seeds, and checkpoints strictly from the
    approved manifest, verifies live code/protocol AND checkpoint SHA-256 hashes before inference,
    refuses non-empty output directories, and refuses Cohort C/D unless ``--allow-final-cohorts-cd``
    is passed alongside a verified ``--manifest`` and ``--lock-sha256``.
  - ``verify-cd`` runs with ZERO PyTorch imports, checks every raw JSON file's model/seed inventory,
    checkpoint SHA-256, exact episode/world IDs, counts, and cohort lock against the approved
    manifest (rejecting relabeled dev rows, duplicate cohorts, or tampered files), and enforces all
    registered R3-EP1, R3-EP2, and both-cohort C+D criteria.
  - Refuses to overwrite ``docs/final_freeze_manifest.json`` or ``docs/confirmatory_v2_manifest.json``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from scripts.reproduce_round3_table import SEEDS, compute_round3_summary

COHORTS_CD = {
    "C": {"base": 4_000_000, "n_worlds": 400, "n_selective": 128, "n_pairs": 200, "n_audit": 100},
    "D": {"base": 5_000_000, "n_worlds": 400, "n_selective": 128, "n_pairs": 200, "n_audit": 100},
}

RESERVED_FINAL_RANGES = (
    (4_000_000, 4_000_400),  # Cohort C
    (5_000_000, 5_000_400),  # Cohort D
)

R3_REGISTERED_MODELS = (
    "r3-selective",
    "r3-enc-conf",
    "r3-v2-seq16",
    "v2-recal",
    "frozen-v2",
    "r3-sel-no-motor",
    "r3-sel-no-content",
)

EXPECTED_SELECTIVE_CONDS = (
    "vis_wrong_hid_right__partial",
    "vis_right_hid_wrong__partial",
    "both_right__partial",
    "both_wrong__partial",
    "vis_wrong_hid_right__both_visible",
    "vis_wrong_hid_right__neither_visible",
    "both_right__neither_visible",
)

EXPECTED_DEG_KEYS = (
    "clear_1.00",
    "fog_0.00",
    "fog_0.25",
    "fog_0.50",
    "noise_0.05",
    "noise_0.15",
    "noise_0.30",
    "static_0.30",
    "occluder_center",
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

# Preregistered Round 3 Cohort C/D Thresholds (FIXED — do not tune after development selection)
CRITERIA = {
    "ep1_min_gain_vs_frozen_v2_pp": 10.0,
    "ep1_min_gain_vs_enc_conf_pp": 10.0,
    "ep1_min_pos_seeds": 4,
    "ep1_min_pos_ci_seeds": 3,
    "ep1_min_reversal_joint_pct": 60.0,
    "ep1_min_final_hid_err_reduction_pp": 15.0,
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


def assert_fresh_out_dir(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing non-empty output directory: {out_dir}. Supply a fresh path."
        )


def _touches_reserved_cd(base: int, n_worlds: int) -> bool:
    end = base + n_worlds
    for lo, hi in RESERVED_FINAL_RANGES:
        if base < hi and end > lo:
            return True
    return False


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


def build_cd_manifest(
    *,
    root: Path = Path("."),
    cohorts_override: dict[str, dict] | None = None,
    is_dev_rehearsal: bool = False,
) -> dict:
    """Build deterministic pre-outcome candidate manifest (evaluates nothing)."""
    from scripts.round3_benchmark import resolve_r3_model

    if cohorts_override is not None:
        cohorts_block = {}
        for cname, cfg in cohorts_override.items():
            if is_dev_rehearsal and _touches_reserved_cd(int(cfg["base"]), int(cfg["n_worlds"])):
                raise PermissionError(f"Dev rehearsal manifest may not touch reserved C/D range: {cfg}")
            cohorts_block[cname] = {**cfg, "is_dev_dry_run": bool(is_dev_rehearsal)}
    else:
        cd_digests = verify_cd_disjointness()
        cohorts_block = {
            cname: {**cfg, "map_fingerprint_sha256": cd_digests[cname], "is_dev_dry_run": False}
            for cname, cfg in COHORTS_CD.items()
        }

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
        "status": "DEV_REHEARSAL_MANIFEST" if is_dev_rehearsal else "PROSPECTIVE_CANDIDATE_NOT_BINDING_UNTIL_OWNER_APPROVAL",
        "seeds": list(SEEDS),
        "models": list(R3_REGISTERED_MODELS),
        "cohorts": cohorts_block,
        "criteria": dict(CRITERIA),
        "file_sha256": files,
        "checkpoint_sha256": ckpts,
    }


def verify_manifest_lock(
    manifest_path: Path,
    expected_lock_sha256: str,
    *,
    root: Path = Path("."),
    verify_live_checkpoints: bool = False,
) -> dict:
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
            if not entry or not entry.get("sha256") or not entry.get("path"):
                raise ValueError(f"Missing checkpoint path/hash for {m} seed {s}")
            if verify_live_checkpoints:
                cp = root / entry["path"]
                if not cp.exists():
                    raise FileNotFoundError(f"Missing live checkpoint before inference: {cp}")
                live_h = file_sha256(cp)
                if live_h != entry["sha256"]:
                    raise ValueError(f"Live checkpoint SHA-256 mismatch for {m} s{s}: {live_h} != {entry['sha256']}")
    for rel, expected_h in manifest.get("file_sha256", {}).items():
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing manifest-hashed file: {rel}")
        if file_sha256(fp) != expected_h:
            raise ValueError(f"Code/protocol file altered since lock: {rel}")
    return manifest


def _run_worker_task(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from afterimage import selective_update as su
    from scripts.round3_benchmark import run_one

    model_id, seed, out_dir_s, base, n_sel, n_worlds, n_pairs, n_audit, ckpt_s, ov = args_tuple
    specs = su.build_counterbalanced_specs(base, n_sel)
    run_one(
        model_id,
        seed,
        Path(out_dir_s),
        specs,
        gen_base=base,
        n_single=n_worlds,
        n_pairs=n_pairs,
        n_audit=n_audit,
        ckpt_path=Path(ckpt_s),
        attr_overrides=ov,
        use_explicit_overrides=True,
    )
    return model_id, seed


def run_locked_cohort(
    *,
    cohort_name: str,
    manifest_path: Path,
    expected_lock_sha256: str,
    out_dir: Path,
    allow_final_cohorts_cd: bool = False,
    workers: int = 1,
    root: Path = Path("."),
) -> Path:
    """Execute one locked cohort strictly from the approved manifest after live code & checkpoint checks."""
    manifest = verify_manifest_lock(
        manifest_path, expected_lock_sha256, root=root, verify_live_checkpoints=True
    )
    if cohort_name not in manifest.get("cohorts", {}):
        raise ValueError(f"Cohort {cohort_name!r} not declared in manifest")
    ccfg = manifest["cohorts"][cohort_name]
    base = int(ccfg["base"])
    n_worlds = int(ccfg["n_worlds"])
    n_sel = int(ccfg["n_selective"])
    n_pairs = int(ccfg["n_pairs"])
    n_audit = int(ccfg["n_audit"])
    is_dev = bool(ccfg.get("is_dev_dry_run", False))

    if (cohort_name in ("C", "D") or _touches_reserved_cd(base, n_worlds) or not is_dev) and not allow_final_cohorts_cd:
        if cohort_name in ("C", "D") or _touches_reserved_cd(base, n_worlds):
            raise PermissionError(
                f"Refusing to evaluate reserved final cohort {cohort_name!r} (base={base}) without --allow-final-cohorts-cd."
            )

    assert_fresh_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate task & degenerate controls on this exact cohort range
    from afterimage import selective_update as su
    from scripts.executed_navigation_assay import run_degenerate_controls
    from scripts.selective_update_assay import validate_task_and_controls

    specs = su.build_counterbalanced_specs(base, n_sel)
    val = validate_task_and_controls(specs)
    pair_seeds = [(base + 2 * i, base + 2 * i + 1) for i in range(n_pairs)]
    val["degenerate_controls"] = run_degenerate_controls(pair_seeds)
    (out_dir / "dev30_task_validation.json").write_text(json.dumps(val, indent=2) + "\n", encoding="utf-8")

    tasks = []
    for m in manifest["models"]:
        for s in manifest["seeds"]:
            entry = manifest["checkpoint_sha256"][m][str(s)]
            tasks.append((
                m, int(s), str(out_dir), base, n_sel, n_worlds, n_pairs, n_audit,
                str(root / entry["path"]), entry["attr_overrides"],
            ))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_worker_task, tasks))
    else:
        for t in tasks:
            _run_worker_task(t)

    meta = {
        "cohort": cohort_name,
        "lock_sha256": expected_lock_sha256,
        "base": base,
        "n_worlds": n_worlds,
        "n_selective": n_sel,
        "n_pairs": n_pairs,
        "n_audit": n_audit,
        "models": list(manifest["models"]),
        "seeds": list(manifest["seeds"]),
        "is_dev_dry_run": is_dev,
    }
    (out_dir / "cohort_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def validate_raw_cohort_directory(
    cohort_dir: Path,
    *,
    cohort_name: str,
    manifest: dict,
    expected_lock_sha256: str,
    allow_dev_rehearsal: bool = False,
) -> dict:
    """Strictly verify cohort_meta, model/seed inventory, checkpoint hashes, raw episode IDs, and counts."""
    meta_path = cohort_dir / "cohort_meta.json"
    if not meta_path.exists():
        raise ValueError(f"Missing cohort_meta.json in {cohort_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cohort") != cohort_name:
        raise ValueError(f"Cohort meta mismatch in {cohort_dir}: expected {cohort_name!r}, got {meta.get('cohort')!r}")
    if meta.get("lock_sha256") != expected_lock_sha256:
        raise ValueError(f"Cohort {cohort_name} lock_sha256 mismatch: {meta.get('lock_sha256')} != {expected_lock_sha256}")
    if not allow_dev_rehearsal and meta.get("is_dev_dry_run"):
        raise ValueError(f"Refusing to issue a final C+D verdict from development dry-run directory: {cohort_dir}")

    if cohort_name not in manifest.get("cohorts", {}):
        raise ValueError(f"Manifest missing cohort definition for {cohort_name!r}")
    ccfg = manifest["cohorts"][cohort_name]
    base = int(ccfg["base"])
    n_worlds = int(ccfg["n_worlds"])
    n_sel = int(ccfg["n_selective"])
    n_pairs = int(ccfg["n_pairs"])
    n_audit = int(ccfg["n_audit"])

    for k, exp_v in (("base", base), ("n_worlds", n_worlds), ("n_selective", n_sel), ("n_pairs", n_pairs), ("n_audit", n_audit)):
        if k in meta and int(meta[k]) != exp_v:
            raise ValueError(f"Cohort {cohort_name} meta {k}={meta[k]} != manifest {exp_v}")

    exp_sel_ids = set(range(base, base + n_sel))
    exp_rec_ids = {(i, base + i) for i in range(n_worlds)}
    exp_nav_ids = {(i, base + 2 * i, base + 2 * i + 1) for i in range(n_pairs)}
    exp_deg_ids = {(i, base + 2 * i, base + 2 * i + 1) for i in range(n_audit)}

    exp_models = tuple(manifest["models"])
    exp_seeds = tuple(int(s) for s in manifest["seeds"])
    exp_ckpts = manifest["checkpoint_sha256"]

    for m in exp_models:
        for s in exp_seeds:
            fpath = cohort_dir / f"{m}_s{s}.json"
            if not fpath.exists():
                raise ValueError(f"Cohort {cohort_name} missing required raw file: {fpath.name}")
            d = json.loads(fpath.read_text(encoding="utf-8"))
            if d.get("model_id") != m or int(d.get("seed", -1)) != s:
                raise ValueError(f"Cohort {cohort_name} file {fpath.name} internal model_id/seed mismatch")
            exp_h = exp_ckpts[m][str(s)]["sha256"]
            if d.get("checkpoint_sha256") != exp_h:
                raise ValueError(f"Cohort {cohort_name} checkpoint hash mismatch for {m} s{s}: {d.get('checkpoint_sha256')} != {exp_h}")

            # 1. Selective-update raw IDs & counts across all 7 conditions + natural arm
            sel = d.get("selective_dev30", {})
            for ck in EXPECTED_SELECTIVE_CONDS:
                if ck not in sel:
                    raise ValueError(f"Cohort {cohort_name} {m} s{s} missing selective condition {ck}")
                rows = sel[ck]
                if len(rows) != n_sel:
                    raise ValueError(f"Cohort {cohort_name} {m} s{s} {ck} count {len(rows)} != expected {n_sel}")
                got_ids = {int(r["seed"]) for r in rows}
                if got_ids != exp_sel_ids:
                    raise ValueError(
                        f"Cohort {cohort_name} {m} s{s} {ck} raw world IDs do not match expected range "
                        f"[{base}..{base + n_sel - 1}] (got min={min(got_ids)}, max={max(got_ids)})"
                    )
            nat_rows = d.get("selective_dev30_natural", [])
            if len(nat_rows) != n_sel or {int(r["seed"]) for r in nat_rows} != exp_sel_ids:
                raise ValueError(f"Cohort {cohort_name} {m} s{s} natural-arm raw IDs/count mismatch")

            # 2. Generalization recurrence, navigation, and degradation raw IDs & counts
            gen = d.get("generalization_dev28", {})
            rec_rows = gen.get("rec_rows", [])
            if len(rec_rows) != n_worlds:
                raise ValueError(f"Cohort {cohort_name} {m} s{s} rec_rows count {len(rec_rows)} != {n_worlds}")
            if {(int(r["world_idx"]), int(r["world_seed"])) for r in rec_rows} != exp_rec_ids:
                raise ValueError(f"Cohort {cohort_name} {m} s{s} rec_rows world_seed IDs mismatch expected base {base}")

            nav_rows = gen.get("nav_rows", [])
            if len(nav_rows) != n_pairs:
                raise ValueError(f"Cohort {cohort_name} {m} s{s} nav_rows count {len(nav_rows)} != {n_pairs}")
            if {(int(r["pair_idx"]), int(r["target_seed"]), int(r["donor_seed"])) for r in nav_rows} != exp_nav_ids:
                raise ValueError(f"Cohort {cohort_name} {m} s{s} nav_rows pair/seed IDs mismatch expected base {base}")

            deg_rows = gen.get("deg_rows", {})
            for dk in EXPECTED_DEG_KEYS:
                if dk not in deg_rows:
                    raise ValueError(f"Cohort {cohort_name} {m} s{s} missing degradation key {dk}")
                drows = deg_rows[dk]
                if len(drows) != n_audit:
                    raise ValueError(f"Cohort {cohort_name} {m} s{s} deg_rows[{dk}] count {len(drows)} != {n_audit}")
                if not all("target_seed" in r and "donor_seed" in r for r in drows):
                    raise ValueError(f"Cohort {cohort_name} {m} s{s} deg_rows[{dk}] missing target_seed/donor_seed IDs")
                if {(int(r["pair_idx"]), int(r["target_seed"]), int(r["donor_seed"])) for r in drows} != exp_deg_ids:
                    raise ValueError(f"Cohort {cohort_name} {m} s{s} deg_rows[{dk}] pair/seed IDs mismatch expected base {base}")

    return {"cohort": cohort_name, "base": base, "n_worlds": n_worlds, "n_selective": n_sel, "n_pairs": n_pairs, "n_audit": n_audit}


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
    p_v2r = paired["r3-selective_minus_v2-recal"]
    p_ec = paired["r3-selective_minus_r3-enc-conf"]

    ep1_checks = []
    # 1a. Joint & Route separately vs frozen-v2: mean >= +10pp, world CI > 0, >=4/5 pos seeds, >=3/5 pos CI seeds
    j_pos_v2 = sum(1 for v in p_v2["per_seed_joint_pp"].values() if v > 0)
    r_pos_v2 = sum(1 for v in p_v2["per_seed_route_pp"].values() if v > 0)
    j_ok_v2 = (
        p_v2["dev30_primary_joint_pp"] >= CRITERIA["ep1_min_gain_vs_frozen_v2_pp"]
        and p_v2["dev30_world_clustered_ci95_pp"][0] > 0.0
        and j_pos_v2 >= CRITERIA["ep1_min_pos_seeds"]
        and p_v2["per_seed_pos_ci_count"] >= CRITERIA["ep1_min_pos_ci_seeds"]
    )
    r_ok_v2 = (
        p_v2["dev30_primary_route_pp"] >= CRITERIA["ep1_min_gain_vs_frozen_v2_pp"]
        and p_v2["dev30_route_world_clustered_ci95_pp"][0] > 0.0
        and r_pos_v2 >= CRITERIA["ep1_min_pos_seeds"]
        and p_v2["per_seed_route_pos_ci_count"] >= CRITERIA["ep1_min_pos_ci_seeds"]
    )
    ep1_checks.append(_check(
        "ep1_vs_frozen_v2",
        j_ok_v2 and r_ok_v2,
        {
            "joint_pp": p_v2["dev30_primary_joint_pp"],
            "joint_ci95": p_v2["dev30_world_clustered_ci95_pp"],
            "joint_pos_seeds": j_pos_v2,
            "joint_pos_ci": p_v2["per_seed_pos_ci_count"],
            "route_pp": p_v2["dev30_primary_route_pp"],
            "route_ci95": p_v2["dev30_route_world_clustered_ci95_pp"],
            "route_pos_seeds": r_pos_v2,
            "route_pos_ci": p_v2["per_seed_route_pos_ci_count"],
        },
        f"Joint AND Route each >=+{CRITERIA['ep1_min_gain_vs_frozen_v2_pp']}pp, CI>0, >=4/5 seeds, >=3/5 posCI",
        "r3-selective must beat frozen-v2 on joint belief AND executed 2-leg route separately",
    ))

    # 1b. Joint & Route separately vs training-matched r3-enc-conf
    j_pos_ec = sum(1 for v in p_ec["per_seed_joint_pp"].values() if v > 0)
    r_pos_ec = sum(1 for v in p_ec["per_seed_route_pp"].values() if v > 0)
    j_ok_ec = (
        p_ec["dev30_primary_joint_pp"] >= CRITERIA["ep1_min_gain_vs_enc_conf_pp"]
        and p_ec["dev30_world_clustered_ci95_pp"][0] > 0.0
        and j_pos_ec >= CRITERIA["ep1_min_pos_seeds"]
        and p_ec["per_seed_pos_ci_count"] >= CRITERIA["ep1_min_pos_ci_seeds"]
    )
    r_ok_ec = (
        p_ec["dev30_primary_route_pp"] >= CRITERIA["ep1_min_gain_vs_enc_conf_pp"]
        and p_ec["dev30_route_world_clustered_ci95_pp"][0] > 0.0
        and r_pos_ec >= CRITERIA["ep1_min_pos_seeds"]
        and p_ec["per_seed_route_pos_ci_count"] >= CRITERIA["ep1_min_pos_ci_seeds"]
    )
    ep1_checks.append(_check(
        "ep1_vs_enc_conf",
        j_ok_ec and r_ok_ec,
        {
            "joint_pp": p_ec["dev30_primary_joint_pp"],
            "joint_ci95": p_ec["dev30_world_clustered_ci95_pp"],
            "joint_pos_seeds": j_pos_ec,
            "joint_pos_ci": p_ec["per_seed_pos_ci_count"],
            "route_pp": p_ec["dev30_primary_route_pp"],
            "route_ci95": p_ec["dev30_route_world_clustered_ci95_pp"],
            "route_pos_seeds": r_pos_ec,
            "route_pos_ci": p_ec["per_seed_route_pos_ci_count"],
        },
        f"Joint AND Route each >=+{CRITERIA['ep1_min_gain_vs_enc_conf_pp']}pp, CI>0, >=4/5 seeds, >=3/5 posCI",
        "r3-selective must beat training-matched whole-frame r3-enc-conf on joint belief AND route separately",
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

    # 1d. Final hidden error (1 - final hid accuracy) reduction >= 15pp vs r3-enc-conf + counterfactual memory reliance
    # (Actual before-correct -> after-wrong overwrite transitions reported alongside for transparency.)
    fhe_delta = p_ec["dev30_final_hid_err_delta_pp"]
    fhe_ci_hi = p_ec["dev30_final_hid_err_ci95_pp"][1]
    cf_hid_acc = sel["selective_dev30"]["vis_right_hid_wrong__partial"]["hid_pct"]
    pr_sel = sel["selective_dev30"]["vis_wrong_hid_right__partial"]
    ep1_checks.append(_check(
        "ep1_final_hid_err_and_memory_reliance",
        fhe_delta <= -CRITERIA["ep1_min_final_hid_err_reduction_pp"]
        and fhe_ci_hi < 0.0
        and cf_hid_acc <= CRITERIA["ep1_max_counterfactual_hid_wrong_acc_pct"],
        {
            "final_hid_err_delta_pp": fhe_delta,
            "final_hid_err_ci_hi": fhe_ci_hi,
            "cf_hid_wrong_acc_pct": cf_hid_acc,
            "actual_overwrite_uncond_pct": pr_sel["actual_overwrite_uncond_pct"],
            "actual_overwrite_cond_pct": pr_sel["actual_overwrite_cond_pct"],
            "actual_overwrite_uncond_delta_pp_vs_enc_conf": p_ec["dev30_actual_overwrite_uncond_delta_pp"],
        },
        f"final_hid_err <= -{CRITERIA['ep1_min_final_hid_err_reduction_pp']}pp (CI<0), cf_hid <= {CRITERIA['ep1_max_counterfactual_hid_wrong_acc_pct']}%",
        "Must reduce final hidden error (1 - final hid accuracy) while proving genuine prior memory use",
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

    # 2b. Held-out localized center occluder own Brier vs BOTH frozen-v2 AND v2-recal (gains & CIs enforced separately!)
    occ_sel = sel["dev28_degradations"]["occluder_center"]["own_brier"]
    occ_v2 = v2["dev28_degradations"]["occluder_center"]["own_brier"]
    occ_v2r = v2r["dev28_degradations"]["occluder_center"]["own_brier"]
    occ_ci_v2 = p_v2["dev28_occluder_own_brier_ci95"]
    occ_ci_v2r = p_v2r["dev28_occluder_own_brier_ci95"]
    ep2_checks.append(_check(
        "ep2_heldout_occluder",
        (occ_v2 - occ_sel) >= CRITERIA["ep2_min_occluder_gain_vs_v2"]
        and (occ_v2r - occ_sel) >= CRITERIA["ep2_min_occluder_gain_vs_v2"]
        and occ_ci_v2[1] < 0.0
        and occ_ci_v2r[1] < 0.0,
        {
            "sel_occ": occ_sel,
            "v2_occ": occ_v2,
            "v2r_occ": occ_v2r,
            "delta_ci95_vs_v2": occ_ci_v2,
            "delta_ci95_vs_v2r": occ_ci_v2r,
        },
        f"gain >= {CRITERIA['ep2_min_occluder_gain_vs_v2']} AND CI<0 separately vs BOTH frozen-v2 and v2-recal",
        "Must generalize to unseen localized center occluder better than both pixel gates separately",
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
    cohort_c_name: str = "C",
    cohort_d_name: str = "D",
    allow_dev_rehearsal: bool = False,
    root: Path = Path("."),
) -> dict:
    """Zero-PyTorch two-cohort verifier checking lock, inventory, raw episode IDs/counts, and both-cohort agreement."""
    if cohort_c_name == cohort_d_name:
        raise ValueError(f"Cohort names must be distinct, got {cohort_c_name!r} twice")
    if cohort_c_dir.resolve() == cohort_d_dir.resolve():
        raise ValueError("Refusing to verify identical cohort directory twice")
    manifest = verify_manifest_lock(manifest_path, expected_lock_sha256, root=root)

    val_c = validate_raw_cohort_directory(
        cohort_c_dir, cohort_name=cohort_c_name, manifest=manifest,
        expected_lock_sha256=expected_lock_sha256, allow_dev_rehearsal=allow_dev_rehearsal,
    )
    val_d = validate_raw_cohort_directory(
        cohort_d_dir, cohort_name=cohort_d_name, manifest=manifest,
        expected_lock_sha256=expected_lock_sha256, allow_dev_rehearsal=allow_dev_rehearsal,
    )
    # Verify raw world ranges of the two cohorts are strictly disjoint
    c_range = set(range(val_c["base"], val_c["base"] + max(val_c["n_worlds"], val_c["n_selective"], 2 * val_c["n_pairs"])))
    d_range = set(range(val_d["base"], val_d["base"] + max(val_d["n_worlds"], val_d["n_selective"], 2 * val_d["n_pairs"])))
    if c_range & d_range:
        raise ValueError(f"Cohorts {cohort_c_name} and {cohort_d_name} have overlapping world ID ranges!")

    sum_c = compute_round3_summary(cohort_c_dir)
    sum_d = compute_round3_summary(cohort_d_dir)
    res_c = score_single_cohort(sum_c, cohort_name=cohort_c_name, manifest=manifest)
    res_d = score_single_cohort(sum_d, cohort_name=cohort_d_name, manifest=manifest)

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
        f"cohort_{cohort_c_name}": res_c,
        f"cohort_{cohort_d_name}": res_d,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-disjoint", help="Verify Cohorts C & D are disjoint from all dev splits and A/B")

    p_man = sub.add_parser("build-manifest", help="Generate candidate manifest (requires owner approval before C/D)")
    p_man.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run-cohort", help="Execute a locked cohort strictly from an approved manifest")
    p_run.add_argument("--cohort", type=str, required=True)
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--lock-sha256", type=str, required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--allow-final-cohorts-cd", action="store_true")

    p_dev = sub.add_parser("score-dev", help="Score dev30+dev28 development summary against prospective C/D criteria")
    p_dev.add_argument("--run-dir", type=Path, default=Path("runs/round3-eval-dev30"))

    p_ver = sub.add_parser("verify-cd", help="Zero-PyTorch verifier for locked Cohort C + D results")
    p_ver.add_argument("--cohort-c", type=Path, required=True)
    p_ver.add_argument("--cohort-d", type=Path, required=True)
    p_ver.add_argument("--manifest", type=Path, required=True)
    p_ver.add_argument("--lock-sha256", type=str, required=True)
    p_ver.add_argument("--cohort-c-name", type=str, default="C")
    p_ver.add_argument("--cohort-d-name", type=str, default="D")
    p_ver.add_argument("--allow-dev-rehearsal", action="store_true")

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
    elif args.cmd == "run-cohort":
        out = run_locked_cohort(
            cohort_name=args.cohort,
            manifest_path=args.manifest,
            expected_lock_sha256=args.lock_sha256,
            out_dir=args.out,
            allow_final_cohorts_cd=args.allow_final_cohorts_cd,
            workers=args.workers,
        )
        print(f"Completed locked cohort {args.cohort} -> {out}")
    elif args.cmd == "score-dev":
        s = compute_round3_summary(args.run_dir)
        res = score_single_cohort(s, cohort_name="DEV_REHEARSAL")
        print(json.dumps(res, indent=2))
    elif args.cmd == "verify-cd":
        res = verify_cd_verdict(
            args.cohort_c,
            args.cohort_d,
            manifest_path=args.manifest,
            expected_lock_sha256=args.lock_sha256,
            cohort_c_name=args.cohort_c_name,
            cohort_d_name=args.cohort_d_name,
            allow_dev_rehearsal=args.allow_dev_rehearsal,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
