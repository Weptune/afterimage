"""Drift-Refusing Track B v5 Manifest Verifier & Run-Record Provenance Helper.

Fixes all three audit.py negative cases from track-b-v4-review/REVIEW.md:
  1. Rejects altered dependencies.
  2. Rejects altered canonical_freeze_sha256 metadata digest.
  3. Rejects omitted or unexpected source entries in code_sha256 (enforces EXACT source inventory!).
  4. Saves freeze-time provenance & binds model/training/scoring code into run records.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from track_b.manifest import stable_hash
from .freeze_v5 import (
    TRACKED_V5_SOURCE_FILES,
    build_v5_manifest_object,
    current_v5_dependencies,
    validate_v5_manifest_design,
)


def verify_frozen_manifest_v5(manifest_path: Path, root: Path | None = None) -> dict[str, Any]:
    """Verify exact source inventory, SHA-256 hashes, dependency versions, canonical metadata digest, & specs."""
    repo_root = root or Path(__file__).resolve().parent.parent
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify canonical metadata digest FIRST (catches any altered field in frozen JSON!)
    if "canonical_freeze_sha256" not in frozen:
        raise RuntimeError("Frozen manifest missing canonical_freeze_sha256!")
    meta_for_digest = {k: v for k, v in frozen.items() if k != "canonical_freeze_sha256"}
    recomputed_meta_digest = stable_hash(meta_for_digest)
    if recomputed_meta_digest != frozen["canonical_freeze_sha256"]:
        raise RuntimeError(
            f"Frozen canonical_freeze_sha256 mismatch: expected {frozen['canonical_freeze_sha256'][:12]}, "
            f"computed {recomputed_meta_digest[:12]}"
        )

    # 2. Enforce EXACT intended source inventory (reject omitted or extra files!)
    frozen_code = frozen.get("code_sha256", {})
    expected_inventory = set(TRACKED_V5_SOURCE_FILES)
    actual_inventory = set(frozen_code.keys())
    if actual_inventory != expected_inventory:
        missing = sorted(expected_inventory - actual_inventory)
        extra = sorted(actual_inventory - expected_inventory)
        raise RuntimeError(f"Frozen source inventory mismatch! missing={missing}, extra={extra}")

    # 3. Verify every tracked file's exact SHA-256 on disk
    drifted_files: list[str] = []
    for rel in TRACKED_V5_SOURCE_FILES:
        fp = repo_root / rel
        if not fp.is_file():
            drifted_files.append(f"{rel} (MISSING)")
            continue
        actual_h = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_h != frozen_code[rel]:
            drifted_files.append(f"{rel} ({actual_h[:10]} != {frozen_code[rel][:10]})")
    if drifted_files:
        raise RuntimeError(f"Frozen manifest source drift detected: {drifted_files}")

    # 4. Verify exact dependency versions
    cur_deps = current_v5_dependencies()
    if frozen.get("dependencies") != cur_deps:
        raise RuntimeError(f"Frozen dependency drift: frozen={frozen.get('dependencies')} != current={cur_deps}")

    # 5. Rebuild full specs and confirm exact specs_sha256 + design validation
    rebuilt = build_v5_manifest_object(repo_root)
    if rebuilt["specs_sha256"] != frozen["specs_sha256"]:
        raise RuntimeError(
            f"Frozen spec digest drift: rebuilt {rebuilt['specs_sha256'][:12]} != frozen {frozen['specs_sha256'][:12]}"
        )
    validate_v5_manifest_design(rebuilt)
    # Preserve freeze-time provenance even if repo gains later commits!
    rebuilt["freeze_provenance"] = {
        "git_head_at_freeze": frozen["git_head_at_freeze"],
        "source_dirty_at_freeze": frozen["source_dirty_at_freeze"],
        "canonical_freeze_sha256": frozen["canonical_freeze_sha256"],
    }
    return rebuilt


def build_versioned_run_record(
    *,
    manifest_path: Path,
    extra_code_files: list[str],
    run_kind: str,
    root: Path | None = None,
) -> dict[str, Any]:
    """Bind freeze provenance plus model/training/scoring file hashes into a versioned run record."""
    repo_root = root or Path(__file__).resolve().parent.parent
    frozen = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    extra_hashes = {}
    for rel in sorted(set(extra_code_files)):
        fp = repo_root / rel
        if fp.is_file():
            extra_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return {
        "run_kind": run_kind,
        "manifest_path": str(manifest_path),
        "freeze_canonical_sha256": frozen.get("canonical_freeze_sha256"),
        "freeze_git_head": frozen.get("git_head_at_freeze"),
        "extra_bound_code_sha256": extra_hashes,
        "dependencies": current_v5_dependencies(),
    }
