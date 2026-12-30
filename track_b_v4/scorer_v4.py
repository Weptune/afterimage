"""Drift-refusing Track B v4 Scorer Verification Helper.

Separates freeze from scoring: before scoring ANY candidate predictor against a frozen v4 manifest,
verify_frozen_manifest() checks EVERY tracked source file SHA-256, dependency versions, and canonical
spec digest — raising RuntimeError immediately on any drift!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .freeze_v4 import build_v4_manifest_object


def verify_frozen_manifest(manifest_path: Path, root: Path | None = None) -> dict[str, Any]:
    """Verify disk sources and regenerated specs match the frozen manifest exactly; refuse on drift."""
    repo_root = root or Path(__file__).resolve().parent.parent
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))

    drifted_files: list[str] = []
    for rel, expected_h in frozen["code_sha256"].items():
        fp = repo_root / rel
        if not fp.is_file():
            drifted_files.append(f"{rel} (MISSING)")
            continue
        actual_h = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_h != expected_h:
            drifted_files.append(f"{rel} ({actual_h[:10]} != {expected_h[:10]})")

    if drifted_files:
        raise RuntimeError(f"Frozen manifest drift detected in source files: {drifted_files}")

    rebuilt = build_v4_manifest_object(repo_root)
    if rebuilt["specs_sha256"] != frozen["specs_sha256"]:
        raise RuntimeError(
            f"Frozen spec digest drift: rebuilt {rebuilt['specs_sha256'][:12]} != frozen {frozen['specs_sha256'][:12]}"
        )
    return rebuilt
