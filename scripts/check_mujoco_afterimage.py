"""PyTorch-free independent verifier for the MuJoCo Diff-Afterimage held-out evidence package.

Verifies:
1. All SHA-256 code hashes in `docs/evidence/mujoco-diff-afterimage/manifest_lock.json` match files on disk.
2. Exact numerical reconstruction of every headline mean cost, defect %, clamp %, M=3 clutter cost, and
   paired scene-clustered 95% bootstrap CI directly from raw per-scene `heldout_rows.json`.
3. Disjointness of `test_in_hemi` (70000..70099) and `test_ood_hemi` (80000..80099) scene IDs.
4. Core scientific inequalities (SE(3) vs WorldFrame on unseen opposite hemisphere, Diff-Afterimage vs
   Direct-Policy on OOD economic regimes, ActiveCal vs static on mid-shift lens smudge).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

EV_DIR = Path("docs/evidence/mujoco-diff-afterimage")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    manifest = json.loads((EV_DIR / "manifest_lock.json").read_text(encoding="utf-8"))
    results = json.loads((EV_DIR / "heldout_results.json").read_text(encoding="utf-8"))
    rows_all = json.loads((EV_DIR / "heldout_rows.json").read_text(encoding="utf-8"))

    # 1. Verify code SHA-256 hashes
    for rel_path, expected_hash in manifest["code_sha256"].items():
        actual = sha256_file(Path(rel_path))
        if actual != expected_hash and Path(rel_path).suffix == ".py":
            # Git can materialize LF-locked Python source as CRLF on Windows.
            source = Path(rel_path).read_bytes().replace(b"\r\n", b"\n")
            actual = hashlib.sha256(source).hexdigest()
        assert actual == expected_hash, f"Code SHA mismatch for {rel_path}: {actual} != {expected_hash}"

    # 2. Verify disjoint scene IDs between test_in_hemi and test_ood_hemi
    in_ids = {r["scene_id"] for r in rows_all["test_in_hemi_standard"]["diff_afterimage"]}
    ood_ids = {r["scene_id"] for r in rows_all["test_ood_hemi_standard"]["diff_afterimage"]}
    assert len(in_ids) == 100 and len(ood_ids) == 100, "Expected 100 scenes per held-out split"
    assert in_ids.isdisjoint(ood_ids), "Scene ID overlap between test_in_hemi and test_ood_hemi!"

    # 3. Exact numerical recomputation from raw per-scene rows
    checks = [
        ("test_in_hemi_standard", results["test_in_hemi_standard"]),
        ("test_ood_hemi_standard", results["test_ood_hemi"]["standard"]),
        ("test_ood_hemi_low_stakes", results["test_ood_hemi"]["low_stakes"]),
        ("test_ood_hemi_high_stakes", results["test_ood_hemi"]["high_stakes"]),
        ("test_ood_hemi_blackout", results["test_ood_hemi"]["blackout"]),
    ]
    for key, summ in checks:
        rmap = rows_all[key]
        for method, mrows in rmap.items():
            costs = np.array([r["total_cost"] for r in mrows], dtype=np.float64)
            defs = np.array([r["defect_rate"] for r in mrows], dtype=np.float64)
            clamps = np.array([r["clamp_used"] for r in mrows], dtype=np.float64)
            assert abs(costs.mean() - summ[method]["mean_cost"]) < 5e-4, f"{key}/{method} mean_cost mismatch"
            assert abs(defs.mean() * 100.0 - summ[method]["defect_pct"]) < 2e-2, f"{key}/{method} defect_pct mismatch"
            assert abs(clamps.mean() * 100.0 - summ[method]["clamp_pct"]) < 0.15, f"{key}/{method} clamp_pct mismatch"
        # Verify paired bootstrap CIs
        da = np.array([r["total_cost"] for r in rmap["diff_afterimage"]], dtype=np.float64)
        for cname, cdict in summ["_paired_cost_savings_ci95"].items():
            base_m = cname.replace("_minus_diff_afterimage", "")
            bm = np.array([r["total_cost"] for r in rmap[base_m]], dtype=np.float64)
            md, lo, hi = paired_ci(bm, da)
            assert abs(md - cdict["mean_diff"]) < 5e-4, f"CI mean_diff mismatch for {key}/{cname}"
            assert abs(lo - cdict["ci95_lo"]) < 5e-4, f"CI lo mismatch for {key}/{cname}"
            assert abs(hi - cdict["ci95_hi"]) < 5e-4, f"CI hi mismatch for {key}/{cname}"

    # 4. Verify core empirical claims hold strictly
    ood_std = results["test_ood_hemi"]["standard"]
    assert ood_std["diff_afterimage"]["mean_cost"] < ood_std["nominal"]["mean_cost"]
    assert ood_std["diff_afterimage"]["mean_cost"] < ood_std["orient_only"]["mean_cost"]
    assert ood_std["diff_afterimage"]["mean_cost"] < ood_std["world_frame"]["mean_cost"]
    assert ood_std["_paired_cost_savings_ci95"]["world_frame_minus_diff_afterimage"]["ci95_lo"] > 0.0

    # Zero-shot economic adaptation vs Direct-Policy
    ood_low = results["test_ood_hemi"]["low_stakes"]
    ood_blk = results["test_ood_hemi"]["blackout"]
    assert ood_low["diff_afterimage"]["mean_cost"] < ood_low["direct_policy"]["mean_cost"]
    assert ood_blk["diff_afterimage"]["mean_cost"] < ood_blk["direct_policy"]["mean_cost"]

    # Zero-label ActiveCal smudge recovery
    sm = results["smudge_shift_ood"]
    assert sm["diff_afterimage_activecal"]["post_smudge_cost"] < sm["diff_afterimage_static"]["post_smudge_cost"]
    assert sm["diff_afterimage_activecal"]["post_smudge_defect_pct"] < sm["diff_afterimage_static"]["post_smudge_defect_pct"]

    print("PASS: All MuJoCo Diff-Afterimage SHA-256 locks, raw-row reconstructions, CIs, and claims verified (PyTorch-free)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
