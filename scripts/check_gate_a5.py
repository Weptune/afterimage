"""PyTorch-free independent verifier for Gate A.5 evidence (`docs/evidence/afterimage-wm-gate-a5/`)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

A5_DIR = Path("docs/evidence/afterimage-wm-gate-a5")
EXPECTED_REGIMES = (
    "pusht_contact_push",
    "pusht_push_then_stop",
    "pusht_simultaneous_motion",
    "tabletop_multi_contact_cascade",
    "tabletop_move_and_stop",
    "tabletop_occlusion_disocclusion",
    "tabletop_background_shift_stress",
)


def main() -> int:
    assert "torch" not in sys.modules, "check_gate_a5.py must run strictly PyTorch-free!"
    manifest = json.loads((A5_DIR / "manifest_gate_a5.json").read_text(encoding="utf-8"))
    summary = json.loads((A5_DIR / "gate_a5_summary.json").read_text(encoding="utf-8"))
    vis = np.load(A5_DIR / "gate_a5_visual_samples.npz")

    # 1. Verify SHA-256 locks
    for f, exp in manifest["code_sha256_lf"].items():
        got = hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert got == exp, f"Code SHA mismatch for {f}"
    for f, exp in manifest["output_sha256"].items():
        got = hashlib.sha256((A5_DIR / f).read_bytes()).hexdigest()
        assert got == exp, f"Output SHA mismatch for {f}"
    print("[PASS] 1/4 All code (LF) and output SHA-256 locks match manifest_gate_a5.json")

    # 2. Verify all 7 regimes, k=196 exact dense recovery invariants, and monotonicity across k
    regs = summary["regimes"]
    assert tuple(regs.keys()) == EXPECTED_REGIMES, f"Unexpected regimes: {list(regs.keys())}"
    ks = summary["k_grid"]
    assert ks == [16, 24, 32, 48, 64, 96, 196]
    for rk in EXPECTED_REGIMES:
        r = regs[rk]
        assert 0.0 <= r["dinov2_contextual_leakage_mean"] <= 1.0
        for mk in ("strict_replace_oracle", "persistent_residual_oracle"):
            m = r["modes"][mk]
            # Exact dense recovery at k=196!
            assert m["k=196"]["mse_mean"] == 0.0, f"{rk}.{mk} k=196 mse={m['k=196']['mse_mean']}"
            assert abs(m["k=196"]["retained_energy_mean"] - 1.0) < 1e-4
            assert m["k=196"]["goal_top1_pct"] == 100.0
            # Monotonic retained energy in k for strict_replace_oracle
            if mk == "strict_replace_oracle":
                vals = [m[f"k={k}"]["retained_energy_mean"] for k in ks]
                assert all(vals[i] <= vals[i + 1] + 1e-4 for i in range(len(vals) - 1)), f"Non-monotonic strict energy on {rk}: {vals}"
        # Verify deployable router ran on held-out split
        dep = r["deployable_router_heldout6"]
        assert "strict_replace_deployable" in dep and "persistent_residual_deployable" in dep
    print(f"[PASS] 2/4 All {len(EXPECTED_REGIMES)} regimes verified (exact k=196 dense recovery, monotonicity, deployable split)")

    # 3. Verify CUDA persistent-residual parity & completeness
    ca = summary["cuda_persistent_residual_audit"]
    assert ca["parity_k196"]["strict_replace_3step_rmse"] < 1e-4
    assert ca["parity_k196"]["persistent_residual_3step_rmse"] < 1e-3
    assert len(ca["rows"]) == 20, f"Expected 20 CUDA timing rows (5 BH x 4 modes), got {len(ca['rows'])}"
    print(f"[PASS] 3/4 CUDA persistent-residual audit verified (parity={ca['parity_k196']}, 20 timing rows)")

    # 4. Verify visual sample archive integrity
    assert len(vis.files) >= 18
    for f in vis.files:
        assert np.isfinite(vis[f]).all()
    print(f"[PASS] 4/4 Visual sample archive verified ({len(vis.files)} finite arrays)")
    print("\nALL GATE A.5 INDEPENDENT CHECKS PASSED (ZERO PYTORCH).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
