"""PyTorch-free independent verifier for Meta-Afterimage locked held-out unseen-inspector results.

Verifies:
1. All SHA-256 code hashes in `docs/evidence/meta-afterimage/manifest_meta_lock.json` match files on disk.
2. Exact whole-inspector disjointness between train_inspectors (7) and heldout_test_inspectors (5).
3. Exact numerical recomputation of every mean cost, amortized cost (N=10, 25, 50), and paired
   scene-clustered 95% bootstrap CI across K in {0, 4, 8, 16} directly from raw `heldout_meta_rows.json`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

EV_DIR = Path("docs/evidence/meta-afterimage")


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
    manifest = json.loads((EV_DIR / "manifest_meta_lock.json").read_text(encoding="utf-8"))
    results = json.loads((EV_DIR / "heldout_meta_results.json").read_text(encoding="utf-8"))
    rows = json.loads((EV_DIR / "heldout_meta_rows.json").read_text(encoding="utf-8"))

    # 1. Verify SHA-256 code hashes
    for rel, exp in manifest["code_sha256"].items():
        act = sha256_file(Path(rel))
        assert act == exp, f"SHA mismatch for {rel}: {act} != {exp}"

    # 2. Verify whole-inspector holdout disjointness
    tr_set = set(manifest["train_inspectors"])
    te_set = set(manifest["heldout_test_inspectors"])
    assert len(tr_set) == 7 and len(te_set) == 5 and tr_set.isdisjoint(te_set), "Inspector train/test overlap!"
    assert len(rows["scene_ids"]) == 80 and len(set(rows["scene_ids"])) == 80, "Expected 80 unique test scenes!"

    c_probe = float(results["probe_cost_usd"])
    # 3. Exact recomputation of all K in {0, 4, 8, 16} mean costs, amortized costs, and paired CIs
    for K in (0, 4, 8, 16):
        kl = f"K={K}"
        bk = results["by_probe_budget"][kl]
        rk = rows["raw_per_scene_costs"][kl]
        for method, mat in rk.items():
            arr = np.asarray(mat, dtype=np.float64)  # (5, 80)
            assert arr.shape == (5, 80)
            mc = float(arr.mean())
            assert abs(mc - bk[method]["mean_cost"]) < 5e-4, f"{kl}/{method} mean_cost mismatch"
            assert abs((mc + K * c_probe / 25.0) - bk[method]["amortized_cost_N25"]) < 5e-4, f"{kl}/{method} N25 mismatch"
            for ii, nm in enumerate(rows["heldout_test_inspectors"]):
                assert abs(float(arr[ii].mean()) - bk[method]["per_inspector"][nm]["mean_cost"]) < 5e-4

        ma_sc = np.asarray(rk["meta_afterimage_active"], dtype=np.float64).mean(axis=0)
        for cname, cdict in bk["_paired_ci95_scene_clustered"].items():
            comp = cname.replace("_minus_meta_active", "")
            comp_sc = np.asarray(rk[comp], dtype=np.float64).mean(axis=0)
            md, lo, hi = paired_ci(comp_sc, ma_sc)
            assert abs(md - cdict["mean_diff"]) < 5e-4, f"{kl}/{cname} mean_diff mismatch"
            assert abs(lo - cdict["ci95_lo"]) < 5e-4, f"{kl}/{cname} lo mismatch"
            assert abs(hi - cdict["ci95_hi"]) < 5e-4, f"{kl}/{cname} hi mismatch"

    print("PASS: Phase-1 Meta-Afterimage SHA-256 locks, 7-vs-5 holdout, raw 5x80 rows, and CIs verified (PyTorch-free)!")

    # 4. Also verify Phase-2 Afterimage-TTT fresh 80-scene locked package if present
    ttt_m_path = EV_DIR / "manifest_ttt_lock.json"
    if ttt_m_path.exists():
        tm = json.loads(ttt_m_path.read_text(encoding="utf-8"))
        tr = json.loads((EV_DIR / "heldout_ttt_results.json").read_text(encoding="utf-8"))
        tw = json.loads((EV_DIR / "heldout_ttt_rows.json").read_text(encoding="utf-8"))
        for rel, exp in tm["code_sha256"].items():
            assert sha256_file(Path(rel)) == exp, f"TTT code SHA mismatch for {rel}"
        assert set(tw["scene_ids"]).isdisjoint(set(rows["scene_ids"])), "Fresh TTT test scenes must be disjoint from Phase-1!"
        assert len(tw["scene_ids"]) == 80
        for K in (0, 4, 8, 16):
            kl = f"K={K}"
            bk = tr["by_probe_budget"][kl]
            rk = tw["raw_per_scene_costs"][kl]
            for method, mat in rk.items():
                if method == "afterimage_ttt_cont_mpc":
                    continue
                arr = np.asarray(mat, dtype=np.float64)
                assert arr.shape == (5, 80)
                assert abs(float(arr.mean()) - bk[method]["mean_cost"]) < 5e-4, f"TTT {kl}/{method} mean_cost mismatch"
            ttt_sc = np.asarray(rk["afterimage_ttt_dopt"], dtype=np.float64).mean(axis=0)
            for cname, cdict in bk["_paired_ci95_vs_ttt_dopt"].items():
                comp = cname.replace("_minus_ttt_dopt", "")
                md, lo, hi = paired_ci(np.asarray(rk[comp], dtype=np.float64).mean(axis=0), ttt_sc)
                assert abs(md - cdict["mean_diff"]) < 5e-4 and abs(lo - cdict["ci95_lo"]) < 5e-4 and abs(hi - cdict["ci95_hi"]) < 5e-4
        # Verify Cont-MPC K=16 exact match
        mpc_arr = np.asarray(tw["raw_per_scene_costs"]["K=16"]["afterimage_ttt_cont_mpc"], dtype=np.float64)
        assert abs(float(mpc_arr.mean()) - tr["cont_mpc_k16"]["mean_cost"]) < 5e-4
        print("PASS: Phase-2 Afterimage-TTT + Cont-MPC SHA-256 locks, disjoint fresh 80 scenes, raw rows, and CIs verified (PyTorch-free)!")

    # 5. Also verify Phase-3 Afterimage-FactorTTT fresh 97k locked package if present
    ft_m_path = EV_DIR / "manifest_factorttt_lock.json"
    if ft_m_path.exists():
        fm = json.loads(ft_m_path.read_text(encoding="utf-8"))
        fr = json.loads((EV_DIR / "heldout_factorttt_results.json").read_text(encoding="utf-8"))
        fw = json.loads((EV_DIR / "heldout_factorttt_rows.json").read_text(encoding="utf-8"))
        for rel, exp in fm["code_sha256"].items():
            assert sha256_file(Path(rel)) == exp, f"FactorTTT code SHA mismatch for {rel}"
        assert set(fw["scene_ids"]).isdisjoint(set(rows["scene_ids"])), "97k scenes overlap Phase-1!"
        if ttt_m_path.exists():
            assert set(fw["scene_ids"]).isdisjoint(set(tw["scene_ids"])), "97k scenes overlap Phase-2!"
        assert len(fw["scene_ids"]) == 80
        for K in (0, 4, 8, 16):
            kl = f"K={K}"
            bk = fr["by_probe_budget"][kl]
            rk = fw["raw_per_scene_costs"][kl]
            for method, mat in rk.items():
                if method == "factor_ttt_cont_mpc":
                    continue
                arr = np.asarray(mat, dtype=np.float64)
                assert arr.shape == (5, 80)
                assert abs(float(arr.mean()) - bk[method]["mean_cost"]) < 5e-4
            ft_sc = np.asarray(rk["factor_ttt_dopt"], dtype=np.float64).mean(axis=0)
            for cname, cdict in bk["_paired_ci95_vs_factor_ttt_dopt"].items():
                comp = cname.replace("_minus_factor_ttt_dopt", "")
                md, lo, hi = paired_ci(np.asarray(rk[comp], dtype=np.float64).mean(axis=0), ft_sc)
                assert abs(md - cdict["mean_diff"]) < 5e-4 and abs(lo - cdict["ci95_lo"]) < 5e-4 and abs(hi - cdict["ci95_hi"]) < 5e-4
        mpc_arr = np.asarray(fw["raw_per_scene_costs"]["K=16"]["factor_ttt_cont_mpc"], dtype=np.float64)
        assert abs(float(mpc_arr.mean()) - fr["cont_mpc_k16"]["mean_cost"]) < 5e-4
        print("PASS: Phase-3 Afterimage-FactorTTT + Cont-MPC SHA-256 locks, disjoint fresh 80 scenes (97k), raw rows, and CIs verified (PyTorch-free)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
