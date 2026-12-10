"""Unit tests for the prospective Round 3 Cohort C/D lock verifier and decision criteria."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.confirmatory_r3_cd import (
    R3_REGISTERED_MODELS,
    canonical_sha256,
    score_single_cohort,
    verify_cd_verdict,
    verify_manifest_lock,
)
from scripts.reproduce_round3_table import SEEDS
from tests.test_round3_reproducer import _make_synthetic_seed_payload


def _write_synthetic_cohort(
    cohort_dir: Path,
    *,
    cohort_name: str,
    lock_sha: str,
    is_dev: bool = False,
    break_ep1: bool = False,
    break_ep2_nav_one_seed: bool = False,
    break_ep2_occluder: bool = False,
) -> dict[str, dict[str, str]]:
    cohort_dir.mkdir(parents=True, exist_ok=True)
    ckpts: dict[str, dict[str, str]] = {}
    for m in R3_REGISTERED_MODELS:
        ckpts[m] = {}
        for s in SEEDS:
            is_sel = (m == "r3-selective")
            p = _make_synthetic_seed_payload(s, joint_boost=(is_sel and not break_ep1))
            p["model_id"] = m
            # Make vis_right_hid_wrong genuinely retain wrong hidden prior (hid_correct=0) for r3-selective
            for r in p["selective_dev30"]["vis_right_hid_wrong__partial"]:
                r["hid_correct"] = 0 if is_sel else 1
                r["joint_belief"] = 0
                r["route_complete"] = 0
            # Adjust degradations so r3-selective beats frozen-v2 on noise_0.15 and occluder
            for dk, rows in p["generalization_dev28"]["deg_rows"].items():
                for r in rows:
                    if dk == "noise_0.15":
                        r["don_b"] = 0.12 if is_sel else (0.56 if m == "frozen-v2" else 0.13)
                    elif dk == "occluder_center":
                        if is_sel and not break_ep2_occluder:
                            r["own_b"] = 0.25
                        else:
                            r["own_b"] = 0.62
                    elif dk in ("fog_0.00", "static_0.30"):
                        r["own_acc"] = 1
            for r in p["generalization_dev28"]["nav_rows"]:
                r["own_net"] = 1
                r["donor_net"] = 1
            if break_ep2_nav_one_seed and is_sel and s == 1731:
                for r in p["generalization_dev28"]["nav_rows"]:
                    r["own_net"] = 0
                    r["donor_net"] = 0
            (cohort_dir / f"{m}_s{s}.json").write_text(json.dumps(p), encoding="utf-8")
            ckpts[m][str(s)] = {"path": f"dummy/{m}_s{s}.pt", "sha256": p["checkpoint_sha256"], "attr_overrides": None}

    (cohort_dir / "cohort_meta.json").write_text(
        json.dumps({"cohort": cohort_name, "lock_sha256": lock_sha, "is_dev_dry_run": is_dev}),
        encoding="utf-8",
    )
    return ckpts


class TestConfirmatoryR3CD(unittest.TestCase):
    def _build_dummy_manifest(self, tdir: Path, ckpts: dict) -> tuple[Path, str]:
        m = {
            "schema": "afterimage-r3-cd-v1",
            "status": "TEST",
            "seeds": list(SEEDS),
            "models": list(R3_REGISTERED_MODELS),
            "cohorts": {"C": {"base": 4_000_000, "n_worlds": 400}, "D": {"base": 5_000_000, "n_worlds": 400}},
            "file_sha256": {},
            "checkpoint_sha256": ckpts,
        }
        lock_sha = canonical_sha256(m)
        mp = tdir / "manifest.json"
        mp.write_text(json.dumps(m), encoding="utf-8")
        return mp, lock_sha

    def test_confirmed_and_failure_modes_and_zero_pytorch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Build passing C & D
            c_dir = tdir / "C"
            d_dir = tdir / "D"
            ckpts = _write_synthetic_cohort(c_dir, cohort_name="C", lock_sha="PENDING")
            mp, lock_sha = self._build_dummy_manifest(tdir, ckpts)
            _write_synthetic_cohort(c_dir, cohort_name="C", lock_sha=lock_sha)
            _write_synthetic_cohort(d_dir, cohort_name="D", lock_sha=lock_sha)

            res = verify_cd_verdict(c_dir, d_dir, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)
            self.assertEqual(res["verdict"], "CONFIRMED")
            self.assertTrue(res["ep1_both_cohorts"])
            self.assertTrue(res["ep2_both_cohorts"])

            # Verify zero-PyTorch subprocess execution
            code = (
                "import sys; sys.modules['torch'] = None; from pathlib import Path; "
                "from scripts.confirmatory_r3_cd import verify_cd_verdict; "
                f"r = verify_cd_verdict(Path({str(c_dir)!r}), Path({str(d_dir)!r}), "
                f"manifest_path=Path({str(mp)!r}), expected_lock_sha256={lock_sha!r}, root=Path({str(tdir)!r})); "
                "assert r['verdict'] == 'CONFIRMED'"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # Duplicate cohort C twice MUST fail
            with self.assertRaises(ValueError):
                verify_cd_verdict(c_dir, c_dir, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)

            # Dev dry-run directory MUST fail
            dev_dir = tdir / "DEV"
            _write_synthetic_cohort(dev_dir, cohort_name="D", lock_sha=lock_sha, is_dev=True)
            with self.assertRaises(ValueError):
                verify_cd_verdict(c_dir, dev_dir, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)

            # Wrong lock digest MUST fail
            with self.assertRaises(ValueError):
                verify_cd_verdict(c_dir, d_dir, manifest_path=mp, expected_lock_sha256="0" * 64, root=tdir)

            # Missing one seed checkpoint hash in manifest MUST fail
            m_bad = json.loads(mp.read_text(encoding="utf-8"))
            del m_bad["checkpoint_sha256"]["r3-selective"]["1731"]
            mp_bad = tdir / "manifest_bad.json"
            mp_bad.write_text(json.dumps(m_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_manifest_lock(mp_bad, canonical_sha256(m_bad), root=tdir)

            # Failing EP2 nav in ONE seed (even if 4/5 pass!) MUST fail EP2 -> PARTIAL_OR_MIXED
            d_fail_nav = tdir / "D_fail_nav"
            _write_synthetic_cohort(d_fail_nav, cohort_name="D", lock_sha=lock_sha, break_ep2_nav_one_seed=True)
            res_nav = verify_cd_verdict(c_dir, d_fail_nav, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)
            self.assertEqual(res_nav["verdict"], "PARTIAL_OR_MIXED")
            self.assertTrue(res_nav["ep1_both_cohorts"])
            self.assertFalse(res_nav["ep2_both_cohorts"])

            # Failing EP1 in Cohort D MUST fail EP1 -> PARTIAL_OR_MIXED
            d_fail_ep1 = tdir / "D_fail_ep1"
            _write_synthetic_cohort(d_fail_ep1, cohort_name="D", lock_sha=lock_sha, break_ep1=True)
            res_ep1 = verify_cd_verdict(c_dir, d_fail_ep1, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)
            self.assertEqual(res_ep1["verdict"], "PARTIAL_OR_MIXED")
            self.assertFalse(res_ep1["ep1_both_cohorts"])
            self.assertTrue(res_ep1["ep2_both_cohorts"])

            # Failing held-out occluder in BOTH C and D + failing EP1 in both -> NEGATIVE_OR_UNREPLICATED
            c_neg = tdir / "C_neg"
            d_neg = tdir / "D_neg"
            _write_synthetic_cohort(c_neg, cohort_name="C", lock_sha=lock_sha, break_ep1=True, break_ep2_occluder=True)
            _write_synthetic_cohort(d_neg, cohort_name="D", lock_sha=lock_sha, break_ep1=True, break_ep2_occluder=True)
            res_neg = verify_cd_verdict(c_neg, d_neg, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)
            self.assertEqual(res_neg["verdict"], "NEGATIVE_OR_UNREPLICATED")


if __name__ == "__main__":
    unittest.main()
