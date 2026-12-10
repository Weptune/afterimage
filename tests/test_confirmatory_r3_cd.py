"""Comprehensive unit tests for Round 3 Cohort C/D locked runner, raw-ID verifier, and isolated single-rule failures."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.confirmatory_r3_cd import (
    R3_REGISTERED_MODELS,
    canonical_sha256,
    run_locked_cohort,
    score_single_cohort,
    verify_cd_verdict,
    verify_manifest_lock,
)
from scripts.reproduce_round3_table import SEEDS, compute_round3_summary
from tests.test_round3_reproducer import _make_synthetic_seed_payload


def _write_synthetic_cohort(
    cohort_dir: Path,
    *,
    cohort_name: str,
    base: int,
    lock_sha: str,
    n_sel: int = 16,
    n_worlds: int = 10,
    n_pairs: int = 10,
    n_audit: int = 10,
    is_dev: bool = False,
    mutate_fn=None,
) -> dict[str, dict[str, dict]]:
    """Build a valid synthetic cohort matching manifest range [base..], optionally mutating ONE rule via mutate_fn."""
    cohort_dir.mkdir(parents=True, exist_ok=True)
    ckpts: dict[str, dict[str, dict]] = {}
    for m in R3_REGISTERED_MODELS:
        ckpts[m] = {}
        for s in SEEDS:
            is_sel = (m == "r3-selective")
            p = _make_synthetic_seed_payload(s, joint_boost=is_sel)
            p["model_id"] = m
            # Assign exact cohort world IDs matching [base..]
            for ck, rows in p["selective_dev30"].items():
                for idx, r in enumerate(rows):
                    r["seed"] = base + idx
                    r["p_hid_pre"] = 0.9 if r["f_hid"] == 1 else 0.1
                if ck == "vis_right_hid_wrong__partial":
                    for r in rows:
                        r["hid_correct"] = 0 if is_sel else 1
                        r["joint_belief"] = 0
                        r["route_complete"] = 0
            for idx, r in enumerate(p["selective_dev30_natural"]):
                r["seed"] = base + idx
            for wi, r in enumerate(p["generalization_dev28"]["rec_rows"]):
                r["world_idx"] = wi
                r["world_seed"] = base + wi
            for pi, r in enumerate(p["generalization_dev28"]["nav_rows"]):
                r["pair_idx"] = pi
                r["target_seed"] = base + 2 * pi
                r["donor_seed"] = base + 2 * pi + 1
                r["own_net"] = 1
                r["donor_net"] = 1
            for dk, rows in p["generalization_dev28"]["deg_rows"].items():
                for pi, r in enumerate(rows):
                    r["pair_idx"] = pi
                    r["target_seed"] = base + 2 * pi
                    r["donor_seed"] = base + 2 * pi + 1
                    if dk == "noise_0.15":
                        r["don_b"] = 0.12 if is_sel else (0.56 if m == "frozen-v2" else 0.13)
                    elif dk == "occluder_center":
                        r["own_b"] = 0.25 if is_sel else 0.62
                    elif dk in ("fog_0.00", "static_0.30"):
                        r["own_acc"] = 1

            if mutate_fn is not None:
                mutate_fn(m, s, p)

            (cohort_dir / f"{m}_s{s}.json").write_text(json.dumps(p), encoding="utf-8")
            ckpts[m][str(s)] = {
                "path": f"dummy/{m}_s{s}.pt",
                "sha256": p["checkpoint_sha256"],
                "attr_overrides": None,
            }

    (cohort_dir / "cohort_meta.json").write_text(
        json.dumps({
            "cohort": cohort_name,
            "lock_sha256": lock_sha,
            "base": base,
            "n_worlds": n_worlds,
            "n_selective": n_sel,
            "n_pairs": n_pairs,
            "n_audit": n_audit,
            "models": list(R3_REGISTERED_MODELS),
            "seeds": list(SEEDS),
            "is_dev_dry_run": is_dev,
        }),
        encoding="utf-8",
    )
    return ckpts


class TestConfirmatoryR3CD(unittest.TestCase):
    def _build_manifest(self, tdir: Path, ckpts: dict, *, base_c=4_000_000, base_d=5_000_000, files_map=None) -> tuple[Path, str]:
        m = {
            "schema": "afterimage-r3-cd-v1",
            "status": "TEST",
            "seeds": list(SEEDS),
            "models": list(R3_REGISTERED_MODELS),
            "cohorts": {
                "C": {"base": base_c, "n_worlds": 10, "n_selective": 16, "n_pairs": 10, "n_audit": 10, "is_dev_dry_run": False},
                "D": {"base": base_d, "n_worlds": 10, "n_selective": 16, "n_pairs": 10, "n_audit": 10, "is_dev_dry_run": False},
            },
            "file_sha256": files_map or {},
            "checkpoint_sha256": ckpts,
        }
        lock_sha = canonical_sha256(m)
        mp = tdir / "manifest.json"
        mp.write_text(json.dumps(m), encoding="utf-8")
        return mp, lock_sha

    def _only_failing(self, res: dict) -> list[str]:
        return [c["criterion"] for c in res["ep1_checks"] + res["ep2_checks"] if not c["passed"]]

    def test_confirmed_zero_pytorch_and_relabeling_dev_rows_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            c_dir = tdir / "C"
            d_dir = tdir / "D"
            ckpts = _write_synthetic_cohort(c_dir, cohort_name="C", base=4_000_000, lock_sha="PENDING")
            mp, lock_sha = self._build_manifest(tdir, ckpts)
            _write_synthetic_cohort(c_dir, cohort_name="C", base=4_000_000, lock_sha=lock_sha)
            _write_synthetic_cohort(d_dir, cohort_name="D", base=5_000_000, lock_sha=lock_sha)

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

            # CRITICAL TEST: Relabeling the exact same development rows (base=1998000) as C and D
            # (even with forged cohort_meta claiming cohort="C"/"D", base=4000000/5000000, is_dev_dry_run=False)
            # MUST BE REJECTED because raw episode IDs do not match C/D!
            relab_c = tdir / "relabel_C"
            relab_d = tdir / "relabel_D"
            _write_synthetic_cohort(relab_c, cohort_name="C", base=1_998_000, lock_sha=lock_sha, is_dev=False)
            _write_synthetic_cohort(relab_d, cohort_name="D", base=1_998_000, lock_sha=lock_sha, is_dev=False)
            # Forge cohort_meta base to claim C/D ranges while leaving raw dev rows untouched
            for rdir, cname, fake_base in ((relab_c, "C", 4_000_000), (relab_d, "D", 5_000_000)):
                meta = json.loads((rdir / "cohort_meta.json").read_text(encoding="utf-8"))
                meta["cohort"] = cname
                meta["base"] = fake_base
                meta["is_dev_dry_run"] = False
                (rdir / "cohort_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                verify_cd_verdict(relab_c, relab_d, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)
            self.assertIn("raw world IDs do not match", str(ctx.exception))

            # Duplicate cohort C supplied twice MUST fail
            with self.assertRaises(ValueError):
                verify_cd_verdict(c_dir, c_dir, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)

            # Missing one raw model/seed file MUST fail
            d_miss = tdir / "D_missing"
            _write_synthetic_cohort(d_miss, cohort_name="D", base=5_000_000, lock_sha=lock_sha)
            (d_miss / "r3-sel-no-motor_s1732.json").unlink()
            with self.assertRaises(ValueError):
                verify_cd_verdict(c_dir, d_miss, manifest_path=mp, expected_lock_sha256=lock_sha, root=tdir)

            # Wrong lock digest MUST fail
            with self.assertRaises(ValueError):
                verify_cd_verdict(c_dir, d_dir, manifest_path=mp, expected_lock_sha256="0" * 64, root=tdir)

    def test_isolated_single_rule_failures(self) -> None:
        """Each subtest breaks EXACTLY ONE written rule while every other criterion passes."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            def run_case(tag: str, mutate_fn) -> dict:
                cdir = tdir / tag
                _write_synthetic_cohort(cdir, cohort_name="C", base=4_000_000, lock_sha="x", mutate_fn=mutate_fn)
                return score_single_cohort(compute_round3_summary(cdir), cohort_name=tag)

            # 1. Route completion fails per-seed pos_seeds/pos_ci vs frozen-v2 ONLY (joint belief still passes 100% vs 50%!)
            def fail_route_vs_v2(m, s, p):
                rows = p["selective_dev30"]["vis_wrong_hid_right__partial"]
                if m == "frozen-v2" and s in (1729, 1730, 1731):
                    # Raise frozen-v2 route_complete to 100% on 3 seeds (joint stays 50%!) -> route delta <= 0 on 3/5 seeds
                    for r in rows:
                        r["route_complete"] = 1
            res1 = run_case("fail_route_vs_v2", fail_route_vs_v2)
            self.assertEqual(self._only_failing(res1), ["ep1_vs_frozen_v2"])

            # 2. Route completion fails per-seed pos_seeds/pos_ci vs r3-enc-conf ONLY (joint belief still passes!)
            def fail_route_vs_ec(m, s, p):
                rows = p["selective_dev30"]["vis_wrong_hid_right__partial"]
                if m == "r3-enc-conf" and s in (1729, 1730, 1731):
                    for r in rows:
                        r["route_complete"] = 1
            res2 = run_case("fail_route_vs_ec", fail_route_vs_ec)
            self.assertEqual(self._only_failing(res2), ["ep1_vs_enc_conf"])

            # 3. Joint belief pos_ci drops to 2/5 vs frozen-v2 while mean gain >= 10pp and route stays 5/5!
            def fail_joint_pos_ci_v2(m, s, p):
                rows = p["selective_dev30"]["vis_wrong_hid_right__partial"]
                if m == "frozen-v2" and s in (1729, 1730, 1731):
                    # Make frozen-v2 match r3-selective on joint_belief on 3 seeds -> 2/5 posCI while 5-seed mean = +20pp!
                    for r in rows:
                        r["joint_belief"] = 1
            res3 = run_case("fail_joint_pos_ci_v2", fail_joint_pos_ci_v2)
            self.assertEqual(self._only_failing(res3), ["ep1_vs_frozen_v2"])

            # 4. Held-out occluder 95% CI upper bound fails vs v2-recal ONLY (passes vs frozen-v2!)
            def fail_occ_ci_v2r_only(m, s, p):
                if m == "v2-recal":
                    # Mean = 0.36 (so v2r - sel = +0.11 >= 0.10 passes!), but high variance across worlds pushes CI upper >= 0!
                    vals = [0.05, 0.05, 0.05, 0.05, 0.05, 0.67, 0.67, 0.67, 0.67, 0.67]
                    for r, v in zip(p["generalization_dev28"]["deg_rows"]["occluder_center"], vals):
                        r["own_b"] = v
            res4 = run_case("fail_occ_ci_v2r_only", fail_occ_ci_v2r_only)
            self.assertEqual(self._only_failing(res4), ["ep2_heldout_occluder"])

            # 5. Held-out occluder 95% CI upper bound fails vs frozen-v2 ONLY (passes vs v2-recal!)
            def fail_occ_ci_v2_only(m, s, p):
                if m == "frozen-v2":
                    vals = [0.05, 0.05, 0.05, 0.05, 0.05, 0.67, 0.67, 0.67, 0.67, 0.67]
                    for r, v in zip(p["generalization_dev28"]["deg_rows"]["occluder_center"], vals):
                        r["own_b"] = v
            res5 = run_case("fail_occ_ci_v2_only", fail_occ_ci_v2_only)
            self.assertEqual(self._only_failing(res5), ["ep2_heldout_occluder"])

            # 6. Counterfactual memory reliance fails (>25% hid_correct on vis_right_hid_wrong) ONLY
            def fail_cf_mem_only(m, s, p):
                if m == "r3-selective":
                    for r in p["selective_dev30"]["vis_right_hid_wrong__partial"]:
                        r["hid_correct"] = 1
            res6 = run_case("fail_cf_mem_only", fail_cf_mem_only)
            self.assertEqual(self._only_failing(res6), ["ep1_final_hid_err_and_memory_reliance"])

            # 7. Single-seed own nav floor fails (<75% on 1 seed while 4/5 seeds and mean >= 80%) ONLY
            def fail_nav_one_seed_only(m, s, p):
                if m == "r3-selective" and s == 1733:
                    for i, r in enumerate(p["generalization_dev28"]["nav_rows"]):
                        r["own_net"] = 0 if i < 3 else 1  # 70% < 75% on s1733; donor also 70% so |delta|=0
                        r["donor_net"] = 0 if i < 3 else 1
            res7 = run_case("fail_nav_one_seed_only", fail_nav_one_seed_only)
            self.assertEqual(self._only_failing(res7), ["ep2_nav_safety_guard"])

            # 8. Static retention fails (<85%) while fog passes ONLY
            def fail_static_only(m, s, p):
                if m == "r3-selective":
                    for i, r in enumerate(p["generalization_dev28"]["deg_rows"]["static_0.30"]):
                        r["own_acc"] = 0 if i < 2 else 1  # 80% < 85%
            res8 = run_case("fail_static_only", fail_static_only)
            self.assertEqual(self._only_failing(res8), ["ep2_fog_static_retention"])

    def test_locked_runner_safety_guards_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            code_f = tdir / "tracked_code.py"
            code_f.write_text("x = 1\n", encoding="utf-8")
            ckpt_dir = tdir / "dummy"
            ckpt_dir.mkdir()
            ckpts: dict[str, dict[str, dict]] = {}
            for m in R3_REGISTERED_MODELS:
                ckpts[m] = {}
                for s in SEEDS:
                    cp = ckpt_dir / f"{m}_s{s}.pt"
                    cp.write_bytes(f"{m}:{s}".encode("utf-8"))
                    ckpts[m][str(s)] = {
                        "path": f"dummy/{m}_s{s}.pt",
                        "sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                        "attr_overrides": None,
                    }
            files_map = {"tracked_code.py": hashlib.sha256(code_f.read_bytes()).hexdigest()}
            mp, lock_sha = self._build_manifest(tdir, ckpts, files_map=files_map)

            # 1. Refuses Cohort C without --allow-final-cohorts-cd
            with self.assertRaises(PermissionError):
                run_locked_cohort(
                    cohort_name="C", manifest_path=mp, expected_lock_sha256=lock_sha,
                    out_dir=tdir / "out_c", allow_final_cohorts_cd=False, root=tdir,
                )

            # 2. Refuses non-empty output directory even with --allow-final-cohorts-cd
            nonempty = tdir / "nonempty"
            nonempty.mkdir()
            (nonempty / "stale.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_locked_cohort(
                    cohort_name="C", manifest_path=mp, expected_lock_sha256=lock_sha,
                    out_dir=nonempty, allow_final_cohorts_cd=True, root=tdir,
                )

            # 3. Refuses altered live checkpoint bytes BEFORE inference
            bad_cp = ckpt_dir / "r3-selective_s1729.pt"
            orig_bytes = bad_cp.read_bytes()
            bad_cp.write_bytes(b"TAMPERED")
            with self.assertRaises(ValueError):
                verify_manifest_lock(mp, lock_sha, root=tdir, verify_live_checkpoints=True)
            bad_cp.write_bytes(orig_bytes)

            # 4. Refuses altered live code file BEFORE inference
            code_f.write_text("x = 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_manifest_lock(mp, lock_sha, root=tdir, verify_live_checkpoints=True)


if __name__ == "__main__":
    unittest.main()
