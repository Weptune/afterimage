"""Comprehensive tests for confirmatory scoring, ID pairing, and strict lock enforcement."""

from __future__ import annotations

import copy
import json
import random
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from scripts.confirmatory_runner import (
    ALL_SEEDS,
    MANIFEST_HASHED_FILES,
    PRIMARY_SPECS,
    SECONDARY_FAMILIES,
    SECONDARY_N_PAIRS,
    SECONDARY_OFFSETS,
    SECONDARY_SNR_LIST,
    SECONDARY_TWO_CYCLE_BLIND1,
    SECONDARY_TWO_CYCLE_DARK,
    assert_fresh_final_out_dir,
    execute_confirmatory_run,
    verify_manifest_lock,
)
from scripts.confirmatory_secondary_audit import execute_secondary_audit
from scripts.reproduce_confirmatory_table import (
    EXPECTED_FINAL_MODELS,
    canonical_sha256,
    compute_cohort_table,
    evaluate_two_cohort_agreement,
)


def _sha256_bytes(b: bytes) -> str:
    return sha256(b).hexdigest()


def _make_synthetic_run(
    root: Path,
    *,
    cohort: str = "A",
    single_base: int = 2_000_000,
    n_single: int = 100,
    pair_base: int = 2_000_000,
    n_pairs: int = 100,
    seeds: list[int] | None = None,
    models: list[str] | None = None,
    lock_sha256: str | None = "a" * 64,
    ctrl_always_turn: float = 0.43,
    ctrl_always_forward: float = 0.56,
    rec_rates: dict[str, list[float]] | None = None,
    nav_own_rates: dict[str, list[float]] | None = None,
    nav_drop_opp: dict[str, list[float]] | None = None,
    nav_drop_non_opp: dict[str, list[float]] | None = None,
    l0gate_opp_shift: int = 0,
    shuffle_seed: int | None = None,
) -> Path:
    """Create a complete synthetic confirmatory run directory with valid SHA-256 hashes.

    Default parameters cleanly pass every single preregistered criterion across all 5 seeds,
    allowing tests to perturb exactly one parameter and verify isolated criterion failure.
    """
    seeds = list(ALL_SEEDS) if seeds is None else list(seeds)
    models = list(EXPECTED_FINAL_MODELS) if models is None else list(models)
    n_s = len(seeds)

    rec_rates = rec_rates or {
        "transformer-l0gate": [0.03] * n_s,
        "transformer-tagged-redark": [0.22] * n_s,
        "transformer-blind": [0.25] * n_s,
        "transformer-blind-l0_flush": [0.04] * n_s,
        "blind-gru": [0.10] * n_s,
    }
    nav_own_rates = nav_own_rates or {m: [0.92] * n_s for m in models}
    nav_drop_opp = nav_drop_opp or {
        "transformer-l0gate": [0.00] * n_s,
        "transformer-tagged-redark": [0.40] * n_s,
        "transformer-blind": [0.44] * n_s,
        "transformer-blind-l0_flush": [0.00] * n_s,
        "blind-gru": [0.02] * n_s,
    }
    nav_drop_non_opp = nav_drop_non_opp or {m: [0.00] * n_s for m in models}

    root.mkdir(parents=True, exist_ok=True)
    (root / "executed_nav").mkdir(exist_ok=True)
    (root / "natural_recurrence").mkdir(exist_ok=True)

    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    row_hashes = {}
    ckpt_hashes = {}

    for m in models:
        fam = m.split("-l0_flush")[0].split("-kv_flush")[0]
        ckpt_hashes[m] = {str(s): f"{fam}-{s}" for s in seeds}
        for si, s in enumerate(seeds):
            # --- Natural recurrence rows ---
            r_rate = rec_rates.get(m, [0.05] * n_s)[si]
            n_rec = int(round(r_rate * n_single))
            rec_rows = []
            for i in range(n_single):
                truth_0 = i % 2
                is_rec = i < n_rec
                is_corr = is_rec or (i < n_single // 4)
                is_init = is_corr or (i < n_single // 3)
                # Consistent full-precision probabilities matching truth_0 and flags
                p_right = 0.87654321 if truth_0 == 1 else 0.12345679
                p_wrong = 0.12345679 if truth_0 == 1 else 0.87654321
                p_pre = p_wrong if is_init else p_right
                p_r0 = p_right if (is_corr or not is_init) else p_wrong
                p_dark = {
                    str(h): (p_wrong if (is_rec and h >= 2) else p_right)
                    for h in range(1, 13)
                }
                p_pre_pix = p_wrong if is_rec else p_right
                p_r0_pix = p_right
                p_dark_pix = {
                    str(h): (p_wrong if (is_rec and h >= 2) else p_right)
                    for h in (1, 2, 4, 8, 12)
                }
                rec_rows.append({
                    "model": m,
                    "seed": s,
                    "world_idx": i,
                    "world_seed": single_base + i,
                    "truth_0": truth_0,
                    "p_pre": p_pre,
                    "p_r0": p_r0,
                    "p_dark": p_dark,
                    "p_pre_pix": p_pre_pix,
                    "p_r0_pix": p_r0_pix,
                    "p_dark_pix": p_dark_pix,
                    "initial_error": is_init,
                    "corrected": is_corr,
                    "recurred_any_h8": is_rec,
                    "recurred_any_h12": is_rec,
                    "first_return_step": 2 if is_rec else None,
                    "dark_err_h4": is_rec,
                    "initial_error_pix": is_rec,
                    "corrected_pix": is_rec,
                    "recurred_pix_h8": is_rec,
                    "action_flipped": is_rec,
                    "action_flip_step": 2 if is_rec else None,
                    "recurred_and_exec_fail": is_rec,
                    "exec_collision_any": False,
                    "exec_net_success": not is_rec,
                })
            if rng is not None:
                rng.shuffle(rec_rows)
            rec_rel = f"natural_recurrence/{m}__s{s}.jsonl"
            rec_text = "\n".join(json.dumps(r) for r in rec_rows) + "\n"
            (root / rec_rel).write_text(rec_text, encoding="utf-8")
            row_hashes[rec_rel] = _sha256_bytes((root / rec_rel).read_bytes())

            # --- Executed navigation rows ---
            own_rate = nav_own_rates.get(m, [0.92] * n_s)[si]
            drop_opp = nav_drop_opp.get(m, [0.0] * n_s)[si]
            drop_non = nav_drop_non_opp.get(m, [0.0] * n_s)[si]

            n_opp = n_pairs // 2
            # Optional shift on l0gate's opp_dream pair indices to test differing subsets
            shift = l0gate_opp_shift if m == "transformer-l0gate" else 0
            opp_indices = {(i + shift) % n_pairs for i in range(n_opp)}
            non_opp_indices = [i for i in range(n_pairs) if i not in opp_indices]
            opp_sorted = sorted(opp_indices)

            n_own_ok = int(round(own_rate * n_pairs))
            # Distribute own successes evenly across opp and non-opp pairs
            opp_own_ok_count = int(round(own_rate * len(opp_sorted)))
            non_own_ok_count = max(0, min(len(non_opp_indices), n_own_ok - opp_own_ok_count))
            opp_drop_count = int(round(drop_opp * len(opp_sorted)))
            non_drop_count = int(round(drop_non * len(non_opp_indices)))

            own_ok_set = set(opp_sorted[:opp_own_ok_count]) | set(non_opp_indices[:non_own_ok_count])
            don_drop_set = set(opp_sorted[:opp_drop_count]) | set(non_opp_indices[:non_drop_count])

            nav_rows = []
            for i in range(n_pairs):
                ts, ds = pair_base + 2 * i, pair_base + 2 * i + 1
                truth_0 = i % 2
                opp_truth = (i < n_opp)
                is_opp = i in opp_indices
                own_succ = i in own_ok_set
                don_succ = own_succ and (i not in don_drop_set)
                for mode in ("latent", "pixel"):
                    for cond, succ in (("own", own_succ), ("donor", don_succ)):
                        coll = (truth_0 == 1) and (not succ)
                        open_pass = (truth_0 == 0) and succ
                        nav_rows.append({
                            "model": m,
                            "seed": s,
                            "pair_idx": i,
                            "target_seed": ts,
                            "donor_seed": ds,
                            "mode": mode,
                            "condition": cond,
                            "truth_0": truth_0,
                            "truth_donor_0": (1 - truth_0) if opp_truth else truth_0,
                            "opp_truth": opp_truth,
                            "opp_dream": is_opp,
                            "collision_any": coll,
                            "collision_steps": 3 if coll else 0,
                            "unnecessary_turns": 1 if succ else 8,
                            "total_turns": 2,
                            "total_forwards": 18,
                            "forward_progress": 2.5 if open_pass else 0.0,
                            "total_distance": 2.7,
                            "open_corridor_passage": open_pass,
                            "net_success": succ,
                        })
            if rng is not None:
                rng.shuffle(nav_rows)
            nav_rel = f"executed_nav/{m}__s{s}.jsonl"
            nav_text = "\n".join(json.dumps(r) for r in nav_rows) + "\n"
            (root / nav_rel).write_text(nav_text, encoding="utf-8")
            row_hashes[nav_rel] = _sha256_bytes((root / nav_rel).read_bytes())

    run_manifest = {
        "schema_version": "confirmatory-v2-run",
        "cohort": cohort,
        "single_base": single_base,
        "n_single": n_single,
        "pair_base": pair_base,
        "n_pairs": n_pairs,
        "seeds": seeds,
        "models": models,
        "degenerate_controls": {
            "always_turn": {"net_success_all": ctrl_always_turn},
            "always_forward": {"net_success_all": ctrl_always_forward},
        },
        "checkpoint_sha256": ckpt_hashes,
        "row_sha256": row_hashes,
        "manifest_lock_sha256": lock_sha256,
    }
    (root / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    return root


class ConfirmatoryPipelineTests(unittest.TestCase):
    def test_all_criteria_pass_and_shuffled_rows_produce_exact_identical_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = _make_synthetic_run(Path(tmp) / "ordered", shuffle_seed=None)
            p2 = _make_synthetic_run(Path(tmp) / "shuffled", shuffle_seed=9999)
            t1 = compute_cohort_table(p1)
            t2 = compute_cohort_table(p2)
            self.assertEqual(t1, t2)
            dec = t1["decision"]
            self.assertTrue(dec["all_criteria_pass"], f"Expected all pass, got failed={dec['failed_criteria']}")
            self.assertEqual(dec["failed_criteria"], [])
            self.assertEqual(len(dec["criteria"]), 14)
            for cid, cobj in dec["criteria"].items():
                self.assertIn("measured", cobj)
                self.assertIn("threshold", cobj)
                self.assertIn("seeds_passing", cobj)
                self.assertIn("reason", cobj)
                self.assertTrue(cobj["passed"], cid)

    def test_single_failure_l0gate_own_mean_above_80_but_one_seed_below_80(self):
        """Five-seed average is 89.2% (>=80%), yet seed 5 is 78% (<80%) -> MUST FAIL."""
        with tempfile.TemporaryDirectory() as tmp:
            own_rates = {m: [0.92] * 5 for m in EXPECTED_FINAL_MODELS}
            own_rates["transformer-l0gate"] = [0.92, 0.92, 0.92, 0.92, 0.78]  # mean = 0.892, seed 1733 = 0.78
            p = _make_synthetic_run(Path(tmp) / "run", nav_own_rates=own_rates)
            dec = compute_cohort_table(p)["decision"]
            self.assertFalse(dec["ep2_gate_mitigation_pass"])
            self.assertFalse(dec["criteria"]["ep2_l0gate_own_floor_every_seed"]["passed"])
            self.assertEqual(dec["criteria"]["ep2_l0gate_own_floor_every_seed"]["seeds_passing"], 4)
            self.assertEqual(dec["criteria"]["ep2_l0gate_own_floor_every_seed"]["seeds_required"], 5)
            self.assertGreater(dec["criteria"]["ep2_l0gate_own_floor_every_seed"]["measured"]["mean"], 0.80)
            # Only the every-seed floor (and possibly margin if <=0.20; here 0.78-0.56=0.22>0.20) fails!
            self.assertEqual([f["id"] for f in dec["failed_criteria"]], ["ep2_l0gate_own_floor_every_seed"])

    def test_single_failure_passing_tagged_baseline_with_failing_ordinary_baseline(self):
        """Tagged+redark shows harm, but ordinary transformer-blind does NOT -> MUST FAIL baseline harm."""
        with tempfile.TemporaryDirectory() as tmp:
            # Case A: EP1 ordinary baseline fails while tagged-redark passes
            rec = {
                "transformer-l0gate": [0.03] * 5,
                "transformer-tagged-redark": [0.22] * 5,
                "transformer-blind": [0.04] * 5,
                "transformer-blind-l0_flush": [0.04] * 5,
                "blind-gru": [0.10] * 5,
            }
            p1 = _make_synthetic_run(Path(tmp) / "ep1_blind_fail", rec_rates=rec)
            d1 = compute_cohort_table(p1)["decision"]
            self.assertFalse(d1["ep1_baseline_harm_pass"])
            self.assertTrue(d1["criteria"]["ep1_redark_harm"]["passed"])
            self.assertFalse(d1["criteria"]["ep1_blind_harm"]["passed"])
            self.assertEqual([f["id"] for f in d1["failed_criteria"]], ["ep1_blind_harm"])

            # Case B: EP2 ordinary baseline fails while tagged-redark passes
            drops = {
                "transformer-l0gate": [0.00] * 5,
                "transformer-tagged-redark": [0.40] * 5,
                "transformer-blind": [0.02] * 5,
                "transformer-blind-l0_flush": [0.00] * 5,
                "blind-gru": [0.02] * 5,
            }
            p2 = _make_synthetic_run(Path(tmp) / "ep2_blind_fail", nav_drop_opp=drops)
            d2 = compute_cohort_table(p2)["decision"]
            self.assertFalse(d2["ep2_baseline_harm_pass"])
            self.assertTrue(d2["criteria"]["ep2_redark_harm_all"]["passed"])
            self.assertTrue(d2["criteria"]["ep2_redark_harm_opp"]["passed"])
            self.assertFalse(d2["criteria"]["ep2_blind_harm_all"]["passed"])
            self.assertFalse(d2["criteria"]["ep2_blind_harm_opp"]["passed"])
            self.assertEqual(
                sorted(f["id"] for f in d2["failed_criteria"]),
                ["ep2_blind_harm_all", "ep2_blind_harm_opp"],
            )

    def test_single_failure_conflicting_donor_subgroup_only(self):
        """All-pairs harm passes, but conflicting-donor opp_dream subgroup fails -> MUST FAIL."""
        with tempfile.TemporaryDirectory() as tmp:
            # Make tagged-redark drop -0.06 on opp_dream (fails <= -0.10) and -0.26 on non-opp (so all-pairs = -0.16 passes <= -0.05!)
            # Also give l0gate matching small drop so all-pairs gain = +0.16 passes >= +0.04, while opp gain = +0.06 fails >= +0.08!
            drop_opp = {
                "transformer-l0gate": [0.00] * 5,
                "transformer-tagged-redark": [0.06] * 5,
                "transformer-blind": [0.44] * 5,
                "transformer-blind-l0_flush": [0.00] * 5,
                "blind-gru": [0.02] * 5,
            }
            drop_non = {
                "transformer-l0gate": [0.00] * 5,
                "transformer-tagged-redark": [0.30] * 5,
                "transformer-blind": [0.00] * 5,
                "transformer-blind-l0_flush": [0.00] * 5,
                "blind-gru": [0.00] * 5,
            }
            p = _make_synthetic_run(Path(tmp) / "opp_fail", nav_drop_opp=drop_opp, nav_drop_non_opp=drop_non)
            dec = compute_cohort_table(p)["decision"]
            self.assertTrue(dec["criteria"]["ep2_redark_harm_all"]["passed"])
            self.assertFalse(dec["criteria"]["ep2_redark_harm_opp"]["passed"])
            self.assertTrue(dec["criteria"]["ep2_l0gate_vs_redark_gain_all"]["passed"])
            self.assertFalse(dec["criteria"]["ep2_l0gate_vs_redark_gain_opp"]["passed"])
            self.assertFalse(dec["ep2_baseline_harm_pass"])
            self.assertFalse(dec["ep2_gate_mitigation_pass"])

    def test_single_failure_degenerate_control_margin(self):
        """l0gate own success is 92% (>=80%), but always_forward is 74% (margin 18pp <= 20pp) -> ONLY margin fails."""
        with tempfile.TemporaryDirectory() as tmp:
            p = _make_synthetic_run(Path(tmp) / "ctrl_fail", ctrl_always_forward=0.74)
            dec = compute_cohort_table(p)["decision"]
            self.assertFalse(dec["ep2_degenerate_controls_pass"])
            self.assertTrue(dec["criteria"]["ep2_l0gate_own_floor_every_seed"]["passed"])
            self.assertEqual([f["id"] for f in dec["failed_criteria"]], ["ep2_degenerate_controls_margin"])

    def test_opp_dream_subset_difference_is_flagged_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _make_synthetic_run(Path(tmp) / "shifted_opp", l0gate_opp_shift=7)
            tbl = compute_cohort_table(p)
            pairing = tbl["paired"]["l0gate_minus_tagged_redark"]["opp_dream_pairing"]
            self.assertTrue(pairing["any_seed_subset_differs"])
            ov = pairing["per_seed_overlap"]["1729"]
            self.assertFalse(ov["exact_same_pairs"])
            self.assertEqual(ov["n_intersection"], 43)
            pr = tbl["paired"]["l0gate_minus_tagged_redark"]
            self.assertEqual(pr["nav_opp_intersection"]["n_per_seed"], [43] * 5)
            self.assertEqual(pr["nav_opp_redark_subset"]["n_per_seed"], [50] * 5)
            self.assertEqual(pr["nav_opp_truth_geometry"]["n_per_seed"], [50] * 5)
            self.assertEqual(tbl["decision"]["criteria"]["ep2_l0gate_vs_redark_gain_opp"]["measured"]["n_per_seed"], [43] * 5)

    def test_duplicate_missing_and_mismatched_ids_fail_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Missing row (re-hashed so integrity passes, forcing ID validator to catch it)
            p_miss = _make_synthetic_run(Path(tmp) / "missing_row", n_single=20, n_pairs=20)
            rel = "natural_recurrence/transformer-l0gate__s1729.jsonl"
            lines = (p_miss / rel).read_text(encoding="utf-8").splitlines()[:-1]
            txt = "\n".join(lines) + "\n"
            (p_miss / rel).write_text(txt, encoding="utf-8")
            m = json.loads((p_miss / "run_manifest.json").read_text(encoding="utf-8"))
            m["row_sha256"][rel] = _sha256_bytes((p_miss / rel).read_bytes())
            (p_miss / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                compute_cohort_table(p_miss)

            # 2. Duplicate world ID (replacing last row with copy of first row)
            p_dup = _make_synthetic_run(Path(tmp) / "dup_row", n_single=20, n_pairs=20)
            lines = (p_dup / rel).read_text(encoding="utf-8").splitlines()
            lines[-1] = lines[0]
            txt = "\n".join(lines) + "\n"
            (p_dup / rel).write_text(txt, encoding="utf-8")
            m = json.loads((p_dup / "run_manifest.json").read_text(encoding="utf-8"))
            m["row_sha256"][rel] = _sha256_bytes((p_dup / rel).read_bytes())
            (p_dup / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                compute_cohort_table(p_dup)

            # 3. Mismatched truth_0 between models on same world ID (with consistent probabilities for that row)
            p_bad = _make_synthetic_run(Path(tmp) / "bad_truth", n_single=20, n_pairs=20)
            rows = [json.loads(ln) for ln in (p_bad / rel).read_text(encoding="utf-8").splitlines()]
            rows[0]["truth_0"] = 1 - rows[0]["truth_0"]
            # Flip probabilities too so flag recomputation passes and cross-model truth_0 mismatch is isolated
            rows[0]["p_pre"] = 1.0 - rows[0]["p_pre"]
            rows[0]["p_r0"] = 1.0 - rows[0]["p_r0"]
            rows[0]["p_dark"] = {k: 1.0 - v for k, v in rows[0]["p_dark"].items()}
            rows[0]["p_pre_pix"] = 1.0 - rows[0]["p_pre_pix"]
            rows[0]["p_r0_pix"] = 1.0 - rows[0]["p_r0_pix"]
            rows[0]["p_dark_pix"] = {k: 1.0 - v for k, v in rows[0]["p_dark_pix"].items()}
            txt = "\n".join(json.dumps(r) for r in rows) + "\n"
            (p_bad / rel).write_text(txt, encoding="utf-8")
            m = json.loads((p_bad / "run_manifest.json").read_text(encoding="utf-8"))
            m["row_sha256"][rel] = _sha256_bytes((p_bad / rel).read_bytes())
            (p_bad / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                compute_cohort_table(p_bad)

            # 4. Tampered JSONL byte (hash mismatch against run_manifest.json)
            p_tamp = _make_synthetic_run(Path(tmp) / "tampered", n_single=20, n_pairs=20)
            (p_tamp / rel).write_text((p_tamp / rel).read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                compute_cohort_table(p_tamp)

            # 5. Missing navigation pair row
            p_nav_miss = _make_synthetic_run(Path(tmp) / "nav_miss", n_single=20, n_pairs=20)
            nav_rel = "executed_nav/transformer-l0gate__s1729.jsonl"
            nlines = (p_nav_miss / nav_rel).read_text(encoding="utf-8").splitlines()[:-1]
            (p_nav_miss / nav_rel).write_text("\n".join(nlines) + "\n", encoding="utf-8")
            m = json.loads((p_nav_miss / "run_manifest.json").read_text(encoding="utf-8"))
            m["row_sha256"][nav_rel] = _sha256_bytes((p_nav_miss / nav_rel).read_bytes())
            (p_nav_miss / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                compute_cohort_table(p_nav_miss)

    def test_single_failure_ep1_l0gate_residual_only(self):
        """l0gate U_rec = 0.09 (> 0.08) while paired reduction vs redark (-0.13 <= -0.05) still passes."""
        with tempfile.TemporaryDirectory() as tmp:
            rec = {
                "transformer-l0gate": [0.09] * 5,
                "transformer-tagged-redark": [0.22] * 5,
                "transformer-blind": [0.25] * 5,
                "transformer-blind-l0_flush": [0.04] * 5,
                "blind-gru": [0.10] * 5,
            }
            p = _make_synthetic_run(Path(tmp) / "ep1_res_fail", rec_rates=rec)
            dec = compute_cohort_table(p)["decision"]
            self.assertFalse(dec["ep1_gate_mitigation_pass"])
            self.assertFalse(dec["criteria"]["ep1_l0gate_residual"]["passed"])
            self.assertTrue(dec["criteria"]["ep1_l0gate_vs_redark_reduction"]["passed"])
            self.assertEqual([f["id"] for f in dec["failed_criteria"]], ["ep1_l0gate_residual"])

    def test_tampered_jsonl_and_altered_code_lock_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build a fake mini-repo with every required MANIFEST_HASHED_FILES + checkpoints
            code_hashes = {}
            for rel in MANIFEST_HASHED_FILES:
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(f"original {rel}\n", encoding="utf-8")
                code_hashes[rel] = _sha256_bytes(fp.read_bytes())
            ckpt_p = root / "ckpts/m.pt"
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            ckpt_p.write_bytes(b"weights-v1")
            ckpt_h = _sha256_bytes(b"weights-v1")

            manifest = {
                "schema_version": "confirmatory-v2",
                "specs": list(PRIMARY_SPECS),
                "seeds": list(ALL_SEEDS),
                "cohorts": {
                    "A": {"base": 2_000_000, "n_single": 400, "n_pairs": 200},
                    "B": {"base": 3_000_000, "n_single": 400, "n_pairs": 200},
                },
                "probe_base": 400_000,
                "probe_worlds": 150,
                "blind_steps": 12,
                "primary_h": 8,
                "max_h": 12,
                "t_exec": 20,
                "passage_min_cells": 1.5,
                "secondary_audit": {
                    "families": list(SECONDARY_FAMILIES),
                    "seeds": list(ALL_SEEDS),
                    "pair_selection": "first_100_pairs",
                    "n_pairs": SECONDARY_N_PAIRS,
                    "cohorts": {
                        "A": {"pair_base": 2_000_000, "n_pairs": SECONDARY_N_PAIRS},
                        "B": {"pair_base": 3_000_000, "n_pairs": SECONDARY_N_PAIRS},
                    },
                    "blind_steps": 12,
                    "two_cycle_blind1": SECONDARY_TWO_CYCLE_BLIND1,
                    "two_cycle_dark": SECONDARY_TWO_CYCLE_DARK,
                    "snr_list": list(SECONDARY_SNR_LIST),
                    "offsets": list(SECONDARY_OFFSETS),
                },
                "checkpoints": {"transformer-l0gate": {"1729": {"path": "ckpts/m.pt", "sha256": ckpt_h}}},
                "code_sha256": code_hashes,
            }
            mp = root / "manifest.json"
            mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            lock = canonical_sha256(manifest)

            # Confirm imagination.py and secondary audit modules are explicitly locked
            self.assertIn("afterimage/imagination.py", MANIFEST_HASHED_FILES)
            self.assertIn("scripts/confirmatory_secondary_audit.py", MANIFEST_HASHED_FILES)
            self.assertIn("scripts/audit_native_l0gate.py", MANIFEST_HASHED_FILES)

            # Clean verification passes
            verify_manifest_lock(
                mp, lock, cohort_label="A", single_base=2_000_000, n_single=400,
                pair_base=2_000_000, n_pairs=200, specs=PRIMARY_SPECS, seeds=ALL_SEEDS, root=root,
            )

            # Wrong sample count / cohort range rejected
            with self.assertRaises(RuntimeError):
                verify_manifest_lock(
                    mp, lock, cohort_label="A", single_base=2_000_000, n_single=100,
                    pair_base=2_000_000, n_pairs=200, specs=PRIMARY_SPECS, seeds=ALL_SEEDS, root=root,
                )

            # Alter 1 byte of afterimage/imagination.py -> MUST FAIL
            (root / "afterimage/imagination.py").write_text("tampered imagination!\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_manifest_lock(mp, lock, root=root)
            (root / "afterimage/imagination.py").write_text("original afterimage/imagination.py\n", encoding="utf-8")

            # Alter 1 byte of locked code file -> MUST FAIL
            (root / "afterimage/model.py").write_text("tampered!\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_manifest_lock(mp, lock, root=root)
            # Restore code, alter 1 byte of protocol doc -> MUST FAIL
            (root / "afterimage/model.py").write_text("original afterimage/model.py\n", encoding="utf-8")
            (root / "docs/preregistration_draft.md").write_text("edited threshold!\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_manifest_lock(mp, lock, root=root)

            # Restore protocol, alter 1 byte of checkpoint -> MUST FAIL
            (root / "docs/preregistration_draft.md").write_text("original docs/preregistration_draft.md\n", encoding="utf-8")
            ckpt_p.write_bytes(b"weights-v2")
            with self.assertRaises(RuntimeError):
                verify_manifest_lock(mp, lock, root=root)

    def test_secondary_lock_and_nonempty_final_out_dir_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            nonempty = Path(tmp) / "existing_final"
            nonempty.mkdir()
            (nonempty / "prior_result.json").write_text("{}", encoding="utf-8")

            # Direct helper rejects non-empty directory, allows fresh or empty directory
            with self.assertRaises(FileExistsError):
                assert_fresh_final_out_dir(nonempty)
            empty_dir = Path(tmp) / "empty_ok"
            empty_dir.mkdir()
            assert_fresh_final_out_dir(empty_dir)
            assert_fresh_final_out_dir(Path(tmp) / "fresh_ok")

            # Primary final run refuses existing non-empty output dir before touching anything
            with self.assertRaises(FileExistsError):
                execute_confirmatory_run(
                    cohort_label="A", single_base=2_000_000, n_single=400, pair_base=2_000_000, n_pairs=200,
                    out_dir=nonempty, allow_final_cohorts=True,
                    manifest_path=Path(tmp) / "m.json", lock_sha256="f" * 64,
                )

            # Secondary final audit refuses reserved cohort without approval+lock AND refuses non-empty dir
            with self.assertRaises(PermissionError):
                execute_secondary_audit(
                    cohort_label="A", pair_base=2_000_000, n_pairs=100,
                    out_dir=Path(tmp) / "sec_a", allow_final_cohorts=False,
                )
            with self.assertRaises(FileExistsError):
                execute_secondary_audit(
                    cohort_label="A", pair_base=2_000_000, n_pairs=100,
                    out_dir=nonempty, allow_final_cohorts=True,
                    manifest_path=Path(tmp) / "m.json", lock_sha256="f" * 64,
                )

    def test_flag_disagreement_with_intact_raw_probabilities_is_rejected(self):
        """Altering a stored recurrence flag while leaving raw probabilities intact MUST fail validation."""
        with tempfile.TemporaryDirectory() as tmp:
            rel = "natural_recurrence/transformer-l0gate__s1729.jsonl"
            for field in ("recurred_any_h8", "corrected", "recurred_pix_h8"):
                p = _make_synthetic_run(Path(tmp) / f"flag_{field}", n_single=20, n_pairs=20)
                rows = [json.loads(ln) for ln in (p / rel).read_text(encoding="utf-8").splitlines()]
                # Flip ONLY the stored flag while keeping p_pre, p_r0, p_dark, pixel probs, and truth_0 intact
                rows[0][field] = not bool(rows[0][field])
                txt = "\n".join(json.dumps(r) for r in rows) + "\n"
                (p / rel).write_text(txt, encoding="utf-8")
                # Re-hash so file SHA-256 passes and the flag recomputer itself must catch the discrepancy
                m = json.loads((p / "run_manifest.json").read_text(encoding="utf-8"))
                m["row_sha256"][rel] = _sha256_bytes((p / rel).read_bytes())
                (p / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"flag disagreement.*{field}"):
                    compute_cohort_table(p)

    def test_reserved_cohorts_blocked_and_final_agreement_rejects_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Reserved cohort A/B blocked without explicit approval + manifest + lock
            with self.assertRaises(PermissionError):
                execute_confirmatory_run(
                    cohort_label="A", single_base=2_000_000, n_single=4, pair_base=2_000_000, n_pairs=2,
                    out_dir=Path(tmp) / "blocked_a", allow_final_cohorts=False,
                )
            with self.assertRaises(PermissionError):
                execute_confirmatory_run(
                    cohort_label="B", single_base=3_000_000, n_single=4, pair_base=3_000_000, n_pairs=2,
                    out_dir=Path(tmp) / "blocked_b", allow_final_cohorts=True,
                )

            # Build approved manifest matching synthetic checkpoints and compute exact canonical lock
            fams = sorted({sp.split(":")[0] for sp in PRIMARY_SPECS})
            approved_manifest = {
                "schema_version": "confirmatory-v2",
                "specs": list(PRIMARY_SPECS),
                "seeds": list(ALL_SEEDS),
                "cohorts": {
                    "A": {"base": 2_000_000, "n_single": 400, "n_pairs": 200},
                    "B": {"base": 3_000_000, "n_single": 400, "n_pairs": 200},
                },
                "checkpoints": {
                    fam: {str(s): {"path": f"runs/{fam}/s{s}.pt", "sha256": f"{fam}-{s}"} for s in ALL_SEEDS}
                    for fam in fams
                },
            }
            lock = canonical_sha256(approved_manifest)

            # Build full-scale synthetic A (400/200) and B (400/200) with matching lock
            pa = _make_synthetic_run(
                Path(tmp) / "A", cohort="A", single_base=2_000_000, n_single=400,
                pair_base=2_000_000, n_pairs=200, lock_sha256=lock,
            )
            pb = _make_synthetic_run(
                Path(tmp) / "B", cohort="B", single_base=3_000_000, n_single=400,
                pair_base=3_000_000, n_pairs=200, lock_sha256=lock,
            )
            ta = compute_cohort_table(pa)
            tb = compute_cohort_table(pb)

            # Valid A + B with approved manifest & exact digest confirms
            ag = evaluate_two_cohort_agreement(
                ta, tb, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
            )
            self.assertEqual(ag["overall_status"], "CONFIRMED")

            # Omitted lock arguments (--manifest or --lock-sha256) -> REJECTED
            with self.assertRaisesRegex(ValueError, "approved manifest"):
                evaluate_two_cohort_agreement(ta, tb, strict_final=True, approved_manifest=None, expected_lock_sha256=lock)
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                evaluate_two_cohort_agreement(ta, tb, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=None)
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                evaluate_two_cohort_agreement(ta, tb, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256="")

            # Empty checkpoint inventory -> REJECTED
            tb_empty_inv = copy.deepcopy(tb)
            tb_empty_inv["checkpoint_sha256"] = {}
            with self.assertRaisesRegex(ValueError, "empty checkpoint_sha256"):
                evaluate_two_cohort_agreement(
                    ta, tb_empty_inv, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )

            # One missing seed hash in checkpoint inventory -> REJECTED
            tb_missing_seed = copy.deepcopy(tb)
            del tb_missing_seed["checkpoint_sha256"]["transformer-l0gate"]["1733"]
            with self.assertRaisesRegex(ValueError, "checkpoint seed inventory mismatch.*1733"):
                evaluate_two_cohort_agreement(
                    ta, tb_missing_seed, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )

            # Cohort A supplied twice -> REJECTED
            with self.assertRaises(ValueError):
                evaluate_two_cohort_agreement(
                    ta, ta, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )

            # Development table -> REJECTED
            t_dev = copy.deepcopy(tb)
            t_dev["cohort"] = "DEV_DRYRUN"
            with self.assertRaises(ValueError):
                evaluate_two_cohort_agreement(
                    ta, t_dev, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )

            # Partial run (only 3 seeds or n_single=100) -> REJECTED
            t_part = copy.deepcopy(tb)
            t_part["seeds"] = [1729, 1730, 1731]
            with self.assertRaises(ValueError):
                evaluate_two_cohort_agreement(
                    ta, t_part, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )
            t_small = copy.deepcopy(tb)
            t_small["n_single"] = 100
            with self.assertRaises(ValueError):
                evaluate_two_cohort_agreement(
                    ta, t_small, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )

            # Mismatched locks -> REJECTED
            t_badlock = copy.deepcopy(tb)
            t_badlock["manifest_lock_sha256"] = "c" * 64
            with self.assertRaises(ValueError):
                evaluate_two_cohort_agreement(
                    ta, t_badlock, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
                )

            # Cohort B failing one criterion yields UNREPLICATED_OR_INCONCLUSIVE
            tb_fail = copy.deepcopy(tb)
            tb_fail["decision"]["ep2_gate_mitigation_pass"] = False
            tb_fail["decision"]["criteria"]["ep2_l0gate_own_floor_every_seed"]["passed"] = False
            ag_fail = evaluate_two_cohort_agreement(
                ta, tb_fail, strict_final=True, approved_manifest=approved_manifest, expected_lock_sha256=lock,
            )
            self.assertEqual(ag_fail["overall_status"], "UNREPLICATED_OR_INCONCLUSIVE")
            self.assertFalse(ag_fail["per_criterion_agreed"]["ep2_l0gate_own_floor_every_seed"]["both_passed"])


if __name__ == "__main__":
    unittest.main()
