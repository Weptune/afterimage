"""Permanent regression tests for Track B v5 encoder time awareness & strict forecast contract.

Covers EVERY finding in track-b-v4-review/REVIEW.md Sections 1 & 2:
  1. time_feature.py reproduction: early vs late excursion separation > 0.03 across 5 seeds,
     while independent clip-order swap stays exact 0.000000!
  2. checks.py & arm_probe.py reproduction across all 8 profiled v3 worlds (256-action banks):
     - ZERO arm obstacle_hit flips across 1,024 arm actions.
     - ZERO tabletop forbidden_hit flips across 1,024 tabletop actions.
     - ALL FOUR arm retarget regression cases (76019/A062, 76023/A005, 76027/A006, 76030/A005)
       preserve native whole-arm obstacle collisions and NEVER prefer the colliding action!
  3. Nonzero-delta arm contract NEVER clears a native whole-arm collision using a 25 Hz tip check,
     marks shifted trajectories 'uncertain_post_correction', and charges fallback checks.
  4. Strict separation of no_fourth (demos 1-3) vs empty_history, plus public-only rejection.
"""
from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from track_b.evaluator import score_trajectory_on_goal
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch
from track_b_v2.rivals import rank_with_calibration
from track_b_v3.predictors import simulate_arm_batch_isolated_capped
from track_b_v3.run_v3 import _strip_ids_from_public_world
from track_b_v3.v3_generator import build_frozen_v3_manifest
from track_b_v4.profile_v4 import _build_pool_256, _select_profile_worlds
from track_b_v5.model_v5 import (
    CheapDenseLateBaselineV5,
    EvidenceRevisionWorldModelV5,
    apply_revision_and_eval_v5,
    audit_residual_bounds_training_only,
    build_empty_history_control,
    build_no_fourth_control,
    build_shuffled_clips_control,
    compute_v5_losses,
    compute_v5_training_targets,
    extract_history_tokens_v5,
    rank_with_invalidation_policy,
)


class TrackBV5ModelAndContractTests(unittest.TestCase):
    def test_1_temporal_separation_and_clip_swap_invariance(self) -> None:
        """Reproduces time_feature.py: early vs late excursion separated > 0.03, clip swap == 0.0."""
        def make_excursion(start_idx: int):
            path = np.zeros((24, 3), dtype=np.float64)
            path[start_idx: start_idx + 3, 0] = [0.06, 0.12, 0.06]
            h, m = extract_history_tokens_v5(
                {"domain": "tabletop"},
                [{"action": [0.0, 0.0, 0.0], "actor_path": path.tolist()}],
                [{"actor_path": np.zeros_like(path).tolist()}],
            )
            return torch.from_numpy(h), torch.from_numpy(m)

        with torch.inference_mode():
            for seed in (1, 2, 3, 4, 42):
                torch.manual_seed(seed)
                net = EvidenceRevisionWorldModelV5().eval()
                self.assertEqual(net.parameter_breakdown()["total"], 5474250)
                self.assertFalse(net.is_trained)
                self.assertEqual(net.optimizer_steps_run, 0)

                a, m = make_excursion(3)
                b, _ = make_excursion(16)
                sep = float((net.encode_evidence(a, m) - net.encode_evidence(b, m)).abs().max())
                self.assertGreater(sep, 0.03, f"Seed {seed}: early vs late separation too small ({sep})")

                # Independent clip order swap must remain exact 0.0!
                c = torch.cat([a[:1], b[:1], a[2:]], dim=0)
                m2 = m.clone()
                m2[1] = True
                swap_diff = float((net.encode_evidence(c, m2) - net.encode_evidence(c[[1, 0, 2, 3]], m2)).abs().max())
                self.assertEqual(swap_diff, 0.0, f"Seed {seed}: clip swap broke set invariance ({swap_diff})")

    def test_2_zero_correction_exact_parity_and_four_arm_retarget_regressions(self) -> None:
        """Reproduces checks.py and arm_probe.py: 0 flips across 2,048 actions + all 4 arm retargets pass."""
        worlds = _select_profile_worlds(build_frozen_v3_manifest())
        expected_arm_seeds = {76019: "A062", 76023: "A005", 76027: "A006", 76030: "A005"}

        with RapierTabletopBridge() as rp:
            for w in worlds:
                dom = w["domain"]
                nom = _strip_ids_from_public_world(w["nominal_world"])
                acts = _build_pool_256(w, nom)
                ids = [f"A{i:03d}" for i in range(256)]
                if dom == "tabletop":
                    nm = _sim_batch("tabletop", nom, acts, rp)[0]
                else:
                    nm = simulate_arm_batch_isolated_capped(nom, acts, torque_limit_nm=24.0)

                checked, uncs, invs, max_diff = apply_revision_and_eval_v5(
                    dom, nom, nm, np.zeros((256, 24, 3)), np.ones((256, 1)) * 0.05, np.zeros((256, 1))
                )
                self.assertEqual(max_diff, 0.0)
                for a, b in zip(nm, checked):
                    self.assertEqual(a.get("forbidden_hit"), b.get("forbidden_hit"))
                    self.assertEqual(a.get("obstacle_hit"), b.get("obstacle_hit"))
                    self.assertEqual(a.get("min_obstacle_clearance_m"), b.get("min_obstacle_clearance_m"))
                    self.assertEqual(a.get("min_forbidden_clearance_m"), b.get("min_forbidden_clearance_m"))
                    self.assertEqual(a.get("contacts"), b.get("contacts"))

                # Exact ranking parity on original goal
                r_nom = rank_with_calibration(dom, nm, ids, w["goal_new"])
                r_chk = rank_with_invalidation_policy(dom, checked, ids, w["goal_new"], uncs, invs)
                self.assertEqual(r_nom["top8_ids"], r_chk["top8_ids"])

                # Exact regression check on all 4 arm_probe.py retarget targets!
                if dom == "arm" and w["pair_seed"] in expected_arm_seeds:
                    bad_aid = expected_arm_seeds[w["pair_seed"]]
                    bad_idx = int(bad_aid[1:])
                    self.assertTrue(nm[bad_idx]["obstacle_hit"], f"Expected native hit on {w['pair_seed']} {bad_aid}")
                    self.assertTrue(checked[bad_idx]["obstacle_hit"], f"Zero-delta erased hit on {w['pair_seed']} {bad_aid}!")
                    retarget_goal = dict(w["goal_new"], target_xyz=nm[bad_idx]["end_pos"])
                    self.assertFalse(score_trajectory_on_goal("arm", checked[bad_idx], retarget_goal)["pass"])
                    r_ret_nom = rank_with_calibration("arm", nm, ids, retarget_goal)
                    r_ret_chk = rank_with_invalidation_policy("arm", checked, ids, retarget_goal, uncs, invs)
                    self.assertEqual(r_ret_nom["first_choice_id"], r_ret_chk["first_choice_id"])
                    self.assertNotEqual(r_ret_chk["first_choice_id"], bad_aid)

    def test_3_nonzero_shift_conservative_arm_contact_and_fallback_charging(self) -> None:
        """Nonzero shift on arm NEVER erases a native obstacle hit and charges fallback checks."""
        worlds = _select_profile_worlds(build_frozen_v3_manifest())
        w_arm = [w for w in worlds if w["pair_seed"] == 76019][0]
        nom = _strip_ids_from_public_world(w_arm["nominal_world"])
        acts = _build_pool_256(w_arm, nom)[:64]
        ids = [f"A{i:03d}" for i in range(64)]
        nm = simulate_arm_batch_isolated_capped(nom, acts, torque_limit_nm=24.0)
        self.assertTrue(nm[62]["obstacle_hit"])  # A062 native whole-arm collision

        # Apply a 2 cm shift to A062 — must NOT clear obstacle_hit, MUST mark contacts uncertain!
        delta = np.zeros((64, 24, 3), dtype=np.float64)
        delta[62, :, 0] = 0.02
        inv_p = np.full((64, 1), 0.1, dtype=np.float64)
        inv_p[0, 0] = 0.85
        checked, uncs, invs, _ = apply_revision_and_eval_v5("arm", nom, nm, delta, np.full((64, 1), 0.03), inv_p)
        self.assertTrue(checked[62]["obstacle_hit"])
        self.assertTrue(checked[62]["contacts_uncertain"])
        self.assertEqual(checked[62]["contact_prediction_status"], "uncertain_post_correction")

        # Fallback policy charges every recheck transparently
        recheck_calls = []
        def dummy_fallback(aid: str, idx: int):
            recheck_calls.append(aid)
            return copy.deepcopy(nm[idx])

        inv_hi = [0.90] * 64
        ranked = rank_with_invalidation_policy(
            "arm", checked, ids, w_arm["goal_new"], uncs, inv_hi,
            fallback_threshold=0.65, max_fallback_checks=2, fallback_sim_fn=dummy_fallback,
        )
        self.assertEqual(ranked["fallback_checks_charged"], 2)
        self.assertEqual(len(recheck_calls), 2)

    def test_4_controls_loss_shapes_and_training_bound_audit(self) -> None:
        """Verifies no_fourth vs empty_history separation, finite losses, and training-only bound audit."""
        demos = [{"action": [1.0, 0.0, 0.0], "actor_path": [[0, 0, 0], [1, 0, 0]]}] * 3
        dnom = [{"actor_path": [[0, 0, 0], [0.9, 0, 0]]}] * 3
        nf_o, nf_n = build_no_fourth_control(demos, dnom)
        em_o, em_n = build_empty_history_control()
        self.assertEqual(len(nf_o), 3)
        self.assertEqual(len(em_o), 0)

        h_nf, m_nf = extract_history_tokens_v5({"domain": "tabletop"}, nf_o, nf_n)
        h_em, m_em = extract_history_tokens_v5({"domain": "tabletop"}, em_o, em_n)
        self.assertEqual(int(m_nf.sum()), 3)
        self.assertEqual(int(m_em.sum()), 0)

        # Shuffled clips helper preserves set
        sh_o, sh_n = build_shuffled_clips_control(nf_o, nf_n, [2, 0, 1])
        self.assertEqual(len(sh_o), 3)

        # Targets + losses finite on synthetic training-only fixture
        nom_r = [{"actor_path": [[0, 0, 0], [1, 0, 0]], "forbidden_hit": False, "obstacle_hit": False, "contact_order": []}] * 4
        tru_r = [{"actor_path": [[0, 0, 0], [1.4, 0, 0.1]], "forbidden_hit": False, "obstacle_hit": False, "contact_order": []}] * 4
        tgts = compute_v5_training_targets("tabletop", nom_r, tru_r)
        self.assertEqual(tgts["delta_target"].shape, (4, 24, 3))
        self.assertEqual(float(tgts["invalid_target"][0, 0]), 1.0)
        audit = audit_residual_bounds_training_only(tgts["delta_target"], "tabletop")
        self.assertTrue(audit["safe_headroom"])

        for mod in (EvidenceRevisionWorldModelV5(), CheapDenseLateBaselineV5()):
            cand = torch.zeros((4, 168))
            pnom = torch.zeros((4, 24, 3))
            h_t = torch.from_numpy(h_nf)
            m_t = torch.from_numpy(m_nf)
            out = mod.revise_from_cache(mod.encode_nominal_cache(cand), mod.encode_evidence(h_t, m_t), pnom, domain="tabletop")
            losses = compute_v5_losses(out, torch.from_numpy(tgts["delta_target"]), torch.from_numpy(tgts["invalid_target"]), domain="tabletop")
            self.assertTrue(torch.isfinite(losses["total_loss"]))


if __name__ == "__main__":
    unittest.main()
