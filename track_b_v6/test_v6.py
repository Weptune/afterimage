"""Permanent regression tests for Track B v6 reachable arm bank & strict per-method 5-phase evaluator."""
from __future__ import annotations

import copy
import unittest

import torch

from track_b_v6.arm_bank_v6 import audit_v6_arm_bank_reachability, make_arm_candidates_v6
from track_b_v6.evaluator_v6 import StrictMethodSessionV6, evaluate_v6_decision_gate, make_v6_bound_ticket
from track_b_v6.generator_v6 import audit_observability_v6
from track_b_v6.models_v6 import CrossedRevisionModelV6, normalize_history_tokens_for_domain


class TrackBV6RepairTests(unittest.TestCase):
    def test_1_v6_arm_bank_reachability_infeasible_separation_and_twin_divergence(self) -> None:
        p64, n32 = make_arm_candidates_v6(78501)
        self.assertEqual(len(p64), 64)
        self.assertEqual(len(n32), 32)
        self.assertEqual(len({tuple(a) for a in p64} & {tuple(a) for a in n32}), 0)

        audit = audit_v6_arm_bank_reachability()
        # Public nominal reachability must recover from v5's 0/24 to >= 14/16!
        self.assertGreaterEqual(audit["nominal_64_reachable"], 14, f"Low v6 reachability: {audit}")
        self.assertGreaterEqual(audit["nominal_32_reachable"], 12, f"Low v6 new32 reachability: {audit}")
        # Explicit infeasible control group MUST have 0 solved!
        self.assertEqual(audit["explicit_infeasible_controls_solved"], 0)
        # Paired twins must genuinely diverge under hidden mechanisms!
        self.assertGreaterEqual(audit["twin_pairs_with_different_passing_action_sets"], 6)
        print("v6 arm reachability audit:", audit)

    def test_2_strict_5phase_session_locks_goal_until_phase4_and_enforces_speed_gate(self) -> None:
        world = {
            "world_id": "w6_test", "domain": "arm",
            "nominal_world": {"revision": "rev_v6_1", "domain": "arm"},
            "demo_actions": [[0.0, -0.3, -0.35, 0.4]] * 3,
            "shared_attempt_action": [0.0, -0.9, -0.6, 1.9],
            "actions_64": [[0.0, -0.3, -0.35, 1.5]] * 4,
            "new_commands_32": [[0.1, -0.3, -0.35, 1.5]] * 2,
            "goal_new": {"target_xyz": [0.4, 0.0, 0.7], "radius_m": 0.14},
        }
        class _StubGrader:
            def observe(self, act, lbl, off):
                return {"action": list(act), "actor_path": [[0, 0, 0], [0.4, 0, 0.7]], "end_pos": [0.4, 0, 0.7]}
            def grade_bound(self, aid, act, goal, dual_rate=True):
                return {"pass_nom": True, "pass_verified": True, "rate_agreed": True, "score": {"endpoint_dist_m": 0.02}, "cold_verify_ms": 12.5}

        sess = StrictMethodSessionV6(world, _StubGrader(), "model_test", checkpoint_sha256="abc123")
        sess.phase1_setup()
        # Premature goal access MUST fail!
        with self.assertRaises(RuntimeError):
            sess.get_goal_if_revealed()

        row = {"actor_path": [[0, 0, 0], [0.4, 0, 0.7]], "end_pos": [0.4, 0, 0.7], "forbidden_hit": False, "obstacle_hit": False}
        sess.phase2_commit_pre_t4([copy.deepcopy(row) for _ in range(4)])
        sess.phase3_reveal_obs4()
        p4 = sess.phase4_commit_post_t4_and_reveal_goal([copy.deepcopy(row) for _ in range(4)])
        goal = sess.get_goal_if_revealed()
        self.assertEqual(goal["radius_m"], 0.14)

        tks = [
            make_v6_bound_ticket(session=sess, goal=goal, action_id=f"A{i:03d}", action=world["actions_64"][i], bound_bank_digest=p4["post_t4_digest"])
            for i in range(4)
        ]
        res = sess.phase5_grade_bound_tickets("orig64", tks[0], tks, budgets=(1, 2), cold_cache_ms=50.0, warm_revise_and_rank_ms=10.0)
        self.assertTrue(res["hits_by_budget"]["k1"])
        self.assertEqual(res["checkpoint_sha256"], "abc123")
        self.assertAlmostEqual(res["warm_plus_k1_ms"], 22.5, places=2)

        # Wrong bank digest MUST fail!
        bad_tk = dict(tks[0], bound_bank_digest="wrong")
        with self.assertRaises(ValueError):
            sess.phase5_grade_bound_tickets("orig64", bad_tk, [bad_tk] + tks[1:], budgets=(1,))

        # Speed gate MUST reject Path B when measured_warm_speedup < 3.0x!
        g_slow = evaluate_v6_decision_gate(
            unseen_mech_changed_gain_pp=0.0, unseen_union_gain_vs_strongest_pp=0.0,
            all_diff_vs_fast_analytic_pp=0.0, beats_small_dense_baseline=True,
            ordinary_gross_regressions=0, measured_warm_speedup_vs_fast_analytic=1.2,
        )
        self.assertEqual(g_slow["verdict"], "STOP_DO_NOT_SCALE")
        g_fast = evaluate_v6_decision_gate(
            unseen_mech_changed_gain_pp=0.0, unseen_union_gain_vs_strongest_pp=0.0,
            all_diff_vs_fast_analytic_pp=0.0, beats_small_dense_baseline=True,
            ordinary_gross_regressions=0, measured_warm_speedup_vs_fast_analytic=4.5,
        )
        self.assertEqual(g_fast["verdict"], "GO_PATH_B_MEASURED_SPEED_WIN")

    def test_3_crossed_v6_models_zero_init_domain_norm_and_observability(self) -> None:
        torch.manual_seed(0)
        cand = torch.randn(4, 168)
        nom_paths = torch.randn(4, 24, 3)
        hist = torch.randn(4, 24, 33)
        mask = torch.tensor([True, True, True, True])

        # Domain normalization scales residual/vel channels 10..15 by 1/MAX_RESIDUAL_M[domain]
        h_arm = normalize_history_tokens_for_domain(hist, "arm", domain_norm=True)
        h_tt = normalize_history_tokens_for_domain(hist, "tabletop", domain_norm=True)
        h_raw = normalize_history_tokens_for_domain(hist, "arm", domain_norm=False)
        self.assertTrue(torch.allclose(h_raw, hist))
        self.assertTrue(torch.allclose(h_arm[..., 10:16], hist[..., 10:16] / 0.45, atol=1e-5))
        self.assertTrue(torch.allclose(h_tt[..., 10:16], hist[..., 10:16] / 2.50, atol=1e-5))
        self.assertTrue(torch.allclose(h_arm[..., :10], hist[..., :10]))

        # All 4 crossed models: exact zero-output initialization & clean small-vs-5M parameter tiers
        expected_ranges = {
            ("dense", "small"): (350_000, 550_000),
            ("transformer", "small"): (350_000, 550_000),
            ("dense", "5m"): (5_000_000, 5_600_000),
            ("transformer", "5m"): (5_000_000, 5_600_000),
        }
        for (ek, sz), (lo, hi) in expected_ranges.items():
            m = CrossedRevisionModelV6(encoder_kind=ek, size_tier=sz, domain_norm=True).eval()
            tot = m.parameter_breakdown()["total"]
            self.assertTrue(lo <= tot <= hi, f"{ek}_{sz} params={tot} outside [{lo}, {hi}]")
            with torch.inference_mode():
                hc = m.encode_nominal_cache(cand)
                ec = m.encode_evidence(hist, mask, domain="arm")
                out = m.revise_from_cache(hc, ec, nom_paths, domain="arm")
                self.assertAlmostEqual(float(out["delta_p"].abs().max()), 0.0, places=6)

        # Quick observability audit confirming 100% visibility on every non-ordinary mechanism
        obs = audit_observability_v6(n_per_domain=16)
        for key, row in obs.items():
            self.assertEqual(row["max_demo_diff_mm"], 0.0, f"Demo leak on {key}: {row}")
            if not key.endswith(":ordinary"):
                self.assertEqual(row["revealed_on_t4"], row["total"], f"Unobservable Test 4 on {key}: {row}")


if __name__ == "__main__":
    unittest.main()
