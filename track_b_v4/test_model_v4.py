"""Unit tests for the ~5M EvidenceRevisionWorldModel (zero-init parity, boundedness, public-only contract)."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from .model_v4 import (
    CheapDenseLateBaseline,
    EvidenceRevisionWorldModel,
    HORIZON,
    extract_candidate_tokens,
    extract_history_tokens,
)


class EvidenceRevisionModelTests(unittest.TestCase):
    def _dummy_world(self, domain: str = "tabletop") -> dict:
        if domain == "tabletop":
            return {
                "domain": "tabletop",
                "floor_friction": 0.22,
                "gravity": 9.81,
                "items": [{"name": "ActorObj", "kind": "Box", "mass": 1.0, "friction": 0.22}],
                "forbidden_zone": {"cx": 3.0, "cz": -1.5, "hx": 0.34, "hz": 0.34},
            }
        return {
            "domain": "arm", "l1": 0.42, "l2": 0.36, "m1": 0.80, "m2": 0.54,
            "seconds": 0.38, "kp": [34.0, 38.0, 28.0], "obstacle": [0.48, 0.32, 0.52, 0.046],
            "forbidden_zone": [0.55, -0.34, 0.54, 0.07],
        }

    def test_1_parameter_budget_around_5m_and_untrained_flag(self) -> None:
        m = EvidenceRevisionWorldModel()
        self.assertFalse(m.is_trained)
        bd = m.parameter_breakdown()
        self.assertGreater(bd["total"], 4_000_000)
        self.assertLess(bd["total"], 6_500_000)
        cheap = CheapDenseLateBaseline()
        self.assertLess(cheap.param_count(), 600_000)

    def test_2_zero_output_init_exact_nominal_parity_and_bounded_residuals(self) -> None:
        m = EvidenceRevisionWorldModel().eval()
        w = self._dummy_world("tabletop")
        acts = [[3.5, 0.0, 1.2], [4.5, 0.0, -1.0]]
        nom_rows = [
            {"actor_path": [[0.0, 0.16, 0.0], [3.0, 0.16, 1.0]], "contacts": [], "min_obstacle_clearance_m": 1.2, "min_forbidden_clearance_m": 1.5},
            {"actor_path": [[0.0, 0.16, 0.0], [4.0, 0.16, -0.8]], "contacts": [], "min_obstacle_clearance_m": 0.9, "min_forbidden_clearance_m": 0.5},
        ]
        obs = [{"action": [4.5, 0.0, 1.5], "actor_path": [[0.0, 0.16, 0.0], [2.1, 0.16, 0.7]]}]
        obs_nom = [{"actor_path": [[0.0, 0.16, 0.0], [4.2, 0.16, 1.4]]}]

        ct, np_paths = extract_candidate_tokens(w, acts, nom_rows)
        ht, hm = extract_history_tokens(w, obs, obs_nom)
        with torch.inference_mode():
            hc = m.encode_nominal_cache(torch.from_numpy(ct))
            ec = m.encode_evidence(torch.from_numpy(ht), torch.from_numpy(hm))
            out = m.revise_from_cache(hc, ec, torch.from_numpy(np_paths), domain="tabletop")
            max_err = float(torch.max(torch.abs(out["revised_paths"] - torch.from_numpy(np_paths))))
            self.assertEqual(max_err, 0.0, "Untrained zero-init model must match nominal paths exactly!")

            # Even with huge random weights on delta_out, residuals MUST remain strictly bounded!
            with torch.no_grad():
                m.revision_head.delta_out.weight.fill_(10.0)
                m.revision_head.delta_out.bias.fill_(10.0)
            out_b = m.revise_from_cache(hc, ec, torch.from_numpy(np_paths), domain="arm")
            self.assertLessEqual(float(torch.max(torch.abs(out_b["delta_p"]))), 0.45 + 1e-5)

    def test_3_public_only_contract_rejects_privileged_and_goal_inputs(self) -> None:
        base = self._dummy_world("tabletop")
        for bad_key in ("hidden_mechanism", "world_id", "pair_id", "twin_slot", "goal_new", "target_xz"):
            bad = dict(base)
            bad[bad_key] = "LEAK"
            with self.assertRaises(ValueError):
                extract_candidate_tokens(bad, [[3.0, 0.0, 1.0]], [{"actor_path": [[0, 0, 0], [1, 0, 1]]}])

    def test_4_observation_controls_no_fourth_and_shuffled_order_invariance(self) -> None:
        m = EvidenceRevisionWorldModel().eval()
        w = self._dummy_world("arm")
        obs = [
            {"action": [0.1, -0.3, -0.3, 0.4], "actor_path": [[0.5, 0.0, 0.8], [0.55, 0.05, 0.82]]},
            {"action": [0.8, -0.8, -0.7, 1.8], "actor_path": [[0.5, 0.0, 0.8], [0.60, 0.30, 0.90]]},
        ]
        obs_nom = [
            {"actor_path": [[0.5, 0.0, 0.8], [0.55, 0.05, 0.82]]},
            {"actor_path": [[0.5, 0.0, 0.8], [0.68, 0.42, 0.99]]},
        ]
        # Empty / no-fourth works cleanly
        ht0, hm0 = extract_history_tokens(w, [], [])
        with torch.inference_mode():
            e0 = m.encode_evidence(torch.from_numpy(ht0), torch.from_numpy(hm0))
            self.assertEqual(float(torch.max(torch.abs(e0))), 0.0)
            # Permutation invariance: shuffling observation order gives identical context embedding!
            ht_a, hm_a = extract_history_tokens(w, obs, obs_nom)
            ht_b, hm_b = extract_history_tokens(w, obs[::-1], obs_nom[::-1])
            ea = m.encode_evidence(torch.from_numpy(ht_a), torch.from_numpy(hm_a))
            eb = m.encode_evidence(torch.from_numpy(ht_b), torch.from_numpy(hm_b))
            self.assertLess(float(torch.max(torch.abs(ea - eb))), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
