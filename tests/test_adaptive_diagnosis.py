"""Unit tests for the independent adaptive-diagnosis reference enumerator."""
import json
from pathlib import Path
import unittest
import numpy as np

from scripts.adaptive_diagnosis_ref import (
    STANDARD_RATES,
    STANDARD_COSTS,
    evaluate_policy_exact,
    evaluate_fixed_sequence_exact,
    make_hmm_policy_and_predictor,
    make_exact_bayes_predictor,
    informed_adaptive_optimum,
    informed_fixed_optimum,
    independent_replay_exact,
    fixed_randomized_frontier_risk,
    monte_carlo_check,
)

UNNAMED = Path("docs/evidence/unnamed-states")


class TestAdaptiveDiagnosisRef(unittest.TestCase):
    def test_reproduces_published_unnamed_sequence_numbers(self):
        saved = json.loads((UNNAMED / "summary.json").read_text(encoding="utf-8"))["sequences"]
        rates4 = STANDARD_RATES[:4]
        prior4 = np.full(4, 0.25)

        opt_fix = informed_fixed_optimum(rates4, prior4, max_steps=3)
        opt_adp = informed_adaptive_optimum(rates4, prior4, max_steps=3)
        self.assertLessEqual(opt_adp["total_risk"], opt_fix["total_risk"])

        # Restricted stalled-vs-stale tie
        rates2 = STANDARD_RATES[2:4]
        prior2 = np.array([0.5, 0.5])
        opt_fix2 = informed_fixed_optimum(rates2, prior2, max_steps=3)
        opt_adp2 = informed_adaptive_optimum(rates2, prior2, max_steps=3)
        self.assertAlmostEqual(opt_fix2["total_risk"], opt_adp2["total_risk"], places=12)

        for idx in (0, 1):
            rec = saved[str(idx)]["balanced"]
            self.assertAlmostEqual(opt_fix["total_risk"], rec["ideal_fixed"], places=12)
            self.assertAlmostEqual(opt_adp["total_risk"], rec["ideal_adaptive"], places=12)
            self.assertAlmostEqual(opt_fix2["total_risk"], saved[str(idx)]["silent"]["ideal_fixed"], places=12)
            self.assertAlmostEqual(opt_adp2["total_risk"], saved[str(idx)]["silent"]["ideal_adaptive"], places=12)

            with np.load(UNNAMED / f"fit-light-{idx}.npz") as f:
                k = int(f["selected"])
                model = (f[f"init{k}"], f[f"trans{k}"], f[f"move{k}"])
            pol, pred, _ = make_hmm_policy_and_predictor(*model)

            adp = evaluate_policy_exact(rates4, prior4, pol, pred, max_steps=3)
            rep = independent_replay_exact(rates4, prior4, adp, pred)
            flash3 = evaluate_fixed_sequence_exact(rates4, prior4, (8, 8, 8), pred)
            best_fixed = evaluate_fixed_sequence_exact(rates4, prior4, rec["triple"], pred)

            self.assertAlmostEqual(adp["total_risk"], rec["adaptive"], places=12)
            self.assertAlmostEqual(rep["total_risk"], rec["replay"], places=12)
            self.assertAlmostEqual(flash3["total_risk"], rec["flash_only"], places=12)
            self.assertAlmostEqual(best_fixed["total_risk"], rec["best"], places=12)
            self.assertAlmostEqual(adp["mean_fee"], rec["fee"], places=12)
            self.assertAlmostEqual(best_fixed["mean_fee"], rec["best_fee"], places=12)
            self.assertAlmostEqual(
                adp["excess_risk"] + adp["irred_risk"], adp["total_risk"], places=12
            )

    def test_one_action_analytical_toy(self):
        # 2 states, 1 action: state 0 emits 1 w.p. 0.2, state 1 emits 1 w.p. 0.8.
        # Prior = (0.5, 0.5), 1 step.
        # Observing y=1 (prob 0.5) -> posterior (0.2, 0.8) -> forecast q1 = 0.2*0.2 + 0.8*0.8 = 0.68
        # Observing y=0 (prob 0.5) -> posterior (0.8, 0.2) -> forecast q0 = 0.8*0.2 + 0.2*0.8 = 0.32
        # Irreducible = 0.5*(0.2*0.8) + 0.5*(0.8*0.2) = 0.16
        # Posterior predictive risk = E[q*(1-q)] = 0.68*0.32 = 0.2176
        # Excess risk = 0.2176 - 0.16 = 0.0576
        rates = np.array([[0.2], [0.8]])
        prior = np.array([0.5, 0.5])
        opt_fix = informed_fixed_optimum(rates, prior, max_steps=1, costs=np.array([0.1]))
        opt_adp = informed_adaptive_optimum(rates, prior, max_steps=1, costs=np.array([0.1]))
        self.assertAlmostEqual(opt_fix["total_risk"], 0.2176, places=12)
        self.assertAlmostEqual(opt_adp["total_risk"], 0.2176, places=12)
        self.assertAlmostEqual(opt_adp["irred_risk"], 0.16, places=12)
        self.assertAlmostEqual(opt_adp["excess_risk"], 0.0576, places=12)

    def test_unidentifiable_causes_capped_and_zero_adaptive_gap(self):
        # Stale camera vs shared power loss: identical 0 emissions for all 9 actions.
        rates_unid = STANDARD_RATES[3:5]
        prior = np.array([0.5, 0.5])
        opt_fix = informed_fixed_optimum(rates_unid, prior, max_steps=3)
        opt_adp = informed_adaptive_optimum(rates_unid, prior, max_steps=3)
        self.assertAlmostEqual(opt_fix["total_risk"], 0.0, places=12)
        self.assertAlmostEqual(opt_adp["total_risk"], 0.0, places=12)

        # Also test non-zero identical noisy emissions: adaptive cannot beat fixed,
        # and posterior over the two causes stays identically 0.5/0.5 on every branch.
        rates_noisy = np.array([[0.3, 0.7], [0.3, 0.7]])
        pred_fn, post_fn = make_exact_bayes_predictor(rates_noisy, prior)
        opt_f2 = informed_fixed_optimum(rates_noisy, prior, max_steps=3, costs=np.array([0.1, 0.1]))
        opt_a2 = informed_adaptive_optimum(rates_noisy, prior, max_steps=3, costs=np.array([0.1, 0.1]))
        self.assertAlmostEqual(opt_f2["total_risk"], opt_a2["total_risk"], places=12)
        self.assertAlmostEqual(opt_a2["excess_risk"], 0.0, places=12)
        for rec in opt_a2["records"]:
            hist = tuple(zip(rec.actions, rec.bits))
            np.testing.assert_allclose(post_fn(hist), np.array([0.5, 0.5]), atol=1e-12)

    def test_adaptive_never_worse_than_fixed_and_frontier_monotonic(self):
        rng = np.random.default_rng(12345)
        rates4 = STANDARD_RATES[:4]
        for _ in range(8):
            prior = rng.dirichlet(np.ones(4))
            for budget_cap in (None, 0.51):
                for fee_w in (0.0, 0.05):
                    allow_short = (budget_cap is not None) or (fee_w > 0.0)
                    opt_fix = informed_fixed_optimum(
                        rates4, prior, max_steps=3,
                        budget_cap=budget_cap, fee_weight=fee_w, allow_shorter=allow_short,
                    )
                    opt_adp = informed_adaptive_optimum(
                        rates4, prior, max_steps=3,
                        budget_cap=budget_cap, fee_weight=fee_w, allow_stop=allow_short,
                    )
                    self.assertLessEqual(opt_adp["objective"], opt_fix["objective"] + 1e-12)

        # Lower convex hull check on balanced 4-condition problem
        prior4 = np.full(4, 0.25)
        opt_fix = informed_fixed_optimum(rates4, prior4, max_steps=3, allow_shorter=True)
        r_low = fixed_randomized_frontier_risk(opt_fix["frontier_points"], 0.397)
        r_high = fixed_randomized_frontier_risk(opt_fix["frontier_points"], 0.72)
        self.assertGreaterEqual(r_low, r_high - 1e-12)
        self.assertAlmostEqual(r_high, opt_fix["total_risk"], places=12)

    def test_monte_carlo_matches_exact_enumeration(self):
        rates4 = STANDARD_RATES[:4]
        prior4 = np.full(4, 0.25)
        with np.load(UNNAMED / "fit-light-0.npz") as f:
            k = int(f["selected"])
            model = (f[f"init{k}"], f[f"trans{k}"], f[f"move{k}"])
        pol, pred, _ = make_hmm_policy_and_predictor(*model)
        exact = evaluate_policy_exact(rates4, prior4, pol, pred, max_steps=3)
        mc = monte_carlo_check(rates4, prior4, pol, pred, n_trials=80_000, max_steps=3, seed=20261215)
        self.assertLess(abs(mc["mean_mse"] - exact["total_risk"]), 3.5 * mc["se_mse"])
        self.assertLess(abs(mc["mean_fee"] - exact["mean_fee"]), 3.5 * mc["se_fee"])

    def test_archived_milestones_reproduce_without_pytorch(self):
        from scripts.check_adaptive_diagnosis import (
            verify_m1, verify_m2, verify_m3, verify_m3b, verify_m4, verify_m5, verify_m6
        )
        verify_m1()
        verify_m2()
        verify_m3()
        verify_m3b()
        verify_m4()
        verify_m5()
        verify_m6()


if __name__ == "__main__":
    unittest.main()
