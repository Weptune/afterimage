"""Unit tests for the standalone `afterimage_sdk` drop-in library (ZERO PyTorch required)."""
import unittest
import numpy as np
from afterimage_sdk import (
    AfterimagePlanner, ActiveCalMonitor, BOCPDErasureMonitor, RuntimeEconomics,
    ACT_EARLY, ACT_DEFER, ACT_LOCK, REP_SEATED, REP_JAMMED, REP_UNREAD, wrap_inspector,
    DOptimalProber, LaplaceMAPAdapter, LifelongSwapMonitor,
)


class TestAfterimageSDK(unittest.TestCase):
    def test_causal_work_order_reversal_and_zero_shot_shifts(self):
        ch_vis = np.array([[0.99, 0.01, 0.00], [0.01, 0.99, 0.00]])
        ch_hid = np.array([[0.02, 0.02, 0.96], [0.02, 0.02, 0.96]])

        # 1. Cover hides when closed -> DEFER under default economics
        order_h, _ = AfterimagePlanner(RuntimeEconomics(defect_cost=18.0, camera_online=True)).choose_work_order(
            [0.34], lambda o, i: ch_hid if o[0] == ACT_EARLY else ch_vis, lambda o, i: o[0] == ACT_EARLY
        )
        self.assertEqual(order_h, (ACT_DEFER,))

        # 2. Cover reveals when closed -> EARLY under IDENTICAL economics
        order_r, _ = AfterimagePlanner(RuntimeEconomics(defect_cost=18.0, camera_online=True)).choose_work_order(
            [0.34], lambda o, i: ch_vis if o[0] == ACT_EARLY else ch_hid, lambda o, i: o[0] == ACT_EARLY
        )
        self.assertEqual(order_r, (ACT_EARLY,))

        # 3. Camera offline -> switches zero-shot to mechanical LOCK
        order_off, _ = AfterimagePlanner(RuntimeEconomics(defect_cost=18.0, camera_online=False)).choose_work_order(
            [0.34], lambda o, i: ch_vis, lambda o, i: o[0] == ACT_EARLY
        )
        self.assertEqual(order_off, (ACT_LOCK,))

    def test_bocpd_fast_smudge_detection_and_silent_audit(self):
        mon = BOCPDErasureMonitor(hazard=0.08)
        for _ in range(8):
            mon.update(False)
        self.assertLess(mon.erase_rate(), 0.08)
        for _ in range(3):
            mon.update(True)
        self.assertGreater(mon.erase_rate(), 0.50)

        cal = ActiveCalMonitor(n_slots=1)
        cid_clean = cal.get_cluster(np.array([0.1, 0.1]))
        self.assertTrue(cal.should_audit(cid_clean, 0.95))
        cal.record_physical_audit(cid_clean, REP_JAMMED)
        self.assertFalse(cal.should_audit(cid_clean, 0.95))

        cid_ood = cal.get_cluster(np.array([0.9, 0.9]))
        cal.record_physical_audit(cid_ood, REP_UNREAD)
        ch = cal.calibrate_channel(np.array([[0.99, 0.01, 0.0], [0.01, 0.99, 0.0]]), slot=0, cid=cid_ood)
        self.assertLess(ch[1, 1], 0.10)

    def test_wrap_inspector_thresholding(self):
        obs = wrap_inspector(lambda x: np.array([[0.92, 0.08], [0.55, 0.45], [0.05, 0.95]]), tau_readable=0.78)
        reps = obs(np.zeros((3, 4, 4, 3)))
        self.assertEqual(reps.tolist(), [REP_SEATED, REP_UNREAD, REP_JAMMED])

    def test_doptimal_prober_covers_orthogonal_axes(self):
        # 4 duplicated front probes + 1 profile + 1 shadow + 1 red-bg -> D-Opt should pick all 4 distinct axes!
        pool = np.array([
            [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0],
            [1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 0, 0],
        ], dtype=np.float64)
        idx = DOptimalProber(reg=0.2).select(pool, k=4)
        self.assertEqual(len(idx), 4)
        # Must include the unique axes 4 and 5 (not just duplicates 0..3!)
        self.assertIn(4, idx)
        self.assertIn(5, idx)

    def test_laplace_map_inspector_swap_and_pessimism(self):
        # Features: [bias, is_front, is_profile, in_shadow]
        X_probes = np.array([
            [1, 1, 0, 0], [1, 1, 0, 0],  # front clear
            [1, 1, 0, 1], [1, 1, 0, 1],  # front shadowed
            [1, 0, 1, 0], [1, 0, 1, 0],  # side profile clear
            [1, 0, 0, 0], [1, 0, 0, 0],  # occluded
        ], dtype=np.float64)
        # Inspector A (LDR front): reads front clear (0,1), fails in shadow (2,2) and profile (2,2)
        reps_A = np.array([[0, 1], [0, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]])
        # Inspector B (Profile): reads side profile (0,1), fails front (2,2)
        reps_B = np.array([[2, 2], [2, 2], [2, 2], [2, 2], [0, 1], [0, 1], [2, 2], [2, 2]])

        ad = LaplaceMAPAdapter(l2_prior=0.5, beta_pessimism=0.6)
        hA = ad.fit(X_probes, reps_A)
        hB = ad.fit(X_probes, reps_B)

        cands = np.array([[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 0]], dtype=np.float64)
        rA = ad.pessimistic_post_risk(cands, [hA])
        rB = ad.pessimistic_post_risk(cands, [hB])
        # Inspector A prefers front clear (idx 0) over shadowed (idx 1) and profile (idx 2)
        self.assertEqual(int(np.argmin(rA)), 0)
        self.assertLess(rA[0], rA[1])
        # Inspector B reverses completely to side profile (idx 2)!
        self.assertEqual(int(np.argmin(rB)), 2)

        # Verify epistemic pessimism strictly increases estimated risk compared to beta=0
        ad_pt = LaplaceMAPAdapter(l2_prior=0.5, beta_pessimism=0.0)
        self.assertTrue(np.all(rA > ad_pt.pessimistic_post_risk(cands, [hA])))

    def test_lifelong_swap_monitor_detects_all_three_silent_shifts(self):
        # 1. Clean stream (75% SEATED, 25% JAMMED) -> zero false alarms over 24 episodes
        mon = LifelongSwapMonitor(hazard_per_branch=0.01, trigger_threshold=0.80)
        for i in range(24):
            rep = REP_JAMMED if (i % 4 == 3) else REP_SEATED
            _, trig = mon.update(rep, expected_p_seated=0.75)
            self.assertFalse(trig)

        # 2. Silent swap to UNREADABLE spike -> triggers within 3 episodes
        triggered = False
        for _ in range(4):
            _, trig = mon.update(REP_UNREAD, expected_p_seated=0.75)
            if trig:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertEqual(mon.dominant_mode(), "unread_spike")

        # 3. Silent swap to false-JAMMED rework storm -> triggers within 6 episodes
        mon.reset()
        mon._cooldown = 0
        triggered = False
        for _ in range(7):
            _, trig = mon.update(REP_JAMMED, expected_p_seated=0.75)
            if trig:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertEqual(mon.dominant_mode(), "rework_storm")

        # 4. Silent swap to overconfident blind-SEATED hallucination -> triggers within 16 episodes!
        mon.reset()
        mon._cooldown = 0
        triggered = False
        for _ in range(18):
            _, trig = mon.update(REP_SEATED, expected_p_seated=0.75)
            if trig:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertEqual(mon.dominant_mode(), "blind_seated")


if __name__ == "__main__":
    unittest.main()
