"""Unit tests for the standalone `afterimage_sdk` drop-in library (ZERO PyTorch required)."""
import unittest
import numpy as np
from afterimage_sdk import (
    AfterimagePlanner, ActiveCalMonitor, BOCPDErasureMonitor, RuntimeEconomics,
    ACT_EARLY, ACT_DEFER, ACT_LOCK, REP_SEATED, REP_JAMMED, REP_UNREAD, wrap_inspector,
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


if __name__ == "__main__":
    unittest.main()
