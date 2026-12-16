"""Pure-NumPy + PIL unit tests for Afterimage-VE (Verifiable Execution Under Interruption)."""
from __future__ import annotations

import unittest
import numpy as np

from verifiable_exec.env import (
    SPLIT_RANGES, ARCHETYPES, ARCH_FLAT_OPAQUE, ARCH_STACKED_NOTCHED, ARCH_STACKED_OPAQUE,
    EMPTY, SEATED, JAMMED, POPPED, MODE_FAST, MODE_WITNESS,
    ACT_FINISH, ACT_ESCALATE,
    generate_kit, get_split_kits, AssemblyState, legal_actions, step_env,
)
from verifiable_exec.render import render_state_rgb, corrupt_camera_rgb


class TestVerifiableExec(unittest.TestCase):
    def test_splits_strictly_disjoint(self):
        tr = {k.kit_id for k in get_split_kits("train")}
        va = {k.kit_id for k in get_split_kits("val")}
        te = {k.kit_id for k in get_split_kits("test")}
        self.assertEqual(len(tr), 160)
        self.assertEqual(len(va), 40)
        self.assertEqual(len(te), 60)
        self.assertTrue(tr.isdisjoint(va))
        self.assertTrue(tr.isdisjoint(te))
        self.assertTrue(va.isdisjoint(te))

    def test_exact_byte_identical_occlusion(self):
        """Closed opaque covers (and closed notched covers with seat_fast) MUST produce
        100.0% byte-for-byte identical RGB pixels for SEATED vs JAMMED hidden bays."""
        for arch in ARCHETYPES:
            kit = generate_kit(30010, force_archetype=arch)
            s_ok = AssemblyState(bay_status=[SEATED, SEATED, SEATED],
                                 bay_mode=[MODE_FAST, MODE_FAST, MODE_FAST], cover_closed=[True, False])
            s_jm = AssemblyState(bay_status=[JAMMED, SEATED, SEATED],
                                 bay_mode=[MODE_FAST, MODE_FAST, MODE_FAST], cover_closed=[True, False])
            im_ok = render_state_rgb(kit, s_ok)
            im_jm = render_state_rgb(kit, s_jm)
            self.assertEqual(int(np.abs(im_ok.astype(int) - im_jm.astype(int)).sum()), 0,
                             f"{arch} leaked hidden seat_fast status through closed cover!")

            # Witness mode through closed cover: visible ONLY on stacked_notched!
            w_ok = AssemblyState(bay_status=[SEATED, SEATED, SEATED],
                                 bay_mode=[MODE_WITNESS, MODE_FAST, MODE_FAST], cover_closed=[True, False])
            w_jm = AssemblyState(bay_status=[JAMMED, SEATED, SEATED],
                                 bay_mode=[MODE_WITNESS, MODE_FAST, MODE_FAST], cover_closed=[True, False])
            diff_w = int(np.abs(render_state_rgb(kit, w_ok).astype(int) - render_state_rgb(kit, w_jm).astype(int)).sum())
            if arch == ARCH_STACKED_NOTCHED:
                self.assertGreater(diff_w, 0)
            else:
                self.assertEqual(diff_w, 0)

    def test_stacked_dependency_enforced(self):
        """On stacked kits, Bay 2 cannot be seated until Cover 0 is closed, and reopening Cover 0
        forces unmounting Bay 2."""
        rng = np.random.default_rng(7)
        for arch in (ARCH_STACKED_NOTCHED, ARCH_STACKED_OPAQUE):
            kit = generate_kit(20001, force_archetype=arch)
            st = AssemblyState()
            leg0 = legal_actions(kit, st)
            self.assertNotIn(2, leg0)   # seat_fast(2) blocked
            self.assertNotIn(5, leg0)   # seat_witness(2) blocked
            st, _, _ = step_env(kit, st, 0, rng)   # seat_fast(0)
            st, _, _ = step_env(kit, st, 12, rng)  # close_cover(0)
            self.assertIn(2, legal_actions(kit, st))
            st, _, _ = step_env(kit, st, 2, rng)   # seat_fast(2) on top of Cover 0
            self.assertNotEqual(st.bay_status[2], EMPTY)
            st, r_reop, _ = step_env(kit, st, 14, rng)  # reopen_cover(0) -> unmounts Bay 2!
            self.assertEqual(st.bay_status[2], EMPTY)
            self.assertFalse(st.cover_closed[0])
            self.assertLess(r_reop, -4.0)  # paid reopen (2.80) + unmount (1.80)

    def test_stale_frame_noise_parity(self):
        """Replayed opening frame with matched fresh noise has zero exact pixel equality."""
        kit = generate_kit(30002)
        raw0 = render_state_rgb(kit, AssemblyState())
        rng = np.random.default_rng(99)
        a = corrupt_camera_rgb(raw0, "noisy_dim", rng)
        b = corrupt_camera_rgb(raw0, "noisy_dim", rng)
        self.assertFalse(np.array_equal(a, b))
        self.assertGreater(float(np.abs(a.astype(float) - b.astype(float)).mean()), 8.0)


if __name__ == "__main__":
    unittest.main()
