"""Pure-NumPy unit tests for PRI-WM causal 3-way reversal simulator (`verifiable_exec/pri_env.py`)."""
from __future__ import annotations

import unittest
import numpy as np

from verifiable_exec.pri_env import (
    COVER_HIDES, COVER_REVEALS, COVER_NEUTRAL, COVER_TYPES,
    SOCKET_BRASS, EMPTY, SEATED, JAMMED,
    ECON_DEFAULT, PRIState,
    generate_pri_kit, get_pri_split_kits, pri_step, pri_apply_interruption_jolt, render_pri_rgb,
)


class TestPRIEnv(unittest.TestCase):
    def test_splits_disjoint_and_unfamiliar_indicators_held_out(self):
        tr = get_pri_split_kits("train")
        va = get_pri_split_kits("val")
        te = get_pri_split_kits("test")
        self.assertEqual(len(tr), 160)
        self.assertEqual(len(va), 48)
        self.assertEqual(len(te), 72)
        ids_tr, ids_va, ids_te = {k.kit_id for k in tr}, {k.kit_id for k in va}, {k.kit_id for k in te}
        self.assertTrue(ids_tr.isdisjoint(ids_va) and ids_tr.isdisjoint(ids_te) and ids_va.isdisjoint(ids_te))
        # Zero unfamiliar indicator layouts in train; 50% of cover_reveals in val & test are unfamiliar!
        self.assertEqual(sum(k.unfamiliar_indicator for k in tr), 0)
        rev_te = [k for k in te if k.cover_type == COVER_REVEALS]
        self.assertEqual(len(rev_te), 24)
        self.assertEqual(sum(k.unfamiliar_indicator for k in rev_te), 12)

    def test_causal_byte_identical_reversal_physics(self):
        """Exact byte-for-byte pixel proof for hide / reveal / neutral cover types (including unfamiliar indicators)."""
        for ctype in COVER_TYPES:
            for split_n in ("train", "test"):
                kits = [k for k in get_pri_split_kits(split_n) if k.cover_type == ctype]
                for kit in kits[:6]:
                    s_open_ok = PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=False)
                    s_open_jm = PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=False)
                    d_open = int(np.abs(render_pri_rgb(kit, s_open_ok).astype(int) - render_pri_rgb(kit, s_open_jm).astype(int)).sum())

                    s_cls_ok = PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=True)
                    s_cls_jm = PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=True)
                    d_cls = int(np.abs(render_pri_rgb(kit, s_cls_ok).astype(int) - render_pri_rgb(kit, s_cls_jm).astype(int)).sum())

                    if ctype == COVER_HIDES:
                        self.assertGreater(d_open, 0)
                        self.assertEqual(d_cls, 0)
                    elif ctype == COVER_REVEALS:
                        self.assertEqual(d_open, 0)
                        self.assertGreater(d_cls, 0)
                    else:
                        self.assertGreater(d_open, 0)
                        self.assertGreater(d_cls, 0)

    def test_mechanical_lock_independent_of_log_and_jolt(self):
        """Mechanical lock stays immune to post-close jolt even when command log is wiped (`log_mode='none'`)."""
        kit = generate_pri_kit(70000, split_name="test", force_cover_type=COVER_HIDES, force_bay0_socket=SOCKET_BRASS)
        rng = np.random.default_rng(123)
        st = PRIState(bay_status=[SEATED, SEATED, EMPTY], bay_locked=[True, False, False], cover_closed=True, step_count=3)
        # Repeat jolt 100 times with log_mode="none": locked Bay 0 NEVER slips; unlocked Bay 1 can slip!
        slips_b0, slips_b1 = 0, 0
        for _ in range(100):
            sj = pri_apply_interruption_jolt(kit, st, rng, log_mode="none", post_close_jolt=True)
            self.assertEqual(sj.action_log, [])
            slips_b0 += int(sj.bay_status[0] == JAMMED)
            slips_b1 += int(sj.bay_status[1] == JAMMED)
        self.assertEqual(slips_b0, 0)

        # Conversely, when post_close_jolt=False, unlocked seated Bay 0 NEVER slips (valid pre-close record!)
        st_un = PRIState(bay_status=[SEATED, SEATED, EMPTY], bay_locked=[False, False, False], cover_closed=True, step_count=3)
        for _ in range(50):
            sj = pri_apply_interruption_jolt(kit, st_un, rng, log_mode="actions", post_close_jolt=False)
            self.assertEqual(sj.bay_status[0], SEATED)


if __name__ == "__main__":
    unittest.main()
