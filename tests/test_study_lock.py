import unittest
from unittest.mock import patch

from scripts.study_lock import validate_rows, validate_run, digest
from afterimage.contamination import run_episode
from afterimage.environment import Action
from test_contamination import tiny, SHAPE


class HandoffChecks(unittest.TestCase):
    def test_partial_recontact_receives_outbound_turn(self):
        episode = run_episode(tiny(), 400001, 5, blind=2, recontact=1, shape=SHAPE)
        trace = episode["trace"]
        self.assertEqual(trace[-3], ("action", int(Action.RIGHT)))
        self.assertEqual(trace[-2][0], "observation")
        self.assertEqual(len(trace[-2][2]), 64)
        self.assertEqual(trace[-1], ("action", int(Action.LEFT)))

    def test_lock_requires_checkpoint_and_registered_cohort(self):
        lock = {"cohorts": {"A": {"seed_start": 10, "n_worlds": 1}},
                "checkpoint_sha256": {"seed-1": "abc"}, "blind_steps": 12, "probe_worlds": 150}
        run = dict(checkpoint_sha256="abc", dev_base=10, worlds=1, probe_worlds=150,
                   blind_steps=12, persistence=0, probe_mode="mixed")
        validate_run(lock, "A", 1, 0, run)
        for field, value in [("checkpoint_sha256", "wrong"), ("dev_base", 11), ("persistence", .9)]:
            with self.assertRaises(ValueError):
                validate_run(lock, "A", 1, 0, dict(run, **{field: value}))

    def test_duplicate_or_mismatched_records_are_rejected(self):
        group = dict(seed_start=10, n_worlds=1, map_fingerprint_sha256=digest(b'["test"]'))
        rows = [dict(seed=10, recontact=k, fingerprint="test", same_real_inputs=True)
                for k in ("direct", "partial", "indirect", "none")]
        with patch("scripts.study_lock.fingerprint", return_value="test"):
            validate_rows(rows, group)
            for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], same_real_inputs=False), *rows[1:]]):
                with self.assertRaises(ValueError):
                    validate_rows(bad, group)
