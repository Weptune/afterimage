import unittest

import numpy as np

from afterimage.door_sequences import (ARMS, CASES, Case, QUERIES, TIMINGS, TURN, build,
                                       libraries, nearest_status, query_candidates, read_status,
                                       scene_range)
from scripts.door_sequence_controls import (DEV_START, check_pairs, consistent, decode_shape,
                                            read_ink)


class DoorSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, library = libraries()
        cls.scene = scene_range(DEV_START, 6, library)[5]
        cls.episodes = {case: {q: build(cls.scene, case, q) for q in QUERIES} for case in CASES}

    def test_design_is_balanced_and_actions_carry_no_answer(self):
        self.assertEqual(len(CASES), 64)
        hidden = [c.prior[c.hidden] for c in CASES]
        returned = [c.returned for c in CASES]
        seen = [c.seen_status for c in CASES]
        self.assertEqual(np.mean(hidden), 0.5)
        self.assertEqual(np.mean(returned), 0.5)
        # The seen status is independent of which door returned.
        for x in range(2):
            self.assertEqual(np.mean([s for s, r in zip(seen, returned) if r == x]), 0.5)
        for q in QUERIES:
            actions = {self.episodes[c][q].actions.tobytes() for c in CASES}
            self.assertEqual(len(actions), 1)
        for timing in TIMINGS:
            self.assertLessEqual(sum(timing) + 2 * TURN, 16)

    def test_dark_frames_never_reach_the_learner(self):
        ep = self.episodes[CASES[0]]["hidden"]
        self.assertFalse(ep.visible[self.scene.pre_wait + TURN + 1])
        self.assertTrue(ep.visible[self.scene.return_index])
        self.assertFalse(ep.visible[self.scene.query_index])
        self.assertTrue(np.all(ep.inputs[~ep.visible] == 0))
        self.assertTrue(np.array_equal(ep.inputs[ep.visible], ep.targets[ep.visible]))

    def test_both_paired_families_hold_exactly(self):
        rows = check_pairs(self.scene, self.episodes)
        swap = [r for r in rows if r["family"] == "sign_swap"]
        flip = [r for r in rows if r["family"] == "history_flip"]
        self.assertEqual(len(swap), 32)
        self.assertEqual(len(flip), 32)
        self.assertTrue(all(r["return_pixels_changed"] > 0 for r in swap if r["arm"] != "fully_hidden"))
        self.assertTrue(all(r["return_pixels_changed"] == 0 for r in swap if r["arm"] == "fully_hidden"))
        self.assertEqual(sum(r["divergent"] for r in swap), 16)

    def test_sign_swap_pair_changes_only_the_hidden_target(self):
        prior = (0, 1)
        a = self.episodes[Case(prior, 0, 0, "repainted")]
        b = self.episodes[Case(prior, 1, 1, "repainted")]
        q = self.scene.query_index
        self.assertNotEqual(a["hidden"].answer, b["hidden"].answer)
        self.assertEqual(a["visible"].answer, b["visible"].answer)
        self.assertTrue(np.array_equal(a["hidden"].inputs[:self.scene.pre_wait + TURN + 1],
                                       b["hidden"].inputs[:self.scene.pre_wait + TURN + 1]))
        self.assertFalse(np.array_equal(a["hidden"].targets[q], b["hidden"].targets[q]))

    def test_readers_candidates_and_oracle(self):
        for case in CASES:
            for q in QUERIES:
                ep = self.episodes[case][q]
                cand = query_candidates(ep)
                self.assertEqual(read_status(ep.query_frame), ep.answer)
                self.assertEqual(nearest_status(ep.query_frame, cand["status"])[0], ep.answer)
                self.assertTrue(np.array_equal(cand["correct"], ep.query_frame))
            ep = self.episodes[case]["hidden"]
            p = self.scene.pre_wait
            shapes = [decode_shape(*read_ink(ep.inputs[p + TURN * b], self.scene, ep.poses[p + TURN * b], b))
                      for b in range(2)]
            self.assertEqual(tuple(shapes), self.scene.shapes)
            obs = read_ink(ep.inputs[self.scene.return_index], self.scene, ep.poses[self.scene.return_index], 1)
            fits = [consistent(s, *obs) for s in shapes]
            self.assertTrue(fits[case.returned])
            if case.arm == "fully_hidden":
                self.assertEqual(fits, [True, True])
            if case.arm in ("stable",):
                self.assertFalse(fits[case.hidden])


class DoorWorldModelTests(unittest.TestCase):
    def test_variants_share_interface_and_differ_only_in_gate(self):
        import torch
        from afterimage.door_world_model import build_model, door_losses
        _, library = libraries()
        scene = scene_range(DEV_START, 1, library)[0]
        eps = [build(scene, CASES[i], q) for i in (0, 37) for q in QUERIES]
        frames = torch.from_numpy(np.stack([e.inputs for e in eps]))
        actions = torch.from_numpy(np.stack([e.actions for e in eps])).long()
        counts = {}
        for variant in ("tagged", "whole_frame", "selective", "spatial"):
            torch.manual_seed(0)
            model = build_model(variant)
            counts[variant] = sum(p.numel() for p in model.parameters())
            rec, pred, kept = door_losses(model, frames, actions, list(eps[0].visible),
                                          keep_predictions={scene.query_index})
            self.assertTrue(torch.isfinite(rec + pred))
            self.assertEqual(tuple(kept[scene.query_index].shape), (4, 3, 48, 64))
        self.assertEqual(counts["spatial"] - counts["selective"], 849)


if __name__ == "__main__":
    unittest.main()
