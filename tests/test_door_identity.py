import unittest

from afterimage.door_identity import DoorScene
from scripts.door_identity_pilot import FIRST_SEED, score_scene


class DoorIdentityTests(unittest.TestCase):
    def test_identity_blind_ceiling_and_visual_control(self):
        # score_scene also checks that the hidden wall and the sign pixels
        # are isolated under their respective interventions.
        scores = score_scene(DoorScene.from_seed(FIRST_SEED))
        self.assertEqual(scores["heading"]["joint"], 20)
        self.assertEqual(scores["bay"]["joint"], 20)
        self.assertEqual(scores["sign"], scores["oracle"])
        self.assertEqual(scores["sign"]["joint"], 32)
        self.assertEqual(scores["sign"]["changed_joint"], 16)
