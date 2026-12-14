"""The random latch world models used in the probe reconciliation are regenerated exactly from a
recipe (torch seed and construction order); their weight hashes are pinned here."""
import hashlib
import unittest

import torch

from afterimage.door_world_model import build_model

PINNED = {"seed1729_first_construction": "0863e07d60890a53",
          "review_random_second_construction": "9034806e228c9790",
          "access_random_0": "c89f96dd071477c2"}


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()[:16]


class RandomRecipeTests(unittest.TestCase):
    def test_hashes(self):
        torch.manual_seed(1729)
        first, second = build_model("tagged", 24), build_model("tagged", 24)
        torch.manual_seed(10_000)
        access0 = build_model("tagged", 24)
        got = dict(seed1729_first_construction=state_hash(first), review_random_second_construction=state_hash(second),
                   access_random_0=state_hash(access0))
        self.assertEqual(got, PINNED)


if __name__ == "__main__":
    unittest.main()
