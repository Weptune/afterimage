import unittest

from afterimage.ledger import Ledger, Source


class LedgerTests(unittest.TestCase):
    def test_only_sensor_frames_become_observations(self):
        with self.assertRaises(ValueError):
            Ledger().observe(False)

    def test_records_are_immutable_and_ids_stable(self):
        led = Ledger()
        r = led.observe(True)
        with self.assertRaises(Exception):
            r.source = Source.IMAGINATION
        led.imagine()
        self.assertEqual([x.id for x in led.records], [0, 1])
        self.assertEqual(led.records[0].source, Source.OBSERVATION)

    def test_dream_is_never_promoted_to_observation(self):
        led = Ledger()
        led.observe(True)
        for a in (2, 2, 2, 2):
            led.act(a)
            led.imagine()
        b = led.believe("wall", readout=0.99, base_rate=0.4)
        self.assertEqual(b.status, "dreamed")
        self.assertEqual(b.probability, 0.4)        # prior, not the crisp dreamed readout
        self.assertEqual(led.report(b)["status"], "dreamed")

    def test_direct_view_is_observed_and_links_supporter(self):
        led = Ledger()
        led.observe(True)
        led.act(0); led.imagine()
        led.observe(True)                            # recontact at the current pose
        b = led.believe("wall", 0.9, 0.4)
        self.assertEqual(b.status, Source.OBSERVATION)
        self.assertEqual(b.supporters, (led.records[-1].id,))
        self.assertEqual(b.conflicts, (1,))          # the dream is listed as conflicting context, not support

    def test_partial_view_is_inferred_and_shrunk(self):
        led = Ledger()
        led.observe(True)
        led.act(3)                                   # turn right one step, then look
        led.observe(True)
        led.act(2)                                   # turn back (open loop)
        led.imagine()
        b = led.believe("wall", 1.0, 0.4)
        self.assertEqual(b.status, Source.INFERENCE)
        self.assertAlmostEqual(b.probability, 0.7)

    def test_dreamed_weight_lets_readout_contribute_only_when_set(self):
        led = Ledger()
        led.observe(True)
        led.act(0); led.imagine()
        self.assertEqual(led.believe("w", 1.0, 0.4).probability, 0.4)
        self.assertAlmostEqual(led.believe("w", 1.0, 0.4, weight_dreamed=0.5).probability, 0.7)
        self.assertEqual(led.believe("w", 1.0, 0.4, weight_dreamed=0.5).status, "dreamed")

    def test_no_evidence_is_unknown_and_retract_is_append_only(self):
        led = Ledger()
        b = led.believe("wall", 0.99, 0.4)
        self.assertEqual(b.status, "unknown")
        n = len(led.beliefs)
        led.retract(b)
        self.assertEqual(len(led.beliefs), n + 1)
        self.assertEqual(led.beliefs[0], b)          # original untouched

    def test_other_facts_unaffected_by_a_retraction(self):
        led = Ledger()
        led.observe(True)
        a = led.believe("wall_ahead", 0.9, 0.4)
        c = led.believe("wall_left", 0.2, 0.4)
        led.retract(a)
        self.assertEqual(led.beliefs[c.id], c)


if __name__ == "__main__":
    unittest.main()
