"""Aggregation and LaTeX report for the dev32/dev33 development comparison, on synthetic job files."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import scripts.dev33_eval_baselines_and_angles as d33
from scripts import report_dev33


def _rows(n: int, rng: random.Random, gated: bool, primary: bool = False) -> list[dict]:
    rows = []
    for i in range(n):
        vis, hid = rng.randint(0, 1), rng.randint(0, 1)
        r = {"idx": i, "vis": vis, "hid": hid, "joint": int(vis and hid), "p_vis": 0.5, "p_hid": 0.5}
        if primary:
            r.update({"pre_ok": rng.randint(0, 1), "coll": rng.randint(0, 1)})
        if gated:
            r.update({"nats_side0_sq": 0.3, "nats_front_sq": 20.0, "nats_side0_fq": 3.0,
                      "nats_front_fq": 16.0, "f_rec": 0.97})
        rows.append(r)
    return rows


def _job(model: str, seed: int, rng: random.Random) -> dict:
    gated = model != "plain-nogate"
    return {
        "model_id": model, "seed": seed, "parameters": 1000, "baseline_variant": None,
        "dev30": {k: _rows(8, rng, gated, primary=(k == "vis_wrong_hid_right__partial")) for k, _, _ in d33.DEV30_ARMS},
        "angles": {a: _rows(4, rng, gated) for a, _ in d33.ANGLE_CONFIGS},
        "angles_shifted": {a: _rows(4, rng, gated) for a, _ in d33.ANGLE_CONFIGS if a != "deg90_cos0.00"},
        "timing": {t: _rows(8, rng, False) for t, _ in d33.TIMING_REGIMES},
        "dev28": None if model in d33.SKIP_DEV28 else {
            "stress": {c: {"own_brier": 0.1, "opp_brier": 0.2, "own_ret_pct": 90.0, "mean_conf": None}
                       for c in d33.STRESS_CONDITIONS},
            "nav_own_pct": 80.0, "nav_donor_pct": 79.0},
        "conf_task_wholeframe": {"clean_glimpse": [0.9, 0.95], "blank_glimpse": [0.2]} if model == "task-wholeframe" else None,
        "pixel_isolation_verified": None,
    }


class Dev33ReportTest(unittest.TestCase):
    def test_aggregate_and_report(self):
        rng = random.Random(0)
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            for m in d33.DEFAULT_MODELS:
                for s in d33.SEEDS:
                    (job_dir / f"{m}_s{s}.json").write_text(json.dumps(_job(m, s, rng)))
            old = d33.JOB_DIR
            d33.JOB_DIR = job_dir
            try:
                summary = d33.aggregate()
            finally:
                d33.JOB_DIR = old
        self.assertEqual(set(summary["complete_models"]), set(d33.DEFAULT_MODELS))
        self.assertIn("dev30_joint:r3-selective-fixed-heading-cone", summary["paired_ci"])
        self.assertEqual(summary["task_wholeframe_conf"]["mean_clean"], 0.925)
        tex = report_dev33.build(summary)
        for name in (r"\newcommand{\devBaselineTable}", r"\newcommand{\devAngleTable}", r"\newcommand{\devTimingTable}",
                     "dev@R3SelectiveJoint", "dev@FixedHeadingConeAng60ShiftHid", "dev@R3SelectiveShortBlindB1Hid",
                     "dev@PciDev30JointR3SelectiveVsFixedHeadingConeLo", "dev@TaskConfClean",
                     "dev@R3SelectiveAng30ShiftFrontNats"):
            self.assertIn(name, tex)
        self.assertNotIn("dev@PlainNogateSideNatsSQ", tex)


if __name__ == "__main__":
    unittest.main()
