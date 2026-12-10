"""Unit tests for the weight-free, zero-PyTorch Round 3 table reproducer."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.reproduce_round3_table import SEEDS, compute_round3_summary


def _make_synthetic_seed_payload(seed: int, *, joint_boost: bool = False) -> dict:
    conds = [
        "vis_wrong_hid_right__partial",
        "vis_right_hid_wrong__partial",
        "both_right__partial",
        "both_wrong__partial",
        "vis_wrong_hid_right__both_visible",
        "vis_wrong_hid_right__neither_visible",
        "both_right__neither_visible",
    ]
    sel = {}
    for ck in conds:
        rows = []
        for idx in range(16):
            hid_ok = 1 if (joint_boost or idx % 2 == 0) else 0
            vis_ok = 1
            rows.append({
                "idx": idx,
                "seed": 1998000 + idx,
                "vis_which": "A" if idx < 8 else "B",
                "dir_a": 0,
                "turn_sign": 1,
                "f_vis": idx % 2,
                "f_hid": (idx // 2) % 2,
                "f_vis_mem": 1 - (idx % 2),
                "f_hid_mem": (idx // 2) % 2,
                "p_vis_pre": 0.1,
                "p_hid_pre": 0.9,
                "p_vis_r0": 0.9,
                "p_vis_dark": 0.9,
                "p_hid_dark": 0.9 if hid_ok else 0.1,
                "vis_correct": vis_ok,
                "hid_correct": hid_ok,
                "joint_belief": int(vis_ok and hid_ok),
                "route_complete": int(vis_ok and hid_ok),
                "collision_any": int(not (vis_ok and hid_ok)),
            })
        sel[ck] = rows

    nat = [{
        "idx": idx,
        "seed": 1998000 + idx,
        "f_vis": 0,
        "f_hid": 1,
        "nat_vis_wrong": int(idx < 2),
        "nat_hid_right": 1,
        "nat_target_case": int(idx < 2),
        "p_vis_dark": 0.1,
        "p_hid_dark": 0.9,
        "vis_correct": 1,
        "hid_correct": 1,
        "joint_belief": 1,
        "route_complete": 1,
        "collision_any": 0,
    } for idx in range(16)]

    rec = [{
        "world_idx": wi,
        "world_seed": 1996000 + wi,
        "truth_0": wi % 2,
        "init_err": int(wi < 4),
        "corrected": int(wi < 4),
        "recurred_h8": 0,
        "nav_success": 1,
        "rec_and_fail": 0,
    } for wi in range(10)]

    nav = [{
        "pair_idx": pi,
        "target_seed": 1996000 + 2 * pi,
        "donor_seed": 1996000 + 2 * pi + 1,
        "truth_0": pi % 2,
        "opp_dream": int(pi < 5),
        "own_net": 1,
        "own_coll": 0,
        "donor_net": 1 if (joint_boost or pi > 1) else 0,
        "donor_coll": 0,
    } for pi in range(10)]

    deg_keys = ("clear_1.00", "fog_0.00", "fog_0.25", "fog_0.50", "noise_0.05", "noise_0.15", "noise_0.30", "static_0.30", "occluder_center")
    deg_rows = {}
    for dk in deg_keys:
        deg_rows[dk] = [{
            "pair_idx": pi,
            "own_b": 0.05 if joint_boost else 0.45,
            "don_b": 0.08 if joint_boost else 0.50,
            "own_acc": 1,
            "don_acc": 1 if joint_boost else 0,
            "own_pre_correct": 1,
            "opp_dream": int(pi < 5),
            "conf": 0.9 if dk == "clear_1.00" else 0.2,
        } for pi in range(10)]

    return {
        "model_id": "r3-selective" if joint_boost else "frozen-v2",
        "seed": seed,
        "checkpoint": f"dummy/s{seed}.pt",
        "checkpoint_sha256": f"{seed:064x}",
        "attr_overrides": None,
        "parameters": 860037 if joint_boost else 854739,
        "selective_weights": {"hid_90deg_obs": 0.12, "vis_0deg_obs": 0.98, "stale_blind": 0.95} if joint_boost else None,
        "selective_dev30": sel,
        "selective_dev30_natural": nat,
        "generalization_dev28": {"rec_rows": rec, "nav_rows": nav, "deg_rows": deg_rows},
    }


class TestRound3Reproducer(unittest.TestCase):
    def test_zero_pytorch_import_and_shuffle_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for s in SEEDS:
                (tdir / f"r3-selective_s{s}.json").write_text(
                    json.dumps(_make_synthetic_seed_payload(s, joint_boost=True)), encoding="utf-8"
                )
                (tdir / f"frozen-v2_s{s}.json").write_text(
                    json.dumps(_make_synthetic_seed_payload(s, joint_boost=False)), encoding="utf-8"
                )
            s1 = compute_round3_summary(tdir)
            sel_pr = s1["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__partial"]
            v2_pr = s1["models"]["frozen-v2"]["selective_dev30"]["vis_wrong_hid_right__partial"]
            self.assertEqual(sel_pr["joint_pct"], 100.0)
            self.assertEqual(v2_pr["joint_pct"], 50.0)
            self.assertEqual(sel_pr["final_hid_err_pct"], 0.0)
            self.assertEqual(v2_pr["final_hid_err_pct"], 50.0)
            # In _make_synthetic_seed_payload: p_hid_pre=0.9 always, f_hid=1 on half (idx 2,3,6,7,10,11,14,15);
            # for frozen-v2 hid_ok=0 on odd idx -> 4/8 pre-correct rows flip to wrong => 25.0% uncond, 50.0% cond!
            self.assertEqual(sel_pr["actual_overwrite_uncond_pct"], 0.0)
            self.assertEqual(v2_pr["actual_overwrite_uncond_pct"], 25.0)
            self.assertEqual(v2_pr["actual_overwrite_cond_pct"], 50.0)
            pair = s1["paired_world_clustered"]["r3-selective_minus_frozen-v2"]
            self.assertEqual(pair["dev30_primary_joint_pp"], 50.0)
            self.assertEqual(pair["dev30_final_hid_err_delta_pp"], -50.0)
            self.assertEqual(pair["dev30_actual_overwrite_uncond_delta_pp"], -25.0)
            self.assertEqual(pair["per_seed_pos_ci_count"], 5)
            self.assertLess(pair["dev28_occluder_own_brier_delta"], -0.3)

            # Shuffle rows inside r3-selective and confirm exact numeric invariance
            for s in SEEDS:
                p = tdir / f"r3-selective_s{s}.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                for ck in d["selective_dev30"]:
                    d["selective_dev30"][ck] = list(reversed(d["selective_dev30"][ck]))
                for dk in d["generalization_dev28"]["deg_rows"]:
                    d["generalization_dev28"]["deg_rows"][dk] = list(reversed(d["generalization_dev28"]["deg_rows"][dk]))
                p.write_text(json.dumps(d), encoding="utf-8")
            s2 = compute_round3_summary(tdir)
            self.assertEqual(s1, s2)

            # Verify zero-PyTorch subprocess execution by blocking `torch`
            out_json = tdir / "out_summary.json"
            code = (
                "import sys; sys.modules['torch'] = None; "
                "from pathlib import Path; "
                "from scripts.reproduce_round3_table import compute_round3_summary; "
                f"import json; s = compute_round3_summary(Path({str(tdir)!r})); "
                f"Path({str(out_json)!r}).write_text(json.dumps(s), encoding='utf-8')"
            )
            res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), s1)

    def test_rejects_mismatched_and_duplicate_world_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for s in SEEDS:
                (tdir / f"r3-selective_s{s}.json").write_text(
                    json.dumps(_make_synthetic_seed_payload(s, joint_boost=True)), encoding="utf-8"
                )
                (tdir / f"frozen-v2_s{s}.json").write_text(
                    json.dumps(_make_synthetic_seed_payload(s, joint_boost=False)), encoding="utf-8"
                )
            # Duplicate world ID must fail
            p_dup = tdir / "r3-selective_s1729.json"
            d = json.loads(p_dup.read_text(encoding="utf-8"))
            d_bad = copy.deepcopy(d)
            d_bad["selective_dev30"]["vis_wrong_hid_right__partial"][1]["seed"] = (
                d_bad["selective_dev30"]["vis_wrong_hid_right__partial"][0]["seed"]
            )
            p_dup.write_text(json.dumps(d_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                compute_round3_summary(tdir)

            # Mismatched world ID across models must fail
            d_mis = copy.deepcopy(d)
            d_mis["selective_dev30"]["vis_wrong_hid_right__partial"][0]["seed"] = 9999999
            p_dup.write_text(json.dumps(d_mis), encoding="utf-8")
            with self.assertRaises(ValueError):
                compute_round3_summary(tdir)


if __name__ == "__main__":
    unittest.main()
