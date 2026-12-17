"""PyTorch-Free Independent Verifier for Afterimage Gate B1 (Hidden-Collision Counterfactual Memory).

Run with CPU-only Python (`.venv-cpu\\Scripts\\python.exe scripts/check_gate_b1.py`).
Performs 4 independent audits without importing torch:
  1. Dataset integrity: verifies 0-pixel silent-delay RGB diff, 0-pixel t0 diff, stationary speeds across all 6 splits.
  2. Raw-row reconstruction: independently recomputes balanced_acc, both_correct_pair_acc, exit_xy_mae,
     missed_exit_rate, brier, frozen_probe_pair_both, and swap donor-alignment directly from raw per-pair rows,
     plus checks zero duplicate/overlapping pair_ids across splits.
  3. Protocol & causal invariants: verifies simple-baseline bounds (Action-Only == 50% on T1 matched-action;
     Last-Seen Tracker == 50% on T2 forks), forced-mask 0.0 arch selection, and zero-action sibling invariance.
  4. SHA-256 manifest verification across all Gate B1 source code and evidence artifacts.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

EVIDENCE_DIR = Path("docs/evidence/afterimage-wm-gate-b1")


def _sha256_norm(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in {".py", ".json", ".md", ".txt"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _recompute_summary(rows: list[dict], score_against_donor: bool = False) -> dict:
    probs, labels, preds, ex_p, ex_l, xy_errs, pair_both = [], [], [], [], [], [], []
    probe_pair_both, flips = [], []
    for r in rows:
        b0, b1 = r["branches"][0], r["branches"][1]
        y0 = b1["y_col"] if score_against_donor else b0["y_col"]
        y1 = b0["y_col"] if score_against_donor else b1["y_col"]
        ye0 = b1["y_exit"] if score_against_donor else b0["y_exit"]
        ye1 = b0["y_exit"] if score_against_donor else b1["y_exit"]
        yx0 = b1["y_xy"] if score_against_donor else b0["y_xy"]
        yx1 = b0["y_xy"] if score_against_donor else b1["y_xy"]

        pr0, pr1 = int(b0["p_col"] >= 0.5), int(b1["p_col"] >= 0.5)
        pair_both.append(int((pr0 == y0) and (pr1 == y1)))
        for pr, p, y, pe, ye, pxy, yxy, b in (
            (pr0, b0["p_col"], y0, int(b0["p_exit"] >= 0.5), ye0, b0["pred_xy"], yx0, b0),
            (pr1, b1["p_col"], y1, int(b1["p_exit"] >= 0.5), ye1, b1["pred_xy"], yx1, b1),
        ):
            probs.append(p); labels.append(y); preds.append(pr)
            ex_p.append(pe); ex_l.append(ye)
            if ye == 1:
                xy_errs.append(0.5 * (abs(pxy[0] - yxy[0]) + abs(pxy[1] - yxy[1])))
            if "flipped_vs_none" in b:
                flips.append(int(b["flipped_vs_none"]))
        if "probe_p_col" in b0:
            ppr0, ppr1 = int(b0["probe_p_col"] >= 0.5), int(b1["probe_p_col"] >= 0.5)
            probe_pair_both.append(int((ppr0 == y0) and (ppr1 == y1)))

    pos = [pr for pr, y in zip(preds, labels) if y == 1]
    neg = [pr for pr, y in zip(preds, labels) if y == 0]
    tpr = sum(x == 1 for x in pos) / max(1, len(pos))
    tnr = sum(x == 0 for x in neg) / max(1, len(neg))
    bal_acc = 0.5 * (tpr + tnr)
    ex_pos = [pe for pe, ye in zip(ex_p, ex_l) if ye == 1]
    missed = sum(x == 0 for x in ex_pos) / max(1, len(ex_pos))
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / max(1, len(probs))
    out = {
        "n_pairs": len(rows),
        "balanced_acc": bal_acc,
        "both_correct_pair_acc": sum(pair_both) / max(1, len(pair_both)),
        "exit_xy_mae": sum(xy_errs) / max(1, len(xy_errs)) if xy_errs else None,
        "missed_exit_rate": missed,
        "brier": brier,
    }
    if probe_pair_both:
        out["frozen_probe_pair_both"] = sum(probe_pair_both) / len(probe_pair_both)
    if flips:
        out["flip_rate_vs_none"] = sum(flips) / len(flips)
    return out


def check_1_dataset_integrity() -> None:
    di = json.loads((EVIDENCE_DIR / "dataset_integrity.json").read_text(encoding="utf-8"))
    expected = ("train", "val", "test_t2_in_delay", "test_t2_long12", "test_t2_heldout_action", "test_t1_matched_action")
    for sn in expected:
        assert sn in di["splits"], f"Missing split {sn}"
        sp = di["splits"][sn]
        for subk in ("t2", "t1"):
            if subk not in sp:
                continue
            st = sp[subk]
            assert st["max_delay_rgb_diff"] == 0, f"{sn}/{subk}: nonzero silent-delay RGB diff {st['max_delay_rgb_diff']}"
            assert st["max_delay_lin_speed"] < 0.02, f"{sn}/{subk}: speed {st['max_delay_lin_speed']}"
            assert st["max_delay_ang_speed"] < 0.05, f"{sn}/{subk}: ang_speed {st['max_delay_ang_speed']}"
            if subk == "t2":
                assert st["max_t0_rgb_diff"] == 0, f"{sn}/{subk}: nonzero t0 diff"
    print("[PASS 1/4] Dataset integrity verified: 6/6 splits bit-exact 0 RGB diff during silent delay & stationary.")


def check_2_raw_row_reconstruction() -> None:
    summ = json.loads((EVIDENCE_DIR / "gate_b1_full_summary.json").read_text(encoding="utf-8"))
    raw = json.loads((EVIDENCE_DIR / "gate_b1_full_raw_predictions.json").read_text(encoding="utf-8"))
    expected_models = ("dense_mem", "dense_nomem", "persistent_mem", "strict_mem", "persistent_nomem", "active_only_mem")
    expected_splits = ("test_t2_in_delay", "test_t2_long12", "test_t2_heldout_action", "test_t1_matched_action")

    for mn in expected_models:
        assert mn in summ["models"] and mn in raw, f"Missing model {mn}"

    # Verify disjoint pair IDs across all 4 test splits (using first model's raw rows)
    seen_ids: set[int] = set()
    ref_m = raw["persistent_mem"]
    for sn in expected_splits:
        ids = [int(r["pair_id"]) for r in ref_m[sn]]
        assert len(ids) == len(set(ids)), f"Duplicate pair_ids inside {sn}"
        assert seen_ids.isdisjoint(ids), f"Overlapping pair_ids across splits involving {sn}"
        seen_ids.update(ids)

    checked_tables = 0
    for mn in expected_models:
        m_s = summ["models"][mn]
        m_r = raw[mn]
        for sn in expected_splits:
            rec = _recompute_summary(m_r[sn], False)
            rep = m_s["splits"][sn]
            for k in ("n_pairs", "balanced_acc", "both_correct_pair_acc", "exit_xy_mae", "missed_exit_rate", "brier", "frozen_probe_pair_both"):
                assert abs(rec[k] - rep[k]) < 2e-4, f"{mn}/{sn}/{k}: recomputed {rec[k]} vs reported {rep[k]}"
            checked_tables += 1

        # Recompute every T2 and T1 causal intervention table
        for iv, iv_rep in m_s["interventions_t2"].items():
            rk = "t2_force_mask_arch" if iv == "force_mask_arch" else f"t2_iv_{iv}"
            rec_o = _recompute_summary(m_r[rk], False)
            for k in ("balanced_acc", "both_correct_pair_acc", "brier", "flip_rate_vs_none"):
                assert abs(rec_o[k] - iv_rep["vs_original"][k]) < 2e-4, f"{mn}/T2/{iv}/orig/{k} mismatch"
            checked_tables += 1
            if iv_rep.get("vs_donor") is not None:
                rec_d = _recompute_summary(m_r[rk], True)
                for k in ("balanced_acc", "both_correct_pair_acc", "frozen_probe_pair_both"):
                    assert abs(rec_d[k] - iv_rep["vs_donor"][k]) < 2e-4, f"{mn}/T2/{iv}/donor/{k} mismatch"
                checked_tables += 1

        for iv, iv_rep in m_s["interventions_t1"].items():
            rk = f"t1_iv_{iv}"
            rec_o = _recompute_summary(m_r[rk], False)
            for k in ("balanced_acc", "both_correct_pair_acc", "flip_rate_vs_none"):
                assert abs(rec_o[k] - iv_rep["vs_original"][k]) < 2e-4, f"{mn}/T1/{iv}/orig/{k} mismatch"
            checked_tables += 1
            if iv_rep.get("vs_donor") is not None:
                rec_d = _recompute_summary(m_r[rk], True)
                for k in ("balanced_acc", "both_correct_pair_acc", "frozen_probe_pair_both"):
                    assert abs(rec_d[k] - iv_rep["vs_donor"][k]) < 2e-4, f"{mn}/T1/{iv}/donor/{k} mismatch"
                checked_tables += 1

    print(f"[PASS 2/4] Raw-row reconstruction verified across {checked_tables} metric tables (6 models x splits x interventions); {len(seen_ids)} disjoint held-out test pairs.")


def check_3_protocol_and_causal_invariants() -> None:
    summ = json.loads((EVIDENCE_DIR / "gate_b1_full_summary.json").read_text(encoding="utf-8"))
    # Action-only baseline MUST be chance on matched-action T1
    ao_t1 = summ["simple_baselines"]["action_only_gru"]["test_t1_matched_action"]
    assert abs(ao_t1["balanced_acc"] - 0.5) < 1e-4 and ao_t1["both_correct_pair_acc"] == 0.0, f"Action-only leaked on T1: {ao_t1}"
    # Last-seen visual tracker MUST be chance on T2 forks
    for sn in ("test_t2_in_delay", "test_t2_long12", "test_t2_heldout_action"):
        tr = summ["simple_baselines"]["last_seen_visual_tracker"][sn]
        assert abs(tr["balanced_acc"] - 0.5) < 1e-4 and tr["both_correct_pair_acc"] == 0.0, f"Tracker leaked on {sn}: {tr}"
    # Forced-mask arch selection MUST be exact 0.0 on all sparse models, and zero-action sibling shift < 1e-2
    for mn, m_s in summ["models"].items():
        sh0 = m_s["unrelated_sibling_shift"]["zero_action"]["max_prob_shift"]
        assert sh0 < 1e-2, f"{mn}: zero-action unrelated-sibling shift too high ({sh0})"
        if "force_mask_arch" in m_s["interventions_t2"]:
            af = m_s["interventions_t2"]["force_mask_arch"]["telemetry"]["arch_sel_frac_by_phase"]
            for ph, val in af.items():
                assert val == 0.0, f"{mn}: force_mask_arch nonzero arch selection ({ph}={val})"
    print("[PASS 3/4] Protocol & causal invariants verified (Action-Only T1=50%, Tracker T2=50%, forced-mask arch=0.0, sibling shift <1e-2).")


def check_4_manifest_hashes() -> None:
    man_path = EVIDENCE_DIR / "manifest_gate_b1.json"
    assert man_path.exists(), f"Missing {man_path}"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    checked = 0
    for rel, expected_sha in man["files"].items():
        p = Path(rel)
        assert p.exists(), f"Manifest file missing: {rel}"
        got = _sha256_norm(p)
        assert got == expected_sha, f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {got}"
        checked += 1
    print(f"[PASS 4/4] Manifest SHA-256 verified across {checked}/{checked} locked Gate B1 files.")


def main() -> None:
    assert "torch" not in sys.modules, "Verifier must remain strictly PyTorch-free!"
    check_1_dataset_integrity()
    check_2_raw_row_reconstruction()
    check_3_protocol_and_causal_invariants()
    check_4_manifest_hashes()
    print("\nALL 4/4 GATE B1 INDEPENDENT VERIFICATION CHECKS PASSED (PyTorch-free).")


if __name__ == "__main__":
    main()
