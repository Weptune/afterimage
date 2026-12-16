"""PyTorch-free independent verifier for Post-Reset Identifiability World Models (`PRI-WM`).

Verifies without importing PyTorch:
  1. Strict disjointness of train (160) / val (48) / test (72) kit splits, plus 0% unfamiliar
     indicator layouts in train and 50% of `cover_reveals` in val & test.
  2. Exact byte-for-byte 0-pixel occlusion proofs for `cover_hides` (closed), `cover_reveals`
     (open, both familiar & unfamiliar), and clear visibility for `cover_neutral` (open & closed).
  3. Mechanical detent lock physical immunity independent of command log (`log_mode='none'`).
  4. Live SHA-256 verification of all 15 frozen artifact files (3 observers, 3 check models,
     3 flat channels, 3 fixed neural baselines, 3 conditioned neural baselines), verifying that
     val and test used byte-identical frozen checkpoints.
  5. Completeness and structural integrity of `pri_wm_val.json` and `pri_wm_test.json`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from verifiable_exec.pri_env import (
    COVER_HIDES, COVER_REVEALS, COVER_NEUTRAL,
    SEATED, JAMMED, PRIState,
    get_pri_split_kits, render_pri_rgb, pri_apply_interruption_jolt,
)

PRI_OUT = Path("docs/evidence/pri-wm")
PRI_MODELS = PRI_OUT / "models"


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def verify_all(require_test: bool = True) -> dict:
    # 1. Disjoint kit splits & unfamiliar indicator split balance
    tr = get_pri_split_kits("train")
    va = get_pri_split_kits("val")
    te = get_pri_split_kits("test")
    tr_ids, va_ids, te_ids = {k.kit_id for k in tr}, {k.kit_id for k in va}, {k.kit_id for k in te}
    assert len(tr_ids) == 160 and len(va_ids) == 48 and len(te_ids) == 72
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)
    assert sum(k.unfamiliar_indicator for k in tr) == 0
    assert sum(k.unfamiliar_indicator for k in va) == 8
    assert sum(k.unfamiliar_indicator for k in te) == 12

    # 2. Byte-for-byte pixel proofs on held-out test kits
    for kit in te:
        s_open_ok = PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=False)
        s_open_jm = PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=False)
        s_cls_ok = PRIState(bay_status=[SEATED, SEATED, SEATED], cover_closed=True)
        s_cls_jm = PRIState(bay_status=[JAMMED, SEATED, SEATED], cover_closed=True)
        d_open = int(np.abs(render_pri_rgb(kit, s_open_ok).astype(int) - render_pri_rgb(kit, s_open_jm).astype(int)).sum())
        d_cls = int(np.abs(render_pri_rgb(kit, s_cls_ok).astype(int) - render_pri_rgb(kit, s_cls_jm).astype(int)).sum())
        if kit.cover_type == COVER_HIDES:
            assert d_open > 0 and d_cls == 0
        elif kit.cover_type == COVER_REVEALS:
            assert d_open == 0 and d_cls > 0
        elif kit.cover_type == COVER_NEUTRAL:
            assert d_open > 0 and d_cls > 0

    # 3. Mechanical lock physical independence from command log
    rng = np.random.default_rng(77)
    k0 = te[0]
    st_l = PRIState(bay_status=[SEATED, SEATED, SEATED], bay_locked=[True, False, False], cover_closed=True, action_log=[0, 3, 9])
    for _ in range(40):
        sj = pri_apply_interruption_jolt(k0, st_l, rng, log_mode="none", post_close_jolt=True)
        assert sj.action_log == [] and sj.bay_locked[0] and sj.bay_status[0] == SEATED

    # 4. Validation & Test JSON + live SHA-256 verification of all 15 frozen files
    val_doc = json.loads((PRI_OUT / "pri_wm_val.json").read_text(encoding="utf-8"))
    assert val_doc["split"] == "val" and val_doc["n_kits"] == 48 and val_doc["n_seeds"] == 3
    assert len(val_doc["ckpt_hashes"]) == 15
    for fname, exp_h in val_doc["ckpt_hashes"].items():
        fp = PRI_MODELS / fname
        assert fp.exists(), f"Missing frozen file {fp}"
        assert sha256_short(fp) == exp_h, f"Live SHA-256 mismatch for {fname}"

    expected_conds = (
        "default_cam_on", "cam_off_zerolog",
        "low_stakes_ood", "high_stakes_ood", "cheap_lock_ood", "expensive_reopen_ood",
        "record_valid_no_jolt", "no_interruption",
    )
    assert set(val_doc["conditions"].keys()) == set(expected_conds)

    test_doc = None
    if require_test:
        test_doc = json.loads((PRI_OUT / "pri_wm_test.json").read_text(encoding="utf-8"))
        assert test_doc["split"] == "test" and test_doc["n_kits"] == 72 and test_doc["n_seeds"] == 3
        assert set(test_doc["conditions"].keys()) == set(expected_conds)
        assert test_doc["ckpt_hashes"] == val_doc["ckpt_hashes"], "Val/Test checkpoint hash mismatch!"

    return dict(val=val_doc, test=test_doc)


def main():
    res = verify_all(require_test=True)
    td = res["test"]
    c = td["conditions"]
    d0 = c["default_cam_on"]
    co = c["cam_off_zerolog"]
    hs = c["high_stakes_ood"]
    cs = d0["causal_subgroups"]
    print(
        f"PASS: PRI-WM independent PyTorch-free check passed!\n"
        f"  Splits verified: train=160 (0 unfam) / val=48 (8 unfam) / test=72 (12 unfam), 15/15 SHA-256 match\n"
        f"  [default_cam_on] PRI-WM={d0['policies']['pri_wm']['ret']:+.2f} vs "
        f"NoChk={d0['policies']['pri_no_check']['ret']:+.2f} "
        f"(CI {d0['paired_cis']['pri_wm_minus_pri_no_check']['ci95']}) | "
        f"NCond={d0['policies']['neural_cond']['ret']:+.2f} "
        f"(CI {d0['paired_cis']['pri_wm_minus_neural_cond']['ci95']})\n"
        f"  Causal c0_early (brass): hides={cs['brass_hides']['pri_wm']['c0_early']*100:.1f}% | "
        f"rev_fam={cs['brass_reveals_fam']['pri_wm']['c0_early']*100:.1f}% | "
        f"rev_unfam={cs['brass_reveals_unfam']['pri_wm']['c0_early']*100:.1f}% | "
        f"neutral={cs['brass_neutral']['pri_wm']['c0_early']*100:.1f}% | "
        f"steel={cs['steel_all']['pri_wm']['c0_early']*100:.1f}%\n"
        f"  [cam_off_zerolog] PRI-WM={co['policies']['pri_wm']['ret']:+.2f} vs "
        f"NCond={co['policies']['neural_cond']['ret']:+.2f} | "
        f"[high_stakes_ood] PRI-WM={hs['policies']['pri_wm']['ret']:+.2f} vs "
        f"NCond={hs['policies']['neural_cond']['ret']:+.2f}"
    )


if __name__ == "__main__":
    main()
