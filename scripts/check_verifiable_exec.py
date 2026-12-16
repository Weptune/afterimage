"""PyTorch-free independent verifier for Afterimage-VE (Verifiable Execution Under Interruption).

Verifies without importing PyTorch:
  1. Disjointness of train (160) / val (40) / test (60) kit splits.
  2. Exact byte-for-byte pixel equality under closed opaque covers (and closed notched covers
     with `seat_fast`) across all 3 archetypes.
  3. Live SHA-256 verification of all 3 saved `BenchVisionNet` checkpoints AND all 3 saved
     `NeuralVAWM` checkpoints.
  4. Completeness & structural consistency of `vision_wm_calibration.json`, `benchmark_val.json`,
     `benchmark_test.json`, `upgrades_val.json`, `upgrades_test.json`, and `showcase_replays_test.json`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from verifiable_exec.env import (
    ARCHETYPES, ARCH_STACKED_NOTCHED, SEATED, JAMMED, MODE_FAST, MODE_WITNESS,
    generate_kit, get_split_kits, AssemblyState,
)
from verifiable_exec.render import render_state_rgb

OUT = Path("docs/evidence/verifiable-exec")
MODELS_DIR = OUT / "models"


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def verify_all(require_test: bool = True) -> dict:
    # 1. Disjoint kit splits
    tr = {k.kit_id for k in get_split_kits("train")}
    va = {k.kit_id for k in get_split_kits("val")}
    te = {k.kit_id for k in get_split_kits("test")}
    assert len(tr) == 160 and len(va) == 40 and len(te) == 60
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)

    # 2. Exact byte-for-byte pixel occlusion guarantee across all 3 archetypes
    for arch in ARCHETYPES:
        kit = generate_kit(30010, force_archetype=arch)
        s_ok = AssemblyState(bay_status=[SEATED, SEATED, SEATED],
                             bay_mode=[MODE_FAST, MODE_FAST, MODE_FAST], cover_closed=[True, False])
        s_jm = AssemblyState(bay_status=[JAMMED, SEATED, SEATED],
                             bay_mode=[MODE_FAST, MODE_FAST, MODE_FAST], cover_closed=[True, False])
        assert int(np.abs(render_state_rgb(kit, s_ok).astype(int) - render_state_rgb(kit, s_jm).astype(int)).sum()) == 0
        w_ok = AssemblyState(bay_status=[SEATED, SEATED, SEATED],
                             bay_mode=[MODE_WITNESS, MODE_FAST, MODE_FAST], cover_closed=[True, False])
        w_jm = AssemblyState(bay_status=[JAMMED, SEATED, SEATED],
                             bay_mode=[MODE_WITNESS, MODE_FAST, MODE_FAST], cover_closed=[True, False])
        dw = int(np.abs(render_state_rgb(kit, w_ok).astype(int) - render_state_rgb(kit, w_jm).astype(int)).sum())
        assert (dw > 0) if (arch == ARCH_STACKED_NOTCHED) else (dw == 0)

    # 3. Live SHA-256 of all 3 BenchVisionNet checkpoints
    cal = json.loads((OUT / "vision_wm_calibration.json").read_text(encoding="utf-8"))
    assert len(cal["ckpt_hashes"]) == 3
    for fname, exp_h in cal["ckpt_hashes"].items():
        fp = MODELS_DIR / fname
        assert fp.exists(), f"Missing checkpoint {fp}"
        assert sha256_short(fp) == exp_h, f"Hash mismatch for {fname}"

    # 4. Validation & Test benchmark JSON verification
    val_doc = json.loads((OUT / "benchmark_val.json").read_text(encoding="utf-8"))
    assert val_doc["split"] == "val" and val_doc["n_kits"] == 40
    assert val_doc["conditions"]["actions_p100_noisy"]["paired_cis"]["vawm_minus_recover_only_wm"]["ci95"][0] > 0.0

    test_doc = None
    if require_test:
        test_doc = json.loads((OUT / "benchmark_test.json").read_text(encoding="utf-8"))
        assert test_doc["split"] == "test" and test_doc["n_kits"] == 60
        expected_conds = (
            "actions_p000_noisy", "actions_p025_noisy", "actions_p050_noisy",
            "actions_p075_noisy", "actions_p100_noisy",
            "zerolog_p050_noisy", "zerolog_p100_noisy",
            "actions_p100_dim_ood", "actions_p100_stale",
        )
        assert set(test_doc["conditions"].keys()) == set(expected_conds)
        rep = json.loads((OUT / "showcase_replays_test.json").read_text(encoding="utf-8"))
        assert len(rep) >= 2
        with np.load(OUT / "showcase_replays_test.npz") as f:
            assert len(f.files) >= 4

    # 5. Upgrades (VAWM-SelfCal & End-to-End Neural-VAWM) verification
    up_val = json.loads((OUT / "upgrades_val.json").read_text(encoding="utf-8"))
    assert up_val["split"] == "val" and up_val["n_kits"] == 40 and up_val["n_seeds"] == 3
    up_test = None
    if require_test:
        up_test = json.loads((OUT / "upgrades_test.json").read_text(encoding="utf-8"))
        assert up_test["split"] == "test" and up_test["n_kits"] == 60 and up_test["n_seeds"] == 3
        expected_up = (
            "actions_p000_noisy", "actions_p050_noisy", "actions_p100_noisy",
            "zerolog_p100_noisy", "actions_p100_dim_ood", "actions_p100_bright",
            "actions_p100_stain_neg",
        )
        assert set(up_test["conditions"].keys()) == set(expected_up)
        assert len(up_test["neural_ckpt_hashes"]) == 3
        for fname, exp_h in up_test["neural_ckpt_hashes"].items():
            fp = MODELS_DIR / fname
            assert fp.exists(), f"Missing Neural-VAWM checkpoint {fp}"
            assert sha256_short(fp) == exp_h, f"Hash mismatch for {fname}"
            assert up_val["neural_ckpt_hashes"][fname] == exp_h, f"Val/Test hash mismatch for {fname}"

    return dict(cal=cal, val=val_doc, test=test_doc, up_val=up_val, up_test=up_test)


def main():
    res = verify_all(require_test=True)
    t = res["test"]["conditions"]
    p100 = t["actions_p100_noisy"]
    z100 = t["zerolog_p100_noisy"]
    ci1 = p100["paired_cis"]["vawm_minus_recover_only_wm"]
    ci2 = z100["paired_cis"]["vawm_minus_recover_only_wm"]
    ut = res["up_test"]["conditions"]
    dim_c = ut["actions_p100_dim_ood"]
    br_c = ut["actions_p100_bright"]
    nv_p = ut["actions_p100_noisy"]
    nv_z = ut["zerolog_p100_noisy"]
    print(
        "AFTERIMAGE-VE VERIFICATION PASSED (0 PyTorch imports):\n"
        f"  3 BenchVisionNet + 3 NeuralVAWM checkpoints verified (SHA-256 exact); 160/40/60 disjoint kits.\n"
        f"  TEST actions_p100_noisy: VAWM={p100['policies']['vawm']['ret']:+.2f} "
        f"(td={p100['policies']['vawm']['teardowns']:.2f}, def={p100['policies']['vawm']['defect']*100:.1f}%) "
        f"vs RecOnly={p100['policies']['recover_only_wm']['ret']:+.2f} "
        f"(td={p100['policies']['recover_only_wm']['teardowns']:.2f}), "
        f"delta={ci1['mean']:+.2f} [{ci1['ci95'][0]:+.2f}, {ci1['ci95'][1]:+.2f}]\n"
        f"  TEST zerolog_p100_noisy: VAWM={z100['policies']['vawm']['ret']:+.2f} "
        f"vs RecOnly={z100['policies']['recover_only_wm']['ret']:+.2f}, "
        f"delta={ci2['mean']:+.2f} [{ci2['ci95'][0]:+.2f}, {ci2['ci95'][1]:+.2f}]\n"
        f"  TEST SelfCal OOD rescues: dim_ood {dim_c['policies']['vawm_uncal']['ret']:+.2f}->{dim_c['policies']['vawm_selfcal']['ret']:+.2f} "
        f"({dim_c['paired_cis']['selfcal_minus_uncal']['mean']:+.2f}), "
        f"bright_blur {br_c['policies']['vawm_uncal']['ret']:+.2f}->{br_c['policies']['vawm_selfcal']['ret']:+.2f} "
        f"({br_c['paired_cis']['selfcal_minus_uncal']['mean']:+.2f}); "
        f"stain neg={ut['actions_p100_stain_neg']['policies']['vawm_selfcal']['ret']:+.2f}\n"
        f"  TEST End-to-End Neural-VAWM: p100 {nv_p['policies']['neural_nominal']['ret']:+.2f}->{nv_p['policies']['neural_vawm']['ret']:+.2f} "
        f"({nv_p['paired_cis']['neural_vawm_minus_neural_nom']['mean']:+.2f}), "
        f"zerolog {nv_z['policies']['neural_nominal']['ret']:+.2f}->{nv_z['policies']['neural_vawm']['ret']:+.2f} "
        f"({nv_z['paired_cis']['neural_vawm_minus_neural_nom']['mean']:+.2f}), "
        f"dim_ood {dim_c['policies']['neural_nominal']['ret']:+.2f}->{dim_c['policies']['neural_vawm']['ret']:+.2f}"
    )


if __name__ == "__main__":
    main()
