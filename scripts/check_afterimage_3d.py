"""PyTorch-free independent verification for Afterimage-3D (3D perspective raytraced workbench)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from afterimage_3d import env3d as e

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "afterimage-3d"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    v = json.loads((OUT / "afterimage_3d_val.json").read_text(encoding="utf-8"))
    t = json.loads((OUT / "afterimage_3d_test.json").read_text(encoding="utf-8"))
    assert v["sha256"] == t["sha256"], "Afterimage-3D checkpoint SHA mismatch between val and test!"
    assert v["runner_sha256"] == t["runner_sha256"], "Runner SHA mismatch!"
    assert v["env_sha256"] == t["env_sha256"], "Env SHA mismatch!"
    assert len(t["sha256"]) == 12, f"Expected 12 checkpoints, got {len(t['sha256'])}"
    for name, h in t["sha256"].items():
        fp = OUT / "models" / name
        assert fp.exists(), f"Missing checkpoint {fp}"
        assert sha256(fp) == h, f"Live SHA mismatch for {name}"
    assert sha256(ROOT / "afterimage_3d" / "run_3d_benchmark.py") == t["runner_sha256"]
    assert sha256(ROOT / "afterimage_3d" / "env3d.py") == t["env_sha256"]

    phys = e.verify_3d_occlusion_physics("test")
    assert phys["max_occl_pixel_l1"] == 0.0 and phys["min_vis_pixel_l1"] > 0.5, f"Physics proof failed: {phys}"

    rev = t["viewpoint_reversal"]
    d_def = t["regimes"]["default_cam_on"]["policies"]
    d_hs = t["regimes"]["high_stakes_ood"]["policies"]
    d_bo = t["regimes"]["cam_off_blackout"]["policies"]
    on_sm = t["online"]["summary"]["lens_smudge_3d"]["policies"]
    on_pf = t["online"]["summary"]["unfamiliar_purple_pcb"]["policies"]
    print(
        f"[PASS] Afterimage-3D: 12/12 SHA-256 + 3D raycast proof (max_occl_px_L1={phys['max_occl_pixel_l1']}) | "
        f"Obs acc={t['audit']['obs_readable_acc']*100:.1f}% | L1: SlotAttn {t['audit']['slot_attn_l1']:.4f} vs IndepSlot {t['audit']['indep_slot_l1']:.4f}\n"
        f"  Viewpoint Reversal: Afterimage-3D {rev['Afterimage-3D']*100:.1f}% vs IndepSlot {rev['Indep-Slot-3D']*100:.1f}% vs Static-B2F {rev['Static-BackToFront']*100:.1f}% vs Shortest {rev['Shortest-Path-3D']*100:.1f}%\n"
        f"  default_cam_on : Afterimage {d_def['Afterimage-3D']['ret']:+.2f} ({d_def['Afterimage-3D']['opt_match']*100:.1f}% opt) vs Indep {d_def['Indep-Slot-3D']['ret']:+.2f} vs Static-B2F {d_def['Static-BackToFront']['ret']:+.2f} vs Shortest {d_def['Shortest-Path-3D']['ret']:+.2f}\n"
        f"  high_stakes_ood: Afterimage {d_hs['Afterimage-3D']['ret']:+.2f} vs Cond-N {d_hs['Cond-Neural-3D']['ret']:+.2f} | blackout: Afterimage {d_bo['Afterimage-3D']['ret']:+.2f} vs Shortest {d_bo['Shortest-Path-3D']['ret']:+.2f}\n"
        f"  Online ActiveCal: smudge {on_sm['ActiveCal-3D']['ret']:+.2f} ({on_sm['ActiveCal-3D']['defect']*100:.1f}% def) vs Static {on_sm['Static-Afterimage-3D']['ret']:+.2f} | "
        f"unfam_pcb {on_pf['ActiveCal-3D']['ret']:+.2f} ({on_pf['ActiveCal-3D']['defect']*100:.1f}% def) vs Static {on_pf['Static-Afterimage-3D']['ret']:+.2f}"
    )


if __name__ == "__main__":
    main()
