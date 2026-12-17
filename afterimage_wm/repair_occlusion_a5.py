"""Repaired Gate A.5 Occlusion/Disocclusion Supplement (fixing the 90-deg rotated bridge leg bug).

Verifies via exact MuJoCo `xpos` physics assertions that the red block genuinely enters underneath the
opaque bridge roof (fully occluded) and re-emerges on the far side across sibling trajectories,
re-runs DINOv2-Small representation & deployable router diagnostics, preserves the original broken-arch
record for transparency, and updates `manifest_gate_a5.json`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from afterimage_wm.env_tabletop_mj import CloneableTabletopMJ
from afterimage_wm.gate_a5_benchmark import (
    D_DINO,
    GRID,
    K_GRID,
    N_PATCH,
    OUT_DIR,
    FrozenDINOv2Small,
    _rgb_patch_diff_mask,
    evaluate_deployable_router,
    evaluate_representation_regime,
)


def main() -> int:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = CloneableTabletopMJ(render_size=196)
    dino = FrozenDINOv2Small(device)

    N_SC, N_BR, H = 12, 32, 12
    rng = np.random.default_rng(2099)
    rgb_init = np.zeros((N_SC, 196, 196, 3), dtype=np.uint8)
    rgb_ref = np.zeros((N_SC, H, 196, 196, 3), dtype=np.uint8)
    rgb_sib = np.zeros((N_SC, N_BR, H, 196, 196, 3), dtype=np.uint8)
    rgb_goal = np.zeros((N_SC, 196, 196, 3), dtype=np.uint8)
    actions_sib = np.zeros((N_SC, N_BR, H, 2), dtype=np.float32)
    actions_ref = np.zeros((N_SC, H, 2), dtype=np.float32)

    n_entered_under = 0
    n_emerged_far = 0
    n_stopped_under = 0
    vis_sample_pick = None

    for s in range(N_SC):
        arch_xy = (float(rng.uniform(0.06, 0.11)), float(rng.uniform(-0.04, 0.04)))
        # Line up pusher -> red obj0 directly facing the open +X tunnel mouth!
        p_xy = (arch_xy[0] - 0.25, arch_xy[1] + float(rng.uniform(-0.015, 0.015)))
        o0 = (arch_xy[0] - 0.155, arch_xy[1] + float(rng.uniform(-0.012, 0.012)))
        o1 = (float(rng.uniform(-0.22, -0.08)), float(rng.uniform(0.20, 0.28)))
        o2 = (float(rng.uniform(0.05, 0.22)), float(rng.uniform(-0.26, -0.18)))
        o3 = (float(rng.uniform(-0.26, -0.14)), float(rng.uniform(-0.24, -0.16)))

        env.reset_layout(p_xy, [o0, o1, o2, o3], arch_xy=arch_xy, light_scale=1.0)
        init_st = env.get_state()
        rgb_init[s] = env.render()

        env.set_state(init_st)
        for t in range(H):
            env.step((0.0, 0.0))
            rgb_ref[s, t] = env.render()

        for b in range(N_BR):
            # Mix of straight-through tunnel shots, medium shots stopping UNDER the bridge, and angled misses!
            ang = float(rng.uniform(-0.48, 0.48))
            spd = float(rng.uniform(0.075, 0.165))
            dx0, dy0 = spd * math.cos(ang), spd * math.sin(ang)
            push_steps = int(rng.choice([3, 4, 5, 6, 7]))
            a_seq = np.zeros((H, 2), dtype=np.float32)
            for t in range(push_steps):
                a_seq[t] = [dx0, dy0]
            actions_sib[s, b] = a_seq

            env.set_state(init_st)
            entered = False
            emerged = False
            for t in range(H):
                env.step(a_seq[t])
                rgb_sib[s, b, t] = env.render()
                pos0 = env.get_obj_positions()[0]
                if abs(pos0[0] - arch_xy[0]) < 0.085 and abs(pos0[1] - arch_xy[1]) < 0.065:
                    entered = True
                if entered and (pos0[0] > arch_xy[0] + 0.098):
                    emerged = True
            pos_end = env.get_obj_positions()[0]
            stopped_under = entered and (abs(pos_end[0] - arch_xy[0]) < 0.088 and abs(pos_end[1] - arch_xy[1]) < 0.068)
            n_entered_under += int(entered)
            n_emerged_far += int(emerged)
            n_stopped_under += int(stopped_under)
            if vis_sample_pick is None and entered and emerged:
                vis_sample_pick = (s, b)

        g_b = int(rng.integers(0, N_BR))
        rgb_goal[s] = rgb_sib[s, g_b, -1].copy()

    tot_br = N_SC * N_BR
    print(f"[Physics Verification] Entered under bridge: {n_entered_under}/{tot_br} ({100*n_entered_under/tot_br:.1f}%) | Stopped hidden under bridge: {n_stopped_under}/{tot_br} ({100*n_stopped_under/tot_br:.1f}%) | Re-emerged far side: {n_emerged_far}/{tot_br} ({100*n_emerged_far/tot_br:.1f}%)", flush=True)
    assert n_entered_under >= int(0.45 * tot_br), f"Too few under-bridge traversals: {n_entered_under}/{tot_br}"
    assert n_stopped_under >= 20 and n_emerged_far >= 20, f"Need both hidden stops ({n_stopped_under}) and far-side emergences ({n_emerged_far})!"

    z_init = dino.encode(rgb_init).astype(np.float32)
    z_goal = dino.encode(rgb_goal).astype(np.float32)
    z_ref = dino.encode(rgb_ref.reshape(-1, 196, 196, 3)).reshape(N_SC, H, N_PATCH, D_DINO).astype(np.float32)
    z_sib = dino.encode(rgb_sib.reshape(-1, 196, 196, 3)).reshape(N_SC, N_BR, H, N_PATCH, D_DINO)
    rgb_diff = _rgb_patch_diff_mask(rgb_sib, rgb_ref[:, None])

    s_v, b_v = vis_sample_pick if vis_sample_pick is not None else (0, 0)
    err_v = np.sum((z_sib[s_v, b_v].astype(np.float32) - z_ref[s_v]) ** 2, axis=-1)
    vis_update = {
        "tabletop_occlusion_disocclusion__rgb_ref_t4": rgb_ref[s_v, 4].copy(),
        "tabletop_occlusion_disocclusion__rgb_sib_t4": rgb_sib[s_v, b_v, 4].copy(),
        "tabletop_occlusion_disocclusion__rgb_ref_t11": rgb_ref[s_v, 11].copy(),
        "tabletop_occlusion_disocclusion__rgb_sib_t11": rgb_sib[s_v, b_v, 11].copy(),
        "tabletop_occlusion_disocclusion__dino_err_t4": err_v[4].reshape(GRID, GRID),
        "tabletop_occlusion_disocclusion__dino_err_t11": err_v[11].reshape(GRID, GRID),
        "tabletop_occlusion_disocclusion__rgb_mask_t11": rgb_diff[s_v, b_v, 11].reshape(GRID, GRID),
    }
    del rgb_init, rgb_ref, rgb_sib, rgb_goal
    gc.collect()

    ev = evaluate_representation_regime(z_sib, z_ref, z_goal, rgb_diff, None, ks=K_GRID)
    ev["deployable_router_heldout6"] = evaluate_deployable_router(z_init, z_sib, z_ref, z_goal, actions_sib, actions_ref, device)
    ev["physics_traversal_audit"] = {
        "total_trajectories": tot_br,
        "entered_under_bridge": n_entered_under,
        "stopped_hidden_under_bridge": n_stopped_under,
        "re_emerged_far_side": n_emerged_far,
    }

    # Update gate_a5_summary.json preserving legacy broken-arch record transparently!
    summary = json.loads((OUT_DIR / "gate_a5_summary.json").read_text(encoding="utf-8"))
    summary["legacy_blocked_arch_occlusion_bug"] = summary["regimes"]["tabletop_occlusion_disocclusion"]
    summary["regimes"]["tabletop_occlusion_disocclusion"] = ev
    summary["occlusion_repaired_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT_DIR / "gate_a5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Update visual samples NPZ with actual under-bridge emergence example!
    old_vis = dict(np.load(OUT_DIR / "gate_a5_visual_samples.npz"))
    old_vis.update(vis_update)
    np.savez_compressed(OUT_DIR / "gate_a5_visual_samples.npz", **old_vis)

    # Refresh manifest with repaired code + output hashes
    code_files = (
        "afterimage_wm/env_pusht.py",
        "afterimage_wm/env_tabletop_mj.py",
        "afterimage_wm/gate_a5_benchmark.py",
        "afterimage_wm/repair_occlusion_a5.py",
    )
    out_files = ("gate_a5_summary.json", "gate_a5_visual_samples.npz")
    manifest = {
        "completed_utc": summary["occlusion_repaired_utc"],
        "code_sha256_lf": {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in code_files},
        "output_sha256": {f: hashlib.sha256((OUT_DIR / f).read_bytes()).hexdigest() for f in out_files},
    }
    (OUT_DIR / "manifest_gate_a5.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sr32 = ev["modes"]["strict_replace_oracle"]["k=32"]
    pr32 = ev["modes"]["persistent_residual_oracle"]["k=32"]
    ds32 = ev["deployable_router_heldout6"]["strict_replace_deployable"]["k=32"]
    dp32 = ev["deployable_router_heldout6"]["persistent_residual_deployable"]["k=32"]
    print(
        f"[Repaired Occlusion Done in {time.time()-t0:.1f}s] RGB_chg={ev['mean_rgb_changed_patches_t0_t4_t11']} | "
        f"DINO_leak={ev['dinov2_contextual_leakage_mean']*100:.1f}% | "
        f"k=32 Oracle Strict(ret={sr32['retained_energy_mean']*100:.1f}%, top1={sr32['goal_top1_pct']:.0f}%, rho={sr32['goal_spearman']:.3f}) vs "
        f"Persist(ret={pr32['retained_energy_mean']*100:.1f}%, top1={pr32['goal_top1_pct']:.0f}%, rho={pr32['goal_spearman']:.3f}) | "
        f"Deploy k=32 Strict(ret={ds32['retained_energy_mean']*100:.1f}%) vs Persist(ret={dp32['retained_energy_mean']*100:.1f}%)",
        flush=True,
    )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
