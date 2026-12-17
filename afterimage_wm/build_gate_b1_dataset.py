"""Build & Cache Segmentation-Verified, Bit-Exact Gate B1 Hidden-Collision Dataset with Frozen DINOv2-Small.

Produces strictly disjoint splits under `runs/gate-b1/data/`:
  - `train.pt`: 100 T2 fork pairs (200 eps) + 60 T1 matched-action pairs (120 eps) + 100 ref eps (zero & mean action)
  - `val.pt`: 20 T2 fork pairs (40 eps) + 12 T1 matched-action pairs (24 eps)
  - `test_t2_in_delay.pt`: 32 held-out T2 fork pairs (64 eps, D in {4, 6, 8})
  - `test_t2_long12.pt`: 24 held-out T2 fork pairs (48 eps, D = 12, strictly longer than training!)
  - `test_t2_heldout_action.pt`: 24 held-out T2 fork pairs (48 eps, unseen push power / offset / shot jitter)
  - `test_t1_matched_action.pt`: 32 held-out T1 matched-action visual-cue pairs (64 eps, identical actions in each pair!)

Every single accepted pair is verified for:
  - 0 target segmentation pixels throughout the entire silent delay [6..6+delay]
  - target linear speed < 0.02 m/s and angular speed < 0.05 rad/s during silent delay
  - BIT-EXACT RGB equality (max_abs_diff == 0) between sibling frames across the entire silent delay
  - Balanced hit/miss pair verified via MuJoCo substep `g_pusher <-> g_target` contact + visible far-side emergence
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from afterimage_wm.env_hidden_collision import (
    HiddenCollisionEnv,
    build_fork_action_sequence,
    build_matched_action_observed_pair,
    rollout_episode,
    sample_layout_params,
)
from afterimage_wm.gate_a5_benchmark import FrozenDINOv2Small

DATA_DIR = Path("runs/gate-b1/data")
EVIDENCE_DIR = Path("docs/evidence/afterimage-wm-gate-b1")


def compute_arch_patch_mask(env: HiddenCollisionEnv, layout: dict) -> np.ndarray:
    """Return boolean (196,) mask of 14x14 patches overlapping the opaque bridge roof."""
    env.reset_layout(
        arch_xy=layout["arch_xy"],
        pusher_xy=layout["home_xy"],
        target_xy=layout["target0_xy"],
        dist0_xy=layout["dist0_xy"],
        dist1_xy=layout["dist1_xy"],
        light_scale=layout["light_scale"],
    )
    g_roof = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "arch_roof")
    env.renderer.enable_segmentation_rendering()
    env.renderer.update_scene(env.data, camera="overhead")
    seg = env.renderer.render()
    env.renderer.disable_segmentation_rendering()
    pix = (seg[:, :, 0] == g_roof) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    return pix.reshape(14, 14, 14, 14).any(axis=(1, 3)).reshape(196)


def generate_t2_pairs(
    env: HiddenCollisionEnv,
    n_pairs: int,
    seed: int,
    split_mode: str,
    delays: list[int],
    pwr_range: tuple[float, float],
    y_off_range: tuple[float, float],
    jitter_max: float,
    shot_spd_range: tuple[float, float] = (0.96, 1.04),
    scene_id_base: int = 10000,
    include_refs: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """Generate `n_pairs` strictly verified T2 (Imagined Counterfactual Fork) pairs."""
    rng = np.random.default_rng(seed)
    pairs = []
    ref_eps = []
    attempts = 0
    rejected = 0
    max_delay_rgb_diff_seen = 0
    max_t0_rgb_diff_seen = 0
    max_lin_spd_seen = 0.0
    max_ang_spd_seen = 0.0

    while len(pairs) < n_pairs:
        attempts += 1
        lay = sample_layout_params(rng, split_mode)
        delay = int(delays[len(pairs) % len(delays)])
        # Balance shot_sign (+1 vs -1) exactly across pairs!
        shot_sign = +1 if (len(pairs) % 2 == 0) else -1
        pwr = float(rng.uniform(pwr_range[0], pwr_range[1]))
        y_off = float(rng.uniform(y_off_range[0], y_off_range[1]))
        jy = float(rng.uniform(-jitter_max, jitter_max))
        s_spd = float(rng.uniform(shot_spd_range[0], shot_spd_range[1]))

        a_up = build_fork_action_sequence(
            lay, +1, shot_sign, delay, push_power=pwr, push_y_offset=y_off, shot_y_jitter=jy, shot_speed_scale=s_spd
        )
        a_dn = build_fork_action_sequence(
            lay, -1, shot_sign, delay, push_power=pwr, push_y_offset=y_off, shot_y_jitter=jy, shot_speed_scale=s_spd
        )
        r_up = rollout_episode(env, lay, a_up, delay, render_rgb=True, count_seg=True)
        r_dn = rollout_episode(env, lay, a_dn, delay, render_rgb=True, count_seg=True)

        t0_diff = int(np.abs(r_up["rgbs"][0].astype(np.int16) - r_dn["rgbs"][0].astype(np.int16)).max())
        d_diff = int(
            np.abs(r_up["rgbs"][6 : 6 + delay + 1].astype(np.int16) - r_dn["rgbs"][6 : 6 + delay + 1].astype(np.int16)).max()
        )
        hit_r, miss_r = (r_up, r_dn) if shot_sign == +1 else (r_dn, r_up)
        good = (
            t0_diff == 0
            and d_diff == 0
            and r_up["delay_all_zero_px"]
            and r_dn["delay_all_zero_px"]
            and r_up["delay_max_lin_speed"] < 0.02
            and r_dn["delay_max_lin_speed"] < 0.02
            and r_up["delay_max_ang_speed"] < 0.05
            and r_dn["delay_max_ang_speed"] < 0.05
            and r_up["entry_visible_px_t0"] >= 60
            and hit_r["phase3_collision"]
            and hit_r["exited_far_side"]
            and (not miss_r["phase3_collision"])
            and (not miss_r["exited_far_side"])
            and (miss_r["final_visible_px"] == 0)
        )
        if not good:
            rejected += 1
            continue

        max_delay_rgb_diff_seen = max(max_delay_rgb_diff_seen, d_diff)
        max_t0_rgb_diff_seen = max(max_t0_rgb_diff_seen, t0_diff)
        max_lin_spd_seen = max(max_lin_spd_seen, r_up["delay_max_lin_speed"], r_dn["delay_max_lin_speed"])
        max_ang_spd_seen = max(max_ang_spd_seen, r_up["delay_max_ang_speed"], r_dn["delay_max_ang_speed"])
        arch_mask = compute_arch_patch_mask(env, lay)

        pair_id = scene_id_base + len(pairs)
        # Randomize branch slot order (0 vs 1) so branch index leaks zero label info!
        flip_order = bool(rng.integers(0, 2))
        items = [
            (+1, a_up, r_up),
            (-1, a_dn, r_dn),
        ]
        if flip_order:
            items = [items[1], items[0]]

        ax, ay = lay["arch_xy"]
        pair_rec = {
            "pair_id": pair_id,
            "kind": "t2_fork",
            "delay": delay,
            "shot_sign": shot_sign,
            "arch_xy": [ax, ay],
            "home_xy": list(lay["home_xy"]),
            "arch_patch_mask": arch_mask,
            "branches": [],
        }
        for b_idx, (p_sign, acts, rr) in enumerate(items):
            fx, fy = rr["final_target_xy"]
            pair_rec["branches"].append({
                "branch_idx": b_idx,
                "push_sign": p_sign,
                "actions": acts.astype(np.float32),
                "rgbs": rr["rgbs"],
                "phase3_collision": bool(rr["phase3_collision"]),
                "exited_far_side": bool(rr["exited_far_side"]),
                "final_target_rel_xy": [float(fx - ax), float(fy - ay)],
                "final_target_xy": [float(fx), float(fy)],
                "hidden_stop_rel_xy": [float(rr["hidden_stop_xy"][0] - ax), float(rr["hidden_stop_xy"][1] - ay)],
                "final_visible_px": int(rr["final_visible_px"]),
                "delay_max_px": int(rr["seg_px"][6 : 6 + delay + 1].max()),
            })
        pairs.append(pair_rec)

        if include_refs:
            # Train reference rollouts: half zero-action (hold home), half executed mean-action!
            if len(pairs) % 2 == 1:
                a_ref = np.tile(np.array(lay["home_xy"], dtype=np.float32), (len(a_up), 1))
                ref_kind = "zero_action"
            else:
                a_ref = (0.5 * (a_up + a_dn)).astype(np.float32)
                ref_kind = "mean_action"
            r_ref = rollout_episode(env, lay, a_ref, delay, render_rgb=True, count_seg=True)
            fx, fy = r_ref["final_target_xy"]
            ref_eps.append({
                "pair_id": pair_id,
                "kind": f"ref_{ref_kind}",
                "delay": delay,
                "arch_xy": [ax, ay],
                "home_xy": list(lay["home_xy"]),
                "arch_patch_mask": arch_mask,
                "actions": a_ref,
                "rgbs": r_ref["rgbs"],
                "phase3_collision": bool(r_ref["phase3_collision"]),
                "exited_far_side": bool(r_ref["exited_far_side"]),
                "final_target_rel_xy": [float(fx - ax), float(fy - ay)],
            })

    stats = {
        "n_pairs": len(pairs),
        "attempts": attempts,
        "rejected": rejected,
        "acceptance_rate": round(len(pairs) / max(1, attempts), 4),
        "max_t0_rgb_diff": max_t0_rgb_diff_seen,
        "max_delay_rgb_diff": max_delay_rgb_diff_seen,
        "max_delay_lin_speed": round(max_lin_spd_seen, 5),
        "max_delay_ang_speed": round(max_ang_spd_seen, 5),
        "n_ref_eps": len(ref_eps),
    }
    return pairs, ref_eps, stats


def generate_t1_matched_pairs(
    env: HiddenCollisionEnv,
    n_pairs: int,
    seed: int,
    split_mode: str,
    delays: list[int],
    scene_id_base: int = 60000,
) -> tuple[list[dict], dict]:
    """Generate `n_pairs` strictly verified T1 (Observed Event, Action-Matched Visual-Cue) pairs."""
    rng = np.random.default_rng(seed)
    pairs = []
    attempts = 0
    rejected = 0
    max_delay_rgb_diff_seen = 0
    max_lin_spd_seen = 0.0
    max_ang_spd_seen = 0.0

    while len(pairs) < n_pairs:
        attempts += 1
        lay = sample_layout_params(rng, split_mode)
        delay = int(delays[len(pairs) % len(delays)])
        shot_sign = +1 if (len(pairs) % 2 == 0) else -1
        spd = float(rng.uniform(1.36, 1.58))
        jy = float(rng.uniform(-0.012, 0.012))

        p_up, p_dn = build_matched_action_observed_pair(
            lay, shot_sign, delay, entry_speed=spd, lane_sep=0.068, shot_y_jitter=jy
        )
        assert np.array_equal(p_up["actions"], p_dn["actions"]), "Matched-action pair must have identical actions!"
        r_up = rollout_episode(
            env, lay, p_up["actions"], delay, target0_xy=p_up["target0_xy"], target0_vel_xy=p_up["target0_vel_xy"]
        )
        r_dn = rollout_episode(
            env, lay, p_dn["actions"], delay, target0_xy=p_dn["target0_xy"], target0_vel_xy=p_dn["target0_vel_xy"]
        )
        d_diff = int(
            np.abs(r_up["rgbs"][6 : 6 + delay + 1].astype(np.int16) - r_dn["rgbs"][6 : 6 + delay + 1].astype(np.int16)).max()
        )
        hit_r, miss_r = (r_up, r_dn) if shot_sign == +1 else (r_dn, r_up)
        good = (
            d_diff == 0
            and r_up["delay_all_zero_px"]
            and r_dn["delay_all_zero_px"]
            and r_up["delay_max_lin_speed"] < 0.02
            and r_dn["delay_max_lin_speed"] < 0.02
            and r_up["delay_max_ang_speed"] < 0.05
            and r_dn["delay_max_ang_speed"] < 0.05
            and r_up["entry_visible_px_t0"] >= 60
            and r_dn["entry_visible_px_t0"] >= 60
            and hit_r["phase3_collision"]
            and hit_r["exited_far_side"]
            and (not miss_r["phase3_collision"])
            and (not miss_r["exited_far_side"])
            and (miss_r["final_visible_px"] == 0)
        )
        if not good:
            rejected += 1
            continue

        max_delay_rgb_diff_seen = max(max_delay_rgb_diff_seen, d_diff)
        max_lin_spd_seen = max(max_lin_spd_seen, r_up["delay_max_lin_speed"], r_dn["delay_max_lin_speed"])
        max_ang_spd_seen = max(max_ang_spd_seen, r_up["delay_max_ang_speed"], r_dn["delay_max_ang_speed"])
        arch_mask = compute_arch_patch_mask(env, lay)

        pair_id = scene_id_base + len(pairs)
        flip_order = bool(rng.integers(0, 2))
        items = [(+1, p_up["actions"], r_up), (-1, p_dn["actions"], r_dn)]
        if flip_order:
            items = [items[1], items[0]]

        ax, ay = lay["arch_xy"]
        pair_rec = {
            "pair_id": pair_id,
            "kind": "t1_matched_action",
            "delay": delay,
            "shot_sign": shot_sign,
            "arch_xy": [ax, ay],
            "home_xy": list(lay["home_xy"]),
            "arch_patch_mask": arch_mask,
            "branches": [],
        }
        for b_idx, (l_sign, acts, rr) in enumerate(items):
            fx, fy = rr["final_target_xy"]
            pair_rec["branches"].append({
                "branch_idx": b_idx,
                "push_sign": l_sign,
                "actions": acts.astype(np.float32),
                "rgbs": rr["rgbs"],
                "phase3_collision": bool(rr["phase3_collision"]),
                "exited_far_side": bool(rr["exited_far_side"]),
                "final_target_rel_xy": [float(fx - ax), float(fy - ay)],
                "final_target_xy": [float(fx), float(fy)],
                "hidden_stop_rel_xy": [float(rr["hidden_stop_xy"][0] - ax), float(rr["hidden_stop_xy"][1] - ay)],
                "final_visible_px": int(rr["final_visible_px"]),
                "delay_max_px": int(rr["seg_px"][6 : 6 + delay + 1].max()),
            })
        pairs.append(pair_rec)

    stats = {
        "n_pairs": len(pairs),
        "attempts": attempts,
        "rejected": rejected,
        "acceptance_rate": round(len(pairs) / max(1, attempts), 4),
        "max_delay_rgb_diff": max_delay_rgb_diff_seen,
        "max_delay_lin_speed": round(max_lin_spd_seen, 5),
        "max_delay_ang_speed": round(max_ang_spd_seen, 5),
    }
    return pairs, stats


def encode_and_save_split(
    dino: FrozenDINOv2Small,
    out_path: Path,
    pairs: list[dict],
    ref_eps: list[dict] | None = None,
) -> dict:
    """Encode all RGB frames in `pairs` (and optional `ref_eps`) with frozen DINOv2-Small and save compact `.pt`."""
    all_imgs = []
    slices = []
    cur = 0
    for p in pairs:
        for br in p["branches"]:
            n_f = len(br["rgbs"])
            all_imgs.append(br["rgbs"])
            slices.append((cur, cur + n_f))
            cur += n_f
    if ref_eps:
        for r in ref_eps:
            n_f = len(r["rgbs"])
            all_imgs.append(r["rgbs"])
            slices.append((cur, cur + n_f))
            cur += n_f

    cat = np.concatenate(all_imgs, axis=0)
    z_all = dino.encode(cat, batch_size=128)  # (TotalFrames, 196, 384) float16

    # Replace heavy uint8 rgbs with compact slice pointers & drop rgbs from saved dict
    idx = 0
    clean_pairs = []
    for p in pairs:
        cp = {k: v for k, v in p.items() if k != "branches"}
        cp["arch_patch_mask"] = p["arch_patch_mask"].astype(bool)
        cp["branches"] = []
        for br in p["branches"]:
            s0, s1 = slices[idx]
            idx += 1
            cbr = {k: v for k, v in br.items() if k != "rgbs"}
            cbr["frame_slice"] = [s0, s1]
            cp["branches"].append(cbr)
        clean_pairs.append(cp)

    clean_refs = []
    if ref_eps:
        for r in ref_eps:
            s0, s1 = slices[idx]
            idx += 1
            cr = {k: v for k, v in r.items() if k != "rgbs"}
            cr["arch_patch_mask"] = r["arch_patch_mask"].astype(bool)
            cr["frame_slice"] = [s0, s1]
            clean_refs.append(cr)

    payload = {
        "z_tokens_f16": torch.from_numpy(z_all),  # (TotalFrames, 196, 384) float16
        "pairs": clean_pairs,
        "refs": clean_refs,
    }
    torch.save(payload, out_path)
    return {"file": str(out_path), "total_frames": int(len(z_all)), "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2)}


def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Gate B1 Data] Building splits on {dev}...")
    env = HiddenCollisionEnv(196)
    dino = FrozenDINOv2Small(dev)

    summary = {"splits": {}, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. Train split: 96 T2 fork pairs + 56 T1 matched-action pairs + 96 ref episodes
    tr_t2, tr_refs, st_tr_t2 = generate_t2_pairs(
        env, n_pairs=96, seed=10101, split_mode="train", delays=[4, 6, 8],
        pwr_range=(0.90, 1.10), y_off_range=(0.010, 0.012), jitter_max=0.012,
        scene_id_base=10000, include_refs=True,
    )
    tr_t1, st_tr_t1 = generate_t1_matched_pairs(
        env, n_pairs=56, seed=10202, split_mode="train", delays=[4, 6, 8], scene_id_base=15000,
    )
    tr_save = encode_and_save_split(dino, DATA_DIR / "train.pt", tr_t2 + tr_t1, tr_refs)
    summary["splits"]["train"] = {"t2": st_tr_t2, "t1": st_tr_t1, "cache": tr_save}
    print(f"  train done: {tr_save} | T2 acc={st_tr_t2['acceptance_rate']} T1 acc={st_tr_t1['acceptance_rate']}")
    del tr_t2, tr_t1, tr_refs

    # 2. Val split: 18 T2 fork pairs + 12 T1 matched-action pairs (disjoint layouts!)
    va_t2, _, st_va_t2 = generate_t2_pairs(
        env, n_pairs=18, seed=20101, split_mode="heldout_layout", delays=[4, 6, 8],
        pwr_range=(0.90, 1.10), y_off_range=(0.010, 0.012), jitter_max=0.012, scene_id_base=20000,
    )
    va_t1, st_va_t1 = generate_t1_matched_pairs(
        env, n_pairs=12, seed=20202, split_mode="heldout_layout", delays=[4, 6, 8], scene_id_base=25000,
    )
    va_save = encode_and_save_split(dino, DATA_DIR / "val.pt", va_t2 + va_t1)
    summary["splits"]["val"] = {"t2": st_va_t2, "t1": st_va_t1, "cache": va_save}
    print(f"  val done: {va_save}")
    del va_t2, va_t1

    # 3. Held-out Test 2 (In-range delays D in {4, 6, 8}, held-out layouts)
    te_t2, _, st_te_t2 = generate_t2_pairs(
        env, n_pairs=36, seed=30101, split_mode="heldout_layout", delays=[4, 6, 8],
        pwr_range=(0.90, 1.10), y_off_range=(0.010, 0.012), jitter_max=0.012, scene_id_base=30000,
    )
    # Save first 2 held-out T2 pairs' raw RGB frames for publication/demo storyboards!
    np.savez_compressed(
        DATA_DIR / "sample_heldout_rgb.npz",
        pair0_b0=te_t2[0]["branches"][0]["rgbs"],
        pair0_b1=te_t2[0]["branches"][1]["rgbs"],
        pair1_b0=te_t2[1]["branches"][0]["rgbs"],
        pair1_b1=te_t2[1]["branches"][1]["rgbs"],
        pair0_meta=json.dumps({k: v for k, v in te_t2[0].items() if k not in ("branches", "arch_patch_mask")}),
    )
    te_t2_save = encode_and_save_split(dino, DATA_DIR / "test_t2_in_delay.pt", te_t2)
    summary["splits"]["test_t2_in_delay"] = {"t2": st_te_t2, "cache": te_t2_save}
    print(f"  test_t2_in_delay done: {te_t2_save}")
    del te_t2

    # 4. Held-out Test 2 (Long delay D = 12, strictly longer than training max D = 8!)
    te_l12, _, st_te_l12 = generate_t2_pairs(
        env, n_pairs=24, seed=40101, split_mode="heldout_layout", delays=[12],
        pwr_range=(0.90, 1.10), y_off_range=(0.010, 0.012), jitter_max=0.012, scene_id_base=40000,
    )
    te_l12_save = encode_and_save_split(dino, DATA_DIR / "test_t2_long12.pt", te_l12)
    summary["splits"]["test_t2_long12"] = {"t2": st_te_l12, "cache": te_l12_save}
    print(f"  test_t2_long12 done: {te_l12_save}")
    del te_l12

    # 5. Held-out Test 2 (Unseen Action Family: shifted push power/offset & wider shot jitter!)
    te_act, _, st_te_act = generate_t2_pairs(
        env, n_pairs=24, seed=50101, split_mode="heldout_layout", delays=[4, 6, 8],
        pwr_range=(0.84, 1.16), y_off_range=(0.009, 0.013), jitter_max=0.016,
        shot_spd_range=(0.92, 1.08), scene_id_base=50000,
    )
    te_act_save = encode_and_save_split(dino, DATA_DIR / "test_t2_heldout_action.pt", te_act)
    summary["splits"]["test_t2_heldout_action"] = {"t2": st_te_act, "cache": te_act_save}
    print(f"  test_t2_heldout_action done: {te_act_save}")
    del te_act

    # 6. Held-out Test 1 (Action-Matched Visual-Cue Pairs across D in {4, 6, 8, 12}!)
    te_t1, st_te_t1 = generate_t1_matched_pairs(
        env, n_pairs=32, seed=60101, split_mode="heldout_layout", delays=[4, 6, 8, 12], scene_id_base=60000,
    )
    te_t1_save = encode_and_save_split(dino, DATA_DIR / "test_t1_matched_action.pt", te_t1)
    summary["splits"]["test_t1_matched_action"] = {"t1": st_te_t1, "cache": te_t1_save}
    print(f"  test_t1_matched_action done: {te_t1_save}")
    del te_t1

    env.close()
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (EVIDENCE_DIR / "dataset_integrity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gate B1 Data] Complete in {summary['elapsed_sec']}s -> {EVIDENCE_DIR / 'dataset_integrity.json'}")


if __name__ == "__main__":
    main()
