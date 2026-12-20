"""Gate B1.5 development benchmark. Generate inputs separately from MuJoCo scoring truth."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .env_hidden_collision import HiddenCollisionEnv, build_fork_action_sequence, sample_layout_params

DEFAULT_ROOT = Path("runs/gate-b15/dev")
# 25 nominal actions. Adjacent actions share a perturbation endpoint.
GRID_MM = np.arange(-125, 126, 5)
NOMINAL = np.arange(1, len(GRID_MM), 2)
TRIPLETS = NOMINAL[:, None] + [-1, 0, 1]
PROTOCOL = "b15-crossed-v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sample_family(rng, delay):
    layout = sample_layout_params(rng, "heldout_layout")
    tx, ty = layout["target0_xy"]
    x = tx + rng.uniform(-.006, .006)
    center = ty + rng.uniform(-.002, .002)
    dy = rng.uniform(.0035, .0085)
    starts = [(x, center - dy), (x, center + dy)]
    power = rng.uniform(.91, 1.09)
    off = rng.uniform(.004, .012)
    speed = rng.uniform(.92, 1.08)
    # The follow-up menu, including x-speed, is independent of the first push.
    actions = []
    for sign in (-1, 1):
        a = build_fork_action_sequence(layout, sign, 1, delay, push_power=power,
                                       push_y_offset=off, shot_speed_scale=speed)
        actions.append(a)
    first = np.stack(actions)[:, :-7]
    menu = np.repeat(actions[0][None, -7:], len(GRID_MM), axis=0)
    menu[:, :, 1] = layout["home_xy"][1] + GRID_MM[:, None] / 1000
    if np.any(np.abs(np.concatenate([first.reshape(-1, 2), menu.reshape(-1, 2)])) > [.41, .38]):
        raise ValueError("Command outside actuator bounds")
    return layout, starts, first, menu


def capture(env, layout, starts, first):
    """Reject invalid physics or nonmatching pixels only. Never inspect future shot labels."""
    frames, states, hidden_xy = [], [], []
    vmax = wmax = 0.
    reference = None
    spec = mj.mjtState.mjSTATE_INTEGRATION
    for start in starts:
        for commands in first:
            env.reset_layout(layout["arch_xy"], layout["home_xy"], start, layout["dist0_xy"],
                             layout["dist1_xy"], layout["light_scale"])
            if env.count_target_visible_pixels() < 60:
                return "entry_invisible"
            rgb = [env.render_rgb()]
            delay_frames = []
            touched = False
            for t, control in enumerate(commands, 1):
                info = env.step(control, count_seg=False)
                touched |= info.pusher_target_contact
                mj.mj_forward(env.model, env.data)
                frame = env.render_rgb()
                if t <= 6:
                    rgb.append(frame)
                if t >= 6:
                    if env.count_target_visible_pixels():
                        return "visible_during_delay"
                    vmax = max(vmax, info.target_lin_speed)
                    wmax = max(wmax, info.target_ang_speed)
                    if vmax >= .02 or wmax >= .05:
                        return "moving_during_delay"
                    delay_frames.append(frame)
            if not touched:
                return "no_entry_contact"
            if reference is None:
                reference = np.stack(delay_frames)
            elif not np.array_equal(reference, delay_frames):
                return "different_delay_rgb"
            state = np.empty(mj.mj_stateSize(env.model, spec))
            mj.mj_getState(env.model, env.data, state, spec)
            states.append(state)
            frames.append(np.stack(rgb))
            hidden_xy.append((env.data.qpos[2:4] - layout["arch_xy"]).tolist())
    if not all(np.array_equal(frames[i][0], frames[i + 1][0]) for i in (0, 2)):
        raise AssertionError("The first action changed a pre-action image")
    changed = int((np.abs(frames[0][0].astype(int) - frames[2][0]).max(-1) >= 12).sum())
    if changed < 8:
        return "indistinguishable_geometry"
    return np.stack(frames), states, dict(hidden_xy=hidden_xy, max_linear=vmax, max_angular=wmax,
                                          changed_start_pixels=changed, delay_rgb_max_diff=0,
                                          visible_delay_pixels=0, checked_frames=4 * len(reference))


def score_menu(env, state, menu, arch_xy):
    """Restore full integration state (including warm-start) before every candidate."""
    rows = []
    for commands in menu:
        mj.mj_setState(env.model, env.data, state, mj.mjtState.mjSTATE_INTEGRATION)
        touch = False
        for action in commands:
            info = env.step(action, count_seg=False)
            touch |= info.pusher_target_contact
        mj.mj_forward(env.model, env.data)
        xy = env.data.qpos[2:4] - arch_xy
        exited = bool(xy[0] > .13 and env.count_target_visible_pixels() >= 20)
        rows.append([int(touch), int(exited), *xy.tolist()])
    return rows


def build(root, n, seed):
    if n < 1:
        raise ValueError("At least one family is required")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use a new empty output directory to preserve the previous run")
    env = HiddenCollisionEnv(196)
    start = time.perf_counter()
    families, labels, files = [], [], {}
    rejects = Counter()
    rng = np.random.default_rng(seed)
    try:
        while len(families) < n:
            i = len(families)
            if sum(rejects.values()) > 20*n:
                raise RuntimeError(dict(rejects))
            delay = (4, 6, 8, 12)[i % 4]
            layout, starts, first, menu = sample_family(rng, delay)
            result = capture(env, layout, starts, first)
            if isinstance(result, str):
                rejects[result] += 1
                continue
            frames, states, checks = result
            name = f"family_{i:03d}.npz"
            # The inference file contains no labels, physical states or post-cut images.
            np.savez_compressed(root / name, rgb=frames, first=first, menu=menu,
                                home=np.array(layout["home_xy"], dtype=np.float32))
            files[name] = digest(root / name)
            truth = [score_menu(env, s, menu, layout["arch_xy"]) for s in states]
            labels.append(truth)
            families.append(dict(id=i, delay=delay, layout=layout, starts=starts, **checks))
            print(f"{i+1}/{n} families, {sum(rejects.values())} rejected, "
                  f"{time.perf_counter()-start:.1f}s", flush=True)
    finally:
        env.close()
    np.savez_compressed(root / "truth.npz", rows=np.array(labels))
    files["truth.npz"] = digest(root / "truth.npz")
    report = dict(protocol=PROTOCOL, split="development", seed=seed, grid_mm=GRID_MM.tolist(),
                  fields=["contact", "exit", "final_x_rel_m", "final_y_rel_m"],
                  rejected=dict(rejects), families=families, files=files, mujoco=mj.__version__,
                  seconds=round(time.perf_counter()-start, 2), bytes=sum((root/f).stat().st_size for f in files))
    write_json(root / "dataset.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--families", type=int, default=16)
    parser.add_argument("--seed", type=int, default=151217)
    args = parser.parse_args()
    build(args.root, args.families, args.seed)
