"""Independently replay B1.5 shots from reset, without restoring the cached cut state."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .env_hidden_collision import HiddenCollisionEnv


def check(root):
    data = json.loads((root/"dataset.json").read_text())
    with np.load(root/"truth.npz") as f:
        expected = f["rows"]
    env = HiddenCollisionEnv(196)
    checked = frames = 0
    max_error = 0.
    try:
        for i, meta in enumerate(data["families"]):
            lay = meta["layout"]
            with np.load(root/f"family_{i:03d}.npz") as f:
                first, menu, rgb = f["first"], f["menu"], f["rgb"]
            silent = {}
            for j in range(4):
                for k, shot in enumerate(menu):
                    env.reset_layout(lay["arch_xy"], lay["home_xy"], meta["starts"][j//2],
                                     lay["dist0_xy"], lay["dist1_xy"], lay["light_scale"])
                    if k == 0:
                        np.testing.assert_array_equal(env.render_rgb(), rgb[j, 0])
                    for t, command in enumerate(first[j % 2], 1):
                        state = env.step(command, count_seg=False)
                        mj.mj_forward(env.model, env.data)
                        if k == 0:
                            image = env.render_rgb()
                            if t <= 6:
                                np.testing.assert_array_equal(image, rgb[j,t])
                            if t >= 6:
                                np.testing.assert_array_equal(image, silent.setdefault(t, image))
                                if (env.count_target_visible_pixels() or state.target_lin_speed >= .02
                                        or state.target_ang_speed >= .05):
                                    raise ValueError(("invalid delay", i,j,t))
                                frames += 1
                    # Integrate straight through instead of cloning any simulator state.
                    contacts = [env.step(a, count_seg=False).pusher_target_contact for a in shot]
                    mj.mj_forward(env.model, env.data)
                    xy = env.data.qpos[2:4] - lay["arch_xy"]
                    exit_ok = xy[0] > .13 and env.count_target_visible_pixels() >= 20
                    row = expected[i,j,k]
                    if bool(row[0]) != any(contacts) or bool(row[1]) != exit_ok:
                        raise ValueError(("wrong event", i,j,k))
                    max_error = max(max_error, float(np.max(np.abs(row[2:]-xy))))
                    checked += 1
    finally:
        env.close()
    if max_error > 1e-7:
        raise ValueError(f"Replay error {max_error} m")
    result = dict(episodes=checked, silent_frames=frames, max_final_coordinate_error_m=max_error)
    print(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/gate-b15/dev"))
    check(parser.parse_args().root)
