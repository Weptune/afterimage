"""Build crossed hidden-puck trajectories before any learning.

Each split contains entire independent families, with one shared action menu for
two positions x two first pushes. RGB frames are deduplicated within each family.
The post-fork frames are targets only. See data_gate_b16.py for the input boundary.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .build_gate_b15 import capture, digest, sample_family, score_menu, write_json
from .env_hidden_collision import HiddenCollisionEnv

ROOT = Path("runs/gate-b16-v2")
PROTOCOL = "b16-crossed-data-v2"
# No final test data is generated here.
SPLITS = {"train": (64, 161701), "val": (16, 161702)}
N_SHOTS = 11


def sample(rng, delay, limited):
    layout, starts, first, full = sample_family(rng, delay)
    # Break any association of row order with the physical direction.
    if rng.integers(2):
        starts.reverse()
    if rng.integers(2):
        first = first[::-1].copy()
    reach = float(full[0, -1, 0] - layout["arch_xy"][0])
    if limited:
        # Preassigned challenge stratum. No filtering on outcomes or solvability.
        # Keep the draft's scene and aim RNG streams aligned for paired auditing.
        rng.random()
        reach = .025
        full[:, :, 0] = layout["home_xy"][0] + (.33+reach)*np.array([0,.28,.56,.82,1,1,1])
    # Cover the full aim range with uniform random offsets inside each bin.
    offsets = ((np.arange(N_SHOTS) + rng.random(N_SHOTS))/N_SHOTS-.5)*.25
    rng.shuffle(offsets)
    menu = np.repeat(full[:1], N_SHOTS, axis=0)
    menu[:, :, 1] = layout["home_xy"][1]+offsets[:, None]
    if (abs(menu) > [.41,.38]).any():
        raise ValueError("Invalid control")
    return layout, starts, first, menu, full, reach


class FrameStore:
    def __init__(self):
        self.table = {}
        self.images = []

    def put(self, image):
        key = image.tobytes()
        if key not in self.table:
            self.table[key] = len(self.images)
            self.images.append(image.copy())
        return self.table[key]


def record(env, source, sample_info, calibration):
    layout, starts, first, menu, full, reach = sample_info
    frames, states, checks = source
    store = FrameStore()
    delay = first.shape[1]-6
    ids = np.empty((4, N_SHOTS, 14+delay), np.int32)
    labels = np.empty((4,N_SHOTS,5),np.float64)
    trajectories = np.empty((4,N_SHOTS,7,4),np.float32)
    arch = np.array(layout["arch_xy"])
    integration = mj.mjtState.mjSTATE_INTEGRATION
    for j, state in enumerate(states):
        # Only the seven observed frames were retained by capture. Get each
        # actual delay frame again, without assuming static pixels across time.
        env.reset_layout(layout["arch_xy"], layout["home_xy"], starts[j//2],
                         layout["dist0_xy"], layout["dist1_xy"], layout["light_scale"])
        prefix = [store.put(frame) for frame in frames[j]]
        for t,cmd in enumerate(first[j%2],1):
            env.step(cmd,count_seg=False)
            mj.mj_forward(env.model, env.data)
            if t>6:
                prefix.append(store.put(env.render_rgb()))
        ids[j,:,:len(prefix)] = prefix
        for k, shot in enumerate(menu):
            mj.mj_setState(env.model, env.data, state, integration)
            for t,cmd in enumerate(shot):
                step = env.step(cmd, count_seg=False)
                mj.mj_forward(env.model, env.data)
                ids[j,k,len(prefix)+t] = store.put(env.render_rgb())
                trajectories[j,k,t] = [*list(env.data.qpos[2:4]-arch),
                                       step.pusher_target_contact,step.target_bridge_contact]
            xy = env.data.qpos[2:4]-arch
            visible = env.count_target_visible_pixels()
            labels[j,k] = [trajectories[j,k,:,2].any(), xy[0]>.13 and visible>=20,
                           *xy.tolist(), visible]
    if not (ids[:,:,6:7+delay] == ids[0,0,6:7+delay]).all():
        raise ValueError("Inconsistent delay frames")
    # One physical zero-action reference per distinct imagined starting image.
    refs = []
    for start in starts:
        env.reset_layout(layout["arch_xy"],layout["home_xy"],start,layout["dist0_xy"],
                         layout["dist1_xy"],layout["light_scale"])
        row = [store.put(env.render_rgb())]
        for _ in range(13+delay):
            env.step(layout["home_xy"],count_seg=False)
            mj.mj_forward(env.model,env.data)
            row.append(store.put(env.render_rgb()))
        refs.append(row)
    inputs = dict(rgb=np.stack(store.images), frame_ids=ids, ref_ids=np.array(refs,np.int32),
                  first=first, menu=menu, home=np.array(layout["home_xy"],np.float32))
    targets = dict(labels=labels, reveal=trajectories,
                   hidden_xy=np.array(checks["hidden_xy"],np.float64))
    if calibration:
        # An additional fixed 25-aim robust planning menu for validation only.
        # There are 51 distinct shots after overlapping +/- 5 mm perturbations.
        targets.update(planning_truth=np.array([score_menu(env,s,full,arch) for s in states]),
                       planning_menu=full)
    meta = dict(layout=layout, starts=starts, reach=reach, unique_frames=len(store.images),
                delay=delay, **checks)
    return inputs, targets, meta


def build_split(root, split, n, seed):
    if n<=0 or n%16:
        raise ValueError("Use multiples of 16 for independent delay/reach balance")
    base = root/split
    base.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(seed)
    # Assign reach and delay before sampling any outcome. Split namespaces
    # are independent and no family or derivative can cross a split boundary.
    delays = (4,6,8,10) if split=="train" else (4,6,8,12)
    schedule = [(d, i==0) for d in delays for i in range(4)]*(n//16)
    rng.shuffle(schedule)
    env = HiddenCollisionEnv(196)
    start = time.perf_counter()
    families, rejects, files = [], Counter(), {}
    try:
        for i,(delay, limited) in enumerate(schedule):
            for _ in range(50):
                args = sample(rng,delay,limited)
                trial = capture(env,*args[:3])
                if not isinstance(trial,str):
                    break
                rejects[trial] += 1
            else:
                raise RuntimeError(dict(rejects))
            observations,targets,meta = record(env, trial, args, split=="val")
            for kind, arrays in (("frames",observations),("truth",targets)):
                path = base / f"{kind}_{i:03d}.npz"
                np.savez_compressed(path, **arrays)
                files[path.name] = digest(path)
            families.append(dict(id=f"{split}-{i:03d}", limited=limited, **meta))
            if (i+1)%4==0:
                print(f"{split} {i+1}/{n} families, {sum(rejects.values())} rejected, "
                      f"{time.perf_counter()-start:.1f}s",flush=True)
    finally:
        env.close()
    write_json(base/"manifest.json",dict(protocol=PROTOCOL, split=split, seed=seed, families=families,
              fields=["contact","exit","final_x","final_y","visible_pixels"],
              reveal_fields=["x","y","contact","bridge_contact"], mujoco=mj.__version__,
              rejected=dict(rejects),sha256=files,seconds=round(time.perf_counter()-start,2),
              bytes=sum((base/name).stat().st_size for name in files)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=[*SPLITS,"both"],default="both")
    args=parser.parse_args()
    for split,(n,seed) in SPLITS.items():
        if args.split in ("both",split):
            build_split(args.root,split,n,seed)
