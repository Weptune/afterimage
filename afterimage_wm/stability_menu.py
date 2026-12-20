"""Prepare an independent set of 25 untrained aims for the fixed stability window."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .fit_joint_stability import CONTROL, OUT, ROOT, LAYOUT, digest, examples, write_json
from .env_hidden_collision import HiddenCollisionEnv
from .score_gate_b15 import AIM, GRID_MM


def offsets(previous,seed):
    rng=np.random.default_rng(seed)
    avoid=np.r_[GRID_MM,previous]
    rows=[]
    for center in AIM:
        for _ in range(1000):
            row=center+rng.uniform(-4.,4.)+np.array([-5.,0.,5.])
            if abs(row).max()<=125 and np.min(abs(avoid[:,None]-row))>=.25:
                rows.append(row)
                avoid=np.r_[avoid,row]
                break
        else:
            raise ValueError("No compatible offset")
    return np.vstack(rows)


def run(out):
    seed=json.loads((out/"setup.json").read_text())["new_menu_seed"]
    old=json.loads((CONTROL/"fresh.json").read_text())
    base=ROOT/"train"
    assert digest(base/"manifest.json")==old["manifest"]
    meta=json.loads((base/"manifest.json").read_text())["families"][LAYOUT]
    lay=meta["layout"]
    labels,aims=examples()
    mm=offsets(np.r_[aims,np.ravel(old["offsets_mm"])],seed)
    with np.load(base/f"frames_{LAYOUT:03d}.npz") as f:
        first,menu=f["first"],f["menu"]
    shots=np.repeat(menu[:1],mm.size,axis=0)
    shots[:,:,1]=lay["home_xy"][1]+mm.reshape(-1,1)/1000
    assert not (abs(shots)>[.41,.38]).any()
    # Reset each episode independently, including all 11 known anchors.
    env=HiddenCollisionEnv(196)
    exits=np.empty((2,2,mm.size+len(menu)),dtype=bool)
    try:
        for p in (0,1):
            for a in (0,1):
                for j,shot in enumerate(np.concatenate([shots,menu])):
                    env.reset_layout(lay["arch_xy"],lay["home_xy"],meta["starts"][a],
                                     lay["dist0_xy"],lay["dist1_xy"],lay["light_scale"])
                    for command in np.concatenate([first[p],shot]):
                        env.step(command,count_seg=False)
                        mj.mj_forward(env.model,env.data)
                    x=env.data.qpos[2]-lay["arch_xy"][0]
                    exits[p,a,j]=x>.13 and env.count_target_visible_pixels()>=20
    finally:
        env.close()
    np.testing.assert_array_equal(exits[:,:,mm.size:],labels)
    y=exits[:,:,:mm.size].reshape(2,2,len(AIM),3)
    write_json(out/"novel.json",dict(layout=LAYOUT,seed=seed,code=digest(__file__),
               manifest=old["manifest"],offsets_mm=mm.tolist(),controls=shots.tolist(),exits=y.tolist()))
    print("Matched 44 anchor decisions. Fully robust candidates by situation",y.all(-1).sum(-1).tolist())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
