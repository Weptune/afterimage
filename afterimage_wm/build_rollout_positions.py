"""Experiment B. Recover real pre-shot positions across each training history."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .build_gate_b16 import ROOT, build_split, digest, write_json
from .replay_gate_b16 import verify_family, HiddenCollisionEnv

SEED = 18121603
OUT = Path("runs/gate-b16-rollout-positions")


def recover(out):
    base = ROOT/"train"
    meta = json.loads((base/"manifest.json").read_text())
    positions = {}
    env = HiddenCollisionEnv(196)
    try:
        for i,item in enumerate(meta["families"]):
            path = base/f"frames_{i:03d}.npz"
            assert digest(path) == meta["sha256"][path.name]
            with np.load(path) as f:
                first = f["first"]
            lay = item["layout"]
            rows = []
            for j in range(4):
                env.reset_layout(lay["arch_xy"],lay["home_xy"],item["starts"][j//2],
                                 lay["dist0_xy"],lay["dist1_xy"],lay["light_scale"])
                xy = [env.data.qpos[2:4]-lay["arch_xy"]]
                for a in first[j%2]:
                    env.step(a,count_seg=False)
                    mj.mj_forward(env.model,env.data)
                    xy.append(env.data.qpos[2:4]-lay["arch_xy"])
                rows.append(xy)
            rows = np.stack(rows)
            np.testing.assert_allclose(rows[:,-1],item["hidden_xy"],rtol=0,atol=1e-7)
            positions[str(i)] = 1000*rows
    finally:
        env.close()
    path = out/"positions.npz"
    np.savez(path,**positions)
    write_json(out/"positions.json",dict(dataset=digest(base/"manifest.json"),sha=digest(path),
              code=digest(__file__),count=sum(v.shape[0]*v.shape[1] for v in positions.values())))
    print("Training targets verified",len(positions),flush=True)


def build(out):
    out.mkdir(parents=True,exist_ok=False)
    recover(out)
    build_split(out/"holdout","val",64,SEED)
    base = out/"holdout/val"
    m = json.loads((base/"manifest.json").read_text())
    rows = []
    env = HiddenCollisionEnv(196)
    try:
        for i,item in enumerate(m["families"]):
            rows.append(verify_family(env,base,i,item))
            if (i+1)%16 == 0:
                print(i+1,"replayed",flush=True)
    finally:
        env.close()
    path = base/"planning_check.npz"
    np.savez_compressed(path,truth=rows)
    write_json(base/"replay.json",dict(families=len(rows),dataset=digest(base/"manifest.json"),
                                       planning_sha256=digest(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    build(p.parse_args().out)
