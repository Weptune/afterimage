"""Experiment C: generate new B1.6 layouts and independently verify the simulated stop."""
from pathlib import Path
import argparse

import mujoco as mj
import numpy as np

from .build_gate_b16 import sample, capture, score_menu, digest, write_json
from .env_hidden_collision import HiddenCollisionEnv

OUT = Path("runs/gate-b16-early-geometry")
COUNT = 128
SEED = 18121605


def build(out):
    base = out/"test"
    base.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    schedule = [(d,j==0) for d in (4,6,8,12) for j in range(4)]*(COUNT//16)
    rng.shuffle(schedule)
    env = HiddenCollisionEnv(196)
    files = {}
    try:
        for i,(delay,limited) in enumerate(schedule):
            for _ in range(50):
                lay,starts,first,_,full,_ = sample(rng,delay,limited)
                result = capture(env,lay,starts,first)
                if not isinstance(result,str):
                    break
            else:
                raise RuntimeError("No valid family")
            frames,states,checks = result
            path = base/f"inputs_{i:03d}.npz"
            np.savez_compressed(path,rgb=np.stack([frames[j][0] for j in (0,2)]),
                                home=np.float32(lay["home_xy"]),first=first)
            files[path.name] = digest(path)
            positions,truth = [],[]
            for j,state in enumerate(states):
                env.reset_layout(lay["arch_xy"],lay["home_xy"],starts[j//2],
                                 lay["dist0_xy"],lay["dist1_xy"],lay["light_scale"])
                xy = [env.data.qpos[2:4]-lay["arch_xy"]]
                for cmd in first[j%2]:
                    env.step(cmd,count_seg=False)
                    mj.mj_forward(env.model,env.data)
                    xy.append(env.data.qpos[2:4]-lay["arch_xy"])
                np.testing.assert_allclose(xy[-1],checks["hidden_xy"][j],rtol=0,atol=1e-7)
                positions.append(xy)
                truth.append(score_menu(env,state,full,lay["arch_xy"]))
            path = base/f"labels_{i:03d}.npz"
            np.savez_compressed(path,trajectory=1000*np.stack(positions),
                                exits=np.asarray(truth)[...,1].astype(bool),limited=limited)
            files[path.name] = digest(path)
            if (i+1)%16==0:
                print(i+1,"new layouts",flush=True)
    finally:
        env.close()
    write_json(base/"index.json",dict(code=digest(__file__),seed=SEED,files=files))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    build(p.parse_args().out)
