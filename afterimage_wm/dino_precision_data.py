"""Independent B1.6 layouts for frozen-encoder diagnostics, retaining only frame zero."""
import argparse
from pathlib import Path

import numpy as np

from .build_gate_b16 import sample, capture, score_menu, digest, write_json
from .env_hidden_collision import HiddenCollisionEnv

OUT = Path("runs/gate-b16-dino-precision")
SEED = 18121604


def holdout(out):
    folder = out/"holdout"
    folder.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    schedule = [(d,j==0) for d in (4,6,8,12) for j in range(4)]*4
    rng.shuffle(schedule)
    env = HiddenCollisionEnv(196)
    files = {}
    try:
        for i,(delay,limited) in enumerate(schedule):
            for _ in range(50):
                layout,starts,first,_,full,_ = sample(rng,delay,limited)
                result = capture(env,layout,starts,first)
                if not isinstance(result,str):
                    break
            else:
                raise RuntimeError("No valid family")
            frames,states,checks = result
            img = np.stack([frames[j][0] for j in (0,2)])
            home = layout["home_xy"]
            path = folder/f"inputs_{i:03d}.npz"
            np.savez_compressed(path,rgb=img,home=np.float32(home),first=first)
            files[path.name] = digest(path)
            truth = np.array([score_menu(env,state,full,layout["arch_xy"]) for state in states])
            path = folder/f"labels_{i:03d}.npz"
            np.savez_compressed(path,start=(np.array(starts)-home)*1000,
                                hidden=np.array(checks["hidden_xy"])*1000,
                                exits=truth[...,1].astype(bool),limited=limited)
            files[path.name] = digest(path)
            if (i+1)%16==0:
                print(i+1,"new layouts",flush=True)
    finally:
        env.close()
    write_json(folder/"index.json",dict(code=digest(__file__),seed=SEED,files=files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    holdout(p.parse_args().out)
