"""An extra, previously unscored menu for the final joint weights only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .fit_joint_choice import OUT, ROOT, LAYOUT, examples, digest, write_json
from .build_gate_b15 import score_menu, GRID_MM
from .env_hidden_collision import HiddenCollisionEnv
from .score_gate_b15 import AIM

SEED = 81371


def new_offsets(prior):
    # Jitter each center independently, bounded within its original bin.
    # Require fresh controls for all three executions of every proposal.
    rng = np.random.default_rng(SEED)
    avoid = np.r_[prior,GRID_MM]
    rows=[]
    for center in AIM:
        for _ in range(1000):
            x = center+rng.uniform(-4.,4.)+np.array([-5.,0.,5.])
            if abs(x).max()<=125 and np.min(abs(avoid[:,None]-x))>=.25:
                rows.append(x)
                avoid=np.r_[avoid,x]
                break
        else:
            raise ValueError("No compatible offset")
    return np.stack(rows)


def run(out):
    base = ROOT/"train"
    manifest = json.loads((base/"manifest.json").read_text())
    meta = manifest["families"][LAYOUT]
    layout = meta["layout"]
    truth, prior = examples()
    offsets = new_offsets(prior)
    with np.load(base/f"frames_{LAYOUT:03d}.npz") as f:
        first,menu=f["first"],f["menu"]
    shots = np.repeat(menu[:1],len(GRID_MM)+offsets.size,axis=0)
    shots[:,:,1] = layout["home_xy"][1]+np.r_[GRID_MM,offsets.flatten()][:,None]/1000
    assert np.unique(shots[:,0,1]).size==len(shots)
    assert not np.isin(shots[:,0,1],menu[:,0,1]).any()
    assert not (abs(shots)>[.41,.38]).any()
    with np.load(base/"planning_check.npz") as f:
        reference=f["truth"][LAYOUT].reshape(2,2,len(GRID_MM),-1).transpose(1,0,2,3)
    env=HiddenCollisionEnv(196)
    rows=[]
    try:
        spec=mj.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mj.mj_stateSize(env.model,spec))
        for p in (0,1):
            for a in (0,1):
                env.reset_layout(layout["arch_xy"],layout["home_xy"],meta["starts"][a],
                                 layout["dist0_xy"],layout["dist1_xy"],layout["light_scale"])
                for action in first[p]:
                    env.step(action,count_seg=False)
                    mj.mj_forward(env.model,env.data)
                mj.mj_getState(env.model,env.data,state,spec)
                result=np.asarray(score_menu(env,state,np.concatenate([shots,menu]),layout["arch_xy"]))
                np.testing.assert_allclose(result[:len(GRID_MM)],reference[p,a],atol=1e-7)
                np.testing.assert_array_equal(result[-len(menu):,1],truth[p,a])
                rows.append(result[len(GRID_MM):-len(menu)])
    finally:
        env.close()
    values = np.stack(rows).reshape(2,2,len(AIM),3,4)
    write_json(out/"fresh.json",dict(layout=LAYOUT,seed=SEED,code=digest(__file__),
               manifest=digest(base/"manifest.json"),offsets_mm=offsets.tolist(),
               controls=shots[len(GRID_MM):].tolist(),exits=values[...,1].astype(bool).tolist()))
    print("Validated all replay anchors. Best number of exits per situation",
          values[...,1].sum(-1).max(-1).tolist())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
