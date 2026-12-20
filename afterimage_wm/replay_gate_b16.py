"""Independent reset replay for B1.6; also score a common menu on both splits."""
import argparse
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .build_gate_b16 import ROOT, SPLITS, digest, write_json
from .build_gate_b15 import GRID_MM, score_menu
from .env_hidden_collision import HiddenCollisionEnv


def verify_family(env, folder, i, meta):
    with np.load(folder/f"frames_{i:03d}.npz") as f:
        rgb,ids,first,menu,home = (f[k] for k in ("rgb","frame_ids","first","menu","home"))
    with np.load(folder/f"truth_{i:03d}.npz") as f:
        truth, reveal, hidden = f["labels"],f["reveal"],f["hidden_xy"]
    lay = meta["layout"]
    grid = np.repeat(menu[:1],len(GRID_MM),0)
    grid[:,:,1] = lay["home_xy"][1]+GRID_MM[:,None]/1000
    full = []
    for j in range(4):
        # Replay each sampled trajectory independently, with no state cloning.
        for k,shot in enumerate(menu):
            env.reset_layout(lay["arch_xy"],lay["home_xy"],meta["starts"][j//2],lay["dist0_xy"],
                             lay["dist1_xy"],lay["light_scale"])
            if k==0:
                np.testing.assert_array_equal(rgb[ids[j,k,0]],env.render_rgb())
            for t,a in enumerate(first[j%2],1):
                step=env.step(a,count_seg=False)
                mj.mj_forward(env.model,env.data)
                if k==0:
                    np.testing.assert_array_equal(rgb[ids[j,k,t]],env.render_rgb())
                    if t>=6 and (env.count_target_visible_pixels() or
                                  step.target_lin_speed>=.02 or step.target_ang_speed>=.05):
                        raise ValueError(("invalid delay",i,j,t))
            np.testing.assert_allclose(env.data.qpos[2:4]-lay["arch_xy"],hidden[j],atol=1e-7)
            if k==0:
                spec=mj.mjtState.mjSTATE_INTEGRATION
                state=np.empty(mj.mj_stateSize(env.model,spec))
                mj.mj_getState(env.model,env.data,state,spec)
            hit=False
            for t,a in enumerate(shot):
                step=env.step(a,count_seg=False)
                hit |= step.pusher_target_contact
                mj.mj_forward(env.model,env.data)
                xy=env.data.qpos[2:4]-lay["arch_xy"]
                np.testing.assert_allclose([*xy,step.pusher_target_contact,step.target_bridge_contact],
                                           reveal[j,k,t],atol=1e-7)
                if t==6 or k==0:
                    np.testing.assert_array_equal(env.render_rgb(),rgb[ids[j,k,len(first[0])+1+t]])
            pixels=env.count_target_visible_pixels()
            np.testing.assert_allclose([hit,xy[0]>.13 and pixels>=20,*xy,pixels],truth[j,k],atol=1e-7)
        full.append(score_menu(env,state,grid,lay["arch_xy"]))
    if folder.name=="val":
        with np.load(folder/f"truth_{i:03d}.npz") as f:
            np.testing.assert_array_equal(grid,f["planning_menu"])
            np.testing.assert_allclose(full,f["planning_truth"],atol=1e-7)
    return full


def run(root):
    env=HiddenCollisionEnv(196)
    try:
        for name in SPLITS:
            start=time.perf_counter()
            base=root/name
            m=json.loads((base/"manifest.json").read_text())
            full=[]
            for i,meta in enumerate(m["families"]):
                full.append(verify_family(env,base,i,meta))
                if (i+1)%8==0:
                    print(name,i+1,"elapsed",round(time.perf_counter()-start,1),flush=True)
            path=base/"planning_check.npz"
            np.savez_compressed(path,truth=full)
            write_json(base/"replay.json",dict(dataset=digest(base/"manifest.json"),
                       planning_sha256=digest(path),families=len(full),
                       seconds=round(time.perf_counter()-start,2)))
    finally:
        env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    run(parser.parse_args().root)
