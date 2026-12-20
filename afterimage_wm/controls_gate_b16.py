"""Apply the original calibrated RGB tracker and the unchanged B1 action GRU.

These are dataset controls. No tuning, fitting or updates. The full-menu controls
never receive hidden positions, segmentation masks, exit labels or future images.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from .build_gate_b16 import ROOT, SPLITS, digest, write_json
from .build_gate_b15 import GRID_MM, TRIPLETS
from .score_gate_b15 import AIM, choose, aim_from_rgb
from .models_gate_b1 import ActionOnlyBaseline


def predict(net, path):
    with np.load(path) as f:
        first, menu, home, rgb, ids = (f[k] for k in ("first","menu","home","rgb","frame_ids"))
    # Home and bridge have the same lateral coordinate. Rebuild from commands.
    full=np.repeat(menu[:1],len(GRID_MM),axis=0)
    full[:,:,1]=home[1]+GRID_MM[:,None]/1000
    rows=[]
    for push in first:
        commands=np.concatenate((np.repeat(push[None],len(full),axis=0),full),axis=1)
        p=net(torch.from_numpy(commands),torch.from_numpy(home).expand(len(full),2))
        rows.append(p["exit_logit"].sigmoid().numpy())
    gru=np.tile(np.stack(rows),(2,1))
    estimates=np.array([aim_from_rgb(rgb[ids[j,0,0]],home,first[j%2]) for j in range(4)])
    return np.stack((choose(-abs(estimates[:,None]-AIM)),choose(gru[:,TRIPLETS].mean(-1))))


@torch.inference_mode()
def controls(root):
    torch.set_num_threads(2)
    path=Path("runs/gate-b1/ckpts/action_only_gru.pt")
    net=ActionOnlyBaseline()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net.eval()
    report=dict(checkpoint_sha256=digest(path))
    for split in SPLITS:
        base=root/split
        m=json.loads((base/"manifest.json").read_text())
        picks=np.stack([predict(net,f) for f in sorted(base.glob("frames_*.npz"))])
        assert np.array_equal(picks[:,1,:2],picks[:,1,2:])
        lim=np.array([f["limited"] for f in m["families"]])
        truth=np.load(base/"planning_check.npz")["truth"]
        u=truth[...,1][...,TRIPLETS].mean(-1)
        report[split]={}
        for i,name in enumerate(("rgb_geometry","action_only_gru")):
            chosen=picks[:,i]
            performance=np.take_along_axis(u,chosen[:,:,None],axis=2)[...,0]
            report[split][name]=dict(success=float(performance.mean()),
                limited=float(performance[lim].mean()),normal=float(performance[~lim].mean()),
                changed_by_geometry=int((chosen[:,:2]!=chosen[:,2:]).sum()),
                aim_mm=AIM[chosen].tolist())
            print(split,name,"exit success",round(performance.mean(),4))
    write_json(root/"controls.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    controls(p.parse_args().root)
