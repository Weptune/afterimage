"""NumPy-only integrity and shortcut checks. All comparisons are fixed rules or bounds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confusion(y,p):
    tp=int((y & p).sum())
    tn=int((~y & ~p).sum())
    return dict(accuracy=float((y==p).mean()),
                balanced=.5*(tp/max(1,int(y.sum()))+tn/max(1,int((~y).sum()))))


def summarize(labels, lane, stops, planning, positive):
    contact,exits = (labels[...,j].astype(bool) for j in range(2))
    attempts=int(exits.size)
    result=dict(families=len(labels), episodes=attempts,contexts=4*len(labels),
                hits=int(contact.sum()), exits=int(exits.sum()),
                glancing=int((contact&~exits).sum()), misses=int((~contact).sum()),
                central=int((abs(stops)<.03).sum()),
                hidden_y_mm=[round(float(v)*1000,2) for v in np.quantile(stops,[0,.1,.5,.9,1])],
                sampled_no_exit=int((~exits.any(-1)).sum()),
                always_miss_accuracy=float((~exits).mean()),
                lane_contact=confusion(contact,lane),lane_exit=confusion(exits,lane),
                same_direction_miss=int((lane&~contact).sum()),
                opposite_direction_exit=int((~lane&exits).sum()),
                row_exit_rates=exits.mean(axis=(0,2)).tolist())
    # A command-only classifier gives identical predictions for matched geometries.
    # The equally weighted upper bound grants an omniscient choice per tied group.
    for key,truth in (("exit",exits),("contact",contact)):
        discord=int((truth[:,:2]!=truth[:,2:]).sum())
        result[key+"_changed_by_geometry"]=discord
        result[key+"_changed_by_push"]=int((truth[:,::2]!=truth[:,1::2]).sum())
        result[key+"_action_only_ceiling"]=1-discord/attempts
    assert np.all((~exits | contact)), "Exit without contact"
    grid=planning[...,1]
    assert np.all((grid==0) | (grid==1))
    possible=grid.max(-1)>0
    u=(grid[...,:-2:2]+grid[...,1::2]+grid[...,2::2])/3
    best=u.max(-1)
    result.update(full_menu_no_exit=int((grid.max(-1)==0).sum()),
                  mixed_feasibility_families=int((possible.any(-1)&~possible.all(-1)).sum()),
                  feasibility_changes_geometry=int((possible[:,:2]!=possible[:,2:]).sum()),
                  feasibility_changes_push=int((possible[:,::2]!=possible[:,1::2]).sum()),
                  perfect=int((best==1).sum()),oracle=float(best.mean()),
                  center=float(u[...,12].mean()),
                  best_fixed=float(u.mean(axis=(0,1)).max()),
                  lane_pick=float(np.where(positive,u[...,19],u[...,5]).mean()),
                  command_ceiling=float(((u[:,:2]+u[:,2:])/2).max(-1).mean()))
    for key, a, b in (("geometry",u[:,:2],u[:,2:]),("push",u[:,::2],u[:,1::2])):
        valid=(a.max(-1)>0)&(b.max(-1)>0)
        shared=((a==a.max(-1,keepdims=True))&(b==b.max(-1,keepdims=True))).any(-1)
        result[key+"_both_solvable"]=int(valid.sum())
        result[key+"_disjoint_optima"]=int((valid&~shared).sum())
    return result


def check(root, split):
    base=root/split
    m=json.loads((base/"manifest.json").read_text())
    assert m["protocol"]=="b16-crossed-data-v2" and m["split"]==split
    idx=json.loads((base/"features/index.json").read_text())
    replay=json.loads((base/"replay.json").read_text())
    assert idx["dataset_sha256"]==replay["dataset"]==sha(base/"manifest.json")
    assert sha(base/"planning_check.npz")==replay["planning_sha256"]
    for name,h in m["sha256"].items():
        assert sha(base/name)==h
    for name,h in idx["hashes"].items():
        assert sha(base/"features"/name)==h
    planning=np.load(base/"planning_check.npz")["truth"]
    labels,lanes,signs,stops,short=[],[],[],[],[]
    layouts,images,commands=set(),set(),set()
    frames=0
    for i,f in enumerate(m["families"]):
        assert f["id"]==f"{split}-{i:03d}"
        with np.load(base/f"frames_{i:03d}.npz",allow_pickle=False) as z:
            ids,refs,rgb,first,menu,home=(z[k] for k in ("frame_ids","ref_ids","rgb","first","menu","home"))
        with np.load(base/f"truth_{i:03d}.npz",allow_pickle=False) as z:
            y,h,r=z["labels"],z["hidden_xy"],z["reveal"]
            if split=="val":
                np.testing.assert_allclose(planning[i],z["planning_truth"],atol=1e-7)
        tokens=np.load(base/"features"/f"z_{i:03d}.npy",mmap_mode="r",allow_pickle=False)
        assert tokens.shape==(len(rgb),196,384) and tokens.dtype==np.float16
        assert np.isfinite(tokens).all() and np.isfinite(y).all()
        frames+=len(rgb)
        assert len(menu)==11 and ids.shape==(4,11,14+f["delay"])
        assert refs.shape==(2,ids.shape[-1])
        assert np.array_equal(np.unique(np.r_[ids.ravel(),refs.ravel()]),np.arange(len(rgb)))
        assert (ids[:,:,:-7]==ids[:,0:1,:-7]).all()
        assert (ids[:,:,6:-7]==ids[0,0,6:-7]).all()
        assert (ids[::2,0,0]==ids[1::2,0,0]).all() and ids[0,0,0]!=ids[2,0,0]
        assert (refs[:,0]==ids[::2,0,0]).all()
        assert f["visible_delay_pixels"]==f["delay_rgb_max_diff"]==0
        assert f["max_linear"]<.02 and f["max_angular"]<.05
        assert f["checked_frames"]==4*(1+f["delay"])
        assert np.all(first[:,2:]==home) and np.all(menu[0,:,0]==menu[:,:,0])
        assert np.all(menu[:,:1,1]==menu[:,:,1]) and np.all(abs(menu)<=[.41,.38])
        assert (first[0,0,1]-home[1])*(first[1,0,1]-home[1])<0
        assert np.array_equal(y[...,0],r[...,2].any(-1))
        assert np.array_equal(y[...,1],(y[...,2]>.13)&(y[...,4]>=20))
        np.testing.assert_allclose(r[:,:,-1,:2],y[...,2:4],atol=1e-7)
        assert y.shape==(4,11,5)
        layouts.add(tuple(f["layout"]["arch_xy"]))
        for a in ids[::2,0,0]:
            images.add(hashlib.sha256(rgb[a].tobytes()).hexdigest())
        for a in first:
            for shot in menu:
                commands.add(hashlib.sha256(np.vstack([a,shot]).tobytes()).hexdigest())
        direction=np.tile(np.sign(home[1]-first[:,0,1]),2)
        signs.append(direction>0)
        lanes.append(direction[:,None]*(menu[None,:,-1,1]-home[1])>0)
        labels.append(y)
        stops.append(h[:,1])
        short.append(f["limited"])
    n=len(m["families"])
    assert n==len(layouts)==len(images)//2==len(commands)//22 and frames==idx["frames"]
    assert len(images)==2*n and len(commands)==22*n
    assert planning.shape==(n,4,51,4)
    result=dict(rejected=m["rejected"],frames=frames,encoder_hash=idx["weights"],
                min_changed_pixels=min(f["changed_start_pixels"] for f in m["families"]),
                silent_frames=sum(f["checked_frames"] for f in m["families"]))
    mask=np.array(short)
    for subset,keep in (("all",np.ones(n,bool)),("normal",~mask),("limited",mask)):
        result[subset]=summarize(np.array(labels)[keep],np.array(lanes)[keep],
                                 np.array(stops)[keep],planning[keep],np.array(signs)[keep])
    assert result["all"]["exit_changed_by_geometry"] and result["all"]["exit_changed_by_push"]
    assert result["all"]["opposite_direction_exit"] and result["all"]["same_direction_miss"]
    assert result["limited"]["exits"] and result["limited"]["glancing"]
    assert result["limited"]["feasibility_changes_geometry"]>0
    assert {f["reach"] for f in m["families"] if f["limited"]}=={.025}
    print(split,result["all"])
    return result,[layouts,images,commands]


def main(root):
    train,a=check(root,"train")
    val,b=check(root,"val")
    assert train["encoder_hash"]==val["encoder_hash"]
    assert all(not (left & right) for left,right in zip(a,b))
    dev=json.loads(Path("runs/gate-b15/dev/dataset.json").read_text())
    old={tuple(f["layout"]["arch_xy"]) for f in dev["families"]}
    assert not (old & (a[0]|b[0]))
    report=dict(train=train,val=val,overlap=dict(arch=0,start_images=0,command_sequences=0,dev_arch=0))
    (root/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("All integrity checks passed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/gate-b16-v2"))
    main(p.parse_args().root)
