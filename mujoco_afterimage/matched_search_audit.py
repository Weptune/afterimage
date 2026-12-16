"""Exploratory test of inspector-specific ranking under identical placement and recovery options."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mujoco_afterimage.diff_afterimage import (
    ContinuousIdentifiabilityField, REGIMES, motion_cost_np, project_feasible_np,
)
from mujoco_afterimage.env_mj import MuJoCoBench, ObstacleSpec, sample_scene
from mujoco_afterimage.run_diff_afterimage import evaluate_scenes_batch_real_mujoco, paired_bootstrap_ci
from mujoco_afterimage.train_inspector import build_resnet18_inspector

RUN = Path("runs/mujoco-diff-afterimage")
EVIDENCE = Path("docs/evidence/mujoco-diff-afterimage")
OUT = EVIDENCE / "matched_search_audit.json"
SEEDS = (8101, 8102, 8103)
ECON = REGIMES["standard"]


def ray_counts(bench, scene, yaw, xy, dims):
    obs = [ObstacleSpec(*pos, *size) for pos, size in zip(xy, dims)]
    point = (scene.frag_x, scene.frag_y)
    counts = []
    for truth in (0, 1):
        bench.set_scene(scene.cam, point, yaw, obs, status=truth)
        counts.append(round(9 * bench.exact_mj_ray_visibility(scene.cam, point, yaw, status=truth)))
    return counts


def calibration(bench):
    # Identical training configurations and paired inspector reports to those used by the field.
    with np.load(RUN / "train_rollouts.npz") as d:
        bins = np.full((2, 10, 3), 0.5)
        for i, reps in enumerate(d["reps"]):
            sc = sample_scene(15000+i, "train")
            np.testing.assert_allclose(sc.cam.eye_pos(), d["cam_eye"][i], atol=1e-6)
            mask = d["obs_mask"][i].astype(bool)
            hits = ray_counts(bench, sc, d["frag_yaw"][i].item(), d["obs_xy"][i, mask], d["obs_dims"][i, mask])
            for state in (0, 1):
                bins[state, hits[state], reps[state]] += 1
    return bins / bins.sum(-1, keepdims=True)


def candidate_bank(scene):
    origin = np.array([scene.frag_x, scene.frag_y])
    nom = np.array([[o.x, o.y] for o in scene.obstacles])
    dims = np.array([[o.hx, o.hy, o.hz] for o in scene.obstacles])
    eye = np.asarray(scene.cam.eye_pos())
    facing = eye[:2]-origin
    facing /= np.linalg.norm(facing)
    side = np.array([-facing[1], facing[0]])
    along, across = (nom-origin) @ facing, (nom-origin) @ side
    move = ((along>0.04) & (along<0.45) & (abs(across)<dims[:,0]+0.11))[:,None]
    away = np.where(across>=0,1.,-1.)[:,None] * side
    direction = np.arctan2(facing[1], facing[0])
    poses = {}
    for yaw in (scene.frag_yaw, direction, direction-.6, direction+.6):
        for cm in (0,1,-1,2,-2,3,-3,4,-4,6,-6,10,-10,16,-16,23,-23):
            xy = project_feasible_np(tuple(origin), nom+cm*.01*move*away, dims)
            poses.setdefault((float(yaw), *xy.round(6).ravel()), (float(yaw),xy))
    return list(poses.values()), dims, nom


def predict_fields(fields,scene,poses,dims):
    n,k = len(poses),len(dims)
    xy,sz,mask = np.zeros((n,3,2)),np.zeros((n,3,3)),np.zeros((n,3))
    xy[:,:k] = [pos for _,pos in poses]
    sz[:,:k],mask[:,:k] = dims,1
    values = (np.tile([scene.frag_x,scene.frag_y],(n,1)),[y for y,_ in poses],xy,sz,mask,
              np.tile(scene.cam.eye_pos(),(n,1)))
    tensors = [torch.as_tensor(np.asarray(v),dtype=torch.float32) for v in values]
    return {f"field_{s}": net(*tensors).numpy() for s,net in zip(SEEDS,fields)}


def select(channel,motion,poses):
    # Common inspection and recovery: ship on seated, repair jammed or unreadable.
    risk = ECON.c_check + (1-ECON.pi_jam)*ECON.c_rework*channel[:,0,1:].sum(1) + ECON.pi_jam*ECON.c_defect*channel[:,1,0]
    idx = int((motion+risk).argmin())
    yaw,xy = poses[idx]
    return dict(frag_yaw=yaw,obs_xy=xy,use_clamp=bool(motion[idx]+risk[idx]>ECON.c_lock),
                pred_channel=None),idx


@torch.no_grad()
def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    lock=json.loads((EVIDENCE/"manifest_lock.json").read_text())
    for name,digest in lock["checkpoint_sha256"].items():
        if hashlib.sha256((RUN/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inspector=build_resnet18_inspector(False).to(device).eval()
    inspector.load_state_dict(torch.load(RUN/"frozen_resnet18_inspector.pt",map_location=device,weights_only=True)["state_dict"])
    fields=[]
    for seed in SEEDS:
        net=ContinuousIdentifiabilityField(use_se3=True,hidden=64).eval()
        net.load_state_dict(torch.load(RUN/f"se3_field_s{seed}.pt",map_location="cpu",weights_only=True))
        fields.append(net)
    bench=MuJoCoBench()
    scenes=[sample_scene(i,"test_ood_hemi") for i in range(185000,185100)]
    results={}
    actions={}
    choices={}
    try:
        lut=calibration(bench)
        for sc in scenes:
            poses,dims,nom=candidate_bank(sc)
            hits=np.array([ray_counts(bench,sc,y,xy,dims) for y,xy in poses])
            channels=predict_fields(fields,sc,poses,dims)
            channels["calibrated_rays"]=np.stack([lut[t,hits[:,t],:] for t in (0,1)],axis=1)
            vis=hits.mean(1)[:,None,None]/9
            channels["linear_rays"]=vis*np.array([[.99,.005,.005],[.005,.99,.005]])+(1-vis)*np.array([[.05,.05,.90]]*2)
            motion=np.array([motion_cost_np(sc.frag_yaw,y,nom,xy,ECON) for y,xy in poses])
            for name,mat in channels.items():
                act,index=select(mat,motion,poses)
                actions.setdefault(name,[]).append(act)
                choices.setdefault(name,[]).append(index)
        for name,acts in actions.items():
            rows=evaluate_scenes_batch_real_mujoco(bench,inspector,device,scenes,acts,ECON)
            results[name]=[dict(scene_id=sc.scene_id,choice=ix,**{k:r[k] for k in
                ("total_cost","defect_rate","rework_rate","motion_cost","clamp_used")}) for sc,ix,r in zip(scenes,choices[name],rows)]
    finally:
        bench.close()
    costs={k:np.array([r["total_cost"] for r in v]) for k,v in results.items()}
    field_mean=np.mean([costs[f"field_{s}"] for s in SEEDS],axis=0)
    ci={k:paired_bootstrap_ci(costs[k],field_mean) for k in ("linear_rays","calibrated_rays")}
    doc=dict(design="Common feasible placement bank, common recovery mapping, standard costs, fresh opposite-hemisphere scenes.",
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),ray_calibration=lut.tolist(),rows=results,baseline_minus_field=ci)
    OUT.write_text(json.dumps(doc,indent=1,allow_nan=False),encoding="utf8")
    print({k:round(v.mean(),4) for k,v in costs.items()},ci)


if __name__=="__main__":
    main()
