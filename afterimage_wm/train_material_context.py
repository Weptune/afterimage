"""Supervised material estimation on disjoint generated meshes. No query labels."""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F

from .freeze_delivery import ROOT,verify,sha
from .material_context import CACHE,OUT,features,MaterialContext,VariedContext

SOLVER=("triangle_contact.py","triangle_contact.cu","multibody.py","mesh_rollout.py","unknown_material.py")


def signatures():
    return {f:sha((ROOT/"afterimage_wm"/f).read_bytes()) for f in SOLVER}


def get_split(manifest,split,cache,noise=0):
    data=(cache/(split+".f32")).read_bytes()
    assert sha(data)==manifest["splits"][split]["sha"]
    rows=np.frombuffer(data,dtype="<f4").reshape(-1,manifest["width"])
    assert len(rows)==manifest["perWorld"]*manifest["counts"][split] and np.isfinite(rows).all()
    clips=rows[:,15:].reshape(-1,6,3,3)
    if noise:
        clips=clips+np.random.default_rng(381).normal(0,noise,clips.shape).astype(np.float32)
    x=features(rows[:,0],rows[:,3:6],rows[:,6:15].reshape(-1,3,3),clips)
    assert x.shape==(len(rows),72) and np.isfinite(x).all()
    return torch.from_numpy(x).cuda(),torch.from_numpy(rows[:,1:3].copy()).cuda()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--varied",action="store_true")
    varied=parser.parse_args().varied
    cache=CACHE/"varied" if varied else CACHE
    out=OUT/"varied" if varied else OUT
    torch.set_num_threads(2)
    seed=20261220
    torch.manual_seed(seed)
    lock=verify()
    solver=signatures()
    manifest=json.loads((cache/"manifest.json").read_bytes())
    assert not set(manifest["splits"]["train"]["geometry"])&set(manifest["splits"]["validation"]["geometry"])
    out.mkdir(exist_ok=True)
    x,y=get_split(manifest,"train",cache)
    val,truth=get_split(manifest,"validation",cache)
    model=(VariedContext() if varied else MaterialContext()).cuda()
    if varied:
        jitter,_=get_split(manifest,"train",cache,.001)
    model.center.copy_(x.mean(0))
    model.scale.copy_(1/x.std(0).clamp_min(1.e-7))
    if varied:
        # Preserve sensitivity to millimeter-scale drop height near first contact.
        model.center[:9]=x[:,:9].median(0).values
        model.scale[:9]=x.new_tensor([230.,10.,15.,15.,100.,25.,12.,8.,500.])
    batch,epochs=(1024,170) if varied else (512,150)
    optim=torch.optim.AdamW(model.parameters(),lr=.002,fused=True,weight_decay=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,epochs,eta_min=.00006)
    best=float("inf")
    history=[]
    start=time.perf_counter()
    print(torch.cuda.get_device_name(),x.shape,val.shape,flush=True)
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(x),device=x.device).split(batch):
            samples=x[ids]
            if varied:
                samples=torch.where(torch.rand(len(ids),1,device=x.device)<.24,jitter[ids],samples)
            pred=model(samples)
            loss=F.smooth_l1_loss(pred,y[ids],beta=.01)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            err=(model(val).clamp(0,1)-truth).abs()
            mae=err.mean(0).tolist()
            score=sum(mae)
            history.append(dict(epoch=epoch,mae=mae,joint10=int((err.amax(1)<=.1).sum())))
            if score<best:
                best=score
                winner=history[-1]
                weights={k:v.cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%25==0:
            print(epoch,mae,flush=True)
    assert verify()==lock and signatures()==solver
    torch.save(weights,out/"encoder.pt")
    report=dict(seed=seed,device=torch.cuda.get_device_name(),params=sum(p.numel() for p in model.parameters()),
        train=len(x),validation=len(val),worlds=manifest["counts"],epochs=epochs,batch=batch,
        winner=winner,history=history,seconds=time.perf_counter()-start,
        data={k:v["sha"] for k,v in manifest["splits"].items()},solver=solver,
        encoder_sha=sha((out/"encoder.pt").read_bytes()),archive=lock["archive_sha256"])
    (out/"train.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Selected by validation MAE",winner,report["seconds"],flush=True)


if __name__=="__main__":
    main()
