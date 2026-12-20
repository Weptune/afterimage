"""Fixed-data width comparison. No imported evaluation scenes are read during fitting."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .mesh_inputs import INPUT, ROOT, schedules
from .mesh_rollout import MeshRollout, Surface, rasterize

DATA = INPUT.parent/"mesh-training"
RUN = ROOT/"runs/mesh-width-pilot-v1"
REPORT = ROOT/"docs/evidence/afterimage-mesh-training"
WIDTHS = (96,192,416,832)
SEED, EPOCHS, LR = 473, 6, .0003
MIB = 2**20


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def prepare():
    lock = json.loads((DATA/"lock.json").read_bytes())
    menu = (INPUT/"actions.json").read_text()
    assert digest(menu.split('"plans":',1)[1][:-1].encode()) == lock["actionHash"]
    commands = schedules()
    assert commands.shape == (3553,8,2,3)
    scenes, batches = [], []
    for entry in sorted(lock["rows"], key=lambda r:int(r["id"])):
        stem = DATA/entry["id"]
        raw = stem.with_suffix(".json").read_bytes()
        buf = stem.with_suffix(".f32").read_bytes()
        assert digest(raw+buf) == entry["sha"]
        meta = json.loads(raw)
        assert meta["id"] == len(scenes)
        v = torch.tensor(meta["vertices"],device="cuda").view(-1,3)
        faces = torch.tensor(meta["indices"],device="cuda").view(-1,3)
        o,d,s,k,geom,_,_ = rasterize(v,faces,.125)
        attrs = torch.cat((geom,geom.new_tensor([meta["friction"],meta["bounce"]]).expand(len(k),2)),1)
        scenes.append((o+o.new_tensor(meta["position"]),d,s,k,attrs))
        data = torch.from_numpy(np.frombuffer(buf,"<f4").copy().reshape(4,128,210))
        assert data.isfinite().all() and int((data[:,:,1]>0).sum()) == entry["hits"]
        for x,row in zip(meta["starts"],data):
            ids = row[:,0].long()
            assert len(ids.unique())==128 and ids.min()==0 and ids.max()<3553
            hit = row[:,1].long()
            pair = F.one_hot(((hit-1)*32//144).clamp_min(0),32).float()*(hit>0)[:,None]
            states = row[:,2:146].reshape(128,8,2,9)
            contact = row[:,146:].reshape(128,2,8,4).transpose(1,2).contiguous()
            batches.append((torch.tensor(x).float(),commands[ids],states,pair,contact))
    assert len(scenes)==48 and len(batches)==192
    # Padding only affects indexing storage. Empty cells always have a zero value.
    size = max(len(s[3]) for s in scenes)
    padded = [(o,d,s,F.pad(k,(0,size+1-len(k)),value=2**62),F.pad(a,(0,0,0,size-len(k))))
              for o,d,s,k,a in scenes]
    rng = np.random.default_rng(SEED)
    order = np.stack([rng.permutation(len(batches)) for _ in range(EPOCHS)]).astype("<i4")
    info = dict(data_sha256=digest((DATA/"lock.json").read_bytes()),order_sha256=digest(order.tobytes()),
                train_worlds=len(scenes),starts=len(batches),traces=128*len(batches),
                hits=sum(e["hits"] for e in lock["rows"]),action_sha256=lock["actionHash"],
                world_hashes=lock["rows"],padded_cells=size)
    return padded, [tuple(t.cuda() for t in b) for b in batches], order, info


def objective(model, buffers, gravity):
    o,d,s,keys,attrs,x,u,truth,pair,static = buffers
    field = Surface(o,.125,d,s,keys,F.pad(model.encoder(attrs),(0,0,0,1)),0,0)
    predicted, edge, support = model(x,gravity,0.,u,field)
    logits = edge[:,:,0,1].flatten(1).float()
    # The pair head predicts first contact in 32 bins. Also supervise any contact.
    binary = F.binary_cross_entropy_with_logits
    timing = binary(logits,pair,pos_weight=pair.new_full((1,),20.))
    any_hit = binary(logits.amax(1),pair.amax(1))
    floor = binary(support,static,pos_weight=pair.new_full((1,),3.))
    pos = F.smooth_l1_loss(predicted[...,:3],truth[...,:3],beta=.1)
    vel = F.smooth_l1_loss(predicted[...,3:6],truth[...,3:6],beta=.5)
    spin = F.smooth_l1_loss(predicted[...,10:13]/10,truth[...,6:9]/10,beta=.5)
    total = 3*pos+.4*vel+.05*spin+timing+.5*any_hit+.2*floor
    return total, torch.stack((total,pos,vel,spin,timing,any_hit,floor)).detach()


def fit(width, dataset):
    surfaces,batches,order,info = dataset
    torch.manual_seed(SEED)
    model = MeshRollout(width=width,depth=2).cuda().train()
    # Start at free flight and a small probability of a pair onset per bin.
    with torch.no_grad():
        model.update[-1].weight.zero_()
        model.update[-1].bias.zero_()
        model.event.bias.fill_(-3.)
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True)
    buffers = [t.clone() for t in surfaces[0]+batches[0]]
    gravity = torch.tensor([0.,-9.81,0.],device="cuda")
    def backward():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,metrics = objective(model,buffers,gravity)
        loss.backward()
        return metrics

    for _ in range(3):
        backward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        metrics = backward()
    # No optimizer updates occur in warmup or graph capture.
    assert not optimizer.state
    assert all(p.grad is not None for p in model.parameters())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    record = dict(width=width,params=sum(p.numel() for p in model.parameters()),seed=SEED,
                  epochs=EPOCHS,lr=LR,precision="bf16 autocast, FP32 parameters and states",
                  data=info["data_sha256"],order=info["order_sha256"],history=[])
    print("start",width,record["params"],flush=True)
    history = torch.empty((len(batches),8),device="cuda")
    for epoch, ids in enumerate(order):
        for j,index in enumerate(ids):
            i = epoch*len(batches)+j
            progress = max(0,(i-64)/(order.size-64))
            optimizer.param_groups[0]["lr"] = LR*min(1.,(i+1)/64)*(.1+.9*math.cos(progress*math.pi/2)**2)
            for dst,src in zip(buffers,surfaces[index//4]+batches[index]):
                dst.copy_(src)
            graph.replay()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            optimizer.step()
            history[j,:7].copy_(metrics)
            history[j,7].copy_(norm)
        stats = history.cpu()
        if not stats.isfinite().all():
            raise ValueError(f"Nonfinite training values at width {width}, epoch {epoch+1}")
        row = dict(zip(("loss","position","velocity","spin","timing","any","support","grad_norm"),
                       [round(float(x),6) for x in stats.mean(0)]))
        row["elapsed_s"] = round(time.perf_counter()-start,2)
        record["history"].append(row)
        print(width,epoch+1,row,flush=True)
    assert int(optimizer.state[model.body[0].weight]["step"])==order.size
    assert all(torch.isfinite(p).all() for p in model.parameters())
    record.update(updates=order.size,peak_mib=round(torch.cuda.max_memory_allocated()/MIB,2))
    checkpoint = RUN/f"width-{width}.pt"
    torch.save(model.state_dict(),checkpoint)
    record["checkpoint_sha256"] = digest(checkpoint.read_bytes())
    (REPORT/f"train-{width}.json").write_text(json.dumps(record,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--widths",nargs="+",type=int,default=WIDTHS,choices=WIDTHS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    assert torch.cuda.is_bf16_supported()
    RUN.mkdir(exist_ok=True,parents=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        dataset=prepare()
        info=dict(dataset[-1],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  seed=SEED,epochs=EPOCHS,peak_lr=LR,source_sha256=digest(Path(__file__).read_bytes()))
        print(info["traces"],"traces",info["hits"],"hits",info["padded_cells"],"cells",flush=True)
        path=REPORT/"training-data.json"
        if path.exists():
            assert json.loads(path.read_text())==info,"Training protocol changed"
        path.write_text(json.dumps(info,indent=2)+"\n")
        for w in args.widths:
            fit(w,dataset)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

