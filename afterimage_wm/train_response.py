"""Three controlled 5M arms. Reuse the locked data and loss from the width pilot."""
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from . import train_mesh_comparison as pilot
from .mesh_rollout import MeshRollout
from .mesh_inputs import ROOT

WIDTH = 416
ARMS = ("baseline", "momentum", "response")
RUN = ROOT/"runs/mesh-response-v1"
REPORT = ROOT/"docs/evidence/afterimage-mesh-response"


def build(arm):
    if arm == "response":
        from .collision_response import ResponseRollout
        return ResponseRollout(width=WIDTH, depth=2)
    assert arm in ARMS
    return MeshRollout(width=WIDTH, depth=2)


def momentum_loss(pred,truth,x,weight):
    # Each alternative has the same target start. Row 0 is always passive.
    # Actions never act directly on body 1. Use the observed velocity change
    # versus passive motion, including any indirect effect of the surroundings.
    def relative(states):
        v=states[:,:,1,3:6]
        return (v-v[:1])/x[1,17]
    p,y=relative(pred),relative(truth)
    # Emphasize the step containing the largest physical response and all
    # subsequent states, while keeping a penalty for false transfers on misses.
    jump=F.pad(y[:,1:]-y[:,:-1],(0,0,1,0))
    jump[:,0]=y[:,0]
    emphasis=1.+4.*(jump.norm(dim=-1)>.25).float()+2.*(y.norm(dim=-1)>.25).float()
    error=F.smooth_l1_loss(p,y,reduction="none",beta=.25).mean(-1)
    return weight*(error*emphasis).mean()


def initial_hash(model):
    return pilot.digest(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters()))


def fit(arm,data):
    surfaces,batches,order,lock=data
    torch.manual_seed(pilot.SEED)
    model=build(arm).cuda().train()
    with torch.no_grad():
        model.update[-1].weight.zero_()
        model.update[-1].bias.zero_()
        model.event.bias.fill_(-3.)
    count=sum(p.numel() for p in model.parameters())
    assert count==5028328
    record=dict(arm=arm,params=count,width=WIDTH,seed=pilot.SEED,epochs=pilot.EPOCHS,
                order=lock["order_sha256"],data=lock["data_sha256"],initial=initial_hash(model),
                lr=pilot.LR,extra_weight=0. if arm=="baseline" else 1.,history=[])
    if arm!="baseline":
        assert record["initial"]==json.loads((REPORT/"baseline.json").read_text())["initial"]
    opt=torch.optim.AdamW(model.parameters(),lr=pilot.LR,weight_decay=.01,fused=True)
    buffers=[a.clone() for a in surfaces[0]+batches[0]]
    gravity=torch.tensor([0.,-9.81,0.],device="cuda")
    # Capture the existing objective's rollout without a second network pass.
    outputs=[]
    hook=model.register_forward_hook(lambda m,args,out:outputs.append(out[0]))
    def backward():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,metrics=pilot.objective(model,buffers,gravity)
            states=outputs.pop()
            aux=momentum_loss(states,buffers[7],buffers[5],record["extra_weight"])
        (loss+aux if arm!="baseline" else loss).backward()
        return torch.cat([metrics,aux.detach().reshape(1)])
    for _ in range(3):
        backward()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        metrics=backward()
    hook.remove()
    assert not opt.state and all(p.grad is not None for p in model.parameters())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    print("start",arm,count,record["initial"],flush=True)
    history=torch.empty((len(batches),9),device="cuda")
    for epoch,ids in enumerate(order):
        for j,index in enumerate(ids):
            i=epoch*len(batches)+j
            progress=max(0,(i-64)/(order.size-64))
            opt.param_groups[0]["lr"]=pilot.LR*min(1.,(i+1)/64)*(.1+.9*math.cos(progress*math.pi/2)**2)
            for dst,src in zip(buffers,surfaces[index//4]+batches[index]):
                dst.copy_(src)
            graph.replay()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            opt.step()
            history[j,:8].copy_(metrics)
            history[j,8].copy_(grad)
        stats=history.cpu()
        assert stats.isfinite().all(),(arm,epoch,"non-finite loss or gradient")
        row=dict(zip(("base","position","velocity","spin","timing","any","support","momentum","grad_norm"),
                     [round(float(x),6) for x in stats.mean(0)]))
        row["elapsed_s"]=round(time.perf_counter()-start,2)
        record["history"].append(row)
        print(arm,epoch+1,row,flush=True)
    assert int(opt.state[model.body[0].weight]["step"])==order.size==1152
    assert all(torch.isfinite(p).all() for p in model.parameters())
    record.update(updates=order.size,peak_mib=round(torch.cuda.max_memory_allocated()/pilot.MIB,2))
    path=RUN/(arm+".pt")
    torch.save(model.state_dict(),path)
    record["checkpoint_sha256"]=pilot.digest(path.read_bytes())
    (REPORT/(arm+".json")).write_text(json.dumps(record,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True,parents=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        data=pilot.prepare()
        lock=json.loads((pilot.REPORT/"training-data.json").read_text())
        assert all(lock[k]==v for k,v in data[-1].items())
        assert lock["source_sha256"]==pilot.digest(pilot.Path(pilot.__file__).read_bytes())
        # No contact or action in the reference branch, mass 1 kg, fixed actor.
        for x,u,truth,pair,static in data[1]:
            assert not u[0].any() and not pair[0].any() and not u[:,:,1].any() and x[1,17]==1
        for arm in args.arms:
            fit(arm,data)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

