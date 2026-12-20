"""Counterfactual, same-direction strength sweep on frozen turning-force models."""
import json
from pathlib import Path

import numpy as np
import torch

from .build_cascade import digest
from .hidden_physics import NOMINAL, simulate
from .trace_turn import OUT, KINDS, SEEDS, average, coordinates, data_for, load, parts, setup, verify

RATES = np.linspace(2.,3.7,5)


def ordered(d):
    """Align action menu slots by their original grid bins and trials by vertical impulse."""
    a = d["actions"]
    column = np.rint((a[...,0]-.35)/.5375).astype(int)
    row = np.rint((a[...,1]+1.35)/.675).astype(int)
    keys = 5*column+row
    assert (np.sort(keys,axis=1)==np.arange(25)).all()
    index = np.arange(len(a))[:,None]
    return dict(d,actions=a[index,keys.argsort(1)],
                demo_actions=d["demo_actions"][index,d["demo_actions"][...,1].argsort(1)])


def draw(d, sign):
    # Simulate only the three clips. Queries before 150 ms on the safe subset
    # see no impacts, so scaling a unit free-flight displacement is exact.
    n = len(d["actions"])
    p = np.tile(NOMINAL,(len(RATES),1))
    p[:,4] = sign*RATES
    b = np.repeat(d["bodies"][:1],len(RATES),axis=0)
    b[:,0,:2] = 0.
    b[:,1,0],b[:,2,0],b[:,3,1],b[:,4,1] = -10.,10.,-10.,10.
    normal = simulate(b,np.tile([[[1.,0.]]],(len(RATES),1,1)),p)[:,0,2,1]
    truth = normal[:,None,None]*np.linalg.norm(d["actions"],axis=-1)[None]
    public = {k:np.tile(x,(len(RATES),)+(1,)*(x.ndim-1)) for k,x in d.items()}
    clips = simulate(public["demo_bodies"],public["demo_actions"],np.repeat(p,n,axis=0))
    return public,clips,truth


def match(x):
    """Frozen five-way retrieval, same sign, different arenas, no fitted map.

    x: [strength,layout,query,features]. Each test vector gets all five
    candidates from one other arena, with matched nominal action bins.
    """
    n = len(RATES)
    assert x.size(0)==n
    scores = []
    for offset in (1,7,29,83):
        ref = x.roll(offset,1)
        # Loop to bound GPU allocations and avoid subtracting similar squared norms.
        dist = torch.stack([(x-r).square().sum(-1) for r in ref])
        pick = dist.argmin(0)
        real = torch.arange(n,device=x.device)[:,None,None]
        correct = (pick==real).float().mean()
        mae = (pick-real).abs().float().mean()*(RATES[1]-RATES[0])
        endpoint = torch.stack([dist[0],dist[-1]])[:,[0,-1]].argmin(0)
        binary = (endpoint==real[:2]).float().mean()
        scores.append(torch.stack([correct,mae,binary]))
    acc,mae,extreme = torch.stack(scores).mean(0).tolist()
    return dict(five_way=acc,rate_mae=mae,extreme_accuracy=extreme)


def layers(net,data,n):
    base,raw,trial,pool,z = parts(net,data)
    for label,x in (("features",raw),("trial",trial)):
        yield label,x.reshape(len(RATES),n,1,-1)
    for label,x in (("mean",pool[:,:1,:64]),("weighted",pool[...,64:128]),("fused",z)):
        yield label,x.unflatten(0,(len(RATES),n))
    x = base+z+net.phase[0]
    for i,layer in enumerate(net.cell):
        x = layer(x)
        if i in (1,3):
            yield f"cell_{i}",x.unflatten(0,(len(RATES),n))
    xy = x.unflatten(-1,(4,6))[...,:2]/4
    yield "block_xy",xy.flatten(2).unflatten(0,(len(RATES),n))


def response(pred,truth,safe):
    x,y = pred[:,safe],truth[:,safe]
    actual = y[-1]-y[0]
    change = x[-1]-x[0]
    return dict(predicted_mm=dict(zip(map(str,RATES),(1000*x.mean(1)).tolist())),true_mm=dict(zip(map(str,RATES),(1000*y.mean(1)).tolist())),
        predicted_change_mm=float(1000*change.mean()),true_change_mm=float(1000*actual.mean()),
        gain=float(change.mean()/actual.mean()),increased=float((change>0).mean()),
        monotonic=float((np.diff(x,axis=0)>0).all(0).mean()))


@torch.inference_mode()
def run():
    d,_,t = setup()
    d = ordered({k:v[t["params"][:,4]>0] for k,v in d.items()})
    n = len(d["actions"])
    normal,safe = coordinates(d)
    result = dict(rates=RATES.tolist(),layouts=n,safe=int(safe.sum()),code=digest(Path(__file__)),
                  seeds=SEEDS,methods={k:[] for k in KINDS})
    for sign in (-1,1):
        public,clips,truth = draw(d,sign)
        data = data_for(public,clips,"cuda")
        for kind in KINDS:
            for i,seed in enumerate(SEEDS):
                net = load(kind,seed,"cuda")
                orig = [x.clone() for x in net.state_dict().values()]
                stages = {}
                for label,x in layers(net,data,n):
                    stages[label] = match(x)
                    if label=="block_xy":
                        xy = x[...,4:6].cpu().numpy()
                        y = (xy*normal[None]).sum(-1)
                r = response(y*sign,truth*sign,safe)
                assert all(torch.equal(x,y0) for x,y0 in zip(orig,net.state_dict().values(),strict=True))
                result["methods"][kind].append(dict(stages=stages,response=r))
                print(sign,kind,seed,"gain",round(r["gain"],3),"context retrieval",
                      round(stages["fused"]["five_way"],3),flush=True)
    # Combine the two signs with equal weight, retaining all per-seed rows.
    for k,rows in result["methods"].items():
        paired = [average([a,b]) for a,b in zip(rows[:len(SEEDS)],rows[len(SEEDS):],strict=True)]
        result["methods"][k] = dict(average=average(paired),per_seed=paired,by_sign=rows)
        print(k,result["methods"][k]["average"])
    verify()
    (OUT/"strength.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
