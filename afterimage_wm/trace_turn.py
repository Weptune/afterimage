"""Frozen activation interventions on the original turning-force test. No fitting."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .build_cascade import digest
from .build_hidden import observations, read
from .forecast_hidden import PRED, ROOT, verify
from .hidden_physics import bounds, simulate
from .train_hidden import SEEDS, data_for, load, predict_xy
from .transfer_models import KINDS, SCALE, BLOCKS, LENGTH

KEY = "test/new_law/curl"
OUT = Path("runs/hidden-turn-trace")
FRAMES = (1,2,3,4,5,8,9,12,16,20)


def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    verify()
    commit = json.loads((PRED/"forecasts.json").read_text())
    assert digest(PRED/(KEY+".npz"))==commit["files"][KEY]
    assert digest(ROOT/"manifest.json")==commit["manifest"]
    OUT.mkdir(exist_ok=True,parents=True)
    d,clips = observations(ROOT,KEY)
    t = read(ROOT,KEY,"truth")
    for x in d.values():
        np.testing.assert_array_equal(x,x[t["twin"]])
    return d,clips,t


def coordinates(d):
    start = d["bodies"][:,0,:2]
    speed = np.linalg.norm(d["actions"],axis=-1)
    u = d["actions"]/speed[...,None]
    normal = np.stack((-u[...,1],u[...,0]),-1)
    lo,hi = bounds(d["bodies"])
    clearance = np.minimum(start-lo,hi-start).min(1)
    return normal, speed*.15 < clearance[:,None]


def no_contact(d,t):
    # Same integrator, move all four rails out of reach. Exclude both twins
    # from the first recorded discrepancy onward.
    b = d["bodies"].copy()
    b[:,1,0],b[:,2,0],b[:,3,1],b[:,4,1] = -10.,10.,-10.,10.
    free = simulate(b,d["actions"],t["params"])
    same = (free==t["target"]).all(-1)
    return np.logical_and.accumulate(same & same[t["twin"]],axis=-1)


def features(commands,delta):
    vel = torch.diff(F.pad(delta,(0,0,1,0)),dim=2)*20
    return torch.cat((commands,delta.flatten(2)*2,vel.flatten(2)),-1)


def parts(net,data,feat=None):
    edges,mask,dynamic,delay,actions,commands,delta,shift,coeff = data
    assert not delay.any() and (dynamic[:,0]==1).all() and not dynamic[:,1:].any()
    scene = net.scene_code(edges,mask,dynamic)[0][:,0]
    base = net.command(torch.cat((scene[:,None].expand(-1,actions.size(1),-1),actions),-1))
    raw = features(commands,delta) if feat is None else feat
    trial = net.physics.trial(raw)
    pooled = torch.cat((trial.mean(1,keepdim=True).expand(-1,actions.size(1),-1),
                        coeff@trial,shift[:,None].expand(-1,actions.size(1),-1)*10),-1)
    return base,raw,trial,pooled,net.physics.fuse(pooled)


def decode(net,base,z,mode="normal",answer=None,other=None):
    """Specialize to one dynamic puck, no delay. All static-body feedback is zero."""
    blocks = []
    state = None
    for i in range(BLOCKS):
        query = base+z+net.phase[i]
        if i and net.kind=="rollout" and mode!="off":
            if mode=="truth_xy":
                state = torch.cat((answer[:,:,LENGTH*i-1]*float(SCALE[0]),state[...,2:]),-1)
            elif mode=="shared":
                state = (state+state[other])/2
            query = query+F.pad(state,(0,query.size(-1)-6))
        block = net.cell(query).unflatten(-1,(LENGTH,6))
        state = block[:,:,-1]
        blocks.append(block[...,:2])
    return torch.cat(blocks,dim=2)/float(SCALE[0])


def metrics(pred,actual,normal,t,safe,free):
    plus = np.flatnonzero(t["params"][:,4]>0)
    minus = t["twin"][plus]
    lateral = lambda p: (p*normal[:,:,None]).sum(-1)
    y,truth = lateral(pred),lateral(actual)
    sep = y[plus]-y[minus]
    real = truth[plus]-truth[minus]
    select = safe[plus]
    early = y[:,:,2]
    ok = (early*truth[:,:,2])>0
    both = (ok[plus]&ok[minus])&select
    error = np.linalg.norm(pred-actual,axis=-1)
    def mean(x):
        return float(x.mean()) if x.size else None
    out = dict(sign_accuracy=mean(ok[safe]), signed_mm=mean(1000*sep[:,:,2][select]),
        true_mm=mean(1000*real[:,:,2][select]), abs_individual_mm=mean(1000*abs(early[safe])),
        both_correct_fraction=mean(both[select]), correct_pair_mm=mean(1000*sep[:,:,2][both]),
        correct_pair_truth_mm=mean(1000*real[:,:,2][both]),
        safe_mae_mm=mean(1000*abs(early-truth[:,:,2])[safe]),
        all_xy_mm=mean(1000*error), time={})
    for f in FRAMES:
        k = f-1
        m = free[plus,:,k]
        fixed = free[plus,:,-1]
        out["time"][str(f)] = dict(pairs=int(m.sum()),
            predicted_mm=mean(1000*sep[:,:,k][m]),truth_mm=mean(1000*real[:,:,k][m]),
            fixed_mm=mean(1000*sep[:,:,k][fixed]),fixed_truth_mm=mean(1000*real[:,:,k][fixed]),
            free_xy_mm=mean(1000*error[:,:,k][free[:,:,k]]),
            all_xy_mm=mean(1000*error[:,:,k]))
    return out


def average(rows):
    if isinstance(rows[0],dict):
        return {k:average([r[k] for r in rows]) for k in rows[0]}
    return None if any(x is None for x in rows) else float(np.mean(rows))


def interventions(net,data,other,answer):
    base,raw,trial,pool,z = parts(net,data)
    normal = decode(net,base,z)
    yield "normal",normal
    if net.kind=="rollout":
        for mode in ("off","shared","truth_xy"):
            p = decode(net,base,z,mode,answer,other)
            torch.testing.assert_close(p[:,:,:4],normal[:,:,:4],atol=0,rtol=0)
            yield mode,p
    center = (z+z[other])/2
    yield "double_difference",decode(net,base,center+2*(z-center))
    yield "equal_context",decode(net,base,center)
    # Equalize one stream at a time across the pair, leaving the other intact.
    for name,start,end in (("equal_mean",0,64),("equal_weighted",64,128)):
        x = pool.clone()
        x[...,start:end] = (pool[...,start:end]+pool[other,...][...,start:end])/2
        yield name,decode(net,base,net.physics.fuse(x))
    # Intervene on *features*, not a spliced movie. No boundary velocity spike.
    for name,start,end in (("early_only",4,20),("late_only",0,4)):
        x = raw.clone()
        for offset in (2,42):
            sl = slice(offset+2*start,offset+2*end)
            x[...,sl] = (raw[...,sl]+raw[other][...,sl])/2
        yield name,decode(net,base,parts(net,data,x)[-1])


@torch.inference_mode()
def run():
    d,clips,t = setup()
    normal,safe = coordinates(d)
    free = no_contact(d,t)
    assert free[:,:,2][safe].all()
    start = d["bodies"][:,0,:2]
    actual = t["target"]-start[:,None,None]
    device = "cuda"
    data = data_for(d,clips,device)
    other = torch.as_tensor(t["twin"],device=device)
    answer = torch.as_tensor(actual,device=device,dtype=torch.float32)
    results = {}
    with np.load(PRED/(KEY+".npz")) as f:
        for kind in KINDS:
            saved = f[kind]
            rows = []
            for i,seed in enumerate(SEEDS):
                net = load(kind,seed,device)
                orig = [v.clone() for v in net.state_dict().values()]
                np.testing.assert_array_equal(predict_xy(net,data,start),saved[i])
                row = {}
                for mode,p in interventions(net,data,other,answer):
                    pred = p.cpu().numpy()
                    if mode=="normal":
                        delta = np.max(np.abs(pred+start[:,None,None]-saved[i]))
                        assert delta<1e-5,delta
                        row["max_trace_difference_m"] = float(delta)
                    row[mode] = metrics(pred,actual,normal,t,safe,free)
                assert all(torch.equal(v,w) for v,w in zip(orig,net.state_dict().values(),strict=True))
                rows.append(row)
                print(kind,seed,round(row["normal"]["signed_mm"],2),flush=True)
            results[kind] = dict(average=average(rows),seeds=rows)
    verify()
    result = dict(methods=results,seeds=SEEDS,safe_pairs=int(safe.sum()//2),code=digest(Path(__file__)),
                  lock=digest(PRED/"frozen.json"))
    (OUT/"interventions.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
