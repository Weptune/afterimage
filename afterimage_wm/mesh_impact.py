"""Frozen, batched restarts on replayed pair contacts. No fitting or threshold selection."""
import json

import numpy as np
import torch

from .mesh_inputs import INPUT, ROOT, scene, schedules
from .mesh_rollout import MeshRollout
from .score_mesh_comparison import check_models, load_labels, LABELS, REPORT, RUN, WIDTHS, digest

DATA = INPUT.parent/"mesh-impact"
DEST = ROOT/"docs/evidence/afterimage-mesh-impact"
BATCH = 512


def inputs(name, record, labels):
    raw = (DATA/(name+".json")).read_bytes()
    assert digest(raw)==record["sha"]
    rows = json.loads(raw)
    def values(key):
        return np.array([r[key] for r in rows])
    j,k,tick,first = map(values, ("j","k","tick","first"))
    ref = load_labels(labels)
    np.testing.assert_array_equal(np.stack((j,k),1),np.argwhere(ref["hit"]>0))
    np.testing.assert_array_equal(ref["hit"][j,k],tick)
    assert np.all((first==tick+1)|(first==0))
    assert len(rows) <= BATCH and record["maxPrefix"]==0 and record["maxControl"]==0
    state,mesh=scene(name)
    _,g,floor=state
    starts=torch.stack([scene(name,i)[0][0] for i in range(4)])
    assert torch.equal(starts[0:1,:,13:].expand(4,-1,-1),starts[:,:,13:])
    assert (starts[:,:,17]==1).all() and floor==0
    x=starts[j,:,:13].numpy()
    truth=np.concatenate([x[:,None],values("states")],1).astype("f4")
    ctrl=np.concatenate([x[:,None],values("control")],1).astype("f4")
    step=(np.where(first>0,first,tick)-1)//18
    for i,t in enumerate(step):
        np.testing.assert_allclose(truth[i,:t+1],ctrl[i,:t+1],atol=.0001)
    return state,mesh,dict(j=j,k=k,tick=tick,first=first,step=step,truth=truth,ctrl=ctrl,
                           axis=values("axis"),early=values("after"),cached=ref["end"][j,k])


def pad(t):
    return torch.cat([t,t[:1].expand(BATCH-len(t),*t.shape[1:])]).cuda()


def unit(v):
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1.e-9)


def evaluate(model,w,name,data,commands,*,run_dir=RUN):
    (x,g,floor),(v,i,*props),raw=data
    j,k=raw["j"],raw["k"]
    x,g=x.cuda(),g.cuda()
    surface=model.encode(v.cuda(),i.cuda(),*props)
    u=pad(commands[k])
    truth=pad(torch.from_numpy(raw["truth"]))
    ctrl=pad(torch.from_numpy(raw["ctrl"]))
    t=pad(torch.from_numpy(raw["step"])).long()
    ids=torch.arange(BATCH,device="cuda")
    def run(state,cmd):
        y,logits,_=model._rollout(x,g,floor,state[...,:3],state[...,3:6],cmd.size(1),
                                   model.dt,cmd,surface,angular_state=state[...,6:13])
        return torch.cat((state[:,None],y),1),logits[:,:,0,1].float()
    base,logits=run(truth[:,0],u)
    passive,_=run(truth[:,0],torch.zeros_like(u))
    # The original evaluation used one start per batch. Check this regrouping
    # against the frozen official outputs before injecting any simulator states.
    with np.load(run_dir/f"{w}-{name}.npz") as saved:
        def verify(t,key):
            np.testing.assert_allclose(t[:len(j)].cpu().numpy(),saved[key][j,k],atol=1e-5,rtol=1e-5)
        verify(base[:,-1,1,:3],"target")
        verify(logits.flatten(1).amax(1),"score")
        verify(logits.flatten(1).argmax(1),"bin")
    # The original head is read-only. Explicit response uses its logits.
    if name=="city":
        hook=model.event.register_forward_hook(lambda m,inp,out:torch.full_like(out,50.))
        try:
            same,changed=run(truth[:,0],u)
        finally:
            hook.remove()
        assert not torch.equal(logits,changed)
        assert torch.equal(base,same) != hasattr(model,"pair_response")
    def suffix(state,offset):
        # Roll to the original horizon. Ignore padding after the deadline.
        idx=offset[:,None]+torch.arange(8,device="cuda")
        cmd=torch.cat((u,torch.zeros_like(u[:,:1])),1)[ids[:,None],idx.clamp_max(8)]
        y,event=run(state,cmd)
        return y,event
    def final(y,offset):
        return y[ids,8-offset,1,:3]
    before=truth[ids,t]
    pre,pre_event=suffix(before,t)
    post=truth[ids,t+1]
    after,_=suffix(post,t+1)
    # Restart from our own prediction to validate time alignment, angular state
    # and command indexing including a possible second impulse.
    own,_=suffix(base[ids,t],t)
    torch.testing.assert_close(final(own,t),base[:,-1,1,:3],atol=1.e-5,rtol=1.e-5)
    ref=ctrl[ids,t+1,1,3:6]
    real=post[:,1,3:6]-ref
    estimated=pre[:,1,1,3:6]-ref
    variants=dict(direction=unit(real)*estimated.norm(dim=-1,keepdim=True),
                  magnitude=unit(estimated)*real.norm(dim=-1,keepdim=True),vector=real)
    results=dict(base=base,passive=passive,logits=logits,pre_end=final(pre,t),pre_step=pre[:,1],
                 pre_event=pre_event[:,0],post_end=final(after,t+1),post_future=after[:,:5])
    for key,correction in variants.items():
        state=pre[:,1].clone()
        state[:,1,3:6]=ref+correction
        y,_=suffix(state,t+1)
        results[key]=final(y,t+1)
    # Factor the surprising cost of a full pre-impact state reset.
    for key,sections in dict(position=[(0,3)],velocity=[(3,6)],linear=[(0,6)],
                             angular=[(6,13)],spin=[(10,13)],orientation=[(6,10)]).items():
        state=base[ids,t].clone()
        for a,b in sections:
            state[...,a:b]=before[...,a:b]
        y,_=suffix(state,t)
        results["reset_"+key]=final(y,t)
    # Independent second experiment. Correct the natural branch directly,
    # keeping the model's own pre-impact history and the original time grid.
    natural=base[ids,t+1]
    est=natural[:,1,3:6]-ref
    for key,correction in dict(direction=unit(real)*est.norm(dim=-1,keepdim=True),
                               magnitude=unit(est)*real.norm(dim=-1,keepdim=True),vector=real).items():
        state=natural.clone()
        state[:,1,3:6]=ref+correction
        y,_=suffix(state,t+1)
        results["natural_"+key]=final(y,t+1)
    # Replace subsets of the post-impact state with their matched true values.
    for key,body,sl in (("position",1,slice(0,3)),("target",1,slice(None)),
                        ("velocities",slice(None),slice(3,6)),("linear",slice(None),slice(0,6))):
        state=natural.clone()
        state[:,body,sl]=post[:,body,sl]
        y,_=suffix(state,t+1)
        results["post_"+key]=final(y,t+1)
    for key,value in results.items():
        assert value.isfinite().all(),key
    np.savez(run_dir/f"impact-{w}-{name}.npz",**{key:v[:len(k)].cpu().numpy() for key,v in results.items()})


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    check_models()
    manifest=json.loads((DATA/"manifest.json").read_text())
    worlds={r["id"]:r for r in json.loads((LABELS/"labels.json").read_text())["worlds"] if r["split"]=="test"}
    assert sorted(worlds)==sorted(r["id"] for r in manifest)
    commands=schedules()
    panel={}
    for r in manifest:
        name=r["id"]
        panel[name]=inputs(name,r,worlds[name])
        np.savez(RUN/f"impact-ref-{name}.npz",**panel[name][2])
    for w in WIDTHS:
        model=MeshRollout(width=w)
        model.load_state_dict(torch.load(RUN/f"width-{w}.pt",map_location="cpu",weights_only=True))
        model.eval().requires_grad_(False).cuda()
        with torch.autocast("cuda",dtype=torch.float16):
            for name,data in panel.items():
                evaluate(model,w,name,data,commands)
                print(w,name,"verified",flush=True)
        del model
    check_models()


if __name__=="__main__":
    main()

