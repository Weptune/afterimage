"""Diagnostic overrides on an isolated inference copy. No changes to source or weights."""
import inspect
import textwrap
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from .audit_chains import CACHE,OUT,SOURCE,load_model,read,public_scene,read_public,schedules,verify
from .multibody import MultiBodyRollout
from .scene_session import SceneLookup


def controlled_response():
    # Compile an instrumented copy of the local frozen method. Only lanes 1-4
    # have changed iteration counts or simultaneous-pair handling. Recheck lane 0.
    src = textwrap.dedent(inspect.getsource(MultiBodyRollout.pair_response))
    loop = "for _ in range(min(8,n)):"
    validity = "times = torch.where(valid,entry,dt+1.)"
    impulse = "kick = -impulse.sum(2)*inv[:,None]"
    assert all(src.count(x)==1 for x in (loop,validity,impulse))
    src = src.replace(loop, """lane = torch.arange(len(pos),device=pos.device)[:,None,None]
    more = (lane==1)|(lane==3)
    once = (lane==2)|(lane==3)|(lane==4)
    seen = torch.zeros_like(confidence,dtype=torch.bool)
    for iteration in range(24):""")
    src = src.replace(validity, """valid = valid & ~(once & seen) & (more | (iteration<n))
        """+validity)
    src = src.replace(impulse,"seen = seen | active\n        "+impulse)
    ns = {"torch":torch,"F":F}
    exec(compile(src,"<diagnostic pair response>","exec"),ns)
    fn = ns["pair_response"]
    def run(self,x,pos,vel,spin,logits,dt):
        alt = logits.clone()
        alt[4].fill_(40.)
        return fn(self,x,pos,vel,spin,alt,dt)
    return run


@torch.inference_mode()
def main():
    verify()
    torch.set_num_threads(2)
    model = load_model()
    menu = schedules()[:,:,0].contiguous().cuda()
    lookup = SceneLookup(menu.device,(160,96,160),.125)
    model.sample = lookup
    model.pair_response = MethodType(controlled_response(),model)
    manifest = read(OUT/"events.json")
    cases = {c["key"]:c for p in ("","elastic-","geometry-","moving-")
             for c in read(SOURCE/(p+"panel.json"))["panel"]}
    for ix,(key,row) in enumerate(manifest.items()):
        data = read(CACHE/(key+".json"))
        x,g,f = read_public(cases[key]["public"],"cuda")
        v,i,*props = public_scene(row["world"])[1]
        truth = torch.tensor(data["real"]["states"],device=x.device)
        assert len(x)>2
        cmd = x.new_zeros((128,8,len(x),3))
        cmd[:,:,0] = menu[row["id"]]
        state = x[:,:13][None].expand(128,-1,-1).contiguous()
        results = []
        with torch.autocast("cuda",dtype=torch.float16):
            lookup.install(model.encode(v.cuda(),i.cuda(),*props))
            for step in range(8):
                # Correct target channels once at the first boundary after its hit.
                if step == (row["ticks"][-1]-1)//18+1:
                    for lane,channels in [(5,slice(0,3)),(6,slice(3,6)),(7,slice(6,13)),
                                          (8,slice(0,6)),(9,slice(0,13))]:
                        state[lane,1,channels] = truth[step*18-1,1,channels]
                # True states of every other body throughout, leaving the target free.
                if step:
                    state[10,0] = truth[step*18-1,0]
                    state[10,2:] = truth[step*18-1,2:]
                # Before the onset step, reset only the cue or only the relays.
                if step == (row["ticks"][0]-1)//18 and step:
                    state[11,0] = truth[step*18-1,0]
                    state[12,1:] = truth[step*18-1,1:]
                path,_,_ = model._rollout(x,g,f,state[:,:,:3].contiguous(),state[:,:,3:6].contiguous(),
                    1,model.dt,cmd[:,step:step+1].contiguous(),lookup.surface,
                    angular_state=state[:,:,6:].contiguous())
                state = path[:,0].contiguous().clone()
                results.append(state[:13].clone())
        out = torch.stack(results,1).cpu().numpy()
        assert np.isfinite(out).all()
        with np.load(CACHE/(key+".npz")) as z:
            np.testing.assert_array_equal(out[0],z["rollout"][0])
        np.save(CACHE/(key+".controls.npy"),out)
        if ix%14==0:
            print(key,"unchanged control exact",flush=True)
    verify()
    print("Diagnostic control passed in all cases")


if __name__=="__main__":
    main()

