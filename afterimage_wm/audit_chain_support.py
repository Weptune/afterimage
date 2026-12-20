"""Isolate support, pair aggregation and sampling phase on frozen trajectories."""
import math

import numpy as np
import torch

from .audit_chains import CACHE, OUT, SOURCE, load_model, public_scene, read, read_public, schedules, verify
from .scene_session import SceneLookup

VARIANTS = ("baseline","teacher","fixed_y","fixed_y_unity","unity","pre_y","pre_xz",
            "mean_pool","mean_pool_teacher","pre_pv_unity","pre_pv_fixed_y","passive_fixed_y")
SHIFTS = {"native":(0,0,0),"y":(0,.0625,0),"xz":(.0625,0,.0625),"cell":(.125,.125,.125)}


@torch.inference_mode()
def main():
    verify()
    torch.set_num_threads(2)
    model = load_model()
    menu = schedules()[:,:,0].contiguous().cuda()
    lookup = SceneLookup(menu.device,(160,96,160),.125)
    model.sample = lookup
    manifest = read(OUT/"events.json")
    cases = {c["key"]:c for p in ("","elastic-","geometry-","moving-")
             for c in read(SOURCE/(p+"panel.json"))["panel"]}

    def normalize(module,args):
        # Match the training-time per-node scale if all n-1 messages were identical.
        messages = args[0].clone()
        n = messages.size(1)
        messages[7:9] *= math.sqrt(n/2)/(n-1)
        return (messages,)

    original = model.pair_response
    def response(x,pos,vel,spin,logits,dt):
        alt = logits.clone()
        alt[3:5].fill_(40.)
        alt[9].fill_(40.)
        return original(x,pos,vel,spin,alt,dt)
    model.pair_response = response
    model.pool.register_forward_pre_hook(normalize)
    for ix,(key,row) in enumerate(manifest.items()):
        data = read(CACHE/(key+".json"))
        x,g,f = read_public(cases[key]["public"],"cuda")
        v,i,*props = public_scene(row["world"])[1]
        truth = torch.tensor(data["real"]["states"],device=x.device)
        cmd = x.new_zeros((128,8,len(x),3))
        cmd[:,:,0] = menu[row["id"]]
        cmd[11].zero_()
        out = {}
        with torch.autocast("cuda",dtype=torch.float16):
            for tag,delta in SHIFTS.items():
                vertices = v if tag=="native" else torch.cat((v,v.amin(0,keepdim=True)-v.new_tensor(delta)))
                field = model.encode(vertices.cuda(),i.cuda(),*props)
                lookup.install(field)
                state = x[:,:13][None].expand(128,-1,-1).contiguous()
                results = []
                for step in range(8):
                    if step:
                        before = truth[step*18-1]
                        state[1] = before
                        state[8] = before
                        if step == (row["ticks"][0]-1)//18:
                            state[5,:,1:6:3] = before[:,1:6:3]
                            state[6,:,:6] = before[:,:6]
                            state[6,:,1:6:3] = state[0,:,1:6:3]
                            state[9:11,:,:6] = before[:,:6]
                    path,_,_ = model._rollout(x,g,f,state[:,:,:3].contiguous(),state[:,:,3:6].contiguous(),
                        1,model.dt,cmd[:,step:step+1].contiguous(),lookup.surface,
                        angular_state=state[:,:,6:].contiguous())
                    state = path[:,0].contiguous().clone()
                    # Keep height and vertical speed fixed like the GPU screen.
                    for first,last in [(2,4),(10,12)]:
                        state[first:last,:,1] = x[:,1]
                        state[first:last,:,4] = 0
                    results.append(state[:len(VARIANTS) if tag=="native" else 2].clone())
                out[tag] = torch.stack(results,1).cpu().numpy()
                assert np.isfinite(out[tag]).all()
        with np.load(CACHE/(key+".npz")) as z:
            np.testing.assert_array_equal(out["native"][[0,1,4]],z["rollout"][:3])
        np.savez_compressed(CACHE/(key+".support.npz"),**out)
        if ix%10==0:
            print(ix,key,"parity passed",flush=True)
    verify()
    print("Support controls complete")


if __name__=="__main__":
    main()

