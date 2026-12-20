"""Compare all FP32 terminal state bits and rankings across fresh delivery scenes."""
import json
import numpy as np
import torch

from .profile_delivery import load, query, clock, OUT, DOC, verify, public_scene, MeshSession
from .prefix_session import PrefixSession
from .pair_attention import PairAttention


def summary(values):
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),p90=float(np.percentile(values,90)),
                below136=sum(x<136 for x in values))


def test_attention():
    generator = torch.Generator(device="cuda").manual_seed(5)
    count = 0
    for _ in range(3):
        x = torch.randn((512,2,3,13,32),device="cuda",dtype=torch.float16,generator=generator)
        mode = PairAttention(x.device)
        for scale in (1.,.1,.3,.5,.8,1.5,3.,5.,10.):
            q,k,v = (x*scale).permute(2,0,3,1,4).unbind()
            ref = torch.nn.functional.scaled_dot_product_attention(q,k,v)
            actual = mode.run(q,k,v)
            assert torch.equal(ref.view(torch.int16),actual.view(torch.int16))
            count += actual.numel()
    return count


@torch.inference_mode()
def main():
    model, commands = load()
    panel = json.loads((DOC/"panel.json").read_bytes())
    times, setup = [], []
    torch.manual_seed(42)
    for w,name in enumerate(dict.fromkeys(r["name"] for r in panel)):
        states,mesh = public_scene(name)
        trials = [(r["j"],g["center"]) for r in panel if r["name"]==name for g in r["goals"]]
        trials.extend((j,[0,0,0]) for j in range(len(states)) if all(j!=k for k,_ in trials))
        sessions = {}
        cost = {}
        for method in ("reference","shared","fused","pair"):
            t = clock()
            if method=="reference":
                sessions[method] = MeshSession(model,states[0],mesh)
            else:
                sessions[method] = PrefixSession(model,states[0],mesh,commands,
                    fused=method in ("fused","pair"),attention=method=="pair")
            torch.cuda.synchronize()
            cost[method]=(clock()-t)*1000
        setup.append(dict(world=name,ms=cost))
        s = sessions["pair"]
        field = s.surface
        for points in (torch.randn((512,2,3,7,3),device="cuda")*4,
                       field.origin + (torch.randint(-2,90,(512,2,3,7,3),device="cuda")+.5)*field.pitch):
            torch.testing.assert_close(model.sample(field,points),s.model.sample(field,points),rtol=0,atol=0)
        if w == 0:
            changed = commands.clone()
            changed[0,0,0,0] += 1.
            try:
                s.predict(states[0],changed)
            except ValueError:
                pass
            else:
                raise AssertionError("Changed menu must be rejected")
            for session in sessions.values():
                query(session,states[0],commands,[0,0,0])
            del session
        for i,(j,goal) in enumerate(trials):
            order = list(sessions)
            offset = (w+i)%len(order)
            results = {key:query(sessions[key],states[j],commands,goal) for key in order[offset:]+order[:offset]}
            y,rank,_=results["reference"]
            for key,(z,r,_) in results.items():
                if z.tobytes()!=y.tobytes() or r!=rank:
                    raise ValueError((name,j,key,np.count_nonzero(z!=y),abs(z-y).max(),r==rank))
            times.append(dict(world=name,start=j,center=goal,ms={k:x[2]["wall_ms"] for k,x in results.items()}))
        print(name,len(trials),"identical",flush=True)
        del sessions,s,field
    count = test_attention()
    verify()
    stats = {k:summary([row["ms"][k] for row in times]) for k in times[0]["ms"]}
    print(stats)
    OUT.mkdir(exist_ok=True)
    (OUT/"parity.json").write_text(json.dumps(dict(setup=setup,stats=stats,measurements=times,
                                 attention_values_checked=count),indent=2)+"\n")


if __name__=="__main__":
    main()

