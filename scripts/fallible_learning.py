"""Visual transfer control and agreement learning with no test-time feedback."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scripts.bay_evidence import signs, visual
from scripts.bay_transfer import load

OUT = Path("docs/evidence/fallible-reference")
KS = (1,2,4,8,16)
PS = (.9,.5,.1)


@torch.inference_mode()
def visual_check(device):
    bank = signs(True,device)
    networks = [load(f"top-concat-{i}",False,True,device) for i in range(1,4)]
    results = {}
    for k in KS:
        rng = torch.Generator(device=device).manual_seed(8110+k)
        size = 4096
        row = torch.arange(size, device=device)
        def rand(*shape):
            return torch.rand(*shape,generator=rng,device=device)
        def expose(ids):
            return (bank[ids]+12*(rand(*ids.shape,27)-.5)-128)/128
        ids = rand(size,len(bank)).argsort(1)[:,:32]
        order = rand(size,32).argsort(1)
        target = order[:,0]
        label = ids[row,target]
        screens = ids.clone()
        screens[row[:,None],order[:,:k]] = label[:,None]
        screens[row,order[:,k+1]] = ids[row,order[:,k]]
        panel,view,actual = expose(label),expose(screens),expose(ids)
        # A reversed sensor shows a non-target for a true match and vice versa.
        opposite = label[:,None].expand_as(ids).clone()
        opposite[row,target] = ids[row,order[:,k]]
        false = expose(opposite)
        stop = torch.full_like(target,-1)
        results[f"{k}_matches"] = (screens==label[:,None]).cpu().numpy()
        results[f"{k}_target"] = target.cpu().numpy()
        for i,(repair,policy) in enumerate(networks,1):
            x = visual(panel,view,actual,stop)
            val = policy(x).sigmoid()
            val[:,:32] -= .10
            q = val.argmax(1)
            q[q==32] = -1
            key = f"{k}_{i}_"
            results[key+"query"] = q.cpu().numpy()
            results[key+"stop"] = repair(x).argmax(1).cpu().numpy()
            for tag,source in (("truth",actual),("reverse",false)):
                results[key+tag] = repair(visual(panel,view,source,q)).argmax(1).cpu().numpy()
    np.savez_compressed(OUT/"visual.npz",**results)


def features(k,n,yes):
    k,n,yes = np.broadcast_arrays(k,n,yes)
    rate = (yes-.5*n)/np.maximum(1,n)
    return np.stack([1/k, n/32, rate],-1).astype(np.float32)


def histories():
    rng = np.random.default_rng(8142)
    size = 196608
    k = rng.choice([2,3,4,6,8],size)
    p = np.tile(PS,size//3)
    rng.shuffle(p)
    n = rng.integers(33,size=size)
    # Independent jam and inspection each episode. The controller can never
    # see the earlier inspection outcomes, only the reported yes/no signals.
    earlier = rng.random((size,32)) < 1/k[:,None]
    reports = earlier == (rng.random((size,32)) < p[:,None])
    yes = (reports & (np.arange(32)<n[:,None])).sum(1)
    repaired = rng.random(size)<1/k
    final = repaired == (rng.random(size)<p)
    return dict(k=k.astype(np.uint8),n=n.astype(np.uint8),yes=yes.astype(np.uint8),
                repaired=repaired,reported=final)


def net():
    return nn.Sequential(nn.Linear(3,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    visual_check("cuda" if torch.cuda.is_available() else "cpu")
    data = histories()
    np.savez_compressed(OUT/"examples.npz",**data)
    x = torch.from_numpy(features(data["k"],data["n"],data["yes"]))
    y = torch.tensor(data["repaired"]==data["reported"],dtype=torch.float32)
    rows = np.indices((len(KS),33,33))
    k,n,h = np.array(KS)[rows[0]],rows[1],rows[2]
    grid = torch.from_numpy(features(k,n,np.minimum(n,h)))
    result = {}
    for seed in range(1,6):
        torch.manual_seed(seed)
        model = net()
        opt = torch.optim.AdamW(model.parameters(),lr=.003)
        trace = []
        for step in range(2400):
            ids = torch.randint(len(x),(256,))
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[ids]).flatten(),y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            trace.append(loss.item())
        torch.save(model.state_dict(), OUT/f"agreement-{seed}.pt")
        with torch.no_grad():
            prob = model(grid).squeeze(-1).sigmoid().numpy()
        assert np.isfinite(prob).all()
        result[str(seed)] = prob
        result[f"loss_{seed}"] = np.array(trace)
        print(seed,"no prior checks",prob[:,0,0],"low positives",prob[:,32,6],flush=True)
    np.savez_compressed(OUT/"estimates.npz",**result)


if __name__ == "__main__":
    run()
