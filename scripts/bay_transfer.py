"""Matched pooling intervention with pre- and post-inspection network exchanges."""
import numpy as np
import torch
from scripts.bay_evidence import OUT, signs, BayNet, train, evaluate, scenes


def load(key, diff, top, device):
    pair = torch.load(OUT/f"{key}.pt",map_location=device,weights_only=True)
    models = [BayNet(diff,value,top).to(device) for value in (False,True)]
    for net,state in zip(models,pair):
        net.load_state_dict(state)
        net.eval()
    return models


def run():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = signs(True,device)
    for n in (4,8,16,32):
        rng = torch.Generator(device=device).manual_seed(6190+n)
        p,v,c,j,pair = scenes(bank,n,4096,rng,True)
        # Preserve all target codes even though the policy sees only one reference.
        def decode(x):
            return (x.view(*x.shape[:-1],9,3)[...,1] > 0).cpu().numpy()
        np.savez_compressed(OUT/f"codes-{n}.npz",panel=decode(p),view=decode(v),
                            actual=decode(c),jam=j.cpu().numpy(),pair=pair.cpu().numpy())
    for seed in (1,2,3):
        for diff in (True,False):
            name = f"{'difference' if diff else 'concat'}-{seed}"
            path = OUT/f"transfer-{name}.npz"
            if path.exists():
                continue
            old, policy = load("bays-"+name,diff,False,device)
            new, select, losses = train(seed,diff,device,True)
            torch.save((new.state_dict(),select.state_dict()),OUT/f"top-{name}.pt")
            out = dict(loss=losses)
            for n in (4,8,16,32):
                main = evaluate(new,select,bank,n,device)
                out.update({f"{n}_{k}":v for k,v in main.items()})
                if n==32:
                    extra = evaluate(old,policy,bank,n,device)
                    out.update({f"old_{n}_{k}":v for k,v in extra.items()})
                for tag,recover,choose in (("new_query",old,select), ("old_query",new,policy)):
                    crossed = evaluate(recover,choose,bank,n,device)
                    out[f"{n}_{tag}"] = crossed["learned"]
                print(name,n,(main["learned"]==main["jam"]).mean(),
                      (main["query"]>=0).mean(),flush=True)
            np.savez_compressed(path,**out)


if __name__ == "__main__":
    run()
