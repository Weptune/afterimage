"""Swap spatial attention heads, including the corresponding output columns."""
import time

import torch

from .mechanism import OUT, conditions, counts, evaluate, digest, write_json


def transplant(base,donor,layer,head,heads):
    if not 0<=head<heads:
        raise ValueError("Invalid head")
    changed=base.copy()
    prefix=f"blocks.{layer}."
    for key in ("qkv.weight","qkv.bias","proj.weight"):
        k=prefix+key
        x=changed[k]=base[k].clone()
        y=donor[k]
        if key=="proj.weight":
            x.chunk(heads,dim=1)[head].copy_(y.chunk(heads,dim=1)[head])
        else:
            shape=(3,heads,x.shape[0]//(3*heads),*x.shape[1:])
            x.view(shape)[:,head].copy_(y.view(shape)[:,head])
    return changed


@torch.inference_mode()
def run():
    start=time.monotonic()
    net,states,contexts,expected,hashes,prior,extra=conditions()
    report=dict(hashes=hashes,code=digest(__file__),heads={})
    win,bad=states["win"],states["prior"]
    for i,block in enumerate(net.blocks):
        for j in range(block.n_heads):
            key=f"{i}.{j}"
            pair=report["heads"][key]={}
            for name,a,b in (("repair",bad,win),("damage",win,bad)):
                net.load_state_dict(transplant(a,b,i,j,block.n_heads))
                pair[name]=evaluate(net,contexts["imagined"],prior,extra)
            print(key,counts(pair["repair"]),counts(pair["damage"]),round(time.monotonic()-start),flush=True)
            write_json(OUT/"heads.json",report)


if __name__=="__main__":
    run()
