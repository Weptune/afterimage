"""Separate spatial heads from preprocessing and output bias in the 95→100 change."""
import torch

from .mechanism import OUT,conditions,evaluate,counts,digest,write_json,hybrid
from .mechanism_detail import subgroups


def is_head(k):
    return "attention" in subgroups(k) and k.split(".",2)[2] in ("qkv.weight","qkv.bias","proj.weight")


@torch.inference_mode()
def run():
    net,states,contexts,expected,hashes,prior,extra=conditions()
    report=dict(hashes=hashes,code=digest(__file__),components={})
    win,bad=states["win"],states["prior"]
    sets=dict(heads=is_head,
              norms_bias=lambda k:"attention" in subgroups(k) and not is_head(k),
              qkv=lambda k:is_head(k) and ".qkv." in k,
              projection=lambda k:is_head(k) and k.endswith(".proj.weight"))
    for i in range(4):
        sets[f"layer{i}"]=lambda k,i=i:is_head(k) and k.startswith(f"blocks.{i}.")
    for label,select in sets.items():
        part=report["components"][label]=dict(keys=list(filter(select,win)))
        assert part["keys"]
        for direction,a,b in (("repair",bad,win),("damage",win,bad)):
            net.load_state_dict(hybrid(a,b,select))
            part[direction]=evaluate(net,contexts["imagined"],prior,extra)
        print(label,counts(part["repair"]),counts(part["damage"]),flush=True)
        write_json(OUT/"attention.json",report)


if __name__=="__main__":
    run()
