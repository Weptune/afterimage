"""Complete 2^4 component crossover and finer two-way interventions at steps 95/100."""
import itertools
import json
import time

import torch

from .mechanism import OUT, conditions, counts, evaluate, group, hybrid, digest, write_json

FACTORS=("input","dynamics","output","rest")


def factor(k):
    g=group(k)
    return g if g in FACTORS else "rest"


def subgroups(k):
    g=group(k)
    if g=="input":
        return ["position" if k=="pos_emb" else ("input_linear" if k.startswith("in_proj.1.") else "input_norm")]
    if g=="output":
        return ["output_linear" if k.startswith("out_proj.1.") else "output_norms"]
    if g=="dynamics":
        return ["block"+k.split(".")[1],"attention" if k.split(".")[2] in ("norm1","proj","qkv") else "ff"]
    return []


@torch.inference_mode()
def run():
    start=time.monotonic()
    net,states,contexts,expected,hashes,prior,extra=conditions()
    saved=json.loads((OUT/"weights.json").read_text())
    assert saved["hashes"]==hashes
    ctx=contexts["imagined"]
    data=dict(code=digest(__file__),hashes=hashes,factorial={},detail={})
    win=states["win"]
    bad=states["prior"]
    def test(weights):
        net.load_state_dict(weights)
        return evaluate(net,ctx,prior,extra)
    def log(name,m):
        print(name,counts(m),round(time.monotonic()-start),flush=True)
        write_json(OUT/"detail.json",data)
    for n in range(5):
        for chosen in itertools.combinations(FACTORS,n):
            key="+".join(chosen) or "none"
            if n==0 or n==4:
                m=saved["baseline"]["win" if n else "prior"]
            elif n==1 and "rest" not in chosen:
                m=saved["swaps"]["prior"][chosen[0]]["repair"]
            elif n==3 and "rest" in chosen:
                missing,=set(FACTORS)-set(chosen)
                m=saved["swaps"]["prior"][missing]["damage"]
            else:
                m=test(hybrid(bad,win,lambda k:factor(k) in chosen))
            data["factorial"][key]=m
            log(key,m)
    for label in sorted({g for k in win for g in subgroups(k)}):
        selected=[k for k in win if label in subgroups(k)]
        assert len(selected)>0
        part=data["detail"][label]=dict(keys=selected)
        for direction,a,b in (("repair",bad,win),("damage",win,bad)):
            m=part[direction]=test(hybrid(a,b,lambda k:k in selected))
            log(label+" "+direction,m)


if __name__=="__main__":
    run()
