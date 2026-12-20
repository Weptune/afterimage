"""Bidirectional, short weight interventions during the seven shot transitions."""
from functools import partial
import time

import torch

from .mechanism import OUT,conditions,counts,evaluate,rollout,write_json,digest,hybrid,group
from .mechanism_detail import subgroups


def window(net,ctx,host,donor,begin,end):
    # Relative to the first shot transition. Keep the complete state in place.
    cut=ctx.commands.shape[2]-7
    assert 0<=cut+begin<cut+end<=ctx.commands.shape[2]
    assert ctx.z_observed.size(1)==1
    def before(module,args):
        nonlocal t
        if args[0].size(0)==2:
            if t==2*(cut+begin):
                net.load_state_dict(donor)
            if t==2*(cut+end):
                net.load_state_dict(host)
            t+=1
    ids=list(range(ctx.commands.size(1)))
    values=[]
    for p in (0,1):
        net.load_state_dict(host)
        t=-1
        handle=net.in_proj.register_forward_pre_hook(before)
        try:
            values.append(rollout(net,ctx,ids,push=p))
        finally:
            handle.remove()
        assert t==2*ctx.commands.size(2)
    return torch.stack(values).cpu().numpy()


@torch.inference_mode()
def run():
    net,states,contexts,expected,hashes,prior,extra=conditions()
    report=dict(hashes=hashes,code=digest(__file__),windows={},cross={},components={})
    start=time.monotonic()
    win=states["win"]
    def check(section,name,bad,i,j,select=None):
        pair=report[section][name]={}
        for label,a,b in (("repair",bad,win),("damage",win,bad)):
            donor=hybrid(a,b,select) if select else b
            fn=partial(window,host=a,donor=donor,begin=i,end=j)
            pair[label]=evaluate(net,contexts["imagined"],prior,extra,fn)
        print(section,name,counts(pair["repair"]),counts(pair["damage"]),
              round(time.monotonic()-start),flush=True)
        write_json(OUT/"window.json",report)
    bad=states["prior"]
    for i,j in [(1,3),(-2,0),(3,5),(5,7),(0,3),(0,7)]+[(t,t+1) for t in range(7)]:
        check("windows",f"{i}_{j}",bad,i,j)
    for key in ("repeat","choice1","choice2"):
        check("cross",key,states[key],1,3)
    for key in ("input_linear","output_linear","attention","ff"):
        check("components",key,bad,1,3,lambda k:key in subgroups(k))
    check("components","visual",bad,1,3,lambda k:group(k) in ("input","output","dynamics"))


if __name__=="__main__":
    run()
