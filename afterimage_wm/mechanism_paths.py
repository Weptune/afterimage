"""Localize push dependence and the effect of checkpoint changes without fitting."""
import json
import time
from functools import partial

import numpy as np
import torch

from .mechanism import (OUT, DEVICE, conditions, predict, evaluate, counts, verify, rollout,
                        digest, write_json)


def paired(net,ctx,intervention):
    """Within each position, interleave push 1 and 2 for each fixed candidate.

    The native swap exchanges adjacent rows. Both reference roots here are
    identical. Preserve the original inference shapes and check the no-op.
    """
    n=ctx.commands.shape[1]
    results=[]
    for a in (0,2):
        obs=ctx.z_observed[a:a+2].to(DEVICE)
        history=ctx.observed_commands[a:a+2].to(DEVICE)
        ref=ctx.reference_commands[a:a+2].to(DEVICE)
        actions=ctx.commands[a:a+2].to(DEVICE)
        assert all(torch.equal(x[0],x[1]) for x in (obs,history,ref,actions[:,:,-8:]))
        m=net.observe_prefix(obs,history)
        assert torch.equal(m[0],m[1])
        seq=actions.transpose(0,1).flatten(0,1)
        result=net.rollout_counterfactual(obs[:,-1].repeat_interleave(n,0),
                m.repeat_interleave(n,0),seq,history[:,-1].repeat_interleave(n,0),
                ref_actions=ref,n_groups=2,cut_step=seq.size(1)-7,intervention=intervention)
        results.append(result["outcomes"]["exit_logit"].reshape(n,2).T)
    return torch.stack(results,dim=1).cpu().numpy()


def switch(net,ctx,start,end,when):
    """Use start weights until the specified transition, end weights thereafter."""
    step=ctx.commands.size(2)+when if when<0 else when
    ids=list(range(ctx.commands.size(1)))
    assert 0<step<ctx.commands.size(2)
    # Two reference-sized calls per transition after one observation. Swap
    # before the reference step, retaining all states from the previous step.
    def before(module,args):
        nonlocal t
        if args[0].size(0)!=2:
            return
        if t==2*step:
            net.load_state_dict(end)
        t+=1
    values=[]
    for p in (0,1):
        net.load_state_dict(start)
        # in_proj sees the observation once and two dense-size inputs per
        # step (reference transition, then router reference). Count exactly.
        t=-1
        hook=net.in_proj.register_forward_pre_hook(before)
        try:
            values.append(rollout(net,ctx,ids,push=p))
        finally:
            hook.remove()
        assert t==2*ctx.commands.size(2)
    return torch.stack(values).cpu().numpy()


def routed(net,ctx,source,recipient,phase):
    """Force the donor's patch selections, leaving every feature with the recipient."""
    cut=ctx.commands.size(2)-7
    scores=[]
    net.load_state_dict(source)
    hook=net.router.register_forward_hook(lambda m,a,o:scores.append(o.clone()))
    try:
        predict(net,ctx)
    finally:
        hook.remove()
    net.load_state_dict(recipient)
    index=0
    def force(module,args,out):
        nonlocal index
        i=index
        index+=1
        pre=i%ctx.commands.size(2)<cut
        if phase=="all" or (phase=="prefix" and pre) or (phase=="shot" and not pre):
            return scores[i]
    hook=net.router.register_forward_hook(force)
    try:
        result=predict(net,ctx)
    finally:
        hook.remove()
    assert index==len(scores)==2*ctx.commands.size(2)
    return result


@torch.inference_mode()
def run():
    net,states,contexts,expected,hashes,prior,extra=conditions()
    ctx=contexts["imagined"]
    saved=json.loads((OUT/"weights.json").read_text())
    assert saved["hashes"]==hashes
    base=saved["baseline"]
    data=dict(code=digest(__file__),hashes=hashes,paths={},phases={},routes={})
    start=time.monotonic()
    win=states["win"]
    def record(section,key,fn):
        m=evaluate(net,ctx,prior,extra,fn)
        data[section][key]=m
        print(section,key,counts(m),round(time.monotonic()-start),flush=True)
        write_json(OUT/"paths.json",data)
        return m
    net.load_state_dict(win)
    for kind in ("none","swap_mem","swap_delta"):
        m=record("paths",kind,partial(paired,intervention=kind))
        if kind=="none":
            verify(m,base["win"])
    for kind in ("erase_mem","clear_delta"):
        record("paths",kind,partial(predict,intervention=kind))
    for b in net.blocks:
        b.mem_scale.zero_()
    record("paths","no_read_anywhere",predict)
    verify(record("phases","self",partial(switch,start=win,end=win,when=-7)),base["win"])
    verify(record("routes","self",partial(routed,source=win,recipient=win,phase="all")),base["win"])
    for other in ("prior","repeat","choice1","choice2"):
        failed=states[other]
        for label,a,b in (("win_first",win,failed),("win_last",failed,win)):
            record("phases",other+"_"+label,partial(switch,start=a,end=b,when=-7))
        for label,a,b in (("repair",win,failed),("damage",failed,win)):
            record("routes",other+"_"+label,partial(routed,source=a,recipient=b,phase="all"))


if __name__=="__main__":
    run()
