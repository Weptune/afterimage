"""Check when the visual interventions matter and control for input mode."""
from functools import partial
import time

import torch

from .mechanism import (OUT, conditions, counts, evaluate, predict, hybrid, digest, write_json)
from .mechanism_detail import subgroups
from .mechanism_paths import switch


@torch.inference_mode()
def run():
    net,states,contexts,expected,hashes,prior,extra=conditions()
    win,bad=states["win"],states["prior"]
    report=dict(hashes=hashes,code=digest(__file__),mode={},timing={},cross={})
    start=time.monotonic()
    ctx=contexts["imagined"]
    cut=ctx["grid"].commands.size(2)-7
    report["cut"]=cut
    def record(section,name,fn=predict,inputs=ctx):
        m=evaluate(net,inputs,prior,extra,fn)
        report[section][name]=m
        print(section,name,counts(m),round(time.monotonic()-start),flush=True)
        write_json(OUT/"timing.json",report)
    for case in states:
        other="imagined" if case.startswith("observed") else "observed"
        net.load_state_dict(states[case])
        record("mode",case+"_"+other,inputs=contexts[other])
    for label in ("input_linear","attention","output_linear"):
        select=lambda k:label in subgroups(k)
        for key,a,b in (("repair",bad,win),("damage",win,bad)):
            mixed=hybrid(a,b,select)
            for phase,first,last in (("prefix",mixed,a),("shot",a,mixed)):
                record("timing",f"{label}_{key}_{phase}",partial(switch,start=first,end=last,when=-7))
        for case in ("repeat","choice1","choice2"):
            net.load_state_dict(hybrid(states[case],win,select))
            record("cross",f"{case}_{label}")
    # Temporal localization for the full weight difference. Switch after the
    # first six commanded steps or during the seven-step follow-up shot.
    for t in (6,cut+1,cut+3,cut+5):
        if t==cut:
            continue
        for key,a,b in (("win_last",bad,win),("win_first",win,bad)):
            record("timing",f"step{t}_{key}",partial(switch,start=a,end=b,when=t))


if __name__=="__main__":
    run()
