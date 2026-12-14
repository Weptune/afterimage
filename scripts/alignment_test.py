"""Paired robustness check. No use of true camera angle in the agent."""
import json
import numpy as np
import torch
from scripts.visual_worlds import mixed_angles, trials, make
from scripts.visual_inspection import templates, planner, visual_filter, evaluate, load_view, VIEWS, save
from scripts.register_inspection import shift, residuals, reader
from scripts.board_mixture import Board


def offsets(pre):
    ref=templates()
    e=residuals(pre[:,-1],ref["offer"][0])
    other=sum(residuals(pre[:,j],ref[k][0]).square() for j,k in [(2,"move"),(3,"move"),(4,"fault")])
    return {"raw":torch.zeros(len(pre),dtype=torch.int64),"single":e.argmin(1)-6,
            "multi":(other+e.square()).argmin(1)-6}


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    make("mixed",14000)
    cases=[c for _,p in trials(14000) for c in p]
    raw=load_view("mixed")
    dx=offsets(raw[0])
    assert all(torch.equal(d[::2],d[1::2]) for d in dx.values())
    np.savez_compressed(VIEWS/"alignment_offsets.npz",angles=mixed_angles(),**{k:v.numpy() for k,v in dx.items()})
    signs=visual_filter()
    nets=reader()
    out={}
    for mode,delta in dx.items():
        images=[shift(z,delta) for z in raw]
        for seed in range(1,6):
            board=Board()
            board.load_state_dict(torch.load(VIEWS/f"mixture-{seed}.pt",weights_only=True,map_location="cpu"))
            tag=f"{mode}-s{seed}-mixed"
            rows=list(evaluate(images,cases,nets,planner(seed),signs,mode,board.eval()))
            out[tag]=save(rows,tag)
    (VIEWS/"mixed.json").write_text(json.dumps(out,indent=1)+"\n")


if __name__=="__main__":
    run()
