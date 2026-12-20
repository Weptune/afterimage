"""Commit all hidden-physics predictions from public inputs and three clips only."""
import json
from pathlib import Path

import numpy as np
import torch

from .build_cascade import digest
from .score_hidden import controls, forecasts
from .train_hidden import DATA, METHODS, OUT, SEEDS, data_for, load, predict_xy, sources

ROOT = OUT/"draw"
PRED = OUT/"predictions"


def verify():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    lock = OUT/"locked.json"
    if manifest["checkpoint_lock"]!=digest(lock):
        raise ValueError("Test was not drawn against these checkpoints")
    info = json.loads(lock.read_text())
    if info["protocol"]["source"]!=sources() or info["protocol"]["data"]!=digest(DATA/"manifest.json"):
        raise ValueError("Training source or data changed")
    for method in METHODS:
        for seed in SEEDS:
            name = f"{method}_{seed}"
            if digest(OUT/(name+".pt"))!=info["results"][name]["sha256"]:
                raise ValueError("Weights changed")


@torch.inference_mode()
def run(device="cuda"):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    verify()
    nets = {m:[load(m,s,device) for s in SEEDS] for m in METHODS}
    def state():
        return [v for group in nets.values() for net in group for v in net.state_dict().values()]
    initial = [v.clone() for v in state()]
    info = dict(code=digest(Path(__file__)),lock=digest(OUT/"locked.json"),device=device,
                seeds=SEEDS,networks=len(METHODS)*len(SEEDS),tensors=len(initial))
    count = 0

    def predict(d,clips):
        nonlocal count
        data = data_for(d,clips,device)
        start = d["bodies"][:,0,:2]
        output = controls(d,clips)
        for method,group in nets.items():
            output[method] = np.stack([predict_xy(net,data,start,blank=method.endswith("_blind"))
                                       for net in group])
        if not all(np.isfinite(p).all() for p in output.values()):
            raise ValueError("Nonfinite forecast")
        count += len(start)
        print(count,"scenes forecast",flush=True)
        return output

    forecasts(ROOT,PRED,predict,split="test")
    if not all(torch.equal(v,w) for v,w in zip(initial,state(),strict=True)):
        raise RuntimeError("Network changed at test time")
    verify()
    info.update(forecasts=digest(PRED/"forecasts.json"),rows=count)
    (PRED/"frozen.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Verified",len(initial),"unchanged tensors",flush=True)


if __name__=="__main__":
    run()
