"""Separate changed indicator position from changed bezel on the very same physical kit."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from verifiable_exec import pri_env as env
from verifiable_exec.pri_models import observer_check_reports
from verifiable_exec.pri_baselines_extra import digest, save_json
from verifiable_exec.pri_online import OUT, networks

WEIGHTS=OUT/"indicator_models"
VARIANTS=("original","move_flag","change_bezel","both")
SEEDS=(7351,7352,7353)


def crop(frames):
    # Fixed registered location across all chassis and all ablations; no per-kit pose metadata.
    return torch.from_numpy(np.stack(frames)[:,30:70,2:42].copy()).permute(0,3,1,2).float()/255


def model():
    return nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.ReLU(),nn.Conv2d(12,24,3,2,1),nn.ReLU(),
                         nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(384,48),nn.ReLU(),nn.Linear(48,2))


def train(si,aug):
    seed=SEEDS[si]
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    kits=[env.generate_pri_kit(i,"train",env.COVER_REVEALS) for i in range(83100,83260)]
    frames,labels=[],[]
    for k in kits:
        for rep in range(16):
            y=rep%2
            st=env.PRIState(bay_status=[env.SEATED+y,env.SEATED,env.SEATED],cover_closed=True)
            frames.append(env.corrupt_pri_rgb(env.render_pri_rgb(k,st),rng,True))
            labels.append(y)
    x,y=crop(frames),torch.tensor(labels)
    m=model()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    for epoch in range(16):
        for ix in np.array_split(rng.permutation(len(x)),20):
            batch=x[ix]
            if aug:
                # Cycle all rotations without consuming data-order RNG or increasing optimizer steps.
                batch=torch.rot90(batch,epoch%4,(2,3))
            loss=nn.functional.cross_entropy(m(batch),y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    WEIGHTS.mkdir(exist_ok=True)
    torch.save(m.state_dict(),WEIGHTS/f"observer_{seed}_{int(aug)}.pt")


@torch.no_grad()
def evaluate(split):
    path=OUT/f"pri_indicator_{split}.json"
    if path.exists():
        raise FileExistsError(path)
    hashes={p.name:digest(p) for p in WEIGHTS.iterdir()}
    hashes["source"]=digest(Path(__file__))
    if split=="test":
        assert json.loads((OUT/"pri_indicator_val.json").read_text())["lock"]==hashes
    start,n=(86000,48) if split=="val" else (87000,72)
    rows=[]
    for si,seed in enumerate(SEEDS):
        frozen,chk,_=networks(si)
        alternatives=[]
        for aug in (0,1):
            m=model()
            m.load_state_dict(torch.load(WEIGHTS/f"observer_{seed}_{aug}.pt",weights_only=True))
            alternatives.append(m.eval())
        for i in range(start,start+n):
            k=env.generate_pri_kit(i,"train",env.COVER_REVEALS)
            for v in VARIANTS:
                move=v in ("move_flag","both")
                kit=replace(k,indicator_pos=("bottom" if k.indicator_pos=="top" else "left") if move else k.indicator_pos,
                            unfamiliar_indicator=v in ("change_bezel","both"))
                rng=np.random.default_rng(i+1000)
                im0=env.corrupt_pri_rgb(env.render_pri_rgb(kit,env.PRIState()),rng,True)
                prediction=chk.predict_channels(im0,torch.device("cpu"))[1][0]
                frames=[]
                for rep in range(8):
                    state=env.PRIState(bay_status=[env.SEATED+rep%2,env.SEATED,env.SEATED],cover_closed=True)
                    frames.append(env.corrupt_pri_rgb(env.render_pri_rgb(kit,state),rng,True))
                actual=observer_check_reports(frozen,np.stack(frames),torch.device("cpu"),.78)[0][:,0]
                def report(m):
                    p=m(crop(frames)).softmax(-1).numpy()
                    return np.where(p.max(-1)>=.78,p.argmax(-1),2).tolist()
                rows.append([si,i,v,prediction.tolist(),actual.tolist(),*[report(m) for m in alternatives]])
    save_json(path,dict(split=split,lock=hashes,columns=["seed_idx","kit","hardware","forecast","frozen","unaug","rotaug"],rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","val","test"])
    stage=p.parse_args().stage
    torch.set_num_threads(1)
    if stage=="train":
        for si,seed in enumerate(SEEDS):
            for aug in (False,True):
                train(si,aug)
    else:
        evaluate(stage)

