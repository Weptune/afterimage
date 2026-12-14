"""Can we learn to interpret the early board without ever labelling its route?"""
import json
import numpy as np
import torch
from torch.nn import functional as F
from scripts.active_matched import features, SWAPS
from scripts.visual_inspection import VIEWS, network, planner, compress
from afterimage import fourdoor as fd, fourdoor_active as fa
from afterimage.splits import allocate


def route_images():
    # Render independent training layouts. Keep all signs out of this early readout.
    layouts=[fd.Layout.from_seed(allocate("active/train",300+i,stream=3)) for i in range(30)]
    pose=(*fd.CAMERA,fd.FACING_BOARD%fd.math.tau)
    pictures=[fd.render(lay,fd.Scene("board",board="route",route=r),pose)
              for lay in layouts for r in fa.ROUTES]
    return compress(torch.from_numpy(np.stack(pictures))).reshape(len(layouts),24,-1)


def train(seed, bank, train_set):
    x,fs,slots=train_set
    display_ids=torch.tensor([fa.ROUTES.index(tuple(r)) for r in x[0].reshape(-1,4,4).argmax(2).tolist()])
    agent=planner(seed)
    torch.manual_seed(310+seed)
    reader=network(16)
    opt=torch.optim.Adam(reader.parameters(),lr=.002)
    rng=np.random.default_rng([125,91])
    log=[]
    for step in range(2000):
        pos=np.arange(128)
        ids=rng.integers(len(fs),size=len(pos))
        view=rng.integers(len(bank),size=len(pos))
        wheel=np.asarray(fa.WHEELS)[rng.integers(8,size=len(pos))]
        photo=wheel[pos[:,None],slots[ids]]
        jam=torch.tensor(wheel[pos,fs[ids]],dtype=torch.long)
        observed=bank[view,display_ids[ids]]
        z=reader(observed).reshape(-1,4,4).softmax(2)
        # True exchange tokens, fault and offered bays are given during fitting only.
        logits=agent((z,x[1][ids],x[2][ids],x[3][ids],None,None))
        chosen=logits[pos[:,None],np.arange(2),photo]
        loss=F.cross_entropy(chosen.reshape(-1,4),jam.repeat_interleave(2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%200==0:
            log.append(float(loss))
    torch.save(reader.state_dict(),VIEWS/f"outcome-{seed}.pt")
    (VIEWS/f"fit-{seed}.json").write_text(json.dumps(dict(steps=2000,seed=seed,snapshot_loss=log)))
    print(seed,round(log[-1],4),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    bank,train_set=route_images(),features([0,1])
    for seed in range(1,6):
        train(seed,bank,train_set)
