"""Classify a board by marginalizing the frozen inspection model's outcome likelihoods."""
import json
import torch
import numpy as np
from torch import nn
from scripts.active_matched import features
from scripts.visual_inspection import VIEWS, planner, network, visual_filter, evaluate, load_view, save
from scripts.register_inspection import reader, shift, EXTRA
from scripts.visual_worlds import trials, YAWS, fa
from scripts.route_outcomes import route_images


class Board(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=network(24)
        self.register_buffer("boards",torch.eye(4)[torch.tensor(fa.ROUTES)])

    def forward(self, inputs):
        # Scores are converted to a hard route only at evaluation.
        return self.boards[self.net(inputs).argmax(1)]*100


@torch.no_grad()
def likelihoods(agent, boards, x):
    """All 24 alternatives share the exchange, flash and offer. Never read the true route."""
    parts=[]
    for move,fault,offer in zip(*(z.split(64) for z in x[1:4])):
        z=boards.repeat(len(move),1,1)
        q=agent((z,*(t.repeat_interleave(24,0) for t in (move,fault,offer)),None,None))
        parts.append(q.log_softmax(-1).view(-1,24,2,4,4))
    return torch.cat(parts)


def train(seed,bank,data):
    x,fs,slots=data
    display=torch.tensor([fa.ROUTES.index(tuple(r)) for r in x[0].view(-1,4,4).argmax(2).tolist()])
    agent=planner(seed)
    torch.manual_seed(310+seed)
    net=Board()
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    table=likelihoods(agent,net.boards,x).permute(0,2,3,4,1)
    rng=np.random.default_rng([125,91])
    log=[]
    for step in range(2000):
        pos=np.arange(128)
        ids=rng.integers(len(fs),size=128)
        view=rng.integers(len(bank),size=128)
        wheel=np.asarray(fa.WHEELS)[rng.integers(8,size=128)]
        photo=wheel[pos[:,None],slots[ids]]
        jam=wheel[pos,fs[ids]]
        observed=bank[view,display[ids]]
        weights=net.net(observed).log_softmax(1)
        cond=table[ids[:,None],np.arange(2),photo,jam[:,None]]
        loss=-torch.logsumexp(weights[:,None,:]+cond,dim=2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%200==0:
            log.append(float(loss))
    torch.save(net.state_dict(),VIEWS/f"mixture-{seed}.pt")
    (VIEWS/f"mixture-fit-{seed}.json").write_text(json.dumps(dict(steps=2000,seed=seed,snapshot_loss=log)))
    print(seed,log[-1],flush=True)
    return net.eval()


def run():
    torch.set_num_threads(1)
    data=features([0,1])
    bank=route_images()
    nets=reader()
    signs=visual_filter()
    records={}
    fitted={s:(train(s,bank,data),planner(s)) for s in range(1,6)}
    with torch.inference_mode():
        for yaw in (*YAWS,*EXTRA):
            cases=[c for _,pair in trials(12000 if yaw in EXTRA else 10000) for c in pair]
            dx=torch.from_numpy(np.load(VIEWS/f"shifts-{yaw}.npy"))
            aligned=[shift(z,dx) for z in load_view(yaw)]
            for seed,(net,agent) in fitted.items():
                tag=f"mixture-s{seed}-yaw{yaw}"
                rows=list(evaluate(aligned,cases,nets,agent,signs,"mixture",net))
                records[tag]=save(rows,tag)
                records[tag]["pairing_ok"]=sum(fa.pairing(tuple(map(int,r["route"])))==fa.pairing(c.route0)
                                               for c,r in zip(cases,rows))
            (VIEWS/"mixture.json").write_text(json.dumps(records,indent=1)+"\n")


if __name__=="__main__":
    run()
