"""Learn whether to spend one of four checks on a known non-target.
The simulator has hidden Markov modes. No mode index is an input to the policy.
"""
from pathlib import Path
import numpy as np
import torch
from scripts.inspection_tree import tree

OUT = Path("docs/evidence/fallible-reference")
SPECS = [(k,c) for c in (3,10) for k in (2,4,8,16)]
RATES = np.array([.9,.5,.1])
CAP = 12


def successor(state, answer):
    """Binary heap index 1 = empty. Limit to the three most recent bits."""
    z = 2*state+answer
    return np.where(z>=16,8+z%8,z)


def value(k,cents,assumed,true_p,budget):
    if assumed==50:
        return 1/k
    nodes = tree(k,assumed,cents,budget)[0]
    def visit(t,mass):
        j = nodes[t]
        if j<0:
            return mass[-1-j]
        yes = np.full(k,1-true_p)
        yes[j]=true_p
        return (visit(2*t,mass*(1-yes))+visit(2*t+1,mass*yes)
                -cents/100*mass.sum())
    return visit(1,np.full(k,1/k))


def rewards():
    # Columns are the three possible repair plans. An outside check, if
    # bought, consumes one unit of budget and is charged separately.
    return np.array([[[[value(k,c,p,r,b) for p in (90,50,10)]
                        for r in RATES] for b in (4,3)] for k,c in SPECS])


class TrainingModel:
    def __init__(self):
        self.pay = torch.tensor(rewards(),dtype=torch.float64)
        self.price = torch.tensor([c/100 for _,c in SPECS],dtype=torch.float64)[:,None,None,None]
        self.no = torch.tensor(RATES,dtype=torch.float64)[None,:,None,None]
        self.next = [torch.tensor(successor(np.arange(1,16),y)-1) for y in (0,1)]
        self.age = torch.arange(1,CAP+1).clamp(max=CAP-1)

    def returns(self, probe, act, steps=48):
        # probe[b,m,a] = chance to pay. act[b,m,a,plan] = repair distribution,
        # where a=0 means tested just now and a>=1 is age without a purchase.
        old = torch.einsum("brd,bmad->brma",self.pay[:,0],act[:,:,1:])
        new = torch.einsum("brd,bmd->brm",self.pay[:,1],act[:,:,0])
        zero,one = self.next
        fresh = (self.no*new[:,:,zero,None]+(1-self.no)*new[:,:,one,None]-self.price)
        q = probe[:,None,:,:]
        immediate = (1-q)*old+q*fresh
        v = torch.zeros_like(immediate)
        for _ in range(steps):
            # Before the next episode the true device can switch. The
            # controller observes only the memory index and age.
            v = v*(1-3/64)+v.sum(1,keepdim=True)/64
            checked = self.no*v[:,:,zero,:1]+(1-self.no)*v[:,:,one,:1]
            v = immediate+(1-q)*v[:,:,:,self.age]+q*checked
        return v[:,:,0,-1].mean(1)/steps


def run():
    torch.set_num_threads(1)
    torch.manual_seed(8311)
    env = TrainingModel()
    shape = (len(SPECS),15)
    q = torch.nn.Parameter(torch.zeros(*shape,CAP,dtype=torch.float64))
    z = torch.nn.Parameter(torch.randn(*shape,CAP+1,3,dtype=torch.float64)*.01)
    optimizer = torch.optim.Adam([q,z],lr=.13)
    curve = []
    for i in range(320):
        score = env.returns(q.sigmoid(),z.softmax(-1))
        optimizer.zero_grad()
        (-score.sum()).backward()
        optimizer.step()
        curve.append(score.detach().numpy())
    with torch.no_grad():
        ask = q>0
        choice = z.argmax(-1)
        deterministic = env.returns(ask.double(),torch.nn.functional.one_hot(choice,3).double())
        print("Return by size and price",deterministic.numpy(),flush=True)
        print("Initial test decisions",ask[:,0,-1].numpy(),flush=True)
        np.savez_compressed(OUT/"policy.npz",ask=ask.numpy(),choice=choice.numpy().astype(np.uint8),
                            train_return=deterministic.numpy(),curve=np.array(curve),pay=env.pay.numpy())


if __name__=="__main__":
    run()
