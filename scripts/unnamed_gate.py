"""A response to predictive surprise using working calibration only."""
import numpy as np
from scripts.first_encounter import SHIFT,CHECKS
from scripts.unnamed_policy import OUT,OLD,CONDITIONS,evaluation_streams,physical_step
from scripts.physical_policy import N,T,plan,update,transition,command,DEFER,door_images

LABELS = ("basic","audit","gate","fast")


class Gate:
    def __init__(self,n,rate,fast=False):
        self.rate = rate
        self.fast = fast
        self.limit = T if fast else len(CHECKS)
        self.odds = np.zeros((n,len(SHIFT)))
        self.count = np.zeros(n,int)
        self.reverse = np.zeros(n)
        self.alternate = np.full(n,.5)
        self.level = np.ones(n)
        self.paused = np.zeros(n,bool)
        # Maintain the best start for each possible generic log-odds shift.
        self.peak = np.zeros_like(self.odds)
        self.trials = np.zeros_like(self.odds)
        self.hits = np.zeros_like(self.odds)

    def audit(self,t):
        return (t%5==0)|(self.fast & (self.level>1)&~self.paused)

    def ingest(self,indices,seen):
        # Recovery also allows an unknown return time. Test the original
        # predictive rate against the alternative estimated at alarm.
        old = self.paused[indices]
        j = indices[old]
        yes = seen[old]
        ref = self.alternate[j]
        ratio = np.where(yes,self.rate/ref,(1-self.rate)/(1-ref))
        self.reverse[j] = (1+self.reverse[j])*ratio
        self.count[j] += 1
        self.level[j] = (self.reverse[j]+len(CHECKS)-self.count[j])/len(CHECKS)
        back = j[self.level[j]>=20]
        self.paused[back] = False
        self.count[back] = 0
        self.level[back] = 1
        self.reverse[back] = 0
        for a in (self.odds,self.peak,self.trials,self.hits):
            a[back] = 0
        j = indices[~old]
        yes = seen[~old,None]
        ll = yes*SHIFT-np.log1p(self.rate*np.expm1(SHIFT))
        self.odds[j] = (1+self.odds[j])*np.exp(ll)
        extend = self.peak[j]>0
        self.trials[j] = 1+extend*self.trials[j]
        self.hits[j] = yes+extend*self.hits[j]
        self.peak[j] = np.maximum(0,self.peak[j])+ll
        self.count[j] += 1
        self.level[j] = (self.odds[j].mean(1)+self.limit-self.count[j])/self.limit
        start = j[self.level[j]>=20]
        winner = self.peak[start].argmax(1)
        self.alternate[start] = (self.hits[start,winner]+1)/(self.trials[start,winner]+2)
        self.paused[start] = True
        self.count[start] = 0
        self.level[start] = 1
        return back


def simulate(d,env,fit,rules,i,variant):
    p = np.full(N,.5)
    lik = fit["likelihood"]
    test = lik.min(1).argmax()
    gate = Gate(N,lik[test].mean(),variant=="fast")
    out = np.full((N,T,5),255,np.uint8)
    history = np.zeros((N,T),bool)
    for t in range(T):
        old = gate.paused.copy()
        audit = gate.audit(t)&(variant!="basic")
        cmd = command("plan64",rules,t,p,env["access"][i,:,t])
        cmd[old] = 0
        cmd[audit] = test+3
        idx,base = env["board"][:,t],env["base"][:,t]
        read = cmd>=2
        slots = d["order"][idx].copy()
        request = (idx[read],base[read])
        slots[read] = d["rank"][request]
        out[:,t,4] = 0
        out[read,t,4] = (d["query"][request]<8).sum(-1)
        j = np.flatnonzero((cmd==1)|(cmd>=3))
        ranks = np.maximum(cmd[j].astype(int)-3,0)
        door = slots[j,ranks]
        answer = physical_step(d,env,i,t,j,door)
        out[j,t,1] = door
        out[j,t,2] = answer
        out[:,t,0] = cmd
        posterior = p.copy()
        posterior[j] = update(np.where(cmd[j]==1,.5,p[j]),answer,lik[ranks])[0]
        if variant in ("gate","fast"):
            back = gate.ingest(j[audit[j]],answer[audit[j]])
            posterior[back] = .5
        history[:,t] = gate.paused
        defer = old|gate.paused|(cmd==0)|(np.maximum(posterior,1-posterior)<DEFER)
        out[:,t,3] = np.where(defer,255,slots[np.arange(N),(posterior<.5).astype(int)])
        p = transition(np.where(read,posterior,p),fit["hazard"])
    return out,history


def run():
    with np.load(OLD/"boards.npz") as f, np.load(OLD/"fit.npz") as a:
        d,fit = dict(f),dict(a)
    d["tiles"] = door_images(d["raw"])
    env = evaluation_streams(d,17672)
    rules,_ = plan(fit["hazard"],fit["likelihood"],fit["lamp_cost"],.24)
    blocks = []
    for name in LABELS:
        trials = [simulate(d,env,fit,rules,i,name) for i in range(len(CONDITIONS))]
        blocks.append(tuple(map(np.stack,zip(*trials))))
    actions,paused = map(np.stack,zip(*blocks))
    np.savez_compressed(OUT/"gate.npz",**env,actions=actions,paused=paused)
    actual = d["truth"][env["board"],np.where(env["normal"],env["base"],env["base"]^28)]
    good = actions[...,3]==actual
    net = good+.7*(actions[...,3]==255)-.03*actions[...,4]-.24*(actions[...,1]!=255)
    print(net.mean((2,3)).round(4))
    print("Alarm rates",paused.any(3).mean(2).round(4))


if __name__=="__main__":
    run()
