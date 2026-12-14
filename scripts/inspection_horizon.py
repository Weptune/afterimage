"""Approximate finite-horizon backup for investigation of five device modes."""
from itertools import combinations
import numpy as np
from scripts.stuck_reference import P,TRANSITION,Observer,make,execute,R,L
from scripts.trust_policy import OUT,SPECS


def points():
    cuts = np.array(list(combinations(range(10),4)))
    grid = (np.diff(np.pad(cuts,((0,0),(1,1)),constant_values=(-1,10)),axis=1)-1)/6
    rng = np.random.default_rng(8520)
    return np.vstack([grid,np.full((1,5),.2),np.eye(5)*.95+.01,
                      rng.dirichlet(np.full(5,.45),128)])


def backup(obs,belief,previous):
    """Each row defines a realizable contingent policy's value by hidden mode."""
    next_step = previous @ TRANSITION.T
    def future(mass):
        winner = (mass @ next_step.T).argmax(1)
        return next_step[winner]
    def option(likelihood,paid):
        mass = belief*likelihood
        plain = future(mass)
        r = obs.rate
        seen = r*future(mass*r)+(1-r)*future(mass*(1-r))
        plans = obs.pay[paid][None]+np.where(obs.active[paid][None,:,None],
                                              seen[:,None,:],plain[:,None,:])
        best = (plans*mass[:,None,:]).sum(2).argmax(1)
        return likelihood*plans[np.arange(len(best)),best]
    check = option(P,1)+option(1-P,1)-obs.fee
    skip = option(np.ones(5),0)
    use = ((check-skip)*belief).sum(1)>1e-10
    return np.where(use[:,None],check,skip)


def extend(k,cents,horizon=24):
    obs = Observer(k,cents,True)
    b = points()
    v = np.zeros((1,5))
    for step in range(horizon-1):
        v = np.unique(backup(obs,b,v),axis=0)
    obs.next_value = TRANSITION @ v.T
    return obs


def simulate(k,c):
    observer = extend(k,c)
    truth,labels,coin = make(k)
    mode,row = [v.ravel() for v in np.indices((8,R))]
    n = len(mode)
    belief = np.full((n,5),.2)
    history,choices,decisions = [],[],[]
    for t in range(L):
        def take(ix,q,step):
            device = labels[mode[ix],t]
            u = coin[row[ix],t,step]
            honest = np.where(device==0,u<9,np.where(device==2,u>=9,u<5))
            return np.where(device>=3,device-3,(q==truth[row[ix],t])==honest).astype(np.uint8)
        inspect,policy = observer.choose(belief)
        ix = np.flatnonzero(inspect)
        answer = take(ix,-1,0)
        b = np.zeros(n,dtype=int)
        b[ix] = answer+1
        plan = policy[np.arange(n),b]
        receipts,decision = execute(k,c,plan,inspect,take)
        receipts[ix,0] = 33+answer
        history.append(receipts.reshape(8,R,4))
        choices.append(plan.reshape(8,R).astype(np.uint8))
        decisions.append(decision.reshape(8,R))
        belief = observer.update(belief,receipts)
    return dict(receipts=np.stack(history,2),actions=np.stack(choices,2),
                guesses=np.stack(decisions,2),vectors=observer.next_value)


def run():
    for k,c in SPECS:
        block = simulate(k,c)
        np.savez_compressed(OUT/f"long-k{k}-c{c}.npz",**block)
        truth = make(k)[0]
        net = (block["guesses"]==truth)-c/100*(block["receipts"]!=0).sum(-1)
        print(k,c,len(block["vectors"].T),net.mean((1,2)).round(3),flush=True)


if __name__=="__main__":
    run()
