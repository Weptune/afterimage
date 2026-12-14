"""A supplied five-mode observer with no access to true targets or repair feedback."""
import numpy as np
from scripts.trust_evaluate import R,L,execute
from scripts.trust_policy import OUT,SPECS,successor,CAP,value
from scripts.inspection_tree import tree

MODES = ("normal","random","reverse","stuck_no","stuck_yes","invert","fail","restore")
NAMES = ("learned","outside_only","both")
P = np.array([.9,.5,.1,1.,0.])  # Probability of no on a known non-target
TRANSITION = np.eye(5)*(1-5/128) + 1/128


def payoffs(k,c):
    tab = np.zeros((2,3,5))
    paid = np.zeros((2,3),bool)
    for d in (0,1):
        for m,p in enumerate((90,50,10)):
            if m==1:
                tab[d,m] = 1/k
                continue
            nodes = tree(k,p,c,4-d)[0]
            paid[d,m] = nodes[1]>=0
            for i,r in enumerate(P[:3]):
                tab[d,m,i] = value(k,c,p,r,4-d)
            for b in (0,1):
                index = 1
                while nodes[index]>=0:
                    index = index*2+b
                # A constant reply cannot change expected accuracy.
                tab[d,m,3+b] = 1/k - c/100*(index.bit_length()-1)
    return tab,paid


class Observer:
    def __init__(self,k,c,combine):
        self.pay,self.active = payoffs(k,c)
        self.fee = c/100
        self.combine = combine
        self.rate = P.copy()
        self.rate[:3] += (1-2*P[:3])/k  # probability of no on the first candidate
        # Alpha vectors for next episode, including the option to condition
        # the repair plan on a paid outside test.
        with_test = [P*a+(1-P)*b-self.fee for a in self.pay[1] for b in self.pay[1]]
        options = np.concatenate([self.pay[0],with_test],axis=0)
        self.next_value = TRANSITION @ options.T

    def branch(self,belief,d):
        # Works on unnormalized masses. Future value weighted by probability
        # of each observation. No receipt is simulated for an action that stops.
        score = belief @ self.pay[d].T
        base = (belief @ self.next_value).max(1)
        if self.combine and self.active[d].any():
            no = belief*self.rate
            both = (no @ self.next_value).max(1)+((belief-no) @ self.next_value).max(1)
            score += np.where(self.active[d],both[:,None],base[:,None])
        else:
            score += base[:,None]
        return score

    def choose(self,belief):
        skip = self.branch(belief,0)
        no = self.branch(belief*P,1)
        yes = self.branch(belief*(1-P),1)
        inspect = no.max(1)+yes.max(1)-self.fee > skip.max(1)+1e-10
        return inspect,np.stack([skip.argmax(1),no.argmax(1),yes.argmax(1)],axis=1)

    def update(self,belief,receipts):
        m = belief.copy()
        control = receipts[:,0]>=33
        for code,prob in ((33,P),(34,1-P)):
            m[receipts[:,0]==code] *= prob
        if self.combine:
            first = receipts[np.arange(len(m)),control.astype(int)]
            m[(first>0)&(first%2==1)] *= self.rate
            m[(first>0)&(first%2==0)] *= 1-self.rate
        return (m/m.sum(1,keepdims=True)) @ TRANSITION


def make(k):
    rng = np.random.default_rng(8460+k)
    truth = rng.integers(k,size=(R,L),dtype=np.uint8)
    labels = np.broadcast_to(np.arange(8)[:,None],(8,L)).copy()
    labels[5:, :48] = np.array([0,0,3])[:,None]
    labels[5:,48:] = np.array([2,3,0])[:,None]
    coin = rng.integers(10,size=(R,L,4),dtype=np.uint8)
    return truth,labels,coin


def evaluate(i,ask,choice):
    k,c = SPECS[i]
    truth,labels,coin = make(k)
    shape = (3,8,R)
    controller,arm,row = [j.ravel() for j in np.indices(shape)]
    sub = [np.flatnonzero(controller==j) for j in range(3)]
    m = len(sub[0])
    memory,age = np.ones(m,int), np.full(m,CAP,int)
    observers = [Observer(k,c,b) for b in (False,True)]
    beliefs = [np.full((m,5),.2) for _ in observers]
    output = dict(truth=truth,labels=labels,coin=coin)
    recs,guesses,plans = [],[],[]
    for t in range(L):
        def read(ix,q,s):
            device = labels[arm[ix],t]
            u = coin[row[ix],t,s]
            honest = np.where(device==0,u<9,np.where(device==2,u>=9,u<5))
            return np.where(device>=3,device-3,(q==truth[row[ix],t])==honest).astype(np.uint8)
        pairs = [o.choose(b) for o,b in zip(observers,beliefs)]
        paid = np.concatenate([ask[memory-1,age-1],pairs[0][0],pairs[1][0]])
        answer = np.zeros(len(row),int)
        idx = np.flatnonzero(paid)
        answer[idx] = read(idx,-1,0)
        old = paid[:m]
        memory[old] = successor(memory[old],answer[:m][old])
        age[old] = 0
        mode = np.empty_like(row)
        mode[:m] = choice[memory-1,age]
        age = np.minimum(age+1,CAP)
        for ix,(check,a) in zip(sub[1:],pairs):
            mode[ix] = a[np.arange(m),check*(1+answer[ix])]
        rec,guess = execute(k,c,mode,paid,read)
        rec[idx,0] = 33+answer[idx]
        beliefs = [o.update(b,rec[ix]) for o,b,ix in zip(observers,beliefs,sub[1:])]
        recs.append(rec.reshape(*shape,4))
        guesses.append(guess.reshape(shape))
        plans.append(mode.astype(np.uint8).reshape(shape))
    output.update(receipts=np.stack(recs,3),guesses=np.stack(guesses,3),actions=np.stack(plans,3))
    return output


def run():
    with np.load(OUT/"policy.npz") as bank:
        for i,(k,c) in enumerate(SPECS):
            block = evaluate(i,bank["ask"][i],bank["choice"][i])
            np.savez_compressed(OUT/f"observer-k{k}-c{c}.npz",**block)
            correct = block["guesses"]==block["truth"]
            net = correct - c/100*(block["receipts"]!=0).sum(-1)
            print(k,c,net.mean((2,3)).round(3),flush=True)


if __name__=="__main__":
    run()
