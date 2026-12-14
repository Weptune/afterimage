"""Generalization of the frozen controller across nine channel rates."""
import numpy as np
from scripts.trust_evaluate import R,L,execute
from scripts.trust_policy import OUT,SPECS,CAP,successor


def run():
    with np.load(OUT/"policy.npz") as f:
        ask,choice = f["ask"],f["choice"]
    for i,(k,c) in enumerate(SPECS):
        rng = np.random.default_rng(8550+k)
        truth = rng.integers(k,size=(R,L),dtype=np.uint8)
        coin = rng.integers(10,size=(R,L,4),dtype=np.uint8)
        rows = np.tile(np.arange(R),9)
        level = np.repeat(np.arange(1,10),R)
        n = len(rows)
        state,age = np.ones(n,int),np.full(n,CAP,int)
        samples,out = [],[]
        for t in range(L):
            def take(ix,q,s):
                u = coin[rows[ix],t,s]
                ok = np.where(level[ix]<5,u>=10-level[ix],u<level[ix])
                return ((q==truth[rows[ix],t])==ok).astype(np.uint8)
            paid = ask[i,state-1,age-1]
            ix = np.flatnonzero(paid)
            answer = take(ix,-1,0)
            age[ix] = 0
            state[ix] = successor(state[ix],answer)
            plan = choice[i,state-1,age]
            rec,guess = execute(k,c,plan,paid,take)
            rec[ix,0] = 33+answer
            age = np.minimum(age+1,CAP)
            samples.append(rec.reshape(9,R,4))
            out.append(guess.reshape(9,R))
        np.savez_compressed(OUT/f"rates-k{k}-c{c}.npz",truth=truth,coin=coin,
                            receipts=np.stack(samples,2),guesses=np.stack(out,2))


if __name__=="__main__":
    run()
