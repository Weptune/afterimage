"""Replay each learned schedule on its recipient and an independent partner."""
import numpy as np
from scripts.trust_policy import OUT, SPECS, CAP, successor
from scripts.trust_evaluate import execute, NAMES, MODES


def replay(k,cents,ask,choice,schedule,truth,honest):
    # Row order: learned choice own/exchanged, then majority own/exchanged.
    size,length = truth.shape
    assert size%2==0
    source = np.arange(size)
    row = np.tile(source,4)
    majority = np.arange(4*size)>=2*size
    schedules = np.concatenate([schedule,schedule[source^1]]*2)
    history = np.ones_like(row)
    age = np.full_like(row,CAP)
    records, decisions = [], []
    for t in range(length):
        paid = schedules[:,t]
        # Both original schedules must be recoverable from paid replies alone.
        np.testing.assert_array_equal(paid[:size],ask[history[:size]-1,age[:size]-1])
        idx = np.flatnonzero(paid)
        answer = (~honest[row[idx],t,0]).astype(np.uint8)
        history[idx] = successor(history[idx],answer)
        age[idx] = 0
        plans = choice[history-1,age].copy()
        # Remove the leading sentinel bit and count one versus zero votes.
        ones = sum((history>>i)&1 for i in range(4))-1
        length_bits = np.floor(np.log2(history)).astype(int)
        votes = np.sign(2*ones-length_bits)+1
        plans[majority] = votes[majority]
        def read(rows,q,step):
            j = row[rows]
            return ((q==truth[j,t])==honest[j,t,step]).astype(np.uint8)
        r,g = execute(k,cents,plans,paid,read)
        r[idx,0] += answer
        records.append(r.reshape(4,size,4))
        decisions.append(g.reshape(4,size))
        age = np.minimum(age+1,CAP)
    return dict(receipts=np.stack(records,2),guesses=np.stack(decisions,2))


def run():
    a,b = NAMES.index("learned"),MODES.index("markov")
    with np.load(OUT/"policy.npz") as policy:
        for i,(k,c) in enumerate(SPECS):
            with np.load(OUT/f"outside-k{k}-c{c}.npz") as trial:
                truth = trial["truth"][b]
                original = trial["receipts"][a,b]
                result = replay(k,c,policy["ask"][i],policy["choice"][i],
                                original[...,0]>=33,truth,trial["honest"][b])
                np.testing.assert_array_equal(result["receipts"][0],original)
                np.testing.assert_array_equal(result["guesses"][0],trial["guesses"][a,b])
                np.savez_compressed(OUT/f"timing-k{k}-c{c}.npz",**result)
                net = (result["guesses"]==truth)-c/100*(result["receipts"]!=0).sum(-1)
                print(k,c,net.mean((1,2)).round(5))


if __name__=="__main__":
    run()
