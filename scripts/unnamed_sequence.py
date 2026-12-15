"""Exact three-action comparison on a small stationary diagnostic problem."""
from itertools import product
import numpy as np
from scripts.unnamed_fit import OUT,learned
from scripts.unnamed_light import entropy

# Simulator only. Working with either jammed candidate, stopped motor,
# stale camera, or dead power. Last two yield identical change distributions.
RATES = np.array([[0]+[.8]*7+[.95],[.8,0]+[.8]*6+[.95],[0]*8+[.95],[0]*9,[0]*9])
FIXED = np.array(list(product(range(9),repeat=3)))
BITS = np.array(list(product(range(2),repeat=3)))


def enumerate_paths(model):
    init,trans,move = model
    plans = np.vstack([FIXED,[-1,-1,-1]])
    action = np.tile(plans[:,None,:],(1,len(BITS),1))
    p = np.broadcast_to(init,(*action.shape[:2],len(init)))
    prob = np.ones((*p.shape[:2],len(RATES)))
    for j in range(3):
        gain = entropy(p[-1]@move)-p[-1]@entropy(move)
        action[-1,:,j] = gain.argmax(1)
        a = action[:,:,j]
        shown = BITS[None,:,j,None]
        q = move.T[a]
        w = p*np.where(shown,q,1-q)
        p = w@trans/w.sum(-1,keepdims=True)
        r = RATES.T[a]
        prob *= np.where(shown,r,1-r)
    forecast = p@move
    # Brier score averaged over a uniformly requested fourth action.
    delta = forecast[:,:,None,:]-RATES
    loss = (delta**2+RATES*(1-RATES)).mean(-1)
    np.testing.assert_allclose(prob.sum(1),1)
    return dict(action=action,prob=prob,forecast=forecast,loss=loss)


def summarize(arrays,which):
    act,prob,loss = (arrays[k] for k in ("action","prob","loss"))
    dist = prob[:,:,which].mean(-1)
    score = (loss*prob).sum(1)[:,which].mean(1)
    cost = (dist*np.where(act==8,.03,.24).sum(2)).sum(1)
    ids = act[-1]@np.array([81,9,1])
    np.testing.assert_array_equal(FIXED[ids],act[-1])
    np.testing.assert_allclose(dist[-1]@cost[ids],cost[-1])
    best = int(np.argmin(score[:-1]))
    return dict(adaptive=score[-1],replay=dist[-1]@score[ids],best=score[best],
                triple=FIXED[best].tolist(),best_fee=cost[best],fee=cost[-1],
                flash_only=score[-2],push_only=score[:-1][(FIXED!=8).all(1)].min())


if __name__=="__main__":
    for i in range(2):
        result = enumerate_paths(learned(f"light-{i}"))
        np.savez_compressed(OUT/f"sequence-{i}.npz",**result)
        print(result["action"][-1])
        for group in ([0,1,2,3],[2,3],[4]):
            print(group,summarize(result,group))
