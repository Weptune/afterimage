"""Finite, exact planning for a single fixed estimate of the reference channel."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=None)
def tree(k, percent, cents, budget=4):
    """Heap nodes 1,2,3,... contain probes (>=0) or terminal guesses (-1-bay).

    The dynamic program merges equal-probability candidates. With symmetric
    binary noise each yes increments one log-odds exponent and each no
    decrements it. Distinct orderings have the same value.
    """
    if not (1<=k<=16 and 0<percent<100 and cents>=0):
        raise ValueError("invalid inspection configuration")
    cost = cents/100
    p = percent/100
    odds = p/(1-p)
    nodes = np.full(2**(budget+1),-99,np.int8)

    @lru_cache(None)
    def solve(state, left):
        weights = [odds**x for x in state]
        z = sum(weights)
        value, choice = max(weights)/z, None
        if left:
            for i,e in enumerate(state):
                if i and state[i-1]==e:
                    continue
                prob = (1-p)+(2*p-1)*weights[i]/z
                def child(sign):
                    s = list(state)
                    s[i] += sign
                    return solve(tuple(sorted(s)),left-1)[0]
                score = -cost + prob*child(1)+(1-prob)*child(-1)
                if score > value+1e-12:
                    value, choice = score,e
        return value,choice

    def emit(state, left, t, force=False):
        _,e = solve(tuple(sorted(state)),left)
        if e is None and not force:
            nodes[t] = -1-int(np.argmax([odds**s for s in state]))
            return
        j = state.index(e) if e is not None else 0
        nodes[t] = j
        for reply in (0,1):
            new = list(state)
            new[j] += 2*reply-1
            emit(tuple(new),left-1,2*t+reply)

    start = (0,)*k
    emit(start,budget,1)
    root = nodes[1]
    # If scheduled exploration forces a first check, still optimize the rest.
    if root<0 and budget and k>1:
        emit(start,budget,1,force=True)
        nodes[1] = root
    return nodes,solve(start,budget)[0]


@lru_cache(maxsize=None)
def bank(k, cents):
    policies = np.stack([tree(k,r,cents)[0] for r in range(1,100)])
    policies.flags.writeable = False
    return policies


def prior(k,n,h):
    # Equal prior over reliable, noise and reversed. Returns posterior mean.
    p = np.array([.9,.5,.1])
    positive = 1-p+(2*p-1)/k
    weights = positive**h[...,None]*(1-positive)**(n-h)[...,None]
    return (weights*p).sum(-1)/weights.sum(-1)


def actions(k, cents, percent, force, take):
    """Execute a policy with a callback that receives only paid queries."""
    if np.any((percent<1)|(percent>99)):
        raise ValueError("invalid probability index")
    plans = bank(k,cents)
    i = percent.astype(int)-1
    node = np.ones(i.shape,dtype=int)
    command = plans[i,node]
    command = np.where((command<0)&force&(k>1),0,command)
    record = np.zeros(i.shape+(4,),np.uint8)
    for step in range(4):
        rows = np.flatnonzero(command>=0)
        if not len(rows):
            break
        q = command[rows]
        y = take(rows,q,step).astype(int)
        record[rows,step] = 1+2*q+y
        node[rows] = 2*node[rows]+y
        command[rows] = plans[i[rows],node[rows]]
    assert (command < 0).all() and (command>=-k).all()
    return (-1-command).astype(np.uint8), record
