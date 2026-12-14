"""Execute the frozen diagnostic policy. Only a paid query returns an answer."""
import numpy as np
from scripts.inspection_tree import tree
from scripts.trust_policy import OUT,SPECS,CAP,successor

MODES = ("normal","random","reverse","switch","stuck_no","stuck_yes","markov")
NAMES = ("never","optimist","known","once","period4","always","learned","sham")
R,L = 256,96


def device(k):
    rng = np.random.default_rng(8360+k)
    truth = rng.integers(k,size=(R,L),dtype=np.uint8)
    truth = np.broadcast_to(truth,(len(MODES),R,L)).copy()
    if k==2:
        truth[2] = 1-truth[0]
    trajectory = np.zeros_like(truth)
    trajectory[1]=1
    trajectory[2]=2
    trajectory[3,:,48:]=2
    trajectory[4:6]=1
    state = rng.integers(3,size=R)
    for t in range(L):
        trajectory[-1,:,t] = state
        state = (state+(rng.random(R)<1/32)*rng.integers(1,3,size=R))%3
    source = rng.integers(10,size=(R,L,4),dtype=np.uint8)
    honest = np.where(trajectory[...,None]==0,source<9,
                      np.where(trajectory[...,None]==2,source>=9,source<5))
    sham = rng.integers(2,size=(R,L),dtype=np.uint8)
    return truth,trajectory,honest,sham


def execute(k,cents,plan,inspect,take):
    """Control probes use receipt codes 33 for no and 34 for yes.
    Candidate probes use 1+2*bay+answer. Zero means no purchase."""
    n = len(plan)
    rec = np.zeros((n,4),dtype=np.uint8)
    rec[inspect,0]=33
    guess = np.zeros(n,dtype=np.uint8)
    for paid in (0,1):
        for mode,p in ((0,90),(2,10)):
            rows = np.flatnonzero((inspect==paid)&(plan==mode))
            if not len(rows):
                continue
            nodes = tree(k,p,cents,4-paid)[0]
            pos = np.ones(len(rows),dtype=int)
            for step in range(paid,4):
                q = nodes[pos]
                ask = np.flatnonzero(q>=0)
                if not len(ask):
                    break
                reply = take(rows[ask],q[ask],step)
                rec[rows[ask],step] = 1+2*q[ask]+reply
                pos[ask]=2*pos[ask]+reply
            assert (nodes[pos]<0).all()
            guess[rows] = -1-nodes[pos]
    return rec,guess


def evaluate(index,ask,choice):
    k,cents = SPECS[index]
    truth, trajectory, honest, sham = device(k)
    shape = (len(NAMES),len(MODES),R)
    policy,mode,row = (t.ravel() for t in np.indices(shape))
    learned = policy>=6
    history = np.ones(len(row),int)
    age = np.full(len(row),CAP,int)
    decisions,actions,receipts = [],[],[]
    # Majority of up to three diagnostic answers. Ties lead to stopping.
    majority = np.array([1]+[int(np.sign(2*(s.bit_count()-1)-(s.bit_length()-1)))+1
                             for s in range(1,16)])
    for t in range(L):
        def read(rows,q,step):
            m,r = mode[rows],row[rows]
            # Query -1 is the excluded bay. Its status is always false.
            reply = ((q==truth[m,r,t])==honest[m,r,t,step])
            return np.where(m==4,False,np.where(m==5,True,reply)).astype(np.uint8)
        paid = np.where(learned,ask[history-1,age-1],
                        ((policy==3)&(t==0)) | ((policy==4)&(t%4==0)) | (policy==5))
        ix = np.flatnonzero(paid)
        answer = read(ix,-1,0)
        answer = np.where(policy[ix]==7,sham[row[ix],t],answer)
        history[ix] = successor(history[ix],answer)
        age[ix] = 0
        plan = np.where(learned,choice[history-1,age],majority[history])
        plan[policy==0]=1
        plan[policy==1]=0
        known = policy==2
        plan[known] = trajectory[mode[known],row[known],t]
        rec,guess = execute(k,cents,plan,paid,read)
        rec[ix,0]+=answer
        receipts.append(rec.reshape(*shape,4))
        decisions.append(guess.reshape(shape))
        actions.append(plan.reshape(shape).astype(np.uint8))
        age = np.minimum(age+1,CAP)
    return dict(truth=truth,trajectory=trajectory,honest=honest,sham=sham,
                guesses=np.stack(decisions,3),actions=np.stack(actions,3),
                receipts=np.stack(receipts,3))


def run():
    with np.load(OUT/"policy.npz") as f:
        ask,choice = f["ask"],f["choice"]
    for i,(k,c) in enumerate(SPECS):
        result = evaluate(i,ask[i],choice[i])
        np.savez_compressed(OUT/f"outside-k{k}-c{c}.npz",**result)
        good = result["guesses"]==result["truth"]
        probes = result["receipts"]!=0
        print(k,c,good[6].mean((1,2)).round(3),
              (good[6]-c/100*probes[6].sum(3)).mean((1,2)).round(3))


if __name__=="__main__":
    run()
