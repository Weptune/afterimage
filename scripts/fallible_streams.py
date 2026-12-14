"""Stationary, reversal and stuck-reader tests. No repair outcomes reach the policy."""
import numpy as np
from pathlib import Path
from scripts.inspection_tree import actions, prior

OUT = Path("docs/evidence/fallible-reference")
KSET = (1,2,4,8,16)
MODES = ("normal","random","reverse","switch","stuck_no","stuck_yes")
POLICIES = ("never","optimist","known","prior","greedy","scout")
COUNT, LENGTH = 256,96


def make(k):
    rng = np.random.default_rng(8250+k)
    t = rng.integers(k,size=(COUNT,LENGTH),dtype=np.uint8)
    # Coupled two-target worlds hide polarity under every possible query sequence.
    truth = np.broadcast_to(t,(len(MODES),*t.shape)).copy()
    if k==2:
        truth[2] = 1-t
    reliable = rng.integers(10,size=(COUNT,LENGTH,4)) < 9
    coin = rng.integers(2,size=(COUNT,LENGTH,4)).astype(bool)
    inverted = ~reliable
    switch = np.where(np.arange(LENGTH)[None,:,None]<48,reliable,inverted)
    honest = np.stack([reliable,coin,inverted,switch,coin,coin])
    return truth,honest


def simulate(k,cents,estimators):
    truth,honest = make(k)
    # The policy cannot see these mode indices. Only take() and known use them.
    grid = np.indices((6,1,COUNT))
    mode = grid[0].reshape(-1)
    steps = np.arange(33)
    ngrid,hgrid = np.meshgrid(steps,steps,indexing="ij")
    exact = prior(k,ngrid,np.minimum(ngrid,hgrid))
    # Rows: 4 baselines, 5 greedy, 5 scouting policies.
    policies = ["never","optimist","known","prior"]+["greedy"]*5+["scout"]*5
    lookup = np.stack([np.full_like(exact,.5),np.full_like(exact,.9),exact,exact,
                       *estimators,*estimators])
    ids = np.repeat(np.arange(len(policies)),len(mode))
    mode = np.tile(mode,len(policies))
    stream = np.arange(len(mode))%COUNT
    schedule = (ids==3)|(ids>=9)
    masks = (ids==2)
    n = np.zeros_like(ids)
    h = n.copy()
    memory = np.zeros((len(ids),32),dtype=np.uint8)
    cursor = n.copy()
    rows = np.arange(len(mode))
    forecasts,decisions,records = [],[],[]
    for t in range(LENGTH):
        prob = lookup[ids,n,h]
        # A 'known' fixed p is undefined for stuck sensors. Use .5 so the
        # comparator stops. It is never called optimal on these blocks.
        prob[masks] = np.array([.9,.5,.1,.9 if t<48 else .1,.5,.5])[mode[masks]]
        percent = np.rint(100*prob).astype(int).clip(1,99)
        def take(which,q,step):
            m,s = mode[which],stream[which]
            report = (q==truth[m,s,t])==honest[m,s,t,step]
            return np.where(m==4,False,np.where(m==5,True,report))
        d,r = actions(k,cents,percent,schedule & (t%4==0),take)
        paid = r[:,0]>0
        new = (r[paid,0]-1)%2
        h[paid] += new.astype(int)-memory[paid,cursor[paid]].astype(int)
        memory[paid,cursor[paid]] = new
        cursor[paid] = (cursor[paid]+1)%32
        n = np.minimum(n+paid,32)
        forecasts.append(percent.astype(np.uint8))
        decisions.append(d)
        records.append(r)
    def batch(x):
        a = np.stack(x,axis=1)
        return a.reshape(len(policies),len(MODES),COUNT,*a.shape[1:])
    p,d,r = map(batch,(forecasts,decisions,records))
    if k==2:
        blind = np.arange(len(policies))!=2
        for z in (p,d,r):
            assert np.array_equal(z[blind,0],z[blind,2])
    return dict(truth=truth,honest=honest,percent=p,decisions=d,receipts=r)


def run():
    with np.load(OUT/"estimates.npz") as f:
        est = np.stack([f[str(i)] for i in range(1,6)])
    for i,k in enumerate(KSET):
        for cents in (3,10):
            block = simulate(k,cents,est[:,i])
            np.savez_compressed(OUT/f"k{k}-c{cents}.npz",**block)
            right = block["truth"][None]==block["decisions"][9:]
            print(k,cents,"last",right[:,:,:,-32:].mean((0,2,3)).round(3),flush=True)


if __name__ == "__main__":
    run()
