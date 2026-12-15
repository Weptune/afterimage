"""Plan and execute costly independent audits across hidden changes of regime."""
import numpy as np
from scripts.physical_boards import OUT,mode_stream,door_images,slide,observe

N,T = 256,192
DEFER = .70
PRICES = (.03,.12,.24,.40)
MODES = ("normal","inverted","switch","markov","iid","weak","stuck","echo",
         "delay_normal","delay_inverted","no_access")
POLICIES = ("plan64","plan8","myopic","trust","defer","physical","always","every4",
            "every8","every16","swapped","once","one_board")
# Public command codes: 0 defer, 1 only a push, 2 lamps, 3..10 lamps plus rank 0..7.
GRID = np.linspace(0,1,2001)


def payoff(b):
    return np.maximum(np.maximum(b,1-b),DEFER)


def update(b,moved,likelihood):
    z = np.where(np.asarray(moved)[...,None],likelihood,1-likelihood)
    denom = z[...,0]*(1-b)+z[...,1]*b
    return b*z[...,1]/denom,denom


def transition(b,h):
    return h+(1-2*h)*b


def plan(h,likelihood,cost,price,horizon=64):
    """Each row is the best command for a remaining horizon, capped at 64."""
    b = GRID
    z = likelihood[None,:,:]
    branches = [update(b[:,None],result,z) for result in (0,1)]
    push_only = sum(payoff(p)*w for p,w in [update(.5,r,likelihood[0]) for r in (0,1)])
    future = np.zeros_like(b)
    rules,values = [],[]
    for _ in range(horizon):
        def carry(post):
            return np.interp(transition(post,h),b,future)
        common = carry(b)
        inspect = sum(w*(payoff(p)+carry(p)) for p,w in branches)-cost-price
        v = np.column_stack([DEFER+common,push_only-price+common,
                             payoff(b)-cost+common,inspect])
        rules.append(v.argmax(1).astype(np.uint8))
        future = v.max(1)
        values.append(future[len(b)//2])
    return np.array(rules),np.array(values)


def inputs(d,seed=14742):
    rng = np.random.default_rng(seed)
    board = rng.integers(len(d["raw"]),size=(N,T),dtype=np.uint16)
    base = (8*rng.integers(4,size=(N,T))+rng.choice(4,(N,T),p=[.6,2/15,2/15,2/15])).astype(np.uint8)
    drive = rng.integers(10,size=(N,T),dtype=np.uint8)
    persistent = mode_stream(rng,N,T)
    time = np.arange(T)
    start = np.ones((N,T),bool)
    modes = np.stack([start,~start,start&((time<64)|(time>=128)),persistent,rng.random((N,T))<.5,
                      persistent,persistent,persistent,start,~start,persistent])
    access = np.ones_like(modes)
    access[8:10,:,:64] = False
    access[10] = False
    return dict(board=board,base=base,drive=drive,normal=modes,access=access)


def command(name,policy,t,prior,available,donor=None,lamp_fee=.098):
    index = np.rint(prior*(len(GRID)-1)).astype(int)
    if name in ("plan64","plan8","myopic"):
        horizon = dict(plan64=64,plan8=8,myopic=1)[name]
        c = policy[min(T-t,horizon)-1,index]
    elif name=="swapped":
        c = donor
    else:
        fixed = dict(trust=2,defer=0,physical=1,always=3,every4=3 if t%4==0 else 2,
                     every8=3 if t%8==0 else 2,every16=3 if t%16==0 else 2,
                     once=3 if t==0 else 2,one_board=3)
        c = np.full_like(index,fixed[name])
    if name in ("plan64","plan8","myopic","swapped"):
        # Both remaining actions have the same impact on the next state.
        c = np.where(available,c,np.where(payoff(prior)-lamp_fee>DEFER,2,0))
    else:
        c = np.where(available|(c==2),c,0)
    return c


def execute(d,env,fit,rules,price,mode,name,donor=None):
    """The scene returns pixels only for a purchased movement. No repair feedback."""
    board,base = env["board"],env["base"]
    tiles = d["tiles"]
    drive = env["drive"] < (4 if mode==5 else 0 if mode==6 else 8)
    mask = env["normal"][mode]
    true_case = np.where(mask,base,base^28)
    truth = d["truth"][board,true_case]
    likelihood,h = fit["likelihood"],fit["hazard"]
    p = np.full(N,.5)
    out = np.full((N,T,5),255,np.uint8)
    belief = np.zeros((N,T),np.float32)
    for t in range(T):
        if name=="one_board":
            p.fill(.5)
        belief[:,t] = p
        c = command(name,rules,t,p,env["access"][mode,:,t],None if donor is None else donor[:,t],fit["lamp_cost"])
        check = (c>=3)|(c==1)
        read = c>=2
        paid = np.flatnonzero(check)
        # The visual model's cached order and decision depend only on the board
        # and purchased lamps. Opposite truths have identical lamp histories.
        idx = board[:,t]
        pair = d["order"][idx].copy()
        lamp_count = np.zeros(N,dtype=np.uint8)
        pick = (idx[read],base[read,t])
        pair[read] = d["rank"][pick]
        lamp_count[read] = (d["query"][pick]<8).sum(1)
        posterior = p.copy()
        if len(paid):
            ranks = np.maximum(c[paid].astype(int)-3,0)
            door = pair[paid,ranks]
            before = tiles[idx[paid],door]
            physical_target = truth[paid,t]
            if mode==7:
                # Broken camera reports the lamp explanation even in the opposite twin.
                physical_target = d["truth"][idx[paid],base[paid,t]]
            after = slide(before,door!=physical_target,drive[paid,t])
            seen = observe(before,after)
            updated,_ = update(np.where(c[paid]==1,.5,p[paid]),seen,likelihood[ranks])
            posterior[paid] = updated
            out[paid,t,1] = door
            out[paid,t,2] = seen
        if name=="trust":
            posterior.fill(1.)
        guess = np.where(posterior>=.5,pair[:,0],pair[:,1])
        defer = (c==0)|(np.maximum(posterior,1-posterior)<DEFER)
        out[:,t,0] = c
        out[:,t,3] = np.where(defer,255,guess)
        out[:,t,4] = lamp_count
        p = transition(np.where(read,posterior,p),h)
    return out,belief


def run():
    with np.load(OUT/"boards.npz") as f, np.load(OUT/"fit.npz") as a:
        d,fit = dict(f),dict(a)
    d["tiles"] = door_images(d["raw"])
    env = inputs(d)
    np.savez_compressed(OUT/"streams.npz",**env)
    for price in PRICES:
        rules,values = plan(fit["hazard"],fit["likelihood"],fit["lamp_cost"],price)
        records = np.empty((len(MODES),len(POLICIES),N,T,5),np.uint8)
        priors = []
        for i,mode in enumerate(MODES):
            for j,name in enumerate(POLICIES):
                # The exchanged schedule includes whether and which rank to try.
                donor = records[i,0,np.arange(N)^1,:,0] if name=="swapped" else None
                r,p = execute(d,env,fit,rules,price,i,name,donor)
                records[i,j] = r
                if j==0:
                    priors.append(p)
        np.savez_compressed(OUT/f"price-{round(price*100)}.npz",actions=records,
                            prior=np.stack(priors),rules=rules,values=values)
        print(price,"first commands",rules[[0,7,63],len(GRID)//2],
              "pushed", (records[:,0,:,:,1]!=255).mean((1,2)).round(3),flush=True)


if __name__=="__main__":
    run()
