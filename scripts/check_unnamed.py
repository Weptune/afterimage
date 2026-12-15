"""NumPy-only reconstruction from archived actions, pixels' change bits and fits."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.check_physical_audit import load,metrics,ci,evaluate

OUT = Path("docs/evidence/unnamed-states")
CASES = "normal inverted switch markov iid weak stuck echo outage cycling camera".split()
SCENES = "healthy outage lamp_flip weak echo camera both changing".split()
RULES = "suspected mobile random alternate".split()
NAMES = "learned two working repeat1 repeat2 shuffled pooled basic restart".split()


def get(name):
    return load(name,OUT)


def filter_rows(x,f,k):
    p = np.tile(f[f"init{k}"],(len(x),1))
    move = f[f"move{k}"]
    trans = f[f"trans{k}"]
    ll = []
    post = []
    for code in x.T:
        r = move[:,code//2].T
        w = p*np.where(code[:,None]%2,r,1-r)
        total = w.sum(1)
        ll.append(np.log(total))
        post.append(w/total[:,None])
        p = post[-1]@trans
    return -np.mean(ll,0),np.stack(post,1)


def compare(data,name,test):
    f = get("fit-"+name)
    ls = []
    for k in range(1,7):
        if f"init{k}" not in f:
            break
        loss,_ = filter_rows(data[256:],f,k)
        np.testing.assert_allclose(loss,f[f"loss{k}"],atol=1e-12)
        ls.append(loss)
    best = min(ls,key=np.mean)
    k = next(i+1 for i,x in enumerate(ls) if np.mean(x-best)<=np.std(x-best,ddof=1)/np.sqrt(len(x)))
    assert int(f["selected"])==k
    move = f[f"move{k}"]
    result = dict(k=k,loss=np.mean(ls,1).tolist(),rates=move.tolist())
    if test is not None:
        loss,post = filter_rows(test["intact"],f,k)
        flag = post[:,:,move.mean(1).argmin()]>=.5
        dead = ~test["active"]
        result.update(test_loss=loss.mean(),low_state_accuracy=(flag==dead).mean(),
                      sensitivity=flag[dead].mean(),false_positive=flag[~dead].mean())
    return result


def first():
    f = get("encounter")
    pred,x = f["pred"],f["changed"]
    # Recreate rank-specific working forecasts and observations on the common draws.
    fit = load("fit")
    lik,h = fit["likelihood"],fit["hazard"]
    belief = np.full(pred.shape[:3],.5)
    for j,t in enumerate(range(0,192,5)):
        rank = f["rank"][...,j]
        r = lik[rank]
        expected = r[...,0]*(1-belief)+r[...,1]*belief
        np.testing.assert_allclose(expected,pred[...,j])
        np.testing.assert_array_equal(rank[:,0],belief[:,0]<.5)
        np.testing.assert_array_equal(rank[:,1],(lik[:,0]+belief[:,1,:,None]*(lik[:,1]-lik[:,0])).argmax(-1))
        assert (rank[:,3]==j%2).all()
        jam = np.zeros((len(SCENES),1,256),int)
        jam[2] = t>=64
        jam[6] = t>=96
        jam[7] = ~f["normal"][3,:,t]
        drive = np.full_like(jam,8)
        if t>=64:
            drive[[1,5,6]] = 0
            drive[3] = 4
        obs = (rank!=jam)&(f["drive"][:,t]<drive)
        np.testing.assert_array_equal(x[...,j],obs)
        num = belief*np.where(obs,r[...,1],1-r[...,1])
        belief = num/np.where(obs,expected,1-expected)
        belief = .5+(belief-.5)*(1-2*h)**5
    for key in ("rank","pred","changed","first","score"):
        np.testing.assert_array_equal(f[key][1],f[key][5])
        np.testing.assert_array_equal(f[key][0],f[key][4])
    # Recompute from all suffixes, without the generator's recursive update.
    lr = np.zeros_like(pred)
    for offset in (-4,-2,-1,1,2,4):
        r = np.exp(offset*x)/(1+pred*np.expm1(offset))
        for j in range(39):
            lr[...,j] += np.cumprod(r[...,j::-1],-1).sum(-1)/6
    lr = (lr+np.arange(38,-1,-1))/39
    np.testing.assert_allclose(lr,f["score"])
    starts = np.where(lr>=20,np.arange(1,193,5),193).min(-1)
    np.testing.assert_array_equal(starts,f["first"])
    return {name:{rule:dict(before65=int((s<65).sum()),by96=int((s<=96).sum()),
                            by192=int((s<=192).sum()),first_median_last=np.quantile(s,[0,.5,1]).tolist())
                  for rule,s in zip(RULES,r)} for name,r in zip(SCENES,starts)}


def decisions(gated):
    d = load("boards")
    e = get("gate" if gated else "streams")
    names = ["basic","audit","gate","fast"] if gated else NAMES
    result = {}
    net = {}
    for j,name in enumerate(names):
        a = e["actions"][j] if gated else get("decisions-"+name)["actions"]
        assert a.shape==(11,256,192,5)
        np.testing.assert_array_equal(a[8],a[10])
        np.testing.assert_array_equal(a[0],a[7])
        np.testing.assert_array_equal(e["normal"][8],e["normal"][10])
        scores = {}
        net[name] = {}
        for i,case in enumerate(CASES):
            v = evaluate(d,e,8 if i==10 else i,a[i],.24,"reset")
            scores[case] = metrics(v)
            net[name][case] = v[:,:,-1]
            if gated:
                scores[case]["alarm"] = e["paused"][j,i].any(1).mean()
            if i==8:
                for part,left,right in (("before",0,64),("silent",64,96),("reversed",96,128),("recovered",128,192)):
                    scores[part] = metrics(v[:,left:right])
        result[name] = scores
    anchor = "gate" if gated else "learned"
    result["net_gain"] = {n:{case:ci(net[anchor][case]-net[n][case]) for case in CASES}
                          for n in names if n!=anchor}
    return result


def lighting():
    z = get("light-test")
    d = load("boards")
    ix,case = z["board"],z["base"]
    np.testing.assert_array_equal(z["lamps"],(d["query"][ix,case]<8).sum(-1))
    assert not z["drive"][:,:4].any()
    expected = np.zeros((9,4,len(ix)),bool)
    expected[:8,2] = ((d["rank"][ix[:,4],case[:,4]]!=d["truth"][ix[:,4],case[:,4],None])
                      &z["drive"][:,4,None]).T
    expected[8,0] = expected[8,2] = z["avail"][:,4]
    np.testing.assert_array_equal(z["outcomes"],expected)
    np.testing.assert_array_equal(z["y"],z["avail"][:,5]&np.array([[1],[0],[1],[0]],bool))
    result = {}
    for i in range(2):
        f = get(f"light-data-{i}")
        rank = f["push"]//2
        still = ~f["normal"]
        np.testing.assert_array_equal(f["push"]%2,(rank!=still)&f["drive"]&(f["mode"]==0))
        use = f["mixed"]>=16
        np.testing.assert_array_equal(f["mixed"],np.where(use,16+(f["powered"]&(f["mode"]!=2)),f["push"]))
        for name in ("push","light"):
            key = f"{name}-{i}"
            rec = compare(f["push" if name=="push" else "mixed"],key,None)
            fit = get("fit-"+key)
            k = rec["k"]
            move,trans = fit[f"move{k}"],fit[f"trans{k}"]
            p = filter_rows(np.array([[4,6,8,10]]),fit,k)[1][0,-1]@trans
            q = p@move
            info = p@(move*np.log(move/q)+(1-move)*np.log((1-move)/(1-q)))
            np.testing.assert_allclose(z[key],info)
            a = int(info.argmax())
            rec.update(gain=info.tolist(),choice=a,cost=.03*z["lamps"][:,4].mean()+(.03 if a==8 else .24))
            if name=="light":
                brier,accuracy = [],[]
                for j,changed in enumerate(expected):
                    w = np.where(changed[...,None],move[:,j],1-move[:,j])*p
                    forecast = (w@(trans@move[:,8]))/w.sum(-1)
                    np.testing.assert_allclose(forecast,z[key+"-pred"][j])
                    accuracy.append(((forecast[:2]>=.5)==z["y"][:2]).mean())
                    brier.append((forecast[:2]-z["y"][:2])**2)
                pred = z[key+"-pred"][a]
                rec.update(copy_accuracy=(expected[8,:2]==z["y"][:2]).mean(),accuracy=accuracy,brier=np.mean(brier,(1,2)).tolist(),
                           paired_brier_gain=ci((brier[0]-brier[a]).T),
                           observed=z["y"].mean(1).tolist(),mean_prediction=pred.mean(1).tolist(),
                           positive=pred.max(),negative=pred.min(),first_flashes=int(expected[8,0].sum()),
                           agreement=((pred[:2]>=.5)==np.array([[True],[False]])).mean())
            result[key]=rec
    return result


def oracle(rates,depth=3):
    """Minimum mean Brier risk with the true static-world prior and emissions."""
    def solve(mass,left):
        if mass.sum()==0:
            return 0.
        if not left:
            q = mass@rates/mass.sum()
            return mass.sum()*(q*(1-q)).mean()
        return min(solve(mass*r,left-1)+solve(mass*(1-r),left-1) for r in rates.T)
    return solve(np.ones(len(rates))/len(rates),depth)


def sequences():
    # Check paths independently from the simulator probabilities and forecasts.
    import itertools
    rates = np.zeros((5,9))
    rates[:2,:8] = .8
    rates[0,0] = rates[1,1] = 0
    rates[:3,8] = .95
    triples = list(itertools.product(range(9),repeat=3))
    bits = np.array(list(itertools.product(range(2),repeat=3)))
    result = {}
    for i in range(2):
        z = get(f"sequence-{i}")
        f = get(f"fit-light-{i}")
        k = f["selected"]
        m = f[f"move{k}"]
        a = z["action"]
        np.testing.assert_array_equal(a[:-1],np.repeat(np.array(triples)[:,None,:],8,axis=1))
        post = np.broadcast_to(f[f"init{k}"],(730,8,len(m)))
        paths = np.ones((730,8,5))
        for t in range(3):
            q = post[-1]@m
            ig = (post[-1,:,:,None]*(m*np.log(m/q[:,None,:])+(1-m)*np.log((1-m)/(1-q[:,None,:])))).sum(1)
            np.testing.assert_array_equal(ig.argmax(1),a[-1,:,t])
            r = rates.T[a[:,:,t]]
            w = m.T[a[:,:,t]]
            paths *= np.where(bits[None,:,t,None],r,1-r)
            post = post*np.where(bits[None,:,t,None],w,1-w)
            post = (post/post.sum(-1,keepdims=True))@f[f"trans{k}"]
        pred = post@m
        np.testing.assert_allclose(pred,z["forecast"])
        np.testing.assert_allclose(paths,z["prob"])
        loss = (rates*(1-pred[:,:,None,:])**2+(1-rates)*pred[:,:,None,:]**2).mean(-1)
        np.testing.assert_allclose(loss,z["loss"])
        record = {"branches":a[-1,::2].tolist()}
        for label,ids in (("balanced",[0,1,2,3]),("silent",[2,3]),("power",[4])):
            mass = paths[:,:,ids].mean(-1)
            exact = (paths[:,:,ids]@rates[ids])/np.maximum(1e-30,paths[:,:,ids].sum(-1,keepdims=True))
            known = (mass*(exact*(1-exact)).mean(-1)).sum(1)
            err = (loss*paths).sum(1)[:,ids].mean(-1)
            charge = (mass*np.where(a<8,.24,.03).sum(-1)).sum(1)
            ix = [triples.index(tuple(row)) for row in a[-1]]
            np.testing.assert_allclose(charge[ix]@mass[-1],charge[-1])
            best = err[:-1].argmin()
            record[label] = dict(adaptive=err[-1],replay=err[ix]@mass[-1],fee=charge[-1],
                                 best=err[best],best_fee=charge[best],triple=list(triples[best]),
                                 flash_only=err[-2],ideal_fixed=known[:-1].min(),ideal_on_tree=known[-1],
                                 ideal_adaptive=oracle(rates[ids]))
        result[str(i)] = record
    return result


def score():
    pairs = get("observations")
    m = get("audit-only")
    rank = pairs["intact"]//2
    free = rank!=~m["normal"]
    np.testing.assert_array_equal(pairs["working"],2*rank+(free&m["drive"]))
    np.testing.assert_array_equal(pairs["intact"],2*rank+(free&m["drive"]&m["active"]))
    np.testing.assert_array_equal(np.sort(pairs["shuffled"]),np.sort(pairs["intact"]))
    for key in ("pooled","repeat-1","repeat-2"):
        pairs[key] = get(key)["pairs"]
    for sl in (slice(256),slice(256,None)):
        np.testing.assert_array_equal(np.sort(pairs["pooled"][sl],axis=None),np.sort(pairs["intact"][sl],axis=None))
    test = get("uniform-test")
    fits = {name:compare(data,name,test) for name,data in pairs.items()}
    return dict(first=first(),fits=fits,gate=decisions(True),transfer=decisions(False),light=lighting(),sequences=sequences())


if __name__=="__main__":
    result = score()
    out = OUT/"summary.json"
    if sys.argv[1:]==["--write"]:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        saved = json.loads(out.read_text(encoding="utf8"))
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:
                    check(a[key],b[key])
            elif a is None:
                assert b is None
            else:
                np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
        check(result,saved)
    print("Verified alarm times, held-out losses, actions, prices, paired contrasts, lamp forecasts and exhaustive action trees.")
