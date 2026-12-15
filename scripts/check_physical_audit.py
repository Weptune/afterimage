"""Reconstruct the motion experiment from saved histories, without training or Torch."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("docs/evidence/physical-audit")
BASE = Path("docs/evidence/visual-diagnostic")
POLICIES = "plan64 plan8 myopic trust defer physical always every4 every8 every16 swapped once one_board".split()
MODES = "normal inverted switch markov iid weak stuck echo delay_normal delay_inverted no_access".split()
METRICS = "correct wrong defer pushed excluded lamps net".split()


def load(name,root=ROOT):
    with np.load(root/(name+".npz")) as f:
        return dict(f)


def confirm_boards(d,f):
    for i in (1,2,3):
        v = load(f"vision-{i}")
        np.testing.assert_array_equal(v["order"],d["order"])
    np.testing.assert_array_equal(d["truth"],d["pair"][:,d["config"][:,0]])
    np.testing.assert_array_equal(d["reply"],d["reply"][:,np.arange(32)^28])
    for key in ("rank","query"):
        np.testing.assert_array_equal(d[key],d[key][:,np.arange(32)^28])
    assert np.all(np.sort(d["rank"],axis=2)==np.arange(8))
    np.testing.assert_array_equal(np.sort(d["rank"][:,:,:2],axis=2),
                                  np.sort(d["pair"],axis=1)[:,None,:].repeat(32,axis=1))
    assert np.all((d["rank"][:,:,0]==d["truth"])==(np.arange(32)%8<4))
    train = load("joint-training",BASE)
    idx = f["board"].flatten()
    y = f["rank"][idx,0]==f["truth"]
    np.testing.assert_array_equal(f["rank"][:,0],train["truth"])
    np.testing.assert_array_equal(f["changed"],(f["push"]!=f["truth"])&f["drive"])
    state = y.reshape(f["board"].shape)
    assert f["hazard"]==np.mean(state[:,1:]!=state[:,:-1])
    assert np.isclose(f["lamp_cost"],.03*(f["query"][idx]<8).sum(1).mean())
    for k in range(8):
        for s in range(2):
            selected = (f["rank"][idx,k]==f["push"])&(y==s)
            assert f["likelihood"][k,s]==(1+f["changed"][selected].sum())/(2+selected.sum())


def evaluate(d,env,i,row,price,kind="standard",force=None):
    ix,base = env["board"],env["base"]
    c,k,m,g,l = np.moveaxis(row,-1,0)
    truth = d["truth"][ix,np.where(env["normal"][i],base,base^28)]
    pushed = k<255
    assert np.all((m<255)==pushed) and np.all(pushed==((c==1)|(c>=3)))
    assert (c<=10).all() and ((g<8)|(g==255)).all()
    assert not np.any((~env["access"][i])&pushed)
    assert np.all((g==255)|(c!=0))
    expected_lamps = (d["query"][ix,base]<8).sum(-1)
    np.testing.assert_array_equal(l,np.where(c>=2,expected_lamps,0))
    order = d["rank"][ix,base]
    j,t = np.where(pushed)
    goal = np.where(c[j,t]==1,d["order"][ix[j,t],0],
                    order[j,t,np.maximum(c[j,t].astype(int)-3,0)])
    np.testing.assert_array_equal(k[j,t],goal)
    drive = env["drive"]<(0 if i==6 else 4 if i==5 else 8)
    if kind!="standard" and i==8:
        drive[:,64:128] = False
    if kind=="reset" and i==9:
        drive &= ~env["dead"]
    if force is not None:
        drive[:,:4] = False
        drive[:,4] = force
    seen_target = truth if i!=7 else d["truth"][ix,base]
    np.testing.assert_array_equal(m[pushed],((k!=seen_target)&drive)[pushed])
    assert np.all(((g[...,None]==order[:,:,:2]).any(2))|(g==255))
    success,defer = g==truth,g==255
    net = success+.70*defer-.03*l-price*pushed
    return np.stack([success,~(success|defer),defer,pushed,c>=5,l,net],-1)


def ci(diff,pair=False):
    stream = diff.reshape(len(diff)//(2 if pair else 1),-1).mean(1)
    draws = np.random.default_rng(15301).integers(len(stream),size=(5000,len(stream)))
    return [stream.mean(),*np.quantile(stream[draws].mean(1),[.025,.975])]


def metrics(a):
    values = dict(zip(METRICS,a.mean((0,1))))
    coverage = 1-values["defer"]
    values["conditional_accuracy"] = values["correct"]/coverage if coverage else None
    return values


def score():
    d,f,e = load("boards"),load("fit"),load("streams")
    confirm_boards(d,f)
    out = {"prices":{},"monitors":{}}
    for price in (3,12,24,40):
        run = load(f"price-{price}")
        a = run["actions"]
        assert a.shape==(11,13,256,192,5)
        # Check the active rule, including the publicly announced loss of access.
        b = run["prior"].astype(float)
        assert np.all(b[:,:,0]==.5)
        for t in range(192):
            action = a[:,0,:,t]
            p = b[:,:,t]
            loc = np.rint(2000*p).astype(int)
            planned = run["rules"][min(63,191-t),loc]
            available = e["access"][:,:,t]
            bad = (planned!=action[:,:,0])&available
            if bad.any():
                assert (np.abs(np.abs(2000*p-loc)-.5)[bad]<.0001).all()
            assert np.all(action[:,:,0][~available]==0)
            if t==191:
                continue
            q = action[:,:,0]
            law = f["likelihood"][np.maximum(q.astype(int)-3,0)]
            odds = np.where(action[:,:,2,None]==1,law,1-law)
            p = np.where(q>=3,p*odds[...,1]/(p*odds[...,1]+(1-p)*odds[...,0]),p)
            np.testing.assert_allclose(f["hazard"]+(1-2*f["hazard"])*p,b[:,:,t+1],atol=2.e-6)
        np.testing.assert_array_equal(a[:,10,:,:,0],a[:,0,:,:,0][:,np.arange(256)^1])
        np.testing.assert_array_equal(a[0],a[7])
        np.testing.assert_array_equal(a[8,:,:,:64],a[9,:,:,:64])
        np.testing.assert_array_equal(a[0,:,:,:64],a[2,:,:,:64])
        out["prices"][price] = trial = {}
        for i,mode in enumerate(MODES):
            scores = [evaluate(d,e,i,x,price/100) for x in a[i]]
            trial[mode] = {name:metrics(v) for name,v in zip(POLICIES,scores)}
            if i==3:
                trial["timing_gain"] = ci(scores[0][...,-1]-scores[10][...,-1],True)
                trial["horizon_gain"] = ci(scores[0][...,-1]-scores[1][...,-1])
            if i==2 and price==24:
                out["switch"] = scores[0].mean(0)
    for tag in ("monitor-14742","monitor-14822","reset"):
        z = load(tag)
        a = z["actions"]
        np.testing.assert_array_equal(a[0],a[7])
        if tag=="monitor-14742":
            np.testing.assert_array_equal(a[:8,0],load("price-24")["actions"][:8,0])
        names = ["basic","session","session_restricted","dynamic","dynamic_restricted"]
        modes = MODES[:8]+["outage","cycling"]
        out["monitors"][tag] = summary = {}
        for i,rec in enumerate(a):
            v = [evaluate(d,z,i,r,.24,tag) for r in rec]
            block = summary[modes[i]] = {}
            for name,x in zip(names,v):
                block[name] = dict(all=metrics(x),late=metrics(x[:,-64:]),hidden=metrics(x[:,96:128]))
            if tag=="reset":
                for j,k in [(1,0),(1,2),(3,1),(3,4)]:
                    block[names[j]+"_minus_"+names[k]] = ci(v[j][...,-1]-v[k][...,-1])
                if i==8:
                    out["outage"] = np.stack([x.mean(0) for x in v])
        if tag=="reset":
            assert not (a[:,[2,4],:,:,0]>=5).any()
            np.testing.assert_array_equal(z["fork"][0,:,:4],z["fork"][1,:,:4])
            np.testing.assert_array_equal(z["fork"][0,:,4,:2],z["fork"][1,:,4,:2])
            assert (z["fork"][:,:,4,0]>=5).all()
            out["fork"] = [metrics(evaluate(d,z,0,x,.24,force=bool(i))[:,5:]) for i,x in enumerate(z["fork"])]
            out["fifth_prior"] = z["fork_prior"][:,0,5]
    forks = load("silent")
    assert (forks["free"][:,4]>=5).all() and (forks["free"][:,5]==0).all()
    assert np.all((forks["free"][:,:4]>=3)&(forks["free"][:,:4]<=4))
    out["restricted_attempts"] = (forks["restricted"]<255).sum(1)-1
    out["free_attempts"] = (forks["free"]<255).sum(1)-1
    return json.loads(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))


if __name__=="__main__":
    result = score()
    path = ROOT/"summary.json"
    if "--write" in sys.argv:
        path.write_text(json.dumps(result,indent=1)+"\n")
    else:
        assert result==json.loads(path.read_text())
    print("Verified board twins, motion, charges, schedules, forks and aggregate scores.")
