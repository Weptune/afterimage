"""Audit payments and observations and recompute all trust study scores using NumPy."""
import argparse
from math import comb
import json
from pathlib import Path
import numpy as np

ROOT = Path("docs/evidence/fallible-reference")
KS = (1,2,4,8,16)


def verify(r,truth,honest,k,stuck=None,sham=None):
    # For each paid question reconstruct its physical truth, sensor coin and reply.
    assert r.shape[-1]==4 and r.max()<=34
    assert not np.any((r[...,:-1]==0)&(r[...,1:]>0))
    assert not np.any(r[...,1:]>=33)
    for t in range(4):
        code = r[...,t].astype(int)-1
        bay = code//2
        assert ((bay<k)|(bay==16)).all()
        answer = ((bay==truth)==honest[...,t])
        if stuck is not None:
            answer = np.where(stuck==3,False,np.where(stuck==4,True,answer))
        if t==0 and sham is not None:
            answer[-1] = np.where(bay[-1]==16,sham,answer[-1])
        assert np.all((code<0)|(code%2==answer))


def summarize(truth,guess,receipts,c,k):
    assert (guess<k).all()
    good = guess==truth
    checks = (receipts!=0).sum(-1)
    probe = receipts[...,0]>=33
    net = good-c/100*checks
    mean = lambda a: a.mean((-2,-1)).tolist()
    return dict(exact=mean(good),early=mean(good[...,:16]),late=mean(good[...,-32:]),
                paid=mean(checks),control=mean(probe),net=mean(net),
                skip=mean(checks==0),late_paid=mean(checks[...,-32:]))


def coupled_ci(diff):
    # Average over episodes before resampling complete streams.
    delta = diff.mean(1)
    draws = np.random.default_rng(8601).integers(len(delta),size=(5000,len(delta)))
    return [float(delta.mean()),*np.quantile(delta[draws].mean(1),[.025,.975]).tolist()]


def independent(seed_data,k,c,observer):
    r = seed_data["receipts"]
    truth = seed_data["truth"]
    if observer:
        labels = seed_data["labels"][:,None,:,None]
        coin = seed_data["coin"]
        honest = np.where(labels==0,coin<9,np.where(labels==2,coin>=9,coin<5))
        verify(r,truth,honest,k,labels[...,0])
    else:
        flags = np.array([-1,-1,-1,-1,3,4,-1])[:,None,None]
        verify(r,truth,seed_data["honest"],k,flags,seed_data["sham"])
    return summarize(truth,seed_data["guesses"],r,c,k)


def timing(out,paired,k,c):
    truth,honest = out["truth"][6],out["honest"][6]
    r,g = paired["receipts"],paired["guesses"]
    verify(r,truth,honest,k)
    np.testing.assert_array_equal(r[0],out["receipts"][6,6])
    np.testing.assert_array_equal(g[0],out["guesses"][6,6])
    bought = r[...,0]>=33
    partner = np.arange(len(truth))^1
    np.testing.assert_array_equal(bought[0],bought[1,partner])
    np.testing.assert_array_equal(bought[:2],bought[2:])
    net = (g==truth)-c/100*(r!=0).sum(-1)
    result = summarize(truth,g,r,c,k)
    for i,label in [(0,"learned"),(2,"majority")]:
        delta = net[i]-net[i+1]
        result[label] = coupled_ci(delta.reshape(len(truth)//2,-1))
    return result


def run():
    result = {"visual":{}, "calibration":{}, "experiments":{}}
    with np.load(ROOT/"policy.npz") as policy:
        result["next_diagnostic"] = [
            {bin(j)[3:]:int(np.flatnonzero(q)[0]+1) if q.any() else None
             for j,q in enumerate(rows,1)}
            for rows in policy["ask"]]
    with np.load(ROOT/"visual.npz") as v, np.load(ROOT/"estimates.npz") as f:
        for i,k in enumerate(KS):
            y = v[f"{k}_target"]
            assert (v[f"{k}_matches"].sum(-1)==k).all()
            blocks = []
            for s in range(1,4):
                key = f"{k}_{s}_"
                a = (v[key+"truth"]==y).mean()
                b = (v[key+"reverse"]==y).mean()
                blocks.append([float((v[key+"query"]>=0).mean()),float((v[key+"stop"]==y).mean()),
                               *[float(p*a+(1-p)*b) for p in (1,.9,.5,.1)]])
            result["visual"][str(k)] = np.array(blocks).mean(0).tolist()
            if k==1:
                continue
            pred = np.stack([f[str(seed)][i] for seed in range(1,6)])
            data = {}
            for n in (0,4,16,32):
                cells = []
                for p in (.9,.5,.1):
                    q = 1-p+(2*p-1)/k
                    mass = np.array([comb(n,h)*q**h*(1-q)**(n-h) for h in range(n+1)])
                    estimate = pred[:,n,:n+1].astype(float)
                    cells.append([float((estimate@mass).mean()),float((((estimate-p)**2)@mass).mean())])
                data[str(n)] = cells
            result["calibration"][str(k)] = data
    for k in KS:
        for c in (3,10):
            name = f"k{k}-c{c}"
            cell = result["experiments"][name] = {}
            with np.load(ROOT/f"{name}.npz") as a:
                truth,r = a["truth"],a["receipts"]
                verify(r,truth,a["honest"],k,np.array([-1,-1,-1,-1,3,4])[:,None,None])
                cell["candidate"] = summarize(truth,a["decisions"],r,c,k)
                if k==2:
                    rows = np.arange(len(r))!=2
                    for value in (r,a["decisions"],a["percent"]):
                        assert np.array_equal(value[rows,0],value[rows,2])
                    assert np.all(truth[0]+truth[2]==1)
            if k==1:
                continue
            with np.load(ROOT/f"outside-{name}.npz") as out:
                cell["outside"] = independent(out,k,c,False)
                with np.load(ROOT/f"timing-{name}.npz") as matched:
                    cell["timing"] = timing(out,matched,k,c)
                right = out["guesses"]==out["truth"]
                net = right - c/100*(out["receipts"]!=0).sum(-1)
                cell["inverted"] = (out["actions"]==2).mean((-2,-1)).tolist()
                cell["paired"] = dict(markov_vs_always=coupled_ci(net[6,6]-net[5,6]),
                                      markov_vs_period4=coupled_ci(net[6,6]-net[4,6]),
                                      flip_vs_once=coupled_ci(net[6,3]-net[3,3]),
                                      normal_vs_sham=coupled_ci(right[6,0].astype(float)-right[7,0]))
            with np.load(ROOT/f"observer-{name}.npz") as trial, np.load(ROOT/f"long-{name}.npz") as long:
                cell["observer"] = independent(trial,k,c,True)
                new = dict(long)
                new.update({x:trial[x] for x in ["labels","truth","coin"]})
                cell["long"] = independent(new,k,c,True)
            with np.load(ROOT/f"rates-{name}.npz") as a:
                level = np.arange(1,10)[:,None,None,None]
                honest = np.where(level<5,a["coin"]>=10-level,a["coin"]<level)
                verify(a["receipts"],a["truth"],honest,k)
                cell["rates"] = summarize(a["truth"],a["guesses"],a["receipts"],c,k)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    output = ROOT/"summary.json"
    data = run()
    if parser.parse_args().write:
        output.write_text(json.dumps(data,indent=1)+"\n")
    else:
        assert json.loads(output.read_text())==data
    print("Verified receipt contents, budgets, polarity coupling and all table scores.")
