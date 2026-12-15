"""NumPy-only score reconstruction from paid histories. Run with assertions enabled."""
import json
import argparse
from pathlib import Path
import numpy as np

ROOT = Path("docs/evidence/visual-diagnostic")
WEIGHT = np.tile([.6,2/15,2/15,2/15,0,0,0,0],4)/4
CLEAN = np.arange(0,32,8)
FEE = .03


def audit(d):
    n = len(d["raw"])
    assert d["raw"].shape==(n,36,36,3)
    # Independently recover sign matches and trim identities from the unlit pixels.
    img = d["raw"].reshape(n,3,12,3,12,3).transpose(0,1,3,2,4,5).reshape(n,9,12,12,3)
    signs = img[:,:,4,1:10,0]>128
    matches = (signs[:,1:]==signs[:,:1]).all(-1)
    np.testing.assert_array_equal(matches,(np.arange(8)==d["pair"][:,:,None]).any(1))
    palette = np.array([[33,160,212],[226,120,44],[146,96,196]])
    np.testing.assert_array_equal(palette[d["trim"]],img[:,1:,0,2])
    assert np.all(img[:,:,10,4]==[46,60,74])
    for group in range(3):
        assert (((d["trim"]==group)&~matches).sum(1)==2).all()
    for i,(who,polarity,fault) in enumerate(d["config"]):
        assert (who,polarity,fault)==(i//16,i//8%2,[0,1,2,4,7,6,5,3][i%8])
        target = d["pair"][:,who]
        np.testing.assert_array_equal(target,d["truth"][:,i])
        yes = np.arange(8)==target[:,None]
        bad = (~matches)&((2**d["trim"]&fault)>0)
        np.testing.assert_array_equal((yes!=bad)!=bool(polarity),d["reply"][:,i])
        np.testing.assert_array_equal(d["reply"][:,i],d["reply"][:,i^28])
    return matches


def score(d,a,match):
    n = len(match)
    y,q,conf = a["guess"],a["query"],a["confidence"]
    assert q.shape==(7,n,32,4) and y.shape==conf.shape==(7,n,32)
    assert (q<=8).all() and (y<8).all() and ((conf>=.125)&(conf<=1)).all()
    assert not ((q[...,:-1]==8)&(q[...,1:]<8)).any()
    assert ((q[...,None]==np.arange(8)).sum(-2)<=1).all()
    paid = (q<8).sum(-1)
    assert (paid<=np.array([0,1,2,3,4,4,2])[:,None,None]).all()
    good = y==d["truth"]
    # With identical public history, a deterministic strategy has the same next move.
    row = np.arange(n)[:,None]
    world = np.arange(32)
    for i in range(7):
        history = np.zeros((n,32),int)
        for step in range(5):
            action = q[i,...,step] if step<4 else y[i]
            perm = history.argsort(axis=1)
            same = np.diff(history[row,perm])==0
            assert np.all(np.diff(action[row,perm])[same]==0)
            if step<4:
                seen = d["reply"][row,world,action.clip(max=7)]
                history = history*18+np.where(action<8,1+action*2+seen,0)
    np.testing.assert_array_equal(good[4],~good[4,:,world^28].T)
    r = a["replay"]
    np.testing.assert_array_equal(r[:,world,world],y[4])
    schedule = ((r==d["truth"][:,None,:])@WEIGHT)@WEIGHT
    exact = good@WEIGHT
    spend = paid@WEIGHT
    net = exact-FEE*spend
    queries = q[4]
    controls = (~match[row[:,:,None],queries.clip(max=7)])&(queries<8)
    colors = d["trim"][row[:,:,None],queries.clip(max=7)]
    distinct = np.stack([(controls&(colors==g)).any(-1) for g in range(3)],-1).sum(-1)
    # Find two distinct first controls on the no-local-fault path. Introduce
    # a fault on just the second, so decisions through that purchase must match.
    events = []
    for j in range(n):
        for base in CLEAN:
            idx = np.flatnonzero(controls[j,base])
            if len(idx)<2 or idx[1]>=3:
                continue
            c1,c2 = colors[j,base,idx[:2]]
            if c1==c2:
                continue
            other = base+1+c2
            t = idx[1]+1
            assert (queries[j,base,:t]==queries[j,other,:t]).all()
            events.append([j,base,other,t,distinct[j,base]==3,distinct[j,other]==3,
                           good[4,j,base],good[4,j,other]])
    rows = np.array(events).reshape(-1,8)
    summary = dict(accuracy=exact.mean(1),paid=spend.mean(1),net=net.mean(1),
        first_control=controls[...,0].mean(),any_control=(controls.any(-1)@WEIGHT).mean(),
        diverse=((distinct>=2)@WEIGHT).mean(),three=((distinct==3)@WEIGHT).mean(),
        by_fault=good[4].mean(0).reshape(4,8).mean(0),
        confidence=conf[4].mean(0).reshape(4,8).mean(0),
        open_loop=schedule.mean(),timing_gain=(exact[4]-schedule).mean(),
        eligible=len(rows),paired_counts=rows[:,4:].sum(0))
    return summary, np.stack([exact[4],net[4],exact[4]-schedule,net[4]-net[2]],1),rows


def aggregate(board_scores):
    values = np.mean(board_scores,0)
    rng = np.random.default_rng(9664)
    samples = rng.integers(len(values),size=(5000,len(values)))
    return np.vstack([values.mean(0),np.quantile(values[samples].mean(1),[.025,.975],axis=0)])


def run(tags):
    with np.load(ROOT/"boards.npz") as f:
        d = dict(f)
    matches = audit(d)
    scores,blocks = {},{}
    for tag in tags:
        with np.load(ROOT/f"run-{tag}.npz") as f:
            s,v,events = score(d,dict(f),matches)
        scores[tag],blocks[tag] = s,v
        print(tag,"exact, net, replay gap",np.round(v.mean(0),5),"first",s["first_control"],
              "paired",s["eligible"],s["paired_counts"],flush=True)
    if all("skip-"+str(i) in tags for i in (1,2,3)):
        with np.load(ROOT/"paint.npz") as f:
            palette = np.array([[33,160,212],[226,120,44],[146,96,196]])
            rgb = f["raw"].reshape(-1,3,12,3,12,3).transpose(0,1,3,2,4,5)
            np.testing.assert_array_equal(rgb.reshape(-1,9,12,12,3)[:,1:,0,3],palette[f["paint"]])
            idx = np.arange(len(matches))[:,None]
            np.testing.assert_array_equal(f["paint"][idx,d["pair"]],d["trim"][idx,d["pair"]])
            np.testing.assert_array_equal(np.sort(f["paint"],axis=1),np.sort(d["trim"],axis=1))
            def unpaint(x):
                tile = x.copy().reshape(n,3,12,3,12,3)
                tile[:,:,0:2,:,1:11] = 0
                tile[:,:,2:11,:,[0,11]] = 0
                return tile
            n = len(matches)
            np.testing.assert_array_equal(unpaint(f["raw"]),unpaint(d["raw"]))
        for seed in (1,2,3):
            tag = "skip-"+str(seed)
            with np.load(ROOT/f"paint-{tag}.npz") as f:
                s,v,_ = score(d,dict(f),matches)
                scores["paint-"+tag] = s
                blocks["paint-"+tag] = v
        scores["repaint_drop"] = aggregate([blocks["skip-"+str(i)]-blocks["paint-skip-"+str(i)] for i in (1,2,3)])
    for prefix in ("","pair-","skip-","paint-skip-"):
        names = [prefix+str(i) for i in (1,2,3)]
        if all(name in blocks for name in names):
            scores[prefix+"aggregate"] = aggregate([blocks[name] for name in names])
    return json.loads(json.dumps(scores,default=lambda a:a.tolist()))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tags",nargs="*")
    ap.add_argument("--write",action="store_true")
    args = ap.parse_args()
    data = run(args.tags or ["1","2","3","pair-1","pair-2","pair-3","skip-1","skip-2","skip-3"])
    path = ROOT/"summary.json"
    if args.write:
        assert not args.tags
        path.write_text(json.dumps(data,indent=2)+"\n")
    elif not args.tags:
        assert json.loads(path.read_text())==data
