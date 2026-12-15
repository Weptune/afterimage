"""Reconstruct outcome counts, check policy replay and score. NumPy only."""
from functools import lru_cache
import json
import sys
import numpy as np
from scripts.check_visual_diagnostic import ROOT, audit, score, aggregate


def load(name):
    with np.load(ROOT/(name+".npz")) as f:
        return dict(f)


def validate_fit(train,fit):
    o = fit["order"]
    assert np.all(np.sort(o,axis=1)==np.arange(8))
    ordered = np.take_along_axis(train["reply"],o,axis=1)
    key = np.packbits(ordered,axis=1,bitorder="little")[:,0]
    target = np.where(o==train["truth"][:,None])[1]
    counts = np.zeros((256,8),int)
    np.add.at(counts,(key,target),1)
    np.testing.assert_array_equal(counts,fit["count"])
    return counts


def independent_policy(count):
    # Recursive search over compatible training cases in a different representation.
    state,target = np.where(count)
    weights = count[state,target]
    @lru_cache(None)
    def value(mask,lit):
        valid = (state&mask)==lit
        mass = np.bincount(target[valid],weights=weights[valid],minlength=8)
        if not valid.any():
            return 0.,8,int(count.sum(0).argmax())
        best,action = mass.max(),8
        if mask.bit_count()<4:
            for j in range(8):
                bit = 1<<j
                if mask&bit:
                    continue
                nxt = mask|bit
                score = value(nxt,lit)[0]+value(nxt,lit|bit)[0]-.03*mass.sum()
                if score>best+1.e-7:
                    best,action = score,j
        return best,action,int(mass.argmax())
    return value


def validate_schedule(a,d,count):
    # Check every scheduled action against the empirical search up to numerical ties.
    val = independent_policy(count)
    ids,q = a["order"],a["query"][4]
    assert np.all(np.sort(ids,axis=1)==np.arange(8))
    inv = ids.argsort(1)
    row = np.arange(len(q))[:,None]
    lamp = np.take_along_axis(d["reply"],ids[:,None,:],axis=2)
    lit = (lamp*(2**np.arange(8))).sum(2)
    mask = np.zeros_like(lit)
    for t in range(4):
        query = np.pad(inv,((0,0),(0,1)),constant_values=8)[row,q[:,:,t]]
        for key in np.unique(mask*256+(mask&lit)):
            m,h = divmod(int(key),256)
            rows = (mask==m)&((mask&lit)==h)
            v,_,_ = val(m,h)
            bits = (np.arange(256)&m)==h
            weight = count[bits].sum()
            for act in np.unique(query[rows]):
                if act==8:
                    check = count[bits].sum(0).max()
                else:
                    bit = 1<<int(act)
                    check = val(m|bit,h)[0]+val(m|bit,h|bit)[0]-.03*weight
                assert abs(check-v)<1.e-6
        mask |= (1<<query)&255
    # Recompute every crossed schedule, including actual decisions on the diagonal.
    for m in np.unique(mask):
        answer = np.array([val(int(m),int(m&k))[2] for k in range(256)])
        b,w = np.where(mask==m)
        guess = ids[b[:,None],answer[lit[b]]]
        np.testing.assert_array_equal(guess,a["replay"][b,w])


def run():
    train = load("joint-training")
    output = {}
    for name in ("original","fresh","repaint"):
        d = load("fresh" if name=="fresh" else "boards")
        matches = audit(d)
        color = d["trim"] if name!="repaint" else load("paint")["paint"]
        same = color[:,None,:]==color[:,:,None]
        usable = (~matches[:,None,:])&(~matches[:,:,None])&~np.eye(8,dtype=bool)
        all_values = []
        for seed in (1,2,3):
            f = load(f"effects-{name}-{seed}")
            effect = np.abs(f["effect"])
            by_group = [effect[usable&(same==j)].mean() for j in (True,False)]
            vals = []
            for link in (0,1):
                fit = load(f"fit-{seed}-{link}")
                count = validate_fit(train,fit)
                a = load(f"joint-{name}-{seed}-{link}")
                # The sort uses forecasts alone.
                for b,ids in enumerate(a["order"]):
                    key = np.rint(2*f["prior"][b])
                    for j,idx in enumerate(ids):
                        left = ids[j:]
                        def rank(i):
                            deps = [round(2*float(effect[b,x,i])) for x in ids[:j][::-1]] if link else []
                            return (key[i],*deps,-int(i))
                        assert max(left,key=rank)==idx
                validate_schedule(a,d,count)
                s,v,paired = score(d,a,matches)
                if name!="repaint" and link:
                    clean = np.arange(0,32,8)
                    assert len(paired)==4*len(matches) and (paired[:,3]==3).all()
                    assert (paired[:,4:]==[0,1,1,1]).all()
                    assert (a["query"][4][:,clean,3]==8).all()
                    assert np.all(a["confidence"][4]==1.)
                    assert np.allclose(s["by_fault"],[1,1,1,1,0,0,0,0])
                s.update(effect=by_group,outcomes=int((count>0).sum()))
                output[f"{name}-{seed}-{link}"] = s
                vals.append(v)
            all_values.append(vals[1]-vals[0])
        output[name+"-link_gain"] = aggregate(all_values)
        print(name,output[name+"-link_gain"][:,0],flush=True)
    return json.loads(json.dumps(output,default=lambda a:a.tolist()))


if __name__=="__main__":
    result = run()
    path = ROOT/"joint-summary.json"
    if "--write" in sys.argv:
        path.write_text(json.dumps(result,indent=2)+"\n")
    else:
        assert result==json.loads(path.read_text())
