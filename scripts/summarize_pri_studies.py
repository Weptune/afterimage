"""Reduce saved results without PyTorch. Intervals resample entire kits or entire deployment streams."""
from pathlib import Path
import json
import numpy as np

ROOT=Path("docs/evidence/pri-wm")


def load(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf8"))


def estimate(cluster_values):
    v=np.asarray(cluster_values,dtype=float)
    if v.ndim!=1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected finite values, one per independent cluster")
    rng=np.random.default_rng(4951)
    means=v[rng.integers(len(v),size=(4000,len(v)))].mean(axis=1)
    return dict(mean=float(v.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),n=len(v))


def summarize_two(d):
    # Reject missing/reordered factor cells before constructing the tensor.
    ids=np.asarray(d["rows"])[:,:5].astype(int)
    shape=(len(d["seeds"]),len(d["kit_ids"]),8,len(d["regimes"]),len(d["policies"]))
    if not np.array_equal(ids,np.indices(shape).reshape(5,-1).T):
        raise ValueError("Two-cover factorial rows do not form the full expected grid")
    vals=np.asarray(d["rows"])[:,7:].reshape(*shape,-1)
    opposing=np.array([tuple(c) in ((0,1),(1,0)) for c in d["covers"]])
    result={}
    for name,mask in (("all",np.ones(len(opposing),bool)),("seen",~opposing),("unseen",opposing)):
        result[name]={}
        selected=vals[:,mask]
        for ri,r in enumerate(d["regimes"]):
            metrics={}
            for pi,p in enumerate(d["policies"]):
                v=selected[:,:,:,ri,pi,:].mean(axis=2)
                diff=v[:,:,0]-selected[:,:,:,ri,0,0].mean(2)
                metrics[p]=dict(measures={m:estimate(v[:,:,i].mean(0)) for i,m in enumerate(d["columns"][7:])},
                                per_seed_return=v[:,:,0].mean(1).tolist(),pri_minus_return=estimate(-diff.mean(0)))
            result[name][r]=metrics
    return result


def summarize_streams(d):
    result={}
    horizon=d["length"]
    for shift in sorted({r["shift"] for r in d["rows"]}):
        group=[r for r in d["rows"] if r["shift"]==shift and r["episode"]>=0]
        result[shift]={}
        values={}
        for name in ("static","online","neural_cond","recover_only"):
            rs=sorted([r for r in group if r["policy"]==name],key=lambda r:(r["seed_idx"],r["stream"],r["episode"]))
            if len({(r["seed_idx"],r["stream"],r["episode"]) for r in rs})!=len(rs):
                raise ValueError("Duplicate deployment episode")
            values[name]={k:np.array([r[k] for r in rs]).reshape(3,-1,horizon) for k in
                          ("ret","locks","defect","reopens","reseats","travel","steps","escalated","c0_early","n_checks","unread","verified")}
            result[shift][name]={k:estimate(v.mean((0,2))) for k,v in values[name].items()}
            result[shift][name]["seed_return"]=values[name]["ret"].mean((1,2)).tolist()
            result[shift][name]["curve"]={k:v.mean((0,1)).tolist() for k,v in values[name].items() if k in ("ret","locks","unread","n_checks","c0_early")}
        result[shift]["online_minus_static"]={k:estimate((values["online"][k]-values["static"][k]).mean((0,2))) for k in values["online"]}
    return result


def summarize_indicator(d):
    out={}
    for g in ("original","move_flag","change_bezel","both"):
        rows=[r for r in d["rows"] if r[2]==g]
        ids=sorted(set(r[1] for r in rows))
        out[g]={}
        for col in range(4,7):
            by_kit=[]
            for i in ids:
                obs=np.array([r[col] for r in rows if r[1]==i])
                by_kit.append((obs==np.arange(8)%2).mean())
            out[g][d["columns"][col]]=estimate(by_kit)
        prs=np.array([r[3] for r in rows])
        reports=np.array([r[4] for r in rows])
        emp=np.stack([np.eye(3)[reports[:,y::2]].mean(1) for y in (0,1)],axis=1)
        out[g]["predicted_correct"]=float((prs[:,0,0]+prs[:,1,1]).mean()/2)
        out[g]["channel_l1"]=float(np.abs(prs-emp).sum(-1).mean())
    return out


def summarize_extra(d):
    out={}
    for regime,pols in d["kit_means"].items():
        out[regime]={}
        for name,arr in pols.items():
            v=np.array(arr)
            entry={m:estimate(v[:,:,i].mean(0)) for i,m in enumerate(d["metrics"])}
            entry["seed_return"]=v[:,:,0].mean(1).tolist()
            out[regime][name]=entry
    curve={}
    for k in (1,2,4,8,16):
        group=[d["audits"][f"k{k}_s{s}"] for s in range(3)]
        l1=[sum(cell[pose]["l1_err"]*cell["n_kits"] for cell in sm.values() for pose in ("open","closed"))/(2*len(d["kit_ids"])) for sm in group]
        curve[str(k)]=dict(group_mean_channel_l1=l1,
                           seconds=[d["files"][f"k{k}_s{s}.pt"]["seconds"] for s in range(3)],
                           params=d["files"][f"k{k}_s0.pt"]["parameters"])
    out["curve"]=curve
    return out


def make_summary():
    return dict(two_cover=summarize_two(load("pri_2cover_test")),online=summarize_streams(load("pri_online_test")),
                indicator=summarize_indicator(load("pri_indicator_test")),extra=summarize_extra(load("pri_extra_baselines_test")))


if __name__=="__main__":
    (ROOT/"study_summary.json").write_text(json.dumps(make_summary(),indent=1),encoding="utf8")
