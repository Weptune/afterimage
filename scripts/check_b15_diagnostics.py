"""Recompute B1.5 diagnostics with NumPy only. Run at repo root."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path("runs/gate-b15/dev")
OUT = ROOT.parent / "diagnostics"
GRID = np.arange(-125,126,5)
AIM = GRID[1::2]
ORDER = np.lexsort((AIM, abs(AIM)))
SWAPS = {"geometry":[2,3,0,1], "push":[1,0,3,2]}


def utility(p):
    return (p[..., :-2:2]+p[..., 1::2]+p[..., 2::2])/3


def choose(p):
    return ORDER[np.argmax(utility(p)[..., ORDER], axis=-1)]


def success(p,truth):
    return float(np.take_along_axis(utility(truth), choose(p)[...,None], axis=-1).mean())


def diff(x,y):
    return float(np.mean(np.abs(x-y)))


def position_check(families):
    r = np.load(OUT/"ruler.npz")
    starts = np.array([[(p[1]-m["layout"]["home_xy"][1])*1000 for p in m["starts"]]
                       for m in families])[:,:,None]
    hidden = np.array([m["hidden_xy"] for m in families])[:,:,1].reshape(-1,2,2)*1000
    out = dict(geometry_separation_mm=diff(hidden[:,0],hidden[:,1]),
               push_separation_mm=diff(hidden[:,:,0],hidden[:,:,1]),
               central_stops_under_30mm=int((abs(hidden)<30).sum()))
    for key in ("dino","projected","initial_slots","imagined_slots","observed_slots"):
        out[key] = {}
        for j,light in enumerate(("same","brighter")):
            idx = r[key][:,j]
            estimated = r["offsets_mm"][idx]
            stop = np.take_along_axis(r["stop_y_mm"][:,j],idx,axis=1)
            out[key][light] = dict(start_mae_mm=diff(estimated,starts),
                                  both_ordered=int((estimated[:,1]>estimated[:,0]).sum()),
                                  lookup_stop_mae_mm=diff(stop,hidden))
    return out


def main():
    meta = json.loads((ROOT/"dataset.json").read_text())
    inputs = json.loads((OUT/"inputs.json").read_text())
    traces = json.loads((OUT/"trace.json").read_text())
    prior = json.loads((ROOT/"summary.json").read_text())["methods"]
    assert inputs["dataset"] == hashlib.sha256((ROOT/"dataset.json").read_bytes()).hexdigest()
    truth = np.load(ROOT/"truth.npz")["rows"]
    e, hit = truth[...,1],truth[...,0].astype(bool)
    h = np.load(OUT/"oracle_heads.npz")
    summary = {"positions":position_check(meta["families"]), "training":inputs["training"],
               "oracle":{}, "rollouts":{}, "writer":{}}
    for name in h.files:
        raw = h[name]
        assert raw.shape==truth.shape and np.isfinite(raw).all()
        p = 1/(1+np.exp(-raw[...,0]))
        summary["oracle"][name] = dict(success=success(p,e),
            recall=float((p[e==1]>=.5).mean()), false_positive=float((p[e==0]>=.5).mean()),
            glancing_false_exit=float((p[hit & (e==0)]>=.5).mean()),
            xy_mae_m=diff(raw[...,2:][e==1],truth[...,2:][e==1]))
    band = (abs(GRID)>=56.5)&(abs(GRID)<=79.5)
    rule = np.array([-1,1,-1,1])[None,:,None]*GRID[None,None,:]>0
    summary["lane_agreement"] = {"n":int(e[...,band].size),
        "actual":int((rule[...,band]==e[...,band]).sum())}
    for model in ("persistent_mem","dense_mem"):
        for mode in ("imagined","observed"):
            tag = model+"_"+mode
            a = np.load(OUT/(tag+".npz"))
            stats = traces[tag]
            p = a["pred"][...,0]
            scores = a["logit"]
            contact = a["pred"][...,1]
            np.testing.assert_allclose(a["pred"],np.load(ROOT/"predictions"/(model+".npz"))[mode],atol=1e-6,rtol=0)
            np.testing.assert_allclose(p,1/(1+np.exp(-scores)),atol=1e-6)
            np.testing.assert_array_equal(a["slots_cut"],a["slots_delay" if mode=="imagined" else "slots_start"])
            assert abs(success(p,e)-prior[model+"/"+mode]["success"])<1e-6
            entry = {"success":success(p,e),"mean_exit_contact_difference":diff(p,contact),
                     "binary_disagreements":int(((p>=.5)!=(contact>=.5)).sum()),
                     "frozen_probe":success(a["pred"][...,4],e),
                     "lane_agreement":int(((p[...,band]>=.5)==rule[...,band]).sum()),
                     "max_silent_slot_change":stats["max_delay_change"]}
            for key,ix in SWAPS.items():
                v = a[key+"_pred"][...,0]
                delta = a[key+"_logit"]
                entry[key] = dict(true_exit_shift=diff(e,e[:,ix]),natural_score_shift=diff(p,p[:,ix]),
                     slot_swap_shift=diff(p,v),slot_swap_logit_shift=diff(scores,delta),
                     natural_logit_shift=diff(scores,scores[:,ix]),swap_to_donor_distance=diff(v,p[:,ix]),
                     changed_decisions=int((choose(v)!=choose(p)).sum()),swap_success=success(v,e),
                     donor_success=success(v,e[:,ix]))
            summary["rollouts"][tag]=entry
    a = np.load(OUT/"persistent_mem_imagined.npz")
    p = a["pred"][...,0]
    for key,w in np.load(OUT/"writer.npz").items():
        assert np.isfinite(w).all()
        summary["writer"][key]=dict(score_shift=diff(p,w), distance_to_other_push=diff(p[:,SWAPS["push"]],w),
                                    changed_decisions=int((choose(w)!=choose(p)).sum()))
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Recomputed all frozen diagnostics and verified rollout parity.")
    print(summary["writer"])
    print(summary["rollouts"]["persistent_mem_imagined"])


if __name__ == "__main__":
    main()
