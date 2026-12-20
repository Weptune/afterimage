"""Post-score diagnostics on the two new laws. No fitting or action selection."""
import json

import numpy as np

from .analyze_hidden import ROOT, PRED
from .build_hidden import read
from .hidden_physics import bounds


def run():
    results = {}
    for factor in ("dry","curl"):
        key = "test/new_law/"+factor
        d, t = read(ROOT,key,"inputs"), read(ROOT,key,"truth")
        start = d["bodies"][:,0,:2]
        action = d["actions"]
        unit = action/np.linalg.norm(action,axis=-1,keepdims=True)
        twin = t["twin"]
        first = np.arange(len(twin))<twin
        xy = t["target"]
        if factor=="curl":
            # Restrict to launches whose maximum possible 150 ms travel
            # cannot reach any rail. Unit mass, speed never increases.
            lo,hi = bounds(d["bodies"])
            clearance = np.minimum(start-lo,hi-start).min(1)
            safe = np.linalg.norm(action,axis=-1)*.15 < clearance[:,None]
            def turn(p):
                v = p[...,2,:]-start[:,None]
                return unit[...,0]*v[...,1]-unit[...,1]*v[...,0]
            actual = turn(xy)
            np.testing.assert_array_equal(np.sign(actual[safe]),np.broadcast_to(
                np.sign(t["params"][:,4,None]),safe.shape)[safe])
            valid = safe[first]
            truth_diff = (actual[first]-actual[twin[first]])[valid]
            result = dict(paired_launches=int(valid.sum()),true_separation_mm=float(
                np.mean(abs(truth_diff))*1000),methods={})
        else:
            def speed(p):
                return np.linalg.norm(np.diff(p[...,-4:,:],axis=-2),axis=-1).mean(-1)/.05
            actual = speed(xy)
            stopped = actual<1e-5
            result = dict(stopped=int(stopped.sum()),total=int(stopped.size),methods={})
        with np.load(PRED/(key+".npz")) as f:
            for k in f.files:
                p = f[k]
                if p.ndim==4:
                    p = p[None]
                if factor=="curl":
                    y = turn(p)
                    delta = (y[:,first]-y[:,twin[first]])[:,valid]
                    aligned = delta*np.sign(truth_diff)
                    result["methods"][k] = dict(
                        sign_accuracy=float((np.sign(y[:,safe])==np.sign(actual[safe])).mean()),
                        paired_order_half_credit_ties=float(((aligned>0)+.5*(aligned==0)).mean()),
                        signed_separation_mm=float(aligned.mean()*1000))
                else:
                    y = speed(p)
                    result["methods"][k] = dict(mae_m_s=float(np.mean(abs(y-actual))),
                        mean_predicted_speed_when_stopped=float(y[:,stopped].mean()),
                        fraction_below_01_when_stopped=float((y[:,stopped]<.1).mean()))
        results[factor] = result
    (PRED/"diagnostics.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    run()
