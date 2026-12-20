"""Recheck each successful launch around its nominal settings and export example poses."""
import json
import mujoco as mj
import numpy as np
from probe import ROOT, STATE, STEPS, initial, score, search


def main():
    m = mj.MjModel.from_xml_path(str(ROOT/"blocks.xml"))
    s,a = np.meshgrid(np.linspace(1,6,32),np.linspace(-10,10,33))
    s,a = s.ravel(),a.ravel()
    result,_ = search(m,initial(m,s,a),4)
    hits = np.flatnonzero(result.all(1))
    ds,da = np.meshgrid(np.linspace(.97,1.03,9),np.linspace(-1,1,9))
    def neighborhood(ids):
        inputs = initial(m,(s[ids,None]*ds.ravel()).ravel(),(a[ids,None]+da.ravel()).ravel())
        trials,_ = search(m,inputs,4)
        return trials.all(1).reshape(len(ids),-1).sum(1)
    counts = dict(zip(hits,neighborhood(hits)))
    gentle = min(hits,key=lambda i:(s[i],abs(a[i])))
    best = min(hits,key=lambda i:(-counts[i],s[i],abs(a[i])))
    fail = min(np.flatnonzero(result[:,0] & ~result[:,1]), key=lambda i:(abs(a[i]),s[i]))
    counts[fail] = neighborhood([fail])[0]
    choices = []
    for k in (gentle,best,fail):
        data = mj.MjData(m)
        start = initial(m,s[[k]],a[[k]])
        mj.mj_setState(m,data,start[0],STATE)
        trace = np.zeros((1,STEPS,start.shape[1]))
        for j in range(STEPS):
            mj.mj_step(m,data)
            mj.mj_getState(m,data,trace[0,j],STATE)
        np.testing.assert_array_equal(np.stack(score(trace),axis=1)[0],result[k])
        poses = np.vstack((start[0,1:29],trace[0,3::4,1:29]))
        choices.append(dict(speed=float(s[k]),angle=float(a[k]),passes=int(counts[k]),
                            success=bool(result[k].all()),poses=poses.round(5).tolist()))
    print([{k:v for k,v in c.items() if k!="poses"} for c in choices])
    (ROOT/"replays.json").write_text(json.dumps(choices,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
