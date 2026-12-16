"""Reconstruct faithful action traces, with separately labelled sensor frames and physical renders."""
import base64
from contextlib import ExitStack
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
from PIL import Image
import torch
from unittest.mock import patch
from verifiable_exec import pri_env as env, pri_eval as ev
from verifiable_exec import pri_online as online
from verifiable_exec import pri_compositional as bench, pri_2cover_study as two
from verifiable_exec.pri_baselines_extra import save_json
from verifiable_exec.pri_access_audit import matched_events


def encode(frame):
    f=BytesIO()
    Image.fromarray(frame).save(f,format="PNG")
    return base64.b64encode(f.getvalue()).decode("ascii")


def rollout(kit,policy,shift,fault,net,adapter=None,cam="on",paired=False):
    obs,base,neural=net
    reads=[]
    ref=ev.observer_check_reports
    def record(m,images,dev,tau):
        result=ref(m,images,dev,tau)
        reads.append(dict(frame=encode(images[0]),report=int(result[0][0,0])))
        return result
    # Replay-only common random numbers by physical event, including per-bay jolt draws.
    # Main Experiment 1 used a common sequential RNG, so these matched interventions are illustrative.
    with ExitStack() as stack:
        if paired:
            stack.enter_context(matched_events(fault))
        stack.enter_context(patch.object(ev,"observer_check_reports",record))
        initial=env.corrupt_pri_rgb(env.render_pri_rgb(kit,env.PRIState()),np.random.default_rng(fault+55555),True)
        ch=(adapter if adapter is not None else base).predict_channels(initial,torch.device("cpu"))
        row,trace=online.episode(kit,obs,base,neural,policy,shift,fault,adapter,True,cam,"actions")
    return dict(kit=kit.kit_id,seed=fault,score=row["ret"],labels=["Bay 0"],channel=[np.stack([m[0] for m in ch]).tolist()],
                access=cam,frames=[encode(env.render_pri_rgb(kit,env.PRIState()))]+[encode(im) for _,im,_ in trace],
                actions=["opening frame"]+[a for a,_,_ in trace],readings=reads[2:], # duplicated opening estimates excluded
                detail=dict(locks=row["locks"],reopens=row["reopens"],defect=row["defect"]))


def compose_replay():
    doc=json.loads((online.OUT/"pri_2cover_test.json").read_text())
    kit=bench.kits("test")[0]
    assert kit.covers==bench.OPPOSING[0]
    obs,net,direct,flat=two.frozen(two.SEEDS[0])
    rng=np.random.default_rng(kit.id*100)
    opening=bench.noisy(bench.render(kit,[-1]*4,(0,0)),rng)
    truths=(rng.random(4)<[.34,.34,0,0]).astype(int)
    chan=net(two.inputs([opening]*4),torch.tensor(two.POSES,dtype=torch.float32)).softmax(-1).detach().numpy()
    learned=np.stack([chan[0],chan[-1]],axis=1)
    outputs=[]
    for pi in (0,1):
        row=next(r for r in doc["rows"] if r[:5]==[0,0,0,0,pi])
        order=row[5:7]
        state=truths.copy()
        for i,a in enumerate(order):
            if a==bench.LOCK:
                state[i]=0
        wake=bench.noisy(bench.render(kit,state,[a!=bench.DEFER for a in order]),np.random.default_rng(kit.id*100+9000000))
        rep=two.read(obs,[wake])[0]
        mat=learned if pi==0 else np.repeat(flat[:,None],2,axis=1)
        metrics,steps=bench.execute(order,bench.REGIMES["default_cam_on"],truths,rep,mat)
        assert abs(metrics["ret"]-row[7])<1e-6
        s=[-1]*4
        pose=[False,False]
        frames=[encode(bench.render(kit,s,pose))]
        for action,i in steps:
            if action in ("seat","reseat"): s[i]=0
            if action=="restart": s=state.tolist()
            if action in ("reopen","close"): pose[i]=action=="close"
            frames.append(encode(bench.render(kit,s,pose)))
        outputs.append(dict(name=doc["policies"][pi],kit=kit.id,seed=kit.id*100,score=metrics["ret"],labels=["Cover A","Cover B"],
                            channel=mat[:2].tolist(),access="on",frames=frames,actions=["opening frame"]+[a if i is None else f"{a} bay {i}" for a,i in steps],
                            readings=[dict(frame=encode(wake),report=int(rep[0]))],detail=metrics))
    return outputs


def main():
    net=online.networks(0)
    kit=next(k for k in env.get_pri_split_kits("test") if k.sockets[0]==env.SOCKET_BRASS)
    seed=91000
    matched=[]
    for typ,name in zip(env.COVER_TYPES,["Opaque lid","Indicator lid","Window lid"]):
        k=replace(kit,cover_type=typ,indicator_pos="top" if typ==env.COVER_REVEALS else "none",unfamiliar_indicator=False)
        matched.append(dict(name=name,**rollout(k,"static","clean",seed,net,paired=True)))
    k=replace(kit,cover_type=env.COVER_REVEALS,indicator_pos="top",unfamiliar_indicator=False)
    camera=[dict(name="Camera "+c,**rollout(k,"static","clean",seed,net,cam=c,paired=True)) for c in ("on","off")]
    drift=[]
    for shift in ("bay0_smudge_ood","cover_reveals_unfam"):
        adapter=online.OnlineChannel(net[1])
        # Stream 0, last reveal kit within the first 24 deployment episodes.
        chosen=max(e for e in range(24) if online.kit_at(e+4,"test",shift).cover_type==env.COVER_REVEALS)
        for ep in range(-4,chosen):
            active=shift if ep>=0 else "clean"
            k=online.kit_at(ep+4,"test",active)
            online.episode(k,*net,"online",active,k.kit_id*100+7,adapter)
        k=online.kit_at(chosen+4,"test",shift)
        for policy in ("static","online"):
            run=rollout(k,policy,shift,k.kit_id*100+7,net,adapter if policy=="online" else None)
            drift.append(dict(name=("Smudge" if shift.startswith("bay0") else "Unfamiliar flag")+" / "+policy,**run))
    cases=[dict(name="Change the lid",description="One chassis, one fault schedule, three replacement covers. These replay interventions hold the socket material and fault draws fixed.",runs=matched),
           dict(name="Disconnect the camera",description="The command log stays available in both runs. Only wake-camera access changes.",runs=camera),
           dict(name="Two covers on one chassis",description="First held-out opposing cover pair, seed 6111, trial 0. Each replay is checked against its saved return.",runs=compose_replay()),
           dict(name="An observer under drift",description="Static and online controllers on the same late-stream kit. An unchanged choice is a measured outcome.",runs=drift)]
    save_json(online.OUT/"pri_showcase_replays.json",dict(cases=cases))
    arrays={}
    for ci,case in enumerate(cases):
        for ri,run in enumerate(case["runs"]):
            arrays[f"case{ci}_run{ri}"]=np.stack([np.array(Image.open(BytesIO(base64.b64decode(f)))) for f in run["frames"]])
    np.savez_compressed(online.OUT/"pri_showcase_replays.npz",**arrays)


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
