"""Prospective, prequential camera drift study. Updates use only past deployment observations."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np
import torch
from verifiable_exec import pri_eval as ev, pri_env as env, pri_models as models
from verifiable_exec.pri_baselines_extra import digest, load_net, save_json

OUT = models.PRI_OUT
SHIFTS = ("clean","cover_reveals_unfam","heavy_noise","dim_ood","bay0_smudge_ood")
POLICIES = ("static","online","neural_cond","recover_only")
ALPHA = 4.
STARTS = {"train":83000,"val":84000,"test":85000}
LENGTH = 24


class OnlineChannel:
    """Separate the marginal availability of a reading from class-conditional report errors.

    Missingness counts have no truth labels. Use a shared excess erasure probability for
    the two rows. Verified pairs alone update their conditional readable confusion counts.
    This assumption cannot diagnose confident label swaps from unread frequency.
    """
    def __init__(self, base, alpha=ALPHA):
        self.base = base
        self.alpha = alpha
        self.n = np.zeros(2)
        self.expected = np.zeros(2)
        self.missing = np.zeros(2)
        self.labelled = np.zeros((2,2,2))

    def predict_channels(self, im, device):
        result = [m.copy() for m in self.base.predict_channels(im,device)]
        for pose, mat in enumerate(result):
            den = self.alpha+self.n[pose]-self.expected[pose]
            erase = np.clip((self.missing[pose]-self.expected[pose])/den,0.,1.)
            for y,row in enumerate(mat[0]):
                readable = max(1e-10,float(row[:2].sum()))
                counts = self.alpha*row[:2]/readable+self.labelled[pose,y]
                updated = readable*(1-erase)
                row[:2] = updated*counts/counts.sum()
                row[2] = 1-updated
        return tuple(result)

    def update(self, checks, labels):
        for pose,report,prior_u in checks:
            self.n[pose]+=1
            self.missing[pose]+=int(report==models.REP_UNREAD)
            self.expected[pose]+=prior_u
        for pose,report,truth in labels:
            if report!=models.REP_UNREAD:
                self.labelled[pose,truth,report]+=1


def kit_at(index, split, shift):
    # Same underlying chassis across arms. In the unfamiliar arm only the reveal lid is replaced.
    kit_id = STARTS[split]+index
    kit = env.generate_pri_kit(kit_id,"train",force_cover_type=env.COVER_TYPES[index%3],force_bay0_socket=env.SOCKET_BRASS)
    if shift=="cover_reveals_unfam" and kit.cover_type==env.COVER_REVEALS:
        kit = replace(kit,unfamiliar_indicator=True,indicator_pos="bottom" if kit.indicator_pos=="top" else "left")
    return kit


def shift_rgb(im, shift, kit, rng):
    if shift=="heavy_noise":
        return np.clip(im.astype(float)+rng.normal(0,28,im.shape),0,255).astype(np.uint8)
    if shift=="dim_ood":
        return np.maximum(im.astype(int)-40,0).astype(np.uint8)
    if shift=="bay0_smudge_ood":
        im=im.copy()
        x,y=kit.bay_centers[0]
        im[y-17:y+18,x-17:x+18]=[42,39,34]
    return im


def episode(kit, obs, base, neural, policy, shift, ep_seed, online=None, capture=False,
            camera="on", log="actions"):
    """Instrument the frozen rollout. No instrumented ground truth is available to the policy.
    Only a paid reopen exposes tactile ground truth of the previously closed bay to the updater.
    """
    device=torch.device("cpu")
    rng=np.random.default_rng(ep_seed+700013)
    event={"post":False,"state":env.PRIState(),"latest":None}
    checks, labels, trace = [],[],[]
    ref_report=ev.observer_check_reports
    ref_corrupt=ev.corrupt_pri_rgb
    checknet = online if policy=="online" else base
    # Expected unread probability for the current kit under the unadapted channel.
    opening_rng=np.random.default_rng(ep_seed+55555)
    opening=ref_corrupt(env.render_pri_rgb(kit,env.PRIState()),opening_rng,True)
    original=base.predict_channels(opening,device)
    risk=float(ref_report(obs,opening[None],device,.78)[2][0,0])

    def corrupt(im,cam_rng,noisy):
        im=ref_corrupt(im,cam_rng,noisy)
        return shift_rgb(im,shift,kit,rng) if event["post"] else im

    def reports(model,images,dev,tau):
        out=ref_report(model,images,dev,tau)
        if event["post"]:
            s=event["state"]
            if s.bay_status[0]!=env.EMPTY and not s.bay_locked[0]:
                pose=int(s.cover_closed)
                report=int(out[0][0,0])
                event["latest"]=(pose,report)
                m=original[pose][0]
                checks.append((pose,report,float((1-risk)*m[0,2]+risk*m[1,2])))
        return out

    def step(k,s,a,e,physical_rng):
        if event["post"] and a==env.ACT_REOPEN_C0 and event["latest"] is not None:
            pose,report=event["latest"]
            if pose==1 and s.bay_status[0]!=env.EMPTY:
                labels.append((pose,report,int(s.bay_status[0]==env.JAMMED)))
        after,r,info=env.pri_step(k,s,a,e,physical_rng)
        if a in (0,3,6):
            event["latest"]=None
        event["state"]=after
        if capture:
            trace.append((env.PRI_ACTION_NAMES[a],env.render_pri_rgb(k,after),float(r)))
        return after,r,info

    def jolt(k,s,physical_rng,**kw):
        after=env.pri_apply_interruption_jolt(k,s,physical_rng,**kw)
        event.update(post=True,state=after,latest=None)
        if capture:
            trace.append(("restart",env.render_pri_rgb(k,after),0.))
        return after

    with ExitStack() as stack:
        for name,fn in (("pri_step",step),("pri_apply_interruption_jolt",jolt),("corrupt_pri_rgb",corrupt),("observer_check_reports",reports)):
            stack.enter_context(patch.object(ev,name,fn))
        args=(env.ECON_DEFAULT,1.,camera,True,log)
        if policy=="neural_cond":
            row=ev.run_neural_baseline_episode(kit,obs,neural,*args,device,ep_seed)
        else:
            mode="recover_only" if policy=="recover_only" else "pri_wm"
            row=ev.run_pri_planner_episode(kit,obs,checknet,None,mode,*args,.78,device,ep_seed)
    if online is not None and policy=="online":
        online.update(checks,labels)
    row.update(n_checks=len(checks), unread=sum(r==2 for _,r,_ in checks),
               verified=len(labels), checks=checks, labels=labels)
    return row,trace


def networks(si):
    device=torch.device("cpu")
    return (load_net(models.PRIObserverCNN(),models.PRI_MODELS/f"pri_observer_s{5101+si}.pt",device),
            load_net(models.PRICheckModel(),models.PRI_MODELS/f"pri_check_s{5201+si}.pt",device),
            load_net(models.MatchedNeuralBaseline(use_cond=True),models.PRI_MODELS/f"neural_cond_s{5401+si}.pt",device))


def run(split):
    path=OUT/f"pri_online_{split}.json"
    if path.exists():
        raise FileExistsError(path)
    lock={p.name:digest(p) for p in sorted(models.PRI_MODELS.glob("*"))}
    lock["pri_online.py"]=digest(Path(__file__))
    if split=="test":
        assert json.loads((OUT/"pri_online_val.json").read_text())["lock"]==lock
    rows=[]
    for si in range(3):
        obs,base,neural=networks(si)
        for stream in range(2 if split=="val" else 3):
            for shift in SHIFTS:
                adapter=OnlineChannel(base)
                # No shift label or onset signal is passed to the adapter.
                for ep in range(-4,LENGTH):
                    index = stream*28+ep+4
                    active="clean" if ep<0 else shift
                    kit=kit_at(index,split,active)
                    seed=kit.kit_id*100+7
                    for policy in POLICIES:
                        row,_=episode(kit,obs,base,neural,policy,active,seed,adapter)
                        rows.append(dict(seed_idx=si,stream=stream,episode=ep,shift=shift,
                                         kit=kit.kit_id,policy=policy,**row))
            print(split,si,stream,flush=True)
    save_json(path,dict(split=split,alpha=ALPHA,length=LENGTH,lock=lock,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["val","test"])
    torch.set_num_threads(1)
    run(p.parse_args().split)

