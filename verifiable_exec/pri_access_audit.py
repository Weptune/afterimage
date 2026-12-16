"""Camera x log follow-up, with independent fault draws keyed by action and bay."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
from verifiable_exec import pri_env as env
from verifiable_exec.pri_online import OUT, episode, networks
from verifiable_exec.pri_baselines_extra import save_json


@contextmanager
def matched_events(seed):
    step0,jolt0=env.pri_step,env.pri_apply_interruption_jolt
    counts={}
    def step(kit,state,action,econ,rng):
        counts[action]=counts.get(action,0)+1
        draw=np.random.default_rng([seed,action,counts[action]])
        return step0(kit,state,action,econ,draw)
    def jolt(kit,state,rng,log_mode,post_close_jolt):
        after=jolt0(kit,state,np.random.default_rng(1),log_mode,False)
        if post_close_jolt:
            for i in range(3):
                if after.bay_status[i]!=env.EMPTY and not after.bay_locked[i]:
                    draw=np.random.default_rng([seed,300,i]).random()
                    after.bay_status[i]=env.JAMMED if draw<env.P_JAM_BY_SOCKET[kit.sockets[i]] else env.SEATED
        return after
    with patch.object(env,"pri_step",step),patch.object(env,"pri_apply_interruption_jolt",jolt):
        yield


def main():
    path=OUT/"pri_access_factorial.json"
    if path.exists():
        raise FileExistsError(path)
    rows=[]
    for si in range(3):
        nets=networks(si)
        for kid in range(90000,90072):
            kit=env.generate_pri_kit(kid,"test")
            for trial in range(3):
                seed=kid*100+trial
                for cam in ("on","off"):
                    for log in ("actions","none"):
                        with matched_events(seed):
                            row,_=episode(kit,*nets,"static","clean",seed,camera=cam,log=log)
                        rows.append([si,kid,trial,cam,log,*[row[k] for k in ("ret","defect","locks","reopens","c0_early")]])
    save_json(path,dict(columns=["seed","kit","trial","camera","log","ret","defect","locks","reopens","early"],rows=rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
