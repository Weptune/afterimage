"""Exact enumeration for one recovery decision following at most one reboot and one reading."""
import json
from pathlib import Path
import numpy as np


def order_losses(channels, cfg, p, hazard, logged=False):
    """Return Bayes risk and the report-indexed recovery decision for each work order."""
    defect,reopen,lock,camera=cfg
    prior=np.array([1-p,p])
    policies=[]
    costs=[]
    for deferred in (False,True):
        channel=channels[0 if deferred else 1] if camera else np.array([[0,0,1],[0,0,1]])
        # A valid clear pre-cut record is an explicit intervention in this reduced model.
        prior_used=np.array([1.,0.]) if logged else prior
        fix=1.4+(0 if deferred else reopen+.6)
        joint=(prior_used[:,None]*channel).T
        costs_by_report=joint @ np.array([[0.,fix],[defect,fix]])
        actions=costs_by_report.argmin(-1)
        policies.append(actions)
        costs.append(.55*deferred+hazard*costs_by_report.min(-1).sum())
    return np.array(costs+[lock]),policies


def compare(actual,forecast,cfg,p,hazard,logged=False):
    true_loss,_=order_losses(actual,cfg,p,hazard,logged)
    estimated,policy=order_losses(forecast,cfg,p,hazard,logged)
    chosen=estimated.argmin()
    incurred=true_loss[chosen]
    # Score the entire plug-in policy, including its potentially suboptimal recovery choices.
    if chosen<2:
        closed=chosen==0
        prior=np.array([1.,0.]) if logged else np.array([1-p,p])
        channel=actual[int(closed)] if cfg[3] else np.array([[0,0,1],[0,0,1]])
        repair=1.4+(cfg[1]+.6 if closed else 0)
        loss_matrix=np.array([[0.,repair],[cfg[0],repair]])
        incurred=.55*(not closed)+hazard*np.sum(prior[:,None]*channel*loss_matrix[:,policy[chosen]])
    eps=np.abs(actual-forecast).sum(-1).max() if cfg[3] else 0.
    bound=hazard*eps*max(cfg[0],1.4+cfg[1]+.6)
    regret=float(incurred-true_loss.min())
    if regret < -1e-9 or regret > bound+1e-8:
        raise AssertionError((regret,bound))
    return [float(eps),float(bound),regret,int(chosen),int(true_loss.argmin())]


def evaluate():
    import torch
    from verifiable_exec.pri_online import networks, OUT
    from verifiable_exec import pri_env as env, pri_models as models
    from verifiable_exec.pri_baselines_extra import save_json
    conditions=json.loads((OUT/"pri_wm_val.json").read_text())["conditions"]
    rows=[]
    for si in range(3):
        obs,chk,_=networks(si)
        for i in range(88000,88072):
            kit=env.generate_pri_kit(i,"test")
            rng=np.random.default_rng(i)
            opening=env.corrupt_pri_rgb(env.render_pri_rgb(kit,env.PRIState()),rng,True)
            forecast=np.stack([c[0] for c in chk.predict_channels(opening,torch.device("cpu"))]).astype(float)
            forecast/=forecast.sum(-1,keepdims=True)
            measured=np.zeros((2,2,3))
            for pose in (0,1):
                for y in (0,1):
                    s=env.PRIState(bay_status=[env.SEATED+y,env.SEATED,env.SEATED],cover_closed=bool(pose))
                    frame=env.render_pri_rgb(kit,s)
                    frames=np.stack([env.corrupt_pri_rgb(frame,rng,True) for _ in range(24)])
                    rep=models.observer_check_reports(obs,frames,torch.device("cpu"),.78)[0][:,0]
                    measured[pose,y]=np.bincount(rep,minlength=3)/len(rep)
            risk=env.P_JAM_BY_SOCKET[kit.sockets[0]]
            vals=[]
            for v in conditions.values():
                e=v["econ"]
                cfg=e["c_defect"],e["c_reopen"],e["c_lock"],v["cam_access"]=="on"
                vals.append(compare(measured,forecast,cfg,risk,v["p_int"],not v["post_close_jolt"]))
            rows.append(dict(seed=si,kit=i,risk=risk,empirical=measured.tolist(),forecast=forecast.tolist(),values=vals))
    save_json(OUT/"theory_verification.json",dict(regimes=list(conditions),draws_per_row=24,
              metrics=["max_row_l1","bound","regret","chosen","empirical_optimum"],rows=rows))


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    evaluate()
