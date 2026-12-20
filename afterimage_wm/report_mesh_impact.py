"""Compare the matched branches and preserve counts, denominators and world splits."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sandbox/test-output/unfamiliar/mesh-impact"
RUN=ROOT/"runs/mesh-width-pilot-v1"
DOC=ROOT/"docs/evidence"
DEST=DOC/"afterimage-mesh-impact"


def load(stem,worlds,run=RUN):
    chunks=[]
    for name in worlds:
        with np.load(run/f"impact-{stem}-{name}.npz") as z:
            chunks.append(dict(z))
    return {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}


def norm(x):
    return np.linalg.norm(x,axis=-1)


def angle(a,b):
    dot=(a*b).sum(-1)/(norm(a)*norm(b)).clip(1.e-10)
    return np.degrees(np.arccos(dot.clip(-1,1)))


def stats(arr,mask):
    x=arr[mask]
    if not len(x):
        return dict(n=0)
    return dict(n=len(x),mean=float(np.mean(x,dtype=np.float64)),median=float(np.median(x)),p90=float(np.quantile(x,.90)))


def summarize(ref,p,cut):
    tick,first,t=ref["tick"],ref["first"],ref["step"]
    i=np.arange(len(t))
    ctrl,truth=ref["ctrl"],ref["truth"]
    base=p["base"]
    ok=first>0
    rem=7-t
    mask=np.ones(len(t),dtype=bool)
    score=p["logits"].reshape(len(i),32)
    detected=score.max(1)>=cut
    correct_bin=(tick-1)*32//144
    dt=(score.argmax(1)-correct_bin)*37.5
    step_hit=score.argmax(1)//4==(tick-1)//18
    pre_gap=base[i,t,1,:3]-base[i,t,0,:3]
    true_gap=truth[i,t,1,:3]-truth[i,t,0,:3]
    # Direction of the line of centers, linearly interpolated to the
    # simulator event. Account separately for error from interpolation itself.
    q=(tick-1)//18
    f=(tick-q*18)[:,None]/18
    def axis(states):
        r=states[:,:,1,:3]-states[:,:,0,:3]
        return r[i,q]*(1-f)+r[i,q+1]*f
    actual=truth[i,t+1,1,3:6]-ctrl[i,t+1,1,3:6]
    strong=ok&(norm(actual)>=.25)
    main=strong&(rem>=2)
    pre=p["pre_step"][:,1,3:6]-ctrl[i,t+1,1,3:6]
    free=base[i,t+1,1,3:6]-ctrl[i,t+1,1,3:6]
    relative=base[i,t+1,1,3:6]-p["passive"][i,t+1,1,3:6]
    def transfer(v,m):
        defined=m&(norm(v)>1.e-6)
        ratio=norm(v)/norm(actual).clip(1.e-9)
        return dict(n=int(m.sum()),angle_deg=stats(angle(v,actual),defined),
                    vector_error_ns=stats(norm(v-actual),m),
                    magnitude_ratio=stats(ratio,m),under_half=float(np.mean(ratio[m]<.5)),
                    under_quarter=float(np.mean(ratio[m]<.25)),
                    above_90_deg=int((defined&(angle(v,actual)>90)).sum()),
                    along_true_ratio=stats((v*actual).sum(-1)/norm(actual).clip(1.e-9)**2,m))
    end=truth[:,-1,1,:3]
    endpoint=dict(free=base[:,-1,1,:3],**{key:p[key] for key in ("pre_end","direction","magnitude","vector","post_end")})
    endpoint.update({key:v for key,v in p.items() if key.startswith(("reset_","natural_","post_")) and v.ndim==2})
    def final_errors(m):
        errors={key:norm(v-end) for key,v in endpoint.items()}
        return {key:dict(stats(error,m),improved=int(((error<errors["free"])&m).sum()))
                for key,error in errors.items()}
    def timeline(m):
        return dict(n=int(m.sum()),cue_before_m=stats(norm(base[i,t,0,:3]-truth[i,t,0,:3]),m),
                    target_before_m=stats(norm(base[i,t,1,:3]-truth[i,t,1,:3]),m),
                    relative_before_m=stats(norm(pre_gap-true_gap),m),
                    relative_speed_error_m_s=stats(norm((base[i,t,0,3:6]-base[i,t,1,3:6])-
                                                       (truth[i,t,0,3:6]-truth[i,t,1,3:6])),m),
                    target_after_m=stats(norm(base[i,t+1,1,:3]-truth[i,t+1,1,:3]),m),
                    exact_start_target_after_m=stats(norm(p["pre_step"][:,1,:3]-truth[i,t+1,1,:3]),m),
                    target_final_m=stats(norm(base[:,-1,1,:3]-end),m))
    # Fixed cohort allows the post-reset error curve to be compared over time.
    def drift(steps):
        cohort=strong&(rem>=steps)
        return [stats(norm(p["post_future"][:,k,1,:3]-truth[i,(t+1+k).clip(max=8),1,:3]),cohort)
                for k in range(1,steps+1)]
    # Same cohort throughout. Compare the change versus the no-impulse
    # prediction to the simulator's change versus disabled ball collisions.
    def evolution():
        out=[]
        select=main&(norm(actual)>=1.)
        for k in (0,1,2,3):
            j=(t+k).clip(max=8)
            observed=truth[i,j,1,:6]-ctrl[i,j,1,:6]
            predicted=base[i,j,1,:6]-p["passive"][i,j,1,:6]
            rec={}
            for label,sl in (("position",slice(0,3)),("velocity",slice(3,6))):
                a,b=observed[:,sl],predicted[:,sl]
                rec[label]=dict(truth=stats(norm(a),select),prediction=stats(norm(b),select),
                                error=stats(norm(a-b),select),
                                along_initial_transfer=stats((b*actual).sum(1)/norm(actual).clip(1.e-9),select),
                                angle_deg=stats(angle(a,b),select&(norm(a)>.001)&(norm(b)>.001)))
            out.append(rec)
        return out
    def response_step(z):
        # Largest per-step velocity change relative to the passive branch.
        timing=norm(np.diff(z,axis=1)).argmax(1)-t
        return dict(early=int((main&(timing<0)).sum()),on_time=int((main&(timing==0)).sum()),
                    late=int((main&(timing>0)).sum()),steps=stats(timing,main))
    delay=dict(truth=response_step(truth[:,:,1,3:6]-ctrl[:,:,1,3:6]),
               prediction=response_step(base[:,:,1,3:6]-p["passive"][:,:,1,3:6]))
    horizontal=actual[:,[0,2]]
    ground=ok&(norm(horizontal)>=.25)
    def horizontal_stats(v):
        v=v[:,[0,2]]
        return dict(angle_deg=stats(angle(v,horizontal),ground&(norm(v)>1.e-6)),
                    ratio=stats(norm(v)/norm(horizontal).clip(1.e-9),ground))
    return dict(timing=dict(all_ms=stats(abs(dt),mask),detected_ms=stats(abs(dt),detected),
                    early=int((dt<0).sum()),late=int((dt>0).sum()),same_bin=int((dt==0).sum()),
                    same_step=int(step_hit.sum()),signed_ms=stats(dt,mask),
                    same_step_detected=int((step_hit&detected).sum()),
                    within_one_bin=int((abs(dt)<=37.5).sum()),
                    detected=int(detected.sum()),false_negative=int((~detected).sum())),
                timeline=timeline(ok),timeline_main=timeline(main),
                direction=dict(estimated_axis_deg=stats(angle(axis(base),ref["axis"]),strong),
                    interpolation_deg=stats(angle(axis(truth),ref["axis"]),strong),
                    transfer_vs_axis_deg=stats(angle(actual,ref["axis"]),strong)),
                true_transfer_ns=stats(norm(actual),strong),delay=delay,evolution=evolution(),
                ground_plane=horizontal_stats(free),paired_ground_plane=horizontal_stats(relative),
                free_strong_prediction=transfer(free,strong&(norm(free)>=.25)),
                free_same_bin=transfer(free,strong&(dt==0)),
                free_strict=transfer(free,strong&(norm(actual)>=1.)),
                free=transfer(free,strong),pre=transfer(pre,strong),paired=transfer(relative,strong),
                pre_detected=transfer(pre,strong&detected),pre_missed=transfer(pre,strong&~detected),
                pre_on_time=transfer(pre,strong&step_hit),pre_early_or_late=transfer(pre,strong&~step_hit),
                all_end_m=stats(norm(base[:,-1,1,:3]-ref["cached"]),mask),
                main=final_errors(main),strict=final_errors(main&(norm(actual)>=1.)),
                detected_main=final_errors(main&detected),same_bin_main=final_errors(main&(dt==0)),
                late_or_early_main=final_errors(main&(dt!=0)),post_drift_m=drift(3),
                early_change_ns=stats(norm(ref["early"]),ok))


def main(run=RUN,report_dir=DOC/"afterimage-mesh-training",dest=DEST):
    report=json.loads((report_dir/"results.json").read_text())
    manifest=json.loads((DATA/"manifest.json").read_text())
    worlds=[r["id"] for r in manifest]
    data=dict(replay=manifest,models={})
    for width,model in report["models"].items():
        def group(names):
            return summarize(load("ref",names,run),load(width,names,run),model["pair_cut"])
        r=group(worlds)
        assert r["timing"]["detected"]==model["test"]["pair"]["true_positive"]
        np.testing.assert_allclose(r["all_end_m"]["mean"],model["test"]["target_on_hit_m"],rtol=1e-5)
        np.testing.assert_allclose(r["timing"]["all_ms"]["mean"],model["test"]["pair"]["peak_bin_mae_ms_on_hits"],rtol=1e-5)
        r["by_world"]={name:group([name]) for name in worlds}
        data["models"][width]=r
        print(width,r["true_transfer_ns"]["n"],r["main"]["free"]["n"],
              {k:round(v["mean"]*100,2) for k,v in r["main"].items()})
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"impact.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

