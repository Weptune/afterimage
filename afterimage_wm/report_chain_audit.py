"""Per-case geometry, first-passage contacts, terminal and reset diagnostics."""
import json
from pathlib import Path
from statistics import median,mean

import numpy as np

from .freeze_delivery import DOC,PANEL,verify,sha
from .audit_chain_support import VARIANTS

OUT = DOC.parent/"afterimage-chain-audit"
SOURCE = DOC.parent/"afterimage-multibody"
CACHE = PANEL.parent/"chains-v2/audit"
LANES = ("network","last_step_only","unity_confidence","unity_teacher","changed_plan","passive",
         "pre_position","pre_velocity","pre_angular","pre_position_velocity","pre_all","post_all")
EXTRA = ("baseline","rounds24","once","once24","once_unity","post_target_position",
         "post_target_velocity","post_target_angular","post_target_pv","post_target_all",
         "true_others","pre_cue","pre_other")
norm = np.linalg.norm


def read(path):
    return json.loads(path.read_bytes())


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(a@b/max(float(norm(a)*norm(b)),1e-15),-1,1))))


def link_stats(events,i,j,t,normal,actual):
    same = [e for e in events if {e["i"],e["j"]}=={i,j} and e["jn"]>1e-5]
    if not same:
        return {"hit":False,"offset_ticks":None}
    e = min(same,key=lambda e:abs(e["tick"]-t))
    dt = e["tick"]-t
    if abs(dt)>9:
        return {"hit":False,"offset_ticks":dt}
    sign = 1 if i<j else -1
    direction = sign*np.asarray(e["normal"])
    return dict(hit=True,offset_ticks=dt,abs_ms=abs(dt)*1000/120,
                normal_deg=angle(normal,direction),
                azimuth_deg=angle(normal[[0,2]],direction[[0,2]]),
                tilt_deg=float(abs(np.degrees(np.diff(np.arcsin(np.clip([direction[1],normal[1]],-1,1))))[0])),
                normal_ratio=float(e["jn"]/actual),confidence=e.get("confidence"))


def process(key,meta,case):
    file = CACHE/(key+".json")
    assert sha(file.read_bytes())==meta["trace_sha"]
    record = read(file)
    with np.load(CACHE/(key+".npz")) as f:
        data = {k:f[k].astype(float) for k in f.files}
    extra = np.load(CACHE/(key+".controls.npy")).astype(float)
    roll,planar,pairs = data["rollout"],data["planar"],data["pairs"]
    x = np.array(case["public"]["bodies"])[:,:13]
    def truth(name):
        return np.concatenate([x[None],np.array(record[name]["states"])])
    real,flat = truth("real"),truth("flat")
    path,ticks = meta["path"],meta["ticks"]
    a,b = (ticks[0]-1)//18,(ticks[-1]-1)//18
    assert a>=0 and b<7
    y = real[-1,1,:3]
    raw = roll[0]
    screen = planar[0,17::18]
    at = real[18::18]
    before = real[a*18]
    results = {name:float(norm(roll[lane,-1,1,:3]-y)) for lane,name in enumerate(LANES) if lane not in (4,5)}
    results.update({name:float(norm(extra[lane,-1,1,:3]-y)) for lane,name in enumerate(EXTRA) if lane})
    results["planar"] = float(norm(screen[-1,1,:3]-y))
    with np.load(CACHE/(key+".support.npz")) as f:
        support = {k:f[k].astype(float) for k in f.files}
    for lane,name in enumerate(VARIANTS):
        if lane in (0,1,4):
            continue
        ref = truth("passive")[-1,1,:3] if name=="passive_fixed_y" else y
        results[name] = float(norm(support["native"][lane,-1,1,:3]-ref))
    for label,lane,j in (("passive",5,2),("control",4,1)):
        yt = truth(label)[-1,1,:3]
        results[label+"_network"] = float(norm(roll[lane,-1,1,:3]-yt))
        results[label+"_planar"] = float(norm(planar[j,-1,1,:3]-yt))
        results[label+"_movement"] = float(norm(yt-x[1,:3]))
        results[label+"_effect_network"] = float(norm((raw[-1,1,:3]-roll[lane,-1,1,:3])-(y-yt)))
        results[label+"_effect_planar"] = float(norm((screen[-1,1,:3]-planar[j,-1,1,:3])-(y-yt)))

    delta_ref = y-flat[-1,1,:3]
    counter = data["flat"][0,-1,1,:3]
    delta_pred = raw[-1,1,:3]-counter
    flat_change = data["flat_sample_change"]
    phase_change = data["phase_sample_change"]
    effect = raw[-1,1,:3]-data["phase"][0,-1,1,:3]
    floor = dict(real=float(norm(delta_ref)),predicted=float(norm(delta_pred)),
                 vector_error=float(norm(delta_pred-delta_ref)),phase=float(norm(effect)),
                 real_error_flat_input=float(norm(y-counter)),
                 flat_error_flat_input=float(norm(flat[-1,1,:3]-counter)),
                 phase_error=float(norm(data["phase"][0,-1,1,:3]-y)),
                 phase_changed_samples=float(np.mean(phase_change>1e-6)),
                 flat_changed_samples=float(np.mean(flat_change>1e-6)),
                 angle=angle(delta_pred,delta_ref),
                 flat_step_change=float(norm(roll[1,:,:,:3]-data["flat"][1,:,:,:3],axis=-1).mean()),
                 phase_step_change=float(norm(roll[1,:,:,:3]-data["phase"][1,:,:,:3],axis=-1).mean()))
    for shift in ("y","xz","cell"):
        floor[shift+"_phase"] = float(norm(raw[-1,1,:3]-support[shift][0,-1,1,:3]))
        floor[shift+"_step_change"] = float(norm(roll[1,:,:,:3]-support[shift][1,:,:,:3],axis=-1).mean())
    # Compare both encodings on the same actual inputs at the first boundary
    # where the underlying trajectories differ by at least 2 cm.
    divergence = norm(at[:,path,:3]-flat[18::18,path,:3],axis=-1)
    mask = np.argwhere(divergence>.02)
    if len(mask):
        step = int(mask[0,0])
        body = int(path[divergence[step].argmax()])
        ref = at[step,body,:3]
        floor.update(divergence_step=step+1,body=body,
                     divergence=float(norm(ref-flat[18*(step+1),body,:3])),
                     changed_probes=int((flat_change[step,body]>1.e-6).sum()),
                     real_input_step_error=float(norm(ref-roll[1,step,body,:3])),
                     flat_input_step_error=float(norm(ref-data["flat"][1,step,body,:3])),
                     step_response=float(norm(roll[1,step,body,:3]-data["flat"][1,step,body,:3])))
    links = []
    screen_events = []
    for t,i,j in np.argwhere(pairs[:,:,:,0]>0):
        mag,dx,dz = pairs[t,i,j]
        screen_events.append(dict(i=int(i),j=int(j),tick=int(t)+1,jn=float(mag),normal=[dx,0,dz]))
    for ix,(t,i,j) in enumerate(zip(ticks,path,path[1:])):
        q = real[t,j,:3]-real[t,i,:3]
        normal = q/norm(q)
        jumps = np.diff(real[t-2:t+3,j,3:6],axis=0)
        assert np.argmax(norm(jumps,axis=1))==2
        observed = float(jumps[2]@normal)
        assert observed>0
        event = dict(index=ix+1,tick=t,source=i,receiver=j,normal_speed_gain=observed)
        for name,events in zip(("network","teacher","unity","unity_teacher","planar"),meta["events"]+[screen_events]):
            event[name] = link_stats(events,i,j,t,normal,observed)
        links.append(event)
    events = meta["events"][0]
    repeated = sum(any((r["i"],r["j"])==(s["i"],s["j"]) and
                   abs(r["tick"]-s["tick"])<1.e-4 for s in events[:i]) for i,r in enumerate(events))
    first,last = path[1],path[-1]
    boundary = {}
    for label,pred in (("net",raw),("gpu",screen),("teacher",roll[1])):
        cue = pred[a-1,0]-before[0,:pred.shape[-1]] if a else np.zeros(6)
        pos = pred[b,last,:3]-at[b,last,:3]
        velocity = pred[b,last,3:6]-at[b,last,3:6]
        boundary[label] = dict(cue_position=float(norm(cue[:3])),cue_velocity=float(norm(cue[3:6])),
          initial_target_y=float(pred[0,1,1]-at[0,1,1]),
          initial_target_horizontal=float(norm(pred[0,1,[0,2]]-at[0,1,[0,2]])),
          cue_horizontal=float(norm(cue[[0,2]])),cue_height=float(abs(cue[1])),
          relay_position=float(norm(pred[a,first,:3]-at[a,first,:3])),
          target_position=float(norm(pos)),target_velocity=float(norm(velocity)),
          remaining_displacement_error=float(norm(pred[-1,1,:3]-y-pos)),
          target_speed_ratio=float(norm(pred[b,last,3:6])/max(norm(at[b,last,3:6]),1e-6)),
          horizontal_end=float(norm(pred[-1,1,[0,2]]-y[[0,2]])),height_end=float(abs(pred[-1,1,1]-y[1])))
    return dict(key=key,group=meta["group"],path=path,ticks=ticks,links=links,world=meta["world"],
                trajectories={k:p[:,1,:3].tolist() for k,p in (("network",raw),("planar",screen),("reference",at))},
                start=x[1,:3].tolist(),
                errors=results,geometry=floor,boundary=boundary,repeat_count=repeated,
                target_curve={k:norm(p[:,1,:3]-at[:,1,:3],axis=1).tolist()
                              for k,p in (("network",raw),("planar",screen),("teacher",roll[1]))},
                reset_curve=norm(roll[12:20,-1,1,:3]-y,axis=1).tolist())


def stats(values):
    return dict(n=len(values),median=median(values),mean=mean(values),within14=sum(v<=.14 for v in values))


def aggregate(rows):
    ref = [r["errors"]["network"] for r in rows]
    summary = {}
    for name in rows[0]["errors"]:
        v = [r["errors"][name] for r in rows]
        summary[name] = stats(v)
        if not name.startswith(("passive_","control_")):
            summary[name].update(improved=sum(a<b-1e-6 for a,b in zip(v,ref)),
                                 worse=sum(a>b+1e-6 for a,b in zip(v,ref)))
    def med(items):
        return {k:median(q[k] for q in items) for k in items[0] if k!="hit" and all(q.get(k) is not None for q in items)}
    collision = {}
    for method in ("network","planar","teacher","unity","unity_teacher"):
        coll = []
        for n in range(1,max(len(r["links"]) for r in rows)+1):
            links = [r["links"][n-1][method] for r in rows if len(r["links"])>=n]
            found = [x for x in links if x["hit"]]
            offsets = [x["offset_ticks"] for x in links if x["offset_ticks"] is not None]
            coll.append(dict(index=n,total=len(links),matched=len(found),any_time=len(offsets),
                             signed_ms=median(offsets)*1000/120 if offsets else None,
                             **{k:median([x[k] for x in found]) if found and found[0][k] is not None else None
                                for k in ("abs_ms","normal_deg","azimuth_deg","tilt_deg","normal_ratio","confidence")}))
        collision[method] = coll
    paired = {}
    for label,index in (("first",0),("final",-1)):
        selected = [r["links"][index] for r in rows if all(r["links"][index][m]["hit"] for m in ("network","planar"))]
        paired[label] = dict(n=len(selected),**{m:med([x[m] for x in selected]) if selected else {}
                                                for m in ("network","planar")})
    def complete(row,m):
        ls = row["links"]
        if not all(x[m]["hit"] for x in ls):
            return False
        times = [x["tick"]+x[m]["offset_ticks"] for x in ls]
        return all(a+1.e-4<b for a,b in zip(times,times[1:]))
    geo = [r["geometry"] for r in rows]
    return dict(count=len(rows),errors=summary,links=collision,
         paired=paired,
         ordered={m:sum(complete(r,m) for r in rows) for m in collision},
         final_matches={m:sum(r["links"][-1][m]["hit"] for r in rows) for m in collision},
         boundary={m:med([r["boundary"][m] for r in rows]) for m in ("net","gpu","teacher")},
         reset=np.median([r["reset_curve"] for r in rows],axis=0).tolist(),
         curves={m:np.median([r["target_curve"][m] for r in rows],axis=0).tolist()
                 for m in ("network","planar","teacher")},
         low_at_first_step=sum(r["boundary"]["net"]["initial_target_y"]<0 for r in rows),
         grows_after_final_step=sum(r["errors"]["network"]>r["boundary"]["net"]["target_position"] for r in rows),
         geometry=dict(medians=med(geo),phase_larger=sum(r["phase"]>r["predicted"] for r in geo),
              phase_larger_than_actual=sum(r["phase"]>r["real"] for r in geo),
              beats_zero_change=sum(r["vector_error"]<r["real"] for r in geo),
              helps=sum(r["errors"]["network"]<r["geometry"]["real_error_flat_input"] for r in rows)),
         repeated_cases=sum(r["repeat_count"]>0 for r in rows))


def main():
    lock = verify()
    cases = {c["key"]:c for p in ("","elastic-","geometry-","moving-")
             for c in read(SOURCE/(p+"panel.json"))["panel"]}
    rows = [process(k,m,cases[k]) for k,m in read(OUT/"events.json").items()]
    assert len(rows)==56
    summary = {g:aggregate([r for r in rows if g=="all" or r["group"]==g])
               for g in ("all","standard","geometry","moving","elastic")}
    summary["non_mesh_required"] = aggregate([r for r in rows if r["group"]!="geometry"])
    summary["checkpoint"] = lock["files"]["runs/mesh-response-v1/response.pt"]
    summary["files"] = {p:sha((SOURCE/p).read_bytes()) for p in ("predictions.json","panel.json",
                                                                "elastic-panel.json","geometry-panel.json","moving-panel.json")}
    (OUT/"cases.json").write_text(json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    template = Path(__file__).with_name("chain_audit_view.html").read_text(encoding="utf-8")
    embedded = json.dumps(rows,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (OUT/"inspect.html").write_text(template.replace("/*ROWS*/",embedded),encoding="utf-8")
    print("Cases",len(rows),"contacts",sum(len(r["links"]) for r in rows))


if __name__=="__main__":
    main()


