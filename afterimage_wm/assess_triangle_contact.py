"""Matched physical diagnostics using the previous chain audit, without fitting."""
import argparse
import json
from statistics import median,mean
import numpy as np
import torch

from .benchmark_chains import load_model, public_scene, read, read_public, schedules, tasks, verify, WEIGHT
from .audit_chains import phase_shift,plane,CACHE,OUT as AUDIT
from .report_chain_audit import link_stats
from .triangle_contact import ContactSession

OUT = AUDIT.parent/"afterimage-triangle-contact"
norm = np.linalg.norm


def summary(rows):
    d = {}
    for mode in ("learned","material","network","planar"):
        items = [q[mode] for q in rows]
        entries = [r["links"] for r in items]
        def ordered(events,ticks):
            if not all(e["hit"] for e in events):
                return False
            times = [e["offset_ticks"]+t for e,t in zip(events,ticks)]
            return all(a+1.e-4<b for a,b in zip(times,times[1:]))
        hits = []
        for i in range(max(map(len,entries))):
            group = [e[i] for e in entries if len(e)>i]
            matches = [e for e in group if e["hit"]]
            hits.append(dict(total=len(group),timely=len(matches),ever=sum(e["offset_ticks"] is not None for e in group),
                       normal=median(e["normal_deg"] for e in matches) if matches else None,
                       ms=median(e["abs_ms"] for e in matches) if matches else None))
        correct = 0
        for q,r in zip(rows,entries):
            correct += ordered(r,q["ticks"])
        d[mode] = dict(n=len(items),ordered=correct,hits=hits,
            within14=sum(r["end"]<=.14 for r in items),
            mean=mean(r["end"] for r in items),
            medians={k:median(r[k] for r in items) for k in items[0] if k!="links"})
    return d


def metric_record(sim,lane,events,phase,flat,phase_y,control,passive):
    ticks = sim["real"]["ticks"]
    indices = sim["real"]["path"]
    truth = np.array(sim["real"]["states"])
    at = truth[17::18]
    a,b = (ticks[0]-1)//18,(ticks[-1]-1)//18
    y = at[-1,1,:3]
    end = lane[-1,1,:3]
    links = []
    for i,j,t in zip(indices,indices[1:],ticks):
        d = truth[t-1,j,:3]-truth[t-1,i,:3]
        n = d/norm(d)
        links.append(link_stats(events,i,j,t,n,float(n@(truth[t,j,3:6]-truth[t-1,j,3:6]))))
    yt = np.array(sim["control"]["states"][-1][1][:3])
    yf = np.array(sim["flat"]["states"][-1][1][:3])
    return dict(links=links,end=float(norm(end-y)),
        cue=float(norm(lane[a-1,0,:3]-at[a-1,0,:3])) if a else 0.,
        target_velocity=float(norm(lane[b,1,3:6]-at[b,1,3:6])),
        target_initial_y=float(lane[0,1,1]-at[0,1,1]),
        phase=float(norm(phase-end)),phase_y=float(norm(phase_y-end)),
        flat_input_error=float(norm(flat-y)), flat_vector_error=float(norm(end-flat-(y-yf))),
        passive=float(norm(passive-np.array(sim["passive"]["states"][-1][1][:3]))),
        control=float(norm(control-yt)),control_effect=float(norm((end-control)-(y-yt))))


def old_metrics(q,mode):
    e = q["errors"]
    g = q["geometry"]
    neural = mode=="network"
    b = q["boundary"]["net" if neural else "gpu"]
    return dict(links=[l[mode] for l in q["links"]],end=e[mode],cue=b["cue_position"],
                target_velocity=b["target_velocity"],target_initial_y=b["initial_target_y"],
                phase=g["phase"] if neural else 0.,phase_y=g["y_phase"] if neural else 0.,
                flat_input_error=g["real_error_flat_input"] if neural else e["planar"], flat_vector_error=g["vector_error" if neural else "real"],
                passive=e["passive_"+mode],control=e["control_"+mode],control_effect=e["control_effect_"+mode])


def evaluate(session,state,cmd):
    x,g,f=state
    x,g=x.cuda(),g.cuda()
    bodies = x[None,:,:13].expand(len(cmd),-1,-1).contiguous()
    paths,trace = [],[]
    with torch.autocast("cuda",dtype=torch.float16):
        for t in range(8):
            bodies,ev,_ = session.transition(x,g,bodies,cmd[:,t].contiguous(),record=True)
            paths.append(bodies)
            trace.append(ev[0])
    path = torch.stack(paths,1).cpu().numpy()
    assert np.isfinite(path).all()
    trace = torch.stack(trace).cpu().numpy()
    events=[]
    for s,i,j,t in np.argwhere(trace[...,0]>0):
        val = trace[s,i,j,t]
        events.append(dict(i=int(i),j=int(j),jn=float(val[0]),tick=float(18*s+val[1]),normal=val[2:].tolist()))
    return path,events


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",default="contact")
    opt = parser.parse_args()
    torch.set_num_threads(2)
    lock = verify()
    OUT.mkdir(exist_ok=True)
    model = load_model()
    menu = schedules()[:,:,0].contiguous().cuda()
    ref = {q["key"]:q for q in read(AUDIT/"cases.json")}
    cases = tasks()+tasks("geometry-")+tasks("moving-")
    rows = []
    sessions = {}
    for name in sorted(set(c["name"] for c in cases)):
        mesh = public_scene(name)[1]
        for mode in ("learned","material"):
            if mode not in sessions:
                sessions[mode] = ContactSession(model,mesh,learned=mode=="learned",batch=128,capacity=(160,96,160))
            else:
                sessions[mode].replace_scene(mesh)
        group = [c for c in cases if c["name"]==name]
        data = {}
        for case in group:
            key = case["key"]
            sim = read(CACHE/(key+".json"))
            state = read_public(case["public"])
            cmd = menu.new_zeros(128,8,len(state[0]),3)
            cmd[:3,:,0] = menu[[sim["id"],sim["shift"],0]]
            lane = {}
            for mode,s in sessions.items():
                path,events = evaluate(s,state,cmd)
                y = s.predict(state,cmd).numpy()
                np.testing.assert_array_equal(path[:,-1],y)
                lane[mode] = (path,events)
            data[key] = (state,cmd,sim,lane)
        variants = {}
        for tag,variant in (("phase",phase_shift(mesh)),("y",(torch.cat([mesh[0],mesh[0].amin(0,keepdim=True)
                            -torch.tensor([0.,.0625,0.])]),*mesh[1:]))):
            for mode,s in sessions.items():
                s.replace_scene(variant)
                for key,(state,cmd,sim,lane) in data.items():
                    y = s.predict(state,cmd).numpy()
                    if mode=="material":
                        np.testing.assert_array_equal(y,lane[mode][0][:,-1])
                    variants[key,mode,tag]=y[0,1,:3]
        for case in group:
            key = case["key"]
            state,cmd,sim,lane=data[key]
            q=ref[key]
            row = dict(key=key,group=q["group"],ticks=q["ticks"],network=old_metrics(q,"network"),
                       planar=old_metrics(q,"planar"))
            for mode,s in sessions.items():
                s.replace_scene(plane(mesh,sim["floor"]))
                flat=s.predict(state,cmd).numpy()[0,1,:3]
                path,events=lane[mode]
                row[mode]=metric_record(sim,path[0],events,variants[key,mode,"phase"],flat,
                                        variants[key,mode,"y"],path[1,-1,1,:3],path[2,-1,1,:3])
            rows.append(row)
        print(name,len(rows),flush=True)
    assert len(rows)==56 and verify()==lock
    result = dict(checkpoint=lock["files"][WEIGHT],rows=rows,
        summary={k:summary([q for q in rows if k=="all" or q["group"]==k])
                 for k in ("all","geometry","standard","elastic","moving")})
    (OUT/(opt.label+".json")).write_text(json.dumps(result,allow_nan=False)+"\n")
    for k,d in result["summary"]["all"].items():
        print(k,d["ordered"],d["within14"],d["medians"],flush=True)


if __name__=="__main__":
    main()
