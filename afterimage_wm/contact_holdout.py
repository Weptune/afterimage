"""Independent construction actions and warm 128-plan inference latency."""
import json
from statistics import median,mean
import numpy as np
import torch
from .assess_triangle_contact import OUT
from .audit_chains import CACHE,phase_shift
from .benchmark_chains import clock,elapsed,load_model,public_scene,read,read_public,schedules,verify
from .multibody import MultiSession
from .triangle_contact import ContactSession
from .contact_planner import ContactPlanner
from .chain_planner import ChainPlanner
from .freeze_delivery import sha


@torch.inference_mode()
def main():
    lock=verify()
    torch.set_num_threads(2)
    model=load_model()
    menu=schedules()[:,:,0].contiguous().cuda()
    cases=[]
    proofs={}
    for prefix in ("","moving-","elastic-","geometry-"):
        panel=read(OUT/"holdout"/(prefix+"panel.json"))
        cases.extend(panel["panel"])
        path=CACHE.parent/"contact-holdout"/(prefix+"proofs.json")
        assert sha(path.read_bytes())==panel["proofHash"]
        proofs.update({r["key"]:r for r in read(path)})
    assert len(proofs)==len(cases)
    rows=[]
    network=learned=None
    rng=np.random.default_rng(558729)
    modes=["network","learned","material","planar"]
    for name in sorted(set(c["name"] for c in cases)):
        mesh=public_scene(name)[1]
        if network is None:
            network=MultiSession(model,mesh,batch=128)
            learned=ContactSession(model,mesh,batch=128)
        else:
            network.replace_scene(mesh)
            learned.replace_scene(mesh)
        geometry=ContactPlanner(None,mesh,menu)
        panel=[c for c in cases if c["name"]==name]
        group=[]
        for c in panel:
            key=c["key"]
            state=read_public(c["public"])
            proof=proofs[key]
            ids=rng.choice(len(menu),size=128,replace=False)
            ids[0]=proof["id"]
            command=menu.new_zeros(128,8,c["n"],3)
            command[:,:,0]=menu[ids]
            group.append((state,command))
            planar=ChainPlanner(None,mesh,menu[ids],"planar")
            target=np.asarray(proof["cert"]["checks"][0]["end"])
            def predict(mode):
                if mode=="network":
                    return network.predict(state,command)[:,:,:3]
                if mode=="learned":
                    return learned.predict(state,command)[:,:,:3]
                if mode=="material":
                    return geometry.endpoints(state,ids)
                return planar._screen(state[0])
            stats=dict(key=key,id=int(ids[0]),target=target.tolist(),n=c["n"])
            for m in modes:
                first=predict(m)
                assert torch.isfinite(first).all()
                p=first[0,1].numpy()
                stats[m]=dict(end=p.tolist(),error=float(np.linalg.norm(p-target)),times=[])
            for _ in range(3):
                for m in rng.permutation(modes):
                    start=clock()
                    result=predict(m)
                    ms=elapsed(start)
                    stats[m]["times"].append(ms)
                    assert result[0,1].tolist()==stats[m]["end"]
            rows.append(stats)
        for s in (network,learned):
            s.replace_scene(phase_shift(mesh))
        for row,(state,command) in zip(rows[-len(group):],group):
            for method,s in [("learned",learned),("network",network)]:
                forecast=s.predict(state,command)[0,1,:3].numpy()
                row[method]["phase"]=float(np.linalg.norm(forecast-row[method]["end"]))
        print(name,len(rows),flush=True)
    summary={}
    for label,subset in [("all",rows),("geometry",[q for q in rows if q["key"].startswith("geometry-")])]:
        summary[label]={}
        for mode in modes:
            errors=[q[mode]["error"] for q in subset]
            times=[median(q[mode]["times"]) for q in subset]
            summary[label][mode]=dict(n=len(errors),median=median(errors),mean=mean(errors),
                within14=sum(v<=.14 for v in errors),ms=median(times),p90=float(np.percentile(times,90)),
                phase=median(q[mode]["phase"] for q in subset) if mode in ("learned","network") else None)
    assert verify()==lock
    print(summary,flush=True)
    (OUT/"independent.json").write_text(json.dumps(dict(rows=rows,summary=summary),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
