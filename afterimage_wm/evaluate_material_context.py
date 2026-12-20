"""Holdout inference on public data only. Save predictions before reading labels."""
import argparse
import json
import time
import numpy as np
import torch

from .material_context import CACHE,OUT,WEIGHTS,ClipEncoder
from .train_material_context import signatures
from .unknown_material import (DATA, TRACKS, read, sha, verify, MaterialProbe, identify,
                               mesh_for, load_model, OUT as PREVIOUS)

PANELS={"original":DATA,"fresh":CACHE/"holdout"}
NOISE=.001


def config():
    parser=argparse.ArgumentParser()
    parser.add_argument("--varied",action="store_true")
    varied=parser.parse_args().varied
    if varied:
        return OUT/"varied",CACHE/"varied",dict(PANELS,confirm=CACHE/"confirm")
    return OUT,CACHE,PANELS


def load_mesh(scene,panel):
    if panel=="original":
        return mesh_for(scene)
    name=scene["name"]
    base=CACHE/("confirm" if panel=="confirm" else "holdout")
    v=torch.from_numpy(np.fromfile(base/(name+".vertices"),"<f4").reshape(-1,3))
    i=torch.from_numpy(np.fromfile(base/(name+".indices"),"<i4").reshape(-1,3))
    assert sha(v.numpy().tobytes()+i.numpy().tobytes()+b"[0,0,0]")==scene["geometry"]
    return v,i,[0,0,0],.3,.28


def ms(t):
    return (time.perf_counter()-t)*1000


def stats(values):
    return dict(n=len(values),median=float(np.median(values)),p95=float(np.percentile(values,95)),
                p99=float(np.percentile(values,99)),maximum=max(values),under10=sum(t<10 for t in values))


def arguments(scene,track,clip):
    return (track,scene["demoAction"][0]["impulse"],scene["demo"],clip)


def measure(encoder,scenes):
    args=[arguments(s,t,c) for s in scenes for t in TRACKS for c in s["clips"][t]]
    for a in args[:32]:
        encoder.estimate(*a)
    rng=np.random.default_rng(72)
    order=np.tile(np.arange(len(args)),10)
    rng.shuffle(order)
    latency=[]
    for i in order:
        t=time.perf_counter()
        encoder.estimate(*args[i])
        latency.append(ms(t))
    return stats(latency)


@torch.inference_mode()
def main():
    out,cache,panels=config()
    torch.set_num_threads(2)
    lock=verify()
    training=read(out/"train.json")
    weights=out/"encoder.pt"
    assert training["solver"]==signatures() and training["encoder_sha"]==sha(weights.read_bytes())
    inputs={panel:read(path/"observations.json")["scenes"] for panel,path in panels.items()}
    scenes=inputs["fresh"]+inputs["original"]+inputs.get("confirm",[])
    t=time.perf_counter()
    encoder=ClipEncoder(weights=weights)
    cold=ms(t)
    latency=measure(encoder,scenes)
    print("Encoder",latency,flush=True)
    model=load_model()
    metadata=read(cache/"manifest.json")
    seen=set(sum([v["geometry"] for v in metadata["splits"].values()],[]))
    rng=np.random.default_rng(9101)
    records=[]
    probe=None
    for panel in ("fresh","original",*(["confirm"] if "confirm" in inputs else [])):
        for scene in inputs[panel]:
            name=scene["name"]
            mesh=load_mesh(scene,panel)
            digest=sha(mesh[0].numpy().tobytes()+mesh[1].numpy().tobytes())
            assert digest not in seen
            seen.add(digest)
            if probe is None:
                probe=MaterialProbe(model,mesh,False)
            else:
                probe.install(mesh)
            result=dict(panel=panel,name=name,geometry=digest)
            for track in TRACKS:
                clips=scene["clips"][track]
                noisy=[(np.asarray(c)+rng.normal(0,NOISE,(6,3,3))).tolist() for c in clips]
                estimates={key:[encoder.estimate(*arguments(scene,track,c)) for c in samples]
                           for key,samples in (("encoder",clips),("encoder_noise",noisy))}
                torch.cuda.synchronize()
                t=time.perf_counter()
                library=probe.library(track,scene["demo"],scene["demoAction"])
                torch.cuda.synchronize()
                build_ms=ms(t)
                cached=[]
                for key,samples in (("physics",clips),("physics_noise",noisy)):
                    estimates[key]=[]
                    for c in samples:
                        t=time.perf_counter()
                        pair=identify(library,c)["estimate"]
                        cached.append(ms(t))
                        estimates[key].append(pair)
                probe.prepare(scene["query"],scene["menu"])
                rows=[]
                for i,c in enumerate(clips):
                    entry={}
                    for key,pairs in estimates.items():
                        pair=pairs[i]
                        t=time.perf_counter()
                        pred=probe.run(track,pair,False).cpu().tolist()
                        entry[key]=dict(estimate=pair,endpoints=pred,rollout_ms=ms(t))
                    rows.append(entry)
                result[track]=dict(rows=rows,build_ms=build_ms,cached_ms=cached)
            records.append(result)
            print(panel,name,round(result["sphere"]["build_ms"]),flush=True)
    # Check that the existing inverse solver's exact forecast is reproduced.
    old=read(PREVIOUS/"predictions.json")
    for current,original in zip([r for r in records if r["panel"]=="original"],old["rows"],strict=True):
        assert current["name"]==original["name"]
        for track in TRACKS:
            for r,q in zip(current[track]["rows"],original["physics"][track]["episodes"],strict=True):
                assert list(r["physics"]["estimate"])==q["estimate"]
                assert r["physics"]["endpoints"]==q["endpoints"]
    assert verify()==lock and training["solver"]==signatures()
    report=dict(encoder=training["encoder_sha"],cold_ms=cold,device=torch.cuda.get_device_name(),
                latency_ms=latency,noise_std=NOISE,records=records,
                observations={k:sha((v/"observations.json").read_bytes()) for k,v in panels.items()})
    (out/"predictions.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    print("Exact original physics parity passed",flush=True)


if __name__=="__main__":
    main()
