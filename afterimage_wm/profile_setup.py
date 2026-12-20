"""Attribute startup and scene changes without changing the rollout."""
import argparse
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch
import json
import torch

from . import prefix_session, fast_surface, pair_attention, scene_session
from .fresh_eval import public_scene, Server, DOC, read
from .profile_delivery import load, verify

OUT = DOC.parent/"afterimage-scene-setup"


def timed_call(times,key,fn):
    def measured(*args,**kwargs):
        t = perf_counter()
        res = fn(*args,**kwargs)
        torch.cuda.synchronize()
        times[key] = times.get(key,0)+(perf_counter()-t)*1000
        return res
    return measured


@torch.inference_mode()
def profile(server,reuse):
    model,commands = load()
    records = []
    names = list(dict.fromkeys(x["name"] for x in read(DOC/"panel.json") if x["goals"]))
    session = None
    cls = scene_session.SceneSession if reuse else prefix_session.PrefixSession
    step = "_step" if reuse else "_forward"
    server.call("open",name=names[0])  # Exclude process boot.
    for name in names:
        times = {}
        timed_call(times,"solver",server.call)("open",name=name)
        states,mesh = timed_call(times,"public_inputs",public_scene)(name)
        with ExitStack() as stack:
            fields = {}
            def encode(fn):
                def run(*args,**kwargs):
                    surface = fn(*args,**kwargs)
                    fields.update(dims=surface.dims.tolist(),cells=len(surface.keys))
                    return surface
                return run
            stack.enter_context(patch.object(type(model),"encode",encode(
                timed_call(times,"encode",type(model).encode))))
            probes = [(prefix_session,"layers","group_actions")]
            if reuse:
                probes += [(scene_session.SceneLookup,"install","install"),
                           (scene_session,"SceneLookup","lookup"),(scene_session,"PairAttention","attention")]
            else:
                probes += [(fast_surface,"Lookup","lookup"),(pair_attention,"PairAttention","attention")]
            for obj,attr,key in probes:
                stack.enter_context(patch.object(obj,attr,timed_call(times,key,getattr(obj,attr))))
            original = getattr(cls,step)
            def measured(self):
                if torch.cuda.is_current_stream_capturing():
                    return original(self)
                return timed_call(times,"warmups",original)(self)
            stack.enter_context(patch.object(cls,step,measured))
            # torch.cuda.graph includes CUDA synchronization, garbage collection
            # and capture setup on entry, then graph instantiation on exit.
            context = torch.cuda.graph
            for attr,key in [("__enter__","capture_entry"),("__exit__","instantiate")]:
                fn = getattr(context,attr)
                def hook(self,*args,fn=fn,key=key):
                    t = perf_counter()
                    if key=="instantiate":
                        times["capture_body"] = (t-times.pop("_started"))*1000
                    result = fn(self,*args)
                    times[key] = (perf_counter()-t)*1000
                    if key=="capture_entry":
                        times["_started"] = perf_counter()
                    return result
                stack.enter_context(patch.object(context,attr,hook))
            if session is None:
                session = timed_call(times,"session",cls)(model,states[0],mesh,commands)
            else:
                timed_call(times,"session",session.replace_scene)(mesh)
        times["other"] = times["session"]-sum(v for k,v in times.items() if k not in ("session","public_inputs","solver"))
        print(name,{k:round(v,1) for k,v in times.items()},flush=True)
        records.append(dict(world=name,**fields,ms=times))
        if not reuse:
            session = None
    return records


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse",action="store_true")
    reuse = parser.parse_args().reuse
    server = Server()
    try:
        data = profile(server,reuse)
    finally:
        server.close()
    verify()
    OUT.mkdir(exist_ok=True)
    (OUT/("profile-reuse.json" if reuse else "profile.json")).write_text(json.dumps(data,indent=2)+"\n")

