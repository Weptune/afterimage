"""CUDA graph replay profile of the sealed two-body delivery ranker."""
from collections import defaultdict
from contextlib import ExitStack
import ctypes as ct
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import torch
import numpy as np

from .collision_response import ResponseRollout
from .fresh_eval import public_scene
from .freeze_delivery import verify, LOCAL, DOC, WEIGHT
from .mesh_inputs import schedules
from .mesh_session import MeshSession, _capture_stream

OUT = DOC.parent / "afterimage-inference"
clock = time.perf_counter


def load():
    lock = verify()
    torch.set_num_threads(2)
    with ZipFile(LOCAL/"frozen.zip") as z:
        weights = torch.load(io.BytesIO(z.read(WEIGHT)), map_location="cpu", weights_only=True)
    p = lock["protocol"]
    model = ResponseRollout(width=p["width"], depth=p["depth"])
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False).cuda()
    assert sum(x.numel() for x in model.parameters()) == p["params"]
    return model, schedules().pin_memory()


def rank(predicted, center):
    if not np.isfinite(predicted).all():
        raise ValueError("Invalid prediction")
    return np.argsort(np.linalg.norm(predicted-np.array(center),axis=1),kind="stable").tolist()


def query(session, state, commands, center):
    start = clock()
    out = session.predict(state,commands).numpy()
    torch.cuda.synchronize()
    split = clock()
    order = rank(out[:,1,:3], center)
    end = clock()
    return out,order,dict(wall_ms=(end-start)*1000,sort_ms=(end-split)*1000)


class Markers:
    """Insert external CUDA events into an actual captured graph on Windows."""
    def __init__(self):
        dll = ct.CDLL(str(Path(torch.__file__).parent/"lib"/"cudart64_12.dll"))
        self.record = dll.cudaEventRecordWithFlags
        self.record.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint]
        self.events = []
        self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(224)]
        for e in self.pool:
            e.record()

    def mark(self, label):
        e = self.pool.pop()
        ptr = e.cuda_event
        if not ptr:
            raise RuntimeError("Expected a materialized CUDA event")
        rc = self.record(ptr, torch.cuda.current_stream().cuda_stream, 1)
        if rc:
            raise RuntimeError(f"External event error {rc}")
        self.events.append((label,e))

    def totals(self):
        values = defaultdict(float)
        for (label,a),(_,b) in zip(self.events,self.events[1:]):
            values[label] += a.elapsed_time(b)
        return dict(values)


def instrument(model, markers, stack):
    def before(module, label):
        hook = module.register_forward_pre_hook(lambda *_: markers.mark(label))
        stack.callback(hook.remove)
    def after(module, label):
        hook = module.register_forward_hook(lambda *_: markers.mark(label))
        stack.callback(hook.remove)
    def wrap(name, label, end):
        fn = getattr(model,name)
        def timed(*args, **kwargs):
            markers.mark(label)
            result = fn(*args, **kwargs)
            markers.mark(end)
            return result
        setattr(model,name,timed)
        stack.callback(delattr,model,name)
    before(model,"setup")
    before(model.motion,"motion")
    wrap("surface_message","probes","pair_features")
    wrap("sample","surface_lookup","surface_readout")
    before(model.blocks,"attention")
    for block in model.blocks:
        before(block,"attention")
        after(block.qkv,"scaled_dot_product")
        before(block.project,"attention")
        before(block.ff,"feedforward")
    after(model.blocks,"heads")
    wrap("pair_response","collision_response","state_update")
    after(model,"end")


def one_profile(session,state,commands):
    stream = _capture_stream(session.x.device)
    group = commands[:len(session.commands)]
    with torch.cuda.stream(stream):
        session.x.copy_(state[0])
        session.gravity.copy_(state[1])
        session.commands.copy_(group)
        timer = Markers()
        graph = torch.cuda.CUDAGraph()
        with torch.autocast("cuda",dtype=torch.float16):
            for _ in range(3):
                session._forward()
            with ExitStack() as stack:
                instrument(session.model,timer,stack)
                with torch.cuda.graph(graph,stream=stream):
                    outputs = session._forward()
        graph.replay()
        stream.synchronize()
        session.graph.replay()
        stream.synchronize()
        assert torch.equal(outputs[0],session.outputs[0])
        totals = defaultdict(float)
        for group in commands.split(len(session.commands)):
            session.commands[:len(group)].copy_(group,non_blocking=True)
            graph.replay()
            stream.synchronize()
            for name,value in timer.totals().items():
                totals[name] += value
    return dict(totals)


def transfer_profile(session,state,commands):
    out = session.x.new_empty((len(commands),2,13))
    host = torch.empty_like(out,device="cpu",pin_memory=True)
    events = []
    def mark(key):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append((key,e))
    mark("state_upload")
    session.x.copy_(state[0])
    session.gravity.copy_(state[1])
    for j,group in enumerate(commands.split(len(session.commands))):
        mark("command_upload")
        session.commands[:len(group)].copy_(group,non_blocking=True)
        mark("graph")
        session.graph.replay()
        mark("assemble")
        off = j*len(session.commands)
        out[off:off+len(group)].copy_(session.outputs[0][:len(group),-1])
    mark("download_pinned")
    host.copy_(out,non_blocking=True)
    mark("end")
    torch.cuda.synchronize()
    values = defaultdict(float)
    for (k,a),(_,b) in zip(events,events[1:]):
        values[k] += a.elapsed_time(b)
    return dict(values)


@torch.inference_mode()
def main():
    model,commands = load()
    records = []
    for name in ("car-showroom","snowfield","apartment"):
        states,mesh = public_scene(name)
        session = MeshSession(model,states[0],mesh)
        center = [0,0,0]
        for i in range(4):
            query(session,states[i],commands,center)
        walls = [query(session,states[i%4],commands,center)[2] for i in range(8)]
        print(name, [round(r["wall_ms"],2) for r in walls],flush=True)
        transfer = [transfer_profile(session,s,commands) for s in states]
        parts = one_profile(session,states[0],commands)
        print(transfer[0],parts,flush=True)
        records.append(dict(name=name,wall=walls,transfer=transfer,graph_parts=parts))
        del session
    OUT.mkdir(exist_ok=True)
    verify()
    (OUT/"profile.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    main()

