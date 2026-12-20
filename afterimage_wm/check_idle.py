"""Measure the effect of CPU-only intervals on the same GPU ranker. Read-only NVML."""
import ctypes as ct
import json
import time

import torch
from .profile_delivery import OUT, load, public_scene, MeshSession, query, verify
from .prefix_session import PrefixSession


def check(status):
    if status:
        raise RuntimeError(f"NVML status {status}")


def current_clock(nv,device):
    result = ct.c_uint()
    check(nv.nvmlDeviceGetClockInfo(device,0,ct.byref(result)))
    return result.value


@torch.inference_mode()
def main(nv):
    model,commands = load()
    device = ct.c_void_p()
    check(nv.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(device)))
    states,mesh = public_scene("car-showroom")
    sessions = dict(reference=MeshSession(model,states[0],mesh),
                    optimized=PrefixSession(model,states[0],mesh,commands))
    center = [-3.3,.2,3.6]
    original,_,_ = query(sessions["reference"],states[0],commands,center)
    rows = []
    for rep in range(3):
        for gap in (0,.25,1.,3.):
            for name in (list(sessions) if rep%2==0 else list(reversed(sessions))):
                # First do a full unmeasured ranking so each gap starts from activity.
                query(sessions[name],states[0],commands,center)
                time.sleep(gap)
                before = current_clock(nv,device)
                actual,_,latency = query(sessions[name],states[0],commands,center)
                after = current_clock(nv,device)
                assert original.tobytes()==actual.tobytes()
                rows.append(dict(rep=rep,name=name,gap_s=gap,before_mhz=before,after_mhz=after,**latency))
                print(name,gap,before,after,round(latency["wall_ms"]),flush=True)
    verify()
    (OUT/"idle.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    nv = ct.CDLL("nvml.dll")
    check(nv.nvmlInit_v2())
    try:
        main(nv)
    finally:
        check(nv.nvmlShutdown())

