"""Alternate the two storage modes on one GPU and check the numerical effect."""
import copy
import gc
import statistics

import torch

from .mesh_inputs import schedules
from .mesh_rollout import MeshRollout
from .mesh_session import MeshSession
from .profile_mesh import now
from .profile_mesh_scaling import DEST, SEED, WIDTHS, fingerprint, samples, save


def paired(width, commands):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    base = MeshRollout(width=width, depth=2).eval().requires_grad_(False).cuda()
    packed = copy.deepcopy(base)
    for module in packed.modules():
        if isinstance(module, torch.nn.Linear):
            module.half()
    inputs, mesh, plans = samples("city", commands, 2, 128)
    runs = [MeshSession(m, inputs[0], mesh, batch=128) for m in (base, packed)]
    diffs = [0., 0., 0.]
    for state in inputs:
        outputs = [s.predict(state, plans, full=True) for s in runs]
        for j, (a,b) in enumerate(zip(*outputs)):
            torch.testing.assert_close(a, b, atol=.005, rtol=.005)
            diffs[j] = max(diffs[j], float((a.float()-b.float()).abs().max()))
    times = [[], []]
    for rep in range(4):
        for i, state in enumerate(inputs):
            order = (0,1) if (i+rep)%2==0 else (1,0)
            for index in order:
                start = now()
                runs[index].predict(state, plans)
                times[index].append(round(1000*(now()-start),3))
    med = [round(statistics.median(t),3) for t in times]
    print(width, "original / precast median ms", med, "max absolute differences", diffs, flush=True)
    return dict(width=width, max_abs_state_pair_static=diffs,
                original_ms=times[0], precast_ms=times[1], median_ms=med)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    commands = schedules().pin_memory()
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  input_sha256=fingerprint(), world="city", bodies=2, plans=128,
                  rows=[paired(w, commands) for w in WIDTHS])
    DEST.mkdir(parents=True, exist_ok=True)
    save(DEST/"paired.json", report)


if __name__=="__main__":
    main()

