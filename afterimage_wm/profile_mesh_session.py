"""Measure cached whole-menu throughput as live starting states change."""
import argparse
import gc
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch

from .mesh_inputs import INPUT, ROOT, OUTPUT, scene, schedules
from .mesh_rollout import MeshRollout
from .mesh_session import MeshSession
from .profile_mesh import MIB, NAMES, now


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="Optional local collision mesh")
    args = parser.parse_args()
    names = NAMES
    destination = OUTPUT/"session.json"
    if args.path:
        subprocess.run(["node", "pilot/unfamiliar/mesh-inputs.mjs", str(args.path.resolve())],
                       cwd=ROOT/"sandbox", check=True)
        names = ("local",)
        destination = INPUT/"local-profile.json"
    torch.set_num_threads(2)
    torch.manual_seed(37)
    model = MeshRollout().eval().requires_grad_(False).cuda()
    commands = schedules().pin_memory()
    batch = 512
    rows = []
    # Pay the CUDA initialization cost before measuring session creation.
    public, mesh = scene("local" if args.path else "city")
    MeshSession(model, public, mesh, batch=batch).predict(public, commands)
    for name in names:
        inputs = [scene(name, i) for i in range(4)]
        states = [s for s, _ in inputs]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = now()
        session = MeshSession(model, *inputs[0], batch=batch)
        setup = (now()-start)*1000
        setup_peak = torch.cuda.max_memory_allocated()/MIB
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(5):
            for state in states:
                start = now()
                result = session.predict(state, commands)
                samples.append(round((now()-start)*1000, 3))
                assert result.shape == (len(commands), 2, 13) and result.isfinite().all()
        row = dict(world=name, setup_ms=round(setup, 3), setup_peak_mib=round(setup_peak, 2),
                   predict_peak_mib=round(torch.cuda.max_memory_allocated()/MIB, 2),
                   median_ms=round(statistics.median(samples), 3),
                   p95_ms=sorted(samples)[math.ceil(len(samples)*.95)-1], samples_ms=samples)
        rows.append(row)
        print(name, "setup ms", row["setup_ms"], "menu median/p95 ms", row["median_ms"],
              row["p95_ms"], "setup/predict peak MiB", row["setup_peak_mib"],
              row["predict_peak_mib"], flush=True)
        if args.path:
            row.update(triangles=len(inputs[0][1][1]), cells=len(session.surface.keys)-1,
                       cache_mib=round(session.surface.nbytes()/MIB, 3))
        del session
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  weights="random / no fitting", plans=len(commands), batch=batch,
                  sample_order="starts 0 through 3 in order, repeated five times per world",
                  timing="wall ms, synchronized, CPU states and pinned commands to CPU terminal states",
                  worlds=rows)
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(report, indent=2)+"\n")
    print(destination)


if __name__ == "__main__":
    main()

