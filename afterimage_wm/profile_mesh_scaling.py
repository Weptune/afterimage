"""Controlled inference-only width sweep for Afterimage's shared mesh model."""
import argparse
import gc
import hashlib
import json
import statistics

import torch
from torch.nn.functional import pad

from .mesh_inputs import INPUT, OUTPUT, scene, schedules, variant
from .mesh_rollout import MeshRollout
from .mesh_session import MeshSession
from .profile_mesh import NAMES, MIB, now, states

WIDTHS = (96, 192, 416, 832, 1344, 1888)
DEST = OUTPUT.parent / "afterimage-mesh-scaling"
# Per world, four starts, one full menu per start. Smaller probes repeat 20 times.
CITY = ((2, 1), (2, 32), (2, 1024), (8, 128), (16, 128), (32, 128), (64, 32))
SEED = 37


def fingerprint():
    h = hashlib.sha256()
    for name in ["actions.json"] + [n+ext for n in NAMES for ext in (".json",".indices",".vertices")]:
        h.update(name.encode())
        h.update((INPUT/name).read_bytes())
    return h.hexdigest()


def samples(name, commands, n, batch, copies=1, levels=0):
    public, mesh = scene(name)
    data = [public] + [scene(name, i)[0] for i in range(1, 4)]
    if n != 2:
        # Use the original component profiler's deterministic body layout.
        data = [(x.cpu(), g.cpu(), f) for x, g, f in (states(p, n) for p in data)]
    if batch == 512:
        selected = commands
    else:
        ids = torch.linspace(0, len(commands)-1, batch).round().long()
        selected = pad(commands[ids], (0,0,0,n-2)).pin_memory()
    return data, variant(mesh, copies, levels), selected


def measure_case(model, commands, name, n, batch, copies=1, levels=0):
    inputs, mesh, plans = samples(name, commands, n, batch, copies, levels)
    menu = batch == 512
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = now()
    session = MeshSession(model, inputs[0], mesh, batch=batch)
    setup = round(1000*(now()-start), 3)
    setup_mib = round(torch.cuda.max_memory_allocated()/MIB, 2)
    # Warm CUDA Graph replay and validate it against eager execution on real commands.
    trial = session.predict(inputs[0], plans[:batch], full=True)
    assert all(t.isfinite().all() and not t.requires_grad for t in trial)
    with torch.autocast("cuda", dtype=torch.float16):
        reference = session._forward()
        for expected, got in zip(reference, trial):
            torch.testing.assert_close(got, expected.cpu(), atol=.005, rtol=.005)
    del trial, reference, expected, got
    if next(model.body.parameters()).dtype == torch.float16:
        # Release the independent eager check's temporary buffers before timing.
        torch.cuda.empty_cache()
    session.predict(inputs[1], plans[:batch])
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(4 if menu else 20):
        state = inputs[i % len(inputs)]
        start = now()
        terminal = session.predict(state, plans)
        times.append(round(1000*(now()-start), 3))
        assert terminal.shape == (len(plans), n, 13) and terminal.isfinite().all()
    return dict(world=name, triangles=len(mesh[1]), copies=copies, levels=levels,
                bodies=n, batch=batch, plans=len(plans), cells=len(session.surface.keys)-1,
                setup_ms=setup, setup_mib=setup_mib,
                predict_mib=round(torch.cuda.max_memory_allocated()/MIB, 2),
                reserved_mib=round(torch.cuda.max_memory_reserved()/MIB, 2),
                median_ms=round(statistics.median(times), 3), samples_ms=times)


def cases(packed=False):
    for name in NAMES:
        yield name, 2, 128, 1, 0
        yield name, 2, 512, 1, 0
    for n, batch in CITY:
        yield "city", n, batch, 1, 0
    for copies, levels in ((4,0), (1,2), (5,0)):
        yield "city", 2, 128, copies, levels
    if packed:
        for n in (8, 16, 32):
            yield "city", n, 32, 1, 0


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2)+"\n")
    temp.replace(path)


def run(width, commands, digest, packed):
    torch.manual_seed(SEED)
    gc.collect()
    torch.cuda.empty_cache()
    device = torch.cuda.get_device_name()
    free, total = torch.cuda.mem_get_info()
    model = MeshRollout(width=width, depth=2).eval().requires_grad_(False).cuda()
    if packed:
        # Precast only autocast-compatible linear weights, preserving FP32 states and norms.
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.half()
    params = sum(p.numel() for p in model.parameters())
    data = dict(width=width, depth=2, head_width=32, seed=SEED, params=params, device=device,
                total_mib=round(total/MIB, 2), free_mib=round(free/MIB, 2), torch=str(torch.__version__),
                input_sha256=digest, weights="random, inference only", packed=packed,
                precision="FP32 state with FP16 autocast", cases=[])
    suffix = "-packed" if packed else ""
    path = DEST/f"width-{width}{suffix}.json"
    print(width, params, "parameters", "packed" if packed else "original", flush=True)
    # Exclude module loading, kernel initialization and allocator startup.
    MeshSession(model, *scene("city"), batch=128).predict(scene("city")[0], commands[:128])
    for name, n, batch, copies, levels in cases(packed):
        try:
            row = measure_case(model, commands, name, n, batch, copies, levels)
        except torch.cuda.OutOfMemoryError:
            row = dict(world=name, bodies=n, batch=batch, copies=copies, levels=levels, error="CUDA OOM")
        data["cases"].append(row)
        save(path, data)
        print(width, name, n, batch, row.get("median_ms", "OOM"), row.get("setup_mib"), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, choices=WIDTHS, nargs="+", default=WIDTHS)
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    DEST.mkdir(parents=True, exist_ok=True)
    digest = fingerprint()
    commands = schedules().pin_memory()
    assert commands.shape == (3553, 8, 2, 3)
    print(torch.cuda.get_device_name(), digest, flush=True)
    for width in args.widths:
        run(width, commands, digest, args.packed)


if __name__ == "__main__":
    main()

