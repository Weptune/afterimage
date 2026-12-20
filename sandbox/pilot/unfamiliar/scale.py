"""Forward-only CUDA broad-phase audit. No model, optimizer or fitting."""
from pathlib import Path
import json
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "test-output" / "unfamiliar"
GROUP = 32
PAGE = 16384
CHUNK = 128


def mesh_index(data, side, levels):
    points = np.asarray(data["vertices"], np.float32).reshape(-1, 3)
    faces = points[np.asarray(data["indices"]).reshape(-1, 3)]
    for _ in range(levels):
        a, b, c = faces.transpose(1, 0, 2)
        ab, bc, ac = (a+b)/2, (b+c)/2, (a+c)/2
        faces = np.concatenate([np.stack(t, 1) for t in
                                ((a, ab, ac), (ab, b, bc), (ac, bc, c), (ab, bc, ac))])
    lo, hi = faces.min(1), faces.max(1)
    # Morton order within each copy, then contiguous copies. Reorder only, no decimation.
    c = (lo + hi) / 2
    grid = ((c - c.min(0)) / np.maximum(np.ptp(c, axis=0), 1.e-6) * 1023).astype(np.int64)
    code = sum(((grid[:, axis] >> bit) & 1) << (3 * bit + axis)
               for bit in range(10) for axis in range(3))
    base = np.concatenate((lo, hi), 1)[np.argsort(code, kind="stable")]
    tiled = np.concatenate([base + np.array([12*x, 0, 12*z]*2, dtype=np.float32)
                            for x in range(side) for z in range(side)])
    bounds = torch.as_tensor(tiled, device="cuda")
    assert len(bounds) % GROUP == 0
    blocks = bounds.view(-1, GROUP, 6)
    parents = torch.cat((blocks[:, :, :3].amin(1), blocks[:, :, 3:].amax(1)), 1)
    pages = torch.stack([torch.cat((p[:, :3].amin(0), p[:, 3:].amax(0)))
                         for p in parents.split(PAGE//GROUP)])
    return bounds, parents, pages


def overlaps(a, b):
    hit = a[..., 0] <= b[..., 3]
    for k in range(3):
        if k:
            hit.logical_and_(a[..., k] <= b[..., k+3])
        hit.logical_and_(a[..., k+3] >= b[..., k])
    return hit


def search(boxes, bounds, parents, pages, sparse):
    # Each yielded page contains the matching (query id, triangle id) encoded as integers.
    # A downstream consumer can process a page before requesting the next.
    if sparse:
        active = overlaps(boxes[:, None], pages[None]).cpu().numpy()
    for start in range(0, len(boxes), CHUNK):
        q = boxes[start:start+CHUNK]
        for offset in range(0, len(bounds), PAGE):
            if sparse and not active[start:start+CHUNK, offset//PAGE].any():
                continue
            page = bounds[offset:offset+PAGE]
            if sparse:
                groups = parents[offset//GROUP:(offset+len(page))//GROUP]
                qi, gi = overlaps(q[:, None], groups[None]).nonzero(as_tuple=True)
                if not len(qi):
                    continue
                leaves = page.view(-1, GROUP, 6)[gi]
                row, local = overlaps(q[qi, None], leaves).nonzero(as_tuple=True)
                tri = gi[row]*GROUP + local
                query = qi[row]
            else:
                query, tri = overlaps(q[:, None], page[None]).nonzero(as_tuple=True)
            yield (query+start)*len(bounds) + tri+offset


def profile(boxes, bounds, parents, pages, sparse, repetitions):
    def collect():
        # Audit keeps every index for exact equality. This output term scales with overlap.
        matches = list(search(boxes, bounds, parents, pages, sparse))
        return torch.cat(matches) if matches else torch.empty(0, device="cuda", dtype=torch.long)

    sample = collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(repetitions):
        t = time.perf_counter()
        output = collect()
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter()-t)*1000)
        del output
    return sample.cpu(), dict(median_ms=round(statistics.median(elapsed), 2),
                              peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))


@torch.inference_mode()
def main():
    suffix = "-current" if "--current" in sys.argv else ""
    data = json.loads((ROOT / f"private/sweeps{suffix}.json").read_text())
    boxes = torch.tensor(data["boxes"], device="cuda", dtype=torch.float32)
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, queries=len(boxes),
                  group=GROUP, page=PAGE, chunk=CHUNK, repeats=5, measurements=[])
    for side, levels in ((1, 0), (4, 0), (8, 0), (1, 3)):
        start = time.perf_counter()
        bounds, parents, pages = mesh_index(data, side, levels)
        torch.cuda.synchronize()
        build_ms = (time.perf_counter()-start)*1000
        a, dense = profile(boxes, bounds, parents, pages, False, result["repeats"])
        b, sparse = profile(boxes, bounds, parents, pages, True, result["repeats"])
        assert len(a) and torch.equal(a, b), "Candidate indices differ"
        row = dict(copies=side**2, subdivisions=levels, triangles=len(bounds), build_ms=round(build_ms, 2), matches=len(a),
                   exact_index_match=True, exhaustive=dense, grouped=sparse)
        print(row, flush=True)
        result["measurements"].append(row)
        del bounds, parents, pages
    (ROOT / f"scale{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

