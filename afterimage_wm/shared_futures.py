"""Moving reference trajectories for the CUDA mesh candidate solver.

An anchor is bound to one registered solver, horizon and CUDA stream. Each
sample holds the free flight, resolved motion and mesh-contact flag. Branches
may diverge at different ticks and spread through both old and new contacts.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from uuid import uuid4

import numpy as np
import torch

from .fast_surface import P, I, F, check, kernel


@dataclass(frozen=True, eq=False)
class Reference:
    revision: str
    owner: object
    stream: int
    gravity: float
    material: tuple
    rows: np.ndarray
    controls: np.ndarray
    bank: bool
    samples: torch.Tensor
    hits: torch.Tensor

    @property
    def nbytes(self):
        return self.samples.numel()*4 + self.hits.numel()*2


@lru_cache(maxsize=4)
def _kernels(device):
    driver, module, fn = kernel(device, 'shared_futures.cu', 'branch_futures',
                                prelude=('triangle_contact.cu', 'candidate_futures.cu'))
    pack = P()
    check(driver.cuModuleGetFunction(ct.byref(pack), module, b'pack_events'))
    return driver, fn, pack


def _launch(device, index, blocks, threads, tensors, integers, floats=()):
    functions = _kernels(device)
    args = [P(a.data_ptr() if a is not None else 0) for a in tensors]
    args.extend(I(v) for v in integers)
    args.extend(F(v) for v in floats)
    ptrs = (P*len(args))(*(ct.addressof(v) for v in args))
    stream = P(torch.cuda.current_stream(device).cuda_stream)
    check(functions[0].cuLaunchKernel(functions[index], blocks, 1, 1, threads, 1, 1,
                                      0, stream, ptrs, None))


def _validate(solver, ref, rows, controls, ticks):
    if not isinstance(ref, Reference):
        raise ValueError('Expected a prepared CUDA reference')
    # The driver sees raw pointers, so reject mismatched layouts before launch.
    count = len(controls) if ref.bank else 1
    n = len(rows)
    if (ref.owner is not solver or ref.stream != torch.cuda.current_stream(solver.device).cuda_stream
            or ref.material != solver.material or ref.rows.shape != rows.shape
            or not np.array_equal(rows[:, 0], ref.rows[:, 0])
            or ref.controls.shape != (count,3,4)
            or ref.samples.shape != (count,ticks,n,22) or ref.samples.dtype != torch.float32
            or ref.hits.shape != (count,n,n) or ref.hits.dtype != torch.int16
            or any(t.device != solver.device or not t.is_contiguous() for t in (ref.samples,ref.hits))):
        raise ValueError('Incompatible reference, rebuild for this world, stream or action bank')


def _wake(rows, controls, ref, ticks, offset):
    # A dirty control affects body 0 at the first changed timestamp. Match
    # padded slots conservatively even for insertions and deleted commands.
    old = ref.controls[offset:offset+len(controls)] if ref.bank else ref.controls
    changed = (controls != old).any(2)
    times = np.where(changed, np.minimum(np.where(old[:,:,0]<0, ticks, old[:,:,0]),
                                         np.where(controls[:,:,0]<0, ticks, controls[:,:,0])), ticks)
    wake = np.full((len(controls), len(rows)), ticks, np.int32)
    wake[:, 0] = times.min(1)
    wake[:, (rows != ref.rows).any(1)] = 0
    return wake


def _run(solver, rows, gravity, controls, ticks, ref=None, *, offset=0, record=False, exhaustive=False):
    """One GPU tile. Caller validates inputs and reference, including tile extent."""
    device = solver.device
    b, n = len(controls), len(rows)
    samples = previous = wake = None
    bank = 0
    if ref is not None and ref.gravity == gravity:
        bank = int(ref.bank)
        samples = ref.samples[offset:] if bank else ref.samples
        previous = ref.hits[offset:] if bank else ref.hits
        wake = torch.as_tensor(_wake(rows, controls, ref, ticks, offset), device=device)
    x = torch.as_tensor(rows, device=device)
    u = torch.as_tensor(controls, device=device)
    frames = x.new_empty((b, ticks//10+1, n, 3))
    hits = torch.zeros((b, n, n), dtype=torch.int16, device=device)
    trace = x.new_empty((b, ticks, n, 22)) if record else None
    first = torch.empty((b, n), dtype=torch.int32, device=device)
    fallback = first.new_empty(b)
    _launch(device, 1, b, (n+31)//32*32,
            (x, u, solver.tree, solver.tri, frames, hits, samples, previous, wake, trace, first, fallback),
            (n, ticks, len(solver.tree)//2, len(solver.tri), bank, int(exhaustive)),
            (gravity, *solver.material))
    return frames, hits, trace, first, fallback


def _tile(n, ticks, record=False):
    # Limit transient storage and the amount of work in a single Windows launch.
    size = 2*n*n + 12*n*(1+ticks//10) + (88*n*ticks if record else 0)
    return max(1, min(512, (96 << 20)//size, 16_000_000//(n*ticks)))


def _record(solver, rows, gravity, controls, ticks, bank):
    device = solver.device
    n, b = len(rows), len(controls)
    size = b*(88*n*ticks + 2*n*n)
    if size > min(1536 << 20, int(torch.cuda.mem_get_info(device)[0]*0.60)):
        raise MemoryError('Reference bank too large, use fewer actions or one shared background')
    samples = torch.empty((b,ticks,n,22), device=device, dtype=torch.float32)
    events = torch.empty((b,n,n), device=device, dtype=torch.int16)
    # Bound the extra trace allocation while filling a large bank.
    tile = _tile(n, ticks, True)
    for start in range(0, b, tile):
        _, hits, trace, _, _ = _run(solver, rows, gravity, controls[start:start+tile], ticks,
                                    record=True)
        samples[start:start+tile].copy_(trace)
        events[start:start+tile].copy_(hits)
        del trace, hits
    rows, controls = rows.view(), controls.view()
    rows.flags.writeable = controls.flags.writeable = False
    return Reference(uuid4().hex, solver, torch.cuda.current_stream(device).cuda_stream,
                     gravity, solver.material, rows, controls, bank, samples, events)


@torch.inference_mode()
def prepare(solver, reset, seconds, program, plans):
    rows, gravity, controls, ticks = solver._inputs(
        reset, [[[0,0,0,0]]] if plans is None else plans, seconds, program)
    if plans is None:
        controls.fill(-1)
    return _record(solver, rows, gravity, controls, ticks, plans is not None)


def _contacts(hits, moving):
    b, n, _ = hits.shape
    capacity = 2*n
    while True:
        events = hits.new_zeros((b, 1+3*capacity), dtype=torch.int32)
        _launch(hits.device, 2, b, 256, (hits, events), (n, capacity))
        host = events.cpu().numpy()
        count = int(host[:,0].max())
        if count <= capacity:
            break
        capacity = count
    return [sorted([int(t), moving[i], moving[j], 1]
                   for t,i,j in row[1:1+3*row[0]].reshape(-1,3)) for row in host]


def evaluate(solver, reset, plans, seconds, program, mode, reference):
    rows, gravity, controls, ticks = solver._inputs(reset, plans, seconds, program)
    if reference is not None:
        _validate(solver, reference, rows, controls, ticks)
    elif mode == 'shared':
        reference = _record(solver, rows, gravity, np.full((1,3,4), -1, np.float32), ticks, False)
    tile = _tile(len(rows), ticks)
    result = []
    for start in range(0, len(plans), tile):
        pos, hits, _, _, _ = _run(solver, rows, gravity, controls[start:start+tile], ticks,
                                  reference, offset=start)
        frames = pos.cpu().numpy()
        if not np.isfinite(frames).all():
            raise FloatingPointError('Unstable GPU proposal')
        contacts = _contacts(hits, solver.moving)
        result.extend(dict(frames=p, contacts=h) for p,h in zip(frames, contacts))
    return result
