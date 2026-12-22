"""Screen many initial velocities on the GPU for the editor. Nothing here is a verdict.

Balls move among fixed triangles and the editor floor. The caller replays a
shortlist in Rapier before it shows any result as solved.
"""
import ctypes as ct
from pathlib import Path
from time import perf_counter
import numpy as np

FRAME = 10  # 120 Hz ticks between returned positions
LIMITS = dict(balls=8, items=256, triangles=300_000, launches=4096)


def pack(triangles, owner, materials):
    """Morton ordered triangles, their surface rows and a complete binary box tree."""
    edge = triangles[:, 1:]-triangles[:, :1]
    normal = np.cross(edge[:, 0], edge[:, 1])
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-10
    triangles, owner = triangles[keep], owner[keep]
    normal = normal[keep]/length[keep, None]
    if not len(triangles):
        return np.zeros((2, 6), np.float32), np.zeros((1, 12), np.float32), np.zeros((1, 3), np.float32), 0
    center = triangles.mean(1)
    cell = ((center-center.min(0))*(1023/np.maximum(np.ptp(center, axis=0), 1e-7))).astype(np.uint32)
    key = np.zeros(len(cell), np.uint32)
    for bit in range(10):
        for axis in range(3):
            key |= ((cell[:, axis] >> bit) & 1) << (3*bit+axis)
    order = np.argsort(key, kind='stable')
    triangles, owner = triangles[order], owner[order]
    tri = np.concatenate((triangles.reshape(-1, 9), normal[order]), 1).astype(np.float32)
    surface = np.concatenate((owner[:, None], materials[owner]), 1).astype(np.float32)
    leaves = 1 << (((len(tri)+3)//4-1).bit_length())
    tree = np.empty((leaves*2, 6), np.float32)
    tree[:, :3], tree[:, 3:] = np.inf, -np.inf
    first = np.arange(0, len(tri), 4)
    points = tri[:, :9].reshape(-1, 3, 3)
    tree[leaves:leaves+len(first), :3] = np.minimum.reduceat(points.min(1), first)
    tree[leaves:leaves+len(first), 3:] = np.maximum.reduceat(points.max(1), first)
    m = leaves
    while m > 1:
        tree[m//2:m, :3] = np.minimum(tree[m:2*m:2, :3], tree[m+1:2*m:2, :3])
        tree[m//2:m, 3:] = np.maximum(tree[m:2*m:2, 3:], tree[m+1:2*m:2, 3:])
        m //= 2
    return tree, tri, surface, len(tri)


def numbers(value, shape, low=-1e6, high=1e6):
    a = np.asarray(value, np.float64)
    if a.shape != shape or not np.isfinite(a).all() or (a.size and (a.min() < low or a.max() > high)):
        raise ValueError('Invalid scene data.')
    return a


class Cuda:
    """Upload once per scene. Launch in short chunks so the display driver never stalls."""
    def __init__(self, arrays):
        import torch
        from .fast_surface import kernel
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA device is available.')
        self.torch = torch
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.name = torch.cuda.get_device_name(self.device)
        self.buffers = [torch.as_tensor(a, device=self.device).contiguous() for a in arrays]
        # The driver needs the CUDA context created by the uploads above.
        self.driver, self.module, self.fn = kernel(self.device, 'launch_screen.cu', 'launches',
                                                   prelude='triangle_contact.cu')

    def run(self, launch, frames, width, n, lanes, ints, floats):
        torch = self.torch
        from .fast_surface import check, P, I, F
        with torch.inference_mode():
            u = torch.as_tensor(launch, device=self.device).contiguous()
            pos = torch.empty((len(launch), frames, n, 3), device=self.device, dtype=torch.float32)
            hit = torch.zeros((len(launch), n, width), device=self.device, dtype=torch.int32)
            ball, tree, tri, surface = self.buffers
            args = [P(a.data_ptr()) for a in (ball, u, tree, tri, surface, pos, hit)]
            args += [I(v) for v in ints]+[F(v) for v in floats]
            ptrs = (P*len(args))(*(ct.addressof(v) for v in args))
            stream = P(torch.cuda.current_stream(self.device).cuda_stream)
            check(self.driver.cuLaunchKernel(self.fn, (len(launch)*lanes+31)//32, 1, 1, 32, 1, 1, 0, stream, ptrs, None))
            return pos.cpu().numpy(), hit.cpu().numpy()


class LaunchScreen:
    def __init__(self, scene, backend=Cuda):
        balls = scene['balls']
        materials = np.asarray(scene['materials'], np.float64).reshape(-1, 2)
        numbers(materials, materials.shape, 0, 1e3)
        self.n, self.items = len(balls), len(materials)
        if not 1 <= self.n <= LIMITS['balls'] or self.items > LIMITS['items']:
            raise ValueError('Expected 1-8 moving balls and at most 256 fixed items.')
        rows = np.array([[b['radius'], 1/b['mass'] if b['mass'] > 0 else -1, b['friction'], b['bounce'],
                          *b['pos'], *b['vel'], *b['spin']] for b in balls])
        numbers(rows, (self.n, 13))
        if rows[:, :2].min() <= 0 or rows[:, 2:4].min() < 0:
            raise ValueError('Invalid ball properties.')
        vertices = np.asarray(scene['vertices'], np.float32).reshape(-1, 3)
        index = np.asarray(scene['indices'], np.int64).reshape(-1, 3)
        owner = np.asarray(scene['owner'], np.int64)
        if len(index) > LIMITS['triangles'] or owner.shape != (len(index),):
            raise ValueError('Expected at most 300,000 fixed triangles.')
        if len(index) and (not np.isfinite(vertices).all() or index.min() < 0 or index.max() >= len(vertices)
                           or owner.min() < 0 or owner.max() >= self.items):
            raise ValueError('Invalid triangle data.')
        floor = scene['floor']
        self.floor = tuple(numbers(floor, (2,), 0, 1e3)) if floor else None
        self.gravity = float(numbers(scene['gravity'], ()))
        tree, tri, surface, self.count = pack(vertices[index], owner, materials)
        self.leaves = len(tree)//2
        self.backend = backend([rows.astype(np.float32), tree, tri, surface])
        self.device = self.backend.name

    def screen(self, launches, source, seconds, budget_ms=1500):
        """Positions at 12 Hz and first contact ticks for the launches that fit in the time budget."""
        launches = np.asarray(launches, np.float32).reshape(-1, 3)
        if not 0 < len(launches) <= LIMITS['launches'] or not np.isfinite(launches).all():
            raise ValueError('Expected 1-4096 finite launch velocities.')
        if seconds not in range(1, 11) or source not in range(self.n):
            raise ValueError('Expected a whole number of seconds up to ten and a valid launch ball.')
        ticks = 120*seconds
        lanes = 1 << (self.n-1).bit_length()
        ints = lambda batch: (self.n, batch, ticks, self.leaves, self.count, self.items, source,
                              int(bool(self.floor)), lanes)
        floats = (self.gravity, *(self.floor or (0., 0.)))
        start, done, size, out = perf_counter(), 0, 1024//lanes, []
        while done < len(launches):
            chunk = launches[done:done+size].copy()
            t = perf_counter()
            pos, hit = self.backend.run(chunk, ticks//FRAME+1, self.items+self.n, self.n, lanes, ints(len(chunk)), floats)
            if not np.isfinite(pos).all():
                raise FloatingPointError('Unstable GPU preview.')
            out.append((pos, hit))
            done += len(chunk)
            ms = 1000*(perf_counter()-t)
            if 1000*(perf_counter()-start) > budget_ms:
                break
            # Aim for 150 ms per call. Windows resets a display GPU that is busy for two seconds.
            size = int(np.clip(len(chunk)*150/max(ms, 1.), 64, LIMITS['launches']))
        positions, hits = (np.concatenate(v) for v in zip(*out))
        return positions, hits, 1000*(perf_counter()-start)


def emulator(path):
    """Test double. Runs the same kernel source compiled for the CPU by launch_emulator.cpp."""
    lib = ct.CDLL(str(Path(path)))

    class Emulator:
        name = 'CPU emulation (test only)'

        def __init__(self, arrays):
            self.buffers = [np.ascontiguousarray(a) for a in arrays]

        def run(self, launch, frames, width, n, lanes, ints, floats):
            launch = np.ascontiguousarray(launch, np.float32)
            pos = np.empty((len(launch), frames, n, 3), np.float32)
            hit = np.zeros((len(launch), n, width), np.int32)
            ball, tree, tri, surface = self.buffers
            args = [a.ctypes.data_as(ct.c_void_p) for a in (ball, launch, tree, tri, surface, pos, hit)]
            lib.run(*args, *(ct.c_int(v) for v in ints), *(ct.c_float(v) for v in floats))
            return pos, hit
    return Emulator
