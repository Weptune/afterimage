"""Persistent Rapier backend for the frozen general planner. Rebind after scene edits."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from queue import SimpleQueue
from subprocess import Popen, PIPE
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from baselines import Rapier, load
from budget_live import live
from protocol import HERE


def encode(message):
    return json.dumps(message, allow_nan=False, separators=(',', ':')).encode() + b'\n'


def prepare_scene(world):
    """Copy the registration. The neural graph keeps the original vertex precision."""
    static = deepcopy({k: v for k, v in world.items() if k != 'meshes'})
    if static['systems']['joints'] or any(b.get('asset') and b['dynamic'] for b in static['bodies']):
        raise ValueError('Use the uncached planner for jointed scenes or dynamic mesh colliders')
    surfaces, wire = {}, {}
    for name, mesh in world['meshes'].items():
        vertices = np.array(mesh['vertices'], dtype=np.float64).reshape(-1)
        indices = np.array(mesh['indices']).reshape(-1)
        if (not len(vertices) or not len(indices) or len(vertices) % 3 or len(indices) % 3 or
                not np.isfinite(vertices).all() or not np.issubdtype(indices.dtype, np.integer) or
                indices.min() < 0 or indices.max() >= len(vertices) // 3):
            raise ValueError('Invalid triangle asset')
        size = list(mesh['size'])
        indices = indices.astype(np.int32)
        vertices.flags.writeable = indices.flags.writeable = False
        surfaces[name] = dict(size=size, vertices=vertices, indices=indices)
        # Same conversion as solver.restore, once per asset instead of once per message.
        wire[name] = dict(size=size, vertices=b64encode(vertices.astype('<f4')).decode(),
                         indices=b64encode(indices.astype('<u4', copy=False)).decode())
    return dict(static, meshes=surfaces), dict(static, meshes=wire)


class Engine(Rapier):
    def __init__(self, owner):
        self.net = load()
        self.models = {'backbone': self.net}
        self.owner = owner

    def roll(self, plans, correction=None, world=None):
        return self.owner.request(self.owner.processes[0], plans, correction)

    def close(self):
        self.owner.close()


class CachedPlanner:
    """One active world, three persistent workers and a single GPU model.

    register(world) captures the imported scene. rank(row) uses the two current
    demonstrations and the current action menu. Never memoizes a plan or result.
    """
    def __init__(self, workers=3):
        if workers < 1 or 12 % workers:
            raise ValueError('Worker count must divide the 12 candidates')
        self.engine = Engine(self)
        self.lock = Lock()
        self.revision = 0
        self._scene = None
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.available = SimpleQueue()
        self.processes = []
        try:
            for _ in range(workers):
                proc = Popen(['node', 'scene_worker.mjs'], cwd=HERE, stdin=PIPE, stdout=PIPE)
                self.processes.append(proc)
                self.available.put(proc)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.pool.shutdown(wait=True)
        for proc in self.processes:
            proc.stdin.close()
            proc.wait(timeout=15)
            proc.stdout.close()
        self.processes.clear()
        self._scene = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def exchange(proc, line):
        start = perf_counter()
        proc.stdin.write(line)
        proc.stdin.flush()
        raw = proc.stdout.readline()
        if not raw:
            raise RuntimeError('Scene worker terminated')
        result = json.loads(raw)
        if 'error' in result:
            raise RuntimeError(result['error'])
        result['profile'].update(bytes=len(line), wall=1000*(perf_counter()-start))
        return result

    def register(self, world):
        with self.lock:
            if not self.processes:
                raise RuntimeError('Closed planner')
            self._scene = None
            self.revision += 1
            start = perf_counter()
            scene, payload = prepare_scene(world)
            line = encode(dict(op='register', revision=self.revision, world=payload))
            packed = perf_counter()
            jobs = [self.pool.submit(self.exchange, proc, line) for proc in self.processes]
            results = [job.result()['profile'] for job in jobs]
            self._scene = scene
            return dict(encode=1000*(packed-start), total=1000*(perf_counter()-start), workers=results)

    def request(self, proc, plans, correction):
        e = self.engine
        start = perf_counter()
        reset = [{k: b[k] for k in ('pos', 'rot', 'vel', 'spin')}
                 for b in e.world['bodies'] if b['dynamic']]
        line = encode(dict(op='run', revision=self.revision, reset=reset, seconds=e.seconds,
                           plans=plans, correction=correction))
        ms = 1000*(perf_counter()-start)
        result = self.exchange(proc, line)
        self.profile.append(dict(result['profile'], encode=ms, plans=len(plans)))
        return result['paths']

    def demo(self, program):
        proc = self.available.get()
        try:
            return self.request(proc, self.engine.plans, program)
        finally:
            self.available.put(proc)

    def submit_demo(self, program):
        return self.pool.submit(self.demo, program)

    def batch(self, plans, program):
        n = len(self.processes)
        if len(plans) % n:
            raise ValueError('Uneven candidate batch')
        jobs = [self.pool.submit(self.request, proc, plans[i::n], program)
                for i, proc in enumerate(self.processes)]
        return [path for group in zip(*(j.result() for j in jobs), strict=True) for path in group]

    @torch.inference_mode()
    def rank(self, row, policy='hybrid'):
        with self.lock:
            if self._scene is None:
                raise RuntimeError('Register a scene first')
            if row['packet']['mode'] != 'impulse':
                raise ValueError('This backend requires impulse controls')
            self.profile = []
            return live(self.engine, 'rapier', self._scene, row, policy, self, True)
