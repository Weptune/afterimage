"""Loopback worker for GPU launch previews. One JSON request per line, one reply per line."""
from base64 import b64decode, b64encode
from hashlib import sha256
import json
import os
import sys
from time import perf_counter
import numpy as np
from .launch_screen import LaunchScreen, Cuda, emulator


def read(text, dtype):
    return np.frombuffer(b64decode(text, validate=True), dtype)


class Service:
    def __init__(self, backend):
        self.backend, self.key, self.solver = backend, None, None

    def register(self, q):
        scene = q['scene']
        key = sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest()[:24]
        start = perf_counter()
        if key != self.key:
            self.key = self.solver = None
            self.solver = LaunchScreen(dict(scene, vertices=read(scene['vertices'], '<f4'),
                indices=read(scene['indices'], '<u4'), owner=read(scene['owner'], '<u2')), self.backend)
            self.key = key
        return dict(scene=key, triangles=self.solver.count, ms=round(1000*(perf_counter()-start), 1))

    def screen(self, q):
        if self.solver is None or q['scene'] != self.key:
            return dict(stale=True)
        launches = read(q['launches'], '<f4').reshape(-1, 3)
        positions, hits, ms = self.solver.screen(launches, q['source'], q['seconds'])
        rows = q['rows']
        if not 1 <= len(rows) <= 2 or any(r not in range(self.solver.n) for r in rows):
            raise ValueError('Invalid contact request.')
        return dict(scene=self.key, count=len(positions), requested=len(launches), verified=False,
                    positions=b64encode(positions.astype('<f4').tobytes()).decode(),
                    hits=b64encode(hits[:, rows].astype('<u2').tobytes()).decode(), ms=round(ms, 1))

    def handle(self, q):
        if q.get('op') not in ('register', 'screen'):
            raise ValueError('Unknown preview operation.')
        result = getattr(self, q['op'])(q)
        return dict(result, version=1, device=self.solver.device if self.solver else None)


def main():
    path = os.environ.get('AFTERIMAGE_LAUNCH_EMULATOR')
    service = Service(emulator(path) if path else Cuda)
    for line in sys.stdin:
        try:
            output = json.dumps(service.handle(json.loads(line)), allow_nan=False, separators=(',', ':'))
        except Exception as exc:
            output = json.dumps(dict(error=(str(exc) or type(exc).__name__)[:220]))
        print(output, flush=True)


if __name__ == '__main__':
    main()
