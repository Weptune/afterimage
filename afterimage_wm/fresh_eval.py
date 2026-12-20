"""Time frozen plans and live verification. This process never loads certificates."""
import io
import json
import platform
import subprocess
import time
from zipfile import ZipFile

import numpy as np
import torch

from .collision_response import ResponseRollout
from .freeze_delivery import ROOT, PANEL, LOCAL, DOC, WEIGHT, verify, sha
from .mesh_inputs import scene, schedules, INPUT
from .mesh_session import MeshSession
from .rigid_probe import read_public

METHODS = ("response", "analytic", "physics")
clock = time.perf_counter


def elapsed(start):
    return 1000*(clock()-start)


def read(path):
    return json.loads(path.read_bytes())


def public_scene(name):
    m = read(PANEL/(name+".json"))
    points = torch.from_numpy(np.fromfile(PANEL/(name+".vertices"), "<f4").reshape(-1, 3))
    indices = torch.from_numpy(np.fromfile(PANEL/(name+".indices"), "<i4").reshape(-1, 3))
    return [read_public(s) for s in m["states"]], (points, indices, m["position"], m["friction"], m["bounce"])


class Server:
    def __init__(self):
        self.p = subprocess.Popen(["node", "sandbox/pilot/unfamiliar/fresh-verify.mjs"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT, text=True, bufsize=1)

    def call(self, op, **params):
        self.p.stdin.write(json.dumps(dict(op=op, **params), separators=(",", ":"))+"\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("Live physics process terminated")
        return json.loads(line)

    def close(self):
        self.p.stdin.close()
        self.p.stdout.close()
        assert self.p.wait(timeout=15) == 0


def measure(server, method, idx, j, goal, repeat, session, state, commands):
    start = clock()
    if method == "response":
        predicted = session.predict(state, commands).numpy()[:, 1, :3]
        torch.cuda.synchronize()
        if not np.isfinite(predicted).all():
            raise ValueError("Invalid prediction")
        error = np.linalg.norm(predicted-np.array(goal["center"]), axis=1)
        order = np.argsort(error, kind="stable").tolist()
    elif method == "physics":
        order = np.random.default_rng(39701+idx).permutation(len(commands)).tolist()
    else:
        order = None
    rank_ms = elapsed(start)
    r = server.call("run", method=method, j=j, goal=goal, order=order)
    capped = elapsed(start)
    rank_ms += r["analyticMs"]
    # 64 is timed end to end. Derive 16 by removing just the later verifier work.
    by16 = capped - (r["ms"] - r["at16"]["ms"])
    row = dict(idx=idx, method=method, repeat=repeat, rank_ms=rank_ms,
               ms16=by16, ms64=capped, calls16=r["at16"]["calls"], calls64=r["calls"],
               verification_ms=r["ms"])
    if repeat == 0:
        if not r["success"]:
            r = server.call("continue")
            row["msFull"] = elapsed(start)
        else:
            row["msFull"] = capped
        row["callsFull"] = r["calls"]
    # Audit data is exported only after stopping the clock.
    ranking = server.call("order")
    assert sorted(ranking) == list(range(len(commands)))
    row.update(success=r["success"], tried=r["tried"], order_sha=sha(np.asarray(ranking, "<u2").tobytes()))
    return row, ranking


@torch.inference_mode()
def evaluate(server, lock, panel, *, session_factory=None, output=LOCAL):
    protocol = lock["protocol"]
    assert (INPUT/"actions.json").read_bytes() == (PANEL/"actions.json").read_bytes()
    init = clock()
    with ZipFile(LOCAL/"frozen.zip") as z:
        weights = torch.load(io.BytesIO(z.read(WEIGHT)), map_location="cpu", weights_only=True)
    model = ResponseRollout(width=protocol["width"], depth=protocol["depth"])
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False).cuda()
    assert sum(p.numel() for p in model.parameters()) == protocol["params"]
    commands = schedules().pin_memory()
    assert len(commands) == protocol["candidates"]
    torch.cuda.synchronize()
    init_ms = elapsed(init)
    # Prime CUDA using a previous world only.
    initial, mesh = scene("city")
    warm = MeshSession(model, initial, mesh, batch=protocol["batch"])
    warm.predict(initial, commands)
    del warm
    queries = [(s["name"], s["j"], g) for s in panel for g in s["goals"]]
    assert queries
    # Prime JS/WASM on a dummy, unreachable destination.
    version = server.call("open", name=queries[0][0])
    assert version["n"] == len(commands)
    for _ in range(3):
        server.call("run", method="analytic", j=0, goal=dict(queries[0][2], center=[100,100,100]))
    meta = dict(checkpoint=lock["files"][WEIGHT], panel_sha=sha((DOC/"panel.json").read_bytes()),
                python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                node=subprocess.check_output(["node", "-v"], text=True).strip(), rapier=version["version"],
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, init_ms=init_ms)
    records, orders, setup = [], [], []
    torch.cuda.reset_peak_memory_stats()
    for name in dict.fromkeys(q[0] for q in queries):
        t = clock()
        server.call("open", name=name)
        shared = elapsed(t)
        t = clock()
        states, mesh = public_scene(name)
        if session_factory is None:
            session = MeshSession(model, states[0], mesh, batch=protocol["batch"], pitch=protocol["pitch"])
        else:
            session = session_factory(model, states[0], mesh, commands)
        torch.cuda.synchronize()
        setup.append(dict(name=name, physics_ms=shared, extra_response_ms=elapsed(t)))
        for idx, (world, j, goal) in enumerate(queries):
            if world != name:
                continue
            for repeat in range(3):
                offset = (repeat+idx) % 3
                for method in METHODS[offset:]+METHODS[:offset]:
                    row, order = measure(server, method, idx, j, goal, repeat, session, states[j], commands)
                    records.append(row)
                    orders.append(order)
            with (output/"progress.json").open("w") as f:
                json.dump(dict(meta=meta, setup=setup, rows=records), f)
            print(f"{idx+1}/{len(queries)} {name} start {j}", flush=True)
        del session
    meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    meta["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    np.save(output/"orders.npy", np.asarray(orders, "<u2"))
    return dict(meta=meta, setup=setup, rows=records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    lock = verify()
    panel = read(DOC/"panel.json")
    server = Server()
    try:
        result = evaluate(server, lock, panel)
    finally:
        server.close()
    assert verify() == lock and panel == read(DOC/"panel.json")
    (DOC/"results.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Freeze rechecked. Timed queries:", len(result["rows"]))

