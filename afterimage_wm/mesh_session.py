"""Reusable forward-only session for one fixed scene and a frozen model."""
from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _capture_stream(device):
    # CUDA libraries keep workspace per stream. Reuse it across world changes.
    return torch.cuda.Stream(device=device)


class MeshSession:
    """Use serially. Rebuild for changes to weights, geometry, floor or tensor shapes."""

    @torch.inference_mode()
    def __init__(self, model, public, mesh, *, batch=512, steps=8, pitch=.125):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Pass a frozen network in eval mode")
        if batch < 1 or steps < 1:
            raise ValueError("Invalid rollout size")
        self.model = model
        device = next(model.parameters()).device
        x, gravity, self.floor = public
        self.x = x.to(device=device, dtype=torch.float32, copy=True)
        self.gravity = gravity.to(device=device, dtype=torch.float32, copy=True)
        self.commands = self.x.new_zeros((batch, steps, len(x), 3))
        self.graph = None
        vertices, indices, *props = mesh
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            self.surface = model.encode(vertices.to(device), indices.to(device), *props, pitch=pitch)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    stream = _capture_stream(device)
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._forward()
                        self.graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(self.graph, stream=stream):
                            self.outputs = self._forward()
                    stream.synchronize()

    def _forward(self):
        return self.model(self.x, self.gravity, self.floor, self.commands, self.surface)

    @torch.inference_mode()
    def predict(self, public, commands, *, full=False):
        """Return terminal states on CPU, or a single batch of trajectories and event logits."""
        x, gravity, floor = public
        batch = len(self.commands)
        if x.shape != self.x.shape or gravity.shape != (3,) or floor != self.floor:
            raise ValueError("State shape or floor changed. Create a new session.")
        if (commands.ndim != 4 or not len(commands) or commands.shape[1:] != self.commands.shape[1:]
                or (full and len(commands) > batch)):
            raise ValueError("Invalid plan shape or too many plans for full output")
        self.x.copy_(x)
        self.gravity.copy_(gravity)
        if not full:
            final = self.x.new_empty((len(commands), len(x), 13))
        for j, group in enumerate(commands.split(batch)):
            # Branches are independent. Discard padded rows of the last partial batch.
            count = len(group)
            self.commands[:count].copy_(group, non_blocking=True)
            if self.graph is None:
                out = self._forward()
            else:
                self.graph.replay()
                out = self.outputs
            if full:
                return tuple(t[:count].to("cpu", copy=True) for t in out)
            final[j*batch:j*batch+count].copy_(out[0][:count, -1])
        return final.cpu()


@torch.inference_mode()
def check_session(device):
    from .mesh_inputs import scene, schedules
    from .mesh_rollout import MeshRollout

    torch.manual_seed(37)
    model = MeshRollout().eval().requires_grad_(False).to(device)
    initial, mesh = scene("city")
    changed, _ = scene("city", 1)
    assert not torch.equal(initial[0], changed[0])
    batch = 512 if device == "cuda" else 8
    commands = schedules()
    if device == "cpu":
        commands = commands[::200]
    else:
        commands = commands.pin_memory()
    session = MeshSession(model, initial, mesh, batch=batch)
    final = session.predict(initial, commands)
    assert final.isfinite().all()
    ids = [0, batch-1, batch, len(commands)-1]
    previous = session.predict(initial, commands[ids], full=True)
    torch.testing.assert_close(previous[0][:,-1], final[ids], atol=.01, rtol=.01)
    before = tuple(t.clone() for t in previous)
    subset = commands[ids].flip(0)
    actual = session.predict(changed, subset, full=True)
    x, g, f = changed
    with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        expected = model(x.to(device), g.to(device), f, subset.to(device), session.surface)
    for old, saved, a, b in zip(previous, before, actual, expected):
        torch.testing.assert_close(old, saved, atol=0, rtol=0)
        torch.testing.assert_close(a, b.cpu(), atol=.01, rtol=.01)
    torch.testing.assert_close(session.predict(initial, commands), final, atol=0, rtol=0)
    print(device, len(final), "plans, start and command changes, replay and output ownership passed")


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_session("cpu")
    if torch.cuda.is_available():
        check_session("cuda")

