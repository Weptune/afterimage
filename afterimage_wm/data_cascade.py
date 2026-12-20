"""Expose a single decision without siblings, split IDs, or simulator outcomes."""
from pathlib import Path

import numpy as np

from .build_cascade import digest


class CascadeInputs:
    def __init__(self, folder, mode="hidden"):
        folder = Path(folder)
        if mode not in {"hidden", "visible", "geometry", "last_only"}:
            raise ValueError(mode)
        self.mode = mode
        self.fingerprint = digest(folder/"public.npz")
        with np.load(folder/"public.npz") as data:
            self.menu = dict(data)
        self.shape = (len(self.menu["kick"]), 2, 2, 2)
        if mode == "visible":
            with np.load(folder/"uncovered.npz") as f:
                self.visible = f["rgb"]
        if mode == "geometry":
            with np.load(folder/"geometry.npz") as f:
                self.xy = f["xy"]

    def __len__(self):
        return int(np.prod(self.shape))

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        f, g, k, t = np.unravel_index(index, self.shape)
        m = self.menu
        inputs = {key: m[key] for key in ("aims", "offsets", "executions", "seconds")}
        inputs.update(kick=m["kick"][f, k], goal=m["goal"][f, t])
        if self.mode == "geometry":
            inputs["xy"] = self.xy[f, g]
        else:
            if self.mode != "last_only":
                inputs["initial"] = m["rgb"][f, g]
            inputs["current"] = (self.visible[f, g, k] if self.mode == "visible"
                                 else m["covered"][f])
        return {key: value.copy() for key, value in inputs.items()}

    def save(self, path, forecasts):
        values = np.asarray(forecasts)
        if values.shape != (len(self), len(self.menu["aims"])):
            raise ValueError("Expected one utility row per decision in dataset order")
        np.savez_compressed(path, public_sha256=self.fingerprint, mode=self.mode,
                            utility=values.reshape(*self.shape, -1))
