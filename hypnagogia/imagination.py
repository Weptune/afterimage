"""Frozen inference. Dream's public transition has an action-only signature."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .environment import Action
from .model import State, observation_tensor


@dataclass(frozen=True)
class Frame:
    pixels: np.ndarray
    latent: np.ndarray
    memory: np.ndarray
    milliseconds: float


class FrozenPredictor:
    def __init__(self, model):
        self._model = deepcopy(model).eval().requires_grad_(False)
        self.device = next(self._model.parameters()).device

    @torch.inference_mode()
    def observe(self, observation, state=None):
        image = observation_tensor(np.array(observation[None], copy=True), self.device)
        return self._model.condition(image, self._model.initial(image) if state is None else state)

    @torch.inference_mode()
    def predict(self, state, action):
        started = perf_counter()
        encoded = torch.tensor([Action(action)], device=self.device, dtype=torch.long)
        next_state = self._model.transition(state, encoded)
        pixels = self._model.decode(next_state)[0].permute(1, 2, 0).cpu().numpy()
        latent = next_state.latent[0].cpu().numpy().copy()
        memory = next_state.memory[0].cpu().numpy().copy()
        elapsed = (perf_counter() - started) * 1000
        return next_state, Frame(pixels, latent, memory, elapsed)

    def dream(self, observation):
        return Dream(self, self.observe(observation))


class Dream:
    def __init__(self, predictor: FrozenPredictor, state: State):
        self._predictor = predictor
        self._state = state
        self.horizon = 0

    def fork(self):
        # Dynamics create fresh tensors. Sibling branches share only the immutable starting state.
        clone = Dream(self._predictor, self._state)
        clone.horizon = self.horizon
        return clone

    def step(self, action):
        self._state, frame = self._predictor.predict(self._state, action)
        self.horizon += 1
        return frame
