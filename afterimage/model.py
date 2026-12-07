"""Compact deterministic recurrent state-space model."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .environment import Action


class State(NamedTuple):
    memory: torch.Tensor
    latent: torch.Tensor


class WorldModel(nn.Module):
    def __init__(self, shape, latent, hidden, channels, kind="recurrent"):
        super().__init__()
        height, width = shape
        if min(shape) < 8 or height % 8 or width % 8:
            raise ValueError("Observation height and width must be positive multiples of eight")
        if kind not in ("recurrent", "feedforward"):
            raise ValueError(f"Unknown dynamics model {kind!r}")
        self.kind, self.hidden, self.latent = kind, hidden, latent
        features = channels * 2
        base = (features, height // 8, width // 8)
        flattened = base[0] * base[1] * base[2]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, features, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(features, features, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(flattened, latent),
        )
        self.posterior = nn.Sequential(nn.Linear(latent + hidden, latent), nn.Tanh())
        self.dynamics = (
            nn.GRUCell(latent + len(Action), hidden) if kind == "recurrent"
            else nn.Sequential(nn.Linear(latent + len(Action), hidden), nn.Tanh())
        )
        self.prior = nn.Sequential(nn.Linear(hidden, latent), nn.Tanh())
        self.decoder = nn.Sequential(
            nn.Linear(hidden + latent, flattened), nn.Unflatten(1, base), nn.SiLU(),
            nn.ConvTranspose2d(features, features, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(features, channels, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def initial(self, observation):
        return State(observation.new_zeros(observation.shape[0], self.hidden),
                     observation.new_zeros(observation.shape[0], self.latent))

    def condition(self, observation, state):
        memory = state.memory if self.kind == "recurrent" else torch.zeros_like(state.memory)
        code = self.encoder(observation)
        return State(memory, self.posterior(torch.cat((code, memory), dim=-1)))

    def transition(self, state, action):
        encoded = F.one_hot(action, len(Action)).to(state.latent.dtype)
        values = torch.cat((state.latent, encoded), dim=-1)
        memory = self.dynamics(values, state.memory) if self.kind == "recurrent" else self.dynamics(values)
        return State(memory, self.prior(memory))

    def decode(self, state):
        return self.decoder(torch.cat(state, dim=-1))


def observation_tensor(frames, device):
    """Convert uint8 NHWC frames to float NCHW on the chosen device."""
    return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float().div_(255)


def sequence_losses(model, frames, actions, *, reset=False):
    """Predict frame t+1 before conditioning on it; backpropagate through the clip."""
    batch, count = frames.shape[:2]
    normalized = observation_tensor(frames.flatten(0, 1), frames.device).unflatten(0, (batch, count))
    reconstruction, prediction = [], []
    state = model.initial(normalized[:, 0])
    for t in range(count - 1):
        current = normalized[:, t]
        if reset:
            state = model.initial(current)
        observed = model.condition(current, state)
        reconstruction.append(F.l1_loss(model.decode(observed), current))
        state = model.transition(observed, actions[:, t])
        prediction.append(F.l1_loss(model.decode(state), normalized[:, t + 1]))
    return torch.stack(reconstruction).mean(), torch.stack(prediction).mean()
