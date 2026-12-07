"""Compact deterministic recurrent state-space model."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .environment import Action
from .view_memory import ViewMemory, Views


class State(NamedTuple):
    memory: torch.Tensor
    latent: torch.Tensor
    views: Views | None = None


class WorldModel(nn.Module):
    def __init__(self, shape, latent, hidden, channels, kind="recurrent", observation_head="plain",
                 view_memory=False, view_code_width=0):
        super().__init__()
        height, width = shape
        if min(shape) < 8 or height % 8 or width % 8:
            raise ValueError("Observation height and width must be positive multiples of eight")
        if kind not in ("recurrent", "feedforward"):
            raise ValueError(f"Unknown dynamics model {kind!r}")
        if observation_head not in ("plain", "layernorm"):
            raise ValueError(f"Unknown observation head {observation_head!r}")
        self.kind, self.hidden, self.latent = kind, hidden, latent
        self.view_memory = ViewMemory(width, height, view_code_width) if view_memory else None
        features = channels * 2
        base = (features, height // 8, width // 8)
        flattened = base[0] * base[1] * base[2]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, features, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(features, features, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(flattened, latent),
        )
        head = [nn.Linear(latent + hidden, latent)]
        if observation_head == "layernorm":
            # Normalize each example independently and keep both arms parameter-matched.
            head.append(nn.LayerNorm(latent, elementwise_affine=False))
        self.posterior = nn.Sequential(*head, nn.Tanh())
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
                     observation.new_zeros(observation.shape[0], self.latent),
                     self.view_memory.initial(observation) if self.view_memory else None)

    def condition(self, observation, state):
        memory = state.memory if self.kind == "recurrent" else torch.zeros_like(state.memory)
        code = self.encoder(observation)
        return State(memory, self.posterior(torch.cat((code, memory), dim=-1)),
                     self.view_memory.observe(state.views, observation) if self.view_memory else None)

    def transition(self, state, action):
        encoded = F.one_hot(action, len(Action)).to(state.latent.dtype)
        values = torch.cat((state.latent, encoded), dim=-1)
        memory = self.dynamics(values, state.memory) if self.kind == "recurrent" else self.dynamics(values)
        return State(memory, self.prior(memory),
                     self.view_memory.advance(state.views, action) if self.view_memory else None)

    def decode(self, state):
        fallback = self.decoder(torch.cat((state.memory, state.latent), dim=-1))
        return self.view_memory.read(state.views, fallback) if self.view_memory else fallback


def observation_tensor(frames, device):
    """Convert uint8 NHWC frames to float NCHW on the chosen device."""
    return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float().div_(255)


def sequence_losses(model, frames, actions, *, reset=False, blind_steps=0):
    """Predict frame t+1 before conditioning on it; backpropagate through the clip."""
    batch, count = frames.shape[:2]
    if not 0 <= blind_steps < count or (reset and blind_steps):
        raise ValueError("Blind suffix requires a valid horizon and continuous recurrent state")
    normalized = observation_tensor(frames.flatten(0, 1), frames.device).unflatten(0, (batch, count))
    reconstruction, prediction = [], []
    state = model.initial(normalized[:, 0])
    for t in range(count - 1):
        current = normalized[:, t]
        if reset:
            state = model.initial(current)
        # Condition once on the anchor at the start of the blind suffix.
        # Subsequent real frames serve only as prediction targets.
        if t <= count - 1 - blind_steps:
            state = model.condition(current, state)
            reconstruction.append(F.l1_loss(model.decode(state), current))
        state = model.transition(state, actions[:, t])
        prediction.append(F.l1_loss(model.decode(state), normalized[:, t + 1]))
    return torch.stack(reconstruction).mean(), torch.stack(prediction).mean()
