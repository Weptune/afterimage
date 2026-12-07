"""Action-indexed visual memory for rotations at a fixed position."""

from typing import NamedTuple

import torch
from torch import nn

from .environment import Action


class Views(NamedTuple):
    images: torch.Tensor
    seen: torch.Tensor
    heading: torch.Tensor


class ViewMemory(nn.Module):
    slots = 24  # The simulator completes a revolution in 24 turn actions.

    def __init__(self, width, height, code_width=0):
        super().__init__()
        self.pixels_per_turn = nn.Parameter(torch.tensor(width / 8.0))
        self.height = height
        self.code_width = code_width
        if code_width:
            self.encoder = nn.Sequential(nn.Linear(3 * height, 64), nn.SiLU(), nn.Linear(64, code_width))
            self.decoder = nn.Sequential(nn.Linear(code_width, 96), nn.SiLU(), nn.Linear(96, 3 * height), nn.Sigmoid())

    def encode_view(self, image):
        if not self.code_width:
            return image
        columns = image.flatten(1, 2).transpose(1, 2)
        return self.encoder(columns).transpose(1, 2).unsqueeze(2)

    def decode_view(self, code):
        if not self.code_width:
            return code
        columns = self.decoder(code.squeeze(2).transpose(1, 2))
        return columns.transpose(1, 2).unflatten(1, (3, self.height))

    def initial(self, obs):
        b = len(obs)
        shape = (self.code_width, 1, obs.shape[-1]) if self.code_width else obs.shape[1:]
        return Views(obs.new_zeros(b, self.slots, *shape),
                     torch.zeros(b, self.slots, dtype=torch.bool, device=obs.device),
                     torch.zeros(b, dtype=torch.long, device=obs.device))

    def observe(self, views, image):
        slot = torch.arange(self.slots, device=image.device) == views.heading[:, None]
        return Views(torch.where(slot[:, :, None, None, None], self.encode_view(image)[:, None], views.images),
                     views.seen | slot, views.heading)

    def advance(self, views, action):
        turn = (action == Action.RIGHT).long() - (action == Action.LEFT).long()
        stationary = (action != Action.FORWARD) & (action != Action.BACKWARD)
        return Views(views.images, views.seen & stationary[:, None], (views.heading + turn) % self.slots)

    def warp(self, images, offsets, valid, fallback):
        # For each output column gather the two source columns around its bearing.
        b, n, channels, height, width = images.shape
        x = torch.arange(width, device=images.device, dtype=images.dtype)
        source = x + offsets[:, :, None] * self.pixels_per_turn
        low = source.floor().long()
        def columns(index):
            indices = index.clamp(0, width - 1)[:, :, None, None, :].expand(b, n, channels, height, width)
            return images.gather(-1, indices)
        rgb = torch.lerp(columns(low), columns(low + 1), (source - low)[:, :, None, None, :])
        # Favor the center of the source view where perspective distortion is lowest.
        weight = (1 - ((source - (width - 1) / 2) / (width / 2)).abs()).clamp_min(0)
        weight = weight * valid[:, :, None] * (source >= 0) * (source <= width - 1)
        weight = weight[:, :, None, None, :]
        total = weight.sum(1)
        return torch.where(total > 0, (weight * rgb).sum(1) / total.clamp_min(1e-8), fallback)

    def read(self, views, fallback):
        rows = torch.arange(len(fallback), device=fallback.device)
        slots = torch.arange(self.slots, device=fallback.device)
        distance = (views.heading[:, None] - slots) % self.slots
        left = distance.masked_fill(~views.seen, self.slots).argmin(1)
        right = ((-distance) % self.slots).masked_fill(~views.seen, self.slots).argmin(1)
        near = torch.stack((left, right), dim=1)
        offsets = (views.heading[:, None] - near + self.slots // 2) % self.slots - self.slots // 2
        neighbors = self.decode_view(views.images[rows[:, None], near].flatten(0, 1)).unflatten(0, (-1, 2))
        warped = self.warp(neighbors, offsets, views.seen[rows[:, None], near], fallback)
        exact = views.seen[rows, views.heading]
        return torch.where(exact[:, None, None, None], self.decode_view(views.images[rows, views.heading]), warped)
