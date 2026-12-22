"""Goal-conditioned action generator and cheap predictions of three goal observations."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import mlp


@dataclass(frozen=True)
class Response:
    # One world, R rules, D normalized control directions, A actuators.
    reference: torch.Tensor    # (R,3) normalized errors at three stage boundaries
    jacobian: torch.Tensor     # (R,3,D,3) observed response to each stage pulse
    equal: torch.Tensor        # (R,) two-sided tolerance or one-sided upper bound
    inverse: torch.Tensor      # (D*3,R) damped endpoint inverse
    basis: torch.Tensor        # (D,A) directions in normalized actuator coordinates
    features: torch.Tensor     # (D,R,F) metadata, including units and actuator type
    motion: torch.Tensor       # (3,nv,D,3) tangent displacements from reference poses
    stages: int = 3            # a launch uses only the first control slot


@dataclass(frozen=True)
class Bank:
    controls: torch.Tensor     # (K,3,A) normalized, bounded, direct controls
    coefficients: torch.Tensor # (K,D,3) coordinates in the probe basis
    forecast: torch.Tensor     # (K,R,3) approximate normalized goal errors
    score: torch.Tensor        # (K,) ranking score, not a calibrated probability
    displacement: torch.Tensor # (K,3,nv) stage poses relative to the reference


class ActionProposal(nn.Module):
    """Shared across actuator counts and worlds. All final corrections start at zero."""
    def __init__(self, width=64):
        super().__init__()
        self.condition = mlp(9+3+1+8, width, width)
        self.transport = mlp(width+6, width, width)
        self.update = mlp(2*width, width, 3)
        self.action = mlp(width+3, width, width)
        self.readout = mlp(width+3, width, 4)
        for layer in (self.update[-1], self.readout[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def context(self, world):
        d, r = world.basis.size(0), len(world.reference)
        response = world.jacobian.permute(2, 0, 1, 3).reshape(d, r, 9)
        goal = torch.cat((world.reference.asinh(), world.equal[:, None].float()), -1)
        return self.condition(torch.cat((response.asinh(), goal.expand(d, -1, -1),
                                         world.features), -1))

    def predict(self, world, context, coeff):
        """Can also score recorded actions independently of the generator."""
        k, d, _ = coeff.shape
        r = len(world.reference)
        y = coeff.flatten(1) @ world.jacobian.reshape(3*r, 3*d).T
        y = y.view(k, r, 3) + world.reference
        pairs = torch.cat((context.expand(k, -1, -1, -1),
                           coeff[:, :, None].expand(-1, -1, r, -1)), -1)
        pooled = self.action(pairs).mean(1)
        delta = self.readout(torch.cat((pooled, y.asinh()), -1))
        forecast = y + delta[..., :3]
        end = forecast[..., -1]
        cost = torch.where(world.equal, end.abs(), end.clamp_min(0))
        utility = 1 - cost + delta[..., 3]
        return forecast, utility.amin(1) + .1*utility.mean(1)

    def forward(self, world, noise):
        # Five interleaved strata. The final one always explores the whole box.
        k, d, _ = noise.shape
        context = self.context(world)
        mode = (torch.arange(k, device=noise.device) % 5)[:, None, None]
        broad = mode == 4
        scale = torch.where(mode == 0, .035, torch.where(mode == 1, .18, 1.))
        base = torch.where(mode == 2, .85*noise.mean(-1, keepdim=True)+.15*noise, noise)
        base = base * scale
        end = base.flatten(1) @ world.jacobian[:, -1].reshape(len(world.reference), -1).T
        error = end + world.reference[:, -1]
        # Aim slightly inside inequalities. Leave already comfortable margins alone.
        error = torch.where(world.equal, error, (error-.5).clamp_min(0))
        correction = (error @ world.inverse.T).view(k, d, 3)
        prior = base - correction
        z = self.transport(torch.cat((context.mean(1).expand(k, -1, -1),
                                      noise, prior.asinh()), -1))
        shift = self.update(torch.cat((z, z.mean(1, keepdim=True).expand_as(z)), -1))
        coeff = torch.where(broad, noise, prior + shift)
        if world.stages == 1:
            # Inactive controls cannot affect ranking, diversity or forecasts.
            coeff = F.pad(coeff[..., :1], (0, 2))
            noise = F.pad(noise[..., :1], (0, 2))
        # Orthogonal subspace samples are rescaled per stage, preserving the
        # linear map from coefficients to the physical commands being scored.
        u = coeff.transpose(1, 2) @ world.basis
        divisor = u.abs().amax(-1, keepdim=True).clamp_min(1.)
        # A hard clamp can turn thousands of saturated single-axis actions
        # into the very same sequence. Blend inward only on saturated stages.
        coeff = coeff / divisor.transpose(1, 2)
        random_extent = (noise.transpose(1, 2) @ world.basis).abs().amax(-1, keepdim=True)
        interior = noise/random_extent.clamp_min(1.).transpose(1, 2)
        mix = (divisor.transpose(1, 2) > 1.) * torch.where(mode == 0, .03, .25)
        coeff = torch.lerp(coeff, interior, mix)
        u = coeff.transpose(1, 2) @ world.basis
        forecast, score = self.predict(world, context, coeff)
        displacement = coeff.flatten(1) @ world.motion.flatten(2).flatten(0, 1).T
        return Bank(u.clamp(-1, 1), coeff, forecast, score, displacement.view(k, 3, -1))


def proposal_losses(model, world, bank, teacher_coeff, observed, passed):
    """Offline objectives. Teacher actions may come from a separate search.

    Supervise predictions at fixed recorded controls, never differentiate a
    simulator label through the generator. Use successful controls as a set of
    targets for a fresh bank of latents, independent of the teacher actions.
    """
    n = len(passed)
    if (not n or teacher_coeff.shape != (n, *bank.coefficients.shape[1:])
            or observed.shape != (n, *bank.forecast.shape[1:])
            or passed.shape != (n,) or passed.dtype != torch.bool
            or not torch.isfinite(observed).all() or not torch.isfinite(teacher_coeff).all()):
        raise ValueError('Expected aligned, finite native labels.')
    teacher_coeff = teacher_coeff.detach()
    prediction, score = model.predict(world, model.context(world), teacher_coeff)
    targets = teacher_coeff[passed].transpose(1, 2) @ world.basis
    if len(targets):
        x = bank.controls.flatten(1)
        distances = [torch.cdist(y.flatten(1), x).amin(1) for y in targets.split(128)]
        imitation = torch.cat(distances).mean() / x.size(1)**.5
    else:
        imitation = bank.controls.sum()*0
    return dict(imitation=imitation,
                forecast=F.smooth_l1_loss(prediction, observed.detach()),
                success=F.binary_cross_entropy_with_logits(score, passed.float()))
