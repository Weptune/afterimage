"""Decision head over public, action-conditioned futures. No optimizer or fitting."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import mlp


@dataclass(frozen=True)
class Futures:
    """One shape per batch. No oracle, labels, hidden state or final search result."""
    margins: torch.Tensor    # B,K,4 signed goal margins (linear, analytic, residual, direct)
    controls: torch.Tensor   # B,K,3,A raw stage controls
    contact: torch.Tensor    # B,K,4,T predicted contact flags
    budget: int              # maximum actions, independent of observed prefix


@dataclass(frozen=True)
class Policy:
    minimum: int = 5
    quorum: int = 3
    commit: float = .85
    deadline: float = .5
    min_gain: float = .10

    def __post_init__(self):
        if not (1 <= self.minimum and 1 <= self.quorum <= 4 and
                .5 <= self.deadline <= self.commit < 1 and 0 <= self.min_gain <= 1):
            raise ValueError('Invalid decision thresholds.')


@dataclass
class Decisions:
    logit: torch.Tensor       # B,K log odds proxy, also used to rank
    scale: torch.Tensor       # B,K normalized margin uncertainty
    ambiguity: torch.Tensor   # B,K highest at the decision boundary
    votes: torch.Tensor       # B,K members predicting success
    gain_logit: torch.Tensor  # B,K expected benefit proxy for continuing after each prefix
    leader: torch.Tensor      # B,K incumbent index after each prefix, -1 if ineligible
    stop: torch.Tensor        # B,K a commit or deadline at this prefix

    def first_stop(self):
        """Return number examined and choice. -1 means no proposal to execute."""
        done = self.stop.any(1)
        last = self.stop.int().argmax(1)
        last = torch.where(done, last, self.stop.size(1)-1)
        choice = self.leader.gather(1, last[:, None]).squeeze(1)
        return last+1, torch.where(done, choice, -1)


class DecisionWorldModel(nn.Module):
    """Encode actions and their predicted outcomes, then decide from prefixes only.

    Initial predictions are deterministic ensemble rules. The zero-initialized
    heads can later learn corrections to boundary location, scale and stopping.
    """
    def __init__(self, width=64, policy=Policy()):
        super().__init__()
        self.policy = policy
        self.actuator = mlp(3, 32, 24)
        self.candidate = mlp(24+4+4+4+4, width, width)
        self.outcome = nn.Linear(width, 2)
        self.continue_head = mlp(2*width+5, width, 1)
        for head in (self.outcome, self.continue_head[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, bank):
        z, u, contact = bank.margins, bank.controls, bank.contact
        b, k, m = z.shape
        if (m != 4 or not 1 <= k <= bank.budget or u.ndim != 4 or u.shape[:3] != (b, k, 3)
                or not u.size(-1) or contact.ndim != 4 or contact.shape[:3] != z.shape
                or not contact.size(-1)):
            raise ValueError('Expected four aligned futures and three control stages per action.')
        if not (z.isfinite().all() and u.isfinite().all() and ((contact == 0) | (contact == 1)).all()):
            raise ValueError('Nonfinite predictions or invalid contact flags.')
        contact = contact.to(z.dtype)
        votes = (z >= 0).sum(-1)
        ordered = z.sort(-1).values
        center = ordered[..., 1:3].mean(-1)
        spread = z.std(-1, unbiased=False)
        mismatch = (contact.amax(2) - contact.amin(2)).mean(-1)
        transitions = contact.diff(dim=-1).abs().sum(-1) / max(contact.size(-1)-1, 1)
        action = self.actuator(torch.asinh(u.transpose(2, 3))).mean(2)
        summary = torch.stack((center.asinh(), spread.asinh(), mismatch, votes/4), -1)
        code = self.candidate(torch.cat((action, z.asinh(), contact.mean(-1), transitions, summary), -1))
        shift, log_scale = self.outcome(code).unbind(-1)
        # A positive floor avoids equating identical model errors with certainty.
        scale = (.10 + spread + .25*mismatch) * log_scale.clamp(-3, 3).exp()
        logit = (center + shift) / scale
        confidence = logit.sigmoid()
        ambiguity = 4*confidence*(1-confidence)
        p = self.policy
        eligible = (votes >= p.quorum) & (confidence >= p.deadline)
        utility = logit.masked_fill(~eligible, -torch.inf)
        best = utility.cummax(1).values
        # Keep the first occurrence on ties. An empty prefix has no leader.
        steps = torch.arange(1, k+1, device=z.device)[None]
        improved = utility > F.pad(best[:, :-1], (1, 0), value=-torch.inf)
        leader = torch.where(improved, steps-1, -1).cummax(1).values
        idx = leader.clamp_min(0)
        leading = code.gather(1, idx[..., None].expand_as(code))
        leading = leading.masked_fill((leader < 0)[..., None], 0.)
        quality = best.sigmoid()
        remaining = (bank.budget-steps).expand(b, -1).to(z.dtype)
        status = torch.stack((quality, (leader >= 0).to(z.dtype), remaining/bank.budget,
                              eligible.float().cumsum(1)/steps, ambiguity.cumsum(1)/steps), -1)
        adjustment = self.continue_head(torch.cat((leading, code.cumsum(1)/steps[..., None],
                                                    status), -1)).squeeze(-1)
        # More room for improvement with a weak incumbent and a long remaining budget.
        prior_gain = (1-quality)*remaining/(remaining+4)
        gain_logit = torch.logit(prior_gain.clamp(1e-6, 1-1e-6)) + adjustment
        stop = ((steps >= p.minimum) & (leader >= 0) & (quality >= p.commit)
                & (gain_logit.sigmoid() <= p.min_gain)) | (remaining == 0)
        return Decisions(logit, scale, ambiguity, votes, gain_logit, leader, stop)


def decision_losses(output, truth):
    """Training objectives only. Call on complete training banks with separate oracle labels."""
    if truth.shape != output.logit.shape or not truth.isfinite().all():
        raise ValueError('Expected finite signed target margins for each candidate.')
    success = truth >= 0
    hit = F.binary_cross_entropy_with_logits(output.logit, success.float())
    # Pairwise logistic ranking, emphasizing hard pairs in the predicted shortlist.
    positive_pair = success.unsqueeze(2) & ~success.unsqueeze(1)
    top = output.logit.detach().argsort(1, descending=True).argsort(1) < 5
    weights = positive_pair.float() * (1 + 3*(top.unsqueeze(2) & top.unsqueeze(1)).float())
    differences = output.logit.unsqueeze(2) - output.logit.unsqueeze(1)
    pairs = (F.softplus(-differences)*weights).sum((1, 2))/weights.sum((1, 2)).clamp_min(1)
    ranking = pairs.sum()/positive_pair.any((1, 2)).sum().clamp_min(1)
    # Laplace location/scale objective for the signed margin.
    location = output.logit*output.scale
    uncertainty = ((truth-location).abs()/output.scale + output.scale.log()+math.log(2)).mean()
    # Only the target sees the suffix. Current selection is treated as fixed.
    solved = success.gather(1, output.leader.clamp_min(0)) & (output.leader >= 0)
    future = success.flip(1).int().cumsum(1).flip(1) > success.int()
    gain = (~solved & future).float()
    continuation = (F.binary_cross_entropy_with_logits(output.gain_logit[:, :-1], gain[:, :-1])
                    if truth.shape[1] > 1 else output.gain_logit.sum()*0)
    return dict(hit=hit, ranking=ranking, uncertainty=uncertainty, continuation=continuation)

