"""Supervised RGB sequence models and a world model with a decision head, sharing one backbone.

The backbone is the latch world model's own pieces: the three-layer convolutional encoder
(48-d code per frame), a token of code + action one-hot + sensor flag, and a causal
Transformer over the whole clip (no gate). Dark frames contribute a zero code and flag 0.

  SequenceClassifier   reads the token sequence up to the decision step and predicts labels with
                       linear heads on the final token. Trained only on the labels.
  DecisionWorldModel   the same Transformer world model as before (pixel prediction loss) plus a
                       linear decision head on the memory at the decision step; the head's loss
                       is added with weight ``decision_weight`` (0 gives the plain world model).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .environment import Action
from .model import _CausalBlock, observation_tensor


class SequenceClassifier(nn.Module):
    def __init__(self, heads, *, latent=48, hidden=128, channels=24, layers=2, nhead=4, context=32, shape=(48, 64),
                 compare=0):
        """compare=K adds K learned comparisons between the final state and every earlier visible
        state (cosine similarity of learned projections). Their maximum and mean over time are
        passed to the heads as extra features, so "is something I see now the same as something
        I saw before" is available to the heads as a single number."""
        super().__init__()
        h, w = shape
        features = channels * 2
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 4, 2, 1), nn.SiLU(), nn.Conv2d(channels, features, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(features, features, 4, 2, 1), nn.SiLU(), nn.Flatten(), nn.Linear(features * (h // 8) * (w // 8), latent))
        self.token_in = nn.Linear(latent + len(Action) + 1, hidden)
        self.pos = nn.Parameter(torch.zeros(1, context, hidden))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([_CausalBlock(hidden, nhead, hidden) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden)
        self.compare = compare
        if compare:
            self.cmp_q = nn.Linear(hidden, compare * 32)
            self.cmp_k = nn.Linear(hidden, compare * 32)
        self.heads = nn.ModuleDict({name: nn.Linear(hidden + 2 * compare, n) for name, n in heads.items()})
        self.recall = None

    def enable_recall(self, context, shape=(24, 32), width=256):
        """Retrospective recall: decode the (downsampled) frame seen at step t from the final state.

        Uses only the agent's own past observations as targets, so it is not privileged
        supervision. It rewards keeping a summary of the whole history in the final state.
        """
        hidden = self.norm.normalized_shape[0]
        self.recall_shape = shape
        self.recall = nn.Sequential(nn.Linear(hidden + context, width), nn.SiLU(),
                                    nn.Linear(width, 3 * shape[0] * shape[1]))

    def tokens(self, frames, actions, visible, stop):
        """frames (B, T+1, H, W, 3) uint8; tokens for steps 0..stop (inclusive), action t follows frame t."""
        b = frames.shape[0]
        vis = torch.as_tensor(visible[:stop + 1], dtype=torch.bool)
        idx = torch.nonzero(vis).flatten()
        codes = torch.zeros(b, stop + 1, self.encoder[-1].out_features)
        if len(idx):
            x = observation_tensor(frames[:, idx].flatten(0, 1), "cpu")
            codes[:, idx] = self.encoder(x).view(b, len(idx), -1)
        act = torch.zeros(b, stop + 1, len(Action))
        prev = actions[:, :stop]                       # the action taken before frame t (none for t = 0)
        act[:, 1:] = F.one_hot(prev.long(), len(Action)).float()
        flag = vis.float().view(1, -1, 1).expand(b, -1, 1)
        return torch.cat((codes, act, flag), -1)

    def comparisons(self, seq, visible, stop):
        """Max and mean cosine similarity between the final state and each earlier visible state."""
        b, t, _ = seq.shape
        q = F.normalize(self.cmp_q(seq[:, -1]).view(b, self.compare, 32), dim=-1)
        k = F.normalize(self.cmp_k(seq[:, :-1]).view(b, t - 1, self.compare, 32), dim=-1)
        sim = torch.einsum("bkd,btkd->btk", q, k)
        mask = torch.as_tensor(visible[:stop], dtype=torch.bool).view(1, -1, 1)
        big = sim.masked_fill(~mask, -2.0).amax(1)
        mean = (sim * mask).sum(1) / mask.sum().clamp(min=1)
        return torch.cat((big, mean), -1)

    def forward(self, frames, actions, visible, stop, return_state=False):
        tok = self.tokens(frames, actions, visible, stop)
        h = self.token_in(tok) + self.pos[:, :tok.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        seq = self.norm(h)
        h = seq[:, -1]
        feats = torch.cat((h, self.comparisons(seq, visible, stop)), -1) if self.compare else h
        out = {name: head(feats) for name, head in self.heads.items()}
        if return_state:
            out["_state"] = h
        return out

    def recall_loss(self, state, frames, visible, stop):
        """Mean L1 between recalled and actual downsampled frames over earlier visible steps."""
        steps = [t for t in range(stop) if visible[t]]
        b = state.shape[0]
        context = self.recall[0].in_features - state.shape[1]
        q = F.one_hot(torch.tensor(steps), context).float()
        x = torch.cat((state[:, None].expand(-1, len(steps), -1), q[None].expand(b, -1, -1)), -1)
        pred = torch.sigmoid(self.recall(x)).view(b, len(steps), 3, *self.recall_shape)
        target = observation_tensor(frames[:, steps].flatten(0, 1), "cpu")
        target = F.adaptive_avg_pool2d(target, self.recall_shape).view(b, len(steps), 3, *self.recall_shape)
        return (pred - target).abs().mean()
