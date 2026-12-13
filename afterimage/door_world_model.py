"""World-model variants and losses for the paired door sequences.

All variants share WorldModel's encoder, posterior, causal Transformer, prior and decoder,
and its condition / transition / decode interface. They differ only in how a returning
observation reduces attention to earlier tokens:

  tagged      no gate; tokens carry the sensor flag (extra comparator)
  whole_frame epistemic_gate_v3="enc_conf": one learned confidence suppresses all earlier tokens
  selective   epistemic_gate_v3="selective": per-token penalty from latent content and odometry
  spatial     selective plus one extra gate input: a shift-tolerant comparison between the
              returning frame's stride-4 feature map and each earlier frame's map

The spatial module adds a 1x1 projection (48 -> 16 channels), a 1x1 saliency head and one
input column in the gate MLP. Supervision is identical for every variant: pixel L1 on
reconstruction of seen frames and on prediction of every next frame, plus the existing
self-supervised confidence target for gated models. No masks, labels or door IDs are used.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .model import WorldModel, observation_tensor

BASE = dict(shape=(48, 64), latent=48, hidden=128, channels=24, kind="transformer",
            observation_head="layernorm", context_window=16, source_tags=True,
            transformer_layers=2, transformer_heads=4, epistemic_v3_alpha=32.0, attn_logit_cap=8.0)
VARIANTS = ("tagged", "whole_frame", "selective", "spatial")


def build_model(variant, context=16):
    base = dict(BASE, context_window=int(context))
    if variant == "tagged":
        return WorldModel(**base)
    if variant == "whole_frame":
        return WorldModel(**base, epistemic_gate_v3="enc_conf")
    if variant == "selective":
        return WorldModel(**base, epistemic_gate_v3="selective")
    if variant == "spatial":
        return SpatialMatchWorldModel(**base, epistemic_gate_v3="selective")
    raise ValueError(f"Unknown variant {variant!r}")


class SpatialMatchWorldModel(WorldModel):
    SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        features = kwargs["channels"] * 2
        self.match_proj = nn.Conv2d(features, 16, 1)
        self.match_saliency = nn.Conv2d(features, 1, 1)
        nn.init.zeros_(self.match_saliency.weight)
        nn.init.zeros_(self.match_saliency.bias)
        self.sel_mlp = nn.Sequential(nn.Linear(16 + 5 + 1, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.constant_(self.sel_mlp[-1].bias, 0.0)
        self._pending = None

    def _maps(self, observation):
        fmap = self.encoder[:4](observation)                 # (B, 48, 12, 16) at stride 4
        proj = F.normalize(self.match_proj(fmap), dim=1)
        weights = torch.softmax(self.match_saliency(fmap).flatten(1), dim=1)
        return proj, weights.view_as(fmap[:, :1])

    def condition(self, observation, state):
        out = super().condition(observation, state)
        maps = state.views if state.views is not None else (None, None, None)
        proj, weights = self._maps(observation)
        return out._replace(views=(maps[0], maps[1], (proj, weights)))

    def initial(self, observation):
        return super().initial(observation)

    def _row(self, current, history):
        """Shift-tolerant saliency-weighted cosine of the current map against each stored map."""
        proj, weights = current
        b, c, h, w = proj.shape
        t = history.shape[1]
        padded = F.pad(history.flatten(0, 1), (1, 1, 1, 1)).view(b, t, c, h + 2, w + 2)
        best = None
        for dy, dx in self.SHIFTS:
            shifted = padded[:, :, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            score = (shifted * proj.unsqueeze(1) * weights.unsqueeze(1)).sum(dim=(2, 3, 4))
            best = score if best is None else torch.maximum(best, score)
        return best                                             # (B, T)

    def transition(self, state, action):
        maps = state.views if state.views is not None else (None, None, None)
        history, compare, current = maps
        b = state.latent.shape[0]
        if current is None:
            proj = state.latent.new_zeros(b, 16, 12, 16)
            current_pair = None
        else:
            proj = current[0]
            current_pair = current
        prev_t = 0 if history is None else history.shape[1]
        row = state.latent.new_zeros(b, prev_t + 1)
        if current_pair is not None and prev_t:
            row[:, :prev_t] = self._row(current_pair, history)
        history = proj.unsqueeze(1) if history is None else torch.cat((history, proj.unsqueeze(1)), dim=1)
        if compare is None:
            compare = row.unsqueeze(1)
        else:
            compare = F.pad(compare, (0, 1))
            compare = torch.cat((compare, row.unsqueeze(1)), dim=1)
        window = self.context_window
        history, compare = history[:, -window:], compare[:, -window:, -window:]
        self._pending = compare
        out = super().transition(state, action)
        self._pending = None
        return out._replace(views=(history, compare, None))

    def _compute_selective_weights(self, h, ctx):
        b, t, _ = h.shape
        qk = self.sel_q(h).unsqueeze(2) * self.sel_k(h).unsqueeze(1)
        from .model import _relative_odometry_features
        from .environment import Action
        odom = _relative_odometry_features(ctx[:, :, self.latent:self.latent + len(Action)]).to(dtype=h.dtype)
        conf_j = ctx[:, :, -1].unsqueeze(1).expand(b, t, t).unsqueeze(-1).to(dtype=h.dtype)
        match = self._pending[:, -t:, -t:].unsqueeze(-1).to(dtype=h.dtype)
        feat = torch.cat((qk, odom, conf_j, match), dim=-1)
        return torch.sigmoid(self.sel_mlp(feat).squeeze(-1))

    def decode(self, state):
        return self.decoder(torch.cat((state.memory, state.latent), dim=-1))


def door_losses(model, frames, actions, visible, *, train_conf_loss=True, keep_predictions=None):
    """Pixel L1 losses for clips sharing one visibility schedule.

    ``frames`` (B, 17, H, W, 3) uint8 clean targets, ``actions`` (B, 16) long, ``visible`` a
    length-17 list of bools. Dark frames are never passed to the model. Returns
    (reconstruction, prediction, predictions) where predictions holds decoded next-frame
    predictions at the indices in ``keep_predictions``.
    """
    batch, count = frames.shape[:2]
    targets = observation_tensor(frames.flatten(0, 1), frames.device).unflatten(0, (batch, count))
    state = model.initial(targets[:, 0])
    reconstruction, prediction, conf_losses, kept = [], [], [], {}
    gated = getattr(model, "epistemic_gate_v3", None) is not None and model.source_tags
    for t in range(count - 1):
        if visible[t]:
            obs = targets[:, t]
            recontact = t > 0 and not visible[t - 1]
            if train_conf_loss and recontact and gated:
                with torch.no_grad():
                    zeros_mem = torch.zeros_like(state.memory)
                    gray = torch.full_like(obs, 128.0 / 255.0)
                    z_fresh = model.posterior(torch.cat((model.encoder(obs), zeros_mem), dim=-1))
                    z_gray = model.posterior(torch.cat((model.encoder(gray), zeros_mem), dim=-1))
                    dec_fresh = model.decoder(torch.cat((zeros_mem, z_fresh), dim=-1))
                    dec_gray = model.decoder(torch.cat((zeros_mem, z_gray), dim=-1))
                    err_obs = (dec_fresh - obs).abs().mean(dim=(1, 2, 3))
                    err_gray = (dec_gray - obs).abs().mean(dim=(1, 2, 3))
                    target = ((err_gray - err_obs) / (0.70 * err_gray + 1e-4)).clamp(0.0, 1.0).unsqueeze(-1)
                logit = model.conf_head(model.encoder(obs).detach())
                conf_losses.append(F.binary_cross_entropy_with_logits(logit.float(), target.float()))
            state = model.condition(obs, state)
            reconstruction.append(F.l1_loss(model.decode(state), obs))
        state = model.transition(state, actions[:, t])
        decoded = model.decode(state)
        prediction.append(F.l1_loss(decoded, targets[:, t + 1]))
        if keep_predictions is not None and t + 1 in keep_predictions:
            kept[t + 1] = decoded
    rec = torch.stack(reconstruction).mean()
    pred = torch.stack(prediction).mean()
    if conf_losses:
        pred = pred + 0.1 * torch.stack(conf_losses).mean()
    return rec, pred, kept
