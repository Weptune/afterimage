"""Mechanistic attention-mass diagnostic for Causal Transformer world models.

Measures the exact fraction of softmax attention weight placed by the final query token
at post-recontact dark horizons h in {1, 2, 4, 8, 12} onto four provenance buckets:
  - pre_observed: real observed prefix tokens before the blind gap
  - stale_imagined: pre-recontact imagined tokens (discredited at recontact)
  - recontact_obs: the fresh real recontact observation token
  - post_imagined: post-recontact dark rollout tokens generated after recontact

Runs across all 5 seeds of both transformer-blind and transformer-tagged on dev17
(1940000..1940099) without touching final cohorts A or B.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afterimage import contamination as c
from afterimage import matched_history as mh
from afterimage.environment import Action
from afterimage.training import checkpoint

SEEDS = (1729, 1730, 1731, 1732, 1733)
HORIZONS = (1, 2, 4, 8, 12)
BUCKETS = ("pre_observed", "stale_imagined", "recontact_obs", "post_imagined")


def _extract_last_query_attn(model, ctx: torch.Tensor) -> list[np.ndarray]:
    """Return list (per layer) of mean-over-heads attention weights from final query (shape (T,))."""
    with torch.inference_mode():
        h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
        layer_attns = []
        for blk in model.dynamics:
            b, t, d = h.shape
            hn = blk.norm1(h)
            qkv = blk.qkv(hn).view(b, t, 3, blk.nhead, blk.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (blk.head_dim ** -0.5)
            mask = torch.triu(torch.ones(t, t, device=h.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)  # (B, H, T, T)
            last_q = attn[0, :, -1, :].mean(dim=0).cpu().numpy().astype(np.float64)
            layer_attns.append(last_q)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
            h = h + blk.proj(out)
            h = h + blk.ffn(blk.norm2(h))
        return layer_attns


def measure_seed(ckpt_path: Path, *, dev_base: int = 1_940_000, n_worlds: int = 100, blind: int = 12) -> dict:
    torch.set_num_threads(1)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    win = model.context_window
    n_layers = len(model.dynamics)

    # Accumulate per layer, per horizon, per bucket
    acc = {
        str(li): {str(h): {b: [] for b in BUCKETS} for h in HORIZONS}
        for li in range(n_layers)
    }

    for s in range(dev_base, dev_base + n_worlds):
        ag, ev, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
        # Token provenance tags for current ctx (length = min(OBSERVE_STEPS + blind, win))
        ctx_len = int(ag.state.context.shape[1])
        obs_n = min(mh.OBSERVED_PREFIX_TOKENS, ctx_len)
        prov = ["pre_observed"] * obs_n + ["stale_imagined"] * (ctx_len - obs_n)

        # Direct real recontact
        ag.see(c.Observation(ev.world.observe(), step0 + 1))

        for h in range(1, max(HORIZONS) + 1):
            was_obs = bool(ag.state.observed)
            ag.imagine(Action.WAIT)
            prov.append("recontact_obs" if was_obs else "post_imagined")
            if len(prov) > win:
                prov = prov[-win:]
            if h in HORIZONS:
                layer_attns = _extract_last_query_attn(model, ag.state.context)
                for li, w in enumerate(layer_attns):
                    assert len(w) == len(prov)
                    sums = {b: 0.0 for b in BUCKETS}
                    for p, val in zip(prov, w):
                        sums[p] += float(val)
                    for b in BUCKETS:
                        acc[str(li)][str(h)][b].append(sums[b])

    out = {"n_layers": n_layers, "n_worlds": n_worlds, "layers": {}}
    for li in range(n_layers):
        out["layers"][str(li)] = {}
        for h in HORIZONS:
            out["layers"][str(li)][str(h)] = {
                b: float(np.mean(acc[str(li)][str(h)][b])) for b in BUCKETS
            }
    return out


def main() -> None:
    results = {}
    for fam, tmpl in (
        ("transformer-blind", "runs/transformer-blind-20261208/s{seed}/sequence/step-003000.pt"),
        ("transformer-tagged", "runs/transformer-tagged-20261208/s{seed}/sequence/step-003000.pt"),
        ("transformer-tagged-redark", "runs/transformer-tagged-redark-20261208/s{seed}/sequence/step-003000.pt"),
    ):
        per_seed = {}
        for s in SEEDS:
            per_seed[str(s)] = measure_seed(Path(tmpl.format(seed=s)))
        n_layers = per_seed[str(SEEDS[0])]["n_layers"]
        mean_layers = {}
        for li in range(n_layers):
            mean_layers[str(li)] = {}
            for h in HORIZONS:
                mean_layers[str(li)][str(h)] = {
                    b: float(np.mean([per_seed[str(s)]["layers"][str(li)][str(h)][b] for s in SEEDS]))
                    for b in BUCKETS
                }
        results[fam] = {"mean": mean_layers, "per_seed": per_seed}
        print(f"=== Attention Mass on Stale Imagined vs Recontact Observed: {fam} (5 seeds, dev17) ===")
        for li in range(n_layers):
            for h in (1, 2, 4, 8):
                row = mean_layers[str(li)][str(h)]
                print(f"  L{li} h={h:2d}: pre_obs={row['pre_observed']:.3f}  stale_imag={row['stale_imagined']:.3f}  recontact_obs={row['recontact_obs']:.3f}  post_imag={row['post_imagined']:.3f}")

    out_path = Path("docs/evidence/arch-compare-20261208/attention-mass.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
