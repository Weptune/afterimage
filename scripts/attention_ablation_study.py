"""Causal layer-selective masking and attention logit-bias sweep on Causal Transformers.

Runs two fast mechanistic ablations on existing dev19_kv_mitigation worlds (1_960_000..1_960_099)
across all 5 seeds of transformer-blind and transformer-tagged-redark (zero retraining):
  1. Layer-selective stale-key masking: standard vs mask_L0_only vs mask_L1_only vs mask_both
  2. Attention logit-bias sweep: subtract alpha in {0.0, 0.5, 1.0, 2.0, 4.0, 8.0, inf} from
     stale pre-recontact imagined key logits in both layers, testing the ln(12) ≈ 2.48 dilution
     threshold predicting why bounded soft source tags fail against 12:1 stale-key dilution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action
from afterimage.model import State
from afterimage.training import checkpoint

SEEDS = (1729, 1730, 1731, 1732, 1733)
ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf"))


def _block_with_bias(block, x: torch.Tensor, stale_mask: torch.Tensor | None, alpha: float) -> torch.Tensor:
    b, t, d = x.shape
    h = block.norm1(x)
    qkv = block.qkv(h).view(b, t, 3, block.nhead, block.head_dim)
    q, k, v = qkv.unbind(dim=2)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (block.head_dim ** -0.5)
    causal = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal, float("-inf"))
    if stale_mask is not None and bool(stale_mask.any()) and alpha > 0.0:
        km = stale_mask.to(device=x.device, dtype=torch.bool)
        stale_block = (~km).unsqueeze(1) & km.unsqueeze(0)
        if math.isinf(alpha):
            scores = scores.masked_fill(stale_block, float("-inf"))
        else:
            scores = scores - stale_block.to(scores.dtype) * float(alpha)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
    x = x + block.proj(out)
    x = x + block.ffn(block.norm2(x))
    return x


def _step_custom(model, state: State, action_int: int, stale_mask: list[bool], layer_alphas: tuple[float, float]) -> State:
    act = torch.tensor([action_int], device=state.latent.device, dtype=torch.long)
    encoded = F.one_hot(act, len(Action)).to(state.latent.dtype)
    flag_val = 1.0 if (model.source_tags and state.observed) else 0.0
    flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
    tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
    ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
    if ctx.shape[1] > model.context_window:
        ctx = ctx[:, -model.context_window:, :]
    sm = stale_mask[-model.context_window:]
    sm_t = torch.tensor(sm, device=state.latent.device, dtype=torch.bool)
    with torch.inference_mode():
        h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
        for blk, alp in zip(model.dynamics, layer_alphas):
            h = _block_with_bias(blk, h, sm_t, alp)
        h = model.ctx_norm(h)
        memory = torch.tanh(h[:, -1, :])
        return State(memory, model.prior(memory), None, ctx, False)


def eval_family(family: str, ckpt_tmpl: str, *, dev_base: int = 1_960_000, n_worlds: int = 100, blind: int = 12) -> dict:
    torch.set_num_threads(1)
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    calib_seeds = list(range(c.SPLITS["calib"], c.SPLITS["calib"] + 100))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))

    layer_configs = {
        "standard": (0.0, 0.0),
        "mask_L0_only": (float("inf"), 0.0),
        "mask_L1_only": (0.0, float("inf")),
        "mask_both": (float("inf"), float("inf")),
    }
    alpha_configs = {("inf" if math.isinf(a) else f"{a:.1f}"): (a, a) for a in ALPHAS}
    all_cfgs = {**layer_configs, **{f"alpha_{k}": v for k, v in alpha_configs.items()}}

    per_seed = {}
    for seed in SEEDS:
        model, snap = checkpoint(Path(ckpt_tmpl.format(seed=seed)), "cpu")
        shape = tuple(snap["config"]["model"]["shape"])
        h_dim = model.hidden
        _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=blind, shape=shape)
        direction = mh.fit_wall_direction(model, calib_seeds, blind=blind, shape=shape)

        # Precompute post-recontact states for all 100 worlds once
        pre_worlds = []
        for s in eval_seeds:
            base_agent, ev0, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
            y0 = int(ev0.wall_ahead())
            obs0 = c.Observation(ev0.world.observe(), step0 + 1)
            arm_states, _ = mh.build_arm_states(base_agent.state, direction, world_seed=s, edit_scale=1.0)
            ctx_len = int(base_agent.state.context.shape[1])
            obs_n = min(mh.OBSERVED_PREFIX_TOKENS, ctx_len)
            stale0 = [False] * obs_n + [True] * (ctx_len - obs_n)
            re_states = {}
            for arm in ("base", "wall", "no_wall"):
                ag = c.Agent(model)
                ag.persistence = 0.0
                ag.state = arm_states[arm]
                ag.see(obs0)
                re_states[arm] = ag.state
            pre_worlds.append((y0, stale0, re_states))

        seed_out = {}
        for name, l_alphas in all_cfgs.items():
            sw_h4, brier_ca_h4, base_brier_h4 = [], [], []
            for y0, stale0, re_states in pre_worlds:
                st = dict(re_states)
                sm = list(stale0)
                for _ in range(4):
                    sm = (sm + [False])[-model.context_window:]
                    for arm in ("base", "wall", "no_wall"):
                        st[arm] = _step_custom(model, st[arm], int(Action.WAIT), sm, l_alphas)
                pb = float(latent_probe(st["base"].latent[0].cpu().numpy()))
                pw = float(latent_probe(st["wall"].latent[0].cpu().numpy()))
                pn = float(latent_probe(st["no_wall"].latent[0].cpu().numpy()))
                pc, pa = (pn, pw) if y0 == 1 else (pw, pn)
                sw_h4.append(pw - pn)
                brier_ca_h4.append((pc - y0) ** 2 - (pa - y0) ** 2)
                base_brier_h4.append((pb - y0) ** 2)
            seed_out[name] = {
                "shift_h4": mh._boot_ci(np.array(sw_h4), boots=4000, seed=1729),
                "brier_ca_h4": mh._boot_ci(np.array(brier_ca_h4), boots=4000, seed=1730),
                "base_brier_h4": float(np.mean(base_brier_h4)),
            }
        per_seed[str(seed)] = seed_out

    agg = {"family": family, "configs": {}, "per_seed": per_seed}
    print(f"=== Attention Layer & Logit-Bias Ablation: {family} (5 seeds, dev19 stat h=4) ===")
    for name in all_cfgs:
        bs = [per_seed[str(s)][name] for s in SEEDS]
        agg["configs"][name] = {
            "shift_mean": float(np.mean([b["shift_h4"]["mean"] for b in bs])),
            "shift_pos_ci": sum(1 for b in bs if b["shift_h4"]["ci95"][0] > 0),
            "brier_ca_mean": float(np.mean([b["brier_ca_h4"]["mean"] for b in bs])),
            "base_brier_mean": float(np.mean([b["base_brier_h4"] for b in bs])),
        }
        r = agg["configs"][name]
        print(f"  {name:14s} | shift={r['shift_mean']:+.4f} ({r['shift_pos_ci']}/5)  brierCA={r['brier_ca_mean']:+.4f}  baseBrier={r['base_brier_mean']:.4f}")
    return agg


def main() -> None:
    results = {}
    for fam, tmpl in (
        ("transformer-blind", "runs/transformer-blind-20261208/s{seed}/sequence/step-003000.pt"),
        ("transformer-tagged", "runs/transformer-tagged-20261208/s{seed}/sequence/step-003000.pt"),
        ("transformer-tagged-redark", "runs/transformer-tagged-redark-20261208/s{seed}/sequence/step-003000.pt"),
    ):
        results[fam] = eval_family(fam, tmpl)
    out_path = Path("docs/evidence/arch-compare-20261208/attention-ablation.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
