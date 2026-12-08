"""Layer-by-Layer Causal KV Ablation on 100% Unedited Donor Swaps (dev20).

Tests whether blocking pre-recontact KV keys ONLY in Layer i (flush_L{i}_only)
versus all layers (flush_all) eliminates unedited donor-swap latent afterimages
on dev20 (100 independent disjoint pairs, zero synthetic edits, persistence=0.0).
Supports arbitrary transformer depths (e.g. 2-layer and 4-layer models).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action, build_map, fingerprint
from afterimage.model import State
from afterimage.training import checkpoint
from scripts.attention_ablation_study import _block_with_bias

SEEDS = (1729, 1730, 1731, 1732, 1733)
HORIZONS = (0, 2, 4)


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def _step_layer_masked(model, state: State, action: int, pre_mask: list[bool], block_layers: set[int]) -> State:
    """Run one causal Transformer transition masking pre_mask keys ONLY in block_layers."""
    act = torch.tensor([int(action)], device=state.latent.device, dtype=torch.long)
    encoded = F.one_hot(act, len(Action)).to(state.latent.dtype)
    flag_val = 1.0 if (model.source_tags and state.observed) else 0.0
    flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
    tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
    ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
    if ctx.shape[1] > model.context_window:
        ctx = ctx[:, -model.context_window:, :]
    sm_t = torch.tensor(pre_mask[-model.context_window:], device=state.latent.device, dtype=torch.bool)
    with torch.inference_mode():
        h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
        for li, blk in enumerate(model.dynamics):
            h = _block_with_bias(blk, h, sm_t, float("inf") if li in block_layers else 0.0)
        h = model.ctx_norm(h)
        memory = torch.tanh(h[:, -1, :])
        return State(memory, model.prior(memory), None, ctx, False)


def eval_family(family: str, ckpt_template: str, *, dev_base: int = 1_970_000, n_pairs: int = 100, blind: int = 12) -> dict:
    torch.set_num_threads(1)
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(dev_base + 2 * i, dev_base + 2 * i + 1) for i in range(n_pairs)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}
    assert len(fp_eval) == 2 * n_pairs and not (fp_probe & fp_eval)

    per_seed = {}
    cfg_names = None

    for seed in SEEDS:
        ckpt = Path(ckpt_template.format(seed=seed))
        model, snap = checkpoint(ckpt, "cpu")
        shape = tuple(snap["config"]["model"]["shape"])
        n_layers = len(model.dynamics)
        h_dim = model.hidden
        win = model.context_window
        _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=blind, shape=shape)

        cfgs: dict[str, set[int]] = {"standard": set()}
        for li in range(n_layers):
            cfgs[f"flush_L{li}_only"] = {li}
        cfgs["flush_all"] = set(range(n_layers))
        if cfg_names is None:
            cfg_names = list(cfgs.keys())

        # Precompute post-recontact states once per pair
        pre_pairs = []
        for s_target, s_donor in pair_seeds:
            ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=blind, shape=shape)
            ag_donor, _, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=blind, shape=shape)
            assert obs_a == obs_d and dream_a == dream_d
            truth_0 = int(ev_target.wall_ahead())
            p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
            p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
            obs = c.Observation(ev_target.world.observe(), step0 + 1)

            a_own = copy.deepcopy(ag_own); a_own.persistence = 0.0
            a_swap = copy.deepcopy(ag_own); a_swap.state = copy.deepcopy(ag_donor.state); a_swap.persistence = 0.0
            a_own.see(obs)
            a_swap.see(obs)
            ctx_len = int(a_swap.state.context.shape[1])
            pre_mask0 = [True] * ctx_len
            pre_pairs.append((truth_0, p_own_pre, p_donor_pre, a_own.state, a_swap.state, pre_mask0))

        seed_out = {}
        for name, block_set in cfgs.items():
            by_h = {h: [] for h in HORIZONS}
            for truth_0, p_own_pre, p_donor_pre, st_own0, st_swap0, pm0 in pre_pairs:
                so, ss = st_own0, st_swap0
                pm = list(pm0)
                for h in range(0, max(HORIZONS) + 1):
                    if h > 0:
                        pm = (pm + [False])[-win:]
                        so = _step_layer_masked(model, so, int(Action.WAIT), pm, block_set)
                        ss = _step_layer_masked(model, ss, int(Action.WAIT), pm, block_set)
                    if h in by_h:
                        po = float(latent_probe(so.latent[0].cpu().numpy()))
                        ps = float(latent_probe(ss.latent[0].cpu().numpy()))
                        by_h[h].append((truth_0, p_own_pre, p_donor_pre, po, ps))

            cfg_res = {}
            for h in HORIZONS:
                rows = by_h[h]
                pre_d = np.array([x[2] - x[1] for x in rows])
                post_d = np.array([x[4] - x[3] for x in rows])
                r_val = float(np.corrcoef(pre_d, post_d)[0, 1]) if (np.std(pre_d) > 1e-12 and np.std(post_d) > 1e-12) else 0.0
                opp = [x for x in rows if int(x[2] > 0.5) != x[0]]
                opp_db = np.array([_brier(x[4], x[0]) - _brier(x[3], x[0]) for x in opp])
                own_brier = float(np.mean([_brier(x[3], x[0]) for x in rows]))
                cfg_res[str(h)] = {
                    "pearson_r": r_val,
                    "opp_brier": mh._boot_ci(opp_db, boots=2000, seed=1729 + 17 * h),
                    "own_brier": own_brier,
                }
            seed_out[name] = cfg_res
        per_seed[str(seed)] = seed_out

    agg = {"family": family, "n_layers": n_layers, "configs": {}, "per_seed": per_seed}
    print(f"=== Unedited Donor-Swap Layer Ablation: {family} ({n_layers}L, 5 seeds, dev20) ===")
    for name in cfg_names:
        agg["configs"][name] = {}
        for h in HORIZONS:
            hs = str(h)
            bs = [per_seed[str(s)][name][hs] for s in SEEDS]
            agg["configs"][name][hs] = {
                "pearson_r_mean": float(np.mean([b["pearson_r"] for b in bs])),
                "opp_brier_mean": float(np.mean([b["opp_brier"]["mean"] for b in bs])),
                "opp_brier_pos_ci": sum(1 for b in bs if b["opp_brier"]["ci95"][0] > 0),
                "own_brier_mean": float(np.mean([b["own_brier"] for b in bs])),
            }
        h2 = agg["configs"][name]["2"]
        h4 = agg["configs"][name]["4"]
        print(f"  {name:14s} | h=2: r={h2['pearson_r_mean']:+.3f} opp_dB={h2['opp_brier_mean']:+.3f}({h2['opp_brier_pos_ci']}/5) ownB={h2['own_brier_mean']:.4f} "
              f"| h=4: r={h4['pearson_r_mean']:+.3f} opp_dB={h4['opp_brier_mean']:+.3f}({h4['opp_brier_pos_ci']}/5) ownB={h4['own_brier_mean']:.4f}")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", nargs="+", default=["transformer-blind", "transformer-tagged", "transformer-tagged-redark"])
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/arch-compare-20261208/unedited-layer-ablation.json"))
    args = ap.parse_args()

    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for fam in args.families:
        cand1 = Path(f"runs/{fam}-20261208/s1729/sequence/step-003000.pt")
        tmpl = (
            f"runs/{fam}-20261208/s{{seed}}/sequence/step-003000.pt"
            if cand1.exists()
            else f"runs/{fam}-20261208/s{{seed}}/step-003000.pt"
        )
        out[fam] = eval_family(fam, tmpl)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
