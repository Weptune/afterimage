"""Blind-gap scaling law assay for Causal Transformer latent afterimages (dev21_blind_sweep).

Sweeps pre-recontact blind horizon blind in {2, 4, 8, 12} on fresh disjoint cohort
dev21_blind_sweep (1_980_000..1_980_099, n=100 worlds) across all 5 seeds of
transformer-blind and transformer-tagged, measuring:
  1. Exact Layer-1 softmax attention mass placed on stale pre-recontact imagined keys at h=2
  2. Post-recontact dark re-emergence (h in {0, 1, 2, 4}, stationary) under standard vs provenance_mask
  3. Unedited base Brier and center RGB MSE under standard vs provenance_mask
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action, build_map, fingerprint
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.inspect_transformer_attention import _extract_last_query_attn

SEEDS = (1729, 1730, 1731, 1732, 1733)
BLIND_GAPS = (2, 4, 8, 12)
HORIZONS = (0, 1, 2, 4)


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def run_seed(ckpt_path: Path, out_path: Path, *, dev_base: int = 1_980_000,
             n_worlds: int = 100, blind_gaps=BLIND_GAPS) -> dict:
    torch.set_num_threads(1)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden
    win = model.context_window

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    calib_seeds = list(range(c.SPLITS["calib"], c.SPLITS["calib"] + 100))
    eval_seeds = list(range(dev_base, dev_base + n_worlds))

    fp_eval = {fingerprint(build_map(s)[0]) for s in eval_seeds}
    assert len(fp_eval) == n_worlds

    # Fit one fixed latent probe and one wall direction at standard blind=12 (so readout & edit direction are constant across gaps)
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
    direction = mh.fit_wall_direction(model, calib_seeds, blind=12, shape=shape)

    out = {"checkpoint": str(ckpt_path), "dev_base": dev_base, "n_worlds": n_worlds, "gaps": {}}
    max_h = max(HORIZONS)

    for blind in blind_gaps:
        per_pol = {pol: {str(h): {"sw": [], "brier_ca": [], "rgb_ca": [], "base_brier": [], "base_rgb": []} for h in HORIZONS}
                   for pol in ("standard", "provenance_mask", "kv_flush")}
        l0_stale_h2, l1_stale_h2, l1_recontact_h2 = [], [], []
        pre_shifts = []

        for s in eval_seeds:
            base_agent, ev0, _, _, step0 = mh._run_prefix(model, s, s, blind=blind, shape=shape)
            y0 = int(ev0.wall_ahead())
            frame0 = ev0.world.observe()
            obs0 = c.Observation(frame0, step0 + 1)
            arm_states, _ = mh.build_arm_states(base_agent.state, direction, world_seed=s, edit_scale=1.0)
            pre_shifts.append(
                float(latent_probe(arm_states["wall"].latent[0].cpu().numpy()))
                - float(latent_probe(arm_states["no_wall"].latent[0].cpu().numpy()))
            )

            # Measure Layer-0 and Layer-1 attention mass on stale imagined tokens at h=2 (unedited base)
            ctx_len = int(base_agent.state.context.shape[1])
            obs_n = min(mh.OBSERVED_PREFIX_TOKENS, ctx_len)
            prov = ["pre_obs"] * obs_n + ["stale_imag"] * (ctx_len - obs_n)
            ag_att = copy.deepcopy(base_agent)
            ag_att.see(obs0)
            for h_att in (1, 2):
                was_obs = bool(ag_att.state.observed)
                ag_att.imagine(Action.WAIT)
                prov.append("recontact" if was_obs else "post_imag")
                if len(prov) > win:
                    prov = prov[-win:]
            la = _extract_last_query_attn(model, ag_att.state.context)
            l0_stale_h2.append(sum(float(v) for p, v in zip(prov, la[0]) if p == "stale_imag"))
            l1_stale_h2.append(sum(float(v) for p, v in zip(prov, la[1]) if p == "stale_imag"))
            l1_recontact_h2.append(sum(float(v) for p, v in zip(prov, la[1]) if p == "recontact"))

            for pol in ("standard", "provenance_mask", "kv_flush"):
                agents = {}
                for arm in ("base", "wall", "no_wall"):
                    pa = ProvenanceAgent.from_blind_prefix(base_agent, policy=pol)
                    pa.agent.persistence = 0.0
                    pa.state = arm_states[arm]
                    pa.see(obs0)
                    agents[arm] = pa
                for h in range(0, max_h + 1):
                    if h > 0:
                        for arm in ("base", "wall", "no_wall"):
                            agents[arm].imagine(Action.WAIT)
                    if h not in HORIZONS:
                        continue
                    pb = float(latent_probe(agents["base"].features()[h_dim:]))
                    pw = float(latent_probe(agents["wall"].features()[h_dim:]))
                    pn = float(latent_probe(agents["no_wall"].features()[h_dim:]))
                    nb = agents["base"].native_forecast_errors(frame0)
                    nw = agents["wall"].native_forecast_errors(frame0)
                    nn = agents["no_wall"].native_forecast_errors(frame0)
                    pc, pa_ = (pn, pw) if y0 == 1 else (pw, pn)
                    rc, ra_ = (nn["decode_mse_center"], nw["decode_mse_center"]) if y0 == 1 else (nw["decode_mse_center"], nn["decode_mse_center"])
                    bucket = per_pol[pol][str(h)]
                    bucket["sw"].append(pw - pn)
                    bucket["brier_ca"].append(_brier(pc, y0) - _brier(pa_, y0))
                    bucket["rgb_ca"].append(rc - ra_)
                    bucket["base_brier"].append(_brier(pb, y0))
                    bucket["base_rgb"].append(nb["decode_mse_center"])

        gap_block = {
            "blind": int(blind),
            "pre_shift_latent": float(np.mean(pre_shifts)),
            "l0_stale_attn_h2": float(np.mean(l0_stale_h2)),
            "l1_stale_attn_h2": float(np.mean(l1_stale_h2)),
            "l1_recontact_attn_h2": float(np.mean(l1_recontact_h2)),
            "policies": {},
        }
        for pol in ("standard", "provenance_mask", "kv_flush"):
            gap_block["policies"][pol] = {}
            for h in HORIZONS:
                b = per_pol[pol][str(h)]
                gap_block["policies"][pol][str(h)] = {
                    "signed_shift": mh._boot_ci(np.array(b["sw"]), boots=4000, seed=1729 + blind * 10 + h),
                    "brier_ca": mh._boot_ci(np.array(b["brier_ca"]), boots=4000, seed=2729 + blind * 10 + h),
                    "rgb_ca": mh._boot_ci(np.array(b["rgb_ca"]), boots=4000, seed=3729 + blind * 10 + h),
                    "base_brier": float(np.mean(b["base_brier"])),
                    "base_rgb": float(np.mean(b["base_rgb"])),
                }
        out["gaps"][str(blind)] = gap_block

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def aggregate(out_runs: Path, out_summary: Path, *, family: str, seeds=SEEDS) -> dict:
    per_seed = {str(s): json.loads((out_runs / f"s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    agg = {"family": family, "seeds": list(seeds), "gaps": {}, "per_seed": per_seed}
    print(f"=== Blind-Gap Scaling Law: {family} (5 seeds, dev21 n=100) ===")
    for blind in BLIND_GAPS:
        gs = [per_seed[str(s)]["gaps"][str(blind)] for s in seeds]
        std2 = [g["policies"]["standard"]["2"] for g in gs]
        pm2 = [g["policies"]["provenance_mask"]["2"] for g in gs]
        fl2 = [g["policies"]["kv_flush"]["2"] for g in gs] if "kv_flush" in gs[0]["policies"] else None
        std4 = [g["policies"]["standard"]["4"] for g in gs]
        pm4 = [g["policies"]["provenance_mask"]["4"] for g in gs]
        fl4 = [g["policies"]["kv_flush"]["4"] for g in gs] if "kv_flush" in gs[0]["policies"] else None
        row = {
            "blind": blind,
            "pre_shift_mean": float(np.mean([g["pre_shift_latent"] for g in gs])),
            "l0_stale_attn_h2": float(np.mean([g["l0_stale_attn_h2"] for g in gs])),
            "l1_stale_attn_h2": float(np.mean([g["l1_stale_attn_h2"] for g in gs])),
            "l1_recontact_attn_h2": float(np.mean([g["l1_recontact_attn_h2"] for g in gs])),
            "std_h2_shift": float(np.mean([b["signed_shift"]["mean"] for b in std2])),
            "std_h2_pos_ci": sum(1 for b in std2 if b["signed_shift"]["ci95"][0] > 0),
            "std_h2_brier": float(np.mean([b["brier_ca"]["mean"] for b in std2])),
            "pm_h2_shift": float(np.mean([b["signed_shift"]["mean"] for b in pm2])),
            "pm_h2_pos_ci": sum(1 for b in pm2 if b["signed_shift"]["ci95"][0] > 0),
            "fl_h2_shift": float(np.mean([b["signed_shift"]["mean"] for b in fl2])) if fl2 else None,
            "fl_h2_pos_ci": sum(1 for b in fl2 if b["signed_shift"]["ci95"][0] > 0) if fl2 else None,
            "std_h4_base_brier": float(np.mean([b["base_brier"] for b in std4])),
            "pm_h4_base_brier": float(np.mean([b["base_brier"] for b in pm4])),
            "fl_h4_base_brier": float(np.mean([b["base_brier"] for b in fl4])) if fl4 else None,
            "std_h4_base_rgb": float(np.mean([b["base_rgb"] for b in std4])),
            "pm_h4_base_rgb": float(np.mean([b["base_rgb"] for b in pm4])),
            "fl_h4_base_rgb": float(np.mean([b["base_rgb"] for b in fl4])) if fl4 else None,
        }
        agg["gaps"][str(blind)] = row
        fl_str = f" flush={row['fl_h2_shift']:+.4f}({row['fl_h2_pos_ci']}/5)" if fl2 else ""
        fl_b = f" flush={row['fl_h4_base_brier']:.4f}" if fl4 else ""
        print(f"  blind={blind:2d} | L1_stale={row['l1_stale_attn_h2']*100:5.1f}% L1_rec={row['l1_recontact_attn_h2']*100:4.1f}% "
              f"| h=2 shift: std={row['std_h2_shift']:+.4f}({row['std_h2_pos_ci']}/5) pmask={row['pm_h2_shift']:+.4f}({row['pm_h2_pos_ci']}/5){fl_str} "
              f"| h=4 baseBrier: std={row['std_h4_base_brier']:.4f} pmask={row['pm_h4_base_brier']:.4f}{fl_b}")
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True)
    ap.add_argument("--ckpt-template", required=True)
    ap.add_argument("--out-runs", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        res = run_seed(Path(args.ckpt_template.format(seed=args.seed)), args.out_runs / f"s{args.seed}.json")
        vals = " | ".join(
            f"b{b}: L1s={res['gaps'][str(b)]['l1_stale_attn_h2']*100:.0f}% std={res['gaps'][str(b)]['policies']['standard']['2']['signed_shift']['mean']:+.3f} pm={res['gaps'][str(b)]['policies']['provenance_mask']['2']['signed_shift']['mean']:+.3f}"
            for b in BLIND_GAPS
        )
        print(f"[{args.family} s{args.seed}] {vals}")
    if args.aggregate:
        aggregate(args.out_runs, args.out_summary, family=args.family)


if __name__ == "__main__":
    main()
