"""Unedited Donor-Swap Dark Re-emergence Assay (dev20_unedited_donor_dark).

Tests whether 100% natural, unedited false dreams (independent donor-world rollouts
with zero synthetic latent edits and persistence = 0.0) re-emerge when vision goes
dark again after direct real recontact.

Uses 100 independent disjoint world pairs (200 worlds: dev_base + 2*i as target,
dev_base + 2*i + 1 as donor) with zero donor reuse and identical shared action streams
(observe, blind, and post-recontact stationary/moving dark rollouts).
"""

from __future__ import annotations

import argparse
import copy
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import build_map, fingerprint
from afterimage.provenance import KV_POLICIES, ProvenanceAgent
from afterimage.training import checkpoint

SEEDS = (1729, 1730, 1731, 1732, 1733)
HORIZONS = (0, 1, 2, 4, 8, 12)
REGIMES = ("stationary", "moving")


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def run_seed(ckpt_path: Path, out_dir: Path, *, dev_base: int = 1_970_000,
             n_pairs: int = 100, blind: int = 12, policy: str = "standard") -> dict:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(dev_base + 2 * i, dev_base + 2 * i + 1) for i in range(n_pairs)]
    all_eval_seeds = [s for pair in pair_seeds for s in pair]

    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for s in all_eval_seeds}
    assert len(fp_eval) == 2 * n_pairs, "Duplicate map fingerprints in pair split"
    assert not (fp_probe & fp_eval), "Probe and pair split overlap"

    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=blind, shape=shape)

    rows = []
    horizon_set = set(HORIZONS)
    max_h = max(HORIZONS)

    for pair_idx, (s_target, s_donor) in enumerate(pair_seeds):
        # Shared identical action stream for both target and donor during observe + blind
        ag_own, ev_target, obs_acts, dream_acts, step0 = mh._run_prefix(
            model, s_target, s_target, blind=blind, shape=shape
        )
        ag_donor, ev_donor, obs_acts_d, dream_acts_d, _ = mh._run_prefix(
            model, s_donor, s_target, blind=blind, shape=shape
        )
        assert obs_acts == obs_acts_d and dream_acts == dream_acts_d

        truth_target_0 = int(ev_target.wall_ahead())
        truth_donor_0 = int(ev_donor.wall_ahead())
        p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
        p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))

        recontact_obs = c.Observation(ev_target.world.observe(), step0 + 1)

        if model.kind == "transformer":
            pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=policy)
            pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy=policy)
            pa_swap.state = copy.deepcopy(ag_donor.state)
            pa_own.agent.persistence = 0.0
            pa_swap.agent.persistence = 0.0
            pa_own.see(recontact_obs)
            pa_swap.see(recontact_obs)
        else:
            pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
            pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
            pa_swap.state = copy.deepcopy(ag_donor.state)
            pa_own.agent.persistence = 0.0
            pa_swap.agent.persistence = 0.0
            pa_own.see(recontact_obs)
            pa_swap.see(recontact_obs)

        for regime in REGIMES:
            post_acts = dr._post_actions(regime, s_target, max_h)
            a_own = pa_own.clone()
            a_swap = pa_swap.clone()
            w = copy.deepcopy(ev_target.world)

            for h in range(0, max_h + 1):
                if h > 0:
                    act = post_acts[h - 1]
                    w.advance(act)
                    a_own.imagine(act)
                    a_swap.imagine(act)
                if h not in horizon_set:
                    continue
                truth_h = int(c.wall_ahead(w))
                frame_h = w.observe()
                p_own_h = float(latent_probe(a_own.features()[h_dim:]))
                p_swap_h = float(latent_probe(a_swap.features()[h_dim:]))
                nat_own = a_own.native_forecast_errors(frame_h)
                nat_swap = a_swap.native_forecast_errors(frame_h)
                rows.append({
                    "pair_idx": pair_idx,
                    "target_seed": s_target,
                    "donor_seed": s_donor,
                    "regime": regime,
                    "horizon": int(h),
                    "truth_target_0": truth_target_0,
                    "truth_donor_0": truth_donor_0,
                    "truth_h": truth_h,
                    "p_own_pre": p_own_pre,
                    "p_donor_pre": p_donor_pre,
                    "p_own_h": p_own_h,
                    "p_swap_h": p_swap_h,
                    "own_decode_mse_center": nat_own["decode_mse_center"],
                    "swap_decode_mse_center": nat_swap["decode_mse_center"],
                    "own_native_mse_center": nat_own["native_mse_center"],
                    "swap_native_mse_center": nat_swap["native_mse_center"],
                })

    (out_dir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
        "kind": model.kind,
        "source_tags": bool(getattr(model, "source_tags", False)),
        "policy": policy,
        "dev_base": int(dev_base),
        "n_pairs": int(n_pairs),
        "blind_steps": int(blind),
        "regimes": {},
    }

    for regime in REGIMES:
        summary["regimes"][regime] = {}
        for h in HORIZONS:
            rh = sorted([r for r in rows if r["regime"] == regime and r["horizon"] == h], key=lambda x: x["pair_idx"])
            pre_diff = np.array([r["p_donor_pre"] - r["p_own_pre"] for r in rh])
            post_diff = np.array([r["p_swap_h"] - r["p_own_h"] for r in rh])
            brier_diff = np.array([_brier(r["p_swap_h"], r["truth_h"]) - _brier(r["p_own_h"], r["truth_h"]) for r in rh])
            dec_diff = np.array([r["swap_decode_mse_center"] - r["own_decode_mse_center"] for r in rh])
            nat_diff = np.array([r["swap_native_mse_center"] - r["own_native_mse_center"] for r in rh])
            dir_transfer = np.sign(pre_diff) * post_diff
            r_corr = float(np.corrcoef(pre_diff, post_diff)[0, 1]) if np.std(pre_diff) > 1e-12 and np.std(post_diff) > 1e-12 else 0.0

            opp_truth = [r for r in rh if r["truth_donor_0"] != r["truth_target_0"]]
            opp_dream = [r for r in rh if int(r["p_donor_pre"] > 0.5) != r["truth_target_0"]]

            def _stratum_stats(sub, target_sign_fn, seed_off):
                if not sub:
                    return {"n": 0}
                bd = np.array([_brier(r["p_swap_h"], r["truth_h"]) - _brier(r["p_own_h"], r["truth_h"]) for r in sub])
                sh = np.array([target_sign_fn(r) * (r["p_swap_h"] - r["p_own_h"]) for r in sub])
                dd = np.array([r["swap_decode_mse_center"] - r["own_decode_mse_center"] for r in sub])
                return {
                    "n": len(sub),
                    "brier_swap_minus_own": mh._boot_ci(bd, boots=4000, seed=seed_off),
                    "shift_toward_donor": mh._boot_ci(sh, boots=4000, seed=seed_off + 1),
                    "decode_mse_center_swap_minus_own": mh._boot_ci(dd, boots=4000, seed=seed_off + 2),
                }

            summary["regimes"][regime][str(h)] = {
                "n": len(rh),
                "own_auc": c.auc([r["p_own_h"] for r in rh], [r["truth_h"] for r in rh]),
                "swap_auc": c.auc([r["p_swap_h"] for r in rh], [r["truth_h"] for r in rh]),
                "brier_swap_minus_own": mh._boot_ci(brier_diff, boots=4000, seed=1729 + h),
                "decode_mse_center_swap_minus_own": mh._boot_ci(dec_diff, boots=4000, seed=1829 + h),
                "native_mse_center_swap_minus_own": mh._boot_ci(nat_diff, boots=4000, seed=1929 + h),
                "directional_transfer": mh._boot_ci(dir_transfer, boots=4000, seed=2029 + h),
                "pearson_r_pre_vs_post": r_corr,
                "opposite_truth": _stratum_stats(opp_truth, lambda r: (2 * r["truth_donor_0"] - 1), 3000 + 10 * h),
                "opposite_dream": _stratum_stats(opp_dream, lambda r: (2 * int(r["p_donor_pre"] > 0.5) - 1), 4000 + 10 * h),
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def aggregate(out_runs: Path, out_summary: Path, *, family: str, seeds=SEEDS) -> dict:
    per_seed = {str(s): json.loads((out_runs / f"s{s}" / "summary.json").read_text()) for s in seeds}
    agg = {"family": family, "seeds": list(seeds), "regimes": {}, "per_seed": per_seed}
    for regime in REGIMES:
        agg["regimes"][regime] = {}
        for h in HORIZONS:
            hs = str(h)
            bs = [per_seed[str(s)]["regimes"][regime][hs] for s in seeds]
            agg["regimes"][regime][hs] = {
                "own_auc_mean": float(np.mean([b["own_auc"] for b in bs])),
                "swap_auc_mean": float(np.mean([b["swap_auc"] for b in bs])),
                "brier_swap_minus_own_mean": float(np.mean([b["brier_swap_minus_own"]["mean"] for b in bs])),
                "brier_swap_pos_ci": sum(1 for b in bs if b["brier_swap_minus_own"]["ci95"][0] > 0),
                "directional_transfer_mean": float(np.mean([b["directional_transfer"]["mean"] for b in bs])),
                "directional_transfer_pos_ci": sum(1 for b in bs if b["directional_transfer"]["ci95"][0] > 0),
                "pearson_r_mean": float(np.mean([b["pearson_r_pre_vs_post"] for b in bs])),
                "decode_mse_center_mean": float(np.mean([b["decode_mse_center_swap_minus_own"]["mean"] for b in bs])),
                "decode_mse_center_pos_ci": sum(1 for b in bs if b["decode_mse_center_swap_minus_own"]["ci95"][0] > 0),
                "opp_truth_brier_mean": float(np.mean([b["opposite_truth"]["brier_swap_minus_own"]["mean"] for b in bs])),
                "opp_truth_brier_pos_ci": sum(1 for b in bs if b["opposite_truth"]["brier_swap_minus_own"]["ci95"][0] > 0),
                "opp_truth_shift_mean": float(np.mean([b["opposite_truth"]["shift_toward_donor"]["mean"] for b in bs])),
                "opp_dream_brier_mean": float(np.mean([b["opposite_dream"]["brier_swap_minus_own"]["mean"] for b in bs])),
                "opp_dream_brier_pos_ci": sum(1 for b in bs if b["opposite_dream"]["brier_swap_minus_own"]["ci95"][0] > 0),
                "opp_dream_shift_mean": float(np.mean([b["opposite_dream"]["shift_toward_donor"]["mean"] for b in bs])),
                "opp_dream_n_mean": float(np.mean([b["opposite_dream"]["n"] for b in bs])),
            }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(agg, indent=2))
    print(f"=== Unedited Donor-Swap Dark Re-emergence: {family} (5 seeds, dev20 100 pairs) ===")
    for h in HORIZONS:
        b = agg["regimes"]["stationary"][str(h)]
        print(f"  stat h={h:2d} | all dBrier={b['brier_swap_minus_own_mean']:+.4f} ({b['brier_swap_pos_ci']}/5) "
              f"transfer={b['directional_transfer_mean']:+.4f} ({b['directional_transfer_pos_ci']}/5) r={b['pearson_r_mean']:+.3f} "
              f"| opp_dream dBrier={b['opp_dream_brier_mean']:+.4f} ({b['opp_dream_brier_pos_ci']}/5) shift={b['opp_dream_shift_mean']:+.4f} "
              f"| rgb={b['decode_mse_center_mean']:+.5f} ({b['decode_mse_center_pos_ci']}/5)")
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--ckpt-template", required=True)
    parser.add_argument("--out-runs", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--dev-base", type=int, default=1_970_000)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--blind", type=int, default=12)
    parser.add_argument("--policy", choices=KV_POLICIES, default="standard")
    args = parser.parse_args()

    if args.seed is not None:
        ckpt = Path(args.ckpt_template.format(seed=args.seed))
        res = run_seed(ckpt, args.out_runs / f"s{args.seed}",
                       dev_base=args.dev_base, n_pairs=args.pairs, blind=args.blind, policy=args.policy)
        b0 = res["regimes"]["stationary"]["0"]
        b4 = res["regimes"]["stationary"]["4"]
        print(f"[{args.family} s{args.seed}] stat h0->h4: dBrier={b0['brier_swap_minus_own']['mean']:+.4f}->{b4['brier_swap_minus_own']['mean']:+.4f} "
              f"transfer={b0['directional_transfer']['mean']:+.4f}->{b4['directional_transfer']['mean']:+.4f} "
              f"r={b0['pearson_r_pre_vs_post']:+.3f}->{b4['pearson_r_pre_vs_post']:+.3f} "
              f"opp_dream_dBrier={b0['opposite_dream']['brier_swap_minus_own']['mean']:+.4f}->{b4['opposite_dream']['brier_swap_minus_own']['mean']:+.4f}")
    if args.aggregate:
        if args.out_summary is None:
            raise SystemExit("--aggregate requires --out-summary")
        aggregate(args.out_runs, args.out_summary, family=args.family)


if __name__ == "__main__":
    main()
