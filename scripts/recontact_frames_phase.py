"""Multi-Frame Recontact Phase Boundary (B vs R) on Unedited Donor Swaps (dev20).

Measures how many consecutive real recontact observations R in {1, 2, 4, 8}
are required to extinguish unedited donor-swap latent afterimages across
blind gap lengths B in {4, 8, 12} (100 independent disjoint pairs, zero
synthetic edits, persistence = 0.0).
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

SEEDS = (1729, 1730, 1731, 1732, 1733)
BLIND_GAPS = (4, 8, 12)
RECONTACT_COUNTS = (1, 2, 4, 8)
DARK_HORIZONS = (0, 2, 4)


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def run_seed(ckpt_path: Path, out_path: Path, *, dev_base: int = 1_970_000, n_pairs: int = 100,
             blind_gaps: tuple[int, ...] = BLIND_GAPS,
             r_counts: tuple[int, ...] = RECONTACT_COUNTS) -> dict:
    torch.set_num_threads(1)
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(dev_base + 2 * i, dev_base + 2 * i + 1) for i in range(n_pairs)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}
    assert len(fp_eval) == 2 * n_pairs
    assert not (fp_probe & fp_eval)

    # Single canonical readout fit at blind=12 (same as dev20)
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)

    grid: dict[str, dict[str, dict]] = {}
    max_r = max(r_counts)
    max_h = max(DARK_HORIZONS)
    r_set = set(r_counts)
    h_set = set(DARK_HORIZONS)

    for blind in blind_gaps:
        acc: dict[tuple[int, int], list[dict]] = {
            (r_cnt, h): [] for r_cnt in r_counts for h in DARK_HORIZONS
        }
        for s_target, s_donor in pair_seeds:
            ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(
                model, s_target, s_target, blind=blind, shape=shape
            )
            ag_donor, ev_donor, obs_d, dream_d, _ = mh._run_prefix(
                model, s_donor, s_target, blind=blind, shape=shape
            )
            assert obs_a == obs_d and dream_a == dream_d

            truth_0 = int(ev_target.wall_ahead())
            p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
            p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))

            pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
            pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy="standard")
            pa_swap.state = copy.deepcopy(ag_donor.state)
            pa_own.agent.persistence = 0.0
            pa_swap.agent.persistence = 0.0

            w = copy.deepcopy(ev_target.world)
            cur_step = step0
            for r_idx in range(1, max_r + 1):
                if r_idx > 1:
                    # Stationary WAIT while camera stays ON to collect consecutive real frames
                    w.advance(Action.WAIT)
                    pa_own.imagine(Action.WAIT)
                    pa_swap.imagine(Action.WAIT)
                cur_step += 1
                obs = c.Observation(w.observe(), cur_step)
                pa_own.see(obs)
                pa_swap.see(obs)

                if r_idx in r_set:
                    a_own = pa_own.clone()
                    a_swap = pa_swap.clone()
                    for h in range(0, max_h + 1):
                        if h > 0:
                            a_own.imagine(Action.WAIT)
                            a_swap.imagine(Action.WAIT)
                        if h in h_set:
                            p_own_h = float(latent_probe(a_own.features()[h_dim:]))
                            p_swap_h = float(latent_probe(a_swap.features()[h_dim:]))
                            acc[(r_idx, h)].append({
                                "truth": truth_0,
                                "p_own_pre": p_own_pre,
                                "p_donor_pre": p_donor_pre,
                                "p_own_h": p_own_h,
                                "p_swap_h": p_swap_h,
                            })

        grid[str(blind)] = {}
        for r_cnt in r_counts:
            grid[str(blind)][str(r_cnt)] = {}
            for h in DARK_HORIZONS:
                rows = acc[(r_cnt, h)]
                pre_diff = np.array([x["p_donor_pre"] - x["p_own_pre"] for x in rows])
                post_diff = np.array([x["p_swap_h"] - x["p_own_h"] for x in rows])
                r_corr = float(np.corrcoef(pre_diff, post_diff)[0, 1]) if (np.std(pre_diff) > 1e-12 and np.std(post_diff) > 1e-12) else 0.0
                brier_all = np.array([_brier(x["p_swap_h"], x["truth"]) - _brier(x["p_own_h"], x["truth"]) for x in rows])
                opp = [x for x in rows if int(x["p_donor_pre"] > 0.5) != x["truth"]]
                brier_opp = np.array([_brier(x["p_swap_h"], x["truth"]) - _brier(x["p_own_h"], x["truth"]) for x in opp])
                grid[str(blind)][str(r_cnt)][str(h)] = {
                    "pearson_r": r_corr,
                    "brier_all": mh._boot_ci(brier_all, boots=2000, seed=1729 + 31 * blind + 7 * r_cnt + h),
                    "opp_n": len(opp),
                    "opp_brier": mh._boot_ci(brier_opp, boots=2000, seed=2729 + 31 * blind + 7 * r_cnt + h),
                    "own_auc": c.auc([x["p_own_h"] for x in rows], [x["truth"] for x in rows]),
                    "swap_auc": c.auc([x["p_swap_h"] for x in rows], [x["truth"] for x in rows]),
                }

    out = {"checkpoint": str(ckpt_path), "dev_base": dev_base, "n_pairs": n_pairs, "grid": grid}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def aggregate(out_runs: Path, out_summary: Path, *, family: str, seeds=SEEDS,
              blind_gaps: tuple[int, ...] = BLIND_GAPS,
              r_counts: tuple[int, ...] = RECONTACT_COUNTS) -> dict:
    per_seed = {str(s): json.loads((out_runs / f"s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    agg = {"family": family, "seeds": list(seeds), "blind_gaps": list(blind_gaps), "r_counts": list(r_counts), "grid": {}, "per_seed": per_seed}
    print(f"=== B vs R Phase Boundary: {family} (5 seeds, dev20 unedited 100 pairs) ===")
    for b in blind_gaps:
        bs_str = str(b)
        agg["grid"][bs_str] = {}
        line_r = []
        line_db = []
        for r_cnt in r_counts:
            rs_str = str(r_cnt)
            agg["grid"][bs_str][rs_str] = {}
            for h in DARK_HORIZONS:
                hs = str(h)
                blocks = [per_seed[str(s)]["grid"][bs_str][rs_str][hs] for s in seeds]
                agg["grid"][bs_str][rs_str][hs] = {
                    "pearson_r_mean": float(np.mean([x["pearson_r"] for x in blocks])),
                    "brier_all_mean": float(np.mean([x["brier_all"]["mean"] for x in blocks])),
                    "brier_all_pos_ci": sum(1 for x in blocks if x["brier_all"]["ci95"][0] > 0),
                    "opp_brier_mean": float(np.mean([x["opp_brier"]["mean"] for x in blocks])),
                    "opp_brier_pos_ci": sum(1 for x in blocks if x["opp_brier"]["ci95"][0] > 0),
                    "own_auc_mean": float(np.mean([x["own_auc"] for x in blocks])),
                    "swap_auc_mean": float(np.mean([x["swap_auc"] for x in blocks])),
                }
            h2 = agg["grid"][bs_str][rs_str]["2"]
            line_r.append(f"R={r_cnt}: r={h2['pearson_r_mean']:+.3f}")
            line_db.append(f"R={r_cnt}: opp_dB={h2['opp_brier_mean']:+.3f}({h2['opp_brier_pos_ci']}/5)")
        print(f"  B={b:2d} h=2 | " + " | ".join(line_r))
        print(f"          | " + " | ".join(line_db))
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
    ap.add_argument("--blind-gaps", type=int, nargs="+", default=list(BLIND_GAPS))
    ap.add_argument("--r-counts", type=int, nargs="+", default=list(RECONTACT_COUNTS))
    args = ap.parse_args()
    bg = tuple(args.blind_gaps)
    rc = tuple(args.r_counts)
    if args.seed is not None:
        run_seed(Path(args.ckpt_template.format(seed=args.seed)), args.out_runs / f"s{args.seed}.json",
                 blind_gaps=bg, r_counts=rc)
        print(f"[{args.family} s{args.seed}] done")
    if args.aggregate:
        aggregate(args.out_runs, args.out_summary, family=args.family, blind_gaps=bg, r_counts=rc)


if __name__ == "__main__":
    main()
