"""Degraded / Foggy Recontact Assay (dev23_transformer_snr) for GRUs vs. Transformers.

Tests how sensory signal-to-noise ratio SNR in {0.0, 0.10, 0.25, 0.50, 1.0} at recontact
affects post-recontact dark belief (h=2) on 100 fresh independent disjoint pairs
(dev23 = 1991000..1991199, zero synthetic edits, persistence = 0.0).

At SNR=0.0 (uninformative mid-gray fog), a sound Bayesian world model should NOT lose
correct own-world blind memory, whereas at SNR=1.0 (clear reality), it MUST reject a
wrong donor dream. Compares blind-gru, standard Transformer, l0_flush, and kv_flush.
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
DEV_BASE = 1_991_000
N_PAIRS = 100
BLIND = 12
SNRS = (0.0, 0.10, 0.25, 0.50, 1.0)


def _degrade_frame(frame_u8: np.ndarray, snr: float) -> np.ndarray:
    if snr >= 1.0:
        return frame_u8
    arr = frame_u8.astype(np.float32)
    blended = snr * arr + (1.0 - snr) * 127.5
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def eval_spec(family: str, ckpt_tmpl: str, policy: str = "standard") -> dict:
    torch.set_num_threads(1)
    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    pair_seeds = [(DEV_BASE + 2 * i, DEV_BASE + 2 * i + 1) for i in range(N_PAIRS)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_eval = {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}
    assert len(fp_eval) == 2 * N_PAIRS and not (fp_probe & fp_eval)

    per_seed = {}
    for seed in SEEDS:
        ckpt = Path(ckpt_tmpl.format(seed=seed))
        model, snap = checkpoint(ckpt, "cpu")
        shape = tuple(snap["config"]["model"]["shape"])
        h_dim = model.hidden
        _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)

        use_pol = policy if model.kind == "transformer" else "standard"
        by_snr = {snr: [] for snr in SNRS}

        for s_target, s_donor in pair_seeds:
            ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
            ag_donor, _, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
            assert obs_a == obs_d and dream_a == dream_d
            truth_0 = int(ev_target.wall_ahead())
            p_own_pre = float(latent_probe(ag_own.features()[h_dim:]))
            p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
            raw_frame = ev_target.world.observe()

            for snr in SNRS:
                obs = c.Observation(_degrade_frame(raw_frame, snr), step0 + 1)
                pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
                pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
                pa_swap.state = copy.deepcopy(ag_donor.state)
                pa_own.agent.persistence = 0.0
                pa_swap.agent.persistence = 0.0
                pa_own.see(obs)
                pa_swap.see(obs)
                # Score at h=2 dark steps after foggy recontact
                for _ in range(2):
                    pa_own.imagine(Action.WAIT)
                    pa_swap.imagine(Action.WAIT)
                p_own_2 = float(latent_probe(pa_own.features()[h_dim:]))
                p_swap_2 = float(latent_probe(pa_swap.features()[h_dim:]))
                by_snr[snr].append((truth_0, p_own_pre, p_donor_pre, p_own_2, p_swap_2))

        seed_out = {}
        for snr in SNRS:
            rows = by_snr[snr]
            pre_d = np.array([x[2] - x[1] for x in rows])
            post_d = np.array([x[4] - x[3] for x in rows])
            r_val = float(np.corrcoef(pre_d, post_d)[0, 1]) if (np.std(pre_d) > 1e-12 and np.std(post_d) > 1e-12) else 0.0
            own_auc = c.auc([x[3] for x in rows], [x[0] for x in rows])
            own_brier = float(np.mean([_brier(x[3], x[0]) for x in rows]))
            opp = [x for x in rows if int(x[2] > 0.5) != x[0]]
            opp_db = np.array([_brier(x[4], x[0]) - _brier(x[3], x[0]) for x in opp])
            seed_out[f"{snr:.2f}"] = {
                "pearson_r": r_val,
                "own_auc": own_auc,
                "own_brier": own_brier,
                "opp_brier": mh._boot_ci(opp_db, boots=2000, seed=1729 + int(round(snr * 100))),
            }
        per_seed[str(seed)] = seed_out

    agg = {"family": family, "policy": policy, "dev_base": DEV_BASE, "n_pairs": N_PAIRS, "snrs": {}, "per_seed": per_seed}
    print(f"=== Foggy Recontact (SNR) at h=2: {family} ({policy}, 5 seeds, dev23) ===")
    for snr in SNRS:
        sk = f"{snr:.2f}"
        bs = [per_seed[str(s)][sk] for s in SEEDS]
        agg["snrs"][sk] = {
            "pearson_r_mean": float(np.mean([b["pearson_r"] for b in bs])),
            "own_auc_mean": float(np.mean([b["own_auc"] for b in bs])),
            "own_brier_mean": float(np.mean([b["own_brier"] for b in bs])),
            "opp_brier_mean": float(np.mean([b["opp_brier"]["mean"] for b in bs])),
            "opp_brier_pos_ci": sum(1 for b in bs if b["opp_brier"]["ci95"][0] > 0),
        }
        r = agg["snrs"][sk]
        print(f"  SNR={sk} | r={r['pearson_r_mean']:+.3f}  opp_dB={r['opp_brier_mean']:+.3f}({r['opp_brier_pos_ci']}/5)  ownAUC={r['own_auc_mean']:.3f}  ownBrier={r['own_brier_mean']:.4f}")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs", nargs="+", default=[
        "blind-gru:standard",
        "transformer-blind:standard",
        "transformer-blind:l0_flush",
        "transformer-blind:kv_flush",
        "transformer-tagged-redark:standard",
        "transformer-tagged-redark:l0_flush",
        "transformer-tagged-redark:kv_flush",
    ])
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/arch-compare-20261208/transformer-snr-dev23.json"))
    args = ap.parse_args()

    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for spec in args.specs:
        fam, pol = spec.split(":")
        key = fam if pol == "standard" else f"{fam}-{pol}"
        cand1 = Path(f"runs/{fam}-20261208/s1729/sequence/step-003000.pt")
        tmpl = (
            f"runs/{fam}-20261208/s{{seed}}/sequence/step-003000.pt"
            if cand1.exists()
            else f"runs/{fam}-20261208/s{{seed}}/step-003000.pt"
        )
        out[key] = eval_spec(fam, tmpl, policy=pol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
