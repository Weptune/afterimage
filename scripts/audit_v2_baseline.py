"""Milestone 1 Audit: Hash the 5 v2 checkpoints and reproduce exact paired dev28 discordant & noise metrics."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np

SEEDS = (1729, 1730, 1731, 1732, 1733)
FAMILIES = ("transformer-tagged-redark", "transformer-l0gate", "transformer-epistemic-v2", "transformer-blind")
RUN_DIR = Path("runs/round2-eval-dev28")
OUT_PATH = Path("docs/evidence/round3-selective-update/baseline_v2_audit.json")


def main() -> None:
    head_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    v2_ckpts = {}
    for s in SEEDS:
        p = Path(f"runs/transformer-epistemic-v2-20261209/s{s}/sequence/step-003000.pt")
        assert p.exists(), f"Missing v2 checkpoint: {p}"
        v2_ckpts[str(s)] = {
            "path": str(p).replace("\\", "/"),
            "bytes": p.stat().st_size,
            "sha256": sha256(p.read_bytes()).hexdigest(),
        }

    # Reproduce exact paired own->donor discordant counts across all 1,000 nav comparisons (5 seeds x 200 pairs)
    discordant = {}
    noise_015 = {}
    for fam in FAMILIES:
        per_seed_disc = {}
        tot_own1_don0 = 0
        tot_own0_don1 = 0
        tot_own1_don1 = 0
        tot_own0_don0 = 0
        tot_pairs = 0
        per_seed_noise = {}
        for s in SEEDS:
            d = json.loads((RUN_DIR / f"{fam}_s{s}.json").read_text(encoding="utf-8"))
            if fam == "transformer-epistemic-v2":
                assert d["checkpoint_sha256"] == v2_ckpts[str(s)]["sha256"], f"Hash mismatch for v2 seed {s}"
            nr = d["nav_rows"]
            c10 = sum(1 for r in nr if r["own_net"] == 1 and r["donor_net"] == 0)
            c01 = sum(1 for r in nr if r["own_net"] == 0 and r["donor_net"] == 1)
            c11 = sum(1 for r in nr if r["own_net"] == 1 and r["donor_net"] == 1)
            c00 = sum(1 for r in nr if r["own_net"] == 0 and r["donor_net"] == 0)
            per_seed_disc[str(s)] = {
                "n_pairs": len(nr),
                "own1_don0": c10,
                "own0_don1": c01,
                "own1_don1": c11,
                "own0_don0": c00,
                "own_net_pct": round(100.0 * (c10 + c11) / len(nr), 2),
                "don_net_pct": round(100.0 * (c01 + c11) / len(nr), 2),
            }
            tot_own1_don0 += c10
            tot_own0_don1 += c01
            tot_own1_don1 += c11
            tot_own0_don0 += c00
            tot_pairs += len(nr)

            # Moderate Gaussian noise sigma=0.15 wrong-donor (opp_dream==1) and own Brier
            n15 = d["noise_rows"]["noise_0.15"]
            opp = [r for r in n15 if r["opp_dream"] == 1]
            per_seed_noise[str(s)] = {
                "n_all": len(n15),
                "n_opp": len(opp),
                "own_brier": round(float(np.mean([r["own_b"] for r in n15])), 4),
                "don_brier_all": round(float(np.mean([r["don_b"] for r in n15])), 4),
                "opp_don_brier": round(float(np.mean([r["don_b"] for r in opp])), 4),
            }

        discordant[fam] = {
            "total_comparisons": tot_pairs,
            "total_own1_don0": tot_own1_don0,
            "total_own0_don1": tot_own0_don1,
            "total_own1_don1": tot_own1_don1,
            "total_own0_don0": tot_own0_don0,
            "per_seed": per_seed_disc,
        }
        noise_015[fam] = {
            "mean_own_brier": round(float(np.mean([v["own_brier"] for v in per_seed_noise.values()])), 4),
            "mean_opp_don_brier": round(float(np.mean([v["opp_don_brier"] for v in per_seed_noise.values()])), 4),
            "per_seed": per_seed_noise,
        }

    # Verify the exact target numbers from raw rows
    assert discordant["transformer-tagged-redark"]["total_own1_don0"] == 138
    assert discordant["transformer-tagged-redark"]["total_own0_don1"] == 69
    assert discordant["transformer-l0gate"]["total_own1_don0"] == 53
    assert discordant["transformer-l0gate"]["total_own0_don1"] == 50
    assert discordant["transformer-epistemic-v2"]["total_own1_don0"] == 0
    assert discordant["transformer-epistemic-v2"]["total_own0_don1"] == 1

    audit = {
        "starting_head_sha": head_sha,
        "round1_locked_ab_status": "UNREPLICATED_OR_INCONCLUSIVE (EP1 confirmed 5/5 in A & B; EP2 navigation missed preregistered criteria)",
        "v2_checkpoints": v2_ckpts,
        "dev28_paired_discordant_counts": discordant,
        "dev28_noise_015_verification": noise_015,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(f"HEAD: {head_sha}")
    print("\n=== Five v2 Checkpoints (SHA-256 verified against dev28 raw rows) ===")
    for s, info in v2_ckpts.items():
        print(f"  s{s}: {info['sha256']} ({info['bytes']:,} bytes)  [{info['path']}]")
    print("\n=== Paired dev28 Discordant Counts (own=1->don=0 / own=0->don=1 across 1,000 comparisons) ===")
    for fam in FAMILIES:
        d = discordant[fam]
        ps = "  ".join(f"s{s}:{v['own1_don0']}/{v['own0_don1']}" for s, v in d["per_seed"].items())
        print(f"  {fam:26s} | TOTAL {d['total_own1_don0']:3d}/{d['total_own0_don1']:3d} | {ps}")
    print("\n=== Moderate Gaussian Noise (sigma = 0.15) Wrong-Donor Brier (dev28, 100 pairs/seed) ===")
    for fam in FAMILIES:
        n = noise_015[fam]
        ps = "  ".join(f"s{s}:{v['opp_don_brier']:.3f}" for s, v in n["per_seed"].items())
        print(f"  {fam:26s} | opp_don_brier={n['mean_opp_don_brier']:.4f} (own={n['mean_own_brier']:.4f}) | {ps}")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
