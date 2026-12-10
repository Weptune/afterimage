"""Generate the CANDIDATE freeze manifest for the final confirmatory run. Evaluates nothing.

Builds final-cohort seed lists and map fingerprints, asserts they are unique and disjoint from every
development, calibration and probe split, and hashes the code, configs, checkpoints and protocol files.
The freeze is only binding once the owner approves it and the manifest hash is recorded.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path
from afterimage.environment import build_map, fingerprint
from afterimage import contamination as c
from scripts.study_lock import source_hash

N = 400
COHORTS = {"A": 2_000_000, "B": 3_000_000}
DEV_RANGES = {  # (start, count) of every split already used for development, calibration or probe fitting
    "probe_train": (c.SPLITS["probe_train"], 150), "dev": (c.SPLITS["dev"], 100), "dev2": (c.SPLITS["dev2"], 100),
    "dev3_blank": (700_000, 100), "dev4_ledger": (800_000, 100), "calib": (c.SPLITS["calib"], 100),
    "dev5_ledger2": (1_000_000, 100), "dev6_reality_check": (1_100_000, 100),
    "handoff_smoke": (1_510_000, 4), "train": (17, 12), "validation": (401, 3), "legacy_test": (901, 6),
    "paired_blind_readout": (1_600_000, 200),
    "dev7_neutral_gate_a": (1_200_000, 100), "dev8_arm_gate": (1_300_000, 100), "dev9_arm_estimate": (1_400_000, 100),
    "dev10_matched_proto": (1_700_000, 100), "dev11_matched_history": (1_800_000, 100),
    "dev12_reality_check": (1_850_000, 100), "dev13_dark_reemergence": (1_900_000, 100),
    "dev14_dose_response": (1_910_000, 100), "dev15_ambiguity": (1_920_000, 100),
    "dev16_arch_compare": (1_930_000, 100), "dev17_arch_dark": (1_940_000, 100),
    "dev18_natural_latency": (1_950_000, 200), "dev19_kv_mitigation": (1_960_000, 100),
    "dev20_unedited_donor_dark": (1_970_000, 200), "dev21_blind_sweep": (1_980_000, 100),
    "dev22_dark_navigation": (1_990_000, 200), "dev23_transformer_snr": (1_991_000, 200),
    "dev24_executed_nav": (1_992_000, 200), "dev25_natural_recurrence": (1_993_000, 500),
    "dev26_gate_audit": (1_994_000, 200),
    "dev27_round2_diag": (1_995_000, 200), "dev28_round2_eval": (1_996_000, 400),
    "dev29_selective_update": (1_997_000, 200), "dev30_selective_eval": (1_998_000, 400),
}


def fps(start, n):
    return {s: fingerprint(build_map(s)[0]) for s in range(start, start + n)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    dev = {name: fps(*rng) for name, rng in DEV_RANGES.items()}
    dev_all = {fp for d in dev.values() for fp in d.values()}
    final = {k: fps(v, N) for k, v in COHORTS.items()}
    for k, d in final.items():
        assert len(set(d.values())) == N, f"cohort {k} has duplicate maps"
        assert not (set(d.values()) & dev_all), f"cohort {k} overlaps a development split"
    assert not (set(final["A"].values()) & set(final["B"].values())), "cohorts A and B overlap"
    files = ["afterimage/contamination.py", "afterimage/ledger.py", "afterimage/environment.py", "afterimage/imagination.py",
             "afterimage/model.py", "scripts/dream_assay.py", "scripts/final_analysis.py",
             "docs/preregistration_draft.md", "docs/dream_contamination_protocol.md", "configs/dream-contamination-local.json"]
    files += ["scripts/study_lock.py", "afterimage/training.py", "afterimage/_vendor/world_gen.py",
              "afterimage/matched_history.py", "scripts/matched_history_assay.py"]
    files += [f"configs/dream-contamination-local-s{s}.json" for s in (1730, 1731, 1732, 1733)]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-template", default="runs/dream-contamination-v1/train-ln-s{seed}/sequence/step-003000.pt")
    parser.add_argument("--output", type=Path, default=Path("docs/final_freeze_manifest.json"))
    args = parser.parse_args()
    ckpts = {f"seed-{s}": args.checkpoint_template.format(seed=s) for s in range(1729, 1734)}
    manifest = {
        "status": "CANDIDATE: not binding until the owner approves and the manifest sha256 is recorded. Primary estimand (per-arm-readout false swap vs neutral) passed its positive-control gate on development cohort 1300000+ (5/5 seeds).",
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "cohorts": {k: {"seed_start": COHORTS[k], "n_worlds": N,
                        "map_fingerprint_sha256": hashlib.sha256(json.dumps(sorted(final[k].values())).encode()).hexdigest()}
                    for k in COHORTS},
        "disjoint_from": sorted(DEV_RANGES), "blind_steps": 12, "probe_worlds": 150, "training_seeds": [1729, 1730, 1731, 1732, 1733],
        "persistence_arms": [0.0, 0.9], "file_sha256": {f: source_hash(f) for f in files},
        "checkpoint_sha256": {k: sha(p) for k, p in ckpts.items()},
    }
    args.output.write_text(json.dumps(manifest, indent=1))
    print("manifest sha256:", source_hash(args.output))
    print("cohorts unique and disjoint from", len(DEV_RANGES), "development splits")


if __name__ == "__main__":
    main()
