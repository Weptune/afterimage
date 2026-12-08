"""Verify and summarize a completed five-seed development replication."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts.describe_donor_strata import describe
from afterimage.contamination import summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def collect(root):
    result = {"scope": "development", "training": {}, "arms": {}}
    for seed in range(1729, 1734):
        directory = root / f"s{seed}"
        ckpt = directory / "sequence/step-003000.pt"
        history = read(directory / "sequence/training.json")
        cfg_name = "dream-contamination-local" + (f"-s{seed}" if seed != 1729 else "")
        config = read(Path(f"configs/{cfg_name}.json"))
        if history["config"] != config or history["latest"] != ckpt.name:
            raise ValueError(f"Unexpected training configuration for seed {seed}")
        dataset = sha(directory / "data/manifest.json")
        if dataset != history["manifest_sha256"]:
            raise ValueError(f"Dataset changed for seed {seed}")
        model_hash = sha(ckpt)
        result["training"][seed] = {
            "checkpoint_sha256": model_hash, "dataset_manifest_sha256": dataset,
            "training_seconds": history["history"][-1]["elapsed_seconds"],
            "validation_loss": history["history"][-1]["validation"]["loss"], **history["runtime"]
        }
        for arm, base in [("0", 1400000), ("0.9", 1300000)]:
            folder = directory / f"dev-{arm}"
            saved = read(folder / "summary.json")
            run = saved["manifest"]
            rows = read(folder / "rows.json")
            expected = {(s, k) for s in range(base, base + 100) for k in ("direct", "partial", "indirect", "none")}
            if (len(rows) != len(expected) or {(r["seed"], r["recontact"]) for r in rows} != expected
                    or not all(r["same_real_inputs"] for r in rows)):
                raise ValueError(f"Incomplete or mismatched episodes in {folder}")
            fields = dict(split="development", checkpoint_sha256=model_hash, dev_base=base, worlds=100,
                          persistence=float(arm), blind_steps=12, probe_worlds=150, rows_sha256=sha(folder/"rows.json"))
            if any(run.get(k) != v for k, v in fields.items()):
                raise ValueError(f"Incorrect run identity in {folder}")
            direct = summarize(rows)["direct"]
            if direct != saved["summary"]["direct"]:
                raise ValueError(f"Raw scores differ from reported scores in {folder}")
            result["arms"].setdefault(arm, {})[seed] = {
                **direct["DCE_false_swap_vs_neutral_armprobe_brier"], "donor_strata": describe(rows),
                "manifest": run
            }
    result["overall"] = {
        arm: {"mean_brier_difference": mean(v["mean"] for v in seeds.values()),
              "positive_lower_ci_seeds": sum(v["ci95"][0] > 0 for v in seeds.values())}
        for arm, seeds in result["arms"].items()
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = collect(args.root)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result["overall"], indent=2))
