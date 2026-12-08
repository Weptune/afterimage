"""Render the two development experiments from archived scores and paired forecasts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.paired_blind_readout import summarize_pairs
from scripts.report_replication import read, sha


def render(root, evidence):
    study = read(evidence / "summary.json")
    diagnostics = {}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    seeds = list(study["training"])
    for i, seed in enumerate(seeds):
        model_hash = study["training"][seed]["checkpoint_sha256"]
        folder = root / f"s{seed}"
        pre_file, pair_file = folder / "blind-readout.json", folder / "paired-blind.json"
        pre, paired = read(pre_file), read(pair_file)
        if pre["checkpoint_sha256"] != model_hash or paired["checkpoint_sha256"] != model_hash:
            raise ValueError(f"Checkpoint mismatch for seed {seed}")
        stats = summarize_pairs(paired["rows"])
        if stats != paired["summary"] or len(paired["rows"]) != paired["pairs"]:
            raise ValueError(f"Pair summary mismatch for seed {seed}")
        diagnostics[seed] = {
            "blind_readout_sha256": sha(pre_file), "paired_blind_sha256": sha(pair_file),
            "blind_auc": pre["auc"], "blind_brier": pre["brier"], "prior_brier": pre["constant_prior_brier"],
            "by_precontact_read_conflict": pre["by_precontact_read_conflict"], **stats}
        for arm, color, label, dy in (("0", "#225c81", "Ordinary update", -.12),
                                     ("0.9", "#bb542c", "Planted persistence", .12)):
            row = study["arms"][arm][seed]
            ax.plot(row["ci95"], [i + dy] * 2, color=color)
            ax.plot(row["mean"], i + dy, "o", color=color, label=label if i == 0 else None)
        value = stats["fraction_correct"]
        bx.plot(value["ci95"], [i] * 2, color="#187563")
        bx.plot(value["mean"], i, "o", color="#187563")
    for a, ref, title, label in (
            (ax, 0, "After the real view returns", "Donor minus neutral Brier error"),
            (bx, .5, "Before the real view returns", "Wall maze ranked higher on discordant pairs")):
        a.axvline(ref, ls="--", lw=1, color="#666666")
        a.set_yticks(range(len(seeds)), seeds)
        a.set_ylim(len(seeds) - .5, -.5)
        a.set_title(title, loc="left")
        a.set_xlabel(label)
        a.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=9)
    ax.set_ylabel("Training seed")
    bx.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.suptitle("Afterimage  |  Wall information across 12 blind actions", fontsize=16)
    fig.savefig(evidence / "carryover.png", dpi=180)
    plt.close(fig)
    (evidence / "blind-summary.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    render(args.root, args.evidence)
