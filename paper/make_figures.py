"""From the study root, run this script with the project Python environment."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from afterimage.selective_update import make_two_fact_world


def make_figures():
    output = Path(__file__).resolve().parent / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    # A development layout, chosen by seed rather than by a model's performance.
    def view(front_wall, side_wall, heading):
        world = make_two_fact_world(1997000, 0, 1, front_wall, side_wall, heading_dir=heading)
        return world.observe()

    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.45))
    for row, hidden in enumerate((1, 0)):
        frames = [view(1, hidden, 1), view(1, hidden, 0), view(0, hidden, 0)]
        for ax, frame in zip(axes[row], frames):
            ax.imshow(frame, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(["Side blocked", "Side open"][row])
    assert np.array_equal(view(0, 1, 0), view(0, 0, 0))
    for ax, label in zip(axes[0], ("Earlier side view", "Earlier front view", "New front glimpse")):
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "glimpse.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 2.9))
    entries = [("r3-enc-conf", "Learned whole-frame gate"), ("frozen-v2", "Frozen v2"),
               ("r3-sel-no-content", "Without content features"),
               ("r3-sel-no-motor", "Without movement features")]
    for cohort, offset, color, marker in (("C", .11, "#22685e", "o"), ("D", -.11, "#9e4727", "s")):
        path = ROOT / "docs/evidence/confirmatory-r3-cd" / f"cohort{cohort}_summary.json"
        contrasts = json.loads(path.read_bytes())["paired_world_clustered"]
        for j, (model, _) in enumerate(entries):
            result = contrasts["r3-selective_minus_" + model]
            point = result["dev30_primary_joint_pp"]
            lo, hi = result["dev30_world_clustered_ci95_pp"]
            ax.errorbar(point, -j + offset, xerr=[[point - lo], [hi - point]], fmt=marker,
                        color=color, capsize=3, label=f"Cohort {cohort}" if j == 0 else None)
    ax.axvline(0, color=".5", linewidth=1)
    ax.set_yticks(-np.arange(len(entries)), [name for _, name in entries])
    ax.set_xlabel("Selective model advantage in joint accuracy (percentage points)")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_ylim(-3.55, 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "paired-gains.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_figures()
