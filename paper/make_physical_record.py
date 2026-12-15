"""Render the physical marker pilot and plot its recorded scores."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path("docs/evidence/physical-record")
FIG = Path("paper/figures")
NAVY, BLUE, TEAL, RUST, GREY = "#122D44", "#1763A0", "#006D63", "#A63F16", "#52667A"


def render(track_size, position):
    """Deterministic RGB image of a tray. Camera mode is absent from the renderer."""
    rgb = np.full((30, 88, 3), (221, 230, 235), dtype=np.uint8)
    rgb[3:27, 4:84] = (23, 40, 56)
    centers = np.linspace(20, 68, track_size).astype(int)
    for c in centers:
        rgb[8:22, c-8:c+9] = (62, 89, 108)
        rgb[9:21, c-7:c+8] = (12, 30, 45)
    x = centers[position]
    rgb[9:21, x-7:x+8] = (238, 175, 67)
    rgb[10:12, x-6:x+7] = (255, 220, 135)
    return rgb


def main():
    data = json.loads((DATA/"results.json").read_text(encoding="utf8"))
    s = data["scenarios"]
    start, clue_a, clue_b = 0, 0, 1
    marker = s["three_positions"]["frontier"][4]["code"][4 * start + 2 * clue_a + clue_b]
    before, live, early_replay, late_replay = (render(3, x) for x in (start, marker, start, marker))
    assert not np.array_equal(before, live)
    np.testing.assert_array_equal(before, early_replay)
    np.testing.assert_array_equal(live, late_replay)
    np.savez_compressed(DATA/"rendered_example.npz", before=before, live=live,
                        early_replay=early_replay, late_replay=late_replay,
                        start=start, clue_a=clue_a, clue_b=clue_b, marker=marker)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": NAVY, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10, 4.0))
    fig.text(.018, .932, "One physical change, two questions on return", fontsize=15, weight="bold")
    labels = ("1  Before the move", "2  Live image", "3  Early replay", "4  Later replay")
    subtitles = ("The reference is slot 1.", "The camera sees the move.",
                 "The old image shows slot 1.", "Identical to the live image.")
    for i, (label, subtitle, frame) in enumerate(zip(labels, subtitles, (before, live, early_replay, late_replay))):
        x = .018 + i * .247
        ax = fig.add_axes([x, .522, .220, .263])
        ax.imshow(frame, interpolation="nearest")
        ax.set_axis_off()
        fig.text(x, .806, label, fontsize=10, weight="bold")
        fig.text(x, .497, subtitle, fontsize=8.4, color=GREY)
    ax = fig.add_axes([.214, .125, .690, .302])
    values = [
        ("Two positions", s["two_positions"]["frontier"][4]),
        ("Three positions", s["three_positions"]["frontier"][4]),
        ("Same rule, later replay", data["frozen_transfer"]["after_write_replay"]),
    ]
    y = np.arange(len(values))[::-1]
    for i, (name, row) in enumerate(values):
        for m, k, c in ((.14, "recall", BLUE), (-.14, "live_status", TEAL)):
            v = 100*row[k]
            ax.barh(y[i]+m, v, height=.24, color=c, label=k if i==0 else None)
            ax.text(v+1, y[i]+m, f"{v:.0f}%", va="center", color=NAVY, fontsize=8)
    ax.set(yticks=y, yticklabels=[v[0] for v in values], xlim=(0, 111),
           xticks=(0, 25, 50, 75, 100), xlabel="Correct answers (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#DBE5EE", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(["Missing clue", "Camera freshness"], loc="upper right", bbox_to_anchor=(1.00, 1.27),
              frameon=False, fontsize=8, ncol=2)
    fig.savefig(FIG/"physical_record.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG/"physical_record.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
