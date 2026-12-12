"""Score the door identity controls and render a paired development replay."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from afterimage.door_identity import DoorScene, match_sign, read_status, sign_mask, write_answer


FIRST_SEED = 4_010_000
N_SCENES = 128


def score_scene(scene):
    old = {(slot, wall): scene.view(slot, slot, wall)
           for slot, wall in itertools.product(range(2), repeat=2)}
    new = {(bay, slot, wall): scene.view(bay, slot, wall, returning=True)
           for bay, slot, wall in itertools.product(range(2), repeat=3)}
    totals = {}
    for (bay, slot, wall), frame in new.items():
        hidden_flip = scene.view(bay, slot, wall, returning=True, covered_wall=1)
        if not np.array_equal(frame, hidden_flip):
            raise ValueError(f"Hidden door leaked into returning frame in scene {scene.seed}")
        if np.array_equal(frame, new[bay, slot, 1 - wall]):
            raise ValueError(f"Visible door state missing in scene {scene.seed}")
        twin = new[bay, 1 - slot, wall]
        if np.array_equal(frame, twin):
            raise ValueError(f"Visible door identity missing in scene {scene.seed}")
        mask = sign_mask(frame)
        if not np.array_equal(mask, sign_mask(twin)) or not np.array_equal(frame[~mask], twin[~mask]):
            raise ValueError(f"Identity influenced pixels outside the sign in scene {scene.seed}")

    for a, b in itertools.product(range(2), repeat=2):
        history = (a, b)
        views = (old[0, a], old[1, b])
        prior = tuple(read_status(view) for view in views)
        if prior != history:
            raise ValueError(f"Prior door state unreadable in scene {scene.seed}")
        for (bay, slot, wall), frame in new.items():
            truth = write_answer(history, slot, wall)
            visible_wall = read_status(frame)
            sign_slot = match_sign(views, frame)
            if visible_wall != wall:
                raise ValueError(f"Returning door state unreadable in scene {scene.seed}")
            predictions = {
                "history_only": prior,
                "whole_frame": (visible_wall, visible_wall),
                "heading": write_answer(prior, 0, visible_wall),
                "bay": write_answer(prior, bay, visible_wall),
                "sign": write_answer(prior, sign_slot, visible_wall),
                "oracle": write_answer(prior, slot, visible_wall),
            }
            for name, answer in predictions.items():
                scores = totals.setdefault(name, dict(
                    joint=0, changed_joint=0, visible=0, hidden=0, visible_corrections=0
                ))
                scores["joint"] += answer == truth
                scores["changed_joint"] += wall != history[slot] and answer == truth
                scores["visible"] += answer[slot] == truth[slot]
                scores["hidden"] += answer[1 - slot] == truth[1 - slot]
                scores["visible_corrections"] += wall != history[slot] and answer[slot] == wall
    return totals


def plot_pair(scene, out):
    import matplotlib.pyplot as plt

    prior = [scene.view(bay, bay, 0) for bay in range(2)]
    returns = [scene.view(0, slot, 1, returning=True) for slot in range(2)]
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.22]})
    fig.patch.set_facecolor("#f7f9fb")
    titles = ("Earlier view of door A", "Earlier view of door B", "One glimpse of bay 1")
    answers = ("A blocked   ·   B open", "A open   ·   B blocked")
    for row, glimpse in enumerate(returns):
        for col, frame in enumerate([*prior, glimpse]):
            ax = axes[row, col]
            ax.imshow(frame, interpolation="nearest")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(titles[col], loc="left", fontsize=11, pad=8, color="#15253a")
        axes[row, 0].text(0, -0.13, f"Episode {row + 1:d}", transform=axes[row, 0].transAxes,
                          fontsize=10, weight="bold", color="#334155")
        axes[row, 2].text(0, -0.13, answers[row], transform=axes[row, 2].transAxes,
                          fontsize=10, weight="bold", color="#12675e")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.90, bottom=0.08, hspace=0.26, wspace=0.12)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    rows = []
    for seed in range(FIRST_SEED, FIRST_SEED + N_SCENES):
        rows.append({"seed": seed, "scores": score_scene(DoorScene.from_seed(seed))})
    summary = {
        "first_seed": FIRST_SEED,
        "independent_scenes": N_SCENES,
        "trials_per_scene": 32,
        "changed_trials_per_scene": 16,
        "metrics": {name: {metric: sum(row["scores"][name][metric] for row in rows)
                           for metric in results}
                    for name, results in rows[0]["scores"].items()},
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.figure:
        plot_pair(DoorScene.from_seed(FIRST_SEED), args.figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
