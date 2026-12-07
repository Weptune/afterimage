"""Render reproducible figures from study JSON and synchronized recordings."""

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

COLORS = ("#caa7ef", "#e1b482", "#8dc0bb", "#b8b1c6", "#d088a9")
LABEL = dict(sequence="Contiguous GRU", reset="Reset-state GRU", feedforward="Non-recurrent",
             persistence="Last-frame persistence", actual="Actual return", mini_dreamer="Mini Dreamer")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "#15111a",
        "axes.facecolor": "#15111a", "axes.labelcolor": "#eee7f4", "text.color": "#eee7f4",
        "axes.edgecolor": "#786a86", "xtick.color": "#d9cfdf", "ytick.color": "#d9cfdf",
        "grid.color": "#43394c", "legend.facecolor": "#15111a", "legend.edgecolor": "#786a86",
        "savefig.facecolor": "#15111a", "svg.hashsalt": "afterimage",
    })


def _save(figure, path):
    figure.savefig(path.with_suffix(".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    figure.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.18,
                   metadata={"Date": None})
    plt.close(figure)


def _curves(rows, field, output, title, *, x="horizon", metric="mse", ylabel="Mean squared error · RGB [0, 1]"):
    fig, ax = plt.subplots(figsize=(7.3, 3.8), layout="constrained")
    names = list(dict.fromkeys(row[field] for row in rows))
    for name, color in zip(names, COLORS):
        values = sorted((row for row in rows if row[field] == name), key=lambda row: row[x])
        steps = [row[x] for row in values]
        means = [row[metric]["mean"] for row in values]
        spread = [row[metric]["sd"] for row in values]
        ax.errorbar(steps, means, yerr=spread, label=LABEL.get(name, name.capitalize()), color=color,
                    elinewidth=0.65, linewidth=1.3, marker="o", ms=3, capsize=2, alpha=0.92)
    ax.set(title=title, xlabel="Autonomous steps" if x == "horizon" else "Loop length · actions", ylabel=ylabel)
    ax.set_xticks(sorted({row[x] for row in rows}))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.65)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.text(0.99, 0.005, "Mean ± sample SD", ha="right", fontsize=7, color="#d9cfdf")
    _save(fig, output)


def _learning(path, output):
    run = json.loads(path.read_text(encoding="utf-8"))
    history = run["history"]
    train = [row for row in history if "loss" in row]
    valid = [row for row in history if "validation" in row]
    fig, ax = plt.subplots(figsize=(7.3, 3.8), layout="constrained")
    ax.plot([r["step"] for r in train], [r["loss"] for r in train], color=COLORS[0], linewidth=1,
            alpha=0.65, label="Training batches")
    ax.plot([r["step"] for r in valid], [r["validation"]["loss"] for r in valid],
            color=COLORS[1], marker="o", linewidth=1.5, label="Fixed validation windows")
    ax.set(title="Training and validation", xlabel="Optimizer update", ylabel="L1 prediction + 0.5 × L1 reconstruction")
    ax.grid(axis="y", alpha=0.65)
    ax.legend()
    _save(fig, output)
    shutil.copyfile(path, output.with_suffix(".json"))


def read_recording(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("real", "predicted", "error", "latent", "memory")}
        return arrays, json.loads(str(data["metadata"]))


def _grid(paths, output, *, titles, columns=None, caption):
    recordings = [read_recording(path) for path in paths]
    if columns is None:
        columns = [len(meta["frames"]) - 1 for _, meta in recordings]
    fig, ax = plt.subplots(3, len(recordings), squeeze=False, figsize=(2.25 * len(recordings), 5.6),
                           layout="constrained")
    fig.suptitle(caption, fontsize=13)
    for i, ((arrays, meta), index, label) in enumerate(zip(recordings, columns, titles)):
        metrics = meta["frames"][index]["metrics"]
        ax[0, i].set_title(f"{label}\nStep {index + 1} · MSE {metrics['mse']:.4f}", fontsize=9)
        for j, key in enumerate(("real", "predicted", "error")):
            axis = ax[j, i]
            axis.imshow(arrays[key][index], interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if i == 0:
                axis.set_ylabel(("Reality", "Imagination", "√ abs. error")[j], fontsize=9)
    _save(fig, output)


def _latent(path, output):
    arrays, _ = read_recording(path)
    fig, axes = plt.subplots(2, figsize=(7.3, 4.7), layout="constrained")
    for axis, key, title in zip(axes, ("latent", "memory"), ("Prior latent z", "Recurrent memory h")):
        heat = axis.imshow(arrays[key].T, aspect="auto", interpolation="nearest", cmap="PuOr",
                           vmin=-1, vmax=1, extent=(0.5, len(arrays[key]) + 0.5, len(arrays[key][0]) - 0.5, -0.5))
        axis.set(title=title, ylabel="Component", xlabel="Autonomous step")
        fig.colorbar(heat, ax=axis, label="Activation", shrink=.85)
    _save(fig, output)


def _sprites(recording, output):
    arrays, meta = read_recording(recording)
    frames, height, width, _ = arrays["real"].shape
    sheet = Image.new("RGB", (width * 3, height * frames))
    for panel, key in enumerate(("real", "predicted", "error")):
        for i, frame in enumerate(arrays[key]):
            sheet.paste(Image.fromarray(frame), box=(panel * width, i * height))
    sheet.save(output, optimize=True)
    return dict(sprite=output.name, width=width, height=height, seed=meta["seed"], frames=meta["frames"],
                recording=recording.name)


def generate(results, training, output):
    _style()
    results, output = Path(results), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((results / "study.json").read_text(encoding="utf-8"))
    summary = report["summary"]
    primary = [row for row in summary["horizon"] if row["model"] in ("sequence", "persistence")]
    _curves(primary, "model", output / "horizon", "How error changes with dream horizon")
    _curves(summary["generalization"], "group", output / "generalization", "Held-out maps and appearance shift")
    _curves(summary["spatial"], "model", output / "spatial", "Returning to the same pose", x="length",
            metric="closure_mse", ylabel="MSE against the initial view · RGB [0, 1]")
    _curves(summary["comparison"], "model", output / "baselines", "Baselines on the same four-action scripts")
    if training is not None:
        _learning(Path(training), output / "training")
    branches = ("forward", "left", "right", "wait")
    stems = [f"counterfactual-{branch}" for branch in branches]
    _grid([results / f"{stem}.npz" for stem in stems], output / "counterfactuals",
          titles=[branch.capitalize() for branch in branches], caption="Four actions from one initial latent state")
    _grid([results / f"{case}.npz" for case in ("best", "worst")], output / "cases",
          titles=("Lowest terminal error", "Highest terminal error"), caption="Held-out terminal frames")
    _latent(results / "demo.npz", output / "latents")

    shutil.copyfile(results / "study.json", output / "study.json")
    selected = ("demo", "best", "worst", *stems)
    data = {}
    for stem in selected:
        source = results / f"{stem}.npz"
        data[stem] = _sprites(source, output / f"{stem}-frames.png")
        shutil.copyfile(source, output / source.name)
    (output / "site-data.js").write_text("window.AFTERIMAGE = " + json.dumps(data, allow_nan=False) + ";\n",
                                        encoding="utf-8")
    print(f"Figures, data and prerecordings saved in {output}")
