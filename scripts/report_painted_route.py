"""Regenerate the paper table and route figure from individual door choices."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from afterimage.door_identity import DoorScene
from afterimage.painted_route import drive, glyph_sets, paint
from scripts.painted_route_study import ARMS, EVAL_N, EVAL_START, SEEDS, observations, summarize


def animate_route(evidence, refs, glimpse, cue_view, traces):
    """Animate the scored poses. The map is shown to the reader only."""
    font_file = font_manager.findfont("DejaVu Sans")
    title = ImageFont.truetype(font_file, 23)
    label = ImageFont.truetype(font_file, 16)
    frames, durations = [], []
    paths = [traces[name]["positions"] for name in ("Stripe matcher", "Color matcher")]
    colors = ("#087668", "#a74325")
    for step in range(0, len(paths[0]), 2):
        page = Image.new("RGB", (826, 492), "#faf9f6")
        draw = ImageDraw.Draw(page)
        draw.text((20, 12), "Afterimage   /   One sign, two turns", font=title, fill="#15253a")
        for col, (frame, caption) in enumerate(zip([*refs, glimpse], ("Earlier A · blocked", "Earlier B · open", "New glimpse · blocked"))):
            x = 20 + col*268
            page.paste(Image.fromarray(frame).resize((176, 132), Image.Resampling.NEAREST), (x, 58))
            draw.text((x, 194), caption, font=label, fill="#26384a")
        for n, path in enumerate(paths):
            x = 36 + n * 255
            def point(pos):
                return (x + (pos[0]-4.7)*45, 289+(pos[1]-5.5)*38)
            draw.line([point((5.5, 5.5)), point((5.5, 8.5)), point((8.5, 8.5))],
                      fill="#dbe1e3", width=20, joint="curve")
            current = [point(p) for p in path[:step+1]]
            draw.line(current + [current[-1]], fill=colors[n], width=5)
            px, py = current[-1]
            draw.ellipse((px-6, py-6, px+6, py+6), fill=colors[n])
            draw.text((x-12, 242), ("Trained matcher", "Color matcher")[n], font=label, fill=colors[n])
            if step >= len(path)-1:
                draw.text((x-12, 428), ("Exit reached", "Hit wall")[n], font=label, fill=colors[n])
        draw.text((555, 242), "At the second junction", font=label, fill="#26384a")
        if step >= 26:
            page.paste(Image.fromarray(cue_view).resize((176,132), Image.Resampling.NEAREST), (555, 274))
            draw.text((555, 413), "Red cue · apply memory B", font=label, fill="#26384a")
        else:
            draw.text((555, 310), "Cue comes into view\nafter the first turn.", font=label, fill="#526172")
        draw.text((20, 463), "Reader maps show executed poses. Both controllers see the same camera cue.", font=label, fill="#526172")
        frames.append(page)
        durations.append(1800 if step in (0, 26) else 85)
    durations[-1] = 2400
    frames[0].save(evidence/"route_replay.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)


def draw_replay(out, evidence, predictions):
    # First covered return of B where seed 1729 identifies B and RGB picks A.
    def choices(name):
        return predictions[name].reshape(EVAL_N, 3, 2)[:, 2, 1]

    i = int(np.flatnonzero((choices("1729") == 1) & (choices("color") == 0))[0])
    seed = EVAL_START + i
    library = glyph_sets()[1]
    scene = DoorScene.from_seed(seed)
    _, _, refs, glimpse = list(observations(seed, library))[-1]
    bars = library[np.random.default_rng(seed).choice(len(library), 2, replace=False)]
    # Select the scored physical state where only the second planned turn differs.
    refs[0] = paint(scene.view(0, 0, 1), bars[0], scene.signs[0], 0, None)
    truth, cue = (1, 1), 0
    fig, axes = plt.subplots(2, 3, figsize=(8.9, 4.8), layout="constrained")
    for ax, title, frame in zip(axes[0], ("Door A was blocked", "Door B was open", "B returns, now blocked"),
                                 [*refs, glimpse]):
        ax.imshow(frame, interpolation="nearest")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_axis_off()
    traces = {}
    for ax, name, answer, color in [(axes[1, 0], "Stripe matcher", truth, "#007767"),
                                    (axes[1, 1], "Color matcher", (1, 0), "#ab462d")]:
        passed, hits, path, view = drive(truth, answer, cue)
        traces[name] = {"answer": answer, "positions": path, "collisions": hits, "passed": passed}
        ax.plot([5.5, 5.5, 8.5], [5.5, 8.5, 8.5], color="#dce4ea", lw=16, solid_capstyle="butt")
        xs, ys = zip(*path)
        ax.plot(xs, ys, lw=2.8, color=color)
        ax.scatter(xs[0], ys[0], marker="o", facecolor="white", edgecolor=color, zorder=3)
        ax.scatter(xs[-1], ys[-1], marker="o" if passed else "X", color=color, zorder=3)
        ax.set(xlim=(4.4, 9.3), ylim=(9.25, 4.75), aspect="equal")
        ax.set_title(name + (" reaches exit" if passed else " hits wall"), fontsize=10, loc="left")
        ax.set_axis_off()
    axes[1, 2].imshow(view, interpolation="nearest")
    axes[1, 2].set_title("Camera at the second turn", fontsize=10, loc="left")
    axes[1, 2].set_axis_off()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    animate_route(evidence, refs, glimpse, view, traces)
    (evidence/"replay.json").write_text(json.dumps({
        "scene": seed, "arm": ARMS[2], "model_seed": 1729, "revealed_slot": 1,
        "prior": [1, 0], "return_wall": 1, "cue": cue, "traces": traces,
    }, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=Path("docs/evidence/painted-route-development"))
    p.add_argument("--paper", type=Path, default=Path("paper"))
    args = p.parse_args()
    preds = dict(np.load(args.evidence/"predictions.npz"))
    encoder = dict(np.load(args.evidence/"encoder_predictions.npz"))
    summary = json.loads((args.evidence/"summary.json").read_text())
    rows = []

    def add(label, rates):
        rows.append(label + " & " + " & ".join(f"{100*x:.1f}" for x in rates) + r" \\")

    for name, label in (("color", "Mean sign color"), ("template", "Aligned stripes")):
        add(label, summarize(preds[name]).mean(0)[:, 0])
    learned = np.stack([summarize(preds[str(s)]) for s in SEEDS]).mean(0)
    add("Trained stripe matcher", learned.mean(0)[:, 0])
    rows.append(r"\midrule")
    for aperture in ("full", "crop"):
        for init, readout in (("original", "cosine"), ("original", "probe"), ("random", "probe")):
            values = np.stack([encoder[f"{init}_{aperture}_{readout}_{s}"] for s in SEEDS])
            rates = (values == np.arange(2)).mean(axis=(0, 1, 3))
            desc = "frozen" if init == "original" else "random"
            add(f"{aperture.capitalize()} image, {desc} encoder, {readout}", rates)
    rng = np.random.default_rng(736)
    samples = rng.integers(EVAL_N, size=(4000, EVAL_N))
    contrasts = {}
    for comparison in ("original_full_probe", "random_crop_probe"):
        differences = []
        for seed in SEEDS:
            crop = encoder[f"original_crop_probe_{seed}"] == np.arange(2)
            other = encoder[f"{comparison}_{seed}"] == np.arange(2)
            differences.append(crop.astype(float) - other)
        paired = np.mean(differences, axis=(0, 3))
        intervals = np.quantile(paired[samples].mean(1), [0.025, 0.975], axis=0)
        contrasts[comparison] = {arm: [paired[:, i].mean(), *intervals[:, i]]
                                 for i, arm in enumerate(ARMS)}
    (args.evidence/"encoder_contrasts.json").write_text(json.dumps(contrasts, indent=2) + "\n")
    for i, arm in enumerate(ARMS):
        np.testing.assert_allclose(learned.mean(0)[i, :5], [
            summary["arms"][arm]["learned"][m] for m in ("identity", "joint", "route", "collision", "route_without_cue")])
    (args.paper/"painted_scores.tex").write_text(r"\newcommand{\paintedRows}{%" + "\n"
                                                 + "\n".join(rows) + "%\n}\n")
    draw_replay(args.paper/"figures/painted_route.pdf", args.evidence, preds)


if __name__ == "__main__":
    main()
