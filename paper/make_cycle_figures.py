"""Figures for the integrated paper, drawn from simulator renders and archived rows.

    python paper/make_cycle_figures.py [names...]      (default: all)

Every image is an actual renderer output (afterimage.fourdoor / carousel_doors), enlarged with
nearest-neighbour sampling. Numbers come from archived rows under docs/evidence/. The figure manifest
(paper/figures/cycle_manifest.json) records layout seeds, case identifiers and source files.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afterimage import fourdoor as fd  # noqa: E402
from afterimage.fourdoor_tasks import flagship_example  # noqa: E402
from afterimage.splits import allocate  # noqa: E402

OUT = ROOT / "paper" / "figures"
MANIFEST = OUT / "cycle_manifest.json"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})
INK, MUTED, ACCENT, ACCENT2 = "#222222", "#777777", "#0072B2", "#D55E00"


def manifest_update(key, value):
    m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    m[key] = value
    MANIFEST.write_text(json.dumps(m, indent=1, default=str))


def show(ax, img, title=None):
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bbbbbb")
        s.set_linewidth(0.6)
    if title:
        ax.set_title(title, fontsize=7, color=INK, pad=3)


def letters(arr):
    return "".join(fd.NAMES[i] for i in arr)


def fig_parity_films():
    """Opening figure: two histories, the same two photographs, different repairs."""
    seed = allocate("fourdoor/tune", 0)
    lay = fd.Layout.from_seed(seed, timing=(0, 1))
    g = flagship_example()
    eps = [fd.build(lay, c, c.repair_bay) for c in g.cases]
    tl = eps[0].timeline
    cols = [("Board\n(names A-D)", 0), ("Early\nview", tl.view), ("Unseen\nshuffle", None),
            ("Bay 1\nflashes", tl.flash), ("Photo 1:\nbay 2 = B", tl.photo), ("Photo 2:\nbay 3 = C", tl.photo + 2),
            ("Reveal", tl.reveal), ("Repair\nexecuted", tl.decision + 1)]
    fig, axes = plt.subplots(2, len(cols), figsize=(7.2, 1.8), gridspec_kw=dict(wspace=0.05, hspace=0.06))
    for r, (c, ep) in enumerate(zip(g.cases, eps)):
        for k, (title, t) in enumerate(cols):
            ax = axes[r, k]
            if t is None:
                ax.imshow(np.zeros((fd.H, fd.W, 3), np.uint8))
                ax.set_xticks([]), ax.set_yticks([])
                ax.text(32, 24, "dark", color="#888888", ha="center", va="center", fontsize=7)
                if r == 0:
                    ax.set_title(title, fontsize=7, pad=3)
                continue
            show(ax, ep.targets[t] if t == 0 else ep.inputs[t], title if r == 0 else None)
        axes[r, 0].set_ylabel(f"History {'AB'[r]}\nearly {letters(c.early)}", fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
        axes[r, -1].text(1.04, 0.5, f"jammed door {fd.NAMES[c.jammed]}\nrepair bay {c.repair_bay + 1}", transform=axes[r, -1].transAxes,
                         fontsize=7, va="center", color=ACCENT if r == 0 else ACCENT2)
    # Bracket over the shared evidence.
    x0 = axes[0, 3].get_position().x0
    x1 = axes[0, 6].get_position().x1
    y = axes[0, 3].get_position().y1 + 0.2
    fig.lines.append(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=MUTED, lw=0.8))
    fig.text((x0 + x1) / 2, y + 0.012, "identical pixels in both histories", ha="center", fontsize=7, color=MUTED)
    out = OUT / "parity_films.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    manifest_update("parity_films", dict(layout_seed=seed, namespace="fourdoor/tune", cases=[c.id for c in g.cases],
                                         frames=[t for _, t in cols], timeline=dict(view=tl.view, flash=tl.flash, photo=tl.photo, reveal=tl.reveal)))
    return out


def fig_parity_argument():
    """Candidates for the jammed door: four, then three after photo 1, then two completions."""
    g = flagship_example()
    a, b = g.cases
    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    ax.set_xlim(0, 10), ax.set_ylim(-0.3, 3.2)
    ax.axis("off")
    seed = allocate("fourdoor/tune", 0)
    lay = fd.Layout.from_seed(seed)

    def sign(x, y, ident, w=0.55, h=0.32, alpha=1.0, edge=None):
        tex = lay.sign(ident)
        img = np.repeat(tex[None, ::4], 6, 0)
        ax.imshow(img, extent=(x, x + w, y, y + h), interpolation="nearest", alpha=alpha, zorder=2)
        if edge:
            ax.add_patch(plt.Rectangle((x - 0.04, y - 0.04), w + 0.08, h + 0.08, fill=False, ec=edge, lw=1.4, zorder=3))
        ax.text(x + w / 2, y - 0.16, fd.NAMES[ident], ha="center", va="top", fontsize=7)

    ax.text(0.05, 3.05, "Before any photo\n", fontsize=8, weight="bold", va="top")
    for i in range(4):
        sign(0.1 + i * 0.72, 2.05, i)
    ax.text(0.1, 1.7, "each door: 1 in 4\n(both histories)", fontsize=7, va="top", color=MUTED)
    ax.text(3.35, 3.05, "After photo 1\n(bay 2 held B)", fontsize=8, weight="bold", va="top")
    for k, i in enumerate([0, 2, 3]):
        sign(3.45 + k * 0.72, 2.05, i)
    ax.text(3.45, 1.7, "each remaining door: 1 in 3\n(same in both histories)", fontsize=7, va="top", color=MUTED)
    ax.text(6.55, 3.05, "After photo 2\n(bay 3 held C)", fontsize=8, weight="bold", va="top")
    for k, (arr, hist, col) in enumerate(((a.at_fault, "A", ACCENT), (b.at_fault, "B", ACCENT2))):
        y = 2.05 - k * 0.85
        for bay, i in enumerate(arr):
            sign(6.6 + bay * 0.62, y, i, w=0.5, h=0.28, edge=col if bay == 0 else None)
        par = "even" if fd.parity(arr) == 0 else "odd"
        ax.text(9.15, y + 0.14, f"{par}:\nonly history {hist}", fontsize=7, va="center", color=col)
    ax.text(6.6, 0.0, "Two completions remain. Bay 1 (outlined) holds the jammed door.\nThe earlier parity picks one.",
            fontsize=7, color=MUTED)
    for x in (3.1, 6.25):
        ax.annotate("", xy=(x + 0.15, 2.2), xytext=(x - 0.15, 2.2), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    out = OUT / "parity_argument.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    manifest_update("parity_argument", dict(layout_seed=seed, cases=[c.id for c in g.cases]))
    return out


FIGS = dict(parity_films=fig_parity_films, parity_argument=fig_parity_argument)

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names:
        print(FIGS[n]())
