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



def _active_agent(fold, seed=1):
    """Retrain (deterministically) the predictive agent of the archived run for this fold and seed."""
    import torch
    from scripts.fourdoor_active_learners import train_agent
    import scripts.fourdoor_active_learners as fal
    fal.OFFERS = "balanced"                      # the corrected (v2) training design
    cache = ROOT / "runs" / "fourdoor" / "active" / f"agent-v2-f{fold}-i{seed}.pt"
    from scripts.fourdoor_active_learners import Agent
    ag = Agent()
    if cache.exists():
        ag.load_state_dict(torch.load(cache, weights_only=True))
        return ag
    torch.set_num_threads(1)
    ag = train_agent(seed, fold, True, 3000, 0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ag.state_dict(), cache)
    return ag


def fig_active():
    """Two films that look identical at the offer; learned values; executed inspection and repair."""
    import torch
    from afterimage import fourdoor_active as fa
    from scripts.fourdoor_active_learners import encode, routes_for
    fold = 2
    ag = _active_agent(fold)
    seed = allocate("active/tune", 0)
    lay = fd.Layout.from_seed(seed, timing=(0, 1))
    now = (1, 3, 0, 2)
    cases = [fa.ActiveCase((0, 2, 1, 3), (), 0, 0, (1, 2), now, 1), fa.ActiveCase((0, 1, 2, 3), (), 0, 0, (1, 2), now, 1)]
    # A real failure: first held-out-family decisive case (fixed sampling rule) where the agent's
    # planned query differs from the oracle's.
    rng = np.random.default_rng([fold, 9001])
    fail = None
    for _ in range(400):
        c = fa.sample_case(rng, swaps=0, kind="decisive", routes=routes_for(fold, True), cost_ticks=1)
        with torch.inference_mode():
            v = ag.plan(encode([c]), torch.tensor([c.offer]), torch.tensor([0.1]))[0]
        ex = c.values()
        if int(v.argmax()) != int(np.argmax([float(ex[0]), float(ex[1]), float(ex[fa.COMMIT])])):
            fail = c
            break
    rows_ = cases + ([fail] if fail is not None else [])
    labels = ["History 1", "History 2", "Held-out route\n(failure)"]
    fig = plt.figure(figsize=(7.2, 1.25 * len(rows_) + 0.3))
    gs = fig.add_gridspec(len(rows_), 8, width_ratios=[1, 1, 1, 1, 1.35, 1, 1, 1], wspace=0.08, hspace=0.25)
    info = []
    for r, c in enumerate(rows_):
        with torch.inference_mode():
            v = ag.plan(encode([c]), torch.tensor([c.offer]), torch.tensor([c.cost_ticks / 10]))[0].numpy()
        ex = c.values()
        exl = [float(ex[0]), float(ex[1]), float(ex[fa.COMMIT])]
        act = int(np.argmax(v))
        query = fa.COMMIT if act == 2 else act
        # Repair chosen by the agent after its own observation.
        at = c.at_fault
        with torch.inference_mode():
            if query == fa.COMMIT:
                pj = ag.jam(encode([c]))
            else:
                pj = ag.jam(encode([c]), torch.tensor([c.offer[query]]), torch.tensor([at[c.offer[query]]]))
        repair = c.now.index(int(pj.argmax()))
        ep = fa.build(lay, c, query, repair)
        tl = ep["timeline"]
        panels = [("Board", 0), ("Route", tl.route), ("Bay 1\nflashes", tl.flash), ("Offer:\nbay 2 or 3", tl.offer),
                  None, ("Bought\nphoto", tl.photo), ("Reveal", tl.reveal), ("Repair", tl.reveal + 2)]
        for k, pnl in enumerate(panels):
            ax = fig.add_subplot(gs[r, k])
            if pnl is None:
                xs = np.arange(3)
                ax.bar(xs, v, color=[ACCENT, ACCENT, MUTED], width=0.6)
                ax.scatter(xs, exl, marker="_", s=120, color=INK, zorder=3)
                ax.set_ylim(0, 1.05)
                ax.set_xticks(xs, ["bay 2", "bay 3", "none"], fontsize=6)
                ax.tick_params(axis="y", labelsize=6)
                if r == 0:
                    ax.set_title("Learned value\n(bars) and optimum (ticks)", fontsize=7)
                ax.spines[["top", "right"]].set_visible(False)
                continue
            title, t = pnl
            show(ax, ep["inputs"][t], title if r == 0 else None)
        ax0 = fig.axes[-8]
        ax0.set_ylabel(labels[r], fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
        info.append(dict(case=c.id, route=c.route, values=[round(float(x), 3) for x in v], optimum=exl, query=str(query), repair=repair,
                         success=bool(ep["success"]), role_of_offer=[fa.role(c.route, c.fault, b) for b in c.offer]))
    out = OUT / "active_replay.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    manifest_update("active_replay", dict(layout_seed=seed, namespace="active/tune", agent=f"predictive, fold {fold}, init 1 (retrained deterministically)",
                                          failure_rule="first held-out-family decisive case from rng([fold, 9001]) whose planned query differs from the oracle's",
                                          rows=info))
    return out


FIGS["active_replay"] = fig_active


def fig_noisy():
    """Two histories that differ only in the first cue's reliability lamp."""
    from fractions import Fraction as Fr
    from afterimage.fourdoor_noisy import build_noisy, posterior_h1
    seed = allocate("fourdoor/tune", 1)
    lay = fd.Layout.from_seed(seed, timing=(0, 1))
    cue1, cue2 = (0, 1, 2, 3), (1, 0, 2, 3)                 # even, then odd: the cues disagree
    world = (3, 1, 2, 0)                                     # odd completion (shared; never shown)
    now = (1, 0, 3, 2)
    f, photos = 0, (1, 2)
    comp = {fd.parity(a): a for a in fd.ALL if a[1] == world[1] and a[2] == world[2]}
    rows_ = []
    for lamp, r1 in (("amber", Fr(3, 5)), ("green", Fr(9, 10))):
        p_even = 1 - posterior_h1([(0, r1), (1, Fr(3, 4))])  # cue 1 says even (0), cue 2 says odd (1)
        best = 0 if p_even > Fr(1, 2) else 1
        repair = now.index(comp[best][f])
        rows_.append((lamp, p_even, best, repair, build_noisy(lay, cue1, lamp, cue2, world, f, photos, now, repair)))
    cols = [("Board", 0), ("Cue 1: even,\ngauge $r_1$", 2), ("Cue 2: odd,\ngauge 0.75", 4), ("Bay 1\nflashes", 14),
            ("Photo 1", 21), ("Photo 2", 23), ("Reveal", 29)]
    fig, axes = plt.subplots(2, len(cols), figsize=(6.6, 1.8), gridspec_kw=dict(wspace=0.05, hspace=0.06))
    for r, (lamp, p_even, best, repair, ep) in enumerate(rows_):
        for k, (title, t) in enumerate(cols):
            show(axes[r, k], ep["inputs"][t], title if r == 0 else None)
        axes[r, 0].set_ylabel(f"$r_1$ = {0.6 if lamp == 'amber' else 0.9}", fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
        verdict = "reverse" if best == 1 else "hold"
        axes[r, -1].text(1.05, 0.5, f"P(even) = {p_even}\n{verdict}: repair bay {repair + 1}", transform=axes[r, -1].transAxes,
                         fontsize=7, va="center", color=ACCENT if r == 0 else ACCENT2)
    out = OUT / "noisy_pair.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    manifest_update("noisy_pair", dict(layout_seed=seed, namespace="fourdoor/tune", cue1=cue1, cue2=cue2, world=world, now=now,
                                       fault=f, photo_bays=photos, frames=[t for _, t in cols]))
    return out


FIGS["noisy_pair"] = fig_noisy


def _pair_rates_three():
    led = json.loads((ROOT / "docs/evidence/ledger/expected_runs.json").read_text())
    out = defaultdict(list)
    names = {("structured-rotation", "structured:joint"): "Filter, rotation supplied",
             ("structured-learned", "structured:joint"): "Filter, rotation learned",
             ("structured-rotation", "structured:marginal"): "Same weights, per-door odds",
             ("unstructured", "unstructured:none"): "MLP head",
             ("equivariant", "equivariant:none"): "Circular head",
             ("equivariant-plabels", "equivariant:none"): "Circular head + labels*",
             ("unstructured-plabels", "unstructured:none"): "MLP head + labels*",
             ("rgb-decision", "*"): "RGB Transformer",
             ("rgb-components", "*"): "RGB Transformer + comp. labels*"}
    for r in led:
        k = (r["group"], r["label"])
        if k in names and r.get("held_n"):
            out[names[k]].append((r["seen_ok"] / r["seen_n"], r["held_ok"] / r["held_n"]))
    return [(k, out.get(k, [])) for k in names.values()]


def _pair_rates_four():
    from collections import defaultdict as dd
    src = ROOT / "docs/evidence/fourdoor-development/parity_runs"
    names = [("filter", "joint", "Filter, law supplied"), ("learned", "joint", "Filter, law learned"),
             ("filter", "pairs", "Same weights, pairwise tables"), ("unstructured", "none", "MLP head"),
             ("bayset", "none", "Bay-set head"), ("unstructured-plabels", "none", "MLP head + labels*"),
             ("bayset-plabels", "none", "Bay-set head + labels*")]
    res = []
    for model, ro, label in names:
        pts = []
        for d in sorted(src.glob(f"f?-{model}-i*")):
            by = dd(dict)
            with gzip.open(d / "rows.csv.gz", "rt") as fh:
                for r in csv.DictReader(fh):
                    if r["readout"] != f"{model.split('-')[0] if 'plabels' not in model else model.split('-')[0]}:{ro}" or not r["kind"].startswith("opposite"):
                        continue
                    by[(r["pair"], r["kind"])][r["which"]] = (int(r["correct"]), int(r["held"]))
            c = [[0, 0], [0, 0]]
            for m in by.values():
                c[m["a"][1]][0] += m["a"][0] and m["b"][0]
                c[m["a"][1]][1] += 1
            if c[0][1] and c[1][1]:
                pts.append((c[0][0] / c[0][1], c[1][0] / c[1][1]))
        res.append((label, pts))
    return res


def fig_generalization():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=1.15))
    for ax, (title, data) in zip(axes, (("Three doors (carousel)", _pair_rates_three()), ("Four doors (parity)", _pair_rates_four()))):
        for i, (label, pts) in enumerate(data):
            y = len(data) - 1 - i
            if not pts:
                ax.text(0.02, y, "not run", fontsize=6, color=MUTED, va="center")
                continue
            jitter = np.linspace(-0.07, 0.07, len(pts)) if len(pts) > 1 else [0]
            for (s_, h_), j in zip(pts, jitter):
                ax.plot([s_], [y + 0.18 + j], marker="o", ms=3.0, mfc="none", mec=MUTED, mew=0.8, ls="none")
                ax.plot([h_], [y - 0.18 + j], marker="o", ms=3.0, color=ACCENT, ls="none")
            ax.text(1.03, y, f"n={len(pts)}", fontsize=6, color=MUTED, va="center", transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(data)), [d[0] for d in data][::-1], fontsize=6.5)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("decisive matched pairs with both repairs right", fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
    axes[0].plot([], [], marker="o", mfc="none", mec=MUTED, ls="none", label="seen combinations")
    axes[0].plot([], [], marker="o", color=ACCENT, ls="none", label="held-out combinations")
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(-0.95, -0.17), ncol=2)
    out = OUT / "generalization.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


FIGS["generalization"] = fig_generalization


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names:
        print(FIGS[n]())
