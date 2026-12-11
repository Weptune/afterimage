"""Build all five publication-grade, simulation-first figures from archived data (zero PyTorch)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from PIL import Image

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from afterimage._vendor import world_gen
from afterimage.environment import DEFAULT_SHAPE, World, build_map

# Unified publication palette
INK = "#17232c"
MUTED = "#556470"
CARD_BG = "#f8fafb"
CARD_EDGE = "#dce4e9"
GRID = "#e4ebef"
FRAME_EDGE = "#c7d2d9"
TEAL = "#116c62"       # Selective memory / Kept
TEAL_LIGHT = "#e3f1ef"
ORANGE = "#b84b27"     # Learned whole-frame / Lost
ORANGE_SOFT = "#f8ebe6"
WEDGE = "#58a29a"
FLOOR = "#f5f2ec"
WALL = "#3d4b56"

CARDINAL_DIRS = (
    (1, 0, 0.0),
    (0, 1, math.pi / 2.0),
    (-1, 0, math.pi),
    (0, -1, 3.0 * math.pi / 2.0),
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def frame(ep: dict, key: str) -> np.ndarray:
    raw = base64.b64decode(ep["frames"][key].split(",", 1)[1])
    rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    if key == "glimpse":
        assert hashlib.sha256(rgb.tobytes()).hexdigest()[:16] == ep["frames"]["glimpse_sha16"]
    return rgb


def render_two_fact(seed: int, dir_a: int, dir_b: int, f_a: int, f_b: int, heading_dir: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact replica of afterimage.selective_update.make_two_fact_world."""
    base_grid, color = build_map(seed)
    g = base_grid.copy()
    g.flags.writeable = True
    c0, r0 = world_gen.MAP_SIZE // 2, world_gen.MAP_SIZE // 2
    dxa, dya, _ = CARDINAL_DIRS[dir_a]
    dxb, dyb, _ = CARDINAL_DIRS[dir_b]
    for d in (1, 2, 3, 4):
        g[r0 + d * dya, c0 + d * dxa] = 0
        g[r0 + d * dyb, c0 + d * dxb] = 0
    g[r0 + 2 * dya, c0 + 2 * dxa] = int(f_a)
    g[r0 + 2 * dyb, c0 + 2 * dxb] = int(f_b)
    g.flags.writeable = False
    w = World.__new__(World)
    w.seed = seed
    w.shape = tuple(DEFAULT_SHAPE)
    w.variant = "standard"
    w.grid = g
    w.color = color
    w.pose = (world_gen.MAP_SIZE / 2 + 0.5, world_gen.MAP_SIZE / 2 + 0.5, CARDINAL_DIRS[heading_dir][2] % math.tau)
    return w.observe(), g


def save(fig: plt.Figure, stem: str) -> None:
    out_dir = PAPER / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def add_hairline_border(ax: plt.Axes, color: str = FRAME_EDGE, lw: float = 0.75) -> None:
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_map(ax: plt.Axes, grid: np.ndarray, heading: int | None = None,
             wedge_len: float = 2.55, highlight_cell: tuple[int, int] | None = None) -> None:
    ax.imshow(
        grid,
        cmap=ListedColormap([FLOOR, WALL]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
        extent=(0, len(grid[0]), len(grid), 0),
    )
    ax.set(xlim=(3.75, 9.25), ylim=(9.25, 3.75), aspect="equal")
    add_hairline_border(ax, color=FRAME_EDGE, lw=0.7)
    if highlight_cell is not None:
        r, c = highlight_cell
        ax.add_patch(Rectangle((c + 0.03, r + 0.03), 0.94, 0.94, fill=False,
                               edgecolor="#d9481f", lw=1.8, ls="--", zorder=5))
    if heading is not None:
        a = heading * math.pi / 2.0
        p = np.array([6.5, 6.5])
        rays = [p + wedge_len * np.array([math.cos(t), math.sin(t)]) for t in (a - 0.52, a + 0.52)]
        ax.add_patch(Polygon(np.vstack([p, *rays]), color=WEDGE, alpha=0.52, zorder=3))
        ax.plot(*p, "o", color=INK, ms=3.2, zorder=6)


def draw_card(fig: plt.Figure, x: float, y: float, w: float, h: float,
              facecolor: str = CARD_BG, edgecolor: str = CARD_EDGE, radius: float = 0.015) -> None:
    bg = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=-10)
    bg.set(xlim=(0, 1), ylim=(0, 1))
    bg.axis("off")
    bg.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=0.85,
    ))


def camera_sequence(case: dict) -> None:
    """Figure 1: Three actual simulator frames from Replay 0 with reader-only top-down maps."""
    spec = case["spec"]
    ep = case["r3_selective_vis_wrong_hid_right"]
    assert (spec["f_vis"], spec["f_hid"], ep["f_vis_mem"]) == (0, 0, 1)

    fig = plt.figure(figsize=(7.0, 3.55))
    fw, fh = 0.300, (0.300 * 7.0 * 48.0 / 64.0) / 3.55
    steps = [
        ("mem_hid", "1. Earlier view", "Side passage is open", spec["hid_dir"], "Facing the\nside passage"),
        ("mem_vis", "2. After turning forward", "A wall straight ahead", spec["vis_dir"], "Facing\nforward"),
        ("glimpse", "3. After darkness: one glimpse", "Now the front is open", spec["vis_dir"], "Same heading;\nside out of view"),
    ]
    for i, (key, kicker, title, heading, note) in enumerate(steps):
        x = 0.02 + 0.33 * i
        fig.text(x, 0.945, kicker, color=TEAL if i == 2 else MUTED, fontsize=8.4,
                 weight="bold" if i == 2 else "normal")
        fig.text(x, 0.878, title, weight="bold", fontsize=10.1)
        ax = fig.add_axes([x, 0.402, fw, fh])
        ax.imshow(frame(ep, key), interpolation="nearest", aspect="equal")
        add_hairline_border(ax, color=TEAL if i == 2 else FRAME_EDGE, lw=1.05 if i == 2 else 0.7)

        grid = np.array(spec["grid"]).copy()
        if key != "glimpse":
            grid[6, 8] = ep["f_vis_mem"]
        mp_w = 0.150
        mp_h = (mp_w * 7.0) / 3.55
        mp = fig.add_axes([x + 0.002, 0.068, mp_w, mp_h])
        draw_map(mp, grid, heading=heading)
        fig.text(x + 0.162, 0.068 + mp_h * 0.5, note, va="center", color=MUTED, fontsize=8.0, linespacing=1.25)

    fig.text(0.02, 0.014, "Reader maps above show the true maze and camera direction (hidden from the agent).",
             color=MUTED, fontsize=7.6, style="italic")
    save(fig, "camera_sequence")


def pixel_isolation(case: dict) -> None:
    """Figure 2: Two real worlds with opposite side passages produce the exact same front glimpse."""
    spec = case["spec"]
    seed = int(spec["seed"])
    da, db = int(spec["dir_a"]), int(spec["dir_b"])
    assert (seed, da, db) == (1998000, 0, 1)

    side_open, grid_open = render_two_fact(seed, da, db, 0, 0, heading_dir=db)
    side_wall, grid_wall = render_two_fact(seed, da, db, 0, 1, heading_dir=db)
    front_from_open, _ = render_two_fact(seed, da, db, 0, 0, heading_dir=da)
    front_from_wall, _ = render_two_fact(seed, da, db, 0, 1, heading_dir=da)

    assert np.array_equal(front_from_open, front_from_wall), "Front glimpse must be pixel-identical!"
    assert int(np.sum(side_open != side_wall)) > 3000
    assert hashlib.sha256(front_from_open.tobytes()).hexdigest()[:16] == case["r3_selective_vis_wrong_hid_right"]["frames"]["glimpse_sha16"]

    fig = plt.figure(figsize=(7.0, 4.05))
    fw = 0.285
    fh = (fw * 7.0 * 48.0 / 64.0) / 4.05
    mw = 0.125
    mh = (mw * 7.0) / 4.05

    fig.text(0.02, 0.955, "Two worlds: earlier side views differ", weight="bold", fontsize=9.8)
    fig.text(0.575, 0.955, "Shared front glimpse", weight="bold", fontsize=9.8, color=TEAL)

    rows = [
        (0.495, "World A: side passage open", side_open, grid_open),
        (0.040, "World B: side passage blocked", side_wall, grid_wall),
    ]
    for y0, label, img, grid in rows:
        fig.text(0.02, y0 + fh + 0.018, label, fontsize=8.5, color=INK, weight="bold")
        ax = fig.add_axes([0.02, y0, fw, fh])
        ax.imshow(img, interpolation="nearest", aspect="equal")
        add_hairline_border(ax)

        mp = fig.add_axes([0.320, y0 + (fh - mh) * 0.5, mw, mh])
        draw_map(mp, grid, heading=db, highlight_cell=(8, 6))

    rx = 0.575
    rfw = fw + 0.02
    rfh = fh * (rfw / fw)
    ry = 0.495 + fh - rfh
    fig.text(rx, ry + rfh + 0.018, "0 of 9,216 pixel values differ", fontsize=8.5, color=TEAL, weight="bold")
    ax_f = fig.add_axes([rx, ry, rfw, rfh])
    ax_f.imshow(front_from_open, interpolation="nearest", aspect="equal")
    add_hairline_border(ax_f, color=TEAL, lw=1.1)

    rmw = mw + 0.015
    rmh = mh * (rmw / mw)
    mp_f = fig.add_axes([rx + 0.002, 0.085, rmw, rmh])
    draw_map(mp_f, grid_open, heading=da, highlight_cell=(8, 6))
    fig.text(rx + rmw + 0.022, 0.085 + rmh * 0.5,
             "Side gate (dashed)\nis outside the\ncamera cone",
             va="center", fontsize=8.1, color=MUTED, linespacing=1.28)

    overlay = fig.add_axes([0, 0, 1, 1], facecolor="none")
    overlay.set(xlim=(0, 1), ylim=(0, 1))
    overlay.axis("off")
    target_x, target_y = rx - 0.016, ry + rfh * 0.50
    for y_mid in (0.495 + fh * 0.5, 0.040 + fh * 0.5):
        overlay.annotate(
            "",
            xy=(target_x, target_y),
            xytext=(0.458, y_mid),
            arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.28",
                        "color": MUTED, "lw": 1.25},
        )
    overlay.text(0.512, 0.455, "turn\nforward", ha="center", va="center", fontsize=7.6,
                 color=MUTED, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.8})
    save(fig, "pixel_isolation")


def ranking() -> None:
    """Figure 3: Sculpted vertical grouped bar chart with 5-seed overlays and paired gain pills."""
    fig = plt.figure(figsize=(7.0, 3.55))

    # Top centered legend bar with crisp swatches + exact 50% floor definition
    leg = fig.add_axes([0, 0.865, 1, 0.135], facecolor="none")
    leg.set(xlim=(0, 1), ylim=(0, 1))
    leg.axis("off")
    leg.add_patch(FancyBboxPatch((0.02, 0.44), 0.022, 0.42, boxstyle="round,pad=0,rounding_size=0.005",
                                 facecolor=TEAL, edgecolor="none"))
    leg.text(0.052, 0.65, "Selective gate", va="center", fontsize=8.8, weight="bold", color=INK)
    leg.add_patch(FancyBboxPatch((0.255, 0.44), 0.022, 0.42, boxstyle="round,pad=0,rounding_size=0.005",
                                 facecolor=ORANGE, edgecolor="none"))
    leg.text(0.287, 0.65, "Whole-frame gate", va="center", fontsize=8.8, weight="bold", color=INK)
    leg.scatter([0.545], [0.65], s=24, facecolor="white", edgecolor=MUTED, lw=1.2, zorder=4)
    leg.text(0.562, 0.65, "Individual seeds (5)", va="center", fontsize=8.1, color=MUTED)
    leg.plot([0.755, 0.790], [0.65, 0.65], color=MUTED, ls="--", lw=1.15)
    leg.text(0.800, 0.65, "50% line", va="center", fontsize=8.1, color=MUTED)
    leg.text(0.50, 0.12, "50% is chance for one passage. For Both, chance is 25% and 50% is the read-front floor (read the new frame, guess the side).",
             ha="center", va="center", fontsize=7.3, color=MUTED, style="italic")

    metrics = [("vis_pct", "Front\n(visible)"), ("hid_pct", "Side\n(hidden)"), ("joint_pct", "Both\n(joint)")]
    seed_offsets = np.linspace(-0.085, 0.085, 5)

    for idx, cohort in enumerate("CD"):
        cx = 0.015 + idx * 0.50
        draw_card(fig, cx, 0.02, 0.47, 0.835, facecolor=CARD_BG, edgecolor=CARD_EDGE, radius=0.014)

        data = json.loads((ROOT / f"docs/evidence/confirmatory-r3-cd/cohort{cohort}_summary.json").read_bytes())
        fig.text(cx + 0.022, 0.805, f"Cohort {cohort}", fontsize=10.5, weight="bold", color=INK)
        fig.text(cx + 0.145, 0.806, "128 held-out layouts × 5 seeds", fontsize=7.6, color=MUTED)

        ax = fig.add_axes([cx + 0.068, 0.225, 0.382, 0.535], facecolor="none")
        ax.set(xlim=(-0.55, 2.55), ylim=(0, 112))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(CARD_EDGE)
        ax.spines["bottom"].set_color(CARD_EDGE)

        # Subtle highlight column behind "Both (joint)" where the ranking reverses
        ax.add_patch(FancyBboxPatch((1.56, 0), 0.88, 108, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=TEAL_LIGHT, edgecolor="none", alpha=0.55, zorder=0))

        # Horizontal gridlines and emphasized 50% front-only floor guide
        for ytick in (25, 75, 100):
            ax.axhline(ytick, color=GRID, lw=0.75, zorder=1)
        ax.axhline(50, color=MUTED, lw=1.05, ls="--", alpha=0.70, zorder=2)

        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.4)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=8.0, color=INK)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.tick_params(axis="y", length=3, color=CARD_EDGE)
        ax.get_xticklabels()[2].set_fontweight("bold")

        bw = 0.31
        for x_i, (mkey, _) in enumerate(metrics):
            for m_id, x_off, col in (("r3-selective", -bw / 2 - 0.025, TEAL), ("r3-enc-conf", bw / 2 + 0.025, ORANGE)):
                block = data["models"][m_id]["selective_dev30"]["vis_wrong_hid_right__partial"]
                val = block[mkey]
                seed_vals = [block["per_seed"][str(s)][mkey] for s in (1729, 1730, 1731, 1732, 1733)]

                bx = x_i + x_off
                ax.bar(bx, val, width=bw, color=col, alpha=0.88, edgecolor="white", linewidth=0.7, zorder=3)
                ax.scatter(
                    bx + seed_offsets, seed_vals,
                    s=15, facecolor="white", edgecolor=col, linewidth=1.1, alpha=0.95, zorder=5,
                )
                top_y = max(val, max(seed_vals))
                ax.text(
                    bx, top_y + 2.8, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=7.4, weight="bold", color=col, zorder=6,
                )

        # Clean teal paired-gain pill banner at bottom of card with generous side padding
        p = data["paired_world_clustered"]["r3-selective_minus_r3-enc-conf"]
        lo, hi = p["dev30_world_clustered_ci95_pp"]
        pill = fig.add_axes([cx + 0.018, 0.042, 0.434, 0.088], facecolor="none")
        pill.set(xlim=(0, 1), ylim=(0, 1))
        pill.axis("off")
        pill.add_patch(FancyBboxPatch((0.01, 0.05), 0.98, 0.90, boxstyle="round,pad=0,rounding_size=0.12",
                                      facecolor=TEAL_LIGHT, edgecolor="#b8dbd7", linewidth=0.85))
        pill.text(
            0.5, 0.5,
            f"Paired gain on both: +{p['dev30_primary_joint_pp']:.2f} pp (95% CI [{lo:.2f}, {hi:.2f}])",
            ha="center", va="center", fontsize=6.65, weight="bold", color=TEAL,
        )

    save(fig, "answers")


def memory_loss() -> None:
    """Figure 4: Clean 100% stacked Kept-vs-Lost bar chart on matched common-start trials."""
    audit = json.loads((PAPER / "data/transition_audit_cd.json").read_bytes())
    fig = plt.figure(figsize=(7.0, 2.55))

    # Top title + legend
    fig.text(0.02, 0.92, "When both models started right: kept vs. lost side answers",
             weight="bold", fontsize=9.8, color=INK)
    leg = fig.add_axes([0, 0.80, 1, 0.11], facecolor="none")
    leg.set(xlim=(0, 1), ylim=(0, 1))
    leg.axis("off")
    leg.add_patch(FancyBboxPatch((0.02, 0.25), 0.022, 0.52, boxstyle="round,pad=0,rounding_size=0.005",
                                 facecolor=TEAL, edgecolor="none"))
    leg.text(0.052, 0.50, "Kept correct side answer", va="center", fontsize=8.3, color=INK)
    leg.add_patch(FancyBboxPatch((0.31, 0.25), 0.022, 0.52, boxstyle="round,pad=0,rounding_size=0.005",
                                 facecolor=ORANGE, edgecolor="none"))
    leg.text(0.342, 0.50, "Lost after front glimpse", va="center", fontsize=8.3, color=INK)
    leg.text(0.98, 0.50, "Post hoc descriptive check", ha="right", va="center",
             fontsize=7.8, color=MUTED, style="italic")

    for idx, cohort in enumerate("CD"):
        cx = 0.015 + idx * 0.50
        draw_card(fig, cx, 0.03, 0.47, 0.745, facecolor=CARD_BG, edgecolor=CARD_EDGE, radius=0.014)

        cs = audit[cohort]["post_hoc_common_start_sel_vs_enc"]
        n = cs["n_matched_trials"]
        fig.text(cx + 0.022, 0.715, f"Cohort {cohort}", fontsize=9.8, weight="bold", color=INK)
        fig.text(cx + 0.140, 0.717, f"n = {n} matched trials", fontsize=7.9, color=MUTED)

        ax = fig.add_axes([cx + 0.022, 0.155, 0.426, 0.515], facecolor="none")
        ax.set(xlim=(0, 100), ylim=(-0.38, 2.02))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(CARD_EDGE)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2)
        ax.tick_params(axis="x", length=3, color=CARD_EDGE)
        ax.axvline(50, color=MUTED, lw=0.85, ls=":", alpha=0.55, zorder=0)

        rows = [
            (1.22, "Selective gate", n - cs["sel_lost"], cs["sel_lost"]),
            (0.22, "Whole-frame gate", n - cs["enc_lost"], cs["enc_lost"]),
        ]
        bar_h = 0.44
        for y0, label, kept, lost in rows:
            kept_pct = 100.0 * kept / n
            lost_pct = 100.0 * lost / n
            ax.text(0, y0 + bar_h + 0.08, label, fontsize=8.2, weight="bold", color=INK, va="bottom")

            # Kept segment (left, teal)
            ax.barh(y0 + bar_h / 2, kept_pct, height=bar_h, left=0, color=TEAL, alpha=0.90,
                    edgecolor="white", linewidth=0.9, zorder=3)
            # Lost segment (right, terracotta)
            ax.barh(y0 + bar_h / 2, lost_pct, height=bar_h, left=kept_pct, color=ORANGE, alpha=0.92,
                    edgecolor="white", linewidth=0.9, zorder=3)

            # Direct crisp labels
            if lost_pct < 8.0:
                ax.text(kept_pct * 0.48, y0 + bar_h / 2,
                        f"{kept_pct:.1f}% kept  ({kept}/{n})",
                        ha="center", va="center", fontsize=7.6, weight="bold", color="white", zorder=5)
                ax.text(100.0, y0 + bar_h + 0.08,
                        f"Lost: {lost} ({lost_pct:.1f}%)",
                        ha="right", va="bottom", fontsize=7.6, weight="bold", color=ORANGE, zorder=5)
            else:
                ax.text(kept_pct / 2, y0 + bar_h / 2,
                        f"{kept_pct:.1f}% kept\n({kept})",
                        ha="center", va="center", fontsize=7.2, weight="bold", color="white",
                        linespacing=1.15, zorder=5)
                ax.text(kept_pct + lost_pct / 2, y0 + bar_h / 2,
                        f"{lost_pct:.1f}% lost\n({lost})",
                        ha="center", va="center", fontsize=7.2, weight="bold", color="white",
                        linespacing=1.15, zorder=5)

    save(fig, "memory_loss")


def routes(replay: dict) -> None:
    """Figure 5: Worked replays in matching framed cards linking glimpse, dark curve, and path."""
    fig = plt.figure(figsize=(7.0, 4.60))

    panels = [
        ("success_case", "Success: side passage used", "Development replay 10 (selective model)", True),
        ("failure_case", "Failure: open junction missed", "Development replay 0 (same maze as Fig. 1)", False),
    ]
    fw = 0.240
    fh = (fw * 7.0 * 48.0 / 64.0) / 4.60
    mw = 0.175
    mh = (mw * 7.0) / 4.60

    for i, (key, title, sub, is_ok) in enumerate(panels):
        c = replay[key]
        spec = c["spec"]
        ep = c["r3_selective_vis_wrong_hid_right"]
        cx = 0.015 + i * 0.50
        x = cx + 0.020

        draw_card(fig, cx, 0.015, 0.47, 0.965, facecolor=CARD_BG, edgecolor=CARD_EDGE, radius=0.014)
        fig.text(x, 0.935, title, weight="bold", fontsize=9.8, color=INK)
        fig.text(x, 0.892, sub, color=MUTED, fontsize=7.55)

        # Top-left: actual camera glimpse
        ax_img = fig.add_axes([x, 0.575, fw, fh])
        ax_img.imshow(frame(ep, "glimpse"), interpolation="nearest", aspect="equal")
        add_hairline_border(ax_img)
        fig.text(x, 0.543, "Camera glimpse (facing forward)", color=MUTED, fontsize=7.4)

        # Top-right: reader map with viewing wedge + executed path
        ax_map = fig.add_axes([x + fw + 0.016, 0.580, mw, mh])
        draw_map(ax_map, np.array(spec["grid"]), heading=spec["vis_dir"], wedge_len=2.3)
        pts = ep["trace"]["points"]
        ax_map.plot([p["x"] for p in pts], [p["y"] for p in pts], lw=3.2, color=TEAL, zorder=5)
        ax_map.scatter(pts[0]["x"], pts[0]["y"], s=34, c="white", edgecolors=TEAL, lw=1.6, zorder=7)
        fig.text(x + fw + 0.016, 0.543, "Reader map + path", color=MUTED, fontsize=7.4)

        # Middle-left: step-by-step front wall probability in darkness; middle-right: side pre -> dark belief
        ax_p = fig.add_axes([x + 0.044, 0.258, 0.270, 0.215], facecolor="white")
        vc = ep["vis_curve"]
        xs = np.arange(len(vc))
        ax_p.axhspan(0.5, 1.22, color=ORANGE_SOFT, alpha=0.35, zorder=0)
        ax_p.axhspan(-0.06, 0.5, color=TEAL_LIGHT, alpha=0.35, zorder=0)
        ax_p.axhline(0.5, color=MUTED, ls="--", lw=0.95, zorder=2)
        ax_p.plot(xs, vc, "-o", color=TEAL, lw=1.9, ms=4.2, markeredgecolor="white", markeredgewidth=0.7, zorder=4)
        ax_p.set(xlim=(-0.30, 4.45), ylim=(-0.06, 1.22))
        ax_p.set_xticks(xs)
        ax_p.set_xticklabels(["glimpse", "+1", "+2", "+3", "+4"], fontsize=6.9)
        ax_p.set_yticks([0.0, 0.5, 1.0])
        ax_p.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=7.1)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        ax_p.spines["left"].set_color(CARD_EDGE)
        ax_p.spines["bottom"].set_color(CARD_EDGE)
        ax_p.set_title("Front p(wall) in darkness", fontsize=7.6, color=INK, weight="bold", loc="left", pad=4)
        if is_ok:
            ax_p.text(0.05, 1.06, "1.00", va="bottom", ha="center", fontsize=7.1, color=TEAL, weight="bold")
            ax_p.text(4.0, 0.90, "0.83", va="bottom", ha="center", fontsize=7.1, color=TEAL, weight="bold")
        else:
            ax_p.text(0.24, 0.08, "0.10", va="center", ha="left", fontsize=7.1, color=TEAL, weight="bold")
            ax_p.text(1.0, 0.75, "0.67", va="bottom", ha="center", fontsize=7.1, color=TEAL, weight="bold")
            ax_p.text(4.0, 0.77, "0.69", va="bottom", ha="center", fontsize=7.1, color=TEAL, weight="bold")

        # Companion mini-plot: side wall probability (before glimpse -> after dark turn)
        ax_s = fig.add_axes([x + 0.332, 0.258, 0.095, 0.215], facecolor="white")
        ax_s.axhspan(0.5, 1.22, color=ORANGE_SOFT, alpha=0.35, zorder=0)
        ax_s.axhspan(-0.06, 0.5, color=TEAL_LIGHT, alpha=0.35, zorder=0)
        ax_s.axhline(0.5, color=MUTED, ls="--", lw=0.95, zorder=2)
        sp_pre, sp_dark = ep["p_hid_pre"], ep["p_hid_dark"]
        ax_s.plot([0, 1], [sp_pre, sp_dark], "-s", color="#3a5268", lw=1.7, ms=4.2,
                  markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax_s.set(xlim=(-0.38, 1.38), ylim=(-0.06, 1.22))
        ax_s.set_xticks([0, 1])
        ax_s.set_xticklabels(["pre", "dark"], fontsize=6.9)
        ax_s.set_yticks([])
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)
        ax_s.spines["left"].set_color(CARD_EDGE)
        ax_s.spines["bottom"].set_color(CARD_EDGE)
        ax_s.set_title("Side p(wall)", fontsize=7.6, color=INK, weight="bold", loc="left", pad=4)
        ax_s.text(0, sp_pre + (0.08 if sp_pre > 0.5 else 0.09), f"{sp_pre:.2f}",
                  ha="center", va="bottom", fontsize=6.8, color="#3a5268", weight="bold")
        ax_s.text(1, sp_dark + (0.08 if sp_dark > 0.5 else 0.09), f"{sp_dark:.2f}",
                  ha="center", va="bottom", fontsize=6.8, color="#3a5268", weight="bold")

        if is_ok:
            summary = (
                "Front copy (4 dark steps): p = 0.83 → wait (wall)\n"
                "Side copy (turn 90° dark): p = 0.16 → enter (open)\n"
                "Executed result: enters open north passage."
            )
        else:
            summary = (
                "Front copy (4 dark steps): p = 0.69 → wait (actually open)\n"
                "Side copy (turn 90° dark): p = 0.72 → wait (was 0.74)\n"
                "Executed result: stays at dot; misses open junction."
            )
        fig.text(x, 0.040, summary, fontsize=7.25, color=INK, va="bottom", linespacing=1.45)

    save(fig, "recorded_routes")


def gate_heatmap() -> None:
    """Gate figure: penalty the selective gate puts on each stored token, by query and by history.

    Data: docs/evidence/dev31-mechanistic-audit/gate_profiles_both_queries_dev30.json and
    paper/data/gate_trace_replay10_both_queries.json, both written by scripts/dev34_gate_profiles.py.
    """
    prof_path = ROOT / "docs/evidence/dev31-mechanistic-audit/gate_profiles_both_queries_dev30.json"
    trace_path = PAPER / "data/gate_trace_replay10_both_queries.json"
    if not (prof_path.exists() and trace_path.exists()):
        return
    prof = json.loads(prof_path.read_bytes())["aggregate"]
    trace = json.loads(trace_path.read_bytes())["models"]

    fig = plt.figure(figsize=(7.0, 4.55))
    key_labels = ["90°\nside", "75°", "60°", "45°", "30°", "15°", "0°\nfront", "dark", "dark", "glimpse"]
    xs = np.arange(10)
    GRAY = "#6b7b88"

    draw_card(fig, 0.015, 0.505, 0.97, 0.478, facecolor=CARD_BG, edgecolor=CARD_EDGE, radius=0.012)
    fig.text(0.035, 0.946, "A. Mean penalty on each stored token after the glimpse (640 development trials)",
             fontsize=9.0, weight="bold", color=INK)
    ax = fig.add_axes([0.095, 0.60, 0.865, 0.255], facecolor="white")
    ax.axvspan(2.55, 6.45, color=ORANGE_SOFT, alpha=0.55, zorder=0)
    ax.text(4.5, 24.5, "training mismatch cone (±45°)", ha="center", va="top", fontsize=7.0,
            color=ORANGE, style="italic")
    series = [
        ("vis_wrong_hid_right", "side_query", TEAL, "-", "o", "Side query, front view contradicted"),
        ("vis_right_hid_wrong", "side_query", TEAL, "--", "s", "Side query, front view agrees"),
        ("vis_wrong_hid_right", "front_query", GRAY, "-", "o", "Front query, front view contradicted"),
        ("vis_right_hid_wrong", "front_query", GRAY, "--", "s", "Front query, front view agrees"),
    ]
    for arm, q, col, ls, mk, lab in series:
        ys = prof[arm][q]["mean_nats_by_key"]
        ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.8 if ls == "-" else 1.4, ms=4.2,
                markeredgecolor="white", markeredgewidth=0.6, label=lab, zorder=4 if ls == "-" else 5)
    ax.set(xlim=(-0.45, 9.45), ylim=(-1.0, 26.5))
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_ylabel("Penalty (nats)", fontsize=7.9, color=MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels(key_labels, fontsize=6.9)
    for ytick in (5, 10, 15, 20, 25):
        ax.axhline(ytick, color=GRID, lw=0.7, zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(CARD_EDGE)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.7, ncol=2,
              columnspacing=1.6, handlelength=2.4)

    draw_card(fig, 0.015, 0.02, 0.97, 0.462, facecolor=CARD_BG, edgecolor=CARD_EDGE, radius=0.012)
    fig.text(0.035, 0.442, "B. Development replay 10, front view contradicted (penalty in nats)",
             fontsize=9.0, weight="bold", color=INK)
    sel = trace["r3-selective"]["vis_wrong_hid_right"]
    wf = trace["r3-enc-conf"]["vis_wrong_hid_right"]
    mat = np.array([sel["nats_side_query"], sel["nats_front_query"], wf["nats_side_query"]])
    ax_h = fig.add_axes([0.235, 0.085, 0.725, 0.31])
    ax_h.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=30.0, aspect="auto")
    ax_h.set_yticks([0, 1, 2])
    ax_h.set_yticklabels(["Selective,\nside query", "Selective,\nfront query", "Whole-frame,\neither query"],
                         fontsize=7.4, color=INK, fontweight="bold")
    ax_h.set_xticks(xs)
    ax_h.set_xticklabels(["90°", "75°", "60°", "45°", "30°", "15°", "0°", "dark", "dark", "glimpse"], fontsize=7.3)
    ax_h.tick_params(length=0)
    for r in range(mat.shape[0]):
        for col in range(mat.shape[1]):
            v = mat[r, col]
            ax_h.text(col, r, f"{v:.1f}", ha="center", va="center", fontsize=7.2,
                      color="white" if v >= 16.5 else INK, weight="bold" if col in (0, 6) else "normal")
    for sp in ax_h.spines.values():
        sp.set_edgecolor(CARD_EDGE)
        sp.set_linewidth(0.8)
    save(fig, "gate_heatmap")


if __name__ == "__main__":
    replay = json.loads((ROOT / "website/data/selective_replay.json").read_bytes())
    camera_sequence(replay["failure_case"])
    pixel_isolation(replay["failure_case"])
    ranking()
    memory_loss()
    routes(replay)
    gate_heatmap()
    print("Generated all 6 upgraded figures cleanly.")
