"""Build all five simulation-first manuscript figures from archived data (zero PyTorch)."""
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
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from afterimage._vendor import world_gen
from afterimage.environment import DEFAULT_SHAPE, World, build_map

INK = "#18242d"
MUTED = "#586671"
LIGHT_RULE = "#d4dce1"
BLUE = "#12675e"     # Selective memory
ORANGE = "#9e4826"   # Whole-frame memory
WEDGE = "#59a39b"
FLOOR = "#f5f2ed"
WALL = "#3f4c56"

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
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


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
    ax.axis("off")
    if highlight_cell is not None:
        r, c = highlight_cell
        ax.add_patch(Rectangle((c + 0.06, r + 0.06), 0.88, 0.88, fill=False,
                               edgecolor=ORANGE, lw=1.3, ls="--", zorder=5))
    if heading is not None:
        a = heading * math.pi / 2.0
        p = np.array([6.5, 6.5])
        rays = [p + wedge_len * np.array([math.cos(t), math.sin(t)]) for t in (a - 0.52, a + 0.52)]
        ax.add_patch(Polygon(np.vstack([p, *rays]), color=WEDGE, alpha=0.52, zorder=3))
        ax.plot(*p, "o", color=INK, ms=3.2, zorder=6)


def camera_sequence(case: dict) -> None:
    """Figure 1: Three actual simulator frames from Replay 0 with reader-only top-down maps."""
    spec = case["spec"]
    ep = case["r3_selective_vis_wrong_hid_right"]
    assert (spec["f_vis"], spec["f_hid"], ep["f_vis_mem"]) == (0, 0, 1)

    fig = plt.figure(figsize=(7.0, 3.35))
    # 64x48 exact 4:3 frame width=0.302 -> 2.114 in, height=1.5855 in -> 0.4733 of 3.35 in
    fw, fh = 0.302, (0.302 * 7.0 * 48.0 / 64.0) / 3.35
    steps = [
        ("mem_hid", "1. Earlier view", "Side passage is open", spec["hid_dir"], "Facing the\nside passage"),
        ("mem_vis", "2. After turning forward", "A wall straight ahead", spec["vis_dir"], "Facing\nforward"),
        ("glimpse", "3. After darkness: one glimpse", "Now the front is open", spec["vis_dir"], "Same heading;\nside out of view"),
    ]
    for i, (key, kicker, title, heading, note) in enumerate(steps):
        x = 0.02 + 0.33 * i
        fig.text(x, 0.945, kicker, color=BLUE if i == 2 else MUTED, fontsize=8.4,
                 weight="bold" if i == 2 else "normal")
        fig.text(x, 0.875, title, weight="bold", fontsize=10.2)
        ax = fig.add_axes([x, 0.375, fw, fh])
        ax.imshow(frame(ep, key), interpolation="nearest", aspect="equal")
        ax.axis("off")

        grid = np.array(spec["grid"]).copy()
        if key != "glimpse":
            grid[6, 8] = ep["f_vis_mem"]
        mp_w = 0.132
        mp_h = (mp_w * 7.0) / 3.35
        mp = fig.add_axes([x + 0.002, 0.055, mp_w, mp_h])
        draw_map(mp, grid, heading=heading)
        fig.text(x + 0.144, 0.055 + mp_h * 0.5, note, va="center", color=MUTED, fontsize=8.1, linespacing=1.25)

    fig.text(0.02, 0.012, "Reader maps above show the true maze and camera direction (hidden from the agent).",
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
    # Exact 4:3 frames: width=0.285 (1.995 in) -> height=1.49625 in -> 0.3694 of 4.05 in
    fw = 0.285
    fh = (fw * 7.0 * 48.0 / 64.0) / 4.05
    mw = 0.125
    mh = (mw * 7.0) / 4.05

    # Column headers
    fig.text(0.02, 0.955, "Two worlds: earlier side views differ", weight="bold", fontsize=9.8)
    fig.text(0.575, 0.955, "Shared front glimpse", weight="bold", fontsize=9.8, color=BLUE)

    rows = [
        (0.495, "World A: side passage open", side_open, grid_open),
        (0.040, "World B: side passage blocked", side_wall, grid_wall),
    ]
    for y0, label, img, grid in rows:
        fig.text(0.02, y0 + fh + 0.018, label, fontsize=8.5, color=INK, weight="bold")
        ax = fig.add_axes([0.02, y0, fw, fh])
        ax.imshow(img, interpolation="nearest", aspect="equal")
        ax.axis("off")

        mp = fig.add_axes([0.320, y0 + (fh - mh) * 0.5, mw, mh])
        draw_map(mp, grid, heading=db, highlight_cell=(8, 6))

    # Right: ONE shared front glimpse aligned cleanly with top row label
    rx = 0.575
    rfw = fw + 0.02
    rfh = fh * (rfw / fw)
    ry = 0.495 + fh - rfh
    fig.text(rx, ry + rfh + 0.018, "0 of 9,216 pixel values differ", fontsize=8.5, color=BLUE, weight="bold")
    ax_f = fig.add_axes([rx, ry, rfw, rfh])
    ax_f.imshow(front_from_open, interpolation="nearest", aspect="equal")
    ax_f.axis("off")

    # Small reader map beneath shared front glimpse showing dashed side gate outside viewing cone
    rmw = mw + 0.015
    rmh = mh * (rmw / mw)
    mp_f = fig.add_axes([rx + 0.002, 0.085, rmw, rmh])
    draw_map(mp_f, grid_open, heading=da, highlight_cell=(8, 6))
    fig.text(rx + rmw + 0.022, 0.085 + rmh * 0.5,
             "Side gate (dashed)\nis outside the\ncamera cone",
             va="center", fontsize=8.1, color=MUTED, linespacing=1.28)

    # Clean vector arrows converging from both left rows to the single front glimpse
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
    """Figure 3: Ranking reversal on locked Cohorts C and D with paired gain intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.40))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.14, top=0.76, wspace=0.22)
    fig.text(0.03, 0.915, "Selective memory", color=BLUE, weight="bold", fontsize=9.5)
    fig.text(0.27, 0.915, "Learned whole-frame memory", color=ORANGE, weight="bold", fontsize=9.5)
    keys = ("vis_pct", "hid_pct", "joint_pct")

    for cohort, ax in zip("CD", axes):
        data = json.loads((ROOT / f"docs/evidence/confirmatory-r3-cd/cohort{cohort}_summary.json").read_bytes())
        ax.axis("off")
        ax.set(xlim=(0, 114), ylim=(-1.12, 2.98))
        ax.text(0, 2.86, f"Cohort {cohort}", fontsize=10.8, weight="bold")
        # Quiet 50% chance guide labeled cleanly at the top
        ax.plot([50, 50], [-0.55, 2.38], color=LIGHT_RULE, lw=0.95, ls=":", zorder=0)
        ax.text(50, 2.46, "50%", ha="center", va="bottom", fontsize=7.0, color=MUTED)

        for y, key, label in zip((1.98, 0.89, -0.20), keys, ("Front correct", "Side correct", "Both correct")):
            ax.text(0, y + 0.14, label, fontsize=8.8, va="bottom",
                    weight="bold" if key == "joint_pct" else "normal")
            for m, off, col in (("r3-selective", 0.0, BLUE), ("r3-enc-conf", -0.27, ORANGE)):
                val = data["models"][m]["selective_dev30"]["vis_wrong_hid_right__partial"][key]
                ax.plot([0, val], [y + off, y + off], lw=4.0, color=col, solid_capstyle="butt", zorder=2)
                ax.text(val + 1.5, y + off, f"{val:.1f}%", fontsize=7.8, va="center",
                        color=col, weight="bold" if key == "joint_pct" else "normal", clip_on=False)

        # Paired advantage callout from locked summary
        p = data["paired_world_clustered"]["r3-selective_minus_r3-enc-conf"]
        lo, hi = p["dev30_world_clustered_ci95_pp"]
        ax.text(
            0, -0.86,
            f"Paired gain on both: +{p['dev30_primary_joint_pp']:.2f} pp  (95% CI [{lo:.2f}, {hi:.2f}])",
            fontsize=7.6, color=BLUE, va="top",
        )

    save(fig, "answers")


def memory_loss() -> None:
    """Figure 4: Post hoc common-start loss rate when both models initially knew the side passage."""
    audit = json.loads((PAPER / "data/transition_audit_cd.json").read_bytes())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.55))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.10, top=0.66, wspace=0.22)
    fig.text(0.03, 0.87, "Hidden answers lost after the glimpse", weight="bold", fontsize=9.6)
    fig.text(0.505, 0.87, "(matched trials where both models started right)", color=MUTED, fontsize=8.2)

    for cohort, ax in zip("CD", axes):
        cs = audit[cohort]["post_hoc_common_start_sel_vs_enc"]
        n = cs["n_matched_trials"]
        ax.axis("off")
        ax.set(xlim=(0, 88), ylim=(-0.45, 1.55))
        ax.text(0, 1.38, f"Cohort {cohort}  (n = {n})", fontsize=9.4, weight="bold")
        for y, label, lost, col in (
            (0.75, "Selective", cs["sel_lost"], BLUE),
            (0.10, "Whole-frame", cs["enc_lost"], ORANGE),
        ):
            pct = 100.0 * lost / n
            ax.text(0, y + 0.16, label, fontsize=8.1, color=MUTED, va="bottom")
            ax.plot([0, max(pct, 0.9)], [y, y], lw=4.2, color=col, solid_capstyle="butt")
            ax.text(max(pct, 0.9) + 1.8, y, f"{lost} of {n}  ({pct:.1f}%)",
                    fontsize=8.0, color=col, weight="bold", va="center", clip_on=False)

    save(fig, "memory_loss")


def routes(replay: dict) -> None:
    """Figure 5: Worked replays linking camera glimpse, dark probability curve, and executed action."""
    fig = plt.figure(figsize=(7.0, 4.45))

    panels = [
        ("success_case", "Success: side passage used", "Development replay 10 (selective model)", True),
        ("failure_case", "Failure: open junction missed", "Development replay 0 (selective model; same maze as Fig. 1)", False),
    ]
    fw = 0.255
    fh = (fw * 7.0 * 48.0 / 64.0) / 4.45
    mw = 0.185
    mh = (mw * 7.0) / 4.45

    for i, (key, title, sub, is_ok) in enumerate(panels):
        c = replay[key]
        spec = c["spec"]
        ep = c["r3_selective_vis_wrong_hid_right"]
        x = 0.02 + i * 0.50

        fig.text(x, 0.955, title, weight="bold", fontsize=10.0, color=INK)
        fig.text(x, 0.908, sub, color=MUTED, fontsize=7.65)

        # Top-left: actual camera glimpse (largest visual element)
        ax_img = fig.add_axes([x, 0.575, fw, fh])
        ax_img.imshow(frame(ep, "glimpse"), interpolation="nearest", aspect="equal")
        ax_img.axis("off")
        fig.text(x, 0.542, "Camera glimpse (facing forward)", color=MUTED, fontsize=7.6)

        # Top-right: reader map with viewing wedge + executed movement
        ax_map = fig.add_axes([x + fw + 0.018, 0.58, mw, mh])
        draw_map(ax_map, np.array(spec["grid"]), heading=spec["vis_dir"], wedge_len=2.3)
        pts = ep["trace"]["points"]
        ax_map.plot([p["x"] for p in pts], [p["y"] for p in pts], lw=3.2, color=BLUE, zorder=5)
        ax_map.scatter(pts[0]["x"], pts[0]["y"], s=34, c="white", edgecolors=BLUE, lw=1.6, zorder=7)
        fig.text(x + fw + 0.018, 0.542, "Reader map + path", color=MUTED, fontsize=7.6)

        # Middle: step-by-step front wall probability in darkness (consistent teal for selective model)
        ax_p = fig.add_axes([x + 0.048, 0.258, 0.398, 0.215])
        vc = ep["vis_curve"]
        xs = np.arange(len(vc))
        ax_p.axhline(0.5, color=MUTED, ls="--", lw=0.9, zorder=1)
        ax_p.plot(xs, vc, "-o", color=BLUE, lw=1.9, ms=4.2, zorder=3)
        ax_p.set(xlim=(-0.28, 4.42), ylim=(-0.06, 1.22))
        ax_p.set_xticks(xs)
        ax_p.set_xticklabels(["glimpse", "+1", "+2", "+3", "+4 dark"], fontsize=7.3)
        ax_p.set_yticks([0.0, 0.5, 1.0])
        ax_p.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=7.3)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        ax_p.spines["left"].set_color(LIGHT_RULE)
        ax_p.spines["bottom"].set_color(LIGHT_RULE)
        ax_p.set_title("Front wall probability in darkness", fontsize=8.0,
                       color=INK, loc="left", pad=4)
        ax_p.text(4.36, 0.54, "wait", ha="right", va="bottom", fontsize=6.9, color=MUTED)
        ax_p.text(4.36, 0.45, "enter", ha="right", va="top", fontsize=6.9, color=MUTED)
        if is_ok:
            ax_p.text(0.0, 1.07, "1.00", va="bottom", ha="center", fontsize=7.3, color=BLUE, weight="bold")
            ax_p.text(4.0, 0.90, "0.83", va="bottom", ha="center", fontsize=7.3, color=BLUE, weight="bold")
        else:
            ax_p.text(0.22, 0.08, "0.10", va="center", ha="left", fontsize=7.3, color=BLUE, weight="bold")
            ax_p.text(1.0, 0.76, "0.67", va="bottom", ha="center", fontsize=7.3, color=BLUE, weight="bold")
            ax_p.text(4.0, 0.78, "0.69", va="bottom", ha="center", fontsize=7.3, color=BLUE, weight="bold")

        # Bottom: concise forked post-glimpse decisions that fit comfortably in 0.46 width
        if is_ok:
            summary = (
                "Front copy (4 dark steps): p = 0.83 → wait (wall)\n"
                "Side copy (turn 90° dark): p = 0.16 → enter (open)\n"
                "Executed result: enters open north passage."
            )
        else:
            summary = (
                "Front copy (4 dark steps): p = 0.69 → wait (open!)\n"
                "Side copy (turn 90° dark): p = 0.72 → wait (0.74 pre)\n"
                "Executed result: stays at dot; misses open junction."
            )
        fig.text(x, 0.032, summary, fontsize=7.55, color=INK, va="bottom", linespacing=1.45)

    save(fig, "recorded_routes")


if __name__ == "__main__":
    replay = json.loads((ROOT / "website/data/selective_replay.json").read_bytes())
    camera_sequence(replay["failure_case"])
    pixel_isolation(replay["failure_case"])
    ranking()
    memory_loss()
    routes(replay)
    print("Generated all 5 figures cleanly.")
