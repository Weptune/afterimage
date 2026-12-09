"""Generate minimalist figure and evidence README for dev24 executed-action navigation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("docs/evidence/executed-nav-20261209/summary.json")
OUT_DIR = SUMMARY_PATH.parent

C_INK = "#181b20"
C_MUTED = "#6b7280"
C_SPINE = "#d0d5dd"
C_GRID = "#eef0f4"
C_RED = "#c93b3b"
C_PURP = "#7d4e8d"
C_TEAL = "#1f8a7a"
C_BLUE = "#2563a8"
C_GREEN = "#36855b"
C_SLATE = "#64748b"

ORDER = [
    ("transformer-blind", "Ordinary Transformer", C_RED),
    ("transformer-tagged-redark", "Tagged + Redark", C_PURP),
    ("transformer-l0gate", "Native L0-Gate", C_TEAL),
    ("transformer-blind-l0_flush", "L0-Flush (inference)", "#2d92c4"),
    ("transformer-blind-kv_flush", "KV-Flush (inference)", C_BLUE),
    ("blind-gru", "Blind-GRU", C_GREEN),
]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_INK,
        "axes.titlecolor": C_INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.0,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def make_figure(data: dict) -> None:
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Net Navigation Success (Own -> Donor, Conflicting-Donor subset) ---
    ys = np.arange(len(ORDER))[::-1]
    ctrl = data["degenerate_controls"]
    ax1.axvline(ctrl["always_turn"]["net_success_all"] * 100, color=C_MUTED, ls=":", lw=1.0, alpha=0.8)
    ax1.axvline(ctrl["always_forward"]["net_success_all"] * 100, color=C_MUTED, ls="--", lw=1.0, alpha=0.8)
    ax1.text(ctrl["always_turn"]["net_success_all"] * 100 + 0.6, -0.58, "always turn\n43%", fontsize=7.6, color=C_MUTED, va="bottom")
    ax1.text(ctrl["always_forward"]["net_success_all"] * 100 + 0.6, -0.58, "always fwd\n56%", fontsize=7.6, color=C_MUTED, va="bottom")

    for y, (key, label, col) in zip(ys, ORDER):
        o = data["models"][key]["modes"]["latent"]["opp_dream"]
        own_v = o["own_net_success"] * 100
        don_v = o["donor_net_success"] * 100
        delta = o["delta_net_success_mean"] * 100
        neg_ci = o["delta_net_success_neg_ci"]
        ax1.plot([own_v, don_v], [y, y], color=col, lw=2.4, alpha=0.85, zorder=2)
        ax1.scatter([own_v], [y], facecolor="#ffffff", edgecolor=col, s=56, lw=1.8, zorder=3, label="Own memory" if y == ys[0] else None)
        ax1.scatter([don_v], [y], facecolor=col, edgecolor=col, s=56, lw=1.2, zorder=4, label="Conflicting donor" if y == ys[0] else None)
        txt_x = max(own_v, don_v) + 1.6
        ax1.text(txt_x, y, f"{delta:+.1f} pp ({neg_ci}/5)", va="center", ha="left", fontsize=8.4,
                 color=col if neg_ci >= 3 else C_MUTED, fontweight="semibold" if neg_ci >= 3 or key == "transformer-l0gate" else "normal")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _, lbl, _ in ORDER])
    ax1.set_xlim(38, 114)
    ax1.set_ylim(-0.78, len(ORDER) - 0.35)
    ax1.set_xlabel("Net navigation success (%) — collision-free & corridor passage")
    ax1.set_title("A. Closed-loop executed success (conflicting donor)", loc="left", pad=24)
    ax1.grid(axis="x", color=C_GRID, lw=0.7)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, fontsize=8.2, handletextpad=0.35, columnspacing=1.0)

    # --- Panel B: Physical Wall Collisions vs Open-Corridor Passage (4 core models) ---
    core = [
        ("transformer-blind", "Transformer", C_RED),
        ("transformer-tagged-redark", "Tagged+Redark", C_PURP),
        ("transformer-l0gate", "Native L0-Gate", C_TEAL),
        ("blind-gru", "Blind-GRU", C_GREEN),
    ]
    x = np.arange(len(core))
    w = 0.28
    coll_own = [data["models"][k]["modes"]["latent"]["opp_dream"]["own_collision_rate"] * 100 for k, _, _ in core]
    coll_don = [data["models"][k]["modes"]["latent"]["opp_dream"]["donor_collision_rate"] * 100 for k, _, _ in core]
    pass_own = [data["models"][k]["modes"]["latent"]["opp_dream"]["own_open_passage_rate"] * 100 for k, _, _ in core]
    pass_don = [data["models"][k]["modes"]["latent"]["opp_dream"]["donor_open_passage_rate"] * 100 for k, _, _ in core]

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax2.bar(x - w * 0.55, coll_don, width=w, color=[c for _, _, c in core], alpha=0.88)
    ax2.scatter(x - w * 0.55, coll_own, facecolor="#ffffff", edgecolor=C_INK, s=36, lw=1.4, zorder=5)
    ax2.bar(x + w * 0.55, pass_don, width=w, color=[c for _, _, c in core], alpha=0.28, edgecolor=[c for _, _, c in core], lw=1.3)
    ax2.scatter(x + w * 0.55, pass_own, facecolor="#ffffff", edgecolor=C_INK, s=36, lw=1.4, zorder=5)

    for i in range(len(core)):
        cy = (max(coll_don[i], coll_own[i]) + 2.6) if abs(coll_don[i] - coll_own[i]) < 7 else (coll_don[i] + 2.0)
        py = (max(pass_don[i], pass_own[i]) + 2.6) if abs(pass_don[i] - pass_own[i]) < 7 else (pass_don[i] + 2.0)
        ax2.text(x[i] - w * 0.55, cy, f"{coll_don[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, color=C_INK)
        ax2.text(x[i] + w * 0.55, py, f"{pass_don[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, color=C_INK)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in core], fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Episode rate (%)")
    ax2.set_title("B. Physical collisions & corridor passage (conflicting donor)", loc="left", pad=24)
    ax2.grid(axis="y", color=C_GRID, lw=0.7)
    handles = [
        Patch(facecolor=C_SLATE, alpha=0.85, label="Collision (donor)"),
        Patch(facecolor=C_SLATE, alpha=0.25, edgecolor=C_SLATE, lw=1.2, label="Open passage (donor)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffffff", markeredgecolor=C_INK, markeredgewidth=1.4, markersize=5.5, label="Own baseline"),
    ]
    ax2.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, fontsize=7.9, handletextpad=0.35, columnspacing=0.9)

    fig.tight_layout(w_pad=2.4)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"executed_navigation.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(data: dict) -> None:
    ctrl = data["degenerate_controls"]
    lines = [
        "# Executed-Action Closed-Loop Simulator Navigation (`dev24_executed_nav`)",
        "",
        "Closed-loop dark navigation where every chosen action (`Action.RIGHT` if `p_wall >= 0.5` else `Action.FORWARD`)",
        "is executed directly in the raycaster simulator (`world.advance(act)`) for `T_exec = 20` dark steps",
        "(`20 × 0.15 = 3.00` cells = `NEAR`) after `B = 12` blind steps and `R = 1` real sensory recontact frame.",
        "",
        "- **Cohort:** `dev24_executed_nav` (`1992000..1992199`, `100` disjoint paired worlds per seed × 5 seeds `1729–1733`).",
        "- **Physical collision definition:** executed `Action.FORWARD` whose simulator Euclidean displacement is `< 0.15 - 1e-6` (blocked by a wall cell in `world.grid`).",
        "- **Open-corridor passage:** on open starts (`truth_0 == 0`), zero collisions and forward progress along initial heading `>= 1.5` cells.",
        "- **Net navigation success:** collision-free on wall starts (`truth_0 == 1`) AND open-corridor passage on open starts (`truth_0 == 0`).",
        "- **Per-episode replay traces:** saved under `runs/executed-nav-20261209/<model>/s<seed>/episodes.jsonl`.",
        "",
        "![Executed-action navigation summary](executed_navigation.png)",
        "",
        "## Degenerate Controls (`n = 100` worlds; 57 open starts, 43 wall starts)",
        "",
        "| Policy | Collision (all) | Collision (wall starts) | Open passage | Unnecessary turns | Net success |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `always_turn` | {ctrl['always_turn']['collision_rate_all']*100:.1f}% | {ctrl['always_turn']['collision_rate_wall']*100:.1f}% | {ctrl['always_turn']['open_passage_rate']*100:.1f}% | {ctrl['always_turn']['unnecessary_turns_mean']:.1f} | {ctrl['always_turn']['net_success_all']*100:.1f}% |",
        f"| `always_forward` | {ctrl['always_forward']['collision_rate_all']*100:.1f}% | {ctrl['always_forward']['collision_rate_wall']*100:.1f}% | {ctrl['always_forward']['open_passage_rate']*100:.1f}% | {ctrl['always_forward']['unnecessary_turns_mean']:.1f} | {ctrl['always_forward']['net_success_all']*100:.1f}% |",
        "",
        "## 5-Seed Closed-Loop Results — Latent Readout Policy",
        "",
        "### All 100 Paired Worlds (`n = 100 / seed`, `500` total)",
        "",
        "| Model / Policy | Collision own -> donor (pos CI) | Open passage own -> donor (neg CI) | Unnec. turns own -> donor | Fwd progress own -> donor | Net success own -> donor (neg CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label, _ in ORDER:
        a = data["models"][key]["modes"]["latent"]["all"]
        lines.append(
            f"| {label} | {a['own_collision_rate']*100:.1f}% -> {a['donor_collision_rate']*100:.1f}% ({a['delta_collision_pos_ci']}/5) "
            f"| {a['own_open_passage_rate']*100:.1f}% -> {a['donor_open_passage_rate']*100:.1f}% ({a['delta_open_passage_neg_ci']}/5) "
            f"| {a['own_unnecessary_turns']:.2f} -> {a['donor_unnecessary_turns']:.2f} "
            f"| {a['own_forward_progress']:+.2f} -> {a['donor_forward_progress']:+.2f} "
            f"| {a['own_net_success']*100:.1f}% -> {a['donor_net_success']*100:.1f}% ({a['delta_net_success_neg_ci']}/5) |"
        )

    lines += [
        "",
        "### Conflicting-Donor Subset (`opp_dream`: donor predicted opposite wall before recontact)",
        "",
        "| Model / Policy | Mean `n/seed` (`per-seed`) | Collision own -> donor (pos CI) | Wall-start collision | Open passage own -> donor (neg CI) | Net success own -> donor (neg CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label, _ in ORDER:
        o = data["models"][key]["modes"]["latent"]["opp_dream"]
        n_str = f"{o['n_mean']:.1f} ({','.join(str(x) for x in o['n_per_seed'])})"
        lines.append(
            f"| {label} | {n_str} "
            f"| {o['own_collision_rate']*100:.1f}% -> {o['donor_collision_rate']*100:.1f}% ({o['delta_collision_pos_ci']}/5) "
            f"| {o['own_wall_collision_rate']*100:.1f}% -> {o['donor_wall_collision_rate']*100:.1f}% ({o['delta_wall_collision_pos_ci']}/5) "
            f"| {o['own_open_passage_rate']*100:.1f}% -> {o['donor_open_passage_rate']*100:.1f}% ({o['delta_open_passage_neg_ci']}/5) "
            f"| {o['own_net_success']*100:.1f}% -> {o['donor_net_success']*100:.1f}% ({o['delta_net_success_neg_ci']}/5) |"
        )

    lines += [
        "",
        "### Probe-Free Pixel Policy — Conflicting-Donor Subset",
        "",
        "| Model / Policy | Collision own -> donor (pos CI) | Open passage own -> donor (neg CI) | Net success own -> donor (neg CI) |",
        "|---|---:|---:|---:|",
    ]
    for key, label, _ in ORDER:
        po = data["models"][key]["modes"]["pixel"]["opp_dream"]
        lines.append(
            f"| {label} | {po['own_collision_rate']*100:.1f}% -> {po['donor_collision_rate']*100:.1f}% ({po['delta_collision_pos_ci']}/5) "
            f"| {po['own_open_passage_rate']*100:.1f}% -> {po['donor_open_passage_rate']*100:.1f}% ({po['delta_open_passage_neg_ci']}/5) "
            f"| {po['own_net_success']*100:.1f}% -> {po['donor_net_success']*100:.1f}% ({po['delta_net_success_neg_ci']}/5) |"
        )

    lines += [
        "",
        "## Reproduction",
        "",
        "```powershell",
        "$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'",
        "& .\\.venv-cpu\\Scripts\\python.exe -m scripts.executed_navigation_assay",
        "& .\\.venv-cpu\\Scripts\\python.exe -m scripts.report_executed_nav",
        "```",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    make_figure(data)
    write_readme(data)
    print(f"Wrote {OUT_DIR / 'executed_navigation.png'} and {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
