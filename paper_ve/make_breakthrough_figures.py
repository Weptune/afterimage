"""Generate 3 museum-grade, 100% CPU-only (ZERO PyTorch) publication figures for the three
PRI-WM breakthroughs in `paper_ve/main.pdf`:
  1. `fig12_pri_slot_compositional.pdf/.png`: Slot-PRI-WM Two-Cover Double-Factorization Proof
     (Real 96x96 opposing-pair RGB frames + Spatial Factorization + OOD Cost Factorization)
  2. `fig13_pri_coupled_shroud.pdf/.png`: Slot-Attn-PRI-WM Coupled Outer-Shroud 2x2 Double Dissociation
     (Real 96x96 coupled-shroud RGB frames + 2x2 Quadrant Accuracy/Return + Cross-Slot Channel L1)
  3. `fig14_pri_active_cal.pdf/.png`: ActiveCal-PRI Exact BOCPD + 1-Shot Physical Self-Calibration
     (Episode-by-episode smudge adaptation curves + Silently Overconfident OOD Indicator rescue + 5-shift overview)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from verifiable_exec import pri_compositional as comp

PRI_OUT = Path("docs/evidence/pri-wm")
FIG_DIR = Path("paper_ve/figs_final")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Harmonized Afterimage editorial palette (colorblind-safe, clean editorial contrast)
C_TEAL   = "#006D63"   # Ours (Slot-PRI-WM / Slot-Attn-PRI-WM / ActiveCal-PRI)
C_TEAL2  = "#0D9488"   # Secondary teal (BOCPD-only)
C_NAVY   = "#0F2942"   # Oracle / primary ink
C_BLUE   = "#2563EB"   # Direct / Cond-Neural
C_VIOLET = "#7C3AED"   # Indep-Slot / Dirichlet-Online
C_RUST   = "#C2410C"   # Global-PRI-WM / Static / failure contrast
C_AMBER  = "#D97706"   # Verify-and-Log / caution
C_SLATE  = "#64748B"   # NoCheck / Recover-Only

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.6,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.85,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "figure.dpi": 260,
    "savefig.dpi": 260,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def _load(name: str) -> dict | None:
    p = PRI_OUT / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  Saved {FIG_DIR / stem}.pdf/.png", flush=True)


def _render_coupled_rgb(kit_id: int, covers: tuple[int, int], coupled: bool,
                        states: list[int], closed: tuple[int, int]) -> np.ndarray:
    """Pure-PIL replica of `pri_coupled_shroud.render` (ZERO PyTorch dependency)."""
    rng = np.random.default_rng(kit_id)
    centers = tuple(
        (x + int(rng.integers(-3, 4)), y + int(rng.integers(-3, 4)))
        for x, y in ((24, 25), (71, 25), (24, 72), (71, 72))
    )
    tint = int(rng.integers(-12, 13))
    bg = 52 + tint
    image = Image.new("RGB", (96, 96), (bg, bg + 8, bg + 13))
    d = ImageDraw.Draw(image)
    for i, ((x, y), state) in enumerate(zip(centers, states)):
        d.rounded_rectangle((x - 19, y - 20, x + 19, y + 20), radius=4, fill="#88959b", outline="#adb9bb")
        for dx in (-15, 15):
            d.ellipse((x + dx - 1, y - 16, x + dx + 1, y - 14), fill="#46545b")
        cover = covers[i] if i < 2 else comp.NEUTRAL
        shut = i < 2 and bool(closed[i])
        d.rounded_rectangle((x - 11, y - 9, x + 11, y + 10), radius=3, fill="#2a363b", outline="#d6b671")
        visible = (cover != comp.REVEALS and not shut) or (cover == comp.NEUTRAL)
        if i == 0 and coupled and bool(closed[1]):
            visible = False
        if state >= 0 and visible:
            dy = -4 * state
            d.polygon([(x - 8, y - 5 + dy), (x + 6, y - 5), (x + 8, y + 6), (x - 7, y + 6 + dy)],
                      fill="#d9b56c", outline="#443928")
            d.line((x - 6, y + dy, x + 6, y), fill="#f8db97", width=2)
        if i < 2:
            yy = y if shut else y + 14
            h = 9 if shut else 3
            box = (x - 12, yy - h, x + 12, yy + h)
            if cover == comp.NEUTRAL:
                d.rectangle(box, outline="#76c9ce", width=2)
            else:
                d.rectangle(box, fill="#506371" if cover == comp.HIDES else "#485660", outline="#c2cdd1")
            if cover == comp.REVEALS:
                color = ("#72cf8b" if state == 0 else "#f37664") if shut and state >= 0 else "#b0a795"
                d.rectangle((x + 5, yy - 2, x + 10, yy + 2), fill=color)
    if coupled:
        x0, y0 = centers[0]
        x1, y1 = centers[1]
        if closed[1]:
            d.rectangle((x0 - 15, y0 - 12, x1 - 12, y0 + 12), fill="#4a5864", outline="#f2b84b", width=2)
            for sx in range(x0 - 11, x1 - 16, 7):
                d.line((sx, y0 - 10, sx + 3, y0 + 10), fill="#f2b84b", width=2)
        else:
            yy1 = y1 + 14
            d.rectangle((x1 - 22, yy1 - 4, x1 - 12, yy1 + 4), fill="#4a5864", outline="#f2b84b", width=2)
            d.line((x1 - 19, yy1 - 2, x1 - 15, yy1 + 2), fill="#f2b84b", width=2)
            d.line((x0 + 19, y0, x1 - 19, y1), fill="#e0a840", width=2)
    return np.array(image)


def make_fig12_slot_compositional():
    d = _load("pri_slot_2cover_test")
    if d is None:
        return
    u_def = d["summary"]["unseen"]["default_cam_on"]["policies"]
    u_hs = d["summary"]["unseen"]["high_stakes_ood"]["policies"]
    aud = d["audit"]

    # Pick a real unseen opposing (HIDES, REVEALS) test kit!
    te_kits = comp.kits("test")
    k_opp = next(k for k in te_kits if k.covers == (comp.HIDES, comp.REVEALS))
    im_open = comp.render(k_opp, [-1, -1, -1, -1], (0, 0))
    im_opt_s = comp.render(k_opp, [0, 0, 0, 0], (0, 1))   # DEFER Bay 0, EARLY Bay 1 (both seated)
    im_opt_j = comp.render(k_opp, [1, 1, 0, 0], (0, 1))   # DEFER Bay 0, EARLY Bay 1 (both jammed -> both visible!)

    fig = plt.figure(figsize=(10.8, 5.75))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.25], hspace=0.42)
    top = outer[0].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.25], wspace=0.34)
    bot = outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.46)

    # Row 1 (Panel A): Real 96x96 opposing-pair RGB views + Channel L1 audit
    for idx, (im, ttl, col) in enumerate((
        (im_open,  "Opening Frame\n(A: Hides, B: Reveals)", C_NAVY),
        (im_opt_s, "Pose (Open, Closed)\nBoth SEATED (Visible)", C_TEAL),
        (im_opt_j, "Pose (Open, Closed)\nBoth JAMMED (Visible)", C_RUST),
    )):
        ax = fig.add_subplot(top[0, idx])
        ax.imshow(im, interpolation="nearest")
        ax.set_title(ttl, fontsize=8.4, color=col, pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94A3B8"); sp.set_linewidth(0.9)

    ax3 = fig.add_subplot(top[0, 3])
    x_l1 = np.arange(2)
    w = 0.34
    s_l1 = [aud["seen_pairs"]["slot_check_l1"], aud["unseen_opposing"]["slot_check_l1"]]
    g_l1 = [aud["seen_pairs"]["global_check_l1"], aud["unseen_opposing"]["global_check_l1"]]
    ax3.bar(x_l1 - w / 2, s_l1, w, color=C_TEAL, label="Slot-PRI-WM")
    ax3.bar(x_l1 + w / 2, g_l1, w, color=C_RUST, label="Global-PRI-WM")
    for i, (sv, gv) in enumerate(zip(s_l1, g_l1)):
        ax3.text(i - w / 2, sv + 0.02, f"{sv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)
        ax3.text(i + w / 2, gv + 0.02, f"{gv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_RUST)
    ax3.set_xticks(x_l1)
    ax3.set_xticklabels(["Seen Pairs\n(n=36)", "Unseen Opposing\n(n=36)"], fontsize=7.8)
    ax3.set_ylim(0, 0.86)
    ax3.set_ylabel("Mean Channel $L_1$", fontsize=8.1)
    ax3.set_title("2.9x Lower Compositional $L_1$", fontsize=8.4, color=C_NAVY, pad=5)
    ax3.legend(frameon=False, fontsize=7.4, loc="upper left")
    ax3.grid(axis="y", linestyle="--", alpha=0.55)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    # Row 2 Left (Panel B): Spatial Factorization Proof on 36 Unseen Opposing Pairs (default_cam_on)
    ax_b = fig.add_subplot(bot[0, 0])
    pols_b = [
        ("Slot-PRI-WM (Ours)", "Slot-PRI-WM", C_TEAL),
        ("Oracle-PRI-2C", "Oracle-PRI-2C", C_NAVY),
        ("Cond-Neural-2C", "Cond-Neural-2C", C_BLUE),
        ("PRI-NoCheck-2C", "PRI-NoCheck-2C", C_SLATE),
        ("Recover-Only-2C", "Recover-Only-2C", C_AMBER),
        ("Global-PRI-WM", "Global-PRI-WM", C_RUST),
    ]
    y_pos = np.arange(len(pols_b))[::-1]
    rets_b = [u_def[k]["ret"] for _, k, _ in pols_b]
    jnts_b = [u_def[k]["joint_correct"] * 100 for _, k, _ in pols_b]
    cols_b = [c for _, _, c in pols_b]
    ax_b.barh(y_pos, rets_b, height=0.62, color=cols_b, alpha=0.92)
    for yp, rv, jv, (_, k, _) in zip(y_pos, rets_b, jnts_b, pols_b):
        df = u_def[k]["defects"] * 100
        ax_b.text(rv + 0.14, yp, f"{rv:+.2f}  ({jv:.0f}% joint, {df:.1f}% def)",
                  va="center", ha="left", fontsize=7.7, fontweight="bold" if k == "Slot-PRI-WM" else "normal",
                  color=C_TEAL if k == "Slot-PRI-WM" else "#1E293B")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for lbl, _, _ in pols_b], fontsize=8.0)
    ax_b.set_xlim(0, 11.4)
    ax_b.set_xlabel("Mean Return on 36 Unseen Opposing Test Pairs")
    ax_b.set_title("B. Spatial Factorization (default_cam_on)", color=C_NAVY, pad=6)
    ax_b.grid(axis="x", linestyle="--", alpha=0.55)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Row 2 Right (Panel C): Check-Channel vs Direct-Cost Factorization on OOD high_stakes_ood
    ax_c = fig.add_subplot(bot[0, 1])
    pols_c = [
        ("Slot-PRI-WM (Ours)", "Slot-PRI-WM", C_TEAL),
        ("Oracle-PRI-2C", "Oracle-PRI-2C", C_NAVY),
        ("Slot-Direct-2C", "Slot-Direct-2C", C_VIOLET),
        ("Global-PRI-WM", "Global-PRI-WM", C_RUST),
        ("PRI-NoCheck-2C", "PRI-NoCheck-2C", C_SLATE),
        ("Cond-Neural-2C", "Cond-Neural-2C", C_BLUE),
    ]
    y_c = np.arange(len(pols_c))[::-1]
    rets_c = [u_hs[k]["ret"] for _, k, _ in pols_c]
    cols_c = [c for _, _, c in pols_c]
    ax_c.barh(y_c, rets_c, height=0.62, color=cols_c, alpha=0.92)
    for yp, rv, (_, k, _) in zip(y_c, rets_c, pols_c):
        lck = u_hs[k]["locks"]
        ax_c.text(rv + 0.06, yp, f"{rv:+.2f}  (locks={lck:.2f})",
                  va="center", ha="left", fontsize=7.7, fontweight="bold" if k == "Slot-PRI-WM" else "normal",
                  color=C_TEAL if k == "Slot-PRI-WM" else "#1E293B")
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for lbl, _, _ in pols_c], fontsize=8.0)
    ax_c.set_xlim(4.4, 7.15)
    ax_c.set_xlabel("Mean Return on Unseen OOD High Stakes ($C_{def}=45$)")
    ax_c.set_title("C. Channel vs. Direct Cost (high_stakes_ood)", color=C_NAVY, pad=6)
    ax_c.grid(axis="x", linestyle="--", alpha=0.55)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    fig.text(0.01, 0.995, "A. Held-Out Unseen Opposing Two-Cover Kit (96x96 RGB) and Channel Audit", fontsize=9.2, fontweight="bold", color=C_NAVY, va="top")
    _save(fig, "fig12_pri_slot_compositional")


def make_fig13_coupled_shroud():
    d = _load("pri_coupled_shroud_test")
    if d is None:
        return
    aud = d["audit"]
    # Render a real coupled-shroud test kit (kit_id=92002 is unseen opposing + coupled!)
    k_id = 92002
    covs = (comp.HIDES, comp.REVEALS)
    im_open = _render_coupled_rgb(k_id, covs, True, [-1, -1, -1, -1], (0, 0))
    im_c1_shut = _render_coupled_rgb(k_id, covs, True, [1, 0, 0, 0], (0, 1))  # Cover 1 closed -> shroud blinds Bay 0!
    im_c1_open = _render_coupled_rgb(k_id, covs, True, [1, 0, 0, 0], (0, 0))  # Cover 1 open -> Bay 0 jam visible!

    fig = plt.figure(figsize=(10.8, 5.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.25], hspace=0.42)
    top = outer[0].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.35], wspace=0.34)
    bot = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.32)

    for idx, (im, ttl, col) in enumerate((
        (im_open,    "Opening Frame\n(Amber Shroud Rail)", C_NAVY),
        (im_c1_shut, "Cover 1 Closed\n(Shroud Blinds Bay 0!)", C_RUST),
        (im_c1_open, "Cover 1 Deferred\n(Bay 0 Jam Visible)", C_TEAL),
    )):
        ax = fig.add_subplot(top[0, idx])
        ax.imshow(im, interpolation="nearest")
        ax.set_title(ttl, fontsize=8.4, color=col, pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94A3B8"); sp.set_linewidth(0.9)

    ax3 = fig.add_subplot(top[0, 3])
    qs = ["unseen_indep", "seen_coupled", "unseen_coupled"]
    qlbl = ["Unseen\nIndep", "Seen\nCoupled", "Unseen\nCoupled"]
    x = np.arange(len(qs))
    w = 0.25
    ax3.bar(x - w, [aud[q]["slot_attn_l1"] for q in qs], w, color=C_TEAL, label="Slot-Attn")
    ax3.bar(x,     [aud[q]["indep_slot_l1"] for q in qs], w, color=C_VIOLET, label="Indep-Slot")
    ax3.bar(x + w, [aud[q]["global_l1"] for q in qs], w, color=C_RUST, label="Global")
    ax3.set_xticks(x); ax3.set_xticklabels(qlbl, fontsize=7.6)
    ax3.set_ylim(0, 0.50)
    ax3.set_ylabel("4-Pose Channel $L_1$", fontsize=8.0)
    ax3.set_title("Cross-Slot Channel $L_1$", fontsize=8.4, color=C_NAVY, pad=5)
    ax3.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, fontsize=6.8, loc="upper left", ncol=2)
    ax3.grid(axis="y", linestyle="--", alpha=0.55)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    ax_b = fig.add_subplot(bot[0, 0])
    slices_b = [
        ("Unseen Opposing\n(Independent)", "unseen_indep"),
        ("Coupled Shroud\n(All Coupled)", "coupled_all"),
        ("Unseen Opposing\n+ Coupled Shroud", "unseen_coupled"),
    ]
    models_b = [
        ("Slot-Attn-PRI-WM (Ours)", "Slot-Attn-PRI-WM", C_TEAL),
        ("Indep-Slot-PRI-WM", "Indep-Slot-PRI-WM", C_VIOLET),
        ("Global-PRI-WM", "Global-PRI-WM", C_RUST),
        ("Cond-Neural-CS", "Cond-Neural-CS", C_BLUE),
    ]
    xb = np.arange(len(slices_b))
    wb = 0.20
    for mi, (mlbl, mkey, col) in enumerate(models_b):
        vals = [d["summary"][sk]["default_cam_on"]["policies"][mkey]["opt_match"] * 100 for _, sk in slices_b]
        off = (mi - 1.5) * wb
        ax_b.bar(xb + off, vals, wb, color=col, label=mlbl, alpha=0.92)
        for xi, v in enumerate(vals):
            ax_b.text(xi + off, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.7,
                      fontweight="bold" if mkey == "Slot-Attn-PRI-WM" else "normal", color=col)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for lbl, _ in slices_b], fontsize=7.9)
    ax_b.set_ylim(0, 118)
    ax_b.set_ylabel("Exact Optimal Joint Work-Order Match (%)")
    ax_b.set_title("B. 2x2 Double Dissociation (default_cam_on)", color=C_NAVY, pad=6)
    ax_b.grid(axis="y", linestyle="--", alpha=0.55)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    ax_c = fig.add_subplot(bot[0, 1])
    xc = np.arange(len(slices_b))
    for mi, (mlbl, mkey, col) in enumerate(models_b):
        vals = [d["summary"][sk]["default_cam_on"]["policies"][mkey]["ret"] for _, sk in slices_b]
        off = (mi - 1.5) * wb
        ax_c.bar(xc + off, vals, wb, color=col, label=mlbl, alpha=0.92)
        for xi, v in enumerate(vals):
            y_off = 0.14 if mi != 1 else 0.34  # subtle vertical stagger so +6.48 & +6.50 never touch!
            ax_c.text(xi + off, v + y_off, f"{v:+.2f}", ha="center", va="bottom", fontsize=6.5,
                      fontweight="bold" if mkey == "Slot-Attn-PRI-WM" else "normal", color=col)
    for xi, (_, sk) in enumerate(slices_b):
        orc = d["summary"][sk]["default_cam_on"]["policies"]["Oracle-PRI-CS"]["ret"]
        ax_c.hlines(orc, xi - 0.42, xi + 0.42, colors=C_NAVY, linestyles="--", linewidth=1.35,
                    label="Oracle-PRI-CS (Upper Bound)" if xi == 0 else None)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for lbl, _ in slices_b], fontsize=7.9)
    ax_c.set_ylim(0, 7.85)
    ax_c.set_ylabel("Mean Episode Return (default_cam_on)")
    ax_c.set_title("C. Episode Return vs. Joint 4-Pose Oracle", color=C_NAVY, pad=6)
    ax_c.grid(axis="y", linestyle="--", alpha=0.55)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # One clean shared horizontal legend centered below Panels B & C (ZERO overlap with bars!)
    handles, labels = ax_c.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.51, -0.045),
               ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    fig.text(0.01, 0.995, "A. Held-Out Coupled Outer-Shroud Kit (96x96 RGB) and 4-Pose Channel Audit", fontsize=9.2, fontweight="bold", color=C_NAVY, va="top")
    _save(fig, "fig13_pri_coupled_shroud")


def make_fig14_active_cal():
    d = _load("pri_active_cal_test")
    if d is None:
        return
    sm_c = d["curves"]["bay0_smudge_ood"]
    sm_s = d["summary"]["bay0_smudge_ood"]["policies"]
    uf_s = d["summary"]["cover_reveals_unfam"]["policies"]

    fig = plt.figure(figsize=(11.6, 4.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.18, 1.32], wspace=0.36)

    # Panel A: Episode-by-episode mechanical lock ramp on bay0_smudge_ood (ep -4..23)
    ax_a = fig.add_subplot(gs[0, 0])
    eps = [e["ep"] for e in sm_c["active_cal_pri"]]
    def _smooth(arr, w=3):
        return [float(np.mean(arr[max(0, i - w + 1):i + 1])) for i in range(len(arr))]
    ax_a.axvline(0, color="#DC2626", linestyle="--", linewidth=1.15, alpha=0.85)
    ax_a.text(-0.65, 0.25, "Smudge starts", color="#DC2626", fontsize=7.3, fontweight="bold", ha="right", va="center", rotation=90)
    for key, lbl, col, ls, lw in (
        ("active_cal_pri",   f"ActiveCal-PRI (ret {sm_s['active_cal_pri']['ret']:+.2f}, {sm_s['active_cal_pri']['defect']*100:.1f}%d)", C_TEAL, "-", 2.2),
        ("bocpd_only",       f"BOCPD-Only (ret {sm_s['bocpd_only']['ret']:+.2f}, {sm_s['bocpd_only']['defect']*100:.1f}%d)", C_TEAL2, "--", 1.5),
        ("dirichlet_online", f"Dirichlet (ret {sm_s['dirichlet_online']['ret']:+.2f}, {sm_s['dirichlet_online']['defect']*100:.1f}%d)", C_VIOLET, "-.", 1.7),
        ("static",           f"Static PRI (ret {sm_s['static']['ret']:+.2f}, {sm_s['static']['defect']*100:.1f}%d)", C_RUST, ":", 1.6),
    ):
        lcks = _smooth([e["locks"] for e in sm_c[key]], w=3)
        ax_a.plot(eps, lcks, label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax_a.set_xlabel("Episode Relative to Unannounced Lens Smudge")
    ax_a.set_ylabel("Mechanical Lock Rate (3-ep rolling)")
    ax_a.set_title("A. Fast Smudge Adaptation (BOCPD)", color=C_NAVY, pad=6)
    ax_a.set_xlim(-4, 23); ax_a.set_ylim(-0.02, 0.78)
    ax_a.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, fontsize=6.8, loc="upper left")
    ax_a.grid(True, linestyle="--", alpha=0.55)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: Horizontal bar chart for Silently Overconfident OOD Indicator (`cover_reveals_unfam`)
    ax_b = fig.add_subplot(gs[0, 1])
    pols_b = [
        ("ActiveCal-PRI\n(Ours)", "active_cal_pri", C_TEAL),
        ("Dirichlet Online", "dirichlet_online", C_VIOLET),
        ("Static PRI-WM", "static", C_RUST),
        ("BOCPD-Only", "bocpd_only", C_TEAL2),
        ("Cond-Neural", "neural_cond", C_BLUE),
        ("Recover-Only", "recover_only", C_SLATE),
    ]
    yb = np.arange(len(pols_b))[::-1]
    rets_b = [uf_s[k]["ret"] for _, k, _ in pols_b]
    defs_b = [uf_s[k]["defect"] * 100 for _, k, _ in pols_b]
    cols_b = [c for _, _, c in pols_b]
    ax_b.barh(yb, rets_b, height=0.62, color=cols_b, alpha=0.92)
    for yi, rv, dv, (_, k, col) in zip(yb, rets_b, defs_b, pols_b):
        ax_b.text(rv + 0.12, yi, f"{rv:+.2f} ({dv:.1f}% def)", va="center", ha="left", fontsize=7.3,
                  fontweight="bold" if k == "active_cal_pri" else "normal",
                  color=C_TEAL if k == "active_cal_pri" else "#1E293B")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([l for l, _, _ in pols_b], fontsize=7.6)
    ax_b.set_xlim(0, 7.1)
    ax_b.set_xlabel("Post-Shift Return (ep 0..23)")
    ax_b.set_title("B. Silent OOD Indicator Catch", color=C_NAVY, pad=6)
    ax_b.grid(axis="x", linestyle="--", alpha=0.55)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: All 5 Deployment Shifts Summary (ActiveCal vs Dirichlet vs Static vs Cond-Neural)
    ax_c = fig.add_subplot(gs[0, 2])
    shifts = [
        ("Clean", "clean"),
        ("Noise\n$\\sigma=28$", "heavy_noise"),
        ("Dim\n$-40$", "dim_ood"),
        ("Silent OOD\nIndicator", "cover_reveals_unfam"),
        ("Bay-0\nSmudge", "bay0_smudge_ood"),
    ]
    xc = np.arange(len(shifts))
    wc = 0.20
    for mi, (lbl, k, col) in enumerate((
        ("ActiveCal-PRI (Ours)", "active_cal_pri", C_TEAL),
        ("Dirichlet Online", "dirichlet_online", C_VIOLET),
        ("Static PRI-WM", "static", C_RUST),
        ("Cond-Neural", "neural_cond", C_BLUE),
    )):
        vals = [d["summary"][sh]["policies"][k]["ret"] for _, sh in shifts]
        off = (mi - 1.5) * wc
        ax_c.bar(xc + off, vals, wc, color=col, label=lbl, alpha=0.92)
    ax_c.axhline(0, color="#64748B", linewidth=0.85)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([l for l, _ in shifts], fontsize=7.3)
    ax_c.set_ylim(-2.75, 6.85)
    ax_c.set_ylabel("Post-Shift Return (72 Fresh Test Kits)")
    ax_c.set_title("C. All 5 Unannounced Shifts (Zero Labels)", color=C_NAVY, pad=6)
    ax_c.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=6.8, loc="lower left", ncol=2)
    ax_c.grid(axis="y", linestyle="--", alpha=0.55)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    _save(fig, "fig14_pri_active_cal")


def make_fig_phys_record_clean():
    p = Path("docs/evidence/physical-record/results.json")
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    s = data["scenarios"]
    start, clue_a, clue_b = 0, 0, 1
    marker = s["three_positions"]["frontier"][4]["code"][4 * start + 2 * clue_a + clue_b]

    def _render_track(track_size: int, position: int) -> np.ndarray:
        rgb = np.full((30, 88, 3), (221, 230, 235), dtype=np.uint8)
        rgb[3:27, 4:84] = (23, 40, 56)
        centers = np.linspace(20, 68, track_size).astype(int)
        for c in centers:
            rgb[8:22, c - 8:c + 9] = (62, 89, 108)
            rgb[9:21, c - 7:c + 8] = (12, 30, 45)
        x = centers[position]
        rgb[9:21, x - 7:x + 8] = (238, 175, 67)
        rgb[10:12, x - 6:x + 7] = (255, 220, 135)
        return rgb

    before, live, early_replay, late_replay = (_render_track(3, x) for x in (start, marker, start, marker))
    assert not np.array_equal(before, live)
    np.testing.assert_array_equal(before, early_replay)
    np.testing.assert_array_equal(live, late_replay)

    fig = plt.figure(figsize=(10.0, 4.0))
    fig.text(0.018, 0.935, "Physical Marker Test: Catching Replayed Camera Feeds",
             fontsize=12.5, fontweight="bold", color=C_NAVY)
    labels = ("1. Before the move", "2. Live image", "3. Early replay", "4. Later replay")
    subtitles = ("Marker starts in slot 1.", "Camera shows moved marker.",
                 "Frozen image still shows slot 1.", "Matches live image.")
    for i, (label, subtitle, frame) in enumerate(zip(labels, subtitles, (before, live, early_replay, late_replay))):
        x = 0.018 + i * 0.247
        ax = fig.add_axes([x, 0.525, 0.220, 0.260])
        ax.imshow(frame, interpolation="nearest")
        ax.set_axis_off()
        fig.text(x, 0.808, label, fontsize=9.2, fontweight="bold", color=C_NAVY)
        fig.text(x, 0.498, subtitle, fontsize=8.1, color="#52667A")

    ax = fig.add_axes([0.214, 0.125, 0.690, 0.302])
    values = [
        ("Two positions", s["two_positions"]["frontier"][4]),
        ("Three positions", s["three_positions"]["frontier"][4]),
        ("Same rule, later replay", data["frozen_transfer"]["after_write_replay"]),
    ]
    y = np.arange(len(values))[::-1]
    for i, (_, row) in enumerate(values):
        for m, k, c in ((0.14, "recall", "#1763A0"), (-0.14, "live_status", C_TEAL)):
            v = 100.0 * row[k]
            ax.barh(y[i] + m, v, height=0.24, color=c, label=k if i == 0 else None)
            ax.text(v + 1.0, y[i] + m, f"{v:.0f}%", va="center", color=C_NAVY, fontsize=8.0)
    ax.set(yticks=y, yticklabels=[v[0] for v in values], xlim=(0, 111),
           xticks=(0, 25, 50, 75, 100), xlabel="Correct answers (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#DBE5EE", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(["Missing clue", "Camera freshness"], loc="upper right", bbox_to_anchor=(1.00, 1.27),
              frameon=False, fontsize=8.0, ncol=2)
    _save(fig, "fig_phys_record_clean")


def main():
    make_fig12_slot_compositional()
    make_fig13_coupled_shroud()
    make_fig14_active_cal()
    make_fig_phys_record_clean()


if __name__ == "__main__":
    main()
