"""Generate all 7 publication figures for the unified Afterimage flagship paper (`paper_ve/main.pdf`).

Runs strictly on CPU with NumPy + Matplotlib from archived evidence under `docs/evidence/` and `paper/data/`.
Clean, minimalistic, publication-grade typography and colorblind-accessible palette.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

EV = Path("docs/evidence/verifiable-exec")
DEST = Path("paper_ve/figures")

NAVY, TEAL, BLUE, RUST, AMBER, GREY = "#122D44", "#006D63", "#1763A0", "#A63F16", "#B86B00", "#5A6E82"
INDIGO = "#4A3E99"
LIGHT = "#E6EDF4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
})


def save(fig, name: str):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(DEST / f"{name}.png", dpi=160)
    plt.close(fig)


def _pick_key_steps(steps: list[dict], frames: np.ndarray, max_panels: int = 5):
    """Select up to 5 crisp narrative keyframes (open, pre-crash, POWER CUT, teardown/recovery, final)."""
    n = len(steps)
    if n <= max_panels:
        return list(range(n))
    int_idx = next((i for i, s in enumerate(steps) if s.get("interrupted")), n // 2)
    td_idx = next((i for i, s in enumerate(steps) if "reopen_cover" in s["action"]), None)
    idxs = [0]
    if int_idx > 1:
        idxs.append(int_idx - 1)
    idxs.append(int_idx)
    if td_idx is not None and td_idx not in idxs:
        idxs.append(td_idx)
    elif int_idx + 1 < n - 1:
        idxs.append(int_idx + 1)
    idxs.append(n - 1)
    out = []
    for k in idxs:
        if k not in out:
            out.append(k)
    out.sort()
    return out[:max_panels]


def _short_act(name: str) -> str:
    return (name.replace("seat_fast", "fast")
                .replace("seat_witness", "witness")
                .replace("close_cover", "close C")
                .replace("reopen_cover", "TEARDOWN C")
                .replace("tug_test", "tug")
                .replace("POWER_CUT_WIPE", "POWER CUT!")
                .replace("OPEN", "Start"))


def fig1_hero_replay():
    """Figure 1: Side-by-side paired replay on the EXACT SAME held-out test kit & power cut."""
    rep = json.loads((EV / "showcase_replays_test.json").read_text(encoding="utf-8"))
    art = np.load(EV / "showcase_replays_test.npz")

    # Prefer stacked_notched or flat_opaque for maximum visual punch!
    arch = next((a for a in ("stacked_notched", "flat_opaque", "stacked_opaque") if a in rep), list(rep.keys())[0])
    ex = rep[arch]
    rec_steps = ex["recover_only"]["steps"]
    vaw_steps = ex["vawm"]["steps"]
    rec_fr = art[f"{arch}_rec_frames"]
    vaw_fr = art[f"{arch}_vaw_frames"]

    rec_idx = _pick_key_steps(rec_steps, rec_fr, 5)
    vaw_idx = _pick_key_steps(vaw_steps, vaw_fr, 5)

    fig = plt.figure(figsize=(10.4, 4.95))
    fig.text(0.025, 0.955,
             f"Same held-out test kit (#{ex['kit_id']}, {arch.replace('_', ' ')}) and identical mid-task power cut",
             fontsize=10.0, weight="bold", color=NAVY)

    rows = [
        ("Recover-Only WM  (rushed burial → blind teardown)",
         f"Return {ex['recover_only']['ret']:+.2f}  |  Teardowns: {int(ex['recover_only']['teardowns'])}",
         rec_steps, rec_fr, rec_idx, 0.545, RUST),
        ("VAWM  (ours — defers burial, keeps work inspectable)",
         f"Return {ex['vawm']['ret']:+.2f}  |  Teardowns: {int(ex['vawm']['teardowns'])}",
         vaw_steps, vaw_fr, vaw_idx, 0.085, TEAL),
    ]

    for title, stat, steps, frs, idxs, y0, col in rows:
        fig.text(0.025, y0 + 0.340, title, fontsize=8.8, weight="bold", color=col)
        fig.text(0.975, y0 + 0.340, stat, fontsize=8.4, weight="bold", color=col, ha="right")
        n_p = len(idxs)
        w = 0.145
        gap = (0.950 - n_p * w) / max(1, n_p - 1)
        for j, k in enumerate(idxs):
            x0 = 0.025 + j * (w + gap)
            ax = fig.add_axes([x0, y0 + 0.055, w, 0.265])
            ax.imshow(frs[k], interpolation="nearest")
            ax.set_axis_off()
            st = steps[k]
            is_cut = st.get("interrupted", False)
            is_td = "reopen_cover" in st["action"]
            ec = RUST if (is_cut or is_td) else col
            lw = 2.4 if (is_cut or is_td) else 1.2
            ax.add_patch(Rectangle((-0.5, -0.5), frs.shape[2], frs.shape[1], lw=lw, ec=ec, fc="none"))
            lbl = f"t={st['step']}: {_short_act(st['action'])}"
            fig.text(x0 + w / 2, y0 + 0.042, lbl, ha="center", va="top",
                     fontsize=7.1, weight="bold" if (is_cut or is_td) else "normal",
                     color=RUST if (is_cut or is_td) else NAVY)
            if j < n_p - 1:
                fig.text(x0 + w + gap / 2, y0 + 0.188, "→", ha="center", va="center", fontsize=12, color=GREY)

    save(fig, "fig1_verifiable_replay")


def fig2_occlusion_and_vision():
    """Figure 2: Rendered tabletop archetypes + exact byte-identical occlusion proof + learned CNN risk."""
    from verifiable_exec.env import (
        generate_kit, AssemblyState, SEATED, JAMMED, MODE_FAST, MODE_WITNESS,
        ARCH_FLAT_OPAQUE, ARCH_STACKED_NOTCHED, ARCH_STACKED_OPAQUE,
    )
    from verifiable_exec.render import render_state_rgb

    cal = json.loads((EV / "vision_wm_calibration.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(10.4, 3.85))

    # Left: 2x2 pixel-equality counterfactual proof (stacked_notched fast closed vs witness closed)
    kit = generate_kit(30004, force_archetype=ARCH_STACKED_NOTCHED)
    panels = [
        (0.030, 0.50, AssemblyState(bay_status=[SEATED, SEATED, SEATED], bay_mode=[MODE_FAST, MODE_FAST, MODE_FAST], cover_closed=[True, False]),
         "Fast install: SEATED"),
        (0.205, 0.50, AssemblyState(bay_status=[JAMMED, SEATED, SEATED], bay_mode=[MODE_FAST, MODE_FAST, MODE_FAST], cover_closed=[True, False]),
         "Fast install: JAMMED"),
        (0.030, 0.08, AssemblyState(bay_status=[SEATED, SEATED, SEATED], bay_mode=[MODE_WITNESS, MODE_FAST, MODE_FAST], cover_closed=[True, False]),
         "Witness install: SEATED"),
        (0.205, 0.08, AssemblyState(bay_status=[JAMMED, SEATED, SEATED], bay_mode=[MODE_WITNESS, MODE_FAST, MODE_FAST], cover_closed=[True, False]),
         "Witness install: JAMMED"),
    ]
    fig.text(0.030, 0.935, "A  Exact physical occlusion (96×96 RGB)", fontsize=9.2, weight="bold", color=NAVY)
    for idx, (x0, y0, st, ttl) in enumerate(panels):
        ax = fig.add_axes([x0, y0, 0.145, 0.355])
        ax.imshow(render_state_rgb(kit, st, 288), interpolation="nearest")
        ax.set_axis_off()
        ec = RUST if idx < 2 else TEAL
        ax.add_patch(Rectangle((-0.5, -0.5), 288, 288, lw=1.6, ec=ec, fc="none"))
        fig.text(x0 + 0.0725, y0 + 0.365, ttl, ha="center", va="bottom", fontsize=7.0, weight="bold", color=ec)

    fig.text(0.190, 0.675, "0 px\ndiff", ha="center", va="center", fontsize=7.8, weight="bold", color=RUST,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF0EC", ec=RUST, lw=0.9))
    fig.text(0.190, 0.255, "Notch\ndiffers", ha="center", va="center", fontsize=7.4, weight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.22", fc="#E8F6F4", ec=TEAL, lw=0.9))

    # Right: What 3-seed BenchVisionNet learned purely from 96x96 RGB on 40 disjoint val kits
    ax2 = fig.add_axes([0.455, 0.175, 0.515, 0.695])
    seeds = list(cal["seeds"].values())
    metrics = [
        ("Cover occlusion\naccuracy",  100.0 * np.mean([s["val_occ_acc"] for s in seeds]),      TEAL),
        ("Inspection notch\naccuracy", 100.0 * np.mean([s["val_notch_acc"] for s in seeds]),    TEAL),
        ("Stacked order\naccuracy",    100.0 * np.mean([s["val_stacked_acc"] for s in seeds]),  TEAL),
        ("Notch jam TPR\n(noisy RGB)", 100.0 * np.mean([s["vis_cal"]["tpr_notch"] for s in seeds]), BLUE),
        ("Learned P(jam)\nBrass (true 34%)", 100.0 * np.mean([s["val_brass_mean_pjam"] for s in seeds]), AMBER),
        ("Learned P(jam)\nSteel (true 4%)",  100.0 * np.mean([s["val_steel_mean_pjam"] for s in seeds]), GREY),
    ]
    ys = np.arange(len(metrics))[::-1]
    vals = [m[1] for m in metrics]
    cols = [m[2] for m in metrics]
    ax2.barh(ys, vals, height=0.58, color=cols, alpha=0.92)
    for y_i, v in zip(ys, vals):
        ax2.text(v + 1.5, y_i, f"{v:.1f}%", va="center", ha="left", fontsize=7.8, weight="bold", color=NAVY)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([m[0] for m in metrics], fontsize=7.5)
    ax2.set(xlim=(0, 114), xlabel="Validation measurement across 3 CNN seeds (%)")
    ax2.set_title("B  Visual world model learned from pixels (40 val kits)",
                  loc="left", fontsize=9.2, weight="bold", pad=8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", alpha=0.22, color=GREY)
    ax2.tick_params(labelsize=7.8)

    save(fig, "fig2_occlusion_and_vision")


def fig3_main_results():
    """Figure 3: Held-out TEST interruption sweep (Panel A) & Archetype / Zero-Log breakdown (Panel B)."""
    d = json.loads((EV / "benchmark_test.json").read_text(encoding="utf-8"))
    cs = d["conditions"]

    fig = plt.figure(figsize=(10.4, 4.35))

    # --- Panel A: Interruption probability sweep p_int in {0, 0.25, 0.5, 0.75, 1.0} ---
    ax = fig.add_axes([0.072, 0.175, 0.435, 0.695])
    p_keys = ["actions_p000_noisy", "actions_p025_noisy", "actions_p050_noisy", "actions_p075_noisy", "actions_p100_noisy"]
    xs = [0.0, 0.25, 0.50, 0.75, 1.00]
    series = [
        ("oracle_vawm",         NAVY,  ":",  "none", 1.5, "Exact Oracle VAWM (ceiling)"),
        ("vawm",                TEAL,  "-",  "D",    2.4, "VAWM (ours, learned RGB)"),
        ("covers_last_wm",      BLUE,  "-.", "s",    1.6, "Covers-Last heuristic"),
        ("recover_only_wm",     AMBER, "--", "o",    1.8, "Recover-Only WM (post-hoc)"),
        ("oracle_recover_only", GREY,  ":",  "none", 1.3, "Exact Oracle Recover-Only"),
        ("nominal_blind_wm",    RUST,  "--", "^",    1.7, "Nominal-Blind WM"),
        ("always_verify_wm",    "#8C6D9E", ":", "v", 1.4, "Always-Verify checklist"),
    ]
    for key, col, ls, mk, lw, lbl in series:
        ys = [cs[k]["policies"][key]["ret"] for k in p_keys]
        ax.plot(xs, ys, ls=ls, marker=None if mk == "none" else mk, lw=lw, ms=4.8, color=col, label=lbl)

    ax.set(xlim=(-0.03, 1.03), xticks=xs, ylim=(-1.1, 9.2), yticks=[0, 2, 4, 6, 8],
           xlabel="Mid-task interruption probability ($p_{\\mathrm{int}}$)",
           ylabel="Mean net episode return")
    ax.set_title("A  Held-out test sweep (60 unseen kits × 5 × 3 seeds)",
                 loc="left", fontsize=9.2, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.0, ncol=2, framealpha=0.96)
    ax.tick_params(labelsize=7.8)

    # --- Panel B: Archetype breakdown at p_int=1.00 (actions) + Zero-Log handoff ---
    ax2 = fig.add_axes([0.585, 0.175, 0.390, 0.695])
    groups = [
        ("Flat\nopaque",      cs["actions_p100_noisy"]["by_archetype"]["flat_opaque"]),
        ("Stacked\nnotched",  cs["actions_p100_noisy"]["by_archetype"]["stacked_notched"]),
        ("Stacked\nopaque",   cs["actions_p100_noisy"]["by_archetype"]["stacked_opaque"]),
        ("Zero-log\nhandoff", cs["zerolog_p100_noisy"]["policies"]),
    ]
    gx = np.arange(len(groups))
    bw = 0.19
    bar_pols = [
        ("nominal_blind_wm", RUST,  "Nominal-Blind"),
        ("recover_only_wm",  AMBER, "Recover-Only"),
        ("covers_last_wm",   BLUE,  "Covers-Last"),
        ("vawm",             TEAL,  "VAWM (ours)"),
    ]
    for j, (pk, col, lbl) in enumerate(bar_pols):
        vals = [g[1][pk]["ret"] for g in groups]
        ax2.bar(gx + (j - 1.5) * bw, vals, width=bw, color=col, alpha=0.92, label=lbl)

    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.4)
    ax2.set(ylim=(0.0, 9.2), ylabel="Mean net episode return")
    ax2.set_title("B  By kit archetype & zero-log handoff ($p_{\\mathrm{int}}=1.0$)",
                  loc="left", fontsize=9.2, weight="bold", pad=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.5, ncol=2)
    ax2.tick_params(labelsize=7.8)

    ci = cs["actions_p100_noisy"]["paired_cis"]["vawm_minus_recover_only_wm"]
    ci_orc = cs["actions_p100_noisy"]["paired_cis"]["vawm_minus_oracle_recover_only"]
    fig.text(0.072, 0.022,
             f"Held-out 60 unseen kits (p_int=1.0, noisy RGB): VAWM vs Recover-Only {ci['mean']:+.2f} [{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}]; "
             f"VAWM vs Exact Oracle Recover-Only {ci_orc['mean']:+.2f} [{ci_orc['ci95'][0]:+.2f}, {ci_orc['ci95'][1]:+.2f}].",
             fontsize=6.8, color=GREY)

    save(fig, "fig3_interruption_sweep")


def fig4_mechanism_and_limits():
    """Figure 4: Emergent mechanism (teardowns, defects, selective deferral) & honest stress failures."""
    d = json.loads((EV / "benchmark_test.json").read_text(encoding="utf-8"))
    cs = d["conditions"]
    p100 = cs["actions_p100_noisy"]["policies"]

    fig = plt.figure(figsize=(10.4, 4.15))

    # --- Panel A: Teardowns & Silent Defects at p_int = 1.00 ---
    ax = fig.add_axes([0.078, 0.185, 0.410, 0.680])
    pols = [
        ("Nominal-\nBlind",   "nominal_blind_wm"),
        ("Recover-\nOnly",    "recover_only_wm"),
        ("Always-\nVerify",   "always_verify_wm"),
        ("Covers-\nLast",     "covers_last_wm"),
        ("VAWM\n(ours)",      "vawm"),
    ]
    xs = np.arange(len(pols))
    w = 0.34
    tds = [100.0 * p100[k]["teardowns"] for _, k in pols]
    dfs = [100.0 * p100[k]["defect"] for _, k in pols]
    ax.bar(xs - w / 2, tds, width=w, color=AMBER, alpha=0.92, label="Teardowns per 100 kits")
    ax.bar(xs + w / 2, dfs, width=w, color=RUST,  alpha=0.88, label="Shipped silent defects (%)")
    for x_i, t_v, d_v in zip(xs, tds, dfs):
        ax.text(x_i - w / 2, t_v + 1.2, f"{t_v:.0f}", ha="center", va="bottom", fontsize=6.9, color=AMBER, weight="bold")
        ax.text(x_i + w / 2, d_v + 1.2, f"{d_v:.1f}%", ha="center", va="bottom", fontsize=6.7, color=RUST, weight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _ in pols], fontsize=7.4)
    ax.set(ylim=(0, max(tds + dfs) + 12), ylabel="Rate per 100 held-out kits")
    ax.set_title("A  How VAWM wins: avoiding both defects & teardowns",
                 loc="left", fontsize=9.0, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.7)
    ax.tick_params(labelsize=7.7)

    # --- Panel B: Honest stress tests (Unseen dim_ood darkening & Literal stale wake-up) ---
    ax2 = fig.add_axes([0.575, 0.185, 0.400, 0.680])
    stress = [
        ("In-dist\nnoisy RGB",    cs["actions_p100_noisy"]["policies"]),
        ("Unseen dim\n(−34 + 1px)", cs["actions_p100_dim_ood"]["policies"]),
        ("Stale wake-up\n(frozen img)", cs["actions_p100_stale"]["policies"]),
    ]
    sx = np.arange(len(stress))
    bw = 0.22
    ax2.axhline(0.0, lw=0.9, color=GREY, alpha=0.7)
    for j, (pk, col, lbl) in enumerate([
        ("recover_only_wm", AMBER, "Recover-Only WM"),
        ("covers_last_wm",  BLUE,  "Covers-Last"),
        ("vawm",            TEAL,  "VAWM (ours)"),
    ]):
        vals = [s[1][pk]["ret"] for s in stress]
        ax2.bar(sx + (j - 1) * bw, vals, width=bw, color=col, alpha=0.92, label=lbl)
        for xi, v in zip(sx, vals):
            y_txt = v + 0.25 if v >= 0 else v - 0.55
            ax2.text(xi + (j - 1) * bw, y_txt, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                     fontsize=6.6, color=NAVY, weight="bold")

    ax2.set_xticks(sx)
    ax2.set_xticklabels([s[0] for s in stress], fontsize=7.4)
    ax2.set(ylim=(-2.8, 8.6), ylabel="Mean net episode return")
    ax2.set_title("B  Honest boundaries: unseen lighting & stale wake-up",
                  loc="left", fontsize=9.0, weight="bold", pad=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.7)
    ax2.tick_params(labelsize=7.7)

    fig.text(0.078, 0.022,
             f"Early Cover-0 closure on flat kits: Nominal/Recover-Only {p100['recover_only_wm']['flat_cover0_early']*100:.0f}%, "
             f"Covers-Last 0%, VAWM {p100['vawm']['flat_cover0_early']*100:.0f}% (closes steel bays early, defers brass bays).",
             fontsize=6.9, color=GREY)

    save(fig, "fig4_mechanism_and_limits")


def fig5_selfcal_and_neural():
    """Figure 5: Upgrade 1 (Test-Time Photometric Self-Calibration) & Upgrade 2 (End-to-End Neural-VAWM)."""
    d = json.loads((EV / "upgrades_test.json").read_text(encoding="utf-8"))
    cs = d["conditions"]

    fig = plt.figure(figsize=(10.4, 4.30))

    # --- Panel A: Test-Time Photometric Self-Calibration across 4 camera regimes (p_int = 1.0) ---
    ax = fig.add_axes([0.072, 0.200, 0.420, 0.665])
    a_conds = [
        ("In-dist\nnoisy RGB",     "actions_p100_noisy"),
        ("Unseen dim\n(−34 + 1px)", "actions_p100_dim_ood"),
        ("Bright+blur\n(+40 + 3×3)", "actions_p100_bright"),
        ("Local stain\n(neg. ctrl)", "actions_p100_stain_neg"),
    ]
    xs = np.arange(len(a_conds))
    bw = 0.24
    ax.axhline(0.0, lw=0.9, color=GREY, alpha=0.7)
    for j, (pk, col, lbl) in enumerate([
        ("vawm_uncal",          RUST, "VAWM (Uncalibrated)"),
        ("covers_last_selfcal", BLUE, "Covers-Last (SelfCal)"),
        ("vawm_selfcal",        TEAL, "VAWM-SelfCal (ours)"),
    ]):
        vals = [cs[k]["policies"][pk]["ret"] for _, k in a_conds]
        ax.bar(xs + (j - 1) * bw, vals, width=bw, color=col, alpha=0.92, label=lbl)
        for xi, v in zip(xs, vals):
            off = 0.22 if v >= 0 else -0.25
            va = "bottom" if v >= 0 else "top"
            ax.text(xi + (j - 1) * bw, v + off, f"{v:+.1f}", ha="center", va=va,
                    fontsize=6.1, color=NAVY, weight="bold" if pk == "vawm_selfcal" else "normal")

    # Crisp rescue callout badges for unseen dim & bright+blur
    ax.text(1.0 + bw, 7.15, "+1.90", ha="center", va="center", fontsize=6.8, weight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.20", fc="#E8F6F4", ec=TEAL, lw=0.85))
    ax.text(2.0 + bw, 5.75, "+7.28", ha="center", va="center", fontsize=6.8, weight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.20", fc="#E8F6F4", ec=TEAL, lw=0.85))

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _ in a_conds], fontsize=7.0)
    ax.set(ylim=(-4.4, 8.6), ylabel="Mean net episode return")
    ax.set_title("A  Zero-label test-time self-calibration ($p_{\\mathrm{int}}=1.0$)",
                 loc="left", fontsize=8.9, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.3, framealpha=0.96)
    ax.tick_params(labelsize=7.6)

    # --- Panel B: End-to-End Continuous Neural-VAWM (0 symbolic planner) vs Symbolic DAG ---
    ax2 = fig.add_axes([0.562, 0.200, 0.415, 0.665])
    b_conds = [
        ("No crash\n($p=0$)",   "actions_p000_noisy"),
        ("50% crash\n(log)",    "actions_p050_noisy"),
        ("100% crash\n(log)",   "actions_p100_noisy"),
        ("Zero-log\n($p=1$)",   "zerolog_p100_noisy"),
        ("Unseen dim\n($p=1$)", "actions_p100_dim_ood"),
    ]
    bx = np.arange(len(b_conds))
    bw2 = 0.19
    for j, (pk, col, lbl) in enumerate([
        ("recover_only_selfcal", AMBER,  "Recover-Only (DAG)"),
        ("neural_nominal",       RUST,   "Neural-Nominal"),
        ("neural_vawm",          INDIGO, "Neural-VAWM (0 symbolic)"),
        ("vawm_selfcal",         TEAL,   "VAWM-SelfCal (DAG)"),
    ]):
        vals = [cs[k]["policies"][pk]["ret"] for _, k in b_conds]
        ax2.bar(bx + (j - 1.5) * bw2, vals, width=bw2, color=col, alpha=0.92, label=lbl)
        if pk == "neural_vawm":
            for xi, v in zip(bx, vals):
                ax2.text(xi + (j - 1.5) * bw2, v + 0.18, f"{v:+.1f}", ha="center", va="bottom",
                         fontsize=6.2, color=INDIGO, weight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for lbl, _ in b_conds], fontsize=6.9)
    ax2.set(ylim=(0.0, 9.8), ylabel="Mean net episode return")
    ax2.set_title("B  End-to-end continuous Neural-VAWM vs. symbolic DAG",
                  loc="left", fontsize=8.9, weight="bold", pad=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.0, ncol=2, framealpha=0.96)
    ax2.tick_params(labelsize=7.6)

    c_p100 = cs["actions_p100_noisy"]["paired_cis"]["neural_vawm_minus_neural_nom"]
    c_z100 = cs["zerolog_p100_noisy"]["paired_cis"]["neural_vawm_minus_neural_nom"]
    c_dim = cs["actions_p100_dim_ood"]["paired_cis"]["neural_vawm_minus_neural_nom"]
    fig.text(0.072, 0.028,
             f"Held-out 60 unseen kits (3 seeds × 5 trials): Neural-VAWM vs. Neural-Nominal gains: "
             f"p=1.0 log {c_p100['mean']:+.2f} [{c_p100['ci95'][0]:+.2f}, {c_p100['ci95'][1]:+.2f}]; "
             f"zero-log {c_z100['mean']:+.2f} [{c_z100['ci95'][0]:+.2f}, {c_z100['ci95'][1]:+.2f}]; "
             f"unseen dim {c_dim['mean']:+.2f} [{c_dim['ci95'][0]:+.2f}, {c_dim['ci95'][1]:+.2f}].",
             fontsize=6.6, color=GREY)

    save(fig, "fig5_selfcal_and_neural")


def fig_act1_maze_cd():
    """Act I Figure: Locked Maze Cohorts C & D ranking reversal + matched-start hidden preservation."""
    c_doc = json.loads(Path("docs/evidence/confirmatory-r3-cd/cohortC_summary.json").read_text(encoding="utf-8"))
    d_doc = json.loads(Path("docs/evidence/confirmatory-r3-cd/cohortD_summary.json").read_text(encoding="utf-8"))
    ta = json.loads(Path("paper/data/transition_audit_cd.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.4, 4.15))

    # --- Panel A: Ranking reversal across Front, Side, Both (Cohorts C & D) ---
    ax = fig.add_axes([0.072, 0.195, 0.445, 0.675])
    cats = ["Front\n(visible)", "Side\n(hidden)", "Both\ncorrect"]
    keys = ["vis_pct", "hid_pct", "joint_pct"]
    xs = np.arange(len(cats))
    bw = 0.19

    sel_c = [c_doc["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__partial"][k] for k in keys]
    enc_c = [c_doc["models"]["r3-enc-conf"]["selective_dev30"]["vis_wrong_hid_right__partial"][k] for k in keys]
    sel_d = [d_doc["models"]["r3-selective"]["selective_dev30"]["vis_wrong_hid_right__partial"][k] for k in keys]
    enc_d = [d_doc["models"]["r3-enc-conf"]["selective_dev30"]["vis_wrong_hid_right__partial"][k] for k in keys]

    ax.axhline(50.0, ls=":", lw=1.0, color=GREY, alpha=0.8)
    ax.text(0.50, 51.6, "50% floor", fontsize=6.4, color=GREY, ha="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    bars = [
        (-1.5 * bw, enc_c, RUST,  0.90, "Whole-frame (Cohort C)"),
        (-0.5 * bw, enc_d, AMBER, 0.85, "Whole-frame (Cohort D)"),
        (+0.5 * bw, sel_c, TEAL,  0.95, "Selective (Cohort C)"),
        (+1.5 * bw, sel_d, BLUE,  0.88, "Selective (Cohort D)"),
    ]
    for off, vals, col, alp, lbl in bars:
        ax.bar(xs + off, vals, width=bw, color=col, alpha=alp, label=lbl)
        for xi, v in zip(xs, vals):
            ax.text(xi + off, v + 1.4, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=6.1, color=NAVY, weight="bold" if col == TEAL else "normal")

    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set(ylim=(0, 112), ylabel="Accuracy on held-out layouts (%)")
    ax.set_title("A  Locked Cohorts C & D: scoring both passages flips winner",
                 loc="left", fontsize=8.8, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=5.9, ncol=2, framealpha=0.96)
    ax.tick_params(labelsize=7.6)

    # --- Panel B: Matched-start hidden answers lost (C & D) + Recurrence reduction (A & B) ---
    ax2 = fig.add_axes([0.585, 0.195, 0.390, 0.675])
    # Exact verified numbers: C & D matched-start loss from transition_audit_cd.json; A & B recurrence from confirmatory-final
    g_labels = ["Cohort C\nhidden lost\n(n=323)", "Cohort D\nhidden lost\n(n=341)",
                "Cohort A\nrecurrence\n(n=2000)", "Cohort B\nrecurrence\n(n=2000)"]
    baseline_v = [
        ta["C"]["post_hoc_common_start_sel_vs_enc"]["enc_lost_pct"],
        ta["D"]["post_hoc_common_start_sel_vs_enc"]["enc_lost_pct"],
        16.40,  # transformer-tagged-redark Cohort A unconditional recurrence
        20.05,  # transformer-tagged-redark Cohort B unconditional recurrence
    ]
    gated_v = [
        ta["C"]["post_hoc_common_start_sel_vs_enc"]["sel_lost_pct"],
        ta["D"]["post_hoc_common_start_sel_vs_enc"]["sel_lost_pct"],
        4.15,   # transformer-l0gate Cohort A unconditional recurrence
        3.45,   # transformer-l0gate Cohort B unconditional recurrence
    ]
    gx = np.arange(len(g_labels))
    w2 = 0.34
    ax2.bar(gx - w2 / 2, baseline_v, width=w2, color=RUST, alpha=0.90, label="Whole-frame / un-gated baseline")
    ax2.bar(gx + w2 / 2, gated_v,    width=w2, color=TEAL, alpha=0.94, label="Selective / L0-gated (ours)")
    for xi, bv, gv in zip(gx, baseline_v, gated_v):
        ax2.text(xi - w2 / 2, bv + 1.2, f"{bv:.1f}%", ha="center", va="bottom", fontsize=6.4, color=RUST, weight="bold")
        ax2.text(xi + w2 / 2, gv + 1.2, f"{gv:.1f}%", ha="center", va="bottom", fontsize=6.4, color=TEAL, weight="bold")
    ax2.axvline(1.5, ls="--", lw=0.9, color=GREY, alpha=0.6)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_labels, fontsize=6.8)
    ax2.set(ylim=(0, 62), ylabel="Error / loss rate (%)")
    ax2.set_title("B  Hidden-answer loss (C/D) & recurrence (A/B)",
                  loc="left", fontsize=8.8, weight="bold", pad=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=6.1, framealpha=0.96)
    ax2.tick_params(labelsize=7.6)

    fig.text(0.072, 0.024,
             "Locked Cohorts C & D (128 layouts × 5 seeds, 16/16 passed): Selective vs. Whole-frame joint gain +26.25 pp [+17.19, +34.69] (C) and +23.28 pp [+14.69, +31.56] (D).\n"
             "Locked Cohorts A & B (400 worlds × 5 seeds): recurrence confirmed (4/4); overall A/B verdict inconclusive on navigation.",
             fontsize=6.2, color=GREY)

    save(fig, "fig_act1_maze_cd")


def fig_act2_active_epwm():
    """Act II Figure: Delayed-Question trade-off (Panel A) + Structured Neural EPWM & Camera Calibration (Panel B)."""
    lr = json.loads(Path("docs/evidence/delayed-question-ladder/ladder_results.json").read_text(encoding="utf-8"))
    p1 = json.loads(Path("docs/evidence/epwm-self-cal/path1_online_cal.json").read_text(encoding="utf-8"))
    p2 = json.loads(Path("docs/evidence/epwm-self-cal/path2_neural_epwm.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.4, 4.15))

    # --- Panel A: Rung 3 General-Evidence vs. Single-Task Repair Trade-Off ---
    ax = fig.add_axes([0.072, 0.195, 0.425, 0.675])
    s4 = lr["rung3_noisy_rgb_opaque_map"]["shifts"]["noise_stale"]["regimes"]["sandbox_cal_c8"]["2"]["soft4"]
    r3_pols = [
        ("History-\nblind",   "history_blind"),
        ("Indep.\nreplay",    "indep_replay"),
        ("Best\nfixed",       "best_fixed_cal"),
        ("Hand\nrule",        "hand_rule"),
        ("Adaptive\n(ours)",  "adaptive"),
    ]
    xs = np.arange(len(r3_pols))
    skills = [100.0 * s4[k]["delayed_norm"] for _, k in r3_pols]
    nets = [s4[k]["q2_net"] for _, k in r3_pols]
    cols = [GREY, AMBER, BLUE, "#6D8DA6", TEAL]
    ax.bar(xs, skills, width=0.52, color=cols, alpha=0.92)
    for xi, sv, nv in zip(xs, skills, nets):
        ax.text(xi, sv + 1.8, f"{sv:.1f}%", ha="center", va="bottom", fontsize=6.8, weight="bold", color=NAVY)
        ax.text(xi, 4.5, f"Q2 net\n{nv:.3f}", ha="center", va="bottom", fontsize=5.9,
                color="white", weight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _ in r3_pols], fontsize=7.2)
    ax.set(ylim=(0, 96), ylabel="Normalized delayed-question score (%)")
    ax.set_title("A  Noisy RGB + unfamiliar buttons (B=2): broad vs. repair",
                 loc="left", fontsize=8.6, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, color=GREY)
    ax.tick_params(labelsize=7.6)

    # --- Panel B: Structured Neural EPWM vs Flat Baselines + Online Camera Self-Cal ---
    ax2 = fig.add_axes([0.575, 0.195, 0.400, 0.675])
    m2 = p2["eval_cases"]["noise_stale"]["methods"]
    occ_reg = p1["part1a_online_wait_self_cal"]["shifts"]["combined_ood"]["by_regime"]
    act_reg = p1["part1a_online_wait_self_cal"]["shifts"]["action_only_artifact_ood"]["by_regime"]

    items = [
        ("Flat\nTransf.",    100.0 * m2["flat_transformer_adp"]["delayed_norm"], RUST),
        ("Flat\nGRU",        100.0 * m2["passive_gru_adp"]["delayed_norm"],      AMBER),
        ("Neural\nEPWM",     100.0 * m2["epwm_full_adp"]["delayed_norm"],        INDIGO),
        ("Informed\nBayes",  100.0 * m2["bayes144_pu_deconv"]["delayed_norm"],   GREY),
        ("Occ.\nfrozen",     100.0 * occ_reg["frozen_W0"]["adaptive"]["delayed_norm"], BLUE),
        ("Occ.+\nself-cal",  100.0 * occ_reg["pu_deconv_32"]["adaptive"]["delayed_norm"], TEAL),
        ("Act-only\nfail",   100.0 * act_reg["pu_deconv_32"]["adaptive"]["delayed_norm"], RUST),
    ]
    bx = np.arange(len(items))
    ax2.axhline(0.0, lw=0.9, color=GREY, alpha=0.7)
    ax2.axvline(3.5, ls="--", lw=0.9, color=GREY, alpha=0.6)
    for xi, (lbl, val, col) in enumerate(items):
        ax2.bar(xi, val, width=0.58, color=col, alpha=0.92)
        off = 1.8 if val >= 0 else -2.2
        ax2.text(xi, val + off, f"{val:.1f}%", ha="center", va="bottom" if val >= 0 else "top",
                 fontsize=6.1, color=NAVY, weight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([it[0] for it in items], fontsize=6.4)
    ax2.set(ylim=(-16, 82), ylabel="Normalized delayed-question score (%)")
    ax2.set_title("B  Structured neural EPWM & online self-cal boundaries",
                  loc="left", fontsize=8.6, weight="bold", pad=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, color=GREY)
    ax2.tick_params(labelsize=7.6)

    fig.text(0.072, 0.024,
             "Left: Adaptive beats best fixed by +14.5 pp [+5.0, +23.5] on combined questions (78.6% vs. 64.1%) while fixed slightly edges net repair reward (0.305 vs. 0.274).\n"
             "Right: Structured neural EPWM beats flat baselines (64.3% vs. 35–37%); online calibration lifts occlusion (39.1%→52.0%) but fails on action-only artifacts (−6.8%).",
             fontsize=6.2, color=GREY)

    save(fig, "fig_act2_active_epwm")


def main():
    fig1_hero_replay()
    print("Generated fig1_verifiable_replay.{pdf,png}")
    fig_act1_maze_cd()
    print("Generated fig_act1_maze_cd.{pdf,png}")
    fig_act2_active_epwm()
    print("Generated fig_act2_active_epwm.{pdf,png}")
    fig2_occlusion_and_vision()
    print("Generated fig2_occlusion_and_vision.{pdf,png}")
    fig3_main_results()
    print("Generated fig3_interruption_sweep.{pdf,png}")
    fig4_mechanism_and_limits()
    print("Generated fig4_mechanism_and_limits.{pdf,png}")
    fig5_selfcal_and_neural()
    print("Generated fig5_selfcal_and_neural.{pdf,png}")


if __name__ == "__main__":
    main()
