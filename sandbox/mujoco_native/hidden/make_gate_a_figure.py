"""Generate the Gate A visual summary figure (example twin-world clip + speed + dev panel results).

Saves `docs/evidence/afterimage-hidden-mechanisms/gate_a_overview.png` and
`docs/evidence/afterimage-hidden-mechanisms/gate_a_example_clip.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import path
from hidden.effects import EffectSet, EffectTerm

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"


def _sim_tether_example():
    """Run a clean twin-world example on inverted_pendulum: identical clip 1, diverging stronger push."""
    m = mj.MjModel.from_xml_path(str(path("inverted_pendulum")))
    # Hidden elastic tether on the cart slider (joint 0) that only engages past x > 0.20 m
    fx = EffectSet(
        terms=(
            EffectTerm(
                "joint", "pos", "pull",
                idx=0, side=1.0, threshold=0.20, strength=28.0, width=0.12,
            ).resolved(m),
        )
    )
    dt = float(m.opt.timestep)

    def rollout(u_val: float, steps: int, with_fx: bool):
        d = mj.MjData(m)
        mj.mj_resetData(m, d)
        xs = np.empty(steps + 1, dtype=np.float64)
        xs[0] = float(d.qpos[0])
        if with_fx:
            fx.reset_state()
            mj.set_mjcb_passive(fx)
        try:
            for s in range(steps):
                d.ctrl[0] = u_val
                mj.mj_step(m, d)
                xs[s + 1] = float(d.qpos[0])
        finally:
            if with_fx:
                mj.set_mjcb_passive(None)
        return np.arange(steps + 1) * dt, xs, d.qpos.copy()

    # Clip 1: gentle push u = +0.10 for 30 steps (stays strictly below 0.20 m threshold -> bit-exact 0.0 m!)
    t1, x1_free, q1_free = rollout(0.10, 30, with_fx=False)
    _, x1_teth, q1_teth = rollout(0.10, 30, with_fx=True)
    clip1_max_diff = float(np.max(np.abs(x1_free - x1_teth)))
    assert clip1_max_diff == 0.0, f"Expected exact 0.0 clip1 diff, got {clip1_max_diff}"

    # Goal push: stronger push u = +0.55 for 45 steps (crosses 0.20 m -> large divergence!)
    t2, x2_free, q2_free = rollout(0.55, 45, with_fx=False)
    _, x2_teth, q2_teth = rollout(0.55, 45, with_fx=True)
    goal_end_diff = float(abs(x2_free[-1] - x2_teth[-1]))

    # Render side-by-side MuJoCo frames at the end of the stronger push (if OpenGL renderer available)
    img_free = None
    img_teth = None
    try:
        ren = mj.Renderer(m, height=240, width=320)
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = [0.45, 0.0, 0.25]
        cam.distance = 2.1
        cam.elevation = -12.0
        cam.azimuth = 90.0

        df = mj.MjData(m); df.qpos[:] = q2_free; mj.mj_forward(m, df)
        ren.update_scene(df, camera=cam)
        img_free = ren.render().copy()

        dt_d = mj.MjData(m); dt_d.qpos[:] = q2_teth; mj.mj_forward(m, dt_d)
        ren.update_scene(dt_d, camera=cam)
        img_teth = ren.render().copy()
        ren.close()
    except Exception:
        pass

    return {
        "t1": t1, "x1_free": x1_free, "x1_teth": x1_teth, "clip1_max_diff": clip1_max_diff,
        "t2": t2, "x2_free": x2_free, "x2_teth": x2_teth, "goal_end_diff": goal_end_diff,
        "img_free": img_free, "img_teth": img_teth,
    }


def make_figure():
    sim_data = json.loads((OUT_DIR / "sim_speed_and_parity.json").read_text(encoding="utf-8"))
    fit_data = json.loads((OUT_DIR / "fast_fit_archived.json").read_text(encoding="utf-8"))
    dev_data = json.loads((OUT_DIR / "dev_panel_gate_a.json").read_text(encoding="utf-8"))
    ex = _sim_tether_example()

    (OUT_DIR / "gate_a_example_clip.json").write_text(
        json.dumps(
            {
                "machine": "inverted_pendulum",
                "tether_threshold_m": 0.20,
                "clip1_u": 0.10,
                "clip1_steps": 30,
                "clip1_max_diff_m": ex["clip1_max_diff"],
                "clip1_end_free_m": round(float(ex["x1_free"][-1]), 5),
                "goal_u": 0.55,
                "goal_steps": 45,
                "goal_end_free_m": round(float(ex["x2_free"][-1]), 4),
                "goal_end_tether_m": round(float(ex["x2_teth"][-1]), 4),
                "goal_end_diff_m": round(ex["goal_end_diff"], 4),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(14.2, 8.6), dpi=170, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.05, 1.10], hspace=0.40, wspace=0.34)

    # Panel A: Identical first recording vs diverging stronger push
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(0.20, color="#B24A2E", ls="--", lw=1.2, label="Hidden tether (>0.20 m)")
    ax1.plot(ex["t1"], ex["x1_free"], color="#1F5A7A", lw=2.4, label="Clip 1: identical (0.000 m)")
    ax1.plot(ex["t1"], ex["x1_teth"], color="#E69F45", lw=1.6, ls=":")
    ax1.plot(ex["t2"], ex["x2_free"], color="#1F5A7A", lw=2.2, ls="-", alpha=0.9)
    ax1.plot(ex["t2"], ex["x2_teth"], color="#C43E2F", lw=2.2, ls="-")
    ax1.annotate(
        f"No tether: {ex['x2_free'][-1]:.2f} m",
        xy=(ex["t2"][-1], ex["x2_free"][-1]),
        xytext=(0.56, ex["x2_free"][-1] + 0.14),
        fontsize=8.2, color="#1F5A7A", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1F5A7A", lw=1.0),
    )
    ax1.annotate(
        f"Tethered: {ex['x2_teth'][-1]:.2f} m\n(gap: {100*ex['goal_end_diff']:.1f} cm)",
        xy=(ex["t2"][-1], ex["x2_teth"][-1]),
        xytext=(0.54, ex["x2_teth"][-1] - 0.28),
        fontsize=8.2, color="#C43E2F", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#C43E2F", lw=1.0),
    )
    ax1.set_title("A. Identical Clip 1, Diverging Push", fontweight="bold", loc="left", pad=8, fontsize=10.5)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Cart position (m)")
    ax1.set_xlim(-0.02, 0.96)
    ax1.set_ylim(-0.05, 1.38)
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.0)

    # Panel B: Side-by-side MuJoCo render at end of stronger push
    ax_img = fig.add_subplot(gs[0, 1])
    if ex["img_free"] is not None and ex["img_teth"] is not None:
        h, w, _ = ex["img_free"].shape
        div = np.full((8, w, 3), 255, dtype=np.uint8)
        combo = np.vstack([ex["img_free"], div, ex["img_teth"]])
        ax_img.imshow(combo)
        ax_img.text(8, 22, f"No tether: x = {ex['x2_free'][-1]:.2f} m", color="white", fontsize=8.2,
                    fontweight="bold", bbox=dict(facecolor="#1F5A7A", alpha=0.90, pad=2.5, edgecolor="none"))
        ax_img.text(8, h + 30, f"Hidden tether: x = {ex['x2_teth'][-1]:.2f} m", color="white", fontsize=8.2,
                    fontweight="bold", bbox=dict(facecolor="#C43E2F", alpha=0.90, pad=2.5, edgecolor="none"))
        ax_img.axis("off")
        ax_img.set_title("B. Rendered End States", fontweight="bold", loc="left", pad=8, fontsize=10.5)
    else:
        ax_img.text(0.5, 0.5, "Offscreen MuJoCo render unavailable", ha="center", va="center")
        ax_img.axis("off")

    # Panel C: Dev panel threshold-crossing goal gain (Gate A >= +15 pp)
    ax_dev = fig.add_subplot(gs[0, 2])
    cats = ["All 48\nworlds", "32 Mech.\nworlds", "18 Std.\nmech.", "14 Proc.\nmech.", "16 Clean\nworlds"]
    keys = ["all_worlds", "with_mechanism", "standard_with_mechanism", "procedural_with_mechanism", "clean_only"]
    base_v = [dev_data[k]["ignore_base_pct"] for k in keys]
    sh_v = [dev_data[k]["ignore_shifted_pct"] for k in keys]
    inf_v = [dev_data[k]["informed_pct"] for k in keys]
    x = np.arange(len(cats))
    w_bar = 0.25
    ax_dev.bar(x - w_bar, base_v, w_bar, color="#B0B8C1", label="Base model")
    ax_dev.bar(x, sh_v, w_bar, color="#4E84A6", label="Exact mass/grav/fric")
    ax_dev.bar(x + w_bar, inf_v, w_bar, color="#1D7A5F", label="Informed (+ mechanism)")
    for xi, (s, inf) in enumerate(zip(sh_v, inf_v)):
        diff = inf - s
        if abs(diff) >= 0.5:
            ax_dev.text(xi + w_bar, inf + 2.0, f"+{diff:.0f}pp", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color="#1D7A5F")
    ax_dev.set_xticks(x)
    ax_dev.set_xticklabels(cats, fontsize=8)
    ax_dev.set_ylim(0, 114)
    ax_dev.set_ylabel("Goal solve rate (%)")
    ax_dev.set_title("C. Dev Panel (+25.0 pp Gain)", fontweight="bold", loc="left", pad=8, fontsize=10.5)
    ax_dev.grid(axis="y", alpha=0.22)
    ax_dev.legend(loc="upper left", frameon=False, fontsize=7.6, ncol=1)

    # Panel D: 4-Backend Simulator Speed Table/Chart (log scale steps/s)
    ax_sp = fig.add_subplot(gs[1, :2])
    m_names = ["inverted_pendulum", "half_cheetah", "hopper", "humanoid", "proc_serial_arm"]
    m_labels = ["Inv. Pendulum", "Half Cheetah", "Hopper", "Humanoid", "Proc. Arm"]
    cpu_b = sim_data["speed"]["cpu_backends"]
    warp_b = sim_data["speed"]["mujoco_warp_gpu"]["machines"]

    py_v = [cpu_b[m]["py_cb_steps_per_s"] for m in m_names]
    c12_v = [cpu_b[m]["c_passive_rollout"]["12"]["steps_per_s"] for m in m_names]
    w64_v = [warp_b[m]["64"]["steps_per_s_with_transfers"] if warp_b[m]["64"]["ok"] else 0.0 for m in m_names]
    w1024_v = [warp_b[m]["1024"]["steps_per_s_with_transfers"] if warp_b[m]["1024"]["ok"] else 0.0 for m in m_names]

    xm = np.arange(len(m_names))
    bw = 0.20
    ax_sp.bar(xm - 1.5 * bw, py_v, bw, color="#9AA3AD", label="Python mj_step + callback")
    ax_sp.bar(xm - 0.5 * bw, [max(v, 1.0) for v in w64_v], bw, color="#E69F45", label="mujoco_warp RTX 3050 (B=64)")
    ax_sp.bar(xm + 0.5 * bw, [max(v, 1.0) for v in w1024_v], bw, color="#C86A28", label="mujoco_warp RTX 3050 (B=1024)")
    ax_sp.bar(xm + 1.5 * bw, c12_v, bw, color="#1F5A7A", label="C passive_cb.dll + rollout (12T)")
    for i, m in enumerate(m_names):
        if not warp_b[m]["64"]["ok"]:
            ax_sp.text(xm[i], 1400, "Warp:\nPGS\nunsup.", ha="center", va="bottom", fontsize=7.2, color="#9E2A2B", fontweight="bold")
        ax_sp.text(xm[i] + 1.5 * bw, c12_v[i] * 1.14, f"{c12_v[i]/1000:.0f}k", ha="center", va="bottom",
                   fontsize=7.8, fontweight="bold", color="#1F5A7A")
    ax_sp.set_yscale("log")
    ax_sp.set_ylim(800, 1.8e6)
    ax_sp.set_xticks(xm)
    ax_sp.set_xticklabels(m_labels, fontsize=8.8)
    ax_sp.set_ylabel("Throughput (steps / s, log scale)")
    par = sim_data["parity_1000_clips"]
    ax_sp.set_title(
        f"D. Simulator Throughput (1,000/1,000 parity clips, max err = {par['max_abs_err_m']:.2e} m)",
        fontweight="bold", loc="left", pad=8, fontsize=10.5,
    )
    ax_sp.grid(axis="y", alpha=0.22)
    ax_sp.legend(loc="upper right", frameon=False, fontsize=7.8, ncol=2)

    # Panel E: Archived 180-attempt fast_fit timing comparison (worst-case < 3.0 s)
    ax_ft = fig.add_subplot(gs[1, 2])
    heavy = ["ant", "hopper", "walker2d_v5", "humanoid"]
    h_lbl = ["Ant", "Hopper", "Walker2d", "Humanoid"]
    old_max = [max(r["archived_fit_s"] for r in fit_data["rows"] if r["world"] == w) for w in heavy]
    new_max = [max(r["fit_s"] for r in fit_data["rows"] if r["world"] == w) for w in heavy]
    xh = np.arange(len(heavy))
    ax_ft.axhline(3.0, color="#C43E2F", ls="--", lw=1.2, label="3.0 s Gate A ceiling")
    ax_ft.bar(xh - 0.18, old_max, 0.34, color="#B0B8C1", label="second_demo.fit (136/180)")
    ax_ft.bar(xh + 0.18, new_max, 0.34, color="#1D7A5F", label=f"fast_fit ({fit_data['fast_fit_solved']}/180)")
    for i, (om, nm) in enumerate(zip(old_max, new_max)):
        ax_ft.text(xh[i] + 0.18, nm + 0.28, f"{nm:.2f}s", ha="center", va="bottom",
                   fontsize=8, fontweight="bold", color="#1D7A5F")
    ax_ft.set_xticks(xh)
    ax_ft.set_xticklabels(h_lbl, fontsize=8.5)
    ax_ft.set_ylim(0, 14.5)
    ax_ft.set_ylabel("Worst-case fit time (s)")
    ax_ft.set_title("E. Batched Fit Speed (Archived Panel)", fontweight="bold", loc="left", pad=8, fontsize=10.5)
    ax_ft.grid(axis="y", alpha=0.22)
    ax_ft.legend(loc="upper left", frameon=False, fontsize=7.6)

    fig.suptitle(
        "Afterimage Hidden Mechanisms: Gate A Verification Summary (Tasks 0 & 1)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    out_png = OUT_DIR / "gate_a_overview.png"
    fig.savefig(out_png, bbox_inches="tight", dpi=170)
    plt.close(fig)
    print("Saved figure:", out_png)


if __name__ == "__main__":
    make_figure()
