"""Pass 7 Deliverables:
  1. Exports reproducible 960-row per-query audit CSV (`outputs_v2/pass7_per_query_audit.csv`).
  2. Generates publication-quality 3-panel Pass 7 synthesis figure
     (`outputs_v2/fig4_pass7_causal_and_transfer.png`).
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def export_per_query_csv():
    rows = json.load(open(os.path.join(OUT, "pass7b_per_query_960.json"), "r", encoding="utf-8"))
    csv_path = os.path.join(OUT, "pass7_per_query_audit.csv")
    cols = [
        "split", "seed", "qid", "kind", "fit_ok", "query_ok",
        "ask_binary", "ask_two_part", "max_spread_mm", "cal_max_spread_mm",
        "f1_pass", "f2_50_leg_pass", "f2_50_rep_pass",
        "f2_causal_rep_pass", "f2_batch_rep_pass",
        "frac_causal", "frac_batch", "rep50_gate_ok", "rep50_gate_reason",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"Wrote {csv_path} ({len(rows)} rows)", flush=True)


def make_fig4():
    p7d = json.load(open(os.path.join(OUT, "pass7d_hard_family_oracle_ablation.json")))
    p7f = json.load(open(os.path.join(OUT, "pass7f_boed_transfer_60c.json")))
    p7c_n = json.load(open(os.path.join(OUT, "pass7c_noisy_edit_disentangled.json")))
    p7c_h_path = os.path.join(OUT, "pass7c_disjoint_paired_h264.json")
    p7c_h = json.load(open(p7c_h_path)) if os.path.exists(p7c_h_path) else None

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#fbfaf7")

    # Panel A: Hard-Family Diagnostic Oracle Upper Bounds + dt Sensitivity Ceiling
    ax = axes[0]
    ax.set_facecolor("#ffffff")
    fams = ["zigzag_4plank", "steep_rebound", "extreme_contrast"]
    flbls = ["4-Plank\nZig-Zag\n(dt2x=13.7mm)", "Steep\nRebound\n(dt2x=103mm!)", "Extreme\nContrast\n(dt2x=54mm!)"]
    x = np.arange(len(fams))
    w = 0.17
    keys = [
        ("ctrl_js", "JS = Torch-Off", "#64748b"),
        ("oracle_ortho_cam", "Oracle: Ortho Cam", "#94a3b8"),
        ("oracle_vn_only", "Oracle: vn_out", "#38bdf8"),
        ("oracle_vt_only", "Oracle: vt_out", "#0ea5e9"),
        ("oracle_vn_vt", "Oracle: vn+vt", "#16a34a"),
    ]
    for i, (k, lbl, col) in enumerate(keys):
        vals = [p7d["families"][f]["controls_and_oracles"][k]["all30"] * 100.0 for f in fams]
        bars = ax.bar(x + (i - 2) * w, vals, w, label=lbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        if k in ("ctrl_js", "oracle_vn_vt"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(flbls, fontsize=8.5)
    ax.set_ylim(0, 102); ax.set_ylabel("All-Steps <= 30 mm (%)", fontsize=9.5)
    ax.set_title("A. Hard-Family Causal Oracles & MuJoCo dt Chaos", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    # Panel B: 60 Brand-New Disjoint Courses (360 Unseen Test Interventions, Repaired Fail-Closed Gate v3)
    ax = axes[1]
    ax.set_facecolor("#ffffff")
    rg = p7f["repaired_gate_v3"]
    lg = p7f["legacy_gate"]
    methods = [
        ("One Clip\nOnly", "sel_two_part_45mm:one_film"),
        ("Always-2\n(50%)", "always_two:halfway_50"),
        ("Two-Part 45mm\n+ Halfway 50%", "sel_two_part_45mm:halfway_50"),
        ("Two-Part 45mm\n+ Generic TM", "sel_two_part_45mm:generic_tellsMost"),
        ("Two-Part 45mm\n+ BOED", "sel_two_part_45mm:BOED_epistemic"),
    ]
    y = np.arange(len(methods))
    v_rep = [rg[k]["all30"] * 100.0 for _, k in methods]
    v_leg = [lg[k]["all30"] * 100.0 for _, k in methods]
    h = 0.34
    b1 = ax.barh(y + h / 2, v_rep, h, label="Repaired Fail-Closed Gate v3", color="#2563eb", edgecolor="#1e293b", linewidth=0.5)
    b2 = ax.barh(y - h / 2, v_leg, h, label="Legacy Pooled-Residual", color="#93c5fd", edgecolor="#1e293b", linewidth=0.5)
    for b, v in zip(b1, v_rep):
        ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold", color="#1e3a8a")
    for b, v in zip(b2, v_leg):
        ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.5, color="#334155")
    ax.set_yticks(y); ax.set_yticklabels([m[0] for m in methods], fontsize=8.5)
    ax.set_xlim(42, 74); ax.set_xlabel("Unseen Intervention Transfer <= 30 mm (%)", fontsize=9.5)
    ax.set_title("B. 60 Disjoint Courses (360 Unseen Queries)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)

    # Panel C: Disentangled Noisy Edits + Paired Disjoint H.264 Clean vs Real-Perturbed
    ax = axes[2]
    ax.set_facecolor("#ffffff")
    cats = ["Noisy vs\nOld Intent\n(480q)", "Noisy vs\nActual Edit\n(480q)"]
    a1_v = [
        p7c_n["regimes"]["vs_original_clean_intent"]["always_one"]["all30"] * 100.0,
        p7c_n["regimes"]["vs_actual_edited_action_mujoco"]["always_one"]["all30"] * 100.0,
    ]
    a2_v = [
        p7c_n["regimes"]["vs_original_clean_intent"]["always_two"]["all30"] * 100.0,
        p7c_n["regimes"]["vs_actual_edited_action_mujoco"]["always_two"]["all30"] * 100.0,
    ]
    tw_v = [
        p7c_n["regimes"]["vs_original_clean_intent"]["two_part_uncertainty"]["all30"] * 100.0,
        p7c_n["regimes"]["vs_actual_edited_action_mujoco"]["two_part_uncertainty"]["all30"] * 100.0,
    ]
    if p7c_h is not None:
        for cond, lbl in [("clean", "Disjoint H.264\nClean\n(72q)"), ("perturbed", "Disjoint H.264\nShake/Blur/Drop\n(72q)")]:
            cats.append(lbl)
            m = p7c_h["conditions"][cond]["methods"]
            a1_v.append(m["always_one"]["all30"] * 100.0)
            a2_v.append(m["always_two_repaired"]["all30"] * 100.0)
            tw_v.append(m["two_part_50_repaired"]["all30"] * 100.0)
    xc = np.arange(len(cats))
    wc = 0.25
    b_a1 = ax.bar(xc - wc, a1_v, wc, label="One Clip", color="#94a3b8", edgecolor="#1e293b", linewidth=0.5)
    b_a2 = ax.bar(xc, a2_v, wc, label="Always-2 (50%)", color="#f59e0b", edgecolor="#1e293b", linewidth=0.5)
    b_tw = ax.bar(xc + wc, tw_v, wc, label="Two-Part 45mm (50%)", color="#16a34a", edgecolor="#1e293b", linewidth=0.5)
    for bars in (b_a1, b_a2, b_tw):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0, 96); ax.set_ylabel("All-Steps <= 30 mm (%)", fontsize=9.5)
    ax.set_title("C. Controlled Ablations: Disentangled Edits & H.264", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    fig.tight_layout()
    out_png = os.path.join(OUT, "fig4_pass7_causal_and_transfer.png")
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_png}", flush=True)


if __name__ == "__main__":
    export_per_query_csv()
    make_fig4()
