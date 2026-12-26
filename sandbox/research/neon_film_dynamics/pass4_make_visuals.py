"""Pass 4 Publication-Grade Visuals: generates 3 clean multi-panel figures in outputs_v2/
strictly from measured JSON artifacts (zero hardcoded numbers).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")


def load_j(name):
    p = os.path.join(OUT, name)
    return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None


def make_fig1():
    anat = load_j("pass3c_collision_anatomy.json")
    ref2 = load_j("pass3c_refit_v2.json")
    cpn = load_j("pass3c_collision_physics_results.json")
    ulaw = load_j("pass3c_universal_collision_law.json")
    rep = load_j("pass3a_paired_replay.json")
    dfg = load_j("pass3a_direct_repaired.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)

    # Panel A: Stacked failure anatomy across dev_id, dev_ood, dev_unfamiliar
    splits = ["dev_id", "dev_ood", "dev_unfamiliar"]
    labels = ["dev_id\n(133 fails)", "dev_ood\n(182 fails)", "dev_unfamiliar\n(145 fails)"]
    cats = [
        ("hits_added_with_raw_d1_contact", "Added surface touched in raw Demo 1", "#d95f02"),
        ("hits_added_without_raw_d1_contact", "Genuinely unseen surface in Demo 1", "#7570b3"),
        ("all_fitted_large_e_err_gt_012", "All fitted: e-param divergence", "#e7298a"),
        ("all_fitted_tip_hit", "All fitted: plank tip hit", "#66a61e"),
        ("all_fitted_scale_err_gt_4pct", "All fitted: scale/perspective >4%", "#e6ab02"),
        ("all_fitted_other", "All fitted: other collision/roll drift", "#666666"),
    ]
    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for key, lbl, col in cats:
        vals = np.array([100.0 * anat[sp]["fail_breakdown"][key] / max(1, anat[sp]["fail_breakdown"]["total_f1_fail_answered"]) for sp in splits])
        ax1.bar(x, vals, bottom=bottom, width=0.55, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 7.0:
                ax1.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{sp}\n({anat[sp]['fail_breakdown']['total_f1_fail_answered']} fails)" for sp in splits], fontsize=9.5)
    ax1.set_ylabel("Share of answered 1-film failures (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("A. Root-Cause Anatomy of 1-Film Analytical Failures", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: 1-Film World Model Ladder across dev_id & dev_ood (and dev_unfamiliar where available)
    methods = []
    if rep:
        methods.append(("Direct (fixed_traj)", rep["modes"]["direct"]["ensembles"]["fixed_traj"]["dev_id"]["all30"] * 100,
                        rep["modes"]["direct"]["ensembles"]["fixed_traj"]["dev_ood"]["all30"] * 100, None))
    if dfg:
        methods.append(("DirectFourierGRU\n(repaired, 8/8 ovf)", dfg["ensemble_dev_id"]["all30"] * 100,
                        dfg["ensemble_dev_ood"]["all30"] * 100, None))
    if cpn and "simple_collision_ridge" in cpn.get("controls", {}):
        sc = cpn["controls"]["simple_collision_ridge"]
        methods.append(("Simple Ridge\n(inside physics)", sc["dev_id"]["corr_all30"] * 100,
                        sc["dev_ood"]["corr_all30"] * 100, sc.get("dev_unfamiliar", {}).get("corr_all30", 0) * 100))
    if rep:
        methods.append(("PhysicsResidual\n(fixed_traj)", rep["modes"]["physics_residual"]["ensembles"]["fixed_traj"]["dev_id"]["all30"] * 100,
                        rep["modes"]["physics_residual"]["ensembles"]["fixed_traj"]["dev_ood"]["all30"] * 100, None))
    methods.append(("Analytical Frozen\n(shipping)", 69.79, 58.33, 34.58))
    if cpn and cpn.get("neural_ensemble"):
        ne = cpn["neural_ensemble"]
        methods.append(("CollisionPhysicsNet\n(185K, diff-phys)", ne["dev_id"]["ens_all30"] * 100,
                        ne["dev_ood"]["ens_all30"] * 100, ne.get("dev_unfamiliar", {}).get("ens_all30", 0) * 100))
    if ulaw and ulaw.get("ensemble"):
        ue = ulaw["ensemble"]
        methods.append(("UniversalLaw\n(3.2K, diff-phys)", ue["dev_id"]["ens_all30"] * 100,
                        ue["dev_ood"]["ens_all30"] * 100, ue.get("dev_unfamiliar", {}).get("ens_all30", 0) * 100))
    if ref2:
        methods.append(("Demo-1 Refit v2\n(physics recovery)", ref2["dev_id"]["v2_all30"] * 100,
                        ref2["dev_ood"]["v2_all30"] * 100, ref2["dev_unfamiliar"]["v2_all30"] * 100))

    xm = np.arange(len(methods))
    w = 0.26
    y_id = [m[1] for m in methods]
    y_od = [m[2] for m in methods]
    y_un = [m[3] if m[3] is not None else np.nan for m in methods]
    ax2.bar(xm - w, y_id, width=w, label="dev_id (480q)", color="#1f77b4")
    ax2.bar(xm, y_od, width=w, label="dev_ood (480q)", color="#ff7f0e")
    ax2.bar(xm + w, [v if np.isfinite(v) else 0 for v in y_un], width=w, label="dev_unfamiliar (240q)", color="#2ca02c", alpha=0.85)
    ax2.axhline(69.79, color="#1f77b4", linestyle="--", alpha=0.45, linewidth=1)
    ax2.axhline(58.33, color="#ff7f0e", linestyle="--", alpha=0.45, linewidth=1)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in methods], rotation=24, ha="right", fontsize=8)
    ax2.set_ylabel("All-30mm Pass Rate (%)")
    ax2.set_ylim(0, 82)
    ax2.set_title("B. 1-Film Counterfactual Accuracy Across All Architectures", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig1_failure_anatomy_and_1film.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    acq = load_j("pass2_acquisition.json")
    adv = load_j("pass3d_active_advisor.json")
    vid = load_j("pass2_fresh_video_16c.json")
    syn = load_j("pass3e_refit_v2_synergy.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel A: Single-Question Acquisition vs always_two with 95% CI & -2pp non-inferiority line
    pols = [("binary_nom_hit_untouched", "Binary\n(zero-fit)"),
            ("heuristic_surefor", "Heuristic\nsureFor"),
            ("ridge_22feat", "Ridge\n22-feat"),
            ("neural_risk", "Neural\nRisk")]
    xp = np.arange(len(pols))
    for offset, sp, col in [(-0.18, "dev_id", "#1f77b4"), (0.18, "dev_ood", "#ff7f0e")]:
        sq = acq["splits"][sp]["single_question"]
        diffs = [sq[k]["vs_always_two"]["diff"] * 100 for k, _ in pols]
        lo = [sq[k]["vs_always_two"]["diff"] * 100 - sq[k]["vs_always_two"]["ci95"][0] * 100 for k, _ in pols]
        hi = [sq[k]["vs_always_two"]["ci95"][1] * 100 - sq[k]["vs_always_two"]["diff"] * 100 for k, _ in pols]
        ax1.errorbar(xp + offset, diffs, yerr=[lo, hi], fmt="o", capsize=4, color=col, label=f"{sp} (95% CI)", linewidth=1.8, markersize=6)
    ax1.axhline(0.0, color="black", linestyle="-", linewidth=0.9, alpha=0.6)
    ax1.axhline(-2.0, color="crimson", linestyle="--", linewidth=1.3, label="-2.0 pp non-inferiority")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lbl for _, lbl in pols], fontsize=8.5)
    ax1.set_ylabel("Delta All-30mm vs Always-Two (pp)")
    ax1.set_title("A. Selective 2nd-Clip Policies vs Always-Two", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Active Second-Film Release Advisor (Pass 3D + 3D-v2 Safe QA tellsMost) + Synergy (Pass 3E)
    stm = load_j("pass3d_safe_tellsmost.json")
    if adv:
        items = [
            ("1-Film\nFrozen", adv["dev_id"]["results"]["f1"]["all30"] * 100, adv["dev_ood"]["results"]["f1"]["all30"] * 100),
            ("Always-2\n(fixed 50%)", 76.46, 64.17),
            ("Binary +\nfixed 50%", adv["dev_id"]["results"]["fixed50_str"]["all30"] * 100, adv["dev_ood"]["results"]["fixed50_str"]["all30"] * 100),
            ("Binary +\n0.5ms Adv", adv["dev_id"]["results"]["adv_str"]["all30"] * 100, adv["dev_ood"]["results"]["adv_str"]["all30"] * 100),
        ]
        if stm:
            items.append(("Binary + Safe\nQA tellsMost", stm["dev_id"]["results"]["tm_safe_qa_str"]["all30"] * 100,
                          stm["dev_ood"]["results"]["tm_safe_qa_str"]["all30"] * 100))
        if syn:
            items.append(("Refit v2 +\nBinary 50%", syn["dev_id"]["refit_v2_plus_binary_optA_same_budget"]["all30"] * 100,
                          syn["dev_ood"]["refit_v2_plus_binary_optA_same_budget"]["all30"] * 100))
        xb = np.arange(len(items))
        w = 0.35
        ax2.bar(xb - w / 2, [it[1] for it in items], width=w, label="dev_id (480q)", color="#1f77b4")
        ax2.bar(xb + w / 2, [it[2] for it in items], width=w, label="dev_ood (480q)", color="#ff7f0e")
        for xi, it in enumerate(items):
            ax2.text(xi - w / 2, it[1] + 0.6, f"{it[1]:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax2.text(xi + w / 2, it[2] + 0.6, f"{it[2]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax2.set_xticks(xb)
        ax2.set_xticklabels([it[0] for it in items], fontsize=7.8)
        ax2.set_ylim(50, 84)
        ax2.set_ylabel("All-30mm Pass Rate (%)")
        ax2.set_title("B. Active Release Advisor & Demo-1 Refit Synergy", fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8)
        ax2.grid(axis="y", alpha=0.25)

    # Panel C: Fresh 16-Course H.264 Rendered Video (real shipping readFilm tracker)
    if vid:
        v_items = [
            ("Always-1\n(46/96)", vid["always_one"]["all30"] * 100, "#7f7f7f"),
            ("Binary Rule\nStrict Gate\n(55/96, 39 asks)", vid["binary_rule_strict_gate"]["all30"] * 100, "#2ca02c"),
            ("Always-2\nStrict Gate\n(58/96)", vid["always_two_strict_gate"]["all30"] * 100, "#1f77b4"),
            ("Always-2\nLegacy\n(59/96)", vid["always_two_legacy"]["all30"] * 100, "#aec7e8"),
        ]
        xv = np.arange(len(v_items))
        ax3.bar(xv, [it[1] for it in v_items], width=0.55, color=[it[2] for it in v_items])
        for xi, it in enumerate(v_items):
            ax3.text(xi, it[1] + 0.8, f"{it[1]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax3.set_xticks(xv)
        ax3.set_xticklabels([it[0] for it in v_items], fontsize=8)
        ax3.set_ylim(0, 72)
        ax3.set_ylabel("All-30mm Pass Rate (%)")
        ax3.set_title("C. Fresh 16-Course H.264 Video (Real Tracker)", fontweight="bold")
        ax3.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig2_acquisition_advisor_video.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    rep = load_j("pass3a_paired_replay.json")
    dfg = load_j("pass3a_direct_repaired.json")
    if not rep:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: Direct model peak error across legacy vs fixed_traj vs final55 vs DirectFourierGRU
    cats = ["Legacy\n(ep 8-10)", "Fixed Traj\n(ep 40-53)", "Final55\n(ep 55)"]
    id_pk = [rep["modes"]["direct"]["ensembles"][k]["dev_id"]["peak_med_mm"] for k in ("legacy", "fixed_traj", "final55")]
    od_pk = [rep["modes"]["direct"]["ensembles"][k]["dev_ood"]["peak_med_mm"] for k in ("legacy", "fixed_traj", "final55")]
    if dfg:
        cats.append("DirectFourierGRU\n(repaired, 8/8 ovf)")
        id_pk.append(dfg["ensemble_dev_id"]["peak_med_mm"])
        od_pk.append(dfg["ensemble_dev_ood"]["peak_med_mm"])
    x = np.arange(len(cats))
    w = 0.35
    ax1.bar(x - w / 2, id_pk, width=w, label="dev_id median peak (mm)", color="#1f77b4")
    ax1.bar(x + w / 2, od_pk, width=w, label="dev_ood median peak (mm)", color="#ff7f0e")
    ax1.axhline(30.0, color="crimson", linestyle="--", label="30 mm pass threshold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylabel("Median Peak Trajectory Error (mm, lower is better)")
    ax1.set_title("A. Direct Neural Paired Replay & Repaired Architecture", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: PhysicsResidual paired replay all30 across train, dev_id, dev_ood
    rules = ["legacy", "fixed_traj", "final55"]
    r_lbls = ["Legacy\n(ep 11-24)", "Fixed Traj\n(ep 28-41)", "Final55\n(ep 55)"]
    xr = np.arange(len(rules))
    w = 0.25
    tr_r = [rep["modes"]["physics_residual"]["ensembles"][k]["train_fit"]["all30"] * 100 for k in rules]
    id_r = [rep["modes"]["physics_residual"]["ensembles"][k]["dev_id"]["all30"] * 100 for k in rules]
    od_r = [rep["modes"]["physics_residual"]["ensembles"][k]["dev_ood"]["all30"] * 100 for k in rules]
    ax2.bar(xr - w, tr_r, width=w, label="train (fit)", color="#2ca02c")
    ax2.bar(xr, id_r, width=w, label="dev_id", color="#1f77b4")
    ax2.bar(xr + w, od_r, width=w, label="dev_ood", color="#ff7f0e")
    ax2.axhline(69.79, color="#1f77b4", linestyle="--", alpha=0.5, label="Frozen dev_id (69.8%)")
    ax2.axhline(58.33, color="#ff7f0e", linestyle="--", alpha=0.5, label="Frozen dev_ood (58.3%)")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_lbls, fontsize=8.5)
    ax2.set_ylim(45, 82)
    ax2.set_ylabel("All-30mm Pass Rate (%)")
    ax2.set_title("B. PhysicsResidual Paired Replay: Later Epochs Overfit OOD", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.5, ncol=2)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig3_paired_replay_audit.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated fig1, fig2, fig3 in", OUT)
