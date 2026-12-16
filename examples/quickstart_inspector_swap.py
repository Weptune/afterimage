"""Runnable v2.0 Quickstart: Few-Probe Inspector Adaptation + Zero-Label Silent-Swap Monitoring (Zero PyTorch!)."""
import numpy as np
from afterimage_sdk import (
    DOptimalProber,
    LaplaceMAPAdapter,
    LifelongSwapMonitor,
    REP_SEATED,
    REP_JAMMED,
    REP_UNREAD,
)


def main():
    # Candidate physical configurations described by 4 interpretable optical features:
    #   [bias, front_clear, side_profile, in_cast_shadow]
    probe_pool = np.array([
        [1, 1, 0, 0],  # 0: Front clear
        [1, 1, 0, 0],  # 1: Duplicate front clear
        [1, 1, 0, 1],  # 2: Front in cast shadow
        [1, 0, 1, 0],  # 3: Side profile silhouette
        [1, 0, 0, 0],  # 4: Foreground occluded
    ], dtype=np.float64)

    # 1. Bayesian D-Optimal Active Probing automatically picks orthogonal physical axes (skips duplicate!)
    chosen = DOptimalProber(reg=0.25).select(probe_pool, k=4)
    print("D-Optimal selected calibration probes:", chosen)

    # 2. Swap black-box inspectors on the EXACT SAME physical bench using just 4 probes:
    #    - LDR Front Inspector: reads front clear, blinded by cast shadow & side profile
    #    - Monochrome Profile Inspector: reads side profile silhouette, blind straight-on
    reps_ldr = np.array([[0, 1], [0, 1], [2, 2], [2, 2], [2, 2]])[chosen]
    reps_prof = np.array([[2, 2], [2, 2], [2, 2], [0, 1], [2, 2]])[chosen]

    adapter = LaplaceMAPAdapter(l2_prior=0.5, beta_pessimism=0.65)
    head_ldr = adapter.fit(probe_pool[chosen], reps_ldr)
    head_prof = adapter.fit(probe_pool[chosen], reps_prof)

    layouts = ["Front-Clear (pull shadow tower)", "Front-Shadowed (fast)", "Side-Profile 85 deg"]
    X_layouts = np.array([[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 0]], dtype=np.float64)

    for name, head in [("Unseen LDR-Shadow Station", head_ldr), ("Unseen Profile Station", head_prof)]:
        risks = adapter.pessimistic_post_risk(X_layouts, [head])
        best = int(np.argmin(risks))
        print(f"  {name:26s} -> chooses: {layouts[best]:32s} (pess risk=${risks[best]:.2f})")

    # 3. Zero-label LifelongSwapMonitor catches an unannounced mid-shift swap without labels
    mon = LifelongSwapMonitor()
    for t in range(1, 8):
        rep = REP_SEATED if t <= 3 else REP_UNREAD  # silent swap occurs at t=4!
        p_sh, trig = mon.update(rep, expected_p_seated=0.75)
        if trig:
            print(f"  LifelongSwapMonitor caught silent swap at episode t={t} (P_shift={p_sh:.2f}) -> trigger auto-reprobe!")
            break


if __name__ == "__main__":
    main()
