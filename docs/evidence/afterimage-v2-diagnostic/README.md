# Why frozen V2 misses mass changes in MuJoCo

**The motion affects the context vector, yet the resulting mass correction is tiny.** The current V2 checkpoint depends heavily on a two-sample physics formula in a controlled free-flight test. That formula assumes an initial impulse. A sustained motor command violates this assumption. Replacing only mass and inertia in the native search recovered 14 additional solves with an available estimator and 38 with privileged values.

This is a follow-up on the [incomplete-physics panel](../afterimage-incomplete-physics/README.md). The same ten imported Gymnasium worlds, 30 physical variants, demonstrations, goals, seeds and 49-proposal search cap were reused. This is a diagnostic on a known panel. It provides no new evidence of generalization to fresh worlds or a speed advantage. The RTX 3050 Laptop GPU ran the frozen 5,240,848-parameter network in inference mode. The study weight digest was checked before and after the trace. No training or default planner change was made.

## What the demonstration changes

For each saved 1.5-second motor recording, [the trace](../../../sandbox/mujoco_native/trace_context.py) replaces the observed centers with the nominal replay of exactly the same commands. All other inputs stay fixed. It checks both real and control outputs against the original V2 run. The median RMS separation between real and nominal motion was 6.4 cm.

| Stage | Median relative change over 30 recordings |
| --- | ---: |
| Input features | 11.75% |
| Clip embedding | 21.68% |
| Temporal transformer | 7.58% |
| Time average | 3.56% |
| Mixed context vector | 6.22% |
| Full body head, including field parameters | 7.70% |
| Final mass ratios | 0.011% |

Each row divides the L2 norm of the paired difference by the norm of its own nominal activation. The scales, offsets and dimensions differ. These numbers establish sensitivity only. They cannot locate a particular neuron or measure how much mass information is recoverable. The median largest link change caused by switching from nominal to observed motion was 0.0164% of nominal mass. In the ten uniform mass shifts the median required correction was 39.35%, while the largest predicted correction from nominal on any link was 0.289%.

As a second check, a different motor sequence queried the closest demo-minus-nominal activation among the three variants of the same XML using Euclidean distance. Mixed context matched 17/30, raw position differences 15/30 and mass outputs 15/30. Uniform random choice averages 10/30. This small within-world test can exploit motion magnitude or the identity of a changed link. It does not demonstrate quantitative mass decoding or reliable transfer. [Full paired traces and summaries](context.json)

## Is an explicit command enough?

A separate MuJoCo sphere has a free joint, no contacts, a nominal mass of 1 kg and three orthogonal motors at its center. For each of the ten uniform mass ratios and three impulses, the motors applied the same total impulse over 1, 10 or 180 solver ticks at 120 Hz. The network saw 18 samples at 12 Hz. For each trajectory we crossed masked versus known integrated impulse per frame with the ballistic prior disabled versus enabled. We also checked the terminal displacement against the exact discrete-time response.

| Duration | Masked, learned only | Known, learned only | Known + ballistic prior |
| --- | ---: | ---: | ---: |
| 1 tick | 42.68% | 42.68% | 0.075% |
| 10 ticks | 42.68% | 42.68% | 28.32% |
| 180 ticks | 42.72% | 42.72% | 42.72% |

Cells show mean absolute relative mass error over 30 trials per duration. Masked + prior was identical to masked alone. With the prior disabled, supplying the correct command changed predicted mass by at most 0.000065 kg. For ten ticks the whole impulse lands in frame one, so the formula can activate with the wrong timing. For 180 ticks, the second frame has nonzero input and the formula explicitly switches off.

The [training loss](../../../afterimage_wm/gen2_factorial/train.py) supervised final mass **after** the [ballistic correction](../../../afterimage_wm/gen2/model.py). The [native adapter](../../../sandbox/mujoco_native/v2_adapter.py) uses nominal motion to represent motor effects, with zero impulse channels and the prior disabled. The free sphere isolates those switches. Joint torques, transmissions and contact forces in the ten imported worlds cannot generally be expressed as free-body center impulses. The control does not prove the cause of every failure in those worlds.

## Does better mass estimation improve planning?

The [swap experiment](../../../sandbox/mujoco_native/mass_intervention.py) copies the V2-calibrated model, replaces only moving link masses and matching inertias, and keeps V2 gravity and friction. The quick estimator receives the same single recording and uses five conventional simulations. The oracle reads hidden masses for diagnosis only. Search is rerun because candidate selection can change. Each submitted plan gets one hidden execution with no retry. The independent verifier replayed all 282 submitted plans from 360 new searches with zero maximum terminal state discrepancy. Missing plans count as failures.

| Calibration | Uniform /60 | Payload /60 | Mixed /60 | Solved /180 | Gains / losses vs V2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 20 | 30 | 30 | 80 | 7 / 5 |
| Frozen V2 | 22 | 30 | 26 | 78 | — |
| V2 with quick estimated masses | 28 | 32 | 32 | 92 | 20 / 6 |
| Quick conventional | 32 | 35 | 35 | 102 | 29 / 5 |
| Thorough conventional | 37 | 32 | 37 | 106 | 39 / 11 |
| V2 with true masses | 45 | 41 | 30 | 116 | 45 / 7 |
| All hidden properties known | 52 | 48 | 50 | 150 | 72 / 0 |

The true-mass intervention gained just four net solves on mixed shifts. Even in mass-only conditions, V2 can perturb otherwise correct gravity and friction. An oracle substitution can lose individual solves under finite search. It is a sensitivity test, not a performance ceiling. [Per-world totals](planning.json) · [Submitted actions and executions](swaps.json) · [Original comparison arms](../afterimage-incomplete-physics/native-runs.json)

## Next decision

Keep conventional estimation as the reference. Before scaling, test whether nominal simulations with small parameter changes can supply useful sensitivity features for joint-controlled motion. Compare against the existing quick estimator at equal simulation budgets, including setup time and verified solves on fresh worlds. Preserve separate gravity, friction and payload checks. This study gives no reason to enable the free-flight prior on general motor sequences.

## Reproduce

From `sandbox` with the [project environment](../../../sandbox/README.md) run `npm run diagnose:v2` to regenerate the trace and both swaps on CUDA. Run `npm run check:diagnosis` to independently replay the saved swaps and check their summary without CUDA. Use `npm run check:incomplete` to verify the original arms. The replay commands require the pinned MuJoCo and Gymnasium assets. No model fitting is involved.
