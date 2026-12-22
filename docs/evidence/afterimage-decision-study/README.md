# Decision head training on held-out MuJoCo systems

**Conventional physics won on both verified solves and elapsed time.** Keep the decision head experimental. The adaptive version submitted only 97 plans in 480 requests. Of those, 86 passed (88.7%). Its untrained voting rule passed 87 of 97 submissions (89.7%). Training provided no clear gain even on this narrower measure.

## Results on the RTX 3050 laptop

| Search | Solved / 480 | Success | Abstentions | Mean simulations | Mean ms | p95 ms | Solves/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conventional, full | 237 | 49.4% | 154 | 114.68 | 101.7 | 168.6 | 4.86 |
| Trained, full | 89 | 18.5% | 383 | 114.20 | 306.8 | 498.8 | 0.60 |
| Conventional, adaptive | 272 | 56.7% | 22 | 46.55 | 50.8 | 115.4 | 11.16 |
| Frozen, adaptive | 87 | 18.1% | 383 | 109.89 | 299.0 | 485.8 | 0.61 |
| Trained, adaptive | 86 | 17.9% | 383 | 108.95 | 296.6 | 483.9 | 0.60 |

The full searches each spent exactly 114 simulations before any submission. The trained planner lost 152 paired requests that conventional search solved and gained 4. The paired difference was −30.8 percentage points (95% interval −37.9 to −23.8) and +205.1 ms (+191.7 to +218.6).

| Held out | Requests | Conventional full | Trained full | Conventional adaptive | Frozen adaptive | Trained adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Actuator only | 192 | 95 | 46 | 113 | 44 | 43 |
| Family only | 144 | 75 | 21 | 81 | 21 | 21 |
| Both | 144 | 67 | 22 | 78 | 22 | 22 |

With early stopping, the trained planner lost 188 and gained 2 against conventional search. The difference was −38.8 points (−45.3 to −32.3) and +245.9 ms (+227.7 to +264.6). Conventional search won for each seed pairing and each holdout. The trained planner had particular difficulty with cart poles (3/96 versus 50/96) and suspended loads (0/96 versus 16/96).

Training changed the final choice in 9 requests and the number of actions examined in 18. Relative to the frozen rule it gained one solve and lost two, a difference of −0.21 points (−0.96 to +0.43) and −2.4 ms (−6.5 to +2.0). Early stopping saved the trained planner 10.2 ms on average compared with its own full search and cost three solves.

Adaptive calibration took 88.1 ms for the trained planner and 12.6 ms for conventional search. Search itself took 208.0 and 35.6 ms respectively. The evaluation resumed after 48 of 160 configurations. All methods for each configuration ran in the same session. Conventional adaptive search was faster in both sessions (61.7 versus 320.3 ms, then 46.1 versus 286.5 ms). Different worlds ran in each session, so those session differences cannot isolate changes in machine load.

The [independent verifier](../../../sandbox/mujoco_native/decision_study_verify.py) reproduced all 1,075 submissions with zero difference in final joint positions and velocities. Across 2,400 trials it checked split membership, fingerprints, budgets and hidden success predicates.

## Why ranking alone cannot close the gap

After timing ended, we [recreated the shared proposal sets](../../../sandbox/mujoco_native/decision_study_coverage.py) and evaluated every action against hidden truth. These extra simulations are diagnostic only. No planner saw their results. A ceiling counts requests with at least one successful action, even when knowing which action would work would require perfect foresight.

| Offline question | Requests out of 480 |
|---|---:|
| Did any of the first 55 actions work? | 327 |
| Did any of the first 19 actions work? | 129 |
| Did any of those 19 work and get three predicted passes? | 89 |
| Did the trained full planner pick a winner? | 89 |
| Did the conventional fit pick a winner from just the same 19? | 94 |

The public generator found its first working action after slot 19 in 198 requests. Four-way scoring restricts the decision planner to 19 actions. Even a perfect selector without a voting requirement on those actions could solve at most 26.9%, below the measured conventional full search at 49.4%. Three-vote agreement excluded another 40 solvable requests. The trained full search reached the resulting ceiling. The adaptive variant still saw a valid three-vote winner in all 89 of those requests but chose a losing action in three.

The highest-value next experiment is to generate many actions cheaply on the fitted model, then use extra estimates only on a small shortlist when the result is uncertain. Compare against the unchanged adaptive conventional baseline on fresh geometries, charging for every extra rollout. Increasing the ranker's size while keeping proposals and the voting requirement fixed cannot improve this full-search result on these cases.

## What we trained

We froze the V2 backbone and all six [motor readouts](../afterimage-motor-study/README.md). Only the [16,475-parameter decision head](../../../afterimage_wm/gen2/decision.py) changed. It observes the three control stages, predicted goal margins and contact statistics for each examined action. The four predictions come from MuJoCo with a linear fit, an analytic fit, a learned residual fit and a learned fit without the analytic prior. The network ranks actions and estimates uncertainty and the value of continuing. It cannot propose new actions or override the three-vote rule.

Training used 512 procedural MuJoCo configurations, two goals each and 19 candidate actions per goal. Hidden replays labeled 894 successes and 18,562 failures. Of 1,024 sets of candidates, 468 had both outcomes and 556 had no success. We kept those failures. The objective combines success classification and pairwise ranking with a Laplace loss on signed goal margin (weight 0.1) and a continuation loss (weight 0.4). Only the supervision and offline scoring can use later outcomes. The planner sees proposals in order.

We ran 24 epochs with AdamW, batch size 32 and initial learning rate 0.001. For each seed we selected the checkpoint with the most validation solves, breaking ties by lowest validation loss. All three selected heads solved **64/192** validation requests, equal to the untrained voting rule, although loss fell from 0.539 to about 0.411. See [training histories](training.json), [input manifest](inputs.json) and [checkpoints](../../../artifacts/decision-study/).

## How we held out environments

Training and validation used sleds, two-link arms, spring-connected carriages and pendulums with motors and position servos. The test set held out cart poles, telescoping rotors and suspended loads as families, and velocity servos and filtered force actuators as actuator types. The split also applies to the frozen motor readouts. Earlier experiments explored these kinds of mechanisms. This study generated new worlds and demonstrations with a separate seed namespace.

Each method received the same nominal world, a 1.5-second demonstration with known commands and 18 noiseless measurements of moving bodies’ centers of mass, and a target for the driven joint. Hidden changes included mass, payload, gravity and friction. The target was either +0.38 or −0.68 radians within 5 degrees, or +0.09 or −0.18 meters within 1 cm. The planner had one chance to submit controls. An abstention counted as a missed request. A pass required reaching the target in the hidden world after 180 ticks at 120 Hz.

The test has 160 configurations with one balanced target per configuration, repeated for three paired sets of head, calibration and search seeds. They share 56 underlying geometries across actuator variants. The 95% intervals use 5,000 paired bootstrap resamples of geometry groups, keeping their actuators and seeds together. These are simulated joint-control tasks. They leave noisy sensing, arbitrary imported scenes, longer horizons and other goal types untested.

## What each method spent

The cap is **115 trajectories** of 180 ticks each, including calibration, generation, scoring and one reserved hidden execution. No method can retry or use hidden feedback. A method that abstains leaves the execution slot unused.

| Method | Calibration | Public proposal simulations | Scoring simulations | Hidden execution |
|---|---:|---:|---:|---:|
| Conventional, full | 5 | 54 | 55 | 0 or 1 |
| Trained, full | 20 | 18 | 76 | 0 or 1 |
| Conventional, adaptive | 5 | Included in scoring | Up to 109 | 0 or 1 |
| Frozen or trained, adaptive | 20 | Up to 18 | Up to 76 | 0 or 1 |

Both full searches use the same public proposal sequence starting with a hold action. Generating the hold is free. Conventional search scores each candidate once and picks the closest predicted pass. The decision planner scores each four times. Its agreement rule requires three predicted passes and a head score of at least 0.5. Adaptive decision search can stop after five candidates if confidence reaches 0.85 and estimated gain is at most 0.10. Adaptive conventional search generates actions directly on its fitted model and stops at the first predicted pass.

We rotated method order within requests and measured warm wall time for calibration, search and hidden execution, including failed requests. The demonstration, initial world compilation, model loading and warmup are excluded. MuJoCo and the small head ran on CPU. V2 calibration used the RTX 3050 Laptop GPU. The decision planner collects per-tick contact traces in Python, while the conventional planner can advance whole stages in native code. The timings include both of these implementation choices.

## Reproduce

Use the [sandbox environment](../../../sandbox/README.md) with CUDA PyTorch for training and evaluation. Run these commands from `sandbox`.

- `npm run check:decision-study` checks the saved splits, selected weights, rollout counts, summary and diagnostic counts, and independently replays submitted controls one tick at a time.
- `npm run benchmark:decision-study` evaluates the existing checkpoints and replaces [request logs](evaluation.json), [summary](summary.json) and [offline diagnostics](coverage.json). Use `-- --resume` only for an interrupted evaluation with unchanged code and weights.
- `npm run train:decision-study` regenerates the training and validation sets and replaces the three heads and training records. Rerun the benchmark after retraining.

The browser keeps its existing default. To try one trained head through the [Python API](../afterimage-decision/README.md), use the same public model, demonstration and task format.

```python
from decision_planner import DecisionRuntime
from decision_study_eval import trained_head

runtime = DecisionRuntime(head=trained_head(12071))
planner = runtime.calibrate(base, demo, seed=1759)
result = planner.search(task, budget=19, seed=3181)
```
