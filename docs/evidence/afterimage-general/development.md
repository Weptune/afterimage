# Afterimage development baselines

[Interactive results](development.html) · [Metrics and checkpoint digests](development-baselines.json) · [Benchmark protocol](README.md) · [Predictors](../../../sandbox/pilot/general/baselines.py) · [Evaluation](../../../sandbox/pilot/general/baseline_report.py)

**Analytic calibration was the strongest single method in both engines.** Choosing a calibration by replaying the demonstrations gave a small further improvement. The largest remaining problem was ranking actions in Rapier when late position and speed mattered. No weights were updated. This run used the development partition only.

## Best action among 12

Each row averages informative requests within each world, then gives each world equal weight. A choice within 0.01 of the lowest native cost is accepted. Regret is excess cost divided by the range of costs on the menu. A best action can still miss the user's goal.

| Engine and method | Best first ↑ | Best in first three ↑ | Regret ↓ | Both twins ↑ | Actor error ↓ |
|---|---:|---:|---:|---:|---:|
| Rapier nominal | 52.23% | 74.04% | 17.50% | 0% | 2.622 m |
| Rapier analytic | 69.18% | 85.13% | 9.42% | 32.85% | 2.234 m |
| Rapier frozen | 63.01% | 84.35% | 10.20% | 24.32% | 1.998 m |
| Rapier replay selector | 69.87% | 86.97% | 8.04% | 34.44% | 1.420 m |
| MuJoCo nominal | 82.39% | 96.58% | 3.85% | 0% | 59.1 mm |
| MuJoCo analytic | 97.75% | 99.78% | 0.56% | 89.71% | 9.2 mm |
| MuJoCo frozen | 97.18% | 99.76% | 0.72% | 84.96% | 11.0 mm |
| MuJoCo replay selector | 98.34% | 99.88% | 0.43% | 92.08% | 6.1 mm |

There were 24 procedural worlds, 240 starts, 1,240 hidden-physics episodes and 14,880 candidate trajectories per method. Of 12,360 goal comparisons, 987 had a cost range of at most 0.01. The remaining 8,025 Rapier and 3,348 MuJoCo requests share trajectories across objectives. They are correlated. Actor error is mean Euclidean distance for the first moving body over candidates and sampled times after reset, averaged over all episodes, including ties. There are four horizons from 1.5 to 10 seconds. Law and horizon assignments are correlated, so subgroup differences cannot isolate a horizon effect.

Twin requests share a start, goal and action menu. Only hidden physics changes. In 2,015 Rapier and 379 MuJoCo pairs the sets of best actions were disjoint. Both twins measures the fraction where the method picked correctly in both conditions, counted directly over pairs. Nominal predictions were identical within every pair. On Rapier the selector changed its action on 77.07% of these pairs but got both right on only 34.44%.

## How much did the neural correction add?

Differences below are percentage points in best-first rate, with paired 95% bootstrap intervals from 5,000 resamples of the 14 Rapier or 10 MuJoCo worlds. Counts of gains and losses are raw requests. Subgroups and the selector are exploratory.

| Comparison | Rapier | MuJoCo |
|---|---:|---:|
| Frozen minus analytic | −6.17 [−7.27, −5.08] | −0.56 [−1.52, +0.25] |
| Three-way selector minus analytic | +0.69 [+0.03, +1.34] | +0.59 [+0.16, +1.08] |
| Three-way selector minus the same selector without frozen | +1.41 [+0.61, +2.07] | +0.59 [+0.16, +1.08] |

On Rapier the frozen method gained 607 requests and lost 1,112 versus analytic despite lower average position error. It alone ranked a best action first on 415 requests. The three-way selector used the frozen method on 307 of 840 episodes. Against analytic it gained 391 requests and lost 339. Its regret fell by 1.38 points [0.86, 1.94]. On MuJoCo the selector used frozen on 183 of 400 episodes and gained 27 requests while losing 8. Only 24 requests were unique frozen wins.

## Where the methods fail

* **Nominal physics** ignores hidden changes. On Rapier mass and wind it scored 43.00% and 38.21%. The two-sample inverse directly estimates impulse response and constant acceleration and reached 97.89% and 99.21%. The frozen correction dropped these to 62.82% and 76.27%. The selector retained the analytic rates on both.
* **Analytic calibration** cannot express an arbitrary state-dependent force in Rapier. On quadratic drag it scored 54.92%, below nominal at 56.93%. Frozen reached 58.78% and the selector 60.28%. The selector also improved tether from 66.00% to 69.91% and belt plus updraft from 54.10% to 60.78%. Shear went the other way, from 58.45% to 55.18%. Even the better replay can extrapolate poorly to a new command.
* **The frozen model** trailed analytic in all seven Rapier environment families. Its weaker results on reaching (44.29% vs 57.50%) and braking (41.89% vs 51.65%) matter more for decisions than aggregate trajectory error. On MuJoCo cart-pole, absent from motor training, it scored 95.07% vs 98.12%. Two worlds per family give limited precision.
* **All three** missed first place together on 1,526 Rapier requests. Reaching, braking, settling and returning accounted for 1,001 of them, or 65.6% of misses from 40.1% of requests. On 1,038 of those 1,526 misses a best action was somewhere in the union of the three top-three lists. On the remaining 488 none had it in their top three. On MuJoCo these counts were 19, 18 and 1.

**Recommended next test.** On Rapier, hold the menus fixed and test whether a goal-specific selection rule can recover these near misses using demonstration errors in final velocity, late position and contact timing. Compare against both the analytic baseline and the three-way replay selector. Measure regret and paired accuracy with calibration cost included. The 1,038 recoverable requests are an oracle diagnostic. Actual access to ground truth for reranking is unavailable in an unfamiliar world.

## What was held fixed

* All arms use the same native engine at 120 Hz, nominal geometry, reset, two recorded demonstrations, 12 commands and [goal rules](../../../sandbox/pilot/general/objectives.py). Nominal physics uses the unmodified dynamics. Each calibrated method proposes one correction per demonstration from up to 1.5 seconds of positions and actions. It retains the proposal with the smallest mean position error when replaying both full demonstrations. The three-way selector compares these errors with nominal replay error, breaking ties in nominal, analytic, frozen order. One choice covers every goal in that episode. Candidate outcomes never enter selection.
* Rapier analytic uses the first two sampled displacements relative to nominal to estimate mass and constant acceleration. The frozen 5M V2 checkpoint uses that prior and the first 18 samples to predict material and force corrections. MuJoCo analytic estimates per-link mass scales plus gravity and friction by finite differences. Frozen adds the existing residual encoder, seed 1759, to the same estimate. As a control, using the original shared mass inverse gave 95.03% analytic and 94.79% frozen. The benchmark changes mass and inertia on the last link only.
* These are hybrid predictors. Neural inference runs on an RTX 3050 Laptop GPU. The native solvers roll out the candidates. The adapters validate the new physical packets and use the inputs supported by the existing checkpoints. MuJoCo also needs the seeded nominal MJCF and joint reset for each episode, shared by all arms. This does not test a learned scorer trained on the new representation. Extra calibration probes differ by method and jobs ran concurrently. Timing fields are diagnostic only.
* The dev mechanisms are new relative to the reference split. [V2's 24-law training roster](../../../sandbox/pilot/gen2-data/design.mjs) already included tether, shear and quadratic drag. MuJoCo velocity control was held out of motor training, but drive parameters are supplied and the hidden change is payload. With environment, mechanism and objective all new relative to reference, the selector reached 58.38% vs 57.64% analytic on 318 Rapier requests, a difference of +0.74 points [−3.66, +5.83]. On 192 MuJoCo requests both scored 100%. These data cannot establish a win on genuinely unseen laws or user imports.

## Reproduce

From `sandbox` with the existing general-v1 development data, Node dependencies, repository Python environment, CUDA and the V2 and motor-study checkpoints installed, run `npm run benchmark:development`. This rewrites local development predictions and refreshes the report and dashboard. Run `npm run check:development` to replay the first episode of each world for both engines and the shared mass control, verify frozen digests, recompute scores from cached forecasts and cross-check against the independent evaluator. Neither command launches training or evaluates the final panel.

Compressed predictions, submission files and per-world hashes are under `sandbox/test-output/general-v1/baseline-development`. The predictor reads no private costs. The offline evaluator verifies native cost reconstruction and identical nominal trajectories across twins and mass controls.
