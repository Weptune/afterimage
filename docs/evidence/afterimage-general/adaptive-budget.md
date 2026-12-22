# Adaptive simulation budgeting

[Interactive budget comparison](adaptive-budget.html) · [Accuracy and sensitivity](adaptive-budget.json) · [Paired latency records](budget-timing.json) · [Previous two-model study](goal-selection.md)

**Can we keep the two-model accuracy and avoid running a second menu every time?** On this development set the adaptive rule cut candidate simulations by 21.9% on Rapier and 44.6% on MuJoCo relative to the full two-model method. Best-action rates differed from running both by less than 0.07 percentage points in each engine. These are point estimates on 24 worlds.

## What actually runs

After two demonstrations, the existing frozen system calibrates nominal, analytic and neural alternatives. The hybrid uses the one with the smallest mean demonstration position error. It simulates all 12 candidate actions once. The two-model method simulates the same actions again under the next-best calibration. Each model proposes an action and the method chooses between them using inverse replay-error weights and predicted normalized regret.

The [new rule](../../../sandbox/pilot/general/adaptive_budget.py) requests the second menu only if all three checks pass.

1. **Comparable demonstration fit.** The best model's mean position error is at least half the runner-up's, using the original inverse-error weighting and numerical floor. If the best fits much better, trust it.
2. **Different predictions.** The two models' demonstration replays differ by at least 1 cm on average across recorded times and moving bodies. This threshold is an engineering choice in meters. It may need rescaling outside this benchmark.
3. **A decision can still change.** Let the best model's normalized cost gap between first and second place be g, and let the two normalized weights be w₁ and w₂. If w₁g exceeds w₂, even the largest possible change in the second model's normalized regret cannot reverse the choice. A flat predicted menu receives zero gap. We apply this check to every requested goal.

The first two checks are heuristics. The third gives an exact bound for the two-model decision rule. A bound-only control reproduced all full two-model score matrices. It skipped only 21 of 840 Rapier menus and none of 400 MuJoCo menus. Every simulation starts from the same reset. One second menu, if needed, serves every objective. With a single goal, only its own gap matters. No private costs, family, hidden mechanism or second candidate forecast enters the budget rule.

## Ranking and work

Best first means the action's native cost is within 0.01 of the lowest available cost. Regret is excess cost divided by the menu cost range. A best action can still miss the requested outcome. Counts omit 987 ties for ranking and include every episode for work. We average informative requests within each world, then give each world one vote.

| Engine and policy | Best first | Best in three | Regret ↓ | Second menus | Candidate rollouts |
|---|---:|---:|---:|---:|---:|
| Rapier hybrid | 69.87% | 86.97% | 8.04% | 0 | 10,080 |
| Rapier adaptive | **70.58%** | 86.51% | 7.66% | 472 | 15,744 |
| Rapier always two | 70.52% | 86.16% | 7.65% | 840 | 20,160 |
| MuJoCo hybrid | 98.34% | 99.88% | 0.434% | 0 | 4,800 |
| MuJoCo adaptive | **98.50%** | 99.85% | 0.405% | 43 | 5,316 |
| MuJoCo always two | 98.52% | 99.79% | 0.407% | 400 | 9,600 |

With the same single-goal decisions the second model would run on 4,621 of 8,280 Rapier requests and 447 of 4,080 MuJoCo requests. Scoring the primary rule both ways gave identical best-first rates. Candidate counts exclude demonstration calibration, which is common to all three approaches and included in the timing measurements.

| Adaptive minus comparison, percentage points | Rapier | MuJoCo |
|---|---:|---:|
| vs hybrid | +0.716 [+0.291, +1.148] | +0.168 [−0.073, +0.547] |
| vs always two | +0.065 [−0.186, +0.322] | −0.014 [−0.375, +0.350] |
| vs random spending at the same budget | +0.199 [−0.003, +0.382] | +0.071 [−0.088, +0.290] |

Intervals use 5,000 paired world bootstrap samples. The combined 24-world difference from always two was +0.032 points [−0.178, +0.248]. The sample cannot establish exact accuracy equivalence per engine. There are only two geometries per family. Against the hybrid, the Rapier gain stayed between +0.65 and +0.85 points after leaving out each family. MuJoCo dropped to −0.04 points when cart-pole was removed.

## Did we predict when spending helps?

The matched random comparator uses the exact expected result of distributing the same number of second menus randomly among episodes in the same world and horizon. This controls for both scene and simulation duration. Both intervals vs that control include zero. A predictive advantage over random allocation remains uncertain.

| Engine | Fixes captured | Harmful changes accepted | Fixes missed | Harmful changes avoided |
|---|---:|---:|---:|---:|
| Rapier | 199 | 141 | 45 | 51 |
| MuJoCo | 7 | 1 | 11 | 11 |

These are raw counts of requests crossing the correctness threshold. At episode level, the second menu delivered more correct choices on 117 of 472 selected Rapier episodes (24.8%), compared with 33 of 368 skipped episodes (9.0%). It harmed 91 selected and 42 skipped episodes. The gate locates disagreements better than it predicts their direction. On MuJoCo, the gate missed 11 of 18 possible fixes and also avoided 11 errors. Very similar overall accuracy can conceal different mistakes.

Thresholds were fixed by hand using the public demonstration scores. No model was trained. Requiring a 75% error ratio spent 285 extra menus on Rapier and scored 70.36%. Using 25% spent 607 and scored 70.59%. The 50% rule without the demonstration separation test spent 547 menus at the same Rapier accuracy. These checks are exploratory. The same development worlds supported earlier design decisions, and V2 had already seen several of the physical mechanisms in training.

## Speed on the RTX 3050 laptop

There are two separate randomized timing runs. The CPU is a Ryzen 5 6600H. Neural inference runs on the GPU, while candidate physics runs on the CPU. The original hybrid is remeasured within each run because absolute times varied with machine load. Comparisons between rows of the same study share the same episodes and conditions.

### Candidate parallelism

The first pass ran 96 cases × seven configurations × two repetitions, for 1,344 live decisions. Three persistent workers can split each menu into groups of four actions. Calibration stays serial in this comparison. All times are milliseconds per episode for the complete batch of goals.

| Method | Rapier median / mean / p90 | MuJoCo median / mean / p90 |
|---|---:|---:|
| Serial hybrid | 232 / 290 / 572 | 138 / 204 / 347 |
| Serial two | 371 / 447 / 887 | 175 / 280 / 552 |
| Serial adaptive | 244 / 368 / 803 | 135 / 224 / 346 |
| Parallel hybrid | 191 / 218 / 401 | 126 / 170 / 263 |
| Parallel two | 229 / 292 / 586 | 147 / 212 / 393 |
| Parallel adaptive | 188 / 259 / 526 | 124 / 183 / 296 |
| Parallel tight | 185 / 234 / 453 | 126 / 173 / 302 |

With serial execution, the adaptive policy needed 26.8% more mean time on Rapier and 9.7% more on MuJoCo than the hybrid. Parallel adaptive beat the serial hybrid by 10.5% and 10.4%, respectively. Against a hybrid with the same parallelism it took 18.9% more mean time on Rapier [12.3%, 25.8%] and 8.0% more on MuJoCo [−0.7%, 14.4%]. The gap between those comparisons is the contribution of scheduling.

### Overlap independent work during calibration

The [follow-up measurements](budget-overlap.json) use the same 96 cases × five configurations, once each. The solver starts replaying proposed calibrations while the parent computes the next proposal. MuJoCo also computes its two independent inverse probes concurrently. All candidate menus remain sequential with respect to each other. The second menu cannot start until the first scores and budget decision are ready.

| Execution mode | Rapier median / mean / p90 (ms) | MuJoCo median / mean / p90 (ms) |
|---|---:|---:|
| Original serial hybrid | 164 / 201 / 410 | 97 / 143 / 222 |
| Adaptive, parallel candidates only | 125 / 165 / 319 | 83 / 118 / 165 |
| Hybrid, parallel calibration and candidates | 85 / 99 / 181 | 61 / 81 / 122 |
| **Adaptive, parallel calibration and candidates** | **84 / 118 / 242** | **63 / 89 / 136** |
| Always two, parallel calibration and candidates | 108 / 140 / 263 | 78 / 104 / 148 |

The fully parallel adaptive method cut mean time by **41.1% on Rapier and 38.0% on MuJoCo** compared with the original serial hybrid. The direction held at every horizon by median. On ten-second predictions its median latency was 235 ms for Rapier and 84 ms for MuJoCo.

With parallel calibration and candidate scheduling held fixed, adaptive saved **15.4%** [10.2%, 20.5%] of the mean latency of always running two on Rapier and **14.2%** [9.4%, 17.5%] on MuJoCo. Relative to the parallel one-model hybrid, it still cost 18.9% more [11.0%, 26.5%] on Rapier and 9.2% more [5.2%, 13.5%] on MuJoCo. Similar medians conceal this overhead. The median paired time difference vs parallel hybrid was +8.4 ms and +3.1 ms respectively.

Each interval is from 5,000 resamples of matched worlds. This quantifies variability across sampled scenes, not across machines or repeated days. The warm measurements include encoding, demonstrations, calibration, all requested simulation and ranking. They exclude loading, worker startup, file reads, rendering and any extra verification of the selected action. Both studies used the same GPU and CPU and reproduced **1,824 live score matrices** exactly. The follow-up had a faster baseline, so only timings within each table should be compared.

**Decision.** Use the 50% adaptive rule with overlapped calibration as the development candidate when ranking quality matters. The fully parallel hybrid is faster on average when latency matters most. The evidence does not yet justify a default change in the interactive sandbox.

## Implementation and verification

* [Budget policy](../../../sandbox/pilot/general/adaptive_budget.py) takes the demonstrations' measured replay losses, their predicted traces and a first forecast. A callback supplies the second forecast only when requested. No method is fitted. The original nominal, analytic and frozen calibrations remain unchanged.
* [Live executor](../../../sandbox/pilot/general/budget_live.py) runs either serially or with three persistent CPU workers. The parent process runs frozen neural inference on the GPU. The workers distribute independent candidate actions in each requested menu. They restore action order before scoring. This is a benchmark planner implementation. The sandbox's production defaults are unchanged.
* [Prediction replay](../../../sandbox/pilot/general/budget_predictions.py) verifies input hashes, recreates hybrid and two-model rankings exactly, and saves every budget decision before [native scoring](../../../sandbox/pilot/general/budget_report.py). The independent evaluator checks per-family scores. [Policy tests](../../../sandbox/pilot/general/budget_checks.py) include 3,300 randomized goals, ties, lazy dispatch and action permutations.
* [Timing](../../../sandbox/pilot/general/budget_profile.py) measures all goals together, with one publicly sampled episode per horizon (1.5, 3, 5 and 10 seconds) per world. Methods run twice in randomized order after warmup. The 96 episodes match the previous local timing sample. The balanced mix overweights long horizons compared with development accuracy. No private outcomes select timing episodes. Live score matrices and second-menu decisions must match their stored equivalents for every run.
* The benchmarks use demonstration calibration plus native simulation in procedural environments. A high top-one score measures ranking in a menu. It does not imply accurate simulation in arbitrary imported scenes or an end-to-end task completion rate. This experiment uses development only. No new weights or final-panel predictions were produced.

## Reproduction

From `sandbox`, with the dependencies and development artifacts from the [goal selection experiment](goal-selection.md), run `npm run benchmark:budget` to regenerate the offline submissions and metrics. Run `npm run profile:budget` on an idle CUDA machine to replace the timing records and refresh the dashboard. Run `npm run check:budget` to check policy properties, frozen replay decisions, the independent scorer, timing summaries, episode identifiers and dashboard. The timing check validates the saved measurements. Live simulation is repeated only by the profile command. Timings in this report are specific to the recorded run.
