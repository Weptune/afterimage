# Does each objective need a different model?

[Inspect all 267 changed actions](goal-selection.html) · [Primary metrics](goal-selection.json) · [Forecast comparison](goal-risk.json) · [Local timing](goal-timing.json) · [Previous baselines](development.md)

**Keep the current hybrid as the default.** Adding objective-specific demonstration errors did not reliably improve best-action selection. On Rapier it increased the average cost of mistakes. The most useful follow-up was comparing the actions proposed by the two models that replayed the demonstrations best. This required twice as many candidate simulations.

All tests used existing development episodes. No training, weight changes, final evaluation, external imports or changes to the production selector took place.

## Primary comparison

Models saw the same two demonstrations. The same nominal, analytic and frozen calibrations and 12 action forecasts were used throughout. Frozen means V2 with native physics rollouts, including its residual motor encoder for MuJoCo. The current hybrid chooses the model with the smallest mean position error over all moving bodies and both demonstrations. The new rule combines that error with a signal chosen for the requested goal.

| Development panel | Current hybrid | Goal-aware | Change in points, paired 95% interval | Regret, before → after |
|---|---:|---:|---:|---:|
| Rapier, 14 worlds | 69.87% | 69.82% | −0.04 [−0.31, +0.23] | 8.04% → 8.20% |
| MuJoCo, 10 worlds | 98.34% | 98.43% | +0.09 [−0.05, +0.23] | 0.434% → 0.419% |
| All 24 worlds | 81.73% | 81.74% | +0.01 [−0.16, +0.18] | 4.87% → 4.96% |

We measure whether the chosen action costs at most 0.01 more than the best in the menu. A best action may still miss the user's target. Normalized regret divides excess cost by the menu's native cost range. A drop is helpful. On Rapier the change was **+0.163 percentage points** [ +0.038, +0.303 ]. Best-in-three recovery also declined from 86.97% to 86.74%. On 2,015 Rapier pairs where hidden physics forced an action change, both sides were correct 34.44% of the time before and 34.39% after. The corresponding rates for 379 MuJoCo pairs were 92.08% and 92.61%.

There were 1,240 episodes and 12,360 goal requests. We omitted 987 ties from the ranking metrics. We averaged informative requests within each world, then weighted worlds equally. Counts below are raw and can differ in direction from a small world-weighted difference. Intervals use 5,000 paired world bootstrap draws. Changes are calculated before rounding. The development worlds are procedural, with only two geometries per family. Some effects called new relative to the reference partition were already in V2 pretraining.

## Which demonstration errors helped?

| Rapier objectives | Requests | Hybrid → goal-aware | Model changed | Action changed | Became correct / wrong |
|---|---:|---:|---:|---:|---:|
| Brake, settle | 1,540 | 53.46% → 53.99% | 212 | 147 | 22 / 15 |
| Reach, travel, return | 2,520 | 61.71% → 61.43% | 186 | 91 | 22 / 29 |
| Impact, transfer | 605 | 84.86% → 83.92% | 61 | 15 | 2 / 8 |
| Other goals, unchanged | 3,360 | 81.85% → 81.85% | 0 | 0 | 0 / 0 |

* **Velocity** gave the most promising direction for braking and settling, but the Rapier change was +0.53 points [−0.28, +1.35]. Regret increased from 12.80% to 12.99%. On MuJoCo velocity changed eight actions, with four gains and one loss.
* **Final position** was especially weak for reaching on Rapier. Of 30 changed actions, four became correct and ten became wrong. A model that finishes a demonstration closer to its recorded endpoint can still rank a different set of actions poorly.
* **First contact timing** distinguished models on 271 of 840 Rapier episodes and zero of 400 MuJoCo episodes. For transfer in Rapier, one change helped and six hurt. Timing is sparse and gives no direct measure of the momentum transferred. The MuJoCo results provide essentially no test of this signal.
* **Switching models often changed nothing.** On Rapier, 459 model changes produced 253 different actions. Only 98 of those crossed the correctness threshold. MuJoCo had 140 model changes, 14 changed actions, five wins and two losses. Switching from analytic to frozen on Rapier produced 14 gains and 23 losses in 190 model switches.

### How much can a selector possibly recover?

These upper bounds use native outcomes in hindsight and are unavailable at inference time. They assume each model can propose only its own first choice. The episode oracle uses the single model with the most correct choices across that episode's informative objectives. The goal oracle can pick the right model separately for each objective.

| Best-action rate | Current hybrid | Perfect single choice per episode | Perfect choice per goal | Episodes where goal choice helps the oracle |
|---|---:|---:|---:|---:|
| Rapier | 69.87% | 74.92% | 80.93% | 365 / 840 |
| MuJoCo | 98.34% | 99.06% | 99.41% | 11 / 400 |

On Rapier, 877 hybrid misses had a correct first choice available from another model. Another 1,526 missed across all three. Selecting a different model cannot repair those 1,526. The extra 6.01 points between Rapier's two oracle ceilings motivate further work on objective-specific reliability. MuJoCo offers just 0.35 points between those ceilings on this payload task.

## Controls using only demonstrations

The main comparison was fixed before scoring. The following checks are exploratory, with no correction for multiple comparisons.

| Selection rule | Rapier best first | MuJoCo best first |
|---|---:|---:|
| Current hybrid | 69.87% | 98.34% |
| Goal-aware blend | 69.82% | 98.43% |
| Same model assignments randomly permuted across eligible goals | 69.74% | 98.39% |
| Only switch if both demonstrations favor the new model on the goal signal | 70.00% | 98.42% |
| Use only the goal error on eligible goals | 69.44% | 98.25% |
| Include static surfaces in contact timing | 69.90% | 98.43% |
| Blend with absolute errors in demonstration objective costs | 69.76% | 98.34% |
| Prefer models that correctly order the two demonstrated actions | 69.79% | 98.09% |
| Blend with error in the cost difference between both demonstrations | 69.68% | 98.29% |
| Calibrate on one demonstration and assess replay on the other, both ways | 69.58% | 98.13% |
| Combine that cross-demonstration error with the goal signal | 69.74% | 98.21% |

The shuffle control is the exact expectation over permutations of assignments within each episode, preserving the frequency of each model across eligible goals before tie filtering. Matching the signals to goals beat that expectation by +0.08 points [−0.06, +0.24] on Rapier. The rule requiring agreement between demonstrations improved on the current hybrid by +0.14 points [−0.04, +0.34]. Neither result gives a clear deployment case.

## Additional forecasts and compute

This follow-up used saved candidate forecasts **after** observing the primary result. It asks a different question. Given multiple forecasts, can each model estimate the downside of following another model's recommendation? Each examined model proposes its favorite action. Each scores every proposed action by the predicted cost above its own best, divided by its own menu range. Flat predictions with range at most 0.01 contribute zero. Choose the model whose recommendation has the smallest weighted average downside. Use that model's entire ranking, including for top-three evaluation.

| Method | Candidate rollouts | Rapier best first | Rapier regret | MuJoCo best first | MuJoCo regret |
|---|---:|---:|---:|---:|---:|
| Current hybrid | 12 | 69.87% | 8.04% | 98.34% | 0.434% |
| Nominal and analytic, replay weights | 24 | 68.47% | 9.11% | 97.69% | 0.504% |
| Two best replays, replay weights | 24 | 70.52% | 7.65% | 98.52% | 0.407% |
| Same two with goal errors | 24 | 70.48% | 7.68% | 98.58% | 0.394% |
| All three, equal weights | 36 | 66.22% | 8.53% | 95.64% | 0.784% |
| All three, replay weights | 36 | 70.65% | 7.47% | 98.47% | 0.417% |
| All three, replay and goal errors | 36 | 70.72% | 7.41% | 98.47% | 0.429% |

* **Fixed forecast count.** On Rapier the two best replays beat using just nominal and analytic by 2.05 points [1.39, 2.75]. This shows value in allowing the frozen alternative into the pair. The selector can exclude a weak physics model. Calibration overhead differs, so this is only a match on candidate simulations.
* **Value of the goal signal.** Adding it to the two-model rule changed Rapier accuracy by −0.04 points [−0.19, +0.12]. Adding it to three changed accuracy by +0.07 points [−0.13, +0.30]. Extra forecasts and weighting by overall replay quality explain most of the observed gain.
* **Trade-off.** The two-model rule gained 0.65 points [0.12, 1.21] over the original hybrid on Rapier. Its top-three rate dropped from 86.97% to 86.16%. The three-model goal-weighted version cut regret by 0.62 points [0.18, 1.07] but also reduced top-three recovery to 86.08%. All extra-forecast comparisons are exploratory. Goal-weighted gains on MuJoCo were small.
* **Skipping work.** For the best two models with weights w1 and w2, the second can be skipped when the first model's normalized gap to its runner-up times w1 exceeds w2. This follows because a rival can gain at most w2 in the second model. We checked the sufficient condition against all archived decisions. It certified 998 of 8,280 individual Rapier requests and 190 of 4,080 MuJoCo requests before tie removal. When sharing forecasts across all goals, it saved a whole menu on only 21 of 840 Rapier episodes and none on MuJoCo. The timing experiment below uses full menus.

## Is a single environment family driving the result?

The [stability check](goal-stability.json) kept every action fixed and left out each family in turn. On Rapier the weighted two-model rule improved best-action rate in six of seven families. Its difference from the hybrid ranged from −0.09 points on chute to +1.73 on slalom. With any one family removed the overall gain stayed between +0.47 and +0.78 points. The primary goal-aware rule ranged from −0.14 to +0.07 under the same exclusions.

| Native tolerance | Rapier goal-aware vs hybrid | Rapier best two vs hybrid | MuJoCo goal-aware vs hybrid | MuJoCo best two vs hybrid |
|---|---:|---:|---:|---:|
| 0.001 | −0.01 pp | +0.54 pp | 0.00 pp | +0.31 pp |
| 0.01, primary | −0.04 pp | +0.65 pp | +0.09 pp | +0.18 pp |
| 0.05 | −0.22 pp | +0.71 pp | +0.09 pp | +0.15 pp |

The tolerance changes both which requests are informative and which actions count as correct. The extra thresholds apply only to scoring. Small MuJoCo gains were sensitive to cart-pole, where using two models gained 1.01 points. Without cart-pole, that rule was 0.03 points behind the hybrid. These are checks on the same development data, with five MuJoCo and seven Rapier families.

## Local performance

One public episode at each horizon (1.5, 3, 5 and 10 seconds) was sampled in every world using seed 16825. This deliberately overrepresents longer horizons. The models were warm and ran sequentially in randomized order within each episode on the RTX 3050 Laptop GPU machine. Timing covers packet encoding, calibration, native candidate simulations and ranking for every available objective. It excludes application startup, loading checkpoints, reading inputs, rendering and verification. The GPU performs neural inference and the native physics engines run on CPU. The recorded results are local measurements with one pass per case.

| Method | Rapier median / p90 | MuJoCo median / p90 |
|---|---:|---:|
| Current hybrid | 162 / 394 ms | 96 / 235 ms |
| Goal-aware selector | 187 / 505 ms | 102 / 319 ms |
| Two best replays | 237 / 597 ms | 122 / 310 ms |
| Three, replay and goal weights | 331 / 739 ms | 150 / 405 ms |

All **384 live score matrices** matched the archived offline submissions exactly. Across the 56 paired Rapier cases, the median additional time per case for the primary rule was 4.9 ms, compared with 71.8 ms for two models. These are paired time differences, which need not equal the difference between separate medians. Most cases use just one model for every goal. On the full development panel the goal-aware rule needed 1,035 menus for 840 Rapier episodes and 472 for 400 MuJoCo episodes. For a single requested goal the primary method requires just one menu.

**Decision.** Retain the hybrid for interactive use. Keep the weighted two-model result as an accuracy baseline. A useful next evaluation would compare it with spending the same latency on more actions or verification, under a locked budget on fresh development scenes. Current evidence gives little reason to train a selector on just these three error statistics.

## Method and reproducibility

* The [primary selector](../../../sandbox/pilot/general/goal_select.py) uses the same winning demonstration replays as the [original calibration](../../../sandbox/pilot/general/baselines.py). Each signal is first averaged across demonstrations, divided by its mean over models with a floor of 1e−12, then given equal weight with similarly scaled overall replay error. The smallest sum wins. Ties favor the original hybrid, then nominal, analytic, frozen in that order.
* Reach, travel and return use the actor's Euclidean final position error. Brake uses final vector velocity error from the last 12 Hz displacement. Settle averages vector velocity error in the same late window used by the objective. Impact and transfer compare first contact onset for each dynamic counterpart of the actor. Tick error is normalized by the 120 Hz horizon, unmatched events cost one and two empty event sets give zero. Average over the union of counterpart IDs. Rise, avoid, midpoint and waypoint retain the current hybrid.
* The [forecast comparison](../../../sandbox/pilot/general/goal_risk.py) uses weights proportional to inverse normalized replay error, floored at 1e−12. Goal-weighted variants use the inverse blended error. The two-model variants always use the two lowest overall replay errors. The veto variant allows a primary change only when the proposed action reduces unweighted mean predicted regret across those two disagreeing models.
* [Replay generation](../../../sandbox/pilot/general/goal_replay.py) checks weight digests, original public inputs and forecasts, and every calibration error. [Selection](../../../sandbox/pilot/general/goal_predictions.py) contains no private costs. [Evaluation](../../../sandbox/pilot/general/goal_report.py) uses the original locked development labels after selection, checks baseline recovery and cross-checks the primary submissions against the independent scorer by family. [Timing](../../../sandbox/pilot/general/goal_profile.py) executes the indicated models live and uses archived scores only for verification.
* From `sandbox`, with the original development data, cached forecasts from `npm run benchmark:development`, checkpoints, CUDA and repository dependencies installed, run `npm run benchmark:goal-selection`. The command regenerates the development replays and reports. `npm run check:goal-selection` verifies the cached results including one freshly replayed episode per world. `npm run profile:goal-selection` refreshes the separate timing file and `npm run profile:goal-selection -- --check` verifies its summary and submission hashes. The published timing table records this run. Rerun times will vary.
