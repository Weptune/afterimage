# Choosing five launches from 96

[Inspect the trajectories](selection-results.html) · [Fresh results](selection-evaluation.json) · [Earlier misses](selection-diagnosis.json) · [Reversed motion](selection-probes.json)

## Strongest control

**The best observed result was 675 of 828 trials with analytic intercepts and physical ranking.** The two diversity rules tied. The simple command bonus was slightly faster. Keep this as the reference for subsequent tests. The sandbox defaults are unchanged.

The first experiment showed that the physical estimate alone put winners in the first five on 105 late intercept trials. We therefore ran a [separate control](../../../sandbox/pilot/transfer/selection_control.mjs) to measure this strategy directly with the neural scorer bypassed. We reused the same requests and repeated the two neural comparisons alongside it. This was an exploratory follow-up, with no independent replication on new assets.

| Intercept selector in the control run | Solved / 828 | Success | Mean ms | Verified solves/s |
|---|---:|---:|---:|---:|
| Frozen neural rank + command diversity | 647 | 78.14% | 62.36 | 12.53 |
| Combined rank + outcome diversity | 672 | 81.16% | 62.20 | 13.05 |
| Physical rank alone | 672 | 81.16% | 59.87 | 13.56 |
| Physical rank + command diversity | 675 | 81.52% | 59.79 | 13.64 |
| Physical rank + outcome diversity | 675 | 81.52% | 59.94 | 13.60 |

With command diversity fixed, physical ranking gained 34 trials and lost six against neural ranking. The difference was +3.38 percentage points (95% paired interval +0.48 to +6.76) and +1.11 verified solves/s (+0.47 to +2.20). Under physical ranking, switching to outcome diversity traded six wins for six losses, with a success interval of −1.45 to +1.45 points. Deterministic physical choices repeat across seeds. The 675 trials represent 225 of 276 distinct requests.

The results support improving the information used to rank proposals. They do not establish a consistent independent advantage from the outcome bonus, learned generator or scorer. A future scorer should be tested for sensitivity to moving-target tracks and surface contact timing before any scale increase.

## What improved on fresh placements?

**Physical ranking was the most useful change.** Using uncorrected intercepts, combining physical and neural ranks and diversifying predicted outcomes raised verified success from 78.14% to 81.16%. Throughput increased from 12.50 to 13.08 verified solves per second. The outcome bonus by itself produced smaller, inconsistent changes.

Each cell shows solves out of 828 and verified solves per second in the first run. All 189 shared early winners and 1,411 successful final searches passed replay. The 87 requests that reached selection produced 261 late trials per method.

| Selector | Analytic intercepts | Previous generator | Diversity-aware generator |
|---|---:|---:|---:|
| Score only | 644 · 12.46 | 660 · 12.79 | 656 · 12.70 |
| Command | 647 · 12.50 | 661 · 12.79 | 657 · 12.72 |
| Outcome | 653 · 12.56 | 660 · 12.75 | 660 · 12.73 |
| Combined + command | 666 · 12.96 | 669 · 12.99 | 672 · 13.03 |
| Combined + outcome | 672 · 13.08 | 668 · 12.97 | 671 · 13.03 |

| Paired change for analytic intercepts | Gains / losses | Success in percentage points (95% interval) | Solves/s (95% interval) |
|---|---:|---:|---:|
| Outcome vs command | 11 / 5 | +0.72 (−0.24 to +1.81) | +0.06 (−0.14 to +0.25) |
| Combined + command vs command | 25 / 6 | +2.29 (+0.12 to +4.71) | +0.46 (+0.08 to +0.97) |
| Combined + outcome vs command | 29 / 4 | +3.02 (+0.60 to +5.68) | +0.58 (+0.17 to +1.13) |
| Combined + outcome vs combined + command | 8 / 2 | +0.72 (−0.12 to +1.81) | +0.12 (−0.02 to +0.32) |

With analytic intercepts, the combined outcome selector solved 105 of 138 late trials with a passing candidate, compared with 80 for the original selector. Its 25 net gains included six contact, 14 proximity and five displacement trials. Net gains by seed were seven, ten and eight. The selector used about 0.75 ms per late decision and saved 158 native checks in total. Measured mean pairwise spacing between actual shortlisted trajectories fell from 0.650 m to 0.644 m. These gains do not establish that wider trajectories caused better performance.

The earlier and diversity-aware generators had at least one winner in 132 and 136 late trials respectively. With combined ranking, switching from command diversity to outcome diversity lost one solve for each of them. No learned source exceeded the best success rate with analytic proposals.

## Why the earlier selector missed 11 trials

The [previous study](diversity.md) identified 11 trials in which at least one diversity-aware proposal passed and all 96 analytic intercepts failed. There were 17 passing commands across five unique requests in two worlds. We reconstructed the original 18 launches, checked each bank hash, rescored every proposal using the original frozen scorer and reproduced the five selected failures. We replayed every passing command independently.

| World and request | Best passing neural ranks by seed | Recovered with combined rank and outcome diversity |
|---|---|---:|
| Quarters, placement 1, negative direction, proximity | 6, 13, 47 | 0 / 3 |
| FPS Map, placement 0, negative direction, contact | 86, 20 | 2 / 2 |
| FPS Map, placement 0, negative direction, proximity | 87, 79 | 2 / 2 |
| FPS Map, placement 1, positive direction, contact | 11, 48 | 0 / 2 |
| FPS Map, placement 1, positive direction, contact and displacement | 12, 43 | 1 / 2 |

**Ranking failed before diversity could help.** The best passing command ranked 43rd at the median. No winner was in the top five. The [original selector](../../../sandbox/src/guided-proposals.js) normalizes rank over 95 positions, adds at most 0.4 for distance and resolves ties in rank order. At least one of the first five remains at every step. A candidate ranked 43rd can at best tie the fifth, so rank 43 or lower could never win on these sets. Six trials fell beyond that limit. Replacing only the distance measure recovered zero. Combining the physical and neural ranks recovered five with either distance measure, including four shared recoveries. This is retrospective evidence.

The trajectories reveal different failure modes. On Quarters, the three first choices ended 1.28–1.37 m from the target. Winners ended 0.55–0.64 m away, just within the 0.65 m limit. The physical estimate also ranked them poorly. On the second FPS Map placement, the four first choices struck the mesh at tick 6 or 7. The best-ranked winners hit the target at ticks 99–102 before their first mesh contact. The physical estimate ranked the best neural winner within its top four on each FPS Map trial.

### Reversing target motion

For each earlier trial, we held the actual 96 commands fixed, reversed the initial target velocity, reran the seven probes and rescored that bank. The [counterfactual diagnostic](../../../sandbox/pilot/transfer/selection_probes.mjs) was separate from planning. After reversal all 17 winning commands failed. The analytic anchors were deliberately held fixed here because regenerating them would change the scorer inputs.

* On all five proximity trials the entire scorer packet and all 96 scores were identical despite target endpoints moving by 1.41–1.86 m on the reference probe. [RapierBackend.observe](../../../sandbox/src/proposal.js) computes failed proximity errors against the initial target position. The probes never hit the target in either direction. The scorer could not distinguish the two situations from those inputs.
* On the other six trials the scores changed. Contact losses can convey moving-target distance. Reversal does not establish the reason for every ranking error.
* Zeroing the recorded probe displacement arrays left every score unchanged in all 11 trials. The [scoring path](../../../afterimage_wm/gen2/proposal.py) uses goal-error responses, metadata and command coefficients. It does not consume the separate motion tensor. That makes the distinction between available observations and actual scorer inputs important.

## Frozen comparison

We used fresh placements on 23 imported triangle meshes previously used for evaluation, all held out from training. Scene hashes were checked against four prior panels. Each mesh supplied two placements, two target directions and three objectives. These are one-second, 120 Hz Rapier launches with moving balls. The displacement objective can benefit from the target's own motion. The study does not establish performance on other simulators, arbitrary control tasks or never-before-tested assets.

The three sources were unchanged analytic intercepts, the previous learned corrections and the diversity-aware corrections. All scorer and generator weights matched the prior study. No fitting was performed. The [five selectors](../../../sandbox/pilot/transfer/selection.mjs) used the same 96 proposals per source, request and seed.

| Selection rule | Ordering | Diversity bonus |
|---|---|---|
| Score only | Frozen neural score | None |
| Command | Frozen neural score | Speed, heading and lift |
| Outcome | Frozen neural score | Predicted target-relative trajectory features |
| Combined + command | Neural and physical ranks | Speed, heading and lift |
| Combined + outcome | Neural and physical ranks | Predicted target-relative trajectory features |

The physical estimate uses trajectories already recorded during the 18 initial launches. It takes the longest undisturbed target path and estimates a candidate path from the three closest observed launch velocities, correcting for velocity differences with reduced extrapolation after surface contact. The outcome vector contains the predicted relative position at closest approach, the approach time and the relative end position. It clips position coordinates after scaling by 0.68 and 1.30 m. All diversity variants use the same capped bonus on mean squared coordinate differences. Changing coordinates also changes the distribution of bonus magnitudes.

Physical ranking averages estimated separation from this path and a free-flight approximation. It uses terminal separation for proximity and closest approach for both contact goals. It does not predict momentum transfer explicitly. The combined order sums reciprocal ranks, each with offset 6. The physical estimate sees more of the already paid-for observations than the frozen scorer. No trial observes any candidate's true trajectory before selecting its five.

## Timing and verification

The [benchmark](../../../sandbox/pilot/transfer/selection_benchmark.mjs) branches from a common measured prefix and common scored proposals. Each planner is charged the full shared time plus its own selection, simulations and replay. Shared work is timed once and reused, so these are paired warm search costs. They exclude scene setup, model loading, rendering and the offline audit. The reported rates divide all wins by total charged seconds including failed requests. Compare rates within this run.

Search stops at the first pass, with at most 11 guided launches, seven probes and five final checks, plus one replay of a winner. Each source and strategy has 828 trials from 276 requests and three paired seeds. After timing, the audit reconstructs all proposals and selections, runs all 96 actions per distinct set, checks the recorded trajectory hashes and replays submitted winners. The [report](../../../sandbox/pilot/transfer/selection_report.py) resamples entire meshes 10,000 times. Intervals are descriptive, without adjustment for multiple comparisons. Repeated seeds and placements on one mesh remain together.

## Reproduction

From `sandbox`, use the original [diversity experiment](diversity.md#reproduction) checkpoints, import caches and timed archive.

* `npm run benchmark:selection` reconstructs the 11 trials, runs the counterfactuals and fresh timing comparison, audits results and builds the viewer. Add `-- --resume` for interrupted timing with unchanged code and weights.
* `npm run check:selection` rebuilds the diagnostic cases, verifies the saved timing archive and report, and regenerates the viewer. Neither command invokes training.
