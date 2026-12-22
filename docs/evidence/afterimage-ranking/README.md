# Frozen candidate ranking in unfamiliar MuJoCo worlds

**The learned residual ranks most obvious hits above obvious misses. It still makes expensive mistakes among the best few actions.** On shared proposals, selecting the highest predicted passing margin improved the residual from 535 to 574 verified successes. Conventional estimation reached 598 and analytic V2 reached 599. A separate replay of the original adaptive search shows why a better selector alone cannot fix every failure.

[Saved scores, schedules and contact masks](banks.npz) · [Results by family, seed and split](summary.json) · [Frozen calibration checks](frozen.json) · [Original training study](../afterimage-motor-study/README.md)

## Same actions, four estimates

The main panel has 160 physical configurations, three paired seeds and two goals, giving 960 sets of 49 actions each. A fifth evaluation uses the hidden parameters to check every outcome. Exact physics can select a success in **752/960** sets. The other 208 sets contain no successful action. This is a ceiling for this specific list of actions, not an estimate of task feasibility.

| Method | First predicted pass | Best predicted pass | Best without abstaining | True hit within top five | Hit vs miss ordering |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conventional | 557 | 598 | 628 | 704 | 97.70% |
| Analytic V2 | 550 | 599 | 631 | 728 | 98.14% |
| Learned residual | 535 | 574 | 604 | 714 | 97.71% |
| Learned without analytic estimate | 408 | 445 | 475 | 639 | 94.08% |

All counts use 960 as the denominator. First and best predicted pass abstain if no prediction meets all criteria. The last two count columns include actions predicted to fail. Top-five coverage requires a perfect selector within the shortlist. It does not represent five attempts or a deployable success rate. Sorting all 49 also costs more evaluations than stopping early. This study measures decision quality at fixed candidate availability and makes no speed claim.

- Choosing the largest passing margin instead of the first pass gained 63 solves and lost 24 for the residual. The net change was +39. Conventional gained 41 net solves. The residual trailed conventional on best passing choice for all three paired seeds.
- Of 752 sets containing a hit, the residual abstained in 56 and chose a failing action in 122. Exactly 714 contained a hit among its five highest scores, leaving 38 outside the shortlist.
- Among the 752 sets containing both hits and misses, the residual put a hit ahead of a miss 97.71% of the time on average. Restricting to its own five highest scores, that fell to **79.60%** on the 460 shortlists containing both classes. These subsets differ. An easy pair from the full list provides limited evidence about which finalist to choose.
- On the separate imported panel, 146/180 sets contained a hit. Best predicted passing choices solved 104 conventional, 92 analytic, 100 residual and 95 without the estimate. The respective top-five coverage counts were 132, 132, 127 and 120. Analytic V2 had 95 first-pass successes on this panel, so the margin rule did not improve every method.

## What happened in the original adaptive search?

The original searches proposed different actions and stopped at their first predicted success. We regenerated them, checked every recorded stopping point and submitted action, then tested whether an actually successful action had been visited by that point. Each row sums to 960.

| Original method | Solved | Miss despite visiting a hit | No hit visited |
| --- | ---: | ---: | ---: |
| Conventional | 573 | 107 | 280 |
| Analytic V2 | 560 | 105 | 295 |
| Learned residual | 524 | 127 | 309 |
| Learned without estimate | 429 | 175 | 356 |

For the residual, perfect selection over already visited actions would recover 127 of its 436 misses, reaching 651/960. Of the remaining 309, **224 stopped before using all 49 slots**. A false positive can end a search before it explores a successful proposal. The separate public bank contained a hit for 162 of those 309. We cannot attribute all 309 to the generator or assume an alternative search would find those hits. The original and shared-bank ceilings answer different questions.

## Thresholds and contact

A classification error means the estimated simulator and hidden simulator disagree on goal success. The near-boundary group is within a quarter of a goal tolerance or normalized scale on either side of the true pass threshold. Main-panel examples are within 2.5 mm of a slider's tolerance boundary or 1.25 degrees of a hinge boundary.

| Residual error group | Main | Imported |
| --- | ---: | ---: |
| Near goal boundary | 582/2,033 (28.63%) | 154/490 (31.43%) |
| Further away | 948/45,007 (2.11%) | 300/8,330 (3.60%) |
| No contact ticks | 1,106/32,928 (3.36%) | 158/4,103 (3.85%) |
| Contact on some ticks | 423/9,416 (4.49%) | 275/3,835 (7.17%) |
| Contact on every tick | 1/4,696 (0.02%) | 21/882 (2.38%) |

The boundary effect persists within true successes. On the main panel, the residual rejected 264/1,016 near-boundary hits and 380/2,899 other hits. Within true misses it incorrectly accepted 318/1,017 near the threshold and 568/42,108 elsewhere. The differing hit rates make aggregate error rates alone misleading.

Of 424 main-panel errors on trajectories with contact, 423 had different predicted and true contact timing on at least one tick. Differences were also common among correct classifications. The trace records whether **any** geometric contact had nonpositive distance at the solver's last dynamics evaluation per tick. It cannot isolate colliding pairs, distinguish ground support from impact, or establish causation. Most main-panel classification errors happened without contact.

## Decision and reproducibility

A useful next experiment would train a small action scorer on fresh **training-family** candidate lists. Use true success labels plus a pairwise loss on successful and failed finalists from the same query. Include near-threshold false positives and teach a separate continue-search decision when the shortlist has no hit. Compare against analytic V2's margin ordering at matched simulator calls and wall time. The native MuJoCo search is discrete, so the scorer needs its own differentiable output. The 154,958 hit–miss pairs here belong to the test panel and must stay out of fitting and tuning. No weights or sandbox policies changed in this diagnostic.

- [Checkpoint verification](../../../sandbox/mujoco_native/rank_frozen_check.py) reloaded six selected readouts with the original backbone on the RTX 3050 and matched 1,140 fitted model parameter sets exactly. The analysis reuses their saved parameters and both conventional estimates.
- [Collection](../../../sandbox/mujoco_native/rank_motor.py) generates the shared proposals using only the public nominal model. Hold comes first, followed by axis sweeps and seeded adaptive proposals. It continues to 49 even after a nominal pass. Each model receives precisely the same sequence. Score is the minimum signed normalized margin over all goal predicates. Larger is better. Ties retain proposal order. The hidden model supplies the labels and exact-physics ceiling, never the proposed actions.
- [Verification](../../../sandbox/mujoco_native/rank_motor_verify.py) cross-checked 13,824 scores and pass decisions against the sandbox monitor, including all methods' top actions and first passing selections under hidden physics. Ordering accuracy gives half credit for ties and equal weight to each mixed set. The repeated seeds are paired observations, not independent worlds.
- Run `npm run check:ranking` in `sandbox` to verify the saved evidence. Run `npm run diagnose:ranking` to regenerate it with CUDA and five CPU workers. The archive keys use the case index from [evaluation.json](../afterimage-motor-study/evaluation.json). Arrays begin with seed and goal axes. Actions add candidate, stage and control axes. Scores add candidate and method axes in table order followed by truth. Masks add a little-endian packed byte axis with the last tick in the low bit. Visited stores the first successful zero-based trial in each method's original history, or −1.
