# Afterimage · Timed intervention

[Explore three timing pairs](timing.html) · [Simulation audit](audit.json) · [Archive checksums](manifest.json) · [Previous three-contact results](../afterimage-wm-cascade-geometry/README.md)

**Verdict.** Keep this as a controlled test of composing two actions. The first launch and the timing strongly constrain the optimal pulse. A hand-coded model that propagates three impacts in a prescribed order reaches nearly the full score. This benchmark alone cannot establish an advantage for recurrent prediction or general world modeling. No models have been trained or evaluated here.

## Decision

Four disks move on the same unbounded, drag-damped table as Cascade. A cue launches horizontally at 1,000 mm/s from X = −220 mm with a given nominal Y. The first collision sets a green relay moving. At a scheduled time, a controllable impulse adds a signed Y velocity to the yellow relay, which may already have been hit. The goal is to send the orange target across a plane 75 mm beyond its initial X at a specified height.

The planner knows the exact initial coordinates, nominal launch, intervention time, requested goal, launch error distribution and pulse menu. It commits to the **second** action without seeing intermediate positions, velocities, contact flags, future states or the realized launch error. The launch is given, so the metric isolates conditional action selection. There is no observation after launch and no feedback controller. The contact sequence is unrestricted in the simulator.

- Launch heights are −10, −3, 3 and 10 mm. The four clocks are 67, 83, 96 and 116 ms. All 67 impulses from −660 through +660 mm/s in steps of 20 are available at every decision.
- Three equally likely launch offsets of −0.6, 0 and +0.6 mm produce three different states. All pulses branch from exact copies of the corresponding state. One pulse is chosen for all three offsets. Crossing is the first forward passage before 1.1513 seconds from launch.
- Primary utility is the average of exp(−0.5 × (crossing error / 4 mm)²), with zero for a missing crossing. Precision is a score between zero and one. It is distinct from the secondary hit rate within ±4 mm. The scorer also reports regret, full-menu squared error and paired intervention results. Ties favor lower absolute pulse and then lower signed pulse.

### Split and leakage checks

Each training layout uses only the eight familiar combinations. The development layouts use all 16 to allow a within-layout comparison. The columns below list the two clocks per launch in each condition. Both graphs are connected. Each factor occurs equally often in both conditions, and the clock alone does not determine the launch.

| Launch Y | Familiar clocks (ms) | Unseen pairings (ms) |
|---|---|---|
| −10 | 83, 116 | 67, 96 |
| −3 | 67, 96 | 83, 116 |
| +3 | 83, 96 | 67, 116 |
| +10 | 67, 116 | 83, 96 |

There are 192 training layouts, 128 distinct development layouts, 7,168 goal-conditioned decisions and 720,384 physical branches. No layout is filtered on outcomes. Two goals use each branch. Development labels have been inspected. Reserve a fresh seed and at least 512 independent layouts after freezing the eventual models. A fresh evaluation includes all 16 combinations on each layout, with unseen pairings primary. No final test has been drawn.

## Development evidence

| Control | Familiar precision | Unseen precision |
|---|---:|---:|
| Random pulse | 0.0470 | 0.0478 |
| No pulse | 0.0936 | 0.0936 |
| Small-angle approximation with head-on contact times | 0.5829 | 0.5763 |
| Prescribed three-impact physics | 0.936568 | 0.937389 |
| Best pulse given all labels | 0.936573 | 0.937402 |

The three-impact control computes oblique collision times analytically and propagates velocities through a fixed chain. It accounts for whether the pulse preceded contact. It does no event search and cannot handle alternative contact orders. Its success demonstrates how little route diversity this table has. This calculation uses intermediate physics and is neither a learned direct predictor nor evidence for learned recurrence.

On the unseen pairings, the relay was already hit in 4.0%, 47.5%, 78.6% and 100% of the simulated prefixes at successive clocks. At the middle clocks the schedule is an imperfect proxy for collision state. Of 2,048 decisions, seven have no ±4 mm hit. The highest possible hit rate is 98.83%. Use the continuous precision score to avoid the earlier ceiling. Among 2,041 decisions with best precision at least 0.5, 1,614 have exactly one pulse within 0.05 of optimum. The median is one.

| Factor changed alone | Both sides reach 0.5 | No common pulse within 0.05 of both optima | Ceiling when blind to factor | Swap optimal choices |
|---|---:|---:|---:|---:|
| Launch | 1,019 | 1,006 | 0.512 | 0.050 |
| Pulse time | 1,017 | 858 | 0.663 | 0.307 |
| Goal | 1,017 | 1,017 | 0.481 | <0.001 |

Blind ceilings maximize the average utility of each pair with a single common choice. Swaps apply the other member's best choice in both directions. They quantify dependence on commands and timing. Because the inputs determine the distribution of hidden states, a direct network might still learn a successful mapping. Only a matched empirical comparison can establish which approach works better.

## Objective changes versus transfer to other tasks

Two additional probes reuse the same recorded branches. Protection rewards keeping orange within 1 mm of its start at the end, weighted by exp(−0.5 × (pulse / 360 mm/s)²). Relay placement requires orange to cross the plane anywhere and rewards yellow finishing near Y = 0 with a Gaussian scale of 12 mm. They change the useful action. On unseen pairings the protection optimum is 0.783, while the precision-optimal pulse scores below 0.001 on protection. The placement optimum is 0.840, while the precision choice scores 0.027. These are simulator diagnostics with the same dynamics. They do not measure transfer by a trained model.

### Recommended next study

Use a small suite before increasing model size. Each row below tests a distinct capability. Only the first two environments exist in this comparison as local benchmarks. The other rows are proposals.

| Task family | What should transfer | Holdout |
|---|---|---|
| Original hidden puck and static cascades | Object tracking and single-action forecasts | New layouts and occlusion intervals |
| Timed interventions | Composing actions without a state reveal | New launch–time pairs and a withheld objective |
| Branching collisions with obstacles or rails | Identifying which object is hit next | Unseen routes and contact orders |
| Multi-step pushing with friction and rotation | Persistent object state across several actions | New shapes, friction ranges and horizons |
| A separate control environment with a different transition rule | Generalization beyond disk physics | Entire environment held out, with zero-shot and fixed-budget adaptation reported separately |

Start with compatible state and action interfaces. Share an object-based transition model, keep small adapters for incompatible sensors and controls, and supply the goal to a common scoring interface. Compare pooled and single-task training at equal total transitions and also equal examples per task. Balance the families, keep tasks disjoint across held-out evaluations, and publish per-task outcomes, the worst regression, average normalized regret and time per menu. Where a goal is new, give the same explicit goal rule to **both** trajectory predictors. A classifier trained only on one reward cannot fairly be asked to infer a new reward from its name.

For the mechanism comparison, include a direct utility model, a parallel predictor of the intermediate state and all outcomes, and a recurrent model that predicts the state once and branches from it. Give the two trajectory models identical supervision and access to shared prefix computation, the same initial observations, paired seeds, parameter and compute controls. Never expose true intermediate state at inference except in a labeled diagnostic. Compare against an oracle-state version, state swaps and feedback removal. Measure cost as the candidate menu grows. Aggregate paired differences within layout before bootstrapping. A narrow win on this table is a reason to replicate, not a generality claim.

## Files and verification

The local build lives under `runs/intervention-v1`. Use [Decisions](../../../afterimage_wm/build_intervention.py) with the train or dev folder to load only public data. Index order is layout, combination, goal. The separate truth file stores pre-pulse XY and physical velocities, before/after contact pairs and times relative to each interval, final XY, crossing Y, utilities and hits. Contact codes enumerate unordered pairs of disks in lexicographic order from zero, with −1 padding. The post-pulse arrays share the first three axes [layout, combination, launch error] and add the pulse axis. Utility and hit arrays use [layout, combination, goal, pulse].

Save expected precision with `Decisions.save(path, values)` in [seed, decision, pulse] order. Keep paired seeds in identical order. [The scorer](../../../afterimage_wm/score_intervention.py) validates public hashes, shapes, finite values and ranges. It reports 10,000 layout bootstrap draws for the average paired effect and separate seed effects. It cannot enforce information boundaries against a caller reading the private archives.

The independent scalar solver verified 948 training and 1,908 development branches, including contact order and timing, pre-pulse state, final positions and crossing coordinates. Seven tests cover uninterrupted motion, branch isolation, independent dynamics, reflection, balanced factor graphs, expectation before selection and the data/scoring boundary. The cutaway is deliberately privileged and uses nominal launch states. The response curves include all three errors.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'runs/intervention-reproduction'
& $py -B -m afterimage_wm.build_intervention --out $out
& $py -B -m afterimage_wm.audit_intervention --root $out
& $py -B -m afterimage_wm.check_intervention --root $out
& $py -B -m unittest discover -s tests -p 'test_gate_intervention.py'
```
