# Afterimage · Transfer suite

[Explore all ten environments](explore.html) · [Simulation audit and controls](audit.json) · [Seeds and SHA-256 checksums](manifest.json) · [Previous intervention study](../afterimage-wm-intervention/README.md)

**Status.** The generator, split loaders, forecast scorer and simulator checks are ready. No training or learned-model evaluation took place. The local data directory is `runs/transfer-suite-locked`. The earlier `runs/transfer-suite-v1` was a pilot with different objectives. Use the locked build.

## What transfers?

A predictor sees the initial object states, scene properties, the 25 candidate velocity changes and their timing. It forecasts all 25 one-second trajectories **once**, before the goal is supplied. The evaluator then asks up to ten questions about those same predictions. For each question it chooses the highest-scoring predicted action and looks up that action's actual simulator utility.

This separates four questions. Can a fixed predictor handle new layouts in familiar environments? Can its forecasts support a new objective? Do its dynamics predictions transfer to a different environment? What happens when both change together? The trajectory data also supports a direct comparison of one-pass and recurrent models under the same scoring rule.

| Partition | Environments | Objectives | Layouts per environment | Candidate paths | Decisions |
|---|---:|---:|---:|---:|---:|
| Training data | 6 | 2 | 128 | 19,200 | 3,072 |
| Development | 6 | 2 | 32 | 4,800 | 768 |
| Transfer probe | 10 | 5 | 64 | 16,000 | 6,400 |
| Total | | | 1,600 layouts | 40,000 | 10,240 |

All 50 environment–objective combinations occur in the probe. Each layout has two goal parameter sets. All candidates and queries stay with their layout. No scenes were filtered by reward. The training iterator only accepts source environments. The held-out task labels and speed requests are absent from training and development. Inputs, goals and truth are separate files. The code checks hashes and the forecast scorer rejects mismatched input fingerprints, shapes and seed ordering. These are experimental controls, not security boundaries.

## Physical environments

| Environment | Split | What changes |
|---|---|---|
| Hidden interception | Source | A moving target disappears before a delayed cue launch. Initial state remains available. |
| Contact cascade | Source | A cue transfers momentum through two relays to a target. |
| Timed relay | Source | A pulse changes a relay's motion while the chain is evolving under cover. |
| Bank shot | Source | Rails and a movable-layout barrier create alternate collision routes. |
| Block rotation | Source | Off-center impacts move and rotate a frictional rectangle. Its scored point sits away from the center. |
| Projectile bounce | Source | Gravity, impact angle and restitution affect a landing and bounce. |
| Peg field | Held out | A new arrangement of five fixed disks between rails tests familiar contact laws on unfamiliar routes. |
| Elastic tether | Held out | A damped spring pulls the body toward a fixed anchor. |
| Pendulum | Held out | A pin joint constrains the moving mass under gravity. |
| Magnetic field | Held out | A separate exact integrator rotates velocity at a specified signed rate, preserving speed. |

Nine environments use Pymunk 7.4.0. The field uses an analytic solution. These are new standardized object-state tasks based on earlier project ideas. Earlier MuJoCo, Cascade and intervention results do not carry over. This suite tests planar dynamics with a single velocity change, not RGB perception, an embodied continuous controller or real-world generality. The hidden examples use state masks and an earlier observation. They permit a direct model to use both observations.

The peg field tests recombination. The last three worlds introduce physical mechanisms absent from the training data. Their anchor and force parameters are provided, but experience on the six source worlds alone cannot identify a new force law uniquely. Report these stress tests separately. A future few-shot study should give every method the same independent support examples, keep test scenes disjoint and report adaptation separately from zero-shot performance.

## Objectives

Each layout has two reference commands sampled independently of the jittered menu. Their resulting marker coordinates at 0.60 and 1.00 s, with 24 mm Gaussian jitter, define a waypoint and a destination. Neither demonstration, its command nor any goal is an input to the motion predictor. Some goals may be beyond the menu's reach. The score compares with the best available menu action. Let G(d,s) = exp(−0.5 × (d/s)²), with distances in metres.

| Objective | Availability | Utility |
|---|---|---|
| Place | Familiar | G(distance to destination at 1 s, 0.105) |
| Rendezvous | Familiar | G(distance to waypoint at 0.60 s, 0.080) |
| Handoff | Held out | 48% waypoint visit and 52% G(terminal speed error, 0.21). The desired speeds are 0.22 and 0.91 m/s. |
| Clearance | Held out | 80% avoidance of a protected destination over 0.60–1.00 s and 20% low impulse cost |
| Depart | Held out | 45% waypoint visit and 55% accuracy of ending 27 cm from the waypoint |

A visit scores the closest sample in 0.35–0.70 s at scale 0.105 m. Handoff measures marker speed over the last 150 ms. See [the shared reward functions](../../../afterimage_wm/suite_tasks.py) for exact definitions. Goals are explicit scoring programs. This tests whether frozen predicted motion can be reused for a new objective. It does not test inference of an unspecified human preference.

## Did the audit find meaningful variation?

A pilot showed that some proposed goals were nearly solved by always choosing one of the two familiar optimal actions. We revised the goals, then used fresh layouts to audit the locked build. Even granting a policy hindsight to choose the better of those two familiar actions for each new objective, it lost more than 0.05 utility on **2,636 of 3,840** new-goal decisions.

| New objective | Mean loss from reusing familiar picks | Decisions losing over 0.05 / 1,280 |
|---|---:|---:|
| Handoff | 0.114 | 657 |
| Clearance | 0.555 | 1,248 |
| Depart | 0.149 | 731 |

There were 44 flat decisions among the 6,400 probe decisions, defined by a utility span below 0.05. We retained them. The peg field produced 77 distinct contact sets across its menus. These counts describe task variation. They do not show that a learned rollout will beat direct prediction.

### No-training controls

The independent-motion control moves each body under gravity and drag, ignoring interactions and special forces. The source-physics control has exact access to the contact simulator but omits the spring, pin constraint and magnetic field. It deliberately has an advantage on the familiar laws. No controller is fitted. Higher utility is better within each row.

| Environments / objectives | Random choice | Independent motion | Exact source physics | Best available |
|---|---:|---:|---:|---:|
| Familiar / familiar | 0.305 | 0.350 | 0.855 | 0.855 |
| Familiar / new | 0.458 | 0.529 | 0.805 | 0.805 |
| New / familiar | 0.142 | 0.252 | 0.372 | 0.698 |
| New / new | 0.358 | 0.517 | 0.599 | 0.785 |

Exact source physics also solved the peg field. Removing unfamiliar laws cost 0.346 utility on the tether, 0.291 on the pendulum and 0.332 on the magnetic field, averaging the five objectives. This positive control verifies that a model can fail the new-physics test while still solving familiar dynamics under new goals.

The audit verified 66 archive hashes, recomputed labels for all partitions, checked independent layout keys and shared pre-action prefixes, and replayed 264 paths and their contact logs exactly. Ten automated tests include independent analytic checks for projectile and field motion, the pendulum length constraint, hidden-state boundaries, action permutation, held-out partitions and a multi-seed end-to-end oracle check.

## How to compare models fairly

1. Use only `training_rows(ROOT)` for fitting and `dev` for method selection. Compare a shared one-pass trajectory predictor and a recurrent predictor with equal observations, targets, capacity and optimization budgets. Use paired seeds. Give both access to branch batching. Include single-environment training for the familiar-world comparisons, controlling both total examples and examples per environment.
2. Lock preprocessing, model hashes, objective formulas, seed order and the evaluation plan before a fresh test draw. The probe has already been inspected. Keep all test results out of model selection. The test-only generator creates 256 new layouts per world in a separate root. No final evaluation draw has been retained.
3. Give each predictor only the observation reader. Save physical forecasts for all candidates before loading goal coordinates. The scorer applies the same reward functions to both predictors. Check marker error separately so a good decision cannot hide bad dynamics. A direct reward-only policy requires an explicit objective interface and should be reported separately.
4. Report every world and objective, then the four balanced averages. Regret is best available utility minus achieved utility. Normalized regret divides each world–objective mean regret by its mean best-minus-random gap before averaging. Zero matches the oracle, one matches uniform random choice. Smaller is better. Raw utility differences between unlike objectives can reflect reward scale. Compare matched policies within each cell.
5. The paired scorer averages seed differences within layouts and draws 10,000 bootstrap replicates, resampling entire layouts inside each fixed world and reusing the same sample across objectives. Intervals capture layout variability conditional on those models and environments. They do not estimate generalization to all possible physical worlds.

## Implementation and reproduction

- [World definitions](../../../afterimage_wm/suite_worlds.py) use eight padded body slots. Each row contains X, Y, VX, VY, angle, angular velocity, radius or width, height, mass, elasticity and friction. Height zero denotes a circle, mass zero a static body and width zero padding.
- [Dataset interface](../../../afterimage_wm/build_suite.py) supplies the initial rows, visibility mask and masked current state, 25 velocity-change commands, sample times and physical parameters. The scene vector contains gravity Y, damping, controlled body, impulse frame, marker offset XY, anchor XY, rest length, spring stiffness, spring damping, pin flag and field angular rate. Time runs in 50 ms intervals with 12 integration steps each. Contacts are packed as a bit per unordered pair in lexicographic order.
- [Forecast scorer](../../../afterimage_wm/score_suite.py) expects one file per world, written by `Observations(folder).save(file, paths, seeds)`. Path axes are [seed, layout, action, time, body, state] ending in [25, 20, 8, 6]. State channels are XY, velocity XY, orientation and angular velocity. At ties the scorer prefers the smallest velocity change, then lower X and Y components.
- [Audit code](../../../afterimage_wm/audit_suite.py) writes checks and control forecasts. The [explorer](explore.html) shows recorded probe data, deliberately choosing one layout per environment for a large difference between placement and clearance. The full probe remains in the statistics.

Run from the project root using the existing environment with NumPy 1.26.4 and Pymunk 7.4.0. The example below uses an empty reproduction directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'runs/transfer-suite-reproduction'
& $py -B -m afterimage_wm.build_suite --out $out
& $py -B -m afterimage_wm.audit_suite --root $out
& $py -B -m afterimage_wm.score_suite "$out/controls/known_physics" --baseline "$out/controls/independent" --root $out
& $py -B -m unittest discover -s tests -p 'test_gate_suite.py'
```
