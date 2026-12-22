# Afterimage generalization benchmark

[GPU screening and native verification](batched-futures.md) · [Explore 256 recorded futures](batched-futures.html)

[Persistent scene caching](scene-cache.md) · [Compare latency by mesh](scene-cache.html)

[Frozen test on external imports](external-budget.md) · [Explore timing and accuracy by world](external-budget.html)

[Adaptive simulation budgeting](adaptive-budget.md) · [Compare simulation budgets](adaptive-budget.html)

[Goal-aware selection experiment](goal-selection.md) · [Inspect changed actions](goal-selection.html)

[Development baseline findings](development.md) · [Compare methods interactively](development.html)

[Interactive coverage](coverage.html) · [Split fingerprints](manifest.json) · [Design audit](coverage.json) · [Physical sensitivity](sensitivity.json) · [Source](../../../sandbox/pilot/general/)

**No training or final predictor evaluation has taken place.** This benchmark measures whether a scorer can select actions on unfamiliar systems after two demonstrations. It is a controlled ranking task over 12 supplied actions. It does not measure open-ended action generation, success on arbitrary videos, prompt parsing, end-to-end planning speed or real-world accuracy.

## What counts as a sample?

| Panel | Distinct worlds | Starting states | Physical episodes | Goal comparisons | Informative comparisons |
|---|---:|---:|---:|---:|---:|
| Reference | 18 | 180 | 560 | 3,040 | 2,802 |
| Development | 24 | 240 | 1,240 | 12,360 | 11,373 |
| Final | 112 | 1,120 | 5,880 | 65,660 | 60,913 |

The final set has 70 Rapier worlds and 42 MuJoCo worlds in 16 families. Each world has ten starting states and several physical variants. Its two demonstrations and 12 candidate actions are reused across objectives. The 65,660 comparisons are correlated. The number of independent world configurations is 112, with just seven instances per family. Inferences about new family types should consider how few families each group contains.

All three panels use independently seeded geometry, with no duplicate geometry fingerprints across panels. Rapier builds procedural OBJ decks through the sandbox importer. MuJoCo compiles parameterized MJCFs. No claim is made that these generated assets came from independent users. Several templates appeared in prior Afterimage experiments. Unfamiliar means absent from this benchmark's reference pool. A future study using pretrained models must separately disclose prior exposure.

Each episode starts from reset and keeps one set of physics throughout both demonstrations and the candidate menu. Rapier varies an effect's strength, including on top of another effect. MuJoCo varies a hidden payload and crosses actuator types. Across 2,940 paired final episodes, 2,710 pairs have at least one objective for which the sets of acceptable best actions are disjoint. A fixed choice cannot solve both sides of those comparisons. Six pairs show no cost change above tolerance across any goal. All remain in the design audit.

## What is held out?

[The split specification](../../../sandbox/pilot/general/protocol.py) defines all partitions before simulation. The reference pool is the only pool intended for fitting. Development uses separate extra families, mechanisms and goals. Final evaluation crosses familiar and held-out families, mechanisms and objectives. The additional Rapier composition test uses a held-out pairing of two reference effects. The final matrix contains 12 Rapier and eight MuJoCo groups, each with informative trials.

| Axis | Reference | Final additions |
|---|---|---|
| Rapier family | Chute, slalom, relay, spinner, traffic | Gate, cradle, pallet, interceptor, bridge |
| MuJoCo family | Sled, arm, spring pair, pendulum | Telescope, suspended load |
| Rapier effects | Gravity, bounce, mass, wind, drag, friction, rail, belt, drive torque, updraft | Vortex, buoyancy, magnet, governor, bungee, speed lift |
| MuJoCo actuation | Motor, position | Filtered drive |
| Objectives | Reach, travel, rise, brake, waypoint, impact | Track, intercept, detour, hold, sequence, relay |

Development additions are seesaw, fork, cart pole, tether, shear, quadratic drag, velocity actuation and five separate goals. In final evaluation, the group holding out all three axes has 3,901 informative Rapier comparisons across 35 worlds and 1,383 MuJoCo comparisons across 14 worlds. The engines cover distinct families. This is not a controlled engine swap on identical worlds.

[Rapier](../../../sandbox/pilot/general/rapier.mjs) applies one or two impulses in SI units. [MuJoCo](../../../sandbox/pilot/general/motors.py) applies normalized motor commands at ticks 0, 60 and 120, multiplied by each control limit, and resets commands to zero at tick 180. Horizons are 1.5, 3, 5 and 10 seconds. Longer horizons include passive motion. All native simulation runs at 120 Hz. Each episode repeats the last candidate from reset and checks its sampled path and contact events. This checks reproducibility at a fixed timestep. It does not establish convergence at finer timesteps.

## What enters the scorer?

The [new physical encoder](../../../afterimage_wm/gen2/physical.py) is a separate NumPy interface. Existing checkpoints and the browser planner retain their old interfaces. Each scorer receives a dictionary of numeric tensors, with no source IDs, split labels, overrides or candidate trajectories. Public actuator metadata and geometry are visible. The strength of the applied Rapier override and MuJoCo payload changes are private.

| Field | Interpretation |
|---|---|
| states | Two demonstrations × frames × moving shapes × 13. Relative-to-origin position, XYZW quaternion, linear velocity and angular velocity in right-handed Y-up axes. Pose samples include reset at 12 Hz. |
| relative | Directed pairs at each frame. Signed position and velocity differences, separation and radial speed. Positive radial speed means separating. |
| contacts and events | Per-shape onsets, releases, occupancy and first onset time per interval for surface and dynamic contacts. Exact event records carry observation index, 120 Hz tick, two geometry indices and onset flag. MuJoCo uses touching geometry pairs, Rapier uses collision events. |
| objects and moving | Physical descriptors and moving-shape indices. MuJoCo compound shapes retain rigid body membership and native shape codes. Size values follow each engine's shape conventions. |
| joints, links, tendon, drives | Rapier hinge and spherical anchors, MuJoCo links and joint axes, tendon stiffness, drive limits, gains, gear, bias and dynamics parameter. |
| surfaceVertices, surfaceTriangles, agents, fields | Procedural terrain triangles in mesh coordinates, follower controls and active acceleration fields. External diagnostic geometry remains in the verifier. |
| actions, probes, mode, times | Masked command sequences with execution times, command type and sample times. |
| goals and rules | Objective identifier and spatial parameters, plus up to two signed terms using common measurement, reduction, target and time-window codes. |

The encoder is a representation of observed state. It cannot reveal unobserved forces by construction. A model must infer their consequences from demonstrations. Positions and velocities come directly from simulation. This study does not test noisy camera tracking.

## Did the earlier blind spot change?

We used 46 fresh placements in 23 previously studied imported meshes, separate from the generated panels. Each placement has a reference, reversed target motion and a surface restitution change. Public nominal material settings and candidate commands remain identical. A parameter-free diagnostic transports the two observed trajectories using candidate velocity differences and reduces extrapolation beyond a measured surface contact. Only native replay supplies candidate labels.

| Intervention | Score vectors changed | Candidate order changed | Top choice changed | Native pass set changed |
|---|---:|---:|---:|---:|
| Reverse target motion | 46/46 | 46/46 | 38/46 | 37/46 |
| Raise surface bounce | 46/46 | 42/46 | 10/46 | 24/46 |

With target-relative motion removed, scores changed on only 24 of 46 reversals. Masking surface timing changed scores on all 138 episodes. The [diagnostic](../../../sandbox/pilot/general/diagnose.py) also checks event timing, relative positions and velocities, and action permutation. These are sensitivity checks. They establish that the information reaches a scoring function. They do not establish higher accuracy or improvement in a learned model. This external test uses a fixed final separation threshold of 0.65 m.

## Evaluating a future model

The [objective definitions](../../../sandbox/pilot/general/objectives.py) minimize native trajectory costs. Most objectives measure distances or speeds. Impact requires a direct dynamic collision and relay requires a later collision of the contacted body with a third moving body. Relay does not prove causal necessity. Goals requiring more objects are omitted on incompatible scenes. Goals are set before candidate simulation. A cost range of at most 0.01 is a tie and is omitted from ranking metrics. For continuous costs this is a tolerance in the objective's units.

[The evaluator](../../../sandbox/pilot/general/evaluate.py) reports top-one and top-three recovery, normalized regret, uniform expected regret, and the number of informative comparisons. Regret is excess cost divided by the menu cost range. These metrics measure quality within a fixed menu. Top-one can be high even if the best available action misses a real deployment threshold. Results are averaged within each world and then across worlds. For two submissions, the evaluator reports first minus second with 5,000 paired world bootstrap samples. Subgroup intervals are exploratory. The paired switch and both-correct rates count conflicting goal pairs directly.

## Local reproduction

Run from `sandbox` with Node dependencies, the repository Python environment, MuJoCo, NumPy and the [cached imported meshes](../afterimage-cross-engine/miss.md). No CUDA or training is required.

* `npm run benchmark:general` generates native traces with four workers, packages inputs and answers, checks splits, audits sensitivity and builds the dashboard. Add `-- --resume` only for interrupted generation under unchanged code.
* `npm run check:general` checks the current compressed file hashes and recorded split fingerprints, recomputes coverage and sensitivity, validates every packet and exercises the evaluator on development data.
* The generated data occupies about 1 GB in `sandbox/test-output/general-v1`. For a blind submission copy only the requested public split to an isolated directory. Keep raw traces, private costs and the seed generator outside that environment. Local files are inspectable. The manifest detects changes but cannot enforce secrecy.

For a stateless adapter, implement `predict(x)` returning one finite score per goal and candidate, shaped G × 12 with higher scores preferred. Call `predict(public_dir, predictor, dest)` in the evaluator or use the development smoke test below. Pick a new filename for each submission. A two-file evaluation accepts a second prediction file after the first.

```powershell
../.venv/Scripts/python.exe -B pilot/general/evaluate.py predict development evaluate:dry_run smoke.jsonl
../.venv/Scripts/python.exe -B pilot/general/evaluate.py evaluate development smoke.jsonl
```

The smoke test uses a fixed preference for small actions. It ignores the demonstrations. The final panel has been checked for structural coverage and label variability only. Keep model selection on development and freeze the chosen model and baselines before measuring final performance.
