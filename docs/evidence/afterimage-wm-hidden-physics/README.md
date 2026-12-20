# Afterimage · Hidden physics

[Explore the paired launches](review.html) · [Fixed controls](controls-scores.json) · [Equation library](library-scores.json) · [Audit](audit.json) · [Draw, parameter bands and hashes](manifest.json)

**The same visible problem has two different correct futures.** The benchmark gives a forecaster three one-second launches from a separate start. A new query asks for 25 trajectories. Each trajectory is reused across the five [existing objectives](../../../afterimage_wm/suite_tasks.py) and two shared goals. No weights were trained or changed. The figures below are diagnostic probes. The final test draw remains ungenerated.

Open the viewer on the default turning-force example. Launch 13 ends 46 cm apart in the two worlds. For the placement goal, the best common launch earns 0.369 averaged over both. Choosing launch 20 in A and 13 in B earns 0.537. The viewer uses row zero and its twin in each group.

## Why evidence matters

For each pair, both starts, geometry, all commands, goal coordinates and speed requests are identical. Only the recorded XY paths differ among the allowed prediction inputs. The private answer file contains the two parameter vectors, query paths and twin indices. The rows are shuffled independently of the controls and outcomes. The two variants have equal weight.

For a pair with true action payoffs A and B, a policy that cannot identify the variant is bounded by **max over actions of (A + B) / 2**. Even this oracle gets to inspect both payoff tables. A policy that can distinguish the two worlds is bounded by **(max A + max B) / 2**. The difference is the utility available from telling the worlds apart. Randomizing the common action cannot raise its expected ceiling. At each timestamp a shared trajectory prediction also incurs at least half the distance between the two true positions in mean Euclidean error.

Every one of the 1,152 probe pairs had at least one recorded clip where the two paths separated by more than 29 cm, and a query with endpoints more than 26 cm apart. In 1,143 pairs, some decision lost more than 0.05 utility when forced to use the same action. Across all 11,520 paired decisions, 5,816 cleared that threshold. Some actions never reach a wall and some objectives, particularly clearance, can often be solved the same way. All cases remain in the scores. The benchmark establishes a need for distinguishing evidence across the distribution. It does not establish that every action needs it or that all three trials are necessary.

## Probe results

The columns are mean realized utility from 0 to 1. Higher is better. Each factor within a regime counts equally. No neural models were evaluated.

| Evaluation regime | Best common action | Physics known | Nominal | Replay | Source equations | Full equation library |
|---|---:|---:|---:|---:|---:|---:|
| Familiar physics, fresh layouts | .6277 | .7005 | .5577 | .3450 | .7005 | .7005 |
| Unseen coefficient ranges | .5997 | .6916 | .4708 | .4053 | .6916 | .6916 |
| Unseen combinations | .6302 | .7084 | .5285 | .4136 | .7084 | .7084 |
| Unseen force laws | .5854 | .7024 | .4170 | .3922 | .4217 | .7024 |

- **Nominal** simulates a fixed reference puck without reading the observations. It represents an achievable baseline. The best common action is a stronger theoretical ceiling.
- **Replay** applies the [previous interpolation rule](../../../afterimage_wm/demo_memory.py) to the same three observed displacements. Wall collisions make this mapping nonlinear.
- **Source equations** infer mass and viscous drag from the first two intervals of the eastward launch. The first reflection reveals restitution. This fixed rule solves the familiar equations even outside the source ranges and combinations. It only needs one informative trial. On dry friction it scores 0.535, and on the turning force 0.309. The mean score falls from 0.422 to 0.372 with the opposite twin's evidence on these two groups.
- **Full equation library** is a deliberately privileged sufficiency check. It knows the candidate equations, their fixed constants and the simulator. It estimates coefficients from free motion, compares simulated clips to the observations and applies the best-fitting equation to the new commands. It receives no regime name, hidden coefficient or query answer. It reaches the informed ceiling to displayed precision. This demonstrates identifiability under exact observations. It is not evidence that a learner discovered an unknown force.

The source estimator already leaves essentially no utility to gain on the first three regimes. Beating replay alone would be weak evidence of a new capability. The most informative result will be performance on **each** new force law, including whether the network beats the common-action ceiling and reacts correctly when the evidence is swapped.

## What is held out

The [generator](../../../afterimage_wm/hidden_physics.py) uses a flat rectangular arena with a single disk and frictionless rails. An action is a physical impulse in N·s. Initial velocity is impulse divided by mass. This differs from the prior suite's velocity commands. The new benchmark isolates a hidden-dynamics problem in a fixed type of arena. Geometry changes across layouts. It does not test generalization to different object counts, camera images or sensor noise.

| Property | Reference | Two familiar bands | Two extreme bands |
|---|---:|---|---|
| Mass in kg | 1.00 | 0.78–0.92 and 1.18–1.40 | 0.58–0.68 and 1.60–1.85 |
| Viscous decay per second | 0.48 | 0.12–0.26 and 0.92–1.35 | 0.01–0.06 and 1.65–2.05 |
| Restitution | 0.70 | 0.28–0.46 and 0.82–0.94 | 0.05–0.15 and 0.96–0.995 |

The training and development splits vary exactly one coefficient per group. The composition group varies all three within familiar bands, with independently randomized low/high assignments. The new laws replace exponential decay with dry deceleration of 0.35–0.55 or 1.85–2.45 m/s², or add a signed turning rate of magnitude 2.0–3.7 rad/s to the familiar decay. The turning force resembles the earlier field experiment but is excluded from this benchmark's training split. The two new laws use reference mass and restitution.

Each example includes 20 samples at 20 Hz per path. Launches reset independently. The three impulses are distinct from all candidates, and the support and query starts differ by at least 4 cm. Geometry alone generates both goal sets independently of the dynamics. The hidden fields have constant placeholders. Source simulations integrate exponential drag and axis reflections in closed form. The new laws use 12 substeps per frame. Increasing to 48 changed positions by 0.042 mm on average for dry friction and 0.881 mm for turning, with 99th percentiles of 0.649 and 7.45 mm. The 12-substep generator defines the benchmark.

| Split | Pairs | Role |
|---|---:|---|
| Train | 768 | Three single-property groups, 256 pairs each |
| Development | 192 | Same support, 64 pairs per group |
| Probe | 1,152 | Nine groups, 128 pairs each |
| Future test | 2,304 planned | Nine groups, 256 pairs each, separate draw after checkpoint lock |

## Evaluation contract

1. Train only on the source training split. Use development layouts for model selection. Keep both twins together. Never provide a group name, row identity, twin index, coefficient vector, query path or reward to a forecaster. Training targets are tracked XY. The prior context encoder accepts the public shapes. Its old full-state loss needs adaptation before fitting these XY-only targets.
2. Make per-example predictions with fixed weights and no cross-example communication. The [forecast callback](../../../afterimage_wm/score_hidden.py) receives only a public dictionary and matching observed paths. Return one array per method with shape `[rows,25,20,2]` or `[seeds,rows,25,20,2]`. Use the same seed order in every group. Commit all forecasts before reading goals and labels. This local separation relies on the evaluation process honoring the interface.
3. Score realized utility minus the common-action ceiling separately for extremes, composition and new laws. Report individual factors, mean position error against the blind floor, error on the difference between twin paths, and utility with swapped demonstrations. For a deterministic per-example model, exchanging the saved twin predictions exactly implements swapping the clips. Include a genuinely demonstration-free model and the fixed baselines. A pass on held-out ranges says nothing by itself about novel laws.
4. For statistical comparisons resample whole pairs inside groups, preserving both worlds, seeds, goals, times and actions. Keep the final test for frozen models. A lock file is hashed for provenance. The local generator cannot enforce that future users keep the test private.

## Reproduction

Generated data are in `runs/hidden-physics-v1`. The [builder](../../../afterimage_wm/build_hidden.py) refuses to overwrite a populated directory. To reproduce the full pipeline use a clean checkout with that run directory absent. The [audit](../../../afterimage_wm/audit_hidden.py) can be rerun on the existing artifacts. The five tests also check analytic motion, swapped scoring and split boundaries.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m afterimage_wm.build_hidden
& $py -B -m afterimage_wm.score_hidden
& $py -B -m afterimage_wm.audit_hidden
& $py -B -m afterimage_wm.report_hidden
& $py -B -m unittest discover -s tests -p test_gate_hidden_physics.py
```

Only after the final checkpoint set is locked, use `build_hidden --test-lock <lock-file> --out <new-test-directory>` through the same Python module. Call `forecasts(test_root, output_dir, predict, split="test")` and then `score(test_root, output_dir)` in separate processes.
