# Delivery v2

**Can a planner choose two impulses from the final destination alone?** In 47 tasks across ten imported worlds, a moving ball must finish inside a sphere of radius 14 cm at 1.2 seconds. Only the other ball is controllable. The planner sees both initial states, the collision mesh, physical parameters, the legal schedules and one final region. It gets no setup position, intermediate goal, action timing recommendation, solver trace or witness.

[Panel and solver lock](manifest.json) · [Development controls](dev-controls.json) · [Counterfactuals](ablation.json) · [Earlier panel](../README.md) · [Physics changes](../ACCURACY.md)

## Verified panel

| Split | Worlds | Starts tried | Starts retained | Tasks | Matched pairs | Robust plans |
|---|---:|---:|---:|---:|---:|---:|
| Development | 6 | 24 | 17 | 28 | 11 | 31 |
| Held out from planner evaluation | 4 | 16 | 11 | 19 | 8 | 20 |
| Combined | 10 | 40 | 28 | 47 | 19 | 51 |

A pair contributes two tasks with identical initial conditions and non-overlapping destinations. The sets of winning first commands are disjoint, including both timing and direction/strength. A goal-blind deterministic top choice must fail at least one member. The other nine tasks have no matched partner. Group comparisons by source world and shared start. Hall has only one task.

Every task has at least one **identical schedule** reaching its goal under the corrected Rapier solver at 120, 240 and 480 Hz. Of 52 schedule/goal combinations successful at 120 Hz, 51 pass all three rates. Forty-three tasks have a unique robust solution, four have two. The worst accepted endpoint lies 11.26 cm from the center. The largest pairwise shift across rates is 7.62 cm. These results measure numerical consistency for this engine and action menu. They do not establish accuracy against a real physical setup, robustness to sensor noise or generalization by a learned planner.

The [source split](../sources.json) and four distinct initial layouts per source come from v1. We take indices 0, 3, 4 and 7 in each world's motion panel, alternating the velocity sign. This retains the original starts' selection bias toward feasible moving interceptions. We discard the old goal coordinates and labels during goal construction. Test geometry is used for feasibility, counterfactual certification and integrity checks only. No ranker is evaluated there by default. Treat these as public evaluation files and keep all ten worlds out of future training.

## Action space and shortcuts

* Choose zero, one or two additive horizontal impulses at 0, 0.30, 0.45 or 0.60 s, at most one per slot. Each slot offers 2.5 N·s at twelve headings plus 1.5 or 5 N·s at six headings each. All 127 original schedules are included in the 3,553 options. All six time pairs occur among winners. None of the original 127 schedules solves a retained task across rates. This is a property of selected tasks, not a fair estimate of the benefit of expansion on arbitrary goals.
* Every rate must reject the passive trajectory, 96 singles, 720 collinear doubles including braking, and all 1,200 same-time combinations with repetition. The combinations include stronger single pushes than the legal singles. For every winning plan we also try spending its vector sum once at all 73 ticks from 0 through 0.6 s, including times outside the ordinary menu.
* Both commands must matter in order and time. For each winner all five other slot pairs with the same ordered impulses and all six slot pairs with reversed impulses must fail at each rate. Shortcut misses must finish at least 16.5 cm from the center. No shortcut is supplied to the planner.
* Before the second command, the controlled ball must have moved at least 20 cm relative to passive evolution. The earliest cue–target contact must occur after the second command and at least 100 ms before the deadline. The minimum observed setup displacement was 34.79 cm. The destination must be at least 40 cm from passive flight at each rate. A downward query must find an imported surface within 60 cm below the goal and each winning endpoint, excluding free-fall goals off the map.
* This establishes a **two-stage open-loop maneuver** in the specified finite action space. The first impulse sets up the second, which redirects the ball for the transfer. A planner can commit to both commands before execution. The benchmark does not require closed-loop replanning, and cannot rule out every possible continuous one-shot force.

## Construction and scoring

[Collect](collect.mjs) uses the corrected [CurrentArena](../physics.mjs) on whole imported colliders with no added floor. A 2,017-schedule pass and a stronger second pass reuse identical trials. The earlier menu alone yielded few large displacements. V2 uses smaller goal volumes than v1 (14 cm vs 26 cm) and a 40 cm minimum passive displacement of the goal center (previously 76 cm). Comparing raw solve fractions across versions would be misleading.

Every legal plan is simulated at 120 Hz. All shortcut controls run at all three rates. At finer rates a turn can be skipped if the 120 Hz endpoint moved less than 25 cm from passive flight. By the triangle inequality, reaching any eligible region requires at least 26 cm of displacement at 120 Hz. The [certifier](certify.mjs) explicitly simulates omitted timing and order controls as needed. The resulting robust winner set is exhaustive within the menu.

Candidate centers come from the mean of three endpoints rounded to a 10 cm grid. All robust winners for a retained goal must finish at least 2.5 cm inside the boundary and stay within an 8 cm pairwise spread across rates. Goals are considered by decreasing shortcut clearance, then passive separation and coordinates. We prefer a matched pair, otherwise keep the first certified goal. Twelve starts produced no retained goal. Feasibility is deliberately selected. An unsolved upload should never be counted as a solve by analogy with this benchmark.

[Independent checks](test.mjs) reconstruct the winner set, validate controls and repeat all accepted schedules in new arenas in reverse order at all three rates. The manifest fixes solver and data hashes. Rankers receive cloned public inputs and must commit a unique, ordered list of 64–3,553 schedule indices before scoring. A solve at K means that at least one schedule in the first K succeeds at every rate. Mixing different schedules across rates earns no credit.

## Development results

| Analytic ranker | Top 1 | Top 7 | Top 16 | Top 64 | Both goals at 64 |
|---|---:|---:|---:|---:|---:|
| Ignore initial target velocity | 0/28 | 1/28 | 1/28 | 4/28 | 1/11 |
| Use initial target velocity | 1/28 | 2/28 | 5/28 | 14/28 | 5/11 |

These controls approximate horizontal collision and coasting. No training or simulator feedback is used for ranking. Reversing only the initial target velocity eliminated every original robust solution in all 47 tasks. Replacing the import with a level plane at cue support height eliminated every original robust solution in 15/47 tasks. In 32 tasks at least one still worked. The [counterfactual audit](ablate.mjs) does not replan. Report motion and geometry sensitivity separately.

## Reproduce locally

From `sandbox`, first populate the original pinned cache following the [v1 instructions](../README.md#reproduce). With that cache present, run the following commands.

```powershell
npm.cmd run benchmark:delivery
node pilot/unfamiliar/delivery-v2/ablate.mjs
```

The first command collects the traces, builds the tasks, checks the manifest, runs development controls and exports the [interactive development replay](../../../test-output/unfamiliar/delivery-v2/review.html). It uses local CPU workers, with no GPU or model required. The full initial build takes minutes. Run `npm.cmd run check:delivery` to verify existing caches. Run `node pilot/unfamiliar/delivery-v2/collect.mjs --verify-sample` to regenerate and compare a development start without overwriting its traces.

A custom ES module can export `rank({state,goal,actions})` and run via `node pilot/unfamiliar/delivery-v2/evaluate.mjs ./my-ranker.mjs`. Use `--test` only after freezing the implementation. The private answer caches under `test-output/unfamiliar/delivery-v2/` are separated from the ranker interface, with no security sandbox for arbitrary code. The replay viewer intentionally exposes one solution per development goal and belongs outside the ranking pipeline.

