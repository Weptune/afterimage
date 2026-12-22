# Cross-engine proposal benchmark

[Frozen selector study](selection.md) traces missed solutions through the scorer and tests whether predicted physical outcomes improve the final five checks. [Inspect the missed trajectories](selection-results.html).

[Diversity-aware launch generation](diversity.md) tests whether penalizing similar commands improves success and verified solves per second over analytic intercepts. [Compare the full sets and shortlists](diversity-results.html).

[Learned launch generation with frozen scoring](generator.md) compares learned corrections with uncorrected intercepts and the previous guided search. [Inspect the verified launches](generator-results.html).

[Follow-up on retained probes and frozen guided search](guided.md) measures time to the first verified solution using fresh placements on the same imported meshes.

[Training on missed launches](miss.md) evaluates the fine-tuned scorer and four controls on 23 imported meshes. [Explore the five methods by world and objective](miss-results.html).

**RTX 3050 laptop study.** [Explore the results offline](results.html) by world, engine, objective and run seed. See the [frozen manifest](manifest.json), [training log](training.json), [evaluation](evaluation.json), [development results](development.json) and [source](../../../sandbox/pilot/transfer/).

## Held-out results

**Training reduced verified solve rates in both directions.** Cross-engine, same-engine and mixed training each finished below the untrained proposal planner in every panel. Guided physics solved the most requests and beat all proposal models on mean time in every panel. The browser retains its existing defaults.

Across 936 requests, three seeds and six methods, all 5,050 submitted winners from 16,848 searches passed independent native replay. The counts below include repeated seeds. Cross uses only the other simulator's training data. Same uses only the target simulator. The untrained model already has a physical prior computed from its probes.

| Target | Trials per method | Untrained | Cross | Same | Mixed | Uniform | Guided | Cross minus untrained in percentage points (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Procedural MuJoCo | 432 | 54 | 27 | 29 | 33 | 87 | 294 | −6.25 (−10.42 to −2.55) |
| Procedural Rapier | 432 | 53 | 28 | 24 | 28 | 128 | 324 | −5.79 (−10.42 to −2.08) |
| Imported surface MuJoCo | 648 | 155 | 75 | 101 | 95 | 262 | 468 | −12.35 (−16.20 to −8.64) |
| Imported surface Rapier | 648 | 206 | 129 | 136 | 159 | 326 | 492 | −11.88 (−16.82 to −6.94) |
| Full meshes Rapier | 648 | 204 | 135 | 125 | 154 | 281 | 438 | −10.65 (−13.89 to −7.41) |

On full meshes the MuJoCo-trained model gained 22 trials over initialization and lost 91. It averaged 134.06 ms per request and 1.55 solves per second. Guided physics averaged 102.99 ms and 6.56 solves per second. Uniform search averaged 102.58 ms and 4.23 solves per second. Times include warm local process communication, so this comparison measures the current implementation. The [shortlist breakdown](selection.json) also records action pass counts, aim, speed and successes by check position.

The full-mesh geometry check replaced the imported scene with a flat slab. Of 3,456 uniform actions, 2,217 shifted endpoint by more than 5 cm and 155 changed success status. Of the 438 guided winners, 141 failed on the slab. Many solutions work without the detailed geometry. These are one-second moving-sphere launches and give limited evidence about other user tasks.

## What happens if successful probes count?

The original proposal and uniform methods use seven simulations to measure local physics and only accept a plan from the subsequent 16 checks. The [separate probe audit](probes.json) rebuilt the seven probes and independently replayed the first passing one per request. The following counts accept either that probe or a successful shortlist action, with each trial counted once. This post-hoc calculation changes the return rule. It leaves all official results intact and provides no new timing measurements.

| Target | Probe alone, unique requests | Untrained with probes | Cross with probes | Same with probes | Mixed with probes | Uniform with probes | Guided as run |
|---|---:|---:|---:|---:|---:|---:|---:|
| Procedural MuJoCo | 31/144 | 123 | 109 | 112 | 113 | 141 | 294 |
| Procedural Rapier | 55/144 | 177 | 171 | 170 | 168 | 205 | 324 |
| Imported surface MuJoCo | 70/216 | 263 | 241 | 253 | 248 | 344 | 468 |
| Imported surface Rapier | 110/216 | 362 | 361 | 358 | 367 | 447 | 492 |
| Full meshes Rapier | 108/216 | 343 | 338 | 336 | 340 | 387 | 438 |

On full meshes, probes alone solve 324 of 648 trials across seeds. The MuJoCo-trained shortlist adds just 14 more. Uniform sampling adds 63. Retaining successful probes recovers 203 discarded wins for the transferred model and substantially narrows the gap to initialization. Any follow-up should give every method access to its own successful probes and measure how many *additional* requests the shortlist solves.

## Training and selection

Each of the three sources used the same 384 requests and 32 fixed teacher actions per request. Mixed took one simulator per request, 192 requests each. MuJoCo had 440 positive labels, Rapier 651 and mixed 545–546 of 12,288. All runs started from the same initial weights (seed 7759). Seeds 12071, 22147 and 33113 varied batch order and latent draws and also determined the mixed assignment. They are repetitions under a common initialization.

Each fit ran 24 epochs with batches of 32, 288 AdamW updates, cosine learning rate decay from 0.001 to 0.00005, gradient clipping at 1 and 128 sampled proposals per request. We summed imitation, forecast and binary success losses. The batched implementation checks agreement against the original loss before and after each fit. Nine fits including validation proposal generation took 56.85 seconds. Peak PyTorch allocation was 74.8 MiB. Native validation and selection took another 25.30 seconds.

We evaluated epochs 6, 12, 18 and 24 on 48 source validation requests per run. Most native solves won, then lowest validation loss, then earliest epoch. Eight runs selected epoch 6. MuJoCo seed 12071 selected epoch 12. Across the nine runs validation loss decreased every time, yet total validation solves fell from 32 at epoch 6 to 8 at epoch 24. All nine choices were frozen before opening the test panel. These checkpoints are experimental and do not replace the browser planner.

## Which component hurts planning?

These are **post-selection validation diagnostics** on the eight validation layouts. They did not select or modify any weights. The same layouts were used for checkpoint selection, so use the held-out results for generalization claims.

The [component swap](swap.json) uses the opposite engine's checkpoint. For each generator, both scorers see exactly the same 4,096 actions. Both use the same diversity rule and 16 native checks. Changing the generator keeps the same latent draws. Every winning action passed replay.

| Validation target | Initial generator and scorer | Only scorer trained | Only generator trained | Both trained |
|---|---:|---:|---:|---:|
| MuJoCo | 10/144 | 11/144 | 7/144 | 9/144 |
| Rapier | 32/144 | 17/144 | 29/144 | 14/144 |

On Rapier, the learned scorer lost 15 solves with either generator. The generator lost three with either scorer. MuJoCo had very few solves and no comparable scoring penalty in this check. There is no basis for assigning every transfer loss to the scorer.

The [fixed-action check](ranking.json) scores the same 32 recorded validation launches per request without generating new ones. On Rapier, 36 of 48 requests had a passing action. The initial model found one in its top four on 12 requests, versus 8.3 on average for MuJoCo-trained scorers. On MuJoCo the comparable counts were 9 versus 6.3 with 26 solvable requests. These labels come from a different action distribution than the full proposal bank.

## What would count as transfer?

For each target engine, compare the source-only checkpoint with the identical untrained proposal architecture on the same target requests, seed by seed. Measure the change in verified success first, then elapsed time. Repeat with the engines reversed. Use the target-only checkpoint to measure how much of the in-engine gain transfers. Use the mixed checkpoint to ask if spending half the labels on each simulator helps. Compare against conventional guided search separately to judge usefulness.

| Target | Cross-engine model | In-engine control | Additional controls |
|---|---|---|---|
| Rapier | MuJoCo only | Rapier only | Mixed, initial, uniform, guided |
| MuJoCo | Rapier only | MuJoCo only | Mixed, initial, uniform, guided |
| Rapier original triangles | MuJoCo only | Rapier only | Mixed, initial, uniform, guided |

The primary comparison is the change in solve rate on the **paired procedural holdout** for each direction. The same contrast on the **paired imported holdout** measures transfer to new layouts. The full triangle panel checks how the result carries over to Rapier's actual mesh representation. Report all three separately. A positive mean with a paired 95% interval that includes zero is inconclusive. A gain on just one engine is directional evidence. Intervals are descriptive and do not correct for multiple comparisons.

Success and latency differences are grouped by original world, using 5,000 bootstrap samples that retain both placements, movement signs, tasks and all seeds together. The [analysis](../../../sandbox/pilot/transfer/report.py) reports gains and losses in matched pairs, differences in percentage points and milliseconds, seed and task breakdowns, success at intermediate budgets and verified solves per second. With only two preview worlds we omit preview intervals.

## Frozen panels

| Split | World IDs | Requests per engine | Access |
|---|---:|---:|---|
| Training | 64 | 384 | Source-specific labels |
| Validation | 8 | 48 | Source-specific selection |
| Paired procedural test | 24 | 144 | After freezing all checkpoints |
| Imported preview | 2 | 24 | Integration and baseline checks only |
| Imported test | 18 | 216 | After freezing all checkpoints |

Each procedural world has one layout, two opposite target velocities and three objectives. Imported worlds have two newly sampled starts, each with both signs and all objectives. The test matrix contains 936 target requests per method and seed, including 216 additional trials on full Rapier meshes. There are 42 independent held-out world IDs. Multiple starts and seed repetitions are related observations.

The [panel builder](../../../sandbox/pilot/transfer/panel.mjs) checks source files against the [Godot and three.js list](../../../sandbox/pilot/unfamiliar/sources.json) and the [second import list](../afterimage-fresh-delivery/sources.json). It rejects repeated geometry digests and split overlap. The geometry was used by earlier Afterimage experiments. It is unfamiliar to all three training sets. New placement seeds use no action outcomes. Terraces and Lounge are preview-only. The remaining 18 files never supply training or selection labels. Two previously unsupported compressed scenes are excluded at the source list.

For the paired import comparison, both simulators load the same local 6 m × 6 m collision surface derived from downward rays on the imported mesh. It uses a 15 × 15 grid, height quantization of 5 cm, a clearance adjustment around the initial spheres, and merged box strips. This approximation discards overhangs and some thin features. The separate Rapier panel uses the original scaled static triangles and the same initial balls. Comparing arbitrary concave triangle worlds with a single MuJoCo convex hull would change the task.

## Matched tasks and costs

Both engines receive one bounded initial velocity for a 17 cm radius, 1 kg sphere, a moving target sphere, a one-second horizon at 120 Hz, identical starting coordinates and gravity, and the same speed, heading and vertical speed bounds. Goals require touching the moving target, finishing within 65 cm of its center, or touching it and seeing it displaced by at least 60 cm. The last goal does not establish that the launch caused all the displacement. Contact comes from the target simulator. Rapier uses its native CCD and damping. MuJoCo uses native contacts and an approximate conversion from restitution to a damping ratio. Physical outcomes are allowed to differ.

All learned and initial arms see seven public target-engine probes, generate 4,096 candidates and test 16. Uniform uses the same seven probes and 16 random launches. Guided physics spends all 23 simulations on its adaptive search. One replay is reserved for the first passing action. A mismatch aborts the run. No failed execution is returned to the planner. The study runs all trials even after an early success, so intermediate budget curves describe the recorded ordering. Reported times are warm full-budget wall times with probes, local communication, scoring and replay. They exclude world loading and model startup. Compare times within the same target backend because the MuJoCo runner crosses a process boundary.

## Development checks on the RTX 3050 laptop

| Target | Requests | Untrained proposals | Uniform | Guided physics |
|---|---:|---:|---:|---:|
| Procedural MuJoCo | 48 | 2 | 8 | 31 |
| Procedural Rapier | 48 | 9 | 17 | 40 |
| Imported surface, MuJoCo | 24 | 5 | 5 | 19 |
| Imported surface, Rapier | 24 | 6 | 7 | 20 |
| Original triangles, Rapier | 24 | 3 | 8 | 20 |

All 9,240 development actions across 504 searches matched on replay. The two engines agreed on 362 successful and 11,559 unsuccessful training launches. Another 78 succeeded only in MuJoCo and 289 only in Rapier. Failures and requests with no successful teacher action remain in the dataset.

As a geometry check, we replaced the preview meshes with a flat slab after sealing decisions. On the full triangle panel, 272/384 uniform launches shifted by more than 5 cm and 13/384 changed pass status. Only 3/20 guided winners failed on the flat slab. Some goals depend weakly on local geometry. A high solve rate alone cannot establish detailed mesh understanding. The study covers moving-sphere launch planning and does not test transfer to articulated motor tasks or raw video.

## Reproduction

From `sandbox`, use the [project environment](../../../sandbox/README.md). The caches are local under `test-output/transfer`. The checked-in results contain counts, decisions aggregated by method, hashes and timing summaries.

1. `npm run assets:transfer` restores the pinned mesh caches if needed.
2. `npm run build:transfer` verifies the manifest, generates train and validation labels in both simulators and checks the dataset and synthetic statistics. It does not fit a model.
3. `npm run benchmark:transfer` runs development methods, replays actions and replaces the development summary. `npm run check:transfer` checks the saved local run without reranking.
4. `npm run train:transfer` fits all nine models on CUDA and replaces local checkpoints after source validation. Skip this step if the frozen checkpoints are already present.
5. `npm run evaluate:transfer` checks all nine before any held-out rollout, evaluates, replays every winner and writes the report. After interruption, `npm run evaluate:transfer -- --resume` reuses complete world logs with matching manifest, runtime and weights.
6. `npm run verify:transfer` audits the local evaluation, checks its summary against the recorded results and regenerates the post-selection diagnostics and offline viewer. This requires the caches, assets and checkpoints. The HTML itself opens without any of them.

The [dataset API](../../../sandbox/pilot/transfer/dataset.py) exposes only train and validation. It keeps probe inputs, teacher commands, labels and weight lineage separate.

Local checkpoints are plain state dictionaries at `artifacts/cross-engine/{source}-{seed}.pt` with JSON sidecars recording training provenance, selected epoch and weight digest. The evaluator rejects missing, duplicate, unchanged, incorrectly shaped or nonfinite weights and mismatched metadata. The audit checks the selection rule, step counts, label counts and weight hashes against the training and evaluation records.
