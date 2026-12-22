# Can a learned launch generator recover misses?

[Explore the comparison](generator-results.html) · [Verified results](generator-evaluation.json) · [Training record](generator-training.json) · [Prior scorer study](miss.md)

## What changed on the imported worlds?

The generator found successful launches missing from the guided set. Its incremental benefit over the analytic intercepts alone remains uncertain. The 4,140 timed searches produced 3,042 winners. All passed independent replay. Compare these rows within this run. The previous study used different starting positions.

| Search method | Solved / 828 | Success | Mean ms | Verified solves/s | Late wins / 279 |
|---|---:|---:|---:|---:|---:|
| Conventional guided physics | 582 | 70.3% | 52.55 | 13.38 | Separate strategy |
| Guided, physical order | 603 | 72.8% | 54.77 | 13.30 | 54 |
| Guided, frozen scorer | 601 | 72.6% | 56.68 | 12.81 | 52 |
| Intercepts, frozen scorer | 625 | 75.5% | 56.32 | 13.40 | 76 |
| Learned generator | 631 | 76.2% | 56.29 | 13.54 | 82 |

| Generator minus comparator | Paired wins gained / lost | Success, percentage points (95% interval) | Solves/s (95% interval) |
|---|---:|---:|---:|
| Conventional guided physics | 74 / 25 | +5.92 (+3.26 to +8.45) | +0.16 (−0.53 to +0.78) |
| Guided, physical order | 52 / 24 | +3.38 (0.00 to +6.52) | +0.24 (−0.59 to +0.86) |
| Guided, frozen scorer | 45 / 15 | +3.62 (+1.21 to +6.28) | +0.73 (+0.27 to +1.41) |
| Intercepts, frozen scorer | 22 / 16 | +0.72 (−1.69 to +3.50) | +0.14 (−0.36 to +0.71) |

The generator spent slightly longer per search than conventional guided physics. More successful searches offset that cost in aggregate. The original 18 meshes showed 77.6% success and 12.47 solves/s versus 72.7% and 12.33 for conventional guidance. On the other five meshes the generator had 71.1% and 20.44 versus 61.7% and 20.88. The speed advantage was inconsistent.

## Did the learned changes find genuinely different solutions?

Of 276 unique requests, 183 succeeded before generation. The other 93 produced 279 paired trials across seeds. Of the 74 gains over conventional guidance, 56 were late wins and 18 happened before generation. On 19 trials spanning ten requests, the generator returned a verified action where none of the 96 guided refinements passed. For 17 of those trials an uncorrected intercept was also available somewhere in its full set.

Two generated actions passed where conventional guided physics, every guided refinement and all 96 raw intercepts failed. Each occurred for one seed. The [replayed distances and velocities](generator-examples.json) show how far the launched ball finished from the moving target's center after one second. The threshold was 0.65 m.

| Mesh and seed | Best conventional | Best guided refinement | Best uncorrected intercept | Selected learned launch |
|---|---:|---:|---:|---:|
| City · 12071 | 2.072 m | 2.154 m | 1.567 m | 0.436 m |
| Village · 33113 | 1.262 m | 1.286 m | 1.273 m | 0.481 m |

Across all 279 late trials, at least one launch passed in 108 guided sets, 132 raw intercept sets and 130 learned sets. The learned sets contained 4,236 passing actions versus 3,993 among raw intercepts. Learning increased the number of passing actions without increasing how often a set contained at least one. The five selected checks recovered 82 of 130 available trials versus 76 of 132 for uncorrected intercepts. These results distinguish candidate availability from selection.

On procedural validation, the three selected generators solved 192, 151 and 186 of 340 misses. The corresponding uncorrected intercepts solved 151, 104 and 148. On the imported requests the incremental gains were five, one and zero trials per seed. Contact plus displacement accounted for 40 of 49 net wins over conventional guidance. Raw intercepts matched the learned generator on that objective at 205/276. The stronger result comes from the new interception strategy. We do not have a reliable estimate of a positive effect from the learned correction alone.

## Experimental design

Each search had up to 23 native Rapier simulations and one separate replay of a passing action. Timing began after creating the scene. It covered candidate generation, communication with the local inference process, scoring, simulation and replay. Search stopped at the first verified solution. Rates divide total solves by total seconds, including failures. The offline audit, model loading, world setup and browser rendering are excluded.

We used fresh placements in 23 full triangle meshes previously evaluated in Afterimage. The meshes were held out from training and validation. They include the original 18 imports and five from the earlier V2 study. Each had two placements, two opposite directions of target motion and three goals, for 276 unique requests repeated across three paired seeds. These one-second launches test contact, proximity and contact plus displacement at 120 Hz. The moving target can contribute to its own displacement. These tests cover a narrow part of simulation and do not establish transfer to other objects or control systems.

| Method | How the final five launches are chosen |
|---|---|
| Conventional guided physics | Uses its own adaptive search over all 23 launches. |
| Guided, physical order | Ranks refinements of promising earlier launches by generation order with the diversity bonus. |
| Guided, frozen scorer | Ranks the same refinements with the previously trained scorer and diversity bonus. |
| Intercepts, frozen scorer | Ranks 96 [analytic intercepts](../../../sandbox/pilot/transfer/intercepts.mjs) aimed using the public target position, velocity, gravity and goal. |
| Learned generator | Applies learned bounded corrections to those 96 intercepts, then ranks with the identical scorer and diversity rule. |

All four refinement methods begin with the same 11 guided actions and seven probes. A passing action at either stage ends the search. The scorer sees the same seven probes for each method that uses it. The direct comparison with uncorrected intercepts isolates the effect of applying the generator. Comparing with the previous guided candidates also changes the analytic sampling strategy.

## Training

The [data builder](../../../sandbox/pilot/transfer/generator_data.mjs) reused 1,553 difficult procedural training requests where the first 18 actions had failed. New offline labels came from 128 additional intercepts per request, using a different part of the sampling sequence from the inference inputs. Among 198,784 new launches there were 29,178 positives. Combined with 8,139 earlier guided successes, this provided positive examples for 1,241 requests, including 330 with no passing guided refinement. The remaining 312 had no successful example to imitate and were excluded from the loss.

For each existing [miss scorer](miss-training.json), training reused the proposal transport and update layers, with a zeroed correction output. The [generator](../../../sandbox/pilot/transfer/generator_model.py) receives a joint speed, heading and vertical command, a control-axis indicator and frozen probe features. It learns a bounded adjustment for each axis. The [objective](../../../sandbox/pilot/transfer/generator_train.py) matches the generated and successful command sets in both directions. It weights heading errors more strongly and penalizes large changes to the original intercepts. The scorer, shared conditioning and action embedding stayed fixed. The loader checks every frozen tensor against the parent checkpoint before evaluation.

Each run optimized 17,155 parameters with 1,248 AdamW steps over 32 epochs. Learning rate decayed from 0.002 to 0.0001 with cosine scheduling. The three fits including generation of validation proposals took 47.6 seconds in total on the RTX 3050 laptop. Peak PyTorch allocation was 47.8 MiB. These figures exclude offline labeling and native validation.

We evaluated epochs 8, 16, 24 and 32 on 340 procedural validation misses, choosing most native solves, then fewest checks, then earliest epoch. Checkpoints from epochs 32, 32 and 16 were frozen before opening the test set. A separate [procedural control](generator-control.json) compares these selections with uncorrected intercepts. Validation outcomes are subject to selection bias.

## Verification and uncertainty

The [test harness](../../../sandbox/pilot/transfer/guided.mjs) rotates method order. For every late request the independent audit reconstructs the early launches, simulates all guided refinements, all raw intercepts and all three learned sets, verifies the selected trajectories and replays every submitted winner. It checks the learned commands against the original frozen scorer. Offline simulations never feed the timed planners. The [report](../../../sandbox/pilot/transfer/generator_report.py) groups all starts, objectives and seeds from each mesh together for 10,000 paired bootstrap samples. Intervals describe variability across sampled worlds, with no correction for multiple comparisons. Repeated seeds do not represent independent worlds.

## Reproduction

From `sandbox`, use the [existing transfer prerequisites](miss.md#reproduce), the original miss-scorer checkpoints and caches. The following commands keep the browser planner and earlier weights intact.

1. `npm run build:generator` generates the additional procedural labels.
2. `npm run train:generator` fits and selects three checkpoints under `artifacts/launch-generator`.
3. `npm run benchmark:generator` times the five methods, verifies the outcomes, runs the procedural control and builds the interactive report. Append `-- --resume` for an interrupted run with unchanged code.
4. `npm run check:generator` verifies the saved logs and regenerates the viewer. It does not retrain or rerun the timed test.
