# Afterimage V2 · Scaling dynamics on a 4 GB RTX 3050 Laptop GPU

**Bigger networks fit on this machine. Widening V2 alone did not improve planning on unfamiliar worlds and laws.** With one matched seed, the 107.62M model at a reduced learning rate tied the 684K model on the primary test (27/54) and trailed by two wins overall (225/294 versus 227/294). The 5.24M model gave the best validation loss in the three-seed comparison.

![Training and planning across network widths](widths.png)

## Controlled study

Each row uses three matched initializations, 3181, 6287 and 9011. Each cell is an average number of paired goals solved except where counts are shown separately. The analytic planner has no trained parameters.

| System | New worlds and laws /54 | New worlds /78 | New laws /68 | Familiar families and laws /94 | All /294 |
|---|---:|---:|---:|---:|---:|
| Analytic | 26 | 72 | 28 | 93 | 219 |
| 684K with replay selection | 26.67 | 75.67 | 29.33 | 93.33 | 225.00 |
| 5.24M with replay selection | 25.67 | 75.33 | 29.67 | 93.33 | 224.00 |
| 20.19M with replay selection | 25.33 | 75.00 | 29.00 | 93.33 | 222.67 |

| Size | Mean validation loss | Hardest, residual only | Hardest, replay by seed | Hardest, oracle | Hardest replay FDE | All replay FDE |
|---|---:|---:|---|---:|---:|---:|
| 684K | 0.193 | 23.67 | 27, 27, 26 | 29.67 | 0.6868 m | 0.2893 m |
| 5.24M | 0.158 | 22.67 | 26, 26, 25 | 28.33 | 0.6851 m | 0.2866 m |
| 20.19M | 0.189 | 21.67 | 24, 26, 26 | 28.33 | 0.6843 m | 0.2875 m |

### What changed with width?

- **Action choice.** The 5.24M system changed paired success on the hardest test by −1.85 percentage points compared with 684K (95% layout interval −5.33 to +1.09). The 20.19M change was −2.47 points (−6.00 to +0.62). These small samples show no reliable benefit from widening and do not establish that wider networks are inherently worse.
- **Physical estimates.** The 5.24M run improved validation loss for all three seeds. It also lowered average endpoint error across all test cases. On the primary test, widening to 20.19M improved the residual system's endpoint error from 0.7302 to 0.7129 m. After replay selection the gap narrowed to about 2.5 mm. The nearest action to a goal can remain wrong even when average position estimates improve.
- **Selection.** The two-system oracle did not improve with size. Even perfect identification of the more useful planner would have left roughly 26 of 54 goals unsolved at 20.19M. Discrimination of the better system by demonstration error on decisions with only one winner gave ROC AUC values of 0.639, 0.548 and 0.583 in increasing size order. These are exploratory, pooled across seeds and based on relatively few disagreements.
- **Practical decision.** Retain the small reference for planning. Keep the 5.24M network as a candidate for testing more diverse training experiences. A useful follow-up is a crossed size and data study with varied demonstration pushes, using a new test panel. The present experiment cannot determine whether data coverage, the fixed force representation, or optimization is the main bottleneck.

## Single-seed comparison including 107.62M

All rows here use initialization 3181. The large model has 104,186,346 trainable parameters. Both large runs used the same initial weights, data order and optimization budget.

| Size and peak learning rate | Validation loss | Hardest, residual only /54 | Hardest, replay /54 | Hardest, oracle /54 | All, residual only /294 | All, replay /294 |
|---|---:|---:|---:|---:|---:|---:|
| 684K, 0.0004 | 0.191 | 23 | 27 | 30 | 209 | 227 |
| 5.24M, 0.0004 | 0.187 | 23 | 26 | 29 | 210 | 226 |
| 20.19M, 0.0004 | 0.209 | 18 | 24 | 27 | 201 | 221 |
| 107.62M, 0.0004 | 1.195 | 25 | 23 | 29 | 216 | 220 |
| 107.62M, 0.00002857 | 0.231 | 19 | 27 | 30 | 198 | 225 |

The original large run plateaued early. The lower learning rate substantially improved physical validation loss and the hybrid result while hurting the learned system alone. On the primary test, the original schedule's selector lost three analytic wins and gained none. With the lower rate it gained three and lost two. Both large checkpoints still use the analytic prior and the fixed material and velocity candidates. These outcomes cannot be attributed entirely to neural physics or taken as evidence of an optimal learning rate.

## Local resource use

| System | Training peak allocated, MiB | Mean request, ms | Median, ms | p95, ms |
|---|---:|---:|---:|---:|
| Analytic | — | 102.7 | 81.7 | 291.7 |
| 684K + analytic | Archived run | 187.6 | 149.6 | 511.1 |
| 5.24M + analytic | 125 | 186.1 | 155.3 | 491.0 |
| 20.19M + analytic | 361 | 194.9 | 160.5 | 505.3 |
| 107.62M + analytic | 1,698 | 227.7 | 207.3 | 557.3 |

These are current, unoptimized measurements. Both branches independently run calibration before choosing a forecast. The original 107.62M schedule was timed. The lower-rate variant was evaluated for accuracy only. Both large training runs reserved 2,106 MiB in PyTorch and each took about 7.2 minutes for the epoch loop on the local GPU. The 684K reference was originally trained in a group of six, so an equivalent single-run training peak is unavailable.

## What this measures

- This is a width study of the [V2 residual dynamics estimator](../afterimage-gen2-residual/README.md). The model receives a 1.5-second, 12 Hz demonstration with tracked bodies and known impulses. It corrects an analytic prior and infers a program including gravity, material properties, mass, and state-dependent forces. The seven-candidate selector inside each system is unchanged. The draft proposal head is frozen. Rapier still integrates contacts on CPU. Increasing network width does not increase the number of demonstrations, actions, solver steps or terms in the exported force function.
- All runs used 200 training layouts with 2,400 clips and 25 validation layouts with 300 clips. The six training effects were gravity, bounce, mass, wind, drag and friction. The held-out laws were vortex, buoyancy, magnet and speed governor. Gate, cradle, pallet, interceptor and bridge were excluded from training. The test is a repeat of the previous 40 procedural layouts with imported OBJ surfaces, 400 paired cases and 294 goals. These were unseen in fitting, but the team knew the previous test results. This is a controlled comparison, not a new blind benchmark.
- Each size used the same order of layouts, sampled state probes, physical losses, 2,400 AdamW steps, 12 epochs, final checkpoint and single-cycle peak learning rate of 0.0004 in the fixed comparison. Only the first five physical loss components carry gradients. The training-only action losses are logged with zero weight. All geometry, temporal and material modules whose dimensions depend on width scaled together. Layer count, four attention heads and low-rank force decoder output dimensions stayed fixed.
- Width 128 reuses the archived three residual checkpoints. Widths 384 and 768 use the same training seeds 3181, 6287 and 9011. An early attempt packed all three 384-wide replicas together and used 3,606 MiB. It was stopped and excluded. The completed wider runs use single-seed CUDA graph replay with five shape groups. Full precision and per-model clipping are preserved. Losses and gradients were checked against ordinary execution before and after training. The archived small models used packed replicas, so numerical execution is not bitwise identical across sizes. The reported training memory is PyTorch peak allocated during the loop, including resident tensors and initial checks. Driver, CPU and standalone rendering memory are excluded.
- The [107.62M extension](large-plan.json) uses the first seed only. The [optimization check](rate-plan.json) was specified after seeing the large model's validation plateau, before measuring its planning scores. It repeats that seed and initialization with the peak learning rate divided by 14, the width ratio to the 684K reference. These two checkpoints are exploratory. There is no averaging of the large model into the three-seed comparison or picking between schedules by test results.

## How planning was scored

Each system ranks all eight fixed action sequences, including three with a later impulse. A paired win requires the closest predicted action to work for both hidden settings, whose winning actions are disjoint. The benchmark certifies success at 120, 240 and 480 Hz. Endpoint error (FDE) averages final 3D distance for the driven body at 120 Hz over all actions, including cases without goals.

- **Residual system** uses the corrected program inside the existing selector. Other material probes or nominal physics may still win.
- **Replay selection** compares the analytic system with exactly one learned checkpoint. It selects the lower mean Euclidean replay error over all frames and moving bodies before seeing the goal. Ties favor analytic. This is the primary comparison. The clip also determined the inferred program, so this is an in-sample fit measure.
- **Oracle** counts what would be possible if we knew which of the two systems' top choices worked on each demonstration. It is a hindsight diagnostic and cannot be deployed.

All intervals use 5,000 paired resamples of whole layouts. Settings, actions, effects and seed averages stay together. The intervals describe layout variation conditional on these seeds. The independent verifier recomputes goal choices, selection, oracle bounds and endpoint errors using the original benchmark scorer. Single-seed timing uses one common request per layout after warm-up in rotating order. It excludes scene installation, logging, rendering and goal scoring. For the hybrid, both estimators run their full demonstration procedure separately, then the chosen one simulates eight futures. These serial measurements are separate from bulk forecast generation. Some bulk forecasting overlapped training, so elapsed training times are descriptive and unsuitable for benchmarking isolated throughput.

## Reproduce

The previous pilot, residual and oracle outputs must be available. To re-score the archived predictions without training, run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2_scale.score --rate
node --max-old-space-size=1600 afterimage_wm/gen2_scale/verify.mjs
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2_scale.figure
```

A clean reproduction uses the same Python module prefix and the following subcommands in order. Use a separate output workspace to avoid overwriting the reference results.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m afterimage_wm.gen2_scale.train 384
& $py -B -m afterimage_wm.gen2_scale.train 768
& $py -B -m afterimage_wm.gen2_scale.large
& $py -B -m afterimage_wm.gen2_scale.rate
& $py -B -m afterimage_wm.gen2_scale.evaluate main
& $py -B -m afterimage_wm.gen2_scale.evaluate large
& $py -B -m afterimage_wm.gen2_scale.rate_eval
& $py -B -m afterimage_wm.gen2_scale.evaluate timing
```

The rate check runs only if the original 107.62M model finishes above 0.6 validation loss. If it does not trigger, skip `rate_eval` and omit `--rate` when scoring. Checkpoints and forecasts are local under `runs/gen2-scale-v1`.

[Plan](plan.json) · [Training loop](../../../afterimage_wm/gen2_scale/train.py) · [Inference](../../../afterimage_wm/gen2_scale/evaluate.py) · [Scoring](../../../afterimage_wm/gen2_scale/score.py) · [Independent verification](../../../afterimage_wm/gen2_scale/verify.mjs) · [Results](results.json) · [Timing](timing.json)
