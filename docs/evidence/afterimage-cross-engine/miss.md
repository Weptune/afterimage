# Training on missed launches

[Explore results by world, objective and seed](miss-results.html) · [Training record](miss-training.json) · [Evaluation and replay audit](miss-evaluation.json) · [Earlier frozen comparison](guided.md)

## Results on the RTX 3050 laptop

The trained hybrid led on both aggregate metrics. The complete planner beat conventional guided physics. The estimate for the contribution of the newly trained scorer alone remains uncertain. Browser settings and earlier checkpoints remain unchanged.

All 3,347 wins in 4,140 searches passed independent replay. Each method saw 276 requests across three seed repetitions.

| Method | Solved / 828 | Success | Mean ms | Verified solves/s | Wins in the final five checks after guided launches and probes |
|---|---:|---:|---:|---:|---:|
| Conventional guided physics | 624 | 75.4% | 54.35 | 13.87 | Different search |
| Physical order with diversity | 675 | 81.5% | 54.19 | 15.04 | 45 |
| Initial linear scoring | 672 | 81.2% | 54.85 | 14.80 | 42 |
| Previous mixed scorer | 683 | 82.5% | 55.01 | 15.00 | 53 |
| Fine-tuned on misses | 693 | 83.7% | 54.72 | 15.30 | 63 |

| Trained minus comparator | Success in percentage points (95% interval) | Solves/s (95% interval) |
|---|---:|---:|
| Conventional guided physics | +8.33 (+5.07 to +11.59) | +1.43 (+0.57 to +2.49) |
| Physical order with the same candidates | +2.17 (−0.12 to +4.59) | +0.25 (−0.28 to +0.69) |
| Initial linear scoring | +2.54 (+0.60 to +4.71) | +0.50 (+0.14 to +1.07) |
| Previous mixed scorer | +1.21 (−0.24 to +2.78) | +0.30 (−0.01 to +0.73) |

The new scorer gained 20 trials and lost 10 against its parent. Seed 22147 regressed by one solve while the other two seeds gained six and five. Against physical ordering, the new scorer gained 34 and lost 16. Its net advantage came from contact plus displacement (233 vs 213), with a tie on proximity (231 each) and a small loss on contact alone (229 vs 231). These are exploratory breakdowns.

| Panel | Trained success and solves/s | Physical order | Previous scorer | Guided physics |
|---|---:|---:|---:|---:|
| Original 18 worlds, new starts | 84.7% · 14.36 | 82.9% · 14.08 | 83.8% · 14.08 | 76.4% · 12.88 |
| Five additional worlds | 80.0% · 20.32 | 76.7% · 20.51 | 77.8% · 20.03 | 71.7% · 19.63 |

## What limits further improvement?

Of the 276 distinct requests, 210 passed during the shared first 18 checks. The scorer could affect only 66 requests. The offline audit ran all 6,336 remaining candidate launches and found 406 passing actions spread across 36 requests. On 30 requests, no action in the bank met the goal. On the 36 solvable misses the trained scorer found 63 of 108 possible wins across seeds, versus 53 for its parent and 45 for physical ordering.

Perfect ranking of the same candidates could reach 246/276, or 89.1%. Of the trained method's 135 failed trials, 90 had no passing candidate and 45 had a passing candidate outside the five selected. More diverse action generation is the larger remaining opportunity. This ceiling applies only to the tested candidate policy and requests.

## Training design

The intervention was to fine-tune the existing scorer where it can change a decision. The physical candidate generator, scorer architecture, inputs, launch bounds, diversity bonus and five-check selection rule stayed fixed. Each run started from the corresponding mixed simulator checkpoint. Training used Rapier to match the target application.

Four CPU workers generated procedural layouts with open paths, gates, hurdles and baffles. They varied target height, range, transverse motion, gravity, friction, bounce and raised surfaces. Both directions and all three goals of one layout stayed in one split. The generator never opened imported worlds. Only cases where every one of 11 guided launches and seven probes failed supplied training or selection examples.

| Split | Layouts | Requests | Prefix misses | With a winning refinement | Refinement labels | Positive labels |
|---|---:|---:|---:|---:|---:|---:|
| Train | 768 | 4,608 | 1,553 | 911 | 149,088 | 8,139 |
| Validation | 160 | 960 | 340 | 211 | 32,640 | 1,651 |

For each such request, the [label generator](../../../sandbox/pilot/transfer/miss_labels.mjs) simulated all 96 refinements offline. The [training objective](../../../sandbox/pilot/transfer/miss_train.py) applies cross entropy over the actions in each bank, with equal target mass on passing actions, plus 0.2 times binary cross entropy on native success labels. The 642 training banks with no passing action contribute only the binary term. This experiment changes both sampling and the learning objective relative to the parent run. It cannot assign gains separately to either.

Each run optimized 18,692 parameters in the existing conditioning, action and readout layers. The transport and update layers stayed fixed. The shared conditioning layer also feeds the proposal generator, so the new checkpoints are evaluated only as scorers. AdamW ran for 32 epochs and 1,600 updates per seed, with batch size up to 32, gradient clipping at 1, weight decay 0.01 and a cosine learning rate from 0.0015 to 0.00005. All three runs together took 60.27 s including validation on the RTX 3050 laptop. Peak PyTorch allocation was 106.1 MiB. Dataset generation is separate.

Every four epochs the [editor selection rule](../../../sandbox/pilot/transfer/miss_select.mjs) chose five validation actions per bank. Most solved requests won, then fewest checks, lowest loss and earliest epoch. Physical ordering solved 68 of 340 validation misses. All three choices were frozen before imported evaluation.

| Seed | Parent solves | Selected epoch | Selected solves |
|---|---:|---:|---:|
| 12071 | 48 | 28 | 97 |
| 22147 | 41 | 16 | 71 |
| 33113 | 41 | 28 | 101 |

## Test design

All 23 static triangle meshes were held out from proposal training and selection. We used the original 18 imports with new placements, plus five from [earlier V2 studies](../afterimage-v2-imports/sources.json) that were new to the proposal benchmark. Per scene, two starts, two transverse motion directions and three objectives gave 12 requests. The objectives were contact, finishing nearby, and contact plus displacement. Target motion may contribute to displacement. This tests one-second sphere launches at 120 Hz.

Each request ran with three paired seeds. Deterministic methods repeat for timing. Their repetitions are dependent. We rotated method order and used the same target engine, limits and initial state. Each method spent at most 23 launches plus one independent replay for a passing plan. Timing stops at the first verified solution or budget exhaustion. Warm times include failures, local IPC, inference, selection, simulation and replay. They exclude startup, scene loading, rendering and the later offline audit. Compare methods within this run because placements differ from earlier studies.

The [timing harness](../../../sandbox/pilot/transfer/guided.mjs) checks that the four refinement variants receive identical first actions, probes and candidate banks. Conventional guided physics uses its own adaptive search. After timing, the verifier rebuilds prefix actions and all candidate outcomes for each missed request, rechecks the selected commands and independently replays each winner. These additional checks do not feed the timed planners.

The [analysis](../../../sandbox/pilot/transfer/guided_report.py) computes throughput as wins divided by total elapsed seconds. It uses 10,000 paired bootstrap samples of whole imported worlds, recomputing throughput on each draw. Intervals are descriptive and unadjusted for multiple comparisons. The five additional worlds are a small secondary panel.

## Reproduce

Use the project Python environment and npm dependencies in [sandbox](../../../sandbox/README.md). This follow-up requires the original transfer labels and nine parent checkpoints, the earlier guided report and pinned geometry caches. Use `npm run assets:transfer` and the project Python interpreter with `pilot/v2-imports/fetch.py` for missing mesh caches.

1. `npm run build:miss` generates the procedural banks. Use `-- --resume` for an interrupted run with unchanged code.
2. `npm run train:miss` fits three models and writes separate checkpoints under `artifacts/miss-scorer`.
3. `npm run benchmark:miss` runs the frozen comparison and then audits it. Use `-- --resume` for an interruption with unchanged code and weights.
4. `npm run check:miss` repeats the audit and checks the report against the local archive. It does not train or repeat the timing experiment.
