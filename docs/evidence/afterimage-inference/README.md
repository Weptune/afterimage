# Can Afterimage rank 3,553 plans in 136 ms?

[Reproduction and implementation](method.md) · [CUDA profile](profile.json) · [Parity tests](parity.json) · [Original workload](comparison-pair.json) · [Consecutive requests](consecutive.json) · [Idle experiment](idle.json)

**Yes for sustained requests. The original interleaved benchmark still averages 148.5 ms.** On the RTX 3050 Laptop GPU, mean ranking time fell from 294.9 to 148.5 ms in the live replay. The median fell to 91.5 ms and 62 of 87 calls beat 136 ms. The slowest tenth still took about 334 ms or longer. The 136 ms target is a prior break-even estimate for ranking alone. It excludes subsequent live verification.

## What took 295 ms?

A separate, warmed profile of the original CUDA graph averaged 230.2 ms wall time on three imported scenes. Event markers inside replay measured the following per query across seven batches. The markers add a small amount of overhead.

| Original operation | Mean GPU time |
|---|---:|
| Scaled dot-product attention | 65.9 ms |
| Feedforward layers | 53.5 ms |
| Surface feature lookup | 37.1 ms |
| Attention normalization, projections and residuals | 29.8 ms |
| Pair features and pooling | 21.7 ms |
| Collision response | 6.8 ms |
| Output heads | 6.1 ms |
| State updates | 4.1 ms |
| Setup, motion, probe coordinates and surface projection | 6.5 ms |

A separate outer measurement put state and action uploads, assembly and a pinned download at 0.66 ms combined. Stable CPU distance ranking averaged 0.42 ms. These operations are small compared with rollout computation.

The historical 294.9 ms mean combined fast calls with slow calls after other planners ran. The original three passes averaged 339.5, 315.5 and 229.6 ms. There was no clock log for that run, so the residual 65 ms above the warmed profile cannot be assigned exactly. A controlled idle experiment reproduced a large slowdown with the same input and unchanged weights.

| Pause after priming | Reference mean | Optimized mean |
|---|---:|---:|
| None | 236 ms | 89 ms |
| 250 ms | 235 ms | 85 ms |
| 1 second | 233 ms | 86 ms |
| 3 seconds | 422 ms | 311 ms |

The three optimized calls after 3 seconds began at 270–397 MHz and took 255–351 ms. The three after 1 second began at 1,905–1,912 MHz. These small samples indicate sensitivity to GPU power state. They do not establish a universal timeout. Power settings were unchanged.

## Which optimizations worked?

| Cumulative implementation | Mean ranking | 90th percentile | Below 136 ms |
|---|---:|---:|---:|
| Frozen reference | 236.4 ms | 247.8 ms | 0/51 |
| Share identical action histories | 152.4 ms | 157.6 ms | 0/51 |
| Also fuse surface lookup | 129.2 ms | 134.5 ms | 46/51 |
| Also specialize two-body attention | **86.7 ms** | **90.3 ms** | **51/51** |

The four-way check rotated method order across 51 requests on 40 starts in all ten scenes. All 3,553 actions were still evaluated. All terminal FP32 values for both bodies matched bit for bit, as did every ranking. A separate test compared 11,501,568 FP16 attention values exactly. Different batch shapes changed low-order bits and sometimes the ranking. The optimized implementation keeps batches of 512.

## What happened in live search?

| Original mixed workload | Mean rank time | Solved within 64 | Verified solves/s | Same-run analytic solves/s |
|---|---:|---:|---:|---:|
| [Original](../afterimage-fresh-delivery/results.json) | 294.9 ms | 20/29 | 1.96 | 3.57 |
| [Shared prefixes and fused lookup](comparison.json) | 189.5 ms | 20/29 | 2.61 | 2.84 |
| [All three optimizations](comparison-pair.json) | 148.5 ms | 20/29 | 3.35 | 3.62 |

All 261 searches in each replay reproduced the original order, plan, attempt count and per-rate result. The analytic planner solved 13/29 in each run. CPU speed varied across runs. Use the analytic result in the same row for comparison. In the last replay, 62 fast neural queries averaged 89.5 ms and the remaining 25 averaged 294.9 ms. This explains why a fast median did not translate into a win on average.

## Consecutive requests on a loaded scene

The mixed replay includes multi-second pauses for the other planners' searches. A secondary test served consecutive 64-attempt requests with live physics, grouping requests by scene and planner. Each planner ran the same 29 goals three times. This is an additional workload, separate from the original primary comparison.

| Planner | Mean ranking | Rank p90 | Median including verification | Solved per pass | Verified solves/s |
|---|---:|---:|---:|---:|---:|
| Original Afterimage | 264.4 ms | 275.8 ms | 315.7 ms | 20/29 | 2.00 |
| Optimized Afterimage | **95.4 ms** | **102.2 ms** | 138.3 ms | **20/29** | **3.96** |
| Analytic motion | 23.6 ms | 23.6 ms | 120.1 ms | 13/29 | 2.89 |

All 87 optimized rankings took less than 136 ms. The optimized planner delivered 37% more verified solves per second than analytic motion in this workload. Analytic motion still had lower median end-to-end latency. Throughput counts time spent on failures.

Changing request order changed some Rapier endpoint distances compared with the original interleaved run. A strict comparison first flagged this on goal index 3. The diagnostic rerun saved all 122 differences across 261 decisions. The largest was 0.047 mm. Every plan, rank, attempt count and verification decision matched. With identical consecutive requests, the reference and optimized neural results matched exactly, including simulator distances.

**Setup matters.** Across eight worlds the consecutive test recorded 10.24 s of optimized setup including solver initialization, compared with 3.61 s for the original and 0.16 s for analytic motion. The optimized path captures a larger graph and builds a per-scene lookup table. Charging that setup once over all three passes gives about 2.36 verified solves/s for optimized Afterimage and 2.85 for analytic motion. The loaded-scene advantage is most useful for repeated exploration. For one-off imports, session construction remains a bottleneck.

## Scope

The implementation is opt-in through [PrefixSession](../../../afterimage_wm/prefix_session.py). No architecture, checkpoint, action set, ranking heuristic, physics rule, editor default or GPU power setting changed. There was no training. Results apply to the tested Windows RTX 3050 Laptop environment and the frozen two-sphere delivery task. The optimization reused this panel for engineering checks. It provides no new generalization evidence.

