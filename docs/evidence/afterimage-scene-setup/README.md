# Afterimage · Scene initialization on the RTX 3050 Laptop GPU

[Measurements](summary.json) · [Setup attribution](profile.json) · [Reusable session profile](profile-reuse.json) · [Accuracy checks](parity.json) · [Method and reproduction](method.md)

**Afterimage delivered 4.11 verified solves per second against 3.41 for analytic motion when exploring the same worlds repeatedly.** The 20.8% lead includes loading the frozen model, starting the solver, setting up every scene, ranking plans, verifying them and spending time on failed searches. Analytic motion remains faster for a single request from a fresh start. Frequent scene switching produced a small and inconsistent throughput difference.

## Workload matters

The test used the same 29 goals across eight previously imported worlds, a limit of 64 plan checks per goal, and verification at 120, 240 and 480 Hz. Rates below pool successes and elapsed seconds over three fresh processes per planner. Each trial used one process for all its scenes. Python imports and raw asset conversion are outside the timer.

| Workload | Afterimage solves/s including load | Analytic solves/s | Afterimage with model already loaded |
|---|---:|---:|---:|
| Three passes per world, 87 requests | **4.11** | 3.41 | 4.27 |
| First pass per world, 29 requests | 3.28 | 3.18 | 3.61 |
| Reopen a different world every request, 29 requests | 2.98 | 2.93 | 3.26 |

The first-pass comparison uses the first set of queries per world from the grouped runs, including setup once per world. Afterimage solved **20/29** each pass. Analytic motion solved **13/29**. Repeats quantify timing variation on the same goals.

| Trial | Repeated, Afterimage | Repeated, analytic | Switch every request, Afterimage | Switch every request, analytic |
|---|---:|---:|---:|---:|
| 1 | 4.25 | 3.58 | 2.89 | 2.99 |
| 2 | 4.11 | 3.39 | 3.04 | 2.88 |
| 3 | 3.99 | 3.26 | 3.02 | 2.92 |

**Latency tradeoff.** In the grouped trials, model loading and menu preparation averaged 549 ms. Time through the first search, including startup, averaged 1.84 s for Afterimage and 0.45 s for analytic motion. The first goal consumed the full 64 attempts for both planners. Even over 87 requests, search alone took 12.83 s for Afterimage and 11.10 s for analytic motion. Afterimage's throughput advantage comes from solving more goals.

## Where setup time went

Mean synchronized profile across seven world switches after opening the first scene, in milliseconds. The first scene still pays lazy initialization and compilation.

| Neural session work | Previous | Reusable |
|---|---:|---:|
| Warmup passes | 563.3 | 0 |
| CUDA capture entry | 40.8 | 0 |
| Recording operations | 148.2 | 0 |
| Instantiating the graph | 29.2 | 0 |
| Grouping action histories | 26.3 | 0 |
| Encoding mesh geometry | 11.3 | 10.6 |
| Lookup, installation and remaining overhead | 1.7 | 0.7 |
| **Total per switch** | **820.8** | **11.3** |

The [new session](../../../afterimage_wm/scene_session.py) captures a single simulation step once and replays it for all batches and steps. The encoded field and its cell index are replaced in fixed GPU buffers. No previous world's predictions are reused.

The separate uninstrumented benchmark measured **23.9 ms per subsequent world** on average, including public inputs and solver setup. Across the eight scenes, total setup fell from 7.86 s in the [previous implementation's reference run](prefix-group.json) to 1.21 s on average, an 85% reduction. These setup totals include starting the physics process and exclude model loading, which is charged separately in the main comparison. The previous implementation reached 2.83 verified solves/s including model load in that reference run.

## Accuracy and limits

The session matched the original model bit for bit on all 3,553 terminal predictions for every one of 40 starts across ten imported worlds. All timed searches retained the earlier action order, first verified rank, plan, attempt count and verification decision. Replacing a world with an oversized mesh blocks prediction until a valid mesh is installed. Returning to the first scene after changing geometry, position and materials reproduced its predictions exactly.

The architecture and checkpoint remained frozen. No training or editor deployment occurred. This is a Windows CUDA 12 inference path for the existing two-sphere delivery model. It requires a fixed menu and grid capacity, and reserves about 30.4 MiB for reusable surface buffers. These results describe a prepared benchmark on one laptop. They do not establish new generalization performance or faster raw file parsing.

