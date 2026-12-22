# Screening 256 candidate futures on an RTX 3050 laptop

[Inspect GPU and native trajectories](batched-futures.html) · [All measurements](batched-futures.json) · [Planner API](../../../sandbox/pilot/general/gpu_planner.py) · [Original 12-action study](external-budget.md)

**The median GPU preview took 48 ms for 256 actions.** Including demonstrations, ranking and 24 native checks, median latency was 163 ms. That setting missed a near-best native action in about 14% of informative comparisons. At 96 checks the miss rate fell to 2.22%, with median latency of 448 ms. Only exhaustive verification guarantees the best calibrated action. The system ran locally with frozen weights and no training.

## How to read the results

Every policy sees the same two demonstrations, 11 objectives and 256-action menu on each of 128 episodes in 16 imported meshes. Only the verifier runs native Rapier on the shortlisted actions. The exhaustive comparison replays every action under the same calibration. The offline evaluator also runs the original hidden physics for every action. These give two different questions.

* **Native agreement** asks whether the chosen action was within 0.01 of the best available cost in calibrated Rapier. This isolates screening loss. There were 1,346 informative goal requests.
* **Hidden physics** asks the same question using the withheld ground-truth parameters. This includes calibration error. There were 1,324 informative goal requests. Even an exhaustive calibrated planner can be wrong about which action is best under the actual settings.

We exclude cost ranges of 0.01 or less, average within each file and weight files equally. A near-best action can still miss the target. The expanded menu changes the reference optimum, so these percentages cannot be compared directly with the old 12-way scores. The number of goals exceeds the number of independent episodes because one set of paths serves all 11 goals.

| Selection method | Native agreement | Exact native minimum | Hidden physics | Mean normalized native regret |
|---|---:|---:|---:|---:|
| Original 12 actions, native | 14.26% | 9.99% | 10.35% | 19.40% |
| First 24 actions, native | 22.08% | 14.90% | 15.13% | 13.58% |
| GPU alone, diagnostic | 76.07% | 69.93% | 51.19% | 4.06% |
| GPU + 24 native | 85.99% | 79.42% | 54.25% | 0.94% |
| GPU + 48 native | 94.07% | 90.13% | 56.74% | 0.37% |
| GPU + 96 native | 97.78% | 95.04% | 57.51% | 0.10% |
| All 256 native | 100.00% | 100.00% | 57.35% | 0.00% |

The first 24 are the original 12 plus 12 unscreened proposals. The first-12, first-24 and GPU-only rows are computed from saved predictions. Regret is excess cost divided by the full 256-action cost range. The 24-check GPU shortlist preserved all original choices and selected 12 additional candidates from 244. Compared with checking the first 24, it gained 552 hidden-physics requests and lost 30 in raw counts. The same-set comparison isolates candidate selection, with GPU work added to the native budget.

Relative to exhaustive calibrated search, the hidden-physics differences were −3.10 percentage points at 24 checks (95% interval −4.46 to −1.85), −0.62 at 48 (−1.54 to +0.31), and +0.16 at 96 (−0.56 to +1.04). These intervals resample whole files in 10,000 paired draws. The two larger budgets were follow-ups after examining the first experiment. There was no predefined equivalence margin. The evidence supports a small observed difference at 96 checks, with residual uncertainty.

## Latency

| Path | Median | Mean | 90th percentile | At most 200 ms | At most 500 ms |
|---|---:|---:|---:|---:|---:|
| CUDA simulation and transfers | 48 ms | 82 ms | 189 ms | 115/128 | 126/128 |
| GPU + 24 checks | 163 ms | 307 ms | 842 ms | 73/128 | 106/128 |
| GPU + 48 checks | 286 ms | 456 ms | 1,123 ms | 47/128 | 101/128 |
| GPU + 96 checks | 448 ms | 724 ms | 1,832 ms | 15/128 | 77/128 |
| All 256 native | 846 ms | 1,571 ms | 3,613 ms | 0/128 | 39/128 |

The first row covers control packing, GPU simulation and returning positions and contact indicators. It runs concurrently with native checks of the original 12, so the individual stages do not add up. All other rows include demonstration calibration and action ranking. GPU rows also include menu generation. The reference received the same menu prebuilt. The measurements use warm workers, cached scene geometry and synchronized GPU results on a Ryzen 5 6600H with an RTX 3050 Laptop GPU. They exclude startup, CUDA compilation, file import, scene registration and rendering. Median combined registration was 21 ms, maximum 606 ms. Peak allocation tracked by PyTorch was 48.3 MiB, excluding driver and non-PyTorch memory.

With calibration already available, median search times were 102 / 211 / 375 ms for 24 / 48 / 96 checks. A separate single-goal reach search screened all 256 then verified six GPU choices without reserving the original twelve. Its median after calibration was 74 ms. Native agreement was 85.16%, with 43.75% hidden-physics accuracy versus 42.97% for exhaustive reach search. There were only 128 reach cases.

Three workers ran all native batches. Timings were collected once per request in separate passes for the exhaustive reference and the 24-check planner. The 48- and 96-check calls alternated order in a follow-up pass. These are directional hardware measurements, sensitive to load and thermals. The 200 and 500 ms thresholds describe responsiveness only.

| Mesh | Triangles | 24 checks, mean | 96 checks, mean | Exhaustive mean |
|---|---:|---:|---:|---:|
| Habitat simple room | 84 | 93 ms | 202 ms | 413 ms |
| Recast dungeon | 10,133 | 133 ms | 287 ms | 530 ms |
| Bullet Sponza | 67,462 | 358 ms | 683 ms | 1,640 ms |
| Bullet samurai monastery | 124,789 | 764 ms | 1,791 ms | 4,007 ms |
| Sand terrain | 277,536 | 1,266 ms | 3,340 ms | 7,868 ms |

## What remains approximate

The [CUDA integration](../../../afterimage_wm/candidate_futures.cu) reuses the existing hierarchy of triangle bounds and continuous sphere sweeps. The new path rejects additional impossible collisions using a segment bounding box, handles 120 Hz timed impulses, rolling and spin, body collisions, and the frozen program's state-dependent acceleration and torque. It exports 12 Hz positions and first moving-pair impacts. It does not implement Rapier's complete constraint solver. Across the 32,768 previews, final controlled-body error against calibrated Rapier was 4.2 cm at the median, 51 cm at the 90th percentile and 3.28 m at the 99th percentile. The GPU detected 3,128 of 3,308 native moving-body impacts with 163 false positives. Use native trajectories for final decisions.

This study uses the optimized hybrid's single best demonstration fit. It chose analytic corrections on 73 episodes, nominal physics on 52 and frozen V2 on three. This measures the benefit of batched physics for search. It cannot establish an advantage for the learned dynamics alone. The files are the prior external panel, reused here for a paired engineering comparison. The dynamic bodies are benchmark additions. The test covers two spheres, imported static triangle geometry, impulses, and hidden mass, drag, friction plus bounce, or shear. It does not establish speed or accuracy on articulated robots, arbitrary game rules, or the browser sandbox.

## Using the planner

The Python backend accepts a [public impulse packet](../../../sandbox/pilot/general/external_run.py) and an imported scene. The caller supplies two synchronized demonstration clips and the usual 12 seed plans. The [menu generator](../../../sandbox/pilot/general/future_menus.py) deterministically extends them to 256 for the two-body workload. For other scenes supply a full menu explicitly. The CUDA solver accepts one to eight spheres, one baked static mesh, and up to three strictly timed impulses on the first body. Unsupported shapes, joints, dynamic meshes and controllers require the native planner. The supported deployment here is Windows with NVIDIA CUDA 12 and the repository's PyTorch environment.

```python
from gpu_planner import GPUPlanner
from future_refine import refine

with GPUPlanner() as planner:
    planner.register(world)
    result = planner.search(row, budget=48)
    winner = result.best(0)  # Native plan, trajectory, index and cost
```

For interactive use, [progressive verification](../../../sandbox/pilot/general/future_refine.py) can return an initial answer while allowing more checks. Run this loop in place of the single search above.

```python
token = planner.prepare(row)
for stage in refine(planner, token, budgets=(24, 48, 96, 256)):
    print(stage.checked, stage.winners[0]["index"], stage.exhaustive)
```

Stopping iteration stops further work. The final 256 stage checks every action once and preserves the exhaustive tie-break. Each stage retains prior verified choices. Their calibrated cost cannot increase, although the real hidden-physics outcome can worsen. The timing table measures independent fixed budgets. The progressive path also pays for the initial screen and staged execution. Changing the scene or reset invalidates the token.

## Reproduction and checks

From `sandbox`, run `npm run benchmark:gpu-futures` with the original [external benchmark](external-budget.md) files, saved forecasts, checkpoints and dependencies present. The [reference](../../../sandbox/pilot/general/future_reference.py) exhaustively evaluates 256 actions per episode. The [offline simulator](../../../sandbox/pilot/general/future_truth.mjs) separately generates hidden outcomes. Both reproduce the original 12 costs exactly. The [screening experiment](../../../sandbox/pilot/general/future_benchmark.py) and [follow-up](../../../sandbox/pilot/general/future_budgets.py) use public inputs only. The [evaluator](../../../sandbox/pilot/general/future_report.py) checks panel identities, program hashes, menus, native scores and ranking, then generates the report data.

Run `npm run check:gpu-futures` to repeat [CUDA and planner tests](../../../sandbox/pilot/general/future_checks.py), rescore cached measurements and verify the dashboard. Native scores matched exhaustive Rapier exactly for the 21,504 shortlist checks across three budgets and 768 additional reach checks. The progressive test used one 256-action case and matched the exhaustive winners for every goal without repeating actions.

The [viewer](batched-futures.html) includes all 256 recorded trajectories from one episode per file, cycling through the eight episode indices twice. The lines show horizontal projections of movement relative to the start, rounded to 0.1 mm for display. The numeric results use the full three-dimensional simulations. The display is an offline replay, and changing the budget changes the selected subset of recorded native actions.
