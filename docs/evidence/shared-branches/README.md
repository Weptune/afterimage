# Shared motion in the CUDA mesh forecaster

The planner can reuse a moving background across launches on a registered mesh. On an RTX 3050 Laptop GPU, a 500-sphere monastery workload took **368 ms including the background, versus 1,102 ms for fresh computation**. Packed contacts erased this gain. Replaying the same launches in Rapier revealed substantial existing forecast error. Keep native verification enabled.

## Timing

Median synchronized wall time in milliseconds for one simulated second at 120 Hz. The shared build column includes a new no-impulse trajectory for the entire batch. Warm uses a previously prepared trajectory. Speedups use the full recompute column. All three paths return the same 12 Hz positions and sorted first incoming sphere-pair contact lists to the CPU.

| Mesh | Moving balls | Launches | Full | Shared build | Warm | Build / warm speedup | Active body-ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stadium | 100 | 64 | 64.5 | 54.2 | 24.8 | 1.19× / 2.60× | 4.32% |
| Sponza | 250 | 256 | 460.4 | 284.0 | 189.2 | 1.62× / 2.43× | 3.35% |
| Samurai Monastery | 500 | 256 | 1,101.8 | 367.6 | 265.7 | 3.00× / 4.15× | 0.95% |
| Stadium, packed | 500 | 64 | 380.0 | 474.0 | 397.7 | 0.80× / 0.96× | 94.96% |

The former warp solver caps at eight spheres. Its eight-body result was 11.5 ms against 14.8 ms for a fresh shared build. For larger scenes the comparison uses the new solver in full mode with the same conservative swept bounds and mesh kernel. The timed baseline has an all-pairs loop with early rejection. A stronger spatial index could change these ratios. A trial with two axes of bit masks increased the 500-body dense medians on short development runs and was dropped.

With 16 launches, a fresh shared build lost to full computation in both the 100-body stadium (41.9 vs 30.8 ms) and 500-body monastery (141.0 vs 103.8 ms). Automatic selection keeps the warp path through eight bodies and uses full mode through 16 plans for larger scenes without a reference. This threshold is a heuristic. Dense cascades can still be slower because the reference has already been computed when the fallback triggers.

Nine timed repetitions per method follow warmup and equality checks. Method order is randomized within each repetition. Host input preparation, transfers, simulation and output decoding are included. The mesh is already registered and CUDA compiled. Cold startup, goal ranking, rendering, and native verification are excluded. In this run the first solver registration took 782 ms and the first reference including kernel compilation took 1,368 ms. Monastery registration after compilation took 177 ms. There was no editor load. The 4 GB GPU reported 3,305 MiB free at the start. The largest PyTorch peak reserved was 1,822 MiB including the per-action bank and debug checks. These are development timings on one laptop with driver 596.21, PyTorch 2.6.0+cu124. They do not establish verified solves per second.

## One physical edit

Both the launch body and body N/2 became 1.75 times as heavy at tick zero. The same commands were replayed. Each cache was built before the change. The bank stores a full trajectory per plan, including its original impulses. The single background has no impulses.

| Scene | Fresh edited ms | Single background ms | Per-action bank ms | Bank build ms | Background / bank MiB |
|---|---:|---:|---:|---:|---:|
| Stadium 100 | 65.1 | 26.1 | 27.2 | 68 | 1.0 / 65.7 |
| Sponza 250 | 483.1 | 216.8 | 273.2 | 763 | 2.6 / 675.0 |
| Monastery 500 | 1,089.7 | 240.2 | 282.7 | 1,937 | 5.5 / 1,411.1 |
| Stadium 500 packed | 396.1 | 376.4 | 392.7 | 288 | 5.5 / 352.8 |

See the raw bank_ms field for the single preparation observation. The bank implementation records full per-tick states in memory-limited tiles. An edit to the launch body at the first tick gives it little common prefix to reuse. This test leaves late edits, other objectives and compact learned corrections open.

## Accuracy and scope

- [Primary run](measured.json) contains every timing, medians, p95, event differences, branch fallback counts and memory. [Small batches](small.json) check the automatic cutoff. The primary run predates additional reference layout validation and automatic dispatch changes. Explicit timed algorithms remained the same.
- The five primary cases compare launches and two edited paths against freshly recomputed trajectories with the sphere broad phase disabled. There were zero numerical mismatches in 83,128,320 body-tick comparisons counting the repeated edited checks. Each comparison includes start position, post-mesh and post-pair positions, velocities, spins, and a mesh-contact flag. First incoming pair ticks matched exactly. Repeated contacts are reflected in the states. There is no separate log of every repeated impulse.
- The packed case forced all 64 launches back to dense computation. The monastery case changed or added 535 first-hit tuples and removed or retimed 216 relative to repeating the background. These are correlated workloads on three previously available imports. All dynamic bodies were generated with nonzero initial velocities and spin. The imported objects themselves form one fixed triangle mesh per case. The triangle counts after degenerate removal are 11,978, 67,461 and 124,706 respectively. Coordinates are fitted to a 10-unit span. No articulated bodies, arbitrary moving shapes, joints or controllers are supported.
- [Rapier spot check](native.json) uses the existing snapshot adapter at 120 Hz. For the first eight launches in each of four workloads, zero of 32 launched balls stayed within 3 cm of Rapier across all 13 sampled frames. Median endpoint discrepancy was 26.0 cm. Both CUDA modes produced identical forecasts. Keeping the same stadium launches and removing all other balls still gave 32.3 cm median endpoint discrepancy. Starting the lone ball high enough to avoid contacts reduced this to about 0.01 mm. The original eight-lane solver matched both one-ball controls. This implicates contact handling in that fixture. It does not isolate friction, rebound or solver timing, or establish physical truth. The 3 cm check is a diagnostic, not a task success measure.

## Implementation

[CandidateFutures](../../../afterimage_wm/candidate_futures.py) accepts 1–512 moving spheres and one baked static mesh. The [CUDA code](../../../afterimage_wm/shared_futures.cu) uses one block per future. Each reference stores the pre-pair flight and the resolved state. A changed parameter or reset activates that body immediately. Changed commands activate the launch body at the earliest differing timestamp. Every inactive body checks swept bounds against both the old and new flights of active bodies. A potential interaction wakes it for the current Jacobi solve. The next tick carries the resulting changes forward. The activated set only grows. At 25% active the block finishes in full mode. Changed gravity forces full recomputation. Re-register after a geometry change.

Each [reference](../../../afterimage_wm/shared_futures.py) has a revision ID and belongs to one solver, CUDA stream and horizon. Treat its buffers as internal immutable data. The compact event pass retries with a larger allocation if necessary. Cached per-plan banks require matching plan count and row order for efficient reuse. A changed row is compared to its actual prior controls. Cache creation is capped at 1.5 GiB or 60% of currently free device memory, whichever is smaller.

```python
solver = CandidateFutures(world)
base = solver.prepare_branches(reset, seconds=1)
previews = solver.simulate(reset, plans, 1, reference=base)
edited = solver.simulate(reset, plans, 1, program=changed_rules, reference=base)
fresh = solver.simulate(reset, plans, 1, program=changed_rules, mode="dense")
```

The existing program format holds gravity, per-body mass, friction, bounce, and optional frozen field coefficients. No fitting, training, learned invalidation or linear response approximation was used. The standalone browser preview is unchanged.

## Reproduction

Use the repository root, Windows CUDA 12 PyTorch environment, and installed sandbox Node dependencies. Existing imported meshes are read from sandbox/test-output/general-v1/external-budget-v1. To rebuild only the geometry, put the three pinned OBJ files from the [source manifest](../afterimage-general/external-sources.json) in a directory and run the following. No external asset is redistributed. The generated geometry and material fields were checked against the original cached imports. File hashes differ because the rebuild omits unused historical start states.

```powershell
node sandbox/pilot/general/branch_import.mjs path/to/obj-folder outputs/branch-meshes
$py = '.\.venv\Scripts\python.exe'
& $py -m unittest sandbox.pilot.general.branch_checks -v
& $py -m sandbox.pilot.general.branch_benchmark --root outputs/branch-meshes --bank --reps 9 --cases stadium:8:64 stadium:100:64 sponza_closed:250:256 samurai_monastry:500:256 stadium:500:64:dense --output outputs/measured.json
& $py -m sandbox.pilot.general.branch_benchmark --root outputs/branch-meshes --bank --reps 9 --cases stadium:100:16 samurai_monastry:500:16 --output outputs/small.json
& $py -m sandbox.pilot.general.branch_native --root outputs/branch-meshes --output outputs/native.json
```

The five regression tests include reference contact deletion, simultaneous contact ownership, multi-impulse edits, gravity fallback, compatibility with the original warp solver and frozen fields, stale references, 512 bodies, and overflow recovery.
