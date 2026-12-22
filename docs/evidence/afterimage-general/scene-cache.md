# Persistent scene caching on imported meshes

[Explore the timings](scene-cache.html) · [Per-request measurements](scene-cache.json) · [Original frozen study](external-budget.md) · [Implementation](../../../sandbox/pilot/general/scene_cache.py)

On the RTX 3050 laptop, caching reduced mean adaptive planning time from **2,008 ms to 242 ms** across 128 requests on 16 imported meshes. With one registration per eight requests the average was **251 ms**. The optimized hybrid remained fastest. Reusing geometry improved all three planners while preserving all 66,528 scores across 504 runs on the 21-file panel. There was no training or threshold tuning.

## Timing and accuracy

| Rapier method | Best action | Previous mean | Cached mean | Cached median | Cached p90 | Mean speedup |
|---|---:|---:|---:|---:|---:|---:|
| Optimized hybrid | 73.43% | 1,817 ms | 207 ms | 104 ms | 502 ms | 8.79× |
| Adaptive | 74.01% | 2,008 ms | 242 ms | 116 ms | 529 ms | 8.30× |
| Always two models | 74.17% | 2,440 ms | 287 ms | 144 ms | 706 ms | 8.51× |

Values above use an already registered world. Timings cover calibration from two fresh demonstrations, inference, physics, communication and ranking of 12 actions for 11 objectives. Each request uses the original independent method order and GPU synchronization. They exclude reading and parsing the source file, model and worker startup, rendering, user prompt interpretation and any later verification. Accuracy means selecting within 0.01 of the minimum native cost among the 12 supplied alternatives, averaged by file. The best available action can still miss the goal.

* **Registration** took 15 ms at the median, 69 ms on average and at most 304 ms. Including registration with just the first request per file gave 239 ms versus 1,758 ms originally. Those 16 first episodes all have the shorter horizon. Charging the same measured registration to every request hypothetically gives 311 ms, compared with 2,008 ms across the full mix.
* **Adaptive** used the second menu 45 times in 128 episodes, the same as before. It finished faster than its own reference on 123 of 128 warm requests. Its mean speedup was 8.30× with a 95% paired bootstrap interval of 5.31× to 11.95× over 10,000 resamples of the 16 files. Even with registration charged once per file, all 16 files improved in mean latency.
* **Planner choice** still matters. Adaptive took 17.0% longer on average than cached hybrid for an observed gain of 0.58 percentage points. It used 15.6% less time than cached always-two for a loss of 0.16 points. The original accuracy intervals still apply. For interactive work the hybrid remains the default in the new backend.
* **Timing drift** is real. On the five unchanged MuJoCo files the hybrid, adaptive and always-two means went from 170 / 187 / 224 ms to 203 / 210 / 258 ms. The cache only runs for Rapier. To check the effect directly, we also ran adjacent pairs of old and new adaptive requests, one per mesh, cycling through the eight starts/settings and balancing order. The cache won 15 of 16, averaging 244 ms versus 2,370 ms. That small check has a different episode mix and excludes registration. The full benchmark uses one timed run per method and episode, paired against the earlier archive.

## Variation across worlds

| Imported geometry | Triangles | Original adaptive mean | Cached adaptive mean | Register once |
|---|---:|---:|---:|---:|
| Habitat simple room | 84 | 73 ms | 72 ms | 3 ms |
| Recast dungeon | 10,133 | 913 ms | 76 ms | 16 ms |
| Bullet Sponza | 67,462 | 4,853 ms | 282 ms | 154 ms |
| Bullet samurai monastery | 124,789 | 9,946 ms | 597 ms | 253 ms |
| PlayCanvas sand terrain | 277,536 | 6,415 ms | 1,148 ms | 304 ms |

Across the smaller eight meshes, median adaptive latency fell from 197 to 81 ms. Across the larger eight it fell from 3,328 to 272 ms. Of the 128 warm adaptive requests, 88 completed within 200 ms. The slowest took 1.52 seconds. These measurements describe action ranking on static imported collision geometry with two moving balls. They do not establish frame rates, real-world accuracy or arbitrary game compatibility.

## What changed

The [planner](../../../sandbox/pilot/general/scene_cache.py) converts vertex and index buffers once, encodes them as base64 in a registration message and sends that message to three persistent [workers](../../../sandbox/pilot/general/scene_worker.mjs). The neural graph retains original vertex precision. Each worker builds the colliders once and retains an unstepped [Rapier snapshot](../../../sandbox/pilot/general/scene_snapshot.mjs). Subsequent messages contain the scene revision, fresh body state, inferred corrections, time horizon and actions. Workers reject stale revisions. Each candidate receives a new physics world restored from the snapshot. The reset applies the current pose, velocity, spin, gravity, mass, friction and restitution before any impulse. Contact events and controller state are local to the candidate.

The largest snapshot occupied 28.76 MB per worker, or 86.28 MB across three workers before live physics and process memory. Each worker stores one active scene. Registering another replaces it. The cache is opt-in in the Python planner used by this study. The browser's worker pool, MuJoCo backend, frozen reference planner and checkpoints remain unchanged.

### Where the time went

The [isolated profile](../../../sandbox/pilot/general/scene_profile.py) ran one nominal four-action batch at a 1.5-second horizon three times per selected file. The table gives medians in milliseconds. Timings include work in one worker and its Python caller. They cannot be summed to predict parallel end-to-end latency.

| Stage | Monastery | Sand terrain |
|---|---:|---:|
| Original JSON encoding | 869 | 228 |
| Original JSON parsing | 112 | 30 |
| Original geometry conversion, packing and hashing | 436 | 145 |
| Original collider build and snapshot | 118 | 112 |
| Original candidate resets and integration | 139 | 158 |
| Original total including communication | 1,967 | 774 |
| Cached JSON encoding | 0.07 | 0.07 |
| Cached candidate resets | 43 | 94 |
| Cached integration and events | 73 | 134 |
| Cached total including communication | 118 | 229 |

The nominal monastery message shrank from 24,288,016 bytes to 720 bytes after registration. A full adaptive request still sends multiple messages, including model corrections. In the eight monastery episodes their combined outbound size ranged from 38 to 92 kB. On the largest terrain, restoring the snapshot and stepping physics account for nearly all the remaining time in the isolated batch. Reducing geometry transport further would have limited benefit there.

## Use and verification

With the general pilot directory on the Python path, use a single planner for successive requests. Pass the same public world and packet schema as the [external runner](../../../sandbox/pilot/general/external_run.py).

```python
from scene_cache import CachedPlanner

with CachedPlanner(workers=3) as planner:
    planner.register(world)
    for row in requests:
        scores, used_second = planner.rank(row, policy="adaptive")
```

Register again after edits to geometry, materials, shape definitions, gravity or systems. Each row supplies the current moving state via its demonstrations. The backend supports the pilot's fixed-mesh, impulse-controlled scenes. For articulated resets or dynamic mesh colliders use the original solver. The cached backend preserves the existing encoder's orientation limitations.

From `sandbox`, run `npm run benchmark:scene-cache` with the original external benchmark artifacts, Python environment, CUDA, Node packages and frozen weights installed. Run `npm run check:scene-cache` to compare saved scores, decisions, order, input identities, method timings and dashboard content against local archives. The [reference run](external-budget.md) must be preserved for those comparisons. Rebuilding that reference changes its timing hashes.

The [benchmark](../../../sandbox/pilot/general/scene_benchmark.py) verifies the frozen source and weights. The [MuJoCo control](../../../sandbox/pilot/general/scene_control.py) repeats the unchanged backend. The [raw parity check](../../../sandbox/pilot/general/scene_parity.py) tests frames and contacts for four actions on each of eight meshes, reverses candidate order, rejects missing and stale revisions and changes the reset and inferred physics before returning to the original state. Full score equality covers all episodes. Raw trajectory equality was checked on that subset. The [adjacent timing check](../../../sandbox/pilot/general/scene_pairs.py) repeats 16 adaptive comparisons. The [report generator](../../../sandbox/pilot/general/scene_report.py) rechecks the archived runs and emits the numerical results.
