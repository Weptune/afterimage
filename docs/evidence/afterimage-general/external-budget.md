# Adaptive simulation budgets on unfamiliar imports

[Explore the 21 worlds](external-budget.html) · [Results and timing records](external-budget.json) · [Earlier development test](adaptive-budget.md)

**Adaptive kept the observed best-action rate close to always using two models. It fell short of the optimized hybrid's speed.** With all three methods frozen, we screened 29 new public files and evaluated the 21 compatible, distinct imports on a laptop with a Ryzen 5 6600H and RTX 3050. Eight episodes per file produced 1,848 requests. Of these, 1,627 had meaningful differences among actions. We timed all 168 episodes with each planner independently.

## How often did the planner choose a best action?

| Input and method | Best first ↑ | Best in three ↑ | Regret ↓ | Second menus | Candidate rollouts |
|---|---:|---:|---:|---:|---:|
| Rapier hybrid | 73.43% | 86.89% | 8.77% | 0 | 1,536 |
| Rapier adaptive | **74.01%** | 86.94% | 8.13% | 45 | 2,076 |
| Rapier always two | 74.17% | 86.87% | 8.05% | 128 | 3,072 |
| MuJoCo hybrid | 86.19% | 96.09% | 3.62% | 0 | 480 |
| MuJoCo adaptive | **86.69%** | 95.25% | 3.89% | 8 | 576 |
| MuJoCo always two | 86.64% | 95.25% | 3.99% | 40 | 960 |

Each recommendation competes with 11 other actions. A choice counts as correct if native physics scores it within 0.01 of the best available cost. These percentages measure action ranking. Even the best action in a menu can miss the user's objective.

| Adaptive minus comparator, percentage points (paired 95% interval) | 16 imported meshes | 5 imported MJCF files |
|---|---:|---:|
| Optimized hybrid | +0.58 [−0.33, +1.44] | +0.51 [−0.61, +1.89] |
| Always two | −0.16 [−0.66, +0.32] | +0.05 [−1.01, +1.11] |
| Same budget spent randomly | −0.07 [−0.62, +0.47] | +0.32 [−0.30, +1.16] |

The small gaps are encouraging. No equivalence margin was set, and these intervals allow some loss. On the meshes, adaptive reduced mean regret by 0.64 percentage points versus hybrid (95% interval for the reduction 0.08 to 1.32). On MuJoCo, hybrid had the lowest observed regret.

## Did the second simulation help when requested?

| Imported files | Second menus used | Fixes taken | Errors introduced | Fixes missed | Errors avoided |
|---|---:|---:|---:|---:|---:|
| Rapier | 45 / 128 | 22 | 15 | 7 | 5 |
| MuJoCo | 8 / 40 | 6 | 4 | 4 | 4 |

A fix means that running two models turns an incorrect top choice into a correct one. Every column after the menu count is a raw count of requests. On the meshes, adaptive captured 22 of the 29 available fixes while spending 35% of the extra menus. The second model also broke some good choices. On MuJoCo the four fixes missed and four errors avoided canceled in raw counts. File weighting explains the small positive difference in the table above.

For the matched random control we kept each file's exact number of extra menus within each horizon. We calculated the expected score by mixing the two observed outcomes with the probability of receiving a second menu in that group. Adaptive showed no clear net accuracy advantage over this allocation. Its savings relative to always running two models are real, but the case for the particular rule is weaker.

### Limits on physical interpretation

* The controlled ball contacted the imported mesh in 1,491 of 1,536 native candidate rollouts. On the 323 paired mesh requests where the two hidden settings require different actions, adaptive got **both** right 42.4% of the time. Hybrid reached 41.2% and always two reached 41.5%. The corresponding rates across 47 MuJoCo pairs were 38.3%, 38.3% and 36.2%. Picking one good action is much easier than adapting correctly in both versions of the same world.
* Mesh accuracy ranged from 99.06% with hidden mass to 56.34% with shear. Mass and bounce plus friction used 1.5-second horizons. Drag and shear used 3 seconds. The design confounds mechanism, start and horizon, so we cannot attribute the gap to the force law alone. The three policies faced the same combinations.
* The comparison concerns a shared 11-objective batch. For a single prompt a different number of menus could be necessary. All three planners include the frozen learned component. This experiment cannot isolate its contribution against an entirely analytic planner.

## Warm latency on the RTX 3050 laptop

| Input and method | Median | Mean | 90th percentile |
|---|---:|---:|---:|
| Rapier hybrid | 484 ms | 1,817 ms | 5,372 ms |
| Rapier adaptive | 551 ms | 2,008 ms | 6,066 ms |
| Rapier always two | 634 ms | 2,440 ms | 7,314 ms |
| MuJoCo hybrid | 151 ms | 170 ms | 250 ms |
| MuJoCo adaptive | 164 ms | 187 ms | 293 ms |
| MuJoCo always two | 201 ms | 224 ms | 315 ms |

**Against always two**, adaptive cut candidate simulations by 32.4% on Rapier and 40.0% on MuJoCo. Mean wall time fell by 17.7% [14.7%, 21.6%] and 16.7% [12.5%, 20.9%]. Adaptive finished first in 107 of 128 and 35 of 40 paired comparisons against always two.

**Against the optimized hybrid**, adaptive took 10.5% longer on Rapier [7.8%, 15.1%] and 9.7% longer on MuJoCo [0.7%, 17.1%]. The hybrid had a lower mean time on all 16 meshes and four of the five MJCF files. Timing intervals use ratios of means resampled by file. The median of the paired adaptive minus hybrid differences was +17 ms and +13 ms respectively. The initial two-episode-per-file estimate of +3.5% for Rapier understated the difference.

**The penalty is concentrated in requests that run both menus.** On Rapier the median paired adaptive/hybrid time ratio was 1.00 when skipping and 1.38 when spending. On MuJoCo it was 1.04 and 1.27. The planner always pays for calibration and the first menu. Skipping a second menu saves work relative to always running both, while the optimized hybrid skips every second menu.

### Implications for an interactive sandbox

Across the eight smallest meshes by triangle count, median adaptive latency was 197 ms. In the eight largest it was 3.33 seconds. The slowest file by average was Bullet's samurai monastery at 9.95 seconds, even though another scene had over twice as many triangles. At this speed a user editing a complex world would wait several seconds for a fresh ranking.

The [worker path](../../../sandbox/pilot/general/budget_live.py) sends the mesh for one nominal replay, four calibration replays and three workers per menu. The [native worker](../../../sandbox/pilot/general/baseline_solver.mjs) rebuilds its arena when a world is supplied. On the monastery the mesh alone occupies 24.29 MB per JSON message, or 194.3 MB for one menu and 267.2 MB for two, including calibration. This counts the data sent. It does not isolate how much elapsed time comes from serialization, transport, arena construction or simulation.

**Recommendation.** Keep hybrid as the default for interactive work. Offer adaptive where users would otherwise run both models. The next performance test should profile those four costs and compare cached static geometry against this frozen reference with exact score checks. Both planners would benefit from shared setup improvements. Matching hybrid latency would also require reducing or overlapping the incremental work of the second forecast.

## What was frozen

The [freeze record](external-freeze.json) pins the source hashes and parameter digests before this test. The existing 5M V2 backbone, motor residual encoder, inverse probes, 50% replay-error threshold, 1 cm separation threshold, exact score bound, goal costs and three-worker overlap schedule all stayed fixed. No checkpoint selection, retraining, threshold search, solver tuning or model updates took place. The procedural final panel was left alone.

The hybrid calibrates all three alternatives against two demonstrations, then scores a 12-action menu with the best replay. Always two also simulates the runner-up and evaluates the two recommendations by inverse-error-weighted regret. Adaptive runs that extra menu only when the frozen budget checks pass. Each menu is shared by all goals. All three methods use the same optimized implementation and native engines on the same RTX 3050 Laptop GPU computer. The neural inference runs on the GPU. Physics runs on the CPU.

## What “unfamiliar” means here

We screened public source files against the project's earlier mesh, import, scenario and V2 manifests. The [source list](external-sources.json) records exact revisions, URLs and SHA-256 hashes. The [panel manifest](external-panel.json) records inclusion, exclusions and hashes of separated inputs and answers. Absence from those records establishes file-level novelty within the audited project history. It cannot establish that related environments have never appeared elsewhere.

* The mesh group uses public geometry from [Recast Navigation](https://github.com/recastnavigation/recastnavigation/tree/9f4ce64458dfae86e1239c525ddc219c4e9e06f1/RecastDemo/Bin/Meshes), [recast4j](https://github.com/recast4j/recast4j/tree/1fbab80fd14cc4e8207068f60702ba31490b8728/recast-demo/src/main/resources), [Godot](https://github.com/godotengine/godot-demo-projects/tree/64e8cd6dd1495acf1dfa1461d632b9b18abeab0e/3d/global_illumination), [Bullet](https://github.com/bulletphysics/bullet3/tree/d3afe76132fc76b0f9b2359cbaef47a3766e7fbb/data), [Three.js](https://github.com/mrdoob/three.js/tree/dc6e1634f733545c368362193f0be0725b603b1d/examples/models/gltf), [PlayCanvas](https://github.com/playcanvas/engine/tree/02f355152a79ec95c50d1f9e6c80790df963746d/examples/assets/models) and [Habitat-Sim](https://github.com/facebookresearch/habitat-sim/tree/57ee4941dc4765240f0f91f70b2c97a919bf9038/data/test_assets/scenes). The [import harness](../../../sandbox/pilot/general/external_mesh.mjs) uses the sandbox's geometry importer, fits the largest dimension to ten meters and orients three Z-up assets. Static triangles are retained. Materials, animations, original scripts and game-specific rules are outside this test.
* Each scene receives a moving target and a controllable ball. Starting positions use ground rays and clearance checks without testing candidate success. For four starts we vary mass, quadratic drag, bounce together with friction, or shear. Each start has two hidden settings with identical resets, actions and goals. One or two impulses steer the ball. The objective templates are oriented toward the initial target direction. Effects and objectives reuse development concepts, so this test primarily addresses geometry transfer.
* Five [Gymnasium MJCF models](https://github.com/Farama-Foundation/Gymnasium/tree/dba3a9f4e20d054995baa785748260a6f61ae9ff/gymnasium/envs/mujoco/assets) passed the adapter checks. Hopper, inverted pendulum, inverted double pendulum, reacher and swimmer retain their own mechanisms and controls. We set the timestep to 1/120 s, use three normalized commands and vary the last link's mass and inertia by factors 0.72 and 1.44. On reacher the second arm link receives the payload so the separate target is unaffected. Afterimage scores motion of the first dynamic shape and interaction objectives. We measure action ranking under hidden payload variation. Gymnasium's original rewards are outside the test. Pendulum and arm mechanisms are familiar from prior work.
* Eight of 29 candidate files were excluded before prediction. Two used Draco, three used meshopt, one had no visible triangle mesh, one repeated all 884 normalized vertices of another level, and one MJCF had multiple geometries on one moving link. Files already recorded in prior DeepMind Control Suite experiments had been removed before this 29-file panel was created.

## Scoring and timing

The [packager](../../../sandbox/pilot/general/external_data.py) stores demonstrations separately from native outcomes. The [prediction runner](../../../sandbox/pilot/general/external_run.py) sees only nominal worlds, initial states, two demonstrations, goals and action menus. The offline [evaluator](../../../sandbox/pilot/general/external_report.py) checks input identities and the frozen implementation, verifies the selected branch for every request and scores native costs.

Each file contributes eight physical episodes and 11 objectives per episode. Regret is excess cost divided by the menu's range. We exclude ranges of 0.01 or less from ranking but count all episodes when measuring work. We average within each file and weight files equally. Intervals use 10,000 paired bootstrap samples of files. Multiple goals share trajectories, and neither the 16 mesh files nor the five MJCF files represent arbitrary worlds.

Two public episodes per file were preassigned to timing, one at 1.5 seconds and one at 3 seconds. All three methods ran independently in randomized order after warmup. The remaining six episodes per file initially shared calibration and candidate simulations for offline scoring. The first 42 timed episodes used the extra menu in 10 cases, a smaller share than 53 of 168 overall. We then measured every remaining episode independently, using each of the six possible planner orders once per file. We checked that every method reproduced its original scores and decisions exactly. The initial timing subset remains available under `initialTiming` in the results. The second forecast remains behind a lazy callback so it cannot enter the decision to spend more. Warm wall time includes packet encoding, calibration, native simulation, worker communication and action ranking. It excludes original file import, loading, rendering and extra verification of a selected action. The sample has one measurement per method per episode. Averages can be dominated by very large files.

## Reproduce

With the repository Python environment, CUDA, Node dependencies, frozen checkpoints and previous manifests installed, run `npm run benchmark:external-budget` from `sandbox`. This fetches only the pinned data files into the local cache, checks source hashes, reconstructs the panel, replays the frozen predictors and rebuilds the results. Use `-- --resume` only for interrupted runs of this same panel. `npm run check:external-budget` rescores cached predictions and checks the dashboard without downloading files or running inference. Timings in this report refer to the recorded run.
