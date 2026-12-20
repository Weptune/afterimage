# Unfamiliar imported worlds

For corrected physics and an expanded intervention menu, use [Delivery v2](delivery-v2/README.md). The earlier benchmark remains reproducible below.

**Version note.** These are the frozen v1 targets and results. The live sandbox and local import command now use the [revised solver](ACCURACY.md). Keep v1 labels for historical comparisons only. Recheck feasibility before using a v1 goal with the newer solver.

**What can we ask a planner to discover on its own?** A player controls one ball. In the hardest task, a second ball is already moving and must finish inside a marked volume. The planner chooses when and how to intervene. It sees no required contact, waypoint, action order, successful example or time of impact.

This is an offline benchmark for fully observed rigid bodies. Rapier generates the labels. The two development controls are analytic. No learned planner was fitted or evaluated, and no planner was scored on the four test worlds. The [forward-only mesh prototype](../../../docs/evidence/afterimage-mesh-rollout/README.md) uses the fixed collider and sequential impulses for performance measurements.

## The panel

| Test | Development | Held out | What must change |
|---|---:|---:|---|
| Intercept a moving ball | 36 pairs / 72 cases | 24 pairs / 48 cases | Only the velocity sign changes. Every winning plan fails on its twin. |
| Change the environment | 24 pairs | 10 pairs | Identical initial bodies, velocities, actions and goal. Swapping in a different imported collider invalidates every winning plan. |
| Deliver the moving ball | 20 tasks | 11 tasks | Only the final 3D region and deadline are specified. Each task has exactly one winning plan. |

The last two tests reuse motion starts. Never add the three denominators. Compare both members solved at **rank one** first. A deterministic geometry-blind rule must fail at least one member of every world pair. With more guesses it can cover both without understanding what changed.

Development uses terraces, lounge, courtyard, ruins, valley and house. Test uses quarters, town, hall and city. The [source lock](sources.json) pins the original data, companion buffers and derived files. These come from [Godot demo projects](https://github.com/godotengine/godot-demo-projects/tree/64e8cd6dd1495acf1dfa1461d632b9b18abeab0e/3d), [Three.js examples](https://github.com/mrdoob/three.js/tree/979f509e403189f95bd73405ea404170cbf96a24/examples/models/gltf) and [Three.js manual assets](https://github.com/mrdoob/three.js/tree/979f509e403189f95bd73405ea404170cbf96a24/manual/examples/resources/models). Keep the original asset credits and licenses with any redistribution. Downloaded meshes stay in the ignored local cache.

The unit of separation is the source world, including its translations, both motion directions and every plan. Test worlds are larger (30,477–63,720 triangles versus 138–5,088). A test gap can reflect density as well as topology. The split controls project usage, with no guarantee that an external pretrained model has never encountered public assets. Reserve fresh private user worlds for a release claim. Keep the whole panel out of training.

## Rules and checks

* The [sandbox importer](../../src/import.js) bakes visible triangles using world fit (longest dimension 10 m). Textures and materials are stripped before headless import. One fixed triangle collider, gravity 9.81 m/s², no default floor. The two 1 kg balls have radius 0.17 m and CCD. Surface coefficients are standardized. Imported animation, object semantics and real materials are outside this test.
* At most two 2.5 N·s impulses on ball 0, six horizontal headings, one command per slot at 0, 0.3 or 0.6 s. One empty plan, 18 singles, 108 ordered doubles. The planner ranks the same 127 possibilities in every world. Impulses preserve existing motion and spin. The simulator runs continuously for 1.2 s, with eight solver iterations at 120 Hz.
* Interception requires sphere centers within 0.34 m at a scoring tick. This is a discrete geometric predicate. A brief contact between ticks can be missed. Initial positions must be clear. Neither direction may have a zero- or one-action solution, and their success sets must be disjoint. All winners fail in empty space. The flat-ground control replaces the import with a plane at cue support height and keeps the surface coefficients. Only 18/120 cases lose every winning plan on that plane.
* The [generator](generate.mjs) samples from the actual mesh with downward rays and deterministically retains six qualifying pairs per source. Of 1,610 draws, 1,321 failed placement, 50 had a short solution, 174 lacked a solution in one or both directions and five shared a solution. These are selected feasibility tests. Their solve rates do not estimate performance on randomly uploaded scenes. The [world swaps](swap.mjs) align a different support under the cue by translation within the same split. Town yielded zero qualifying swaps as a destination. [Panel lock](panel.json) includes all counts and hashes.
* The [delivery task](delivery.mjs) uses the first qualifying destination in lexicographic order on a 25 cm grid generated from reachable endpoints. The only scoring condition is ball 1's center within 26 cm of the specified point at 1.2 s. Construction requires a center at least 76 cm from passive flight, two non-collinear commands and a contact after the second command with at least 100 ms remaining. All 63 extra controls spending both impulses simultaneously at one allowed slot fail. This is evidence of temporal planning within a finite vocabulary. It does not establish that no continuous single force can succeed. 18/31 deliveries also lose all winners on flat ground.
* Replay in a fresh arena with reversed enumeration checks for contamination between branches. Replays at 240 and 480 Hz retain the original command and scoring times. The robust score requires the **same** proposed plan to win at all three rates. Its ceiling is exact for these 127 plans because only 120 Hz winners can pass. High-rate checks test numerical stability within Rapier. They do not establish physical truth.
* [Evaluation](evaluate.mjs) gives each call a fresh copy of the initial state, final predicate and legal action table. Return a unique ordered list of 16–127 zero-based plan indices. Rankings are committed before scoring. No per-case simulator feedback, file names, split labels or witness traces are provided. This is an open-loop proposal test. It does not measure feedback control, new action generation or live latency. The local files are inspectable, so use trusted rankers and freeze the model and code before running test. Never read the private answer cache from a ranker.

## Results

[Development controls](dev-controls.json) project motion onto the horizontal plane. The velocity-aware control uses the target's initial velocity. The other assumes zero velocity. Both approximate delivery with a single planar collision and ignore mesh geometry.

| Development metric | Ignore motion | Use motion |
|---|---:|---:|
| Interceptions in first 1 / 7 / 16 of 72 | 8 / 26 / 59 | 37 / 66 / 71 |
| Both velocity twins in first 1 / 7 of 36 | 0 / 7 | 12 / 31 |
| Both world variants in first 1 / 7 of 24 | 0 / 2 | 0 / 8 |
| Deliveries in first 1 / 7 / 16 of 20 | 1 / 4 / 16 | 5 / 16 / 18 |
| Robust deliveries in first 7 of 20 | 0 | 5 |

[Integration sensitivity](stability.json) is a larger constraint than these nominal scores suggest. Development delivery winners retained 20/20 at 120 Hz, 17/20 at 240 Hz and 5/20 at 480 Hz. Median target-center error rose from 11.1 cm to 31.2 cm. Across all three rates only 29/72 development and 27/48 test motion cases, plus 5/20 development and 4/11 test deliveries, have a common winning plan. Report the full denominators and the ceiling together. Do not quietly remove these failures.

## Consumer GPU check

[CUDA measurements](scale.json) use an RTX 3050 Laptop with 4 GB. The [probe](scale.py) compares exhaustive and grouped triangle bounding-box searches on 2,032 swept boxes from 127 actual lounge futures, two balls and eight intervals per ball. Bounds include every recorded tick. Morton ordering groups 32 triangles. A shared index skips disjoint pages and groups, with batches of 128 queries and up to 16,384 triangles per page. No nearest-neighbor cap. The complete ordered query/triangle ID arrays matched in every test.

| Same 127 queries of future trajectories | Triangles | Exhaustive | Grouped | Grouped peak allocation |
|---|---:|---:|---:|---:|
| Lounge | 5,088 | 9.33 ms | 17.78 ms | 2.35 MiB |
| 16 spatial copies | 81,408 | 70.48 ms | 29.05 ms | 4.15 MiB |
| 64 spatial copies | 325,632 | 240.81 ms | 24.43 ms | 9.92 MiB |
| Subdivided local triangles | 325,632 | 247.32 ms | 178.14 ms | 13.32 MiB |

Median of five warm runs, including synchronization. PyTorch allocated memory excludes driver and renderer. Static preparation, input transfers, model inference, exact contacts, integration and rendering are outside search timings. Local subdivision costs another 316 ms to build the index. The audit collects all outputs, so memory also scales with overlap count. This prototype is separate from the live editor. AABB equivalence on logged paths does not guarantee coverage on inaccurate predicted paths.

**Next engineering decision.** Keep explicit triangle geometry, share a static spatial index across branches and use exact local checks. Route tiny scenes through the cheaper direct path. Profile dense local contacts and independently moving body count separately from total world size. Before fitting, diagnose the timestep discrepancies on matched traces and add a robust action search. Keep fragile cases visible. Admit new physics families only with a suitable reference simulator or measured data and an error criterion.

## Reproduce

From `sandbox` with Node 24, installed npm dependencies and Python 3. The asset fetch uses the standard library. Only the optional CUDA audit requires NumPy and CUDA PyTorch.

```powershell
..\.venv\Scripts\python.exe -B pilot/unfamiliar/fetch.py
npm.cmd run benchmark:unfamiliar
# Recheck the generated files without rebuilding
npm.cmd run check:unfamiliar
# Optional local GPU audit
node pilot/unfamiliar/sweeps.mjs
..\.venv\Scripts\python.exe -B pilot/unfamiliar/scale.py
```

Generated files live under `test-output/unfamiliar/`. The rebuild checks the pinned panel and stability hashes. The default evaluator runs development controls only. To plug in a module exporting `rank({state,goal,actions})`, run `node pilot/unfamiliar/evaluate.mjs ./my-ranker.mjs`. Append `--test` only after freezing it.

For your own unscored mesh run `node pilot/unfamiliar/local.mjs "C:\path\world.obj" 2`. It samples two motion pairs, reports feasibility and runs the two basic controls. It accepts triangle OBJ, STL, PLY and self-contained geometry-only glTF or GLB. Thin, vertical or unsupported worlds may have no valid placement. The runner reports failure instead of inserting a floor. Personal runs stay outside the locked panel.

