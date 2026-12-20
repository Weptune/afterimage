# Afterimage · A local tool for searching possible futures

**Proposed direction, 18 December 2026.** Open a scene, ask what could happen, replay the answers, then edit the scene and test them again. Start with creators of physics puzzles, marble runs and mechanical animations. The underlying problem is shared with robotics, but an animation, a game bug and a robot maneuver require different kinds of verification.

## What actually ran on the laptop

The [test scene](blocks.xml) has a rolling ball, two red blocks, a blue block and a floor. The query was to topple both red blocks by 1.2 seconds while keeping blue upright and within 2 cm of its initial center throughout. The [probe](probe.py) loaded the MJCF file, varied launch speed from 1 to 6 m/s and angle from −10° to +10° on a 32 × 33 grid, and evaluated 300 physics steps per launch. The query was coded directly. This used MuJoCo 3.17 on the CPU, independent of the transformer study.

**1,056 trajectories took a median 1.92 seconds on four CPU threads and 5.79 seconds on one.** All six passes agreed on every outcome. Of 189 shots that toppled both red blocks, 60 also protected blue. These are grid counts, not real-world probabilities. The [timings](probe.json) include simulation and scoring, excluding loading, search refinement, rendering and language processing.

The [follow-up](replay.py) checked all 60 successes under a 9 × 9 grid of nearby launches (speed ±3%, aim ±1°). These additional 4,860 simulations are outside the quoted time. Three [replays](replays.json) were verified independently by stepping MuJoCo from the initial state.

| Straight launch | Nominal outcome | Successful variations |
|---|---|---:|
| 1.806 m/s | Lowest speed that met both conditions | 53 / 81 |
| 2.290 m/s | Lowest speed among the most reliable grid solutions | 81 / 81 |
| 3.419 m/s | Topples both red blocks but moves blue | 16 / 81 |

This small example shows why ranking by robustness can change the answer. The 81 cases were used to choose the winner. They do not establish performance on fresh disturbances. We have yet to test large scenes, arbitrary imports, automatic prompt translation or game scripts. Reproduce from the project root with `.\.venv\Scripts\python.exe -B docs\evidence\afterimage-world-search\probe.py` and `.\.venv\Scripts\python.exe -B docs\evidence\afterimage-world-search\replay.py`.

## The demo I would build first

A designer opens a marble-run level they made elsewhere. A switch is supposed to gate the exit. They ask, “Can the ball reach the exit without touching the switch? Change only release position and speed.”

1. Highlight the exact ball, exit and switch. Show a small editable query with the legal action ranges, a five-second horizon, exit crossing and zero switch contacts. Flag missing colliders and any gate logic the importer cannot run.
2. Simulate a batch in the background. Draw the paths as translucent trails and collapse near-duplicates. Return one replay per distinct route, a close miss and the original intended solution. A hundred tiny variations of one bounce count as one route.
3. Scrub two outcomes in sync. Highlight the first differing contact. Re-run a small intervention to check whether that contact actually explains the shortcut. Show what changes when launch position varies by a few millimeters.
4. Let the designer move a rail. Replay every saved exploit, then search again for new ones. Save the scene revision, actions, seeds and pass conditions as regression tests. Recheck in the original engine before calling it a bug in that game.

The satisfying moment is when a tiny edit closes a shortcut while the intended solution still works. If the search finds no shortcut, report the range and count tested. A finite search cannot prove impossibility.

## What already exists

| Precedent | What it rules out as a broad novelty claim |
|---|---|
| [Many-Worlds Browsing, Twigg and James](https://graphics.cs.cmu.edu/projects/mwb/) | Running many physics simulations and interactively browsing and changing their outcomes dates back to 2007. |
| [Blender Trickshots](https://mikhail-matrosov.github.io/trickshots-manual/) | A creator can already specify a sequence of contacts and search scene parameters for a valid animation. |
| [GoliathOS](https://goliathos.dev/) and [EmbodiedGen](https://github.com/HorizonRobotics/EmbodiedGen) | Prompt-based scene creation, visual editing and simulation-ready assets already have implementations or public product claims. |
| [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/what_is_genesis.html) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Importing physics assets and parallel simulation are available foundations. Benchmark them before writing a new solver. |
| [VerifAI](https://verifai.readthedocs.io/en/stable/tutorial.html) and [Simify](https://rai-inst.com/wp-content/uploads/2026/09/Test-Time-Spatial-Reasoning.pdf) | Searching simulation for violations or successful physical arrangements is established. |
| [DSAGE](https://arxiv.org/abs/2206.04199) and [surrogate-assisted human–robot scenario generation](https://arxiv.org/abs/2304.13787) | A learned approximation guiding search toward diverse outcomes is also established. |

This is a targeted prior-art check. Product claims above are vendor descriptions. I have not benchmarked those products or established that a specific architecture is novel. A credible product advantage could come from the combination of **fast local search, transparent imports, distinct replayable answers and regression tests that survive edits**. Measure it against a creator using the closest existing workflow.

## Import is the central feature

Use one internal description with stable object IDs, hierarchy, units, coordinate frame, shapes, visual meshes, colliders, materials, constraints, controls and event regions. Preserve source IDs and an explicit origin for each property, such as supplied, estimated, defaulted or overridden. Store edits separately so a reimport can preserve annotations. Prompt construction and drag-and-drop should produce the same validated operations on that description.

| Depth | Initial target | What a successful import promises |
|---|---|---|
| Visual | GLB/glTF first, then OBJ, STL, FBX and other formats through converters | Load visible geometry and hierarchy where available. Surface ambiguous units, welded objects, missing collision shapes and inferred properties. Let the user mark dynamic bodies, triggers and allowed actions. |
| Simulatable | Native MuJoCo MJCF first, then a documented subset of URDF and USD Physics | Preserve supported masses, joints, collision filters, constraints and actuators. Run a reference replay. Fail explicitly on behavior-critical unsupported features. |
| Engine-connected | One native bridge selected with actual game developers | Keep scripts and controller state in the original project. Capture or reconstruct a reset, apply legal inputs, collect events and rerun finalists. A mesh export alone cannot answer questions about game logic. |

An ordinary geometry file may contain no meaningful dynamics. [Khronos lists glTF physics extensions separately](https://github.com/KhronosGroup/glTF/blob/main/extensions/README.md), while [USD Physics defines schemas for physical properties](https://openusd.org/dev/api/usd_physics_page_front.html). Even a detailed physics file can behave differently in another solver. Track import fidelity separately for visual appearance, collisions, motion and event agreement. Use an inspection overlay and a short calibration replay. Never silently execute embedded code from a user file.

Count support by **how many user scenes reach a correct first replay**, alongside a format matrix. A long extension list is easy to inflate. A useful importer can say exactly why an answer might change.

## How to get relevant answers

- **“Can this happen?”** Search legal actions for a verified example. Show the actual inputs required and a nearby failure.
- **“What else can happen?”** Group by ordered contacts, triggered regions and final state. Show a few representatives. Inspect alternatives inside each group.
- **“What would make this reliable?”** Search for an action or small scene edit that works across a specified range of disturbances. Retest on fresh perturbations.
- **“How likely is this?”** Require a distribution over inputs, physical parameters and behavior. Use separate evaluation samples. The fraction found by an optimizer is a biased estimate of real incidence.

Start with a fixed action and event vocabulary. Map prompts into an editable structured query. Give the user a direct manipulation fallback when an object name or condition is ambiguous. Simulate state only, score events, keep snapshots and render just the selected paths. Allocate the GPU to large parallel batches where it helps. Measure a multithreaded CPU solver on the same task first. Stream partial answers as they arrive.

## How the learned world model could earn its place

The current transformer consumes three planar demonstrations and predicts 20 positions for a disk in a four-rail arena. Its fixed input, horizon and action space cannot directly simulate an imported articulated 3D scene. The reusable pieces are the demonstration protocol, explicit actions, trajectory scoring, paired counterfactuals, evidence swaps, timing harness and the distinction between a plausible forecast and a useful decision. Existing MuJoCo and browser experiments provide local examples of scene control and replay.

**Research hypothesis.** After a creator makes a local edit, a small model conditioned on a few engine replays can reuse valid branches and prioritize the ones worth recomputing. This might recover more distinct verified outcomes within a fixed time than a warm-started conventional search. A key risk is missing an entirely new route because the old branches no longer represent the changed world.

One candidate architecture encodes bodies, joints and contacts as a graph. For each cached trajectory, predict the earliest event affected by the edit, which objects interact afterward, and uncertainty over downstream events. Branch from a valid snapshot only when the simulator state can be faithfully restored. Keep a budget for fresh proposals and send uncertain and promising branches to the reference engine. Verify every reported success from the beginning. Use direct simulation wherever it wins. The hypothesis needs a more specific literature review before a novelty claim.

Compare against parallel random search, cross-entropy optimization, a diversity archive, cached replay plus fresh search, geometric contact invalidation, and a generic learned surrogate. Give them identical legal actions, objectives, scene information, wall time, hardware and verification costs. Include model loading and calibration. Evaluate unseen creators, scene families and edit types. Count missed new routes, duplicates and incorrect transfers to the source engine. Measure direct search as well as speedups after repeated edits.

## Decision gates

1. **Feasibility.** Load one real MJCF and one user-authored GLB with an explicit physics overlay. Find and replay a requested event, then rerun after an edit. Keep unsupported logic visible. The small local [probe](probe.py) tests just the underlying batched physics and scoring.
2. **Usefulness.** Ask five creators to bring their own scenes. Watch them reproduce a desired shot or find a shortcut, change the design and save the replay. Record time to first useful result, manual corrections, wrong answers and whether they use it again. This is a proposed test, not evidence of demand.
3. **Local performance.** Start with a proposed target of a first verified result within two seconds on solvable small scenes and three distinct verified routes within ten seconds where three are known to exist. Publish success rates, p50/p95, end-to-end memory and scene complexity on the 3050, a 6 GB 4050 and an 8 GB 3070. Include cold and warm loads. Revisit targets based on creator feedback.
4. **Research.** Require a substantial repeatable advantage over the strongest baseline at equal wall time across new scenes. A useful initial target is twice as many distinct verified successes in the same budget, with comparable replay reliability. If ML loses, ship the faster search and investigate the failure before spending on scale.

Do not promise universal game import, calibrated real-world safety, arbitrary video generation or a new state-of-the-art physics engine from this pilot. Start with one workflow whose answer a creator can check for themselves.
