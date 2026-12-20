# Frozen imported-world evaluation

[Checkpoint and protocol lock](freeze.json) · [Source URLs](sources.json) · [Scene hashes](scenes.json) · [All starts and goals](panel.json)

## What changed

The test changes the imported geometry, positions, velocities and destinations. The solver, physical parameters, two spheres, action set, scoring rule, model and analytic heuristic are fixed. This probes transfer within the Delivery v2 task. It cannot establish transfer to unseen physical laws, general game logic or arbitrary user objectives.

The frozen model is the 5,028,328-parameter explicit collision response checkpoint from the [previous comparison](../afterimage-mesh-response/README.md). The archive stores the original checkpoint and source files. The runner verifies SHA-256 hashes against the archive and local files before and after timing, loads the archive strictly, disables gradients and uses inference mode. There is no fitting or adaptation.

## Selection

1. Select 12 external GLBs at pinned revisions from PlayCanvas, Babylon.js and Khronos. The source manifest records the actual URLs and digests of the geometry-only conversions. Strip rendering payloads and use the sandbox's fitted static collision mesh. Tropical Island requires Draco and Church uses compressed geometry with an extra buffer. Both were excluded before placement. Check that the ten remaining triangle meshes have distinct hashes and no matches in the previous ten-world panel.
2. Draw four valid starts per mesh with the frozen placement routine and fixed world-specific seed, alternating the target's velocity sign across the four layouts. No contact or planner-success filter determines these starts.
3. Construct goals offline with the original [certifier](../../../sandbox/pilot/unfamiliar/delivery-v2/certify.mjs). It checks support, solver agreement, a real setup displacement, contact after the second push, and resistance to shortcuts including reversed order and a combined impulse. Retain up to two goals requiring different initial actions at each start. Keep empty starts in the manifest. All ten worlds were checked. FPS Map and Underwater yielded no qualifying goals. The other eight produced 29 goals on 18 starts. This panel measures conditional performance on known-solvable goals. It cannot estimate how often an arbitrary requested goal is possible.
4. Seal the per-start goal list and the hash of the certificates. During evaluation the planners receive the current state, geometry, action menu and requested goal. The offline winning plan IDs and traces stay outside the timed runner. After all decisions, the audit rechecks the task hashes and the first successful ranks against all recorded orders.

## Compared systems

* **Afterimage** evaluates all 3,553 schedules in groups of 512 with eight sequential rollout steps, FP16 autocast and CUDA Graphs. It shares the scene encoding across requests. Each query recomputes the terminal state of the target for every plan, transfers results to the CPU and stably sorts by predicted 3D distance to the requested point.
* **Analytic motion** runs the original [motion heuristic](../../../sandbox/pilot/unfamiliar/controls.mjs). It estimates planar approach, impact and subsequent coasting, then sorts the same menu. It ignores mesh impacts in the estimate.
* **Physics search** uses conventional random shooting without replacement. The NumPy permutation uses seed 39701 plus the zero-based goal index and is recreated for each timing repeat. It has no heuristic. This is a simple single-worker baseline. Optimized parallel, adaptive and GPU physics planners remain untested.

All three use the same persistent serial Rapier verifier. Every candidate starts from the same state. A valid plan puts the unactuated target within 14 cm of the requested center after 1.2 seconds in **each** of three live simulations at 120, 240 and 480 Hz. A failed rate immediately rejects the plan. A verified plan immediately ends the search. Agreement here is internal to one simulator.

## Measurement

The primary score divides verified successes by total wall seconds across three passes at a 64-plan limit. Every goal rotates through all three planner positions. This counts failed searches and includes ranking, synchronization, communication with the solver, and live verification. Repeats measure timing variability on the same goals and seeds. They do not add independent examples.

The 16-attempt estimate removes only the simulator time after attempt 16 from the same measured query. On the first pass a failed 64-attempt query continues from attempt 65 until success or exhaustion. The full-search time includes the continuation call. Scene initialization, model loading, warmups, import, task certification and logging are outside the query timer. The setup estimate charges each planner one solver initialization per scored mesh, plus a GPU session per mesh for Afterimage, over one average pass. The model is already loaded for that estimate.

## Reproduce locally

From the project root with the original frozen archive, checkpoint, mesh inputs, installed sandbox dependencies and CUDA Python environment present, run the following in PowerShell. The first four commands validate or reconstruct the panel. The timing step replaces the local timing artifacts, so keep a copy of an earlier run when comparing machines.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.freeze_delivery
.\.venv\Scripts\python.exe -B -m afterimage_wm.fresh_assets
node sandbox/pilot/unfamiliar/fresh-scenes.mjs
node sandbox/pilot/unfamiliar/fresh-build.mjs
.\.venv\Scripts\python.exe -B -m afterimage_wm.fresh_eval
.\.venv\Scripts\python.exe -B -m afterimage_wm.fresh_report
node sandbox/pilot/unfamiliar/fresh-chart.mjs
```

The local archive and complete ranking arrays are under `runs/frozen-delivery-v1`. Geometry and certificates are under `sandbox/test-output/unfamiliar/fresh-v1`. The report directory contains manifests, the timing log with order digests, and the audited summary. Assets and model weights are external to the report.

