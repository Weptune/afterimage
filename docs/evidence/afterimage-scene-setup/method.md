# Measuring scene startup on the frozen delivery planner

## What changed

The previous [PrefixSession](../../../afterimage_wm/prefix_session.py) built a graph for a full query for every new scene. The new [SceneSession](../../../afterimage_wm/scene_session.py) captures one batch of one simulation step and replays it 37 times per ranking. It reuses the same action tree, CUDA graph, buffers and compiled kernels for each new scene. Each query still evaluates all 3,553 schedules and recomputes every prediction. No action rankings, predictions, encoded worlds or simulator outcomes are cached between requests for reuse.

Scene replacement uses the frozen mesh encoder and the same interpolation kernel. Each new field gets a fresh origin, feature values and cell index. The index is cleared in full, with zero reserved for empty cells. CUDA graph pointers remain valid because the buffers have fixed capacity. The default grid holds 96 × 96 × 96 cells, sufficient for these fitted models at 0.125 m pitch. Its FP16 feature array and integer index occupy about 30.4 MiB. A larger grid can be requested up to four million cells. An invalid replacement disables prediction until a valid scene is installed.

The [parity test](parity.json) compares both bodies' terminal states bit for bit against the original full rollout on all ten imported worlds. It includes a translated collider with changed friction and restitution, recovery after rejecting an oversized mesh, return to the original world, and a menu mutation. The [freeze manifest](../afterimage-fresh-delivery/freeze.json) covers the original architecture, solver, action set and checkpoint. Every benchmark run verifies it before and after execution.

## What the timers cover

* The [old profile](profile.json) and [new profile](profile-reuse.json) use synchronized wall intervals around each stage of session construction. Capture entry includes synchronization and garbage collection. First-world measurements include lazy initialization. Subsequent averages use seven world changes. Instrumentation can affect timings, so the actual planner comparisons use uninstrumented construction.
* The main comparison starts from the [previously imported triangle data](../afterimage-fresh-delivery/protocol.md). It counts the Node verifier process launch, mesh file reads and hash checks, three Rapier worlds per scene, input transfer, surface encoding, menu construction, CUDA kernel compilation, warmups, graph capture, ranking, verification and failed searches. This includes the first scene. The model-inclusive metric additionally charges each neural process for checkpoint validation, loading onto the GPU and preparing the menu. The scene-only metric assumes the model and menu are already loaded.
* Python interpreter startup, module imports, original GLB conversion, offline task generation and post-run auditing are excluded. The first-query duration includes the first scene, model load and the first search, whether it succeeds or fails. This measures planner initialization from prepared meshes. It does not measure opening the desktop application or parsing raw user files.
* The grouped workload opens each of eight worlds once and runs its goals three times, giving 87 requests. The single-pass view retains each world's first set of requests and charges all eight setups once. It is a subset of the grouped timings. The switching workload reorders the same 29 goals in round-robin order and constructs the scene for every request. It retains the model, the solver process and the reusable session within the trial.
* The two main planners run in separate processes, three trials per workload. The launch order reverses in trial two. The old per-world PrefixSession has one grouped reference run. Pooled rates divide total verified successes by total measured seconds. Repetitions measure timing variability on these tasks. They add no new generalization evidence.
* Both planners stop on the first success or 64 attempts. Success requires a single plan to finish within 14 cm of the target at 120, 240 and 480 Hz. The evaluator checks every action permutation digest, success decision, winning plan, rank, attempts and simulator call count against the previous evaluation after timing. Exact simulator distances may vary with solver reuse order. Every recorded successful distance must meet the tolerance.

## Use

The new session is opt-in. It uses the existing Windows CUDA 12 kernels and the two-body, 512-candidate batch contract. Use it serially with a frozen model. Switching worlds requires the same model, command menu, floor setting, grid pitch and buffer capacity. For a changed state or gravity, pass the new public state directly to predict.

```python
from afterimage_wm.scene_session import SceneSession

session = SceneSession(model, initial, mesh, commands)
terminal = session.predict(initial, commands)
session.replace_scene(other_mesh)
other_terminal = session.predict(other_initial, commands)
```

## Reproduce

From the project root with the existing frozen delivery archive and scene data, use the project's CUDA virtual environment. Run each command sequentially. The scripts replace timing artifacts in this directory.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_setup
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_setup --reuse
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_scene
.\.venv\Scripts\python.exe -B -m afterimage_wm.benchmark_scene prefix group
foreach ($trial in 1,2,3) {
    $methods = if ($trial -eq 2) { 'analytic','reuse' } else { 'reuse','analytic' }
    foreach ($method in $methods) {
        .\.venv\Scripts\python.exe -B -m afterimage_wm.benchmark_scene $method group --trial $trial
    }
    foreach ($method in $methods[1,0]) {
        .\.venv\Scripts\python.exe -B -m afterimage_wm.benchmark_scene $method switch --trial $trial
    }
}
.\.venv\Scripts\python.exe -B -m afterimage_wm.report_scene
```

