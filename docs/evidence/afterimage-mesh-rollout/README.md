# Afterimage · Mesh rollout on a 4 GB RTX 3050 Laptop

The [six-size follow-up](../afterimage-mesh-scaling/README.md) repeats these workloads from 301K to 100.63M parameters and tests smaller previews with more moving bodies.

**Can the laptop run the network fast enough to consider thousands of plans?** With two moving balls and cached scenery, a forward pass over 3,553 plans took **79.72 ms median, 80.87 ms p95** across 200 calls. All ten imports fit. Repeated inference was most sensitive to the number of moving bodies.

**Can it predict a collision or find a valid plan?** That remains untested. The 301,288 parameters are randomly initialized. No training, checkpoint changes, goal scoring, action selection or editor integration occurred. Keep Rapier as the execution and verification engine.

## Try a file locally

From the repository root with the sandbox npm dependencies installed, Node and a CUDA-enabled PyTorch environment available, run

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_mesh_session "C:\path\world.glb"
```

The [import adapter](../../../sandbox/pilot/unfamiliar/mesh-inputs.mjs) uses the sandbox's world fit, which rescales the scene. It accepts collision geometry from OBJ, STL, PLY or self-contained glTF/GLB. It places two pairs of balls with opposite target velocities to make four starts, without filtering by action success. If placement fails, the command reports the failure. The local report is written to `sandbox/test-output/unfamiliar/mesh-inputs/local-profile.json`. Each new personal run replaces the local sample and report. No pinned results are overwritten.

## Implementation

1. [MeshRollout](../../../afterimage_wm/mesh_rollout.py) builds a sparse, sorted grid of triangle surface samples on the GPU. It skips degenerate faces, tests candidate cells in chunks and keeps the closest face to each retained cell center. Each 16-channel code represents an offset to the surface, a winding-independent plane orientation and the collider material. Default pitch is 12.5 cm. The grid is independent of how many plans are evaluated.
2. The [common transition](../../../afterimage_wm/rigid_probe.py) receives initial poses, velocities, inertias, geometry, gravity and floor state. The [action adapter](../../../afterimage_wm/mesh_inputs.py) supplies a tensor of impulses in N·s with shape [plans, steps, bodies, 3]. Eight 150 ms transitions cover 1.2 s. At each boundary the model adds the command times inverse mass to the current velocity of a dynamic body. Delivery v2 ticks 0, 36, 54 and 72 at 120 Hz align exactly. Off-grid commands are rejected.
3. At each step the network queries geometry along the post-impulse ballistic arc at its start, midpoint and end. Each sample uses the center and six axial offsets at the bounding radius, with eight interpolation corners each. The 168 corner lookups per body feed the body representation before dense directed pair messages and two width-96 attention blocks. The model predicts corrections to free flight and four event logits per interval for each body pair and each body's static contact. No future simulator pose, goal, action witness or scene ID enters the network.
4. [MeshSession](../../../afterimage_wm/mesh_session.py) owns the field and a fixed-shape CUDA Graph. It accepts changing starts, gravity and command batches, discards padding on the final batch and returns independent CPU outputs. Create a new session when geometry, material, weights, floor presence, body count or time grid changes. Use it serially. CPU uses eager inference.

```python
from afterimage_wm.mesh_inputs import scene, schedules
from afterimage_wm.mesh_rollout import MeshRollout
from afterimage_wm.mesh_session import MeshSession

state, mesh = scene("city")
model = MeshRollout().eval().requires_grad_(False).cuda()
runner = MeshSession(model, state, mesh, batch=512)
plans = schedules().pin_memory()
terminal = runner.predict(state, plans)  # [3553, 2, 13]
states, pairs, static = runner.predict(state, plans[:128], full=True)
```

## Measured performance

[Session measurements](session.json) use four starts per scene in order, repeated five times. Each call includes live state copies, pinned command transfer, seven batches of 512, and transfer of all final 13-component states to the CPU. The median for each world fell between 79.31 and 80.11 ms. Session creation took 239–313 ms including upload, field construction, three warmups and graph capture, after CUDA initialization. Setup peaked at 81.66 MiB. Cached calls peaked at 18.71–20.48 MiB across successive worlds with one shared preparation stream. File parsing, placement, goal evaluation, exact replay and rendering are outside the timings.

[Component measurements](profile.json) use synchronized wall time on PyTorch 2.6.0+cu124, FP32 state and FP16 autocast. Each graph result uses 20 warm replays with resident inputs. Eager timings use five repeats. Build timings are the first encode of each configuration after device warmup and exclude host upload. Allocation figures are peak PyTorch allocated memory in each measurement window. They exclude driver and other process usage. The component harness uses different streams, allocation lifetimes and warmups from the session harness.

| Static world | Input triangles | Occupied cells | Cache MiB | Build ms | 128 plans ms |
|---|---:|---:|---:|---:|---:|
| Terraces | 138 | 6,265 | 0.24 | 8.48 | 5.21 |
| City | 36,930 | 24,382 | 0.93 | 9.69 | 4.20 |
| Quarters | 63,720 | 39,717 | 1.52 | 12.61 | 4.28 |
| City subdivided twice | 590,880 | 24,207 | 0.92 | 41.89 | 4.23 |
| City tiled 4 × 4 | 590,880 | 390,196 | 14.89 | 100.79 | 4.40 |
| City tiled 5 × 5 | 923,250 | 609,760 | 23.26 | 170.17 | 4.24 |

Across the ten original imports the 128-plan median ranged from 4.20 to 5.21 ms, compared with 49.84–77.04 ms eager. The largest three rows are synthetic stress tests. Subdivision increases triangle density. Tiling increases spatial extent while the two balls remain in the original region. The 5 × 5 build peaked at 336.48 MiB. These results leave dense local clutter and long-distance traversal open.

| City bodies | Branches | Mesh ms | Geometry disabled ms | Mesh peak MiB |
|---:|---:|---:|---:|---:|
| 2 | 128 | 4.20 | 2.80 | 32.98 |
| 8 | 128 | 10.61 | 5.10 | 54.00 |
| 16 | 128 | 21.80 | 11.18 | 86.54 |
| 32 | 128 | 53.98 | 32.99 | 161.60 |
| 64 | 32 | 39.16 | 28.63 | 110.56 |

Additional bodies are translated copies for cost testing. Pair messages and attention grow quadratically. The 64-body row uses fewer branches. With two bodies, 512 and 1,024 branches took 11.13 and 20.38 ms. The full menu took 78.63 and 82.33 ms respectively in this fixed-start test, so the session uses 512. A useful next comparison is sparse swept-neighbor selection against this dense reference, checking missed contacts as well as latency.

## Geometry coverage and limits

The [separate coverage audit](coverage.json) uses 6 development imports × 4 starts × 16 evenly spaced plans × 8 intervals × 2 balls. [Rapier](../../../sandbox/pilot/unfamiliar/mesh-coverage.mjs) supplies interval start states and new static collision events. The [audit](../../../afterimage_wm/mesh_coverage.py) replaces codes with occupancy indicators. It asks whether any probe has a nonzero interpolation weight on occupied geometry. The profiler never reads these audit records.

| Pitch | New-contact intervals with signal / 2,168 | All intervals with signal / 6,144 | City cache MiB |
|---|---:|---:|---:|
| 25 cm | 2,168 | 5,713 | 0.22 |
| 12.5 cm | 2,168 | 5,455 | 0.93 |
| 6.25 cm | 2,163 | 5,310 | 5.50 |

At 12.5 cm, center-only samples covered 1,937 positive intervals and the start-only stencil covered 1,919. Nearby geometry can be a different face from the one struck. A nonzero reading is common without a new collision. These numbers measure access to geometry at known start states. They cannot establish event accuracy or error accumulation during imagination.

The current input is one uniformly materialed static mesh plus primitive bodies. Moving concave meshes, articulated mechanisms, scripts and per-face materials remain unsupported. A single cell can merge nearby surfaces. A finite set of probes can miss a fast encounter. Subdivision can slightly change occupied cells. A guard rejects builds above six million candidate face-cell pairs. This depends on triangle bounding boxes and pitch, so triangle count alone cannot predict whether an import fits. Training memory and browser performance are unmeasured.

## Reproduce the panel

Use the [unfamiliar-world assets and start cache](../../../sandbox/pilot/unfamiliar/README.md). On a fresh checkout run the two commented preparation commands once. The first export supplies the Python example above.

```powershell
Push-Location sandbox
# ..\.venv\Scripts\python.exe -B pilot/unfamiliar/fetch.py
# node pilot/unfamiliar/build.mjs
node pilot/unfamiliar/mesh-inputs.mjs
node pilot/unfamiliar/mesh-coverage.mjs
Pop-Location
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_mesh_rollout
.\.venv\Scripts\python.exe -B -m afterimage_wm.mesh_session
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_mesh
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_mesh_session
.\.venv\Scripts\python.exe -B -m afterimage_wm.mesh_coverage
```

[Structural tests](../../../afterimage_wm/check_mesh_rollout.py) cover CPU and CUDA, independent branches, permutation, translation, geometry changes, winding, static bodies, timed impulse causality and all 3,553 free-flight schedules with the learned residual disabled. Session checks change starts and commands, compare with eager results, verify partial batches and preserve previous outputs. The ten worlds were used for profiling. No planner was evaluated on test goals.

