# Where the frozen world model loses collision accuracy

[Inspect all 56 trajectories](inspect.html) · [Summary](summary.json) · [Individual measurements](cases.json) · [Decoder events](events.json) · [Original planning benchmark](../afterimage-multibody/README.md)

The first large, recoverable error is already present **before the first collision**. Replacing only horizontal positions and velocities with reference values once, at the start of the first impact interval, halves median final error from **24.1 to 11.9 cm**. Later contacts accumulate delay. Even when the right bodies collide, errors in outgoing velocity and subsequent motion carry through to the endpoint. The mesh encoding helps on some worlds but responds strongly to the arbitrary vertical alignment of the voxel grid.

This is a forward-only diagnosis on the RTX 3050 Laptop GPU. The production model, sealed checkpoint and planners are unchanged. No training or parameter search was performed.

## Scope and controls

The same 56 successful action sequences as the earlier replay were executed for 1.2 seconds in the full 120 Hz Rapier world, the frozen 5,028,328-parameter model (eight 150 ms steps) and the 120 Hz CUDA approximation. Rapier is the benchmark reference. The CUDA screen fixes height and approximates rolling, slip and sphere impacts while ignoring static triangles. The model uses a mesh field and explicit swept sphere impulses. The checkpoint was trained on two bodies. These layouts use 3, 4, 6 or 8 dynamic spheres on eight static imported assets held out of training and previously used for evaluation.

53 trajectories were selected by the guarded planner, which starts from a GPU physics shortlist. The other three are independently constructed solutions for its misses. This selection can favor the GPU screen. Results describe these actions, with no claim about arbitrary scenes, real physics, planning throughput or the probability of solving new goals. Counts within 14 cm below compare predictions to simulated endpoints, separate from success against the requested goal.

| Cases | Model median | GPU median | Model within 14 cm | GPU within 14 cm |
|---|---:|---:|---:|---:|
| All 56 | 24.1 cm | 9.3 cm | 7 | 30 |
| 43 without a mesh requirement | 23.9 cm | 4.5 cm | 7 | 30 |
| 13 requiring the imported geometry | 39.7 cm | 35.1 cm | 0 | 0 |

The GPU estimate is closer on 44/56 trajectories overall. On the mesh-required subset the model is closer on **8/13** despite having a worse median. A few large misses matter. Mean errors on that subset are 56.2 and 54.5 cm respectively.

As a control, rotate only the last push by one available heading at the same magnitude and time, then replay the changed action against its own reference. Median errors are 19.6 vs 2.0 cm. Many targets barely move. Comparing the **change vector** between the selected and rotated actions against the reference change gives 21.6 vs 7.6 cm. With no push at all the endpoint errors are 17.0 vs 2.0 cm. This supports a motion problem even without a successful collision chain. These paired checks reuse the same layouts.

## 1. Error arrives before contact

All boundaries are on the neural step grid. “Before” means the start of the 150 ms interval containing a reference impact. “After” means its end. The median of each quantity is computed separately.

| Measurement | Model | GPU |
|---|---:|---:|
| Signed target height error at 150 ms | −11.4 cm | +2.0 cm |
| Cue position error before first impact | 10.2 cm | 3.5 cm |
| Cue velocity error at that boundary | 0.264 m/s | 0.099 m/s |
| First relay position error after first impact interval | 10.7 cm | 3.2 cm |
| Target position error after final impact interval | 12.0 cm | 2.3 cm |
| Target velocity vector error there | 0.542 m/s | 0.094 m/s |
| Error in remaining target displacement from that boundary | 19.6 cm | 8.0 cm |
| Target position error at 1.2 s | 24.1 cm | 9.3 cm |

The model places the target too low in all 56 runs by 150 ms. The earliest reference target impact is at 200 ms. At the first impact, both methods match the same 54 pairs within ±75 ms. On those pairs the median absolute timing errors are 7.8 and 8.3 ms, comparable to one reference tick. The median **3D contact normal errors are 12.9° and 3.4°**. Even in the horizontal plane the errors are 8.4° and 3.2°. Resetting all states at each step reduces first-impact normal error to 0.94° on 56 matches. The incoming state is a major source of the direction error.

## 2. Later impacts arrive late or disappear

A match is the nearest positive normal impulse above 0.00001 on the same unordered pair within nine reference ticks (75 ms). “Ever” admits offsets outside that window. The signed delay includes all observed model matches at any time. “Full bounce” replaces the event confidence multiplier by one in the impulse calculation only.

| Reference link | Required | Model on time | Model ever | Median signed delay | Full bounce on time | GPU on time |
|---|---:|---:|---:|---:|---:|---:|
| First | 56 | 54 | 54 | +1 ms | 54 | 54 |
| Second | 56 | 53 | 53 | +2 ms | 53 | 54 |
| Third | 32 | 25 | 32 | +27 ms | 29 | 30 |
| Fourth | 13 | 1 | 11 | +121 ms | 9 | 11 |
| Fifth | 3 | 0 | 2 | +375 ms | 2 | 3 |

**36/56** model rollouts and **50/56** GPU rollouts matched every required pair within the window in strict reference order. This checks the required subsequence and permits extra impacts. Later rows contain different layouts and body counts. All fifth-link cases have higher restitution. There are only three of them.

The [collision decoder](../../../afterimage_wm/multibody.py) multiplies material restitution by learned event confidence, computed once per pair for the entire interval. It updates pair trajectories after each impulse while keeping that confidence fixed. A relay that starts moving halfway through the interval can therefore hit another sphere with a low bounce multiplier. Median confidence on timely links one to three falls from 0.796 to 0.619 to 0.373. The corresponding ratios of explicit normal impulse to measured receiver normal speed gain are 0.983, 0.863 and 0.746. The GPU ratios are 1.012, 1.012 and 1.013. Each sphere has unit mass. This is a proxy including support and friction in the observed velocity change, not a direct reading of solver impulses. The receiver's largest local velocity jump occurs from event tick t to t+1 on all 160 links. Normals use center separation at t.

Full bounce recovers 45 ordered chains, but median error rises to 26.1 cm. Mean error improves from 35.5 to 32.3 cm, helped by all three high-bounce cases. Resetting to Rapier every step gives 49 ordered chains. Combining those resets with full bounce yields 56/56 in separate local predictions. **Those resets use future information.** A concatenation of independently corrected intervals cannot establish free-running accuracy.

Repeated impulses on the same pair at the same instant occur in 11 cases. Raising the round limit to 24 or allowing only one collision per pair per step leaves median endpoint error at 24.1 cm. The latter worsens mean error to 36.6 cm. These tests give little support for increasing the collision loop budget as a general fix.

## 3. State interventions and subsequent motion

Each row changes one rollout condition relative to the same frozen model. The truth resets are diagnostic upper bounds on access to state, with no assumption that correcting more channels always improves prediction. The effects overlap and cannot be added.

| Intervention | Median endpoint error | Within 14 cm |
|---|---:|---:|
| Unchanged | 24.1 cm | 7 |
| Before first impact, reset all positions | 20.3 cm | 15 |
| Reset all linear velocities instead | 17.4 cm | 19 |
| Reset horizontal positions and velocities | **11.9 cm** | 34 |
| Reset vertical positions and velocities | 25.3 cm | 11 |
| Reset all positions and linear velocities | 11.7 cm | 35 |
| Also reset orientation and spin | 16.8 cm | 20 |
| After final impact interval, reset target position only | 20.0 cm | 20 |
| Reset target linear velocity only | 15.3 cm | 23 |
| Reset whole target state | **11.1 cm** | 35 |
| Reset every body after final impact interval | 11.2 cm | 35 |

In 53/56 cases the target's endpoint error exceeds its error at the end of the last impact interval. The median target **speed** ratio there is close to one (0.986), despite a large velocity **vector** error. Correcting target velocity alone improves 49/56 outcomes. Starting the last step from the true full state still incurs 12.1 cm median endpoint error, including 11.6 cm median absolute vertical error. A single-step error and a free-running error can partly cancel.

Two diagnostic interventions use no reference state. Holding every body's height at its initial value and vertical velocity at zero after each step yields **17.4 cm**, better on 48 cases. This suppresses genuine 3D dynamics. Rescaling the pooled pair messages from sum divided by √N to mean divided by √2 yields **18.7 cm**, also better on 48 cases. Both formulas agree for the two-body training case. This implicates sensitivity to the number and scale of messages, but does not isolate body count from layout difficulty. Neither intervention closes the overall gap.

## 4. Does the model use the mesh?

Replace the imported surface with a horizontal floor at the benchmark height for both solvers, keeping the bodies and commands unchanged. Rapier uses a cuboid and the model uses a two-triangle plane aligned with the original voxel phase. Compare the target displacement vector between the real and flat outcomes. The GPU approximation has zero mesh response by construction.

* On the 13 mesh-required plans the real displacement magnitude has median **39.5 cm**. The model predicts **21.3 cm**. Median direction error is **52°** and median vector error is **43.1 cm**. The real mesh input improves prediction of the real endpoint over a flat input on 11/13. Its change vector beats a zero-change prediction on 8/13.
* At the first 150 ms boundary where a reference chain body differs by over 2 cm between mesh and flat, take the most affected chain body. Feed both encodings the same incoming real state. At least one sampled feature changes on 12/13 layouts, with a median of 11 of 21 probes changed. Median one-step output change is 4.1 cm. A changed feature alone cannot establish that the correct geometry was captured or used.
* In **Virtual City 3** none of the 21 probes changes on that body at the first divergent interval. In **Village 3** 19 change, yet the predicted final mesh effect is 13.3 cm versus 123.1 cm, off by 136.5°. In **VR Gallery 3** both methods match both contacts within the timing window and still miss by over a meter. The target then takes a different path in Rapier. See the [inspector](inspect.html#geometry-vr-gallery-3).

### Identical triangles, different sampling origin

The [mesh encoder](../../../afterimage_wm/mesh_rollout.py) anchors its 12.5 cm grid at the minimum vertex coordinates. An unused vertex shifts the grid origin without moving any triangle or changing the physical world. The following measurements are across all 56 cases. The one-step column uses identical incoming reference states, averages position changes over bodies and steps per case, then reports the median across cases. The final column compares free-running predictions.

| Change | One-step response | Final target shift |
|---|---:|---:|
| Half cell vertically | 11.2 cm | 14.2 cm |
| Half cell in both horizontal axes | 0.5 cm | 4.8 cm |
| Half cell in all three axes | 11.2 cm | 14.0 cm |
| Whole cell in all axes | <0.1 cm | <0.1 cm |

A whole-cell shift preserves alignment up to numerical effects. Its largest endpoint change was 0.77 cm. The half-cell shift in all axes changes the predicted endpoint more than the real mesh-to-flat change on 41/56 plans, including 3/13 mesh-required plans. In **Terrain 3** the grid alone moves the prediction 52.1 cm while replacing the actual mesh shifts the reference by 20.7 cm. The vertical alignment sensitivity is large even before rollout errors can compound. This locates a problem in the mesh sampling and response path. It does not by itself separate voxelization, feature readout and learned dynamics.

The [state update](../../../afterimage_wm/rigid_probe.py) samples the pre-impact ballistic arc at the start, midpoint and end. It adds mesh and motion corrections at the end of the interval, alongside pair impulses. A turn or rebound within those 150 ms does not trigger new mesh probes along the changed path. That is a concrete limitation to test next.

## Recommended next experiment

Keep the checkpoint frozen. Compare the existing screen with a variant that checks local triangle support and surface normals along the swept path, refreshing after an impact. Evaluate on a separate panel with fixed action samples independent of either ranking. Track incoming horizontal error, late impacts, mesh displacement vector error, sampling-origin sensitivity and verified solves per second including setup. Test event confidence separately on high-bounce chains. Keep the existing screen as the performance reference until a variant earns its cost.

## Reproduce

Use the [previous benchmark artifacts and caches](../afterimage-multibody/README.md), including the frozen archive, imported meshes, action menu and replayed predictions. From the repository root in the existing Windows CUDA environment run the following in order.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m afterimage_wm.freeze_delivery
node sandbox/pilot/unfamiliar/chain-audit.mjs
& $python -B -m afterimage_wm.audit_chains
& $python -B -m afterimage_wm.audit_chain_controls
& $python -B -m afterimage_wm.audit_chain_support
& $python -B -m afterimage_wm.report_chain_audit
& $python -B -m afterimage_wm.freeze_delivery
~~~

Intermediate arrays live in sandbox/test-output/unfamiliar/chains-v2/audit. The [replay recorder](../../../sandbox/pilot/unfamiliar/chain-audit.mjs) reproduced all 56 reference traces identically on a second pass. The largest endpoint difference from prior scores was under 0.01 mm. The [network trace](../../../afterimage_wm/audit_chains.py) reproduced all saved predicted positions exactly. The [instrumented CUDA kernel](../../../afterimage_wm/trace_chain_screen.py) gave identical final positions to the production screen for all three action conditions. Both [contact](../../../afterimage_wm/audit_chain_controls.py) and [support](../../../afterimage_wm/audit_chain_support.py) experiments check exact unchanged controls. The sealed weight SHA-256 is fa95018ee68eb1248990017c13cc995805d9b79babc6b624e8c7c32d7ca1c9df.

In cases.json, lengths are meters, velocities are m/s and ticks are 1/120 s. Arrays cover eight steps in chronological order. In events.json, event lanes are baseline, per-step reference reset, full bounce and their combination. The [report generator](../../../afterimage_wm/report_chain_audit.py) produces the measurements and standalone inspector.
