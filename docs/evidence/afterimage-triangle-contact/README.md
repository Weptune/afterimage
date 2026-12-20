# Continuous surface contact on the RTX 3050 Laptop GPU

[Interactive comparison](compare.html) · [Summary](summary.json) · [Independent actions](independent.json) · [Contact traces and controls](reference.json) · [Regression checks](checks.json) · [Earlier collision audit](../afterimage-chain-audit/README.md)

**The fastest verified planner on the new layouts used the planar GPU screen first and precise triangle contacts when needed.** It solved 58/58 goals at 6.09 verified solves per second including setup. Planar search solved 50/58 at 5.50/s. The frozen network with triangle contacts also solved 58/58, at 4.64/s. Standalone triangle simulation is more expensive per batch. The improvement in planning throughput comes from avoiding failed verification attempts.

No training, parameter fitting or checkpoint changes. This is an opt-in Python/CUDA experiment. The sandbox defaults and original model remain available.

## What changed

* [Triangle indexing and session](../../../afterimage_wm/triangle_contact.py) build a bounding volume hierarchy over the original world-space triangles, with a Morton sort of triangle centers and four faces per leaf. Unused points do not affect this index. Buffer addresses stay fixed across scene replacement and CUDA graph replays.
* [CUDA contact integration](../../../afterimage_wm/triangle_contact.cu) sweeps each sphere along linear segments against two-sided faces, edge cylinders and vertex spheres. It advances to the earliest hit, applies normal restitution and friction including spin, and sweeps the remaining time again. Gravity and body interactions update at 120 Hz. The kernel treats the mesh as static and supports 2–8 dynamic homogeneous spheres. The broad phase does not discretize contact points onto a voxel grid.
* **Mesh + network** uses the original frozen body and motion features, 21 mesh probes, interaction blocks and event logits every 150 ms. Event confidence scales sphere-pair restitution. The contact kernel replaces the learned motion residual and the original pair decoder. The test checks identical event logits on identical inputs. Confidence can still vary with voxel alignment.
* **Mesh + materials** uses the same integrator with the stated material coefficients and no neural score. It needs neither the model nor its voxel field. Its one-launch planner advances 144 ticks. Tests compare positions, velocities and spin against eight 18-tick launches.
* Both variants change integrator frequency and sphere-pair handling as well as mesh contact. Their full improvement over the old model cannot be attributed to mesh contact alone. The flat-surface controls help isolate the mesh contribution. Comparing the two new variants isolates the effect of the frozen confidence on the same integrator.

## Collision accuracy on the previous 56 trajectories

Same actions and 120 Hz Rapier reference as the earlier audit, including 13 that require the mesh and three eight-body high-bounce cases. These are successful examples selected in earlier experiments, including 53 from the guarded search. Endpoint errors are medians of 3D distances after 1.2 s.

| Method | Endpoint error | Within 14 cm | First normal error | All required impacts in order | Half-cell grid effect |
|---|---:|---:|---:|---:|---:|
| Original frozen model | 24.1 cm | 7/56 | 12.91° | 36/56 | 14.0 cm |
| Planar GPU | 9.3 cm | 30/56 | 3.40° | 50/56 | No grid |
| Mesh + network | 7.5 cm | 47/56 | 0.86° | 53/56 | 1.1 cm |
| Mesh + materials | **1.3 cm** | **56/56** | 0.87° | **56/56** | No grid |

Contact matches require the nearest positive impulse on the same pair within ±75 ms of the reference event. The ordered count additionally requires strictly increasing matched times. Additional collisions are allowed. First normal errors condition on timely matches, 54 for each older method and 56 for each new one. The material path matched all 160 required links. The learned path still missed all three fifth links within that window. In the three high-bounce cases its mean endpoint error was 91.8 cm versus 2.8 cm with materials. This is a small stress test.

The grid test shifts only the sampling origin by 6.25 cm along each axis with identical triangles. The material-only transitions were bit-identical for the original and shifted representations. Vertical-only shifts changed the original model's endpoint by a median 14.2 cm and the contact model's by 1.1 cm. A residual sensitivity remains through the learned event score.

For the 13 mesh-required cases, the error in predicting the **difference vector** between mesh and flat-floor endpoints fell from 43.1 cm for the old model to 9.6 cm with the frozen network and 2.1 cm with materials. Planar search predicts zero change and has 39.5 cm median vector error. These vectors compare each variant on both surfaces to the corresponding difference in Rapier. Holding the new integrator fixed and scoring against the real world, switching the input from flat to real reduced median error from 39.1 to 1.9 cm with materials and from 40.4 to 9.0 cm with frozen scores.

## New layouts and actions

A [separate generation seed](../../../sandbox/pilot/unfamiliar/chain-build.mjs) yielded 20 standard, 20 moving, 14 mesh-required and four higher-bounce layouts on eight previously evaluated imported assets. The [panels](holdout/panel.json) and [mesh](holdout/geometry-panel.json), [moving](holdout/moving-panel.json) and [higher-bounce](holdout/elastic-panel.json) variants retain placement failures. The generators condition on solvability and place bodies along feasible paths. These results do not establish accuracy on arbitrary imports, other shapes or unseen types of physics.

For prediction, use the independent construction action for each layout, selected before running either planner. The same 128-action batch per layout includes this action and other seeded menu samples. Only the construction action is scored, while timing charges the whole batch. The 14 cm tolerance measures agreement with the simulated endpoint, separate from planning success against a requested goal.

| Method | Median error | Within 14 cm | Mesh-required error | Mesh-required within 14 cm |
|---|---:|---:|---:|---:|
| Original frozen model | 30.8 cm | 6/58 | 49.3 cm | 1/14 |
| Planar GPU | 19.9 cm | 25/58 | 42.7 cm | 0/14 |
| Mesh + network | 9.9 cm | 48/58 | 8.5 cm | 12/14 |
| Mesh + materials | **1.3 cm** | **58/58** | **1.5 cm** | **14/14** |

### Loaded prediction latency

| 128 simultaneous futures | Median | 90th percentile |
|---|---:|---:|
| Original frozen model | 17.76 ms | 24.88 ms |
| Planar GPU | 0.48 ms | 0.77 ms |
| Mesh + network | 48.69 ms | 126.18 ms |
| Mesh + materials | 28.44 ms | 108.33 ms |

Warm wall time includes returning positions to the host. Each layout contributes its median over three calls in randomized method order, excluding initial scene preparation. The original and neural contact sessions return complete state. The two physics paths return positions. Dense meshes are particularly expensive. On these new layouts the neural grid perturbation effect fell from 14.2 to 1.7 cm. Its median remains above the grid-free control.

## Live planning

All three methods receive the initial state, final goal, imported scene and 3,553 actions. The planner never receives the construction action, contact order or reference trajectory. Up to 64 candidates can be checked. Rapier verifies goal radius, chronological relay path and relay necessity at 120, 240 and 480 Hz. Mesh-required goals must also miss by at least 22 cm on the replacement floor.

The [staged planner](../../../afterimage_wm/contact_planner.py) checks the first four planar candidates. On failure it ranks the next 128 by contact prediction and tries four. On another failure it ranks the complete menu using the mesh and excludes previous attempts. On the fresh panel, 40 queries finished in the cheap stage, ten in the shortlist stage and eight needed the full menu. Each variant had its own live verification.

| Method | Solved | Candidate checks | Median query | Verified/s incl. setup | Three runs |
|---|---:|---:|---:|---:|---:|
| Planar GPU | 50/58 | 723 | 87.0 ms | 5.50 | [5.48](new-planar-1.json), [5.59](new-planar-2.json), [5.50](new-planar-3.json) |
| Mesh + network | 58/58 | 175 | 98.3 ms | 4.64 | [5.00](new-learned-1.json), [4.61](new-learned-2.json), [4.64](new-learned-3.json) |
| Mesh + materials | 58/58 | 174 | 92.5 ms | **6.09** | [6.46](new-material-1.json), [6.07](new-material-2.json), [6.09](new-material-3.json) |

Medians across three separate processes per method with rotating order. Each pass opens each imported asset once across all categories and charges loading, GPU initialization, index building, ranking, live verification and failed queries. Interpreter imports, offline asset conversion, panel construction and result logging are excluded. Lazy compilation and setup during a query count toward that query. Peak allocated PyTorch memory was about 10.7 MiB for mesh + materials and 300.3 MiB for mesh + network, excluding the driver, Rapier and CPU data. These timings apply to this laptop. GPU load and power state affect individual runs.

On the previous panel, single runs with the same staged method yielded [56/56 with materials](original-material-1.json), [56/56 with neural scores](original-learned-1.json) and [53/56 with planar search](original-planar-1.json). Development runs also tested [full material search after four misses](material-1.json) and [full neural search after four misses](learned-1.json) against [planar search](planar-1.json). This informed the choice of staged refinement before testing fresh layouts.

## Use and limits

For a single imported scene, pass a CUDA action menu of shape (plans, 8, 3) and the existing public sphere state. Consume candidate batches lazily. Stop when the verifier accepts an action. To switch scenes call planner.replace_scene(mesh). To obtain raw predictions for a set of menu indices use planner.endpoints(public, ids).

~~~python
from afterimage_wm.contact_planner import ContactPlanner

planner = ContactPlanner(None, mesh, menu)  # Or pass the frozen model for learned scores.
for ids in planner.proposals(public, goal):
    result = verifier.call("run", bodies=bodies, goal=goal, order=ids, limit=len(ids))
    if result["success"]:
        break
~~~

For custom commands acting on multiple bodies, use ContactSession(model, mesh, learned=True).predict(public, commands) with shape (batch, steps, bodies, 3). The 150 ms transition uses 18 substeps. The material path of ContactPlanner needs no checkpoint. The CUDA loader here uses the project's Windows CUDA 12 setup.

The sharpest remaining limitations are the cost of triangle traversal on dense surfaces, the bounded four static responses per substep, approximate orientation integration, and simultaneous sphere-pair updates after each mesh sweep. Pair corrections can push a body into a surface until the next tick. This does not implement a coupled stack solver. The broad phase has a default 131,072-triangle capacity. The neural variant retains the existing field size limit. These are candidate generators and forecasts. Keep the full verifier.

## Reproduction

Start from the existing [chain audit caches](../afterimage-chain-audit/README.md) and Windows CUDA environment. The following commands use separate output files from the original panels. For the three timing repetitions rotate the method order as shown.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m afterimage_wm.freeze_delivery
foreach ($variant in '--geometry','--moving','--elastic','--standard') {
    node sandbox/pilot/unfamiliar/chain-build.mjs --contact-holdout $variant
}
& $python -B -m afterimage_wm.assess_triangle_contact --label reference
& $python -B -m afterimage_wm.contact_holdout
foreach ($mode in 'learned','material','planar') {
    & $python -B -m afterimage_wm.benchmark_contact $mode
}
$methods = @('planar','material','learned')
foreach ($rep in 1..3) {
    foreach ($i in 0..2) {
        $mode = $methods[($i+$rep-1)%3]
        & $python -B -m afterimage_wm.benchmark_contact $mode --holdout --label $rep
    }
}
& $python -B -m afterimage_wm.check_triangle_contact
& $python -B -m afterimage_wm.report_contact
& $python -B -m afterimage_wm.freeze_delivery
~~~

[Analytic checks](../../../afterimage_wm/check_triangle_contact.py) cover two-sided thin-wall crossing, edge and vertex hits, glancing misses, resting support, friction, unsupported motion, exact event logits, CUDA graph parity, batch order, material integration and disjoint candidate batches. The [report](../../../afterimage_wm/report_contact.py) also checks the chosen candidate lists and verifier outcomes across repeats.
