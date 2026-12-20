# Unknown materials from one short demonstration

[Interactive inspector](inspect.html) · [Summary](summary.json) · [Public observations](observations.json) · [Predictions](predictions.json) · [Post-run controls](controls.json) · [Episode scores](cases.json) · [Checks](checks.json)

**A demonstration helps both methods. The explicit contact solver identifies the coefficients more accurately and predicts the new shot better.** On 96 episodes the frozen model reduces mean endpoint error from 52.7 cm to 20.0 cm. Explicit physics improves from 49.3 to 10.4 cm. The frozen method wins 21/96 paired episodes and 1/12 worlds by mean endpoint error. It wins none of the four new procedural worlds on average.

No training, parameter updates or changes to sandbox defaults. This uses the frozen 5,028,328-parameter checkpoint on the RTX 3050 Laptop GPU.

## What the demonstration provides

The [generator](../../../sandbox/pilot/unfamiliar/unknown-material.mjs) constructs one demonstration and one disjoint query layout per world before assigning any unknown material. Each clip includes a glancing collision and a third ball dropped onto the surface. The observation consists of the initial state, known impulse and six 3D center positions per ball sampled every 150 ms over 0.9 s. There is no observed velocity after launch, spin, contact label or solver impulse. Geometry, gravity, mass, size, zero initial velocities and the counterpart material are known. The clips contain exact synthetic tracks. Video tracking, noise and occlusion remain untested.

There are two separate tracks.

* **Unknown balls** hides one friction and restitution pair shared by all three spheres. The known mesh has friction 0.30 and restitution 0.28.
* **Unknown surface** hides those two properties for the entire static mesh. Balls have known friction 0.18 and restitution 0.28.

Each track includes four combinations per world. Friction is drawn once each from [0.045, 0.245) and [0.57, 0.915). Restitution is drawn once each from [0.07, 0.26) and [0.58, 0.92). Their Cartesian product is permuted independently per world and track. The initial scene, demonstration push, query actions and goal stay identical across all four combinations. Each inference call sees just one clip. Solving friction and restitution for both the objects and floor simultaneously is outside this test.

The imported worlds are Apartment, Area Lights Room, Car Showroom, Terrain, VR Gallery, Snowfield, Village and Virtual City. The frozen checkpoint had no training exposure to these assets, though previous experiments evaluated them. Bank, Wedge, Channel and Ridge are newly constructed triangle meshes. Each has one layout pair. The 96 matched episodes are clustered within 12 worlds.

### The inference mechanism

The 3D checkpoint has no learned clip encoder. The [material probe](../../../afterimage_wm/unknown_material.py) does inverse simulation. For each candidate pair in a fixed 11 × 11 grid over [0,1] at 0.1 intervals, it simulates the clip and computes mean squared 3D position error over the 18 observed points. It selects the minimum independently for each observation. The query layout and goal are excluded from this selection. No continuous optimization, gradient updates, cross-episode parameter sharing or new network is involved.

The two predictors use the [same triangle contact integration](../afterimage-triangle-contact/README.md). The frozen path uses neural event confidence to scale sphere-pair restitution every 150 ms. The explicit path uses the given material values directly. Both use the same hypothesis grid, scores and observation budget. For hidden surfaces the neural mesh features are re-encoded with each hypothesis. Unchanged mesh geometry and candidate clips can be cached. The six-frame simulation library took a median **1.80 s with the model and 1.35 s with physics** per world and track after scene preparation, shared across four matched observations. These are single-pass timings for a serial hypothesis loop. They exclude loading and subsequent queries.

## Identification and transfer

| Method | Mean absolute friction error | Mean absolute restitution error | Both within 0.10 | Mean 1.2 s endpoint error |
|---|---:|---:|---:|---:|
| Frozen + demonstration | 0.099 | 0.162 | 23/96 | 20.0 cm |
| Explicit + demonstration | **0.050** | **0.090** | **61/96** | **10.4 cm** |
| Midpoint guess, no clip | 0.285 | 0.292 | — | 52.7 cm frozen, 49.3 cm explicit |

The query starts at least 44 cm from any demonstration center, with three spheres in a different arrangement. Both methods predict all 18 single pushes. The six magnitudes along the approach direction range from 3.5 to 8.5 N·s with three lateral offsets each. Mean error averages Euclidean distances to the 120 Hz Rapier target endpoint over all 1,728 actions per method. The target need not move for an action to count. The frozen method gets 1,052 endpoints within 14 cm, compared with 1,366 for explicit physics.

| Subset | Episodes | Frozen + demonstration | Explicit + demonstration |
|---|---:|---:|---:|
| Eight imported assets | 64 | 16.5 cm | 10.1 cm |
| Four new meshes | 32 | 27.1 cm | 11.0 cm |
| Unknown balls | 48 | 27.5 cm | 15.5 cm |
| Unknown surface | 48 | 12.5 cm | 5.2 cm |

A matched change to friction alone shifts the reference endpoint by 48.0 cm on average, and changing restitution alone shifts it by 76.9 cm. The effect depends strongly on the track. Changing ball restitution moves endpoints by 148.8 cm on average, while changing surface restitution moves them just 5.1 cm. Accurate surface predictions alone provide weak evidence for identifying surface bounce.

## Why lower prediction error can hide the wrong material

The [controls](../../../afterimage_wm/material_controls.py) are run only after the prediction file is written. The score script checks hashes tying the observations, predictions and post-run controls together.

| Material supplied to each rollout | Frozen | Explicit |
|---|---:|---:|
| No demonstration, both values 0.5 | 52.7 cm | 49.3 cm |
| Other clip, both properties flipped | 85.9 cm | 96.0 cm |
| Estimate from the matching demonstration | **20.0 cm** | 10.4 cm |
| Estimate from the other method | 28.2 cm | 27.1 cm |
| True coefficients | 30.4 cm | **7.1 cm** |

The matching clip improves the frozen model on 80/96 episodes relative to the prior, and 91/96 relative to the mismatched clip. The corresponding counts for explicit physics are 86 and 93. The model separately scores better with its own estimate than with the true pair in 80/96 episodes. With unknown balls it underestimates friction by 0.082 and overestimates restitution by 0.106 on average. This is consistent with compensating for the learned collision response. An estimate that corrects a model's motion errors can transfer poorly to another simulator. No causal claim about a specific learned layer follows from the coefficient bias alone.

## Action selection

The preset goal is 65 cm ahead of the target with a 14 cm tolerance. Each method ranks all 18 endpoint predictions by distance to this goal. The reference checks require the cue → relay → target path with strictly increasing arrival times and the target in tolerance at 120, 240 and 480 Hz for the same action. There is no relay removal test in this benchmark. The reference is computed offline, with no simulator feedback during selection.

Only **28/96** episodes have any qualifying action in this menu. The remaining 68 stay in the prediction metrics. On all 96 episodes, the frozen model solves 23 with its first choice and explicit physics solves 27. On the 28 reachable episodes the corresponding results are **23/28 and 27/28**, compared with 13 and 12 using the midpoint guess. Within the first three choices the adapted results are 23 and 28.

After seeing limited reachability, we also ran an exploratory grid analysis. It evaluates target offsets of 0.3–2.0 m on a horizontal 10 cm lattice, fixed across materials. Among 1,687 reachable goal–episode combinations, the frozen method ranks a solution first for 1,227 (72.7%) and physics for 1,481 (87.8%). Neighboring goals reuse actions and outcomes. This is a secondary measure, not a new independent dataset.

## Reproduce

Use the existing CUDA environment and imported asset caches from the contact experiment. From the repository root run in order.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m afterimage_wm.freeze_delivery
node sandbox/pilot/unfamiliar/unknown-material.mjs
& $python -B -m afterimage_wm.unknown_material
& $python -B -m afterimage_wm.material_controls
& $python -B -m afterimage_wm.check_material
& $python -B -m afterimage_wm.report_material
& $python -B -m afterimage_wm.freeze_delivery
~~~

The generation step writes observations, synthetic geometry and a separate private scoring file under sandbox/test-output/unfamiliar/unknown-material-v1. The estimator reads observations and geometry only. The [regression tests](../../../afterimage_wm/check_material.py) check the public schema, disjoint starts, independent estimation and exact equality of 16 captured clip replays to eager inference with fresh mesh encoding. The controls recheck all unchanged forecasts. The [report generator](../../../afterimage_wm/report_material.py) produces the tables and standalone inspector.

For the next investigation, keep the explicit solver as the reference for known rigid-body laws. Test a deliberately cheap estimator with fewer observations or fewer forward simulations against the 121-candidate search. A practical win would preserve prediction accuracy and reduce the time required to adapt.
