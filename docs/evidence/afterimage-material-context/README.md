# Inferring friction and restitution from 0.9 seconds of motion

[Final interactive comparison](varied/compare.html) · [Final model weights](varied/encoder.pt) · [Final results](varied/summary.json) · [Earlier model](compare.html) · [Prior benchmark](../afterimage-unknown-material/README.md)

**The final encoder inferred friction and restitution in 0.36 ms per clip on the RTX 3050 Laptop GPU.** It recovered both coefficients within 0.10 on 53 of 64 final test clips, compared with 30 for the 121-candidate explicit search. Downstream accuracy depends on the world. The mean endpoint errors on the eight final terrains were close, and the solver using explicit search picked one more successful action. The encoder has no established overall planning advantage.

### Final test after checkpoint selection

The strongest independent evidence for version two is this panel of eight previously unscored procedural meshes, with four matched clips on each of two material tracks. Each clip has 18 separate query actions. Error columns use lower-is-better metrics.

| Metric | Context encoder | Explicit search |
|---|---:|---:|
| Friction mean absolute error | **0.0581** | 0.0727 |
| Restitution mean absolute error | **0.0074** | 0.1006 |
| Both within 0.10 | **53/64** | 30/64 |
| Mean endpoint error across 1,152 forecasts | **14.76 cm** | 15.32 cm |
| Median of per-episode mean errors | 9.93 cm | **8.97 cm** |
| Endpoint within 14 cm of reference | 777/1,152 | **839/1,152** |
| First choice on reachable preset goals | 15/19 | **16/19** |
| First choice on reachable grid goals | 717/875 | **749/875** |

Each method won four worlds. The mean paired difference in endpoint error was −0.57 cm for the encoder. The exploratory world bootstrap interval spans −8.38 to +7.27 cm. Large opposing changes explain the small mean gap. Tiling improved from 41.82 to 20.59 cm, while Ledges worsened from 13.96 to 33.82 cm. This sample supports neither a clear forecast win nor a formal equivalence claim. Only 19 of 64 preset goals had a solution in the fixed menu.

With 1 mm noise on the final panel, friction and restitution errors rose to 0.0620 and 0.0228 for the encoder, compared with 0.0726 and 0.1008 for search. Endpoint errors averaged 14.73 cm and 15.44 cm, respectively. This single noise test does not establish robustness at camera precision.

### Transfer and failure cases

| Evaluation subset | Episodes | Encoder endpoint error | Search endpoint error | First-choice wins, encoder / search |
|---|---:|---:|---:|---:|
| Original twelve worlds | 96 | 11.81 cm | 10.38 cm | 27 / 27 of 28 |
| Imported subset of the original twelve | 64 | 14.93 cm | 10.07 cm | 14 / 13 of 14 |
| First eight procedural terrains | 64 | 14.55 cm | 17.38 cm | 18 / 18 of 18 |
| Final eight procedural terrains | 64 | 14.76 cm | 15.32 cm | 15 / 16 of 19 |
| All 28 worlds, including development panels | 224 | 13.43 cm | 13.79 cm | 60 / 61 of 65 |

On the eight imported worlds, friction and restitution errors were 0.1554 and 0.0963 for the encoder versus 0.0573 and 0.0922 for explicit search. The second version improved endpoint error over version one on this subset while worsening the physical estimates. Apartment and Terrain remain difficult. The observed drop in Terrain deviates from free fall within the first 150 ms. In Apartment, the balls begin on different levels. A controlled calibration clip with clear travel and an unobstructed drop is a more defensible use today than arbitrary imported-world tracking.

### What the latency includes

The second network has 120,290 parameters. A loaded CUDA graph processed 2,240 randomized single-clip calls, ten per episode. Timing starts with Python position lists, includes NumPy feature extraction, host-to-device copy, inference and synchronized return of both coefficients to the CPU. All calls were below 10 ms. This does not count the observation period or forecasting.

| Operation | Elapsed wall time |
|---|---:|
| Encoder initialization including CUDA graph setup, one process | 1,001 ms |
| Warm single estimate, median / p95 / p99 / max | 0.36 / 0.54 / 0.70 / 1.15 ms |
| Explicit library construction for a new setup, median | 1,491 ms |
| Matching against an already prepared library, median | 0.47 ms |
| Subsequent frozen solver rollout for 18 actions, median | 22.46 ms |

The useful speed advantage is avoiding the 121 simulated demonstrations when the starting state, world or push changes. For an identical setup reused across clips, the explicit method can match observations from its cached library in under 10 ms too. The library implementation loops over candidates serially. Full solver evaluation is outside the 10 ms target. The model's exact 224 saved outputs were reproduced in reverse order. The maximum absolute CPU versus GPU coefficient difference was below 0.000001.

## What was trained

The [encoder](../../../afterimage_wm/material_context.py) predicts two continuous coefficients from one six-frame demonstration. It consumes the initial centers of three unit-mass spheres, the horizontal launch impulse, which material is unknown, and XYZ positions at 150, 300, 450, 600, 750 and 900 ms. Sphere diameter is 34 cm. The cue receives 4.4 N·s. The second ball receives the impact and the third drops onto the surface. The geometry file, query, goal, true coefficients and other demonstrations never enter the encoder.

A 72-value input combines displacements along and across the push, heights, movement between frames, relative starting heights and the dropped ball's horizontal travel. A small network estimates restitution. A second network estimates friction given motion and the first estimate. The friction loss does not backpropagate into the restitution head. Both outputs are clipped to [0, 1] for inference. This test calibrates one material shared by all spheres, or one shared by the static surface. The counterpart is known. It assumes the same instrumented protocol across worlds. It does not extract object tracks from pixels.

Only the standalone encoder was trained. The [CUDA contact integrator](../../../afterimage_wm/triangle_contact.cu), rollout code, existing checkpoint and earlier inverse-search code were hash checked. Both methods use the same explicit contact solver with learned collision gating disabled, changing only the material estimates supplied. The original 5M checkpoint is not used to infer coefficients. No sandbox defaults changed.

### Development history

The first version trained on 40,960 Rapier clips from 512 synthetic worlds and selected epoch 150 on 3,840 clips from 48 disjoint validation worlds. The 56,034-parameter network used only drop features for restitution. On its first eight new terrains it reduced mean target error from 17.38 to 14.87 cm. On the eight original imported scenes its mean was 17.94 cm versus 10.07 cm for explicit search. The large errors in Apartment and Virtual City motivated a second experiment. Those tests became development data for the final version. [First weights](encoder.pt) · [First training history](train.json) · [First prediction scores](summary.json)

The second version trained on 92,160 independently generated clips across 1,152 synthetic worlds. It selected epoch 169 of 170 using the sum of the two validation mean absolute errors on 7,680 clips from 96 separate worlds. It uses all motion features for both heads, steeper terrain, steps, walls, larger height differences and an augmentation that substitutes a precomputed 1 mm noisy version of a training clip with probability 0.24 per presentation. Several changes were made together, so the experiment cannot isolate their individual contributions. Both experiments draw continuous training labels uniformly over [0, 1] independently. No imported scenes or benchmark query outcomes were used in optimization.

The final eight terrain functions were run after checkpoint selection. Each has its own layout, launch direction and material pairs. The 64 matched episodes come from eight geometries, not 64 independent worlds. Terrain generation and simulation use the same Rapier version and tracking protocol as training. The original 12 worlds and the first eight new terrains remain visible separately in the comparison. All 28 evaluation geometry hashes are distinct and absent from training and validation.

## Evaluation

For each material track and scene, four clips share the exact same setup with two friction values crossed with two restitution values. Each method sees only one clip per estimate. The explicit baseline replays a fixed 11 × 11 grid of material pairs at 0.1 spacing and minimizes position error. The original 96 baseline estimates and forecasts matched their previously saved outputs exactly. The encoder can produce values between grid points. This comparison makes no claim against an optimized continuous inverse solver.

The predicted pair is transferred to a different three-sphere layout. Every method gets the same 18 alternative pushes. Endpoint error averages 3D distance from the 120 Hz Rapier target at 1.2 s over all actions, including misses. Coefficient errors are absolute differences from the hidden values. A pair counts as recovered when both absolute differences are at most 0.10. The scorer reads reference labels only after saving the forecasts.

The preset goal is 65 cm ahead of the target. A successful action must reach within 14 cm via the required two successive impacts at 120, 240 and 480 Hz. First-choice success counts only episodes for which at least one of the 18 actions can solve the goal. All episodes remain in the error metrics. The secondary goal grid reuses the earlier benchmark's lattice and the same forecasts. Its neighboring targets are correlated. The exploratory 95% intervals resample whole worlds with replacement 10,000 times, using the mean paired difference in target error. These are small engineering samples.

A separate stress test adds the same independent zero-mean Gaussian perturbations to the observed centers for both methods, with 1 mm standard deviation per coordinate. The initial pose and impulse stay exact. One perturbed realization per episode is used. This provides no evidence yet for tracking dropouts, larger noise or real cameras.

## Running one estimate

From the repository root, the example uses the first public Bank demonstration from the earlier benchmark. The CLI takes a JSON file containing only the four fields in [example.json](example.json). It selects the second encoder by default. Use the CPU option to run without the CUDA solver.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m afterimage_wm.material_context docs/evidence/afterimage-material-context/example.json
& $python -B -m afterimage_wm.material_context docs/evidence/afterimage-material-context/example.json --device cpu
~~~

For interactive use, keep the encoder loaded. Launching a new Python process per clip includes imports, model loading and CUDA graph creation. The following object is for serial calls on one device.

~~~python
import json
from afterimage_wm.material_context import ClipEncoder, OUT

encoder = ClipEncoder("cuda", OUT / "varied" / "encoder.pt")
clip = json.loads((OUT / "example.json").read_bytes())
friction, restitution = encoder.estimate(**clip)
~~~

## Reproduction

Use the existing Windows CUDA environment, original asset caches and [unknown-material benchmark](../afterimage-unknown-material/README.md). The training steps will regenerate checkpoint files. The supplied checkpoints can also be evaluated without repeating training if the generated training manifests are present.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m afterimage_wm.freeze_delivery
node sandbox/pilot/unfamiliar/material-training.mjs
& $python -B -m afterimage_wm.train_material_context
node sandbox/pilot/unfamiliar/unknown-material.mjs --context-holdout
& $python -B -m afterimage_wm.evaluate_material_context
& $python -B -m afterimage_wm.report_material_context
& $python -B -m afterimage_wm.check_material_context
node sandbox/pilot/unfamiliar/material-training.mjs --varied
& $python -B -m afterimage_wm.train_material_context --varied
node sandbox/pilot/unfamiliar/unknown-material.mjs --context-confirm
& $python -B -m afterimage_wm.evaluate_material_context --varied
& $python -B -m afterimage_wm.report_material_context --varied
& $python -B -m afterimage_wm.check_material_context --varied
& $python -B -m afterimage_wm.freeze_delivery
~~~

[Generator](../../../sandbox/pilot/unfamiliar/material-training.mjs) · [Training](../../../afterimage_wm/train_material_context.py) · [Public inference](../../../afterimage_wm/evaluate_material_context.py) · [Scoring](../../../afterimage_wm/report_material_context.py) · [Checks](../../../afterimage_wm/check_material_context.py)

[Final training history](varied/train.json) · [Forecasts](varied/predictions.json) · [Per-episode results](varied/cases.json) · [Regression checks](varied/checks.json)
