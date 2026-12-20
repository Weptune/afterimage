# Milestone 1 · Predicting where the hidden puck stops

**The position predictor generalizes to fresh layouts of this apparatus.** Its mean lateral error rose from 3.07 mm on training layouts to 3.53 mm on 64 new layouts. Aiming at its predicted lateral position gave 655 exits in 768 attempts. An ordinary linear fit managed 647. The nonlinear network improves localization more clearly than shot selection.

[Inspect every fresh layout](positions.html) · [Measurements](summary.json) · [Paired comparison](paired.json) · [Training settings, linear coefficients and checksums](setup.json) · [Model code](../../../afterimage_wm/puck_position.py)

## What the predictor gets

One 196 × 196 initial RGB frame, the known pusher home and the proposed first push. The original color threshold and camera calibration estimate the initial puck center. Five inputs describe its X and Y relative to home, the lateral approach waypoint and the strike waypoint X and Y. The apparatus fixes the other approach coordinate and returns the pusher home after the strike.

The model predicts the puck's hidden X and Y relative to the bridge just before the second shot. The planner picks the nearest nominal aim to predicted Y, with the original tie break. X is evaluated but unused by this planner. No post-push image, layout identifier, simulator position, contact, success label or candidate outcome enters normal inference. Position labels from the simulator supervise training. The two privileged diagnostics below deliberately use simulation state.

Each neural network is a 5 → 32 → 32 → 2 perceptron with SiLU activations and 1,314 parameters. Inputs and outputs are standardized on training data only. Each fit uses 600 full-batch CPU updates, squared error on both standardized coordinates and AdamW with a 0.005 learning rate and 0.01 weight decay. The reported neural prediction averages coordinates from five independent initializations before choosing one shot. All fits used the same 256 training situations. No checkpoint or seed selection. No weights of the existing world model were changed.

## Does the prediction transfer?

| Layouts | Situations | Mean absolute X error | Mean absolute Y error | Mean 2D distance | Exits | Best available exits |
|---|---:|---:|---:|---:|---:|---:|
| Training, 64 | 256 | 2.62 mm | 3.07 mm | 4.50 mm | 661/768 | 668 |
| Existing development, 16 | 64 | 3.08 mm | 3.46 mm | 5.10 mm | 164/192 | 166 |
| Fresh evaluation, 64 | 256 | 3.03 mm | 3.53 mm | 5.16 mm | 655/768 | 670 |

On the fresh layouts the 95% layout bootstrap interval for mean absolute Y error is 3.19–3.87 mm. The median is 3.08 mm, the 90th percentile is 7.02 mm and the largest error is 13.09 mm. 249/256 estimates were within 10 mm. Individual seeds ranged from 3.53 to 3.69 mm and from 652 to 657 exits. The five-model average was not essential.

## Controls on fresh layouts

| Input or policy | Lateral error | Successful executions | Rate |
|---|---:|---:|---:|
| Always center | 55.87 mm | 263/768 | 34.2% |
| Command only | 52.76 mm | 102/768 | 13.3% |
| Image position only | 37.97 mm | 307/768 | 40.0% |
| Existing calibrated image rule | 22.75 mm | 505/768 | 65.8% |
| Linear regression on the same five inputs | 6.08 mm | 647/768 | 84.2% |
| Neural predictor | 3.53 mm | 655/768 | 85.3% |
| Neural predictor given true initial position | 2.72 mm | 660/768 | 85.9% |
| Aim at true hidden lateral position | 0 mm | 665/768 | 86.6% |
| Select best available shot in hindsight | — | 670/768 | 87.2% |

The center and calibrated policies' continuous aiming offsets serve as position estimates for comparison. The calibrated rule detects the same initial puck center as the learned predictors and extrapolates a collision normal. The detector alone has 0.38 mm X and 0.57 mm Y mean absolute errors at the start. The learned mapping has a substantial head start from calibration.

- Relative to the calibrated rule, the neural policy gains 19.53 percentage points, with a paired 95% interval of +15.50 to +23.96 points.
- Relative to the linear fit, the neural model reduces lateral error by 2.55 mm, with a paired interval of 1.94–3.16 mm. The exit improvement is 1.04 points, with an interval of −0.26 to +2.47 points. This falls short of the proposed five-point planning advantage over a strong simple baseline.
- The neural policy picked an optimal shot on both sides of 99/107 comparisons requiring a change with starting geometry and 69/77 requiring a change with the proposed push. The linear fit managed 96 and 66. The neural model got the direction of the predicted lateral shift right in all 128 comparisons of each kind, as did the linear fit.
- All 576 normal-stroke attempts succeeded for both learned policies. On short strokes the neural model got 79/192, the linear fit 71/192, aiming at true Y 89/192 and the hindsight best 94/192. The neural policy got at least one success in every one of the 229 solvable situations. No shot could succeed in the remaining 27.

Each of 64 layouts contributes two starts crossed with two proposed pushes. Each of those four decisions uses 25 nominal aims and counts three perturbations at −5, 0 and +5 mm. Intervals use 10,000 resamples of whole layouts. The three attempts and four decisions within a layout are correlated.

## Scope and audit

These are independent layouts from the B1.6 generator with the same camera, puck, contact mechanics, family of commands and valid-occlusion filters. No evidence here establishes transfer to a different camera, friction, shape, multi-object cascade, real robot or arbitrary push. This is a supervised one-push model with a calibrated front end. It does not test the sparse rollout architecture or establish computational savings. The outstanding question is whether a model working from its existing visual features can recover this physical quantity across layouts.

The fresh split uses seed 18121601 and the validation schedule. Its 64 families are separate from the earlier 16. The code checks for duplicate home coordinates, verifies file hashes and replays each fresh family from resets, including the full planning menu. On this hybrid laptop, importing PyTorch before creating the OpenGL context selected a different GPU and broke exact RGB equality. Keeping generation and independent replay in a separate Torch-free process restored exact agreement. All 64 families passed with the original checks. The new data now counts as evaluated evidence for future comparisons.

## Use a saved predictor

With the repository as the working directory, this runs one seed on an initial image and proposed action. The two outputs are position in millimeters relative to the bridge and the chosen shot in millimeters.

```python
import numpy as np
from afterimage_wm.puck_position import PuckPredictor

model = PuckPredictor.load("docs/evidence/afterimage-wm-puck-position/puck_11.pt")
with np.load("runs/gate-b16-position-v1/fresh/val/frames_000.npz") as f:
    frame = f["rgb"][f["frame_ids"][0, 0, 0]]
    xy_mm, aim_mm = model.recommend(frame, f["home"], f["first"][0])
    print(xy_mm, aim_mm)
```

## Reproduction

Use the project Python environment, the original B1.6 train and validation folders including their replays, and a new output path.

```powershell
$out = 'runs/gate-b16-position-reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_puck_layouts --root "$out/fresh"
.\.venv\Scripts\python.exe -B -m afterimage_wm.fit_puck_position --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_puck_position --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```

The full gate suite passed all 53 tests on the recorded run. The viewer presents saved measurements. All five weights, model settings and paired comparisons are archived beside it.
