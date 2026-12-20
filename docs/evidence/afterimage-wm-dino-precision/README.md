# Frozen DINOv2 · Can the visible puck be localized precisely?

**Yes, on this apparatus.** A readout of block 3 selected using development images reached 0.35 mm mean absolute lateral error on 128 previously unseen starting images. A linear map of the original patch embeddings reached 0.25 mm on that set. The deeper features were less precise with the tested decoders. Changing how we trained the readout also improved results substantially on the very same final tokens.

[Interactive comparison](layers.html) · [All results](results.json) · [Development choices](lock.json) · [Matched interpolation control](matched.json) · [Calibration check](calibration.json) · [Compact patch readout](patch_linear.npz)

## Isolate the camera measurement

Predict visible XY relative to the known home command from one initial frame. No first push is needed to read the start. Each of 64 training layouts has two distinct starts. The two possible pushes per start do not create extra visual training examples. The primary evaluation uses 64 further layouts with seed 18121604. The earlier A and B evaluation sets provide two additional checks. None of the evaluation layouts entered a fit.

| Representation | Original training images, Y MAE | With translated copies, Y MAE | With copies, hidden-stop Y MAE | With copies, exits / 768 |
|---|---:|---:|---:|---:|
| Patch embedding | 1.04 mm | 0.25 mm | 4.94 mm | 634 |
| Block 1 | 1.47 mm | 0.35 mm | 5.41 mm | 636 |
| Block 3 | 0.88 mm | 0.35 mm | 5.89 mm | 632 |
| Block 6 | 1.32 mm | 0.58 mm | 6.45 mm | 627 |
| Block 9 | 1.80 mm | 0.99 mm | 9.04 mm | 614 |
| Final tokens | 2.19 mm | 1.28 mm | 10.23 mm | 598 |
| Final tokens, earlier 3 × 3 interpolation | 1.92 mm | 1.11 mm | 10.27 mm | 603 |

The development set (16 layouts) selected block 3 with training shifts by mean absolute XY error. We retain it as the primary early-layer result. The patch embedding was better on this new test. We did not use that outcome to select an operational layer.

- **Readout training matters.** With the same final tokens, translating training images reduced error by 0.91 mm for the four-token readout, with a paired 95% interval of 0.50–1.46 mm. It also helped the earlier interpolation scheme. Replacing interpolation alone did not reliably improve final-token precision.
- **Layer matters.** With the same training shifts, four-token input arrangement and regression search, block 3 improved on final tokens by 0.93 mm (0.74–1.13). Its forward X error was 0.27 mm. The lateral 90th percentile was 0.71 mm and 122/128 starts were within 1 mm. The patch embedding achieved 127/128 within 1 mm. DINO is capable of submillimeter localization under these conditions. This does not establish irreversible information loss in late layers.
- **The pattern repeats.** On A and B's earlier evaluation sets, block 3 gave 0.36 and 0.32 mm lateral error respectively. The matched final tokens gave 1.47 and 1.50 mm.
- **Precision changes actions.** Swapping the two estimated starts from block 3 within a layout at fixed pushes reduced exits from 632 to zero. This is a deliberately mismatched control.

## Follow the error into the hidden stop

All coordinate readouts feed exactly the same saved five [Milestone 1](../afterimage-wm-puck-position/README.md) one-push predictors. Only their initial XY input changes. There are 256 decisions with three execution offsets each. The simulator hindsight ceiling is 648/768. Intervals resample 64 layouts, keeping both starts, pushes and execution offsets together.

The original calibrated RGB detector had 0.60 mm starting Y error, 3.29 mm hidden-stop Y error and 635/768 exits. The block 3 readout yielded 632/768, a difference of −0.39 percentage points (95% interval −1.30 to +0.39). The frozen direct DINO-to-stop network gave 519/768. That last comparison changes both the feature path and downstream predictor. It does not demonstrate an improvement to the Afterimage rollout.

**Post-hoc calibration diagnostic.** Even exact simulator starts produced 4.59 mm stop error through the frozen predictor. Its training detector had a consistent offset. Adding the mean detector-minus-simulator difference from the training set, +0.34 mm in X and −0.52 mm in Y, reduced the error with exact starts to 2.50 mm. Block 3 fell from 5.89 to 3.99 mm and the patch embedding from 4.94 to 3.31 mm. The original results above and the viewer use the uncorrected coordinates. This diagnostic was motivated by the test results and is exploratory.

## Readout design

We ran the local frozen ViT-S/14 in inference mode on 196 × 196 frames. Hooks captured the patch embedding, transformer blocks 1, 3, 6 and 9, and final normalized patch tokens. The four-token readout projects a nominal start 135 mm forward of home to the nearest patch-grid intersection using the fixed camera. It keeps the four adjacent tokens distinct, regresses the pixel offset to the true projected center, and converts the estimate back to millimeters. The nominal start alone has 5.91 mm lateral error. The archived 3 × 3 interpolation control predicts physical XY directly. Its matched control shifts the sampling center by exactly the augmentation displacement.

The shifted training condition uses nine integer translations, every combination of −5, 0 and +5 pixels in X and Y. The target moves by the known translation. The 1,152 views still represent 128 distinct training starts. Evaluation uses a single unshifted view. We selected linear or Gaussian kernel ridge regression and regularization on development XY error per condition. No network weights changed. No image detector, segmentation mask or simulator coordinate is supplied to DINO readouts at inference. The common camera calibration, narrow starting region and single simulated puck limit generalization claims. Experiment C was not run.

## Reuse the compact linear readout

[Implementation](../../../afterimage_wm/dino_patch_position.py) · [Selected block 3 fit, local run](../../../runs/gate-b16-dino-precision/readouts/block3_aug.npz)

The patch embedding fit selected a linear kernel, so the dual regression collapses to a 1,536 × 2 matrix and two biases. The saved 25,098-byte file excludes the frozen patch embedding weights. Its outputs were verified against all 128 stored test estimates using the patch embedding alone. No transformer blocks are needed for that variant. Latency was not benchmarked.

```python
import numpy as np
from afterimage_wm.dino_patch_position import position

# tokens is a NumPy batch of frozen ViT-S/14 patch_embed outputs [B, 196, 384]
# before adding positional embeddings. home is the [B, 2] pusher home in meters.
with np.load("docs/evidence/afterimage-wm-dino-precision/patch_linear.npz") as fit:
    xy_mm = position(tokens, home, fit)
```

## Reproduction

With the original training and development data, evaluation layouts A and B, cached local encoder and earlier saved predictors, use a fresh output folder. Run generation first in its own Python process to keep rendering consistent.

```powershell
$out = 'runs/gate-b16-dino-precision-reproduction'
$env:OPENBLAS_NUM_THREADS='2'
foreach ($module in 'dino_precision_data','encode_dino_precision','fit_dino_precision','registered_dino_control','score_dino_precision','calibrate_dino_precision','dino_patch_position','view_dino_precision') {
    .\.venv\Scripts\python.exe -B -m "afterimage_wm.$module" --out $out
    if ($LASTEXITCODE -ne 0) { throw $module }
}
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```

All 71 gate tests passed on the saved run. Viewer checks covered 18 method choices and all 64 new layouts.
