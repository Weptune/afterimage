# Where the frozen world model carries puck position

**The imagined branch retains information the original planner fails to use.** At the end of the silent delay a decoder reading the spatial difference between a branch and its reference reached 26.37 mm lateral error without seeing the first push again. Giving it the push reduced that to 17.78 mm. The original planner succeeded in 201/768 executions on the same 64 evaluation layouts. Aiming from those two readouts gave 450 and 556 exits respectively.

[Stage comparison](position.svg) · [All 66 readout configurations](scores.csv) · [Paired error changes](paired.json) · [Predictions, original planner scores and trace hashes](measurements.zip) · [Milestone 1](../afterimage-wm-puck-position/README.md)

![Lateral position error by stage](position.svg)

## What was held fixed

We used the [64-layout B1.6 pilot](../afterimage-wm-gate-b16-pilot/README.md), epoch 20, seed 1729, and the frozen DINOv2 ViT-S/14. There was no update to either network. We trained diagnostic regressions on 64 layouts, 256 situations. The original development split has 16 layouts. The main results use the same separate 64 layouts as Milestone 1. They are unseen by these fits but previously evaluated during this project. All are from the same simulated apparatus.

Every decoder predicts the puck stop **before the follow-up shot**, even when reading later model activations. Each new readout recommends the nearest of 25 nominal aims to predicted Y. The simulator scores that choice at −5, 0 and +5 mm. The original policy instead maximizes predicted average exit probability. Exit gains from the readouts include both a new training target and a different decision rule.

| Imagined input or representation | No extra push, Y error | With push, Y error | With push, exits / 768 |
|---|---:|---:|---:|
| Commands alone | — | 52.76 mm | 95 |
| Calibrated linear baseline | — | 6.08 mm | 647 |
| DINO initial grid | 40.04 mm | 18.99 mm | 548 |
| Projected initial grid | 40.27 mm | 19.20 mm | 553 |
| Initial memory slots | 55.71 mm | 48.12 mm | 198 |
| After strike | 38.21 mm | 22.72 mm | 520 |
| After first retraction step | 42.69 mm | 32.25 mm | 416 |
| Start of delay, frame 6 | 42.81 mm | 32.60 mm | 420 |
| End of silent delay | 42.50 mm | 32.91 mm | 417 |
| Reference alone at delay end | 39.68 mm | 19.39 mm | 550 |
| Branch minus reference at delay end | 26.37 mm | 17.78 mm | 556 |
| Memory slots at delay end | 49.41 mm | 49.39 mm | 227 |
| Terminal grid of center follow-up shot | 42.99 mm | 30.94 mm | 400 |
| First convolution and activation | 57.74 mm | 45.75 mm | 274 |
| Second convolution and activation | 55.83 mm | 52.27 mm | 175 |
| Third convolution and activation | 55.96 mm | 53.44 mm | 183 |
| All 51 exit and contact scores | 55.91 mm | 52.84 mm | 119 |

## Where recovery changes

All paired intervals below resample 64 whole layouts 10,000 times. They describe this fixed checkpoint and probe comparison. They do not account for multiple comparisons, new training seeds or new physics.

- **Vision.** DINO plus commands decoded both directions of change correctly in all 128 geometry and 128 push contrasts. Its forward X error was 6.90 mm. Its lateral precision still trails the color-calibrated linear predictor. Changing from DINO to the input projection added 0.21 mm of lateral error (95% interval −0.66 to +1.09). Using initial memory slots instead of DINO added 29.13 mm (+25.59 to +32.69). The projection preserves a useful signal. The memory path is already weak at initialization.
- **Strike and retraction.** With the same command access, error rose 9.53 mm from strike to the next retraction step (+6.10 to +12.94). It rose only 0.31 mm over the silent delay (−0.58 to +1.24). Slot tensors were bit-identical from frame 6 to the cut in both modes. Without push inputs, the final imagined slots tracked the direction of all 128 push changes, yet missed most of the size of geometry changes. Their geometry shift error was 94.64 mm.
- **Reference and branch.** Separating the stored spatial difference from the combined grid reduced error by 15.13 mm with commands (11.45–18.99 improvement), or 16.13 mm without them. The difference alone gave the correct direction in every matched comparison of both types. This shows that both signals remain accessible. It does not establish a unique coordinate representation. With push supplied, the difference's 1.21 mm advantage over DINO was inconclusive (change −3.26 to +0.69).
- **Output.** Holding the follow-up fixed at center, the terminal grid retained roughly the same decodability as the grid before that shot. With commands the first convolution and activation added 14.82 mm (+10.93 to +18.88), then the second added 6.52 mm (+2.54 to +10.45). The first comparison used the same registered linear kernel and regularization on both sides. After the second convolution the map is coarser. All 51 penultimate features together still gave 51.88 mm error. The trained head was built to predict outcomes, so low position decodability alone would not establish failure. Its actual decisions solved both sides of zero of 107 necessary geometry changes and zero of 77 necessary push changes.
- **Observed entry.** This mode gets real frames through frame 6, when the puck is already fully hidden. At the cut, its grid gave 52.75 mm and its private slots 46.76 mm with commands. The original observed policy got 209/768 exits. Evidence from the imagined branch cannot be assumed to transfer to observed memory.

## What the measurements establish

We measured cross-layout recoverability with small supervised readouts. A worse readout can reflect compression, a change of coordinates or limited labeled data. These tests cannot show that a tensor contains zero information or assign causal blame to individual weights. Small differences between probe choices are exploratory. The near-equal reference and initial-DINO results when the push is supplied also mean this test has yet to show a planning advantage for running the world model over reading the initial frame.

The most useful next controlled test is a position readout from the branch difference, compared with the same readout on initial DINO and on the reference. Keep the backbone frozen first. If training the backbone later, compare spatial position supervision during retraction against changing only the outcome head. Keep the calibrated linear baseline and score new layouts. No such training was started here.

## Method and verification

Each representation has separate linear and Gaussian kernel ridge candidates. Four training-only folds hold out whole layouts, optimizing lateral absolute error over the six ridge penalties in the code. Grid candidates include the full field and a 3 × 3 bilinear patch sample around the apparatus's nominal start, located by the home command and fixed camera. Neither uses the true starting position. The no-extra-push version has only an intercept beyond its representation and any such spatial alignment. The second version adds home and three varying push coordinates as unregularized linear features. We also fit auxiliary starting-coordinate outputs with no effect on hidden-position coefficients. The calibrated control alone uses the separate RGB centroid.

The full 51-candidate rollout used the original home reference, inference precision and sibling groups. All archived train and development forecasts agreed within 0.000001. We verified the equality of the first and last sibling grid before the follow-up, then reproduced the center sibling cut and all exit/contact predictions exactly in the second pass. No frames after the fork enter imagined inference. The 58 gate tests passed. Local raw captures occupy about 2.67 GB in [the run folder](../../../runs/gate-b16-position-trace/).

To reproduce with the existing datasets, feature cache and pilot checkpoint, use a new directory.

```powershell
$out = 'runs/gate-b16-position-trace-reproduction'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -B -m afterimage_wm.trace_puck_position --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.probe_puck_position --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.trace_puck_head --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_puck_head --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_puck_trace --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```
