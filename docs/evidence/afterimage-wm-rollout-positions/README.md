# Experiment B · Supervision throughout the rollout

**Intermediate tracking improved. Final shot success did not improve reliably.** On 64 new layouts, Experiment B reduced mean absolute lateral error over all predicted steps from 25.63 to 20.47 mm. At the final stop the advantage over A narrowed to 0.84 mm. B recorded 527 successful executions, three fewer than A and five fewer than direct DINO.

[Compare the 64 new layouts](comparison.html) · [Metrics and paired comparisons](summary.json) · [Training record](training.json) · [Prediction hashes and changed weights](predictions.json) · [Training label audit](positions.json) · [New forecasts](holdout.npz) · [Earlier evaluation forecasts](previous.npz)

## The decision test

| Method | Prior A layouts / 768 | New layouts / 768 | New success | New final Y error | Normal / 576 | Short / 192 |
|---|---:|---:|---:|---:|---:|---:|
| A, original frozen rollout | 520 | 530 | 69.0% | 21.32 mm | 481 | 49 |
| Fine-tune only on final stop | 526 | 529 | 68.9% | 21.42 mm | 478 | 51 |
| B, supervise every step | 538 | 527 | 68.6% | 20.48 mm | 492 | 35 |
| Direct DINO plus push | 548 | 532 | 69.3% | 21.45 mm | 486 | 46 |
| Calibrated linear fit | 679 | 675 | 87.9% | 6.73 mm | 576 | 99 |
| Small supervised predictor | 692 | 686 | 89.3% | 3.31 mm | 576 | 110 |
| Best available aim with hindsight | 705 | 698 | 90.9% | — | — | — |

On the new set B gained 11 exits on normal strokes versus A and lost 14 on short strokes. Its paired 95% success difference was −0.39 percentage points versus A (−3.65 to +2.87), −0.65 versus direct DINO (−5.47 to +4.17), and −0.26 versus endpoint-only training (−3.65 to +3.00). The point estimates are close. These data do not establish equivalence. The earlier set's 18-exit improvement over A did not repeat.

B picked optimal shots in both situations for 63/112 pairs requiring a change with starting geometry and 52/97 pairs requiring a change with the push. A achieved 58 and 52 respectively. The small predictor achieved 105 and 92. Only 78/256 of B's stop estimates were within 10 mm laterally, compared with 85 for A and 247 for the small predictor.

## What improved inside the rollout?

Mean absolute lateral coordinate error on new layouts in millimeters. All estimates refer to the actual puck location at that step.

| Step | A | Endpoint only | B | Paired 95% interval for B minus A |
|---|---:|---:|---:|---:|
| Aim | 7.13 | 7.11 | 5.69 | −1.85 to −1.03 |
| Strike | 18.27 | 18.10 | 14.34 | −5.16 to −2.71 |
| First retraction step | 27.81 | 27.97 | 19.00 | −11.14 to −6.49 |
| Start of delay | 33.68 | 33.80 | 25.12 | −11.59 to −5.66 |
| Final stop | 21.32 | 21.42 | 20.48 | −2.41 to +0.74 |
| Average over steps within each situation | 25.63 | 25.71 | 20.47 | −6.95 to −3.41 |

The larger early gains shrink as A's estimate improves during the delay. This pattern gives no evidence that delay length erased a precise final estimate. On the previous layouts B also reduced mean trajectory error, from 22.84 to 19.41 mm. The meaningful remaining target is accurate final localization on the precision-sensitive decisions. The data do not justify a claim of superior planning or a recommendation to scale this recipe.


## Experimental controls

The starting point was the epoch-20 B1.6 pilot with the five selected [Experiment A](../afterimage-wm-position-head/README.md) position heads. We left DINOv2, the heads, the hard routing network and the original outcome classifier frozen. The rollout parameters, including visual projections, transformer blocks, action encoding and memory, were trainable. Both new checkpoints load strictly into the existing architecture. No new inference inputs or layers were added.

The two training runs used identical initial weights, layout order, proposed pushes, AdamW settings, clipping at 1 and cosine learning-rate decay from 0.00001 to 0.000001. Seed 1729, five passes through the same 64 training layouts, two layouts per batch and 160 updates per run. Each layout crosses two starts and two pushes. The runs use only frame zero as visual input. Labels were replayed at each step from the training simulator and the final positions were checked against the archived truth. There are 3,584 XY samples including 256 starting positions. The remaining 3,328 states are predictions, repeated each epoch.

- **Endpoint only** minimizes the mean of the two squared standardized coordinate errors at the end of the silent delay.
- **B** retains that term and adds 0.5 times the mean error over steps 1–5 plus 0.5 times the mean over steps 6 through the penultimate step. This gives the moving and hidden phases equal auxiliary weight despite different delay lengths. Both runs use the same optimizer, although their total loss scales and gradient norms can differ.

At each step the five heads read the spatial difference from the shared reference in the same home-aligned 3 × 3 patch neighborhood. The mean predicted correction is compared with the actual X and Y relative to the bridge. For the first five steps, a linear push term and residual standard deviations fitted on training positions convert between standardized errors and millimeters. From step six onward we use A's unchanged calibration. The early calibration is a training and diagnostic aid. Only the final predicted Y chooses the follow-up shot. The original heads were already fitted on these training layouts, so low training error is weak evidence of transfer.

## Evaluation and limitations

The original 64-layout A evaluation is a replication set. The primary 64-layout evaluation uses seed 18121603 with the same camera, contact mechanics and generator. All layout home coordinates were checked for uniqueness across the 272 training, development and evaluation layouts. We replayed the new families independently and committed forecasts before scoring them. Only the final checkpoints were scored. Both comparisons used the same batch shapes as A. The original A, direct DINO and small predictor choices reproduced exactly on A's evaluation set.

All methods choose one of 25 nominal aims. Each choice is executed at −5, 0 and +5 mm offsets. The three offsets and the four decisions within each layout are correlated. The intervals resample 64 whole layouts 10,000 times. They describe uncertainty across layouts for the fixed models. There is only one backbone fine-tuning run per objective. No claim about other seeds, larger training budgets or changed physical laws follows. The earlier heads use five fixed seeds, which do not count as independent backbone replicates.

## Reproduction

Use the existing B1.6 data, A's locked heads, the pilot and local DINO weights. Keep simulation generation and replay in the same process for renderer consistency. The new weights are saved separately as [B](../../../runs/gate-b16-rollout-positions/fit/trajectory.pt) and [endpoint only](../../../runs/gate-b16-rollout-positions/fit/endpoint.pt). No prior checkpoints were overwritten.

```powershell
$out = 'runs/gate-b16-rollout-reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.build_rollout_positions --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.train_rollout_positions --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.eval_rollout_positions --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_rollout_positions --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_rollout_positions --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```

All 66 gate tests passed on the recorded run. Tests include spatial sampling agreement, per-step gradients, matched batch scheduling, checkpoint integrity and independent score reconstruction. The viewer uses recorded decisions and simulator results.
