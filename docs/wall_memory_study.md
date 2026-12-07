# Which wall comes back?

afterimage can remember the wall it saw while rotating at a fixed location. The camera can return to a pixel-identical anchor, wait, turn blind through a full revolution, reverse direction, and predict a target angle it never observed. Swapping the stored visual codes switches the wall in the prediction. All sample images in the viewer come from recorded model outputs.

## What changed

The normalized GRU previously identified 8 of 16 walls after being trained through an entire look-and-return sequence. We retained that checkpoint as the fallback predictor. The new architecture has a 24-slot visual memory indexed by relative turns. Only real observations write slots. The action stream supplies changes in bearing. Neither simulator position nor a map is input to the model.

First, with raw RGB memory, we fit the displacement between neighboring bearings using actual left, middle and right image triplets. The fit converged from 6 pixels per turn to 11.875. Next, we trained an encoder and decoder for each image column. A 32 × 48 color frame becomes 48 columns of 8 learned values, or 384 floats instead of 4,608 RGB channel values. This is 12× fewer scalars in the bank than a float RGB bank. Compared with storing the original uint8 frame, the float32 code uses 1,536 bytes per heading instead of 4,608, a 3× reduction before metadata or model weights.

Each codec trained for 1,600 Adam updates on 1,536 images from 64 additional training maps, with 192 validation images from eight separate maps. The three runs used initializations 1729, 1730 and 1731, identical image batches, the same frozen GRU and the same turn calibration. At a stored bearing the model decodes the saved code. At a missing bearing it decodes the nearest views on either side and shifts and blends their overlapping columns. Uncovered columns use the GRU forecast. Forward and backward actions invalidate the view bank because a turn count cannot locate the camera after translation.

## What was tested

The first two pilots used separate 16-pair cohorts. The compressed model on the second cohort got 32/32 withheld views correct. Erasing history gave 16/32. Its withheld image MSE was 0.000549, compared with 0.002447 for the same codec with the initial untrained turn calibration. Replacing the learned calibration with the camera specification gave 0.000551. [Pilot results](evidence/view-codes/withheld.json).

The scale study then fixed the protocol, thresholds and the new seed interval before scoring any of the three models. It used 128 new pairs (256 distinct grid fingerprints), chosen by the simulator alone. The matcher searched seeds 20001–21193. Both variants had to share exactly the same native anchor at the start and after the return, and differ by at least 0.004 normalized RGB MSE at **both** target bearings. Both grids had to be new and disjoint from the checkpoint's training and validation grids. This deliberately selects visible, discriminable wall differences. [Protocol](../configs/wall-stress.json).

Half of the pairs looked left, half right. The sensor sampled 0°, 30°, 60°, 90° and 120° on the outward sweep, then saw the shared anchor after returning. Pairs received 0, 5, 50 or 200 additional observed waits. Every blind query included a complete rotation and a three-turn excursion in each direction before the final approach. The held-out angles were 45°, 75° and 105°. The corresponding seen targets were 60°, 90° and 120°. Each pair was assigned one delay, direction and target depth. A correct choice means the prediction was closer in float RGB MSE to its own world than to the other one.

## Results on the frozen cohort

| Model or intervention | Withheld wall correct | Seen wall correct | Withheld pixel MSE |
| --- | ---: | ---: | ---: |
| Original full-clip GRU | 128/256 | 128/256 | 0.011924 |
| Copy the observed neighbor on the farther-bearing side | 204/256 | 256/256 | 0.006559 |
| Compressed visual memory, seed 1729 | 256/256 | 256/256 | 0.000626 |
| Compressed visual memory, seed 1730 | 256/256 | 256/256 | 0.000681 |
| Compressed visual memory, seed 1731 | 256/256 | 256/256 | 0.000651 |
| Full RGB memory with the known camera shift | 256/256 | 256/256 | 0.000561 |

At each trained initialization, swapping only the visual bank made 256/256 predictions closer to the donor on each query. Swapping only the GRU state preserved 256/256 original wall choices. Erasing history gave 128/256. The primary CPU rerun agreed with CUDA on every binary choice in every intervention. The raw RGB geometry control produced the lowest image error. At the seen angle an exact saved frame is sufficient. The trained memory’s advantage here is compact storage with useful blind interpolation.

For the primary model, both recipients were correct in all 128 pairs on the withheld query. The approximate 95% Wilson interval treating a map pair as one sampling unit is 97.1–100%. The three initializations share test maps and inherited weights. An independent map sample would provide stronger evidence than counting these runs as independent trials. The largest mean withheld-view error for the primary model was 0.001206 on seed 20255. The viewer can jump to the highest-error pair for every intervention.

These experiments cover fixed-position rotation in a deterministic raycaster with nearby observed bearings. They do not establish recall after walking, long-range 3D mapping, continuous camera motion, or unfamiliar scene appearance. The movement checks verify that stale visual codes stop contributing after a translation command. They do not measure successful navigation after translation.

## Reproduction

From the repository root, use a fresh output directory for each evaluation. The source GRU is the normalized 120-update look-return checkpoint in the [preceding study](memory_transplantation.md#training-through-the-blind-return-view). The original CPU environment can score checkpoints trained on CUDA.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m afterimage calibrate-views --device cpu --checkpoint runs/cuda/look-return/step-000120.pt --out runs/repro-rgb
& $py -m afterimage.stress collect --out runs/repro-scale/cohort
foreach ($s in 1729,1730,1731) {
    & $py -m afterimage train-view-codes --init-seed $s --device cuda --checkpoint runs/repro-rgb/step-000160.pt --out "runs/repro-codec-$s"
    & $py -m afterimage.stress score --device cuda --checkpoint "runs/repro-codec-$s/step-001600.pt" --data runs/repro-scale/cohort --out "runs/repro-scale/seed-$s"
}
& $py -m afterimage.stress score --device cuda --known-geometry --checkpoint runs/repro-rgb/step-000160.pt --data runs/repro-scale/cohort --out runs/repro-scale/rgb-geometry
& $py -m afterimage.stress score --device cuda --checkpoint runs/cuda/look-return/step-000120.pt --data runs/repro-scale/cohort --out runs/repro-scale/gru
& $py scripts/export_scale.py runs/repro-scale website
```

The archive includes individual scores, checkpoint hashes, membership of the cohort and the fixed pass thresholds. The self-contained HTML export includes all 128 pairs and works offline. [Interactive study](../website/scale.html) · [Evidence archive](../website/scale-evidence.zip).
