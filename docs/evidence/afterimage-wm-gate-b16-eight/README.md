# Afterimage B1.6 · Can the existing world model fit eight layouts?

**No reliable fit after 1,160 updates.** Neither input mode solved both sides of a single matched pair requiring different shots at any of eight checkpoints. The final readout solved 12 of 13 pairs when given real endpoint features. This isolates a large gap in the forecast. The run doesn't identify the layer responsible or establish a hard limit on model capacity.

![Training shots and one geometry comparison](fit.png)

The right panel shows the first chosen layout and its first push. The two starting positions have disjoint successful aims. The model peaks in much the same place for both.

## Exact training commands

Eight layouts × two positions × two pushes × 11 shots = 352 trajectories. Of the 32 decision contexts, 28 have a viable shot. Thirteen pairs allow exits from both positions but require different shots. Each of 79 successful shots fails when the same commands are used at the other position. The baseline choosing the nearest available shot to center solves 11 contexts. The best possible common choice per pair, even with hindsight, solves 15.

| Inference on exact shots | Successes out of 28 possible | Both sides solved out of 13 | Balanced contact accuracy | Balanced exit accuracy |
|---|---:|---:|---:|---:|
| Previous 64-layout pilot, imagined | 11 | 1 | 50.0% | 50.0% |
| Previous 64-layout pilot, observed | 10 | 0 | 50.8% | 50.0% |
| Eight layouts, 580 updates, imagined | 8 | 0 | 51.5% | 50.0% |
| Eight layouts, 580 updates, observed | 8 | 0 | 50.3% | 50.0% |
| Eight layouts, 1,160 updates, imagined | 10 | 0 | 53.8% | 50.0% |
| Eight layouts, 1,160 updates, observed | 9 | 0 | 52.8% | 50.0% |
| Final head on real terminal grids, privileged | 24 | 12 | 70.2% | 81.0% |

Imagined mode sees the first image and proposed commands. Observed mode also sees the first push through frame six. Each rollout uses its own history and home reference. Balanced accuracy averages positive and negative recall at a 0.5 threshold. The normal planner ranks probabilities even if all fall below 0.5. Neither final mode classified any of the 79 actual exits as positive. The real-endpoint control sees the future and is only a diagnostic.

One weak signal appeared. When changing the geometry flipped the outcome, the imagined model ranked the successful world higher 61.4% of the time, with ties worth half. The average signed margin was only 0.54 percentage points. This ordering was 62.5% on nearby aims and 49.6% on held-out validation layouts. It did not lead to reliable decisions.

**Tie check.** The online training log uses the first stored maximum. The benchmark favors the nearest center, then lower offset, independent of randomized storage order. Seven observed situations had tied maxima at 1,160 updates. One changed the online count from 10 to 9. All tables and the plot use the benchmark rule. Recomputing the rollouts and head in FP32 from the same frozen features removed all ties and gave 8 imagined and 9 observed successes. Both still solved zero pairs. See [precision check](float32.json).

## New aims and validation

Every grid aim differs from the 11 sampled training commands. The planner compares 25 nominal shots, averaging each over three offsets at −5, 0 and +5 mm. The score averages actual outcomes at the chosen aims, including impossible contexts. These percentages use a different menu and denominator from the exact-shot counts.

| New grid | Prior pilot | Eight layouts at 580 | Eight layouts at 1,160 | Center | RGB geometry | Simulator |
|---|---:|---:|---:|---:|---:|---:|
| Familiar layouts, imagined | 37.5% | 31.3% | 30.2% | 34.4% | 62.5% | 88.5% |
| Familiar layouts, observed | 28.1% | 29.2% | 30.2% | 34.4% | 62.5% | 88.5% |
| Validation, imagined | 37.0% | 35.4% | 37.0% | 36.5% | 62.0% | 86.5% |
| Validation, observed | 32.8% | 32.8% | 35.9% | 36.5% | 62.0% | 86.5% |

On familiar layouts the hidden puck actually moved 119.6 mm on average when the starting position changed. The contact-probability-weighted mean aim shifted 1.11 mm in imagined mode and 0.05 mm in observed mode. These are behavioral proxies. They cannot rule out information stored internally. The model solved zero of 14 disjoint pairs on the training grid and zero of 27 on validation in either mode. Validation contains 16 development layouts used in earlier dataset design. No final test layouts were used.

## Controls and interpretation

- Used the first eligible layout IDs within predefined delay and reach cells, in order 8, 3, 1, 4, 7, 12, 9, 0. Two per delay, with a short stroke in the 4 and 10 step groups. No selection by outcomes.
- Same B1 persistent memory, 5,515,386 parameters, DINO features, initialization procedure, B1 visual probe, seed 1729, losses, auxiliary references and first 580-update schedule as the [previous pilot](../afterimage-wm-gate-b16-pilot/README.md). No continuation from its trained weights. All B1.6 warmup, training and reference data came from the eight layouts. The sampling change cycles all shots, without replacement within each cycle. The previous run sampled a wider set with a preference for informative shots.
- Four 5,772-transition warmup rounds. Each budget epoch includes 192 imagined and 112 observed examples. A second 580-update block was planned if either mode fell below 90% on balanced contact accuracy, balanced exit accuracy or fraction of solvable contexts solved at step 580. Adam state was retained, restarting the cosine schedule at 0.0001 for the trunk and 0.00003 for the head, ending at 0.00001. No validation decisions. Each trajectory appeared 21–22 times imagined and 12–13 observed, for 12,160 presentations in 2,015 seconds on a laptop RTX 3050.
- This is one seed and one optimization recipe. More repetition alone failed here. A focused next test would add a training-only paired ranking loss on the 79 geometry comparisons where the same shot changes exit status. Keep architecture, batches, and budget fixed and check both sides of each pair and new layouts. No such loss or further training was applied.

## Reproduction

From the repository root, use the existing B1 and B1.6 caches, previous pilot and its predictions. Training creates a new directory. For evaluation only, use `runs/gate-b16-eight` and omit training.

```powershell
$root = 'runs/gate-b16-eight-replay'
.\.venv\Scripts\python.exe -B -u -m afterimage_wm.overfit_gate_b16 --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.eval_eight --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_eight --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_eight_precision --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_eight --folder "$root/eval"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py' -v
```

[Metrics](metrics.json) · [Log](train.json) · [Forecast hashes](forecasts.json) · [Predictions and labels](forecasts.zip) · [Final local checkpoint](../../../runs/gate-b16-eight/epoch_40.pt)
