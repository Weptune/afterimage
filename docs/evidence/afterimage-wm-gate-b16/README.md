# Afterimage · Revised training data and shortcut audit

**B1.6 version 2 · Frozen features only · No training or fine-tuning**

Use [the current training split](../../../runs/gate-b16-v2/train/manifest.json) and [validation split](../../../runs/gate-b16-v2/val/manifest.json) for a subsequent, separately authorized pilot. The generator, frozen feature cache, loader and audit are complete. No model improvement has been measured. The B1 checkpoints still match their archived hashes.

## What the data now requires

| Check | Training | Validation |
|---|---:|---:|
| Layout families | 64 | 16 |
| Distinct physical trajectories | 2,816 | 704 |
| Distinct starting contexts before the second shot | 256 | 64 |
| Silent frames checked | 2,048 | 544 |
| Hidden stops within 30 mm of center | 91 | 27 |
| Contacts | 1,042 | 257 |
| Successful exits | 630 | 147 |
| Contacts without exit | 412 | 110 |
| Exits opposite the original lane rule | 238 | 53 |
| Changes in contact when only starting geometry changes | 960/1,408 | 239/352 |
| Changes in exit when only starting geometry changes | 628/1,408 | 143/352 |
| Changes in exit when only first push changes | 566/1,408 | 139/352 |
| Old lane-sign rule, contact accuracy | 61.2% | 62.1% |
| Old lane-sign rule, exit accuracy | 55.5% | 55.8% |
| Always predicting no exit, accuracy | 77.6% | 79.1% |

For the common 25-shot planning menu, 106 of 107 training geometry comparisons and 27 of 27 validation comparisons where both contexts were solvable had disjoint optimal aim sets. Changing only the first push also required a different optimal aim for 84/109 training and 22/27 validation comparisons. Compare actions on equivalent contexts. Randomized row order is a storage convenience. Do not feed row order, layout identifiers, feature indices, labels or simulator state to the network.

### Validation outcomes for a selected shot

Mean realized exit fraction at the recommended aim over three execution offsets, including unsolvable contexts. No method was fitted to this dataset.

| Method | Normal stroke (48 contexts) | Short stroke (16 contexts) | Overall |
|---|---:|---:|---:|
| Best available aim using simulator truth | 100.0% | 45.8% | 86.5% |
| Calibrated initial RGB geometry | 82.6% | 0.0% | 62.0% |
| Command-only upper bound on these paired contexts | 54.9% | 29.2% | 48.4% |
| Always aim at center | 48.6% | 0.0% | 36.5% |
| ±70 mm lane rule | 34.7% | 0.0% | 26.0% |
| Saved B1 action-only GRU | 23.6% | 6.3% | 19.3% |

The upper bound allows hindsight to choose the best single aim for each pair of identical command sequences across different geometry. Any command-only policy with no branch identifier must give both cases the same answer. The RGB rule uses known camera and table calibration. It outperforms that bound overall but fails on the shorter stroke, where its approximation ignores how far the striker travels. This is a useful stress case with only four validation layouts.

### Remaining risks and next decision

- An always-negative exit classifier can look strong. Use actual chosen-shot utility and regret, balanced metrics and positive recall. Report normal and short reach separately.
- The 25 mm subset has 27 sampled exits from 704 training attempts and 6 from 176 validation attempts. On the denser planning grid, 38/64 short training contexts and 9/16 short validation contexts have a viable shot. Use the planning labels to evaluate feasibility. Absence of a sampled success among 11 aims is insufficient evidence of impossibility.
- For a future pilot, keep a natural evaluation mix. Within the training split prioritize whole matched groups that include both outcomes while retaining groups with no exit. Use separate metrics for contact and exit. Preserve the current architecture initially to isolate the data change.
- No overlap was found in bridge positions, initial RGB hashes or exact command sequences between these splits, or in bridge positions with B1.5 development. This guards known shortcuts without proving that every shortcut is gone. The 16 validation layouts informed data design and cannot support a final generalization claim.

## How this dataset was built

The previous B1 paired data had 304 trajectories. In the imagined subset, command direction alone classified all contacts correctly. Every contact across both protocols led to an exit. No puck stopped within 30 mm of center. The revised generator changes coverage while preserving the B1 simulator, overhead camera, frozen DINOv2-Small and first-push mechanics.

Each independent family crosses two initial positions with two first pushes and 11 common follow-up shots sampled across −125 to +125 mm. The layout, lighting, home, first commands and follow-up commands remain identical across each matched geometry comparison. Each position also has both first pushes. Starting order, push order and shot order are randomized. A family's entire set of derivatives belongs to one split. No generator condition requires a hit, miss, exit, particular sign or difference between outcomes. Cases with no exit remain in the data.

The generator rejects invalid entry, indistinguishable starts, target visibility or excess speed during the silent interval, and unequal sibling pixels during that interval. Across the two splits six attempts failed motion limits and two failed pixel equality. No case was rejected on a second-shot label. The delay is 4, 6, 8 or 10 steps during training, and 4, 6, 8 or 12 in validation. Delay 12 checks extrapolation, with only four validation families at that length.

Three quarters of layouts use the B1.5 reach distribution. One quarter use a deliberately restricted stroke. The first draft let the short reach vary from 5 to 55 mm beyond the bridge center. In the four validation layouts assigned to this condition, no second shot could succeed. Version 2 fixes the short reach at 25 mm while keeping the starting geometry, controls before the second shot and aim samples paired to the draft. This is a development choice informed by an inspection of validation outcomes. Treat validation as diagnostic. No final test set has been generated or inspected.

## Data contract

Local root is `runs/gate-b16-v2`. The original draft remains separate under `runs/gate-b16`. Only version 2 is intended for the next pilot. The local caches are ignored by Git.

- `train` and `val` each hold a manifest with split seed, sampling parameters, observed motion limits, layout identities and data checksums. Keep metadata and labels out of model inputs.
- `frames_NNN.npz` holds unique RGB frames, per-trajectory frame indices, zero-action reference indices, two first action sequences, the common follow-up menu and home control. It includes future frames as supervision. Use the view loader to isolate observations.
- `features/z_NNN.npy` stores an FP16 array of shape [unique frames, 196, 384] for each layout. The index records the encoder hash, frame count and shard hashes. Pixel-identical frames share an index within their family.
- `truth_NNN.npz` stores contact and exit labels separately, final coordinates, final visibility, hidden coordinates at the cut and the seven-step post-cut position/contact trace. Simulator coordinates are relative to bridge center, in meters. Validation also records the separate full menu. The full menu audit in `planning_check.npz` is for evaluation only.
- Each physical episode has two views. Imagined mode sees only frame 0 and home. Observed mode sees frames 0–6 and the actual first commands. The same episodes serve both modes. No fixed hold versus lunge convention identifies the task. Copying one view into the other split would leak data.
- The loader returns four independent observation roots, one per geometry and first-push combination. Each root owns its own reference across candidate shots. For a future rollout, flatten the first two axes of commands, repeat each observation state for its candidate count, and pass four reference groups. The old B1 pair collator shares references across distinct observed histories and is unsuitable here. A future optimizer will need a grouped batch adapter. No trainer was changed.

```python
from afterimage_wm.data_gate_b16 import ROOT, read_family
context, supervision = read_family(ROOT / "train", 0, "imagined", shots=[0, 4])
# Only context is valid input to a model. Do not supply supervision to inference.
```

## Reproduce

Run in the project environment with the existing local DINO source, checkpoint and B1 action-only GRU. Use a fresh output root. Generation refuses to overwrite existing split directories. The feature encoder uses inference mode. No optimizer is invoked.

```powershell
$root = 'runs/gate-b16-replay'
.\.venv\Scripts\python.exe -B -m afterimage_wm.build_gate_b16 --root $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.data_gate_b16 --root $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.replay_gate_b16 --root $root
.\.venv-cpu\Scripts\python.exe -B scripts/check_gate_b16.py --root $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.controls_gate_b16 --root $root
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_gate_b16.py -v
```

The integration test uses the canonical version 2 path. The synthetic test runs without local data. The NumPy audit checks file integrity, dimensions, cross-split overlap, time alignment, label consistency, silent-delay identities and control ceilings. Independent simulation replays each sampled shot from reset, checking every reveal position and event, all final images and the first full image sequence per context. It also computes a separate planning grid of 25 aims under ±5 mm execution errors and nominal execution, sharing the 51 unique offsets. A context with no successful sampled aim can still be feasible on that grid.

[Audit](audit.json) · [Frozen controls and their chosen offsets](controls.json) · [Reproduction metadata and labels](metadata.zip)
