# Does scaling change what the agent learns?

[Manuscript, pages 40–44 and 56](../../../paper/main.pdf) · [Plan and sequence of follow-ups](../../VISUAL_SCALE_PLAN.md) · [Every seed and control](summary.json) · [Input hashes and environment](manifest.json)

All results are development results. We reused the latch simulator, generated new layouts and ran a separate larger sign experiment. The earlier world model, cohorts and locked verdicts are unchanged. Each follow-up in the plan explains which prior observation motivated it. The same held-out layouts and glyphs were used during development, so nothing here is a final blind result.

## Verify and reproduce

Run the first command at the repository root with Python and NumPy. It rebuilds the numerical summary without Torch or weights. The second command requires Torch and checks against direct simulator builds and the saved bay networks.

```sh
python -m scripts.check_visual_scale
python -m unittest tests.test_visual_scale
```

To regenerate the experiment use a clean copy of the repository, keeping this directory's original contents separately for comparison. The training commands skip completed result files. For a fresh run set up an empty docs/evidence/visual-scale directory in that copy. The original runs used PyTorch 2.6.0+cu124 on a 4 GB laptop RTX 3050. CPU fallback is slower. Numerical results can differ on other hardware. Allow several GB for generated arrays and local checkpoints.

```sh
python -m scripts.visual_scale_data
python -m scripts.visual_scale
python -m scripts.visual_movie_data
python -m scripts.visual_movie
python -m scripts.visual_followup
python -m scripts.visual_timing
python -m scripts.bay_evidence
python -m scripts.bay_transfer
python -m scripts.check_visual_scale --write
python -m scripts.check_visual_scale
python paper/make_visual_scale.py
python paper/build.py
```

The summary checks all 81 latch fits and 12 inspection systems, including both network exchanges. It reads the arrays directly and verifies the extended training prefixes, the case labels, paired sign codes and action choices. It reconstructs decision scores from saved predictions. It does not rerun every network or re-render the full corpus. The simulator unit test checks 16 cases and both actions on each of three example layouts/modes. The visual checkpoint files and generated training bank live locally under runs/visual-scale. The compact inspection weights, decisions and predictions are included here. The TeX archive is for building the article.

## Visual prediction

Each layout has 16 cases in the order in afterimage/latch_doors.py. The two queries share the same observed history. The direct target is RGB at simulator row 30, column 32 for each cart action. These two outcomes reveal the correct decision. Full-picture prediction targets the whole outcome after averaging each 4 by 4 pixel block. The raw policy compares red intensities at pooled row 7, columns 7 and 8. Reducing the intensity difference after subtracting a separate training midpoint per bay is an extra diagnostic. See red-range.npz. Positions are zero based.

The arrays in labels.npz store direct targets. Each model archive contains the loss history, parameter count and predicted colours in train, dev and paint. For training we score at most the first 2,048 cases. All 2,048 development cases are evaluated together with a repaint of those same cases. A group contains all eight combinations of fault side, recorder and exchange for one layout and lamp state. The repaint cycles the channels in the two underlying paint colours and re-renders. The fault, signs' stripe identities, geometry and decision stay fixed.

| Training comparison | Exact, three-seed average | Interpretation |
|---|---:|---|
| 112,038 parameters, 600 updates | 49.90% | Did not fit the observed training sample either |
| Same initialization and data, 3,600 updates | 100% | All 600 initial losses match exactly in each seed |
| 951,462, 10,082,598 and 30,556,518 parameters, 600 updates | 100% each | These sizes all solve the focused task |
| 951,462 parameters, 16 training layouts | 90.79% | 76.30% complete groups, 89.58% repaint |
| Same, 160 or 1,600 layouts | 100% | 10 and 100 times the unique training episodes at fixed updates |
| Regional comparison network, 4,934 parameters | 100% | Uses supplied spatial regions and colour similarity |
| Concatenated frame embeddings or Transformer | 100% each | The focused objective has several solutions |

The 30.6M model receives three specially selected images. It does not model all image pixels. In the full-movie comparison a wider 11.5M predictor still gives 50% with ordinary image loss at 600 steps. Compute and optimizer convergence are not equated across sizes. No lower bound on capacity follows.

### Training targets, timing and normalization

- Event inputs select the fault, recorder and final view. Movie inputs contain all camera frames through the reveal with darkness encoded by black frames and padding excluded at the recurrent readout. Shared normalization pools training statistics over time through the reveal. Separate normalization estimates the mean and standard deviation independently at each of the three input positions. The standard deviation has a 0.04 floor.
- Ordinary full-image loss on the three events reaches 50%. Adding a second latch output brings the image-based decision to 100%. That output is unused at evaluation. Switching to the shared movie statistics drops it back to 50% with exactly the same event inputs. Supplying timestamps alone cannot explain the success.
- The three learned averages reached 90.92%, 50% and 50%. Per-pixel temporal minimum, mean and maximum over visible frames, with the extra latch objective, reached 100% when standardized separately and 67.06% with movie statistics. Temporal summaries discard order. They rely on this task's geometry and do not show that the network learned event timing.
- For the paired objective let w be the mean squared image difference across training outcomes that differ only in fault side, divided by its mean over all output coordinates. The image shape contains both actions. The loss averages squared residuals times w. The joint version uses 1+w. This supplies causal pairs without hand-picked latch cells in the loss. It still requires the two simulated action outcomes, a reliable ordering of pairs and an aligned scene.
- On the three summaries ordinary image loss gave 50% accuracy and 0.000503 image MSE. The paired objective scored 100% with 0.064576 MSE. Combining the two gave 100% with 0.000280 MSE. These are unweighted evaluation errors, averaged over both actions. None measures unrestricted video generation.

### Array names

The first stage uses architecture_layoutcount_seed.npz. Long runs append _steps3600. All other latch runs use design-seed.npz. The designs event, movie, shared, slots and pool select inputs. The suffixes pixel, full, scaled, aux, paired and joint denote the centre-only prediction, plain image loss, standardized targets, additional latch objective, changed-pixel weights and combined weights. wide_full is the wider movie model. Each full-image archive also carries the first 16 simulator and predicted image pairs, the two red-cell measurements for all rows and per-row mean squared image error. The arrays preserve both successful and unsuccessful runs.

## Active inspection on larger arrays

Each episode uses 4, 8, 16 or 32 distinct signs. Signs are sampled from 84 training or 42 held-out patterns. The nine RGB samples use the latch material with a fixed paint colour and independent exposure variation of at most six. There is always a duplicated distractor. In an ambiguous episode the target is duplicated too. The two paired worlds exchange physical doors at the target and its copy. The entire initial observation is held fixed. The scorer verifies that a checked sign is unique and that each ambiguous pair needs opposite decisions.

A repair network trains on 153,600 fresh histories, then a separate inspection network on another 153,600. At each stage we alternate four and eight bays. A training episode stops with probability 0.33 or inspects one random bay. The first stage learns the repair location. In the second the frozen repair network supplies a binary realized success for just that action. There is no optimal inspection label. A price of 0.10 applies at decision time. A reliable check of one of the two plausible targets makes perfect performance possible. Summing the two largest activations in each channel supplies a bias suited to this task.

At evaluation we use 2,048 clean histories and 2,048 pairs at each size. Give half the total weight to clean histories and one quarter to each branch of the pairs. Raw arrays are ordered first ambiguous branch, clean, second ambiguous branch. The unweighted mean over all 6,144 rows overrepresents ambiguous cases. A perfect selective policy buys half the time and nets 0.95.

| Raw RGB inspection at 32 bays | Accuracy |
|---|---:|
| No new information or replay of the initial reading | 75.00% |
| Random field on the same purchases as the new policy | 76.42% |
| Original sum throughout | 75.00% |
| New repair network, original inspection policy | 75.00% |
| New inspection policy, original repair network | 99.96% |
| Two-largest aggregation throughout | 99.98% |

After seeing the first 16-bay failures we retrained both networks with two-largest pooling. We supplied no absolute differences in the raw RGB version. Its policy selected one of the relevant bays on every ambiguous test and declined all clean purchases. The remaining mistakes were repair decisions. With explicit channel differences all new policies were perfect in this simulator. The number of distractors grows while the number of rival targets stays at two. These are arrays of aligned sign samples, not navigable environments.

### Inspection archive

- bays-*.npz and bays-*.pt contain old decisions for sizes 4, 8, 16 and the corresponding pairs of weights. top-*.pt holds both new networks.
- transfer-*.npz holds decisions for the new systems, two cross-network controls and the old systems at 32 bays. The stored value matrix has price already deducted, with stop last. Queries use −1 for stop. Slot numbers are zero based.
- codes-*.npz preserves the underlying glyph patterns and paired physical arrangements. The network receives jittered RGB strips. Generate the exposures again with the same CUDA device type and seeds 6190 plus the bay count. Training seeds are 1–3, with separate sampling generators seeded 6150 plus the training seed. CPU sampling may differ.
- The actual plots are generated by [paper/make_visual_scale.py](../../../paper/make_visual_scale.py) from the stored runs.

The main open question is transfer when there are three or more plausible targets, several inspections or an unreliable reference. Another is whether an image model can learn which interventions matter when paired counterfactual movies are unavailable.
