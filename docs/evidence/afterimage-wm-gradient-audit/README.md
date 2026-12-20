# Afterimage · Gradient audit and single-pair fit

**One pair is learnable. The learned decision failed to transfer even to the other first push on the same layout.** The strongest measurable bottleneck at the eight-layout checkpoint was cancellation of opposing gradients on shared weights. The private memory writer does receive a ranking gradient. There is a separate, definite break at the hard router's selection indices. The measurements do not establish a single root cause of the eight-layout failure.

## The isolated pair

![Decision margins during isolated training](pair.png)

All four fits started from independent copies of the final [ranked eight-layout checkpoint](../afterimage-wm-gate-b16-eight-ranked/README.md). We fixed the first training layout (08), push index 0, both starting positions and two reciprocal shots. For each position we selected the shot nearest the median of its exclusive exit band, using simulator labels alone. The lateral aims were −82.44 mm and +15.03 mm. Only the first works at A, only the second at B. This is one pair of worlds with two action comparisons and four trajectories.

The loss rewards each shot scoring higher in the world where it succeeds. The plotted decision test asks whether the better shot within each world is the correct one. It is possible to succeed at one test without succeeding at the other. Both modes initially preferred the second shot at both positions.

| Independent fit | First update with both choices correct | Both stayed correct from update | Ranking loss at step 100 | Other matched pairs solved |
|---|---:|---:|---:|---:|
| Imagined, ranking only | 7 | 94 | 0.0000242 | 0/12 |
| Observed, ranking only | 22 | 22 | 0.0000020 | 0/12 |
| Imagined, ranking plus rollout losses | 13 | 17 | 0.0000116 | 0/12 |
| Observed, ranking plus rollout losses | 41 | 83 | 0.0001767 | 0/12 |

“Stayed correct” covers only the remainder of the 100 updates. The graph uses the two-shot optimization forward pass at every step. The separate 11-shot evaluation sampled steps 0, 1 and multiples of ten. Its coarser sampling can miss brief reversals.

At step 100, all four fits succeeded at both positions on the full 11-shot menu and the remaining nine-shot menu. These nine were withheld from the isolated updates but appeared in the parent training set. Ranking-only imagined mode succeeded on both of the nine-shot choices at only 6 of the 10 ten-step checks. Changing the first push caused all four fits to miss both positions on the full menu. On the other seven layouts the number of successful choices among 28 contexts fell from 9 to 5 (imagined) and 8 (observed) with ranking alone. With rollout losses it fell to 6 and 7. No independent generalization claim follows from this deliberately selected training case.

### Memory intervention

Swap only private memory between A and B immediately before the second shot, with identical upcoming commands and shot index. Keep spatial residuals and dense reference states with the recipient. In both observed fits the two trained choices reversed, giving two failures. In both imagined fits the choices stayed correct. Erasing the slots broke the observed ranking-only solution, but left the observed combined-loss solution correct. The swap establishes sensitivity to slot content in observed mode. The imagined policy has other paths through the spatial and reference states, and the swap alone cannot identify which it used.

### What the comparison controls

All fits used FP32 rollouts on the same cached FP16 features, a home reference per history, fresh AdamW state, trunk learning rate 0.0001, head learning rate 0.00003, zero weight decay, global gradient clipping at 1 and 100 updates. Ranking-only fits used only the existing exit-ranking term. Controls added the original weighted visual, contact, exit, coordinate and router losses on exactly those four trajectories. No additional reference trajectories were sampled. Initial logits were checked against each other. All fits used the same unmodified architecture. This deliberately intensive fit changes precision, repetition, batch construction and optimizer history relative to eight-layout training. Its success cannot attribute the earlier failure solely to the number of layouts.

## Frozen checkpoint · Where geometry stops affecting the outcome

On all 79 same-command comparisons that flipped the exit label, compare the two worlds in FP32 using the original home-reference planner. In observed mode the final real input image is identical between the two worlds. The original initial position can affect the forecast through the observation memory, which seeds both private and reference memory. Imagined mode also gets distinct starting grids.

| Median over the 79 comparisons | Imagined | Observed |
|---|---:|---:|
| RMS difference in memory at the cut | 0.01127 | 0.07079 |
| Pairs selecting the same patch sets through all seven shot steps | 0/79 | 79/79 |
| RMS difference of predicted terminal features | 0.14121 | 0.000139 |
| RMS difference of actual terminal features | 0.41584 | 0.41584 |
| Predicted difference divided by actual difference, per comparison | 32.25% | 0.0339% |
| Absolute difference in exit logits | 0.05009 | 0.0000578 |

The observed memory states differ for every comparison and remain distinct at the last step. Their influence on the forecast is extremely small. The ratio is a feature-distance comparison. It is **not** the fraction of physical information preserved. A large change can also point in the wrong direction. The imagined path has a different issue, since visual features differ considerably but the exit ranking remains weak. Distinguishable slots do not prove those slots encode the correct hidden position.

The router selects patches using `scores.topk(...).indices` in [the rollout](../../../afterimage_wm/models_gate_b1.py). No gradient flows through these integer indices. The ranking objective has no direct gradient to the router parameters. The router's own regression objective trains them, and shared upstream features can still change which patches are selected. Identical patch selection alone cannot establish that routing caused the failure. Two scenes can require different updates at the same patches.

## Frozen checkpoint · Where the gradients cancel

Reconstruct all 29 batches of the last ranked epoch from the original RNG, including warmup draws, reference sampling, and both reference policies. Re-evaluate at **one frozen final checkpoint**. This is a local derivative audit, not a recording of the historical Adam updates. The script verifies flip counts for all 40 epochs, then measures the 28 final-epoch batches containing 68 flipped comparisons. One batch has no ranking loss. The 68 include repeated comparisons.

For a successful and failed world the score derivatives have equal magnitude and opposite signs. The useful gradient on shared weights is proportional to the difference between their logit derivatives. If both predictions depend on those weights almost identically, the two contributions nearly cancel. The table reports the median of the ratio of the ranking gradient norm to the sum of its two side norms. Each side is accumulated across valid comparisons in that batch. All derivatives are measured before clipping or optimizer scaling.

| Ranking gradient remaining relative to the two sides | Imagined, 17 batches | Observed, 11 batches |
|---|---:|---:|
| All parameters | 2.65% | 0.269% |
| Memory writer | 7.18% | 0.702% |
| Memory reader | 6.96% | 0.392% |
| Visual outcome head | 1.63% | 0.194% |
| Median ratio of ranking to combined gradient norm | 5.15% | 0.589% |

The ranking gradient at the memory writer was nonzero in 28/28 active batches. Median gradient norms on memory at delay start and cut were 0.00530 and 0.00489 imagined, 0.00183 and 0.00174 observed. Private memory values were exactly unchanged across the silent interval. There is no evidence of a total gradient break there.

**Precision and pooling control.** On each of the 13 pairs with disjoint successful shots, take one exclusive success of position A nearest the center. Differentiate each individual flip separately in FP32 with the home reference. Median remaining gradient across all parameters was 7.28% imagined and 0.00813% observed. At the writer the figures were 13.00% and 0.660%. Strong cancellation survives both removing batch pooling and increasing precision. The sample and references differ from the epoch replay, so differences between these two tables cannot be attributed to precision alone. Small ratios are expected when effects are shared and are not in themselves proof of a training failure.

### Do the original losses fight the ranking loss?

Across all 28 active batches, median gradient norms were 1.35 for ranking, 25.72 for the weighted visual reconstruction terms, 25.02 for the weighted contact/exit/coordinate terms and 34.90 for the actual combined gradient including the auxiliary reference where applied. Median per-batch ranking-to-combined norm ratio was 3.82%. The median cosine between ranking and visual reconstruction gradients was +0.012, with negative values in 13/28 batches. The combined gradient opposed ranking in 11/28 batches across the network and 5/28 at the memory writer. This is intermittent conflict and a large scale difference. Consistent suppression by the visual loss alone is unsupported.

The replay uses the original BF16 autocast, with double-precision norm and cosine reductions. Separate backward passes can round differently from one combined backward pass. The combined gradient is measured directly. The original loss and reconstructed component sum are checked on each forward pass. All active combined norms exceeded the clipping limit of 1. Clipping rescales their sum, and Adam then uses its running state. These norm ratios do not measure percentages of the eventual parameter updates.

## Decision

The next discriminating test is to add only the **opposite first push on layout 08**, keeping both positions. Use matched exposure per pair and track whether fitting the second push destroys the first. In observed mode, measure whether memory differences lead to genuinely different predicted visual updates. This separates a lookup keyed to the starting image from learning how the first push and geometry interact. No second-push fit was run here.

## Reproduction and evidence

Use the project environment and the local B1.6 ranked data and checkpoint. Pair training creates new folders and refuses to overwrite the existing results. Use a separate checkout with the same input artifacts for a fresh reproduction. The two fitting commands update only diagnostic copies. The remaining commands do not optimize parameters.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.fit_one_pair
.\.venv\Scripts\python.exe -B -m afterimage_wm.fit_pair_control
.\.venv\Scripts\python.exe -B -m afterimage_wm.audit_rank_gradients --out runs/gate-b16-gradient/audit64
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_pair_signal
.\.venv\Scripts\python.exe -B -m afterimage_wm.trace_pair_geometry
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_pair_gradient
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py' -v
```

[Gradient summary](summary.json) · [Per-batch gradients](batches.json) · [Forward distances](geometry.json) · [Swaps and FP32 checks](signal.json) · [Ranking-only history](pair.json) · [Combined history](control.json) · [Local diagnostic copies](../../../runs/gate-b16-gradient)

The reported reductions are in `audit64`. The earlier local `audit` folder used FP32 reductions and is superseded. All four fits and the frozen audits are separate from the parent model and training datasets.
