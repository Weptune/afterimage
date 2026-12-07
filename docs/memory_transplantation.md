# afterimage · Memory transplantation

## The question

Imagine two corridors with the same camera image. One has a side wall hidden just outside the frame. The other opens into a passage. A brief look to the right exposes the difference. After the camera turns back, the live RGB frame is pixel-identical in the two worlds again. The next command is the same in both worlds.

What happens when the sensor disconnects and the world model has to predict the next right turn? If the prediction changes with the model's brief earlier glance, the result gives us a way to measure visual memory. If swapping the recurrent state between the worlds also swaps which future the model favors, we can test the role of that state more directly.

This extends the original afterimage counterfactual. The existing experiment holds history fixed and changes the future action. Memory transplantation holds the current image and future actions fixed and changes the history. The two experiments answer different questions about the same frozen Dream runtime.

Memory tests under partial observability already exist, including memory-intensive benchmarks for world-model agents. Swapping activations between runs also has a prior literature. The specific contribution proposed here is a paired raycast visual-forecast assay with verified identical observations at disconnection, balanced state transplants and a public replay of the intervention. A systematic prior-art review would be needed for any priority claim. [Mastering Memory Tasks with World Models](https://arxiv.org/abs/2403.04253) · [Inducing Causal Structure for Interpretable Neural Networks](https://proceedings.mlr.press/v162/geiger22a.html).

## The experiment on screen

The viewer follows two synchronized lanes, world A and world B.

1. Both cameras start from the same pose. The shared frame is shown once or duplicated with an explicit pixel-match indicator.
2. Both cameras turn right by 90°. A hidden wall in one lane now changes the view.
3. They turn back by 90°. The meter returns to zero pixel difference. A delay control holds this shared view before disconnection.
4. Dream begins. The real simulator follows the same right-turn script independently in both lanes.
5. The viewer selects **Keep memory**, **Swap memories**, or **Erase memory**. The real views and action script stay the same. Only the displayed model forecasts change.
6. At the reveal, the viewer can read the held-out pixel errors and see how much of the actual between-world difference the model retained.

The first build supplies a terminal comparison from the first registered qualifying pair, with selectable interventions. Synchronized replay of the complete look-and-return sequence is a separate next milestone. Results from all selected pairs remain downloadable in the raw report.

## What the first run found

The existing afterimage checkpoint was evaluated on eight held-out pairs using delays of 0, 5, 20 and 50 wait actions. The mean actual reveal MSE between paired worlds was **0.00571**. Every pair's two imagined reveal images were exactly equal as float RGB, before display quantization, at every delay. The measured transplant preference and forecast separation were exactly zero. At zero delay, preserving the recurrent history improved MSE over the zero-state control by approximately **0.0000158** on average. That small benefit from having executed a shared past does not distinguish the two different worlds.

The separately trained CUDA smoke checkpoint reproduced the same posterior saturation on the same pairs. Its mean forecast-separation ratio remained below $6	imes10^{-15}$ at all four delays, and its transplant preference stayed within $4	imes10^{-12}$ MSE of zero. [CUDA replication data](evidence/cuda-memory.json).

The additional probe helps localize this failure. It runs both actual reveal views through the same visual encoder and posterior head with zero memory in both lanes. The encoder features differed in all eight pairs. Their between-world RMS difference ranged from **0.96 to 4.13**. After the posterior's `tanh`, every inspected component in both images of every pair was exactly −1 or +1, with matching signs within each pair. The posterior latent RMS difference was exactly zero. The end-to-end observed history traced zero between-world difference in both $h$ and $z$ at every step. This evidence points to **posterior saturation** in this checkpoint. The visible cue disappeared at the point where the visual features entered the world model.

![First matching pair. Columns show anchor, actual reveal, intact forecast, transplanted forecast and erased forecast](evidence/memory-pair.png)

The two true reveal views occupy the second column. The comparison starts in the third column, where both models supply an imagined reveal. The fourth column replaces each lane's memory with the other lane's memory. Rows correspond to the original and edited layouts. [Complete first-run data and posterior diagnostics](evidence/memory.json).

## How paired worlds are constructed

The first implementation reuses the standard raycast world and its existing connected one-wall layout variant. Both share dimensions, palette, position, orientation and movement mechanics. Only one obstacle differs. The wall edit is outside the spawn area. Its position follows the existing deterministic layout-selection routine.

The matcher starts at seed 901 and considers seeds through 1156 in order. Each seed has eight candidate anchor headings, separated by 45°. A candidate qualifies when the native 48 × 64 RGB buffers match byte for byte at the anchor and become sufficiently different after the six registered right turns. The threshold is normalized RGB MSE of at least 0.004 at the checkpoint's scoring resolution. The first qualifying heading per seed is used. A candidate layout must have a different grid fingerprint from the checkpoint's training and validation grids and from every previously selected layout in the study.

These rules inspect the simulator only. The model's output has no place in pair selection. The reference uses the first eight qualifying pairs. The record stores the two layout hashes, seed, angle, shape, threshold and anchor hash. Both worlds reveal the edit by turning at their shared position, which keeps collision and position changes out of this initial protocol.

The reference comparisons establish the effect on pairs with a visibly different reveal. They do not estimate how common such pairs are in a random maze or how well the results transfer to moving agents. Later work can register pairs where the hiding geometry changes because the camera walks behind an occluder, with pose agreement and collision checks at the anchor.

## What is transplanted

In afterimage, the recurrent memory is a vector $h$. The observation head combines that memory with an encoded RGB image to form a latent $z$. Together, $h$ and $z$ seed future Dream transitions. The model is deterministic and frozen for the evaluation.

Each world supplies a separate observed history before the anchor. Starting at the shared image, the model is allowed to observe the six-step reveal and the six-step return while carrying memory. After the return, it sees the identical anchor view for 0, 5, 20 or 50 wait actions. Waiting uses the existing stationary action and conditions on the real frame after each wait. This measures how a subsequent run of identical sensory input affects a memory already formed.

At disconnection, the three interventions are:

| Intervention | Recurrent memory $h$ | Observation latent $z$ |
| --- | --- | --- |
| Keep | Use the history's own $h$ | Recompute from the shared anchor using that $h$ |
| Swap | Use the other history's $h$ | Recompute from the same anchor using the transplanted $h$ |
| Erase | Use the initial zero $h$ | Encode the shared anchor using the zero state |

Recomputing $z$ from the exact same pixels isolates the difference to $h$ and the downstream effect of $h$ on the observation update. Copying both $h$ and an earlier $z$ would conflate the effect with a different last image. The model then receives only the six future actions. It gets no map, wall coordinate, seed, ground-truth frame, reward or online update in Dream. Independent simulator frames are read for scoring.

The two directions are evaluated symmetrically. The A recipient receives B's memory, and the B recipient receives A's memory. For a deterministic predictor, two forecasts initiated from the same $h$, anchor pixels and actions should match exactly. This is a wiring invariant. The evidence comes from whether the resulting forecast matches the correct visible wall and whether erased memory performs worse.

## Matched training with a normalized observation head

**The model retained a trace of the wall it saw. That trace was too weak to identify the wall in its imagined return view.** Both checkpoints chose the correct reveal in 8 of 16 forecasts at each delay. For every pair, both forecasts were closer in pixel MSE to the same actual reveal. A model that uses the earlier glance successfully could get both members of a pair right.

The treatment inserts per-example LayerNorm across the 24 posterior preactivations immediately before the existing `tanh`. It has no learnable scale or bias. Both arms started from bit-identical weights with 159,563 trainable parameters. Each used seed 1729, the same dataset and sampled clips in the same order, 120 Adam updates, eight five-action clips per update, and float32 on the same RTX 3050 Laptop GPU. The retrained control's final weights matched the original CUDA checkpoint exactly. Both were evaluated on the same eight pairs, anchor hashes, reveal targets and wait lengths. These pairs were held out from training and had already been used to diagnose the earlier checkpoint.

| Measurement | Original | LayerNorm |
| --- | ---: | ---: |
| Saturated posterior components across 16 actual reveal views, zero memory | 384/384 | 0/384 |
| Mean posterior RMS difference between the two visible walls, zero memory | 0 | 0.0788 |
| Mean recurrent-state RMS difference after turning back, before any waits | 0 | 0.00223 |
| Validation current-frame reconstruction MAE | 0.06766 | 0.06508 |
| Validation next-frame prediction MAE | 0.06733 | 0.06549 |

At the end of each six-turn Dream, the transplant preference measures the extra MSE from using the other world's memory in place of the correct one, averaged over both recipients. A perfect prediction of both reveals would give a mean preference of 0.00571 on this cohort. At zero delay the normalized model gained only 0.0000000197. Its two forecasts differed in 31 of 36,864 displayed RGB channel values across all eight pairs, each by one level out of 255. After five waits the mean preference changed sign.

| Observed waits | Mean hidden-state RMS difference | Mean transplant preference (MSE) | Pairs favoring own memory (of 8) | Correct nearest reveal (of 16) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00223 | +1.97 × 10⁻⁸ | 7 | 8 |
| 5 | 0.000387 | −1.08 × 10⁻⁸ | 1 | 8 |
| 20 | 0.00000851 | −3.79 × 10⁻¹⁰ | 2 | 8 |
| 50 | 0.0000000244 | −3.25 × 10⁻¹² | 3 | 8 |

These are CUDA inference results. Repeating inference on CPU with the same weights reproduced the 7/8 positive margins at zero wait, 1/8 at five waits and 8/16 nearest reveals at every delay. Near-zero signs at the longest delay varied by device. The original head gave exactly zero preference on CPU. Erasing all memory also removes generic information about the preceding actions, so the modest advantage over erasure alone does not demonstrate wall recall.

This single training seed establishes that the normalization fixed saturation on these views and that a history-dependent signal survived the return to the anchor. Forecasting the correct wall remains an open problem. The current five-action training clips never span the twelve-action look and return. Longer-context training is a direct next test of that mismatch.

[Matched configs, sampling digest, validation and CPU/CUDA cross-check](evidence/head-comparison/matched-comparison.json) · [Original per-pair data](evidence/head-comparison/plain.json) · [LayerNorm per-pair data](evidence/head-comparison/layernorm.json).

To reproduce from the CUDA smoke dataset, choose a fresh output directory for each run.

```powershell
$py = ".\.venv\Scripts\python.exe"
foreach ($head in "plain","layernorm") {
    $run = "runs/reproduce-heads/$head"
    & $py -m afterimage train --config configs/smoke.json --device cuda --data runs/cuda/smoke/data --observation-head $head --out $run
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $head" }
    & $py -m afterimage memory --device cuda --checkpoint "$run/step-000120.pt" --out "$run/memory" --pairs 8 --delays 0 5 20 50
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $head" }
}
```

## Training through the blind return view

The full-clip normalized model chose the correct wall in **8 of 16 forecasts at all four delays**. Both forecasts in every pair still favored the same wall. As a positive control on the task, saving the earlier real reveal and reusing it at the end of the six blind turns identified **16 of 16** at zero delay with zero pixel error.

Both normalized models started from verified identical weights at seed 1729, used the same source dataset, four training maps, Adam settings and GPU precision, and took 120 updates of 40 transitions each. The five-action model sampled eight clips per update. The full-clip model sampled two 20-action clips per update. This gave both models 4,800 training transitions. The longer arm saw 240 sampled clips, including 1,440 blind transitions.

For the longer arm, each clip branches from a pose on an original training trajectory. The camera waits twice, turns right six times, turns left six times back to the anchor, then turns right six more times with the sensor disconnected. The two initial waits make the budgets match while keeping the return-to-disconnection delay at zero. All 204 distinct sampled source indices matched their saved starting image, returned exactly to the anchor, and reproduced the earlier six reveal views. The model receives RGB up to and including the anchor. All six subsequent images are used only as loss targets. Gradients from every blind prediction flow back through the observed history.

| Observed waits before disconnection | Pairs favoring own memory, five-action | Pairs favoring own memory, full clip | Full-clip mean transplant preference (MSE) |
| ---: | ---: | ---: | ---: |
| 0 | 7/8 | 4/8 | −1.42 × 10⁻⁹ |
| 5 | 1/8 | 2/8 | −1.42 × 10⁻⁹ |
| 20 | 2/8 | 2/8 | −3.63 × 10⁻¹⁰ |
| 50 | 3/8 | 5/8 | +7.42 × 10⁻¹² |

At zero delay, the mean difference between recurrent states after looking back fell from 0.00223 RMS to 0.0000835 RMS. The full-clip model's two intact forecasts differed in just 7 of 36,864 displayed RGB channel values across the cohort, by one level each. The five-action model differed in 31. Mean intact reveal MSE rose from 0.00871 to 0.00897. CPU inference on the same full-clip weights reproduced the wall choices, the 4/8 zero-delay directional count and the seven one-level changes. The sign of the nearly zero margin at 50 waits varied by device.

This comparison changes the action distribution, clip length, examples per update and multi-step supervision together. It evaluates the requested training recipe at one seed on eight previously examined pairs. The data support a specific conclusion: this recipe supplied a learnable earlier view, yet the trained checkpoint still produced virtually the same forecast for both wall histories. The evidence does not isolate which training change accounts for the weaker immediate signal.

[Matched budgets, positive control and CPU/GPU scores](evidence/look-return/comparison.json) · [Full-clip per-pair results](evidence/look-return/memory.json) · [Training configuration](../configs/look-return.json).

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m afterimage train --device cuda --config configs/look-return.json --data runs/cuda/smoke/data --out runs/reproduce-look-return
& $py -m afterimage memory --device cuda --checkpoint runs/reproduce-look-return/step-000120.pt --out runs/reproduce-look-return/memory --pairs 8 --delays 0 5 20 50
```

## What counts as success

For a pair, let the two actual reveal images be $R_A$ and $R_B$. Let $P_A$ and $P_B$ be the two forecasts using their own histories. Let $P_0$ be the shared-anchor forecast with zero memory. All errors use float RGB in [0, 1].

- **Memory advantage** is the average over A and B of $mathrm{MSE}(R_i,P_0)-mathrm{MSE}(R_i,P_i)$. Positive values mean carrying history improves prediction over the same frozen model with its memory erased.
- **Transplant preference** is the average over A and B of $mathrm{MSE}(R_i,P_{mathrm{other}})-mathrm{MSE}(R_i,P_i)$. Positive values mean intact memory fits its own world's reveal better than the donated memory does.
- **Forecast separation** divides $mathrm{MSE}(P_A,P_B)$ by $mathrm{MSE}(R_A,R_B)$. This describes the strength of the visual difference. A strong value without positive transplant preference can come from moving the predictions in the wrong direction.
- **Memory separation** is the RMS difference between the two $h$ vectors at the anchor. It can detect information retained internally even when the decoder makes the images look alike. A large latent distance by itself says nothing about the meaning or accuracy of the information.

The main analysis needs both directional accuracy and comparison with erased memory. A model might preserve a signal that never affects its pixels, or it might create two different pictures while assigning them to the wrong worlds. Either is a useful failure with a different diagnosis. Per-pair results, per-recipient MAE, SSIM and PSNR, and initial-to-terminal images will remain available.

For subsequent runs, freeze the primary delay and seed split before examining trained models. Treat each paired world as an analysis unit because its two recipients and repeated delays are related. With multiple trained initializations, report both between-pair and between-initialization variation. Use paired bootstrap intervals over world pairs and report whether direction and magnitude agree across initializations. Early smoke runs are descriptive because there is only one trained initialization.

## Controls and tests

The initial experiment checks pixel equality at the native resolution and again after the observed return. This avoids declaring a pair matched simply because differences disappeared when downsampling. The future target is the observation after the same six actions in both worlds. The reveal difference must clear a fixed threshold and pose must be aligned. Selection uses the same rules on every seed.

The automated checks cover the following invariants.

- The anchor and erased forecast agree byte for byte across lanes.
- The true reveal passes the preregistered minimum difference.
- A transplanted state matches the donor's forecast for the same observed anchor and action list.
- Delaying the experiment leaves the two actual reveal images and the shared anchor fixed.
- Earlier strict-Dream tests continue to reject access to the encoder after initialization and confirm frozen weights.

Add two negative controls before a claim about learned spatial memory. First, use identical geometry with different preceding control histories that return to the same pose. A directional transplant preference is unwarranted because the target pictures are identical. Second, compare a small last-reveal cache that reuses the earlier observed side view after seeing the matching turn script. It will be strong on this deliberate visual-recall task. Add a harder case where exposure and reveal angles differ, so caching one exact image is insufficient.

## Implementation milestones

### 1. Reproduce and publish the frozen-checkpoint assay

The `memory` command selects a matched cohort, generates observed prefixes, freezes the checkpoint, performs the interventions and writes the raw results. The present result is the baseline for subsequent training choices. Put the memory experiment near the start of the research page because it exposes a failure hidden by aggregate horizon MSE.

```powershell
& .\.venv-cpu\Scripts\python.exe -m afterimage memory --device cpu --checkpoint runs/reference/smoke/sequence/step-000120.pt --out runs/memory --pairs 8 --delays 0 5 20 50
```

| Output | Contents |
| --- | --- |
| `memory.json` | Checkpoint digest, device, search rules, registered seeds, anchor hashes and per-condition scores |
| `memory-frames.npz` | Pair × delay × recipient × image condition × H × W × RGB, with uint8 visual frames |
| `memory-pair.png` | Compact first-pair sprite for the static intervention viewer |

### 2. Turn the assay into a reproducible benchmark

Collect a larger cohort with hardware and script timing measured first. Keep the selection algorithm fixed. Separate training, validation and final test pairs by both grid hashes, and reserve a separate geometric construction for a distribution-shift test. Introduce two additional reveal settings with different rays looking toward the hidden wall, then a short walk with collisions recorded. Store full observed histories, actual rollouts, selected memory vectors and intervention metadata. Add a validity report that counts how many candidate pairs were checked, how many passed, and how frequently each control fails.

Expand the distance design in two independent directions. Vary the number of real identical frames before disconnection to test interference from observations. Separately, vary the number of blind wait actions after disconnection to test stability under imagined transitions. Keep these interventions separate because waiting with the encoder active and waiting in Dream exercise different parts of the model.

Benchmark a target range of at least 32 held-out pairs and several initialization seeds as a planning target. Run smaller pilot settings first to measure the variance and GPU cost. The final stopping rule should include a fixed pair budget, available compute and a minimum detectable change stated before looking at the test set.

### 3. Train models that have a reason to remember

The initial checkpoint sees five-action contiguous windows during training. The reveal and return take twelve actions before any shared waiting. The training objective also emphasizes one-step prediction with observations arriving throughout each window. Both choices make near-static, weakly history-conditioned forecasts plausible.

Train a staged set of controlled improvements.

1. **Fix the saturated posterior.** Train an otherwise identical control with a normalized preactivation before the existing `tanh`, and log activation ranges and the saturated fraction. Use the same batches and seed as an unmodified run. Record the effect on reconstruction, one-step accuracy and visual discrimination before attributing any change to memory. An evaluation-only temperature adjustment can probe sensitivity, but changes the checkpoint's inference distribution and needs a separate label.
2. **Longer observation context.** Train the same architecture with windows long enough to include the entire reveal, return and subsequent replay. Match the number of supervised transitions and disclose the memory cost. Compare a reset-state control with the same layers, optimizer and budget.
3. **Open-loop supervision.** After a real prefix, run the prior for several future actions and score predictions at multiple steps. Use the same target sequence for the one-step and multi-step objectives. Report any trade-off in one-step sharpness and test unseen which-wall locations.
4. **Paired hard cases.** Add matched-anchor training pairs from disjoint map seeds. Fit the normal predicted frames first. If a supervised ranking objective is introduced later, require each intact branch to fit its own target better than its paired target by a margin. Keep every test pair and construction held out from loss tuning.
5. **Memory mechanisms.** Compare a wider GRU only after the preceding controls. A capped cache of old visual features is a lightweight alternative. Report parameter count, CUDA peak allocation, throughput and the competing benefit on generic random trajectories.

The first comparison varies one lever at a time. A model earns a stronger conclusion if held-out transplant preference and memory advantage improve together, the effect survives some delay, and layout drift or overfit controls stay within the registered criteria.

### 4. Make the evidence visible

Extend the static viewer with a scrubber for **Reveal → Return → Disconnect → Predict**. Add an intervention selector for intact, swapped and erased memory and a delay selector. Keep the ground-truth lanes synchronized. Display the exact anchor pixel difference and each branch's actual error beside the images. Include one favorable example, one failure, and the preregistered first pair. Plot confidence intervals from the full held-out sample with all raw data linked. A general property of the model must come from the aggregate measurements.

For video, open on the identical frame. Show the split second when the two hidden layouts diverge. Return both cameras to the match. At the transplant, retain the same real lanes and action labels while updating only the imagined lanes. If swapping changes the future slightly, the film should keep that effect small and report the measured ratio. If later training produces a reliable switch, repeat on a held-out pair and show the sample-wide result.
