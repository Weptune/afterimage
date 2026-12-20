# Afterimage · Three contacts with unseen spacing

**Imagined rollouts gave no measurable shot-selection advantage.** Both trajectory models came within 0.05 percentage points of the best possible menu score on fresh layouts. The parallel model was 2.7× faster in the measured one-menu workload.

[Benchmark and decision rule](../afterimage-wm-cascade/README.md) · [Training lock](locked.json) · [Test draw](holdout.json) · [Manifest](manifest.json) · [All results](summary.json) · [Ordered contacts check](ordered.json) · [15 checkpoints](models.zip) · [Inputs and labels](decisions.npz) · [Forecasts](forecasts.npz)

## Results on 512 fresh layout families

Each seed faced 4,096 decisions with three perturbed executions each. The primary score averages hits across all decisions, including impossible ones. This is the average of five individual policies. No model votes or ensemble averaging were used.

| Method | Success | Gap to ceiling in percentage points | Nominal hit rate | Success on solvable decisions | Full-menu utility MSE |
|---|---:|---:|---:|---:|---:|
| Direct utility | 78.314% | 0.161 | 79.702% | 95.383% | 0.001731 |
| Parallel trajectory | **78.431%** | **0.044** | 79.878% | 95.526% | 0.001119 |
| Recurrent rollout | 78.428% | 0.047 | 79.863% | 95.522% | **0.000969** |
| Rollout with feedback removed at inference | 75.459% | 3.016 | 75.859% | 91.906% | 0.026571 |

The ceiling was 9,643 / 12,288 executions (78.475%). Random aiming averaged 15.45% and the analytic inverse calculation scored 73.62%. There were 733 impossible decisions and 3,051 with a robust 3/3 option. Among solvable decisions the median number of equally optimal aims was six, with the middle half between three and eight. An accurate forecast often had no effect on the best achievable decision.

| Hits out of 12,288 | 3101 | 3102 | 3103 | 3104 | 3105 |
|---|---:|---:|---:|---:|---:|
| Direct utility | 9,623 | 9,616 | 9,638 | 9,614 | 9,625 |
| Parallel trajectory | 9,635 | 9,638 | 9,641 | 9,640 | 9,634 |
| Recurrent rollout | 9,634 | 9,637 | 9,638 | 9,642 | 9,635 |
| Rollout minus parallel | −1 | −1 | −3 | +2 | +1 |

The preselected comparator was the parallel model. Rollout minus parallel averaged **−0.0033 percentage points**, with a paired 95% interval of **−0.0130 to +0.0065**. The rollout won two of five seeds. Across the 20,480 seed–decision combinations it improved four, tied 20,470 and lost six. The registered criterion required at least +3 points, an interval above zero and wins on at least four seeds. It failed all three conditions. Against the utility-only method the rollout gained 0.114 points (+0.072 to +0.160), winning four seeds and tying one. The parallel model achieved that small improvement as well.

The intervals average paired differences across seeds within each family and resample 512 families 10,000 times. They describe layout uncertainty conditional on these five fitted pairs. Seed results are reported separately. Neither the three executions nor the eight decisions sharing a family are treated as independent.

## What feedback contributed

Removing predicted states from the trained rollout lowered its score by 2.97 points. This shows sensitivity to an inference-time intervention that changes its input distribution. A model trained without feedback reached the same decision quality as the intact rollout.

Across all 33 candidate aims the rollout reduced mean squared utility error by 13.4% relative to parallel prediction. The difference was −0.000150 (family interval −0.000169 to −0.000132), with lower error in three seeds. Final target position error also improved from 5.54 to 5.15 mm, while mean error over all four bodies and 15 future samples worsened from 3.22 to 3.56 mm. Cumulative contact F1 was 0.9953 for parallel and 0.9940 for rollout. These diagnostics are secondary. They do not establish a general physical prediction advantage.

The scene still matters. Across 1,315 matched geometry pairs with both sides solvable, none shared a successful aim. Of 42,165 successful execution–goal labels, 42,155 followed the ordered chain. Rescoring the original choices with all bypasses counted as failures removed ten hits per seed from each method and preserved every paired hit difference.

## Design and cost

The experiment used only train3 (192 families, 51,456 distinct executions, two goals each) and dev3 (128 families) before freezing. Each training layout had at least one gap below 95 mm. Both gaps on the new test were at least 95 mm. The fresh draw used seed 242182043 after locking the models. No first-object X coordinate repeated from any previous locked split. Development means were 72.624% for utility, 72.637% for parallel and 72.643% for rollout. The stronger direct model was selected on development success before drawing the test.

All models used exact initial relative coordinates, the setup kick, launch height and target-relative goal. Translation in Y cancels in this simulator. No pictures, hidden post-kick positions, simulator queries or contact labels were supplied at inference. Both goals shared dynamics and were read independently. All 67 candidate executions were predicted, then grouped into 33 overlapping triplets. The same tie rule favors smaller absolute aim then lower Y.

- The utility model predicts binary hit logits directly. It uses only hit supervision.
- The parallel model treats the four ordered bodies as fixed slots and predicts five blocks of three future positions per body plus six cumulative contact indicators per block. All queries share a cell and run in one batch.
- The rollout uses the identical weights at initialization and the same time queries, labels, losses and cell. It adds each preceding block's predicted displacements and contact probabilities to the next query. It never receives true previous states. Both models retain the original geometry encoding at every query. A shared readout uses the last query's hidden features and goal. The rollout can lean on the original inputs and predicts blocks of three samples rather than integrating at every physics step.

All methods used the same paired batch sequence, 2,400 AdamW updates, batch size 1,024 and cosine learning rate from 0.003 toward 0.00015. Both trajectory models add smooth L1 displacement loss and 0.2 times binary contact loss to the outcome loss. No seed or checkpoint was discarded. The code uses CUDA graphs for training only.

| Model | Parameters | Linear multiply-accumulates per menu | Median ms | p90 ms | Extra GPU allocation |
|---|---:|---:|---:|---:|---:|
| Direct utility | 42,817 | 2,833,296 | 0.598 | 0.625 | 1.11 MiB |
| Parallel trajectory | 46,207 | 8,737,872 | 0.692 | 0.723 | 1.39 MiB |
| Recurrent rollout | 46,207 | 8,737,872 | 1.881 | 2.000 | 1.22 MiB |

RTX 3050 Laptop GPU, PyTorch 2.6.0+cu124, float32. Latency covers one goal, all 67 executions and aggregation to 33 utilities, with inputs already on GPU. It excludes feature preparation, data transfer and camera processing. There were 30 warmups and 100 synchronized eager timings per seed. The table reports medians across seeds. The parallel model computes all five blocks even though its final readout could skip earlier blocks. Memory is incremental peak PyTorch allocation beyond resident tensors and weights.

This test isolates feedback in a fixed-size exact-coordinate model. It does not establish camera performance, transfer to another object count, or efficient reuse of candidate prefixes. For this setting the direct methods already solve nearly every decision. A future test of predictive fidelity could ask for accurate outcomes across the whole menu and an accurate target trajectory, with thresholds set before further runs.

## Verification and reproduction

All 12 Cascade tests passed. Reloading all 15 checkpoints reproduced the forecast arrays exactly. Independent integer scoring reproduced all hit counts, and a second physics solver agreed on 2,144 sampled test executions. The saved forecasts have axes [seed, family, start, kick, goal, nominal aim]. The compact decisions archive includes initial XY, kicks, goals, the menu and binary labels for each distinct execution. The training and full trajectory archives remain under the local runs directory.

Run from the repository root with the locked Cascade data available and a fresh output directory. The specified seed reproduces the disclosed test and cannot serve as a blind follow-up.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'runs/cascade-geometry-reproduction'
& $py -B -m afterimage_wm.train_cascade --out $out
& $py -B -m afterimage_wm.holdout_cascade --out $out --seed 242182043
& $py -B -m afterimage_wm.eval_cascade --out $out
& $py -B -m unittest discover -s tests -p 'test_gate_cascade*.py'
```
