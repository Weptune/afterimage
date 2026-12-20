# Afterimage B1.6 · Counterfactual exit ranking on eight layouts

**The added ranking loss did not improve the matched decisions in this run.** Neither checkpoint series solved both sides of any of the 13 training pairs requiring different shots, in either mode. The two extra observed-mode successes on the exact commands brought the model level with simply choosing the shot nearest center. There was no observed-mode gain on validation.

![Comparison of both eight-layout runs](comparison.png)

## What changed

The [original eight-layout experiment](../afterimage-wm-gate-b16-eight/README.md) is the control. The new training objective is the original loss plus one term with fixed coefficient **1.0**. For each shot with identical commands and different starting geometry where exactly one outcome is an exit, let s⁺ be the exit logit for the successful world and s⁻ the logit for the failed world. The term is the mean of `softplus(s⁻ − s⁺)` over those comparisons in the current minibatch. An empty minibatch of comparisons contributes zero. The loss never compares different pushes or shot commands. It uses the existing visual outcome head in the same forward pass. The simulator supplies training labels only.

The loss rewards assigning the same action a higher score in the world where it works. Choosing the best action within a world is a separate decision. We measure both. A score of 50% on the ordering test means chance-level ordering, with ties worth half.

## Results after 1,160 updates

| Exact training shots | Imagined control | Imagined ranked | Observed control | Observed ranked |
|---|---:|---:|---:|---:|
| Successes among 28 solvable contexts | 10 | 10 | 9 | 11 |
| Both sides solved among 13 matched pairs | 0 | 0 | 0 | 0 |
| Correct ordering of 79 same-shot comparisons | 61.4% | 57.0% | 50.0% | 44.9% |
| Average signed exit probability gap, percentage points | 0.54 | 0.31 | ≈0 | ≈0 |
| Ranking loss on the exact menu, lower is better | 0.6788 | 0.6858 | 0.6932 | 0.6932 |
| Within-menu exit AUC | 55.7% | 54.7% | 53.3% | 54.3% |
| Balanced contact accuracy | 53.8% | 53.7% | 52.8% | 53.9% |
| Balanced exit accuracy | 50.0% | 50.0% | 50.0% | 50.0% |

The ranking loss shown above is reconstructed from stored probabilities on the 79 comparisons with the normal home reference. Equal logits give 0.6931. The training log separately reports the online per-comparison average during optimization, which mixes mean-action and home references. Within-menu AUC asks how often a successful shot outranks a failed shot in the same situation, averaged over menus with both outcomes.

At 580 updates, the control solved 8 imagined and 8 observed situations. The ranking run solved 10 and 9. Both were at zero matched pairs. Final comparisons use the fixed last checkpoint. The benchmark breaks exact ties nearest center and then toward the lower aim. The online training log uses first stored maximum and can differ by a shot.

| New aims at 1,160 updates | Control | Ranked | Change in percentage points | 95% paired interval |
|---|---:|---:|---:|---:|
| Familiar layouts, imagined | 30.21% | 29.17% | −1.04 | −3.13 to 0.00 |
| Familiar layouts, observed | 30.21% | 31.25% | +1.04 | −3.13 to +6.25 |
| Validation, imagined | 36.98% | 33.33% | −3.65 | −11.98 to +3.13 |
| Validation, observed | 35.94% | 35.94% | 0.00 | −5.21 to +5.73 |

On validation the imagined policy improved in 1 context, declined in 4 and tied in 59. The observed policy improved in 3, declined in 4 and tied in 57, with net zero change. Neither run solved both sides of any of 14 familiar or 27 validation geometry pairs requiring different optimal grid aims. New aims use the original robust planner, averaging realized success over three execution offsets for each recommendation. Intervals resample whole layouts 10,000 times. The eight familiar layouts and 16 development layouts are small samples and the intervals omit variation across seeds.

### Checks on the interpretation

- The actual hidden shift on the familiar grid was 119.6 mm. The imagined contact center shifted 1.11 mm in the control and 0.80 mm with ranking. This proxy estimates location from the predicted probability of contact across aims. It does not measure all state information the network might retain.
- Passing real terminal features to the final ranked head, an oracle-only check, yielded 24 successes and 12 solved pairs, equal to the control. Forecast quality remains a major limitation.
- Repeating the exact training menu with FP32 rollouts removed all score ties. The ranked run solved 11 situations in each mode, versus 8 imagined and 9 observed for the control. All four results were still zero matched pairs.
- A single seed and fixed loss weight cannot settle whether other forms of supervision work. This comparison gives no evidence for adopting this particular ranking term. Before a larger run, measure whether the new loss can change the signed margin on a fixed pair in isolation and whether the original losses counteract its gradient.

## Controls and artifacts

Both runs use the original 5,515,386-parameter persistent-memory model, frozen DINO features, probe initialization, seed 1729, 23,088 warmup transitions, eight layout IDs, sampler, reference selection, AdamW, clipping, learning-rate schedules and 12,160 presentations. The auxiliary term was active on 1,077 updates, with 2,728 presentations of 79 unique comparisons. Training took 1,979 seconds on the local RTX 3050. No tuning or extra training followed. The existing weights and original training modules are unchanged.

Source hashes, optimizer schedules and exposure counts were checked against the saved control. The same sampler and seeded random draws reconstruct the batch order. The control saved cumulative counts at each checkpoint, not a per-step batch trace. The log's `loss` field retains the original objective for comparison. `rank_loss_per_pair` is logged separately. The `code` hash identifies the shared eight-layout module, and `rank_code` identifies the new trainer.

[Paired differences](paired.json) · [Ranked metrics](metrics.json) · [Training log](train.json) · [Forecast hashes](forecasts.json) · [FP32 control](float32.json) · [Predictions](forecasts.zip) · [Final local weights](../../../runs/gate-b16-eight-ranked/epoch_40.pt)

Use `paired.json` for direct eight-layout comparisons. The unchanged benchmark's `metrics.json` includes the earlier 64-layout pilot as an additional reference. The [original archive](../afterimage-wm-gate-b16-eight/forecasts.zip) supplies the matching labels and control predictions.

## Reproduce

Run from the repository root with the original local eight-layout and pilot artifacts. Use a fresh output directory for training. To rescore this run, use `runs/gate-b16-eight-ranked` and skip the training command.

```powershell
$root = 'runs/gate-b16-eight-ranked-replay'
.\.venv\Scripts\python.exe -B -u -m afterimage_wm.rank_eight --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.eval_eight --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_eight --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.compare_rank_eight --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_eight_precision --out $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_rank_eight --folder "$root/eval"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py' -v
```
