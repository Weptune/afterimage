# Afterimage · Controlled width comparison on imported worlds

[Detailed tables](tables.md) · [Raw results](results.json) · [Training manifest](training-data.json) · [Inference costs](../afterimage-mesh-scaling/README.md)

## Held-out results

**The 5.03M model gave the most useful shortlist. The 1.12M model predicted the target's final position most accurately on each of the four imports.** Increasing to 19.75M degraded both measures under this fixed training budget.

| Model | Pair AP | Pair F1 | Target error at 1.2 s | Error on collisions | Robust top 16 | Robust top 64 |
|---|---:|---:|---:|---:|---:|---:|
| 301K | 67.7% | 63.7% | 36.6 cm | 69.5 cm | 2/19 | 10/19 |
| 1.12M | 66.1% | 63.5% | 25.1 cm | 55.7 cm | 5/19 | 8/19 |
| 5.03M | 68.5% | 64.3% | 33.6 cm | 61.1 cm | 9/19 | 13/19 |
| 19.75M | 51.3% | 51.6% | 43.5 cm | 71.4 cm | 6/19 | 12/19 |
| Analytic motion | — | — | — | — | 5/19 | 10/19 |

* **Collision prediction.** Only 1,457 of 56,848 schedules led to a pair hit. Raw accuracy was 98.07% for 5.03M, versus 97.44% by always predicting a miss. Its 64.30% F1 was just 0.57 percentage points ahead of 301K. Static contact onset F1 peaked at 64.23% for 1.12M.
* **Trajectory quality.** The 1.12M model cut mean target endpoint error by 31% relative to 301K. Error on true collisions remained nearly four times the 14 cm goal radius even for this model. For both bodies combined its mean positional error grew from 12.7 cm at 600 ms to 51.7 cm at 1.2 s.
* **Planning.** For 5.03M the first robust schedule had median rank 19, versus 51 for 301K. It led on both development (16/28) and test (13/19) at budget 64. Its test advantage over the analytic control varied across City (+2), Hall (+1), Quarters (−1) and Town (+1). No method solved a test goal at rank one. A top-64 solve means an exact verifier can find a working plan in a shortlist. It does not imply a reliable one-shot prediction or a wall-time advantage.
* **Limits.** The 19.75M run had a spike in pre-clipping gradient norm in epoch three and the highest final training loss. The common schedule may undertrain that width. One seed and four held-out worlds cannot resolve small differences. Replicate 1.12M and 5.03M on new training seeds and fresh evaluation imports before selecting a deployment model. Keep the analytic control and exact verifier in that comparison.

## What was held fixed

The [mesh network](../../../afterimage_wm/mesh_rollout.py) has two attention blocks, a fixed head dimension of 32, a 16-channel shared geometry field at 12.5 cm pitch, dense pair interactions and eight 150 ms transitions. Only hidden width varies. Heads scale with width. For CUDA graph compatibility the trilinear interpolation now multiplies the three weights explicitly. All models start from free flight with a zero-initialized residual output layer and an event bias of −3.

* **Training data.** The [generator](../../../sandbox/pilot/unfamiliar/mesh-train.mjs) uses the corrected Rapier arena at 120 Hz and a separate procedural seed sequence. Forty-eight flat, tilted, rolling and ridged terrain meshes with varying barriers provide four initial layouts each. Every layout has the same 128 schedules for all widths. Those include no action, 63 promising approaches selected from initial positions and velocities, and random schedules to fill the batch. Selection uses no simulated outcome. The total is 24,576 trajectories, including 7,746 pair hits. The CPU simulator produces 196,608 transition labels. There is no extra floor. Both bodies are 17 cm radius spheres. The second starts moving and the first accepts center impulses.
* **Training protocol.** The [training script](../../../afterimage_wm/train_mesh_comparison.py) verifies all data hashes and the complete action menu. Seed 473 fixes initialization and minibatch permutations. Each update shares one starting state and one mesh across 128 alternatives. Each width gets six epochs, 1,152 AdamW updates, weight decay 0.01, 64 warmup steps, peak learning rate 0.0003, cosine decay to 10% and global gradient clipping at 1. CUDA Graphs capture the forward and backward passes, with BF16 autocast and FP32 weights and accumulated states. Warmup and capture do not update parameters. Checkpoint selection is fixed to the final epoch for every model.
* **Loss.** The network rolls out its own predicted states. Supervision covers position, linear velocity and spin at each step, first pair-contact timing in 32 bins, any pair collision, and per-body static contact onsets. The weights for those six terms are 3, 0.4, 0.05, 1, 0.5 and 0.2. Positive timing and static bins carry multipliers of 20 and 3. The loss never uses goals, selected winners or test scenes.
* **Evaluation.** All ten [Delivery v2](../../../sandbox/pilot/unfamiliar/delivery-v2/README.md) imports are excluded from training. Six development imports determine the classification thresholds. City, Hall, Quarters and Town form the held-out set. Initial states and meshes were already used for cost profiling. This experiment is the first trained-model scoring here. All four checkpoints must exist and match the declared hashes before [evaluation](../../../afterimage_wm/score_mesh_comparison.py). Session inference uses the same FP16 autocast path with FP32 states, 512 branches per batch, the complete schedule menu and no updates on any import.
* **Interpretation.** This is an equal-data, equal-update comparison at one seed and a shared optimizer schedule. Compute differs by size. A common learning rate and training duration need not be optimal for every width. The unit of environmental generalization is a whole world. Thousands of actions sharing just 16 test starts do not constitute thousands of independent worlds. The benchmark selects feasible goals and tests fully observed rigid bodies over 1.2 seconds. It cannot establish general performance on arbitrary 3D environments.

## Scoring

1. **Collisions.** Use the highest predicted first-contact logit across all 32 bins as the plan score. Average precision (AP) groups tied scores. Select the threshold maximizing F1 on the pooled development set separately for each width, then keep it frozen for test. The timing metric measures the absolute bin error for all ground-truth hits, independent of the threshold. Static contacts use the maximum of four bins per body per interval and a separate development threshold. These labels are contact starts, including new contacts after separation.
2. **Trajectories.** On every schedule measure the Euclidean error of the moving target at 1.2 s. Report overall, true hits, true misses and the 90th percentile. For both bodies, measure mean position error at each of eight horizons on 256 schedules evenly spaced across the menu per start, along with their average (ADE). This subset has 4,096 test trajectories. The [label audit](../../../sandbox/pilot/unfamiliar/mesh-score-data.mjs) checks against 120 Hz cached outcomes. Across 10,240 development and test repeats no pair-contact label or first tick changed. Maximum target endpoint deviation was 0.23 mm. No cases were dropped.
3. **Planning.** Sort all 3,553 actions by the predicted 3D distance from the final target center to the requested center. Break ties by schedule index. Each model supplies its own predictions under the identical ranking rule. A solve requires the same shortlisted action to land inside the 14 cm radius at 120, 240 and 480 Hz. Report budgets of 1, 7, 16 and 64 and the number of matched goal pairs for which both goals are solved. The analytic reference is the existing motion-aware planar control. The [independent check](../../../sandbox/pilot/unfamiliar/check-mesh-planning.mjs) runs the saved top 64 through the official evaluator.

## Reproduce locally

Start with the pinned [benchmark and cache](../../../sandbox/pilot/unfamiliar/delivery-v2/README.md#reproduce-locally) and the repository Python environment with CUDA PyTorch. Runs use the existing local sandbox dependencies. The commands regenerate this experiment's data, checkpoints and scores. The editor's shot model is separate.

```powershell
Push-Location sandbox
node pilot/unfamiliar/mesh-inputs.mjs
node pilot/unfamiliar/mesh-train.mjs
node pilot/unfamiliar/mesh-score-data.mjs
Pop-Location
.\.venv\Scripts\python.exe -B -m afterimage_wm.train_mesh_comparison
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_mesh_comparison
.\.venv\Scripts\python.exe -B -m afterimage_wm.report_mesh_comparison
Push-Location sandbox
node pilot/unfamiliar/check-mesh-planning.mjs
Pop-Location
```

Local checkpoints are in `runs/mesh-width-pilot-v1/width-{96,192,416,832}.pt` alongside predictions and saved shortlists. The generated training and scoring labels live separately under `sandbox/test-output/unfamiliar/mesh-training` and `mesh-score`. Git ignores these local artifacts. Per-width JSON records here contain final checkpoint hashes, measured peak PyTorch allocations and epoch histories. Peak allocations cover optimizer steps after graph capture and exclude driver memory and reserved buffers. GPU kernels can introduce small run-to-run variation.

