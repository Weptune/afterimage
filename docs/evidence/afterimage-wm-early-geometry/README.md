# Experiment C · Preserving early geometry in imagined pushes

**C beats the previous direct DINO network, but the three-exit advantage over a direct model with the same early geometry is inconclusive.** The geometry-only rollout reached the same score as C. This is evidence for the value of precise localization. It gives us no reason yet to pay for the full visual rollout on this task.

[Explore the recorded paths](paths.html) · [All metrics and paired intervals](summary.json) · [Training record](locked.json) · [Frozen inputs and hashes](features.json) · [15 trained models](models.zip) · [New forecasts](test_predictions.npz) · [Previous forecasts](previous_predictions.npz) · [New cached inputs](test_features.npz)

## Final evaluation

The new evaluation uses 128 independent layouts, 512 situations and three execution offsets per chosen shot. These layouts have distinct home coordinates from the 336 previously used in training, development and evaluation. The previous column is a replication check on B's 64 evaluation layouts. Its shot ceiling was 698/768.

| Method | Earlier exits / 768 | New exits / 1,536 | New success | Mean lateral stop error |
|---|---:|---:|---:|---:|
| Original direct final-layer DINO | 532 | 1,060 | 69.0% | 21.42 mm |
| B, grouped visual rollout | 523 | 1,117 | 72.7% | 19.27 mm |
| Small RGB model supplied early patch positions | 662 | 1,356 | 88.3% | 5.21 mm |
| Direct model trained on early patch positions | 681 | 1,369 | 89.1% | 3.51 mm |
| **C, recurrent geometry with B's visual signal** | **675** | **1,372** | **89.3%** | **3.98 mm** |
| Recurrent geometry trained without B | 676 | 1,372 | 89.3% | 3.89 mm |
| Original small RGB predictor | 686 | 1,372 | 89.3% | 3.42 mm |
| Best available shot with hindsight | 698 | 1,395 | 90.8% | — |

Across new layouts, C's paired success difference against the earlier direct DINO model was +20.31 percentage points (95% interval +15.89 to +25.00). Against the direct early-geometry predictor the difference was +0.20 points (−0.26 to +0.59). The direct predictor had 0.47 mm lower mean lateral error (0.31–0.61 mm). C also trailed that predictor by six executions on the previous evaluation. Do not claim a repeatable advantage.

All 1,152 normal-stroke executions succeeded for C, the geometry-only model, the early direct model and the small RGB model. All differences among them arose on 384 short-stroke executions. C gave 220 successful exits there and direct early geometry gave 217. Among 512 decisions C got more exits in six situations, fewer in two and the same count in 504. The five C seeds individually scored 1,369–1,372. Direct early geometry scored 1,367–1,373. Intervals use 10,000 bootstrap draws of whole layouts, preserving the four situations and offsets. They describe these fixed model ensembles.

## What the branches learned

| Mean absolute lateral error | Aim | Strike | Retract 1 | Retract 2 | Retract 3 | Retract 4 |
|---|---:|---:|---:|---:|---:|---:|
| B | 6.15 | 14.45 | 17.44 | 22.96 | 24.23 | 23.09 |
| C | 0.30 | 1.21 | 2.26 | 3.34 | 4.01 | 3.98 |
| Geometry without B | 0.30 | 1.18 | 2.23 | 3.28 | 3.89 | 3.89 |

Errors are in millimeters. B continues evolving during the delay. C and the geometry control hold the last estimated position. Actual drift between the sixth step and the final stop was at most 0.027 mm on either axis. This is specific to the benchmark, which requires stationary occlusion.

- Swapping estimated starts across matched situations, with identical actions and B signals retained, gave 0/1,536 exits. C relies on the precise start.
- Substituting the training-average B signal after training gave 1,374/1,536. Training without this signal gave 1,372. The visual signal showed no measurable benefit.
- C solved both sides of 213/225 matched geometry comparisons and 184/198 matched push comparisons requiring different optimal aims. The direct early model solved 208 and 181 respectively. These are secondary diagnostics.

## Design and scope

The frozen [patch embedding readout](../afterimage-wm-dino-precision/README.md) estimates XY from four early DINO tokens in the initial image. The new recurrent path runs alongside [B](../afterimage-wm-rollout-positions/README.md). It carries a separate initial coordinate, displacement and velocity for each imagined push. A shared motion cell receives those quantities, the known first-push commands, a phase indicator and B's position correction at the current step. It integrates a learned displacement at each transition. B and DINO remain frozen. The recurrent path can use B's signal but does not feed back into B's transformer. This evaluates a hybrid planner, not a retrained visual backbone.

The first waypoint is a noncontact aim. The motion cell covers the strike and four retraction steps. Training uses simulated XY targets throughout, with the true stop for the last step, and doubles the contribution of the final estimate relative to the trajectory average. The standalone geometry control uses the same cell with the B input set to zero. Each recurrent cell has 1,666 parameters beyond frozen components. The same-input direct control uses the 1,314-parameter Milestone 1 architecture and only final-stop supervision. It receives the same five initial geometry and command scalars. The methods differ in supervision and capacity, so the isolated comparison for B's contribution is C versus geometry alone.

All new models use 64 training layouts, five seeds and 600 full-batch optimizer steps per seed. No checkpoint was selected using evaluation outcomes. A recommendation uses the nearest of 25 nominal aims to the five models' mean predicted Y. Execution is perturbed by −5, 0 and +5 mm. Test seed 18121605. Simulation records were generated before model scoring. Each hidden stop was independently replayed from reset. The new path uses two pushes grouped under each visible start without replicating follow-up candidates. This differs from B's original 51-candidate batch shape, giving 523 versus the earlier 527 exits on its old evaluation. Both direct control scores reproduced. No latency advantage, generality to other dynamics or architectural priority was tested.

## Reproduction

Use the same local frozen DINO, saved patch readout, A heads, B checkpoint and training trajectories, and the Milestone 1 models. Run generation separately to preserve the renderer. All 74 gate tests passed, including independent verification of shot scores, temporal ordering, sibling independence and checkpoint reloads.

```powershell
$out = 'runs/gate-b16-early-geometry-reproduction'
foreach ($module in 'build_early_geometry','early_geometry_features','early_geometry','score_early_geometry','view_early_geometry') {
    .\.venv\Scripts\python.exe -B -m "afterimage_wm.$module" --out $out
    if ($LASTEXITCODE -ne 0) { throw $module }
}
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```
