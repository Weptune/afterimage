# Afterimage V2 · Residual dynamics and counterfactual supervision

**Keep the analytic planner as the default.** No learned run exceeded its 26 paired wins out of 54 on the primary test with new world families and new laws. All six improved on the baseline with new laws in familiar families. The gains were small and uncertain across layouts.

![Planning by held-out condition with paired intervals](planning.png)

## Planning results

All layouts are fresh. A win requires a correct action in both physical settings of a paired goal. The learned columns are arithmetic means over three initializations. Each seed sees the same goals.

| Additional holdout | Paired goals | Analytic | Residual | Residual + counterfactual |
|---|---:|---:|---:|---:|
| World family and law | 54 | 48.1% | 43.8% | 40.7% |
| World family | 78 | 92.3% | 83.3% | 86.3% |
| Law | 68 | 41.2% | 45.6% | 44.1% |
| Neither | 94 | 98.9% | 95.4% | 95.7% |
| All | 294 | 74.5% | 71.2% | 71.2% |

| Run | Both unseen /54 | New family /78 | New law /68 | Neither /94 | Total /294 | Endpoint error, both unseen |
|---|---:|---:|---:|---:|---:|---:|
| Analytic | 26 | 72 | 28 | 93 | 219 | 0.691 m |
| Residual 3181 | 23 | 65 | 32 | 89 | 209 | 0.732 m |
| Residual 6287 | 25 | 64 | 31 | 90 | 210 | 0.757 m |
| Residual 9011 | 23 | 66 | 30 | 90 | 209 | 0.701 m |
| Counterfactual 3181 | 25 | 72 | 31 | 90 | 218 | 0.735 m |
| Counterfactual 6287 | 24 | 65 | 30 | 91 | 210 | 0.763 m |
| Counterfactual 9011 | 17 | 65 | 29 | 89 | 200 | 0.736 m |

### Interpretation

On the 20 unfamiliar layouts with four held-out effects, the change in paired success relative to analytic was −4.3 percentage points for residuals (95% layout interval −14.6 to +6.3) and −7.4 points with counterfactual supervision (−18.3 to +3.7). Adding counterfactual supervision changed success by −3.1 points versus residuals (−10.1 to +3.4). These data show no reliable improvement. The intervals also admit some positive effects.

- **Where learning helped.** On the secondary new-law-only test, the two learned arms gained 4.4 points (−3.5 to +13.2) and 2.9 points (−4.8 to +10.3) respectively. In the primary test, each residual run solved 4/16 buoyancy goals versus 2/16 analytic. Each solved only 6–8 of 20 magnet goals versus 11/20 analytic. The speed governor yielded 10/13 wins in every run, even though residuals reduced its mean endpoint error from 0.328 to 0.279 m. The law breakdowns are exploratory.
- **Which gains repeated.** On the primary test the residual arm gained the same two goals across all three seeds and lost the same three. The counterfactual arm gained one and lost four relative to analytic across all seeds. Counterfactual versus residual changed wins by +2, −1 and −6, with no single goal gained in every seed. See [per-goal consistency](consistency.json).
- **What changed in action choice.** Picking the same action in both settings guarantees a failure. This happened 10 times for analytic, 17 on average for residuals and 14 with counterfactual supervision. More varied choices did not improve overall decisions. Individual top-choice accuracy was 70.4%, 65.4% and 63.3% respectively. Swapping the two clips reduced paired success to 1.9%, 3.7% and 3.7%. All systems use demonstration information.
- **Forecast error.** Mean endpoint errors on the primary test were 0.691, 0.730 and 0.745 m. The learned arms increased error by 3.9 cm (95% interval +1.3 to +7.0) and 5.3 cm (+2.3 to +8.9). The largest regression across cells appeared on new world families with familiar laws, from 0.042 m to 0.173 and 0.175 m. Scores on earlier panels are not directly comparable.
- **Runtime.** Mean wall time for one calibration plus eight trajectories was 104.6 ms for analytic, 113.0 ms for residual and 112.7 ms for counterfactual. Each run timed one serial request per layout, rotating execution order, synchronizing CUDA and excluding scene setup. The remaining 19 requests per layout used concurrent workers for throughput. This was a small timing sample. These figures include Rapier, neural inference and interprocess transfer. They do not measure standalone GPU speed.

**Next diagnostic.** Replay the uncorrected and corrected programs side by side on the same demonstrations. Compare how often the better demonstration fit also selects the better future. This would test whether a fallback can protect the strong analytic cases. The current experiment does not identify a model-size bottleneck or rule out more accurate counterfactual supervision.

## What was controlled

[Plan](plan.json) · [Training](training.json) · [Timings](timing.json) · [Paired results](results.json)

The analytic baseline is the original training-free V2 estimator. Each learned run uses the same network with the existing ballistic prior enabled. It corrects the prior's mass estimate multiplicatively and acceleration additively, and can adjust nominal gravity, material properties and a state-dependent force and torque field. This correction is made **before** selection. It changes both the inferred program and a velocity-based alternative. The original uncorrected analytic program has no separate fallback slot in the learned arms.

All arms use the same seven candidates, one nominal replay, a 1.5-second tracked clip, and eight fixed action sequences. Rapier evaluates each branch on the CPU at 120 Hz. Neural conditioning runs on the RTX 3050 Laptop GPU. The fast draft head is frozen and unused. A goal counts only when each setting's predicted nearest endpoint selects a winning action. Winners are disjoint across the two hidden settings and certified at 120, 240 and 480 Hz. Forecast error is the mean 3D distance to the 120 Hz driven-body endpoint at 1.5 seconds for all actions, including cases without a planning goal.

### Training

- Reused the original 200 training and 25 validation layouts (2,400 and 300 demonstrations) with six effects and five scene families. The [target generator](../../../sandbox/pilot/gen2-residual/targets.mjs) reproduced every calibration trajectory before computing all eight alternative outcomes for nominal and 12 parameter settings. This added 20,800 training and 2,600 validation trajectories. The common action menu was seen during training.
- Three initialization seeds, 3181, 6287 and 9011, each have two matched runs. The six models were executed together with independent parameters, per-model gradient clipping and independent AdamW moments. The layout order and state probes were shared, using seed 4173. All models ran for 12 epochs of 200 updates, peak learning rate 0.0004. Every score uses the final epoch. No ensembles, test-time optimization or best-seed selection.
- The residual-only loss supervises mass, materials, gravity, external acceleration and torque. Counterfactual training adds discrepancies between alternative actions (weight 0.25), discrepancies between low and high settings for each action (0.25), and KL divergence of soft action rankings at 16 endpoint targets per pair (0.10). The residual-only arm receives zero gradient from these extra losses. The combined loss was tested as a package.
- **Approximation during training.** Rapier is outside autograd. Each layout has a differentiable interpolation of its measured endpoint changes at two settings per training effect, relative to nominal. The program's gravity, mass and material estimates and wind and drag probes supply its coordinates. The interpolator adds single-effect responses and damps extrapolation. It reproduces each tabulated training point, but can be inaccurate between points or for mixed effects and discontinuous contacts. This is a proxy for counterfactual rollout gradients. No interpolation table, physical label, twin ID or goal is available to the predictor at evaluation.
- Validation ranking loss improved for all three seeds, from 0.0654 to 0.0603, 0.0577 to 0.0489 and 0.0546 to 0.0529. This measures the surrogate only. The shared physical loss increased slightly for all three. The six runs took 154.3 s together for training and epoch validation, excluding data generation and initialization. Peak PyTorch memory allocated was 893 MiB, with 952 MiB reserved. These figures exclude CPU memory, the driver and rendering.

### Test and checks

- The first two predeclared four-seed blocks, 561130–561133 and 561134–561137, each had only 799 distinct visible requests and failed the benchmark. The first valid block was 561138–561141. All 40 layouts and 400 matched pairs were retained, yielding 800 requests and 6,400 trajectories per run. The analytic result is reused in each paired comparison.
- New families were gate, cradle, pallet, interceptor and bridge. New effects were vortex, buoyancy, magnet and speed governor. These categories were known from previous benchmark work but excluded from fitting. The fresh environments use procedurally generated OBJ surfaces and known objects. Results apply to linked position tracks in these scenes, with no claim about raw video, arbitrary uploads or other physical laws.
- The comparator checks the frozen V2 source lock, training and checkpoint hashes, test roster, prediction integrity and disjoint mesh hashes against both fitting data and previous panels. Gradient checks compared the packed and separate networks before training. The counterfactual loss changed the gradient. Every checkpoint passed a reload check and was unchanged after inference. A subset of concurrently executed predictions was reproduced serially. Independent Python scoring checks endpoint error, paired success, two-choice coverage, identical decisions and swapped clips against the benchmark scorer.
- Uncertainty intervals use 5,000 paired bootstrap resamples of whole layouts. All actions, effects and both settings stay together in each resample. Estimates average across the three fixed seeds before resampling. These exploratory intervals measure variation across layouts only. They do not establish robustness to other training samples, unseen families beyond this panel or additional initializations.

## Reproduction

Start in the repository root with the project virtual environment, sandbox dependencies, the earlier training clips and previous benchmark panels. Run the following to verify and re-score existing outputs without training.

```powershell
.\sandbox\pilot\gen2-residual\reproduce.ps1 -ScoreOnly
```

For a new run use a clean workspace with the earlier pilot data and omit the switch. Generated checkpoints are in `runs/gen2-residual-v1` and forecasts in `sandbox/test-output/gen2-residual-v1`. The original V2 and earlier pilot remain unchanged.

[Training implementation](../../../afterimage_wm/gen2_residual/train.py) · [Inference](../../../afterimage_wm/gen2_residual/evaluate.py) · [Paired analysis](../../../sandbox/pilot/gen2-residual/compare.mjs) · [Independent checks](../../../afterimage_wm/gen2_residual/verify.py)
