# Afterimage · First hidden-physics training run

[Compare forecasts and swap observations](review.html) · [Benchmark](../afterimage-wm-hidden-physics/README.md) · [Scores](scores.json) · [Paired intervals](intervals.json) · [Motion diagnostics](diagnostics.json) · [Weights](weights.zip) · [Training record](locked.json) · [Action choices](decisions.npz)

**Both models used demonstrations to make better decisions under dry friction, a law excluded from training. Neither cleared the common-action ceiling under the turning force or across both new laws together.** Rollout led by 0.0055 on dry friction. Direct prediction led by 0.0116 on turning and 0.0030 across the two. There is no consistent advantage for rollout.

## Frozen test

Each row averages realized simulator utility for the selected action across five objectives, two goals and the paired variants. Higher is better. The common-action ceiling is the best possible score for someone who sees both true payoff tables but has to take one action for both variants. A separate oracle chooses the best action in each variant. The comparison uses this fresh draw's ceilings.

| Test | Common ceiling | Direct | Rollout | Three-trial replay | Source equations | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| Familiar laws, fresh layouts | .6292 | .6989 | .6994 | .3516 | .7030 | .7030 |
| Extreme coefficients | .5957 | .6598 | .6601 | .4008 | .6891 | .6891 |
| Unseen combinations | .6245 | .6846 | .6849 | .4158 | .7034 | .7034 |
| Dry friction | .6016 | .6171 | .6226 | .3881 | .5372 | .7051 |
| Turning force | .5749 | .3447 | .3331 | .4065 | .3144 | .6996 |
| **Mean over the two new laws** | **.5883** | **.4809** | **.4779** | **.3973** | **.4258** | **.7024** |

Both networks exceeded both fixed demonstration baselines averaged across the two new laws. On turning, replay beat both networks. The source-equation estimator remained strongest on the familiar equations, including extrapolation and recombination. The full-equation diagnostic from the benchmark knows the held-out laws and is excluded from this comparison.

| Utility minus common ceiling | Direct, paired 95% interval | Rollout, paired 95% interval |
|---|---:|---:|
| Extreme coefficients | +.0641 [.0614, .0670] | +.0644 [.0615, .0673] |
| Unseen combinations | +.0601 [.0555, .0647] | +.0603 [.0557, .0650] |
| Dry friction | +.0155 [.0112, .0197] | +.0210 [.0167, .0253] |
| Turning force | −.2302 [−.2363, −.2242] | −.2418 [−.2479, −.2358] |
| Mean over the two new laws | −.1074 [−.1112, −.1037] | −.1104 [−.1142, −.1067] |

All five seeds cleared the dry-friction ceiling and missed the turning ceiling for both predictors. The paired rollout-minus-direct interval is [.0044, .0067] on dry friction and [−.0139, −.0093] on turning. Intervals resample complete pairs 10,000 times within each factor after averaging seeds, goals and objectives. They describe layout uncertainty conditional on these checkpoints and laws. Two laws cannot establish general performance on unseen dynamics.

## Did the observations matter?

The swap intervention gives a model the opposite world's clips with the exact same starts, actions and goals. With fixed per-example inference this is equivalent to exchanging the two saved forecasts. The no-clip controls were trained separately from scratch with the context path disabled. They produced exactly identical test trajectories on both twins.

| Law and predictor | Matching | Swapped | Trained without clips | Matching position error |
|---|---:|---:|---:|---:|
| Dry friction, direct | .6171 | .4080 | .4913 | 43.4 mm |
| Dry friction, rollout | .6226 | .4053 | .4850 | 42.3 mm |
| Turning, direct | .3447 | .3043 | .3130 | 263.0 mm |
| Turning, rollout | .3331 | .3062 | .3190 | 269.6 mm |

Two exploratory checks illustrate what the models missed. They were conducted after scoring and did not change model selection.

- **Stopping.** In 4,024 of 12,800 dry-friction launches the puck was stationary for the final 150 ms. The models still predicted average speeds of 0.276 m/s for direct and 0.236 m/s for rollout on these launches. The decision gain is compatible with approximating stronger drag. It does not demonstrate recovery of the stopping law.
- **Turning.** On the 6,091 paired launches guaranteed to avoid walls for 150 ms, direct predicted the correct side of the initial impulse on 85.0% of individual trajectories and rollout on 83.5%. The actual mean lateral separation between twins was 101.3 mm. Signed predicted separation in the correct direction averaged 47.6 mm and 40.0 mm respectively. Replay got the early direction right every time on this subset. The networks respond to the evidence but underestimate its effect.

A useful next experiment is to measure early free motion and post-impact errors separately while varying how strongly a model must reproduce the observed paths. Keep these results as a fixed reference and use a new test draw for future changes.

## Protocol and verification

- The two [context models](../../../afterimage_wm/context_models.py) were initialized from scratch. Each has 103,170 parameters. The same three one-second XY trials, shifted start and query menu entered both models. Direct predicts five four-frame blocks in parallel. Rollout feeds its previous predicted state into the next block. Only tracked XY received supervision, so other feedback channels have no guaranteed physical interpretation.
- [Training](../../../afterimage_wm/train_hidden.py) used 768 matched source pairs and 38,400 query trajectories. Each source group varied only mass, viscous drag or restitution. No dry friction, turning force, goals, hidden coefficients or group labels entered the networks. Both twins received the same sampled action within a batch. Seeds 451–455 shared initialization and minibatch schedules across the four conditions. Fixed final checkpoints followed 4,800 AdamW steps per run with 32 pairs per factor per step.
- On 192 development pairs, direct and rollout averaged 6.37 and 6.25 mm of position error. With no clips they averaged 83.18 and 83.38 mm. An initial validation run stopped on a 0.00024 mm floating-point difference between equal inputs in differently sized batches. The full experiment was restarted with fixed-size inference batches before drawing any test examples. The partial run in `runs/hidden-first-v1` is excluded.
- After [locking](locked.json) the 20 checkpoints we drew [2,304 fresh pairs](manifest.json) with 256 per factor. All 4,608 distinct test starts were disjoint from the previous 4,224. The [forecaster](../../../afterimage_wm/forecast_hidden.py) saved [115,200 candidate forecasts per method per seed](forecasts.json) before scoring 46,080 decisions per method per seed. No test-time fitting occurred. All [600 parameter and buffer tensors](frozen.json) were unchanged.
- [Simulation replay](audit.json) verified the recorded trajectories, coefficient bands and reward consistency. The [analysis](../../../afterimage_wm/analyze_hidden.py) independently checked selected utilities. Eight focused tests passed. The interactive viewer uses seed 451 and the first stored pair in each group. The example is illustrative. The scores include all pairs and seeds.
- These are exact simulator coordinates in one rectangular arena. The test covers changes in physical behavior. It does not cover camera noise, new geometries beyond the arena family or real-world trials.

## Reproduction

The complete run is under `runs/hidden-first-paired`. The original benchmark data under `runs/hidden-physics-v1` are required. Use a clean output location for a new run. The training and generation commands refuse to overwrite the locked results. The project environment requires CUDA for training.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'runs/hidden-first-paired'
& $py -B -m afterimage_wm.train_hidden
& $py -B -m afterimage_wm.build_hidden --test-lock "$run/locked.json" --out "$run/draw"
& $py -B -m afterimage_wm.forecast_hidden
& $py -B -m afterimage_wm.score_hidden --root "$run/draw" --out "$run/predictions" --split test --score-only
& $py -B -m afterimage_wm.analyze_hidden
& $py -B -m afterimage_wm.check_hidden_transfer
& $py -B -c "from afterimage_wm.audit_hidden import audit; from afterimage_wm.analyze_hidden import ROOT; audit(ROOT)"
& $py -B -m afterimage_wm.report_hidden_first
& $py -B -m unittest discover -s tests -p 'test_gate_hidden*.py'
```
