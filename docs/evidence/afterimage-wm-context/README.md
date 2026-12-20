# Afterimage · Can learned context beat three observed launches?

[Explore predictions and choices](review.html) · [Full results](summary.json) · [Checks](checks.json) · [Training record](locked.json) · [Weights](weights.zip) · [Trials](trials.zip) · [Choices](choices.npz) · [Forecast hashes](forecasts.json)

**No. All five paired seeds for both architectures fell short of three-trial replay.** Rollout beat direct prediction with the learned encoder. The difference was small compared with the gap to replay. Adding the neural correction to replay also reduced utility.

## Decisions on unfamiliar physics

Each forecast chooses one of 25 actions for each of five objectives and two goal sets. The simulator scores that choice from 0 to 1. Averages weight the four environments and five objectives equally. Position error covers all candidates and time steps.

| Method | Pegs | Tether | Pendulum | Field | Mean utility ↑ | Error in mm ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Three-trial replay | .273 | .494 | .544 | .648 | **.4896** | **161** |
| Independent gravity and drag | .309 | .496 | .558 | .300 | .4157 | 610 |
| Direct with learned context | .282 | .397 | .410 | .249 | .3345 | 384 |
| Rollout with learned context | .269 | .423 | .428 | .269 | .3472 | 370 |
| Direct with replay and learned correction | .247 | .427 | .527 | .348 | .3873 | 360 |
| Rollout with replay and learned correction | .256 | .428 | .517 | .318 | .3798 | 335 |
| Previous direct with external correction | .281 | .433 | .518 | .470 | .4253 | 252 |
| Previous rollout with external correction | .277 | .455 | .523 | .527 | .4454 | 231 |

Direct with learned context trailed replay by 0.1551 (paired 95% interval 0.1470 to 0.1633). Rollout trailed by 0.1424 (0.1342 to 0.1506). Rollout beat direct by 0.0127 (0.0100 to 0.0154). These intervals resample whole layouts within the four fixed worlds 10,000 times, averaging paired differences across seeds, goals and tasks first. They describe layout uncertainty conditional on these models and worlds. They do not measure uncertainty over new kinds of physics.

The magnetic field gives replay an exact solution because displacement is linear in launch velocity. Excluding that world, replay scored 0.4368, learned direct 0.3629, learned rollout 0.3732, hybrid direct 0.4005 and hybrid rollout 0.4003. Independent motion scored 0.4542 on this subset. Replay was strongest overall, with most of its advantage over independent motion coming from the field. The [previous correction](../afterimage-wm-short-demo/README.md) was rerun on this same draw.

## What the encoder contributed

| Method | Correct clips | Wrong physics | Encoder off | Wrong encoder input with replay kept correct |
|---|---:|---:|---:|---:|
| Direct | .3345 | .3313 | .3341 | — |
| Rollout | .3472 | .3465 | .3457 | — |
| Direct hybrid | .3873 | .3419 | .3984 | .4028 |
| Rollout hybrid | .3798 | .3461 | .3929 | .3894 |
| Replay | .4896 | .3493 | — | — |

Changing the demonstration physics while keeping launch commands and starts fixed cost replay 0.1404. The same intervention cost learned rollout 0.0007 (−0.0005 to 0.0020) and direct 0.0032 (0.0017 to 0.0047). For both hybrids, disabling the learned signal improved the mean score. Comparing matching and mismatched clips alone would have credited the encoder with gains supplied by the replay path. Disabling the encoder measures the effect of removing that signal from the trained network. A separately trained control could behave differently.

On fresh layouts in the six training environments, direct error fell from 51.5 mm with the encoder disabled to 39.6 mm with it enabled. Rollout fell from 38.0 to 34.1 mm. Source physics and geometry are already available from the initial scene. Training never forces the models to use observations to distinguish two hidden laws that fit the same initial conditions.

### Can it reproduce the demonstration itself?

After scoring, we asked each frozen model for the three exact commands from the original demonstration start. The following errors in mm measure how closely the output follows the observations it received. This deliberately reuses the input, so it is only a diagnostic.

| Method | Source validation | Pegs | Tether | Pendulum | Field |
|---|---:|---:|---:|---:|---:|
| Direct | 52 | 466 | 365 | 339 | 425 |
| Rollout | 41 | 405 | 352 | 351 | 433 |
| Direct hybrid | 50 | 620 | 177 | 195 | 308 |
| Rollout hybrid | 41 | 387 | 228 | 191 | 336 |
| Replay | 0 | 0 | 0 | 0 | 0 |

Even at the observed commands the learned predictions can contradict the evidence. Training always separated the two starts and menus, so this exact-copy condition is itself outside training. The result points to a failure to preserve evidence somewhere in the predictor. It does not isolate the encoder from the decoder or establish a model-size limit.

A useful next test would keep the visible initial state and commands identical across training pairs, vary a hidden physical coefficient, and require the demonstrations to resolve which future applies. An additional constraint could force the correction to vanish on observed launches. Evaluate on fresh layouts with the same replay control.

## Training and evaluation boundaries

- The [encoder](../../../afterimage_wm/context_models.py) embeds each impulse, displacement trace and finite-difference velocity trace. It combines the mean clip embedding, an action-weighted embedding using the same triangle weights as replay, and the shift between starts. This 96-dimensional signal enters every four-frame prediction block. Rollout feeds predicted physical states forward. Direct predicts all five blocks in parallel. Both have 103,170 parameters including 36,064 in the encoder.
- [Training](../../../afterimage_wm/train_context.py) initialized each predictor from its corresponding [source-only checkpoint](../afterimage-wm-transfer-first/README.md) and updated the whole network. Seeds 451–455 shared source batches across model types. Each model ran 2,400 AdamW steps with 32 samples per world per step. The last checkpoint was fixed in advance. The secondary hybrid adds the replay displacement to tracked XY within each block, including recurrent feedback.
- [Source pairs](../../../afterimage_wm/context_data.py) comprised 256 fresh training layouts and 32 validation layouts per source world, with three trials and 25 queries per layout. The source worlds were interception, cascade, redirection, bank, push and flight. Training used physical states only. Goals and rewards were withheld.
- After [locking](locked.json) all 20 new checkpoints, we generated [256 new layouts per held-out world](manifest.json). The world types were known from earlier benchmarking and excluded from fitting. All 4,096 query and demonstration starts across this draw and the preceding demonstration draw were distinct. Pegs introduce new geometry under familiar contact physics. The other worlds introduce a spring, a pin or a magnetic field.
- All matched methods received the same three separate one-second, 20 Hz XY recordings, start states and commands. The query began at least 4 cm away. The data are exact simulator observations. Gravity, drag and object geometry are visible. The seven fields for hidden physics are masked. No video perception was tested.
- [Inference](../../../afterimage_wm/forecast_context.py) committed forecasts for 25,600 candidate trajectories before [scoring](../../../afterimage_wm/score_context.py) 10,240 decisions per method per seed. No test-time fitting occurred. All 820 parameter and buffer tensors across 30 networks were identical before and after inference. [Checks](../../../afterimage_wm/audit_context.py) reproduced 372 method-by-world seed means and 288 sampled simulator paths. Ten focused tests passed.
- The viewer shows the first two layouts per world with seed 451. The trial archive contains private answers for auditing. Only inputs and clips enter inference.

## Reproduce locally

Use the project Python environment with CUDA and the original paired checkpoints and demonstration archive in place. The first three commands require a clean output location. Set `OUT` in `context_data.py` to a fresh directory before starting a separate reproduction. The complete current run lives in `runs/context-v1`. The report command writes this evidence directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m afterimage_wm.context_data
& $py -B -m afterimage_wm.train_context
& $py -B -m afterimage_wm.build_context_test
& $py -B -m afterimage_wm.forecast_context
& $py -B -m afterimage_wm.score_context
& $py -B -m afterimage_wm.audit_context
& $py -B -m afterimage_wm.report_context
& $py -B -m unittest discover -s tests -p test_gate_context.py
& $py -B -m unittest discover -s tests -p test_gate_demo_memory.py
```
