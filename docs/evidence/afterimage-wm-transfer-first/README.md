# Afterimage · First shared-world experiment

[Compare actual model forecasts](paths.html) · [Suite and objective definitions](../afterimage-wm-transfer-suite/README.md) · [Full results](summary.json) · [Post-score checks](diagnostics.json) · [Ten checkpoints](weights.zip) · [Decisions and true utilities](choices.npz) · [Training lock](locked.json) · [Test draw](holdout.json) · [Data hashes](manifest.json) · [Forecast hashes and timing](forecasts.json)

**The rollout improved action selection on new layouts and objectives within the six source environments. The primary test of simultaneous environment and objective transfer was inconclusive.** Both learned planners fell behind a simple independent-motion control on the four held-out environments.

## Frozen evaluation

Five matched pairs each trained across all six source environments. We froze all final checkpoints before drawing 256 new layouts in each of ten environments (seed 943923089). All 2,560 test layouts were distinct from one another and from the previous 1,600 suite layouts. For each of 64,000 candidate actions per seed per method we saved a one-second forecast before loading test goals. The same predictions answered 25,600 decisions per method per seed.

The score is mean realized utility on a 0–1 scale. It is not a hit percentage. Each environment–objective combination receives equal weight within its group. The best available column uses true outcomes to select the best of the 25 actions. The control extrapolates each object under gravity and drag while ignoring contacts and special forces. Intervals below are for rollout minus direct.

| Environments | Objectives | Direct | Rollout | Difference [95% interval] | Positive seeds | Control | Best available |
|---|---|---:|---:|---|---:|---:|---:|
| Familiar | Familiar | 0.6827 | 0.7101 | +0.0274 [0.0232, 0.0317] | 5/5 | 0.3656 | 0.8589 |
| Familiar | New | 0.6959 | 0.7216 | +0.0256 [0.0234, 0.0280] | 5/5 | 0.5274 | 0.7986 |
| New | Familiar | 0.1741 | 0.1745 | +0.0004 [−0.0037, 0.0044] | 2/5 | 0.2580 | 0.7024 |
| **New** | **New** | **0.4487** | **0.4506** | **+0.0019 [−0.0015, 0.0054]** | **2/5** | **0.5155** | **0.7851** |

The five primary paired gains were −0.0035, +0.0124, +0.0135, −0.0118 and −0.0010. The interval averages paired seed differences inside each layout and resamples complete layouts 10,000 times within each fixed environment. It does not estimate uncertainty across new environments or all possible training seeds. Other comparisons are exploratory. Utilities are on different scales across goals. For the primary condition normalized regret was 0.7623 direct versus 0.7659 rollout, where zero equals hindsight and one equals random choice. The tiny advantage reverses under that normalization.

## Where the models differed

| Environment | Familiar objectives, direct → rollout | New objectives, direct → rollout | Mean marker error, direct → rollout (mm) |
|---|---|---|---|
| Interception | 0.8116 → 0.8428 | 0.7206 → 0.7457 | 27.9 → 25.8 |
| Cascade | 0.6386 → 0.7728 | 0.6676 → 0.7586 | 64.5 → 38.2 |
| Timed relay | 0.6646 → 0.6740 | 0.6648 → 0.6752 | 48.8 → 47.5 |
| Bank shot | 0.3470 → 0.3361 | 0.5822 → 0.6151 | 141.5 → 136.1 |
| Push | 0.8720 → 0.8750 | 0.7726 → 0.7728 | 24.9 → 24.1 |
| Projectile | 0.7624 → 0.7598 | 0.7678 → 0.7618 | 20.0 → 20.3 |
| Held-out pegs | 0.0548 → 0.0470 | 0.4161 → 0.4016 | 419.2 → 387.6 |
| Held-out tether | 0.2474 → 0.2410 | 0.4995 → 0.5191 | 374.6 → 351.9 |
| Held-out pendulum | 0.3742 → 0.3883 | 0.4679 → 0.4612 | 309.6 → 341.5 |
| Held-out field | 0.0199 → 0.0216 | 0.4114 → 0.4206 | 417.0 → 414.1 |

The cascade gains were +0.1342 on familiar and +0.0910 on held-out objectives. Removing the cascade after scoring leaves +0.0060 and +0.0125 across the other five source environments. The latter was positive for every seed pair. On familiar environments rollout gains for the individual held-out goals were +0.0181 for handoff, +0.0192 for clearance and +0.0395 for departure. The original single-table cascade study used a different simulator, decision criterion and model. Its scores are not directly comparable.

Mean marker error over all 20 times went from 54.6 to 48.7 mm in source environments, and from 380.1 to 373.8 mm on held-out environments. The independent-motion control had higher average held-out position error (606.2 mm) yet chose better actions. A lower average trajectory error can coexist with a worse ranking of the candidate actions.

## Interpretation and boundaries

- The two labels for familiar goals refer to the suite definition. Both models trained only on physical trajectories. Neither used goal coordinates or task rewards for training or checkpoint selection. New objectives test reuse of physical predictions with explicit supplied scoring functions. They do not test learning a new reward from examples.
- Both models saw initial object states and commands, including which object receives the impulse and when. The initial state is sufficient for this simulator. We did not use RGB, the redundant masked current observation, a world name or a trained environment-specific adapter. All comparisons are zero-shot on the new worlds.
- **The force-input limitation matters.** The two anchor coordinates, rest length, stiffness, spring damping, pin flag and magnetic angular rate are zero throughout training. Their input weights were initialized to zero to avoid arbitrary responses to untrained channels. They stayed exactly zero. Erasing these fields on four sampled layouts of each relevant world changed no predicted value for any seed. The networks are structurally unable to condition on these new parameters after this training. This result describes extrapolation without experience of these mechanisms. It does not establish that recurrence cannot learn them. The peg field uses familiar contact laws and still defeated both approaches.
- Removing state feedback at inference reduced the rollout's source-world score from 0.7101 to 0.3621 on familiar goals and from 0.7216 to 0.5420 on new goals. The joint holdout went from 0.4506 to 0.4308. This intervention changes the input distribution of a trained model. The independently trained direct model is the fair comparison.
- The practical next experiment is an adaptation curve with matched support trajectories and a fresh disjoint test. Separate the peg routing problem from unknown forces. Compare a short physical demonstration against explicit force inputs under balanced exposure to varied constraints. The present result alone gives no evidence of universal physical generalization.

## Matched design

Each model has 67,106 parameters. A shared network processes directed object pairs, then pools messages per receiver. It uses relative position, body properties, the command recipient, scene parameters and the impulse time. A shared prefix head handles unforced motion before delayed actions. Both predict normalized changes in position, velocity, orientation and angular velocity at 20 times. Static objects and padding are fixed. The direct model predicts five four-sample blocks in parallel. The rollout feeds the last predicted physical state change of each object and the summed changes of other objects into the next query. It keeps the initial scene encoding and uses no teacher forcing. It does not recompute a full relation graph at every time step.

Each seed uses identical initial parameters and identical sampled training indices across the pair. Seeds 451–455. Each of 3,200 updates uses 32 draws per source environment with replacement, 192 paths total, from 768 layouts and 19,200 available paths. AdamW uses a cosine schedule from 0.0025 to 0.0001, weight decay 0.01 and gradient clipping at 1. The smooth L1 loss averages a dynamic-body term and a tracked-body term equally. No checkpoint or seed was discarded. Development center errors were used for reporting only.

| Cost per menu | Direct | Rollout |
|---|---:|---:|
| Linear multiply-accumulates | 25,016,832 | 25,016,832 |
| Median latency | 1.79 ms | 4.28 ms |
| Median of per-seed p90 latency | 2.98 ms | 5.13 ms |
| Extra peak PyTorch allocation | 2.28 MiB | 1.85 MiB |

Measured on an RTX 3050 Laptop GPU with PyTorch 2.6.0+cu124. Medians across five models, each with 20 warmups and 100 synchronized eager calls on one fixed eight-slot menu. Input features were already on device. The scene encoding was reused across 25 candidates. These timings exclude data transfer, physical-unit conversion and reward calculation. Equal linear operation counts still left the rollout 2.39 times slower.

## Verification and reproduction

Each saved checkpoint reproduced development predictions exactly after reload. Four test layouts per world were rechecked against the forecast archives after reload. The independent report check recomputed all per-seed task scores from archived action indices and true utilities. The interactive review uses seed 451 and layouts 0 and 1 in every world. The action choices match the archived indices.

Full forecasts are in `runs/transfer-paired-v1/direct` and `runs/transfer-paired-v1/rollout`. The compact choices archive has one truth array per environment with axes [layout, objective, goal, action], and integer selected actions [seed, layout, objective, goal] per method. The independent control has one seed. The objective order is place, rendezvous, handoff, clearance, depart.

Run with the locked source suite and local CUDA environment. Reusing the disclosed draw reproduces the experiment and does not constitute a new blind test.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'runs/transfer-paired-reproduction'
& $py -B -m afterimage_wm.train_transfer --out $out
& $py -B -m afterimage_wm.draw_transfer --out $out --seed 943923089
& $py -B -m afterimage_wm.forecast_transfer --out $out
& $py -B -m afterimage_wm.score_transfer --out $out
& $py -B -m unittest discover -s tests -p 'test_gate_transfer.py'
```
