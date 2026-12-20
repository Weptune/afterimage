# Afterimage · Three controlled changes on layout 08

[Interactive shot comparison](compare.html) · [All local scores](summary.json) · [Setup](setup.json) · [New simulator outcomes](novel.json) · [Twelve histories](histories.zip) · [Development scores and state swaps](development.json)

**No method kept 4/4 on the common three shots and full eleven shots at updates 80, 85, 90, 95 and 100.** Two imagined fits solved both exact menus and scored 12/12 on all three transfer menus at update 100. In both cases the other execution of that same configuration fell short. Training the input projection and spatial attention produced the highest observed average on the new aims. The one-third rate produced the most checkpoints that solved both exact menus across the whole run.

![Final five checks for the four approaches](stability.png)

## Final checkpoint, chosen before scoring

The exact-menu columns count successful decisions out of four. Each transfer column counts successful executions out of 12. A model picks one of 25 aims for each of four situations, then faces −5, 0 and +5 mm execution offsets. The simulator must produce an exit on all three offsets for a robust decision. Three perturbations per aim are correlated.

| Run | 3 training shots | All 11 | Other 8 | Grid | Previous random | New random |
|---|---:|---:|---:|---:|---:|---:|
| Original 1 | 4 | 2 | 2 | 9 | 6 | 6 |
| Original 2 | 3 | 4 | 4 | 12 | 12 | 11 |
| One-third rate 1 | 3 | 3 | 4 | 9 | 9 | 9 |
| One-third rate 2 | 4 | 4 | 4 | 12 | 12 | 12 |
| Input + attention 1 | 4 | 4 | 4 | 12 | 12 | 12 |
| Input + attention 2 | 4 | 3 | 3 | 11 | 11 | 10 |
| Dynamics 1 | 1 | 2 | 2 | 5 | 8 | 3 |
| Dynamics 2 | 4 | 4 | 4 | 9 | 9 | 9 |
| Observed original | 2 | 2 | 2 | 6 | 6 | 6 |
| Observed one-third rate | 2 | 2 | 2 | 6 | 6 | 6 |
| Observed input + attention | 2 | 2 | 1 | 6 | 6 | 6 |
| Observed dynamics | 2 | 2 | 2 | 6 | 6 | 6 |

Imagined mode uses the starting image and proposed actions. Observed mode receives frames through the actual first push. Each observed checkpoint at update 100 chose the same new aim across pushes for a given starting position. The eight other actions were excluded from local fitting but appeared during parent training.

### What repeated in imagined mode?

| Approach | Checks solving 3 and 11 out of 40 | Final-window grid exits out of 120 | Final-window new exits out of 120 | Perfect new checkpoints out of 10 |
|---|---:|---:|---:|---:|
| Original | 3 | 82 | 83 | 3 |
| One-third rate | 15 | 99 | 99 | 3 |
| Input + attention | 6 | 102 | 101 | 4 |
| Dynamics | 7 | 86 | 81 | 2 |

The first count spans 20 post-update checks per imagined run. Grid and new-aim totals span the last five checkpoints per run. The same four situations recur, so none of these denominators represent independent sample sizes. Both lower-rate executions solved the two exact menus at steps 55, 65, 70, 75 and 80, then both missed one at 85 and 90. Selective training succeeded on both exact menus at 90–100 in run 1 and at 65–75 in run 2. There was no common winning step across those two runs. Switching to a convenient earlier checkpoint after seeing this pattern would bias the comparison.

The best local examples are [input + attention 1](../../../runs/gate-b16-joint-stability/select_imagined_1/step_100.pt) and [one-third rate 2](../../../runs/gate-b16-joint-stability/lower_imagined_2/step_100.pt). At the final check, input + attention 1 picked −51.09 and +6.10 mm at position A after pushes 1 and 2, and +6.10 and +87.24 mm at position B. The repeat failed to sustain the middle recommendation at position B after push 1. An image-based geometric rule obtained 12/12 on the grid and 10/12 on each random menu. It was evaluated using the original camera calibration and the initial image. A hindsight oracle missing the push is limited to 7/12 and one missing the position to 6/12 on each menu.

## Controls

We kept the model, frozen DINOv2 inputs, parent epoch 40 weights, three shared commands, ranking-only objective, home reference, seed 1729, two pushes averaged per update, FP32 rollout, 100 updates, fresh AdamW state, zero decay and gradient clipping at 1. The [original ranking runs](../afterimage-wm-joint-choice/README.md) provide the controls. Their saved weights were reevaluated and their grid outputs reproduced. No new training arm used the added choice penalty. We did not change the model structure, use a learning-rate schedule, or combine the approaches.

- **One-third rate** divides both original rates by three. The trunk uses 0.00003333… and the outcome head 0.00001. The hard patch selector receives no ranking gradient.
- **Input + attention** updates only the input linear projection plus the four spatial attention layers including pre-attention normalization, Q/K/V and output projections. This allows 1,153,280 of 5,515,386 parameters to update at 0.0001. Other layers remain frozen.
- **Dynamics** freezes both visual adapters, position embeddings, final normalization, patch selector and outcome classifier. The transformer, action encoder, memory writer, reader and initial slots can update at 0.0001, covering 4,559,109 parameters.

The repeated imagined fits share the same seed and data and measure numerical repeatability. The single observed fit per approach cannot establish variation across runs. At each retained checkpoint, the verifier compared the full state dictionary with the parent, checked frozen tensors and confirmed the original 11-shot predictions. All six retained checkpoints per model were reloaded. The 3-shot decision is also recorded on every update.

The new menu uses seed 81372 fixed in the training specification. It has 25 nominal aims, 75 unique commands, and at least 0.25 mm of separation from the 11 exact training commands and every offset in the two earlier transfer menus. Each simulator execution started from a reset. All 44 exact outcomes matched. The standard grid and new menu use the same planner over the corresponding three perturbations per aim. The previous random menu was evaluated only at update 100.

## Transfer beyond layout 08

We froze every final checkpoint and evaluated the same 25-aim grid on the 16 B1.6 development layouts. These layouts were outside the local training data. They have been used in previous evaluations, so this is a development comparison. No test split was opened. There are 64 decisions and three correlated execution offsets per decision. The best possible choice with hindsight would give 166/192 exits.

| Method | Imagined exits / 192 | Observed exits / 192 |
|---|---:|---:|
| Parent before local training | 66 | 67 |
| Original | 53, 54 | 57 |
| One-third rate | 49, 53 | 57 |
| Input + attention | 36, 52 | 49 |
| Dynamics | 51, 35 | 48 |
| Always center | 70 | 70 |
| Calibrated image and command rule | 119 | 119 |

The two columns repeat the same scores for rules that do not use the post-push frames. The two imagined scores per arm follow execution order. All twelve local fits scored below the corresponding parent and below aiming at center. The two locally perfect new runs scored 53/192 and 36/192. Among pairs requiring different optimal actions, no imagined fit solved more than 3 of 27 geometry pairs or 2 of 22 push pairs. The calibrated rule solved 11 and 6 respectively. The paired layout bootstrap intervals for the difference from the calibrated rule all lie below zero. These are descriptive comparisons on a small development sample.

## Direct intervention on the new random menu

In layout 08, we exchanged the state after the first push between imagined branches, keeping the initial position and prospective second shot matched. Each of the eight final imagined models had four decisions where its original picks differed between pushes. We replayed the original predictions before each comparison.

| State intervention | Picks matching opposite push / 32 | Original picks retained / 32 | Exits / 96 |
|---|---:|---:|---:|
| None | 0 | 32 | 72 |
| Swap spatial differences from the reference | 32 | 0 | 18 |
| Swap private memory slots | 0 | 32 | 72 |

All eight fits used the spatial state to distinguish the pushes in this test. One poor dynamics fit improved from 3 to 9 exits when the spatial state was swapped. Carrying information about a push can produce a systematically wrong choice. The slot experiment measures recommendations and does not establish that slots have zero effect on scores. We have not established which physical quantity the spatial state represents or whether this pathway works in other layouts.

## Reproduction

From the repository root, with the original B1.6 data, cached features, ranked parent, joint-choice controls, simulator and local GPU environment in place, use a fresh output folder. The fitting command runs nine new fits. Numerical variation is part of what this comparison measures.

```powershell
$out = 'runs/gate-b16-joint-stability-reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.fit_joint_stability --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.stability_menu --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_joint_stability --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.review_stability --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_joint_stability --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_joint_stability --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```

All 48 gate regression tests passed. The replay and evidence files above cover the recorded runs. Checkpoints remain in the local run folders.
