# Afterimage B1.6 · Data-only training pilot

**The new data weakened the old shortcut. The planner still barely responds to the puck's position.** The small improvement in imagined shot success is consistent with moving toward a broadly useful default aim. The experiment does not establish better physical tracking. Keep the revised dataset for diagnosis.

![All geometry pairs and shot success](validation.png)

## Decisions on development layouts

| Dataset and input | Saved B1 | Pilot | Change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| B1.6 imagined | 30.2% | 37.0% | +6.8 | −2.1 to +16.1 |
| B1.6 observed | 30.7% | 32.8% | +2.1 | −3.1 to +7.8 |
| B1.5 imagined | 34.4% | 40.1% | +5.7 | −4.7 to +15.1 |
| B1.5 observed | 39.6% | 41.7% | +2.1 | −1.6 to +6.3 |

None of these intervals excludes zero. The B1.6 controls were 36.5% for always aiming at center, 48.4% for the hindsight ceiling with commands alone, 62.0% for the calibrated RGB rule and 86.5% for the simulator oracle. The new imagined policy gained one successful execution over always aiming at center across 64 decisions × 3 offsets. These are clustered outcomes.

| B1.6 stroke | B1 imagined | Pilot imagined | B1 observed | Pilot observed |
|---|---:|---:|---:|---:|
| Normal, 48 contexts | 35.4% | 47.9% | 41.0% | 43.8% |
| Short, 16 contexts | 14.6% | 4.2% | 0.0% | 0.0% |

Short strokes span four layouts. The apparent gain came from normal strokes.

## Which physical distinctions survived?

In B1.6 each pair has identical commands and a different initial puck position. The actual lateral position at the cut changed by **109.8 mm** on average. A contact-weighted estimate based on simulator outcomes has 6.1 mm mean error. A fixed estimate at center has 57.3 mm error.

| B1.6 metric | B1 imagined | Pilot imagined | B1 observed | Pilot observed |
|---|---:|---:|---:|---:|
| Contact center error | 55.3 mm | 57.0 mm | 74.2 mm | 57.3 mm |
| Mean absolute contact center shift | 0.83 mm | 0.66 mm | 2.25 mm | 0.13 mm |
| Changed aim after moving puck, out of 32 pairs | 5 | 15 | 0 | 8 |
| Both aims optimal when different aims required, out of 27 | 0 | 1 | 0 | 0 |
| Exit score orders changed outcomes correctly | 48.3% | 55.2% | 50.9% | 48.4% |
| Exit score change from geometry, percentage points | 1.80 | 0.87 | 2.31 | 0.12 |
| Exit score change from first push, percentage points | 80.36 | 0.21 | 2.90 | 0.12 |
| Balanced contact accuracy | 60.2% | 50.7% | 52.6% | 50.3% |
| Balanced exit accuracy | 62.6% | 50.0% | 56.4% | 50.0% |

There is a small directional signal in the imagined rankings on B1.6. It did not replicate on B1.5, where the pilot ordered only 46.8% of changed outcomes correctly. On B1.6, replaying the other starting position's choice reduced the pilot's imagined success by 0.5 points (interval −3.1 to +4.7) and observed success by 5.2 points (0.0 to +14.6). Different recommendations alone are insufficient evidence of useful geometry.

The pilot gave **zero** positive exit classifications at a 0.5 threshold across both development grids. Lower scores can still rank shots. The contact center is a proxy for the model's behavior. It cannot establish that the internal state has lost all position information.

### What changed inside the forecast?

On B1.5 imagined rollouts, swapping private slots between different pushes at the cut changed mean exit probabilities by 86.76 percentage points in B1 and 0.08 points in the pilot. The number of changed decisions fell from 64 to 5 out of 64. Swapping only geometry changed probabilities by 0.27 and 0.08 points respectively and changed 4 decisions for each model. The previous strong push dependence disappeared without a compensating increase in visual sensitivity. This test measures downstream use of the slots, not what can be decoded from them.

The separate 11-shot validation control compares the same head on real and predicted terminal features. It uses single executions without perturbations. At most 82.8% of contexts have a successful shot on this menu. The pilot head picked successful shots **73.4%** of the time given real endpoints, **35.9%** given imagined endpoints and **34.4%** after observing the first push. Balanced exit accuracy on real endpoints improved from 75.2% to 81.6%. Replacing the pilot head with the frozen visual probe on the main imagined planning grid gave 32.3%. This points to the forecast as a major bottleneck, although head calibration also matters.

### Can the model solve familiar layouts?

On the 64 training layouts, the new model achieved 28.6% imagined and 24.6% observed shot success. Always aiming at center achieved 33.5%. Across 106 pairs requiring different optimal aims, the pilot chose both correctly once in imagined mode and never in observed mode. The problem already appears on familiar layouts. These grid actions differ from the sampled training commands.

Training took 838 seconds on an RTX 3050 Laptop GPU. The 6,080 rollouts covered 2,488 of 2,816 distinct training trajectories. Original B1 repeatedly used 304. The new task is more diverse, and matching the compute budget means fewer repetitions per trajectory. This result cannot distinguish insufficient optimization from a limitation of the representation or objective.

## Recommended next experiment

First check whether this exact model can overfit a small, fixed set of matched layouts with the current losses. Track both-optimal choices, contact-center shifts and success against a center aim on the exact training shots. Include the same checks on held-out layouts. If even the tiny set fails, compare a single extra training objective that rewards ranking the correct geometry higher when the same action succeeds in only one scene. If the small set works, measure how coverage and repetition affect performance at fixed architecture before changing the writer. No further training was run.

## How the comparison was controlled

This is one fixed-budget pilot on two development sets. B1.6 validation is the primary comparison. B1.5 is the earlier development benchmark. Each has 16 independent layouts with two starting positions and two first pushes per layout. Neither set is an untouched test set. B1.6 validation informed the short-stroke design. The training layouts are a separate check on learning, using the dense evaluation menu rather than replaying the exact training shots.

- Both checkpoints use B1 `persistent_mem`, 5,515,386 parameters, 8 private slots, 32 active patches, frozen DINOv2-Small and seed 1729. The pilot started from the same random initialization procedure and B1 train-only visual probe. It did not continue training the old world model. The original model, loss function and weights are unchanged.
- Both runs used 4 × 5,772 one-step warmup transitions, then 20 × 29 AdamW updates. Each budget epoch samples 192 imagined and 112 observed trajectories, 304 total. The 6,080 presentations include repeats. B1's best validation checkpoint was its last epoch. The pilot's final epoch was fixed before evaluation. There was no B1.6 validation checkpoint selection.
- The larger dataset changes coverage, repeats per example and pairing. At each sampled layout two shots are shared across both starting positions and pushes. Each starting position and push has its own reference for its two shots. Half the time the sampler attempts to include one shot that succeeds somewhere in the four contexts. It keeps all-negative layouts. The trainer uses the original mean-action and home references, auxiliary reference loss, motion/reveal/delay losses, contact, exit, exit coordinates and router targets. No hidden-state labels, new modules or loss tuning. Batches vary with delay and the new grouping. This does not isolate the effect of any single data change.
- Imagined mode receives the starting frame and planned commands. Observed mode sees the first push through frame six. No future images are used in either planner. The separate real-endpoint control deliberately uses future access and cannot select actions in practice.

### Reading the measurements

The planner ranks 25 nominal aims by averaging predicted exit probabilities at the aim and ±5 mm execution offsets. The reported success is the mean **actual** exit frequency at the chosen aim, including impossible contexts. All models use the same 51 distinct offsets, center-first tie break, four reference histories and command sequences. The command ceiling allows the best hindsight selection shared by both initial positions for each first push. The RGB baseline knows the camera and apparatus calibration.

Each interval is a paired 95% percentile bootstrap with 10,000 draws over whole layouts. The intervals describe layout variation for this seed. The geometry replay gap subtracts success when reusing the recommendation from the other initial position at fixed commands. A larger positive gap means selecting the matching recommendation mattered. The ordering score asks which of two matched scenes received a higher exit score for a shot that worked in exactly one. Ties count half. The absolute score response includes all offsets. Balanced accuracy averages sensitivity and specificity at 0.5.

The contact center is the mean aim weighted by predicted contact probabilities across the 51 offsets. No decoding model is fitted. It is an indirect behavioral estimate of lateral position. Reach limits, clipping and low confidence can bias this estimate. The private-memory interventions on B1.5 transplant only the private slots at the second shot, with matching shot index and one factor changed. These interventions can create artificial states.

## Reproduce locally

Run from the repository root with the local B1 weights, frozen DINO source and weights, B1.5 development cache and diagnostics, and [B1.6 version 2 data](../afterimage-wm-gate-b16/README.md). The training command needs a fresh path. For evaluation alone set `$pilot` to the existing `runs/gate-b16-pilot` and skip training.

```powershell
$pilot = 'runs/gate-b16-pilot-replay'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate_b16*.py' -v
.\.venv\Scripts\python.exe -B -u -m afterimage_wm.train_gate_b16 --out $pilot
.\.venv\Scripts\python.exe -B -u -m afterimage_wm.eval_gate_b16 --pilot $pilot
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_gate_b16 --folder "$pilot/eval"
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_gate_b16 --folder "$pilot/eval"
```

[Metrics and choices](metrics.json) · [Training log](train.json) · [Hashes](forecasts.json) · [Forecast arrays](forecasts.zip) · [Local final weights](../../../runs/gate-b16-pilot/epoch_20.pt)
