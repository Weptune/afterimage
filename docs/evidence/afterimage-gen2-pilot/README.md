# Afterimage V2 · First controlled dynamics training run

**Keep the training-free V2 estimator for planning.** On the primary test with both the world family and physical effect excluded from fitting, it solved 30 of 46 paired goals. The learned alternative solved 16. Their endpoint errors were close. The predeclared criterion required improvement in both metrics and was missed.

## Results on fresh layouts

Each row compares the same seven-candidate selection procedure. Error is the driven object's mean endpoint distance in meters. A win requires success under both hidden settings of a goal.

| Held out from training | Pairs | Estimator error | Learned error | Estimator wins | Learned wins |
|---|---:|---:|---:|---:|---:|
| Layout only | 90 | 0.0517 | 0.1439 | 67/68 | 62/68 |
| World family | 90 | 0.0399 | 0.2656 | 54/56 | 37/56 |
| Law | 60 | 0.6472 | 0.6231 | 21/51 | 13/51 |
| **World family and law** | **60** | **0.6807** | **0.6855** | **30/46** | **16/46** |
| All | 300 | 0.2931 | 0.3846 | 172/221 | 128/221 |

On the primary test, the learned system gained 2 paired solves and lost 16. Its paired win rate was 30.4 percentage points lower (exploratory 95% interval −45.5 to −14.3). The error difference was +0.0048 m (−0.0325 to +0.0441). Across the whole panel the error difference was +0.0915 m (+0.0616 to +0.1236) and the win-rate difference was −19.9 points (−26.5 to −13.1).

### Where planning failed

| New effect in new world families | Estimator error | Learned error | Estimator wins | Learned wins |
|---|---:|---:|---:|---:|
| Vortex | 1.211 | 1.151 | 3/5 | 1/5 |
| Buoyancy | 0.783 | 0.789 | 4/13 | 2/13 |
| Magnet | 0.394 | 0.539 | 14/15 | 8/15 |
| Speed governor | 0.336 | 0.263 | 9/13 | 5/13 |

- **Decision sensitivity.** The learned selector picked the same action in both settings on 17/46 goals, versus 7/46 for the estimator. Such a choice always fails in this benchmark. Of 92 individual decisions the nearest winning action ranked first 57 times for the learned model and 76 for the estimator. Its average rank was 2.21 versus 1.39. Even checking the best two choices with an oracle would cover both settings for only 28 versus 36 goals. These rankings are exploratory diagnostics.
- **The clip matters.** Swapping twins reduced the learned selector from 128/221 to 0/221 and the estimator from 172/221 to 2/221. The learned selector used its predicted program directly in 57/120 requests on the primary test. Material probes won 36, nominal won 17 and the velocity candidate won 10. The full system's wins cannot all be attributed to neural prediction.
- **Motion quality.** On the primary test the learned selector slightly improved stable FDE (0.6681 vs 0.6815 m, 345/480 paired actions stable) and two-impulse FDE (0.6156 vs 0.6608 m). It worsened average path error (0.3550 vs 0.2949 m) and secondary-body ADE (0.0437 vs 0.0268 m). Direction agreement on informative cases fell to 81.8% from 93.6%.
- **Without selection**, the learned program cut primary FDE from 1.4633 to 0.7265 m, improving on all 15 layouts, yet paired wins fell from 25 to 14. The speed governor accounts for most of the mean error gain (3.4401 to 0.3463 m for one of four equally weighted laws). The existing selector already recovers much of this gain. Across all layouts, one-shot learned versus analytic gave 0.4340 vs 0.7490 m and 110 vs 139 paired wins.
- **Additional controls.** Without a clip the nominal solver scored 0/221 (0.8525 m). The earlier fixed grid scored 142/221 (0.3364 m). On the primary test these scored 0/46 (1.0121 m) and 18/46 (0.6606 m) respectively.

**Next controlled test.** Preserve the analytic program and learn a residual. Evaluate zero residual, parameter supervision alone, and additional supervision on the relative outcomes of alternative actions in the training families. Keep candidate count, integration, data and inference budget matched. Use fresh test instances and several training seeds. The present run establishes neither a model-size limit nor that this change will work.

## Performance on the RTX 3050 Laptop GPU

Training and validation during the 12 epochs took 84.2 s excluding generation, initial checks and setup. Peak PyTorch allocations were 42.5 MiB (50 MiB reserved) for training and 14.9 MiB (28 MiB reserved) for the paired inference process. CUDA context, system memory and renderer usage are outside those numbers.

| Method | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|
| Training-free estimator with selection | 105.0 | 82.4 | 305.5 |
| Learned with selection | 111.6 | 88.0 | 312.4 |
| Single analytic program | 56.8 | 43.7 | 177.6 |
| Single learned program | 67.4 | 51.1 | 202.0 |

Each sample covers a fresh calibration and eight forecasts on a cached scene. Timing includes nominal replay, GPU conditioning, process communication and CPU Rapier execution. The training-free arm uses the same V2 inference wrapper with zero neural corrections. A stripped analytic implementation could be faster. Scene installation averaged another 5.1 ms per layout for each arm. Methods were warmed up, rotated and reversed in order, with CUDA synchronization and separate workers. Disk logging, process startup, target scoring and rendering are excluded. On the primary panel the selector means were 135.9 ms and 145.6 ms respectively. These numbers measure the local hybrid backend.

## What changed

I trained the dynamics estimator of the [V2 prototype](../afterimage-gen2/README.md). The learned path infers global gravity and per-body mass, friction, restitution and a state-dependent acceleration and torque function from a single tracked demonstration. It has no ballistic prior. Rapier runs the predicted dynamics, including contacts and constraints, at 120 Hz. The GPU draft head stayed frozen and never pruned actions. This tests learned system identification and its effect on planning with a shared integrator. It does not establish the accuracy of neural contact integration.

- [Protocol](plan.json) and [training record](training.json) cover one initialization (3181), 12 epochs, 2,400 AdamW steps with a one-cycle schedule, peak learning rate 0.0004. Training used one layout and its 12 clips per step. Of 684,304 parameters, 628,970 were trainable. Each example saw one clip at inference. Parameter and force labels were available only for supervised fitting and validation. Validation selected epoch 12. The weighted objective fell from 1.093 to 0.194. This objective is separate from trajectory error. An initial fused-attention backward call failed before an optimizer step. The completed run used the PyTorch math attention kernel with batched versus individual forward checks.
- The five training families were chute, slalom, relay, spinner and traffic. The six effects were gravity, mass, friction, bounce, wind and drag. Each of 200 training and 25 validation layouts used the low and high settings of each effect. Field supervision used sampled positions and velocities. The only nonzero external acceleration targets were lateral wind and linear drag. Torque targets were zero. No held-out law formula was used by the neural predictor.
- The fresh test crossed ten families with ten effects, three layouts per family. Gate, cradle, pallet, interceptor and bridge were excluded from fitting, as were vortex, buoyancy, magnet and governor. Families and effect categories were known from earlier benchmark work. These are procedural meshes run through the importer, with linked body positions, known actions and explicit scene descriptions. Neither raw video nor arbitrary user scenes were evaluated.
- **Seed deviation.** The original block starting at 440420 failed the existing uniqueness assertion with 599 distinct observations out of 600. No results from that block were scored. The next non-overlapping block, 440423–440425, passed without changing the generator or filtering individual cases. The [comparison script](../../../sandbox/pilot/gen2-pilot/compare.mjs) verifies the earlier code lock, data hashes, roster and disjoint mesh hashes across this test and fitting data, and checks the test against earlier panels.
- Each method receives the same 1.5 seconds of positions at 12 Hz and a nominal replay. It predicts eight alternative actions, including three with a second impulse. That gives 4,800 trajectories per method. The forward runner uses the public requests only, records hashes and verifies the checkpoint is unchanged. Goals enter only when scoring saved forecasts.
- **Selector comparison** uses the same seven slots in each arm. They contain nominal, inferred program, two friction probes, two restitution probes and a velocity-dependent candidate derived from the inferred bias. Both the program and velocity candidate can change between arms. The lowest average demonstration error over all moving bodies wins. **Single-program comparison** disables selection in both arms. The analytic program derives a mass correction and acceleration from the first two position residuals. The neural program encodes the full clip. Additional untimed controls use nominal physics and the earlier 13-candidate fixed grid.
- Endpoint error (FDE) averages Euclidean distance in meters for the driven object at 1.5 seconds across all forecasts. The stable subset uses paired actions with at most 10 cm endpoint variation against 240 and 480 Hz. Secondary ADE averages frame errors for the other moving bodies where present. A pair receives a planning goal only if a common target requires different actions for the two settings and the winners are unambiguous at all three rates. Scoring chooses the action with the nearest predicted endpoint for each setting. A paired win requires both choices to work. Swapping the saved predictions exactly exchanges demonstrations because every other input is identical.
- Intervals are exploratory percentile intervals from 4,000 paired resamples of whole layouts, with effects, actions and twins kept together. They capture layout variation within one benchmark and one training run. They do not capture training-seed variability or establish generalization to other simulators.

## Reproduce locally

Use the repository root with the existing Python environment, sandbox dependencies and previous benchmark panels. Generated data and the checkpoint are local. The data and training commands refuse to overwrite the pilot. Run these steps only in a clean reproduction workspace. To rescore existing files, use just the last command.

```powershell
New-Item -ItemType Directory -Force runs/gen2-pilot-v1
node sandbox/pilot/gen2-pilot/data.mjs
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2_pilot.train
$env:DIVERSE_OUT = 'gen2-pilot-v1'
$env:DIVERSE_SEEDS = '3'
$env:DIVERSE_TEST_OFFSET = '440423'
node sandbox/pilot/diverse/build.mjs test
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2_pilot.evaluate
.\sandbox\pilot\gen2-pilot\score.ps1
```

[Generator](../../../sandbox/pilot/gen2-pilot/data.mjs) · [Training](../../../afterimage_wm/gen2_pilot/train.py) · [Inference](../../../afterimage_wm/gen2_pilot/evaluate.py) · [Metrics](results.json) · [Paired analysis](paired.json) · [Controls](controls.json) · [Timing](timing.json)
