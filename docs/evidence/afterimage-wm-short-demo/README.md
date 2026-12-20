# Afterimage · Three short demonstrations

[Compare the paths](review.html) · [Scores, intervals and errors](summary.json) · [Verification and field exclusion](checks.json) · [Trials and labels](trials.zip) · [Selected actions](choices.npz) · [Protocol and hashes](manifest.json) · [Blind forecast hashes](forecasts.json) · [Original frozen models](../afterimage-wm-transfer-first/README.md)

**Three demonstrations improved both systems. Combining the observed trajectories alone gave the strongest average decisions.** This experiment tested an external correction on the ten existing checkpoints. The networks have no input for past demonstrations. There were no optimizer steps, no new fitted parameters and no changes to checkpoint weights or buffers.

## Results

Utility is the mean simulator score from 0 to 1 for the action picked using each forecast. Each environment and each objective counts equally. Mean error averages Euclidean position errors over all candidates and all 20 time samples.

| Evidence | Direct utility | Rollout utility | Direct error (mm) | Rollout error (mm) |
|---|---:|---:|---:|---:|
| None | 0.3421 | 0.3414 | 376.6 | 368.3 |
| One matching trial | 0.3296 | 0.3326 | 420.9 | 395.6 |
| Three matching trials | 0.4244 | 0.4446 | 256.4 | 233.6 |
| Three mismatched trials | 0.3378 | 0.3404 | 424.6 | 413.6 |

| World | Direct, zero → three | Rollout, zero → three | Three trials alone | Independent motion | Best available |
|---|---:|---:|---:|---:|---:|
| Peg field | 0.274 → 0.280 | 0.259 → 0.278 | 0.270 | 0.308 | 0.685 |
| Spring tether | 0.402 → 0.434 | 0.406 → 0.460 | 0.491 | 0.495 | 0.815 |
| Pendulum | 0.436 → 0.518 | 0.437 → 0.522 | 0.546 | 0.554 | 0.830 |
| Magnetic field | 0.256 → 0.466 | 0.264 → 0.520 | 0.640 | 0.315 | 0.640 |
| **Average** | **0.342 → 0.424** | **0.341 → 0.445** | **0.487** | **0.418** | **0.743** |

- Three matching trials improved direct prediction by 0.0823 (paired 95% interval 0.0766–0.0881) and rollout by 0.1033 (0.0970–0.1094). The difference between those gains was 0.0210 (0.0168–0.0251), positive in all five pairs. The corrected rollout beat the corrected direct predictor by 0.0203 (0.0169–0.0235).
- The rollout scored 0.1043 higher with correct demonstrations than mismatched ones (0.0986–0.1100). This contrast is concentrated in field and tether. On the pendulum the wrong demonstrations still scored 0.504 versus 0.522 with the right ones. The controls change the physics by different amounts.
- Demonstrations alone reached 0.4868 utility with 162.9 mm mean position error. This beat the corrected rollout by 0.0421 (0.0376–0.0479). The same rule with mismatched clips scored 0.3524. A separate gravity-and-drag extrapolation scored 0.4180 with 600.3 mm error.
- Excluding the magnetic field after scoring left the rollout at 0.3671 → 0.4197 and direct at 0.3708 → 0.4107. Demonstrations alone scored 0.4356 and independent motion 0.4524. The corrected rollout still trailed demonstrations alone by 0.0159 (0.0089–0.0230). No method dominated all environments.

Intervals resample complete layouts 10,000 times within each fixed world after averaging the paired seed, objective and goal differences. They quantify layout uncertainty conditional on these checkpoints and environments. The demo-only and independent controls are deterministic. Repeating them for a paired comparison does not create independent seeds.

## What the models saw

The draw used 256 fresh layouts for each of four previously held-out environments. Each of 1,024 layouts supplied three separate one-second launches at 20 Hz from one demonstration start. The scored launch started at least 4 cm away, with 25 distinct candidate impulses. Both systems received identical exact positions, observed XY paths, commands and times. This is a reset between trials, not a continuous three-second video. No goals, rewards, velocities from future steps or contact labels were supplied to the forecasters. Recorded clips have no camera noise. The scene's anchor, stiffness, pin and field descriptors were masked. Ordinary gravity, damping and object geometry remained available.

Each query had two goal sets and all five original [objective functions](../afterimage-wm-transfer-suite/README.md). All 25,600 physical candidate paths were forecast before scoring the 10,240 decisions per method per seed. The one-trial condition always uses the first of the same three clips. The mismatched control replays exactly the same start and impulses with mirrored pegs, a different anchor and stiffness, a different valid pendulum pivot and length, or a reversed field. The alternate apparatus is not disclosed to the networks.

## How the correction works

The [fixed memory rule](../../../afterimage_wm/demo_memory.py) compares each network's expected path on a demonstrated action with the observed path. With one trial it adds that same time-indexed error to every candidate. With three, the demonstrated velocity changes form a triangle. Each candidate command can be written as a weighted sum of the three vertices with weights summing to one. Those same weights combine the three errors, which are added to the frozen query prediction. The correction is applied after prediction and never enters the recurrent state. A single observed error can harm unrelated actions. Only about 24% of the menu lies inside the triangle, so the rule frequently extrapolates with negative weights. Corrected paths need not satisfy the physical constraints.

The demo-only baseline uses the identical weights on observed displacements and adds the new starting position. The corrected model equals that baseline plus its own query prediction minus its weighted predictions for the demonstrations, accounting for the change in start. A worse result means that this extra model contribution hurt the average decision under this rule. It does not establish that a trained context mechanism would fail.

The magnetic field has a special property. At fixed time and field strength the [simulator](../../../afterimage_wm/suite_worlds.py) makes displacement linear in launch velocity, independent of starting position. Three noncollinear demonstrations therefore reconstruct every candidate to numerical precision. More observations of this kind cannot establish that the network learned to infer a new force. Peg collisions are discontinuous, and the same rule struggled there.

## Verification and reproduction

All ten models were in evaluation mode with gradients disabled. Parameter and buffer tensors were compared before and after inference, and the original checkpoint hashes were rechecked. Six focused tests passed. The scorer reproduced the original suite reward functions on every simulated query path. Independent indexing of the stored choices reproduced all seed scores. Replaying 288 sampled simulator trajectories reproduced the original XY samples exactly.

The local archives are in `runs/demo-memory-v1`. The interactive viewer shows the first two fresh layouts of each world for seed 451. Its errors are per action. Each button gives the actual utility of that method's preferred action. The compact trial archive includes private truth for verification. Only inputs and clips belong in the forecast process.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'runs/demo-memory-reproduction'
& $py -B -m afterimage_wm.build_demo --out $out
& $py -B -m afterimage_wm.forecast_demo --out $out
& $py -B -m afterimage_wm.score_demo --out $out
& $py -B -m unittest discover -s tests -p 'test_gate_demo_memory.py'
```
