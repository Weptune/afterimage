# Afterimage · Cascade v1

[Play six recorded pairs](replay.html) · [Audit by split](audit.json) · [Seeds and archive hashes](manifest.json) · [Previous one-puck comparison](../afterimage-wm-early-geometry/README.md)

## What the benchmark can tell us

The one-puck rollout beat the matched early-geometry direct predictor by three exits out of 1,536. That difference was inconclusive. Here a policy must send a cue through moving and stationary disks to put a target through a specified window. We can test whether feeding predicted states back into a shared dynamics model helps on unfamiliar combinations of familiar contacts. A direct model can learn the mapping too. This release contains simulation and fixed calculations only.

The strongest comparison is **three contacts with two previously unpaired long gaps**. The number of objects and menu stay within the training range. Compare four contacts separately to test extrapolation to an extra object. The longer gaps happen to be easier for the analytic rule, so raw differences between splits cannot establish a rollout advantage.

| Development slice | Families | No feasible aim / decisions | Random | Direct inverse geometry | Best available |
|---|---:|---:|---:|---:|---:|
| One contact | 64 | 9 / 512 | 24.5% | 97.1% | 97.1% |
| Two contacts | 64 | 77 / 512 | 20.7% | 83.6% | 83.6% |
| Three contacts, familiar spacing patterns | 128 | 242 / 1,024 | 17.7% | 65.9% | 72.7% |
| Three contacts, both gaps long | 128 | 182 / 1,024 | 15.5% | 73.9% | 78.8% |
| Four contacts, extra relay | 128 | 352 / 1,024 | 14.4% | 50.9% | 62.4% |

All percentages average three launch errors, including impossible decisions. The ceiling selects one nominal aim with hindsight before the execution error is drawn. A privileged direct rule takes exact starting XY, approximates the first disk's position at earliest contact, works backwards from the goal through contact normals and compensates for the first disk's transverse velocity. It never simulates a future. Its remaining error can reflect a poor timing approximation, discrete aim rounding and finite time. No claim that a stronger direct rule cannot close the gap is warranted.

## What changes under cover

1. Observe a 196 × 196 overhead RGB frame. All disks are initially stationary. The known goal is provided as XY in mm. The launch rail is fixed. The player adds cue and goal marks for readability.
2. An opaque shutter closes over the first two disks, or the sole target in the short control. A known lateral impulse sets the first disk's Y velocity. It drifts for 90 ms and is **still moving** at launch. The shutter has no physical effect. The generator checks exact RGB equality to the same scene with hidden objects removed at 0, 45 and 90 ms. No post-launch frames reach the planner.
3. Choose one of 33 cue heights from −32 through +32 mm at 2 mm spacing. The cue starts at X = −220 mm and moves right at 1,000 mm/s. Executions at −1, 0 and +1 mm from the chosen height count equally. Neighboring aims share executions, giving 67 distinct trajectories per setup.
4. A hit requires the orange center's first forward crossing of a plane 75 mm beyond its start to fall within ±15 mm of the requested Y by 1.1513 s after launch. Missing the plane always fails. Each trajectory is evaluated against both nonoverlapping goals.

Each family has two starts × two signed impulses × two goals. Only disk 2 moves between initial images for depths two through four. At depth three and above the first disk and target remain fixed. Disk 2 is the target at depth two. At depth one the sole disk changes. A decision exposes only its own start, command and requested goal. The hidden track tests use of earlier visual evidence and action-conditioned motion. A model with two frames can concatenate them directly. This does not require long-term recurrent memory.

## Shortcut and integrity checks

On the three-contact transfer slice, all 10,544 successful execution–goal labels followed cue → first → second → target in order. Success is determined solely by the crossing. Bypasses count, including one of 12,110 hits on ordinary three-contact development layouts. No families were dropped based on outcomes.

| Information removed, transfer slice | Pairs where both are solvable | Of these, no shared successful nominal aim | Best possible success without that information |
|---|---:|---:|---:|
| Initial middle-puck location | 330 / 512 | 330 | 50.0% |
| Setup impulse | 334 / 512 | 334 | 47.6% |
| Requested goal | 342 / 512 | 310 | 48.4% |

The bounds choose the best common aim for each pair in hindsight, averaging their utilities before maximizing. The geometry bound also applies to a last-frame-only policy with the kick and goal. These results establish that each input matters. They do not bound a direct predictor with all three inputs.

The first development pilot allowed physical bypasses. Restricting launch heights and increasing relay spacing reduced them. Overlapping goal windows then allowed 70.7% with the goal removed against 71.5% with hindsight on ordinary three-contact layouts. The locked build uses disjoint windows and narrower lateral scatter on a fresh seed. Use only `runs/cascade-v1-locked`. The earlier `runs/cascade-v1` is a discarded pilot.

The simulator uses smooth equal-mass disks on an unbounded plane, elastic impacts and linear drag of 2/s. It solves continuous collision times using transformed time, with no walls, spin, contact friction or camera noise. This differs from the previous MuJoCo apparatus. Counts cannot be compared directly to the original benchmark. The audit checks sampled nonpenetration and momentum with drag on every path. An independent real-time scalar solver verified event order, terminal positions, crossings and labels on 17,152 shots from 64 evenly sampled families. Eight focused tests cover analytic impacts, symmetry, isolated replay, visibility, splits and scoring.

## Locked comparison protocol for the next experiment

- **Question.** Does feedback of predicted states help choose actions on unseen combinations of contact distances? Use the same shared frozen visual front end and identical initial object information, commands, candidate menu and goals. Start with the separate exact-initial-XY track to isolate dynamics. A visual claim requires replication from RGB. The old DINO coordinate readout has not been validated on this camera or these colors.
- **Direct controls.** Include an action-conditioned direct utility head and a one-pass object interaction model predicting the entire trajectory in parallel. Give the latter the same trajectory, contact and outcome labels as the rollout and a comparable parameter budget. Let both cache scene features and evaluate all actions together. Use an object-count-independent architecture on both sides for the four-contact test.
- **Rollout.** Start from the same observations. Feed back predicted states at test time without corrections, oracle contacts or simulator calls. Match data, labeled time points, losses for the trajectory comparison, tuning budget, optimizer updates and five paired seeds. Report parameters, compute, full-menu latency and memory. Include a direct control matched for inference compute if repeated steps spend more. Select the strongest direct comparator on dev3 before the fresh evaluation.
- **Primary endpoint.** Mean robust success difference on fresh three-contact long–long families. Score paired policies on exactly the same decisions. Report regret to the best available aim, impossible counts, nominal success, mean squared utility error, disjoint-pair performance and paired differences for each seed. For each fixed pair the scorer uses 10,000 bootstrap draws of whole families. Aggregate across seeds by averaging paired differences within family before bootstrapping and also report seed variability. Never count siblings or neighboring executions as independent.
- **Decision rule.** Propose a useful win of at least 3 percentage points with the paired 95% interval above zero and positive gains in at least four of five seeds. Require improvement over the strongest matched direct control. Report the analytic baseline separately. A tie with it limits the practical case for learned planning in this known simulator. Compare gains on ordinary three-contact and four-contact sets, with the shutter open and with the first frame erased. A four-contact win alone could reflect handling variable object counts. A gain only over a final-label direct model could reflect supervision.
- **Holdout discipline.** All current splits have been audited and are for development. After freezing methods, thresholds and checkpoints, draw a fresh independent seed using the same generator and at least 512 long–long families. No final evaluation data has been generated. Keep split, evidence mode and sample order identical between methods.

## Data and reproduction

The locked build contains 864 independent families, 6,912 decisions and 231,552 distinct simulated shots. Training partitions contain 64, 96 and 192 families at depths 1, 2 and 3. Both individual gap lengths range from 84 to 106 mm. The combination of two gaps ≥95 mm is reserved for transfer at depth three. No depth-four layouts are in training. Initial image hashes must be unique across starts and splits.

`CascadeInputs(folder, mode)` in [data_cascade.py](../../../afterimage_wm/data_cascade.py) returns one decision at a time in family, start, kick, goal order. Modes are `hidden`, `last_only`, `visible` (shutter lifted before launch) and `geometry` (exact initial XY only, plus commands and goal). Archives separate public inputs, privileged initial geometry, uncovered controls and private outcomes. Keep truth and siblings outside the inference process. Hashes and mode checks catch accidental mixups. They cannot prevent a caller reading files deliberately.

In `truth.npz`, path shape is [family, 2, 2, 67, 16, bodies, 2]. Body zero is the cue. Times in `public.npz` are seconds from launch, spaced uniformly in transformed time. Contact IDs use −1 padding. Missing times and crossings are NaN. Success shape is [family, 2, 2, 2, 67]. Save finite expected utilities in [0, 1] with `inputs.save(path, rows)`, one row of 33 values per decision. Ties favor smaller absolute aim then lower Y.

Run from the repository root with NumPy. For a new build use an empty output path. The final command is for future forecast files.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'runs/cascade-reproduction'
& $py -B -m afterimage_wm.build_cascade --out $out
& $py -B -m afterimage_wm.audit_cascade --root $out
& $py -B -m afterimage_wm.view_cascade --root $out --out "$out/view"
& $py -B -m afterimage_wm.check_cascade --root $out
& $py -B -m unittest discover -s tests -p 'test_gate_cascade.py'
& $py -B -m afterimage_wm.score_cascade transfer3 direct.npz rollout.npz --root $out
```
