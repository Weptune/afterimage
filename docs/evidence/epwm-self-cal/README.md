# Learning about instruments and deciding when to stop

[Single paper](../../../paper/main.pdf) · [Prospective plan](../../SELF_CALIBRATING_EPWM_PLAN.md) · [Neural development history](DEV_HISTORY.md) · [Exact stopping plan](../../EPWM_REPAIR_STOPPING_PLAN.md)

These are development studies. No new protected data were opened. The visual board pool featured in the earlier ladder. Two neural design decisions followed examination of that pool. The last readout was selected on separate calibration-board episodes and evaluated once in its final configuration. This does not undo earlier contact.

| File | What it supports |
| --- | --- |
| [path1_online_cal.json](path1_online_cal.json) | 512 paired episodes and three frozen detectors per image condition, plus 256 paired 16-room sessions. |
| [path2_neural_epwm_val.json](path2_neural_epwm_val.json) | Final neural readout on the calibration-board split. |
| [path2_neural_epwm.json](path2_neural_epwm.json) | Final development evaluation of the 12 archived neural checkpoints, 256 paired episodes per condition and three fits per architecture. |
| [Earlier dynamic-slot evaluation](path2_dev_history_v2_dynamic_slots_pooled_readout.json) | Earlier iteration before the readout refit. Older checkpoint hashes are historical and refer to superseded files. |
| [repair_stopping.json](repair_stopping.json) | Exact risks for informed repair policies. The calculation uses the known map, a known repair question and the archived noisy channels. It involves no new test images. |

## Scope and findings

- Under unseen occlusion the adaptive score rose from 39.1% to 52.0% with 32 idle and 32 active working-fixture comparisons. The gain above the frozen adaptive policy is 12.9 points [6.3, 20.2], conditional on the three fitted detectors. Eight of each reached 50.4%. Eight idle alone reached 40.8% with an interval including zero for the gain. Active and idle outcomes were unlabelled, and the procedure supplied the average working-fixture change rate .6375 and assumed idle-to-acted null invariance. The reported skill omits the extra calibration charges. The action-only visual corruption broke the assumption, cutting skill from 37.5% to −6.8% for 32 of each. Jitter and illumination also reduced performance after the update. The implementation updates both distributions from the mixture when active data are provided. Wait-only updates the null distribution.
- The map tracker mixes a uniform prior into the carried mapping distribution at .05 per room. Wrong repairs after a silent remap fell from 27.2% to 12.1%, and net reward increased from .451 to .530. Paying once to recalibrate lifted mixed skill further but reduced reward to .527. Across 16 stable rooms, paying the initial .40 and requiring two checks per room yielded .644. Zero-sandbox carry improved mixed skill over resetting each room, while both spent .10 and deferred on every room. The old attached report referred to earlier pilot values.
- The structured button model uses a frozen detector score, an opaque action ID and calibration context. At inference it learns to predict consequences without a supplied map list or rate table. Training draws observations using the simulator and trains the forecast on detector-derived targets. The repair and restoration readouts use labels. The final model reached 64.3% on noisy stale-frame episodes, versus 36.5% GRU, 35.0% Transformer, and 67.6% or 68.5% for informed Bayesian references under estimated channels. The planned full-versus-no-context comparison also changes score augmentation. Its interval includes zero. The full model reuses calibration vectors for within-room updates. Neural transfer across rooms and learned silent-remap tracking remain open.
- At .05 per check the informed planner can earn .7293–.7294 by buying up to two checks for a known repair question. A committed schedule earns .7194 under the same channels. In the clean model the plan is to push the first candidate, repair the other if there is movement, and otherwise try the other candidate once before deferring. At an upfront .40 price a hypothetical perfect map clears .70 at 14 rooms for these channels. This is a reference case with a stable map and independent rooms, with no measurement of a deployable break-even. Geometry-free scalar response traces under the balanced target prior identify button functions only up to the swap of the two named candidates. The exact audit verifies the invariance of all rates and checks the equality of both target posteriors over varied histories.

## Reproduce without PyTorch

From the repository root with the existing NumPy environment.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_epwm
.\.venv-cpu\Scripts\python.exe -m scripts.epwm_repair_stopping
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_epwm
.\.venv-cpu\Scripts\python.exe paper/make_epwm_figures.py
.\.venv-cpu\Scripts\python.exe paper/make_epwm_repair_stopping.py
.\.venv-cpu\Scripts\python.exe paper/build.py
```

A fresh replay of validation from the 12 final checkpoints matched the stored metrics across all seven conditions. The EPWM checker covers archived aggregates and hashes. It does not rerun or independently rederive the neural evaluation. The repair checker reruns the full exact calculation, including the separate brute-force cross-check. The neural module can replay snapshots with `--eval-only --split=val` using the CUDA environment. Its default output path is the archived evidence directory. Redirect in a scratch copy to compare before replacing anything. The online calibration script likewise writes directly to its archive by default.
