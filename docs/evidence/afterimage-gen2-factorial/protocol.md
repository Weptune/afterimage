# How to reproduce the V2 factorial screen

[Locked pilot plan](plan.json) · [Generator and scoring definitions](../afterimage-gen2-data/README.md) · [Roster audit](audit.json) · [Training loop](../../../afterimage_wm/gen2_factorial/train.py) · [Independent verification](../../../afterimage_wm/gen2_factorial/verify.py)

## What changed

The experiment crosses four V2 widths with two data volumes and two physical diversity levels. Widths 128, 384, 768 and 1792 correspond to approximately 684K, 5.24M, 20.19M and 107.62M parameters. All four six-law groups are represented separately, while all 24 mechanisms form a single full bank. This gives 40 fitting runs for 16 cells. The four six-law rotations measure the influence of mechanism membership. They are not independent training seeds.

Each run sees the same 240 train meshes. For the low-volume condition, 4,800 clips are presented five times. For the high-volume condition, 24,000 clips are presented once, using five different sets of demonstration and query commands. Meshes, actor properties, sampled field probes and hidden strengths are unchanged across passes. A ten-pair update consists of 20 demonstrations in one world. The loader shuffles complete blocks and then rows within blocks. All widths and rosters use the same ordering for a given volume.

Every job uses seed 3181, 1,200 updates and the last iterate. This is a tenth of the full study's update budget. The budget controls exposure count, not FLOPs or convergence. The peak learning rate of 0.00015 is between the two previously tested rates. It is held fixed across widths. The optimizer is fused AdamW with weight decay 0.01, gradient norm clipped to 1 and a one-cycle schedule with 10% warmup. Absolute results are not directly comparable to the older width study.

The model is the existing V2 analytic prior plus a learned correction. The draft head stays frozen. Each clip is conditioned on its own observed trajectory, nominal replay and commands. The five losses supervise mass, friction and restitution, gravity, linear acceleration and torque. The actor receives the generated vector field targets. Other bodies have zero hidden field targets. The solver still handles contacts and scene systems. Query endpoints, goal labels and ranking losses are excluded from optimization.

## Execution

The GPU trains the networks and exports a physics program for each public observation. FP32 weights are updated using BF16 autocast, with FP32 attention calculations to work around the installed PyTorch version's mixed-precision softmax backward error under vmap. The first failed launch stopped before any optimizer step. Each width and bank uses CUDA graph replay with sampled gradient and loss parity checks for all five scene shapes before and after fitting. Validation and program export use FP32. All 120 validation layouts come from the corresponding training roster, so the raw validation losses across different rosters have different difficulty.

The CPU replays inferred programs in Rapier. Each system can choose its own program, the nominal world, four material hypotheses or a velocity hypothesis using only the calibration demonstration. The **residual** result includes this internal selector. The **hybrid** additionally chooses between the analytic and residual systems using the lower mean 3D replay error over all frames and moving bodies. Ties favor analytic. The score never uses a hindsight choice. Full trajectories and programs are kept under `runs/gen2-factorial-v1`. To stay within available disk space, the model weights are hashed before export and discarded after evaluation inputs have been processed. New requests require a rerun of the relevant fit.

## Transfer and uncertainty

The evaluation subset is the entire held-out single-law portion of the existing pilot, identified by 120 opaque public IDs before training. Each of six held-out mechanisms appears in ten layouts, split evenly between familiar and new environment families. The model sees a nominal world and a 1.5-second tracked demonstration. It receives no law names, twin IDs, test goals or target trajectories. Fresh final-test data remain untouched. This pilot measures transfer to mechanisms absent from fitting, with a development panel that the project has seen before.

There are 22 strict goals in unfamiliar families and 24 in familiar families. Strict success requires both settings of a pair to choose a successful action for the same target from eight alternatives. The winning sets are disjoint and certified at 120, 240 and 480 Hz. Bungee has no certified target on this panel. Endpoint error covers all 60 pairs, including bungee, and averages 3D distances for the driven body at 1.5 seconds across both settings and all actions. The stable endpoint metric restricts the actions to at most 10 cm of numerical drift. The displacement metric measures the error in how much the two endpoints differ as a vector, on informative actions only.

The analysis averages the four six-law forecasts' **scores** per pair, then weights each size, volume and diversity level equally. It never ensembles the predictions. This prevents the four six-law runs from receiving four times the weight of the full bank. Fractional wins represent averages over runs. Effects are matched differences between these averages. Each 95% interval uses 5,000 bootstrap draws of entire layouts with all six laws, both settings and all systems kept together. They quantify sensitivity to the observed layouts only. With five new layouts, one training seed and several exploratory comparisons, small leads are weak evidence.

## Commands

Run from the repository root. Use a fresh output workspace for a new experiment. On the existing workspace, generation resumes verified blocks, completed program exports are reused only when hashes match, and the scoring steps can be run independently. Start with the [generator's sample](../afterimage-gen2-data/README.md) and its pilot report.

```powershell
$py = '.\.venv\Scripts\python.exe'
$src = 'afterimage_wm/gen2_factorial'
foreach ($bank in '24-0','6-0','6-1','6-2','6-3') {
    $d,$p = $bank.Split('-')
    node sandbox/pilot/gen2-data/build.mjs --split valid --layouts 120 --d $d --p $p --workers 6
    node sandbox/pilot/gen2-data/build.mjs --split train --layouts 240 --passes 5 --d $d --p $p --workers 6
}
node sandbox/pilot/gen2-data/inventory.mjs --report docs/evidence/afterimage-gen2-factorial/inventory.json
node "$src/audit.mjs"
node "$src/panel.mjs"
& $py -B -u -m afterimage_wm.gen2_factorial.train
& $py -B -u -m afterimage_wm.gen2_factorial.forecast
node "$src/score.mjs"
& $py -B -m afterimage_wm.gen2_factorial.verify
& $py -B -m afterimage_wm.gen2_factorial.summarize
& $py -B -m afterimage_wm.gen2_factorial.sensitivity
& $py -B -m afterimage_wm.gen2_factorial.figure
```

During the recorded sweep, the forecast process used `--watch` to consume completed runs concurrently with training. Later data banks were generated while earlier ones trained. The timing column includes only the optimizer loop, excluding preparation, validation, program export and forecasting. The GPU reached its 87°C target and reported software thermal throttling. Timing is descriptive. The reported memory is peak PyTorch allocation including input buffers and checks, excluding driver overhead. Dataset generation and reporting do not require GPU inference.

