# Single-law substitution protocol

[Plan](plan.json) · [Generator](../../../afterimage_wm/gen2_swaps/prepare.mjs) · [Training and forecast adapter](../../../afterimage_wm/gen2_swaps/run.py) · [Offline scorer](../../../afterimage_wm/gen2_swaps/score.mjs) · [Analysis](../../../afterimage_wm/gen2_swaps/analyze.py) · [Independent verifier](../../../afterimage_wm/gen2_swaps/verify.py)

## Controlled treatment

The [preceding factorial screen](../afterimage-gen2-factorial/README.md) changed groups of six training laws at once. This comparison asks which individual mechanism helps in a fixed six-law curriculum. Gravity, bounce, mass, wind and linear drag always occupy the same slots. The sixth variable is friction in the control, or one of all 18 remaining fitting laws. A replacement removes variation in friction while leaving the world's nominal contact friction in place.

Every arm contains 240 training layouts from five families. Ten twin pairs per layout yield 4,800 clips. Each law is the primary intervention in 400 pairs and a shared secondary effect in 80 pairs. Each replacement changes precisely those 480 pairs, leaving 1,920 pairs unaffected. The generator stores sparse replacements, preserves the percentile within the new law's range, and re-simulates the demonstration, all eight query outcomes and force/torque labels. Timings, commands, meshes, nominal replays, state probes and all other law values stay fixed. Percentile matching does not imply equal physical severity.

Both existing V2 widths (384 and 768) use identical fitting schedules within seed, with 20 clips per update, five passes over the bank, 1,200 updates and peak learning rate 0.00015. The [previous trainer](../../../afterimage_wm/gen2_factorial/train.py) supplies initialization, optimizer, five physical losses, mixed precision, graph checks and final program export. The common 120-layout friction-bank validation is a wiring check only. The final iterate is always used. The first seed control must reproduce the previous weight and order hashes for both sizes.

The resulting contrast is the effect of replacing friction variation with one named mechanism **in this background**. It cannot establish whether a mechanism was necessary for the old 24-law model, quantify interactions between candidates or isolate the role of the five fixed laws.

## Transfer and scoring

The two evaluation laws are absent from every fitting arm. We reproduced the 20 earlier pilot pairs and their trajectory and scoring data, then added 60 pairs on 30 fresh layouts from the next three blocks of the pilot generator. Each fresh layout has one bungee and one magnetic pair. Fifteen layouts have familiar environment families and 15 are gate, cradle, pallet, interceptor or bridge. The prior ten layouts are excluded from the primary estimates. They are kept under `original` for historical checks. These are procedural rigid-body worlds imported via the OBJ path. They do not approximate all user scenes. The final test split is untouched.

The 160 public requests expose nominal geometry and physical settings, known actions and a 1.5-second tracked trajectory sampled at 12 Hz. Private answer shards are reserved for offline scoring. The learned system chooses among nominal, inferred and fixed analytic hypotheses by demonstration replay error. This is the **residual** metric. The **hybrid** adds the outer comparison with the standalone analytic estimator by the same demonstration error. A tie goes to analytic. All reported headline results use this hybrid, with scores averaged over the two widths, never an ensemble of forecasts.

- Endpoint error is mean driven-body 3D distance at 1.5 seconds over all eight actions, both settings and all layouts. Stable error includes actions with at most 10 cm drift over 120, 240 and 480 Hz.
- Magnetism has 27 strict fresh targets. A paired solve requires choosing a winning action under each setting for one common target. The acceptable action sets are disjoint and certified at all three rates.
- Bungee has no strict target on these layouts. The secondary metric uses 21 fresh pairs where the closest actions to a common point differ and are separated by a robust margin. Both choices must be correct. This does not measure successful target hits.

The first seed (3181) covers 19 arms and two widths. The [repeat rule](repeat.json) took the control, tether, soft wall, the best fresh error for each target, and the highest fresh magnetism solve rate with lower magnetism error as tie-break. Removing duplicates gave four arms at seed 6287. Initialization and row order change with the seed. Both seeds reuse the evaluation layouts. The repeat is an optimization sensitivity check and cannot undo selection on the evaluation panel.

Individual 95% intervals use 5,000 paired resamples of the 30 fresh layouts. All candidate rows, both widths and both sides of each pair stay together. For a conservative visual comparison across substitutions, the JSON also reports the 95th percentile of the largest absolute centered bootstrap deviation across candidates, separately for each metric and target. These exploratory estimates exclude uncertainty from additional seeds, new simulation families or different background laws. The five fixed laws and friction control were chosen before the screen. Separate results for each family group and each model width are provided in the JSON and CSV files.

## Reproduce

Start with the [factorial study's data and reports](../afterimage-gen2-factorial/protocol.md), including the original control hashes. Run from the repository root in the same environment. Use a fresh output directory for a clean rerun. In the recorded run, forecast workers consumed completed programs using `--watch` concurrently with GPU training. The commands below run them sequentially. All new files are separate from the original banks and checkpoints.

```powershell
$py = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force runs/gen2-swaps-v1 | Out-Null
node afterimage_wm/gen2_swaps/prepare.mjs
& $py -B -u -m afterimage_wm.gen2_swaps.run train
& $py -B -u -m afterimage_wm.gen2_swaps.run forecast
node afterimage_wm/gen2_swaps/score.mjs
& $py -B -m afterimage_wm.gen2_swaps.analyze
& $py -B -u -m afterimage_wm.gen2_swaps.run train --repeat
& $py -B -u -m afterimage_wm.gen2_swaps.run forecast --repeat
node afterimage_wm/gen2_swaps/score.mjs --repeat
& $py -B -m afterimage_wm.gen2_swaps.analyze --repeat
& $py -B -m afterimage_wm.gen2_swaps.verify --repeat
& $py -B -m afterimage_wm.gen2_swaps.figure
& $py -B -m afterimage_wm.gen2_swaps.compatibility
```

The local run directory contains program exports, forecasts and generated replacement rows. Each trial's JSON records source hashes, a weight digest and resource measurements. To fit available storage, full checkpoints are not retained. These exports are specific to the observed demonstrations. New demonstrations need a retained model or another training pass.

