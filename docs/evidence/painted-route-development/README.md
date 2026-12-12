# Remembering a repainted door

This is a development extension of the Afterimage paper. The five junction models were trained before this task was designed. The supervised stripe matcher and comparison heads were trained for this study. The original junction experiment remains the locked test.

## Reproduce

From the repository root, run with its CPU Python environment.

```powershell
python -m scripts.painted_route_study --out runs/painted-route --checkpoints runs/painted-route/checkpoints
python -m scripts.painted_encoder_transfer --out runs/painted-route
python -m scripts.report_painted_route --evidence runs/painted-route --paper paper
```

The first command needs no original model weights. The second expects the five local selective checkpoints at the paths recorded in `docs/confirmatory_r3_cd_manifest.json` and verifies their SHA-256 hashes before use. To reproduce the figure and table directly from the archived choices, run the last command with `--evidence docs/evidence/painted-route-development`.

## Units and results

The training set has 512 scenes starting at seed 4020000, with 84 possible stripe patterns. The evaluation has 192 scenes starting at 4030000 with the remaining 42 patterns. The same 384 identity choices recur in each appearance condition and across all methods. The unit for interval resampling is a scene. Five fits share their data and budget. The fitted results describe these runs on this renderer.

Each arm of `predictions.npz` can be reshaped to (192 scenes, 3 appearances, 2 revealed identities). Each entry in `encoder_predictions.npz` already has that shape. Conditions are stable, repainted, then repainted and partly covered. Values 0 and 1 refer to the earlier views in observation order. Status and cue counterfactuals share identity choices after pixel-descriptor invariance checks. There are 16 combinations per choice, so 6,144 route cases per appearance and fit. They reuse deterministic trajectories and are dependent measurements.

On partly covered signs, identity accuracy was 97.6% for the stripe matcher and 97.1% for explicit alignment. The paired estimate was +0.42 percentage points with a 95% interval from −1.09 to +1.98. The original encoder with a fitted comparison head scored 52.4% on full frames and 62.9% on enlarged signs. A random encoder with a fitted head reached 66.5% on enlarged signs. Stable colors are an easier control, with 97.8% for the full-frame frozen encoder and fitted head.

The supervised matcher completed 98.2% of the partly covered routes. A color-only rule completed 62.7%. The controller stops at the first collision. With the later visual cue suppressed, the learned matcher's completion falls to 49.4%. Steering is scripted. On this particular maze the exact relation between correct memory and reaching the exit is part of its design.

The [animated replay](route_replay.gif) is the first evaluation scene where the covered return of B is identified correctly by seed 1729 and assigned to A by mean color. It illustrates a disagreement. The population estimates include every evaluation scene.
