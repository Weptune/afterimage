# Eight-run scaling pilot

**18 December 2026 · [Eight jobs completed and verified](RESULTS.md).** This guide describes the protocol frozen before fitting. [Preflight record](preflight.json) · [Study design](README.md) · [Run matrix](matrix.csv) · [Source generator](GENERATOR.md)

## What these eight runs can tell us

Can a transformer use three demonstrations to choose a better push in an unfamiliar physical world? Cross 104,808 and 4,862,376 parameters with 768 and 12,288 paired layouts and 3 and 12 source laws. This covers all eight combinations for seed 601 and panel 0. The small roster contains mass, viscous drag and restitution. Every comparison shares the same development cases and exposure budget.

The pilot can identify promising directions on this panel. Extra diversity also introduces relatives of both validation laws, constant wind and a linear spring. A diversity gain could reflect those specific additions. The rotated panels and additional seeds in the [96-run design](README.md) are needed to assess robustness. Reserve the four fresh test equations until selection is complete.

## Transfer validation

Each transfer draw has 256 pairs, with identical public inputs and goals within each pair. Each twin gets three demonstration clips and a distinct reset before the 25 candidate actions. The latent coefficient applies to all clips and queries for that twin. Every clip and candidate starts at time zero. The [development simulator](../../../afterimage_wm/scale_validation.py) uses seed 18122901 with separate law streams, unit mass, linear drag 0.48 per second and restitution 0.70.

| Equation | Two coefficient bands | Mean / p99 query difference at finer timestep | Maximum possible gain over blind |
|---|---|---|---:|
| Vertical acceleration h cos(2πt) | −2.7 to −1.7 and 1.7 to 2.7 | 0.094 / 1.138 mm | +0.04666 |
| Spring acceleration −h ‖r‖² r, r measured from center | 0.6 to 1.8 and 21 to 32 | 0.141 / 2.696 mm | +0.03955 |

The solver uses symmetric kicks and damped drift with 24 substeps per 50 ms frame. Both query paths and demonstrations passed a comparison against 96 substeps with mean below 1 mm and p99 below 5 mm. The largest individual query deviation was 6.37 mm on the spring. Across all pairs the smallest peak separation of the demonstrations was 15.7 cm. The separate source validation set has 768 pairs, 64 per law. All 2,560 development reset configurations were distinct across pairs and roles and absent from the training streams.

### Can evidence actually improve decisions?

The blind ceiling is the best single action for both twins given their two true reward tables. The informed ceiling allows a different optimal action per twin. Values below are realized utility minus the blind ceiling, averaged over pairs, five objectives and two goal sets. Zero matches a strong oracle constrained to a common action.

| Fixed control | Oscillating wind | Cubic spring |
|---|---:|---:|
| Nominal physics | −0.04373 | −0.04355 |
| Replay demonstrations | −0.37052 | −0.33858 |
| Legacy source estimator | −0.04373 | −0.06122 |
| Search 3 source laws | −0.07866 | −0.04882 |
| Search 12 source laws | −0.06209 | −0.02884 |
| Privileged search over both validation equations | **+0.04533** | **+0.03748** |

The searches minimize demonstration reconstruction error over six strengths per equation. The privileged control knows the two possible validation equations and their bands. It receives no row labels, coefficients or query outcomes. It recovers 97.2% and 94.8% of the available gain. Swapping twin demonstrations costs it 0.17719 and 0.14568 in utility. This checks task feasibility under known equations. Learned transfer remains unmeasured. A model can outperform every source control while still falling short of the blind ceiling.

## Inputs and supervision

The [tokenizer](../../../afterimage_wm/scale_tokens.py) builds 72 rows of 16 numbers. Columns 0–4 encode token type. Unused columns are zero. Positions use meters, times use seconds, and velocities and impulses are divided by three.

| Zero-based rows | Content |
|---|---|
| 0–59 | Three 20 Hz clips. Columns 5–6 hold displacement since demo reset, 7–8 finite-difference velocity, 9–10 demo impulse, 11 time, 12 clip index divided by two. |
| 60–64 | Disk and rails relative to the query start, with size in 7–8 and dynamic flag in 9. |
| 65 | Demo start minus query start in 5–6. |
| 66 | One candidate impulse in 9–10. Only this row changes between candidate requests. |
| 67–71 | Output block end times in 11. Each block predicts four successive XY positions. |

The forecaster never receives goals, twin indices, law names, coefficients or query answers. Training targets are four times the displacement from the query start. The loss is mean Smooth L1 with beta 0.10. Scoring converts FP32 predictions back to arena coordinates before evaluating objectives.

## Safe verification

From the repository root these commands only run tests, regenerate the forward-only report, and preview the jobs.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate_scale*.py' -v
.\.venv\Scripts\python.exe -B -m afterimage_wm.preflight_scale
.\.venv\Scripts\python.exe -B -m afterimage_wm.train_scale
```

The [preflight](../../../afterimage_wm/preflight_scale.py) builds all four banks, checks every scheduled row and action for both volumes, and scores the first, middle and last batches at both widths with gradients disabled. It evaluates all development candidates and checks in-memory weight and metric serialization once per width. Peak PyTorch allocation observed across the eight checks was 261.6 MiB on the RTX 3050 Laptop GPU. This excludes external CUDA allocations and training costs. Actual backward memory, update speed and optimizer restoration still need measurement when fitting is authorized.

## Running the protocol

Only adding `--train` to the preview command starts or resumes the [pilot](../../../afterimage_wm/train_scale.py). The default output directory is `runs/scale-pilot-v1`. Use `--out` for another drive if needed. Check [disk and GPU headroom](RESOURCES.md) before launching. Keep the same output directory to resume. Run one process at a time.

1. The runner checks source hashes, matrix, recipe, library versions and GPU against preflight. It verifies development fingerprints and each bank and initialization before fitting. Each width shares its initialization across data conditions.
2. Each run uses 4,800 updates with 4 × 32 examples per update, always preserving twins. That gives 614,400 trajectories, with 16 passes over the small bank and one over the large bank. The common recipe uses BF16 autocast and FP32 AdamW, 240 warm-up steps, cosine decay from 0.0003 to 0.00003 and gradient clipping at 1.
3. Resume checkpoints every 300 updates hold the active model, optimizer, step, elapsed fit time and metrics. Restarting replays the deterministic index stream to the next batch. Completed jobs are checked against saved hashes. Validation runs at steps 300, 1,200, 2,400 and 4,800. Only the last step supplies the primary result.
4. Each job keeps final weights, metrics and compact transfer action records. Inspect source errors by law and utility by exposure, then transfer gain above blind, matched minus swapped evidence, gap recovered and per-frame error. Positive gain **and** positive evidence sensitivity are the first checks for useful adaptation.
5. The [analysis](../../../afterimage_wm/analyze_scale.py) writes `effects.json` with three high-minus-low effects, three pairwise interactions and one three-way interaction. It resamples twin pairs within each law 10,000 times with the same indices across jobs. Simultaneous 95% intervals cover layout variation conditional on these runs and laws. `locked.json` records completion and prevents accidental reruns.
