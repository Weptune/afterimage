# Afterimage · Where the turning prediction breaks

[Original run](../afterimage-wm-hidden-first/README.md) · [Interventions](interventions.json) · [Strength sweep](strength.json) · [Local timings](cpu.json)

**The error starts in the first prediction block before any recurrent feedback.** The model retains some evidence about turn strength. The path it produces barely responds to that evidence. This is an exploratory analysis of a single held-out law and two related architectures. There was no training, fitted probe, checkpoint selection or test-time optimization.

## Change strength without changing direction

For each of 256 held-out layouts, keep the geometry, three commands, starting points and 25 query actions fixed. Simulate five strengths for each sign independently. For the 6,091 queries guaranteed to avoid the rails for 150 ms, measure sideways displacement projected onto the correct turning side. Average across the two signs and five seeds.

| Angular speed in rad/s | True mm | Direct mm | Rollout mm |
|---|---:|---:|---:|
| 2.000 | 36.23 | 22.44 | 19.48 |
| 2.425 | 43.77 | 22.93 | 19.58 |
| 2.850 | 51.23 | 24.05 | 20.31 |
| 3.275 | 58.58 | 24.77 | 20.48 |
| 3.700 | 65.82 | 24.30 | 19.45 |

The true change was +29.59 mm. Direct changed +1.86 mm and rollout −0.02 mm. Paired seed means ranged from −0.23 to +3.86 mm and −3.42 to +2.64 mm respectively. Only 17.8% and 16.3% of sweeps increased at every step. The flat average includes changes in both directions. The free-flight reference uses the same integrator on a unit launch scaled by speed, valid until contact.

### What the activations retain

For a fixed sign and nominal action bin, match the activation to the closest Euclidean candidate from a different layout. Match trial slots by command direction. Average over four predetermined offsets between layouts. No regression, learned distance or labeled probe was fitted. Each cell below gives weak-versus-strong accuracy, then exact five-way accuracy. Chance is 50% and 20% respectively.

| Stage | Direct | Rollout |
|---|---:|---:|
| Raw trial features | 98.7% / 45.8% | 98.7% / 45.8% |
| Per-trial embeddings | 97.7% / 44.4% | 98.2% / 46.0% |
| Action-weighted summary | 88.3% / 42.6% | 88.7% / 43.7% |
| Combined context | 79.4% / 34.9% | 79.8% / 35.0% |
| First four predicted XY samples | 70.8% / 31.8% | 71.4% / 31.0% |

Strength becomes harder to distinguish during aggregation. The remaining distinctions need not be used for the correct lateral motion. This metric is sensitive to geometry, representation scale and nuisance variation. It cannot quantify exactly how much information is irreversibly lost or assign the entire deficit to one layer.

## Causal checks on the original opposite-turn pairs

At 150 ms the true signed distance between opposite turns averaged 101.35 mm. The first 200 ms are emitted jointly. Predicted separation below measures the difference between the two queries projected onto the positive turn direction. Positive means the two predictions are ordered correctly on average.

| Intervention | Direct mm | Rollout mm |
|---|---:|---:|
| Unmodified | 47.63 | 40.04 |
| Give both twins identical combined context | 0 | 0 |
| Equalize only the mean of the three trial embeddings | 60.56 | 56.54 |
| Equalize only their action-weighted combination | −13.08 | −16.60 |
| Keep only the first 200 ms of features different | 17.05 | 13.82 |
| Keep only the later features different | 31.17 | 26.33 |
| Double the context difference around the twin midpoint | 98.81 | 79.82 |

The weighted stream drives the turn. The unweighted stream partially cancels it across all five seeds. These are interventions inside the network. They may create unfamiliar activations and require access to both worlds. Doubling the difference nearly fixes the direct model's average, yet its mean absolute lateral error only drops from 32.3 to 30.2 mm. This is not a usable correction. Even when both predictions turn the right way, rollout predicts 50.8 mm against 116.0 mm for those cases.

For the same 1,009 paired launches with no detected contact throughout the second, rollout predicted 67.8 mm of separation at one second against 738.2 mm in simulation. Feeding true XY displacement at every 200 ms boundary raised that to 105.5 mm. Disabling feedback yielded 42.0 mm. The oracle corrects only XY because the other four recurrent channels lack physical supervision. On all queries the oracle reduced mean position error from 269.6 to 251.2 mm. Feedback affects later accuracy but does not account for the original shortfall.

## Verification and deployment scope

The original public-input forward pass reproduced the archived predictions exactly for all ten checkpoints. The simplified single-dynamic-object trace differed by less than 0.0005 mm. Checkpoint hashes and network tensors were checked before and after inference. The two scripts use the existing local run under `runs/hidden-first-paired`.

```powershell
& .\.venv\Scripts\python.exe -B -m afterimage_wm.trace_turn
& .\.venv\Scripts\python.exe -B -m afterimage_wm.sweep_turn
```

A separate CPU smoke test on an AMD Ryzen 5 6600H used two PyTorch threads, seed 451, 20 warm-up calls and 256 single-layout calls. Each call converted exact simulator inputs and forecast 25 one-second paths with 20 samples. Median / 95th percentile times were 1.32 / 2.49 ms for direct, 2.05 / 3.66 ms for rollout and 0.41 / 0.63 ms for the fixed source-equation estimator. The timing excludes startup, tracking, UI and rendering. Each saved neural checkpoint is about 423 kB, excluding the runtime. These timings establish local feasibility only.
