# Afterimage V2 on the RTX 3050 Laptop GPU

**40 of 40 runs completed.** The best evidence for transfer is concentrated in a few physical mechanisms. The full law set made the hybrid more accurate on bungee motion. Its small planning gain was mostly on magnetism. Increasing width to 107.62M or collecting five times as many pushes in the same worlds gave little consistent benefit.

[Protocol and reproduction](protocol.md) · [All 40 runs](runs.csv) · [Balanced results and intervals](summary.json) · [Leave-one-law-out analysis](sensitivity.json) · [Audit](audit.json) · [Independent checks](verification.json)

## What improved

The primary system uses the observed demonstration to choose between a training-free analytic forecast and V2's learned residual system. The **primary panel** contains the six held-out laws in five unfamiliar environment families. There are 30 matched pairs, including 22 certified planning goals. A paired solve requires the system to choose a successful action for both settings of a hidden law. The two settings require different actions. Endpoint error covers every action, including pairs with no reachable shared target.

| Hybrid comparison on unfamiliar families | Change in paired solves, percentage points | Reduction in endpoint error, cm |
|---|---:|---:|
| 24 laws vs 6 | +4.40 [−0.85, +9.66] | +5.89 [+1.79, +10.47] |
| 24,000 clips vs 4,800 | +1.28 [+0.27, +2.53] | +0.54 [−0.56, +1.64] |
| 5.24M vs 684K | +1.99 [0.00, +4.08] | +1.22 [−0.70, +4.11] |
| 20.19M vs 684K | +2.27 [0.00, +5.00] | +0.85 [−0.48, +2.62] |
| 107.62M vs 684K | +0.57 [−1.30, +2.81] | −0.70 [−3.30, +2.09] |
| Average hybrid vs analytic | +2.91 [−0.78, +8.38] | +7.40 [+0.30, +13.76] |

Brackets show 95% paired layout bootstrap intervals conditional on one seed. These intervals can be fragile with five layouts and multiple comparisons. The small gain from extra clips on new families amounts to about 0.28 more solved pairs out of 22 on average. Across all ten layouts the change was +0.95 points [−0.40, +2.04] and endpoint error increased by 0.23 cm.

![Paired comparisons across new and all environment families](effects.png)

## Why the averages need care

Across all ten layouts, increasing diversity reduced average hybrid endpoint error from **0.772 m to 0.705 m**. Restricting the analysis to timestep-stable actions retained a 5.65 cm improvement. A post-hoc analysis omitting one law at a time revealed how concentrated that effect was.

| Held-out law | Analytic endpoint error, m | Six-law hybrid, m | 24-law hybrid, m |
|---|---:|---:|---:|
| Bungee | 1.612 | 1.277 | 0.885 |
| Buoyancy | 0.711 | 0.697 | 0.684 |
| Speed governor | 0.411 | 0.384 | 0.396 |
| Magnetism | 0.379 | 0.399 | 0.382 |
| Speed-dependent lift | 0.614 | 0.618 | 0.613 |
| Vortex | 1.279 | 1.259 | 1.269 |

- **Bungee accounted for 96.4% of the total endpoint-error reduction** from added diversity. Removing bungee reduced the gain to 0.29 cm [−0.59, +1.20] across all layouts. On unfamiliar layouts alone the other five laws worsened by 0.10 cm. Bungee has zero certified planning targets. Its secondary nearest-action success improved from 12.1% to 37.5% across the seven eligible pairs.
- Six-law rotation membership mattered. Bungee error across the four groups was 1.608, 0.985, 0.907 and 1.606 m. The two groups with low errors contain tether and soft-wall effects, respectively. Both are plausible sources of transfer to a slack spring. Each group changes six effects together, so attributing the gain to those particular mechanisms requires a matched replacement experiment.
- **Magnetism accounted for most of the planning change.** Omitting it reduced the new-family diversity contrast from +4.40 to +0.18 percentage points. Across all families it went from +1.63 to −0.17 points.
- V2's residual system without the outer replay choice still improved endpoint accuracy by 4.76 cm [0.71, 7.04] on the five non-bungee laws as diversity increased. It remained behind analytic on those five by 4.37 cm on average across sizes, volumes and law counts. Its overall paired planning success fell from 44.2% to 42.9% with more laws. More accurate mean predictions can coexist with worse action choices.

## The 16 balanced cells

Each cell shows **paired planning success in percent / endpoint error in metres** for the primary panel. Six-law values average four rotations. The 24-law cells have one run each. All jobs used 1,200 updates with 20 clips each, 240 layouts and one initialization seed. A fivefold increase in clips changed the interventions on those same layouts.

| Width | 6 laws, 4,800 | 6 laws, 24,000 | 24 laws, 4,800 | 24 laws, 24,000 |
|---|---:|---:|---:|---:|
| 684K | 39.8 / 0.753 | 39.8 / 0.753 | 45.5 / 0.719 | 45.5 / 0.704 |
| 5.24M | 43.2 / 0.753 | 44.3 / 0.751 | 45.5 / 0.675 | 45.5 / 0.702 |
| 20.19M | 39.8 / 0.766 | 44.3 / 0.762 | 45.5 / 0.718 | 50.0 / 0.650 |
| 107.62M | 40.9 / 0.762 | 40.9 / 0.766 | 45.5 / 0.707 | 45.5 / 0.722 |

The analytic system solved 9/22 with 0.803 m endpoint error. The strongest balanced cell was 20.19M with 24 laws and 24,000 clips at 11/22. One individual six-law rotation at 5.24M solved 12/22. Reporting that rotation on its own would discard three equally important runs. Neither observation establishes a winner on fresh worlds.

## Size and local cost

Here the evaluation covers all six held-out laws in ten layouts, including familiar families. There are 60 pairs and 46 strict targets. Scores are balanced over volume and diversity. The last two columns measure training on the 4 GB RTX 3050 Laptop GPU, with concurrent generation, scoring and software thermal throttling during parts of the sweep.

| System | Paired planning | Endpoint error | Error excluding bungee | Mean loop time | Peak PyTorch allocation |
|---|---:|---:|---:|---:|---:|
| Analytic | 45.7% | 0.834 m | 0.679 m | — | — |
| 684K hybrid | 47.7% | 0.750 m | 0.665 m | 4.9 s | 114 MiB |
| 5.24M hybrid | 47.3% | 0.728 m | 0.675 m | 13.7 s | 190 MiB |
| 20.19M hybrid | 48.4% | 0.727 m | 0.670 m | 35.8 s | 394 MiB |
| 107.62M hybrid | 46.9% | 0.749 m | 0.671 m | 144.5 s | 1,695 MiB |

This was a short-budget screening experiment. The fixed learning rate and update count could disadvantage some widths. The panel has been used during development, and the fresh final-test split remains untouched. Model programs, forecasts and weight hashes were retained. Full weights were discarded because of disk capacity. The independent scorer checked 4,860 paired results. The CPU analytic reference differed from the earlier GPU reference by at most 0.132 mm over 960 endpoints, with identical strict solve totals.

## Next decision

Use 5.24M as a low-cost control and 20.19M as the larger comparator. For the next experiment, isolate spring-like effects with one-for-one replacements at a fixed mechanism count, add unfamiliar laws with qualifying planning goals, and inspect where replay selection rejects forecasts that would have ranked actions better. Repeat across fresh layouts and multiple seeds before investing in larger training runs.

