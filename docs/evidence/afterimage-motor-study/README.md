# Can learned motor calibration beat conventional estimation?

**Neither learned variant beat the quick conventional estimator across accuracy, verified planning success and execution time on the RTX 3050 Laptop GPU.** The analytic V2 estimate had the lowest median and mean held-out trajectory errors. The conventional estimator solved the most goals and had the highest verified throughput.

[Protocol and limitations](PROTOCOL.md) · [Training histories](training.json) · [Raw plans and executions](evaluation.json) · [Paired results](summary.json) · [Six checkpoints](../../../artifacts/motor-study)

## Main test

There were 160 configurations, three paired model/planner seeds and two goals per configuration. Each method received one shared demonstration per configuration and five calibration replays per session. The metric is RMS center-of-mass error in a different motor sequence, summarized across configurations and seeds. Costs include calibration shared over two requests, native search and a single hidden execution for each submitted plan. Timings exclude startup and acquisition of the shared clip.

| Method | Median error | Mean error | Verified solves | Mean ms/request | Verified solves/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quick conventional | 6.59 mm | 30.49 mm | 573/960 (59.7%) | 23.27 | 25.65 |
| Analytic V2 | 6.36 mm | 18.69 mm | 560/960 (58.3%) | 25.50 | 22.87 |
| Learned residual | 9.18 mm | 23.90 mm | 524/960 (54.6%) | 33.80 | 16.15 |
| Learned without analytic estimate | 15.47 mm | 29.54 mm | 429/960 (44.7%) | 33.32 | 13.41 |

The residual model gained 57 solves and lost 106 relative to conventional estimation. Its paired success difference was −5.1 percentage points, with a descriptive 95% interval of −9.0 to −1.4 points across 56 geometry clusters. It took 10.53 ms more per request on average (9.81 to 11.29 ms). Mean prediction error was 6.59 mm lower, with an interval from 18.34 mm lower to 1.97 mm higher. The conventional mean was sensitive to large errors, including 1.02 m on a filtered-force sled. Median error instead favored conventional estimation over both learned variants.

| Held out from motor training | Conventional | Analytic V2 | Residual | Without estimate |
| --- | ---: | ---: | ---: | ---: |
| Actuator only | 231/384 | 221/384 | 216/384 | 182/384 |
| Family only | 166/288 | 169/288 | 151/288 | 125/288 |
| Both at once | 176/288 | 170/288 | 157/288 | 122/288 |

The residual model lost to conventional estimation on all three paired seeds, with 176, 171 and 177 solves versus 206, 176 and 191 out of 320 each. It did outperform conventional estimation on the spring pair (65 vs 57) and the suspended load (49 vs 45). These are exploratory family slices. The strongest regression came on the cart with an upright pole (86 vs 113). The learned residual had a slightly lower mean absolute log mass error, 0.144 versus 0.150, without a corresponding gain in planned motion.

Median calibration alone was 12.0, 15.8, 31.4 and 31.4 ms in table order. Median latency for the first request including full calibration was 24.1, 27.9, 44.1 and 44.1 ms. The two learned variants process nominal actuator telemetry and the neural encoder as well as the physical probes. The last row disables the analytic estimate but retains sensitivity features and the observability mask. It does not test inference from raw video or a purely neural simulator.

## Separate imported-world regression check

The same 30 Gymnasium variants from the previous study were also evaluated. They are kept separate because these XMLs and tasks were already examined in earlier design work.

| Method | Median error | Verified solves | Mean ms/request | Verified solves/s |
| --- | ---: | ---: | ---: | ---: |
| Quick conventional | 40.53 mm | 102/180 | 112.20 | 5.05 |
| Analytic V2 | 43.38 mm | 100/180 | 104.71 | 5.31 |
| Learned residual | 42.48 mm | 90/180 | 116.47 | 4.29 |
| Learned without analytic estimate | 40.92 mm | 88/180 | 120.87 | 4.04 |

Across both panels the independent checker replayed 3,870 submitted actions with zero maximum terminal position or velocity discrepancy. All 690 abstentions count as failures. One reference simulation was unstable on the first evaluation pass. The angular velocity servo gain and limit were corrected, all reference clips were checked, and every method was rerun on the revised panel with the original six selected checkpoints. See the [protocol](PROTOCOL.md) for details.

## Decision

Keep the existing planner unchanged. The learned model improved supervised mass estimates slightly while making action selection worse. A targeted follow-up should freeze these checkpoints and measure changes in candidate ranking on the same action bank, especially cart-pole failures. Before further scaling, establish whether the problem is a motion-sensitive estimation error, the global parameterization or the search objective. This comparison cannot establish that scaling works or fails.

## Reproduction

Use the [sandbox Python dependencies](../../../sandbox/requirements.txt) and CUDA PyTorch (tested with 2.6.0+cu124) in the root virtual environment. The three commands below are independent and run from `sandbox`.

- `npm run check:motor-study` checks selected weight hashes, recomputes prediction errors and independently replays saved schedules. This reads the saved evidence without retraining.
- `npm run benchmark:motor-study` reruns evaluation and rebuilds the summary. Matching checkpoints in `runs/motor-study` take precedence over the bundled study weights.
- `npm run train:motor-study` regenerates training and validation inputs and replaces the six local training runs. Follow it with the benchmark command to evaluate the new weights.

Training used the frozen V2 scene backbone, 1,536 demonstrations, 192 validation examples, 24 epochs per run, three seeds and paired initializations. The saved training runs took about 145 seconds combined, excluding input generation and frozen feature preparation. Peak PyTorch allocation was 65.1 MiB during training and 36.7 MiB during evaluation. Those figures exclude driver allocations and host-side MuJoCo work.
