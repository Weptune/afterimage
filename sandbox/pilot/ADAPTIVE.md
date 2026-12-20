# Adaptive search on 512 held-out layouts

**The hybrid improved on the old geometry search. The evidence for an additional neural advantage is strongest on the first shot.** With up to 16 futures, the hybrid solved every layout that full geometry solved plus 11 more. Giving geometry the same adaptive search closed 10 of those 11 solves in aggregate. The neural ranking helped most on the box layouts and hurt on the imported slide.

[Open the demo](http://127.0.0.1:4176/#adaptive) · [Summary with paired comparisons](adaptive-results.json) · [Individual observations](adaptive-records.csv)

## Success and search cost

A success requires a changed launch that strikes the target and avoids the named barrier for the entire simulation, followed by a matching replay. Each method has the same bounds and budget. The original consumes one slot and cannot count as a success. The verification replay is additional and included in elapsed times.

| Method | Solved / 512 | First changed launch solved | Mean futures checked | Mean warm engine ms | Median ms | p90 ms |
|---|---:|---:|---:|---:|---:|---:|
| Original geometry, Explore all | 487 (95.1%) | — | 16 | — | — | — |
| Adaptive geometry | 497 (97.1%) | 316 (61.7%) | 3.69 | 17.04 | 10.30 | 32.2 |
| Adaptive neural | 496 (96.9%) | 385 (75.2%) | 3.51 | 18.66 | 9.90 | 38.6 |
| Adaptive geometry + neural | 498 (97.3%) | 385 (75.2%) | 3.23 | 16.11 | 9.25 | 33.1 |

The hybrid gained 11 solves and lost zero against full geometry (paired exact two-sided sign test p = 0.00098). Against adaptive geometry it gained two and lost one (p = 1). It was faster on 302 layouts with mean paired difference −0.94 ms (95% bootstrap interval −1.72 to −0.10 ms). The 90th percentile was slightly slower. Ranking all 127 candidates with the frozen network cost 3.10 ms on average, versus 0.71 ms for geometry and 1.07 ms for the hybrid. Some ranking time overlaps simulation of the original.

| Layout family, 128 each | Full geometry solved | Adaptive geometry solved | Hybrid solved | First shot geometry / hybrid | Mean warm ms geometry / hybrid |
|---|---:|---:|---:|---:|---:|
| Standard | 125 | 127 | 127 | 63 / 112 | 7.76 / 6.30 |
| Taller walls, smaller targets | 115 | 120 | 120 | 86 / 103 | 8.79 / 8.26 |
| Three extra panels | 119 | 122 | 123 | 60 / 90 | 20.61 / 16.03 |
| Imported slide variants | 128 | 128 | 128 | 107 / 80 | 31.02 / 33.83 |

On the slide the hybrid required 3.16 futures on average versus 2.67 for adaptive geometry. Both ranking methods see the ball, gravity and boxes approximating the target and one barrier. They omit the rest of the scene. Rapier sees all colliders. The network predicts two seconds while the slide runs for four. These are plausible limitations. This test cannot isolate the cause of the reversal.

## Editor latency

We timed the actual editor in headless Chromium on the first 12 held-out layouts per family, 48 total. The timer starts at the search click after import and prompt entry. It ends when a verified replay enables applying the launch. This includes UI work, simulation, messaging and replay, excluding final display paint and playback. The optional forecast overlay was off. All four methods solved the same 46 layouts here.

| Method | New worker mean ms | New worker median ms | Reused worker mean ms | Reused worker median ms |
|---|---:|---:|---:|---:|
| Full geometry | 328.1 | 309.1 | — | — |
| Adaptive geometry | 158.6 | 143.8 | 58.8 | 48.9 |
| Adaptive neural | 171.0 | 151.3 | 65.4 | 45.5 |
| Adaptive geometry + neural | 148.7 | 134.5 | 53.8 | 44.2 |

The hybrid took 55% less time than full geometry with fresh workers and was faster in all 48 cases. Full search produces more options and sorts successful launches by speed. It creates up to four fresh workers per search. Find one uses a single worker and returns the first verified alternative. The difference includes the change in output, worker management and ranking policy.

Against adaptive geometry the hybrid's mean editor difference was −9.9 ms with a new worker (95% interval −29.2 to +6.5 ms) and −5.0 ms with a reused worker (−11.8 to +1.5 ms). Both intervals include zero. These measurements support offering Find one for interactive use. They give little reason to require neural inference on every scene.

## Protocol

- The model stayed frozen. SHA-256 of `src/shot-model.json` was `44d80a01bc2c1f29424959b087e06cd924cbde4f9bc0db29db2b6608f4e789dc`. The benchmark checks it at startup and when saving. Contact-only inference skips the trajectory outputs and reuses numeric buffers.
- Development used indices 0–127 per family. The final comparison used indices 200–327 at seed offsets 30000, 31000, 32000 and 33000. The two box families use two seconds. Clutter adds three panels and uses three seconds. Slide variants change obstacle placement, yaw, launch position, gravity and bounce on one shared imported asset. These are unseen layouts of one task. Transfer to unrelated imported worlds, object types and goals remains untested.
- Each ranker considers 127 candidate velocities. The hybrid reranks the top 16 geometric candidates with the network and alternates neural and geometric choices, skipping duplicates. Adaptive methods remove the speed penalty and minimum spacing used by full geometry. An unsuccessful first round of seven alternatives leads to two rounds of four proposals guided by the misses. Early stopping alone cannot improve solve rate for an identical sequence.
- Warm engine measurements use two passes with reversed layout and strategy order, averaged per layout. Engine timing includes scene snapshot creation, ranking, worker communication, physics and replay checks. The separate 512-layout full run supplies solve counts. Compare wall times to full geometry using the interleaved editor test. The editor and engine startup subsets reuse 48 layouts from the main set. Failed cases stay in all timing averages.
- Measurements used an AMD Ryzen 5 6600H and Chromium 145.0.7632.6 with SwiftShader. The model uses JavaScript and Rapier uses WebAssembly. Timing intervals resample paired layouts 5,000 times on this machine. These intervals omit between-machine and between-session variability. Comparisons are exploratory with no multiple-testing adjustment.

## Reproduce

From the sandbox directory with dependencies and Playwright Chromium installed, run these commands sequentially. No training is involved.

```sh
npm run build
node pilot/adaptive-bench.mjs
node pilot/adaptive-bench.mjs --ui
node pilot/adaptive-bench.mjs --full
node pilot/adaptive-summary.mjs
```

The script writes raw JSON, a summary and a CSV under `test-output/`. In the CSV, `full` is the separate full geometry run, `engine` is the adaptive engine and `ui` is the editor. `cold` means starting a new worker in an already loaded browser. `calls` includes the unchanged launch. For adaptive runs, a solved row with two calls means the first alternative succeeded. In the summary, the full method's first-shot count is unavailable because all 16 launches are always evaluated.

