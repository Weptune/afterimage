# Harder goal search with the frozen model

**Adaptive geometry solved 259 of 384 layouts. The hybrid solved 238.** The hybrid showed a measurable advantage on bank shots and a larger disadvantage on narrow openings. No training or model selection took place. The previous [adaptive benchmark](ADAPTIVE.md) used a different task distribution.

[Measurements and paired intervals](route-summary.json) · [Every timed run](route-records.csv) · [Feasibility and proposal checks](route-layouts.csv) · [Scene generator](routes.mjs)

## Play the three examples

Drop a file onto the [local sandbox](http://127.0.0.1:4176/) and press Play. Each file contains a verified launch derived from the scene geometry. The timed benchmark starts with zero velocity. To reproduce a search, reset, select Cue, zero its starting velocity, open **Explore futures**, enter the prompt and choose **Find one**. Select 16 futures and 2 seconds. Set horizontal speed to 4–16 m/s and heading to 0° ±40°. Use the vertical range below. Compare **Geometry + physics** and **Geometry + neural**.

| Example | Prompt | Vertical speed | Timed search on that layout |
|---|---|---|---|
| [Relay 61201](../examples/relay.afterimage) | Hit Goal via Relay | 0 to 0 m/s | Both solved |
| [Bank 62207](../examples/bank.afterimage) | Hit Goal without touching Barrier | 0 to 0 m/s | Hybrid only |
| [Window 63200](../examples/window.afterimage) | Hit Goal without touching Barrier | 0 to 9 m/s | Geometry only |

The examples illustrate different outcomes and were picked after scoring. The tables below include every layout.

## Search results

Both search methods share the same 127 proposed velocities, simulator, stopping rule and two refinement rounds. The cap includes the original, seven ranked alternatives and up to eight refinements. Verification adds one replay, included in timing. The hybrid applies the frozen 7,962-parameter network to the highest 16 geometric scores and interleaves its ordering with geometry. It sees the Cue, final target and optional barrier. Neither ranking function sees the relay ball, rail or lintel. The same physics solver evaluates all objects in both searches.

| Task | Geometry solves | Hybrid solves | Geometry only | Hybrid only | Mean engine ms, geometry / hybrid |
|---|---:|---:|---:|---:|---:|
| Relay | 103/128 | 108/128 | 9 | 14 | 33.56 / 29.56 |
| Bank | 40/128 | 51/128 | 1 | 12 | 51.20 / 47.81 |
| Window | 116/128 | 79/128 | 37 | 0 | 17.57 / 26.48 |
| **Overall** | **259/384** | **238/384** | **47** | **26** | **34.11 / 34.62** |

The hybrid lost 5.47 percentage points overall (exact paired two-sided p = 0.0186). In the bank family it gained 8.59 points (p = 0.0034) and saved 3.39 ms in the engine on average (paired 95% bootstrap interval 1.83–5.03 ms saved). The five-solve relay difference was inconclusive (p = 0.405). Overall engine time differed by +0.51 ms for hybrid (−0.86 to +1.78 ms). Average futures checked were 9.68 for geometry and 10.19 for hybrid. Failed searches are included.

## Editor timing

The first 32 layouts of each family were imported through the actual editor. We timed the search click to a verified replay ready to apply, including the best miss on failure. Fresh means a new worker within an already loaded editor. Warm means a repeated search reusing the worker. Import, typing, final paint and playback are excluded. Forecast lines were disabled. The 96 cases are a subset of the main 384. Editor success and attempt counts matched both engine passes exactly.

| Family | Geometry / hybrid solves | Fresh ms, geometry / hybrid | Warm ms, geometry / hybrid |
|---|---:|---:|---:|
| Relay | 27 / 27 | 170.5 / 169.5 | 83.4 / 80.2 |
| Bank | 6 / 10 | 237.9 / 241.6 | 159.6 / 135.5 |
| Window | 30 / 22 | 142.3 / 174.3 | 50.5 / 83.3 |
| **Overall** | **63 / 59** | **183.6 / 195.1** | **97.8 / 99.7** |

The hybrid's mean editor time difference was +11.55 ms with a fresh worker (95% interval +1.18 to +21.59) and +1.84 ms warm (−8.05 to +11.56). On the bank subset it saved 24.06 ms warm (8.94–40.10 ms saved). The fresh bank comparison was inconclusive. These are single-machine results.

## Where the search loses solutions

An offline diagnostic simulated the original proposal bank in geometric order until a solution or exhaustion. It also replayed each method's seven initial choices to check agreement with the timed runs. This work happened after timing. None of its answers were given to the planners.

| Layouts with a solution available | Any of 127 | Geometry's top 16 | First seven geometry | First seven hybrid |
|---|---:|---:|---:|---:|
| Relay | 128 | 86 | 28 | 52 |
| Bank | 115 | 22 | 16 | 21 |
| Window | 125 | 123 | 114 | 78 |
| All | 368 | 231 | 158 | 151 |

- **Banks** lose 93 solvable layouts between the full candidate bank and the top 16. Even a perfect reranker restricted to those 16 cannot recover them in the initial round. Refinement recovers some later. The measured gain does not establish that the network learned how to bounce off a rail it cannot see.
- **Windows** lose 36 initial-round solves when neural choices displace geometric ones. The opening is defined by both pieces of the wall. Both rankers omit the upper piece.
- **Relays** gain 24 initial solves from neural ordering. Geometry catches up on many in refinement. The new contact scorer distinguishes indirect hits, direct hits and misses. The network still predicts direct contact with the final box.

For a next experiment, keep geometry's leading direct launches and reserve a few slots for explicit bank and transfer candidates calculated from the actual objects. Evaluate the allocation on new seeds. The witness formulas here use known construction details and would be an unfair general-purpose baseline.

## Validation and limits

The layout seeds are 61200–61327, 62200–62327 and 63200–63327. Development fixtures used indices below 200. All 384 held-out layouts passed the same checks. Each had an in-bounds witness, a matching replay, a failing zero-velocity baseline and a failing rerun with the mechanism disabled. No layouts were discarded. Witnesses are separate from search inputs.

- **Relay** requires Cue to hit the initially stationary Relay, followed on a later physics tick by Relay hitting Goal. Direct Cue–Goal contact anywhere in the two seconds fails. Moving the relay away removes the transfer. The new prompt checks contact order, which alone cannot establish causality in arbitrary scenes with pre-existing motion.
- **Bank** uses a floor-level shot with a central obstacle spanning the full straight target cone. The replay must show rail contact and a reversal of transverse motion before hitting Goal. Removing the rail breaks the witness.
- **Window** requires a shot through a vertical slit. The replay must cross the wall plane inside the gap before the target. Lower barrier contact at any time fails, while lintel contact is allowed. Closing the gap breaks the witness.

All scenes are procedural rigid-body cases with a common orientation, chosen launch bounds and two-second horizon. They test new layouts of three specific tasks. The test cannot establish performance on arbitrary imported meshes or physical hardware. The benchmark used Chromium 145.0.7632.6 with SwiftShader on a Ryzen 5 6600H. The same JavaScript network and Rapier WebAssembly ran locally. Engine times average two passes with reversed layout and method order. Editor order alternates by layout. Timing intervals resample paired layouts 5,000 times. Family comparisons are exploratory without multiplicity adjustment.

## Reproduce

Run sequentially from the sandbox directory with dependencies and Playwright Chromium installed. The benchmark checks the frozen model SHA-256 before and during the run. The original and repeated engine results must match on solves, calls, velocities, route observations and checksums. The scripts write into `test-output/`.

```sh
npm run build
node pilot/route-check.mjs
node pilot/adaptive-bench.mjs --routes
node pilot/adaptive-bench.mjs --routes --ui
node pilot/route-coverage.mjs
node pilot/route-summary.mjs
```

In the records, times are milliseconds and contact ticks are at 120 Hz. The window's first tick marks the first 60 Hz frame after crossing. Velocities are for the selected solution or best miss. In the layout CSV, an initial attempt or rank of zero means none succeeded in that set. The witness columns are independent checks.

