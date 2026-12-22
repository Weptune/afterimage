# Do frozen scores make guided search faster?

**Retaining probe wins helped. The frozen network added no measurable throughput advantage over guided physics.** The default stays on guided physics. See the [results by world, objective and seed](guided.json), [original study](README.md) and [sandbox instructions](../../../sandbox/PLANNING.md).

## First verified solution on the RTX 3050 laptop

| Planner | Solved / 648 | Success | Mean time | Verified solves/s | Mean simulator calls including replay |
|---|---:|---:|---:|---:|---:|
| Proposal model, discard probes | 127 | 19.6% | 121.96 ms | 1.61 | 21.06 |
| Same model, keep probes | 317 | 48.9% | 83.44 ms | 5.86 | 14.38 |
| Guided physics | 444 | 68.5% | 56.21 ms | 12.19 | 13.71 |
| Guided candidates, physical order with diversity | 462 | 71.3% | 58.18 ms | 12.26 | 13.77 |
| Guided candidates, initial linear scoring | 465 | 71.8% | 58.68 ms | 12.23 | 13.75 |
| Guided candidates, frozen mixed scoring | 463 | 71.5% | 58.68 ms | 12.18 | 13.75 |

All 2,278 winning plans matched on independent native replay across 3,888 searches. Every method had up to 23 launches plus a successful replay. **Each timed search stopped at its first accepted action.** Times cover action generation, simulator calls, local model communication, ranking and replay. Failed searches count toward total wall time. A solve rate per second is total wins divided by total seconds. Setup, model startup, rendering and the independent audit are excluded. The earlier [full-budget study](results.html) ran through the budget after finding a win and used different placements. Compare methods within this table.

## What changed?

1. The corrected proposal planner checks the same launches as the discarded-probe version through its first valid probe. It gained 190 trials and lost none. Of 317 wins, 297 happened during probing. This avoided 297 calls to generate and rank 4,096 actions.
2. The three guided candidate variants try the first 11 conventional launches and then up to seven measurement probes. These solve 378 and 57 trials respectively before ranking. For the remaining 213 trials, the planner generates up to 96 distinct refinements around promising trajectories. All three variants use the same candidate bank and diversity rule. They change only the ordering used to select the last five checks.
3. The physical order solved another 27. The untrained linear score solved 30. The frozen score solved 28. Frozen scoring gained 10 trials and lost nine against physical order. It cost an average 5.16 ms per scoring call including local communication. There is little evidence the trained ranking function explains the improvement over plain guided search.

| Paired change | Success, percentage points (95% interval) | Solves per second (95% interval) |
|---|---:|---:|
| Keep vs discard probes | +29.32 (+18.21 to +41.20) | +4.26 (+1.91 to +9.49) |
| Physical order vs guided physics | +2.78 (+0.46 to +5.09) | +0.06 (−0.38 to +0.68) |
| Frozen vs guided physics | +2.93 (−0.31 to +5.71) | −0.01 (−0.67 to +0.69) |
| Frozen vs physical order | +0.15 (−2.32 to +2.16) | −0.08 (−0.62 to +0.33) |
| Frozen vs initial linear score | −0.31 (−1.23 to +0.62) | −0.05 (−0.27 to +0.12) |

## Scope and reproduction

The [benchmark](../../../sandbox/pilot/transfer/guided.mjs) verifies the geometry hashes of the 18 imported worlds held out of training in the original study. These assets have been evaluated before. It samples two fresh starts per mesh using the fixed `guided-imports-v1` placement seed with no outcome filtering. Both transverse motion directions and three objectives give 216 requests. One-second launches in Rapier use original triangle geometry at 120 Hz. Objectives are contact, finish near, and contact plus displacement. Displacement can include the target's own motion.

The existing mixed-source models use seeds 12071, 22147 and 33113. We checked checkpoint identities before and after timing. Deterministic baselines repeat for paired timing. These repetitions are dependent. The [analysis](../../../sandbox/pilot/transfer/guided_report.py) uses 10,000 paired bootstrap draws of 18 whole worlds and recomputes throughput in each draw. Intervals are descriptive, with no correction for multiple comparisons. The data cannot establish generalization to unseen asset collections, arbitrary mechanisms or articulated controls.

Run `npm run benchmark:guided` from `sandbox` with the original transfer assets, labels, checkpoints and evaluation summary. Use `-- --resume` only for an interrupted run with unchanged code. Run `npm run check:guided` to verify the local archive and recompute the report. Neither command fits weights. The browser option uses seed 12071 and reserves one extra slot within its displayed budget for the original launch.
