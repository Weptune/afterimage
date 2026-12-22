# Do more diverse launches solve more tasks?

[Explore by world and goal](diversity-results.html) · [Verified results](diversity-evaluation.json) · [Training history](diversity-training.json) · [Previous generator](generator.md)

## Result on the imported worlds

**The diversity penalty did not beat analytic intercepts.** The three methods using the frozen scorer all solved 621 trials. The unmodified intercepts had the highest observed throughput, although the timing difference was small relative to the uncertainty across worlds.

| Method | Solved / 828 | Success | Mean ms | Verified solves/s |
|---|---:|---:|---:|---:|
| Conventional guided physics | 567 | 68.48% | 53.86 | 12.71 |
| Guided, physical order | 597 | 72.10% | 55.50 | 12.99 |
| Intercepts, frozen scorer | 621 | 75.00% | 56.80 | 13.20 |
| Previous generator | 621 | 75.00% | 56.91 | 13.18 |
| Diversity-aware generator | 621 | 75.00% | 57.28 | 13.09 |

| Diversity-aware minus comparator | Paired gains / losses | Success, percentage points (95% interval) | Solves/s (95% interval) |
|---|---:|---:|---:|
| Intercepts | 13 / 13 | 0.00 (−1.21 to +1.33) | −0.11 (−0.42 to +0.19) |
| Previous generator | 8 / 8 | 0.00 (−1.21 to +1.21) | −0.08 (−0.32 to +0.21) |

The new model gained one solve on contact plus displacement, lost one on proximity and tied on contact versus raw intercepts. It finished ahead on three meshes, behind on five and tied on 15. By seed, its net changes were +1, −1 and 0. This is weak evidence for any systematic change in success or throughput.

## Where the tie came from

The shared first 18 launches solved 187 of 276 unique requests. The 89 remaining requests produced 267 trials across three seeds. The table shows how many of those trials had a verified solution by each check, counted cumulatively. It is an exploratory breakdown of the same runs. We only timed the full budget.

| Method | Check 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Intercepts | 10 | 30 | 44 | 52 | 60 |
| Previous generator | 21 | 37 | 47 | 57 | 60 |
| Diversity-aware generator | 16 | 34 | 50 | 56 | 60 |

The diversity-aware method often solved a task earlier, saving 20 native checks across the 828 trials versus unmodified intercepts. Inference and communication averaged 7.07 ms per call versus 5.78 ms for scoring the raw intercepts, across 267 calls each. The small reduction in simulations did not offset the added cost in this run.

## Did greater diversity help?

All 3,027 winners from 4,140 timed searches passed independent replay. Once timing was complete, we also simulated all 96 proposals per set on every remaining request. The table counts trials across seeds. The last two columns give mean nearest-neighbor distance in normalized command coordinates, using the same distance scale as the selection rule. Higher values mean less repetition.

| Method | At least one success in 96 | Solved in five | Missed despite a solution | Spacing in 96 | Spacing in five |
|---|---:|---:|---:|---:|---:|
| Intercepts | 117 | 60 | 57 | 0.0668 | 0.2431 |
| Previous generator | 122 | 60 | 62 | 0.0390 | 0.1380 |
| Diversity-aware generator | 118 | 60 | 58 | 0.0453 | 0.1587 |

The penalty increased mean nearest-neighbor distance by 16% across the full set and 15% on the shortlist compared with the previous generator. Raw intercepts still spanned a wider range. The new full sets contained passing actions on 11 trials where all raw intercepts failed, but the final five missed all 11. In the other direction, raw intercepts had solutions in 10 trials where the new full set had none and selected a winner on one of them.

All 13 gains over raw intercepts came on trials where both full sets had a solution. Twelve of the 13 losses did too. The strongest lead for a follow-up is to freeze all three proposal sources and test whether choosing five actions that cover different predicted outcomes helps. The 58 missed opportunities are an upper bound for perfect selection on these fixed sets. In a fair test, the selector would see only the existing probes and candidate features, with new placements reserved for evaluation.

## What changed

The [previous generator](../../../sandbox/pilot/transfer/generator_model.py) sometimes produced many successful variations on the same action without covering more requests. We added one term to its [training loss](../../../sandbox/pilot/transfer/generator_train.py). For each pair of distinct proposals in a set of 96, we compute a similarity of `exp(−d² / (2 × 0.16²))`. Here `d` is Euclidean distance in normalized speed, heading and lift, with heading multiplied by 1.7 as in the original matching loss. The penalty is 0.32 times the mean similarity. It discourages near duplicates during training and adds no inference steps. It does not directly optimize the final five selections.

We reused the same 1,553 procedural requests where the first 18 attempts failed. Of those, 1,241 had a successful example to imitate and 312 had none. All three runs started with the same seed-specific parent weights as in the prior experiment and a zero correction output. Only 17,155 parameters in the generator were trainable. The loader compares every frozen tensor with its original checkpoint. The audit also passes each generated set through the original scorer and checks for identical scores.

Each fit took 1,248 AdamW steps across 32 epochs. Training and validation proposal generation took 68.2 seconds total on the RTX 3050 laptop GPU. Peak PyTorch allocation was 50.3 MiB. These figures exclude offline labels, simulator validation and benchmark time.

## Validation and selection

At epochs 8, 16, 24 and 32 we verified the five selected actions on each of 340 procedural validation misses. Selection used most solved, then fewest checks, then earliest epoch. Only the selected weights entered the imported-world test.

| Seed | Intercepts | Previous generator | Diversity-aware | Selected epoch |
|---|---:|---:|---:|---:|
| 12071 | 151 | 192 | 182 | 24 |
| 22147 | 104 | 151 | 141 | 24 |
| 33113 | 148 | 186 | 176 | 32 |

The [procedural control](diversity-control.json) uses those same validation tasks. These results informed checkpoint selection, so the imported-world comparison carries more weight.

## Comparison protocol

We used fresh placements on 23 full triangle meshes held out from training and validation. These same assets appeared in previous studies. The [report](../../../sandbox/pilot/transfer/generator_report.py) checks that scene hashes differ from three earlier test panels. Each mesh has two placements, two target directions and three goals. The 276 unique requests repeat across three paired scorer seeds. Each task is a one-second ball launch in Rapier at 120 Hz, with contact, finishing within 0.65 m, or contact plus 0.6 m of target displacement as the goal. The target's own motion can contribute to displacement.

Each planner gets up to 23 native launches. Search stops at the first success, with a separate replay charged to that planner. Conventional guided physics adapts throughout. The four other methods share the same 11 guided launches and seven probes. The physical-order control tries guided refinements. The other three rank 96 [analytic intercepts](../../../sandbox/pilot/transfer/intercepts.mjs), either unchanged or corrected by one of the two generators. They use identical frozen scorer weights per seed and the same [selection rule](../../../sandbox/src/guided-proposals.js) with its existing distance bonus. Five native checks remain.

The [harness](../../../sandbox/pilot/transfer/guided.mjs) rotates method order. Timings begin with a prepared scene and warm models. They include generating actions, inference, transport to and from the local inference process, simulation and replay. Verified throughput divides total successes by total elapsed search time including failures. Model loading, scene initialization, rendering and the separate exhaustive audit are excluded. All intervals use 10,000 paired bootstrap draws of whole meshes, keeping seeds, placements and goals together. They capture variation across these worlds, with no adjustment for multiple comparisons.

## Reproduction

From `sandbox`, start with the [prior generator caches and checkpoints](generator.md#reproduction), including all three miss scorers.

1. `npm run train:diversity` trains and selects three checkpoints under `artifacts/diversity-generator`.
2. `npm run benchmark:diversity` runs the paired test, full audit, validation control and report. Add `-- --resume` to resume with unchanged code and weights.
3. `npm run check:diversity` replays the saved trials, checks the report and regenerates the viewer without repeating training or timed searches.
