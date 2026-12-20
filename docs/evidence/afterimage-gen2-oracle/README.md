# Afterimage V2 · Choosing dynamics from a demonstration

**The most useful combination was analytic plus one residual model.** Across the previous 294 goals, choosing the lower demonstration error gave 227, 223 and 225 wins depending on the initialization, versus 219 analytic. On the primary 54 goals with both unfamiliar world families and unfamiliar physical laws, it gave 27, 27 and 26 wins versus 26 analytic. The evidence for improved planning on this harder subset is weak.

## How much is available?

All numbers below are solved paired goals. Fractions of a goal are averages over the three training seeds. A two-system comparison deploys just one learned checkpoint at a time. The seven-system pool is an exploratory upper bound on diversity and includes every training seed from both learned objectives.

| Pool alongside analytic | Goals | Analytic | Demo rule | Oracle, same system for both settings | Oracle, per demonstration |
|---|---:|---:|---:|---:|---:|
| One residual, both unseen | 54 | 26 | 26.67 | 29.67 | 29.67 |
| One counterfactual residual, both unseen | 54 | 26 | 25.33 | 29.33 | 29.33 |
| All six checkpoints, both unseen | 54 | 26 | 27 | 33 | 34 |
| One residual, all cases | 294 | 219 | 225 | 234.00 | 234.33 |
| One counterfactual residual, all cases | 294 | 219 | 222.33 | 233.00 | 233.67 |
| All six checkpoints, all cases | 294 | 219 | 228 | 246 | 247 |

The strict win condition requires different successful actions under both settings. A hindsight oracle knows the correct actions and can pick among the existing systems' top choices. It cannot generate a better action or average forecasts. The per-demonstration oracle may choose different systems on the two sides. The same-system oracle must use one system for the whole pair. Neither is usable at deployment.

The seven-system selector gained four goals and lost three on the primary test, so it captured 1 of 8 net possible gains. Twenty goals remain unsolved under every assignment. With one residual the average gain was 1.23 percentage points (95% layout interval −2.17 to +5.44). With one counterfactual residual it was −1.23 points (−6.99 to +4.40). With all seven systems it was +1.85 points (−7.27 to +11.67).

### Breakdown by environment

| Held out beyond layout | Goals | Analytic | Demo rule with one residual | Demo rule with one counterfactual residual | Demo rule with all seven | Seven-system oracle |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 94 | 93 | 93.33 | 92.33 | 93 | 94 |
| World family | 78 | 72 | 75.67 | 74.67 | 77 | 77 |
| Law | 68 | 28 | 29.33 | 30 | 31 | 42 |
| World family and law | 54 | 26 | 26.67 | 25.33 | 27 | 34 |

On new environments with familiar physics, the seven-system rule recovered all five extra wins with zero losses. On new laws in familiar families it recovered only three net wins out of 14 possible. On both unseen, per-law analytic → demo rule → oracle counts were 2 → 4 → 6 for buoyancy, 11 → 12 → 13 for magnet, 10 → 10 → 10 for speed governor and 3 → 1 → 5 for vortex. These slices are small, particularly vortex with five goals.

### Can demonstration error tell us when to switch?

The decision unit here is one side of a certified goal. Only cases with exactly one winning system are counted. Counts pool the three comparisons with analytic, so a request may occur up to three times. These are descriptive diagnostics, not independent trials.

| Pool and scope | Correct using replay error | Always analytic | Learned wins detected | Analytic wins protected | Balanced accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Residual, both unseen | 30/42 | 29/42 | 5/13 | 25/29 | 62.3% | 0.639 |
| Counterfactual, both unseen | 35/49 | 36/49 | 7/13 | 28/36 | 65.8% | 0.639 |
| Residual, all cases | 124/165 | 104/165 | 33/61 | 91/104 | 70.8% | 0.846 |
| Counterfactual, all cases | 114/157 | 100/157 | 28/57 | 86/100 | 67.6% | 0.791 |

The ranking score for ROC AUC is (analytic error − learned error) / (analytic error + learned error), with a small denominator floor. The actual switch rule uses the lower error and favors analytic on ties. On the primary test, even perfect knowledge of which system has the lowest average endpoint error over the eight actions would solve only 29/54 with the full pool. The action-success oracle solves 34/54. Overall trajectory accuracy and the decision needed to reach one goal are different objectives.

For the one-residual pool on both unseen, demo error selected the more accurate endpoint forecast on 279/393 comparisons with greater than a micrometer difference, versus 241/393 always analytic. Yet mean endpoint error moved only from 0.6914 to 0.6868 m. Near-ties can add many correct selections without much practical impact.

The fixed alternatives were secondary checks. Requiring a 20% reduction, scoring the driven object only, and scoring the last third of the replay gave 25, 27 and 25 wins respectively out of 54 with the full pool. No threshold or rule was optimized on these goals.

## Protocol and limitations

- [Frozen protocol](plan.json), [replay verification](replay.json) and [scores](results.json) use the [earlier residual study](../afterimage-gen2-residual/README.md). This is a retrospective analysis of the same procedural 40 layouts, 800 tracked clips and 294 certified goals. The benchmark categories and previous scores were already known. No optimization, new weights or changes to the simulator.
- On the RTX 3050 Laptop GPU, with Rapier on CPU, each original system inferred a program from the public 1.5-second demonstration using its existing seven-candidate selector. The selected program replayed the observed commands. All 5,600 internal choices matched the archived records. One complete eight-action forecast per layout and system was repeated, giving 280 exact matches. Checksums were checked for the weights, prior code, observation files and stored forecasts.
- The new selection rule compares these complete systems by mean Euclidean position error over all tracked bodies and all 18 demonstration frames. It sees no goal, other setting, future outcome or law identifier. Choices were saved before loading answers in the scoring pass. The fit is measured on the same clip each system used to infer its dynamics. This is an in-sample fit signal, not independent evidence about a new action.
- The original scorer independently enumerated 49 possible assignments per goal and reproduced the two oracle bounds and all four rules. Intervals use 5,000 resamples of whole layouts with paired settings and fixed seed averages kept together. The full-panel residual gain was +2.04 points (95% layout interval +0.22 to +4.04). These intervals omit training-seed uncertainty. No claims about end-to-end speed follow from offline routing.
- The next useful check would be a second, different calibration push on the same world, keeping the query actions hidden. Test whether predicting a genuinely new push identifies the better system before adding trained selection machinery. The original single-clip data cannot establish that.

## Reproduce without training

From the repository root, use the existing checkpoints and stored predictions. The first command replays observations. The others rescore stored errors and verify all assignments.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2_oracle.replay
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2_oracle.score
node afterimage_wm/gen2_oracle/verify.mjs
```

[Replay](../../../afterimage_wm/gen2_oracle/replay.py) · [Scoring](../../../afterimage_wm/gen2_oracle/score.py) · [Independent verification](../../../afterimage_wm/gen2_oracle/verify.mjs)
