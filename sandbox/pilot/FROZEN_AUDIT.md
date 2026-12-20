# Why did geometry win the hard pilot?

**The strongest evidence points to how we pick the seven launches to simulate.** The trained model is particularly good at picking the first shot. The planner can then discard good nearby velocities and fill the remaining slots with much poorer ones. We reproduced the earlier gap, but the difference in final solve rate is small and uncertain. Both methods benefit from revisiting selection.

This is a frozen audit of the 7,962-parameter ball model. We ran no training, changed no production settings and used a SHA-256 check of the model before and after. The [results file](frozen-results.json) contains the model hash, test summaries, paired comparisons and candidate traces for every original hard-set disagreement.

## Follow the same shot through the planner

Both methods choose from the same 127 candidate velocities. Rapier verifies the original launch, seven changed launches and eight refinements for a total of 16 simulations. A solve requires hitting the target and avoiding the barrier throughout two seconds. The original cannot earn a solve. The first-choice counts below measure ranking quality. The app currently simulates the whole batch.

| Fresh layouts | Ranker | First choice works | Any of seven works | Solved after refinement |
|---|---|---:|---:|---:|
| Standard, 512 | Geometry | 327 | 501 | 508 |
| Standard, 512 | Neural | **469** | 500 | **509** |
| Hard, 512 | Geometry | 306 | **443** | **459** |
| Hard, 512 | Neural | **406** | 435 | 454 |

On the fresh hard set, the network alone got the first shot right on 106 layouts and geometry alone on six. By the end, geometry alone solved 11 and the network alone solved six. That final five-world lead is 0.98 percentage points with a two-sided exact paired sign-test p-value of 0.332. The original 90 vs 87 result similarly depended on four geometry-only wins and one neural-only win (p = 0.375). These comparisons do not establish general superiority or equivalence.

## What changed with the very same weights?

We replayed the full search, including downstream refinement, with the following changes to the selection step. Every row uses the same candidate bank and simulation budget for each layout.

| Selection rule | Hard geometry | Hard neural | Standard geometry | Standard neural |
|---|---:|---:|---:|---:|
| Current | 459 | 454 | 508 | 509 |
| Remove speed penalty | 461 | 458 | 507 | 509 |
| Keep distinct velocities even when close | 473 | 473 | 495 | 510 |
| Both changes | 474 | 477 | 510 | 510 |

- **Spacing has the clearest effect.** The shortlist first requires more than 1 m/s between velocity vectors, then relaxes the threshold only if slots remain empty. On narrow targets a small speed change can separate a hit and a miss. Keeping the seven highest-ranked distinct neural velocities recovered 19 hard layouts and lost zero (paired p = 0.0000038). Eight recoveries came in the first round and eleven needed refinement. Removing the same rule from geometry hurt standard-set solves, so a universal change deserves caution.
- **Speed is an objective competing with success.** The planner subtracts 0.003 times speed from both scores. This can outweigh a very low predicted success score. Removing only that term recovered five and lost one neural solve on the fresh hard set (p = 0.219). The two changes together recovered 23 and lost zero relative to the deployed neural method. The resulting 477 vs 474 matched comparison comes down to three layouts (p = 0.25).
- **Diversity depends on the metric.** Removing neural spacing reduced the median closest gap among seven launches from 1.06 to 0.26 m/s. The mean number of occupied half-meter 3D cells among successful final positions across the 16 simulations rose from 3.50 to 6.08 per hard layout. More successes create more chances to occupy cells. This is no guarantee of more distinct contact sequences.

### Four concrete geometry-only wins on the original hard set

| Seed | What went wrong | Frozen diagnostic |
|---|---|---|
| 90026 | Best valid shot ranked 54th. The model gave all three valid shots over 97% predicted barrier contact. | Removing the speed penalty raised the first valid shot to rank 2 and solved it. |
| 90028 | Best valid shot ranked 54th. Every valid shot had less than 6% predicted target contact. | Removing the penalty moved one valid shot to first. |
| 90076 | Six valid shots all received over 91% predicted barrier contact. The top three neural picks hit both objects. | Removing speed or spacing alone failed. Replacing the neural barrier term with the geometry check solved it. |
| 90093 | Valid shot 9 ranked third, but its velocity was only 0.41 m/s from failed shot 121. The other valid shot was 0.99 m/s away. | Removing spacing kept shot 9 and solved it. |

On seed 90014 neither initial bank contained a valid shot. Neural refinement found one on attempt 13. No single failure mode explains all the disagreements.

## Data, architecture and scale

**Data coverage is a credible contributor.** We found 160 training layouts with 48 launches each. Of the original 96 hard layouts, 91 exceeded the training range on at least one of five measurements (relative target height, target height and width, wall height and width). Only six standard layouts did. The network's mean squared probability errors for target and barrier contact rose from 0.011 and 0.023 on training shots to 0.020 and 0.053 on the 32 held-out validation layouts. Such a gap is consistent with limited generalization. It cannot isolate the effect of having more examples.

To separate geometry changes from launch generation we also used 256 new seeds, holding the standard initial velocities, bounds and refinement algorithm fixed across four variants. Later velocities respond to simulation results. The changed target includes both size and elevation. The changed barrier includes position and dimensions.

| Paired layout variant | Geometry first | Neural first | Geometry final | Neural final |
|---|---:|---:|---:|---:|
| Standard | 165 | 233 | 250 | 253 |
| Change target only | 152 | 135 | 231 | 230 |
| Change barrier only | 172 | 211 | 227 | 227 |
| Change both | 126 | 128 | 188 | 181 |

The target change eroded the first-shot advantage most. A narrower valid launch window and different scene distribution change together. Retaining the original launch bank intentionally removes the normal re-aiming step, so these totals should only be compared within this table. With both changes, removing neural spacing yielded 201 solves.

**The geometry rule has a strong prior here.** Of 679 valid bank shots on the original hard set, 677 also passed its direct ballistic clearance test. This measures coverage of successes, not precision. The model receives those same clearance and timing features. Its target and barrier outputs estimate separate events, which the planner combines as target probability times one minus barrier probability. Contacts can be dependent, especially after a bounce. The network never directly optimized the ranking of the best seven shots. Substituting a geometric target score gave 89/96 solves and substituting a geometric barrier score gave 90/96, versus 87/96 with both learned terms. These are exploratory checks. The trajectory head does not rank shots, so its visible path error does not directly explain the result.

**There is a genuine input limitation for imported scenes.** We inserted an extra fixed wall between the ball and the target on seed 80000. All 127 model inputs and outputs remained identical. Rapier changed the goal result on 24 shots. Both proposal methods receive only the named target, barrier and ball. The full simulator sees everything. Increasing hidden width cannot distinguish these paired scenes without extra input. The original benchmark had no unnamed wall, so this is a separate deployment issue.

**Model scale remains untested.** One frozen checkpoint cannot tell us what a wider network or different architecture would have learned. The current model already beats geometry on first-shot success on both fresh production-style splits. The evidence supports testing the selection logic before paying for larger training runs.

## Next decision

1. Test a fast mode that verifies the best neural proposal first and expands only if necessary. Keep requests for multiple diverse outcomes separate. Measure actual time to first verified solve, including inference and worker startup.
2. For a fixed 16-run budget, test ranking by predicted success first, choosing the cheapest verified solution afterward. Apply variety constraints to the displayed results. Evaluate against similarly adjusted geometry on new layouts.
3. Before a scale sweep, represent additional nearby colliders and test target hits, wall avoidance and the joint success event separately. For a later training study change coverage at fixed sample count, then volume at fixed coverage, then width at fixed data and architecture. Use multiple seeds, identical candidate banks and separate held-out scene families.

## Reproduction

From the sandbox directory with the existing Node dependencies and bundled weights, run the commands below. They use four local CPU workers for physics and never invoke the trainer.

```powershell
node pilot/audit.mjs
node pilot/audit-check.mjs
node pilot/audit-check.mjs --standard
node pilot/audit-summary.mjs
```

Outputs go into `test-output/frozen-audit`. The main audit simulates every candidate offline for diagnosis and keeps those labels out of the rankers. The second script evaluates only selected actions and caches identical calls across methods. Both check the deployed shortlist against [the actual implementation](../src/learned.js). The summary checks the original per-seed solve indices and success counts if the old benchmark logs exist. Cached training and validation error metrics use the previously saved `test-output/features.json` when present. The two-sided paired tests use the layout as the unit. Ablations are exploratory, with no multiple-testing adjustment. All layouts come from one procedural family. No results establish real-world accuracy, latency or generality across arbitrary imports.

