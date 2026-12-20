# Which physical mechanisms transfer in Afterimage?

**Soft wall and tether both transferred to a previously unseen bungee force. No swap demonstrated a reliable, broad improvement in magnetic dynamics.** The result supports a limited role for learning in Afterimage. A shared model can use a tracked example to improve forecasts when the training set contains related behavior. The current system still relies on a rigid-body solver, a known action interface and a specific scene representation.

[Study design and reproduction](protocol.md) · [First seed, 38 runs](runs3181.csv) · [Second seed, 8 runs](runs6287.csv) · [Full first-seed analysis](results3181.json) · [Repeat analysis](results6287.json) · [Verification](verified.json)

## Controlled comparison

The 5.24M and 20.19M V2 networks ran locally on the RTX 3050 Laptop GPU. Every model saw six variable mechanisms, 4,800 tracked clips, the same 240 layouts and 1,200 training steps. Five mechanisms were fixed. One candidate replaced friction variation in 400 primary and 80 secondary matched pairs. This isolates the effect of one replacement against a common background. It leaves interactions in the original 24-law model unresolved.

All 18 alternatives were screened at both widths. Both controls reproduced the earlier weight hashes. Four training sets were repeated at a second seed using a rule specified before scoring. The primary panel includes 30 fresh procedural layouts, half in unfamiliar families. The second seed uses those same layouts. The original ten layouts were reproduced and excluded from these headline numbers. The separate final test is untouched.

## Bungee

The simulator applies a restoring force only after the driven object travels more than 1.35 m horizontally from its start. Tether applies a restoring force immediately. Soft wall applies a one-sided restoring force after crossing a fixed x-coordinate. The latter shares the delayed onset of a restoring force. The results are consistent with learning that behavior, but do not identify the model's internal representation.

| Sixth law | 5.24M first / repeat error (m) | 20.19M first / repeat error (m) | Nearest-action pairs correct, first / repeat |
|---|---:|---:|---:|
| Friction control | 1.592 / 1.583 | 1.566 / 1.596 | 4.8% / 4.8% |
| Soft wall | 0.856 / 0.908 | 0.769 / 0.838 | **54.8% / 52.4%** |
| Tether | 0.877 / 0.861 | 0.973 / 0.967 | 38.1% / 33.3% |
| Spin brake | 1.556 / 1.586 | 1.565 / 1.582 | 4.8% / 4.8% |

Nearest-action performance averages the two widths. There were 21 eligible pairs and **zero strict bungee targets**. A correct nearest-action choice can still miss a target. The analytic baseline had 1.557 m mean endpoint error and 4.8% nearest-action success.

- Averaged over widths, soft wall reduced endpoint error by 0.767 m [0.564, 0.963] on the first seed and 0.716 m [0.539, 0.886] on the second. Tether reduced it by 0.654 m [0.497, 0.807] and 0.675 m [0.514, 0.833]. Brackets are paired 95% layout bootstrap intervals.
- The next largest first-seed reduction was only 0.020 m. The two large effects exceed the first-seed simultaneous bootstrap half-width of 0.202 m across the 18 swaps. Both also held on the 15 unseen-family layouts and on the timestep-stable subset.
- Soft wall improved mean endpoint error in 24 to 28 of the 30 fresh layouts per model and seed. Tether improved 25 to 27. Neither swap guarantees an accurate individual prediction.

## Magnetism

| Sixth law | Mean error in m, first / repeat | Mean paired solves out of 27, first / repeat |
|---|---:|---:|
| Friction control | 0.401 / 0.401 | 18.5 / 18.5 |
| Soft wall | 0.391 / 0.407 | 19 / 18 |
| Tether | 0.402 / 0.404 | 18.5 / 18.5 |
| Spin brake | 0.395 / 0.400 | 20 / 20 |

The standalone analytic baseline solved 18/27 with 0.393 m mean endpoint error. The hybrid chooses between analytic and residual forecasts by replaying the demonstration. Fractional successes are averages over the two model sizes.

Spin brake tied cross spring and shear on first-seed solves and won the endpoint-error tie-break. Its +5.56 percentage points versus control repeated, but the pointwise layout intervals were [0, 15.38] and [0, 12.50] points. Only slalom 11, traffic 14, pallet 37 and interceptor 38 changed solve status in any of the four comparisons. Its small endpoint gain nearly disappeared in the repeat. There is insufficient evidence that spin damping teaches the model magnetism. The residual system alone also showed instability. Tether moved from 11 to 17.5 solves against control in seed one, then from 13 to 12 in seed two.

![All single-law substitutions and selected repeats](swaps.png)

## How this maps to the product

| Capability | Current evidence | Remaining gap |
|---|---|---|
| Build and explore scenes locally | The [sandbox](../../../sandbox/README.md) supports imports, editing, trajectories, goal checks and launch search. | Its [learned shot scorer](../../../sandbox/src/learned.js) targets a narrow ball-launch task. The V2 test backend is separate. |
| Adapt from an observation | This experiment infers corrections from 1.5 seconds of linked positions and known impulses. | The [scene encoder](../../../afterimage_wm/gen2/scene.py) assumes explicit collision geometry and supported body types. All five [bundled examples](compatibility.json) have the editor floor enabled, which violates the first encoder guard. This is an input contract check only. |
| Explore alternative futures | A fitted dynamics program can be reused for eight actions here. Rapier handles contact and integration. | These measurements do not establish hundreds of learned futures at interactive latency or open-ended action planning. |
| Support arbitrary simulations | No such claim is supported. | Geometry does not specify custom scripts, fluids, deformable materials or agent rules. A general tool needs behavior inputs and a way to identify unsupported assumptions. |

**Recommended next milestone** — connect the editor to a retained local V2 checkpoint and run a blind end-to-end exercise on the five bundled examples plus independently authored imports. Preserve floors, transforms, joints and initial state. Check nominal playback against the editor before learning any correction. For supported worlds, use one observed intervention to predict withheld actions, search a user goal and compare the selected replay with the source simulator and a plain physics baseline. Measure success, error, time to first verified future, throughput and peak memory. Include examples with an unsupported rule and require an explicit limitation or request for another demonstration. A useful release should expose when the correction helps, when the reference solver is better and when the available information cannot determine the outcome.

Full weights were hashed and discarded to fit local storage. The exported programs can replay these observations. They are not a deployable checkpoint for new scenes.

