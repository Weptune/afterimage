# Scene-aware launch search

**Use Scene-aware geometry for these three tasks.** With the same 16-future cap, it solved 384/384 original layouts and 186/192 fresh variants. The frozen network added no solves over that method. These tests measure specific rigid-body constructions, with known object poses and materials. They do not establish general-purpose planning in arbitrary imports.

[Bank shot](http://127.0.0.1:4176/#bank) · [Ball transfer](http://127.0.0.1:4176/#relay) · [Narrow opening](http://127.0.0.1:4176/#window) · [Raw timings](scene-records.csv) · [Paired comparisons](scene-summary.json)

The demos zero the example's saved velocity before launching the planner. Use **Compare original launch** to see the difference. For your own ball and fixed target, type a hit goal in **Explore futures**, select **Find one**, then choose **Scene-aware geometry** or **Scene-aware + neural**. Existing defaults are unchanged.

## Original benchmark

Each task has 128 layouts. Editor times use 32 per task. Counts include only successful changed launches. Futures include the original and exclude the verification replay.

| Method | Relay | Bank | Opening | Total | First shot | Futures | Engine ms | Fresh editor ms | Warm editor ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry | 103 | 40 | 116 | 259/384 | 33 | 9.68 | 41.1 | 209.5 | 102.9 |
| Hybrid | 108 | 51 | 79 | 238/384 | 34 | 10.19 | 41.9 | 207.0 | 109.5 |
| Scene-aware geometry | 128 | 128 | 128 | 384/384 | 384 | 2.00 | 11.1 | 130.6 | 37.8 |
| Scene-aware hybrid | 128 | 128 | 128 | 384/384 | 384 | 2.00 | 11.3 | 129.7 | 40.2 |

| Geometry → scene-aware geometry | Engine ms | Fresh editor ms | Warm editor ms |
|---|---:|---:|---:|
| Relay | 41.2 → 11.2 | 196.4 → 127.2 | 98.6 → 37.2 |
| Bank | 61.0 → 12.5 | 274.9 → 135.6 | 158.5 → 40.5 |
| Opening | 21.2 → 9.6 | 157.2 → 128.9 | 51.6 → 35.7 |

## New stress cases

Each task has 64 fresh layouts. Editor times use 16 per task. These are the same task types under additional variations.

| Method | Relay | Bank | Opening | Total | First shot | Futures | Engine ms | Fresh editor ms | Warm editor ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry | 57 | 19 | 55 | 131/192 | 17 | 9.88 | 42.0 | 184.5 | 96.7 |
| Hybrid | 55 | 21 | 39 | 115/192 | 20 | 10.31 | 41.7 | 186.4 | 97.1 |
| Scene-aware geometry | 64 | 62 | 60 | 186/192 | 183 | 2.49 | 12.4 | 131.8 | 46.1 |
| Scene-aware hybrid | 64 | 62 | 58 | 184/192 | 183 | 2.60 | 12.9 | 138.5 | 48.2 |

| Geometry → scene-aware geometry | Engine ms | Fresh editor ms | Warm editor ms |
|---|---:|---:|---:|
| Relay | 39.2 → 11.2 | 174.9 → 120.2 | 97.2 → 40.7 |
| Bank | 66.5 → 14.9 | 243.2 → 148.2 | 145.5 → 59.4 |
| Opening | 20.2 → 11.3 | 135.4 → 127.0 | 47.3 → 38.3 |

## What drove the gain

The original set is now saturated. Both scene-aware methods solved every original layout using the same first proposal. Adaptive geometry gained 125 solves by adding scene proposals. Its warm editor time fell 63% on average, a saving of 65.1 ms (95% paired interval 54.5–75.9 ms). On the 63 editor cases that both geometry methods solved, the saving was 31.5 ms. The engine figures use newly paired baseline timings from this run.

On the new cases, scene-aware geometry gained 55 solves and lost none relative to geometry. It cut mean warm editor time by 50.5 ms (95% interval 37.0–64.9 ms). The new hybrid gained 69 solves over the old hybrid. Against scene-aware geometry it lost two and gained zero. That small difference is inconclusive. Both versions solved 183 fresh cases on the first proposal. A neural fallback can only affect later choices in this design.

[Independent replays](scene-verified.json) reproduced every accepted scene-aware velocity and checksum. Repeating the same velocities with the relay or rail moved away or the opening closed caused every previously successful shot to fail. These checks reuse the same simulator. They establish dependence on those objects inside the simulated scene.

All four methods missed six fresh layouts. The scene proposal generator returned no path on those layouts. A [separate larger search](scene-misses.json) found a replay-verified solution to each one. The remaining errors are two angled banks and four displaced openings. No extra attempts were credited to the timed experiment. The next useful test would target clearance around corners and near-edge impacts with fresh shapes and layouts.

## How the proposals work

[Scene generator](../src/scene-shots.js) · [Ranking integration](../src/learned.js) · [Fresh cases](scene-cases.mjs) · [Original benchmark](ROUTES.md)

The two scene-aware methods reserve up to three of the seven initial alternative launches for calculated paths. Both still generate and rank the usual 127 cheap proposals for fallback, so the geometric computations are additional CPU work. They displace lower-priority launches within the same simulation budget. The hybrid still runs its frozen network on the 16 highest-ranked geometric options. It has no veto over a scene proposal. Any gain on a first scene proposal is attributable to the geometric calculation. When no path qualifies, the method reproduces its previous ranking.

- **Transfer between balls.** Aim at the center position the cue ball must reach to push a stationary second ball toward the target. Calculate the horizontal contact distance from both radii. Estimate speed from the impact direction, masses, restitution and remaining travel. This approximates a level shot.
- **Bank shot.** Check finite faces of upright box colliders. Reflect a virtual target across a face offset by the cue radius and adjust the reflection for restitution. Discard hits beyond the face and paths blocked on the way in or out. Try different speeds for the remaining route.
- **Opening.** Intersect the horizontal path with boxes expanded by the cue radius. Along a ballistic flight, height at any given fraction of the path varies linearly with squared flight time. Remove flight times that could collide with each box. Sample the remaining intervals subject to the launch bounds. The conservative clearance calculation can reject feasible shots.

This is hand-designed geometry for particular contact types. It assumes an upright box for a wall, a grounded launch for banks and transfers, and constant downward gravity for an arc. The proposals cannot model arbitrary mesh surfaces, several chained rebounds or a moving relay. Imported meshes using box colliders can participate. Rapier still includes the whole scene. Eligibility rules for the existing direct rankers still apply.

## Test design

- **Original** uses exactly the previous 384 layouts, 128 per task, indices 200–327. The mechanism types and fixture construction were known during design. These measure regression and speed on a known distribution. Baseline solve flags, attempts and selected pose checksums must match the archived observations.
- **Stress** uses 192 new layouts, 64 per task, indices 500–563 with the same family offsets. Relay balls vary in size, mass, bounce and friction. Bank surfaces vary in yaw, restitution and friction. Openings move horizontally and vertically and targets change height. All cases count, including ones with no known solution. The new draws still share the same scene templates.
- **Budget.** All methods use the same two-second horizon, speed limits, heading spread, original launch and up to 15 changed launches. A first-round miss allows two rounds of four refinements. The search stops at the first successful changed launch. Replay of the winner or best miss is additional and included in all timings. Failed searches count toward mean time. The new methods use no layout ID, object name, scene label, witness velocity or benchmark metadata. No search receives a simulator outcome before spending an attempt.
- **Timing.** Two passes over the engine test reverse layout and method order. Average each pair of measurements before aggregating. The editor test imports the first 32 original and 16 stress layouts per family. It rotates method order, starts each method with a fresh worker and repeats with a reused worker. Time starts at the search click and ends when a verified replay can be applied. Loading, prompt entry, forecast overlay, final paint and playback are excluded. Browser tests use Playwright Chromium with SwiftShader on an AMD Ryzen 5 6600H. These timings are conditional on this machine and session.
- **Verification.** Checks include a matching simulation replay, the required contact order, transverse reversal before target contact on banks, and a crossing inside the opening on jumps. The editor must agree on calls and success with both engine runs. Timing intervals in the JSON use 5,000 paired resamples of whole layouts. Each comparison gives the first method minus the second.

## Reproduction

From the sandbox directory with Playwright Chromium installed, run sequentially.

```sh
npm run build
node pilot/adaptive-bench.mjs --scene
node pilot/adaptive-bench.mjs --scene --ui
node pilot/scene-summary.mjs
node pilot/scene-verify.mjs
node pilot/scene-misses.mjs
npm test
```

The benchmark checks the model SHA-256 before and during the runs. The CSV records each timing, including misses. The engine rows include the selected velocity, a checksum and route observations. The sceneProposal column indicates whether the selected velocity matched one of the proposed paths. The editor rows contain UI observations only. The scripts write to `test-output/`. The replay controls and larger search for missed cases run separately after the timed tests.

