# Multi-stage planning and moving worlds

[Compare 16 recorded examples](stage-review.html) · [Summary](stage-results.json) · [2,048 timed observations](stage-records.csv) · [Controls](stage-controls.json) · [Feasible actions](stage-certificates.json)

**The frozen hybrid and scene-aware geometry were effectively tied.** Replanning worked when given the intermediate goal, the decision time and the actual object state. Neither planner reliably discovered a multi-contact route from an end goal alone. In the moving-world tests, reversing the relay velocity changed which actions worked but left both planners' initial proposals unchanged.

## Single launch, multiple physical stages

Each family contains 64 new layouts. A successful shot must pass the ordinary relay check and the route requirements below. The table counts the selected shot after the planner's normal stopping rule. Time is the average warm search engine latency in milliseconds, including failures and verification replay. The last two rows are **benchmark only**. They exercise the lower-level ranking routines with moving targets outside the editor's supported inputs.

| Required route | Scene geometry | Scene hybrid | Engine ms, geometry / hybrid |
|---|---:|---:|---:|
| Cue banks around a blocker, then strikes a relay into the goal | 0 | 0 | 80.9 / 81.7 |
| Cue strikes a relay that must bank around a blocker | 46 | 44 | 41.3 / 43.3 |
| Cue clears an opening without contact, then strikes the relay | 0 | 0 | 96.7 / 102.3 |
| Relay crosses a moving gap with no shutter hit before scoring | 39 | 40 | 74.7 / 76.0 |
| Intercept a moving ball and send it to a stationary target | 51 | 51 | 42.5 / 37.3 |
| Moving relay and moving cylindrical target on a floor | 43 | 41 | 77.5 / 72.9 |
| Three moving bodies in free fall, no floor or fixed object | 37 | 41 | 20.2 / 18.0 |

The five editor-compatible goal families scored **136/320 vs 135/320**. The two unsupported families scored **80/128 vs 82/128**. These last two cases bypass the fixed-target eligibility check only inside the evaluation. They do not enable moving-target prompts in the editor.

Across all 448 single launches the hybrid solved 217 vs 216 for geometry. It gained 14 solves and lost 13. Mean time was 61.6 vs 62.0 ms. A 95% paired bootstrap interval for hybrid minus geometry spans −1.97 to +2.45 percentage points for success and −1.74 to +0.91 ms for time. We kept both motion variants together during resampling. The equal weighting of these templates is an experimental choice. The result says little about the mix of real user worlds.

## Two decisions from one evolving world

The [benchmark controller](stage-engine.mjs) supplies two subgoals. Bank off the rail to hit the bumper, avoiding the blocker. Two seconds later, set the same cue's velocity from its new position so the relay hits the target. The second search uses the full Rapier snapshot after the first action. It carries contacts, velocities, spin and all other bodies forward. The first branch must leave the relay untouched. The second action sets a new linear velocity, as in the existing sandbox.

| Counterfactual test | Geometry | Hybrid |
|---|---:|---:|
| Replan from actual state at two seconds | 64/64 | 64/64 |
| Apply the first follow-up proposal computed from the starting scene | 1/64 | 1/64 |
| Continue with no second action | 0/64 | 0/64 |

Both methods solved both legs on their first changed attempt. The stale-state comparison uses one proposal, matching the first attempt of the fresh-state planner. Mean combined search time was 28.3 vs 28.9 ms. It excludes the extra independent state audit and handoff replay. This is a test of replanning under a supplied decomposition. The planners did not discover the subgoals or decide when to intervene. It is a benchmark controller, not a general two-action editor feature.

## Why the motion test matters

There are 32 pairs in each of the three moving-relay families. Within each pair, the starting poses, target velocity, gravity, materials and goals are identical. Only the lateral velocity of the relay changes sign. Launch heading is randomized across pairs. In the last family all three bodies experience gravity together. The floor is absent. This is a test of relative motion under known rigid-body physics. It does not test unknown laws or arbitrary environment formats.

- Each planner generated the same ordered seven initial alternatives in **96/96 pairs** when the relay velocity reversed. The two planners may differ from each other. We compare each planner to itself across the two worlds.
- Every accepted moving-relay shot failed on its opposite-motion twin. This held for all 131 geometry successes and all 133 hybrid successes. All independent solutions also failed when transferred to their twin.
- The frozen [network input](../src/shot-features.js) has no relay velocity. We verified identical features for matched proposals. The [scene proposal generator](../src/scene-shots.js) skips moving relays and dynamic targets. Neither method generated a specialized scene proposal in these 192 worlds. The generic planner can still use target velocity and refine after simulation. The benchmark exposes a missing input to initial ranking.

## Why the chains failed

The ordinary goal was “Hit Goal via Relay”. The editor checks ordered cue–relay and relay–goal contacts and forbids a direct cue–goal contact. It cannot express all additional path requirements. The benchmark therefore audits the selected result with a separate chronological contact trace and pose comparison. Neither method receives the audit as a planning hint.

| Route | Ordinary goal, geometry / hybrid | Strict, geometry / hybrid | Extra solves if search continues after a wrong route |
|---|---:|---:|---:|
| Bank first | 0 / 0 | 0 / 0 | 0 / 0 |
| Relay first | 60 / 60 | 46 / 44 | 11 / 12 |
| Opening | 15 / 11 | 0 / 0 | 0 / 0 |
| Moving shutters | 56 / 57 | 39 / 40 | 4 / 4 |

With a named relay, the scene generator aims for direct transfer and returns before considering a bank or opening. Neither planner even contacted the relay in the bank-first cases. On the opening layouts, ordinary hits relied on contact with the opening edges. In a separate untimed check we continued through the same 16-future cap with the original refinement loss when the ordinary goal took a wrong route. That recovered some relay-first and shutter successes. The measured search results above remain unchanged.

## Verification and boundaries

- [Generator](stages.mjs) uses indices 300–363 per family and separate development seeds. No cases were removed. Each of the 512 layouts has an in-bounds, replay-verified feasible solution. Independent controls move the rail away, close the opening, freeze the shutters or reverse relay motion. The selected successful shots and independent solutions failed those interventions. The bank control in the two-action task checks the first subgoal.
- A single decision has a cap of 16 simulations including the original plus a separate verification replay. Two decisions have two such budgets. The horizon per decision is 2 seconds except for 3 seconds on the opening task. Velocities and witness actions from the feasibility script are never fed to either search.
- The [route audit](stage-trace.mjs) uses 120 Hz contact and velocity checks and matches all 60 Hz replay poses. It checks transverse reversal at rail impacts, crossing order, blocker and shutter contacts and direct-hit shortcuts. Checks share Rapier with the planner, so they establish simulator behavior only.
- Two paired passes used opposite method and layout order in headless Chromium with a warm local worker. Search timings include snapshots for initial searches, proposal ranking, worker messaging, simulation and replay verification. They exclude rendering, file import, independent route checks and offline controls. A second decision starts from an existing snapshot. Both passes agreed on choices, poses via checksums, contacts, budget and outcomes. The frozen model SHA-256 was checked at run boundaries. No training took place.
- The [viewer](stage-review.html) shows indices 300 and 301 without picking favorable outcomes. Paths and object centers come from Rapier. Shapes are schematic projections. The free-flight overhead view hides common vertical acceleration. The feasibility panel is a separate control outside the planners' budgets.

## Reproduce

From the sandbox directory with dependencies and Playwright Chromium installed, run the following sequentially. New outputs go to `test-output/`.

```sh
node pilot/stage-check.mjs
node pilot/stage-bench.mjs
node pilot/stage-summary.mjs
node pilot/stage-controls.mjs
node pilot/stage-viewer.mjs
```

The next useful comparison would give both a learned predictor and a simple constant-velocity baseline the same time-indexed states for every moving body, then measure first-round proposal changes, cross-twin transfer and verified goal success on unseen layouts. This experiment has not established that a larger network would fix missing inputs.

