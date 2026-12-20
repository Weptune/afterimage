# Scenario search on imported MJCFs

[User guide](../../../sandbox/SCENARIOS.md) · [Measurements and schedules](results.json) · [File hashes](sources.json) · [Test harness](../../../sandbox/mujoco_native/test_scenarios.py)

The planner found verified actions for **10 of 12 short prompts** across eight imported models. Holding the initial commands solved **0 of 12**. A follow-up tightened five displacement thresholds into target distances. Four passed. These are related probes on the same models, so we report them separately.

The inputs were eight MJCFs and three shared XML dependencies from the [DeepMind Control Suite](https://github.com/google-deepmind/dm_control/tree/45eab8c8187dcc87cb460cceb336c6da6a363226/dm_control/suite). We used the models' default states, with no upstream task code, training, learned dynamics or model-specific control policies. We wrote the prompts and horizons using the models' names and mechanisms. This is a functional integration test. It does not measure the suite's official tasks, randomized resets, long-horizon skill, or a population success rate.

## Primary checks

Every case used direct controls, up to 96 trials including hold, up to three stages, seed 3181 and native MuJoCo 3.17.0. Search stops on the first success. Minimum-displacement goals explicitly use “at least” in the final run. The table shows the best attempt for the two misses.

| Model | Requested outcome | Seconds | Trials | Measured outcome |
|---|---|---:|---:|---|
| Cartpole | Move cart forward at least 25 cm | 0.6 | 2 | +164.85 cm |
| Cartpole | Set slider to 20 cm ± 1 cm | 1.0 | 35 | 19.80 cm |
| Pendulum | Turn hinge to 45° ± 5° | 1.0 | 6 | 41.52° |
| Finger | Finish with proximal sensor above 0.1 | 0.7 | 2 | 1.967 |
| Finger | Distal touches spinner | 1.0 | 2 | First contact at 0.13 s |
| Reacher | Bring finger within 8 cm of target geom | 1.2 | 4 | 3.18 cm |
| Reacher | Set wrist to −60° ± 5° | 1.2 | 41 | −62.90° |
| Ball in cup | Raise cup by at least 10 cm | 0.5 | 4 | +18.54 cm |
| Ball in cup | Put ball within 5 cm of target site | 0.5 | 96 | **Miss** at 24.94 cm |
| Walker | Move torso forward at least 10 cm | 0.5 | 19 | +10.88 cm |
| Cheetah | Move torso forward at least 20 cm | 0.8 | 27 | +25.53 cm |
| Hopper | Raise torso by at least 5 cm | 0.5 | 96 | **Miss** at −6.22 cm |

The torso tests measure translation alone. A fall can satisfy a forward displacement. The sensor test only checks the requested threshold. Neither the motion nor a successful replay establishes robust control. The two failures remain unresolved within this budget and horizon.

## Precision follow-up

The original cartpole trial exposed a language issue. Treating “move 25 cm” as a minimum allowed a 1.65 m displacement. The parser now reserves that minimum for “at least”. Plain distances target the requested displacement, within 1 cm or 10% of the request, whichever is smaller. We repeated all five displacement goals with this interpretation on the same models and horizons.

| Model | Target | Observed | Trials |
|---|---:|---:|---:|
| Cartpole | +25 cm | +24.35 cm | 17 |
| Ball in cup | +10 cm | +10.27 cm | 14 |
| Walker | +10 cm | +10.88 cm | 19 |
| Cheetah | +20 cm | +19.10 cm | 39 |
| Hopper | +5 cm | **Miss** at −6.22 cm | 96 |

## Verification and reproduction

The harness compiles prompts through the browser's JS module and loads selected files using the native package reader. On success the worker evaluates a fresh replay from the initial state. A separate check loads the original XML directly from disk with MuJoCo, reconstructs commands from the returned schedule, and measures the intended observable using independent test code. All solved schedules passed that check. Maximum absolute difference in terminal joint coordinates, velocities and activations was zero. Both checks use the same engine and timestep. Search times in the JSON exclude model setup, network requests, rendering and final verification.

The [sweep-arm replay](../../../sandbox/examples/Contact-relay.aiworld) tests ordered first contacts. The tool first touched orange at 0.694 s and orange first touched gold at 0.774 s. A recontact occurred later, so the reverse first-contact order must fail. We checked both orders with only start and end frames saved, tested a missed deadline and avoidance, and substituted a losing command before acceptance to verify that the worker refused it. Browser tests also cover ambiguity, cancellation, branching, saved-goal changes and a three-stage plan on a multi-file cartpole import.

Run `npm run test:scenarios` in `sandbox` with the [native prerequisites](../../../sandbox/MUJOCO.md), Gymnasium test assets and Playwright Chromium installed. The first run downloads the pinned XML files into `sandbox/test-output/scenarios`. The test verifies their hashes before use. To repopulate an incomplete cache run `.\.venv\Scripts\python.exe -B sandbox/mujoco_native/fetch_scenarios.py` from the repository root. Run `npm test` in `sandbox` for the existing editor and Rapier regressions.

![Sweep-arm goal and measured checks](demo.png)

