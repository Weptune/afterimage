# Does frozen V2 improve scenario search?

**No method with V2 won on both success and time.** Native physics solved the most prompt and seed combinations. Fast physics had the highest throughput. The property-only V2 variant solved one additional case over fast physics, and that case also passed native search. We kept native physics as the default.

[Try the sandbox](http://127.0.0.1:4177/#mujoco) · [Search controls](../../../sandbox/SCENARIOS.md#choose-a-search-method) · [Follow-up results](properties-summary.json) · [Schedules and timings](properties-runs.json) · [Original experiment](summary.json) · [Original runs](runs.json) · [Fixed-action diagnostic](audit.json)

## What ran

We used eight additional [DeepMind Control Suite](https://github.com/google-deepmind/dm_control/tree/45eab8c8187dcc87cb460cceb336c6da6a363226/dm_control/suite) MJCFs outside the milestone 3 evaluation. The [source manifest](sources.json) pins each file. The [panel](../../../sandbox/mujoco_native/search_panel.py) fixes 24 English goals, each model's default state, native horizon, and three seeds. These are short, authored goals on imported assets. They are different from the upstream RL tasks. They do not establish long-horizon control, universality or robustness to randomized starts. A prompt solved across three seeds still represents one task. Holding alone solved one humanoid prompt under all three seeds.

The original trial tested V2 properties plus forces. A fixed-action diagnostic then motivated a second, property-only variant. We reran all three methods on the same panel. This follow-up is exploratory because we had already seen results on those worlds. The checkpoint is the original frozen 5,240,848-parameter [V2 study model](../afterimage-gen2-factorial/d24p0w384r5.json). Inference checks its weight digest. No optimization or training ran.

### Follow-up with the sandbox configuration

| Search | Solves / 72 | Success | Total warm time | Mean | Median | Verified solves/s |
|---|---:|---:|---:|---:|---:|---:|
| Native physics | 54 | 75.0% | 19.662 s | 273.09 ms | 84.00 ms | 2.746 |
| Fast physics | 49 | 68.1% | 12.158 s | 168.87 ms | 89.34 ms | 4.030 |
| V2 + physics | 50 | 69.4% | 13.375 s | 185.77 ms | 107.94 ms | 3.738 |

The total includes misses. Native search spent about 9.04 seconds on the manipulator alone. Shortlisting reduced that cost, which helps explain why the overall mean and median tell different stories. On the 47 runs solved by both V2 and native, V2 finished faster 20 times. On the 49 solved by both V2 and fast physics, V2 finished faster three times. Across seeds 3181, 8117 and 17431, V2 solved 18, 17 and 15 prompts. Native solved 16, 19 and 19. The single extra solve over fast physics came from seed 3181. This is weak evidence for a learned advantage.

| Imported model | Native | Fast | V2 properties |
|---|---:|---:|---:|
| Acrobot | 4/9 | 3/9 | 3/9 |
| Point mass | 7/9 | 5/9 | 5/9 |
| Fish | 4/9 | 4/9 | 4/9 |
| Manipulator | 6/9 | 6/9 | 6/9 |
| Stacker | 7/9 | 7/9 | 7/9 |
| Humanoid | 9/9 | 9/9 | 9/9 |
| Quadruped | 9/9 | 7/9 | 8/9 |
| CMU humanoid | 8/9 | 8/9 | 8/9 |

**Cold start matters.** The first search after opening each model used the first prompt and first seed, reported separately from the 72 warm runs. Median latency was 90.84 ms for native, 87.86 ms for fast and 3,009.53 ms for V2. Each imported model starts a new worker. Warm V2 inference including feature construction and property application took a median 11 ms. Peak PyTorch allocation reached 35.86 MiB on the RTX 3050 Laptop GPU, excluding the CUDA context, renderer and other processes. MuJoCo ran on CPU.

### Example

The request **Move torso 8 cm forward and keep torso above 25 cm** used 0.6 seconds, 49 proposals and three stages. With seed 3181 V2 found a 7.88 cm forward displacement with a minimum height of 33.73 cm. The goal only constrains one displacement component and minimum height. It allows sideways drift. Native search also solved this case. The browser screenshot is from a separate manual integration test.

![Replayed quadruped plan with measured conditions](quadruped.png)

## How the comparison works

1. The [HTTP harness](../../../sandbox/scenario-v2.bench.mjs) opens the actual packaged MJCF once, resets before each run and rotates method order across warm trials. It times prompt compilation, loopback calls, proposal generation, all screening, any GPU startup and inference, native validation, replay and response decoding or miss cleanup. File import and reset are excluded. Import time is logged separately. Rendering and playback are excluded. Cold probes run in a fixed order, with V2 last.
2. Each strategy has a maximum of 49 unique proposals including the held baseline, three control stages, direct actuator mode, identical limits, initialization, seeds and goal tests. The adaptive native baseline evaluates every proposal until success or exhaustion. Screened methods rank blocks of 12 on a separate copy at roughly four times the native timestep, with four CPU rollout threads. They send the top three to full native evaluation. The exact trial counts in the follow-up were 1,800, 556 and 559 respectively. This compares complete strategies at equal proposal caps, with different amounts of computation. Exact results guide later proposals so the sequences can diverge.
3. The [adapter](../../../sandbox/mujoco_native/v2_adapter.py) converts MuJoCo links to Y-up graph nodes, represents dominant shapes, hinge and ball edges, and samples static surfaces. Up to 18 center-of-mass observations from the held control are paired with the corresponding coarse hold. The network receives no candidate outcome or prompt. Inputs use zero instantaneous impulses because motors are represented by the solver. The original free-flight prior is disabled. The proposal head was frozen in the original study. We use the trained context and physical-property heads to adjust gravity, mass, proportional inertia and sliding friction on the private copy. Native actuators, contacts, constraints and control schedules remain in MuJoCo. There is no direct restitution conversion.
4. The [screen](../../../sandbox/mujoco_native/screen.py) only chooses what to test. The original model evaluates each selected command at full resolution, then replays every accepted log from the start. The [independent verifier](../../../sandbox/mujoco_native/verify_search.py) reloads the original XML from disk, reconstructs each solution from its returned schedule, and checks the actual task using separate measurements. All 176 accepted schedules in the follow-up, including cold probes, passed. The maximum absolute terminal position-coordinate, velocity and activation discrepancy was zero. Both implementations use MuJoCo 3.17.0 with the same timestep. This tests reproducibility in simulation.

## Why the force variant was excluded

In the original comparison the V2 variant also applied time-varying external forces and torques sampled along the coarse held trajectory. These were reused across candidate actions, a transfer approximation for a model trained with impulses. It solved 43/72 in 14.690 s, versus fast physics at 49/72 in 12.439 s and native at 54/72 in 20.269 s. All 408 warm fish drafts with V2 were unstable. Those drafts supplied no useful ranking, so the first proposals went to exact testing. No native trial produced a numerical warning. All 167 accepted schedules passed independent replay.

The [diagnostic](../../../sandbox/mujoco_native/audit_search.py) used seed 3181 and 48 identical actions per nontrivial prompt, with adaptive feedback disabled. Each method shortlisted 12 before full evaluation of the same 48. Of 23 nontrivial prompts, 13 had any native solution among the candidates. The table counts retention of the 36 successful actions across those banks.

| Draft | Successful actions retained | Prompts retaining a solve | Unstable drafts |
|---|---:|---:|---:|
| Fast physics | 30 | 11 | 0 |
| V2 properties only | 31 | 12 | 0 |
| V2 forces only | 28 | 11 | 144 |
| V2 properties and forces | 28 | 11 | 144 |

This isolates a failure of the force transfer in these simulations. A single held trajectory can also provide very little information about actuator response. The native model already specifies the physical parameters. The network was trained on a different type of intervention. These tests cannot tell us whether a learned model would help more when scene properties are genuinely missing and a separate informative demonstration is available.

## Reproduction

Use the local Python environment with MuJoCo, NumPy, CUDA PyTorch and the existing verified `runs/gen2-live/v2-5m.pt`. The first benchmark fetches the pinned XMLs into the ignored cache. Run from `sandbox` with Node dependencies installed.

- `npm run benchmark:scenario-v2` repeats the property-only comparison used in the UI.
- `npm run benchmark:scenario-field` repeats the original comparison. The experimental field can produce unstable draft warnings.
- `..\.venv\Scripts\python.exe -B mujoco_native/audit_search.py` repeats the fixed-action diagnostic after the inputs are cached.
- `npm run test:scenario-v2` checks the browser, including PD, direct plans, unsuccessful branches, save and replay. This test also uses the milestone 3 assets, Playwright Chromium and Gymnasium.

