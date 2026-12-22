# Action proposals before training

This study measured the original Python interface. The [shared planner](../../../sandbox/PLANNING.md) now also supports Rapier, imported meshes and opt-in browser search in both engines.

The untrained planner can cheaply propose thousands of approximate motions and use MuJoCo to test a shortlist. **It has no demonstrated speed advantage over native search.** The initial behavior comes from public physics probes and structured sampling. Learning remains untested.

## RTX 3050 Laptop GPU

Warm median wall time over 25 repetitions, including generation, scoring, GPU synchronization, shortlist selection and host transfer. The world response was already prepared. The memory column reports peak PyTorch allocations during the 16,384-candidate profile.

| World | Actuators | 1,024 | 4,096 | 16,384 | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Sled | 1 | 4.23 ms | 4.20 ms | 4.30 ms | 36.6 |
| Two-link arm | 2 | 4.39 ms | 6.19 ms | 13.35 ms | 51.9 |
| Ant | 8 | 8.45 ms | 7.36 ms | 18.73 ms | 198.9 |
| Humanoid | 17 | 11.88 ms | 8.42 ms | 18.81 ms | 144.9 |

These are approximate three-stage forecasts. Full requests include native CPU work, and intermittent GPU calls can take longer than warm batches. Across the 20 imported tasks, median proposal time was 14.9 ms and p95 was 47.0 ms. World compilation, loading, demonstration capture and hidden evaluation were outside the timer.

## What actually solved the task

The 96 development tasks use a 1.5-second motor demonstration to estimate hidden dynamics. Success requires one submitted plan to work on the hidden simulator. The 20 imported tasks use 10 existing MuJoCo XMLs directly with known dynamics and require replay on the supplied world. Each bank had 4,096 proposals and a shortlist limit of 16.

| Adaptive method | Development solves | Mean ms | Imported solves | Mean ms |
|---|---:|---:|---:|---:|
| Proposal planner | 63/96 | 37.3 | 15/20 | 155.3 |
| Conventional native search | 44/96 | 28.0 | 16/20 | 50.6 |

Both methods stop at the first pass. They receive the same calibration, per-request trajectory cap and replay allowance. The cap is the actual probe count plus 16, so the native planner can spend the probe allowance directly on more actions. Method order alternates. Average native calls including calibration and winning replay were 19.8 versus 22.7 on development and 32.8 versus 19.0 on imports. The proposal planner's slowest adaptive imported request took 889 ms. The native CPU probes alone averaged 83 ms on imports in the full-shortlist run.

| All 16 checked | Development estimate | Development hidden | Imported |
|---|---:|---:|---:|
| Ranked, diverse shortlist | 78/96 | 69/96 | 15/20 |
| Uniform samples in the same basis | 35/96 | 27/96 | 11/20 |

This second comparison uses the same number of checks per shortlist and picks the closest passing equality target. Uniform samples use the broad exploration stratum and share the prepared model. They provide a quality control for selection only. The selected actions passed 790 of 1,536 individual checks on public estimates versus 65 for uniform sampling, and 87 of 320 checks on imports versus 25. Inspect [per-task trials](trials.json) for misses and discrepancies. Offline diagnostics occurred after sealing decisions and did not affect the timed methods.

## Diversity and reliability

All 116 requests had 4,096 distinct normalized commands. Rounding each control to 0.1 of its half-range left a median of 1,186 different sequences on development and 3,280 on imports. Rounding predicted three-frame tangent displacements to 0.001 in native units yielded at least 2,801 distinct predicted motions on every task. These bins measure numerical variety. They cannot establish distinct physical outcomes or trajectory accuracy.

We also replayed the selected 16 commands and counted distinct three-frame native pose sequences at 0.001 resolution. The median was 16 on both panels, with as few as 7 on a frictional sled. The development panel informed the saturation handling and retry rule. Eleven sled cases and one imported case used the stronger probe. No probe became unstable. Linear superposition can miss contact transitions, static friction and other nonlinear dynamics by large margins. Do not treat a high score or forecast as proof of success.

## Use on an imported MuJoCo model

Use the [sandbox environment](../../../sandbox/README.md) with CUDA PyTorch and put `sandbox/mujoco_native` on the Python module path. The model starts at the default reset state. Pass an actuated MuJoCo model and the native scenario compiler's task with `steps` and `rules`. Use the optional [demonstration format](../afterimage-decision/README.md) for unknown physics.

```python
from proposal_planner import ProposalPlanner

planner = ProposalPlanner(device="cuda")
result = planner.search(base, task, demo=None, count=4096, limit=16, seed=3181)
if result["verified"]:
    print(result["verifiedOn"], result["recipe"], result["outcome"])
```

The default stops at the first native pass. With `exhaustive=True`, the planner checks the full shortlist and prefers the closest successful equality target. Both modes replay the winning recipe from reset. A miss returns no recipe. With a demonstration, verification is on a public estimate of the world. Only the evaluation harness can execute once on the hidden model. Without a demonstration, verification is on the supplied world. No browser setting or default planner changed.

To inspect the approximate futures before native checks, use the lower-level API with the same model and task.

```python
import torch
from proposal_planner import prepare, generate, shortlist, verify

with torch.inference_mode():
    prepared = prepare(base, task, device="cuda")
    bank = generate(planner.net, prepared, count=4096, seed=3181)
    ids, commands = shortlist(bank, limit=16)
    qpos = prepared.predicted_positions(bank, int(ids[0]))
    result = verify(prepared, ids, commands)
```

`qpos` contains approximate poses at the end of each control stage. Keep the same prepared world for generation, reconstruction and verification. Rebuild it when the task or physics changes. The bank stores tangent displacements for all poses and normalized goal predictions. Contact, event order, transient thresholds and simultaneous constraints must be checked in the native solver.

## How the planner works

1. Optionally calibrate using five public replays of the demonstration. Only the existing linear estimator is used.
2. Probe the midpoint control and signed pulses at each of three stages. This costs 1 + 6D native trajectories for D control directions. Retry once with larger pulses when the measured response cannot reach the requested tolerance. That brings the maximum to 1 + 12D. With up to six actuators the directions are the native controls. Larger systems use six orthogonal directions, favoring directly targeted joints. This limits which actions are reachable.
3. Use the measured response and a damped inverse to move noisy, smooth and broad control samples toward the goal. One fifth of the samples explore without a goal correction. Blend oversaturated samples back inside the control bounds. The [35,847-parameter network](../../../afterimage_wm/gen2/proposal.py) shares weights across directions and rules. It can learn corrections to proposed controls, forecast errors and preference scores. All output corrections start at zero. The initial prediction uses linear superposition of pulse responses, including configuration changes in MuJoCo tangent space.
4. Rank candidates on the GPU and send a bounded pool to the CPU. Favor high rank and separation in normalized control space. Reserve every fifth check for broad exploration when available. The [native adapter](../../../sandbox/mujoco_native/proposal_planner.py) checks complete commands with the original predicates at native resolution. Unstable trials consume budget and cannot win.

The offline loss API uses a separate set of teacher controls and native outcomes. Successful controls supervise generation by nearest-sample imitation, while all outcomes supervise prediction and success. The wiring checks use synthetic targets only. No optimizer ran, no checkpoint was fitted and no test results entered the model.

## Reproduce

Run `npm run check:proposal` from `sandbox` to replace the [summary](summary.json) and [trial records](trials.json). The [check](../../../sandbox/mujoco_native/check_proposal.py) tests seeded repeatability, goal changes, control bounds, rejection, abstention, replay, fixed weights and two synthetic loss cases. The development cases reuse the decision study's validation configurations. The imported examples are previously inspected Gymnasium XMLs. The decision study test split stays unopened. These are development measurements from one laptop and one proposal seed.
