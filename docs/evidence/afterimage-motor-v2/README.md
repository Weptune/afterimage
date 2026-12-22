# V2 motor context before training

**The new path uses an analytic estimate today.** It recovered sustained-force mass changes and reduced median held-out motion error on the existing ten-world panel. The quick conventional estimator still has lower error and calibration time on that panel. Neural residuals start at zero. No learning, planning-speed advantage or improvement in verified solves is claimed.

[Measurements and per-case estimates](results.json) · [Reproduction script](../../../sandbox/mujoco_native/check_motor.py) · [Prior failure analysis](../afterimage-v2-diagnostic/README.md)

## What changed

1. [Record action effects](../../../sandbox/mujoco_native/motor_replay.py). Replay the known controls on a reset copy of the public model. At each native tick sample requested commands projected through the actuator moment arms, absolute contributions before cancellation, actual generalized actuator forces, direct joint loads and applied Cartesian wrenches projected at the center of mass. Keep the joint type, rotational or translational axis, velocity, signed work, duty fraction, impulse and its centered first time moment. Two identical impulses early and late in a sample window now differ. These summaries are lossy. Effort and work use tick-start samples, including for RK4.
2. [Estimate observable changes](../../../sandbox/mujoco_native/motor_adapter.py). Replay the same known inputs with a 4% increase in each of inverse mass, gravity scale and sliding friction scale. Solve a local linear inverse from measured minus nominal link-center positions. Truncate singular values below the larger of a small absolute tolerance and 0.01% of the largest singular value. Freeze parameters whose unit direction projects less than 99% in squared norm onto the retained subspace. This is a local identifiability check. It cannot guarantee accurate estimates in nonlinear contact or noisy data.
3. [Encode context](../../../afterimage_wm/gen2/motor_context.py). A shared MLP encodes 21 channels per degree of freedom. Sum by owning link, join the frozen V2 scene tokens, observed and nominal motion, response derivatives and true interval times. Pass messages between parents and children before temporal attention and learned pooling. A link readout predicts log mass corrections. Shared readouts predict gravity and sliding friction scales. The branch adds 275,236 parameters. The original checkpoint and its impulse path stay intact.
4. Validate the candidate on the public demonstration. Scale inertia with mass, preserve the gravity direction and scale only sliding friction. Clamp log ratios to [−1, 1]. Restore nominal physics if replay is unstable or fails to lower demonstration error. No hidden parameters, query outcomes, future actions or goal labels enter the estimate.

Global mode uses five simulated trajectories including the nominal and validation replays. Per-link mode uses N + 4 for N moving links. It estimates separate mass multipliers. The nominal replay additionally evaluates actuator telemetry at every native step. Equal trajectory counts can have different costs.

## Measured results

Run `npm run check:motor` in `sandbox` with the [local environment](../../../sandbox/README.md) and CUDA PyTorch. The script regenerates the measurements and checks both state digests. Inputs are exact, noiseless centers of mass. Each case uses one 1.5 s demonstration followed by a different motor command from reset. Error is RMS Euclidean distance across moving links and 18 observation times under that second command. Times are single-run median calibration costs including CPU replays and device transfers after warmup. They exclude search, setup of the persistent networks and held-out scoring. Timings vary with load. The process peaked at 53.25 MiB of PyTorch allocations with both versions resident on an RTX 3050 Laptop GPU. This excludes driver memory.

| Calibration | Imported median error | Median time | New arms median error | Median time |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 59.44 mm | — | 5.026 mm | — |
| Original frozen V2 | 85.02 mm | 19.9 ms | 5.023 mm | 14.0 ms |
| Quick conventional | 40.53 mm | 27.0 ms | 1.466 mm | 13.2 ms |
| Motor V2, global | 43.38 mm | 51.6 ms | 0.948 mm | 37.5 ms |
| Motor V2, per link | — | — | 1.642 mm | 47.4 ms |

- **Imported** uses the [existing ten Gymnasium XMLs](../afterimage-incomplete-physics/README.md), each with uniform mass, payload and mixed shifts. The same original clip hashes and baseline errors are checked. Global motor V2 beat original V2 in 23/30 cases, the quick estimator in 12/30 with one tie, and nominal in 21/30 with four ties. It did worse than nominal on mixed double pendulum, pusher payload, uniform ant, mixed hopper and uniform humanoid. Better demo fit can still hurt another action.
- **New arms** are six generated MJCF chains of two to four links with varied dimensions, motor gears and position servos, each tested with two mass changes. These are new configurations of one simple contact-free family. Global motor V2 beat the quick estimator in 7/12 cases and nominal in 10/12. Its median absolute log mass error was 0.116 versus 0.100 for the quick estimator. The lower trajectory error does not establish better mass recovery. Under payload changes alone, both global estimates made median log mass error worse than nominal. Per-link mode was also less accurate overall despite its extra probes.

## Controlled checks

- A free sphere under equal total impulses over 1, 10 or 180 ticks recovered 0.65, 1.0 and 1.5 kg to within one part per million. A time-varying external force recovered a 1.3 kg sphere and a gravity multiplier of 0.8 with irregular sample intervals.
- A geared, force-limited motor and equivalent applied joint torque produced matching trajectories. Direct torque on an offset hinge yielded 1.2775 kg for 1.28 kg truth. Opposing motors retained nonzero gross effort despite zero net torque. Two independent sliders recovered 0.8 and 1.6 kg in local mode.
- Sliding friction multipliers of 0.8 and 1.2 gave 0.831 and 1.144. Other parameters can compensate for friction in the same clip.
- A constant vertical force confounded with gravity and pure spin about a stationary center correctly left parameters unchanged. Malformed timing, missing controls and nonfinite observations were rejected.
- Masking action tokens changes the latent code. With the analytic prior suppressed, the fresh output heads predict zero log corrections. All nonzero corrections in this report come from the simulation probes. The neural path has yet to demonstrate useful inference.

## Use and next test

For the existing single-demo harness, instantiate `MotorV2()` once and pass it to `adapt(public_model, demo, 'motor_v2', motor=runtime)`. Select `'motor_v2_local'` for per-link mass probes. For irregular observations or explicit forces, call `runtime.infer(public_model, Schedule(ticks, controls, generalized, wrenches), positions)`. Ticks are increasing native end indices. Inputs are per native tick with shapes [steps, nu], [steps, nv] and [steps, nbody, 6] for controls, optional generalized loads and optional world-frame COM forces followed by torques. Position rows follow `moving_bodies` in native coordinates. This path assumes a known reset pose, actuator mapping, timestamps and applied inputs. It is experimental and separate from the interactive planner.

For a later training study, keep all variants of each XML together in a single split. Hold out entire topologies and actuator types. Compare the analytic estimate, neural residuals, a prior-free readout and masked action tokens at the same probe budget. Supervise observable log ratios separately from trajectory prediction, vary timing and excitation, and measure held-out actions, verified goal solves and end-to-end time. Prior-free readout still receives sensitivity features, so an additional no-probe ablation is needed before claiming purely learned inference.
