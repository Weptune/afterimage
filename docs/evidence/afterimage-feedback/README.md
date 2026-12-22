# When does the agent need feedback?

Increase torso mass and inertia by 50% before the run. Replay the nominal commands until a chosen decision, then let the [frozen HalfCheetah agent](../../../sandbox/examples/half_cheetah_sac/README.md) respond to its current observations. The goal is 8 metres along +X within a 2.5 second rollout, measured at the deadline.

![Number of starts reaching the goal by handover time and physics rate](feedback.png)

The editor displays a summary of this archived study alongside the live sweep. These measurements come from the bundled model and default controller settings. They are exploratory, with one environment and one policy.

| Feedback resumes | 100 Hz | 200 Hz | 400 Hz | Same starts passing all three |
| --- | ---: | ---: | ---: | ---: |
| Immediately | 32 | 32 | 32 | 32 |
| 350 ms | 32 | 32 | 32 | 32 |
| 750 ms | 22 | 19 | 22 | 12 |
| 1,000 ms | 11 | 7 | 10 | 2 |
| 1,250 ms | 0 | 0 | 0 | 0 |
| Recorded commands throughout | 0 | 0 | 0 | 0 |

## Reproduce the comparison

Install [the MuJoCo dependencies](../../../sandbox/README.md#set-up-mujoco) and run `python docs/evidence/afterimage-feedback/verify.py` from the repository root with that environment active. This independent runner checks each paired goal verdict against [the archived distances](rates.json). It reads the actor tensors directly using NumPy and steps MuJoCo at 100, 200 and 400 Hz. Results near the goal can depend on the simulation setup.

Each row uses the same 32 initial states. For seeds 0 through 31, add uniform noise in [−0.1, 0.1] to positions and Gaussian noise with standard deviation 0.1 to velocities. Generate a fresh nominal log for each start at each rate. Update the agent every 50 ms throughout. Every unmodified start passes at all three rates.

Seed 21 was chosen after inspecting the results. It passes at 750 ms and fails at 1,000 ms at all three rates. Seed 0 changes verdict with the timestep at 750 ms. Success can vary non-monotonically with handover time, so these observations do not establish a universal cutoff.
