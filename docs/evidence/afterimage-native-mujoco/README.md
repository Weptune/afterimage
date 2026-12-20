# Native MuJoCo verification

[Launch instructions](../../../sandbox/MUJOCO.md) · [Model results and hashes](parity.json) · [Saved branch](../../../sandbox/examples/Sweep.aiworld) · [Source MJCF](../../../sandbox/examples/Sorter.xml)

![Native sweep arm interacting with loose parcels](sweep.png)

## Numerical comparison

The [reference test](../../../sandbox/mujoco_native/verify.py) passed 18 independently loaded model files and 5,280 solver steps using MuJoCo 3.17.0. The runtime compiles a selected in-memory package. The reference uses a separate model loaded directly from the XML path and separate data. The test checks every state of the final timeline, including the start. The integration tolerance is 1e−9 in native units.

| Comparison | Maximum absolute difference |
|---|---:|
| Time, qpos, qvel, activation state, controls | 0 |
| Body positions and quaternions | 0 |
| Sensor readings and actuator forces | 0 |
| Contact counts | 0 mismatches |
| Composed geometry positions, every 20 ticks | 2.22e−16 |
| Composed rotation matrices, every 20 ticks | 4.44e−16 |

The sweep arm ran for 1,200 steps at 2 ms per step from its Ready keyframe. The independent controller computes the three motor commands from the measured joint angles and velocities on each tick. A fourth command drives the tool's position servo. The remaining 17 files each ran for 240 ticks, branching at tick 100. Their original timestep, actuator definitions, solver settings and model defaults were preserved.

The panel comprises 14 MJCF files from the installed Gymnasium 1.4.0 distribution, MuJoCo's test model with tendons, sensors and stateful actuators, the existing blocks scene, the new sweep arm and an XML include with an OBJ mesh created in a temporary folder. Gymnasium reward functions, reset randomization and trained policies are outside this test. The compiler issued a deprecation warning for settotalmass in an external file.

## In-app verification

Every simulation checks the recorded inputs against a fresh native state initialized at the chosen keyframe. Verification compares the full integration state, poses, sensors and contact count at display samples. The displayed check uses the same compiled model. The independent test above additionally covers file import and controller calculation. Saved runs verify terminal positions, velocities and actuator activations on reopen.

The [browser test](../../../sandbox/mujoco.test.mjs) passed the demo, schedule, rewind, reset, single step, export and reimport, altered endpoint rejection, the 17-actuator humanoid, missing asset handling, companion XML and mesh loading and restoration of the previous editor scene. The existing offline regression suite also passed.

The comparison establishes consistency with the installed MuJoCo engine for these files. It cannot establish physical accuracy against hardware, pixel-equivalent rendering, successful robot control on arbitrary tasks, or generalization by a learned model. No training was performed.
